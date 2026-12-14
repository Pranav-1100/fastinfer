//! fi-bench: microbenchmarks + correctness checks for the fastinfer v0 kernels (strict BF16, C=1 decode).
//! For every kernel it reports: achieved GB/s and % of the measured read bandwidth, error vs an fp64 reference,
//! run-to-run bitwise determinism, and batch invariance (row 0 at M=k is bit-identical to M=1).
//! Usage: fi-bench <cubin_dir> [out.json]
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::driver::sys::CUdevice_attribute;
use cudarc::nvrtc::Ptx;
use std::sync::Arc;
use std::time::Instant;

type R<T> = Result<T, Box<dyn std::error::Error>>;

struct G {
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    m: Arc<CudaModule>,
    sms: u32,
}

impl G {
    fn f(&self, name: &str) -> R<CudaFunction> {
        Ok(self.m.load_function(name)?)
    }
    fn fill(&self, buf: &mut CudaSlice<u16>, seed: u32, scale: f32) -> R<()> {
        let f = self.f("fill_bf16")?;
        let n = buf.len();
        let mut b = self.s.launch_builder(&f);
        b.arg(buf).arg(&n).arg(&seed).arg(&scale);
        unsafe { b.launch(LaunchConfig { grid_dim: (self.sms * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    }
    /// time `iters` calls of `run(i)` with wall clock around a synchronized stream; returns seconds per call
    fn time(&self, iters: usize, mut run: impl FnMut(usize) -> R<()>) -> R<f64> {
        for i in 0..3 {
            run(i)?;
        }
        self.s.synchronize()?;
        let t = Instant::now();
        for i in 0..iters {
            run(i)?;
        }
        self.s.synchronize()?;
        Ok(t.elapsed().as_secs_f64() / iters as f64)
    }
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn main() -> R<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).cloned().unwrap_or_else(|| "kernels".into());
    let out_path = args.get(2).cloned().unwrap_or_else(|| "fi_bench.json".into());
    let ctx = CudaContext::new(0)?;
    let s = ctx.default_stream();
    let major = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let sms = ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
    let cubin = if major == 8 { "fi_sm80.cubin" } else { "fi_sm120a.cubin" };
    let m = ctx.load_module(Ptx::from_file(format!("{dir}/{cubin}")))?;
    let g = G { ctx: ctx.clone(), s: s.clone(), m, sms };
    let mut report: Vec<String> = vec![];
    println!("device sm_{major}x, {sms} SMs, cubin {cubin}");

    // ---------------- 1. measured read bandwidth (2 GiB, >> L2)
    let pool_elems: usize = 1 << 30; // 1 Gi bf16 = 2 GiB
    let mut pool = s.alloc_zeros::<u16>(pool_elems)?;
    g.fill(&mut pool, 1, 0.05)?;
    let sink = s.alloc_zeros::<u32>(4)?;
    let fbw = g.f("bw_read")?;
    let n16 = pool_elems * 2 / 16;
    let t = g.time(10, |_| {
        let mut b = s.launch_builder(&fbw);
        b.arg(&pool).arg(&n16).arg(&sink);
        unsafe { b.launch(LaunchConfig { grid_dim: (sms * 16, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        Ok(())
    })?;
    let peak = (pool_elems * 2) as f64 / t / 1e9;
    println!("bw_read: {peak:.0} GB/s (measured ceiling used for % below)");
    report.push(format!("{{\"kernel\":\"bw_read\",\"GBps\":{peak:.1}}}"));

    // ---------------- 2. small-M GEMV, K = 2048 (x staged as fp32 in shared memory: M*K*4 <= 40 KB)
    let k: usize = 2048;
    let mut xbuf = s.alloc_zeros::<u16>(5 * k)?;
    g.fill(&mut xbuf, 7, 1.0)?;
    let fref = g.f("ref_gemv")?;
    for &n in &[256usize, 2048, 4096, 8192] {
        let wsz = n * k;
        let copies = (pool_elems / wsz).max(1).min(64); // rotate through copies so every call streams from DRAM
        let mut y1 = s.alloc_zeros::<f32>(5 * n)?;
        let mut yref = s.alloc_zeros::<f32>(5 * n)?;
        for (variant, rows_per_block) in [("gemv_bf16_m", 16usize), ("gemv_r1_bf16_m", 8usize)] {
        for mm in 1..=5usize {
            let f = g.f(&format!("{variant}{mm}"))?;
            let grid = ((n + rows_per_block - 1) / rows_per_block) as u32;
            let smem = (mm * k * 4) as u32;
            let (ni, ki) = (n as i32, k as i32);
            let launch = |y: &mut CudaSlice<f32>, c: usize| -> R<()> {
                let w = pool.slice(c * wsz..(c + 1) * wsz);
                let mut b = s.launch_builder(&f);
                b.arg(&w).arg(&xbuf).arg(y).arg(&ni).arg(&ki);
                unsafe { b.launch(LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem }) }?;
                Ok(())
            };
            let t = g.time(200, |i| launch(&mut y1, i % copies))?;
            let gbps = (wsz * 2) as f64 / t / 1e9;
            // correctness vs fp64 reference on copy 0
            launch(&mut y1, 0)?;
            let a = s.memcpy_dtov(&y1)?;
            launch(&mut y1, 0)?;
            let a2 = s.memcpy_dtov(&y1)?;
            let w0 = pool.slice(0..wsz);
            {
                let (mi, ni2, ki2) = (mm as i32, n as i32, k as i32);
                let mut b = s.launch_builder(&fref);
                b.arg(&w0).arg(&xbuf).arg(&mut yref).arg(&mi).arg(&ni2).arg(&ki2);
                unsafe { b.launch(LaunchConfig::for_num_elems((mm * n) as u32)) }?;
            }
            let r = s.memcpy_dtov(&yref)?;
            let scale = r[..mm * n].iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
            let err = a[..mm * n].iter().zip(&r[..mm * n]).fold(0f32, |acc, (x, y)| acc.max((x - y).abs())) / scale;
            let det = a[..mm * n] == a2[..mm * n];
            // batch invariance: row 0 of this M must equal row 0 of M=1 bitwise
            let inv = if mm == 1 {
                true
            } else {
                let f1 = g.f("gemv_bf16_m1")?;
                let mut y_1 = s.alloc_zeros::<f32>(n)?;
                let mut b = s.launch_builder(&f1);
                b.arg(&w0).arg(&xbuf).arg(&mut y_1).arg(&ni).arg(&ki);
                let g16 = ((n + 15) / 16) as u32;
                unsafe { b.launch(LaunchConfig { grid_dim: (g16, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (k * 4) as u32 }) }?;
                let one = s.memcpy_dtov(&y_1)?;
                one[..n].iter().zip(&a[..n]).all(|(p, q)| p.to_bits() == q.to_bits())
            };
            println!(
                "{variant}{mm} N={n:5} K={k}: {gbps:7.0} GB/s ({:5.1}% of peak)  t={:6.2} us  rel_err={err:.2e}  deterministic={det}  batch_invariant={inv}",
                100.0 * gbps / peak,
                t * 1e6
            );
            report.push(format!(
                "{{\"kernel\":\"{variant}{mm}\",\"N\":{n},\"K\":{k},\"M\":{mm},\"GBps\":{gbps:.1},\"pct\":{:.1},\"us\":{:.2},\"rel_err\":{err:.3e},\"det\":{det},\"inv\":{inv}}}",
                100.0 * gbps / peak,
                t * 1e6
            ));
        }
        }
    }

    // ---------------- 2b. tensor-core GEMV (pre-permuted weights, one kernel for M = 1..8, batch-invariant)
    let mut pool2 = s.alloc_zeros::<u16>(pool_elems)?;
    let fperm = g.f("permute_mma")?;
    let fmma = g.f("gemv_mma")?;
    let fmred = g.f("gemv_mma_reduce")?;
    let choose_gy = |tiles: usize, kb8: usize| -> usize {
        let mut gy = 1usize;
        while tiles * gy < 2 * sms as usize && gy * 2 <= kb8 && kb8 % (gy * 2) == 0 {
            gy *= 2;
        }
        gy
    };
    for &n in &[256usize, 2048, 4096, 8192] {
        let wsz = n * k;
        let copies = (pool_elems / wsz).max(1).min(64);
        for c in 0..copies {
            let src = pool.slice(c * wsz..(c + 1) * wsz);
            let mut dst = pool2.slice_mut(c * wsz..(c + 1) * wsz);
            let (ni, ki) = (n as i32, k as i32);
            let mut b = s.launch_builder(&fperm);
            b.arg(&src).arg(&mut dst).arg(&ni).arg(&ki);
            unsafe { b.launch(LaunchConfig { grid_dim: (sms * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        let tiles = n / 16;
        let gy = choose_gy(tiles, k / 16 / 8);
        let mut ypart = s.alloc_zeros::<f32>(gy * 8 * n)?;
        let mut y = s.alloc_zeros::<f32>(8 * n)?;
        let mut yref = s.alloc_zeros::<f32>(5 * n)?;
        let smem = (8 * (k + 8) * 2) as u32;
        let mut row0_m1: Vec<f32> = vec![];
        for mm in 1..=5usize {
            let (ni, ki, mi, gyi) = (n as i32, k as i32, mm as i32, gy as i32);
            let launch = |c: usize, ypart: &mut CudaSlice<f32>, y: &mut CudaSlice<f32>| -> R<()> {
                let w = pool2.slice(c * wsz..(c + 1) * wsz);
                let mut b = s.launch_builder(&fmma);
                if gy == 1 {
                    b.arg(&w).arg(&xbuf).arg(&mut *y).arg(&ni).arg(&ki).arg(&mi);
                } else {
                    b.arg(&w).arg(&xbuf).arg(&mut *ypart).arg(&ni).arg(&ki).arg(&mi);
                }
                unsafe { b.launch(LaunchConfig { grid_dim: (tiles as u32, gy as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem }) }?;
                if gy > 1 {
                    let mut b = s.launch_builder(&fmred);
                    b.arg(&*ypart).arg(y).arg(&ni).arg(&mi).arg(&gyi);
                    unsafe { b.launch(LaunchConfig::for_num_elems((mm * n) as u32)) }?;
                }
                Ok(())
            };
            let t = g.time(200, |i| launch(i % copies, &mut ypart, &mut y))?;
            let gbps = (wsz * 2) as f64 / t / 1e9;
            launch(0, &mut ypart, &mut y)?;
            let a = s.memcpy_dtov(&y)?;
            launch(0, &mut ypart, &mut y)?;
            let a2 = s.memcpy_dtov(&y)?;
            let w0 = pool.slice(0..wsz);
            {
                let mut b = s.launch_builder(&fref);
                b.arg(&w0).arg(&xbuf).arg(&mut yref).arg(&mi).arg(&ni).arg(&ki);
                unsafe { b.launch(LaunchConfig::for_num_elems((mm * n) as u32)) }?;
            }
            let r = s.memcpy_dtov(&yref)?;
            let scale = r[..mm * n].iter().fold(0f32, |acc, v| acc.max(v.abs())).max(1e-6);
            let err = a[..mm * n].iter().zip(&r[..mm * n]).fold(0f32, |acc, (x, y)| acc.max((x - y).abs())) / scale;
            let det = a[..mm * n] == a2[..mm * n];
            if mm == 1 {
                row0_m1 = a[..n].to_vec();
            }
            let inv = row0_m1.iter().zip(&a[..n]).all(|(p, q)| p.to_bits() == q.to_bits());
            println!(
                "gemv_mma M={mm} N={n:5} K={k} gy={gy}: {gbps:7.0} GB/s ({:5.1}% of peak)  t={:6.2} us  rel_err={err:.2e}  deterministic={det}  batch_invariant={inv}",
                100.0 * gbps / peak,
                t * 1e6
            );
            report.push(format!(
                "{{\"kernel\":\"gemv_mma\",\"N\":{n},\"K\":{k},\"M\":{mm},\"gy\":{gy},\"GBps\":{gbps:.1},\"pct\":{:.1},\"us\":{:.2},\"rel_err\":{err:.3e},\"det\":{det},\"inv\":{inv}}}",
                100.0 * gbps / peak,
                t * 1e6
            ));
        }
    }

    // ---------------- 2c. tensor-core lm_head (permuted copies of the 1.02 GB head) + exact argmax
    {
        let vocab: usize = 248_320;
        let wsz = vocab * k;
        let copies = (pool_elems / wsz).max(1);
        for c in 0..copies {
            let src = pool.slice(c * wsz..(c + 1) * wsz);
            let mut dst = pool2.slice_mut(c * wsz..(c + 1) * wsz);
            let (ni, ki) = (vocab as i32, k as i32);
            let mut b = s.launch_builder(&fperm);
            b.arg(&src).arg(&mut dst).arg(&ni).arg(&ki);
            unsafe { b.launch(LaunchConfig { grid_dim: (sms * 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        let fam = g.f("argmax_rows")?;
        let mut y = s.alloc_zeros::<f32>(8 * vocab)?;
        let mut am = s.alloc_zeros::<i32>(8)?;
        let mut yref = s.alloc_zeros::<f32>(5 * vocab)?;
        let smem = (8 * (k + 8) * 2) as u32;
        for mm in 1..=5usize {
            let (ni, ki, mi) = (vocab as i32, k as i32, mm as i32);
            let launch = |c: usize, y: &mut CudaSlice<f32>, am: &mut CudaSlice<i32>| -> R<()> {
                let w = pool2.slice(c * wsz..(c + 1) * wsz);
                let mut b = s.launch_builder(&fmma);
                b.arg(&w).arg(&xbuf).arg(&mut *y).arg(&ni).arg(&ki).arg(&mi);
                unsafe { b.launch(LaunchConfig { grid_dim: ((vocab / 16) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem }) }?;
                let mut b = s.launch_builder(&fam);
                b.arg(&*y).arg(&ni).arg(am);
                unsafe { b.launch(LaunchConfig { grid_dim: (mm as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }) }?;
                Ok(())
            };
            let t = g.time(30, |i| launch(i % copies, &mut y, &mut am))?;
            let gbps = (wsz * 2) as f64 / t / 1e9;
            launch(0, &mut y, &mut am)?;
            let got = s.memcpy_dtov(&am)?;
            {
                let w0 = pool.slice(0..wsz);
                let mut b = s.launch_builder(&fref);
                b.arg(&w0).arg(&xbuf).arg(&mut yref).arg(&mi).arg(&ni).arg(&ki);
                unsafe { b.launch(LaunchConfig::for_num_elems((mm * vocab) as u32)) }?;
            }
            let r = s.memcpy_dtov(&yref)?;
            let mut agree = 0;
            for row in 0..mm {
                let mut bi = 0usize;
                let mut bv = f32::NEG_INFINITY;
                for j in 0..vocab {
                    let b = r[row * vocab + j].to_bits();
                    let v = bf16_bits_to_f32(((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16);
                    if v > bv {
                        bv = v;
                        bi = j;
                    }
                }
                if bi as i32 == got[row] {
                    agree += 1;
                }
            }
            println!(
                "lmhead_mma+argmax M={mm}: {gbps:7.0} GB/s ({:5.1}% of peak)  t={:7.1} us  argmax agrees with fp64 ref {agree}/{mm}",
                100.0 * gbps / peak,
                t * 1e6
            );
            report.push(format!(
                "{{\"kernel\":\"lmhead_mma_argmax\",\"M\":{mm},\"GBps\":{gbps:.1},\"pct\":{:.1},\"us\":{:.1},\"agree\":{agree}}}",
                100.0 * gbps / peak,
                t * 1e6
            ));
        }
    }
    drop(pool2);

    // ---------------- 3. lm_head + argmax (N = 248320, K = 2048: 1.02 GB, >> L2)
    let vocab: usize = 248_320;
    let wsz = vocab * k;
    let nblocks = (sms * 4) as usize;
    let rpb = ((vocab + nblocks - 1) / nblocks) as i32;
    let pv = s.alloc_zeros::<f32>(nblocks * 5)?;
    let pi = s.alloc_zeros::<i32>(nblocks * 5)?;
    let mut am = s.alloc_zeros::<i32>(5)?;
    let fred = g.f("argmax_reduce")?;
    let mut yref = s.alloc_zeros::<f32>(5 * vocab)?;
    for variant in ["lmhead_argmax_m", "lmhead2_argmax_m"] {
    for mm in 1..=5usize {
        let f = g.f(&format!("{variant}{mm}"))?;
        let (ni, ki, nb, mi) = (vocab as i32, k as i32, nblocks as i32, mm as i32);
        let launch = |c: usize, am: &mut CudaSlice<i32>| -> R<()> {
            let w = pool.slice(c * wsz..(c + 1) * wsz);
            let mut b = s.launch_builder(&f);
            b.arg(&w).arg(&xbuf).arg(&pv).arg(&pi).arg(&ni).arg(&ki).arg(&rpb);
            unsafe { b.launch(LaunchConfig { grid_dim: (nblocks as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (mm * k * 4) as u32 }) }?;
            let mut b2 = s.launch_builder(&fred);
            b2.arg(&pv).arg(&pi).arg(&nb).arg(&mi).arg(am);
            unsafe { b2.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 }) }?;
            Ok(())
        };
        let copies = (pool_elems / wsz).max(1); // 2 copies of 1.02 GB
        let t = g.time(30, |i| launch(i % copies, &mut am))?;
        let gbps = (wsz * 2) as f64 / t / 1e9;
        launch(0, &mut am)?;
        let got = s.memcpy_dtov(&am)?;
        {
            let w0 = pool.slice(0..wsz);
            let mut b = s.launch_builder(&fref);
            b.arg(&w0).arg(&xbuf).arg(&mut yref).arg(&mi).arg(&ni).arg(&ki);
            unsafe { b.launch(LaunchConfig::for_num_elems((mm * vocab) as u32)) }?;
        }
        let r = s.memcpy_dtov(&yref)?;
        let mut agree = 0;
        for row in 0..mm {
            // reference argmax over bf16-rounded fp64 logits, lowest index wins ties
            let mut bi = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for j in 0..vocab {
                let v = bf16_bits_to_f32(((r[row * vocab + j].to_bits() + 0x7fff + ((r[row * vocab + j].to_bits() >> 16) & 1)) >> 16) as u16);
                if v > bv {
                    bv = v;
                    bi = j;
                }
            }
            if bi as i32 == got[row] {
                agree += 1;
            }
        }
        println!(
            "{variant}{mm}: {gbps:7.0} GB/s ({:5.1}% of peak)  t={:7.1} us  argmax agrees with fp64 ref {agree}/{mm}",
            100.0 * gbps / peak,
            t * 1e6
        );
        report.push(format!(
            "{{\"kernel\":\"{variant}{mm}\",\"M\":{mm},\"GBps\":{gbps:.1},\"pct\":{:.1},\"us\":{:.1},\"agree\":{agree}}}",
            100.0 * gbps / peak,
            t * 1e6
        ));
    }
    }
    drop(yref);

    // ---------------- 4. weight-major MoE for one layer (256 experts: gate_up 1 GiB + down 0.5 GiB)
    let (h, inter, e, topk) = (2048usize, 512usize, 256usize, 8usize);
    let gu_sz = e * 2 * inter * h;
    let dw_sz = e * h * inter;
    let gu = pool.slice(0..gu_sz);
    let dw = pool.slice(gu_sz..gu_sz + dw_sz);
    let fcomb = g.f("moe_combine")?;
    let fref_moe = g.f("ref_moe")?;
    let mut rng: u64 = 0x9E3779B97F4A7C15;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for mm in 1..=5usize {
        // 32 different routings (rotated) so expert weights mostly come from DRAM
        let mut sets = vec![];
        for _ in 0..32 {
            let mut ids = vec![0i32; mm * topk];
            for r in 0..mm {
                let mut chosen: Vec<i32> = vec![];
                while chosen.len() < topk {
                    let c = (next() % e as u64) as i32;
                    if !chosen.contains(&c) {
                        chosen.push(c);
                    }
                }
                ids[r * topk..(r + 1) * topk].copy_from_slice(&chosen);
            }
            let w: Vec<f32> = (0..mm * topk).map(|i| 0.05 + 0.01 * (i % topk) as f32).collect();
            let mut uexp: Vec<i32> = vec![];
            let mut umask: Vec<u32> = vec![];
            for r in 0..mm {
                for t in 0..topk {
                    let x = ids[r * topk + t];
                    if let Some(p) = uexp.iter().position(|&u| u == x) {
                        umask[p] |= 1 << r;
                    } else {
                        uexp.push(x);
                        umask.push(1 << r);
                    }
                }
            }
            sets.push((s.memcpy_stod(&ids)?, s.memcpy_stod(&w)?, s.memcpy_stod(&uexp)?, s.memcpy_stod(&umask)?, uexp.len()));
        }
        let fgu = g.f(&format!("moe_gate_up_m{mm}"))?;
        let fdn = g.f(&format!("moe_down_m{mm}"))?;
        let hbuf = s.alloc_zeros::<u16>(mm * topk * mm * inter)?;
        let part = s.alloc_zeros::<f32>(mm * topk * h)?;
        let mut out = s.alloc_zeros::<f32>(mm * h)?;
        let (hi, ii, ti, mi) = (h as i32, inter as i32, topk as i32, mm as i32);
        let run = |si: usize, out: &mut CudaSlice<f32>| -> R<()> {
            let (ids, w, ue, um, nu) = &sets[si];
            let mut b = s.launch_builder(&fgu);
            b.arg(&gu).arg(&xbuf).arg(ue).arg(um).arg(&hbuf).arg(&hi).arg(&ii);
            unsafe { b.launch(LaunchConfig { grid_dim: (*nu as u32, (inter / 16) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: (mm * h * 4) as u32 }) }?;
            let mut b = s.launch_builder(&fdn);
            b.arg(&dw).arg(&hbuf).arg(ue).arg(um).arg(ids).arg(w).arg(&part).arg(&hi).arg(&ii).arg(&ti);
            unsafe { b.launch(LaunchConfig { grid_dim: (*nu as u32, (h / 32) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }?;
            let mut b = s.launch_builder(&fcomb);
            b.arg(&part).arg(out).arg(&mi).arg(&hi).arg(&ti);
            unsafe { b.launch(LaunchConfig::for_num_elems((mm * h) as u32)) }?;
            Ok(())
        };
        let t = g.time(64, |i| run(i % 32, &mut out))?;
        let avg_union = sets.iter().map(|x| x.4).sum::<usize>() as f64 / 32.0;
        let bytes = avg_union * ((2 * inter * h + h * inter) * 2) as f64;
        let gbps = bytes / t / 1e9;
        // correctness on set 0, columns 0..64, vs fp64 reference with the same bf16 rounding points
        run(0, &mut out)?;
        let fast = s.memcpy_dtov(&out)?;
        run(0, &mut out)?;
        let fast2 = s.memcpy_dtov(&out)?;
        let ochk = 64usize;
        let mut rbuf = s.alloc_zeros::<f32>(mm * ochk)?;
        {
            let (ids, w, _, _, _) = &sets[0];
            let oc = ochk as i32;
            let mut b = s.launch_builder(&fref_moe);
            b.arg(&gu).arg(&dw).arg(&xbuf).arg(ids).arg(w).arg(&mut rbuf).arg(&mi).arg(&hi).arg(&ii).arg(&ti).arg(&oc);
            unsafe { b.launch(LaunchConfig { grid_dim: (((mm * ochk) as u32 + 63) / 64, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 }) }?;
        }
        let r = s.memcpy_dtov(&rbuf)?;
        let mut maxd = 0f32;
        let mut scale = 1e-6f32;
        for row in 0..mm {
            for o in 0..ochk {
                maxd = maxd.max((fast[row * h + o] - r[row * ochk + o]).abs());
                scale = scale.max(r[row * ochk + o].abs());
            }
        }
        let det = fast == fast2;
        println!(
            "moe layer M={mm}: union {avg_union:5.1} experts  {gbps:7.0} GB/s ({:5.1}% of peak)  t={:7.1} us  rel_err={:.2e}  deterministic={det}",
            100.0 * gbps / peak,
            t * 1e6,
            maxd / scale
        );
        report.push(format!(
            "{{\"kernel\":\"moe_layer\",\"M\":{mm},\"union\":{avg_union:.1},\"GBps\":{gbps:.1},\"pct\":{:.1},\"us\":{:.1},\"rel_err\":{:.3e},\"det\":{det}}}",
            100.0 * gbps / peak,
            t * 1e6,
            maxd / scale
        ));
    }
    let _ = &g.ctx;
    std::fs::write(&out_path, format!("[\n{}\n]\n", report.join(",\n")))?;
    println!("wrote {out_path}");
    Ok(())
}
