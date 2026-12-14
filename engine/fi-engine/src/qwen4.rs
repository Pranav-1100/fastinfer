//! Qwen4-35B-A3B tensor registry (names and shapes from docs/ARCH_QWEN4.md). Classifies every tensor so the loader can
//! decide placement: GPU (dense, experts, heads), host-pinned (n-gram table), or skip (vision when language-only).
use crate::st::{Checkpoint, DType};

pub const HIDDEN: usize = 2048;
pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const TOPK: usize = 8;
pub const MOE_I: usize = 512;
pub const VOCAB: usize = 248_320;
pub const HC: usize = 4; // hyper-connection streams

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place { Gpu, HostPinned, Skip }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role { RoutedExperts, Gdn, Qsa, HyperConn, Router, SharedExpert, Ple, NgramTable, Embed, LmHead, FinalNorm, Mtp, Vision, Other }

pub fn layer_type(i: usize) -> &'static str { if i % 4 == 3 { "qsa" } else { "gdn" } }

pub fn classify(name: &str) -> (Role, Place) {
    let r = if name.contains("visual") || name.contains("vision") { Role::Vision }
        else if name.starts_with("mtp") || name.contains(".mtp.") { Role::Mtp }
        else if name.contains("ngram_embedding") { Role::NgramTable }
        else if name.contains(".ple.") { Role::Ple }
        else if name.contains("embed_tokens") { Role::Embed }
        else if name.contains("lm_head") { Role::LmHead }
        else if name.contains(".experts.") { Role::RoutedExperts }
        else if name.contains("shared_expert") { Role::SharedExpert }
        else if name.contains("mlp.gate.") { Role::Router }
        else if name.contains("linear_attn") { Role::Gdn }
        else if name.contains("self_attn") { Role::Qsa }
        else if name.contains("hyper_connection") { Role::HyperConn }
        else if name.ends_with("language_model.norm.weight") { Role::FinalNorm }
        else { Role::Other };
    let p = match r { Role::Vision => Place::Skip, Role::NgramTable => Place::HostPinned, _ => Place::Gpu };
    (r, p)
}

/// Sanity-check a checkpoint against the expected Qwen4-35B-A3B geometry; returns a human-readable placement summary.
pub fn audit(ck: &Checkpoint) -> Result<String, String> {
    let mut by: std::collections::BTreeMap<(Role, Place), (usize, usize)> = Default::default();
    for t in ck.tensors.values() {
        if t.dtype != DType::BF16 && !matches!(t.dtype, DType::I64) {
            return Err(format!("{} is {:?}, strict BF16 engine expects BF16", t.name, t.dtype));
        }
        let e = by.entry(classify(&t.name)).or_default();
        e.0 += 1; e.1 += t.len;
    }
    for i in 0..LAYERS {
        let gu = format!("model.language_model.layers.{i}.mlp.experts.gate_up_proj");
        let (t, _) = ck.get(&gu)?;
        if t.shape != vec![EXPERTS, 2 * MOE_I, HIDDEN] { return Err(format!("{gu} shape {:?}", t.shape)); }
    }
    let (lm, _) = ck.get("lm_head.weight").or_else(|_| ck.get("model.lm_head.weight"))?;
    if lm.shape != vec![VOCAB, HIDDEN] { return Err(format!("lm_head shape {:?}", lm.shape)); }
    let mut s = String::new();
    let (mut gpu, mut host) = (0usize, 0usize);
    for ((r, p), (n, b)) in &by {
        s += &format!("{:?}/{:?}: {} tensors, {:.3} GB\n", r, p, n, *b as f64 / 1e9);
        match p { Place::Gpu => gpu += b, Place::HostPinned => host += b, _ => {} }
    }
    s += &format!("GPU total {:.2} GB, host-pinned {:.2} GB\n", gpu as f64 / 1e9, host as f64 / 1e9);
    Ok(s)
}
