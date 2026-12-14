//! cargo run --release -p fi-engine --example audit -- <checkpoint_dir>
fn main() {
    let dir = std::env::args().nth(1).expect("checkpoint dir");
    let t = std::time::Instant::now();
    let ck = fi_engine::st::Checkpoint::open(&dir).unwrap_or_else(|e| panic!("open: {e}"));
    println!("indexed {} tensors in {} shards in {:.2?}", ck.tensors.len(), ck.shards.len(), t.elapsed());
    match fi_engine::qwen4::audit(&ck) {
        Ok(s) => print!("{s}"),
        Err(e) => { eprintln!("AUDIT FAILED: {e}"); std::process::exit(1) }
    }
}
