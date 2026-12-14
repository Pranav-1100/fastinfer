//! Minimal, dependency-light safetensors reader: parses the JSON header and exposes each tensor as a byte slice of a
//! memory-mapped shard (no copies). Validates offsets, dtype sizes and shapes so a corrupt/partial download fails loudly.
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType { BF16, F32, F16, I64, I32, U8 }

impl DType {
    fn parse(s: &str) -> Result<Self, String> {
        Ok(match s {
            "BF16" => DType::BF16, "F32" => DType::F32, "F16" => DType::F16, "I64" => DType::I64,
            "I32" => DType::I32, "U8" => DType::U8, o => return Err(format!("unsupported dtype {o}")),
        })
    }
    pub fn size(self) -> usize {
        match self { DType::BF16 | DType::F16 => 2, DType::F32 | DType::I32 => 4, DType::I64 => 8, DType::U8 => 1 }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub start: usize, // absolute byte offset in the shard file
    pub len: usize,
}

pub struct Checkpoint {
    pub dir: PathBuf,
    pub shards: Vec<Mmap>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

fn parse_header(buf: &[u8], shard: usize, out: &mut BTreeMap<String, TensorInfo>) -> Result<(), String> {
    if buf.len() < 8 { return Err("file too small".into()); }
    let n = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
    if 8 + n > buf.len() || n > 100 << 20 { return Err(format!("bad header length {n}")); }
    let v: serde_json::Value = serde_json::from_slice(&buf[8..8 + n]).map_err(|e| e.to_string())?;
    let obj = v.as_object().ok_or("header is not an object")?;
    let data_start = 8 + n;
    for (name, t) in obj {
        if name == "__metadata__" { continue; }
        let dtype = DType::parse(t["dtype"].as_str().ok_or("dtype")?)?;
        let shape: Vec<usize> = t["shape"].as_array().ok_or("shape")?.iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or("shape elem")).collect::<Result<_, _>>()?;
        let offs = t["data_offsets"].as_array().ok_or("data_offsets")?;
        let (a, b) = (offs[0].as_u64().ok_or("off")? as usize, offs[1].as_u64().ok_or("off")? as usize);
        let len = b.checked_sub(a).ok_or("negative length")?;
        let want = shape.iter().product::<usize>() * dtype.size();
        if len != want { return Err(format!("{name}: {len} bytes but shape needs {want}")); }
        if data_start + b > buf.len() { return Err(format!("{name}: data beyond end of file (truncated shard?)")); }
        out.insert(name.clone(), TensorInfo { name: name.clone(), dtype, shape, shard, start: data_start + a, len });
    }
    Ok(())
}

impl Checkpoint {
    /// Open every *.safetensors file in `dir` (sorted), mmap them, and index all tensors.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
        files.sort();
        if files.is_empty() { return Err(format!("no .safetensors in {}", dir.display())); }
        let mut shards = vec![];
        let mut tensors = BTreeMap::new();
        for (i, f) in files.iter().enumerate() {
            let file = File::open(f).map_err(|e| format!("{}: {e}", f.display()))?;
            let m = unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?;
            parse_header(&m, i, &mut tensors).map_err(|e| format!("{}: {e}", f.display()))?;
            shards.push(m);
        }
        Ok(Checkpoint { dir, shards, tensors })
    }
    pub fn get(&self, name: &str) -> Result<(&TensorInfo, &[u8]), String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok((t, &self.shards[t.shard][t.start..t.start + t.len]))
    }
    pub fn total_bytes(&self, filter: impl Fn(&str) -> bool) -> usize {
        self.tensors.values().filter(|t| filter(&t.name)).map(|t| t.len).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn write_st(path: &Path, entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut data = vec![];
        for (name, dt, shape, bytes) in entries {
            let a = data.len();
            data.extend_from_slice(bytes);
            hdr.insert(name.to_string(), serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [a, data.len()]}));
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }
    #[test]
    fn roundtrip_and_validation() {
        let dir = std::env::temp_dir().join(format!("fi_st_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let w: Vec<u8> = (0..12u16).flat_map(|v| v.to_le_bytes()).collect();
        write_st(&dir.join("a.safetensors"), &[("x.weight", "BF16", vec![3, 4], w.clone())]);
        write_st(&dir.join("b.safetensors"), &[("y.bias", "F32", vec![2], vec![0u8; 8])]);
        let ck = Checkpoint::open(&dir).unwrap();
        let (t, bytes) = ck.get("x.weight").unwrap();
        assert_eq!(t.shape, vec![3, 4]);
        assert_eq!(bytes, &w[..]);
        assert_eq!(ck.get("y.bias").unwrap().0.shard, 1);
        assert_eq!(ck.total_bytes(|_| true), 24 + 8);
        // shape/byte mismatch must be rejected
        write_st(&dir.join("c.safetensors"), &[("bad", "BF16", vec![5], vec![0u8; 8])]);
        assert!(Checkpoint::open(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
