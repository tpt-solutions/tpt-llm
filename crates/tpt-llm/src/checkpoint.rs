//! Checkpoints for `TinyLm` training: weights, AdamW state and progress in one file.
//!
//! Layout (version 1, little-endian):
//!
//! | Field | Size | Meaning |
//! |---|---|---|
//! | magic | 8 | `TPTCKPT1` |
//! | version | 4 | `1` |
//! | arch | 1 | 0 transformer, 1 mamba, 2 rwkv |
//! | shape | 7 × 8 | vocab, dim, heads, hidden, state, layers, ctx |
//! | steps done | 8 | optimiser steps completed |
//! | shard checksum | 8 | FNV-1a checksum from the shard header (0 if unknown) |
//! | tokenizer fingerprint | 8 | FNV-1a of the tokenizer file (0 if none was given) |
//! | lr | 4 | learning rate in use when saved (f32) |
//! | adam steps | 8 | AdamW step count |
//! | params | 8 + 4n | length, then the flat parameter vector |
//! | first moments | 8 + 4n | length, then values (0 before the first step) |
//! | second moments | 8 + 4n | length, then values |
//! | checksum | 8 | FNV-1a 64 over every byte above |

use std::error::Error;
use std::path::Path;

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
use tpt_llm_opt::AdamWState;

const MAGIC: &[u8; 8] = b"TPTCKPT1";
const VERSION: u32 = 2;

/// Facts that tie a checkpoint to the shard and tokenizer it was trained with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Provenance {
    /// Checksum stored in the shard header.
    pub shard_checksum: u64,
    /// Fingerprint of the tokenizer file, or 0 when no tokenizer was given.
    pub tokenizer_fnv: u64,
}

/// Everything needed to continue a training run exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// The shard and tokenizer this run used.
    pub provenance: Provenance,
    /// Model shape.
    pub config: LmConfig,
    /// Context length the model was trained with.
    pub ctx: usize,
    /// Optimiser steps completed.
    pub steps_done: u64,
    /// Learning rate in use when the checkpoint was taken.
    pub lr: f32,
    /// AdamW moments and step count.
    pub adam: AdamWState,
    /// Flat parameter vector.
    pub params: Vec<f32>,
}

/// Incremental FNV-1a, 64-bit.
#[derive(Clone, Copy, Debug)]
pub struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    /// Adds `bytes` to the hash.
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// The hash of everything added so far.
    pub fn finish(self) -> u64 {
        self.0
    }
}

/// FNV-1a, 64-bit.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = Fnv::default();
    h.update(bytes);
    h.finish()
}

/// FNV-1a of a file's contents, read in chunks, so large corpora are not loaded whole.
/// Returns the length in bytes and the hash.
pub fn file_fnv(path: &Path) -> std::io::Result<(u64, u64)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut h = Fnv::default();
    let mut len = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        len += n as u64;
    }
    Ok((len, h.finish()))
}

fn arch_code(arch: Arch) -> u8 {
    match arch {
        Arch::Transformer => 0,
        Arch::Mamba => 1,
        Arch::Rwkv => 2,
    }
}

fn arch_from_code(code: u8) -> Result<Arch, String> {
    match code {
        0 => Ok(Arch::Transformer),
        1 => Ok(Arch::Mamba),
        2 => Ok(Arch::Rwkv),
        other => Err(format!("unknown architecture code {other}")),
    }
}

impl Checkpoint {
    /// Snapshot of a model, its optimiser state and progress.
    pub fn capture(
        model: &TinyLm,
        adam: AdamWState,
        ctx: usize,
        steps_done: u64,
        lr: f32,
        provenance: Provenance,
    ) -> Self {
        Checkpoint {
            provenance,
            config: model.config(),
            ctx,
            steps_done,
            lr,
            adam,
            params: model.params().to_vec(),
        }
    }

    /// Rebuilds the model. Fails if the stored shape and parameters disagree.
    pub fn model(&self) -> Result<TinyLm, String> {
        TinyLm::from_params(self.config, self.params.clone())
    }

    /// Serialises the checkpoint.
    pub fn encode(&self) -> Vec<u8> {
        let c = &self.config;
        let mut out = Vec::with_capacity(4 * self.params.len() * 3 + 128);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.push(arch_code(c.arch));
        for v in [
            c.vocab, c.dim, c.heads, c.hidden, c.state, c.layers, self.ctx,
        ] {
            out.extend_from_slice(&(v as u64).to_le_bytes());
        }
        out.extend_from_slice(&self.steps_done.to_le_bytes());
        out.extend_from_slice(&self.provenance.shard_checksum.to_le_bytes());
        out.extend_from_slice(&self.provenance.tokenizer_fnv.to_le_bytes());
        out.extend_from_slice(&self.lr.to_le_bytes());
        out.extend_from_slice(&self.adam.steps.to_le_bytes());
        for values in [&self.params, &self.adam.m, &self.adam.v] {
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values.iter() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let sum = fnv1a64(&out);
        out.extend_from_slice(&sum.to_le_bytes());
        out
    }

    /// Parses and validates a checkpoint. Corruption is reported as a checksum error.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 + 4 + 1 + 7 * 8 + 8 + 8 + 8 + 4 + 8 + 8 {
            return Err("checkpoint is truncated".into());
        }
        let (body, tail) = bytes.split_at(bytes.len() - 8);
        let stored = u64::from_le_bytes(tail.try_into().expect("8 bytes"));
        if fnv1a64(body) != stored {
            return Err("checkpoint checksum mismatch: the file is corrupt".into());
        }
        let mut r = Reader {
            bytes: body,
            pos: 0,
        };
        if r.take(8)? != MAGIC {
            return Err("not a tpt-llm checkpoint".into());
        }
        let version = u32::from_le_bytes(r.take(4)?.try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(format!(
                "checkpoint format version {version} is not supported (this tool reads version {VERSION}); train again to get a current checkpoint"
            ));
        }
        let arch = arch_from_code(r.take(1)?[0])?;
        let mut shape = [0usize; 7];
        for slot in shape.iter_mut() {
            *slot = r.u64()? as usize;
        }
        let [vocab, dim, heads, hidden, state, layers, ctx] = shape;
        let config = LmConfig {
            vocab,
            dim,
            heads,
            hidden,
            state,
            layers,
            arch,
        };
        let steps_done = r.u64()?;
        let provenance = Provenance {
            shard_checksum: r.u64()?,
            tokenizer_fnv: r.u64()?,
        };
        let lr = f32::from_le_bytes(r.take(4)?.try_into().expect("4 bytes"));
        let adam_steps = r.u64()?;
        let params = r.f32_vec()?;
        let m = r.f32_vec()?;
        let v = r.f32_vec()?;
        if r.pos != body.len() {
            return Err("checkpoint has trailing data".into());
        }
        Ok(Checkpoint {
            provenance,
            config,
            ctx,
            steps_done,
            lr,
            adam: AdamWState {
                steps: adam_steps,
                m,
                v,
            },
            params,
        })
    }

    /// Writes the checkpoint atomically: a temporary file is written, then renamed over `path`.
    pub fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        std::fs::write(&tmp, self.encode())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Reads and validates a checkpoint file.
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let bytes = std::fs::read(path)?;
        Ok(Self::decode(&bytes).map_err(|e| format!("{}: {e}", path.display()))?)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len());
        let end = end.ok_or("checkpoint is truncated")?;
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u64()? as usize;
        let raw = self.take(n.checked_mul(4).ok_or("checkpoint length overflow")?)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Checkpoint {
        let config = LmConfig {
            vocab: 5,
            dim: 4,
            heads: 2,
            hidden: 6,
            state: 1,
            layers: 1,
            arch: Arch::Transformer,
        };
        let model = TinyLm::new(config, 7);
        let adam = AdamWState {
            steps: 3,
            m: vec![0.5; model.num_params()],
            v: vec![0.25; model.num_params()],
        };
        Checkpoint::capture(&model, adam, 8, 3, 0.01, Provenance::default())
    }

    #[test]
    fn round_trips_exactly() {
        let ck = sample();
        let back = Checkpoint::decode(&ck.encode()).unwrap();
        assert_eq!(back, ck);
    }

    #[test]
    fn detects_corruption() {
        let mut bytes = sample().encode();
        bytes[60] ^= 0x10;
        let err = Checkpoint::decode(&bytes).unwrap_err();
        assert!(err.contains("checksum"), "{err}");
    }

    #[test]
    fn a_crafted_shape_is_refused_without_allocating() {
        // A valid checksum does not make the contents trustworthy: a file can carry any
        // shape. The model must refuse it instead of building a huge parameter layout.
        let mut ck = sample();
        ck.config.layers = 1 << 40;
        let bytes = ck.encode();
        let back = Checkpoint::decode(&bytes).unwrap();
        assert!(back.model().is_err());
    }

    #[test]
    fn rejects_truncation_and_foreign_files() {
        let bytes = sample().encode();
        assert!(Checkpoint::decode(&bytes[..bytes.len() - 9]).is_err());
        assert!(Checkpoint::decode(b"not a checkpoint at all, really, no").is_err());
    }
}
