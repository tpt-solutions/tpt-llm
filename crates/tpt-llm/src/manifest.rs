//! Run manifests: the arguments a training run was given and the result it produced.
//! `tpt-llm replay` reruns the arguments and checks the result matches.

use std::error::Error;
use std::io::Read;
use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

use crate::checkpoint::fnv1a64;

/// Schema tag written into every manifest.
pub const SCHEMA: &str = "tpt-llm-manifest/1";

/// What a finished training run produced. Compared exactly on replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    /// Optimiser steps run.
    pub steps: usize,
    /// Rollbacks triggered by divergence.
    pub rollbacks: usize,
    /// Bit pattern of the last training loss.
    pub final_train_bits: u32,
    /// Bit pattern of the last validation loss, if there was a validation split.
    pub final_val_bits: Option<u32>,
    /// FNV-1a 64 of the final parameters' bytes.
    pub params_fnv: u64,
    /// Checksum stored in the shard header.
    pub shard_checksum: u64,
    /// Fingerprint of the tokenizer file given to the run, or 0 when none was given.
    pub tokenizer_fnv: u64,
}

/// FNV-1a 64 over the little-endian bytes of a parameter vector.
pub fn params_fnv(params: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(params.len() * 4);
    for p in params {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    fnv1a64(&bytes)
}

/// The checksum stored in a shard header (bytes 40..48), read without mapping the file.
pub fn shard_checksum(path: &str) -> Result<u64, Box<dyn Error>> {
    let mut header = [0u8; tpt_llm_shard::HEADER_LEN];
    std::fs::File::open(path)?.read_exact(&mut header)?;
    Ok(u64::from_le_bytes(
        header[40..48].try_into().expect("8 bytes"),
    ))
}

/// The current git commit, or `unknown` outside a checkout.
fn git_commit() -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn hex(v: u64) -> String {
    format!("0x{v:016x}")
}

/// Writes a manifest for `args` (the expanded train arguments) and its `result`.
pub fn write(path: &Path, args: &[String], result: &Recorded) -> Result<(), Box<dyn Error>> {
    let doc = json!({
        "schema": SCHEMA,
        "tool_version": env!("CARGO_PKG_VERSION"),
        "git_commit": git_commit(),
        "args": args,
        "result": {
            "steps": result.steps,
            "rollbacks": result.rollbacks,
            "final_train_loss_bits": result.final_train_bits,
            "final_val_loss_bits": result.final_val_bits,
            "params_fnv": hex(result.params_fnv),
            "shard_checksum": hex(result.shard_checksum),
            "tokenizer_fnv": hex(result.tokenizer_fnv),
        }
    });
    std::fs::write(path, serde_json::to_string_pretty(&doc)? + "\n")?;
    Ok(())
}

fn parse_hex(v: &Value, field: &str) -> Result<u64, String> {
    let s = v.as_str().ok_or(format!("{field} is not a string"))?;
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|_| format!("{field} is not hex"))
}

fn as_u64(v: &Value, field: &str) -> Result<u64, String> {
    v.as_u64()
        .ok_or_else(|| format!("{field} is not an integer"))
}

/// Reads a manifest: the recorded arguments and result.
pub fn read(path: &Path) -> Result<(Vec<String>, Recorded), Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let doc: Value = serde_json::from_str(&text)?;
    let schema = doc.get("schema").and_then(Value::as_str);
    if schema != Some(SCHEMA) {
        return Err(format!("{}: not a {SCHEMA} manifest", path.display()).into());
    }
    let args = doc
        .get("args")
        .and_then(Value::as_array)
        .ok_or("manifest has no args")?
        .iter()
        .map(|a| {
            a.as_str()
                .map(str::to_string)
                .ok_or("manifest arg is not a string")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let r = doc.get("result").ok_or("manifest has no result")?;
    let val = match r.get("final_val_loss_bits") {
        Some(Value::Null) | None => None,
        Some(v) => Some(as_u64(v, "final_val_loss_bits")? as u32),
    };
    let rec = Recorded {
        steps: as_u64(&r["steps"], "steps")? as usize,
        rollbacks: as_u64(&r["rollbacks"], "rollbacks")? as usize,
        final_train_bits: as_u64(&r["final_train_loss_bits"], "final_train_loss_bits")? as u32,
        final_val_bits: val,
        params_fnv: parse_hex(&r["params_fnv"], "params_fnv")?,
        shard_checksum: parse_hex(&r["shard_checksum"], "shard_checksum")?,
        // Manifests written before tokenizer fingerprints existed record none.
        tokenizer_fnv: match r.get("tokenizer_fnv") {
            Some(v) => parse_hex(v, "tokenizer_fnv")?,
            None => 0,
        },
    };
    Ok((args, rec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trips() {
        let path =
            std::env::temp_dir().join(format!("tpt-llm-manifest-{}.json", std::process::id()));
        let args = vec!["s.tpts".to_string(), "--steps".to_string(), "3".to_string()];
        let rec = Recorded {
            steps: 3,
            rollbacks: 1,
            final_train_bits: 1.5f32.to_bits(),
            final_val_bits: None,
            params_fnv: 0xdead_beef,
            shard_checksum: 0x1234,
            tokenizer_fnv: 0x5678,
        };
        write(&path, &args, &rec).unwrap();
        let (back_args, back) = read(&path).unwrap();
        assert_eq!(back_args, args);
        assert_eq!(back, rec);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_other_json() {
        let path =
            std::env::temp_dir().join(format!("tpt-llm-notmanifest-{}.json", std::process::id()));
        std::fs::write(&path, "{\"schema\": \"other\"}").unwrap();
        assert!(read(&path).is_err());
        let _ = std::fs::remove_file(path);
    }
}
