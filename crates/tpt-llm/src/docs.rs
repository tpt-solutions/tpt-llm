//! Reading corpora without loading them whole: plain text (one document per line) or
//! JSON Lines, from one file or from every matching file in a directory.

use std::error::Error;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// How documents are stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Format {
    /// One document per line; `.txt` files in a directory.
    Lines,
    /// One JSON object per line; `.jsonl` files in a directory. The text is in `field`.
    Jsonl {
        /// Name of the string field holding the document.
        field: String,
    },
}

impl Format {
    /// Parses a `--format` value (`lines` or `jsonl`) and the `--field` name.
    pub fn parse(name: &str, field: &str) -> Result<Self, String> {
        match name {
            "lines" => Ok(Format::Lines),
            "jsonl" => Ok(Format::Jsonl {
                field: field.to_string(),
            }),
            other => Err(format!("unknown --format {other}; use lines or jsonl")),
        }
    }

    fn extension(&self) -> &'static str {
        match self {
            Format::Lines => "txt",
            Format::Jsonl { .. } => "jsonl",
        }
    }
}

pub(crate) fn input_files(path: &Path, format: &Format) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        let p = entry?.path();
        if p.extension().and_then(|e| e.to_str()) == Some(format.extension()) {
            files.push(p);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no .{} files in {}", format.extension(), path.display()).into());
    }
    Ok(files)
}

/// Calls `f` for each non-empty document, in order, until `f` returns `false`.
/// Returns the number of documents passed to `f`.
pub fn for_each_doc(
    path: &Path,
    format: &Format,
    mut f: impl FnMut(&str) -> Result<bool, Box<dyn Error>>,
) -> Result<usize, Box<dyn Error>> {
    let mut count = 0;
    for file in input_files(path, format)? {
        let reader = BufReader::new(File::open(&file)?);
        for (n, line) in reader.lines().enumerate() {
            let line = line?;
            let doc = match format {
                Format::Lines => line,
                Format::Jsonl { field } => {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| format!("{}:{}: invalid JSON: {e}", file.display(), n + 1))?;
                    match value.get(field).and_then(|v| v.as_str()) {
                        Some(s) => s.to_string(),
                        None => {
                            return Err(format!(
                                "{}:{}: no string field \"{field}\"",
                                file.display(),
                                n + 1
                            )
                            .into())
                        }
                    }
                }
            };
            if doc.is_empty() {
                continue;
            }
            count += 1;
            if !f(&doc)? {
                return Ok(count);
            }
        }
    }
    Ok(count)
}

/// The first `limit` documents, for training a tokenizer on a sample.
pub fn sample(path: &Path, format: &Format, limit: usize) -> Result<Vec<String>, Box<dyn Error>> {
    let mut out = Vec::new();
    if limit == 0 {
        return Ok(out);
    }
    for_each_doc(path, format, |d| {
        out.push(d.to_string());
        Ok(out.len() < limit)
    })?;
    Ok(out)
}
