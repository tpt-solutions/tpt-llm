//! `tpt-llm init <dir>`: a starter project. It writes a training config, a README with the
//! steps in order, and the folders the config writes into.

use std::path::Path;

use crate::{ok, split_flags, usage_error, CliResult};

const CONFIG: &str = r#"# tpt-llm training config. Paths are relative to the directory you run tpt-llm from.
# Each key is a train flag without its leading dashes. Flags on the command line override it.
shard = "data/corpus.tpts"
arch = "transformer"
dim = 128
hidden = 256
heads = 4
layers = 4
ctx = 128
batch = 8
steps = 2000
lr = 0.003
seed = 1
val_frac = 0.1
checkpoint = "checkpoints/run.ckpt"
checkpoint_every = 200
metrics = "checkpoints/run-metrics.csv"
manifest = "checkpoints/run.json"
"#;

const README: &str = r#"# tpt-llm project

A starter project for training a small language model with tpt-llm.

## Steps

1. Put your text in `data/corpus.txt`, one paragraph per line. Other formats: see
   `tpt-llm help` (`--format jsonl --field NAME`).

2. Build a shard and a tokenizer from it:

       tpt-llm shard build data/corpus.txt data/corpus.tpts --vocab 2048 --license "your licence"

   This also writes `data/corpus.tok` (the tokenizer) and `data/corpus.tpts.card.json`
   (where the shard came from, with file hashes).

3. Optionally remove near-duplicate paragraphs:

       tpt-llm data dedup data/corpus.tpts --minhash --out data/unique.tpts

   Then point `shard` in `tpt-llm.toml` at `data/unique.tpts`.

4. Check the run before you start it:

       tpt-llm estimate data/corpus.tpts --arch transformer --dim 128 --hidden 256 --heads 4 --layers 4 --ctx 128 --batch 8 --steps 2000

5. Train:

       tpt-llm train --config tpt-llm.toml --tokenizer data/corpus.tok

6. Look at the run and sample from it:

       tpt-llm report checkpoints/run-metrics.csv --out checkpoints/run.html
       tpt-llm generate checkpoints/run.ckpt --tokenizer data/corpus.tok --prompt "The" --tokens 80

7. Check the record of the run:

       tpt-llm verify checkpoints/run.json

   `tpt-llm replay checkpoints/run.json` reruns training and compares every result bit for bit.

## Resuming

If training stops, run the same command with `--resume checkpoints/run.ckpt` added. A
checkpoint refuses a different shard unless you pass `--force-shard`.
"#;

const GITIGNORE: &str = "target/\ncheckpoints/\ndata/*.tpts\ndata/*.tok\ndata/*.card.json\n";

/// `tpt-llm init <dir>`: refuses a directory that already has files in it.
pub fn init(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [dir] = pos[..] else {
        return usage_error("init needs <dir>");
    };
    let root = Path::new(dir);
    if root.exists() && root.read_dir()?.next().is_some() {
        return usage_error(&format!("{dir} exists and is not empty"));
    }
    std::fs::create_dir_all(root.join("data"))?;
    std::fs::create_dir_all(root.join("checkpoints"))?;
    std::fs::write(root.join("tpt-llm.toml"), CONFIG)?;
    std::fs::write(root.join("README.md"), README)?;
    std::fs::write(root.join(".gitignore"), GITIGNORE)?;
    std::fs::write(root.join("data").join(".gitkeep"), "")?;
    std::fs::write(root.join("checkpoints").join(".gitkeep"), "")?;
    ok(format!(
        "created {dir}: tpt-llm.toml, README.md, data/, checkpoints/\nnext: put your text in {dir}/data/corpus.txt and follow {dir}/README.md\n"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parses_as_train_options() {
        let table: toml::Table = CONFIG.parse().expect("the starter config is valid TOML");
        for key in [
            "shard",
            "arch",
            "steps",
            "checkpoint",
            "metrics",
            "manifest",
        ] {
            assert!(table.contains_key(key), "missing {key}");
        }
    }
}
