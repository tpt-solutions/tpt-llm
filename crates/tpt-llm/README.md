# tpt-llm

Command-line tool for [tpt-llm](../../README.md). It builds token shards, deduplicates them, trains small language models with checkpoints, samples text, checks gradients, replays runs, learns tokenizers, and runs the simulated cluster.

Part of the tpt-llm workspace. Status: early. Binary name: `tpt-llm`. Not yet published to crates.io (see the publishing note in [TODO.md](../../TODO.md)).

## Quick start

From the repository root:

```sh
bash examples/quickstart.sh          # Linux, macOS, Git Bash
powershell -File examples/quickstart.ps1   # Windows
```

The quickstart builds a shard from `examples/data/sample.txt`, deduplicates it, trains from a config file, samples text, and replays the run. See [examples/README.md](../../examples/README.md) for what each step prints.

## Subcommands

| Command | Purpose |
|---|---|
| `shard build <input> <out.tpts> [--vocab N] [--tokenizer model.txt] [--format lines\|jsonl] [--field NAME] [--sample-docs N]` | Train a BPE tokenizer on a sample of the input, then stream every document through it into a shard. Saves the tokenizer to `<out>.tok` unless `--tokenizer` names another file. The input is one file, or a directory of `.txt` (lines) or `.jsonl` files. |
| `data dedup <shard.tpts> [--minhash] [--out deduped.tpts] [--show N] [--tokenizer model.txt]` | Report what exact (and optionally near-) deduplication keeps. `--out` writes the kept documents as a new shard. `--show N` prints N removed documents, as text when a tokenizer is given. |
| `token train <corpus> <model.txt> [--kind bpe\|unigram] [--vocab N] [--format ...] [--sample-docs N]` | Learn a tokenizer from a sample of the corpus. |
| `token encode <model.txt> <text.txt>` | Print the token IDs for a text file. |
| `token decode <model.txt> <ids...>` | Print the text for token IDs, space or comma separated. |
| `train [<shard.tpts>] [options]` | Train with AdamW and report validation loss and perplexity. See the options below. |
| `generate <checkpoint> --tokenizer model.txt --prompt TEXT [--tokens N] [--temperature T] [--top-k K] [--seed S]` | Sample text from a checkpoint. Temperature 0 is greedy. |
| `check-grad [--arch A] [--dim D] ... [--samples N]` | Compare the autodiff gradient with finite differences on a random sequence for a model shape, so you can check your own configuration. Exit status 1 if the error is above tolerance. |
| `replay <manifest.json>` | Rerun the training a manifest describes and check the result matches bit for bit. |
| `verify <manifest.json>` | Check a recorded run against the files on disk (shard checksum, shard body, tokenizer fingerprint) without retraining. Exit status 1 on any failure. |
| `shard info <shard.tpts>` | Print the documents, tokens, dtype and checksum of a shard, and check the checksum. |
| `estimate [<shard.tpts>] [--vocab N] [model and run flags]` | Predict the parameter count, memory and run time of a `train` run before starting it. The time model is calibrated on one CPU, so measure a short run to calibrate on yours. |
| `report <metrics.csv> --out run.html` | Write one self-contained HTML page for a run: loss and validation curves, gradient norm, and where rollbacks happened. |
| `init <dir>` | Create a starter project: a training config, a README with the steps, and the data and checkpoint folders. |
| `--version` | Print the tool version. Run manifests record it too. |
| `scale simulate [--world N] [--quorum Q] [--steps S] [--drop STEP:RANK]...` | Run the simulated data-parallel cluster. |

## `train` options

`train` reads its options from the command line, from a config file with `--config run.toml`, or both. A config file's keys are flag names without the leading dashes (`val_frac = 0.2` is `--val-frac 0.2`), and `shard` names the input. Flags given on the command line override the file.

| Option | Default | Meaning |
|---|---|---|
| `--config FILE` | | Read options from a TOML file. |
| `--arch mlp\|transformer\|mamba\|rwkv` | `mlp` | `mlp` is `BigramMlp` (no context window); the others are `TinyLm` with the named block. |
| `--steps N` | `300` | Optimiser steps, at least 1. |
| `--dim` | `16` | Model width. Used by every architecture. |
| `--hidden`, `--heads` | `32`, `2` | MLP width and attention heads: `transformer` only (`--hidden` also for `mlp`). |
| `--ctx`, `--layers` | `32`, `1` | Context length and block count: `transformer`, `mamba`, `rwkv`. |
| `--state S` | `4` | State size: `mamba` only. |
| `--batch B` | `1` | Windows per step; the gradient is averaged over them. |
| `--val-frac F` | `0.1` | Fraction of documents held out for validation. |
| `--lr X`, `--seed S` | `0.01`, `1` | Learning rate and random seed. |
| `--gpu` | off | Run the training matmuls on the GPU. Needs a build with `--features gpu`. Falls back to the CPU on error. |
| `--checkpoint FILE` | | Write a checkpoint here at each `--checkpoint-every` interval and at the end. |
| `--checkpoint-every N` | `100` | Steps between checkpoints. |
| `--resume FILE` | | Continue from a checkpoint. The model shape comes from the checkpoint; explicit shape flags must agree with it. The run is then exactly the run that would have happened without stopping. |
| `--metrics FILE.csv` | | Per-step loss, validation loss, learning rate and gradient norm, written at the end (also on divergence). |
| `--manifest FILE.json` | | Record the arguments and final result, for `replay`. |
| `--spike X`, `--max-rollbacks N` | `3.0`, `3` | Divergence detection and rollback limit (see below). |

Shape flags that the chosen `--arch` does not read are rejected with a usage error, rather than ignored.

### Training that survives instability

Each step's smoothed loss is compared with the lowest smoothed loss seen so far. A loss counts as a spike when it is both more than `--spike` times that baseline and at least one nat above it. A non-finite loss always counts. On a spike the run restores an earlier state, halves the learning rate, prints a `rollback:` line, and carries on. A second failure in a row goes back further. After `--max-rollbacks` rollbacks the run stops with an error, and its metrics file is still written.

### Checkpoints, resume and replay

A checkpoint holds the weights, the AdamW moments and the step count, with a checksum. Resuming from one reproduces the uninterrupted run exactly; this is tested.

A checkpoint also records the shard checksum it was trained on. Resuming on a different shard is refused unless `--force-shard` is given. Passing `--tokenizer` to `train` records a fingerprint of that tokenizer file in the checkpoint; `generate` refuses a different tokenizer, and a resumed run keeps the one it started with. Checkpoints written by earlier versions (format 1) cannot be read; train again.

A manifest records the arguments after config expansion, the tool version and git commit, the shard checksum, the tokenizer fingerprint, and the final loss and a hash of the weights. `replay` reruns those arguments and reports any field that differs. `verify` checks the same record against the files without retraining. It refuses runs that resumed from a checkpoint, because the start state is not in the manifest.

## Examples

Build a shard, deduplicate it, and train a transformer from a config file:

```sh
cargo run -p tpt-llm --release -- shard build corpus.txt corpus.tpts --vocab 2048
cargo run -p tpt-llm --release -- data dedup corpus.tpts --minhash --out corpus-unique.tpts
cargo run -p tpt-llm --release -- train --config examples/configs/transformer.toml corpus.tpts
```

The configuration `--dim 320 --hidden 1280 --heads 4 --layers 6 --ctx 128` has 8,699,008 parameters with a vocabulary of 2048 (the count `train` prints depends on the vocabulary the shard contains). Scale targets and the corpus used are in [BENCHMARKS.md](../../BENCHMARKS.md). A CPU run takes roughly 0.5 s per 128-token sequence in release mode, so a full run needs `--gpu` or a long CPU job.

Sample text from the checkpoint, using the tokenizer that `shard build` saved:

```sh
cargo run -p tpt-llm --release -- generate corpus.ckpt --tokenizer corpus.tok --prompt "The " --tokens 60
```

Check a gradient configuration before a long run:

```sh
cargo run -p tpt-llm --release -- check-grad --arch mamba --dim 16 --state 8 --ctx 12
```

Simulate a dropout:

```sh
cargo run -p tpt-llm --release -- scale simulate --world 4 --quorum 3 --steps 20 --drop 5:2
```

## Features

| Feature | Effect |
|---|---|
| `gpu` | Enables `--gpu` by pulling in `tpt-llm-gpu`. |
| `cuda` | Implies `gpu` and enables the CUDA path. Needs the upstream fixes described in [tpt-llm-gpu](../tpt-llm-gpu/README.md). |

## Related crates

This binary is the integration layer for every other crate in the workspace. See the [workspace README](../../README.md#crates) for the full list.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
