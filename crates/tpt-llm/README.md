# tpt-llm

Command-line orchestrator for [tpt-llm](../../README.md). It builds token shards, deduplicates them, trains small language models, learns tokenizers, and runs the simulated cluster.

Part of the tpt-llm workspace. Status: early. Binary name: `tpt-llm`. Not yet published to crates.io.

## Subcommands

| Command | Purpose |
|---|---|
| `shard build <input.txt> <out.tpts> [--vocab N]` | BPE-tokenise one document per line into a shard. |
| `data dedup <shard.tpts> [--minhash]` | Report what exact (and optionally near-) deduplication keeps. |
| `scale simulate [--world N] [--quorum Q] [--steps S] [--drop STEP:RANK]...` | Run the simulated data-parallel cluster. |
| `token train <corpus.txt> <model.txt> [--kind bpe\|unigram] [--vocab N]` | Learn a tokenizer. |
| `token encode <model.txt> <text.txt>` | Print the token IDs for a text file. |
| `train <shard.tpts> [options]` | Train with AdamW on a shard and report validation loss and perplexity. |

`train` options:

| Option | Default | Meaning |
|---|---|---|
| `--arch mlp\|transformer\|mamba\|rwkv` | `mlp` | `mlp` is `BigramMlp`; the others are `TinyLm` with the named block. |
| `--steps N` | | Number of optimizer steps. |
| `--dim`, `--hidden`, `--heads`, `--ctx`, `--layers` | | Model shape for `transformer`, `mamba` and `rwkv`. |
| `--state S` | | State size for `mamba`. |
| `--batch B` | `1` | Sequences per step; the gradient is averaged over them. |
| `--val-frac F` | `0.1` | Fraction of the shard held out for validation. |
| `--lr X`, `--seed S` | | Learning rate and random seed. |
| `--gpu` | off | Run the training matmuls on the GPU. Needs the `gpu` or `cuda` feature; falls back to the CPU on error. |

## Examples

Build a shard, deduplicate it, and train a small transformer:

```sh
cargo run -p tpt-llm --release -- shard build corpus.txt corpus.tpts --vocab 2048
cargo run -p tpt-llm --release -- data dedup corpus.tpts --minhash
cargo run -p tpt-llm --release -- train corpus.tpts --arch transformer \
  --dim 320 --hidden 1280 --heads 4 --layers 6 --ctx 128 --batch 4 --steps 1000
```

That configuration has 7,714,432 parameters with a vocabulary of 2048. Scale targets and the corpus used are in [BENCHMARKS.md](../../BENCHMARKS.md). A CPU run takes roughly 0.5 s per 128-token sequence in release mode, so a full run needs `--gpu` or a long CPU job.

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
