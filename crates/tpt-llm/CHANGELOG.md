# Changelog

All notable changes to the `tpt-llm` CLI are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `shard build`, `data dedup`, `scale simulate`, `token train` and `token encode` subcommands.
- Text model format for tokenizers, used by `token train` and `token encode`.
- Heterogeneous cluster simulation options for `scale simulate`.
- `train` subcommand on shards: `--arch mlp` (default, `BigramMlp`), with AdamW.
- `train --arch transformer|mamba|rwkv` trains `TinyLm`; `--layers`, `--state` and `--batch` configure it.
- `train` holds out a validation fraction (`--val-frac`, default 0.1) and reports validation loss and perplexity.
- `--gpu` runs the training matmuls on the GPU (features `gpu` and `cuda`), falling back to the CPU on error.
