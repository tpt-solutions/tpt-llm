# tpt-llm

Pure-Rust, zero-copy, verification-first orchestration for LLM pretraining, fine-tuning and inference. Part of TPT Solutions. See `spec.txt` for the design and `TODO.md` for progress.

## Who this is for

Use tpt-llm if you want to train a small language model from your own text and be able to
show exactly what was run: every shard, tokenizer and training run has a checksum, a run
record can be verified in seconds or replayed bit for bit, and each shard's card lists its
input files by hash together with the licence its builder declared. It is a good fit for research, teaching, and for teams that need an audit
trail more than raw throughput.

Look elsewhere if you need to fine-tune large models on GPUs today, or to serve a model to
users. tpt-llm trains small models on the CPU, with an optional CUDA matmul path that is
slower than the CPU at the sizes it has been measured on. For serving and large-model
fine-tuning, the mature options are [candle](https://github.com/huggingface/candle) and
[burn](https://github.com/tracel-ai/burn), or PyTorch.

## Quick start

```sh
bash examples/quickstart.sh             # Linux, macOS, Git Bash
powershell -File examples/quickstart.ps1   # Windows
```

This builds a shard from a sample corpus, deduplicates it, trains a small transformer from a config file, samples text, and replays the run. See [examples/README.md](examples/README.md) for the expected output and for training on a real corpus. New project? Run `tpt-llm init my-model` for a starter folder, or read the [cookbook](docs/cookbook.md) for recipes. The CLI's full reference is in [crates/tpt-llm/README.md](crates/tpt-llm/README.md). A [Dockerfile](Dockerfile) builds the CLI in a container.

Status: early. Core traits, optimizers, tokenizers, the shard format, a data pipeline and a simulated cluster are implemented and tested. `train` runs an MLP, or a transformer, Mamba or RWKV model on the CPU through the autodiff tape in `tpt-llm-grad`, with checkpoints, exact resume, rollback on divergence, and run manifests that `replay` can check. Not done: streaming ingest for training (the whole shard is loaded), networked cluster training, and GPU training at a useful scale. See [TODO.md](TODO.md).

## Crates
| Crate | Purpose |
|---|---|
| tpt-llm | CLI orchestrator |
| tpt-llm-core | no_std traits |
| tpt-llm-data | zero-copy data pipeline |
| tpt-llm-shard | flat mmap-able token shard format |
| tpt-llm-token | streaming tokenizers |
| tpt-llm-model | shape-checked architectures |
| tpt-llm-grad | reverse-mode autodiff and trainable LMs |
| tpt-llm-opt | verified optimizers |
| tpt-llm-scale | decentralized 3D parallelism (simulated) |
| tpt-llm-rt | no_std runtime abstraction |
| tpt-llm-gpu | optional GEMM on CUDA through tpt-gpu |

## Licence
Dual-licensed under MIT or Apache-2.0, at your option. Copyright TPT Solutions. Dependencies must be available under MIT (no Apache-only); enforced by `cargo deny`.
