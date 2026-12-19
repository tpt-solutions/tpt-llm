# tpt-llm

Pure-Rust, zero-copy, verification-first orchestration for LLM pretraining, fine-tuning and inference. Part of TPT Solutions. See `spec.txt` for the design and `TODO.md` for progress.

Status: early. Core traits, optimizers, tokenizers, the shard format, a data pipeline, a transformer block and a simulated cluster work and are tested. Not done: transformer/Mamba/RWKV training (needs autodiff), crucible lowering beyond one block, real networking. `train` covers a small MLP only. See `TODO.md`.

## Crates
| Crate | Purpose |
|---|---|
| tpt-llm | CLI orchestrator |
| tpt-llm-core | no_std traits |
| tpt-llm-data | zero-copy data pipeline |
| tpt-llm-shard | flat mmap-able token shard format |
| tpt-llm-token | streaming tokenizers |
| tpt-llm-model | shape-checked architectures |
| tpt-llm-opt | verified optimizers |
| tpt-llm-scale | decentralized 3D parallelism |
| tpt-llm-rt | no_std runtime abstraction |

## Licence
Dual-licensed under MIT or Apache-2.0, at your option. Copyright TPT Solutions. Dependencies must be available under MIT (no Apache-only); enforced by `cargo deny`.
