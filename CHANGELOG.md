# Changelog
## Unreleased
- Initial workspace scaffold.
- tpt-llm-core: Matrix, Tensor, Module, Optimizer, ZeroCopyStream, StreamingTokenizer, DistributedContext, adapter traits.
- tpt-llm-rt: Clock, Rng (SplitMix64), ByteIo.
- tpt-llm-opt: AdamW, Lion, Sophia, Muon; bf16 rounding.
- tpt-llm-token: BPE (train/encode/decode), Unigram (Viterbi), SentencePiece model loading.
- tpt-llm-model: Linear, RMSNorm, causal attention, GELU MLP, transformer block, CPU matmul backend, compile-fail tests.
- tpt-llm-shard: version 1 format, writer, reader, mmap, checksum, mutation fuzz test.
- tpt-llm-data: shuffled zero-copy stream, exact dedup, MinHash/LSH dedup.
- tpt-llm-scale: simulated cluster with quorum, data/tensor/pipeline parallel, fault injection.
- tpt-llm CLI: shard build, data dedup, scale simulate.
- deny.toml: dropped unmatched license allowances; checks all optional features; documented ignore for RUSTSEC-2025-0141 (bincode, via tpt-crucible-common).
- tpt-llm-opt: fp16 and FP8 E4M3 rounding functions.
- tpt-llm-token: Unigram hard-EM training with pruning.
- Examples: throughput benchmarks for tokenizers and the data pipeline (`cargo run --release --example bench`).
- tpt-llm-model: Mamba, RWKV-4 and hybrid attention+Mamba blocks (CPU reference, streaming step API).
- tpt-llm-gpu: GEMM on CUDA through tpt-gpu-primitives (feature `cuda`); needs the upstream fixes in patches/tpt-gpu-cuda-fixes.patch.
- tpt-llm-model: optional `crucible` feature lowers a transformer block to a TPT-IR graph.
