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
- deny.toml: dropped unmatched license allowances.
