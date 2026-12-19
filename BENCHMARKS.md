# Benchmark baseline

Recorded on this development machine (Windows 11, release profile, `cargo run --release`).
Numbers vary between runs and machines. Use them to spot large regressions, not as targets.

Commands:

    cargo run --release -p tpt-llm-token --example bench
    cargo run --release -p tpt-llm-data --example bench

## tpt-llm-token

| Measure | Value |
|---|---|
| BPE training (vocab 298) | 19.5 ms |
| BPE encode throughput | 23.6 MB/s, 4.79 bytes/token |
| Unigram training (vocab 266) | 2.1 ms |
| Unigram encode throughput | 5.0 MB/s, 3.25 bytes/token |

## tpt-llm-data

Corpus: 20 000 documents, 4 000 000 tokens.

| Measure | Value |
|---|---|
| Shard write | 562 MB/s (16.2 MB file) |
| Shuffled stream | 14 900 M tokens/s |
| Exact dedup | 33 ms (keeps 20 000) |
| MinHash dedup | 1.19 s (keeps 20 000) |

The MinHash path is scalar. A SIMD path via tpt-math is not wired.
