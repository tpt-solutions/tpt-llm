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

## Training (tpt-llm train)

Corpus: the repository's README, CHANGELOG, TODO and spec as 255 lines, shard vocab 512
(`tpt-llm shard build corpus.txt corpus.tpts --vocab 512`). Transformer, dim 64, hidden 128,
4 heads, 2 layers, context 64, 132 224 parameters, lr 0.003, validation fraction 0.1.

| Run | Wall time, 200 steps | Final train loss | Validation loss |
|---|---|---|---|
| CPU (debug build) | 28.1 s | 5.16 | 5.44 |
| GPU, `--features cuda` (debug build) | 8.3 s | 5.16 | 5.44 |

The GPU run used tpt-gpu branch `fix/cuda-cublas-context` (e55071e) through a local
`[patch]`, not the upstream master, and recorded 0 CPU fallbacks. Losses match the CPU run
to four decimals. The timing covers shard reading and model setup as well as matmul.

CPU, release build, 1000 steps: 3.5 s wall. Validation loss 6.29 at step 0, 4.53 at step
999 (perplexity 93; uniform guess perplexity 512). Training loss is noisy because each
step uses one document.

Batching (`--batch B`, mean gradient over B sequences per step), same corpus and settings:

| run | optimiser steps | sequence visits | val loss at end |
|---|---|---|---|
| batch 1 | 1000 | 1000 | 4.53 |
| batch 8 | 1000 | 8000 | 8.76 (overfits: train loss 0.70) |
| batch 8 | 125 | 1000 | 5.11 |

At equal sequence visits, batching is worse on validation: it takes 8x fewer updates at the same
learning rate. The benefit is a smoother loss curve, not better sample efficiency. The default
stays `--batch 1`.
