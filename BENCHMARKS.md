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

## Scale target and corpus

Target: a 5–10M parameter transformer. Candidate sizes (vocab 2048, ctx 128, 4 heads, hidden 4×dim):

| dim | layers | parameters |
|---|---|---|
| 256 | 4 | 3.4M (vocab 512) |
| 320 | 6 | 8.7M (vocab 2048, chosen) |
| 384 | 6 | 11.0M (vocab 512) |

Corpus: 24 public-domain Project Gutenberg books (Austen, Dickens, Doyle, Melville, Shelley,
Wells, Stoker and others), with the Gutenberg licence header and footer removed. One paragraph
per line gives 67,409 documents, a 2048-token BPE shard of 12.3 MB. Public-domain status
depends on jurisdiction; the Gutenberg licence applies to the boilerplate, not the texts.

Speed, CPU release, 8.7M model, batch 8, ctx 128, 200 steps: 13 m 56 s wall, train loss
7.81 → 5.16, validation loss 6.33 (perplexity 559, uniform guess 2048 tokens' ln = 7.62).
That is about 0.5 s per 128-token sequence, so one pass over the corpus takes hours on CPU.

First full CPU run: transformer dim 320, 6 layers, 4 heads, hidden 1280, ctx 128, vocab 2048
(8,699,008 parameters), 3,000 steps, batch 8, lr 0.001, seed 1, 2% validation split (1,348
validation sequences). Train loss 7.81 → 4.51 (noisy, one batch per step). Validation loss
7.78 at step 0, 5.02 at step 2999 (perplexity 152; uniform guess 2048 tokens). The loss is still
falling at the end, so the model is undertrained for its size. No checkpoint is written.

GPU path, same model, 40 steps (`--gpu`, local tpt-gpu patch): 18 min 30 s, 0 CPU fallbacks,
about 5x slower than the CPU for this model. Each matmul copies its weights to the GPU, so
keeping weights on the device is the likely fix.
