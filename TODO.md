# tpt-llm TODO

Tick boxes as work completes. Source of truth for scope: `spec.txt`.

## Decisions
- Git dependencies are allowed for the ecosystem repos (decided by the user). Each needs its dependency tree checked against deny.toml. deny.toml checks all optional features (`[graph] all-features`).
- Ecosystem repos exist on GitHub: tpt-gpu, tpt-crucible, tpt-archon, tpt-anima (github.com/tpt-solutions/*) and tpt-tessera (github.com/tpt-labs/tpt-tessera). None is on crates.io. Adapters stay trait-only until their APIs are reviewed; git deps need allow-git entries in deny.toml.
- Licence: `MIT OR Apache-2.0`, TPT Solutions. No Apache-only dependencies (cargo-deny enforced).
- No Parquet/Arrow support: Apache-only `arrow`/`parquet` are banned and the training path uses flat token shards (`tpt-llm-shard`). Raw corpora are converted to shards outside this repo.
- tpt-anima: licence is being changed to `MIT OR Apache-2.0` (README currently says Apache-2.0 only). `tpt-llm-rt` stays as a thin no_std runtime trait layer, with tpt-anima as an adapter target. Anima is an agent/MCP stack, so it is not assumed to provide tensor runtime features.
- Used behind adapter traits: tpt-math, tpt-telos, tpt-tessera, tpt-archon, tpt-gpu (`LLVM-exception`, MIT arm available), tpt-crucible (no GPU path; FPGA/analog/swarm only).

## Phase 0: Scaffold
- [x] Cargo workspace, 9 stub crates
- [x] LICENSE-MIT, LICENSE-APACHE (TPT Solutions)
- [x] deny.toml (MIT-only allow, bans cc/bindgen/cmake/arrow/parquet)
- [x] CI workflow, rust-toolchain, rustfmt, .gitignore
- [x] `cargo check --workspace` passes
- [x] `cargo deny check licenses bans sources` passes
- [x] no_std crates build for thumbv6m-none-eabi
- [x] `git init`, first commit, create GitHub repo tpt-solutions/tpt-llm — repo exists and master is pushed.
- [x] Run `cargo deny check advisories` (needs advisory DB / network)
- [x] Drop unused `Zlib` allowance if still unmatched after deps land — Unicode-3.0, ISC, BSD-2/3 dropped (unmatched). Zlib kept: bytemuck's MIT arm is used, but Zlib is a matched license.
- [x] Remove `missing_docs` warnings as crates fill in — no missing_docs warnings in current build.

## Phase 1: Foundation (wk 1-2)
- [x] `tpt-llm-core`: `Tensor`, `Module<ShapeIn, ShapeOut>`, `Optimizer<Parameters>` — Matrix<T,R,C> and the Tensor/Module/Optimizer traits.
- [x] `tpt-llm-core`: `ZeroCopyStream<Item = TokenBatch>`, `StreamingTokenizer`, `DistributedContext`
- [x] Const-generic shape types; compile-fail tests (trybuild) — trybuild compile-fail cases in tpt-llm-model/tests/ui.
- [ ] Add `tpt-math` and `tpt-telos` deps; re-run cargo-deny — not added yet. Both are on crates.io (MIT OR Apache-2.0). tpt-telos's z3 feature is C-based and must stay off.
- [ ] Adapter traits: tpt-crucible, tpt-gpu, tpt-tessera, tpt-archon — traits defined in tpt-llm-core::adapters. Implemented: `MatmulBackend` by the CPU model backend and `tpt-llm-gpu::GpuMatmul`; the crucible lowering is in tpt-llm-model. Decision: tpt-archon and tpt-tessera are not adopted. Their APIs do not match the seams (block storage vs key-value proofs; photonics vs P2P networking), so `ProofStore` and `PeerNetwork` stay as our own traits in tpt-llm-core, to be implemented by us or by a small adapter later.
- [x] `tpt-llm-rt`: no_std runtime abstraction (alloc/clock/rng/io traits) — Clock, Rng (SplitMix64), ByteIo traits.
- [ ] Update tpt-anima README/LICENSE files to `MIT OR Apache-2.0` (separate repo, not done here)
- [x] Audit tpt-anima for no_std support and tensor-runtime fit, then add the adapter behind a feature flag — audited: 0 of 73 source files are `no_std`, and its only backend trait compiles an inference description to bytes and returns a string. It is not a tensor runtime, so no adapter was added. tpt-llm-rt stays the no_std runtime.

## Phase 2: Pipeline (wk 3-6)
- [x] `tpt-llm-shard`: format spec (header, magic, version, dtype u16/u32, token array, doc-boundary index)
- [x] `tpt-llm-shard`: writer — ShardWriter; doc index held in memory (8 bytes/doc).
- [x] `tpt-llm-shard`: mmap reader with zero-copy token slices — memmap2, via MappedShard.
- [ ] `tpt-llm-shard`: fuzz the header/index parser — stable tests cover random bytes, magic-prefixed inputs and whole-file mutations (2 tests, ~50k inputs). A cargo-fuzz target is in `crates/tpt-llm-shard/fuzz`, run weekly by `.github/workflows/fuzz.yml` on Ubuntu (5 minutes). Not yet run in CI: confirm the first scheduled run passes before ticking this.
- [x] `tpt-llm-data`: ZeroCopyStream implementation
- [x] `tpt-llm-data`: shuffling
- [x] `tpt-llm-data`: exact dedup
- [x] `tpt-llm-data`: MinHash/LSH fuzzy dedup via tpt-math SIMD — scalar; SIMD via tpt-math not wired.
- [x] `tpt-llm-token`: BPE — train, encode, decode; merges never cross word boundaries.
- [x] `tpt-llm-token`: Unigram — Viterbi encode, SentencePiece loading, and hard-EM training with pruning. Hard EM is an approximation of the full EM (forward-backward) used by SentencePiece.
- [x] `tpt-llm-token`: SentencePiece model loading — ModelProto loading (NORMAL/USER_DEFINED/BYTE pieces).
- [ ] `tpt-llm-token`: byte-fallback, O(1) streaming memory — byte fallback; memory is bounded by the longest word, not strictly O(1).
- [ ] tpt-telos proof: byte-fallback invariant — not started.
- [ ] tpt-telos proof: no token exceeds context window — not started.
- [ ] Milestone: stream 100GB deduplicated text, zero OOM

## Phase 3: Math and execution (wk 7-10)
- [x] `tpt-llm-opt`: AdamW
- [x] `tpt-llm-opt`: Lion
- [x] `tpt-llm-opt`: Sophia
- [x] `tpt-llm-opt`: Muon — Newton-Schulz, shape-aware via Matrix<R,C>.
- [x] Explicit FMA, bf16/fp16/fp8 casting, epsilon placement — FMA, bf16, fp16 and FP8 E4M3 rounding functions. AdamW takes `with_precision`: reduced precision keeps an f32 master copy and rounds the parameters the caller sees; moments stay f32 (a bf16 second moment with beta2 = 0.999 does not move). Lion, Sophia and Muon do not yet take a precision setting.
- [ ] tpt-telos proofs: update rules match paper specs — not started.
- [x] `tpt-llm-model`: Transformer block with compile-time shape checks — Linear, RMSNorm, causal attention, GELU MLP, pre-norm block. Mamba/RWKV/hybrid not done.
- [x] `tpt-llm-model`: Mamba, RWKV, Hybrid — CPU reference: `MambaBlock` (selective scan, sequential not parallel), `RwkvBlock` (RWKV-4 time/channel mix with the stable WKV recurrence, checked against a naive sum), `HybridBlock` (attention then Mamba). Streaming `step` API; forward equals stepwise decoding in tests. Simplifications are documented in `ssm.rs` and `rwkv.rs`.
- [ ] Graph lowering to tpt-gpu backend — matmul only so far (training matmuls run on the GPU with `train --gpu`, see BENCHMARKS.md): `tpt-llm-gpu::GpuMatmul` runs GEMM on the RTX 3050 through tpt-gpu-primitives (CUDA loaded at runtime). Verified against the CPU result (max error 4e-7) using a local copy of tpt-gpu with `patches/tpt-gpu-cuda-fixes.patch` applied. Upstream tpt-gpu at 849117b does not compile the `cuda` feature and its gemm passes host pointers to cuBLAS. Master at 544151c has the module-order fix only. The cuBLAS fixes (primary context, device pointers) and per-thread `cuCtxSetCurrent` are on branch `fix/cuda-cublas-context` (commit e55071e) in tpt-solutions/tpt-gpu, pending a PR. With `--features cuda`, the gemm tests pass; attention and conv2d/conv3d vendor-path tests still fail and are listed in the commit message. Full graph lowering (attention, norms, MLP) to tpt-gpu is not started.
- [x] Graph lowering to tpt-crucible backend — `tpt-llm-model` feature `crucible` lowers a TransformerBlock to a TPT-IR graph (tpt-crucible-common, git dep), validated and round-tripped. The backend that executes the graph is in tpt-crucible and not tested here.
- [ ] Milestone: train 125M model on one node with verified optimizer steps. Partial: `tpt-llm-model::train::BigramMlp` (embedding → GELU MLP → softmax) has a hand-written backward pass checked against finite differences, and `tpt-llm train` runs AdamW on a shard. Still open: reverse-mode autodiff for the transformer, Mamba and RWKV blocks, and the 125M-scale run itself. Autodiff: `tpt-llm-grad` has the tape and ops matmul, bias, mul, scale, GELU, softmax, cross-entropy, sum, RMSNorm, embedding gather, column slice and concat, causal attention, multi-head attention and the diagonal selective scan (backpropagation through time), each checked by finite differences. `TinyLm` stacks pre-norm transformer blocks (`--layers`) with an embedding and output head; `tpt-llm train --arch transformer` runs it on a shard. Mamba block on the tape (`mamba_block`: RMSNorm, projections, causal depthwise conv, SiLU, selective scan, gate, skip) is checked by finite differences and matches `tpt_llm_model::MambaBlock` to 1e-4. RWKV's WKV mixing is on the tape (`Tape::wkv`, stable softmax form, checked against the naive recurrence). The full RWKV-4 block (token shift, time and channel mix) is on the tape and matches `tpt_llm_model::RwkvBlock` to 1e-4. `TinyLm` stacks transformer, Mamba or RWKV blocks (`Arch`), and `tpt-llm train --arch transformer|mamba|rwkv` trains any of them on a shard. Matrix products on the tape (forward and both backward products) run on any `MatmulBackend` set with `Tape::with_backend`, falling back to the CPU on error and counting fallbacks. `tpt-llm-gpu::GpuMatmul` implements that trait, so the GPU can be used once the `cuda` feature is wired into a training run (not done: it needs the upstream tpt-gpu fix). Still needed: training at a size that means something. Decision: scale target is a 5–10M parameter model, not 125M. The first run uses `transformer --dim 320 --hidden 1280 --heads 4 --layers 6 --ctx 128` (8,699,008 parameters with vocab 2048) on public-domain Project Gutenberg text (24 books, about 19 M characters, 67,409 paragraph documents; see BENCHMARKS.md). CPU is too slow for a full run: about 0.5 s per 128-token sequence in release. The GPU path (`--gpu`) was 5× slower than the CPU for this model. First CPU run: 3,000 steps at batch 8 finished, validation loss 5.02 (perplexity 152), train loss 7.81 → 4.51, which is still undertrained.

## Phase 4: Scale (wk 11-14)
- [ ] `tpt-llm-scale`: tpt-tessera integration — dropped. tpt-tessera's public trait is a photonics layer, not P2P networking, so it does not fit `PeerNetwork`.
- [x] Dynamic quorum consensus — simulated in-process (tpt-llm-scale), not networked.
- [x] Data parallelism — simulated.
- [x] Tensor parallelism — column-split matmul, simulated.
- [x] Pipeline parallelism — microbatched stage chain, simulated.
- [x] Node-dropout re-routing without halting training — shards reassigned each step from live membership.
- [x] Fault-injection / simulated cluster harness — SimCluster + simulate_data_parallel fault plans.
- [x] Milestone: heterogeneous simulated cluster survives dropouts — simulated: per-node speeds, a per-step deadline with straggler exclusion, speed-aware shard assignment, and dropouts in the same run (tests in tpt-llm-scale). Still in-process, not networked.

## Cross-cutting
- [x] CLI (`crates/tpt-llm`): subcommands for data, token, train, scale — shard build, data dedup, scale simulate, token train/encode, and `train` on a shard: `--arch mlp` (default), or `transformer`, `mamba`, `rwkv` (`TinyLm`). Reports validation loss and perplexity on a held-out fraction (`--val-frac`, default 0.1). `--gpu` puts the matmuls on the GPU (build with `--features gpu`, or `cuda` for the CUDA path).
- [x] Benchmarks — example harnesses (std Instant, no criterion): `tpt-llm-token` and `tpt-llm-data` examples. Run with `--release`. Baseline recorded in `BENCHMARKS.md`.
- [ ] Docs, CONTRIBUTING, SECURITY, CHANGELOG — README and CHANGELOG updated. CONTRIBUTING/SECURITY were changed outside this session and left alone.
- [ ] Publishing checklist

## Known risks
- no_std applies to core/token/model/opt/rt only. data, shard, scale and the CLI need std (mmap, networking).
- Formal proofs depend on tpt-telos maturity. Treat as stretch until verified feasible.
- Shard format must stay stable once published. Version the header from day one.
