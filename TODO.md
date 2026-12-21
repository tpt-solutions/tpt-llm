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
- [x] `tpt-llm-token`: byte-fallback — IDs 0..256 are single bytes, so any byte string encodes and decodes losslessly (tests `byte_fallback_with_no_merges`, `unigram_roundtrips_with_byte_fallback`).
- [ ] `tpt-llm-token`: O(1) streaming memory — not met. Working memory is bounded by the longest whitespace-delimited word, so input with no whitespace is one word and memory grows with its length. Fix needs a word-length cap, which changes tokenization of long unbroken words: decide before implementing. Blocks the 100 GB milestone below.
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
- [x] Graph lowering to tpt-gpu backend — superseded: decided not to lower to tpt-gpu; the GPU path is `GpuLm` (below). Transformer, Mamba and RWKV forward and backward all run on the GPU with `train --gpu` (see BENCHMARKS.md for timings and the tpt-gpu history below): `tpt-llm-gpu::GpuMatmul` runs GEMM on the RTX 3050 through tpt-gpu-primitives (CUDA loaded at runtime). Verified against the CPU result (max error 4e-7) using a local copy of tpt-gpu with `patches/tpt-gpu-cuda-fixes.patch` applied. Upstream tpt-gpu at 849117b does not compile the `cuda` feature and its gemm passes host pointers to cuBLAS. Master at 544151c has the module-order fix only. The cuBLAS fixes (primary context, device pointers) and per-thread `cuCtxSetCurrent` are on branch `fix/cuda-cublas-context` (commit e55071e) in tpt-solutions/tpt-gpu, pending a PR. The CUDA fixes are on tpt-gpu master at 77a003b and pushed. Cargo.lock pins that commit, so the local patch file is removed. With the pin, the tpt-gpu-primitives tests pass with `--features cuda` (96 and 20, single-threaded), and the tpt-llm GPU suites pass. Full graph lowering (attention, norms, MLP) to tpt-gpu is not started. Decision: no tpt-gpu graph lowering; instead `tpt-llm-gpu::GpuLm` runs the transformer forward pass with our own CUDA kernels (`crates/tpt-llm-gpu/src/kernels.rs`, compiled at runtime with NVRTC, cuBLAS for matmuls). Activations stay on the device; logits match `TinyLm::logits` on the RTX 3050 (`TPT_GPU_REQUIRED=1 cargo test -p tpt-llm-gpu`). `generate --gpu` uses it (greedy output matches the CPU byte for byte, test `generate_gpu_matches_the_cpu_greedy_text`). Forward pass for the 8.7M training shape (128 tokens, release build, RTX 3050): GPU 22 ms, CPU 166 ms, 7.5×; timing test `gpu_and_cpu_forward_time_for_the_training_shape` (ignored). Backward pass on the GPU is done too (`GpuLm::loss_and_grad`, checked per tensor against the CPU tape; gradients bit-reproducible run to run). `train --gpu` runs it for `--arch transformer`: 200 steps of a small transformer (dim 64, 2 layers, batch 8, ctx 64) took 4.7 s on the GPU vs 175 s on the CPU, and the final losses agree to about 0.3%. Mamba and RWKV forward and backward are on the GPU too (`GpuLm` with `Arch::Mamba` and `Arch::Rwkv`, gradients checked per tensor against the CPU tape, `train --gpu` reproducible run to run for each). Validation also runs through `GpuLm::loss`. Nothing architecture-specific is left on the CPU for `train --gpu`.
- [x] Graph lowering to tpt-crucible backend — `tpt-llm-model` feature `crucible` lowers a TransformerBlock to a TPT-IR graph (tpt-crucible-common, git dep), validated and round-tripped. The backend that executes the graph is in tpt-crucible and not tested here.
- [x] Milestone: train a 5–10M-parameter model on one node with verified optimizer steps (target changed from 125M; see Decisions in Phase 3). Met by the 8.7M GPU run below, which replays bit for bit. The 125M run is dropped. Progress: the 8.7M-parameter transformer trained for 6000 steps on the GPU in 35 min with `train --gpu` (validation loss 4.95, perplexity 142), and the manifest replays bit for bit on the GPU (see BENCHMARKS.md). The 125M run itself is not started. CPU run (same model; 13 Gutenberg books, 28,982 documents, 8.9 MB, 2048 BPE; `target/cpu-run/run.toml`): 6000 steps at batch 8, validation loss 4.88 (perplexity 132), lowest at 4.57 at step 4800 and rising after that, no rollbacks. The first attempt failed between steps 3000 and 3500 with a memory allocation error; it was resumed from the step-3000 checkpoint, which is exact. Its checkpoint is format version 1 and was converted to version 2 for the current code. Partial: `tpt-llm-model::train::BigramMlp` (embedding → GELU MLP → softmax) has a hand-written backward pass checked against finite differences, and `tpt-llm train` runs AdamW on a shard. Still open: reverse-mode autodiff for the transformer, Mamba and RWKV blocks, and the 125M-scale run itself. Autodiff: `tpt-llm-grad` has the tape and ops matmul, bias, mul, scale, GELU, softmax, cross-entropy, sum, RMSNorm, embedding gather, column slice and concat, causal attention, multi-head attention and the diagonal selective scan (backpropagation through time), each checked by finite differences. `TinyLm` stacks pre-norm transformer blocks (`--layers`) with an embedding and output head; `tpt-llm train --arch transformer` runs it on a shard. Mamba block on the tape (`mamba_block`: RMSNorm, projections, causal depthwise conv, SiLU, selective scan, gate, skip) is checked by finite differences and matches `tpt_llm_model::MambaBlock` to 1e-4. RWKV's WKV mixing is on the tape (`Tape::wkv`, stable softmax form, checked against the naive recurrence). The full RWKV-4 block (token shift, time and channel mix) is on the tape and matches `tpt_llm_model::RwkvBlock` to 1e-4. `TinyLm` stacks transformer, Mamba or RWKV blocks (`Arch`), and `tpt-llm train --arch transformer|mamba|rwkv` trains any of them on a shard. Matrix products on the tape (forward and both backward products) run on any `MatmulBackend` set with `Tape::with_backend`, falling back to the CPU on error and counting fallbacks. `tpt-llm-gpu::GpuMatmul` implements that trait, so the GPU can be used once the `cuda` feature is wired into a training run (not done: it needs the upstream tpt-gpu fix). Still needed: training at a size that means something. Decision: scale target is a 5–10M parameter model, not 125M. The first run uses `transformer --dim 320 --hidden 1280 --heads 4 --layers 6 --ctx 128` (8,699,008 parameters with vocab 2048) on public-domain Project Gutenberg text (24 books, about 19 M characters, 67,409 paragraph documents; see BENCHMARKS.md). CPU is too slow for a full run: about 0.5 s per 128-token sequence in release. The GPU matmul-only path (`--gpu`) was 5× slower than the CPU for this model. The full GPU forward and backward pass is now 13.6× faster for it (see the graph lowering item). First CPU run: 3,000 steps at batch 8 finished, validation loss 5.02 (perplexity 152), train loss 7.81 → 4.51, which is still undertrained.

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
- [x] Docs, CONTRIBUTING, SECURITY, CHANGELOG — README and CHANGELOG updated. CONTRIBUTING/SECURITY were checked against the code: the `unsafe` claim (only the shard mmap), FNV-1a checksums and manifest schema check all hold. CHANGELOG now lists the CI and release changes.
- [ ] Publishing checklist

## Review backlog (from platform review)

### Bugs and correctness
- [x] CLI: verify the shard checksum in `train` and `data dedup` (`verify_checksum` is never called from the CLI). Done; tests in `crates/tpt-llm`.
- [x] CLI: reject `--steps 0` as a usage error (currently exits 0 and prints NaN). Done.
- [x] CLI: reject flags that do not apply to the chosen `--arch` (e.g. `--heads` with `mlp`), instead of ignoring them. Done.
- [x] Training: save checkpoints and resume from them. Done: `--checkpoint`, `--resume`; a resumed run matches the uninterrupted run bit for bit (tested).
- [x] Training: long documents are truncated to `--ctx` tokens; the rest is never trained on. Done: documents are split into overlapping windows.
- [x] `shard build`: optional `--tokenizer` output so the shard can be decoded and new text encoded the same way. Done (decode command still open, see Features).
- [x] `data dedup`: write a deduplicated shard, not only counts. Done: `--out`, and `--show N` prints removed documents.
- [x] Memory: `shard build` and `token train` read the whole corpus into memory. Done: the tokenizer is trained on a sample (`--sample-docs`) and the corpus is streamed. `train` (all architectures) and `data dedup` (exact mode) read the shard in place instead of copying it; `--arch mlp` generates its pairs from the shard at each step, with bit-identical results. `data dedup --minhash` keeps 32 bits per signature slot (512 bytes per kept document), with identical keep decisions on a 1,599-document near-duplicate probe.
- [ ] Publishing: `tpt-llm-gpu` and `tpt-llm-model` depend on git repos (tpt-gpu-primitives, tpt-crucible-common). BLOCKED on upstream: `cargo publish` resolves the declared versions, which are not on crates.io. Needs those crates published first, or the git deps removed from the published manifests. Not fixable in this repo alone.

### Documentation drift
- [x] `crates/tpt-llm/README.md`: parameter count is wrong. Transformer `--dim 320 --hidden 1280 --heads 4 --layers 6 --ctx 128` is 8,699,008 at vocab 2048 (7,714,432 is wrong). Fixed to 8,699,008; the figure is consistent with the 7,635,589 printed at vocab 389 (each extra vocab row adds 641 parameters).
- [x] Root `README.md`: `train` is not MLP-only; crate table omits `tpt-llm-grad` and `tpt-llm-gpu`. Fixed.
- [x] `spec.txt`: still describes Parquet/Arrow via tpt-archon and says "no CUDA bindings". Done: a status note at the top, and each superseded line is marked.
- [x] `CONTRIBUTING.md`: "do not open pull requests" blocked outside contributors. Done: pull requests are accepted, with the CI checks listed (recommended option; revert if you want issues only).
- [x] `SECURITY.md` is missing (listed as done under Docs above). Done: private reporting via GitHub, and what is in scope.
- [x] GPU path: document how to apply `patches/tpt-gpu-cuda-fixes.patch` so it can be reproduced. Done. Superseded: the fixes are on tpt-gpu master at 77a003b and the patch file is removed. Earlier check: the patch applied cleanly at tpt-gpu 849117b, and `cargo check -p tpt-gpu-primitives --features cuda` passes on the patched tree. Run on the RTX 3050 here: the transformer-gpu config, 1000 steps, 0 CPU fallbacks (see the crate README).
- [x] Mamba and RWKV are implemented in both `tpt-llm-model` and `tpt-llm-grad`, kept in sync by a 1e-4 test. Decision: keep both, and do not consolidate. `tpt-llm-model` is the typed CPU reference with the stepwise inference API; `tpt-llm-grad` is the tape-based training implementation over flat vectors. They serve different jobs, and a single implementation would need a typed API that works for both. The cross-check tests now run two sizes per architecture (Mamba 3x2 and 5x4, RWKV 3 and 5), so drift in either direction is caught.

### Features
- [x] `generate` command (sampling from a checkpoint) and a `decode` command using the saved tokenizer. Done: `generate` and `token decode`.
- [x] Shard input from JSONL or a directory, not only one document per line. Done: `--format lines|jsonl`, `--field`, and directories.
- [x] Config file (`tpt-llm.toml`) for reproducible runs. Done: `train --config run.toml`; command-line flags override it. Examples in `examples/configs/`.
- [x] Per-step metrics written to CSV or JSON. Done as CSV: `--metrics`.
- [x] Run manifest (config, seed, shard checksum, tokenizer hash, git commit) and a `replay` command that checks the loss curve matches. Done: `--manifest` and `replay`, which checks the final losses, step count, rollbacks, a hash of the weights and the shard checksum. Not included: a tokenizer hash, because `train` does not read a tokenizer. Replay checks the weights, which is stricter than the loss curve.
- [x] Numerical health monitor: grad norm, NaN/Inf and loss-spike detection, with rollback to the last good checkpoint. Done for NaN/Inf and loss spikes, with rollback to recent in-memory states (not to disk checkpoints) and a halved learning rate. Gradient-norm monitoring is also done: the norm is logged per step (metrics CSV `grad_norm`, log lines, peak in the summary), and a non-finite norm triggers rollback.
- [x] `check-grad` command: finite-difference gradient checks on a user's own config. Done: `tpt-llm check-grad`.
- [x] Dedup report that shows sample removed documents and why. Done: `data dedup --show N`, with the reason for each.

### Adoption
- [x] `examples/` directory with runnable configs (CPU smoke test, small transformer, Mamba, GPU) and expected output. Done: configs for each architecture and a GPU config (not run here), with quickstart output in examples/README.md.
- [x] Reproducible data script for the Project Gutenberg corpus used in BENCHMARKS.md. Done as `examples/fetch-gutenberg.{sh,ps1}` (13 books by default). The 24-book list used for the benchmark is not recorded in the repo, so the benchmark is not exactly reproducible yet.
- [x] Quickstart scripts for Windows (PowerShell) and Linux (shell): generate corpus, build shard, train briefly, print result. Done: `examples/quickstart.{sh,ps1}`. The corpus is committed, not generated.
- [x] Starter project template (`cargo generate`) for using the crates as libraries. Done as `examples/starter/`, a standalone project with path dependencies. Not a `cargo generate` template yet, and it needs the crates published to be used outside this repo.
- [ ] Prebuilt binaries on GitHub Releases; `cargo install` once git deps are gated. Partly done: `.github/workflows/release.yml` builds and attaches archives for tags `v*`. NOT run yet (no tag pushed). `cargo install` is BLOCKED on the git dependencies (see Publishing).
- [x] Dockerfile or devcontainer. Done: `Dockerfile`, built and run here (`tpt-llm help`, `shard build`, `train` through a mounted volume).
- [x] README quickstart with copy-paste commands and real expected output. Done: root README and `examples/README.md`.

### Automation
- [x] CI matrix: add `windows-latest` (development is on Windows; mmap and paths differ). Done: a `windows` job runs `cargo test --workspace`. The same tests pass on this machine; the GitHub run is not seen yet.
- [x] CI smoke test that runs the quickstart through the binary. Done: the Ubuntu job runs `examples/quickstart.sh`. `tests/cli.rs` also runs the quickstart flow through the library entry point on every platform.
- [x] Generate README/BENCHMARKS parameter and timing tables from actual `train` and benchmark output. Partly done: a test fails if the documented parameter count drifts (`readme_parameter_count_matches_the_model`). Timing tables are generated: `examples/update-benchmarks.sh` reruns the benchmarks and a fixed small training run and rewrites the marked block in BENCHMARKS.md. The older hand-recorded training runs are kept and labelled as such.
- [x] Release automation (release-plz or similar) and Dependabot for cargo. Done: tag-triggered release workflow (not run yet) and Dependabot for cargo and GitHub Actions. release-plz was not added.

## Platform review 2 (2026-12-21)

### Bugs and correctness
- [x] Resume: store the shard checksum in the checkpoint and refuse to resume on a different shard unless `--force-shard` is given. Done: checkpoint format 2 stores it; resume refuses a different shard unless `--force-shard` (test `resume_refuses_another_shard_unless_forced`).
- [x] Tokenizer fingerprint: store it in the checkpoint and manifest; `generate` and `replay` refuse a tokenizer whose fingerprint differs. Done: `train --tokenizer` records the fingerprint in the checkpoint and manifest; `generate` and `replay` refuse a different tokenizer. MLP runs have no checkpoint, so they record nothing.
- [x] CLI: accept `--flag=value` as well as `--flag value`(currently `--vocab=512` is "unknown flag"). Done (`--config=FILE` too).
- [x] CLI: unknown flags suggest the nearest known flag (`--stepz` → did you mean `--steps`?). Done.
- [x] CI and Dockerfile build and test with `--locked`, so lockfile drift fails loudly. Done in CI and the Dockerfile. The Dockerfile was not built here (no Docker run); the CI run is not seen yet.
- [x] CI: remove the unused `wasm32-unknown-unknown` target, or add a wasm build step. Done: removed. Nothing builds for wasm yet; see the browser playground item.
- [x] TODO wording: the `shard build` entry says decode is open, but `token decode` exists. Clarify whether `shard decode` is still wanted. Done: `token decode` covers decoding. No `shard decode` was added; add it only if a caller needs one.

### Features
- [x] `tpt-llm --version`, and the version recorded in run manifests. Done. The version is in every manifest (`tool_version`) as well.
- [x] `shard info <file.tpts>`: documents, tokens, vocab, dtype, checksum. Done.
- [x] `verify <manifest.json>`: checks shard checksum, tokenizer fingerprint and config without retraining (cheap; `replay` stays the full check). Done: checks the shard header and body, the tokenizer fingerprint and the recorded facts, without retraining.
- [x] `report <metrics.csv> --out run.html`: static HTML page with loss, validation, grad norm and rollbacks. Done: one self-contained page with loss, validation, grad norm and rollbacks. Rollbacks are a new `event` column in the metrics CSV.
- [x] `estimate` before a run: predicted time and memory from the BENCHMARKS timings. Done: parameters, memory and time. The time model is calibrated on one CPU measurement (BENCHMARKS.md), so it is an order of magnitude; Mamba and RWKV are not calibrated separately.
- [x] `tpt-llm init <dir>`: scaffold a project with a config, data folder and README. Done.
- [x] Data provenance card: shard manifest records each source file's hash, licence and document count. Done as `<out>.card.json`: hashes and sizes of every input file, the shard facts and the licence the builder declares (not verified).
- [x] Browser playground: static page that trains and samples a tiny model through wasm. Done: `crates/tpt-llm-wasm` is a character-level transformer behind a small C ABI with no imports, and `playground/index.html` trains and samples in the page. `sh playground/build.sh` builds it, and `node playground/smoke.mjs` checks it (loss falls, samples use only training characters, unknown prompt characters are refused). Checked in headless Edge: a copy of the page, with a script that presses its own Build and train and then waits for output, trained 800 steps and generated from the prompt with no errors. That harness was run from the scratch folder and is not committed.

### Adoption
- [ ] Pretrained tiny checkpoint attached to a GitHub release, with a one-line `generate` command that gives readable text. Needs a training run and a release, not just code. Not done, and not in this change: it needs a long CPU training run, and a published release. Both are outward-facing and take hours; do it on purpose.
- [ ] Template repository and `cargo generate` template built from `examples/starter/`. Not done: the starter uses path dependencies on this repo, so it can only become a template after the crates are published (see Publishing).
- [x] Cookbook (`docs/cookbook.md`): train on your own notes, JSONL export, resume after interruption, prove a run with `replay`, compare architectures on one shard. Done.
- [x] README: "use this if / don't use this if" section and a comparison with candle and burn. Done.
- [x] Config gallery: each file in `examples/configs/` lists expected loss and run time on a named machine. Done for the five configs, measured once on an Intel Core i5-13500 with an RTX 3050 for the GPU row. The table is in `examples/README.md`, and each config file repeats its entry. The sample corpus is tiny, so every validation loss is above the uniform guess; this is recorded, not hidden.

### Automation
- [x] Windows CI job runs `examples/quickstart.ps1` as well as `cargo test`. Done: the Windows job runs the quickstart and replays the golden manifest. Not seen running on GitHub yet.
- [ ] Weekly benchmark job runs `examples/update-benchmarks.sh` and fails on a large regression. Partly done: `.github/workflows/bench.yml` runs weekly and keeps the timings as an artifact. Still open: the regression gate, which needs a baseline recorded on one fixed runner.
- [x] `justfile` with a `check` recipe that mirrors the CONTRIBUTING checks. Done.
- [x] Release archives: `.zip` on Windows, and SHA-256 sums attached to each release. Done: `.zip` on Windows, `.tar.gz` elsewhere, SHA-256 sums for each. Untested until a tag is pushed.
- [x] Golden manifests per platform (Linux, Windows) committed and replayed in CI. `examples/golden/windows.json` is replayed in the Windows CI job; `examples/golden/linux.json` was recorded on Linux (WSL Ubuntu 26.04, from commit 8a70718) and is replayed in the Ubuntu CI job. Both match bit for bit except `git_commit`. The Ubuntu CI step is not seen running on GitHub yet.
- [ ] release-plz configuration, so the CHANGELOG is generated from commits (needs a repo token to run). Not done: it needs a repository token to run, and I cannot check it here.

## Known risks
- no_std applies to core/token/model/opt/rt only. data, shard, scale and the CLI need std (mmap, networking).
- Formal proofs depend on tpt-telos maturity. Treat as stretch until verified feasible.
- Shard format must stay stable once published. Version the header from day one.
