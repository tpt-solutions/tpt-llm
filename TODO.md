# tpt-llm TODO

Tick boxes as work completes. Source of truth for scope: `spec.txt`.

## Decisions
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
- [ ] `git init`, first commit, create GitHub repo tpt-solutions/tpt-llm
- [ ] Run `cargo deny check advisories` (needs advisory DB / network)
- [ ] Drop unused `Zlib` allowance if still unmatched after deps land
- [ ] Remove `missing_docs` warnings as crates fill in

## Phase 1: Foundation (wk 1-2)
- [ ] `tpt-llm-core`: `Tensor`, `Module<ShapeIn, ShapeOut>`, `Optimizer<Parameters>`
- [ ] `tpt-llm-core`: `ZeroCopyStream<Item = TokenBatch>`, `StreamingTokenizer`, `DistributedContext`
- [ ] Const-generic shape types; compile-fail tests (trybuild)
- [ ] Add `tpt-math` and `tpt-telos` deps; re-run cargo-deny
- [ ] Adapter traits: tpt-crucible, tpt-gpu, tpt-tessera, tpt-archon
- [ ] `tpt-llm-rt`: no_std runtime abstraction (alloc/clock/rng/io traits)
- [ ] Update tpt-anima README/LICENSE files to `MIT OR Apache-2.0` (separate repo, not done here)
- [ ] Audit tpt-anima for no_std support and tensor-runtime fit, then add the adapter behind a feature flag

## Phase 2: Pipeline (wk 3-6)
- [ ] `tpt-llm-shard`: format spec (header, magic, version, dtype u16/u32, token array, doc-boundary index)
- [ ] `tpt-llm-shard`: writer
- [ ] `tpt-llm-shard`: mmap reader with zero-copy token slices
- [ ] `tpt-llm-shard`: fuzz the header/index parser
- [ ] `tpt-llm-data`: ZeroCopyStream implementation
- [ ] `tpt-llm-data`: shuffling
- [ ] `tpt-llm-data`: exact dedup
- [ ] `tpt-llm-data`: MinHash/LSH fuzzy dedup via tpt-math SIMD
- [ ] `tpt-llm-token`: BPE
- [ ] `tpt-llm-token`: Unigram
- [ ] `tpt-llm-token`: SentencePiece model loading
- [ ] `tpt-llm-token`: byte-fallback, O(1) streaming memory
- [ ] tpt-telos proof: byte-fallback invariant
- [ ] tpt-telos proof: no token exceeds context window
- [ ] Milestone: stream 100GB deduplicated text, zero OOM

## Phase 3: Math and execution (wk 7-10)
- [ ] `tpt-llm-opt`: AdamW
- [ ] `tpt-llm-opt`: Lion
- [ ] `tpt-llm-opt`: Sophia
- [ ] `tpt-llm-opt`: Muon
- [ ] Explicit FMA, bf16/fp16/fp8 casting, epsilon placement
- [ ] tpt-telos proofs: update rules match paper specs
- [ ] `tpt-llm-model`: Transformer block with compile-time shape checks
- [ ] `tpt-llm-model`: Mamba, RWKV, Hybrid
- [ ] Graph lowering to tpt-gpu backend
- [ ] Graph lowering to tpt-crucible backend
- [ ] Milestone: train 125M model on one node with verified optimizer steps

## Phase 4: Scale (wk 11-14)
- [ ] `tpt-llm-scale`: tpt-tessera integration
- [ ] Dynamic quorum consensus
- [ ] Data parallelism
- [ ] Tensor parallelism
- [ ] Pipeline parallelism
- [ ] Node-dropout re-routing without halting training
- [ ] Fault-injection / simulated cluster harness
- [ ] Milestone: heterogeneous simulated cluster survives dropouts

## Cross-cutting
- [ ] CLI (`crates/tpt-llm`): subcommands for data, token, train, scale
- [ ] Benchmarks
- [ ] Docs, CONTRIBUTING, SECURITY, CHANGELOG
- [ ] Publishing checklist

## Known risks
- no_std applies to core/token/model/opt/rt only. data, shard, scale and the CLI need std (mmap, networking).
- Formal proofs depend on tpt-telos maturity. Treat as stretch until verified feasible.
- Shard format must stay stable once published. Version the header from day one.
