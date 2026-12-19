# tpt-llm-core

Core `no_std` traits and types for [tpt-llm](../../README.md): tensors, modules, optimizers, streaming token sources, and the adapter seams to external backends.

Part of the tpt-llm workspace. Status: early, not yet published to crates.io.

## What it provides

- **`Matrix<T, const ROWS: usize, const COLS: usize>`**: a row-major matrix whose dimensions are part of its type. Shape mismatches are compile errors, not runtime panics.
- **`Tensor`**: the shape-carrying tensor trait.
- **`Module<Input, Output>`**: a layer that only accepts the input shape it was written for.
- **`Optimizer<Parameters>`**: `fn step(&mut self, params: &mut Parameters, grads: &Parameters)`. Implemented by `tpt-llm-opt`.
- **`ZeroCopyStream`** and **`TokenBatch` / `TokenSlice`**: borrowed token batches in the storage width of their shard, so data can be streamed without copying.
- **`StreamingTokenizer`**: the trait implemented by the tokenizers in `tpt-llm-token`.
- **`DistributedContext`** and **`CollectiveError`**: the collective-communication seam used by `tpt-llm-scale`.
- **`adapters`**: traits for external backends, kept separate from the core so the crate stays dependency-free:
  - `MatmulBackend` (with `BackendError`): implemented by the CPU model backend and by `tpt-llm-gpu`.
  - `GraphCompiler`: lowering to a graph IR (tpt-crucible).
  - `PeerNetwork`, `ProofStore`: traits that our own code implements. They are not adapters for the external projects, because those APIs did not match the seams.

## Usage

The crate is not on crates.io yet. Depend on it by path from inside the workspace:

```toml
[dependencies]
tpt-llm-core = { path = "../tpt-llm-core" }
```

```rust
use tpt_llm_core::Matrix;

let a = Matrix::<f32, 2, 3>::zeros();
// `Matrix<f32, 2, 3>` cannot be multiplied with another `Matrix<f32, 2, 3>`:
// the inner dimensions must agree, which the type checker enforces.
```

## Features

None. The crate builds without `std` and without an allocator.

## Design

Traits, not implementations. This crate defines the vocabulary; `tpt-llm-model`, `tpt-llm-opt`, `tpt-llm-token` and the rest implement it. Keeping the core free of dependencies is what lets the same traits compile for a host, an embedded target, or behind an adapter.

## Related crates

- [tpt-llm-model](../tpt-llm-model/README.md): shape-checked layers built on these traits.
- [tpt-llm-opt](../tpt-llm-opt/README.md): optimizers implementing `Optimizer`.
- [tpt-llm-token](../tpt-llm-token/README.md): tokenizers implementing `StreamingTokenizer`.
- [tpt-llm-rt](../tpt-llm-rt/README.md): the runtime traits (clock, RNG, byte I/O).

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
