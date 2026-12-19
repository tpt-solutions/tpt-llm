# tpt-llm-grad

Tape-based reverse-mode automatic differentiation over row-major `f32` matrices, for [tpt-llm](../../README.md). It also contains `TinyLm`, a small causal language model that trains with it on transformer, Mamba or RWKV blocks.

Part of the tpt-llm workspace. Status: early. Trains small models end to end on the CPU and on the GPU with `--gpu`; the 5–10M-parameter run is not finished. See [BENCHMARKS.md](../../BENCHMARKS.md).

## How it works

- A **`Tape`** records each operation as a node that holds its output value, the operation, and its parent nodes. `Var` is a handle to one node.
- **`Tape::backward`** walks the tape in reverse and accumulates gradients into a **`Grads`** table. Nodes are stored in creation order, which is already topological, so no sorting is needed.
- Operations are an enum rather than boxed closures. That keeps the crate `no_std` + `alloc` and makes each backward rule easy to read.
- **Every backward rule is checked against central finite differences** in the test suite. Whole-model checks cover `TinyLm`.

## Operations

| Group | Operations |
|---|---|
| Linear algebra | `matmul`, `add`, `add_bias`, `mul`, `mul_row`, `scale`, `sum` |
| Activations | `gelu`, `silu`, `softplus`, `exp`, `sigmoid`, `relu`, `softmax_rows` |
| Normalisation and loss | `rms_norm`, `cross_entropy` |
| Indexing | `gather` (embedding lookup), `slice_cols`, `concat_cols` |
| Sequence blocks | `causal_attention`, `multi_head_attention`, `selective_scan` (diagonal SSM, backpropagation through time), `wkv` (RWKV, stable softmax form) |
| Composite blocks | `transformer_block`, `mamba_block`, `rwkv_block` |

The Mamba and RWKV blocks match the reference implementations in `tpt-llm-model` to 1e-4.

## Usage

```rust
use tpt_llm_grad::{Arch, LmConfig, TinyLm};
```

`TinyLm` takes an `LmConfig` and an `Arch` (`Transformer`, `Mamba` or `RWKV`). Its main entry points are:

- `loss` and `logits` for evaluation;
- `train_step` and `train_step_batch`, which average the gradient over several sequences per step;
- `train_step_with_tape`, `loss_with_tape` and `grad_with_tape`, which reuse one tape across steps, with `Tape::clear` to reset it.

Matrix products run on any `MatmulBackend` set with `Tape::with_backend`. If the backend errors, the product falls back to the CPU, and `Tape::backend_fallbacks` counts how often that happened.

The CLI drives this crate: `tpt-llm train <shard> --arch transformer|mamba|rwkv --batch B`.

## Features and dependencies

No feature flags. Depends on `tpt-llm-core` and `libm`. The tests use `tpt-llm-model`, `tpt-llm-opt` and `tpt-llm-rt`.

## Related crates

- [tpt-llm-model](../tpt-llm-model/README.md): the forward-only reference layers that this crate is checked against.
- [tpt-llm-opt](../tpt-llm-opt/README.md): the optimizers used in `train_step`.
- [tpt-llm-gpu](../tpt-llm-gpu/README.md): a `MatmulBackend` for GPU products.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
