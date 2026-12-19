# tpt-llm-model

Compile-time shape-checked model architectures for [tpt-llm](../../README.md). Every layer is a `Module` over `Matrix` types whose dimensions are const generics, so wiring a layer to one of the wrong width is a compile error.

Part of the tpt-llm workspace. Status: early. These are CPU reference implementations. The training path for transformers, Mamba and RWKV lives in [tpt-llm-grad](../tpt-llm-grad/README.md), which is checked against these.

## Architectures

| Type | Description |
|---|---|
| `Linear<I, O>` | Affine layer. |
| `RmsNorm<D>` | RMS normalisation. |
| `CausalSelfAttention<D>` | Single-head causal self-attention. |
| `Mlp<D, H>` | GELU MLP. |
| `TransformerBlock<D, H>` | Pre-norm transformer block. |
| `MambaBlock<D, S>` | Selective state-space block, with a streaming `step` API. Sequential scan, not parallel. |
| `RwkvBlock<D>` | RWKV-4 time- and channel-mix block with the stable WKV recurrence. Streaming `step` API. |
| `HybridBlock<D, H, S>` | Attention followed by Mamba. |
| `BigramMlp` | Embedding, GELU MLP and softmax, with a hand-written backward pass checked by finite differences. |

Simplifications are documented in `src/ssm.rs` and `src/rwkv.rs`. The forward pass of a sequence equals stepwise decoding through `step`, and this is tested.

## Usage

```rust
use tpt_llm_model::TransformerBlock;
```

Each `init` takes an RNG implementing `tpt_llm_rt::Rng`:

```rust
use tpt_llm_model::TransformerBlock;
use tpt_llm_rt::SplitMix64;

let mut rng = SplitMix64::new(1);
let block = TransformerBlock::<64, 256>::init(&mut rng);
```

The dimensions are in the type. Feeding a block a matrix with the wrong width does not compile; `tests/ui/` holds the cases that must fail:

- `block_dim_mismatch.rs`
- `linear_input_width_mismatch.rs`
- `matmul_inner_dim_mismatch.rs`

They are run by `tests/compile_fail.rs` through `trybuild`.

## Backends

- **`CpuBackend`** implements `MatmulBackend` from `tpt-llm-core`. It is the fallback used when no GPU is available.
- **`lower_transformer_block`** (feature `crucible`) lowers a block to a TPT-IR graph for tpt-crucible. The graph is validated and round-trips. The backend that executes it is in tpt-crucible and has not been tested here.

Lowering to tpt-gpu is not implemented; only the matmul goes to the GPU, through `tpt-llm-gpu`.

## Features

| Feature | Effect |
|---|---|
| `crucible` | Adds `lower_transformer_block` and the `crucible` module. Pulls in `tpt-crucible-common` as a git dependency. |

## Related crates

- [tpt-llm-core](../tpt-llm-core/README.md): the `Module` and `Matrix` types.
- [tpt-llm-opt](../tpt-llm-opt/README.md): the optimizers used by `train`.
- [tpt-llm-grad](../tpt-llm-grad/README.md): autodiff over the same architectures.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
