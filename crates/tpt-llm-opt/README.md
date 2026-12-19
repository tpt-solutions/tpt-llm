# tpt-llm-opt

Numerically explicit optimizers for [tpt-llm](../../README.md): AdamW, Lion, Sophia and Muon, plus the reduced-precision rounding functions they use.

Part of the tpt-llm workspace. Status: early. Each optimizer is tested against its update rule. Formal proofs of the update rules (planned with tpt-telos) are not written yet.

## Optimizers

| Type | Notes |
|---|---|
| `AdamW` | Decoupled weight decay. Takes `with_precision` for reduced-precision training: parameters are stored at reduced precision with an f32 master copy. Moments stay f32. |
| `Lion` | Sign-based update. |
| `Sophia` | Second-order-style update with `update_hessian` to refresh the curvature estimate. |
| `Muon<const R: usize, const C: usize>` | Newton–Schulz orthogonalisation, shape-aware through `Matrix<R, C>`. |

Each optimizer implements `Optimizer<[f32]>` from `tpt-llm-core`, so `train_step` in `tpt-llm-grad` and `tpt-llm-model` can take any of them.

## Usage

```rust
use tpt_llm_opt::AdamW;
use tpt_llm_core::Optimizer;

let mut opt = AdamW::new(3e-4, 0.1);   // learning rate, weight decay
let mut params = vec![0.0_f32; 16];
let grads = vec![0.5_f32; 16];
opt.step(&mut params[..], &grads[..]);
```

Public fields on `AdamW` (`lr`, `beta1`, `beta2`, `eps`, …) can be set directly.

## Numerics

- The second-moment and update terms use fused multiply-add (`libm::fmaf`), so each step rounds once where the formula has one multiply-add.
- Epsilon sits after the square root (AdamW) or after the Hessian scaling (Sophia), as in the reference papers.
- `round_bf16`, `round_f16` and `round_e4m3` emulate bf16, fp16 and FP8 E4M3 storage. `Precision` selects which one is used.

A note on precision: a bf16 second moment with `beta2 = 0.999` does not move, which is why moments are kept in f32. Lion, Sophia and Muon do not yet accept a `Precision` setting.

## Features

None. Depends on `tpt-llm-core` and `libm`; the crate is `no_std`.

## Related crates

- [tpt-llm-core](../tpt-llm-core/README.md): the `Optimizer` trait.
- [tpt-llm-grad](../tpt-llm-grad/README.md): the training loop that calls these.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
