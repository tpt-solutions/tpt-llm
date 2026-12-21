# tpt-llm-gpu

GPU matrix-multiply backend for [tpt-llm](../../README.md). `GpuMatmul` implements the `MatmulBackend` trait from `tpt-llm-core` on a device found through [tpt-gpu-primitives](https://github.com/tpt-solutions/tpt-gpu). CUDA and cuBLAS are loaded at runtime, so building the crate needs no C toolchain step.

Part of the tpt-llm workspace. Status: experimental. Depends on a git dependency and on upstream fixes, so it is not publishable to crates.io yet.

## What it provides

- **`GpuMatmul::detect()`** returns `Some(GpuMatmul)` when a usable device is found, and `None` otherwise. Callers then fall back to `tpt_llm_model::CpuBackend`.
- **`GpuMatmul::backend_name()`** reports which backend was selected.
- An implementation of `MatmulBackend`, so the training path in `tpt-llm-grad` can run its matrix products on the GPU through `Tape::with_backend`.

## Features

| Feature | Effect |
|---|---|
| `cuda` | Enables the CUDA path through `tpt-gpu-primitives/cuda`. Without it, `detect()` returns `None`. |

## Upstream

`Cargo.lock` pins tpt-gpu to commit `77a003b` on master. That commit carries the three CUDA fixes that used to live in `patches/tpt-gpu-cuda-fixes.patch`: `dynlink` declared before `cuda`, the primary context, and device pointers for cuBLAS. It also carries the fixes for the attention, conv2d and conv3d vendor paths and for gemm with `beta` set (C was never uploaded). No local `[patch]` is needed. Build with `--features cuda`.

`GpuMatmul` calls tpt-gpu's gemm with `beta = 0`. `GpuLm` has its own cuBLAS wrapper and does not call tpt-gpu at all.

## Verification

On an RTX 3050, the GEMM result matched the CPU result with a maximum error of 4e-7. With the pinned tpt-gpu, the `cuda` tests of tpt-gpu-primitives pass (96 and 20, single-threaded), and so do the tpt-llm GPU suites.

End to end: `tpt-llm train --config examples/configs/transformer-gpu.toml` with `--features cuda` ran 1000 steps on the RTX 3050 with 0 matmul fallbacks to the CPU. Train loss fell from 6.69 to 0.034; the run took about 15 minutes wall time. That is one run, not a benchmark, and it was not timed against the CPU in the same session.

## Usage

```rust
use tpt_llm_gpu::GpuMatmul;

match GpuMatmul::detect() {
    Some(gpu) => println!("using {}", gpu.backend_name()),
    None => println!("no GPU backend; using the CPU"),
}
```

Enable it from the CLI with `cargo run -p tpt-llm --features gpu -- train ... --gpu`, or `--features cuda` for the CUDA path.

## Related crates

- [tpt-llm-core](../tpt-llm-core/README.md): the `MatmulBackend` trait.
- [tpt-llm-grad](../tpt-llm-grad/README.md): the autodiff tape that uses it.
- [tpt-llm](../tpt-llm/README.md): the CLI, which exposes it through `--gpu`.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option. The `tpt-gpu` dependency is licensed under `LLVM-exception` with an MIT arm.
