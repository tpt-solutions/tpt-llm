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

## Upstream fixes required

At tpt-gpu commit `849117b` the `cuda` path does not work on this machine. Three changes are needed, and they are in [`patches/tpt-gpu-cuda-fixes.patch`](../../patches/tpt-gpu-cuda-fixes.patch):

1. `dynlink` must be declared before `cuda`, because of the `sym!` macro.
2. The backend must use the device's primary context. cuBLAS fails with a separately created context.
3. `cublasSgemm` must receive device pointers, not host pointers.

A fourth set of fixes is not in that patch. It covers the attention, conv2d and conv3d vendor paths, and the gemm path when `beta` is not zero (C was never uploaded). They are committed on the local tpt-gpu branch `fix/cuda-device-buffers` (commit `80ba6bc`, on top of `e55071e`). They are not pushed upstream yet. `GpuMatmul` calls tpt-gpu's gemm with `beta = 0`, so the gemm part of the fourth set does not change it. `GpuLm` has its own cuBLAS wrapper and does not call tpt-gpu at all. The attention and conv tests upstream do need the fourth set.

Until these land upstream, apply the patch to a local copy of tpt-gpu and point a `[patch]` entry at it:

```sh
git clone https://github.com/tpt-solutions/tpt-gpu ../tpt-gpu
cd ../tpt-gpu
git checkout 849117b
git apply ../tpt-llm/patches/tpt-gpu-cuda-fixes.patch
```

Then, in the tpt-llm workspace `Cargo.toml`, add a patch entry that points at the local copy:

```toml
[patch."https://github.com/tpt-solutions/tpt-gpu"]
tpt-gpu-primitives = { path = "../tpt-gpu/crates/tpt-gpu-primitives" }
```

Build with `--features cuda`. Remove the patch entry once the fixes are merged upstream.

The patch was checked against commit `849117b`: it applies cleanly, and `cargo check -p tpt-gpu-primitives --features cuda` passes on the patched tree. That check compiles the code; it does not run a GPU.

## Verification

On an RTX 3050, the GEMM result matched the CPU result with a maximum error of 4e-7 after the patch was applied. The `cuda` gemm tests pass. Attention and conv2d/conv3d vendor-path tests still fail; see `TODO.md`.

End to end: `tpt-llm train --config examples/configs/transformer-gpu.toml` with `--features cuda` and the patch applied ran 1000 steps on the RTX 3050 with 0 matmul fallbacks to the CPU. Train loss fell from 6.69 to 0.034; the run took about 15 minutes wall time. That is one run, not a benchmark, and it was not timed against the CPU in the same session.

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
