# Changelog

All notable changes to `tpt-llm-gpu` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- GEMM on CUDA through tpt-gpu-primitives, behind the `cuda` feature. Requires the upstream fixes in `patches/tpt-gpu-cuda-fixes.patch`.
- `GpuMatmul::detect` and `backend_name`, with CPU fallback when no device is found.
- `MatmulBackend` implementation, used by the autodiff tape through `Tape::with_backend`.
