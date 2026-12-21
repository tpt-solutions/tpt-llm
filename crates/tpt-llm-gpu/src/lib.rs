//! GPU matmul backend for tpt-llm, routed through tpt-gpu-primitives.
//!
//! [`GpuMatmul`] implements [`MatmulBackend`] on a device found by
//! `VendorBackend::detect`. CUDA is loaded at runtime (`nvcuda`, cuBLAS), so no C
//! build step is needed. Without the `cuda` feature, or without a usable device,
//! [`GpuMatmul::detect`] returns `None` and callers use `tpt_llm_model::CpuBackend`.
//!
//! # Upstream fixes
//! At tpt-gpu `849117b` the `cuda` path does not work on this machine. It needs three
//! changes, which are in `patches/tpt-gpu-cuda-fixes.patch` in this repository:
//! `dynlink` must be declared before `cuda` (the `sym!` macro), the backend must use
//! the device's primary context (cuBLAS fails with a separately created context), and
//! `cublasSgemm` must receive device pointers, not host pointers. Until those land
//! upstream, apply the patch to a fork and point a `[patch]` entry at it.
//! `patches/tpt-gpu-no-silent-zeros.patch` (against `e55071e`) also stops tpt-gpu's elementwise
//! kernels from returning zeros silently.
//!
//! # Transformer forward and backward pass
//! [`GpuLm`] does not use tpt-gpu's kernels. It runs the forward and backward pass with its own
//! CUDA C kernels (compiled at runtime with NVRTC) and cuBLAS for the matrix products. It needs
//! no upstream fix. The `cuda` feature only controls the tpt-gpu [`GpuMatmul`] path.
#![warn(missing_docs)]
#![deny(unsafe_code)]

/// Raw CUDA driver, NVRTC and cuBLAS calls. The only module that uses `unsafe`.
#[allow(unsafe_code)]
pub mod cuda;
pub mod forward;
mod kernels;

pub use cuda::{CudaError, Device};
pub use forward::GpuLm;

use tpt_gpu_primitives::memory::{BufferFlags, GpuBuffer, Shape};
use tpt_gpu_primitives::vendor::{VendorBackend, VendorLibrary};
use tpt_gpu_primitives::DType;
use tpt_llm_core::adapters::{BackendError, MatmulBackend};

/// Matrix multiply on a GPU device.
#[derive(Debug)]
pub struct GpuMatmul {
    backend: VendorBackend,
}

impl GpuMatmul {
    /// Detects a device with GEMM support. Returns `None` when there is none.
    pub fn detect() -> Option<Self> {
        let backend = VendorBackend::detect();
        if backend.is_available() && backend.supports_gemm() {
            Some(GpuMatmul { backend })
        } else {
            None
        }
    }

    /// Name of the active backend, for example `CUDA`.
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }
}

impl MatmulBackend for GpuMatmul {
    fn matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if a.len() != m * k || b.len() != k * n || out.len() != m * n {
            return Err(BackendError::ShapeMismatch);
        }
        let flags = BufferFlags::STORAGE;
        let mut ga = GpuBuffer::<f32>::new(Shape::dim2(m, k), DType::F32, flags)
            .map_err(|_| BackendError::Device)?;
        let mut gb = GpuBuffer::<f32>::new(Shape::dim2(k, n), DType::F32, flags)
            .map_err(|_| BackendError::Device)?;
        let mut gc = GpuBuffer::<f32>::new(Shape::dim2(m, n), DType::F32, flags)
            .map_err(|_| BackendError::Device)?;
        ga.copy_from_host(a).map_err(|_| BackendError::Device)?;
        gb.copy_from_host(b).map_err(|_| BackendError::Device)?;
        self.backend
            .gemm(&ga, &gb, &mut gc, 1.0, 0.0, m, n, k)
            .map_err(|_| BackendError::Device)?;
        gc.copy_to_host(out).map_err(|_| BackendError::Device)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    out[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        out
    }

    #[test]
    fn gpu_matmul_matches_cpu_reference() {
        let Some(mut gpu) = GpuMatmul::detect() else {
            eprintln!("no GPU backend available; skipping");
            return;
        };
        let (m, k, n) = (64usize, 32usize, 48usize);
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32) * 0.1 - 0.6).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32) * 0.2 - 0.5).collect();
        let mut out = vec![0.0f32; m * n];
        gpu.matmul(&a, &b, &mut out, m, k, n).expect("gpu matmul");
        let want = reference(&a, &b, m, k, n);
        for (x, y) in out.iter().zip(&want) {
            assert!((x - y).abs() < 1e-4, "gpu {x} vs cpu {y}");
        }
    }

    #[test]
    fn rejects_mismatched_shapes_without_touching_the_device() {
        // Shape validation runs before any device call, so this needs no GPU.
        let mut gpu = GpuMatmul {
            backend: VendorBackend::None,
        };
        let mut out = [0.0f32; 4];
        assert_eq!(
            gpu.matmul(&[0.0; 3], &[0.0; 4], &mut out, 2, 2, 2),
            Err(BackendError::ShapeMismatch)
        );
    }
}
