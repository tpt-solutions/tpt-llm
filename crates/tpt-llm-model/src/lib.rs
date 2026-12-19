//! Compile-time shape-checked model architectures for tpt-llm.
//!
//! Every layer is a [`Module`] over [`Matrix`] types whose dimensions are const
//! generics. Connecting a layer to one with the wrong width is a compile error;
//! see `tests/ui/` for the cases that must fail to build.
//!
//! Implemented: `Linear`, `RmsNorm`, causal single-head self-attention, a GELU
//! MLP and a pre-norm transformer block. Mamba, RWKV and hybrid blocks are not
//! written yet. Lowering to tpt-gpu and tpt-crucible goes through the
//! adapter traits in `tpt-llm-core` and is not implemented.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

#[cfg(feature = "crucible")]
pub mod crucible;

pub mod rwkv;
pub mod ssm;
pub mod train;

pub use rwkv::RwkvBlock;
pub use ssm::{HybridBlock, MambaBlock};

use tpt_llm_core::adapters::{BackendError, MatmulBackend};
use tpt_llm_core::{Matrix, Module};
use tpt_llm_rt::Rng;

/// `out[M x N] = a[M x K] * b[K x N]`. Mismatched `K` does not compile.
pub fn matmul<const M: usize, const K: usize, const N: usize>(
    a: &Matrix<f32, M, K>,
    b: &Matrix<f32, K, N>,
) -> Matrix<f32, M, N> {
    let mut out = Matrix::<f32, M, N>::zeros();
    for i in 0..M {
        for p in 0..K {
            let aip = a.0[i][p];
            for j in 0..N {
                out.0[i][j] = libm::fmaf(aip, b.0[p][j], out.0[i][j]);
            }
        }
    }
    out
}

/// Transpose of `a`.
pub fn transpose<const R: usize, const C: usize>(a: &Matrix<f32, R, C>) -> Matrix<f32, C, R> {
    let mut out = Matrix::<f32, C, R>::zeros();
    for r in 0..R {
        for c in 0..C {
            out.0[c][r] = a.0[r][c];
        }
    }
    out
}

/// Element-wise sum.
pub fn add<const R: usize, const C: usize>(
    a: &Matrix<f32, R, C>,
    b: &Matrix<f32, R, C>,
) -> Matrix<f32, R, C> {
    let mut out = *a;
    for r in 0..R {
        for c in 0..C {
            out.0[r][c] += b.0[r][c];
        }
    }
    out
}

/// Row-wise RMS normalization of one token vector.
pub(crate) fn rms_row<const D: usize>(norm: &RmsNorm<D>, x: &[f32; D]) -> [f32; D] {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / D as f32;
    let inv = 1.0 / libm::sqrtf(ms + norm.eps);
    let mut out = [0.0f32; D];
    for d in 0..D {
        out[d] = x[d] * inv * norm.gain[d];
    }
    out
}

/// SiLU (swish): `x * sigmoid(x)`.
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + libm::expf(-x))
}

/// Softplus, `ln(1 + e^x)`, computed without overflow for large `x`.
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        libm::log1pf(libm::expf(x))
    }
}

/// Fully connected layer: `y = x W + b`, input `[N x I]`, output `[N x O]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Linear<const I: usize, const O: usize> {
    /// Weights, `[I x O]`.
    pub weight: Matrix<f32, I, O>,
    /// Bias, one per output feature.
    pub bias: [f32; O],
}

impl<const I: usize, const O: usize> Linear<I, O> {
    /// Uniform init in `(-1, 1) / sqrt(I)`, drawn from `rng`.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        let scale = 1.0 / libm::sqrtf(I as f32);
        let mut weight = Matrix::<f32, I, O>::zeros();
        for row in weight.0.iter_mut() {
            for w in row.iter_mut() {
                *w = (rng.next_f32() * 2.0 - 1.0) * scale;
            }
        }
        Linear {
            weight,
            bias: [0.0; O],
        }
    }
}

impl<const N: usize, const I: usize, const O: usize> Module<Matrix<f32, N, I>, Matrix<f32, N, O>>
    for Linear<I, O>
{
    fn forward(&self, input: &Matrix<f32, N, I>) -> Matrix<f32, N, O> {
        let mut out = matmul(input, &self.weight);
        for row in out.0.iter_mut() {
            for (y, &b) in row.iter_mut().zip(self.bias.iter()) {
                *y += b;
            }
        }
        out
    }
}

/// RMS normalization over each row, with a learned gain.
#[derive(Clone, Debug, PartialEq)]
pub struct RmsNorm<const D: usize> {
    /// Per-feature gain.
    pub gain: [f32; D],
    /// Added to the mean square before the square root.
    pub eps: f32,
}

impl<const D: usize> Default for RmsNorm<D> {
    fn default() -> Self {
        RmsNorm {
            gain: [1.0; D],
            eps: 1e-5,
        }
    }
}

impl<const N: usize, const D: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>> for RmsNorm<D> {
    fn forward(&self, input: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let mut out = *input;
        for row in out.0.iter_mut() {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / D as f32;
            let inv = 1.0 / libm::sqrtf(ms + self.eps);
            for (v, &g) in row.iter_mut().zip(self.gain.iter()) {
                *v = *v * inv * g;
            }
        }
        out
    }
}

/// Single-head causal self-attention with separate Q, K, V and output projections.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalSelfAttention<const D: usize> {
    /// Query projection.
    pub wq: Linear<D, D>,
    /// Key projection.
    pub wk: Linear<D, D>,
    /// Value projection.
    pub wv: Linear<D, D>,
    /// Output projection.
    pub wo: Linear<D, D>,
}

impl<const D: usize> CausalSelfAttention<D> {
    /// Random initialization.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        CausalSelfAttention {
            wq: Linear::init(rng),
            wk: Linear::init(rng),
            wv: Linear::init(rng),
            wo: Linear::init(rng),
        }
    }
}

impl<const N: usize, const D: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>>
    for CausalSelfAttention<D>
{
    fn forward(&self, x: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let q: Matrix<f32, N, D> = self.wq.forward(x);
        let k: Matrix<f32, N, D> = self.wk.forward(x);
        let v: Matrix<f32, N, D> = self.wv.forward(x);

        let mut scores: Matrix<f32, N, N> = matmul(&q, &transpose(&k));
        let scale = 1.0 / libm::sqrtf(D as f32);
        for (i, row) in scores.0.iter_mut().enumerate() {
            // Causal mask: position i attends to j <= i only.
            let mut max = f32::NEG_INFINITY;
            for (j, s) in row.iter_mut().enumerate() {
                *s = if j <= i {
                    *s * scale
                } else {
                    f32::NEG_INFINITY
                };
                max = max.max(*s);
            }
            let mut total = 0.0;
            for s in row.iter_mut() {
                *s = libm::expf(*s - max);
                total += *s;
            }
            for s in row.iter_mut() {
                *s /= total;
            }
        }

        let mixed: Matrix<f32, N, D> = matmul(&scores, &v);
        self.wo.forward(&mixed)
    }
}

/// Two-layer feed-forward block with tanh-approximated GELU.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp<const D: usize, const H: usize> {
    /// Up projection, `D -> H`.
    pub up: Linear<D, H>,
    /// Down projection, `H -> D`.
    pub down: Linear<H, D>,
}

impl<const D: usize, const H: usize> Mlp<D, H> {
    /// Random initialization.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        Mlp {
            up: Linear::init(rng),
            down: Linear::init(rng),
        }
    }
}

/// GELU, tanh approximation: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + libm::tanhf(C * (x + 0.044_715 * x * x * x)))
}

impl<const N: usize, const D: usize, const H: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>>
    for Mlp<D, H>
{
    fn forward(&self, x: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let mut h: Matrix<f32, N, H> = self.up.forward(x);
        for row in h.0.iter_mut() {
            for v in row.iter_mut() {
                *v = gelu(*v);
            }
        }
        self.down.forward(&h)
    }
}

/// Pre-norm transformer block: `x + Attn(Norm(x))`, then `x + Mlp(Norm(x))`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformerBlock<const D: usize, const H: usize> {
    /// Norm before attention.
    pub norm1: RmsNorm<D>,
    /// Causal self-attention.
    pub attn: CausalSelfAttention<D>,
    /// Norm before the MLP.
    pub norm2: RmsNorm<D>,
    /// Feed-forward block.
    pub mlp: Mlp<D, H>,
}

impl<const D: usize, const H: usize> TransformerBlock<D, H> {
    /// Random initialization with unit norm gains.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        TransformerBlock {
            norm1: RmsNorm::default(),
            attn: CausalSelfAttention::init(rng),
            norm2: RmsNorm::default(),
            mlp: Mlp::init(rng),
        }
    }
}

impl<const N: usize, const D: usize, const H: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>>
    for TransformerBlock<D, H>
{
    fn forward(&self, x: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let a = self.attn.forward(&self.norm1.forward(x));
        let x = add(x, &a);
        let m = self.mlp.forward(&self.norm2.forward(&x));
        add(&x, &m)
    }
}

/// CPU implementation of [`MatmulBackend`], the reference for other backends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuBackend;

impl MatmulBackend for CpuBackend {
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
        out.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..m {
            for p in 0..k {
                let aip = a[i * k + p];
                for j in 0..n {
                    out[i * n + j] = libm::fmaf(aip, b[p * n + j], out[i * n + j]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use tpt_llm_rt::SplitMix64;

    fn input<const N: usize, const D: usize>(seed: u64) -> Matrix<f32, N, D> {
        let mut rng = SplitMix64::new(seed);
        let mut m = Matrix::<f32, N, D>::zeros();
        for row in m.0.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_f32() * 2.0 - 1.0;
            }
        }
        m
    }

    #[test]
    fn matmul_matches_hand_computed() {
        let a = Matrix([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let b = Matrix([[7.0f32, 8.0], [9.0, 10.0], [11.0, 12.0]]);
        let c: Matrix<f32, 2, 2> = matmul(&a, &b);
        assert_eq!(c, Matrix([[58.0, 64.0], [139.0, 154.0]]));
    }

    #[test]
    fn cpu_backend_agrees_with_typed_matmul() {
        let a = input::<3, 4>(1);
        let b = input::<4, 2>(2);
        let typed: Matrix<f32, 3, 2> = matmul(&a, &b);
        let mut out = [0.0f32; 6];
        CpuBackend
            .matmul(&flat(&a.0), &flat(&b.0), &mut out, 3, 4, 2)
            .expect("shapes agree");
        for (x, y) in out.iter().zip(flat(&typed.0).iter()) {
            assert!((x - y).abs() < 1e-6);
        }
        assert_eq!(
            CpuBackend.matmul(&[0.0; 5], &flat(&b.0), &mut out, 3, 4, 2),
            Err(BackendError::ShapeMismatch)
        );
    }

    fn flat<const R: usize, const C: usize>(m: &[[f32; C]; R]) -> std::vec::Vec<f32> {
        m.iter().flat_map(|r| r.iter().copied()).collect()
    }

    #[test]
    fn rmsnorm_gives_unit_rms() {
        let x = input::<2, 8>(3);
        let y = RmsNorm::<8>::default().forward(&x);
        for row in y.0.iter() {
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / 8.0;
            assert!((ms - 1.0).abs() < 1e-3, "mean square {ms}");
        }
    }

    #[test]
    fn attention_is_causal() {
        // Changing a later token must not change earlier outputs.
        let mut rng = SplitMix64::new(11);
        let attn = CausalSelfAttention::<4>::init(&mut rng);
        let x = input::<5, 4>(4);
        let mut x2 = x;
        x2.0[4] = [9.0, -9.0, 9.0, -9.0];
        let y1 = attn.forward(&x);
        let y2 = attn.forward(&x2);
        for i in 0..4 {
            for c in 0..4 {
                assert!((y1.0[i][c] - y2.0[i][c]).abs() < 1e-5, "row {i} changed");
            }
        }
    }

    #[test]
    fn transformer_block_preserves_shape_and_is_finite() {
        let mut rng = SplitMix64::new(5);
        let block = TransformerBlock::<8, 16>::init(&mut rng);
        let x = input::<6, 8>(6);
        let y: Matrix<f32, 6, 8> = block.forward(&x);
        assert!(y.0.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn gelu_reference_points() {
        assert!(gelu(0.0).abs() < 1e-7);
        assert!((gelu(3.0) - 2.9964).abs() < 1e-3);
        assert!(gelu(-3.0).abs() < 1e-2);
    }
}
