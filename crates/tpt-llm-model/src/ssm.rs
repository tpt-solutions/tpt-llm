//! Mamba (selective state-space) block and a hybrid attention + Mamba block.
//!
//! The scan is the sequential recurrence, one token at a time. Mamba's parallel
//! scan computes the same values faster on hardware, and it is not implemented
//! here. [`MambaState`] lets a caller decode one token at a time, and the
//! full-sequence forward is defined as repeated `step` calls.
//!
//! Simplifications against the Mamba paper: the inner width equals the model width
//! (no 2x expansion, so the gate and input projections are separate `Linear`s), and
//! the step size `delta` is produced per channel from the input. The discretization
//! is the paper's: `A_bar = exp(delta * A)`, `B_bar * x = delta * B * x`.

use tpt_llm_core::{Matrix, Module};
use tpt_llm_rt::Rng;

use crate::{rms_row, silu, softplus, Linear, RmsNorm, TransformerBlock};

/// Width of the causal depthwise convolution before the SSM.
pub const CONV_K: usize = 4;

fn linear_vec<const I: usize, const O: usize>(l: &Linear<I, O>, x: &[f32; I]) -> [f32; O] {
    let mut out = l.bias;
    for (i, &xi) in x.iter().enumerate() {
        for (o, y) in out.iter_mut().enumerate() {
            *y = libm::fmaf(xi, l.weight.0[i][o], *y);
        }
    }
    out
}

/// Per-sequence recurrent state for a [`MambaBlock`].
#[derive(Clone, Debug, PartialEq)]
pub struct MambaState<const D: usize, const S: usize> {
    /// The last `CONV_K - 1` conv inputs, oldest first.
    conv: [[f32; D]; CONV_K - 1],
    /// SSM hidden state, `[D][S]`.
    h: [[f32; S]; D],
}

impl<const D: usize, const S: usize> Default for MambaState<D, S> {
    fn default() -> Self {
        MambaState {
            conv: [[0.0; D]; CONV_K - 1],
            h: [[0.0; S]; D],
        }
    }
}

/// Mamba block: `x + out_proj(SSM(conv(x_proj(u))) * silu(z_proj(u)))`, with `u = RMSNorm(x)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MambaBlock<const D: usize, const S: usize> {
    /// Pre-norm.
    pub norm: RmsNorm<D>,
    /// Input branch projection.
    pub x_proj: Linear<D, D>,
    /// Gate branch projection.
    pub z_proj: Linear<D, D>,
    /// Depthwise causal conv weights, `[channel][tap]`, taps oldest first.
    pub conv_w: [[f32; CONV_K]; D],
    /// Depthwise conv bias.
    pub conv_b: [f32; D],
    /// Per-channel step-size projection.
    pub delta_proj: Linear<D, D>,
    /// Input-dependent `B` projection.
    pub b_proj: Linear<D, S>,
    /// Input-dependent `C` projection.
    pub c_proj: Linear<D, S>,
    /// `log(-A)`, so `A = -exp(a_log) < 0` keeps the recurrence stable.
    pub a_log: [[f32; S]; D],
    /// Skip connection weight per channel.
    pub d_skip: [f32; D],
    /// Output projection.
    pub out_proj: Linear<D, D>,
}

impl<const D: usize, const S: usize> MambaBlock<D, S> {
    /// Random initialization. `A` starts at -1..-S (the S4D-real initialization).
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        let mut a_log = [[0.0f32; S]; D];
        for row in a_log.iter_mut() {
            for (s, v) in row.iter_mut().enumerate() {
                *v = libm::logf((s + 1) as f32);
            }
        }
        let mut conv_w = [[0.0f32; CONV_K]; D];
        for row in conv_w.iter_mut() {
            for w in row.iter_mut() {
                *w = (rng.next_f32() * 2.0 - 1.0) * 0.5;
            }
        }
        MambaBlock {
            norm: RmsNorm::default(),
            x_proj: Linear::init(rng),
            z_proj: Linear::init(rng),
            conv_w,
            conv_b: [0.0; D],
            delta_proj: Linear::init(rng),
            b_proj: Linear::init(rng),
            c_proj: Linear::init(rng),
            a_log,
            d_skip: [1.0; D],
            out_proj: Linear::init(rng),
        }
    }

    /// Advances one token. `u` is the already-normalized input. Returns the block's
    /// contribution for this token (before the residual add).
    pub fn step_normed(&self, st: &mut MambaState<D, S>, u: &[f32; D]) -> [f32; D] {
        let xp = linear_vec(&self.x_proj, u);
        let z = linear_vec(&self.z_proj, u);

        // Causal depthwise conv over the last CONV_K inputs, then SiLU.
        let mut xc = [0.0f32; D];
        for d in 0..D {
            let mut acc = self.conv_b[d];
            for k in 0..CONV_K - 1 {
                acc = libm::fmaf(self.conv_w[d][k], st.conv[k][d], acc);
            }
            acc = libm::fmaf(self.conv_w[d][CONV_K - 1], xp[d], acc);
            xc[d] = silu(acc);
        }
        st.conv.rotate_left(1);
        st.conv[CONV_K - 2] = xp;

        // Input-dependent selection parameters.
        let delta_raw = linear_vec(&self.delta_proj, &xc);
        let b = linear_vec(&self.b_proj, &xc);
        let c = linear_vec(&self.c_proj, &xc);

        // Selective scan.
        let mut y = [0.0f32; D];
        for d in 0..D {
            let delta = softplus(delta_raw[d]);
            let mut acc = 0.0f32;
            for s in 0..S {
                let a = -libm::expf(self.a_log[d][s]);
                let a_bar = libm::expf(delta * a);
                st.h[d][s] = libm::fmaf(a_bar, st.h[d][s], delta * b[s] * xc[d]);
                acc = libm::fmaf(c[s], st.h[d][s], acc);
            }
            y[d] = libm::fmaf(self.d_skip[d], xc[d], acc);
        }

        // Gate and project out.
        let mut gated = [0.0f32; D];
        for d in 0..D {
            gated[d] = y[d] * silu(z[d]);
        }
        linear_vec(&self.out_proj, &gated)
    }

    /// Advances one raw (un-normalized) token with the residual, for incremental decoding.
    pub fn step(&self, st: &mut MambaState<D, S>, x: &[f32; D]) -> [f32; D] {
        let u = rms_row(&self.norm, x);
        let delta = self.step_normed(st, &u);
        let mut out = *x;
        for (o, d) in out.iter_mut().zip(delta.iter()) {
            *o += d;
        }
        out
    }
}

impl<const N: usize, const D: usize, const S: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>>
    for MambaBlock<D, S>
{
    fn forward(&self, input: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let mut st = MambaState::<D, S>::default();
        let mut out = Matrix::<f32, N, D>::zeros();
        for (t, row) in input.0.iter().enumerate() {
            out.0[t] = self.step(&mut st, row);
        }
        out
    }
}

/// Hybrid block: causal attention followed by a Mamba block, each with its own residual.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridBlock<const D: usize, const H: usize, const S: usize> {
    /// Attention sub-block.
    pub attn: TransformerBlock<D, H>,
    /// Mamba sub-block.
    pub ssm: MambaBlock<D, S>,
}

impl<const D: usize, const H: usize, const S: usize> HybridBlock<D, H, S> {
    /// Random initialization.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        HybridBlock {
            attn: TransformerBlock::init(rng),
            ssm: MambaBlock::init(rng),
        }
    }
}

impl<const N: usize, const D: usize, const H: usize, const S: usize>
    Module<Matrix<f32, N, D>, Matrix<f32, N, D>> for HybridBlock<D, H, S>
{
    fn forward(&self, x: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let mid: Matrix<f32, N, D> = self.attn.forward(x);
        self.ssm.forward(&mid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_rt::SplitMix64;

    fn tokens<const N: usize, const D: usize>(seed: u64) -> Matrix<f32, N, D> {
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
    fn forward_equals_stepwise_decoding() {
        let mut rng = SplitMix64::new(21);
        let block = MambaBlock::<8, 4>::init(&mut rng);
        let x = tokens::<10, 8>(3);
        let full = block.forward(&x);
        let mut st = MambaState::<8, 4>::default();
        for t in 0..10 {
            let y = block.step(&mut st, &x.0[t]);
            for d in 0..8 {
                assert!((y[d] - full.0[t][d]).abs() < 1e-6, "token {t} channel {d}");
            }
        }
    }

    #[test]
    fn mamba_is_causal() {
        let mut rng = SplitMix64::new(22);
        let block = MambaBlock::<8, 4>::init(&mut rng);
        let x = tokens::<8, 8>(4);
        let mut changed = x;
        changed.0[6] = [5.0; 8];
        let a = block.forward(&x);
        let b = block.forward(&changed);
        for t in 0..6 {
            assert_eq!(a.0[t], b.0[t], "token {t} changed by a later input");
        }
    }

    #[test]
    fn mamba_state_stays_bounded_on_long_input() {
        // A_bar = exp(delta * A) with A < 0 and delta > 0 keeps |h| bounded for bounded inputs.
        let mut rng = SplitMix64::new(23);
        let block = MambaBlock::<4, 3>::init(&mut rng);
        let mut st = MambaState::<4, 3>::default();
        for _ in 0..2000 {
            let y = block.step(&mut st, &[1.0, -1.0, 0.5, 0.0]);
            assert!(y.iter().all(|v| v.is_finite()));
        }
        assert!(st.h.iter().flatten().all(|v| v.abs() < 1e3));
    }

    #[test]
    fn hybrid_has_expected_shape_and_is_finite() {
        let mut rng = SplitMix64::new(24);
        let block = HybridBlock::<8, 16, 4>::init(&mut rng);
        let y: Matrix<f32, 6, 8> = block.forward(&tokens::<6, 8>(5));
        assert!(y.0.iter().flatten().all(|v| v.is_finite()));
    }
}
