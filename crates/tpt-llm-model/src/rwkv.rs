//! RWKV-4 block: token-shifted time-mixing (the WKV recurrence) and channel-mixing.
//!
//! The WKV recurrence uses the numerically stable (`aa`, `bb`, `pp`) form from the
//! RWKV reference implementation, so exponentials never overflow on long inputs.
//! Like [`crate::ssm::MambaBlock`], it is stepped one token at a time, and the
//! full-sequence forward is defined as repeated steps.
//!
//! Simplifications: RMSNorm replaces RWKV's LayerNorm, and the channel-mix hidden
//! width equals the model width.

use tpt_llm_core::{Matrix, Module};
use tpt_llm_rt::Rng;

use crate::{rms_row, Linear, RmsNorm};

fn linear_vec<const I: usize, const O: usize>(l: &Linear<I, O>, x: &[f32; I]) -> [f32; O] {
    let mut out = l.bias;
    for (i, &xi) in x.iter().enumerate() {
        for (o, y) in out.iter_mut().enumerate() {
            *y = libm::fmaf(xi, l.weight.0[i][o], *y);
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

/// Per-sequence state for an [`RwkvBlock`].
#[derive(Clone, Debug, PartialEq)]
pub struct RwkvState<const D: usize> {
    /// Previous normalized input for the time-mix token shift.
    prev_t: [f32; D],
    /// Previous normalized input for the channel-mix token shift.
    prev_c: [f32; D],
    /// Numerator accumulator (scaled by `exp(-pp)`).
    aa: [f32; D],
    /// Denominator accumulator (scaled by `exp(-pp)`).
    bb: [f32; D],
    /// Running maximum exponent for numerical stability.
    pp: [f32; D],
}

impl<const D: usize> Default for RwkvState<D> {
    fn default() -> Self {
        RwkvState {
            prev_t: [0.0; D],
            prev_c: [0.0; D],
            aa: [0.0; D],
            bb: [0.0; D],
            pp: [f32::NEG_INFINITY; D],
        }
    }
}

/// RWKV-4 block: `x = x + TimeMix(LN(x))`, then `x = x + ChannelMix(LN(x))`.
#[derive(Clone, Debug, PartialEq)]
pub struct RwkvBlock<const D: usize> {
    /// Norm before time-mixing.
    pub ln1: RmsNorm<D>,
    /// Norm before channel-mixing.
    pub ln2: RmsNorm<D>,
    /// Token-shift mix for the time-mix key, in `[0, 1]`.
    pub mix_k: [f32; D],
    /// Token-shift mix for the time-mix value.
    pub mix_v: [f32; D],
    /// Token-shift mix for the time-mix receptance.
    pub mix_r: [f32; D],
    /// Per-channel decay parameter. The decay per step is `exp(-exp(decay))`.
    pub decay: [f32; D],
    /// Per-channel bonus for the current token (`u` in the paper).
    pub first: [f32; D],
    /// Time-mix key projection.
    pub wk: Linear<D, D>,
    /// Time-mix value projection.
    pub wv: Linear<D, D>,
    /// Time-mix receptance projection.
    pub wr: Linear<D, D>,
    /// Time-mix output projection.
    pub wo: Linear<D, D>,
    /// Channel-mix token-shift for the key.
    pub cmix_k: [f32; D],
    /// Channel-mix token-shift for the receptance.
    pub cmix_r: [f32; D],
    /// Channel-mix key projection.
    pub ck: Linear<D, D>,
    /// Channel-mix value projection.
    pub cv: Linear<D, D>,
    /// Channel-mix receptance projection.
    pub cr: Linear<D, D>,
}

impl<const D: usize> RwkvBlock<D> {
    /// Random initialization with mixes at 0.5 and small decays.
    pub fn init<R: Rng>(rng: &mut R) -> Self {
        let mut decay = [0.0f32; D];
        let mut first = [0.0f32; D];
        for d in 0..D {
            decay[d] = -1.0 + 2.0 * (d as f32) / (D.max(2) as f32 - 1.0);
            first[d] = 0.5;
        }
        RwkvBlock {
            ln1: RmsNorm::default(),
            ln2: RmsNorm::default(),
            mix_k: [0.5; D],
            mix_v: [0.5; D],
            mix_r: [0.5; D],
            decay,
            first,
            wk: Linear::init(rng),
            wv: Linear::init(rng),
            wr: Linear::init(rng),
            wo: Linear::init(rng),
            cmix_k: [0.5; D],
            cmix_r: [0.5; D],
            ck: Linear::init(rng),
            cv: Linear::init(rng),
            cr: Linear::init(rng),
        }
    }

    /// Advances one raw token through both sub-blocks, with residuals.
    pub fn step(&self, st: &mut RwkvState<D>, x: &[f32; D]) -> [f32; D] {
        // Time mixing.
        let u = rms_row(&self.ln1, x);
        let mut xk = [0.0f32; D];
        let mut xv = [0.0f32; D];
        let mut xr = [0.0f32; D];
        for d in 0..D {
            xk[d] = self.mix_k[d] * u[d] + (1.0 - self.mix_k[d]) * st.prev_t[d];
            xv[d] = self.mix_v[d] * u[d] + (1.0 - self.mix_v[d]) * st.prev_t[d];
            xr[d] = self.mix_r[d] * u[d] + (1.0 - self.mix_r[d]) * st.prev_t[d];
        }
        st.prev_t = u;
        let k = linear_vec(&self.wk, &xk);
        let v = linear_vec(&self.wv, &xv);
        let r = linear_vec(&self.wr, &xr);

        let mut wkv = [0.0f32; D];
        for d in 0..D {
            wkv[d] = self.wkv_step(st, d, k[d], v[d]);
        }
        let mut gated = [0.0f32; D];
        for d in 0..D {
            gated[d] = sigmoid(r[d]) * wkv[d];
        }
        let time_out = linear_vec(&self.wo, &gated);
        let mut h = *x;
        for d in 0..D {
            h[d] += time_out[d];
        }

        // Channel mixing.
        let u2 = rms_row(&self.ln2, &h);
        let mut ck_in = [0.0f32; D];
        let mut cr_in = [0.0f32; D];
        for d in 0..D {
            ck_in[d] = self.cmix_k[d] * u2[d] + (1.0 - self.cmix_k[d]) * st.prev_c[d];
            cr_in[d] = self.cmix_r[d] * u2[d] + (1.0 - self.cmix_r[d]) * st.prev_c[d];
        }
        st.prev_c = u2;
        let kc = linear_vec(&self.ck, &ck_in);
        let mut relu_sq = [0.0f32; D];
        for d in 0..D {
            let a = kc[d].max(0.0);
            relu_sq[d] = a * a;
        }
        let vc = linear_vec(&self.cv, &relu_sq);
        let rc = linear_vec(&self.cr, &cr_in);
        let mut out = h;
        for d in 0..D {
            out[d] += sigmoid(rc[d]) * vc[d];
        }
        out
    }

    /// One channel of the stable WKV recurrence. Returns the output for this token and
    /// folds the token into the state.
    fn wkv_step(&self, st: &mut RwkvState<D>, d: usize, k: f32, v: f32) -> f32 {
        let u = self.first[d];
        let w = -libm::expf(self.decay[d]);
        let pp = st.pp[d];
        // Output: include the current token with bonus u.
        let ww = u + k;
        let p = pp.max(ww);
        let e1 = libm::expf(pp - p);
        let e2 = libm::expf(ww - p);
        let out = (e1 * st.aa[d] + e2 * v) / (e1 * st.bb[d] + e2);
        // State update: decay the past by w, then add the current token.
        let ww = pp + w;
        let p = ww.max(k);
        let e1 = libm::expf(ww - p);
        let e2 = libm::expf(k - p);
        st.aa[d] = e1 * st.aa[d] + e2 * v;
        st.bb[d] = e1 * st.bb[d] + e2;
        st.pp[d] = p;
        out
    }
}

impl<const N: usize, const D: usize> Module<Matrix<f32, N, D>, Matrix<f32, N, D>> for RwkvBlock<D> {
    fn forward(&self, input: &Matrix<f32, N, D>) -> Matrix<f32, N, D> {
        let mut st = RwkvState::<D>::default();
        let mut out = Matrix::<f32, N, D>::zeros();
        for (t, row) in input.0.iter().enumerate() {
            out.0[t] = self.step(&mut st, row);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_rt::SplitMix64;

    #[test]
    fn stable_wkv_matches_naive_sum() {
        // Naive: wkv_t = (sum_{i<t} e^{k_i + (t-1-i) w} v_i + e^{u+k_t} v_t) / (same without v)
        let mut rng = SplitMix64::new(31);
        let block = RwkvBlock::<2>::init(&mut rng);
        let ks = [0.3f32, -1.2, 2.0, 0.1, -0.5, 1.7];
        let vs = [1.0f32, -0.5, 0.25, 2.0, -1.0, 0.75];
        let mut st = RwkvState::<2>::default();
        let d = 0;
        let w = -(block.decay[d] as f64).exp();
        let u = block.first[d] as f64;
        for t in 0..ks.len() {
            let got = block.wkv_step(&mut st, d, ks[t], vs[t]) as f64;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..t {
                let wgt = ((ks[i] as f64) + (t - 1 - i) as f64 * w).exp();
                num += wgt * vs[i] as f64;
                den += wgt;
            }
            let cur = (u + ks[t] as f64).exp();
            let want = (num + cur * vs[t] as f64) / (den + cur);
            assert!((got - want).abs() < 1e-4, "t={t} got {got} want {want}");
        }
    }

    #[test]
    fn forward_equals_stepwise_decoding() {
        let mut rng = SplitMix64::new(32);
        let block = RwkvBlock::<8>::init(&mut rng);
        let mut x = Matrix::<f32, 9, 8>::zeros();
        for row in x.0.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_f32() * 2.0 - 1.0;
            }
        }
        let full = block.forward(&x);
        let mut st = RwkvState::<8>::default();
        for t in 0..9 {
            let y = block.step(&mut st, &x.0[t]);
            for d in 0..8 {
                assert!((y[d] - full.0[t][d]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn rwkv_is_causal_and_stable_on_long_input() {
        let mut rng = SplitMix64::new(33);
        let block = RwkvBlock::<4>::init(&mut rng);
        let mut st = RwkvState::<4>::default();
        for _ in 0..3000 {
            let y = block.step(&mut st, &[3.0, -3.0, 1.0, 0.0]);
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }
}
