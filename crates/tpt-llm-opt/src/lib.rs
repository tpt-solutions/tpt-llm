//! Numerically verified optimizers (AdamW, Lion, Sophia, Muon) for tpt-llm.
//!
//! Numerics are explicit throughout:
//! - second-moment and update terms use fused multiply-add (`libm::fmaf`), so
//!   each step rounds once where the formula has one multiply-add;
//! - epsilon is added after the square root (AdamW) or after the Hessian
//!   scaling (Sophia), matching the reference papers;
//! - [`round_bf16`], [`round_f16`] and [`round_e4m3`] emulate reduced-precision storage.
//!
//! Formal proofs of the update rules via tpt-telos are not written yet.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use tpt_llm_core::{Matrix, Optimizer};

/// Rounds `x` to the nearest bfloat16 value (ties to even), returned as f32.
/// NaN and infinities pass through unchanged.
pub fn round_bf16(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Rounds `x` to a binary float with `mant_bits` explicit mantissa bits and the
/// given minimum normal exponent, ties to even. Values above `max` become
/// infinity when `overflow_to_inf` is set, and saturate to `max` otherwise.
fn round_to_float(
    x: f32,
    mant_bits: i32,
    min_normal_exp: i32,
    max: f32,
    overflow_to_inf: bool,
) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let abs = x.abs();
    // Unbiased exponent from the f32 bit pattern. Subnormal f32 inputs read as -127,
    // which falls into the subnormal branch below.
    let exp = ((abs.to_bits() >> 23) & 0xFF) as i32 - 127;
    // Below the normal range the quantum is fixed at the subnormal step.
    let quantum_exp = exp.max(min_normal_exp) - mant_bits;
    let quantum = f32::from_bits(((quantum_exp + 127) as u32) << 23);
    let rounded = libm::rintf(abs / quantum) * quantum;
    let magnitude = if rounded > max {
        if overflow_to_inf {
            f32::INFINITY
        } else {
            max
        }
    } else {
        rounded
    };
    magnitude.copysign(x)
}

/// Rounds `x` to the nearest IEEE 754 half-precision (fp16) value, returned as f32.
/// Overflow becomes infinity. Subnormals are handled.
pub fn round_f16(x: f32) -> f32 {
    round_to_float(x, 10, -14, 65504.0, true)
}

/// Rounds `x` to the nearest FP8 E4M3 value (the FN variant: no infinities, max 448).
/// Overflow saturates to +/-448, which is the usual choice for training.
pub fn round_e4m3(x: f32) -> f32 {
    round_to_float(x, 3, -6, 448.0, false)
}

/// Storage precision for optimizer state and parameters.
///
/// Values are kept in f32 and rounded to the chosen format after each update, which
/// emulates low-precision storage. This is a numerical model, not a fast low-precision
/// kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Precision {
    /// Full f32 (no rounding).
    #[default]
    F32,
    /// bfloat16.
    Bf16,
    /// IEEE half precision.
    F16,
    /// FP8 E4M3 (no infinities, max 448).
    E4M3,
}

impl Precision {
    /// Rounds `x` to this precision.
    pub fn round(self, x: f32) -> f32 {
        match self {
            Precision::F32 => x,
            Precision::Bf16 => round_bf16(x),
            Precision::F16 => round_f16(x),
            Precision::E4M3 => round_e4m3(x),
        }
    }
}

/// AdamW: Adam with decoupled weight decay (Loshchilov & Hutter, 2019).
#[derive(Clone, Debug)]
pub struct AdamW {
    /// Learning rate.
    pub lr: f32,
    /// First-moment decay.
    pub beta1: f32,
    /// Second-moment decay.
    pub beta2: f32,
    /// Added to `sqrt(v_hat)` in the denominator.
    pub eps: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    /// Storage precision for the parameters the caller sees. Default `F32`.
    ///
    /// With a reduced precision the optimizer keeps an f32 master copy of the
    /// parameters and the moments, and writes rounded values back to the caller. Without
    /// the master copy, updates smaller than one storage step are lost. The moments stay
    /// f32 for the same reason: with beta2 = 0.999 a low-precision second moment does not move.
    pub precision: Precision,
    step_count: u64,
    m: Vec<f32>,
    v: Vec<f32>,
    master: Vec<f32>,
}

impl AdamW {
    /// AdamW with the usual defaults (`beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`)
    /// and full f32 storage.
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        AdamW {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            precision: Precision::F32,
            step_count: 0,
            m: Vec::new(),
            v: Vec::new(),
            master: Vec::new(),
        }
    }

    /// Sets the storage precision for the parameters. See [`AdamW::precision`].
    pub fn with_precision(mut self, precision: Precision) -> Self {
        self.precision = precision;
        self
    }

    /// Number of steps taken so far.
    pub fn steps(&self) -> u64 {
        self.step_count
    }

    /// Copies the optimiser state, so a run can be resumed exactly. The f32 master
    /// copy used with reduced precision is not included.
    pub fn state(&self) -> AdamWState {
        AdamWState {
            steps: self.step_count,
            m: self.m.clone(),
            v: self.v.clone(),
        }
    }

    /// Restores state taken with [`AdamW::state`]. Hyper-parameters are not part of the state.
    pub fn load_state(&mut self, state: AdamWState) {
        self.step_count = state.steps;
        self.m = state.m;
        self.v = state.v;
    }
}

/// The moments and step count of an [`AdamW`], for saving and restoring a run.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWState {
    /// Steps taken, which sets the bias correction.
    pub steps: u64,
    /// First moments, one per parameter (empty before the first step).
    pub m: Vec<f32>,
    /// Second moments, one per parameter (empty before the first step).
    pub v: Vec<f32>,
}

impl Optimizer<[f32]> for AdamW {
    fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(
            params.len(),
            grads.len(),
            "params and grads differ in length"
        );
        if self.m.len() != params.len() {
            self.m = vec![0.0; params.len()];
            self.v = vec![0.0; params.len()];
        }
        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - libm::powf(self.beta1, t as f32);
        let bc2 = 1.0 - libm::powf(self.beta2, t as f32);
        let one_m_b1 = 1.0 - self.beta1;
        let one_m_b2 = 1.0 - self.beta2;

        let p = self.precision;
        let reduced = p != Precision::F32;
        if reduced && self.master.len() != params.len() {
            self.master = params.to_vec();
        }
        for i in 0..params.len() {
            // The update runs on the f32 master copy when one exists.
            let w = if reduced { self.master[i] } else { params[i] };
            let g = grads[i];
            // m = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g^2, each a single FMA.
            self.m[i] = libm::fmaf(self.beta1, self.m[i], one_m_b1 * g);
            self.v[i] = libm::fmaf(self.beta2, self.v[i], one_m_b2 * g * g);
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            let denom = libm::sqrtf(v_hat) + self.eps;
            let decay = self.weight_decay * w;
            let next = w - self.lr * (m_hat / denom + decay);
            if reduced {
                self.master[i] = next;
                params[i] = p.round(next);
            } else {
                params[i] = next;
            }
        }
    }
}

/// Lion: sign-based update with a single momentum buffer (Chen et al., 2023).
#[derive(Clone, Debug)]
pub struct Lion {
    /// Learning rate.
    pub lr: f32,
    /// Interpolation weight for the update direction.
    pub beta1: f32,
    /// Momentum decay for the stored buffer.
    pub beta2: f32,
    /// Decoupled weight decay coefficient.
    pub weight_decay: f32,
    m: Vec<f32>,
}

impl Lion {
    /// Lion with the paper defaults (`beta1 = 0.9`, `beta2 = 0.99`).
    pub fn new(lr: f32, weight_decay: f32) -> Self {
        Lion {
            lr,
            beta1: 0.9,
            beta2: 0.99,
            weight_decay,
            m: Vec::new(),
        }
    }
}

impl Optimizer<[f32]> for Lion {
    fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(
            params.len(),
            grads.len(),
            "params and grads differ in length"
        );
        if self.m.len() != params.len() {
            self.m = vec![0.0; params.len()];
        }
        for i in 0..params.len() {
            let g = grads[i];
            let c = libm::fmaf(self.beta1, self.m[i], (1.0 - self.beta1) * g);
            let s = if c > 0.0 {
                1.0
            } else if c < 0.0 {
                -1.0
            } else {
                0.0
            };
            params[i] -= self.lr * (s + self.weight_decay * params[i]);
            self.m[i] = libm::fmaf(self.beta2, self.m[i], (1.0 - self.beta2) * g);
        }
    }
}

/// Sophia: second-order-informed update with clipping (Liu et al., 2023).
///
/// The Hessian diagonal is estimated by the caller (Hutchinson or
/// Gauss-Newton-Bartlett) and fed in through [`Sophia::update_hessian`],
/// which the paper runs every `k` steps.
#[derive(Clone, Debug)]
pub struct Sophia {
    /// Learning rate.
    pub lr: f32,
    /// Gradient-EMA decay.
    pub beta1: f32,
    /// Hessian-EMA decay.
    pub beta2: f32,
    /// Hessian scaling `gamma` in `m / max(gamma * h, eps)`.
    pub gamma: f32,
    /// Floor on the preconditioner denominator.
    pub eps: f32,
    /// Per-coordinate update clip `rho`.
    pub rho: f32,
    m: Vec<f32>,
    h: Vec<f32>,
}

impl Sophia {
    /// Sophia with the paper's Sophia-G defaults.
    pub fn new(lr: f32) -> Self {
        Sophia {
            lr,
            beta1: 0.965,
            beta2: 0.99,
            gamma: 0.01,
            eps: 1e-12,
            rho: 1.0,
            m: Vec::new(),
            h: Vec::new(),
        }
    }

    /// Folds a fresh Hessian-diagonal estimate into the running average.
    ///
    /// # Panics
    /// Panics if `hess` does not match the parameter count seen by `step`.
    pub fn update_hessian(&mut self, hess: &[f32]) {
        if self.h.len() != hess.len() {
            self.h = vec![0.0; hess.len()];
        }
        for (h, &e) in self.h.iter_mut().zip(hess) {
            *h = libm::fmaf(self.beta2, *h, (1.0 - self.beta2) * e);
        }
    }
}

impl Optimizer<[f32]> for Sophia {
    fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(
            params.len(),
            grads.len(),
            "params and grads differ in length"
        );
        if self.m.len() != params.len() {
            self.m = vec![0.0; params.len()];
        }
        if self.h.len() != params.len() {
            self.h = vec![0.0; params.len()];
        }
        for i in 0..params.len() {
            self.m[i] = libm::fmaf(self.beta1, self.m[i], (1.0 - self.beta1) * grads[i]);
            let denom = (self.gamma * self.h[i]).max(self.eps);
            let u = (self.m[i] / denom).clamp(-self.rho, self.rho);
            params[i] -= self.lr * u;
        }
    }
}

/// Muon: orthogonalized momentum for 2-D weights (Jordan et al., 2024).
///
/// Shape-aware: it only applies to `Matrix<f32, R, C>`, so a non-matrix
/// parameter cannot be passed in.
#[derive(Clone, Debug)]
pub struct Muon<const R: usize, const C: usize> {
    /// Learning rate.
    pub lr: f32,
    /// Momentum coefficient.
    pub momentum: f32,
    /// Newton-Schulz iterations used to approximately orthogonalize the update.
    pub ns_steps: usize,
    buf: Matrix<f32, R, C>,
}

// Quintic Newton-Schulz coefficients from the Muon reference implementation.
const NS_A: f32 = 3.4445;
const NS_B: f32 = -4.7750;
const NS_C: f32 = 2.0315;

impl<const R: usize, const C: usize> Muon<R, C> {
    /// Muon with momentum 0.95 and five Newton-Schulz steps.
    pub fn new(lr: f32) -> Self {
        Muon {
            lr,
            momentum: 0.95,
            ns_steps: 5,
            buf: Matrix::zeros(),
        }
    }
}

impl<const R: usize, const C: usize> Optimizer<Matrix<f32, R, C>> for Muon<R, C> {
    fn step(&mut self, params: &mut Matrix<f32, R, C>, grads: &Matrix<f32, R, C>) {
        // Momentum buffer, then Nesterov look-ahead: g + momentum * buf.
        let mut nesterov = vec![0.0f32; R * C];
        for r in 0..R {
            for c in 0..C {
                let g = grads.get(r, c);
                let b = libm::fmaf(self.momentum, self.buf.0[r][c], g);
                self.buf.0[r][c] = b;
                nesterov[r * C + c] = libm::fmaf(self.momentum, b, g);
            }
        }
        let ortho = newton_schulz(nesterov, R, C, self.ns_steps);
        // Shape-dependent scale so tall matrices get the same RMS step as square ones.
        let scale = libm::sqrtf(f32::max(1.0, R as f32 / C as f32));
        for r in 0..R {
            for c in 0..C {
                params.0[r][c] -= self.lr * scale * ortho[r * C + c];
            }
        }
    }
}

/// Approximately replaces `x` (rows x cols, row-major) with its orthogonal
/// polar factor using Newton-Schulz iterations.
fn newton_schulz(mut x: Vec<f32>, rows: usize, cols: usize, steps: usize) -> Vec<f32> {
    // Work on the wide orientation so X X^T is the small Gram matrix.
    let transposed = rows > cols;
    let (m, n) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    if transposed {
        x = transpose(&x, rows, cols);
    }
    let norm = libm::sqrtf(x.iter().map(|v| v * v).sum::<f32>());
    let inv = 1.0 / (norm + 1e-7);
    for v in x.iter_mut() {
        *v *= inv;
    }
    for _ in 0..steps {
        let xt = transpose(&x, m, n);
        let gram = matmul(&x, m, n, &xt, m); // m x m
        let gram_sq = matmul(&gram, m, m, &gram, m);
        let b: Vec<f32> = gram
            .iter()
            .zip(&gram_sq)
            .map(|(&g, &gg)| NS_B * g + NS_C * gg)
            .collect();
        let bx = matmul(&b, m, m, &x, n);
        for (v, &t) in x.iter_mut().zip(&bx) {
            *v = NS_A * *v + t;
        }
    }
    if transposed {
        transpose(&x, m, n)
    } else {
        x
    }
}

/// `a` (m x k) times `b` (k x n), row-major.
fn matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            for j in 0..n {
                out[i * n + j] = libm::fmaf(aip, b[p * n + j], out[i * n + j]);
            }
        }
    }
    out
}

/// Transpose of `a` (rows x cols).
fn transpose(a: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Gradient of f(x) = 0.5 * (x - 3)^2 is (x - 3); every optimizer should reach 3.
    fn converge<O: Optimizer<[f32]>>(mut opt: O, steps: usize) -> f32 {
        let mut x = [0.0f32; 4];
        for _ in 0..steps {
            let g: [f32; 4] = [x[0] - 3.0, x[1] - 3.0, x[2] - 3.0, x[3] - 3.0];
            opt.step(&mut x, &g);
        }
        x.iter().map(|v| (v - 3.0).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn adamw_converges() {
        assert!(converge(AdamW::new(0.05, 0.0), 2000) < 1e-2);
    }

    #[test]
    fn adamw_state_round_trip_resumes_exactly() {
        // Gradient of a fixed quadratic, so both runs see the same sequence of gradients.
        let grad = |p: &[f32]| -> Vec<f32> { p.iter().map(|x| 2.0 * (x - 1.5)).collect() };
        let mut p_full = vec![0.0f32, 4.0, -3.0];
        let mut full = AdamW::new(0.05, 0.01);
        for _ in 0..10 {
            let g = grad(&p_full);
            full.step(&mut p_full, &g);
        }

        let mut p_split = vec![0.0f32, 4.0, -3.0];
        let mut first = AdamW::new(0.05, 0.01);
        for _ in 0..4 {
            let g = grad(&p_split);
            first.step(&mut p_split, &g);
        }
        let saved = first.state();
        let mut resumed = AdamW::new(0.05, 0.01);
        resumed.load_state(saved);
        assert_eq!(resumed.steps(), 4);
        for _ in 4..10 {
            let g = grad(&p_split);
            resumed.step(&mut p_split, &g);
        }
        assert_eq!(
            p_full, p_split,
            "resumed run must match the uninterrupted run"
        );
    }

    #[test]
    fn lion_converges() {
        assert!(converge(Lion::new(0.01, 0.0), 2000) < 0.05);
    }

    #[test]
    fn sophia_converges_with_hessian() {
        // Exact Hessian of 0.5*(x-3)^2 is 1 everywhere.
        let mut opt = Sophia::new(0.05);
        opt.gamma = 1.0;
        let mut x = [0.0f32; 4];
        for step in 0..3000 {
            if step % 10 == 0 {
                opt.update_hessian(&[1.0; 4]);
            }
            let g = [x[0] - 3.0, x[1] - 3.0, x[2] - 3.0, x[3] - 3.0];
            opt.step(&mut x, &g);
        }
        assert!(x.iter().all(|v| (v - 3.0).abs() < 0.05), "{x:?}");
    }

    #[test]
    fn muon_reduces_matrix_loss() {
        // Loss 0.5 * ||W - T||^2 over a 3x2 (tall) matrix.
        let target = Matrix([[1.0f32, -2.0], [0.5, 0.0], [-1.0, 3.0]]);
        let mut w = Matrix::<f32, 3, 2>::zeros();
        let mut opt = Muon::<3, 2>::new(0.02);
        let loss = |w: &Matrix<f32, 3, 2>| {
            let mut s = 0.0;
            for r in 0..3 {
                for c in 0..2 {
                    let d = w.get(r, c) - target.get(r, c);
                    s += d * d;
                }
            }
            s
        };
        let before = loss(&w);
        for _ in 0..300 {
            let mut g = Matrix::<f32, 3, 2>::zeros();
            for (r, row) in g.0.iter_mut().enumerate() {
                for (c, cell) in row.iter_mut().enumerate() {
                    *cell = w.get(r, c) - target.get(r, c);
                }
            }
            opt.step(&mut w, &g);
        }
        assert!(
            loss(&w) < before * 0.1,
            "before {before}, after {}",
            loss(&w)
        );
    }

    #[test]
    fn fp16_rounding() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(65504.0), 65504.0);
        assert_eq!(round_f16(65520.0), f32::INFINITY);
        assert_eq!(round_f16(-1e9), f32::NEG_INFINITY);
        // fp16 spacing at 1.0 is 2^-10; 1 + 2^-11 is an exact tie that rounds to even (1.0).
        assert_eq!(round_f16(1.0 + 0.000_488_281_25), 1.0);
        // Smallest subnormal is 2^-24; anything below half of it flushes to zero.
        let min_sub = f32::from_bits(0x3380_0000); // 2^-24
        assert_eq!(round_f16(min_sub), min_sub);
        // 2^-25 is a tie between 0 and 2^-24; ties to even gives 0.
        assert_eq!(round_f16(f32::from_bits(0x3300_0000)), 0.0);
        assert_eq!(round_f16(1e-8), 0.0);
        assert!(round_f16(f32::NAN).is_nan());
    }

    #[test]
    fn e4m3_rounding() {
        assert_eq!(round_e4m3(448.0), 448.0);
        assert_eq!(round_e4m3(1000.0), 448.0);
        assert_eq!(round_e4m3(-1000.0), -448.0);
        // E4M3 spacing at 1.0 is 2^-3; 1 + 2^-4 is a tie that rounds to even (1.0).
        assert_eq!(round_e4m3(1.0625), 1.0);
        assert_eq!(round_e4m3(1.1), 1.125);
        // Subnormal step is 2^-9.
        assert_eq!(round_e4m3(0.002), 0.001_953_125);
    }

    #[test]
    fn bf16_rounding() {
        assert_eq!(round_bf16(1.0), 1.0);
        assert_eq!(round_bf16(0.0), 0.0);
        // bf16 spacing at 1.0 is 2^-7, so 1 + 2^-8 is an exact tie; ties go to even (1.0).
        assert_eq!(round_bf16(1.0 + 0.003_906_25), 1.0);
        // 1 + 3*2^-8 is a tie between 1 + 2^-7 (odd) and 1 + 2^-6 (even): rounds up.
        assert_eq!(round_bf16(1.0 + 0.011_718_75), 1.015_625);
        assert!(round_bf16(f32::NAN).is_nan());
        assert_eq!(round_bf16(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn f32_precision_is_the_default_and_changes_nothing() {
        assert_eq!(AdamW::new(0.1, 0.0).precision, Precision::F32);
        assert_eq!(Precision::F32.round(0.1), 0.1);
    }

    #[test]
    fn bf16_storage_keeps_parameters_representable() {
        let mut opt = AdamW::new(0.01, 0.0).with_precision(Precision::Bf16);
        let mut x = vec![1.0f32, -2.0, 0.5];
        for _ in 0..300 {
            let g: Vec<f32> = x.iter().map(|v| 2.0 * v).collect(); // gradient of Σ x²
            opt.step(&mut x, &g);
        }
        for v in &x {
            assert_eq!(round_bf16(*v), *v, "parameter {v} is not bf16");
        }
        // Same trajectory as f32, up to rounding, and moving towards zero.
        let mut full = AdamW::new(0.01, 0.0);
        let mut y = vec![1.0f32, -2.0, 0.5];
        for _ in 0..300 {
            let g: Vec<f32> = y.iter().map(|v| 2.0 * v).collect();
            full.step(&mut y, &g);
        }
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 0.02, "bf16 {a} vs f32 {b}");
        }
        assert!(x[0].abs() < 0.01 && x[2].abs() < 0.01, "{x:?}");
    }

    #[test]
    fn second_moment_in_bf16_would_stall() {
        // Documents why the moments stay f32: one EMA step with beta2 = 0.999 is a
        // relative change of 0.001, below bf16 resolution (2^-8), so it rounds away.
        let v = 0.5f32;
        let stepped = 0.999 * v + 0.001 * 0.3;
        assert_eq!(round_bf16(stepped), round_bf16(v));
    }

    #[test]
    fn low_precision_stays_close_to_f32_on_a_quadratic() {
        let run = |p: Precision| -> Vec<f32> {
            let mut opt = AdamW::new(0.05, 0.0).with_precision(p);
            let mut x = vec![1.0f32, -2.0, 0.5];
            for _ in 0..100 {
                let g: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
                opt.step(&mut x, &g);
            }
            x
        };
        let full = run(Precision::F32);
        for p in [Precision::Bf16, Precision::F16] {
            for (a, b) in full.iter().zip(run(p)) {
                assert!((a - b).abs() < 0.05, "{p:?}: {a} vs {b}");
            }
        }
    }
}
