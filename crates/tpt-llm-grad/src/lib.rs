//! Tape-based reverse-mode automatic differentiation over row-major f32 matrices.
//!
//! A [`Tape`] records each operation as a node that stores its output value, the
//! operation and its parent nodes. [`Tape::backward`] walks the tape in reverse and
//! accumulates gradients into a [`Grads`] table. Each operation's backward rule is
//! checked against central finite differences in the tests.
//!
//! Design choices:
//! - Nodes are stored in creation order, which is already a topological order, so the
//!   backward pass is a single reverse sweep with no sorting.
//! - Operations are an enum rather than boxed closures. This keeps the crate
//!   `no_std` + `alloc`, and makes the rules easy to read and test.
//! - Shape mismatches panic with a message. They are programming errors, and the
//!   model crate already enforces shapes at compile time where it can.
//! - Only CPU f32 is implemented. Matmul is the operation a GPU backend would take over.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

/// Handle to a value recorded on a [`Tape`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Var(usize);

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    /// `a [m×k] · b [k×n]`.
    Matmul(usize, usize),
    /// Elementwise `a + b`, same shape.
    Add(usize, usize),
    /// `x [r×c] + bias [1×c]`, broadcast over rows.
    AddBias(usize, usize),
    /// Elementwise `a * b`, same shape.
    Mul(usize, usize),
    /// `a * s` for a constant `s`.
    Scale(usize, f32),
    /// Tanh-approximated GELU, matching `tpt_llm_model::gelu`.
    Gelu(usize),
    /// Softmax over each row.
    SoftmaxRows(usize),
    /// Mean over rows of `logsumexp(row) - row[target]`, a 1×1 result.
    CrossEntropy(usize, Vec<usize>),
    /// Sum of all entries, a 1×1 result.
    Sum(usize),
}

#[derive(Clone, Debug)]
struct Node {
    rows: usize,
    cols: usize,
    value: Vec<f32>,
    op: Op,
}

/// Records operations and their values. Build the forward pass with the methods
/// below, then call [`Tape::backward`] on a scalar result.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

/// Gradients produced by [`Tape::backward`], indexed by [`Var`].
#[derive(Clone, Debug)]
pub struct Grads {
    grads: Vec<Option<Vec<f32>>>,
}

impl Grads {
    /// Gradient of the loss with respect to `v`, or `None` if `v` does not affect it.
    pub fn get(&self, v: Var) -> Option<&[f32]> {
        self.grads.get(v.0).and_then(|g| g.as_deref())
    }
}

impl Tape {
    /// Creates an empty tape.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of recorded nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the tape is empty.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Shape `(rows, cols)` of a recorded value.
    pub fn shape(&self, v: Var) -> (usize, usize) {
        let n = &self.nodes[v.0];
        (n.rows, n.cols)
    }

    /// Value of a recorded node, row-major.
    pub fn value(&self, v: Var) -> &[f32] {
        &self.nodes[v.0].value
    }

    /// Value of a 1×1 node.
    pub fn scalar(&self, v: Var) -> f32 {
        let n = &self.nodes[v.0];
        assert!(n.value.len() == 1, "scalar() needs a 1x1 value");
        n.value[0]
    }

    fn push(&mut self, rows: usize, cols: usize, value: Vec<f32>, op: Op) -> Var {
        debug_assert_eq!(value.len(), rows * cols);
        self.nodes.push(Node {
            rows,
            cols,
            value,
            op,
        });
        Var(self.nodes.len() - 1)
    }

    /// Records an input (a parameter or data). Leaves receive gradients but have no parents.
    pub fn leaf(&mut self, rows: usize, cols: usize, data: Vec<f32>) -> Var {
        assert_eq!(data.len(), rows * cols, "leaf data does not match shape");
        self.push(rows, cols, data, Op::Leaf)
    }

    /// Matrix product `a · b`.
    pub fn matmul(&mut self, a: Var, b: Var) -> Var {
        let (m, k) = self.shape(a);
        let (k2, n) = self.shape(b);
        assert_eq!(k, k2, "matmul inner dimensions differ");
        let av = &self.nodes[a.0].value;
        let bv = &self.nodes[b.0].value;
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                let x = av[i * k + p];
                for j in 0..n {
                    out[i * n + j] += x * bv[p * n + j];
                }
            }
        }
        self.push(m, n, out, Op::Matmul(a.0, b.0))
    }

    /// Elementwise sum of two matrices of the same shape.
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        assert_eq!(self.shape(a), self.shape(b), "add shapes differ");
        let (r, c) = self.shape(a);
        let out = zip(&self.nodes[a.0].value, &self.nodes[b.0].value, |x, y| x + y);
        self.push(r, c, out, Op::Add(a.0, b.0))
    }

    /// Adds a `1×c` bias row to every row of an `r×c` matrix.
    pub fn add_bias(&mut self, x: Var, bias: Var) -> Var {
        let (r, c) = self.shape(x);
        assert_eq!(self.shape(bias), (1, c), "bias must be 1 x cols");
        let xv = &self.nodes[x.0].value;
        let bv = &self.nodes[bias.0].value;
        let mut out = xv.clone();
        for i in 0..r {
            for j in 0..c {
                out[i * c + j] += bv[j];
            }
        }
        self.push(r, c, out, Op::AddBias(x.0, bias.0))
    }

    /// Elementwise product of two matrices of the same shape.
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        assert_eq!(self.shape(a), self.shape(b), "mul shapes differ");
        let (r, c) = self.shape(a);
        let out = zip(&self.nodes[a.0].value, &self.nodes[b.0].value, |x, y| x * y);
        self.push(r, c, out, Op::Mul(a.0, b.0))
    }

    /// Multiplies every entry by the constant `s`.
    pub fn scale(&mut self, a: Var, s: f32) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|x| x * s).collect();
        self.push(r, c, out, Op::Scale(a.0, s))
    }

    /// Tanh-approximated GELU, applied elementwise.
    pub fn gelu(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|&x| gelu(x)).collect();
        self.push(r, c, out, Op::Gelu(a.0))
    }

    /// Softmax over each row.
    pub fn softmax_rows(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let av = &self.nodes[a.0].value;
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            let row = &av[i * c..(i + 1) * c];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..c {
                let e = libm::expf(row[j] - max);
                out[i * c + j] = e;
                sum += e;
            }
            for j in 0..c {
                out[i * c + j] /= sum;
            }
        }
        self.push(r, c, out, Op::SoftmaxRows(a.0))
    }

    /// Mean cross-entropy of `logits [n×V]` against one target class per row.
    pub fn cross_entropy(&mut self, logits: Var, targets: &[usize]) -> Var {
        let (r, c) = self.shape(logits);
        assert_eq!(targets.len(), r, "one target per row");
        assert!(targets.iter().all(|&t| t < c), "target out of range");
        let lv = &self.nodes[logits.0].value;
        let mut total = 0.0f32;
        for (i, &t) in targets.iter().enumerate() {
            let row = &lv[i * c..(i + 1) * c];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|&z| libm::expf(z - max)).sum();
            total += libm::logf(sum) + max - row[t];
        }
        let loss = total / r as f32;
        self.push(
            1,
            1,
            vec![loss],
            Op::CrossEntropy(logits.0, targets.to_vec()),
        )
    }

    /// Sum of all entries, as a 1×1 result.
    pub fn sum(&mut self, a: Var) -> Var {
        let s: f32 = self.nodes[a.0].value.iter().sum();
        self.push(1, 1, vec![s], Op::Sum(a.0))
    }

    /// Backpropagates from a 1×1 `loss` and returns gradients for every node that affects it.
    pub fn backward(&self, loss: Var) -> Grads {
        assert_eq!(self.shape(loss), (1, 1), "backward needs a scalar loss");
        let mut grads: Vec<Option<Vec<f32>>> = vec![None; self.nodes.len()];
        grads[loss.0] = Some(vec![1.0]);
        for idx in (0..=loss.0).rev() {
            let Some(g) = grads[idx].take() else {
                continue;
            };
            let node = &self.nodes[idx];
            // Keep the gradient of this node so callers can read it.
            let out_grad = g.clone();
            grads[idx] = Some(g);
            match &node.op {
                Op::Leaf => {}
                Op::Matmul(a, b) => {
                    let (m, k) = (self.nodes[*a].rows, self.nodes[*a].cols);
                    let n = self.nodes[*b].cols;
                    let av = &self.nodes[*a].value;
                    let bv = &self.nodes[*b].value;
                    // dA = dC · Bᵀ, dB = Aᵀ · dC.
                    let mut da = vec![0.0f32; m * k];
                    let mut db = vec![0.0f32; k * n];
                    for i in 0..m {
                        for p in 0..k {
                            let mut acc = 0.0f32;
                            for j in 0..n {
                                acc += out_grad[i * n + j] * bv[p * n + j];
                            }
                            da[i * k + p] = acc;
                        }
                    }
                    for p in 0..k {
                        for j in 0..n {
                            let mut acc = 0.0f32;
                            for i in 0..m {
                                acc += av[i * k + p] * out_grad[i * n + j];
                            }
                            db[p * n + j] = acc;
                        }
                    }
                    accumulate(&mut grads, *a, &da);
                    accumulate(&mut grads, *b, &db);
                }
                Op::Add(a, b) => {
                    accumulate(&mut grads, *a, &out_grad);
                    accumulate(&mut grads, *b, &out_grad);
                }
                Op::AddBias(x, bias) => {
                    let (r, c) = (node.rows, node.cols);
                    let mut db = vec![0.0f32; c];
                    for i in 0..r {
                        for j in 0..c {
                            db[j] += out_grad[i * c + j];
                        }
                    }
                    accumulate(&mut grads, *x, &out_grad);
                    accumulate(&mut grads, *bias, &db);
                }
                Op::Mul(a, b) => {
                    let da = zip(&out_grad, &self.nodes[*b].value, |g, y| g * y);
                    let db = zip(&out_grad, &self.nodes[*a].value, |g, x| g * x);
                    accumulate(&mut grads, *a, &da);
                    accumulate(&mut grads, *b, &db);
                }
                Op::Scale(a, s) => {
                    let da: Vec<f32> = out_grad.iter().map(|g| g * s).collect();
                    accumulate(&mut grads, *a, &da);
                }
                Op::Gelu(a) => {
                    let da = zip(&out_grad, &self.nodes[*a].value, |g, x| g * gelu_grad(x));
                    accumulate(&mut grads, *a, &da);
                }
                Op::SoftmaxRows(a) => {
                    // dx_j = y_j (dy_j - Σ_k dy_k y_k), per row.
                    let (r, c) = (node.rows, node.cols);
                    let y = &node.value;
                    let mut da = vec![0.0f32; r * c];
                    for i in 0..r {
                        let dot: f32 = (0..c).map(|j| out_grad[i * c + j] * y[i * c + j]).sum();
                        for j in 0..c {
                            da[i * c + j] = y[i * c + j] * (out_grad[i * c + j] - dot);
                        }
                    }
                    accumulate(&mut grads, *a, &da);
                }
                Op::CrossEntropy(logits, targets) => {
                    // d/dz_ij = (softmax_ij - [j == t_i]) / n, scaled by the upstream grad.
                    let (r, c) = (self.nodes[*logits].rows, self.nodes[*logits].cols);
                    let lv = &self.nodes[*logits].value;
                    let scale = out_grad[0] / r as f32;
                    let mut dz = vec![0.0f32; r * c];
                    for (i, &t) in targets.iter().enumerate() {
                        let row = &lv[i * c..(i + 1) * c];
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum: f32 = row.iter().map(|&z| libm::expf(z - max)).sum();
                        for j in 0..c {
                            let p = libm::expf(row[j] - max) / sum;
                            let onehot = if j == t { 1.0 } else { 0.0 };
                            dz[i * c + j] = (p - onehot) * scale;
                        }
                    }
                    accumulate(&mut grads, *logits, &dz);
                }
                Op::Sum(a) => {
                    let (r, c) = (self.nodes[*a].rows, self.nodes[*a].cols);
                    let da = vec![out_grad[0]; r * c];
                    accumulate(&mut grads, *a, &da);
                }
            }
        }
        Grads { grads }
    }
}

/// Tanh-approximated GELU, the same formula as `tpt_llm_model::gelu`.
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + libm::tanhf(C * (x + 0.044_715 * x * x * x)))
}

/// Derivative of [`gelu`].
pub fn gelu_grad(x: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    let u = C * (x + 0.044_715 * x * x * x);
    let t = libm::tanhf(u);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * C * (1.0 + 3.0 * 0.044_715 * x * x)
}

fn zip(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
    a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect()
}

fn accumulate(grads: &mut [Option<Vec<f32>>], idx: usize, g: &[f32]) {
    match &mut grads[idx] {
        Some(existing) => {
            for (e, x) in existing.iter_mut().zip(g) {
                *e += x;
            }
        }
        slot @ None => *slot = Some(g.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in roughly [-1, 1].
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Builds the loss from leaves in order, returning the loss and the leaves.
    type Build = dyn Fn(&mut Tape, &[Var]) -> Var;

    /// Compares the analytic gradient of every input entry with central differences.
    fn check(inputs: &[(usize, usize, Vec<f32>)], build: &Build) {
        let eval = |data: &[(usize, usize, Vec<f32>)]| -> f32 {
            let mut tape = Tape::new();
            let leaves: Vec<Var> = data
                .iter()
                .map(|(r, c, v)| tape.leaf(*r, *c, v.clone()))
                .collect();
            let loss = build(&mut tape, &leaves);
            tape.scalar(loss)
        };

        let mut tape = Tape::new();
        let leaves: Vec<Var> = inputs
            .iter()
            .map(|(r, c, v)| tape.leaf(*r, *c, v.clone()))
            .collect();
        let loss = build(&mut tape, &leaves);
        let grads = tape.backward(loss);

        let eps = 1e-2f32;
        for (i, (r, c, data)) in inputs.iter().enumerate() {
            let analytic = grads
                .get(leaves[i])
                .map(|g| g.to_vec())
                .unwrap_or_else(|| vec![0.0; r * c]);
            for j in 0..data.len() {
                let mut plus = inputs.to_vec();
                plus[i].2[j] += eps;
                let mut minus = inputs.to_vec();
                minus[i].2[j] -= eps;
                let numeric = (eval(&plus) - eval(&minus)) / (2.0 * eps);
                let diff = (analytic[j] - numeric).abs();
                assert!(
                    diff < 2e-3,
                    "input {i} entry {j}: analytic {} vs numeric {numeric} (diff {diff})",
                    analytic[j]
                );
            }
        }
    }

    #[test]
    fn matmul_gradient() {
        let inputs = [(2, 3, values(6, 1)), (3, 4, values(12, 2))];
        check(&inputs, &|t, v| {
            let c = t.matmul(v[0], v[1]);
            let w = t.leaf(2, 4, values(8, 3));
            let p = t.mul(c, w);
            t.sum(p)
        });
    }

    #[test]
    fn add_mul_scale_gradient() {
        let inputs = [(2, 2, values(4, 4)), (2, 2, values(4, 5))];
        check(&inputs, &|t, v| {
            let s = t.add(v[0], v[1]);
            let m = t.mul(s, v[0]);
            let k = t.scale(m, 0.5);
            t.sum(k)
        });
    }

    #[test]
    fn bias_broadcast_gradient() {
        let inputs = [(3, 4, values(12, 6)), (1, 4, values(4, 7))];
        check(&inputs, &|t, v| {
            let y = t.add_bias(v[0], v[1]);
            let w = t.leaf(3, 4, values(12, 8));
            let p = t.mul(y, w);
            t.sum(p)
        });
    }

    #[test]
    fn gelu_gradient() {
        let inputs = [(2, 3, values(6, 9).iter().map(|x| x * 3.0).collect())];
        check(&inputs, &|t, v| {
            let g = t.gelu(v[0]);
            t.sum(g)
        });
    }

    #[test]
    fn gelu_grad_matches_finite_differences() {
        for &x in &[-3.0f32, -1.0, -0.2, 0.0, 0.5, 1.7, 4.0] {
            let eps = 1e-3f32;
            let numeric = (gelu(x + eps) - gelu(x - eps)) / (2.0 * eps);
            assert!((gelu_grad(x) - numeric).abs() < 1e-3, "x = {x}");
        }
    }

    #[test]
    fn softmax_gradient() {
        let inputs = [(2, 4, values(8, 10))];
        check(&inputs, &|t, v| {
            let p = t.softmax_rows(v[0]);
            let w = t.leaf(2, 4, values(8, 11));
            let weighted = t.mul(p, w);
            t.sum(weighted)
        });
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let mut t = Tape::new();
        let x = t.leaf(3, 5, values(15, 12));
        let p = t.softmax_rows(x);
        for row in t.value(p).chunks(5) {
            let s: f32 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn cross_entropy_gradient() {
        let inputs = [(3, 5, values(15, 13))];
        check(&inputs, &|t, v| t.cross_entropy(v[0], &[0, 3, 4]));
    }

    #[test]
    fn cross_entropy_matches_uniform_logits() {
        let mut t = Tape::new();
        let logits = t.leaf(2, 4, vec![0.0; 8]);
        let loss = t.cross_entropy(logits, &[1, 2]);
        assert!((t.scalar(loss) - (4.0f32).ln()).abs() < 1e-6);
    }

    #[test]
    fn two_layer_model_gradient() {
        // x [4×3] → (x W1 + b1) → GELU → (· W2 + b2) → cross-entropy against targets.
        let inputs = [
            (4, 3, values(12, 14)),
            (3, 5, values(15, 15)),
            (1, 5, values(5, 16)),
            (5, 6, values(30, 17)),
            (1, 6, values(6, 18)),
        ];
        check(&inputs, &|t, v| {
            let h = t.matmul(v[0], v[1]);
            let h = t.add_bias(h, v[2]);
            let h = t.gelu(h);
            let z = t.matmul(h, v[3]);
            let z = t.add_bias(z, v[4]);
            t.cross_entropy(z, &[0, 2, 5, 1])
        });
    }

    #[test]
    fn shared_node_accumulates_gradient() {
        // f = Σ x·x, so df/dx = 2x. x is used twice.
        let mut t = Tape::new();
        let x = t.leaf(1, 3, vec![1.0, -2.0, 0.5]);
        let sq = t.mul(x, x);
        let loss = t.sum(sq);
        let g = t.backward(loss);
        assert_eq!(g.get(x).unwrap(), &[2.0, -4.0, 1.0]);
    }

    #[test]
    fn unrelated_leaf_has_no_gradient() {
        let mut t = Tape::new();
        let x = t.leaf(1, 1, vec![2.0]);
        let unused = t.leaf(1, 1, vec![5.0]);
        let loss = t.sum(x);
        let g = t.backward(loss);
        assert!(g.get(unused).is_none());
        assert_eq!(g.get(x).unwrap(), &[1.0]);
    }

    #[test]
    #[should_panic(expected = "scalar loss")]
    fn backward_requires_scalar() {
        let mut t = Tape::new();
        let x = t.leaf(2, 2, vec![0.0; 4]);
        t.backward(x);
    }

    #[test]
    fn gradient_descent_reduces_loss() {
        // A few plain gradient steps on a two-layer model reduce cross-entropy.
        let mut w1 = values(12, 19);
        let mut w2 = values(18, 20);
        let x = values(8, 21);
        let targets = [0usize, 2];
        let loss_at = |w1: &[f32], w2: &[f32]| -> (f32, Tape, Vec<Var>, Var) {
            let mut t = Tape::new();
            let xv = t.leaf(2, 4, x.clone());
            let a = t.leaf(4, 3, w1.to_vec());
            let b = t.leaf(3, 6, w2.to_vec());
            let h = t.matmul(xv, a);
            let h = t.gelu(h);
            let z = t.matmul(h, b);
            let loss = t.cross_entropy(z, &targets);
            (t.scalar(loss), t, vec![a, b], loss)
        };
        let (start, _, _, _) = loss_at(&w1, &w2);
        for _ in 0..200 {
            let (_, t, params, loss) = loss_at(&w1, &w2);
            let g = t.backward(loss);
            for (p, grad) in w1.iter_mut().zip(g.get(params[0]).unwrap()) {
                *p -= 0.5 * grad;
            }
            for (p, grad) in w2.iter_mut().zip(g.get(params[1]).unwrap()) {
                *p -= 0.5 * grad;
            }
        }
        let (end, _, _, _) = loss_at(&w1, &w2);
        assert!(end < start * 0.5, "loss {start} -> {end}");
    }
}
