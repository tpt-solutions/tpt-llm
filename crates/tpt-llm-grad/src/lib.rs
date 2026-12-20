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

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use tpt_llm_core::adapters::MatmulBackend;

pub mod lm;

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
    /// RMSNorm over each row: `x / sqrt(mean(x²) + eps) * gain`, gain is `1×cols`.
    RmsNorm {
        x: usize,
        gain: usize,
        eps: f32,
    },
    /// Single-head causal attention `softmax(mask(q kᵀ / √d)) v`, all `T×d`.
    CausalAttention {
        q: usize,
        k: usize,
        v: usize,
    },
    /// Rows of `table [V×D]` selected by `ids`, giving `len(ids)×D`.
    Gather {
        table: usize,
        ids: Vec<usize>,
    },
    /// Columns `start..start+width` of `x`.
    SliceCols {
        x: usize,
        start: usize,
        width: usize,
    },
    /// Parts concatenated along columns; all parts have the same row count.
    ConcatCols {
        parts: Vec<usize>,
    },
    /// Diagonal selective state-space scan (the core of Mamba). See [`Tape::selective_scan`].
    SelectiveScan {
        u: usize,
        delta: usize,
        a: usize,
        b: usize,
        c: usize,
    },
    /// RWKV WKV mixing. See [`Tape::wkv`].
    Wkv {
        k: usize,
        v: usize,
        w: usize,
        u: usize,
    },
    /// SiLU (`x·σ(x)`), elementwise.
    Silu(usize),
    /// Softplus (`ln(1 + eˣ)`), elementwise.
    Softplus(usize),
    /// Exponential, elementwise.
    Exp(usize),
    /// `x [r×c] · w [1×c]`, the row vector broadcast over rows.
    MulRow {
        x: usize,
        w: usize,
    },
    /// Logistic sigmoid, elementwise.
    Sigmoid(usize),
    /// `max(x, 0)`, elementwise.
    Relu(usize),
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
///
/// Matrix products run on a [`MatmulBackend`] when one is set with
/// [`Tape::with_backend`], and on the CPU otherwise. If the backend reports an error,
/// the product is recomputed on the CPU and [`Tape::backend_fallbacks`] is incremented.
#[derive(Default)]
pub struct Tape {
    nodes: Vec<Node>,
    backend: Option<Box<dyn MatmulBackend>>,
    fallbacks: usize,
}

impl core::fmt::Debug for Tape {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Tape")
            .field("nodes", &self.nodes.len())
            .field("backend", &self.backend.is_some())
            .field("fallbacks", &self.fallbacks)
            .finish()
    }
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
    /// Creates an empty tape that multiplies matrices on the CPU.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty tape whose matrix products run on `backend`.
    pub fn with_backend(backend: Box<dyn MatmulBackend>) -> Self {
        Tape {
            nodes: Vec::new(),
            backend: Some(backend),
            fallbacks: 0,
        }
    }

    /// Number of matrix products that the backend failed and the CPU recomputed.
    pub fn backend_fallbacks(&self) -> usize {
        self.fallbacks
    }

    /// Removes all recorded nodes, keeping the backend and the fallback count, so one tape
    /// can be reused across training steps.
    pub fn clear(&mut self) {
        self.nodes.clear();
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
        let out = gemm(&mut self.backend, &mut self.fallbacks, av, bv, m, k, n);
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

    /// RMSNorm over each row, scaled by a `1×cols` gain.
    pub fn rms_norm(&mut self, x: Var, gain: Var, eps: f32) -> Var {
        let (r, c) = self.shape(x);
        assert_eq!(self.shape(gain), (1, c), "gain must be 1 x cols");
        let xv = &self.nodes[x.0].value;
        let gv = &self.nodes[gain.0].value;
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            let inv = rms_inv(&xv[i * c..(i + 1) * c], eps);
            for j in 0..c {
                out[i * c + j] = xv[i * c + j] * inv * gv[j];
            }
        }
        self.push(
            r,
            c,
            out,
            Op::RmsNorm {
                x: x.0,
                gain: gain.0,
                eps,
            },
        )
    }

    /// Embedding lookup: row `ids[i]` of `table` becomes row `i` of the result.
    pub fn gather(&mut self, table: Var, ids: &[usize]) -> Var {
        let (v, d) = self.shape(table);
        assert!(ids.iter().all(|&i| i < v), "token id out of range");
        let tv = &self.nodes[table.0].value;
        let mut out = Vec::with_capacity(ids.len() * d);
        for &id in ids {
            out.extend_from_slice(&tv[id * d..(id + 1) * d]);
        }
        self.push(
            ids.len(),
            d,
            out,
            Op::Gather {
                table: table.0,
                ids: ids.to_vec(),
            },
        )
    }

    /// Columns `start..start + width` of `x`.
    pub fn slice_cols(&mut self, x: Var, start: usize, width: usize) -> Var {
        let (r, c) = self.shape(x);
        assert!(start + width <= c, "slice out of range");
        let xv = &self.nodes[x.0].value;
        let mut out = Vec::with_capacity(r * width);
        for i in 0..r {
            out.extend_from_slice(&xv[i * c + start..i * c + start + width]);
        }
        self.push(
            r,
            width,
            out,
            Op::SliceCols {
                x: x.0,
                start,
                width,
            },
        )
    }

    /// Concatenates matrices with the same row count along columns.
    pub fn concat_cols(&mut self, parts: &[Var]) -> Var {
        assert!(!parts.is_empty(), "concat needs at least one part");
        let r = self.shape(parts[0]).0;
        assert!(
            parts.iter().all(|&p| self.shape(p).0 == r),
            "concat parts must have equal rows"
        );
        let total: usize = parts.iter().map(|&p| self.shape(p).1).sum();
        let mut out = vec![0.0f32; r * total];
        let mut offset = 0;
        for &p in parts {
            let (_, w) = self.shape(p);
            let pv = &self.nodes[p.0].value;
            for i in 0..r {
                out[i * total + offset..i * total + offset + w]
                    .copy_from_slice(&pv[i * w..(i + 1) * w]);
            }
            offset += w;
        }
        self.push(
            r,
            total,
            out,
            Op::ConcatCols {
                parts: parts.iter().map(|p| p.0).collect(),
            },
        )
    }

    /// Diagonal selective state-space scan, the recurrence at the heart of Mamba.
    ///
    /// For each time step `t`, channel `d` and state `n`:
    /// `h[t,d,n] = exp(delta[t,d]·A[d,n]) · h[t-1,d,n] + delta[t,d]·B[t,n]·u[t,d]`, with
    /// `h[-1] = 0`, and the output `y[t,d] = Σ_n C[t,n]·h[t,d,n]`.
    ///
    /// Shapes: `u` and `delta` are `T×D`, `a` (`A`) is `D×N`, `b` and `c` are `T×N`.
    /// The result is `T×D`. `A` should be negative for a stable recurrence.
    pub fn selective_scan(&mut self, u: Var, delta: Var, a: Var, b: Var, c: Var) -> Var {
        let (t_len, d) = self.shape(u);
        let n = self.shape(a).1;
        assert_eq!(self.shape(delta), (t_len, d), "delta must be T x D");
        assert_eq!(self.shape(a), (d, n), "A must be D x N");
        assert_eq!(self.shape(b), (t_len, n), "B must be T x N");
        assert_eq!(self.shape(c), (t_len, n), "C must be T x N");
        let (uv, dv, av, bv, cv) = (
            &self.nodes[u.0].value,
            &self.nodes[delta.0].value,
            &self.nodes[a.0].value,
            &self.nodes[b.0].value,
            &self.nodes[c.0].value,
        );
        let mut h = vec![0.0f32; d * n];
        let mut out = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for dd in 0..d {
                let dl = dv[t * d + dd];
                let ut = uv[t * d + dd];
                for nn in 0..n {
                    let decay = libm::expf(dl * av[dd * n + nn]);
                    let hi = dd * n + nn;
                    h[hi] = decay * h[hi] + dl * bv[t * n + nn] * ut;
                    out[t * d + dd] += cv[t * n + nn] * h[hi];
                }
            }
        }
        self.push(
            t_len,
            d,
            out,
            Op::SelectiveScan {
                u: u.0,
                delta: delta.0,
                a: a.0,
                b: b.0,
                c: c.0,
            },
        )
    }

    /// SiLU, `x·σ(x)`, elementwise.
    pub fn silu(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|&x| silu(x)).collect();
        self.push(r, c, out, Op::Silu(a.0))
    }

    /// Softplus, `ln(1 + eˣ)`, elementwise.
    pub fn softplus(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|&x| softplus(x)).collect();
        self.push(r, c, out, Op::Softplus(a.0))
    }

    /// Elementwise exponential.
    pub fn exp(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0]
            .value
            .iter()
            .map(|&x| libm::expf(x))
            .collect();
        self.push(r, c, out, Op::Exp(a.0))
    }

    /// Logistic sigmoid, elementwise.
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|&x| sigmoid(x)).collect();
        self.push(r, c, out, Op::Sigmoid(a.0))
    }

    /// `max(x, 0)`, elementwise.
    pub fn relu(&mut self, a: Var) -> Var {
        let (r, c) = self.shape(a);
        let out = self.nodes[a.0].value.iter().map(|&x| x.max(0.0)).collect();
        self.push(r, c, out, Op::Relu(a.0))
    }

    /// Multiplies every row of `x [r×c]` elementwise by the `1×c` row `w`.
    pub fn mul_row(&mut self, x: Var, w: Var) -> Var {
        let (r, c) = self.shape(x);
        assert_eq!(self.shape(w), (1, c), "row must be 1 x cols");
        let xv = &self.nodes[x.0].value;
        let wv = &self.nodes[w.0].value;
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                out[i * c + j] = xv[i * c + j] * wv[j];
            }
        }
        self.push(r, c, out, Op::MulRow { x: x.0, w: w.0 })
    }

    /// RWKV's WKV mixing, the time-mixing core of RWKV-4.
    ///
    /// Output position `t` is a softmax-weighted average of `v[j]` over `j ≤ t`, with
    /// logits `k[j] − (t−1−j)·w` for `j < t` and `u + k[t]` for `j = t`. Each channel
    /// is independent. `w` is the per-channel decay (positive, so older positions fade)
    /// and `u` the bonus for the current token.
    ///
    /// This is the same quantity as the RWKV recurrence, written as a stable softmax
    /// (max-subtracted) instead of the running numerator and denominator, so it does
    /// not overflow for large keys. Cost is O(T²·D).
    ///
    /// Shapes: `k`, `v` are `T×D`; `w`, `u` are `1×D`. The result is `T×D`.
    pub fn wkv(&mut self, k: Var, v: Var, w: Var, u: Var) -> Var {
        let (t_len, d) = self.shape(k);
        assert_eq!(self.shape(v), (t_len, d), "v must match k");
        assert_eq!(self.shape(w), (1, d), "w must be 1 x D");
        assert_eq!(self.shape(u), (1, d), "u must be 1 x D");
        let (kv, vv, wv, uv) = (
            &self.nodes[k.0].value,
            &self.nodes[v.0].value,
            &self.nodes[w.0].value,
            &self.nodes[u.0].value,
        );
        let mut out = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for dd in 0..d {
                let pi = wkv_weights(kv, wv, uv, d, t, dd);
                for (j, p) in pi.iter().enumerate() {
                    out[t * d + dd] += p * vv[j * d + dd];
                }
            }
        }
        self.push(
            t_len,
            d,
            out,
            Op::Wkv {
                k: k.0,
                v: v.0,
                w: w.0,
                u: u.0,
            },
        )
    }

    /// Multi-head causal attention: `q`, `k`, `v` are `T×D` and split into `heads`
    /// equal column blocks. Each head runs [`Tape::causal_attention`]; the results are
    /// concatenated back to `T×D`.
    pub fn multi_head_attention(&mut self, q: Var, k: Var, v: Var, heads: usize) -> Var {
        let (_, d) = self.shape(q);
        assert!(heads > 0 && d % heads == 0, "dim must divide into heads");
        let hd = d / heads;
        let outs: Vec<Var> = (0..heads)
            .map(|h| {
                let qh = self.slice_cols(q, h * hd, hd);
                let kh = self.slice_cols(k, h * hd, hd);
                let vh = self.slice_cols(v, h * hd, hd);
                self.causal_attention(qh, kh, vh)
            })
            .collect();
        self.concat_cols(&outs)
    }

    /// Single-head causal self-attention over `q`, `k`, `v`, each `T×d`.
    /// Position `i` attends only to positions `0..=i`.
    pub fn causal_attention(&mut self, q: Var, k: Var, v: Var) -> Var {
        let (t, d) = self.shape(q);
        assert_eq!(self.shape(k), (t, d), "k must match q");
        assert_eq!(self.shape(v), (t, d), "v must match q");
        let probs = causal_probs(&self.nodes[q.0].value, &self.nodes[k.0].value, t, d);
        let vv = &self.nodes[v.0].value;
        let mut out = vec![0.0f32; t * d];
        for i in 0..t {
            for j in 0..=i {
                let p = probs[i * t + j];
                for c in 0..d {
                    out[i * d + c] += p * vv[j * d + c];
                }
            }
        }
        self.push(
            t,
            d,
            out,
            Op::CausalAttention {
                q: q.0,
                k: k.0,
                v: v.0,
            },
        )
    }

    /// Backpropagates from a 1×1 `loss` and returns gradients for every node that affects it.
    pub fn backward(&mut self, loss: Var) -> Grads {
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
                    let bt = transpose(bv, k, n);
                    let da = gemm(
                        &mut self.backend,
                        &mut self.fallbacks,
                        &out_grad,
                        &bt,
                        m,
                        n,
                        k,
                    );
                    let at = transpose(av, m, k);
                    let db = gemm(
                        &mut self.backend,
                        &mut self.fallbacks,
                        &at,
                        &out_grad,
                        k,
                        m,
                        n,
                    );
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
                Op::RmsNorm { x, gain, eps } => {
                    let (r, c) = (node.rows, node.cols);
                    let xv = &self.nodes[*x].value;
                    let gv = &self.nodes[*gain].value;
                    let mut dx = vec![0.0f32; r * c];
                    let mut dg = vec![0.0f32; c];
                    for i in 0..r {
                        let row = &xv[i * c..(i + 1) * c];
                        let dy = &out_grad[i * c..(i + 1) * c];
                        let inv = rms_inv(row, *eps);
                        // y_j = x_j · inv · g_j, with inv = (mean(x²) + eps)^(-1/2).
                        // d inv / d x_k = -inv³ · x_k / c, so the inv term contributes
                        // -inv³ / c · x_j · Σ_k dy_k g_k x_k.
                        let dot: f32 = (0..c).map(|k| dy[k] * gv[k] * row[k]).sum();
                        let coef = inv * inv * inv / c as f32 * dot;
                        for j in 0..c {
                            dx[i * c + j] = dy[j] * gv[j] * inv - row[j] * coef;
                            dg[j] += dy[j] * row[j] * inv;
                        }
                    }
                    accumulate(&mut grads, *x, &dx);
                    accumulate(&mut grads, *gain, &dg);
                }
                Op::Gather { table, ids } => {
                    let (vocab, d) = (self.nodes[*table].rows, self.nodes[*table].cols);
                    let mut dt = vec![0.0f32; vocab * d];
                    for (i, &id) in ids.iter().enumerate() {
                        for j in 0..d {
                            dt[id * d + j] += out_grad[i * d + j];
                        }
                    }
                    accumulate(&mut grads, *table, &dt);
                }
                Op::SliceCols { x, start, width } => {
                    let (r, c) = (self.nodes[*x].rows, self.nodes[*x].cols);
                    let mut dx = vec![0.0f32; r * c];
                    for i in 0..r {
                        for j in 0..*width {
                            dx[i * c + start + j] += out_grad[i * width + j];
                        }
                    }
                    accumulate(&mut grads, *x, &dx);
                }
                Op::ConcatCols { parts } => {
                    let total = node.cols;
                    let r = node.rows;
                    let mut offset = 0;
                    for &p in parts {
                        let w = self.nodes[p].cols;
                        let mut dp = vec![0.0f32; r * w];
                        for i in 0..r {
                            dp[i * w..(i + 1) * w].copy_from_slice(
                                &out_grad[i * total + offset..i * total + offset + w],
                            );
                        }
                        accumulate(&mut grads, p, &dp);
                        offset += w;
                    }
                }
                Op::SelectiveScan { u, delta, a, b, c } => {
                    let (t_len, d) = (node.rows, node.cols);
                    let n = self.nodes[*a].cols;
                    let uv = &self.nodes[*u].value;
                    let dv = &self.nodes[*delta].value;
                    let av = &self.nodes[*a].value;
                    let bv = &self.nodes[*b].value;
                    let cv = &self.nodes[*c].value;

                    // Recompute every hidden state h[t] (T×D×N) for the backward sweep.
                    let mut hs = vec![0.0f32; t_len * d * n];
                    let mut h = vec![0.0f32; d * n];
                    for t in 0..t_len {
                        for dd in 0..d {
                            let dl = dv[t * d + dd];
                            for nn in 0..n {
                                let decay = libm::expf(dl * av[dd * n + nn]);
                                let hi = dd * n + nn;
                                h[hi] = decay * h[hi] + dl * bv[t * n + nn] * uv[t * d + dd];
                                hs[(t * d + dd) * n + nn] = h[hi];
                            }
                        }
                    }

                    // Backpropagation through time. `carry` holds a[t+1] · ∂L/∂h[t+1],
                    // the part of ∂L/∂h[t] that comes from the future.
                    let mut du = vec![0.0f32; t_len * d];
                    let mut ddelta = vec![0.0f32; t_len * d];
                    let mut da = vec![0.0f32; d * n];
                    let mut db = vec![0.0f32; t_len * n];
                    let mut dc = vec![0.0f32; t_len * n];
                    let mut carry = vec![0.0f32; d * n];
                    for t in (0..t_len).rev() {
                        for dd in 0..d {
                            let dl = dv[t * d + dd];
                            let ut = uv[t * d + dd];
                            let gy = out_grad[t * d + dd];
                            for nn in 0..n {
                                let hi = dd * n + nn;
                                let h_t = hs[(t * d + dd) * n + nn];
                                let h_prev = if t > 0 {
                                    hs[((t - 1) * d + dd) * n + nn]
                                } else {
                                    0.0
                                };
                                // ∂L/∂h[t]: this step's output plus the future.
                                let gh = cv[t * n + nn] * gy + carry[hi];
                                let decay = libm::expf(dl * av[hi]);

                                dc[t * n + nn] += gy * h_t;
                                // h[t] = decay · h[t-1] + dl · B · u.
                                ddelta[t * d + dd] += gh * bv[t * n + nn] * ut;
                                db[t * n + nn] += gh * dl * ut;
                                du[t * d + dd] += gh * dl * bv[t * n + nn];
                                // decay = exp(dl · A).
                                let g_decay = gh * h_prev;
                                da[hi] += g_decay * decay * dl;
                                ddelta[t * d + dd] += g_decay * decay * av[hi];

                                carry[hi] = gh * decay;
                            }
                        }
                    }
                    accumulate(&mut grads, *u, &du);
                    accumulate(&mut grads, *delta, &ddelta);
                    accumulate(&mut grads, *a, &da);
                    accumulate(&mut grads, *b, &db);
                    accumulate(&mut grads, *c, &dc);
                }
                Op::Silu(a) => {
                    let da = zip(&out_grad, &self.nodes[*a].value, |g, x| {
                        let s = 1.0 / (1.0 + libm::expf(-x));
                        g * (s + x * s * (1.0 - s))
                    });
                    accumulate(&mut grads, *a, &da);
                }
                Op::Softplus(a) => {
                    let da = zip(&out_grad, &self.nodes[*a].value, |g, x| {
                        g / (1.0 + libm::expf(-x))
                    });
                    accumulate(&mut grads, *a, &da);
                }
                Op::Exp(a) => {
                    let da = zip(&out_grad, &node.value, |g, y| g * y);
                    accumulate(&mut grads, *a, &da);
                }
                Op::Sigmoid(a) => {
                    let da = zip(&out_grad, &node.value, |g, y| g * y * (1.0 - y));
                    accumulate(&mut grads, *a, &da);
                }
                Op::Relu(a) => {
                    let da = zip(&out_grad, &self.nodes[*a].value, |g, x| {
                        if x > 0.0 {
                            g
                        } else {
                            0.0
                        }
                    });
                    accumulate(&mut grads, *a, &da);
                }
                Op::MulRow { x, w } => {
                    let (r, c) = (node.rows, node.cols);
                    let xv = &self.nodes[*x].value;
                    let wv = &self.nodes[*w].value;
                    let mut dx = vec![0.0f32; r * c];
                    let mut dw = vec![0.0f32; c];
                    for i in 0..r {
                        for j in 0..c {
                            let g = out_grad[i * c + j];
                            dx[i * c + j] = g * wv[j];
                            dw[j] += g * xv[i * c + j];
                        }
                    }
                    accumulate(&mut grads, *x, &dx);
                    accumulate(&mut grads, *w, &dw);
                }
                Op::Wkv { k, v, w, u } => {
                    let (t_len, d) = (node.rows, node.cols);
                    let kv = &self.nodes[*k].value;
                    let vv = &self.nodes[*v].value;
                    let wv = &self.nodes[*w].value;
                    let uv = &self.nodes[*u].value;
                    let y = &node.value;
                    let mut dk = vec![0.0f32; t_len * d];
                    let mut dv = vec![0.0f32; t_len * d];
                    let mut dw = vec![0.0f32; d];
                    let mut du = vec![0.0f32; d];
                    for t in 0..t_len {
                        for dd in 0..d {
                            let pi = wkv_weights(kv, wv, uv, d, t, dd);
                            let dy = out_grad[t * d + dd];
                            let yt = y[t * d + dd];
                            for (j, &p) in pi.iter().enumerate() {
                                let vj = vv[j * d + dd];
                                // Softmax backward over the logits of row t.
                                let dl = p * dy * (vj - yt);
                                dv[j * d + dd] += p * dy;
                                // Logit l[t,j] depends on k[j] in both branches.
                                dk[j * d + dd] += dl;
                                if j == t {
                                    du[dd] += dl;
                                } else {
                                    dw[dd] -= dl * (t - 1 - j) as f32;
                                }
                            }
                        }
                    }
                    accumulate(&mut grads, *k, &dk);
                    accumulate(&mut grads, *v, &dv);
                    accumulate(&mut grads, *w, &dw);
                    accumulate(&mut grads, *u, &du);
                }
                Op::CausalAttention { q, k, v } => {
                    let (t, d) = (node.rows, node.cols);
                    let qv = &self.nodes[*q].value;
                    let kv = &self.nodes[*k].value;
                    let vv = &self.nodes[*v].value;
                    let probs = causal_probs(qv, kv, t, d);
                    let scale = 1.0 / libm::sqrtf(d as f32);
                    let dout = &out_grad;

                    // dV = Pᵀ dO.
                    let mut dv = vec![0.0f32; t * d];
                    // dP_ij = dO_i · v_j, only for j ≤ i.
                    let mut dp = vec![0.0f32; t * t];
                    for i in 0..t {
                        for j in 0..=i {
                            let p = probs[i * t + j];
                            let mut acc = 0.0f32;
                            for c in 0..d {
                                dv[j * d + c] += p * dout[i * d + c];
                                acc += dout[i * d + c] * vv[j * d + c];
                            }
                            dp[i * t + j] = acc;
                        }
                    }
                    // Softmax backward per row: dS_ij = P_ij (dP_ij - Σ_k dP_ik P_ik).
                    let mut ds = vec![0.0f32; t * t];
                    for i in 0..t {
                        let dot: f32 = (0..=i).map(|j| dp[i * t + j] * probs[i * t + j]).sum();
                        for j in 0..=i {
                            ds[i * t + j] = probs[i * t + j] * (dp[i * t + j] - dot);
                        }
                    }
                    // S = q kᵀ · scale, so dQ = dS · k · scale and dK = dSᵀ · q · scale.
                    let mut dq = vec![0.0f32; t * d];
                    let mut dk = vec![0.0f32; t * d];
                    for i in 0..t {
                        for j in 0..=i {
                            let g = ds[i * t + j] * scale;
                            for c in 0..d {
                                dq[i * d + c] += g * kv[j * d + c];
                                dk[j * d + c] += g * qv[i * d + c];
                            }
                        }
                    }
                    accumulate(&mut grads, *q, &dq);
                    accumulate(&mut grads, *k, &dk);
                    accumulate(&mut grads, *v, &dv);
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

/// Logistic sigmoid.
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + libm::expf(-x))
}

/// SiLU, `x·σ(x)`, as in `tpt_llm_model`.
fn silu(x: f32) -> f32 {
    x / (1.0 + libm::expf(-x))
}

/// Softplus, `ln(1 + eˣ)`, without overflow for large `x`.
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        libm::log1pf(libm::expf(x))
    }
}

/// Normalised WKV weights `π[t, j]` for `j = 0..=t` in channel `dd`, computed with a
/// max-subtracted softmax.
fn wkv_weights(k: &[f32], w: &[f32], u: &[f32], dim: usize, t: usize, dd: usize) -> Vec<f32> {
    let mut logits = Vec::with_capacity(t + 1);
    for j in 0..=t {
        let l = if j == t {
            u[dd] + k[t * dim + dd]
        } else {
            k[j * dim + dd] - (t - 1 - j) as f32 * w[dd]
        };
        logits.push(l);
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for l in logits.iter_mut() {
        *l = libm::expf(*l - max);
        sum += *l;
    }
    for l in logits.iter_mut() {
        *l /= sum;
    }
    logits
}

/// `(mean(x²) + eps)^(-1/2)` for one row.
fn rms_inv(row: &[f32], eps: f32) -> f32 {
    let mean_sq: f32 = row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32;
    1.0 / libm::sqrtf(mean_sq + eps)
}

/// Causal attention probabilities, a `T×T` matrix that is zero above the diagonal.
fn causal_probs(q: &[f32], k: &[f32], t: usize, d: usize) -> Vec<f32> {
    let scale = 1.0 / libm::sqrtf(d as f32);
    let mut probs = vec![0.0f32; t * t];
    for i in 0..t {
        let mut max = f32::NEG_INFINITY;
        let mut scores = vec![0.0f32; i + 1];
        for (j, score) in scores.iter_mut().enumerate() {
            let dot: f32 = (0..d).map(|c| q[i * d + c] * k[j * d + c]).sum();
            *score = dot * scale;
            max = max.max(*score);
        }
        let mut sum = 0.0f32;
        for (j, score) in scores.iter().enumerate() {
            let e = libm::expf(score - max);
            probs[i * t + j] = e;
            sum += e;
        }
        for j in 0..=i {
            probs[i * t + j] /= sum;
        }
    }
    probs
}

/// `out[m×n] = a[m×k] · b[k×n]`, on the backend if one is set and succeeds, else on the CPU.
fn gemm(
    backend: &mut Option<Box<dyn MatmulBackend>>,
    fallbacks: &mut usize,
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    if let Some(be) = backend.as_mut() {
        let mut out = vec![0.0f32; m * n];
        if be.matmul(a, b, &mut out, m, k, n).is_ok() {
            return out;
        }
        *fallbacks += 1;
    }
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            let x = a[i * k + p];
            for j in 0..n {
                out[i * n + j] += x * b[p * n + j];
            }
        }
    }
    out
}

/// Transpose of a `rows×cols` row-major matrix, as `cols×rows`.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = x[i * cols + j];
        }
    }
    out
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

/// Learned parameters of one pre-norm transformer block, as tape handles.
#[derive(Clone, Copy, Debug)]
pub struct BlockVars {
    /// RMSNorm gain before attention, `1×D`.
    pub ln1: Var,
    /// Query projection, `D×D`.
    pub wq: Var,
    /// Key projection, `D×D`.
    pub wk: Var,
    /// Value projection, `D×D`.
    pub wv: Var,
    /// Output projection, `D×D`.
    pub wo: Var,
    /// RMSNorm gain before the MLP, `1×D`.
    pub ln2: Var,
    /// MLP up projection, `D×H`.
    pub w1: Var,
    /// MLP up bias, `1×H`.
    pub b1: Var,
    /// MLP down projection, `H×D`.
    pub w2: Var,
    /// MLP down bias, `1×D`.
    pub b2: Var,
}

/// RMSNorm epsilon used by [`transformer_block`].
pub const NORM_EPS: f32 = 1e-5;

/// One pre-norm transformer block: `x + Attn(Norm(x))`, then `+ MLP(Norm(·))`.
/// `x` is `T×D`; `heads` must divide `D`.
pub fn transformer_block(tape: &mut Tape, x: Var, p: &BlockVars, heads: usize) -> Var {
    let h = tape.rms_norm(x, p.ln1, NORM_EPS);
    let q = tape.matmul(h, p.wq);
    let k = tape.matmul(h, p.wk);
    let v = tape.matmul(h, p.wv);
    let attn = tape.multi_head_attention(q, k, v, heads);
    let attn = tape.matmul(attn, p.wo);
    let x2 = tape.add(x, attn);

    let h2 = tape.rms_norm(x2, p.ln2, NORM_EPS);
    let m = tape.matmul(h2, p.w1);
    let m = tape.add_bias(m, p.b1);
    let m = tape.gelu(m);
    let m = tape.matmul(m, p.w2);
    let m = tape.add_bias(m, p.b2);
    tape.add(x2, m)
}

/// Depthwise causal convolution width in the Mamba block (matches `tpt_llm_model::CONV_K`).
pub const CONV_K: usize = 4;

/// Learned parameters of one Mamba block, as tape handles. `D` is the width, `S` the
/// state size. Matrices use `x · W` orientation, as in [`Tape::matmul`].
#[derive(Clone, Debug)]
pub struct MambaVars {
    /// RMSNorm gain, `1×D`.
    pub norm: Var,
    /// Input branch projection, `D×D` and bias `1×D`.
    pub x_w: Var,
    /// Input branch bias, `1×D`.
    pub x_b: Var,
    /// Gate branch projection, `D×D`.
    pub z_w: Var,
    /// Gate branch bias, `1×D`.
    pub z_b: Var,
    /// Depthwise conv taps, one `1×D` row per tap, oldest tap first.
    pub conv_w: [Var; CONV_K],
    /// Depthwise conv bias, `1×D`.
    pub conv_b: Var,
    /// Step-size projection, `D×D`.
    pub delta_w: Var,
    /// Step-size bias, `1×D`.
    pub delta_b: Var,
    /// B projection, `D×S`.
    pub b_w: Var,
    /// B bias, `1×S`.
    pub b_b: Var,
    /// C projection, `D×S`.
    pub c_w: Var,
    /// C bias, `1×S`.
    pub c_b: Var,
    /// `log(-A)`, `D×S`. The recurrence uses `A = -exp(a_log)`.
    pub a_log: Var,
    /// Skip weight per channel, `1×D`.
    pub d_skip: Var,
    /// Output projection, `D×D`.
    pub out_w: Var,
    /// Output bias, `1×D`.
    pub out_b: Var,
}

impl MambaVars {
    /// Number of tensors in the block, in the order [`MambaVars::from_slice`] reads them.
    pub const COUNT: usize = 16 + CONV_K;

    /// Builds the handles from a slice of [`Var`]s in declaration order:
    /// norm, x_w, x_b, z_w, z_b, the `CONV_K` conv taps, then conv_b, delta_w, delta_b,
    /// b_w, b_b, c_w, c_b, a_log, d_skip, out_w, out_b.
    pub fn from_slice(v: &[Var]) -> Self {
        assert_eq!(
            v.len(),
            Self::COUNT,
            "MambaVars needs {} tensors",
            Self::COUNT
        );
        let mut conv_w = [v[5]; CONV_K];
        conv_w.copy_from_slice(&v[5..5 + CONV_K]);
        let r = 5 + CONV_K;
        MambaVars {
            norm: v[0],
            x_w: v[1],
            x_b: v[2],
            z_w: v[3],
            z_b: v[4],
            conv_w,
            conv_b: v[r],
            delta_w: v[r + 1],
            delta_b: v[r + 2],
            b_w: v[r + 3],
            b_b: v[r + 4],
            c_w: v[r + 5],
            c_b: v[r + 6],
            a_log: v[r + 7],
            d_skip: v[r + 8],
            out_w: v[r + 9],
            out_b: v[r + 10],
        }
    }
}

/// One Mamba block over a `T×D` sequence, with state size `S` taken from `a_log`:
/// `x + out(SSM(conv(x_proj(u))) · silu(z_proj(u)) + D·x)`, where `u = RMSNorm(x)`.
/// Mirrors `tpt_llm_model::MambaBlock::forward`.
pub fn mamba_block(tape: &mut Tape, x: Var, p: &MambaVars) -> Var {
    let (t_len, d) = tape.shape(x);
    let u = tape.rms_norm(x, p.norm, NORM_EPS);

    let xp = tape.matmul(u, p.x_w);
    let xp = tape.add_bias(xp, p.x_b);
    let z = tape.matmul(u, p.z_w);
    let z = tape.add_bias(z, p.z_b);

    // Causal depthwise conv: tap k looks back `CONV_K - 1 - k` steps; positions before
    // the start contribute zero.
    let mut acc: Option<Var> = None;
    for (k, &w) in p.conv_w.iter().enumerate() {
        let lag = CONV_K - 1 - k;
        let ids: Vec<usize> = (0..t_len).map(|t| t.saturating_sub(lag)).collect();
        let shifted = tape.gather(xp, &ids);
        let valid: Vec<f32> = (0..t_len)
            .flat_map(|t| core::iter::repeat(if t >= lag { 1.0 } else { 0.0 }).take(d))
            .collect();
        let mask = tape.leaf(t_len, d, valid);
        let shifted = tape.mul(shifted, mask);
        let term = tape.mul_row(shifted, w);
        acc = Some(match acc {
            None => term,
            Some(a) => tape.add(a, term),
        });
    }
    let conv = tape.add_bias(acc.expect("CONV_K > 0"), p.conv_b);
    let xc = tape.silu(conv);

    // Input-dependent selection parameters.
    let delta = tape.matmul(xc, p.delta_w);
    let delta = tape.add_bias(delta, p.delta_b);
    let delta = tape.softplus(delta);
    let b = tape.matmul(xc, p.b_w);
    let b = tape.add_bias(b, p.b_b);
    let c = tape.matmul(xc, p.c_w);
    let c = tape.add_bias(c, p.c_b);

    // A = -exp(a_log) < 0.
    let a = tape.exp(p.a_log);
    let a = tape.scale(a, -1.0);

    let y = tape.selective_scan(xc, delta, a, b, c);
    let skip = tape.mul_row(xc, p.d_skip);
    let y = tape.add(y, skip);

    let gate = tape.silu(z);
    let gated = tape.mul(y, gate);
    let out = tape.matmul(gated, p.out_w);
    let out = tape.add_bias(out, p.out_b);
    tape.add(x, out)
}

/// A linear layer as tape handles: weight `I×O` and bias `1×O`, with `x · W + b`.
#[derive(Clone, Copy, Debug)]
pub struct LinearVars {
    /// Weight, `I×O`.
    pub w: Var,
    /// Bias, `1×O`.
    pub b: Var,
}

impl LinearVars {
    fn apply(&self, tape: &mut Tape, x: Var) -> Var {
        let y = tape.matmul(x, self.w);
        tape.add_bias(y, self.b)
    }
}

/// Learned parameters of one RWKV-4 block, as tape handles. Matches
/// `tpt_llm_model::RwkvBlock` (with RMSNorm in place of LayerNorm, as there).
#[derive(Clone, Copy, Debug)]
pub struct RwkvVars {
    /// Norm before time mixing, `1×D`.
    pub ln1: Var,
    /// Norm before channel mixing, `1×D`.
    pub ln2: Var,
    /// Time-mix token-shift weight for the key, `1×D`.
    pub mix_k: Var,
    /// Time-mix token-shift weight for the value, `1×D`.
    pub mix_v: Var,
    /// Time-mix token-shift weight for the receptance, `1×D`.
    pub mix_r: Var,
    /// Raw per-channel decay; the decay rate is `exp(decay)`, `1×D`.
    pub decay: Var,
    /// Per-channel bonus for the current token, `1×D`.
    pub first: Var,
    /// Channel-mix token-shift weight for the key, `1×D`.
    pub cmix_k: Var,
    /// Channel-mix token-shift weight for the receptance, `1×D`.
    pub cmix_r: Var,
    /// Time-mix key projection.
    pub wk: LinearVars,
    /// Time-mix value projection.
    pub wv: LinearVars,
    /// Time-mix receptance projection.
    pub wr: LinearVars,
    /// Time-mix output projection.
    pub wo: LinearVars,
    /// Channel-mix key projection.
    pub ck: LinearVars,
    /// Channel-mix value projection.
    pub cv: LinearVars,
    /// Channel-mix receptance projection.
    pub cr: LinearVars,
}

impl RwkvVars {
    /// Number of tensors, in the order [`RwkvVars::from_slice`] reads them.
    pub const COUNT: usize = 9 + 7 * 2;

    /// Builds the handles from [`Var`]s in declaration order: ln1, ln2, mix_k, mix_v,
    /// mix_r, decay, first, cmix_k, cmix_r, then each linear's weight and bias for
    /// wk, wv, wr, wo, ck, cv, cr.
    pub fn from_slice(v: &[Var]) -> Self {
        assert_eq!(
            v.len(),
            Self::COUNT,
            "RwkvVars needs {} tensors",
            Self::COUNT
        );
        let lin = |i: usize| LinearVars {
            w: v[9 + 2 * i],
            b: v[10 + 2 * i],
        };
        RwkvVars {
            ln1: v[0],
            ln2: v[1],
            mix_k: v[2],
            mix_v: v[3],
            mix_r: v[4],
            decay: v[5],
            first: v[6],
            cmix_k: v[7],
            cmix_r: v[8],
            wk: lin(0),
            wv: lin(1),
            wr: lin(2),
            wo: lin(3),
            ck: lin(4),
            cv: lin(5),
            cr: lin(6),
        }
    }
}

/// The previous position's row for each row of `u` (`T×D`): row `t` becomes row `t-1`,
/// and row 0 becomes zero. This is RWKV's token shift.
fn shift_prev(tape: &mut Tape, u: Var) -> Var {
    let (t_len, d) = tape.shape(u);
    let ids: Vec<usize> = (0..t_len).map(|t| t.saturating_sub(1)).collect();
    let shifted = tape.gather(u, &ids);
    let valid: Vec<f32> = (0..t_len)
        .flat_map(|t| core::iter::repeat(if t >= 1 { 1.0 } else { 0.0 }).take(d))
        .collect();
    let mask = tape.leaf(t_len, d, valid);
    tape.mul(shifted, mask)
}

/// Token-shift mix `u + mix ⊙ (prev − u)`, which equals `mix·u + (1 − mix)·prev`.
fn token_mix(tape: &mut Tape, u: Var, prev: Var, mix: Var) -> Var {
    let neg_u = tape.scale(u, -1.0);
    let diff = tape.add(prev, neg_u);
    let scaled = tape.mul_row(diff, mix);
    tape.add(u, scaled)
}

/// One RWKV-4 block over a `T×D` sequence:
/// `h = x + TimeMix(Norm(x))`, then `h + σ(r_c) · V_c(ReLU(K_c(·))²)`.
/// Mirrors `tpt_llm_model::RwkvBlock::forward`.
pub fn rwkv_block(tape: &mut Tape, x: Var, p: &RwkvVars) -> Var {
    // Time mixing.
    let u = tape.rms_norm(x, p.ln1, NORM_EPS);
    let prev = shift_prev(tape, u);
    let xk = token_mix(tape, u, prev, p.mix_k);
    let xv = token_mix(tape, u, prev, p.mix_v);
    let xr = token_mix(tape, u, prev, p.mix_r);
    let k = p.wk.apply(tape, xk);
    let v = p.wv.apply(tape, xv);
    let r = p.wr.apply(tape, xr);
    // The WKV op takes the positive decay rate exp(decay).
    let rate = tape.exp(p.decay);
    let wkv = tape.wkv(k, v, rate, p.first);
    let gate = tape.sigmoid(r);
    let gated = tape.mul(gate, wkv);
    let time_out = p.wo.apply(tape, gated);
    let h = tape.add(x, time_out);

    // Channel mixing.
    let u2 = tape.rms_norm(h, p.ln2, NORM_EPS);
    let prev2 = shift_prev(tape, u2);
    let ck_in = token_mix(tape, u2, prev2, p.cmix_k);
    let cr_in = token_mix(tape, u2, prev2, p.cmix_r);
    let kc = p.ck.apply(tape, ck_in);
    let kc = tape.relu(kc);
    let relu_sq = tape.mul(kc, kc);
    let vc = p.cv.apply(tape, relu_sq);
    let rc = p.cr.apply(tape, cr_in);
    let gate_c = tape.sigmoid(rc);
    let mixed = tape.mul(gate_c, vc);
    tape.add(h, mixed)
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

    /// Compares the analytic gradient of every input entry with central differences.
    fn check(inputs: &[(usize, usize, Vec<f32>)], build: &dyn Fn(&mut Tape, &[Var]) -> Var) {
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
    fn rms_norm_gradient() {
        let inputs = [(3, 4, values(12, 22)), (1, 4, values(4, 23))];
        check(&inputs, &|t, v| {
            let y = t.rms_norm(v[0], v[1], 1e-5);
            let w = t.leaf(3, 4, values(12, 24));
            let p = t.mul(y, w);
            t.sum(p)
        });
    }

    #[test]
    fn rms_norm_normalizes_rows() {
        let mut t = Tape::new();
        let x = t.leaf(2, 4, values(8, 25));
        let gain = t.leaf(1, 4, vec![1.0; 4]);
        let y = t.rms_norm(x, gain, 0.0);
        for row in t.value(y).chunks(4) {
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / 4.0;
            assert!((ms - 1.0).abs() < 1e-5, "mean square {ms}");
        }
    }

    #[test]
    fn causal_attention_gradient() {
        let (t, d) = (4, 3);
        let inputs = [
            (t, d, values(t * d, 26)),
            (t, d, values(t * d, 27)),
            (t, d, values(t * d, 28)),
        ];
        check(&inputs, &|tape, v| {
            let o = tape.causal_attention(v[0], v[1], v[2]);
            let w = tape.leaf(t, d, values(t * d, 29));
            let p = tape.mul(o, w);
            tape.sum(p)
        });
    }

    #[test]
    fn causal_attention_ignores_future_positions() {
        let (t, d) = (4, 2);
        let run = |v_data: Vec<f32>| -> Vec<f32> {
            let mut tape = Tape::new();
            let q = tape.leaf(t, d, values(t * d, 30));
            let k = tape.leaf(t, d, values(t * d, 31));
            let v = tape.leaf(t, d, v_data);
            let o = tape.causal_attention(q, k, v);
            tape.value(o).to_vec()
        };
        let base_v = values(t * d, 32);
        let mut changed_v = base_v.clone();
        changed_v[(t - 1) * d] += 5.0; // only the last position changes
        let a = run(base_v.clone());
        let b = run(changed_v);
        // Positions 0..t-1 cannot see the last one, so they are unchanged.
        assert_eq!(&a[..(t - 1) * d], &b[..(t - 1) * d]);
        assert_ne!(&a[(t - 1) * d..], &b[(t - 1) * d..]);
    }

    #[test]
    fn causal_attention_first_position_copies_value() {
        let (t, d) = (3, 2);
        let mut tape = Tape::new();
        let q = tape.leaf(t, d, values(t * d, 33));
        let k = tape.leaf(t, d, values(t * d, 34));
        let vdata = values(t * d, 35);
        let v = tape.leaf(t, d, vdata.clone());
        let o = tape.causal_attention(q, k, v);
        // Position 0 attends only to itself, so its output is v[0].
        assert_eq!(&tape.value(o)[..d], &vdata[..d]);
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
            let (_, mut t, params, loss) = loss_at(&w1, &w2);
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

    #[test]
    fn gather_gradient_accumulates_repeated_ids() {
        let inputs = [(4, 3, values(12, 36))];
        check(&inputs, &|t, v| {
            let g = t.gather(v[0], &[1, 3, 1]);
            let w = t.leaf(3, 3, values(9, 37));
            let p = t.mul(g, w);
            t.sum(p)
        });
    }

    #[test]
    fn selective_scan_gradient() {
        let (t_len, d, n) = (5, 3, 2);
        let inputs = [
            (t_len, d, values(t_len * d, 60)),
            // Step sizes are positive: 0.1..0.9.
            (
                t_len,
                d,
                values(t_len * d, 61)
                    .iter()
                    .map(|x| 0.5 + 0.4 * x)
                    .collect(),
            ),
            // A is negative, so the recurrence decays.
            (
                d,
                n,
                values(d * n, 62).iter().map(|x| -(1.0 + 0.5 * x)).collect(),
            ),
            (t_len, n, values(t_len * n, 63)),
            (t_len, n, values(t_len * n, 64)),
        ];
        check(&inputs, &|t, v| {
            let y = t.selective_scan(v[0], v[1], v[2], v[3], v[4]);
            let w = t.leaf(t_len, d, values(t_len * d, 65));
            let p = t.mul(y, w);
            t.sum(p)
        });
    }

    #[test]
    fn selective_scan_single_step_is_closed_form() {
        // h = dl · B · u and y = C · h when there is no earlier state.
        let mut t = Tape::new();
        let u = t.leaf(1, 1, vec![2.0]);
        let dl = t.leaf(1, 1, vec![0.5]);
        let a = t.leaf(1, 2, vec![-1.0, -3.0]);
        let b = t.leaf(1, 2, vec![1.0, 4.0]);
        let c = t.leaf(1, 2, vec![3.0, 0.5]);
        let y = t.selective_scan(u, dl, a, b, c);
        // h = [0.5·1·2, 0.5·4·2] = [1, 4]; y = 3·1 + 0.5·4 = 5.
        assert!((t.value(y)[0] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn selective_scan_zero_step_size_gives_zero() {
        let (t_len, d, n) = (4, 2, 3);
        let mut t = Tape::new();
        let u = t.leaf(t_len, d, values(t_len * d, 66));
        let dl = t.leaf(t_len, d, vec![0.0; t_len * d]);
        let a = t.leaf(d, n, values(d * n, 67));
        let b = t.leaf(t_len, n, values(t_len * n, 68));
        let c = t.leaf(t_len, n, values(t_len * n, 69));
        let y = t.selective_scan(u, dl, a, b, c);
        assert!(t.value(y).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn selective_scan_is_causal() {
        let (t_len, d, n) = (5, 2, 2);
        let run = |u_data: Vec<f32>| -> Vec<f32> {
            let mut t = Tape::new();
            let u = t.leaf(t_len, d, u_data);
            let dl = t.leaf(
                t_len,
                d,
                values(t_len * d, 70)
                    .iter()
                    .map(|x| 0.5 + 0.2 * x)
                    .collect(),
            );
            let a = t.leaf(d, n, vec![-0.5; d * n]);
            let b = t.leaf(t_len, n, values(t_len * n, 71));
            let c = t.leaf(t_len, n, values(t_len * n, 72));
            let y = t.selective_scan(u, dl, a, b, c);
            t.value(y).to_vec()
        };
        let base = values(t_len * d, 73);
        let mut changed = base.clone();
        changed[(t_len - 1) * d] += 3.0; // only the last step changes
        let a = run(base);
        let b = run(changed);
        assert_eq!(&a[..(t_len - 1) * d], &b[..(t_len - 1) * d]);
    }

    #[test]
    fn wkv_matches_the_naive_recurrence() {
        // Naive form: num/den with explicit exponentials, in f64.
        let (t_len, d) = (5, 3);
        let k = values(t_len * d, 74);
        let v = values(t_len * d, 75);
        let w: Vec<f32> = values(d, 76).iter().map(|x| 0.3 + 0.2 * x).collect();
        let u = values(d, 77);
        let mut tape = Tape::new();
        let kl = tape.leaf(t_len, d, k.clone());
        let vl = tape.leaf(t_len, d, v.clone());
        let wl = tape.leaf(1, d, w.clone());
        let ul = tape.leaf(1, d, u.clone());
        let y = tape.wkv(kl, vl, wl, ul);
        for t in 0..t_len {
            for dd in 0..d {
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for j in 0..t {
                    let e = (k[j * d + dd] as f64) - ((t - 1 - j) as f64) * (w[dd] as f64);
                    num += libm::exp(e) * v[j * d + dd] as f64;
                    den += libm::exp(e);
                }
                let bonus = libm::exp((u[dd] + k[t * d + dd]) as f64);
                num += bonus * v[t * d + dd] as f64;
                den += bonus;
                let expected = num / den;
                let got = tape.value(y)[t * d + dd] as f64;
                assert!(
                    (got - expected).abs() < 1e-5,
                    "t={t} d={dd}: {got} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn wkv_gradient() {
        let (t_len, d) = (4, 3);
        let inputs = [
            (t_len, d, values(t_len * d, 78)),
            (t_len, d, values(t_len * d, 79)),
            (1, d, values(d, 80).iter().map(|x| 0.3 + 0.2 * x).collect()),
            (1, d, values(d, 81)),
        ];
        check(&inputs, &|t, v| {
            let y = t.wkv(v[0], v[1], v[2], v[3]);
            let g = t.leaf(t_len, d, values(t_len * d, 82));
            let p = t.mul(y, g);
            t.sum(p)
        });
    }

    #[test]
    fn wkv_is_stable_for_large_keys() {
        let (t_len, d) = (6, 2);
        let k: Vec<f32> = (0..t_len * d).map(|i| 300.0 - 40.0 * i as f32).collect();
        let mut tape = Tape::new();
        let kl = tape.leaf(t_len, d, k);
        let vl = tape.leaf(t_len, d, values(t_len * d, 83));
        let wl = tape.leaf(1, d, vec![0.5; d]);
        let ul = tape.leaf(1, d, vec![0.0; d]);
        let y = tape.wkv(kl, vl, wl, ul);
        assert!(tape.value(y).iter().all(|x| x.is_finite()));
    }

    #[test]
    fn wkv_is_causal() {
        let (t_len, d) = (5, 2);
        let run = |v_data: Vec<f32>| -> Vec<f32> {
            let mut tape = Tape::new();
            let k = tape.leaf(t_len, d, values(t_len * d, 84));
            let v = tape.leaf(t_len, d, v_data);
            let w = tape.leaf(1, d, vec![0.4; d]);
            let u = tape.leaf(1, d, vec![0.1; d]);
            let y = tape.wkv(k, v, w, u);
            tape.value(y).to_vec()
        };
        let base = values(t_len * d, 85);
        let mut changed = base.clone();
        changed[(t_len - 1) * d] += 4.0;
        let a = run(base);
        let b = run(changed);
        assert_eq!(&a[..(t_len - 1) * d], &b[..(t_len - 1) * d]);
    }

    #[test]
    fn gather_returns_selected_rows() {
        let mut t = Tape::new();
        let table = t.leaf(3, 2, vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0]);
        let g = t.gather(table, &[2, 0]);
        assert_eq!(t.value(g), &[20.0, 21.0, 0.0, 1.0]);
    }

    #[test]
    fn slice_and_concat_gradient() {
        let inputs = [(2, 6, values(12, 38))];
        check(&inputs, &|t, v| {
            let a = t.slice_cols(v[0], 4, 2);
            let b = t.slice_cols(v[0], 0, 2);
            let c = t.concat_cols(&[a, b]);
            let w = t.leaf(2, 4, values(8, 39));
            let p = t.mul(c, w);
            t.sum(p)
        });
    }

    #[test]
    fn multi_head_attention_gradient() {
        let (t_len, d, heads) = (3, 4, 2);
        let inputs = [
            (t_len, d, values(t_len * d, 40)),
            (t_len, d, values(t_len * d, 41)),
            (t_len, d, values(t_len * d, 42)),
        ];
        check(&inputs, &|t, v| {
            let o = t.multi_head_attention(v[0], v[1], v[2], heads);
            let w = t.leaf(t_len, d, values(t_len * d, 43));
            let p = t.mul(o, w);
            t.sum(p)
        });
    }

    #[test]
    fn multi_head_with_one_head_matches_single_head() {
        let (t_len, d) = (3, 4);
        let (q, k, v) = (
            values(t_len * d, 44),
            values(t_len * d, 45),
            values(t_len * d, 46),
        );
        let mut a = Tape::new();
        let (qa, ka, va) = (
            a.leaf(t_len, d, q.clone()),
            a.leaf(t_len, d, k.clone()),
            a.leaf(t_len, d, v.clone()),
        );
        let oa = a.multi_head_attention(qa, ka, va, 1);
        let mut b = Tape::new();
        let (qb, kb, vb) = (
            b.leaf(t_len, d, q),
            b.leaf(t_len, d, k),
            b.leaf(t_len, d, v),
        );
        let ob = b.causal_attention(qb, kb, vb);
        for (x, y) in a.value(oa).iter().zip(b.value(ob)) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn transformer_block_gradient() {
        let (t_len, d, h) = (3, 4, 6);
        let gain = |seed| -> Vec<f32> { values(d, seed).iter().map(|x| 1.0 + 0.5 * x).collect() };
        let inputs = [
            (t_len, d, values(t_len * d, 47)),
            (1, d, gain(48)),
            (d, d, values(d * d, 49)),
            (d, d, values(d * d, 50)),
            (d, d, values(d * d, 51)),
            (d, d, values(d * d, 52)),
            (1, d, gain(53)),
            (d, h, values(d * h, 54)),
            (1, h, values(h, 55)),
            (h, d, values(h * d, 56)),
            (1, d, values(d, 57)),
        ];
        check(&inputs, &|t, v| {
            let p = BlockVars {
                ln1: v[1],
                wq: v[2],
                wk: v[3],
                wv: v[4],
                wo: v[5],
                ln2: v[6],
                w1: v[7],
                b1: v[8],
                w2: v[9],
                b2: v[10],
            };
            let out = transformer_block(t, v[0], &p, 2);
            let w = t.leaf(t_len, d, values(t_len * d, 58));
            let prod = t.mul(out, w);
            t.sum(prod)
        });
    }

    /// Values for a Mamba block's inputs, scaled to keep the recurrence tame.
    fn mamba_inputs(t_len: usize, d: usize, n: usize) -> Vec<(usize, usize, Vec<f32>)> {
        let small = |len, seed| -> Vec<f32> { values(len, seed).iter().map(|x| 0.5 * x).collect() };
        let gain = |seed| -> Vec<f32> { values(d, seed).iter().map(|x| 1.0 + 0.3 * x).collect() };
        let mut v = vec![
            (t_len, d, small(t_len * d, 90)), // x
            (1, d, gain(91)),                 // norm gain
            (d, d, small(d * d, 92)),         // x_w
            (1, d, small(d, 93)),             // x_b
            (d, d, small(d * d, 94)),         // z_w
            (1, d, small(d, 95)),             // z_b
        ];
        for k in 0..CONV_K {
            v.push((1, d, small(d, 96 + k as u32)));
        }
        v.extend([
            (1, d, small(d, 100)),     // conv_b
            (d, d, small(d * d, 101)), // delta_w
            (1, d, small(d, 102)),     // delta_b
            (d, n, small(d * n, 103)), // b_w
            (1, n, small(n, 104)),     // b_b
            (d, n, small(d * n, 105)), // c_w
            (1, n, small(n, 106)),     // c_b
            (d, n, small(d * n, 107)), // a_log
            (1, d, small(d, 108)),     // d_skip
            (d, d, small(d * d, 109)), // out_w
            (1, d, small(d, 110)),     // out_b
        ]);
        v
    }

    #[test]
    fn mamba_block_gradient() {
        let (t_len, d, n) = (4, 3, 2);
        let inputs = mamba_inputs(t_len, d, n);
        check(&inputs, &|t, v| {
            let p = MambaVars::from_slice(&v[1..]);
            let out = mamba_block(t, v[0], &p);
            let w = t.leaf(t_len, d, values(t_len * d, 111));
            let prod = t.mul(out, w);
            t.sum(prod)
        });
    }

    #[allow(non_snake_case)]
    fn mamba_matches<const D: usize, const S: usize, const T: usize>(seed: u64) {
        use tpt_llm_core::{Matrix, Module};
        use tpt_llm_model::ssm::MambaBlock;
        use tpt_llm_rt::SplitMix64;

        let mut rng = SplitMix64::new(seed);
        let blk: MambaBlock<D, S> = MambaBlock::init(&mut rng);
        let flat2 = |m: &[[f32; D]; D]| -> Vec<f32> { m.iter().flatten().copied().collect() };

        let x: Vec<[f32; D]> = (0..T)
            .map(|t| {
                let mut row = [0.0f32; D];
                for (d, v) in row.iter_mut().enumerate() {
                    *v = libm::sinf((t * D + d) as f32 * 0.7) * 0.8;
                }
                row
            })
            .collect();
        let mut tape = Tape::new();
        let xv = tape.leaf(T, D, x.iter().flatten().copied().collect());
        let mut leaves = vec![xv];
        leaves.push(tape.leaf(1, D, blk.norm.gain.to_vec()));
        leaves.push(tape.leaf(D, D, flat2(&blk.x_proj.weight.0)));
        leaves.push(tape.leaf(1, D, blk.x_proj.bias.to_vec()));
        leaves.push(tape.leaf(D, D, flat2(&blk.z_proj.weight.0)));
        leaves.push(tape.leaf(1, D, blk.z_proj.bias.to_vec()));
        for k in 0..CONV_K {
            let row: Vec<f32> = blk.conv_w.iter().map(|taps| taps[k]).collect();
            leaves.push(tape.leaf(1, D, row));
        }
        leaves.push(tape.leaf(1, D, blk.conv_b.to_vec()));
        leaves.push(tape.leaf(D, D, flat2(&blk.delta_proj.weight.0)));
        leaves.push(tape.leaf(1, D, blk.delta_proj.bias.to_vec()));
        leaves.push(tape.leaf(
            D,
            S,
            blk.b_proj.weight.0.iter().flatten().copied().collect(),
        ));
        leaves.push(tape.leaf(1, S, blk.b_proj.bias.to_vec()));
        leaves.push(tape.leaf(
            D,
            S,
            blk.c_proj.weight.0.iter().flatten().copied().collect(),
        ));
        leaves.push(tape.leaf(1, S, blk.c_proj.bias.to_vec()));
        leaves.push(tape.leaf(D, S, blk.a_log.iter().flatten().copied().collect()));
        leaves.push(tape.leaf(1, D, blk.d_skip.to_vec()));
        leaves.push(tape.leaf(D, D, flat2(&blk.out_proj.weight.0)));
        leaves.push(tape.leaf(1, D, blk.out_proj.bias.to_vec()));

        let p = MambaVars::from_slice(&leaves[1..]);
        let out = mamba_block(&mut tape, xv, &p);

        let expected: Matrix<f32, T, D> = blk.forward(&Matrix(x.clone().try_into().unwrap()));
        for (t, row) in expected.0.iter().enumerate() {
            for (d, &e) in row.iter().enumerate() {
                let got = tape.value(out)[t * D + d];
                assert!(
                    (got - e).abs() < 1e-4,
                    "t={t} d={d}: tape {got} vs model {e}"
                );
            }
        }
    }

    #[test]
    fn mamba_block_matches_the_model_crate() {
        mamba_matches::<3, 2, 6>(12);
    }

    #[test]
    fn mamba_block_matches_a_larger_model() {
        mamba_matches::<5, 4, 9>(99);
    }

    /// Inputs for an RWKV block, in [`RwkvVars::from_slice`] order, preceded by `x`.
    fn rwkv_inputs(t_len: usize, d: usize) -> Vec<(usize, usize, Vec<f32>)> {
        let small = |len, seed| -> Vec<f32> { values(len, seed).iter().map(|x| 0.5 * x).collect() };
        let gain = |seed| -> Vec<f32> { values(d, seed).iter().map(|x| 1.0 + 0.3 * x).collect() };
        let mix = |seed| -> Vec<f32> { values(d, seed).iter().map(|x| 0.5 + 0.3 * x).collect() };
        let mut v = vec![
            (t_len, d, small(t_len * d, 120)), // x
            (1, d, gain(121)),                 // ln1
            (1, d, gain(122)),                 // ln2
            (1, d, mix(123)),                  // mix_k
            (1, d, mix(124)),                  // mix_v
            (1, d, mix(125)),                  // mix_r
            (1, d, small(d, 126)),             // decay
            (1, d, small(d, 127)),             // first
            (1, d, mix(128)),                  // cmix_k
            (1, d, mix(129)),                  // cmix_r
        ];
        for seed in 130..144u32 {
            if (seed - 130) % 2 == 0 {
                v.push((d, d, small(d * d, seed)));
            } else {
                v.push((1, d, small(d, seed)));
            }
        }
        v
    }

    #[test]
    fn rwkv_block_gradient() {
        let (t_len, d) = (4, 3);
        let inputs = rwkv_inputs(t_len, d);
        check(&inputs, &|t, v| {
            let p = RwkvVars::from_slice(&v[1..]);
            let out = rwkv_block(t, v[0], &p);
            let w = t.leaf(t_len, d, values(t_len * d, 145));
            let prod = t.mul(out, w);
            t.sum(prod)
        });
    }

    #[allow(non_snake_case)]
    fn rwkv_matches<const D: usize, const T: usize>(seed: u64) {
        use tpt_llm_core::{Matrix, Module};
        use tpt_llm_model::RwkvBlock;
        use tpt_llm_rt::SplitMix64;

        let mut rng = SplitMix64::new(seed);
        let blk: RwkvBlock<D> = RwkvBlock::init(&mut rng);
        let flat = |rows: &[[f32; D]]| -> Vec<f32> { rows.iter().flatten().copied().collect() };
        let x: Vec<[f32; D]> = (0..T)
            .map(|t| {
                let mut row = [0.0f32; D];
                for (d, v) in row.iter_mut().enumerate() {
                    *v = libm::cosf((t * D + d) as f32 * 0.9) * 0.7;
                }
                row
            })
            .collect();

        let mut tape = Tape::new();
        let xv = tape.leaf(T, D, flat(&x));
        let mut leaves = vec![xv];
        leaves.push(tape.leaf(1, D, blk.ln1.gain.to_vec()));
        leaves.push(tape.leaf(1, D, blk.ln2.gain.to_vec()));
        leaves.push(tape.leaf(1, D, blk.mix_k.to_vec()));
        leaves.push(tape.leaf(1, D, blk.mix_v.to_vec()));
        leaves.push(tape.leaf(1, D, blk.mix_r.to_vec()));
        leaves.push(tape.leaf(1, D, blk.decay.to_vec()));
        leaves.push(tape.leaf(1, D, blk.first.to_vec()));
        leaves.push(tape.leaf(1, D, blk.cmix_k.to_vec()));
        leaves.push(tape.leaf(1, D, blk.cmix_r.to_vec()));
        let lins = [
            &blk.wk, &blk.wv, &blk.wr, &blk.wo, &blk.ck, &blk.cv, &blk.cr,
        ];
        for l in lins {
            leaves.push(tape.leaf(D, D, flat(&l.weight.0)));
            leaves.push(tape.leaf(1, D, l.bias.to_vec()));
        }
        let p = RwkvVars::from_slice(&leaves[1..]);
        let out = rwkv_block(&mut tape, xv, &p);

        let expected: Matrix<f32, T, D> = blk.forward(&Matrix(x.clone().try_into().unwrap()));
        for (t, row) in expected.0.iter().enumerate() {
            for (d, &e) in row.iter().enumerate() {
                let got = tape.value(out)[t * D + d];
                assert!(
                    (got - e).abs() < 1e-4,
                    "t={t} d={d}: tape {got} vs model {e}"
                );
            }
        }
    }

    #[test]
    fn rwkv_block_matches_the_model_crate() {
        rwkv_matches::<3, 6>(33);
    }

    #[test]
    fn rwkv_block_matches_a_larger_model() {
        rwkv_matches::<5, 9>(71);
    }

    /// Counts calls and multiplies on the CPU; optionally fails every call.
    struct CountingBackend {
        calls: alloc::rc::Rc<core::cell::Cell<usize>>,
        fail: bool,
    }

    impl MatmulBackend for CountingBackend {
        fn matmul(
            &mut self,
            a: &[f32],
            b: &[f32],
            out: &mut [f32],
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<(), tpt_llm_core::adapters::BackendError> {
            self.calls.set(self.calls.get() + 1);
            if self.fail {
                return Err(tpt_llm_core::adapters::BackendError::ShapeMismatch);
            }
            for i in 0..m {
                for j in 0..n {
                    out[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
                }
            }
            Ok(())
        }
    }

    fn model_loss(tape: &mut Tape) -> (Var, Vec<Var>) {
        let x = tape.leaf(3, 4, values(12, 150));
        let w1 = tape.leaf(4, 5, values(20, 151));
        let w2 = tape.leaf(5, 2, values(10, 152));
        let h = tape.matmul(x, w1);
        let h = tape.gelu(h);
        let z = tape.matmul(h, w2);
        (tape.cross_entropy(z, &[0, 1, 1]), vec![w1, w2])
    }

    #[test]
    fn backend_products_match_the_cpu_and_are_used() {
        let mut cpu = Tape::new();
        let (loss_cpu, params_cpu) = model_loss(&mut cpu);
        let g_cpu = cpu.backward(loss_cpu);

        let calls = alloc::rc::Rc::new(core::cell::Cell::new(0));
        let mut gpu = Tape::with_backend(alloc::boxed::Box::new(CountingBackend {
            calls: calls.clone(),
            fail: false,
        }));
        let (loss_gpu, params_gpu) = model_loss(&mut gpu);
        assert!((cpu.scalar(loss_cpu) - gpu.scalar(loss_gpu)).abs() < 1e-6);
        let g_gpu = gpu.backward(loss_gpu);

        // Two forward products plus four in backward (dA and dB for each).
        assert_eq!(calls.get(), 6);
        assert_eq!(gpu.backend_fallbacks(), 0);
        for (pc, pg) in params_cpu.iter().zip(&params_gpu) {
            let a = g_cpu.get(*pc).unwrap();
            let b = g_gpu.get(*pg).unwrap();
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn failing_backend_falls_back_to_cpu() {
        let calls = alloc::rc::Rc::new(core::cell::Cell::new(0));
        let mut tape = Tape::with_backend(alloc::boxed::Box::new(CountingBackend {
            calls: calls.clone(),
            fail: true,
        }));
        let (loss, params) = model_loss(&mut tape);
        let mut cpu = Tape::new();
        let (loss_cpu, _) = model_loss(&mut cpu);
        assert!((tape.scalar(loss) - cpu.scalar(loss_cpu)).abs() < 1e-6);
        let grads = tape.backward(loss);
        assert!(grads.get(params[0]).is_some());
        assert_eq!(tape.backend_fallbacks(), calls.get());
        assert!(tape.backend_fallbacks() > 0);
    }

    #[test]
    fn clear_allows_reuse_and_keeps_the_backend() {
        let calls = alloc::rc::Rc::new(core::cell::Cell::new(0));
        let mut tape = Tape::with_backend(alloc::boxed::Box::new(CountingBackend {
            calls: calls.clone(),
            fail: false,
        }));
        let mut first = None;
        for _ in 0..3 {
            tape.clear();
            assert!(tape.is_empty());
            let (loss, _) = model_loss(&mut tape);
            let value = tape.scalar(loss);
            match first {
                None => first = Some(value),
                Some(f) => assert!((f - value).abs() < 1e-6),
            }
        }
        // Each forward pass makes two products; the backend survives the clears.
        assert_eq!(calls.get(), 6);
    }
}
