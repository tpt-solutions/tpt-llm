//! Training for a small next-token model: embedding, GELU MLP, softmax over the vocabulary.
//!
//! The model is `logits = GELU(emb[prev] W1 + b1) W2 + b2`. Backward is written by hand and
//! checked against finite differences in the tests. This is a training path that runs end to
//! end on CPU. It is not a transformer, and it is far from the 125M-parameter milestone.

extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use tpt_llm_core::Optimizer;
use tpt_llm_rt::Rng;

use crate::gelu;

/// Derivative of the tanh-approximated GELU used by [`gelu`].
pub fn gelu_grad(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    const K: f32 = 0.044_715;
    let u = C * (x + K * x * x * x);
    let t = libm::tanhf(u);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * C * (1.0 + 3.0 * K * x * x)
}

/// Next-token model with an embedding, one hidden GELU layer and an output softmax.
#[derive(Clone, Debug, PartialEq)]
pub struct BigramMlp {
    vocab: usize,
    dim: usize,
    hidden: usize,
    params: Vec<f32>,
}

// Parameter layout (flat, in this order): emb [V*D], W1 [D*H], b1 [H], W2 [H*V], b2 [V].
#[derive(Clone, Copy)]
struct Layout {
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    total: usize,
}

impl BigramMlp {
    /// Random initialization: uniform weights scaled by fan-in, zero biases.
    pub fn init<R: Rng>(vocab: usize, dim: usize, hidden: usize, rng: &mut R) -> Self {
        let mut model = BigramMlp {
            vocab,
            dim,
            hidden,
            params: vec![0.0; Self::layout(vocab, dim, hidden).total],
        };
        let l = Self::layout(vocab, dim, hidden);
        let s1 = 1.0 / libm::sqrtf(dim as f32);
        let s2 = 1.0 / libm::sqrtf(hidden as f32);
        for (i, p) in model.params.iter_mut().enumerate() {
            let scale = if i < l.w1 {
                0.1
            } else if i < l.b1 {
                s1
            } else if i < l.w2 {
                0.0
            } else if i < l.b2 {
                s2
            } else {
                0.0
            };
            *p = if scale == 0.0 {
                0.0
            } else {
                (rng.next_f32() * 2.0 - 1.0) * scale
            };
        }
        model
    }

    fn layout(vocab: usize, dim: usize, hidden: usize) -> Layout {
        let emb = vocab * dim;
        let w1 = emb;
        let b1 = w1 + dim * hidden;
        let w2 = b1 + hidden;
        let b2 = w2 + hidden * vocab;
        Layout {
            w1,
            b1,
            w2,
            b2,
            total: b2 + vocab,
        }
    }

    /// Vocabulary size.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Flat parameter vector.
    pub fn params(&self) -> &[f32] {
        &self.params
    }

    /// Number of parameters.
    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Forward pass for one `(prev, next)` pair. Returns `(hidden pre-activation, hidden
    /// activation, logits)`.
    fn forward(&self, prev: usize, a_out: &mut [f32], g_out: &mut [f32], z_out: &mut [f32]) {
        let l = Self::layout(self.vocab, self.dim, self.hidden);
        let emb = &self.params[prev * self.dim..(prev + 1) * self.dim];
        for h in 0..self.hidden {
            let mut acc = self.params[l.b1 + h];
            for d in 0..self.dim {
                acc = libm::fmaf(emb[d], self.params[l.w1 + d * self.hidden + h], acc);
            }
            a_out[h] = acc;
            g_out[h] = gelu(acc);
        }
        for v in 0..self.vocab {
            let mut acc = self.params[l.b2 + v];
            for h in 0..self.hidden {
                acc = libm::fmaf(g_out[h], self.params[l.w2 + h * self.vocab + v], acc);
            }
            z_out[v] = acc;
        }
    }

    /// Mean cross-entropy over `pairs` (`(prev, next)` token IDs) and, if `grad` is given,
    /// its gradient with respect to every parameter.
    ///
    /// # Panics
    /// Panics if a token ID is outside the vocabulary or `grad` has the wrong length.
    pub fn loss_and_grad(&self, pairs: &[(u32, u32)], grad: Option<&mut [f32]>) -> f32 {
        self.loss_and_grad_iter(pairs.iter().copied(), pairs.len(), grad)
    }

    /// As [`loss_and_grad`](Self::loss_and_grad), for pairs produced on demand: `count` is
    /// the number of pairs `pairs` yields, and must be exact. The pairs are summed in the
    /// order given, so the result is the same as for the equivalent slice.
    ///
    /// # Panics
    /// Panics if `pairs` yields a number of items other than `count`, a token ID is outside
    /// the vocabulary, or `grad` has the wrong length.
    pub fn loss_and_grad_iter(
        &self,
        pairs: impl Iterator<Item = (u32, u32)>,
        count: usize,
        mut grad: Option<&mut [f32]>,
    ) -> f32 {
        if count == 0 {
            return 0.0;
        }
        let l = Self::layout(self.vocab, self.dim, self.hidden);
        if let Some(g) = grad.as_deref_mut() {
            assert_eq!(g.len(), l.total, "gradient buffer has the wrong length");
            g.iter_mut().for_each(|v| *v = 0.0);
        }
        let n = count as f32;
        let mut seen = 0usize;
        let mut a = vec![0.0f32; self.hidden];
        let mut g_act = vec![0.0f32; self.hidden];
        let mut z = vec![0.0f32; self.vocab];
        let mut dz = vec![0.0f32; self.vocab];
        let mut dg = vec![0.0f32; self.hidden];
        let mut loss = 0.0f32;

        for (prev, next) in pairs {
            seen += 1;
            let (prev, next) = (prev as usize, next as usize);
            assert!(
                prev < self.vocab && next < self.vocab,
                "token outside vocabulary"
            );
            self.forward(prev, &mut a, &mut g_act, &mut z);

            // Softmax cross-entropy, computed with the max subtracted for stability.
            let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in 0..self.vocab {
                dz[v] = libm::expf(z[v] - max);
                sum += dz[v];
            }
            loss += libm::logf(sum) + max - z[next];
            for (v, slot) in dz.iter_mut().enumerate() {
                *slot = (*slot / sum - if v == next { 1.0 } else { 0.0 }) / n;
            }

            let Some(g) = grad.as_deref_mut() else {
                continue;
            };
            // Output layer.
            for v in 0..self.vocab {
                g[l.b2 + v] += dz[v];
            }
            for h in 0..self.hidden {
                let mut acc = 0.0f32;
                for v in 0..self.vocab {
                    g[l.w2 + h * self.vocab + v] += g_act[h] * dz[v];
                    acc = libm::fmaf(self.params[l.w2 + h * self.vocab + v], dz[v], acc);
                }
                dg[h] = acc;
            }
            // Hidden layer, then the embedding row for `prev`.
            for h in 0..self.hidden {
                let da = dg[h] * gelu_grad(a[h]);
                g[l.b1 + h] += da;
                for d in 0..self.dim {
                    let emb_d = self.params[prev * self.dim + d];
                    g[l.w1 + d * self.hidden + h] += emb_d * da;
                    g[prev * self.dim + d] += self.params[l.w1 + d * self.hidden + h] * da;
                }
            }
        }
        assert_eq!(seen, count, "pair iterator length does not match count");
        loss / n
    }

    /// One optimizer step on `pairs`. Returns the loss before the step.
    pub fn train_step<O: Optimizer<[f32]>>(&mut self, opt: &mut O, pairs: &[(u32, u32)]) -> f32 {
        self.train_step_iter(opt, pairs.iter().copied(), pairs.len())
    }

    /// As [`train_step`](Self::train_step), for pairs produced on demand (see
    /// [`loss_and_grad_iter`](Self::loss_and_grad_iter)).
    pub fn train_step_iter<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        pairs: impl Iterator<Item = (u32, u32)>,
        count: usize,
    ) -> f32 {
        let mut grad = vec![0.0f32; self.params.len()];
        let loss = self.loss_and_grad_iter(pairs, count, Some(&mut grad));
        opt.step(&mut self.params, &grad);
        loss
    }
}

/// `(prev, next)` pairs for every adjacent token pair within each document.
pub fn pairs_from_docs<'a>(docs: impl IntoIterator<Item = &'a [u32]>) -> Vec<(u32, u32)> {
    let mut pairs = Vec::new();
    for doc in docs {
        for w in doc.windows(2) {
            pairs.push((w[0], w[1]));
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_opt::AdamW;
    use tpt_llm_rt::SplitMix64;

    fn sample_pairs() -> Vec<(u32, u32)> {
        vec![(0, 1), (1, 2), (2, 0), (0, 2), (3, 1), (4, 4), (1, 0)]
    }

    #[test]
    fn iterator_pairs_match_the_slice_exactly() {
        // Streamed pairs must give bit-identical loss and gradient to the slice.
        let mut rng = SplitMix64::new(9);
        let model = BigramMlp::init(5, 3, 4, &mut rng);
        let pairs = sample_pairs();
        let mut g_slice = vec![0.0f32; model.num_params()];
        let mut g_iter = vec![0.0f32; model.num_params()];
        let l_slice = model.loss_and_grad(&pairs, Some(&mut g_slice));
        let l_iter =
            model.loss_and_grad_iter(pairs.iter().copied(), pairs.len(), Some(&mut g_iter));
        assert_eq!(l_slice.to_bits(), l_iter.to_bits());
        assert!(g_slice
            .iter()
            .zip(&g_iter)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn analytic_gradient_matches_finite_differences() {
        let mut rng = SplitMix64::new(77);
        let model = BigramMlp::init(5, 3, 4, &mut rng);
        let pairs = sample_pairs();
        let mut grad = vec![0.0f32; model.num_params()];
        model.loss_and_grad(&pairs, Some(&mut grad));

        let eps = 1e-2f32;
        for i in 0..model.num_params() {
            let mut plus = model.clone();
            plus.params[i] += eps;
            let mut minus = model.clone();
            minus.params[i] -= eps;
            let numeric = (plus.loss_and_grad(&pairs, None) - minus.loss_and_grad(&pairs, None))
                / (2.0 * eps);
            assert!(
                (numeric - grad[i]).abs() < 2e-3,
                "param {i}: analytic {} vs numeric {numeric}",
                grad[i]
            );
        }
    }

    #[test]
    fn gelu_grad_matches_finite_differences() {
        for &x in &[-3.0f32, -0.5, 0.0, 0.7, 2.5] {
            let h = 1e-3;
            let numeric = (gelu(x + h) - gelu(x - h)) / (2.0 * h);
            assert!((gelu_grad(x) - numeric).abs() < 1e-3, "x={x}");
        }
    }

    #[test]
    fn training_learns_a_repeating_pattern() {
        // "abcabc..." over tokens 0,1,2: each token determines the next.
        let doc: Vec<u32> = (0..60).map(|i| i % 3).collect();
        let pairs = pairs_from_docs([doc.as_slice()]);
        let mut rng = SplitMix64::new(5);
        let mut model = BigramMlp::init(3, 8, 16, &mut rng);
        let mut opt = AdamW::new(0.05, 0.0);
        let first = model.loss_and_grad(&pairs, None);
        let mut last = first;
        for _ in 0..400 {
            last = model.train_step(&mut opt, &pairs);
        }
        assert!(last < 0.05 * first.max(1.0), "loss {first} -> {last}");
    }
}
