//! A small causal language model on the tape: token embedding, a stack of pre-norm
//! transformer blocks, and an output projection. All parameters live in one flat
//! vector, so any [`Optimizer<[f32]>`] can update it.

use alloc::vec;
use alloc::vec::Vec;

use tpt_llm_core::Optimizer;

use crate::{transformer_block, BlockVars, Tape, Var};

/// Shape of a [`TinyLm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LmConfig {
    /// Number of token types.
    pub vocab: usize,
    /// Model width `D`. Must be divisible by `heads`.
    pub dim: usize,
    /// Attention heads per block.
    pub heads: usize,
    /// MLP hidden width `H`.
    pub hidden: usize,
    /// Number of transformer blocks. Must be at least 1.
    pub layers: usize,
}

/// Role of a parameter tensor, which decides how it is initialised.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Weight,
    Gain,
    Bias,
}

/// Parameter tensors in flat-vector order: `(rows, cols, kind)`.
/// Layout: embedding, then `layers` blocks of ten tensors, then the output head.
fn tensors(c: &LmConfig) -> Vec<(usize, usize, Kind)> {
    use Kind::{Bias, Gain, Weight};
    let (v, d, h) = (c.vocab, c.dim, c.hidden);
    let mut out = vec![(v, d, Weight)];
    for _ in 0..c.layers {
        out.extend([
            (1, d, Gain),   // ln1
            (d, d, Weight), // wq
            (d, d, Weight), // wk
            (d, d, Weight), // wv
            (d, d, Weight), // wo
            (1, d, Gain),   // ln2
            (d, h, Weight), // w1
            (1, h, Bias),   // b1
            (h, d, Weight), // w2
            (1, d, Bias),   // b2
        ]);
    }
    out.extend([(d, v, Weight), (1, v, Bias)]);
    out
}

/// A tiny causal language model with its parameters in one flat vector.
#[derive(Clone, Debug)]
pub struct TinyLm {
    config: LmConfig,
    params: Vec<f32>,
}

impl TinyLm {
    /// Creates a model with deterministic initialisation from `seed`: weights are
    /// uniform in ±1/√D, norm gains are 1, biases are 0.
    pub fn new(config: LmConfig, seed: u32) -> Self {
        assert!(config.layers >= 1, "need at least one layer");
        assert!(
            config.heads > 0 && config.dim % config.heads == 0,
            "dim must divide into heads"
        );
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let scale = 1.0 / libm::sqrtf(config.dim as f32);
        let mut params = Vec::new();
        for (r, c, kind) in tensors(&config) {
            for _ in 0..r * c {
                match kind {
                    Kind::Gain => params.push(1.0),
                    Kind::Bias => params.push(0.0),
                    Kind::Weight => {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        let u = state as f32 / u32::MAX as f32;
                        params.push((2.0 * u - 1.0) * scale);
                    }
                }
            }
        }
        Self { config, params }
    }

    /// Model shape.
    pub fn config(&self) -> LmConfig {
        self.config
    }

    /// Flat parameter vector.
    pub fn params(&self) -> &[f32] {
        &self.params
    }

    /// Mutable flat parameter vector.
    pub fn params_mut(&mut self) -> &mut [f32] {
        &mut self.params
    }

    /// Total number of parameters.
    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    /// Records the forward pass for `ids` on `tape`, returning the logits (`T×vocab`)
    /// and the parameter leaves in flat-vector order.
    fn forward(&self, tape: &mut Tape, ids: &[usize]) -> (Var, Vec<Var>) {
        let mut leaves = Vec::new();
        let mut offset = 0;
        for (r, c, _) in tensors(&self.config) {
            let n = r * c;
            leaves.push(tape.leaf(r, c, self.params[offset..offset + n].to_vec()));
            offset += n;
        }
        let mut x = tape.gather(leaves[0], ids);
        for layer in 0..self.config.layers {
            let base = 1 + 10 * layer;
            let block = BlockVars {
                ln1: leaves[base],
                wq: leaves[base + 1],
                wk: leaves[base + 2],
                wv: leaves[base + 3],
                wo: leaves[base + 4],
                ln2: leaves[base + 5],
                w1: leaves[base + 6],
                b1: leaves[base + 7],
                w2: leaves[base + 8],
                b2: leaves[base + 9],
            };
            x = transformer_block(tape, x, &block, self.config.heads);
        }
        let head = leaves.len() - 2;
        let logits = tape.matmul(x, leaves[head]);
        let logits = tape.add_bias(logits, leaves[head + 1]);
        (logits, leaves)
    }

    /// Logits for each position, `T×vocab`, row-major.
    pub fn logits(&self, ids: &[usize]) -> Vec<f32> {
        let mut tape = Tape::new();
        let (logits, _) = self.forward(&mut tape, ids);
        tape.value(logits).to_vec()
    }

    /// Mean cross-entropy of predicting `targets[i]` at position `i`, and its gradient
    /// with respect to every parameter written into `grad`.
    pub fn loss_and_grad(&self, ids: &[usize], targets: &[usize], grad: &mut [f32]) -> f32 {
        assert_eq!(ids.len(), targets.len(), "one target per input");
        assert_eq!(grad.len(), self.params.len(), "grad buffer size");
        let mut tape = Tape::new();
        let (logits, leaves) = self.forward(&mut tape, ids);
        let loss = tape.cross_entropy(logits, targets);
        let grads = tape.backward(loss);
        let mut offset = 0;
        for leaf in leaves {
            let (r, c) = tape.shape(leaf);
            let slot = &mut grad[offset..offset + r * c];
            match grads.get(leaf) {
                Some(g) => slot.copy_from_slice(g),
                None => slot.fill(0.0),
            }
            offset += r * c;
        }
        tape.scalar(loss)
    }

    /// One optimiser step on a single sequence. Returns the loss before the step.
    pub fn train_step<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        ids: &[usize],
        targets: &[usize],
    ) -> f32 {
        let mut grad = vec![0.0f32; self.params.len()];
        let loss = self.loss_and_grad(ids, targets, &mut grad);
        opt.step(&mut self.params, &grad);
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_opt::AdamW;

    fn small() -> LmConfig {
        LmConfig {
            vocab: 3,
            dim: 8,
            heads: 2,
            hidden: 16,
            layers: 2,
        }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let model = TinyLm::new(small(), 7);
        let ids = [0usize, 1, 2, 0, 1];
        let targets = [1usize, 2, 0, 1, 2];
        let mut grad = vec![0.0f32; model.num_params()];
        model.loss_and_grad(&ids, &targets, &mut grad);

        // Spot-check a spread of parameters, covering the embedding, the attention
        // projections, the MLP and the output head.
        let n = model.num_params();
        let eps = 1e-2f32;
        for k in (0..n).step_by(n / 40 + 1) {
            let mut plus = model.clone();
            plus.params_mut()[k] += eps;
            let mut minus = model.clone();
            minus.params_mut()[k] -= eps;
            let mut scratch = vec![0.0f32; n];
            let lp = plus.loss_and_grad(&ids, &targets, &mut scratch);
            let lm = minus.loss_and_grad(&ids, &targets, &mut scratch);
            let numeric = (lp - lm) / (2.0 * eps);
            assert!(
                (grad[k] - numeric).abs() < 2e-3,
                "param {k}: analytic {} vs numeric {numeric}",
                grad[k]
            );
        }
    }

    #[test]
    fn learns_a_repeating_pattern() {
        // "abcabc…" with a = 0, b = 1, c = 2: the next token is fully determined.
        let mut model = TinyLm::new(small(), 3);
        let seq: Vec<usize> = (0..12).map(|i| i % 3).collect();
        let ids = &seq[..seq.len() - 1];
        let targets = &seq[1..];
        let mut opt = AdamW::new(0.02, 0.0);
        let first = model.train_step(&mut opt, ids, targets);
        let mut last = first;
        for _ in 0..300 {
            last = model.train_step(&mut opt, ids, targets);
        }
        assert!(last < first * 0.1, "loss {first} -> {last}");

        // After "...a b", the model should predict "c".
        let logits = model.logits(&[0, 1]);
        let row = &logits[3..6];
        let argmax = row
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 {
                    (i, v)
                } else {
                    best
                }
            })
            .0;
        assert_eq!(argmax, 2);
    }

    #[test]
    fn one_layer_has_the_expected_parameter_count() {
        let c = LmConfig {
            vocab: 3,
            dim: 4,
            heads: 2,
            hidden: 6,
            layers: 1,
        };
        // Embedding 3×4; one block: two gains (4 each), four 4×4 projections,
        // w1 4×6, b1 6, w2 6×4, b2 4; head 4×3 and its bias 3.
        let block = 4 + 4 * 16 + 4 + 4 * 6 + 6 + 6 * 4 + 4;
        let expected = 3 * 4 + block + 4 * 3 + 3;
        assert_eq!(block, 130);
        assert_eq!(TinyLm::new(c, 1).num_params(), expected);
    }

    #[test]
    fn stacked_model_gradient_matches_finite_differences() {
        let config = LmConfig {
            vocab: 4,
            dim: 4,
            heads: 2,
            hidden: 6,
            layers: 2,
        };
        let model = TinyLm::new(config, 9);
        let ids = [0usize, 3, 1, 2];
        let targets = [3usize, 1, 2, 0];
        let n = model.num_params();
        let mut grad = vec![0.0f32; n];
        model.loss_and_grad(&ids, &targets, &mut grad);
        let eps = 1e-2f32;
        for k in (0..n).step_by(n / 60 + 1) {
            let mut plus = model.clone();
            plus.params_mut()[k] += eps;
            let mut minus = model.clone();
            minus.params_mut()[k] -= eps;
            let mut scratch = vec![0.0f32; n];
            let lp = plus.loss_and_grad(&ids, &targets, &mut scratch);
            let lm = minus.loss_and_grad(&ids, &targets, &mut scratch);
            let numeric = (lp - lm) / (2.0 * eps);
            assert!(
                (grad[k] - numeric).abs() < 2e-3,
                "param {k}: analytic {} vs numeric {numeric}",
                grad[k]
            );
        }
    }
}
