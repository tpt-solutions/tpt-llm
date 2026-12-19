//! A small causal language model on the tape: token embedding, one pre-norm
//! transformer block, and an output projection. All parameters live in one flat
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
    /// Attention heads.
    pub heads: usize,
    /// MLP hidden width `H`.
    pub hidden: usize,
}

/// Parameter shapes in flat-vector order.
fn shapes(c: &LmConfig) -> Vec<(usize, usize)> {
    let (v, d, h) = (c.vocab, c.dim, c.hidden);
    vec![
        (v, d), // embedding
        (1, d), // ln1 gain
        (d, d), // wq
        (d, d), // wk
        (d, d), // wv
        (d, d), // wo
        (1, d), // ln2 gain
        (d, h), // w1
        (1, h), // b1
        (h, d), // w2
        (1, d), // b2
        (d, v), // output head
        (1, v), // output bias
    ]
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
        assert!(
            config.heads > 0 && config.dim % config.heads == 0,
            "dim must divide into heads"
        );
        let shapes = shapes(&config);
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let scale = 1.0 / libm::sqrtf(config.dim as f32);
        let mut params = Vec::new();
        for (idx, &(r, c)) in shapes.iter().enumerate() {
            // Indices of the norm gains (1 × D) and biases (1 × H or 1 × D or 1 × V).
            let is_gain = idx == 1 || idx == 6;
            let is_bias = r == 1 && !is_gain;
            for _ in 0..r * c {
                if is_gain {
                    params.push(1.0);
                } else if is_bias {
                    params.push(0.0);
                } else {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let u = state as f32 / u32::MAX as f32;
                    params.push((2.0 * u - 1.0) * scale);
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
        for (r, c) in shapes(&self.config) {
            let n = r * c;
            leaves.push(tape.leaf(r, c, self.params[offset..offset + n].to_vec()));
            offset += n;
        }
        let emb = leaves[0];
        let block = BlockVars {
            ln1: leaves[1],
            wq: leaves[2],
            wk: leaves[3],
            wv: leaves[4],
            wo: leaves[5],
            ln2: leaves[6],
            w1: leaves[7],
            b1: leaves[8],
            w2: leaves[9],
            b2: leaves[10],
        };
        let x = tape.gather(emb, ids);
        let x = transformer_block(tape, x, &block, self.config.heads);
        let logits = tape.matmul(x, leaves[11]);
        let logits = tape.add_bias(logits, leaves[12]);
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
}
