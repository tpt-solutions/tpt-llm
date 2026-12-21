//! A small causal language model on the tape: token embedding, a stack of blocks
//! (pre-norm transformer, Mamba or RWKV), and an output projection. All parameters live
//! in one flat vector, so any [`Optimizer<[f32]>`] can update it.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use tpt_llm_core::Optimizer;

use crate::{
    mamba_block, rwkv_block, transformer_block, BlockVars, MambaVars, RwkvVars, Tape, Var, CONV_K,
};

/// Block architecture of a [`TinyLm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Pre-norm causal attention and GELU MLP.
    Transformer,
    /// Mamba selective state-space block.
    Mamba,
    /// RWKV-4 time and channel mixing.
    Rwkv,
}

/// Shape of a [`TinyLm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LmConfig {
    /// Number of token types.
    pub vocab: usize,
    /// Model width `D`. Must be divisible by `heads` for the transformer.
    pub dim: usize,
    /// Attention heads (transformer only).
    pub heads: usize,
    /// MLP hidden width `H` (transformer only).
    pub hidden: usize,
    /// SSM state size `S` (Mamba only).
    pub state: usize,
    /// Number of blocks. Must be at least 1.
    pub layers: usize,
    /// Block architecture.
    pub arch: Arch,
}

/// Role of a parameter tensor, which decides how it is initialised.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Uniform in ±1/√D.
    Weight,
    /// Set to 1.
    Gain,
    /// Set to 0.
    Bias,
    /// Set to 0.5 (token-shift mixes).
    Mix,
}

/// Tensors of one block, as `(rows, cols, kind)`, in the order its `*Vars::from_slice`
/// reads them.
fn block_tensors(c: &LmConfig) -> Vec<(usize, usize, Kind)> {
    use Kind::{Bias, Gain, Mix, Weight};
    let (d, h, s) = (c.dim, c.hidden, c.state);
    match c.arch {
        Arch::Transformer => vec![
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
        ],
        Arch::Mamba => {
            let mut t = vec![
                (1, d, Gain),   // norm
                (d, d, Weight), // x_w
                (1, d, Bias),   // x_b
                (d, d, Weight), // z_w
                (1, d, Bias),   // z_b
            ];
            for _ in 0..CONV_K {
                t.push((1, d, Weight)); // conv taps
            }
            t.extend([
                (1, d, Bias),   // conv_b
                (d, d, Weight), // delta_w
                (1, d, Bias),   // delta_b
                (d, s, Weight), // b_w
                (1, s, Bias),   // b_b
                (d, s, Weight), // c_w
                (1, s, Bias),   // c_b
                (d, s, Weight), // a_log
                (1, d, Gain),   // d_skip
                (d, d, Weight), // out_w
                (1, d, Bias),   // out_b
            ]);
            t
        }
        Arch::Rwkv => {
            let mut t = vec![
                (1, d, Gain),   // ln1
                (1, d, Gain),   // ln2
                (1, d, Mix),    // mix_k
                (1, d, Mix),    // mix_v
                (1, d, Mix),    // mix_r
                (1, d, Weight), // decay
                (1, d, Weight), // first
                (1, d, Mix),    // cmix_k
                (1, d, Mix),    // cmix_r
            ];
            for _ in 0..7 {
                t.push((d, d, Weight));
                t.push((1, d, Bias));
            }
            t
        }
    }
}

/// Shape `(rows, cols)` of every parameter tensor, in flat-vector order: the embedding,
/// the blocks, then the output head weight and bias. Backends that read the flat vector
/// use this, so they cannot disagree with the CPU model about the layout.
pub fn tensor_shapes(c: &LmConfig) -> Vec<(usize, usize)> {
    tensors(c)
        .into_iter()
        .map(|(r, cols, _)| (r, cols))
        .collect()
}

/// Parameter tensors in flat-vector order: embedding, `layers` blocks, output head.
fn tensors(c: &LmConfig) -> Vec<(usize, usize, Kind)> {
    let mut out = vec![(c.vocab, c.dim, Kind::Weight)];
    for _ in 0..c.layers {
        out.extend(block_tensors(c));
    }
    out.extend([(c.dim, c.vocab, Kind::Weight), (1, c.vocab, Kind::Bias)]);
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
    /// uniform in ±1/√D, norm gains and skips are 1, biases are 0, token-shift mixes
    /// are 0.5.
    pub fn new(config: LmConfig, seed: u32) -> Self {
        assert!(config.layers >= 1, "need at least one layer");
        if config.arch == Arch::Transformer {
            assert!(
                config.heads > 0 && config.dim % config.heads == 0,
                "dim must divide into heads"
            );
        }
        if config.arch == Arch::Mamba {
            assert!(config.state >= 1, "Mamba needs a state size of at least 1");
        }
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let scale = 1.0 / libm::sqrtf(config.dim as f32);
        let mut params = Vec::new();
        for (r, c, kind) in tensors(&config) {
            for _ in 0..r * c {
                match kind {
                    Kind::Gain => params.push(1.0),
                    Kind::Bias => params.push(0.0),
                    Kind::Mix => params.push(0.5),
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

    /// Checks that a shape can form a model: at least one layer, heads that divide the
    /// width (transformer), and a state size of at least one (Mamba).
    pub fn check_shape(config: &LmConfig) -> Result<(), String> {
        // Bounds keep a shape read from an untrusted file from asking for unbounded memory.
        const MAX_WIDTH: usize = 1 << 15;
        const MAX_VOCAB: usize = 1 << 20;
        const MAX_LAYERS: usize = 1 << 10;
        if config.vocab == 0 || config.vocab > MAX_VOCAB {
            return Err(format!("vocabulary must be between 1 and {MAX_VOCAB}"));
        }
        if config.dim == 0
            || config.dim > MAX_WIDTH
            || config.hidden > MAX_WIDTH
            || config.state > MAX_WIDTH
        {
            return Err(format!(
                "dim, hidden and state must be at most {MAX_WIDTH}, and dim at least 1"
            ));
        }
        if config.layers == 0 || config.layers > MAX_LAYERS {
            return Err(format!("layers must be between 1 and {MAX_LAYERS}"));
        }
        if config.arch == Arch::Transformer && (config.heads == 0 || config.dim % config.heads != 0)
        {
            return Err("dim must divide into heads".into());
        }
        if config.arch == Arch::Mamba && config.state == 0 {
            return Err("Mamba needs a state size of at least 1".into());
        }
        Ok(())
    }

    /// Rebuilds a model from its shape and flat parameter vector, for example from a
    /// checkpoint. Fails if the shape is invalid or the length does not match it.
    pub fn from_params(config: LmConfig, params: Vec<f32>) -> Result<Self, String> {
        Self::check_shape(&config)?;
        let expected = tensors(&config)
            .iter()
            .try_fold(0usize, |acc, (r, c, _)| acc.checked_add(r.checked_mul(*c)?))
            .ok_or("parameter count overflows")?;
        if params.len() != expected {
            return Err(format!(
                "expected {expected} parameters for this shape, found {}",
                params.len()
            ));
        }
        Ok(Self { config, params })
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
        let block_len = block_tensors(&self.config).len();
        for layer in 0..self.config.layers {
            let base = 1 + layer * block_len;
            let block = &leaves[base..base + block_len];
            x = match self.config.arch {
                Arch::Transformer => {
                    let b = BlockVars {
                        ln1: block[0],
                        wq: block[1],
                        wk: block[2],
                        wv: block[3],
                        wo: block[4],
                        ln2: block[5],
                        w1: block[6],
                        b1: block[7],
                        w2: block[8],
                        b2: block[9],
                    };
                    transformer_block(tape, x, &b, self.config.heads)
                }
                Arch::Mamba => {
                    let b = MambaVars::from_slice(block);
                    mamba_block(tape, x, &b)
                }
                Arch::Rwkv => {
                    let b = RwkvVars::from_slice(block);
                    rwkv_block(tape, x, &b)
                }
            };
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
        let mut tape = Tape::new();
        self.grad_with_tape(&mut tape, ids, targets, grad)
    }

    /// As [`TinyLm::loss_and_grad`], recording on a caller's tape. Clear it between calls
    /// with [`Tape::clear`]; a backend set on the tape is used for the matrix products.
    pub fn grad_with_tape(
        &self,
        tape: &mut Tape,
        ids: &[usize],
        targets: &[usize],
        grad: &mut [f32],
    ) -> f32 {
        assert_eq!(ids.len(), targets.len(), "one target per input");
        assert_eq!(grad.len(), self.params.len(), "grad buffer size");
        let (logits, leaves) = self.forward(tape, ids);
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

    /// Mean cross-entropy without a gradient, for evaluation on held-out data.
    pub fn loss(&self, ids: &[usize], targets: &[usize]) -> f32 {
        let mut tape = Tape::new();
        self.loss_with_tape(&mut tape, ids, targets)
    }

    /// As [`TinyLm::loss`], recording on a caller's tape.
    pub fn loss_with_tape(&self, tape: &mut Tape, ids: &[usize], targets: &[usize]) -> f32 {
        assert_eq!(ids.len(), targets.len(), "one target per input");
        let (logits, _) = self.forward(tape, ids);
        let loss = tape.cross_entropy(logits, targets);
        tape.scalar(loss)
    }

    /// One optimiser step on a single sequence. Returns the loss before the step.
    pub fn train_step<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        ids: &[usize],
        targets: &[usize],
    ) -> f32 {
        let mut tape = Tape::new();
        self.train_step_with_tape(opt, ids, targets, &mut tape)
    }

    /// One optimiser step on a batch of sequences. The gradient is the mean over the
    /// sequences, and the loss returned is their mean loss before the step.
    pub fn train_step_batch<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        batch: &[(&[usize], &[usize])],
        tape: &mut Tape,
    ) -> f32 {
        self.train_step_batch_monitored(opt, batch, tape).0
    }

    /// Like [`train_step_batch`](Self::train_step_batch), and also returns the squared
    /// L2 norm of the averaged gradient, measured before the optimizer step. Squared
    /// because this crate is `no_std`; the caller takes the square root.
    pub fn train_step_batch_monitored<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        batch: &[(&[usize], &[usize])],
        tape: &mut Tape,
    ) -> (f32, f32) {
        assert!(!batch.is_empty(), "batch must not be empty");
        let n = self.params.len();
        let mut total = vec![0.0f32; n];
        let mut scratch = vec![0.0f32; n];
        let mut loss = 0.0f32;
        for (ids, targets) in batch {
            tape.clear();
            loss += self.grad_with_tape(tape, ids, targets, &mut scratch);
            for (t, g) in total.iter_mut().zip(&scratch) {
                *t += g;
            }
        }
        let scale = 1.0 / batch.len() as f32;
        for t in total.iter_mut() {
            *t *= scale;
        }
        let grad_sq: f32 = total.iter().map(|g| g * g).sum();
        opt.step(&mut self.params, &total);
        (loss * scale, grad_sq)
    }

    /// As [`TinyLm::train_step`], recording on a caller's tape (cleared first).
    pub fn train_step_with_tape<O: Optimizer<[f32]>>(
        &mut self,
        opt: &mut O,
        ids: &[usize],
        targets: &[usize],
        tape: &mut Tape,
    ) -> f32 {
        tape.clear();
        let mut grad = vec![0.0f32; self.params.len()];
        let loss = self.grad_with_tape(tape, ids, targets, &mut grad);
        opt.step(&mut self.params, &grad);
        loss
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_opt::AdamW;

    fn config(arch: Arch, layers: usize) -> LmConfig {
        LmConfig {
            vocab: 3,
            dim: 8,
            heads: 2,
            hidden: 16,
            state: 4,
            layers,
            arch,
        }
    }

    /// Spot-checks the analytic gradient against central differences over the whole
    /// parameter vector.
    fn spot_check(model: &TinyLm, ids: &[usize], targets: &[usize]) {
        let n = model.num_params();
        let mut grad = vec![0.0f32; n];
        model.loss_and_grad(ids, targets, &mut grad);
        let eps = 1e-2f32;
        for k in (0..n).step_by(n / 60 + 1) {
            let mut plus = model.clone();
            plus.params_mut()[k] += eps;
            let mut minus = model.clone();
            minus.params_mut()[k] -= eps;
            let mut scratch = vec![0.0f32; n];
            let lp = plus.loss_and_grad(ids, targets, &mut scratch);
            let lm = minus.loss_and_grad(ids, targets, &mut scratch);
            let numeric = (lp - lm) / (2.0 * eps);
            assert!(
                (grad[k] - numeric).abs() < 2e-3,
                "param {k}: analytic {} vs numeric {numeric}",
                grad[k]
            );
        }
    }

    /// Trains on "abcabc…" and checks the model predicts "c" after "…a b".
    fn learns_pattern(arch: Arch, lr: f32, steps: usize) {
        let mut model = TinyLm::new(config(arch, 1), 3);
        let seq: Vec<usize> = (0..12).map(|i| i % 3).collect();
        let ids = &seq[..seq.len() - 1];
        let targets = &seq[1..];
        let mut opt = AdamW::new(lr, 0.0);
        let first = model.train_step(&mut opt, ids, targets);
        let mut last = first;
        for _ in 0..steps {
            last = model.train_step(&mut opt, ids, targets);
        }
        assert!(last < first * 0.1, "{arch:?}: loss {first} -> {last}");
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
        assert_eq!(argmax, 2, "{arch:?}");
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let model = TinyLm::new(config(Arch::Transformer, 2), 7);
        spot_check(&model, &[0, 1, 2, 0, 1], &[1, 2, 0, 1, 2]);
    }

    #[test]
    fn mamba_stack_gradient_matches_finite_differences() {
        let model = TinyLm::new(config(Arch::Mamba, 2), 8);
        spot_check(&model, &[0, 2, 1, 2], &[2, 1, 0, 1]);
    }

    #[test]
    fn rwkv_stack_gradient_matches_finite_differences() {
        let model = TinyLm::new(config(Arch::Rwkv, 2), 9);
        spot_check(&model, &[1, 0, 2, 1], &[0, 2, 1, 2]);
    }

    #[test]
    fn transformer_learns_a_repeating_pattern() {
        learns_pattern(Arch::Transformer, 0.02, 300);
    }

    #[test]
    fn mamba_learns_a_repeating_pattern() {
        learns_pattern(Arch::Mamba, 0.02, 300);
    }

    #[test]
    fn rwkv_learns_a_repeating_pattern() {
        learns_pattern(Arch::Rwkv, 0.02, 300);
    }

    #[test]
    fn one_layer_transformer_has_the_expected_parameter_count() {
        let c = LmConfig {
            vocab: 3,
            dim: 4,
            heads: 2,
            hidden: 6,
            state: 1,
            layers: 1,
            arch: Arch::Transformer,
        };
        // Embedding 3×4; one block: two gains (4 each), four 4×4 projections,
        // w1 4×6, b1 6, w2 6×4, b2 4; head 4×3 and its bias 3.
        let block = 4 + 4 * 16 + 4 + 4 * 6 + 6 + 6 * 4 + 4;
        let expected = 3 * 4 + block + 4 * 3 + 3;
        assert_eq!(block, 130);
        assert_eq!(TinyLm::new(c, 1).num_params(), expected);
    }

    #[test]
    fn batch_gradient_is_the_mean_of_sequence_gradients() {
        let model = TinyLm::new(config(Arch::Rwkv, 1), 4);
        let a_ids = [0usize, 1, 2];
        let a_tgt = [1usize, 2, 0];
        let b_ids = [2usize, 2, 1, 0];
        let b_tgt = [2usize, 1, 0, 1];
        let n = model.num_params();
        let mut ga = vec![0.0f32; n];
        let mut gb = vec![0.0f32; n];
        let la = model.loss_and_grad(&a_ids, &a_tgt, &mut ga);
        let lb = model.loss_and_grad(&b_ids, &b_tgt, &mut gb);

        // One batched step with SGD-like AdamW at lr 0 would not move the parameters, so
        // compare the update direction: the step with batch [a, b] must equal the step
        // computed from the mean gradient.
        let mut batched = model.clone();
        let mut mean_model = model.clone();
        let mut tape = Tape::new();
        let mut opt_a = AdamW::new(0.01, 0.0);
        let mut opt_b = AdamW::new(0.01, 0.0);
        let loss = batched.train_step_batch(
            &mut opt_a,
            &[(&a_ids[..], &a_tgt[..]), (&b_ids[..], &b_tgt[..])],
            &mut tape,
        );
        let mean: Vec<f32> = ga.iter().zip(&gb).map(|(x, y)| (x + y) / 2.0).collect();
        opt_b.step(mean_model.params_mut(), &mean);
        for (x, y) in batched.params().iter().zip(mean_model.params()) {
            assert!((x - y).abs() < 1e-7, "{x} vs {y}");
        }
        assert!((loss - (la + lb) / 2.0).abs() < 1e-5);
    }
}
