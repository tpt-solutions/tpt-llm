//! `tpt-llm generate`: sample text from a checkpoint with the tokenizer it was trained on.

use std::path::Path;

use tpt_llm_rt::{Rng, SplitMix64};

use crate::checkpoint::{self, Checkpoint};
use crate::tokenizer::Tokenizer;
use crate::{flag_str, ok, split_flags, usage_error, value, CliResult};

/// Flags that take a value, for `generate`.
const VALUED: &[&str] = &[
    "--tokenizer",
    "--prompt",
    "--tokens",
    "--temperature",
    "--top-k",
    "--seed",
];

/// Picks the next token from `logits`: greedy when `temperature` is 0, otherwise sampling
/// from the softmax of the `top_k` largest logits (all of them when `top_k` is 0).
pub fn sample(logits: &[f32], temperature: f32, top_k: usize, rng: &mut impl Rng) -> usize {
    if temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &l)| {
                if l > best.1 {
                    (i, l)
                } else {
                    best
                }
            })
            .0;
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if top_k > 0 {
        order.truncate(top_k.min(order.len()));
    }
    let max = logits[order[0]];
    let weights: Vec<f32> = order
        .iter()
        .map(|&i| ((logits[i] - max) / temperature).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let mut r = rng.next_f32() * total;
    for (&i, w) in order.iter().zip(&weights) {
        if r < *w {
            return i;
        }
        r -= w;
    }
    order[order.len() - 1]
}

/// Logits for a window of tokens, from the CPU model or from the GPU forward pass.
enum Forward {
    Cpu(tpt_llm_grad::lm::TinyLm),
    #[cfg(feature = "gpu")]
    Gpu(tpt_llm_gpu::GpuLm),
}

impl Forward {
    fn logits(&self, window: &[usize]) -> Result<Vec<f32>, String> {
        match self {
            Forward::Cpu(model) => Ok(model.logits(window)),
            #[cfg(feature = "gpu")]
            Forward::Gpu(gpu) => gpu.logits(window).map_err(|e| e.to_string()),
        }
    }
}

/// Builds the forward pass for `--gpu`: the model uploaded to the first CUDA device.
fn forward_for(model: tpt_llm_grad::lm::TinyLm, use_gpu: bool) -> Result<Forward, String> {
    if !use_gpu {
        return Ok(Forward::Cpu(model));
    }
    #[cfg(feature = "gpu")]
    {
        let device = tpt_llm_gpu::Device::open(0).map_err(|e| format!("--gpu: {e}"))?;
        let gpu = tpt_llm_gpu::GpuLm::new(&device, &model).map_err(|e| format!("--gpu: {e}"))?;
        Ok(Forward::Gpu(gpu))
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = model;
        Err("--gpu: this build has no GPU support; rebuild tpt-llm with --features gpu".into())
    }
}

/// Runs `tpt-llm generate <checkpoint> --tokenizer model.txt --prompt TEXT`.
pub fn generate(args: &[String]) -> CliResult {
    let (pos, kv, flags) = match split_flags(args, VALUED, &["--gpu"]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [ckpt_path] = pos[..] else {
        return usage_error("generate needs <checkpoint>");
    };
    let Some(tok_path) = flag_str(&kv, "--tokenizer") else {
        return usage_error("generate needs --tokenizer <model.txt>");
    };
    let Some(prompt) = flag_str(&kv, "--prompt") else {
        return usage_error("generate needs --prompt <text>");
    };
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(&kv, "--tokens", 64usize)?,
            value(&kv, "--temperature", 0.8f32)?,
            value(&kv, "--top-k", 40usize)?,
            value(&kv, "--seed", 1u64)?,
        ))
    })();
    let (tokens, temperature, top_k, seed) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };

    let use_gpu = flags.contains(&"--gpu");
    let ck = Checkpoint::load(Path::new(ckpt_path))?;
    let forward = match forward_for(ck.model()?, use_gpu) {
        Ok(f) => f,
        Err(e) => return usage_error(&e),
    };
    let vocab = ck.config.vocab;
    let recorded = ck.provenance.tokenizer_fnv;
    if recorded != 0 {
        let (_, fnv) = checkpoint::file_fnv(Path::new(tok_path))?;
        if fnv != recorded {
            return usage_error(&format!(
                "{tok_path} is not the tokenizer this checkpoint was trained with"
            ));
        }
    }
    let tok = match Tokenizer::load(tok_path) {
        Ok(t) => t,
        Err(e) => return usage_error(&e),
    };

    let prompt_ids = tok.encode(prompt);
    if prompt_ids.is_empty() {
        return usage_error("the prompt encodes to no tokens");
    }
    if let Some(bad) = prompt_ids.iter().find(|&&t| (t as usize) >= vocab) {
        return usage_error(&format!(
            "the prompt uses token {bad}, but the model's vocabulary is {vocab}; use the tokenizer the model was trained with"
        ));
    }

    let mut rng = SplitMix64::new(seed);
    let mut ids: Vec<usize> = prompt_ids.iter().map(|&t| t as usize).collect();
    let mut generated: Vec<u32> = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        let start = ids.len().saturating_sub(ck.ctx);
        let window = &ids[start..];
        let logits = match forward.logits(window) {
            Ok(l) => l,
            Err(e) => return usage_error(&e),
        };
        let last = &logits[(window.len() - 1) * vocab..];
        let next = sample(last, temperature, top_k, &mut rng);
        ids.push(next);
        generated.push(next as u32);
    }

    let mut all = prompt_ids;
    all.extend_from_slice(&generated);
    ok(format!("{}\n", tok.decode(&all)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_the_largest_logit() {
        let mut rng = SplitMix64::new(1);
        assert_eq!(sample(&[0.1, 3.0, 2.0], 0.0, 0, &mut rng), 1);
    }

    #[test]
    fn top_k_one_is_greedy_at_any_temperature() {
        let mut rng = SplitMix64::new(9);
        for _ in 0..20 {
            assert_eq!(sample(&[0.1, 3.0, 2.0], 1.5, 1, &mut rng), 1);
        }
    }

    #[test]
    fn sampling_is_deterministic_for_a_seed() {
        let logits = [0.5f32, 0.4, 0.3, 0.2];
        let draw = |seed| {
            let mut rng = SplitMix64::new(seed);
            (0..16)
                .map(|_| sample(&logits, 1.0, 0, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(5), draw(5));
    }
}
