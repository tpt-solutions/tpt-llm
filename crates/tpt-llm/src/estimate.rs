//! `tpt-llm estimate`: predicts the size and run time of a `train` run before it starts.
//!
//! The time model is calibrated on one measurement, not a fit. BENCHMARKS.md records about
//! 0.5 s per 128-token sequence for the 8,699,008-parameter transformer on the reference
//! CPU. Time is scaled linearly with parameter count and context length. Treat the result
//! as an order of magnitude for your machine, and measure one short run to calibrate.

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};

use crate::train::{parse_lm, vocab_of};
use crate::{flag_str, ok, split_flags, usage_error, value, CliResult};

/// Parameter count of the transformer the timing was measured on.
const REFERENCE_PARAMS: f64 = 8_699_008.0;
/// Seconds per 128-token sequence for that model on the reference CPU.
const REFERENCE_SECS_PER_SEQ: f64 = 0.5;
/// Context length of the reference measurement.
const REFERENCE_CTX: f64 = 128.0;

/// Flags `estimate` reads. They are the same as `train`'s model flags.
const VALUED: &[&str] = &[
    "--arch",
    "--dim",
    "--hidden",
    "--heads",
    "--ctx",
    "--layers",
    "--state",
    "--batch",
    "--steps",
    "--val-frac",
    "--vocab",
    "--lr",
    "--seed",
];

fn human_duration(secs: f64) -> String {
    if !secs.is_finite() {
        return "unknown".into();
    }
    if secs < 120.0 {
        format!("{secs:.0} s")
    } else if secs < 7200.0 {
        format!("{:.1} min", secs / 60.0)
    } else if secs < 172_800.0 {
        format!("{:.1} h", secs / 3600.0)
    } else {
        format!("{:.1} days", secs / 86_400.0)
    }
}

/// `tpt-llm estimate [<shard.tpts>] [--vocab N] [train model flags] [--steps N] [--batch B]`.
pub fn estimate(args: &[String]) -> CliResult {
    let (pos, kv, _) = match split_flags(args, VALUED, &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let arch_name = flag_str(&kv, "--arch").unwrap_or("transformer");
    if !matches!(arch_name, "transformer" | "mamba" | "rwkv") {
        return usage_error(&format!(
            "estimate covers --arch transformer, mamba or rwkv, not {arch_name}"
        ));
    }
    let lm = match parse_lm(&kv) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };

    // The vocabulary comes from the shard when one is given, otherwise from --vocab.
    let mut shard_note = String::new();
    let vocab = match pos.first() {
        Some(path) => {
            let shard = match tpt_llm_shard::mmap::MappedShard::open(path) {
                Ok(s) => s,
                Err(e) => return usage_error(&format!("{path}: {e}")),
            };
            let reader = match shard.reader() {
                Ok(r) => r,
                Err(e) => return usage_error(&format!("{path}: {e}")),
            };
            let tokens = reader.num_tokens() as f64;
            let vocab = match vocab_of(&reader) {
                Ok(v) => v,
                Err(e) => return usage_error(&format!("{path}: {e}")),
            };
            let seen = (lm.steps * lm.batch * lm.ctx) as f64;
            shard_note = format!(
                "shard: {} documents, {tokens:.0} tokens; this run reads {seen:.0} tokens ({:.2} passes)\n",
                reader.num_docs(),
                seen / tokens.max(1.0)
            );
            vocab
        }
        None => match value(&kv, "--vocab", 0usize) {
            Ok(0) => return usage_error("estimate needs <shard.tpts> or --vocab N"),
            Ok(v) => v,
            Err(e) => return usage_error(&e),
        },
    };

    let arch = match arch_name {
        "mamba" => Arch::Mamba,
        "rwkv" => Arch::Rwkv,
        _ => Arch::Transformer,
    };
    let config = LmConfig {
        vocab,
        dim: lm.dim,
        heads: lm.heads,
        hidden: lm.hidden,
        state: lm.state,
        layers: lm.layers,
        arch,
    };
    if let Err(e) = TinyLm::check_shape(&config) {
        return usage_error(&e);
    }
    let params = TinyLm::new(config, lm.seed).num_params() as f64;

    // Weights, gradients and the two AdamW moments: four f32 values per parameter.
    let memory_mib = params * 16.0 / (1024.0 * 1024.0);
    let secs_per_seq =
        REFERENCE_SECS_PER_SEQ * (params / REFERENCE_PARAMS) * (lm.ctx as f64 / REFERENCE_CTX);
    let secs_per_step = secs_per_seq * lm.batch as f64;
    let total = secs_per_step * lm.steps as f64;

    let mut out = shard_note;
    out.push_str(&format!(
        "{arch_name}, vocab {vocab}: {params:.0} parameters\n\
         memory: about {memory_mib:.0} MiB for weights, gradients and AdamW state (activations not included)\n\
         time: about {} per step at batch {}, ctx {}\n\
         time: about {} for {} steps\n",
        human_duration(secs_per_step),
        lm.batch,
        lm.ctx,
        human_duration(total),
        lm.steps,
    ));
    out.push_str(
        "This is calibrated on one CPU (BENCHMARKS.md). Mamba and RWKV are not calibrated \
         separately, and the GPU path was slower at this size there. Measure a short run to \
         calibrate on your machine.\n",
    );
    ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_pick_a_sensible_unit() {
        assert_eq!(human_duration(30.0), "30 s");
        assert_eq!(human_duration(600.0), "10.0 min");
        assert_eq!(human_duration(7200.0), "2.0 h");
        assert_eq!(human_duration(3.0 * 86_400.0), "3.0 days");
    }

    #[test]
    fn reference_model_matches_its_documented_size() {
        // The reference model from BENCHMARKS.md at vocab 2048.
        let config = LmConfig {
            vocab: 2048,
            dim: 320,
            heads: 4,
            hidden: 1280,
            state: 4,
            layers: 6,
            arch: Arch::Transformer,
        };
        assert_eq!(TinyLm::new(config, 1).num_params(), 8_699_008);
    }
}
