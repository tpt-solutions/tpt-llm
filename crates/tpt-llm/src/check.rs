//! `tpt-llm check-grad`: compares the autodiff gradient of a model shape with a
//! finite-difference estimate, so a user can verify the gradients for their own config.

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
use tpt_llm_rt::{Rng, SplitMix64};

use crate::{flag_str, ok, split_flags, usage_error, value, CliResult, Output};

const VALUED: &[&str] = &[
    "--arch",
    "--dim",
    "--hidden",
    "--heads",
    "--layers",
    "--state",
    "--ctx",
    "--seed",
    "--samples",
];

/// Relative error above which a gradient counts as wrong.
const TOLERANCE: f32 = 5e-2;

/// Central-difference step. Large enough to clear f32 round-off, small enough that the
/// curvature term stays below the tolerance for these small models.
const STEP: f32 = 1e-2;

/// Runs `tpt-llm check-grad [--arch A] [--dim D] ...` on a small random sequence.
pub fn check_grad(args: &[String]) -> CliResult {
    let (_, kv, _) = match split_flags(args, VALUED, &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(&kv, "--dim", 8usize)?,
            value(&kv, "--hidden", 16usize)?,
            value(&kv, "--heads", 2usize)?,
            value(&kv, "--layers", 1usize)?,
            value(&kv, "--state", 4usize)?,
            value(&kv, "--ctx", 6usize)?,
            value(&kv, "--seed", 1u32)?,
            value(&kv, "--samples", 80usize)?,
        ))
    })();
    let (dim, hidden, heads, layers, state, ctx, seed, samples) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let arch = match flag_str(&kv, "--arch").unwrap_or("transformer") {
        "transformer" => Arch::Transformer,
        "mamba" => Arch::Mamba,
        "rwkv" => Arch::Rwkv,
        other => return usage_error(&format!("unknown --arch {other}")),
    };
    if ctx < 2 {
        return usage_error("--ctx must be at least 2 for a gradient check");
    }
    let vocab = 16;
    let config = LmConfig {
        vocab,
        dim,
        heads,
        hidden,
        state,
        layers,
        arch,
    };
    if let Err(e) = TinyLm::check_shape(&config) {
        return usage_error(&e);
    }
    let mut model = TinyLm::new(config, seed);

    let ids: Vec<usize> = (0..ctx).map(|i| (i * 7 + 3) % vocab).collect();
    let targets: Vec<usize> = ids.iter().skip(1).copied().chain([0]).collect();
    let mut analytic = vec![0.0f32; model.num_params()];
    model.loss_and_grad(&ids, &targets, &mut analytic);

    let mut rng = SplitMix64::new(u64::from(seed));
    let n = model.num_params();
    let mut worst = 0.0f32;
    let mut worst_index = 0;
    for _ in 0..samples.min(n) {
        let i = rng.below(n);
        let original = model.params()[i];
        model.params_mut()[i] = original + STEP;
        let plus = model.loss(&ids, &targets);
        model.params_mut()[i] = original - STEP;
        let minus = model.loss(&ids, &targets);
        model.params_mut()[i] = original;
        let numeric = (plus - minus) / (2.0 * STEP);
        let denom = numeric.abs().max(analytic[i].abs()).max(1e-2);
        let rel = (numeric - analytic[i]).abs() / denom;
        if rel > worst {
            worst = rel;
            worst_index = i;
        }
    }

    let verdict = if worst <= TOLERANCE { "ok" } else { "FAILED" };
    let text = format!(
        "checked {} of {n} parameters for {arch:?} (dim {dim}, layers {layers}, ctx {ctx}): max relative error {worst:.2e} at parameter {worst_index}; tolerance {TOLERANCE:.0e}: {verdict}\n",
        samples.min(n),
    );
    if worst <= TOLERANCE {
        ok(text)
    } else {
        Ok(Output {
            stdout: text,
            status: 1,
        })
    }
}
