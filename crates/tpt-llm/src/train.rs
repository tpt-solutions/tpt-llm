//! `tpt-llm train`: MLP and `TinyLm` training, with checkpoints, resume, rollback on
//! divergence, per-step metrics and run manifests.

use std::collections::VecDeque;
use std::error::Error;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
use tpt_llm_grad::Tape;
use tpt_llm_opt::AdamW;
use tpt_llm_rt::SplitMix64;
use tpt_llm_shard::mmap::MappedShard;
use tpt_llm_shard::{ShardError, ShardReader};

use crate::checkpoint::{self, Checkpoint, Provenance};
use crate::config;
use crate::manifest::{self, Recorded};
use crate::{flag_str, ok, split_flags, usage_error, usage_out, value, CliResult, Output};

/// Flags that take a value, for `train`.
pub const VALUED: &[&str] = &[
    "--steps",
    "--dim",
    "--hidden",
    "--lr",
    "--seed",
    "--arch",
    "--heads",
    "--ctx",
    "--layers",
    "--state",
    "--val-frac",
    "--batch",
    "--checkpoint",
    "--checkpoint-every",
    "--resume",
    "--metrics",
    "--manifest",
    "--spike",
    "--max-rollbacks",
    "--tokenizer",
];

/// Flags that take no value, for `train`.
pub const BARE: &[&str] = &["--gpu", "--force-shard"];

/// Output flags. Replaying a manifest drops them so it writes nothing.
pub const SIDE_OUTPUTS: &[&str] = &[
    "--checkpoint",
    "--checkpoint-every",
    "--metrics",
    "--manifest",
];

/// Recent training states kept for rollback.
const HISTORY: usize = 8;

/// Entry point for `tpt-llm train`: expands `--config`, then runs training.
pub fn train(args: &[String]) -> CliResult {
    let merged = match config::expand(args, VALUED, BARE) {
        Ok(a) => a,
        Err(e) => return usage_error(&e),
    };
    let (out, _) = dispatch(&merged)?;
    Ok(out)
}

/// Runs training on already-expanded arguments. Returns the output, and for `TinyLm`
/// runs the record that a manifest holds.
pub fn dispatch(merged: &[String]) -> Result<(Output, Option<Recorded>), Box<dyn Error>> {
    let (pos, kv, flags) = match split_flags(merged, VALUED, BARE) {
        Ok(v) => v,
        Err(e) => return Ok((usage_out(&e), None)),
    };
    let [path] = pos[..] else {
        return Ok((usage_out("train needs <shard.tpts>"), None));
    };
    let use_gpu = flags.contains(&"--gpu");
    let arch = flag_str(&kv, "--arch").unwrap_or("mlp");
    // Flags the chosen architecture never reads. Passing one is an error, not a no-op.
    let inapplicable: &[&str] = match arch {
        "mlp" => &[
            "--heads",
            "--ctx",
            "--layers",
            "--state",
            "--batch",
            "--checkpoint",
            "--checkpoint-every",
            "--resume",
            "--metrics",
            "--manifest",
            "--spike",
            "--max-rollbacks",
            "--tokenizer",
        ],
        "transformer" => &["--state"],
        "mamba" => &["--heads", "--hidden"],
        "rwkv" => &["--heads", "--hidden", "--state"],
        _ => &[],
    };
    if let Some(flag) = inapplicable
        .iter()
        .find(|f| kv.iter().any(|(k, _)| k == *f))
    {
        return Ok((
            usage_out(&format!("{flag} does not apply to --arch {arch}")),
            None,
        ));
    }
    match arch {
        "mlp" if use_gpu => Ok((
            usage_out("--gpu applies to --arch transformer, mamba or rwkv"),
            None,
        )),
        "mlp" => Ok((train_mlp(path, &kv)?, None)),
        "transformer" | "mamba" | "rwkv" => train_lm(path, &kv, use_gpu, merged),
        other => Ok((
            usage_out(&format!(
                "unknown --arch {other}; use mlp, transformer, mamba or rwkv"
            )),
            None,
        )),
    }
}

/// Removes output flags (checkpoint, metrics, manifest) so a replay writes nothing.
pub fn strip_side_outputs(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if SIDE_OUTPUTS.contains(&args[i].as_str()) {
            i += 2;
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    out
}

fn arch_name(arch: Arch) -> &'static str {
    match arch {
        Arch::Transformer => "transformer",
        Arch::Mamba => "mamba",
        Arch::Rwkv => "rwkv",
    }
}

/// Parsed `TinyLm` options.
pub(crate) struct LmArgs {
    pub(crate) arch: Arch,
    pub(crate) steps: usize,
    pub(crate) dim: usize,
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) ctx: usize,
    pub(crate) layers: usize,
    pub(crate) state: usize,
    pub(crate) lr: f32,
    pub(crate) seed: u32,
    pub(crate) val_frac: f32,
    pub(crate) batch: usize,
    pub(crate) ckpt_every: usize,
    pub(crate) spike: f32,
    pub(crate) max_rollbacks: usize,
}

pub(crate) fn parse_lm(kv: &[(&str, &str)]) -> Result<LmArgs, String> {
    let arch = match flag_str(kv, "--arch").unwrap_or("transformer") {
        "mamba" => Arch::Mamba,
        "rwkv" => Arch::Rwkv,
        _ => Arch::Transformer,
    };
    let a = LmArgs {
        arch,
        steps: value(kv, "--steps", 300usize)?,
        dim: value(kv, "--dim", 16usize)?,
        hidden: value(kv, "--hidden", 32usize)?,
        heads: value(kv, "--heads", 2usize)?,
        ctx: value(kv, "--ctx", 32usize)?,
        layers: value(kv, "--layers", 1usize)?,
        state: value(kv, "--state", 4usize)?,
        lr: value(kv, "--lr", 0.01f32)?,
        seed: value(kv, "--seed", 1u32)?,
        val_frac: parse_val_frac(kv)?,
        batch: value(kv, "--batch", 1usize)?,
        ckpt_every: value(kv, "--checkpoint-every", 100usize)?,
        spike: value(kv, "--spike", 3.0f32)?,
        max_rollbacks: value(kv, "--max-rollbacks", 3usize)?,
    };
    if a.steps == 0 {
        return Err("--steps must be at least 1".into());
    }
    if a.ctx == 0 {
        return Err("--ctx must be at least 1".into());
    }
    if a.layers == 0 {
        return Err("--layers must be at least 1".into());
    }
    if a.arch == Arch::Transformer && (a.heads == 0 || a.dim % a.heads != 0) {
        return Err("--dim must be divisible by --heads".into());
    }
    if a.arch == Arch::Mamba && a.state == 0 {
        return Err("--state must be at least 1".into());
    }
    if a.batch == 0 {
        return Err("--batch must be at least 1".into());
    }
    if a.ckpt_every == 0 {
        return Err("--checkpoint-every must be at least 1".into());
    }
    if a.spike.is_nan() || a.spike <= 1.0 {
        return Err("--spike must be greater than 1".into());
    }
    Ok(a)
}

/// Checks that explicit shape flags agree with a checkpoint being resumed.
fn check_resume(kv: &[(&str, &str)], ck: &Checkpoint) -> Result<(), String> {
    let c = ck.config;
    if let Some(a) = flag_str(kv, "--arch") {
        if a != arch_name(c.arch) {
            return Err(format!(
                "--arch {a} does not match the checkpoint ({})",
                arch_name(c.arch)
            ));
        }
    }
    let fields = [
        ("--dim", c.dim),
        ("--hidden", c.hidden),
        ("--heads", c.heads),
        ("--layers", c.layers),
        ("--state", c.state),
        ("--ctx", ck.ctx),
    ];
    for (flag, actual) in fields {
        if let Some(v) = flag_str(kv, flag) {
            let x: usize = v.parse().map_err(|_| format!("{flag} expects a number"))?;
            if x != actual {
                return Err(format!(
                    "{flag} {x} does not match the checkpoint ({actual})"
                ));
            }
        }
    }
    Ok(())
}

/// Smallest rise, in nats, that counts as a spike. Without it, a model that has memorised
/// a small corpus (loss near zero) would roll back on ordinary batch-to-batch noise.
const MIN_RISE: f32 = 1.0;

/// Whether a smoothed loss is acceptable. A non-finite loss always fails. A loss counts as a
/// spike when it is both above `spike` times `baseline` and at least `MIN_RISE` above it.
/// `baseline` is the lowest smoothed loss seen so far. Comparing with the lowest value,
/// rather than the current average, stops a slow divergence from raising its own threshold.
pub fn healthy(loss: f32, baseline: Option<f32>, spike: f32) -> bool {
    if !loss.is_finite() {
        return false;
    }
    match baseline {
        Some(b) => !(loss > spike * b && loss > b + MIN_RISE),
        None => true,
    }
}

/// Trains the bigram MLP on a shard. Validation loss is over the held-out documents.
fn train_mlp(path: &str, kv: &[(&str, &str)]) -> CliResult {
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(kv, "--steps", 300usize)?,
            value(kv, "--dim", 16usize)?,
            value(kv, "--hidden", 32usize)?,
            value(kv, "--lr", 0.01f32)?,
            value(kv, "--seed", 1u64)?,
            parse_val_frac(kv)?,
        ))
    })();
    let (steps, dim, hidden, lr, seed, val_frac) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    if steps == 0 {
        return usage_error("--steps must be at least 1");
    }

    // Pairs are generated from the mapped shard at each step, not stored.
    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    reader.verify_checksum()?;
    let vocab = vocab_of(&reader)?;
    let n_docs = reader.num_docs();
    let n_train = train_count(n_docs, val_frac);
    let pairs = count_pairs(&reader, 0..n_train)?;
    if pairs == 0 {
        return usage_error("training split has no adjacent token pairs");
    }
    let val_pairs = count_pairs(&reader, n_train..n_docs)?;

    let mut rng = SplitMix64::new(seed);
    let mut model = tpt_llm_model::train::BigramMlp::init(vocab, dim, hidden, &mut rng);
    let mut opt = AdamW::new(lr, 0.0);
    let mut report = format!(
        "training mlp on {} pairs, {} validation pairs, vocab {vocab}, {} parameters\n",
        pairs,
        val_pairs,
        model.num_params()
    );
    let every = (steps / 10).max(1);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    let mut val = None;
    for step in 0..steps {
        last = model.train_step_iter(&mut opt, shard_pairs(&reader, 0..n_train), pairs);
        if step == 0 {
            first = last;
        }
        if step % every == 0 || step + 1 == steps {
            let _ = write!(report, "step {step:>6}  train loss {last:.4}");
            if val_pairs > 0 {
                let v = model.loss_and_grad_iter(
                    shard_pairs(&reader, n_train..n_docs),
                    val_pairs,
                    None,
                );
                let _ = write!(report, "  val loss {v:.4}");
                val = Some(v);
            }
            report.push('\n');
        }
    }
    write_summary(&mut report, first, last, val, vocab);
    ok(report)
}

/// `(prev, next)` token pairs of the shard documents in `docs`, in order.
fn shard_pairs<'a>(
    reader: &'a ShardReader<'a>,
    docs: Range<usize>,
) -> impl Iterator<Item = (u32, u32)> + 'a {
    // Every document was read by `vocab_of` before training, so these reads cannot fail.
    docs.flat_map(move |d| {
        let doc = reader
            .doc(d)
            .expect("document was validated before training");
        (0..doc.len().saturating_sub(1)).map(move |i| {
            let at = |k| doc.get(k).expect("index is within the document");
            (at(i), at(i + 1))
        })
    })
}

/// Number of adjacent-token pairs in the shard documents in `docs`.
fn count_pairs(reader: &ShardReader<'_>, docs: Range<usize>) -> Result<usize, ShardError> {
    let mut total = 0;
    for d in docs {
        total += reader.doc(d)?.len().saturating_sub(1);
    }
    Ok(total)
}

/// Trains `TinyLm` on a shard. Each optimiser step averages the gradient over `--batch`
/// windows of `--ctx + 1` tokens. A step whose loss is non-finite, or spikes, is undone:
/// the last snapshot is restored, the learning rate is halved, and training continues,
/// up to `--max-rollbacks` times.
fn train_lm(
    path: &str,
    kv: &[(&str, &str)],
    use_gpu: bool,
    merged: &[String],
) -> Result<(Output, Option<Recorded>), Box<dyn Error>> {
    let lm = match parse_lm(kv) {
        Ok(v) => v,
        Err(e) => return Ok((usage_out(&e), None)),
    };
    let backend = match make_backend(use_gpu) {
        Ok(b) => b,
        Err(e) => return Ok((usage_out(&e), None)),
    };
    let side_checkpoint = flag_str(kv, "--checkpoint").map(Path::new);
    let side_metrics = flag_str(kv, "--metrics").map(Path::new);
    let side_manifest = flag_str(kv, "--manifest").map(Path::new);
    let shard_checksum = manifest::shard_checksum(path)?;

    // The shard stays memory-mapped: documents are read per window, never copied whole.
    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    reader.verify_checksum()?;
    let vocab = vocab_of(&reader)?;
    let n_docs = reader.num_docs();
    let n_train = train_count(n_docs, lm.val_frac);

    let resume = match flag_str(kv, "--resume") {
        Some(p) => Some(Checkpoint::load(Path::new(p))?),
        None => None,
    };
    let (config, ctx) = match &resume {
        Some(ck) => {
            if let Err(e) = check_resume(kv, ck) {
                return Ok((usage_out(&e), None));
            }
            if (ck.steps_done as usize) >= lm.steps {
                return Ok((
                    usage_out(&format!(
                        "the checkpoint is already at step {}; --steps must be larger",
                        ck.steps_done
                    )),
                    None,
                ));
            }
            if ck.config.vocab != vocab {
                return Ok((
                    usage_out(&format!(
                        "shard vocab {vocab} does not match the checkpoint ({})",
                        ck.config.vocab
                    )),
                    None,
                ));
            }
            (ck.config, ck.ctx)
        }
        None => {
            let fresh = LmConfig {
                vocab,
                dim: lm.dim,
                heads: lm.heads,
                hidden: lm.hidden,
                state: lm.state,
                layers: lm.layers,
                arch: lm.arch,
            };
            if let Err(e) = TinyLm::check_shape(&fresh) {
                return Ok((usage_out(&e), None));
            }
            (fresh, lm.ctx)
        }
    };
    // The tokenizer is optional. A resumed run keeps the one its checkpoint was trained
    // with, and refuses a different one.
    let given_tokenizer = match flag_str(kv, "--tokenizer") {
        Some(p) => Some(checkpoint::file_fnv(Path::new(p))?.1),
        None => None,
    };
    let stored = resume.as_ref().map(|ck| ck.provenance);
    if let Some(ck) = &resume {
        if ck.provenance.shard_checksum != shard_checksum
            && !merged.iter().any(|a| a == "--force-shard")
        {
            return Ok((
                usage_out(&format!(
                    "this checkpoint was trained on a different shard (checksum {:#018x}, this shard {shard_checksum:#018x}); pass --force-shard to resume on it anyway",
                    ck.provenance.shard_checksum
                )),
                None,
            ));
        }
    }
    let tokenizer_fnv = match (given_tokenizer, stored) {
        (Some(g), Some(s)) if s.tokenizer_fnv != 0 && s.tokenizer_fnv != g => {
            return Ok((
                usage_out("--tokenizer is not the tokenizer this checkpoint was trained with"),
                None,
            ));
        }
        (Some(g), _) => g,
        (None, Some(s)) => s.tokenizer_fnv,
        (None, None) => 0,
    };
    let provenance = Provenance {
        shard_checksum,
        tokenizer_fnv,
    };

    let train_seqs = index_windows(&reader, 0..n_train, ctx)?;
    let val_seqs = index_windows(&reader, n_train..n_docs, ctx)?;
    if train_seqs.is_empty() {
        return Ok((
            usage_out("training split has no document with at least two tokens"),
            None,
        ));
    }

    let (mut model, mut lr, start, adam_state) = match &resume {
        Some(ck) => {
            let lr = if flag_str(kv, "--lr").is_some() {
                lm.lr
            } else {
                ck.lr
            };
            (
                ck.model()?,
                lr,
                ck.steps_done as usize,
                Some(ck.adam.clone()),
            )
        }
        None => (TinyLm::new(config, lm.seed), lm.lr, 0, None),
    };
    let mut opt = AdamW::new(lr, 0.0);
    if let Some(state) = adam_state {
        opt.load_state(state);
    }
    // `--gpu` on a transformer or Mamba also runs the forward and backward pass on the device.
    // RWKV, and the CPU, keep the host gradient.
    let gpu_lm = if use_gpu && matches!(config.arch, Arch::Transformer | Arch::Mamba) {
        match gpu_model(&model) {
            Ok(g) => Some(g),
            Err(e) => return Ok((usage_out(&e), None)),
        }
    } else {
        None
    };
    let backend_name = if backend.is_some() { "GPU" } else { "CPU" };
    let mut tape = match backend {
        Some(b) => Tape::with_backend(b),
        None => Tape::new(),
    };
    let mut report = format!(
        "training {:?} on {} sequences, {} validation sequences, batch {}, ctx {ctx}, vocab {vocab}, {} parameters, matmul on {backend_name}\n",
        config.arch,
        train_seqs.len(),
        val_seqs.len(),
        lm.batch,
        model.num_params()
    );
    if resume.is_some() {
        let _ = writeln!(report, "resumed from step {start}");
    }
    if gpu_lm.is_some() {
        let _ = writeln!(
            report,
            "forward and backward pass on the GPU; AdamW on the host"
        );
    }
    let mut metrics = String::from("step,train_loss,val_loss,lr,grad_norm,event\n");

    let total = lm.steps;
    let every = (total / 10).max(1);
    // Recent states from which steps were taken, newest last. A loss is measured before its
    // step's update, so a bad update shows up one step late. The first failure in a row
    // rolls back one state, the second two, and so on, up to `HISTORY` states.
    let initial = Checkpoint::capture(&model, opt.state(), ctx, start as u64, lr, provenance);
    let mut history: VecDeque<Checkpoint> = VecDeque::with_capacity(HISTORY);
    let mut consecutive = 0usize;
    let mut rollbacks = 0usize;
    let mut step = start;
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    let mut val: Option<f32> = None;
    let mut ema: Option<f32> = None;
    let mut best: Option<f32> = None;
    // Largest gradient norm over the accepted steps; a rolled-back step is not counted.
    let mut peak_grad = 0.0f32;
    while step < total {
        let batch: Vec<Vec<usize>> = (0..lm.batch)
            .map(|j| {
                read_window(
                    &reader,
                    train_seqs[(step * lm.batch + j) % train_seqs.len()],
                )
            })
            .collect::<Result<_, _>>()?;
        let pairs: Vec<(&[usize], &[usize])> = batch
            .iter()
            .map(|seq| (&seq[..seq.len() - 1], &seq[1..]))
            .collect();
        let before = Checkpoint::capture(&model, opt.state(), ctx, step as u64, lr, provenance);
        let (loss, grad_sq) = match &gpu_lm {
            Some(gpu) => gpu_train_step(gpu, &mut model, &mut opt, &pairs)?,
            None => model.train_step_batch_monitored(&mut opt, &pairs, &mut tape),
        };
        let grad_norm = grad_sq.sqrt();
        // The smoothed loss, not this batch's loss: one hard batch is normal, a trend is not.
        // A non-finite gradient is divergence even when the loss is still finite.
        let candidate = ema.map_or(loss, |e| 0.9 * e + 0.1 * loss);
        if !healthy(candidate, best, lm.spike) || !grad_norm.is_finite() {
            rollbacks += 1;
            consecutive += 1;
            if rollbacks > lm.max_rollbacks {
                if let Some(p) = side_metrics {
                    std::fs::write(p, &metrics)?;
                }
                return Err(format!(
                    "training diverged at step {} (loss {loss}) after {} rollbacks",
                    step + 1,
                    lm.max_rollbacks
                )
                .into());
            }
            let failed_at = step + 1;
            let _ = writeln!(metrics, "{failed_at},{loss},,{lr},{grad_norm},rollback");
            let depth = consecutive.min(history.len());
            let target = if depth == 0 {
                initial.clone()
            } else {
                let idx = history.len() - depth;
                let state = history[idx].clone();
                history.truncate(idx);
                state
            };
            model = target.model()?;
            opt.load_state(target.adam.clone());
            lr *= 0.5;
            opt.lr = lr;
            step = target.steps_done as usize;
            // The average restarts from the baseline, so the diverged value does not
            // trigger again on the next healthy step.
            ema = best;
            let line = format!(
                "rollback: loss {loss} at step {failed_at}; restored step {step}, lr now {lr}"
            );
            eprintln!("{line}");
            let _ = writeln!(report, "{line}");
            continue;
        }
        consecutive = 0;
        history.push_back(before);
        if history.len() > HISTORY {
            history.pop_front();
        }
        ema = Some(candidate);
        // Tracked from the first step, so a divergence during warm-up cannot set the baseline.
        best = Some(best.map_or(candidate, |b| b.min(candidate)));
        step += 1;
        if first.is_nan() {
            first = loss;
        }
        last = loss;
        peak_grad = peak_grad.max(grad_norm);
        let is_log = (step - 1) % every == 0 || step == total;
        let mut val_here = None;
        if is_log && !val_seqs.is_empty() {
            let v = match &gpu_lm {
                Some(gpu) => gpu_mean_loss(gpu, &model, &reader, &val_seqs)?,
                None => mean_loss(&model, &reader, &val_seqs, &mut tape)?,
            };
            val = Some(v);
            val_here = Some(v);
        }
        if is_log {
            let _ = write!(
                report,
                "step {step:>6}  train loss {last:.4}  grad norm {grad_norm:.4}"
            );
            if let Some(v) = val_here {
                let _ = write!(report, "  val loss {v:.4}");
            }
            report.push('\n');
        }
        let val_field = val_here.map_or(String::new(), |v| v.to_string());
        let _ = writeln!(metrics, "{step},{loss},{val_field},{lr},{grad_norm},");
        if step % lm.ckpt_every == 0 || step == total {
            if let Some(p) = side_checkpoint {
                Checkpoint::capture(&model, opt.state(), ctx, step as u64, lr, provenance)
                    .save(p)?;
            }
        }
    }

    if let Some(p) = side_metrics {
        std::fs::write(p, &metrics)?;
    }
    write_summary(&mut report, first, last, val, vocab);
    let _ = writeln!(report, "peak gradient norm {peak_grad:.4}");
    if rollbacks > 0 {
        let _ = writeln!(report, "rollbacks: {rollbacks}");
    }
    if use_gpu {
        let _ = writeln!(
            report,
            "matmul fallbacks to CPU: {}",
            tape.backend_fallbacks()
        );
    }
    let rec = Recorded {
        steps: total,
        rollbacks,
        final_train_bits: last.to_bits(),
        final_val_bits: val.map(f32::to_bits),
        params_fnv: manifest::params_fnv(model.params()),
        shard_checksum,
        tokenizer_fnv: provenance.tokenizer_fnv,
    };
    if let Some(p) = side_manifest {
        manifest::write(p, merged, &rec)?;
        let _ = writeln!(report, "wrote manifest {}", p.display());
    }
    Ok((ok(report)?, Some(rec)))
}

/// Splits each document into windows of `ctx + 1` tokens that advance by `ctx`, so every
/// token after the first is predicted exactly once. Windows shorter than two tokens are
/// dropped. Long documents are kept whole, rather than truncated to the first window.
/// A window of one document: tokens `start..end` of document `doc` in the shard.
/// Windows are indexed rather than copied, so training reads tokens from the mapped shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub doc: usize,
    pub start: usize,
    pub end: usize,
}

/// Windows over the shard documents in `docs`, in order. A window holds `ctx + 1` tokens
/// (the last one may be shorter) and consecutive windows overlap by one token, so every
/// token after the first is a target exactly once. Documents under two tokens yield nothing.
pub fn index_windows(
    reader: &ShardReader<'_>,
    docs: Range<usize>,
    ctx: usize,
) -> Result<Vec<Window>, ShardError> {
    assert!(ctx >= 1, "ctx must be at least 1");
    let mut out = Vec::new();
    for doc in docs {
        let len = reader.doc(doc)?.len();
        let mut start = 0;
        while start + 1 < len {
            let end = (start + ctx + 1).min(len);
            out.push(Window { doc, start, end });
            if end == len {
                break;
            }
            start += ctx;
        }
    }
    Ok(out)
}

/// The tokens of one window, read from the shard.
pub fn read_window(reader: &ShardReader<'_>, w: Window) -> Result<Vec<usize>, ShardError> {
    let doc = reader.doc(w.doc)?;
    (w.start..w.end)
        .map(|i| doc.get(i).map(|t| t as usize).ok_or(ShardError::Truncated))
        .collect()
}

/// Mean per-sequence loss over `windows`, without updating the model.
fn mean_loss(
    model: &TinyLm,
    reader: &ShardReader<'_>,
    windows: &[Window],
    tape: &mut Tape,
) -> Result<f32, ShardError> {
    let mut total = 0.0f32;
    for &w in windows {
        let seq = read_window(reader, w)?;
        tape.clear();
        total += model.loss_with_tape(tape, &seq[..seq.len() - 1], &seq[1..]);
    }
    Ok(total / windows.len() as f32)
}

/// One more than the largest token ID in the shard, found in a streaming pass.
pub(crate) fn vocab_of(reader: &ShardReader<'_>) -> Result<usize, ShardError> {
    let mut max = 0u32;
    for i in 0..reader.num_docs() {
        max = reader.doc(i)?.iter().fold(max, u32::max);
    }
    Ok(max as usize + 1)
}

fn write_summary(report: &mut String, first: f32, last: f32, val: Option<f32>, vocab: usize) {
    let _ = writeln!(report, "train loss {first:.4} -> {last:.4}");
    if let Some(v) = val {
        let _ = writeln!(
            report,
            "validation loss {v:.4} (perplexity {:.2}); uniform guess {:.4}",
            v.exp(),
            (vocab as f32).ln()
        );
    }
}

/// One optimiser step on a batch, with the forward and backward pass on the device. The same
/// arithmetic as `TinyLm::train_step_batch_monitored`: the mean gradient over the batch, its
/// squared norm, then one AdamW step on the host. The device copy of the parameters is refreshed
/// first, so rollbacks on the host take effect.
#[cfg(feature = "gpu")]
fn gpu_train_step(
    gpu: &tpt_llm_gpu::GpuLm,
    model: &mut TinyLm,
    opt: &mut AdamW,
    pairs: &[(&[usize], &[usize])],
) -> Result<(f32, f32), Box<dyn Error>> {
    use tpt_llm_core::Optimizer;
    gpu.set_params(model.params())?;
    gpu.clear_grads()?;
    let n = pairs.len() as f32;
    let mut loss = 0.0f32;
    for (ids, targets) in pairs {
        loss += gpu.loss_and_grad(ids, targets, 1.0 / n)? / n;
    }
    let grads = gpu.grads()?;
    let grad_sq: f32 = grads.iter().map(|g| g * g).sum();
    opt.step(model.params_mut(), &grads);
    Ok((loss, grad_sq))
}

#[cfg(not(feature = "gpu"))]
fn gpu_train_step(
    _gpu: &(),
    _model: &mut TinyLm,
    _opt: &mut AdamW,
    _pairs: &[(&[usize], &[usize])],
) -> Result<(f32, f32), Box<dyn Error>> {
    Err("this build has no GPU support".into())
}

/// Mean validation loss with the forward pass on the device. The device copy of the parameters
/// is refreshed first: the host copy changes after every optimiser step.
#[cfg(feature = "gpu")]
fn gpu_mean_loss(
    gpu: &tpt_llm_gpu::GpuLm,
    model: &TinyLm,
    reader: &ShardReader<'_>,
    windows: &[Window],
) -> Result<f32, Box<dyn Error>> {
    gpu.set_params(model.params())?;
    let mut total = 0.0f32;
    for &w in windows {
        let seq = read_window(reader, w)?;
        total += gpu.loss(&seq[..seq.len() - 1], &seq[1..])?;
    }
    Ok(total / windows.len() as f32)
}

#[cfg(not(feature = "gpu"))]
fn gpu_mean_loss(
    _gpu: &(),
    _model: &TinyLm,
    _reader: &ShardReader<'_>,
    _windows: &[Window],
) -> Result<f32, Box<dyn Error>> {
    Err("this build has no GPU support".into())
}

/// Uploads `model` to the first CUDA device for `--gpu` training.
#[cfg(feature = "gpu")]
fn gpu_model(model: &TinyLm) -> Result<tpt_llm_gpu::GpuLm, String> {
    let device = tpt_llm_gpu::Device::open(0).map_err(|e| format!("--gpu: {e}"))?;
    tpt_llm_gpu::GpuLm::new(&device, model).map_err(|e| format!("--gpu: {e}"))
}

#[cfg(not(feature = "gpu"))]
fn gpu_model(_model: &TinyLm) -> Result<(), String> {
    Err("this build has no GPU support; rebuild tpt-llm with --features gpu".into())
}

/// Builds the matrix-product backend for `--gpu`, or `None` for the CPU.
pub fn make_backend(
    use_gpu: bool,
) -> Result<Option<Box<dyn tpt_llm_core::adapters::MatmulBackend>>, String> {
    if !use_gpu {
        return Ok(None);
    }
    #[cfg(feature = "gpu")]
    {
        match tpt_llm_gpu::GpuMatmul::detect() {
            Some(gpu) => Ok(Some(Box::new(gpu))),
            None => Err("no GPU with GEMM support was found".into()),
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        Err("this build has no GPU support; rebuild tpt-llm with --features gpu".into())
    }
}

/// How many of `n` documents are training documents; the rest are validation.
pub fn train_count(n: usize, val_frac: f32) -> usize {
    let mut n_val = (n as f32 * val_frac).round() as usize;
    if val_frac > 0.0 && n >= 2 {
        n_val = n_val.max(1);
    }
    n - n_val.min(n.saturating_sub(1))
}

fn parse_val_frac(pairs: &[(&str, &str)]) -> Result<f32, String> {
    let f = value(pairs, "--val-frac", 0.1f32)?;
    if (0.0..1.0).contains(&f) {
        Ok(f)
    } else {
        Err("--val-frac must be in [0, 1)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn windows_of(docs: &[Vec<u32>], ctx: usize) -> Vec<Vec<usize>> {
        use tpt_llm_shard::{Dtype, ShardWriter};
        let mut w = ShardWriter::new(std::io::Cursor::new(Vec::new()), Dtype::U32).unwrap();
        for d in docs {
            w.push_doc(d).unwrap();
        }
        let bytes = w.finish().unwrap().into_inner();
        let reader = ShardReader::from_bytes(&bytes).unwrap();
        index_windows(&reader, 0..docs.len(), ctx)
            .unwrap()
            .into_iter()
            .map(|w| read_window(&reader, w).unwrap())
            .collect()
    }

    #[test]
    fn windows_cover_every_target_once() {
        let doc: Vec<u32> = (0..5).collect();
        let windows = windows_of(&[doc], 2);
        // Targets (positions 1..) across windows must be each of 1..=4 exactly once.
        let mut targets: Vec<usize> = Vec::new();
        for w in &windows {
            targets.extend_from_slice(&w[1..]);
        }
        assert_eq!(targets, vec![1, 2, 3, 4]);
        assert!(windows.iter().all(|w| w.len() <= 3));
    }

    #[test]
    fn short_documents_are_dropped() {
        assert!(windows_of(&[vec![7]], 4).is_empty());
        assert_eq!(windows_of(&[vec![1, 2]], 4), vec![vec![1, 2]]);
    }

    #[test]
    fn divergence_check() {
        assert!(!healthy(f32::NAN, None, 3.0));
        assert!(!healthy(f32::INFINITY, Some(2.0), 3.0));
        assert!(healthy(50.0, None, 3.0), "no baseline yet");
        assert!(!healthy(10.0, Some(2.0), 3.0));
        assert!(healthy(5.0, Some(2.0), 3.0));
        // Near-zero baseline: 0.9 is 4.5x the baseline but only 0.7 nats above it, which is
        // noise, not divergence. The same ratio at a larger absolute rise is a spike.
        assert!(healthy(0.9, Some(0.2), 3.0));
        assert!(!healthy(4.0, Some(0.5), 3.0));
    }

    #[test]
    fn slow_divergence_is_caught_against_the_best_loss() {
        // A loss that climbs step by step is still caught once it passes spike x best.
        let best = Some(4.0);
        let climb = [5.0, 7.0, 9.0, 13.0];
        let caught = climb.iter().position(|&l| !healthy(l, best, 3.0));
        assert_eq!(caught, Some(3));
    }

    #[test]
    fn strip_removes_output_flags_only() {
        let args: Vec<String> = ["train", "s.tpts", "--checkpoint", "c.ckpt", "--steps", "3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let stripped = strip_side_outputs(&args);
        assert_eq!(stripped, vec!["train", "s.tpts", "--steps", "3"]);
    }
}
