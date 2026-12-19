//! tpt-llm orchestrator CLI and integration layer.
//!
//! Subcommands:
//! - `shard build <input.txt> <out.tpts> [--vocab N]`: BPE-tokenize one document per line into a shard.
//! - `data dedup <shard.tpts> [--minhash]`: report what exact (and optionally near-) dedup keeps.
//! - `scale simulate [--world N] [--quorum Q] [--steps S] [--drop STEP:RANK]...`: simulated data-parallel run.
//! - `token train <corpus.txt> <model.txt> [--kind bpe|unigram] [--vocab N]`: learn a tokenizer.
//! - `token encode <model.txt> <text.txt>`: print the token IDs for a text file.
//! - `train <shard.tpts> [--arch mlp|transformer|mamba|rwkv] [--steps N] [--dim D] [--hidden H] [--heads K] [--ctx T] [--layers L] [--state S] [--lr X] [--seed S]`:
//!   train with AdamW. `mlp` (default) is `BigramMlp`; `transformer` is `TinyLm`, one attention block on the autodiff tape.

use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;

use tpt_llm_core::StreamingTokenizer;
use tpt_llm_data::{dedup_exact, dedup_minhash, MinHashConfig};
use tpt_llm_scale::{simulate_data_parallel, DpConfig};
use tpt_llm_shard::{mmap::MappedShard, write_file, Dtype};
use tpt_llm_token::{Bpe, Unigram};

/// Outcome of a CLI invocation: text for stdout, plus an exit status.
#[derive(Debug, PartialEq, Eq)]
pub struct Output {
    /// Text to print.
    pub stdout: String,
    /// Process exit status.
    pub status: i32,
}

type CliResult = Result<Output, Box<dyn Error>>;

const USAGE: &str = "usage:
  tpt-llm shard build <input.txt> <out.tpts> [--vocab N]
  tpt-llm data dedup <shard.tpts> [--minhash]
  tpt-llm scale simulate [--world N] [--quorum Q] [--steps S] [--drop STEP:RANK]...
  tpt-llm token train <corpus.txt> <model.txt> [--kind bpe|unigram] [--vocab N]
  tpt-llm token encode <model.txt> <text.txt>
  tpt-llm train <shard.tpts> [--arch mlp|transformer|mamba|rwkv] [--steps N] [--dim D] [--hidden H] [--heads K] [--ctx T] [--layers L] [--state S] [--lr X] [--seed S]";

fn ok(stdout: String) -> CliResult {
    Ok(Output { stdout, status: 0 })
}

fn usage_error(msg: &str) -> CliResult {
    Ok(Output {
        stdout: format!("error: {msg}\n{USAGE}\n"),
        status: 2,
    })
}

/// Positional arguments, `(flag, value)` pairs, and bare flags.
type ParsedFlags<'a> = (Vec<&'a str>, Vec<(&'a str, &'a str)>, Vec<&'a str>);

/// Parses `--flag value` pairs and bare flags out of `args`, returning the
/// positional arguments.
fn split_flags<'a>(
    args: &'a [String],
    valued: &[&str],
    bare: &[&str],
) -> Result<ParsedFlags<'a>, String> {
    let mut positional = Vec::new();
    let mut pairs = Vec::new();
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            let v = args
                .get(i + 1)
                .ok_or_else(|| format!("{a} needs a value"))?;
            pairs.push((a, v.as_str()));
            i += 2;
        } else if bare.contains(&a) {
            flags.push(a);
            i += 1;
        } else if a.starts_with("--") {
            return Err(format!("unknown flag {a}"));
        } else {
            positional.push(a);
            i += 1;
        }
    }
    Ok((positional, pairs, flags))
}

fn value<T: std::str::FromStr>(
    pairs: &[(&str, &str)],
    name: &str,
    default: T,
) -> Result<T, String> {
    match pairs.iter().rev().find(|(k, _)| *k == name) {
        Some((_, v)) => v
            .parse()
            .map_err(|_| format!("{name} expects a number, got {v}")),
        None => Ok(default),
    }
}

/// Runs the CLI with `args` (excluding the program name).
pub fn run(args: &[String]) -> CliResult {
    match args.split_first() {
        None => usage_error("no command given"),
        Some((cmd, rest)) => match cmd.as_str() {
            "shard" => match rest.split_first() {
                Some((sub, tail)) if sub == "build" => shard_build(tail),
                _ => usage_error("expected `shard build`"),
            },
            "data" => match rest.split_first() {
                Some((sub, tail)) if sub == "dedup" => data_dedup(tail),
                _ => usage_error("expected `data dedup`"),
            },
            "scale" => match rest.split_first() {
                Some((sub, tail)) if sub == "simulate" => scale_simulate(tail),
                _ => usage_error("expected `scale simulate`"),
            },
            "token" => match rest.split_first() {
                Some((sub, tail)) if sub == "train" => token_train(tail),
                Some((sub, tail)) if sub == "encode" => token_encode(tail),
                _ => usage_error("expected `token train` or `token encode`"),
            },
            "train" => train(rest),
            other => usage_error(&format!("unknown command {other}")),
        },
    }
}

fn shard_build(args: &[String]) -> CliResult {
    let (pos, pairs, _) = match split_flags(args, &["--vocab"], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [input, out] = pos[..] else {
        return usage_error("shard build needs <input.txt> <out.tpts>");
    };
    let vocab: usize = match value(&pairs, "--vocab", 512) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let text = std::fs::read_to_string(input)?;
    let docs: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let bpe = Bpe::train(&docs, vocab);
    let encoded: Vec<Vec<u32>> = docs.iter().map(|d| bpe.encode(d)).collect();
    // Use 16-bit tokens when every ID fits.
    let dtype = if bpe.vocab_size() <= usize::from(u16::MAX) + 1 {
        Dtype::U16
    } else {
        Dtype::U32
    };
    write_file(Path::new(out), dtype, encoded.iter().map(Vec::as_slice))?;
    ok(format!(
        "wrote {out}: {} docs, vocab {}, dtype {:?}\n",
        docs.len(),
        bpe.vocab_size(),
        dtype
    ))
}

fn data_dedup(args: &[String]) -> CliResult {
    let (pos, _, flags) = match split_flags(args, &[], &["--minhash"]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [path] = pos[..] else {
        return usage_error("data dedup needs <shard.tpts>");
    };
    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    let exact = dedup_exact(&reader)?;
    let mut report = format!(
        "{} docs, exact dedup keeps {}\n",
        reader.num_docs(),
        exact.iter().filter(|&&k| k).count()
    );
    if flags.contains(&"--minhash") {
        let near = dedup_minhash(&reader, MinHashConfig::default())?;
        let _ = writeln!(
            report,
            "minhash dedup keeps {}",
            near.iter().filter(|&&k| k).count()
        );
    }
    ok(report)
}

fn train(args: &[String]) -> CliResult {
    let (pos, pairs_kv, _) = match split_flags(
        args,
        &[
            "--steps", "--dim", "--hidden", "--lr", "--seed", "--arch", "--heads", "--ctx",
            "--layers", "--state",
        ],
        &[],
    ) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [path] = pos[..] else {
        return usage_error("train needs <shard.tpts>");
    };
    match flag_str(&pairs_kv, "--arch").unwrap_or("mlp") {
        "mlp" => {}
        "transformer" | "mamba" | "rwkv" => return train_lm(path, &pairs_kv),
        other => return usage_error(&format!("unknown --arch {other}; use mlp or transformer")),
    }
    let settings = (|| -> Result<_, String> {
        Ok((
            value(&pairs_kv, "--steps", 300usize)?,
            value(&pairs_kv, "--dim", 16usize)?,
            value(&pairs_kv, "--hidden", 32usize)?,
            value(&pairs_kv, "--lr", 0.01f32)?,
            value(&pairs_kv, "--seed", 1u64)?,
        ))
    })();
    let (steps, dim, hidden, lr, seed) = match settings {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };

    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    let mut docs: Vec<Vec<u32>> = Vec::with_capacity(reader.num_docs());
    for i in 0..reader.num_docs() {
        docs.push(reader.doc(i)?.iter().collect());
    }
    let pairs = tpt_llm_model::train::pairs_from_docs(docs.iter().map(Vec::as_slice));
    if pairs.is_empty() {
        return usage_error("shard has no adjacent token pairs to train on");
    }
    let vocab = docs.iter().flatten().copied().max().unwrap_or(0) as usize + 1;

    let mut rng = tpt_llm_rt::SplitMix64::new(seed);
    let mut model = tpt_llm_model::train::BigramMlp::init(vocab, dim, hidden, &mut rng);
    let mut opt = tpt_llm_opt::AdamW::new(lr, 0.0);
    let mut report = format!(
        "training on {} pairs, vocab {vocab}, {} parameters\n",
        pairs.len(),
        model.num_params()
    );
    let every = (steps / 10).max(1);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..steps {
        last = model.train_step(&mut opt, &pairs);
        if step == 0 {
            first = last;
        }
        if step % every == 0 || step + 1 == steps {
            let _ = writeln!(report, "step {step:>6}  loss {last:.4}");
        }
    }
    let _ = writeln!(report, "loss {first:.4} -> {last:.4}");
    ok(report)
}

fn flag_str<'a>(pairs: &[(&'a str, &'a str)], name: &str) -> Option<&'a str> {
    pairs
        .iter()
        .rev()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| *v)
}

/// Trains `TinyLm` on a shard, with a transformer, Mamba or RWKV block stack.
/// Each step uses one document, truncated to `--ctx` tokens, predicting every next token.
fn train_lm(path: &str, pairs: &[(&str, &str)]) -> CliResult {
    let arch = match flag_str(pairs, "--arch").unwrap_or("transformer") {
        "mamba" => tpt_llm_grad::lm::Arch::Mamba,
        "rwkv" => tpt_llm_grad::lm::Arch::Rwkv,
        _ => tpt_llm_grad::lm::Arch::Transformer,
    };
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(pairs, "--steps", 300usize)?,
            value(pairs, "--dim", 16usize)?,
            value(pairs, "--hidden", 32usize)?,
            value(pairs, "--heads", 2usize)?,
            value(pairs, "--ctx", 32usize)?,
            value(pairs, "--layers", 1usize)?,
            value(pairs, "--state", 4usize)?,
            value(pairs, "--lr", 0.01f32)?,
            value(pairs, "--seed", 1u32)?,
        ))
    })();
    let (steps, dim, hidden, heads, ctx, layers, state, lr, seed) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    if arch == tpt_llm_grad::lm::Arch::Transformer && (heads == 0 || dim % heads != 0) {
        return usage_error("--dim must be divisible by --heads");
    }
    if layers == 0 {
        return usage_error("--layers must be at least 1");
    }
    if arch == tpt_llm_grad::lm::Arch::Mamba && state == 0 {
        return usage_error("--state must be at least 1");
    }

    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    let mut sequences: Vec<Vec<usize>> = Vec::new();
    for i in 0..reader.num_docs() {
        let doc: Vec<usize> = reader
            .doc(i)?
            .iter()
            .take(ctx + 1)
            .map(|t| t as usize)
            .collect();
        if doc.len() >= 2 {
            sequences.push(doc);
        }
    }
    if sequences.is_empty() {
        return usage_error("shard has no document with at least two tokens");
    }
    let vocab = sequences.iter().flatten().copied().max().unwrap_or(0) + 1;

    let config = tpt_llm_grad::lm::LmConfig {
        vocab,
        dim,
        heads,
        hidden,
        state,
        layers,
        arch,
    };
    let mut model = tpt_llm_grad::lm::TinyLm::new(config, seed);
    let mut opt = tpt_llm_opt::AdamW::new(lr, 0.0);
    let mut report = format!(
        "training {arch:?} on {} documents, vocab {vocab}, {} parameters\n",
        sequences.len(),
        model.num_params()
    );
    let every = (steps / 10).max(1);
    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..steps {
        let seq = &sequences[step % sequences.len()];
        let ids = &seq[..seq.len() - 1];
        let targets = &seq[1..];
        last = model.train_step(&mut opt, ids, targets);
        if step == 0 {
            first = last;
        }
        if step % every == 0 || step + 1 == steps {
            let _ = writeln!(report, "step {step:>6}  loss {last:.4}");
        }
    }
    let _ = writeln!(report, "loss {first:.4} -> {last:.4}");
    ok(report)
}

fn token_train(args: &[String]) -> CliResult {
    let (pos, pairs, _) = match split_flags(args, &["--kind", "--vocab"], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [corpus, out] = pos[..] else {
        return usage_error("token train needs <corpus.txt> <model.txt>");
    };
    let kind = pairs
        .iter()
        .rev()
        .find(|(k, _)| *k == "--kind")
        .map_or("bpe", |(_, v)| *v);
    let vocab: usize = match value(&pairs, "--vocab", 1000) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let text = std::fs::read_to_string(corpus)?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let (model_text, size) = match kind {
        "bpe" => {
            let m = Bpe::train(&lines, vocab);
            (m.to_text(), m.vocab_size())
        }
        "unigram" => {
            let m = Unigram::train(&lines, vocab, 16, true, 4);
            (m.to_text(), m.vocab_size())
        }
        other => return usage_error(&format!("unknown --kind {other}")),
    };
    std::fs::write(out, model_text)?;
    ok(format!("wrote {out}: {kind} model, vocab {size}\n"))
}

fn token_encode(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [model_path, text_path] = pos[..] else {
        return usage_error("token encode needs <model.txt> <text.txt>");
    };
    let model_text = std::fs::read_to_string(model_path)?;
    let text = std::fs::read_to_string(text_path)?;
    let ids: Vec<u32> = if model_text.starts_with("tpt-bpe") {
        let m = Bpe::from_text(&model_text).map_err(|e| format!("bad model: {e:?}"))?;
        m.encode(&text)
    } else if model_text.starts_with("tpt-unigram") {
        let m = Unigram::from_text(&model_text).map_err(|e| format!("bad model: {e:?}"))?;
        m.encode(&text)
    } else {
        return usage_error("unrecognized model file");
    };
    let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
    ok(format!("{} tokens: {}\n", ids.len(), joined.join(" ")))
}

fn scale_simulate(args: &[String]) -> CliResult {
    let (_, pairs, _) = match split_flags(args, &["--world", "--quorum", "--steps", "--drop"], &[])
    {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let parsed = (|| -> Result<_, String> {
        let world: usize = value(&pairs, "--world", 4)?;
        let quorum: usize = value(&pairs, "--quorum", 2)?;
        let steps: usize = value(&pairs, "--steps", 200)?;
        if quorum == 0 || quorum > world {
            return Err("need 1 <= --quorum <= --world".into());
        }
        let mut faults = Vec::new();
        for (_, v) in pairs.iter().filter(|(k, _)| *k == "--drop") {
            let (s, r) = v.split_once(':').ok_or("--drop expects STEP:RANK")?;
            let step: usize = s.parse().map_err(|_| format!("bad step in --drop {v}"))?;
            let rank: usize = r.parse().map_err(|_| format!("bad rank in --drop {v}"))?;
            faults.push((step, rank));
        }
        Ok((world, quorum, steps, faults))
    })();
    let (world, quorum, steps, faults) = match parsed {
        Ok(p) => p,
        Err(e) => return usage_error(&e),
    };
    let cfg = DpConfig {
        world,
        quorum,
        steps,
        shards: 8,
        samples_per_shard: 32,
        lr: 0.1,
        seed: 3,
    };
    match simulate_data_parallel(cfg, &faults) {
        Ok(report) => ok(format!(
            "final loss {:.6}, alive ranks {:?}, weights {:?}\n",
            report.loss.last().copied().unwrap_or(f32::NAN),
            report.alive,
            report.weights
        )),
        Err(e) => Ok(Output {
            stdout: format!("error: simulation failed: {e:?}\n"),
            status: 1,
        }),
    }
}
