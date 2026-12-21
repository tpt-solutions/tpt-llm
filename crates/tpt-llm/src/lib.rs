//! tpt-llm orchestrator CLI and integration layer.
//!
//! Subcommands are listed in [`USAGE`] and in the crate README.

mod check;
mod checkpoint;
mod config;
mod docs;
mod estimate;
mod generate;
mod init;
mod manifest;
mod report;
mod tokenizer;
mod train;

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use tpt_llm_core::StreamingTokenizer;
use tpt_llm_data::{dedup_exact, dedup_minhash, MinHashConfig};
use tpt_llm_scale::{simulate_data_parallel, DpConfig};
use tpt_llm_shard::{mmap::MappedShard, write_file, Dtype, ShardWriter};
use tpt_llm_token::{Bpe, Unigram};

use crate::tokenizer::Tokenizer;

/// Outcome of a CLI invocation: text for stdout, plus an exit status.
#[derive(Debug, PartialEq, Eq)]
pub struct Output {
    /// Text to print.
    pub stdout: String,
    /// Process exit status.
    pub status: i32,
}

type CliResult = Result<Output, Box<dyn Error>>;

/// Usage text, printed on errors and by `help`.
pub const USAGE: &str = "usage:
  tpt-llm shard build <input> <out.tpts> [--vocab N] [--tokenizer model.txt] [--format lines|jsonl] [--field NAME] [--sample-docs N] [--license TEXT]
  tpt-llm shard info <shard.tpts>
  tpt-llm data dedup <shard.tpts> [--minhash] [--out deduped.tpts] [--show N] [--tokenizer model.txt]
  tpt-llm scale simulate [--world N] [--quorum Q] [--steps S] [--drop STEP:RANK]...
  tpt-llm token train <corpus> <model.txt> [--kind bpe|unigram] [--vocab N] [--format lines|jsonl] [--field NAME] [--sample-docs N]
  tpt-llm token encode <model.txt> <text.txt>
  tpt-llm token decode <model.txt> <ids...>
  tpt-llm train [<shard.tpts>] [--config run.toml] [--arch mlp|transformer|mamba|rwkv] [--steps N] [--dim D] [--hidden H] [--heads K] [--ctx T] [--layers L] [--state S] [--val-frac F] [--batch B] [--gpu] [--lr X] [--seed S]
                [--checkpoint FILE] [--checkpoint-every N] [--resume FILE] [--force-shard] [--tokenizer model.txt] [--metrics FILE.csv] [--manifest FILE.json] [--spike X] [--max-rollbacks N]
  tpt-llm estimate [<shard.tpts>] [--vocab N] [--arch A] [--dim D] [--hidden H] [--heads K] [--ctx T] [--layers L] [--state S] [--batch B] [--steps N]
  tpt-llm report <metrics.csv> --out run.html
  tpt-llm init <dir>
  tpt-llm generate <checkpoint> --tokenizer model.txt --prompt TEXT [--tokens N] [--temperature T] [--top-k K] [--seed S] [--gpu]
  tpt-llm check-grad [--arch A] [--dim D] [--hidden H] [--heads K] [--layers L] [--state S] [--ctx T] [--seed S] [--samples N]
  tpt-llm replay <manifest.json>
  tpt-llm verify <manifest.json>
  tpt-llm --version";

pub(crate) fn ok(stdout: String) -> CliResult {
    Ok(Output { stdout, status: 0 })
}

pub(crate) fn usage_out(msg: &str) -> Output {
    Output {
        stdout: format!("error: {msg}\n{USAGE}\n"),
        status: 2,
    }
}

pub(crate) fn usage_error(msg: &str) -> CliResult {
    Ok(usage_out(msg))
}

/// Positional arguments, `(flag, value)` pairs, and bare flags.
pub(crate) type ParsedFlags<'a> = (Vec<&'a str>, Vec<(&'a str, &'a str)>, Vec<&'a str>);

/// Parses `--flag value` pairs and bare flags out of `args`, returning the
/// positional arguments.
pub(crate) fn split_flags<'a>(
    args: &'a [String],
    valued: &[&str],
    bare: &[&str],
) -> Result<ParsedFlags<'a>, String> {
    let mut positional = Vec::new();
    let mut pairs = Vec::new();
    let mut flags = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let raw = args[i].as_str();
        // `--flag=value` is the same as `--flag value`.
        let (a, inline) = match raw.split_once('=') {
            Some((name, v)) if name.starts_with("--") => (name, Some(v)),
            _ => (raw, None),
        };
        if valued.contains(&a) {
            match inline {
                Some(v) => {
                    pairs.push((a, v));
                    i += 1;
                }
                None => {
                    let v = args
                        .get(i + 1)
                        .ok_or_else(|| format!("{a} needs a value"))?;
                    pairs.push((a, v.as_str()));
                    i += 2;
                }
            }
        } else if bare.contains(&a) {
            if inline.is_some() {
                return Err(format!("{a} takes no value"));
            }
            flags.push(a);
            i += 1;
        } else if a.starts_with("--") {
            return Err(unknown_flag(a, valued, bare));
        } else {
            positional.push(raw);
            i += 1;
        }
    }
    Ok((positional, pairs, flags))
}

/// Message for an unrecognised flag, naming the closest known flag when it is near.
fn unknown_flag(flag: &str, valued: &[&str], bare: &[&str]) -> String {
    let nearest = valued
        .iter()
        .chain(bare.iter())
        .map(|k| (edit_distance(flag, k), *k))
        .min();
    match nearest {
        Some((d, k)) if d <= 2 => format!("unknown flag {flag} (did you mean {k}?)"),
        _ => format!("unknown flag {flag}"),
    }
}

/// Levenshtein distance between two strings, by characters.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, &cb) in b.iter().enumerate() {
            let sub = prev[j] + usize::from(ca != cb);
            cur[j + 1] = sub.min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

pub(crate) fn value<T: std::str::FromStr>(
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

pub(crate) fn flag_str<'a>(pairs: &[(&'a str, &'a str)], name: &str) -> Option<&'a str> {
    pairs
        .iter()
        .rev()
        .find(|(k, _)| *k == name)
        .map(|(_, v)| *v)
}

/// Runs the CLI with `args` (excluding the program name).
pub fn run(args: &[String]) -> CliResult {
    match args.split_first() {
        None => usage_error("no command given"),
        Some((cmd, rest)) => match cmd.as_str() {
            "help" | "--help" | "-h" => ok(format!("{USAGE}\n")),
            "--version" | "-V" | "version" => {
                ok(format!("tpt-llm {}\n", env!("CARGO_PKG_VERSION")))
            }
            "shard" => match rest.split_first() {
                Some((sub, tail)) if sub == "build" => shard_build(tail),
                Some((sub, tail)) if sub == "info" => shard_info(tail),
                _ => usage_error("expected `shard build` or `shard info`"),
            },
            "verify" => verify(rest),
            "report" => report::report(rest),
            "estimate" => estimate::estimate(rest),
            "init" => init::init(rest),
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
                Some((sub, tail)) if sub == "decode" => token_decode(tail),
                _ => usage_error("expected `token train`, `token encode` or `token decode`"),
            },
            "train" => train::train(rest),
            "generate" => generate::generate(rest),
            "check-grad" => check::check_grad(rest),
            "replay" => replay(rest),
            other => usage_error(&format!("unknown command {other}")),
        },
    }
}

/// Input options shared by commands that read a corpus.
fn corpus_format(pairs: &[(&str, &str)]) -> Result<docs::Format, String> {
    docs::Format::parse(
        flag_str(pairs, "--format").unwrap_or("lines"),
        flag_str(pairs, "--field").unwrap_or("text"),
    )
}

/// Trains a BPE tokenizer on the first `--sample-docs` documents, then streams the whole
/// corpus through it into a shard. Memory use is bounded by the sample, not the corpus.
fn shard_build(args: &[String]) -> CliResult {
    let (pos, pairs, _) = match split_flags(
        args,
        &[
            "--vocab",
            "--tokenizer",
            "--format",
            "--field",
            "--sample-docs",
            "--license",
        ],
        &[],
    ) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [input, out] = pos[..] else {
        return usage_error("shard build needs <input> <out.tpts>");
    };
    let license = flag_str(&pairs, "--license")
        .unwrap_or("unspecified")
        .to_string();
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(&pairs, "--vocab", 512usize)?,
            value(&pairs, "--sample-docs", 20_000usize)?,
            corpus_format(&pairs)?,
        ))
    })();
    let (vocab, sample_docs, format) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };

    let bpe = {
        let sample = docs::sample(Path::new(input), &format, sample_docs)?;
        if sample.is_empty() {
            return usage_error("the input has no documents");
        }
        let refs: Vec<&str> = sample.iter().map(String::as_str).collect();
        Bpe::train(&refs, vocab)
    };
    // Use 16-bit tokens when every ID fits.
    let dtype = if bpe.vocab_size() <= usize::from(u16::MAX) + 1 {
        Dtype::U16
    } else {
        Dtype::U32
    };

    let file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut writer = ShardWriter::new(file, dtype)?;
    let n_docs = docs::for_each_doc(Path::new(input), &format, |doc| {
        writer.push_doc(&bpe.encode(doc))?;
        Ok(true)
    })?;
    let file = writer.finish()?.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()?;

    // The tokenizer is saved next to the shard by default, so the shard can be decoded
    // and prompts encoded the same way later.
    let tok_path = flag_str(&pairs, "--tokenizer")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(out).with_extension("tok"));
    std::fs::write(&tok_path, bpe.to_text())?;
    let card = write_card(out, Path::new(input), &format, &license, bpe.vocab_size())?;
    ok(format!(
        "wrote {out}: {n_docs} docs, vocab {}, dtype {dtype:?}\nwrote tokenizer {}\nwrote {}\n",
        bpe.vocab_size(),
        tok_path.display(),
        card.display()
    ))
}

/// Writes `<out>.card.json`: the input files a shard was built from (sizes and hashes), the
/// declared licence, and the facts of the shard. Each input is read once more to hash it.
fn write_card(
    out: &str,
    input: &Path,
    format: &docs::Format,
    license: &str,
    vocab: usize,
) -> Result<PathBuf, Box<dyn Error>> {
    let mut inputs = Vec::new();
    for file in docs::input_files(input, format)? {
        let (bytes, fnv) = checkpoint::file_fnv(&file)?;
        inputs.push(serde_json::json!({
            "path": file.display().to_string(),
            "bytes": bytes,
            "fnv": format!("{fnv:#018x}"),
        }));
    }
    let shard = MappedShard::open(out)?;
    let reader = shard.reader()?;
    let card = serde_json::json!({
        "schema": "tpt-llm-card/1",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "license": license,
        "inputs": inputs,
        "shard": {
            "path": out,
            "documents": reader.num_docs(),
            "tokens": reader.num_tokens(),
            "vocab": vocab,
            "dtype": format!("{:?}", reader.dtype()),
            "checksum": format!("{:#018x}", manifest::shard_checksum(out)?),
        },
    });
    let path = PathBuf::from(format!("{out}.card.json"));
    std::fs::write(&path, serde_json::to_string_pretty(&card)? + "\n")?;
    Ok(path)
}

/// `tpt-llm shard info <shard.tpts>`: what a shard holds, and whether its checksum holds.
fn shard_info(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [path] = pos[..] else {
        return usage_error("shard info needs <shard.tpts>");
    };
    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    let stored = manifest::shard_checksum(path)?;
    let (checked, status) = match reader.verify_checksum() {
        Ok(()) => ("ok", 0),
        Err(_) => ("MISMATCH: the shard is corrupt", 1),
    };
    Ok(Output {
        stdout: format!(
            "{path}\n  dtype: {:?}\n  documents: {}\n  tokens: {}\n  file bytes: {}\n  checksum: {stored:#018x} ({checked})\n",
            reader.dtype(),
            reader.num_docs(),
            reader.num_tokens(),
            std::fs::metadata(path)?.len(),
        ),
        status,
    })
}

/// `tpt-llm verify <manifest.json>`: checks a recorded run against the files on disk
/// without retraining. `replay` is the full check.
fn verify(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [path] = pos[..] else {
        return usage_error("verify needs <manifest.json>");
    };
    let (run_args, recorded) = manifest::read(Path::new(path))?;
    let (shard_pos, kv, _) = match split_flags(&run_args, train::VALUED, train::BARE) {
        Ok(v) => v,
        Err(e) => return usage_error(&format!("the manifest's arguments: {e}")),
    };
    let Some(shard_path) = shard_pos.first() else {
        return usage_error("the manifest records no shard");
    };

    let mut lines = Vec::new();
    let mut failed = false;
    let mut report_line = |ok_: bool, text: String| {
        failed |= !ok_;
        lines.push(format!("{} {text}", if ok_ { "ok  " } else { "FAIL" }));
    };
    match MappedShard::open(shard_path) {
        Err(e) => report_line(false, format!("shard {shard_path}: {e}")),
        Ok(shard) => {
            let reader = shard.reader();
            let header = manifest::shard_checksum(shard_path)?;
            report_line(
                header == recorded.shard_checksum,
                format!(
                    "shard checksum {header:#018x} (recorded {:#018x})",
                    recorded.shard_checksum
                ),
            );
            match reader.map(|r| r.verify_checksum()) {
                Ok(Ok(())) => report_line(
                    true,
                    format!("shard body matches its checksum: {shard_path}"),
                ),
                Ok(Err(e)) => report_line(false, format!("shard body is corrupt: {e}")),
                Err(e) => report_line(false, format!("shard {shard_path}: {e}")),
            }
        }
    }
    match flag_str(&kv, "--tokenizer") {
        Some(tok) => {
            let (_, fnv) = checkpoint::file_fnv(Path::new(tok))?;
            if recorded.tokenizer_fnv == 0 {
                report_line(true, format!("tokenizer {tok}: the run recorded none"));
            } else {
                report_line(
                    fnv == recorded.tokenizer_fnv,
                    format!(
                        "tokenizer {tok} ({fnv:#018x}, recorded {:#018x})",
                        recorded.tokenizer_fnv
                    ),
                );
            }
        }
        None => report_line(true, "no tokenizer was recorded for this run".into()),
    }
    lines.push(format!(
        "run: {} steps, {} rollbacks, parameters {:#x}",
        recorded.steps, recorded.rollbacks, recorded.params_fnv
    ));
    let mut stdout = lines.join("\n");
    stdout.push('\n');
    Ok(Output {
        stdout,
        status: i32::from(failed),
    })
}

fn data_dedup(args: &[String]) -> CliResult {
    let (pos, pairs, flags) =
        match split_flags(args, &["--out", "--show", "--tokenizer"], &["--minhash"]) {
            Ok(v) => v,
            Err(e) => return usage_error(&e),
        };
    let [path] = pos[..] else {
        return usage_error("data dedup needs <shard.tpts>");
    };
    let show: usize = match value(&pairs, "--show", 0) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let tokenizer = match flag_str(&pairs, "--tokenizer")
        .map(Tokenizer::load)
        .transpose()
    {
        Ok(t) => t,
        Err(e) => return usage_error(&e),
    };

    let shard = MappedShard::open(path)?;
    let reader = shard.reader()?;
    reader.verify_checksum()?;
    let exact = dedup_exact(&reader)?;
    let near = if flags.contains(&"--minhash") {
        Some(dedup_minhash(&reader, MinHashConfig::default())?)
    } else {
        None
    };
    let keep: Vec<bool> = (0..exact.len())
        .map(|i| {
            let near_ok = match &near {
                Some(n) => n[i],
                None => true,
            };
            exact[i] && near_ok
        })
        .collect();

    let mut report = format!(
        "{} docs, exact dedup keeps {}\n",
        reader.num_docs(),
        exact.iter().filter(|&&k| k).count()
    );
    if let Some(near) = &near {
        let _ = writeln!(
            report,
            "minhash dedup keeps {}",
            near.iter().filter(|&&k| k).count()
        );
    }
    let kept = keep.iter().filter(|&&k| k).count();
    if near.is_some() {
        let _ = writeln!(report, "keeping {kept} documents (both filters)");
    }

    // Show a few removed documents so the filter can be checked by eye.
    for (i, _) in keep.iter().enumerate().filter(|(_, &k)| !k).take(show) {
        let why = if exact[i] {
            "near duplicate"
        } else {
            "exact duplicate"
        };
        let ids: Vec<u32> = reader.doc(i)?.iter().collect();
        let preview = match &tokenizer {
            Some(t) => t.decode(&ids).chars().take(80).collect::<String>(),
            None => ids
                .iter()
                .take(12)
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        };
        let _ = writeln!(report, "removed doc {i} ({why}): {preview}");
    }

    if let Some(out) = flag_str(&pairs, "--out") {
        let mut kept_docs: Vec<Vec<u32>> = Vec::with_capacity(kept);
        for (i, &k) in keep.iter().enumerate() {
            if k {
                kept_docs.push(reader.doc(i)?.iter().collect());
            }
        }
        write_file(out, reader.dtype(), kept_docs.iter().map(Vec::as_slice))?;
        let _ = writeln!(report, "wrote {out}: {kept} docs");
    }
    ok(report)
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

fn token_train(args: &[String]) -> CliResult {
    let (pos, pairs, _) = match split_flags(
        args,
        &["--kind", "--vocab", "--format", "--field", "--sample-docs"],
        &[],
    ) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [corpus, out] = pos[..] else {
        return usage_error("token train needs <corpus> <model.txt>");
    };
    let kind = flag_str(&pairs, "--kind").unwrap_or("bpe");
    let parsed = (|| -> Result<_, String> {
        Ok((
            value(&pairs, "--vocab", 1000usize)?,
            value(&pairs, "--sample-docs", 20_000usize)?,
            corpus_format(&pairs)?,
        ))
    })();
    let (vocab, sample_docs, format) = match parsed {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let sample = docs::sample(Path::new(corpus), &format, sample_docs)?;
    if sample.is_empty() {
        return usage_error("the corpus has no documents");
    }
    let refs: Vec<&str> = sample.iter().map(String::as_str).collect();
    let (model_text, size) = match kind {
        "bpe" => {
            let m = Bpe::train(&refs, vocab);
            (m.to_text(), m.vocab_size())
        }
        "unigram" => {
            let m = Unigram::train(&refs, vocab, 16, true, 4);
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
    let tok = match Tokenizer::load(model_path) {
        Ok(t) => t,
        Err(e) => return usage_error(&e),
    };
    let text = std::fs::read_to_string(text_path)?;
    let ids = tok.encode(&text);
    let joined: Vec<String> = ids.iter().map(u32::to_string).collect();
    ok(format!("{} tokens: {}\n", ids.len(), joined.join(" ")))
}

fn token_decode(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let Some((model_path, id_args)) = pos.split_first() else {
        return usage_error("token decode needs <model.txt> and token IDs");
    };
    if id_args.is_empty() {
        return usage_error("token decode needs token IDs, space or comma separated");
    }
    let mut ids = Vec::new();
    for part in id_args.iter().flat_map(|s| s.split(',')) {
        if part.is_empty() {
            continue;
        }
        match part.parse::<u32>() {
            Ok(id) => ids.push(id),
            Err(_) => return usage_error(&format!("not a token ID: {part}")),
        }
    }
    let tok = match Tokenizer::load(model_path) {
        Ok(t) => t,
        Err(e) => return usage_error(&e),
    };
    ok(format!("{}\n", tok.decode(&ids)))
}

/// `tpt-llm replay <manifest.json>`: reruns the recorded training and compares the result.
fn replay(args: &[String]) -> CliResult {
    let (pos, _, _) = match split_flags(args, &[], &[]) {
        Ok(v) => v,
        Err(e) => return usage_error(&e),
    };
    let [path] = pos[..] else {
        return usage_error("replay needs <manifest.json>");
    };
    let (recorded_args, recorded) = manifest::read(Path::new(path))?;
    if recorded_args.iter().any(|a| a == "--resume") {
        return usage_error(
            "this run resumed from a checkpoint, so it cannot be replayed from scratch",
        );
    }
    let stripped = train::strip_side_outputs(&recorded_args);
    let (out, got) = train::dispatch(&stripped)?;
    if out.status != 0 {
        return Ok(out);
    }
    let Some(got) = got else {
        return usage_error("the manifest does not describe a TinyLm training run");
    };

    let mut diffs = String::new();
    let mut check = |name: &str, want: String, have: String| {
        if want != have {
            let _ = writeln!(diffs, "  {name}: recorded {want}, got {have}");
        }
    };
    check("steps", recorded.steps.to_string(), got.steps.to_string());
    check(
        "rollbacks",
        recorded.rollbacks.to_string(),
        got.rollbacks.to_string(),
    );
    check(
        "final train loss bits",
        recorded.final_train_bits.to_string(),
        got.final_train_bits.to_string(),
    );
    check(
        "final validation loss bits",
        format!("{:?}", recorded.final_val_bits),
        format!("{:?}", got.final_val_bits),
    );
    check(
        "parameters",
        format!("{:#x}", recorded.params_fnv),
        format!("{:#x}", got.params_fnv),
    );
    check(
        "shard checksum",
        format!("{:#x}", recorded.shard_checksum),
        format!("{:#x}", got.shard_checksum),
    );
    check(
        "tokenizer fingerprint",
        format!("{:#x}", recorded.tokenizer_fnv),
        format!("{:#x}", got.tokenizer_fnv),
    );
    if diffs.is_empty() {
        ok(format!(
            "replay matches: {} steps, parameters {:#x}\n",
            got.steps, got.params_fnv
        ))
    } else {
        Ok(Output {
            stdout: format!("replay differs from the manifest:\n{diffs}"),
            status: 1,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_lists_every_command() {
        for cmd in [
            "shard build",
            "data dedup",
            "train",
            "generate",
            "check-grad",
            "replay",
            "token decode",
            "shard info",
            "verify",
            "report",
            "estimate",
            "init",
        ] {
            assert!(USAGE.contains(cmd), "usage is missing {cmd}");
        }
    }

    #[test]
    fn equals_form_is_accepted_for_valued_flags() {
        let args: Vec<String> = ["--vocab=512", "in.txt"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (pos, pairs, _) = split_flags(&args, &["--vocab"], &[]).unwrap();
        assert_eq!(pos, vec!["in.txt"]);
        assert_eq!(pairs, vec![("--vocab", "512")]);
    }

    #[test]
    fn a_bare_flag_with_a_value_is_refused() {
        let args: Vec<String> = vec!["--gpu=yes".to_string()];
        assert!(split_flags(&args, &[], &["--gpu"])
            .unwrap_err()
            .contains("takes no value"));
    }

    #[test]
    fn a_near_miss_suggests_the_flag() {
        let args: Vec<String> = vec!["--stepz".to_string(), "5".to_string()];
        let err = split_flags(&args, &["--steps"], &[]).unwrap_err();
        assert!(err.contains("did you mean --steps?"), "{err}");
    }

    #[test]
    fn a_distant_flag_gets_no_suggestion() {
        let args: Vec<String> = vec!["--frobnicate".to_string()];
        let err = split_flags(&args, &["--steps"], &[]).unwrap_err();
        assert!(!err.contains("did you mean"), "{err}");
    }

    #[test]
    fn version_is_reported() {
        let out = run(&["--version".to_string()]).unwrap();
        assert_eq!(out.status, 0);
        assert!(out.stdout.starts_with("tpt-llm "));
    }

    #[test]
    fn unknown_command_is_a_usage_error() {
        let out = run(&["nope".to_string()]).unwrap();
        assert_eq!(out.status, 2);
    }
}
