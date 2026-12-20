//! End-to-end checks of the CLI commands, run through the same entry point as the binary.

use std::fs;
use std::path::{Path, PathBuf};

use tpt_llm::{run, Output};

fn args(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// A fresh, empty directory for one test.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tpt-llm-it-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn corpus(n: usize) -> String {
    (0..n)
        .map(|i| {
            format!(
                "Paragraph {i}: the quick brown fox jumps over the lazy dog, again and again ({}).\n",
                i * i
            )
        })
        .collect()
}

fn ok(out: Output) -> String {
    assert_eq!(out.status, 0, "expected success, got: {}", out.stdout);
    out.stdout
}

/// Writes a corpus and builds a shard from it. Returns the shard path.
fn build_shard(dir: &Path, docs: usize) -> PathBuf {
    let input = dir.join("corpus.txt");
    fs::write(&input, corpus(docs)).unwrap();
    let shard = dir.join("data.tpts");
    ok(run(&args(&[
        "shard",
        "build",
        input.to_str().unwrap(),
        shard.to_str().unwrap(),
        "--vocab",
        "300",
    ]))
    .unwrap());
    shard
}

fn manifest_result(path: &Path) -> serde_json::Value {
    let text = fs::read_to_string(path).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    doc["result"].clone()
}

#[test]
fn shard_build_saves_the_tokenizer_next_to_the_shard() {
    let dir = scratch("tok-default");
    let shard = build_shard(&dir, 10);
    let tok = dir.join("data.tok");
    assert!(fs::read_to_string(&tok).unwrap().starts_with("tpt-bpe"));
    assert!(shard.exists());
}

#[test]
fn zero_steps_and_inapplicable_flags_are_usage_errors() {
    let dir = scratch("usage");
    let shard = build_shard(&dir, 10);
    let s = shard.to_str().unwrap();
    let out = run(&args(&["train", s, "--steps", "0"])).unwrap();
    assert_eq!(out.status, 2);
    assert!(out.stdout.contains("--steps must be at least 1"));

    let out = run(&args(&["train", s, "--heads", "3"])).unwrap();
    assert!(out.stdout.contains("--heads does not apply to --arch mlp"));

    let out = run(&args(&["train", s, "--arch", "mamba", "--hidden", "8"])).unwrap();
    assert!(out
        .stdout
        .contains("--hidden does not apply to --arch mamba"));
}

#[test]
fn corrupted_shard_is_rejected_by_train_and_dedup() {
    let dir = scratch("corrupt");
    let shard = build_shard(&dir, 10);
    let mut bytes = fs::read(&shard).unwrap();
    bytes[tpt_llm_shard::HEADER_LEN] ^= 0x01;
    fs::write(&shard, &bytes).unwrap();
    let s = shard.to_str().unwrap();
    let err = run(&args(&["train", s, "--steps", "1"])).unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
    let err = run(&args(&["data", "dedup", s])).unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
}

#[test]
fn dedup_writes_a_deduplicated_shard_and_shows_removed_documents() {
    let dir = scratch("dedup");
    let input = dir.join("dup.txt");
    let mut text = corpus(8);
    text.push_str(&corpus(8)); // every document appears twice
    fs::write(&input, text).unwrap();
    let shard = dir.join("dup.tpts");
    ok(run(&args(&[
        "shard",
        "build",
        input.to_str().unwrap(),
        shard.to_str().unwrap(),
        "--vocab",
        "300",
    ]))
    .unwrap());
    let out = dir.join("unique.tpts");
    let report = ok(run(&args(&[
        "data",
        "dedup",
        shard.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--show",
        "2",
        "--tokenizer",
        dir.join("dup.tok").to_str().unwrap(),
    ]))
    .unwrap());
    assert!(report.contains("exact dedup keeps 8"), "{report}");
    assert!(
        report.contains("removed doc 8 (exact duplicate)"),
        "{report}"
    );
    let kept = tpt_llm_shard::mmap::MappedShard::open(&out).unwrap();
    assert_eq!(kept.reader().unwrap().num_docs(), 8);
}

#[test]
fn jsonl_input_and_directories_are_read() {
    let dir = scratch("jsonl");
    let docs = dir.join("docs");
    fs::create_dir_all(&docs).unwrap();
    let mut lines = String::new();
    for i in 0..12 {
        lines.push_str(&format!(
            "{{\"id\": {i}, \"text\": \"Record {i} says hello to the lazy dog number {i}.\"}}\n"
        ));
    }
    fs::write(docs.join("part-1.jsonl"), &lines).unwrap();
    let shard = dir.join("jsonl.tpts");
    let report = ok(run(&args(&[
        "shard",
        "build",
        docs.to_str().unwrap(),
        shard.to_str().unwrap(),
        "--format",
        "jsonl",
        "--field",
        "text",
        "--vocab",
        "300",
    ]))
    .unwrap());
    assert!(report.contains("12 docs"), "{report}");
}

#[test]
fn jsonl_missing_field_names_the_line() {
    let dir = scratch("jsonl-bad");
    let input = dir.join("bad.jsonl");
    fs::write(&input, "{\"text\": \"fine\"}\n{\"other\": 1}\n").unwrap();
    let err = run(&args(&[
        "shard",
        "build",
        input.to_str().unwrap(),
        dir.join("x.tpts").to_str().unwrap(),
        "--format",
        "jsonl",
    ]))
    .unwrap_err();
    assert!(err.to_string().contains(":2:"), "{err}");
}

#[test]
fn quickstart_train_generate_replay() {
    let dir = scratch("quickstart");
    let shard = build_shard(&dir, 30);
    let ckpt = dir.join("model.ckpt");
    let manifest = dir.join("run.json");
    let s = shard.to_str().unwrap();
    ok(run(&args(&[
        "train",
        s,
        "--arch",
        "transformer",
        "--dim",
        "16",
        "--hidden",
        "32",
        "--heads",
        "2",
        "--layers",
        "1",
        "--ctx",
        "16",
        "--steps",
        "4",
        "--checkpoint",
        ckpt.to_str().unwrap(),
        "--manifest",
        manifest.to_str().unwrap(),
    ]))
    .unwrap());
    assert!(ckpt.exists());

    let tok = dir.join("data.tok");
    let gen = |seed: &str| {
        ok(run(&args(&[
            "generate",
            ckpt.to_str().unwrap(),
            "--tokenizer",
            tok.to_str().unwrap(),
            "--prompt",
            "the quick",
            "--tokens",
            "8",
            "--seed",
            seed,
        ]))
        .unwrap())
    };
    let first = gen("3");
    assert!(first.starts_with("the quick"), "{first}");
    assert_eq!(first, gen("3"), "same seed must give the same text");

    let replayed = ok(run(&args(&["replay", manifest.to_str().unwrap()])).unwrap());
    assert!(replayed.starts_with("replay matches"), "{replayed}");
}

#[test]
fn resumed_run_matches_an_uninterrupted_run_exactly() {
    let dir = scratch("resume");
    let shard = build_shard(&dir, 30);
    let s = shard.to_str().unwrap();
    let shape = [
        "--arch", "mamba", "--dim", "12", "--state", "4", "--layers", "1", "--ctx", "12",
        "--batch", "2",
    ];
    let mut full = args(&["train", s]);
    full.extend(args(&shape));
    full.extend(args(&[
        "--steps",
        "6",
        "--manifest",
        dir.join("full.json").to_str().unwrap(),
    ]));
    ok(run(&full).unwrap());

    let ckpt = dir.join("half.ckpt");
    let mut first = args(&["train", s]);
    first.extend(args(&shape));
    first.extend(args(&[
        "--steps",
        "3",
        "--checkpoint",
        ckpt.to_str().unwrap(),
        "--checkpoint-every",
        "3",
    ]));
    ok(run(&first).unwrap());

    let mut second = args(&["train", s]);
    second.extend(args(&shape));
    second.extend(args(&[
        "--steps",
        "6",
        "--resume",
        ckpt.to_str().unwrap(),
        "--manifest",
        dir.join("resumed.json").to_str().unwrap(),
    ]));
    let out = ok(run(&second).unwrap());
    assert!(out.contains("resumed from step 3"), "{out}");

    let a = manifest_result(&dir.join("full.json"));
    let b = manifest_result(&dir.join("resumed.json"));
    assert_eq!(
        a["params_fnv"], b["params_fnv"],
        "weights must match bit for bit"
    );
    assert_eq!(a["final_train_loss_bits"], b["final_train_loss_bits"]);
}

#[test]
fn resume_rejects_a_different_shape() {
    let dir = scratch("resume-shape");
    let shard = build_shard(&dir, 20);
    let s = shard.to_str().unwrap();
    let ckpt = dir.join("c.ckpt");
    ok(run(&args(&[
        "train",
        s,
        "--arch",
        "rwkv",
        "--dim",
        "8",
        "--ctx",
        "8",
        "--steps",
        "2",
        "--checkpoint",
        ckpt.to_str().unwrap(),
    ]))
    .unwrap());
    let out = run(&args(&[
        "train",
        s,
        "--arch",
        "rwkv",
        "--dim",
        "10",
        "--steps",
        "4",
        "--resume",
        ckpt.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(out.status, 2);
    assert!(
        out.stdout
            .contains("--dim 10 does not match the checkpoint (8)"),
        "{}",
        out.stdout
    );
}

#[test]
fn replay_detects_a_changed_shard() {
    let dir = scratch("replay-changed");
    let shard = build_shard(&dir, 20);
    let manifest = dir.join("m.json");
    ok(run(&args(&[
        "train",
        shard.to_str().unwrap(),
        "--arch",
        "rwkv",
        "--dim",
        "8",
        "--ctx",
        "8",
        "--steps",
        "2",
        "--manifest",
        manifest.to_str().unwrap(),
    ]))
    .unwrap());
    // Rebuild a different shard at the same path: the replay must notice.
    let other = build_shard(&scratch("replay-changed-other"), 25);
    fs::copy(&other, &shard).unwrap();
    let out = run(&args(&["replay", manifest.to_str().unwrap()])).unwrap();
    assert_eq!(out.status, 1, "{}", out.stdout);
    assert!(out.stdout.contains("shard checksum"), "{}", out.stdout);
}

#[test]
fn config_file_drives_a_run() {
    let dir = scratch("config");
    let shard = build_shard(&dir, 20);
    let config = dir.join("run.toml");
    fs::write(
        &config,
        format!(
            "shard = \"{}\"\narch = \"rwkv\"\ndim = 8\nctx = 8\nsteps = 2\nmetrics = \"{}\"\n",
            shard.display().to_string().replace('\\', "/"),
            dir.join("m.csv").display().to_string().replace('\\', "/")
        ),
    )
    .unwrap();
    ok(run(&args(&["train", "--config", config.to_str().unwrap()])).unwrap());
    let csv = fs::read_to_string(dir.join("m.csv")).unwrap();
    assert!(
        csv.starts_with("step,train_loss,val_loss,lr,grad_norm\n1,"),
        "{csv}"
    );
    assert_eq!(csv.lines().count(), 3, "header plus two steps: {csv}");
    let norm: f32 = csv
        .lines()
        .nth(1)
        .unwrap()
        .rsplit(',')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        norm.is_finite() && norm > 0.0,
        "gradient norm must be a positive number: {csv}"
    );
}

#[test]
fn divergence_rolls_back_and_gives_up_after_the_limit() {
    let dir = scratch("diverge");
    let shard = build_shard(&dir, 20);
    let out = run(&args(&[
        "train",
        shard.to_str().unwrap(),
        "--arch",
        "rwkv",
        "--dim",
        "8",
        "--ctx",
        "8",
        "--steps",
        "30",
        "--lr",
        "1e6",
        "--max-rollbacks",
        "2",
    ]));
    let err = out.expect_err("a learning rate this large must be reported as divergence");
    assert!(err.to_string().contains("diverged"), "{err}");
}

#[test]
fn check_grad_passes_for_every_architecture() {
    for arch in ["transformer", "mamba", "rwkv"] {
        let out = run(&args(&[
            "check-grad",
            "--arch",
            arch,
            "--dim",
            "8",
            "--hidden",
            "16",
            "--heads",
            "2",
            "--state",
            "4",
            "--ctx",
            "6",
            "--samples",
            "60",
        ]))
        .unwrap();
        assert_eq!(out.status, 0, "{arch}: {}", out.stdout);
        assert!(out.stdout.ends_with(": ok\n"), "{arch}: {}", out.stdout);
    }
}

#[test]
fn token_decode_inverts_encode() {
    let dir = scratch("token");
    let model = dir.join("tok.txt");
    let text = dir.join("text.txt");
    fs::write(&text, "the lazy dog sleeps").unwrap();
    ok(run(&args(&[
        "token",
        "train",
        text.to_str().unwrap(),
        model.to_str().unwrap(),
        "--vocab",
        "280",
    ]))
    .unwrap());
    let encoded = ok(run(&args(&[
        "token",
        "encode",
        model.to_str().unwrap(),
        text.to_str().unwrap(),
    ]))
    .unwrap());
    let ids: Vec<&str> = encoded
        .split_once(": ")
        .unwrap()
        .1
        .split_whitespace()
        .collect();
    let decoded = ok(run(&args(&[
        "token",
        "decode",
        model.to_str().unwrap(),
        &ids.join(","),
    ]))
    .unwrap());
    assert_eq!(decoded.trim_end(), "the lazy dog sleeps");
}

#[test]
fn help_prints_usage_with_success() {
    let out = run(&args(&["help"])).unwrap();
    assert_eq!(out.status, 0);
    assert!(out.stdout.contains("tpt-llm generate"));
}

#[test]
fn readme_parameter_count_matches_the_model() {
    // The CLI README documents the parameter count of the benchmark transformer. This
    // fails if the model's parameter count changes, so the documented figure gets updated.
    use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
    let config = LmConfig {
        vocab: 2048,
        dim: 320,
        heads: 4,
        hidden: 1280,
        state: 1,
        layers: 6,
        arch: Arch::Transformer,
    };
    let n = TinyLm::new(config, 1).num_params();
    assert_eq!(n, 8_699_008);
    assert!(
        include_str!("../README.md").contains("8,699,008"),
        "the CLI README must state the parameter count"
    );
}

#[test]
fn example_configs_parse_as_toml_and_name_known_flags() {
    // Every example config must be valid TOML, so a broken example fails CI rather than a user.
    for name in ["transformer", "mamba", "rwkv", "mlp", "transformer-gpu"] {
        let path = format!(
            "{}/../../examples/configs/{name}.toml",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let table: toml::Table = text.parse().unwrap_or_else(|e| panic!("{path}: {e}"));
        assert!(table.contains_key("arch"), "{name} should set arch");
    }
}
