//! Throughput of BPE and Unigram encoding on synthetic text.
//!
//! Run with: `cargo run --release -p tpt-llm-token --example bench`

use std::time::Instant;

use tpt_llm_core::StreamingTokenizer;
use tpt_llm_token::{Bpe, Unigram};

fn synthetic_text(words: usize) -> String {
    // A small Zipf-like vocabulary so merges have something to learn.
    let vocab = [
        "the", "model", "trains", "on", "tokens", "and", "shards", "of", "text", "fast",
    ];
    let mut state = 12345u64;
    let mut out = String::new();
    for i in 0..words {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let idx = ((state >> 33) as usize % vocab.len()).min((state >> 40) as usize % vocab.len());
        out.push_str(vocab[idx]);
        out.push(if i % 12 == 11 { '\n' } else { ' ' });
    }
    out
}

fn report(name: &str, bytes: usize, tokens: usize, secs: f64) {
    println!(
        "{name:>10}: {:>8.1} MB/s, {:>6.2} bytes/token, {tokens} tokens",
        bytes as f64 / secs / 1e6,
        bytes as f64 / tokens as f64
    );
}

fn main() {
    let text = synthetic_text(400_000);
    let lines: Vec<&str> = text.lines().collect();

    let t = Instant::now();
    let bpe = Bpe::train(&lines, 1000);
    println!(
        "BPE training: {:.2?} for vocab {}",
        t.elapsed(),
        bpe.vocab_size()
    );

    let t = Instant::now();
    let mut tokens = 0usize;
    bpe.encode_stream(&text, &mut |_| tokens += 1);
    report("bpe", text.len(), tokens, t.elapsed().as_secs_f64());

    let t = Instant::now();
    let uni = Unigram::train(&lines[..lines.len().min(2_000)], 500, 12, true, 3);
    println!(
        "Unigram training: {:.2?} for vocab {}",
        t.elapsed(),
        uni.vocab_size()
    );

    let t = Instant::now();
    let mut tokens = 0usize;
    uni.encode_stream(&text, &mut |_| tokens += 1);
    report("unigram", text.len(), tokens, t.elapsed().as_secs_f64());
}
