//! Using tpt-llm as a library: train a tiny transformer on a short text, then sample from it.
//!
//! Run from this directory: `cargo run --release`

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
use tpt_llm_opt::AdamW;

/// Byte-level vocabulary: every byte is its own token.
const VOCAB: usize = 256;

fn main() {
    let text = "the quick brown fox jumps over the lazy dog. ".repeat(3);
    let ids: Vec<usize> = text.bytes().take(64).map(usize::from).collect();
    let (input, target) = (&ids[..ids.len() - 1], &ids[1..]);

    let config = LmConfig {
        vocab: VOCAB,
        dim: 32,
        heads: 4,
        hidden: 64,
        state: 1,
        layers: 2,
        arch: Arch::Transformer,
    };
    let mut model = TinyLm::new(config, 7);
    let mut opt = AdamW::new(0.01, 0.0);

    let mut loss = f32::NAN;
    for step in 0..300 {
        loss = model.train_step(&mut opt, input, target);
        if step % 100 == 0 {
            println!("step {step:>3}: loss {loss:.4}");
        }
    }
    println!("final loss {loss:.4}");

    // Greedy continuation: repeatedly append the most likely next byte.
    let mut seq: Vec<usize> = b"the quick".iter().map(|&b| usize::from(b)).collect();
    for _ in 0..30 {
        let logits = model.logits(&seq);
        let last = &logits[(seq.len() - 1) * VOCAB..];
        let next = last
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
        seq.push(next);
    }
    let out: String = seq.iter().map(|&b| b as u8 as char).collect();
    println!("{out}");
}
