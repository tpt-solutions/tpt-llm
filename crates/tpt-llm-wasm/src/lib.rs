//! The tpt-llm training and sampling path as a WebAssembly module, for the browser playground in
//! `playground/`.
//!
//! The model is a character-level transformer: its vocabulary is the distinct characters of the
//! training text, so no tokenizer is needed. Training and sampling run on the CPU tape from
//! `tpt-llm-grad`, and the module has no imports.
//!
//! The exported functions form a small C ABI. JavaScript copies bytes in with [`alloc`], calls
//! the function, and reads text results back through [`out_ptr`] and [`out_len`]. Pointers
//! returned by [`out_ptr`] are valid until the next call that writes output.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};
use tpt_llm_opt::AdamW;

/// Model width. Small enough to train in a browser tab.
pub const DIM: usize = 32;
/// Attention heads. Must divide [`DIM`].
pub const HEADS: usize = 2;
/// Transformer blocks.
pub const LAYERS: usize = 2;
/// Context length in characters, which is also the training window.
pub const CTX: usize = 32;
/// AdamW learning rate.
pub const LR: f32 = 3e-3;

/// One trained model and the text it was trained on.
struct Playground {
    /// Character for each token ID, sorted.
    chars: Vec<char>,
    /// Token ID for each character.
    ids: BTreeMap<char, usize>,
    /// The training text as token IDs.
    text: Vec<usize>,
    model: TinyLm,
    opt: AdamW,
    /// xorshift32 state for window and sampling choices. Never zero.
    rng: u32,
    steps: u32,
}

thread_local! {
    static STATE: RefCell<Option<Playground>> = const { RefCell::new(None) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

impl Playground {
    fn new(text: &str, seed: u32) -> Result<Self, String> {
        let chars: Vec<char> = text
            .chars()
            .collect::<BTreeSet<char>>()
            .into_iter()
            .collect();
        if chars.len() < 2 {
            return Err("the text needs at least two different characters".into());
        }
        let ids: BTreeMap<char, usize> = chars.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let seq: Vec<usize> = text.chars().map(|c| ids[&c]).collect();
        if seq.len() <= CTX {
            return Err(format!(
                "the text needs more than {CTX} characters (it has {})",
                seq.len()
            ));
        }
        let config = LmConfig {
            vocab: chars.len(),
            dim: DIM,
            heads: HEADS,
            hidden: 4 * DIM,
            state: 4,
            layers: LAYERS,
            arch: Arch::Transformer,
        };
        let model = TinyLm::new(config, seed);
        Ok(Playground {
            chars,
            ids,
            text: seq,
            model,
            opt: AdamW::new(LR, 0.0),
            rng: seed.max(1),
            steps: 0,
        })
    }

    /// xorshift32.
    fn next_rand(&mut self) -> u32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        x
    }

    /// Runs `steps` optimiser steps on random windows of the text. Returns the loss of the last.
    fn train(&mut self, steps: u32) -> f32 {
        let mut last = f32::NAN;
        for _ in 0..steps {
            let span = self.text.len() - CTX;
            let start = self.next_rand() as usize % span;
            let ids = &self.text[start..start + CTX];
            let targets = &self.text[start + 1..start + CTX + 1];
            last = self.model.train_step(&mut self.opt, ids, targets);
            self.steps += 1;
        }
        last
    }

    /// Picks a token from `logits`: the largest when `temperature` is zero, otherwise a sample
    /// from the softmax of the logits divided by `temperature`.
    fn pick(&mut self, logits: &[f32], temperature: f32) -> usize {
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
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = logits
            .iter()
            .map(|&l| ((l - max) / temperature).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        let mut threshold = (self.next_rand() as f32 / u32::MAX as f32) * total;
        for (i, w) in weights.iter().enumerate() {
            threshold -= w;
            if threshold <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    /// Continues `prompt` by `count` characters. Every prompt character must be in the
    /// vocabulary. An empty prompt starts from the first character of the training text.
    fn generate(&mut self, prompt: &str, count: usize, temperature: f32) -> Result<String, String> {
        let mut seq: Vec<usize> = Vec::new();
        for c in prompt.chars() {
            match self.ids.get(&c) {
                Some(&id) => seq.push(id),
                None => return Err(format!("the prompt has {c:?}, which the model never saw")),
            }
        }
        if seq.is_empty() {
            seq.push(self.text[0]);
        }
        let vocab = self.chars.len();
        for _ in 0..count {
            let window = &seq[seq.len().saturating_sub(CTX)..];
            let logits = self.model.logits(window);
            let last = &logits[(window.len() - 1) * vocab..window.len() * vocab];
            let next = self.pick(last, temperature);
            seq.push(next);
        }
        Ok(seq.iter().map(|&id| self.chars[id]).collect())
    }
}

fn set_output(bytes: &[u8]) {
    OUTPUT.with(|o| {
        let mut out = o.borrow_mut();
        out.clear();
        out.extend_from_slice(bytes);
    });
}

/// Allocates `len` bytes in the module's memory and returns the address. Free with [`free_buf`].
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let mut buf = vec![0u8; len];
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr
}

/// Frees a buffer from [`alloc`].
///
/// # Safety
/// `ptr` and `len` must be exactly what [`alloc`] returned and gave, and the buffer must not
/// have been freed.
#[no_mangle]
pub unsafe extern "C" fn free_buf(ptr: *mut u8, len: usize) {
    // SAFETY: the caller guarantees the buffer came from `alloc(len)`, which has capacity `len`.
    drop(unsafe { Vec::from_raw_parts(ptr, len, len) });
}

/// Builds a model on the UTF-8 text at `text_ptr`. Returns 0 on success. On failure returns -1
/// and leaves the reason in the output buffer.
///
/// # Safety
/// `text_ptr` must point to `text_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn init(text_ptr: *const u8, text_len: usize, seed: u32) -> i32 {
    // SAFETY: the caller guarantees `text_len` readable bytes at `text_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(text_ptr, text_len) };
    let built = std::str::from_utf8(bytes)
        .map_err(|_| "the text is not valid UTF-8".to_string())
        .and_then(|text| Playground::new(text, seed));
    match built {
        Ok(playground) => {
            STATE.with(|s| *s.borrow_mut() = Some(playground));
            set_output(b"");
            0
        }
        Err(message) => {
            set_output(message.as_bytes());
            -1
        }
    }
}

/// Runs `steps` training steps and returns the loss of the last one, or NaN before [`init`].
#[no_mangle]
pub extern "C" fn train(steps: u32) -> f32 {
    STATE.with(|s| match s.borrow_mut().as_mut() {
        Some(p) => p.train(steps),
        None => f32::NAN,
    })
}

/// Training steps taken since [`init`].
#[no_mangle]
pub extern "C" fn steps_done() -> u32 {
    STATE.with(|s| s.borrow().as_ref().map_or(0, |p| p.steps))
}

/// Number of distinct characters in the model's vocabulary.
#[no_mangle]
pub extern "C" fn vocab_size() -> u32 {
    STATE.with(|s| s.borrow().as_ref().map_or(0, |p| p.chars.len() as u32))
}

/// Generates `count` characters after the prompt at `prompt_ptr`, with the given temperature.
/// The prompt and the continuation go to the output buffer. Returns 0 on success, or -1 with the
/// reason in the output buffer.
///
/// # Safety
/// `prompt_ptr` must point to `prompt_len` readable bytes of UTF-8.
#[no_mangle]
pub unsafe extern "C" fn generate(
    prompt_ptr: *const u8,
    prompt_len: usize,
    count: u32,
    temperature: f32,
) -> i32 {
    // SAFETY: the caller guarantees `prompt_len` readable bytes at `prompt_ptr`.
    let bytes = unsafe { std::slice::from_raw_parts(prompt_ptr, prompt_len) };
    let Ok(prompt) = std::str::from_utf8(bytes) else {
        set_output(b"the prompt is not valid UTF-8");
        return -1;
    };
    let result = STATE.with(|s| match s.borrow_mut().as_mut() {
        Some(p) => p.generate(prompt, count as usize, temperature),
        None => Err("call init first".to_string()),
    });
    match result {
        Ok(text) => {
            set_output(text.as_bytes());
            0
        }
        Err(message) => {
            set_output(message.as_bytes());
            -1
        }
    }
}

/// Address of the output buffer. Valid until the next call that writes output.
#[no_mangle]
pub extern "C" fn out_ptr() -> *const u8 {
    OUTPUT.with(|o| o.borrow().as_ptr())
}

/// Length of the output buffer in bytes.
#[no_mangle]
pub extern "C" fn out_len() -> usize {
    OUTPUT.with(|o| o.borrow().len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_text() -> String {
        "the quick brown fox jumps over the lazy dog. ".repeat(12)
    }

    #[test]
    fn training_lowers_the_loss() {
        let mut p = Playground::new(&sample_text(), 7).unwrap();
        let first = p.train(1);
        let later = p.train(150);
        assert!(first.is_finite() && later.is_finite());
        assert!(later < first, "loss did not fall: {first} -> {later}");
        assert_eq!(p.steps, 151);
    }

    #[test]
    fn samples_use_only_the_training_characters() {
        let text = sample_text();
        let mut p = Playground::new(&text, 3).unwrap();
        p.train(20);
        let out = p.generate("the ", 60, 0.8).unwrap();
        assert!(out.starts_with("the "));
        assert_eq!(out.chars().count(), 64);
        assert!(out.chars().all(|c| text.contains(c)));
    }

    #[test]
    fn greedy_sampling_is_deterministic() {
        let mut p = Playground::new(&sample_text(), 5).unwrap();
        p.train(30);
        let a = p.generate("qu", 30, 0.0).unwrap();
        let b = p.generate("qu", 30, 0.0).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn unknown_prompt_characters_are_refused() {
        let mut p = Playground::new(&sample_text(), 5).unwrap();
        assert!(p.generate("Z", 5, 0.5).is_err());
    }

    #[test]
    fn short_or_flat_text_is_refused() {
        assert!(Playground::new("aaaaaa", 1).is_err());
        assert!(Playground::new("ab", 1).is_err());
    }
}
