//! A saved tokenizer, BPE or Unigram, loaded by the format tag on its first line.

use tpt_llm_token::{Bpe, Unigram};

/// A tokenizer loaded from a model file written by `token train` or `shard build --tokenizer`.
pub enum Tokenizer {
    /// Byte-pair encoding.
    Bpe(Bpe),
    /// Unigram (SentencePiece-style).
    Unigram(Unigram),
}

impl Tokenizer {
    /// Reads a model file, detecting its kind from the header.
    pub fn load(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        if text.starts_with("tpt-bpe") {
            Bpe::from_text(&text)
                .map(Tokenizer::Bpe)
                .map_err(|e| format!("{path}: bad model: {e:?}"))
        } else if text.starts_with("tpt-unigram") {
            Unigram::from_text(&text)
                .map(Tokenizer::Unigram)
                .map_err(|e| format!("{path}: bad model: {e:?}"))
        } else {
            Err(format!("{path}: unrecognized tokenizer model file"))
        }
    }

    /// Token IDs for `text`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Tokenizer::Bpe(t) => t.encode(text),
            Tokenizer::Unigram(t) => t.encode(text),
        }
    }

    /// Text for `ids`. Unknown IDs are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        match self {
            Tokenizer::Bpe(t) => t.decode(ids),
            Tokenizer::Unigram(t) => t.decode(ids),
        }
    }
}
