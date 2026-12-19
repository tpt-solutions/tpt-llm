//! Streaming tokenizers (BPE, Unigram, SentencePiece) for tpt-llm.
//!
//! Both tokenizers split input into words (each word starts at an ASCII
//! whitespace byte) and encode one word at a time, emitting IDs through a
//! sink. Working memory is therefore bounded by the longest word, not by the
//! input length.
//!
//! Byte fallback: IDs `0..256` are always the single bytes, so every byte
//! string can be encoded and decoded losslessly.
//!
//! Formal proofs (tpt-telos) of the byte-fallback and context-window
//! invariants are not written yet.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

use alloc::borrow::ToOwned;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Reverse;

use tpt_llm_core::StreamingTokenizer;

/// Number of byte-fallback tokens (IDs `0..BYTE_TOKENS` are single bytes).
pub const BYTE_TOKENS: usize = 256;

/// SentencePiece's word-boundary marker, U+2581 LOWER ONE EIGHTH BLOCK.
pub const SP_SPACE: &str = "\u{2581}";

/// Errors while loading a tokenizer model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelError {
    /// The model bytes ended in the middle of a field.
    Truncated,
    /// A protobuf field used a wire type this loader does not support.
    BadWireType,
    /// A piece string was not valid UTF-8.
    InvalidUtf8,
    /// The model contained no usable pieces.
    NoPieces,
    /// A text model file could not be parsed.
    Malformed,
}

/// Calls `f` once per word. A word starts at each ASCII whitespace byte
/// (which stays attached to the word it begins); the first word may have no
/// leading whitespace.
fn for_each_word(text: &[u8], mut f: impl FnMut(&[u8])) {
    if text.is_empty() {
        return;
    }
    let mut start = 0;
    for i in 1..text.len() {
        if text[i].is_ascii_whitespace() {
            f(&text[start..i]);
            start = i;
        }
    }
    f(&text[start..]);
}

/// Byte-pair-encoding tokenizer with byte fallback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bpe {
    /// Bytes for each token ID.
    token_bytes: Vec<Vec<u8>>,
    /// Adjacent pair -> merged ID. Lower merged ID means earlier merge, so higher priority.
    merges: BTreeMap<(u32, u32), u32>,
}

impl Bpe {
    /// Learns merges from `corpus` until the vocabulary reaches `vocab_size`
    /// or no adjacent pair occurs more than once.
    ///
    /// Merges never cross word boundaries. Ties between equally frequent
    /// pairs go to the smallest pair, so training is deterministic.
    pub fn train(corpus: &[&str], vocab_size: usize) -> Bpe {
        let mut words: BTreeMap<Vec<u32>, u64> = BTreeMap::new();
        for text in corpus {
            for_each_word(text.as_bytes(), |w| {
                let key: Vec<u32> = w.iter().map(|&b| u32::from(b)).collect();
                *words.entry(key).or_insert(0) += 1;
            });
        }

        let mut token_bytes: Vec<Vec<u8>> =
            (0..BYTE_TOKENS).map(|b| alloc::vec![b as u8]).collect();
        let mut merges = BTreeMap::new();

        while token_bytes.len() < vocab_size {
            let mut pairs: BTreeMap<(u32, u32), u64> = BTreeMap::new();
            for (w, &count) in &words {
                for p in w.windows(2) {
                    *pairs.entry((p[0], p[1])).or_insert(0) += count;
                }
            }
            let best = pairs
                .into_iter()
                .filter(|&(_, c)| c > 1)
                .max_by_key(|&(p, c)| (c, Reverse(p)))
                .map(|(p, _)| p);
            let Some(pair) = best else { break };

            let new_id = token_bytes.len() as u32;
            let mut bytes = token_bytes[pair.0 as usize].clone();
            bytes.extend_from_slice(&token_bytes[pair.1 as usize]);
            token_bytes.push(bytes);
            merges.insert(pair, new_id);

            let mut merged: BTreeMap<Vec<u32>, u64> = BTreeMap::new();
            for (w, count) in words {
                *merged.entry(apply_merge(&w, pair, new_id)).or_insert(0) += count;
            }
            words = merged;
        }

        Bpe {
            token_bytes,
            merges,
        }
    }

    /// Encodes one word by repeatedly applying the highest-priority merge.
    fn encode_word(&self, word: &[u8], sink: &mut dyn FnMut(u32)) {
        let mut ids: Vec<u32> = word.iter().map(|&b| u32::from(b)).collect();
        loop {
            let best = ids
                .windows(2)
                .filter_map(|p| self.merges.get(&(p[0], p[1])).map(|&m| (m, (p[0], p[1]))))
                .min();
            let Some((merged, pair)) = best else { break };
            ids = apply_merge(&ids, pair, merged);
        }
        for id in ids {
            sink(id);
        }
    }

    /// Decodes token IDs back to text. Unknown IDs are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.token_bytes.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Encodes `text` into a new vector. Prefer [`StreamingTokenizer::encode_stream`].
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_stream(text, &mut |id| out.push(id));
        out
    }
}

impl StreamingTokenizer for Bpe {
    fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    fn encode_stream(&self, text: &str, sink: &mut dyn FnMut(u32)) {
        for_each_word(text.as_bytes(), |w| self.encode_word(w, &mut *sink));
    }
}

/// Replaces each adjacent `pair` in `word` with `new_id`, left to right.
fn apply_merge(word: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(word.len());
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && (word[i], word[i + 1]) == pair {
            out.push(new_id);
            i += 2;
        } else {
            out.push(word[i]);
            i += 1;
        }
    }
    out
}

/// Unigram language-model tokenizer: Viterbi segmentation over scored pieces.
///
/// Pieces can be supplied directly or loaded from a SentencePiece model.
#[derive(Clone, Debug, PartialEq)]
pub struct Unigram {
    /// Piece bytes and log-probability score, indexed by token ID.
    pieces: Vec<(Vec<u8>, f32)>,
    /// Piece bytes -> token ID.
    index: BTreeMap<Vec<u8>, u32>,
    /// Longest piece, in bytes. Bounds the Viterbi lookahead.
    max_piece_len: usize,
    /// True when words are marked with [`SP_SPACE`] instead of a leading space.
    sentencepiece: bool,
}

impl Unigram {
    /// Builds a tokenizer from `(piece, score)` pairs. Single-byte pieces are
    /// added where missing, scored below every given piece, so every byte
    /// string stays encodable.
    pub fn new(pieces: Vec<(Vec<u8>, f32)>, sentencepiece: bool) -> Self {
        let mut pieces = pieces;
        let min_score = pieces.iter().map(|p| p.1).fold(0.0f32, f32::min);
        let mut index = BTreeMap::new();
        for (id, (bytes, _)) in pieces.iter().enumerate() {
            index.entry(bytes.clone()).or_insert(id as u32);
        }
        for b in 0..=255u8 {
            if !index.contains_key(&[b][..]) {
                let id = pieces.len() as u32;
                pieces.push((alloc::vec![b], min_score - 10.0));
                index.insert(alloc::vec![b], id);
            }
        }
        let max_piece_len = pieces.iter().map(|p| p.0.len()).max().unwrap_or(1);
        Unigram {
            pieces,
            index,
            max_piece_len,
            sentencepiece,
        }
    }

    /// Loads a SentencePiece `ModelProto` (the `.model` file). Keeps NORMAL and
    /// USER_DEFINED pieces and converts BYTE pieces (`<0xXX>`) to byte-fallback
    /// tokens. Other piece types (UNKNOWN, CONTROL, UNUSED) are skipped.
    pub fn from_sentencepiece_model(model: &[u8]) -> Result<Self, ModelError> {
        // SentencePieceType enum values.
        const NORMAL: u64 = 1;
        const USER_DEFINED: u64 = 4;
        const BYTE: u64 = 6;

        let mut pieces = Vec::new();
        let mut pos = 0;
        while pos < model.len() {
            let (field, wt) = read_key(model, &mut pos)?;
            if field == 1 && wt == 2 {
                let body = read_len_delimited(model, &mut pos)?;
                let (piece, score, kind) = parse_sentencepiece(body)?;
                match kind {
                    NORMAL | USER_DEFINED => pieces.push((piece.into_bytes(), score)),
                    BYTE => {
                        if let Some(b) = parse_byte_piece(&piece) {
                            pieces.push((alloc::vec![b], score));
                        }
                    }
                    _ => {}
                }
            } else {
                skip_field(model, &mut pos, wt)?;
            }
        }
        if pieces.is_empty() {
            return Err(ModelError::NoPieces);
        }
        Ok(Unigram::new(pieces, true))
    }

    /// Viterbi segmentation of one word into the highest-scoring piece sequence.
    fn encode_word(&self, word: &[u8], sink: &mut dyn FnMut(u32)) {
        let n = word.len();
        let mut best = alloc::vec![f32::NEG_INFINITY; n + 1];
        let mut back = alloc::vec![(0usize, 0u32); n + 1];
        best[0] = 0.0;
        for end in 1..=n {
            let lowest = end.saturating_sub(self.max_piece_len);
            for start in lowest..end {
                if let Some(&id) = self.index.get(&word[start..end]) {
                    let cand = best[start] + self.pieces[id as usize].1;
                    if cand > best[end] {
                        best[end] = cand;
                        back[end] = (start, id);
                    }
                }
            }
        }
        // Single-byte pieces always exist, so every end position is reachable.
        let mut ids = Vec::new();
        let mut at = n;
        while at > 0 {
            let (start, id) = back[at];
            ids.push(id);
            at = start;
        }
        for &id in ids.iter().rev() {
            sink(id);
        }
    }

    /// Decodes token IDs to text. With SentencePiece markers, `SP_SPACE` becomes a
    /// space and the leading marker is dropped. Unknown IDs are skipped.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some((b, _)) = self.pieces.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if self.sentencepiece {
            let replaced = text.replace(SP_SPACE, " ");
            let trimmed = replaced.strip_prefix(' ').map(ToOwned::to_owned);
            trimmed.unwrap_or(replaced)
        } else {
            text
        }
    }

    /// Encodes `text` into a new vector. Prefer [`StreamingTokenizer::encode_stream`].
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_stream(text, &mut |id| out.push(id));
        out
    }
}

/// Converts a raw pre-token to the form the tokenizer encodes: in SentencePiece mode the
/// leading space becomes [`SP_SPACE`].
fn word_form(w: &[u8], sentencepiece: bool) -> Vec<u8> {
    if !sentencepiece {
        return w.to_vec();
    }
    let mut out = Vec::with_capacity(w.len() + 2);
    out.extend_from_slice(SP_SPACE.as_bytes());
    if w.first() == Some(&b' ') {
        out.extend_from_slice(&w[1..]);
    } else {
        out.extend_from_slice(w);
    }
    out
}

impl Unigram {
    /// Viterbi segmentation of `word` into token IDs.
    fn segment(&self, word: &[u8]) -> Vec<u32> {
        let mut ids = Vec::new();
        self.encode_word(word, &mut |id| ids.push(id));
        ids
    }

    /// Learns a Unigram vocabulary from `corpus` by hard EM. `vocab_size` is the number
    /// of learned pieces; the 256 byte-fallback tokens are added on top.
    ///
    /// Seeds with the most frequent substrings up to `max_piece_len` bytes. Each
    /// iteration segments every word with the current scores (E-step), then sets each
    /// piece's score to the log of its usage share (M-step). Pieces that are rarely used
    /// are pruned to reach `vocab_size`. Single-byte pieces are never pruned, so byte
    /// fallback is kept.
    pub fn train(
        corpus: &[&str],
        vocab_size: usize,
        max_piece_len: usize,
        sentencepiece: bool,
        iterations: usize,
    ) -> Unigram {
        let max_len = max_piece_len.max(1);
        let mut words: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for text in corpus {
            for_each_word(text.as_bytes(), |w| {
                *words.entry(word_form(w, sentencepiece)).or_insert(0) += 1;
            });
        }

        // Seed: every substring up to max_len, weighted by occurrences.
        let mut seed: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for (w, &c) in &words {
            for start in 0..w.len() {
                let end_max = (start + max_len).min(w.len());
                for end in start + 1..=end_max {
                    *seed.entry(w[start..end].to_vec()).or_insert(0) += c;
                }
            }
        }
        let mut ranked: Vec<(Vec<u8>, u64)> = seed.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate((vocab_size * 4).max(BYTE_TOKENS));

        // Initial scores: log relative frequency of each seed piece.
        let total: u64 = ranked.iter().map(|p| p.1).sum::<u64>().max(1);
        let mut pieces: Vec<(Vec<u8>, f32)> = ranked
            .iter()
            .map(|(bytes, c)| (bytes.clone(), libm::logf(*c as f32 / total as f32)))
            .collect();
        let mut model = Unigram::new(pieces.clone(), sentencepiece);

        for _ in 0..iterations {
            // E-step: count how often each piece is used by the best segmentation.
            let mut usage = alloc::vec![0u64; model.pieces.len()];
            for (w, &c) in &words {
                for id in model.segment(w) {
                    usage[id as usize] += c;
                }
            }
            // M-step: keep used pieces (and all single bytes), scored by usage share.
            let used_total: u64 = usage.iter().sum::<u64>().max(1);
            let mut next: Vec<(Vec<u8>, f32, u64)> = model
                .pieces
                .iter()
                .enumerate()
                .filter(|(id, (bytes, _))| usage[*id] > 0 || bytes.len() == 1)
                .map(|(id, (bytes, _))| {
                    let u = usage[id].max(1);
                    (
                        bytes.clone(),
                        libm::logf(u as f32 / used_total as f32),
                        usage[id],
                    )
                })
                .collect();
            // Prune the least-used multi-byte pieces down to the target size.
            // `vocab_size` counts learned (multi-byte) pieces; byte fallback is extra.
            let learned = next.iter().filter(|p| p.0.len() > 1).count();
            if learned > vocab_size {
                next.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
                let mut excess = learned - vocab_size;
                next.retain(|(bytes, _, _)| {
                    if excess > 0 && bytes.len() > 1 {
                        excess -= 1;
                        false
                    } else {
                        true
                    }
                });
            }
            pieces = next.into_iter().map(|(b, s, _)| (b, s)).collect();
            model = Unigram::new(pieces.clone(), sentencepiece);
        }
        model
    }
}

impl StreamingTokenizer for Unigram {
    fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    fn encode_stream(&self, text: &str, sink: &mut dyn FnMut(u32)) {
        let marker = SP_SPACE.as_bytes();
        let mut buf = Vec::new();
        for_each_word(text.as_bytes(), |w| {
            if !self.sentencepiece {
                self.encode_word(w, &mut *sink);
                return;
            }
            // SentencePiece: each word carries its boundary marker in place of the space.
            buf.clear();
            if w.first() == Some(&b' ') {
                buf.extend_from_slice(marker);
                buf.extend_from_slice(&w[1..]);
            } else {
                buf.extend_from_slice(marker);
                buf.extend_from_slice(w);
            }
            self.encode_word(&buf, &mut *sink);
        });
    }
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(char::from(b"0123456789abcdef"[usize::from(b >> 4)]));
        out.push(char::from(b"0123456789abcdef"[usize::from(b & 0xF)]));
    }
    out
}

fn from_hex(s: &str) -> Result<Vec<u8>, ModelError> {
    if s.len() % 2 != 0 || !s.is_ascii() {
        return Err(ModelError::Malformed);
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|_| ModelError::Malformed))
        .collect()
}

impl Bpe {
    /// Serializes to a line-based text format: a header, then one `left right` pair per
    /// merge in the order learned.
    pub fn to_text(&self) -> String {
        let mut by_id: Vec<((u32, u32), u32)> =
            self.merges.iter().map(|(&p, &id)| (p, id)).collect();
        by_id.sort_by_key(|&(_, id)| id);
        let mut out = String::from("tpt-bpe v1\n");
        for ((a, b), _) in by_id {
            out.push_str(&alloc::format!("{a} {b}\n"));
        }
        out
    }

    /// Parses the output of [`Bpe::to_text`].
    pub fn from_text(text: &str) -> Result<Bpe, ModelError> {
        let mut lines = text.lines();
        if lines.next() != Some("tpt-bpe v1") {
            return Err(ModelError::Malformed);
        }
        let mut token_bytes: Vec<Vec<u8>> =
            (0..BYTE_TOKENS).map(|b| alloc::vec![b as u8]).collect();
        let mut merges = BTreeMap::new();
        for line in lines {
            let mut parts = line.split_whitespace();
            let a: u32 = parts
                .next()
                .and_then(|t| t.parse().ok())
                .ok_or(ModelError::Malformed)?;
            let b: u32 = parts
                .next()
                .and_then(|t| t.parse().ok())
                .ok_or(ModelError::Malformed)?;
            let (ta, tb) = (
                token_bytes
                    .get(a as usize)
                    .ok_or(ModelError::Malformed)?
                    .clone(),
                token_bytes
                    .get(b as usize)
                    .ok_or(ModelError::Malformed)?
                    .clone(),
            );
            let id = token_bytes.len() as u32;
            let mut joined = ta;
            joined.extend_from_slice(&tb);
            token_bytes.push(joined);
            merges.insert((a, b), id);
        }
        Ok(Bpe {
            token_bytes,
            merges,
        })
    }
}

impl Unigram {
    /// Serializes to text: a header with the SentencePiece flag, then one `score-bits hex-bytes`
    /// line per piece. Scores are stored as f32 bit patterns, so the round trip is exact.
    pub fn to_text(&self) -> String {
        let mode = if self.sentencepiece { "sp" } else { "raw" };
        let mut out = alloc::format!("tpt-unigram v1 {mode}\n");
        for (bytes, score) in &self.pieces {
            out.push_str(&alloc::format!(
                "{:08x} {}\n",
                score.to_bits(),
                to_hex(bytes)
            ));
        }
        out
    }

    /// Parses the output of [`Unigram::to_text`].
    pub fn from_text(text: &str) -> Result<Unigram, ModelError> {
        let mut lines = text.lines();
        let header = lines.next().ok_or(ModelError::Malformed)?;
        let sentencepiece = match header {
            "tpt-unigram v1 sp" => true,
            "tpt-unigram v1 raw" => false,
            _ => return Err(ModelError::Malformed),
        };
        let mut pieces = Vec::new();
        for line in lines {
            let mut parts = line.split_whitespace();
            let bits = u32::from_str_radix(parts.next().ok_or(ModelError::Malformed)?, 16)
                .map_err(|_| ModelError::Malformed)?;
            let bytes = from_hex(parts.next().unwrap_or(""))?;
            pieces.push((bytes, f32::from_bits(bits)));
        }
        if pieces.is_empty() {
            return Err(ModelError::NoPieces);
        }
        Ok(Unigram::new(pieces, sentencepiece))
    }
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, ModelError> {
    let mut value = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *buf.get(*pos).ok_or(ModelError::Truncated)?;
        *pos += 1;
        if shift >= 64 {
            return Err(ModelError::BadWireType);
        }
        value |= u64::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
        shift += 7;
    }
}

fn read_key(buf: &[u8], pos: &mut usize) -> Result<(u64, u8), ModelError> {
    let key = read_varint(buf, pos)?;
    Ok((key >> 3, (key & 0x7) as u8))
}

fn read_len_delimited<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8], ModelError> {
    let len = read_varint(buf, pos)? as usize;
    let end = pos.checked_add(len).ok_or(ModelError::Truncated)?;
    let body = buf.get(*pos..end).ok_or(ModelError::Truncated)?;
    *pos = end;
    Ok(body)
}

fn skip_field(buf: &[u8], pos: &mut usize, wire_type: u8) -> Result<(), ModelError> {
    match wire_type {
        0 => {
            read_varint(buf, pos)?;
        }
        1 => *pos = pos.checked_add(8).ok_or(ModelError::Truncated)?,
        2 => {
            read_len_delimited(buf, pos)?;
        }
        5 => *pos = pos.checked_add(4).ok_or(ModelError::Truncated)?,
        _ => return Err(ModelError::BadWireType),
    }
    if *pos > buf.len() {
        return Err(ModelError::Truncated);
    }
    Ok(())
}

/// Reads a SentencePiece message: piece (1), score (2, fixed32), type (3, enum).
fn parse_sentencepiece(body: &[u8]) -> Result<(String, f32, u64), ModelError> {
    let mut pos = 0;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut kind = 1u64; // NORMAL is the protobuf default.
    while pos < body.len() {
        let (field, wt) = read_key(body, &mut pos)?;
        match (field, wt) {
            (1, 2) => {
                let raw = read_len_delimited(body, &mut pos)?;
                piece = core::str::from_utf8(raw)
                    .map_err(|_| ModelError::InvalidUtf8)?
                    .to_owned();
            }
            (2, 5) => {
                let raw = body.get(pos..pos + 4).ok_or(ModelError::Truncated)?;
                score = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                pos += 4;
            }
            (3, 0) => kind = read_varint(body, &mut pos)?,
            _ => skip_field(body, &mut pos, wt)?,
        }
    }
    Ok((piece, score, kind))
}

/// Parses a `<0xXX>` byte piece name into its byte value.
fn parse_byte_piece(name: &str) -> Option<u8> {
    let hex = name.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random strings, including multi-byte UTF-8.
    fn random_texts(seed: u64, count: usize) -> Vec<String> {
        let alphabet: [&str; 8] = ["a", "b", " ", "\n", "é", "漢", "x", "\t"];
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        (0..count)
            .map(|_| {
                let len = next() % 40;
                (0..len)
                    .map(|_| alphabet[next() % alphabet.len()])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn bpe_learns_frequent_pair() {
        let bpe = Bpe::train(&["low low low lower lowest"], 260);
        assert!(bpe.vocab_size() > BYTE_TOKENS);
        let ids = bpe.encode("low");
        assert!(
            ids.len() < 3,
            "expected merges to shorten 'low', got {ids:?}"
        );
    }

    #[test]
    fn bpe_roundtrips_arbitrary_text() {
        let bpe = Bpe::train(&["the quick brown fox jumps over the lazy dog"], 300);
        for text in random_texts(42, 500) {
            assert_eq!(bpe.decode(&bpe.encode(&text)), text);
        }
    }

    #[test]
    fn byte_fallback_with_no_merges() {
        let bpe = Bpe::train(&[], 0);
        let text = "héllo";
        let ids = bpe.encode(text);
        assert_eq!(ids.len(), text.len());
        assert!(ids.iter().all(|&id| (id as usize) < BYTE_TOKENS));
        assert_eq!(bpe.decode(&ids), text);
    }

    #[test]
    fn streaming_matches_batch() {
        let bpe = Bpe::train(&["a b c ab bc abc"], 280);
        let text = "abc cab  bca";
        let mut streamed = Vec::new();
        bpe.encode_stream(text, &mut |id| streamed.push(id));
        assert_eq!(streamed, bpe.encode(text));
    }

    #[test]
    fn unigram_viterbi_prefers_high_score_pieces() {
        let uni = Unigram::new(
            alloc::vec![
                (b"ab".to_vec(), -1.0),
                (b"a".to_vec(), -5.0),
                (b"b".to_vec(), -5.0),
            ],
            false,
        );
        let ids = uni.encode("ab");
        assert_eq!(ids.len(), 1);
        assert_eq!(uni.decode(&ids), "ab");
    }

    #[test]
    fn unigram_roundtrips_with_byte_fallback() {
        let uni = Unigram::new(alloc::vec![(b"the".to_vec(), -1.0)], false);
        for text in random_texts(7, 300) {
            assert_eq!(uni.decode(&uni.encode(&text)), text);
        }
    }

    #[test]
    fn unigram_training_learns_frequent_words() {
        let corpus = ["low lower lowest low low lower", "low lower low lowest"];
        let model = Unigram::train(&corpus, 24, 6, true, 4);
        assert!(
            model.vocab_size() <= 24 + BYTE_TOKENS,
            "vocab {}",
            model.vocab_size()
        );
        let text = "low lower lowest";
        let ids = model.encode(text);
        assert!(
            ids.len() < text.len(),
            "learned pieces should shorten the text: {ids:?}"
        );
        assert_eq!(model.decode(&ids), text);
    }

    #[test]
    fn unigram_training_keeps_byte_fallback() {
        let model = Unigram::train(&["abc abc abc"], 8, 3, false, 2);
        let text = "zé?";
        assert_eq!(model.decode(&model.encode(text)), text);
    }

    #[test]
    fn sentencepiece_markers_roundtrip() {
        let uni = Unigram::new(
            alloc::vec![
                (SP_SPACE.as_bytes().to_vec(), -1.0),
                (b"hi".to_vec(), -1.0),
                (b"there".to_vec(), -1.0),
            ],
            true,
        );
        let ids = uni.encode("hi there");
        assert_eq!(uni.decode(&ids), "hi there");
    }

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn sp_piece(piece: &str, score: f32, kind: u64) -> Vec<u8> {
        let mut body = Vec::new();
        push_varint(&mut body, (1 << 3) | 2);
        push_varint(&mut body, piece.len() as u64);
        body.extend_from_slice(piece.as_bytes());
        push_varint(&mut body, (2 << 3) | 5);
        body.extend_from_slice(&score.to_le_bytes());
        push_varint(&mut body, 3 << 3);
        push_varint(&mut body, kind);
        let mut out = Vec::new();
        push_varint(&mut out, (1 << 3) | 2);
        push_varint(&mut out, body.len() as u64);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn loads_sentencepiece_model() {
        let mut model = Vec::new();
        model.extend(sp_piece("<unk>", 0.0, 2));
        model.extend(sp_piece(SP_SPACE, -2.0, 1));
        model.extend(sp_piece("hi", -1.5, 1));
        model.extend(sp_piece("<0x21>", 0.0, 6));
        // Trailing ModelProto field we do not use (trainer_spec, field 2).
        push_varint(&mut model, (2 << 3) | 2);
        push_varint(&mut model, 2);
        model.extend_from_slice(&[0xAA, 0xBB]);

        let uni = Unigram::from_sentencepiece_model(&model).expect("valid model");
        let ids = uni.encode("hi!");
        assert_eq!(uni.decode(&ids), "hi!");
        assert_eq!(uni.decode(&uni.encode("hi")), "hi");
    }

    #[test]
    fn bpe_text_roundtrip() {
        let bpe = Bpe::train(&["the cat sat on the mat the cat"], 300);
        let restored = Bpe::from_text(&bpe.to_text()).expect("parses");
        assert_eq!(restored, bpe);
        assert_eq!(restored.encode("the cat"), bpe.encode("the cat"));
    }

    #[test]
    fn unigram_text_roundtrip() {
        let model = Unigram::train(&["low lower lowest low"], 16, 6, true, 3);
        let restored = Unigram::from_text(&model.to_text()).expect("parses");
        assert_eq!(restored, model);
        assert_eq!(restored.encode("lower"), model.encode("lower"));
    }

    #[test]
    fn text_models_reject_garbage() {
        assert_eq!(Bpe::from_text("nope"), Err(ModelError::Malformed));
        assert_eq!(
            Bpe::from_text("tpt-bpe v1\n999 1\n"),
            Err(ModelError::Malformed)
        );
        assert_eq!(
            Unigram::from_text("tpt-unigram v1 raw\nzz 00\n"),
            Err(ModelError::Malformed)
        );
    }

    #[test]
    fn rejects_truncated_model() {
        let mut model = sp_piece("hi", -1.0, 1);
        model.pop();
        assert_eq!(
            Unigram::from_sentencepiece_model(&model),
            Err(ModelError::Truncated)
        );
        assert_eq!(
            Unigram::from_sentencepiece_model(&[]),
            Err(ModelError::NoPieces)
        );
    }
}
