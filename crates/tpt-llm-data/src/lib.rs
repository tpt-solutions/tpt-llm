//! Zero-copy pretraining data pipeline for tpt-llm.
//!
//! - [`ShuffledDocs`]: a [`ZeroCopyStream`] over a shard that yields documents
//!   in a seeded random order, borrowing each one from the mapped file.
//! - [`dedup_exact`]: removes byte-identical documents.
//! - [`dedup_minhash`]: removes near-duplicates by MinHash signatures and LSH
//!   banding, with an estimated-Jaccard threshold.
//!
//! The MinHash path is scalar. SIMD via tpt-math is not wired yet.
#![warn(missing_docs)]
#![forbid(unsafe_code)]

use std::collections::HashMap;

use tpt_llm_core::{TokenBatch, ZeroCopyStream};
use tpt_llm_rt::{Rng, SplitMix64};
use tpt_llm_shard::{ShardError, ShardReader};

/// Streams the documents of a shard in a seeded random order.
#[derive(Debug)]
pub struct ShuffledDocs<'a> {
    reader: ShardReader<'a>,
    order: Vec<usize>,
    pos: usize,
}

impl<'a> ShuffledDocs<'a> {
    /// Builds a Fisher-Yates permutation of the document indices from `seed`.
    /// The same seed and shard always give the same order.
    pub fn new(reader: ShardReader<'a>, seed: u64) -> Self {
        let mut order: Vec<usize> = (0..reader.num_docs()).collect();
        let mut rng = SplitMix64::new(seed);
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        ShuffledDocs {
            reader,
            order,
            pos: 0,
        }
    }
}

impl ZeroCopyStream for ShuffledDocs<'_> {
    fn next_batch(&mut self) -> Option<TokenBatch<'_>> {
        let doc_index = *self.order.get(self.pos)?;
        self.pos += 1;
        // The shard was validated when the reader was built, so a failure here
        // means the mapping changed underneath us. End the stream rather than panic.
        let tokens = self.reader.doc(doc_index).ok()?;
        Some(TokenBatch { tokens, doc_index })
    }
}

/// Returns a keep-mask: `true` for the first occurrence of each distinct
/// document, `false` for later byte-identical copies.
///
/// Documents are bucketed by a 64-bit hash, and each candidate is compared in
/// full, so a hash collision never drops a distinct document.
pub fn dedup_exact(reader: &ShardReader<'_>) -> Result<Vec<bool>, ShardError> {
    // Documents are compared in the shard, not copied: memory is one bucket entry per
    // distinct document, not the whole corpus.
    let mut buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut keep = vec![true; reader.num_docs()];
    for (i, slot) in keep.iter_mut().enumerate() {
        let doc = reader.doc(i)?;
        let bucket = buckets.entry(hash_tokens(doc.iter())).or_default();
        let mut duplicate = false;
        for &j in bucket.iter() {
            if reader.doc(j)?.iter().eq(doc.iter()) {
                duplicate = true;
                break;
            }
        }
        if duplicate {
            *slot = false;
        } else {
            bucket.push(i);
        }
    }
    Ok(keep)
}

/// Parameters for MinHash/LSH near-duplicate detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinHashConfig {
    /// Shingle length in tokens.
    pub shingle: usize,
    /// Number of hash functions in each signature. Must be divisible by `bands`.
    pub num_hashes: usize,
    /// LSH bands. Rows per band is `num_hashes / bands`.
    pub bands: usize,
    /// Estimated Jaccard similarity at or above which a document is a duplicate.
    pub threshold: f32,
    /// Seed for the hash-function coefficients.
    pub seed: u64,
}

impl Default for MinHashConfig {
    fn default() -> Self {
        MinHashConfig {
            shingle: 5,
            num_hashes: 128,
            bands: 16,
            threshold: 0.8,
            seed: 0,
        }
    }
}

/// Mersenne prime 2^61 - 1, the modulus for the universal hash family.
const MERSENNE: u64 = (1 << 61) - 1;

fn mulmod(a: u64, b: u64) -> u64 {
    let p = u128::from(a) * u128::from(b);
    let lo = (p as u64) & MERSENNE;
    let hi = (p >> 61) as u64;
    // lo, hi < 2^61, so the sum is below 2 * MERSENNE + 2: at most two subtractions.
    let mut s = lo + hi;
    if s >= MERSENNE {
        s -= MERSENNE;
    }
    if s >= MERSENNE {
        s -= MERSENNE;
    }
    s
}

fn hash_tokens(tokens: impl Iterator<Item = u32>) -> u64 {
    // FNV-1a over the little-endian token bytes.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Greedy near-duplicate removal. Returns a keep-mask in document order: the
/// first document of each near-duplicate cluster is kept.
///
/// A candidate is compared only against kept documents that share at least one
/// LSH band, so the cost scales with the number of candidates, not with all pairs.
pub fn dedup_minhash(
    reader: &ShardReader<'_>,
    cfg: MinHashConfig,
) -> Result<Vec<bool>, ShardError> {
    assert!(
        cfg.bands > 0 && cfg.num_hashes % cfg.bands == 0,
        "bands must divide num_hashes"
    );
    let rows = cfg.num_hashes / cfg.bands;

    let mut rng = SplitMix64::new(cfg.seed);
    let coeffs: Vec<(u64, u64)> = (0..cfg.num_hashes)
        .map(|_| {
            (
                1 + rng.next_u64() % (MERSENNE - 1),
                rng.next_u64() % MERSENNE,
            )
        })
        .collect();

    let mut keep = vec![true; reader.num_docs()];
    // Kept documents' signatures, stored flat as the low 32 bits of each slot: half the memory
    // of full values. A false agreement needs two different values to match in 32 bits, which
    // is about 2^-32 per slot. `offset[i]` is where document i's signature starts.
    let mut stored: Vec<u32> = Vec::new();
    let mut offset = vec![usize::MAX; reader.num_docs()];
    let mut bands: Vec<HashMap<u64, Vec<usize>>> = vec![HashMap::new(); cfg.bands];

    for i in 0..reader.num_docs() {
        let doc: Vec<u32> = reader.doc(i)?.iter().collect();
        let sig = signature(&doc, cfg.shingle, &coeffs);

        let mut candidates: Vec<usize> = Vec::new();
        for (b, table) in bands.iter().enumerate() {
            let key = band_key(&sig[b * rows..(b + 1) * rows], b);
            if let Some(list) = table.get(&key) {
                candidates.extend(list.iter().copied());
            }
        }
        candidates.sort_unstable();
        candidates.dedup();

        let sig32: Vec<u32> = sig.iter().map(|&h| h as u32).collect();
        let duplicate = candidates.iter().any(|&j| {
            keep[j]
                && estimated_jaccard(&sig32, &stored[offset[j]..offset[j] + cfg.num_hashes])
                    >= cfg.threshold
        });

        if duplicate {
            keep[i] = false;
        } else {
            for (b, table) in bands.iter_mut().enumerate() {
                let key = band_key(&sig[b * rows..(b + 1) * rows], b);
                table.entry(key).or_default().push(i);
            }
            offset[i] = stored.len();
            stored.extend_from_slice(&sig32);
        }
    }
    Ok(keep)
}

/// MinHash signature: for each hash function, the minimum hash over all shingles.
/// A document shorter than `shingle` tokens is treated as one shingle.
fn signature(doc: &[u32], shingle: usize, coeffs: &[(u64, u64)]) -> Vec<u64> {
    let mut sig = vec![u64::MAX; coeffs.len()];
    let windows: Vec<&[u32]> = if doc.len() < shingle {
        vec![doc]
    } else {
        doc.windows(shingle).collect()
    };
    for w in windows {
        let x = hash_tokens(w.iter().copied()) % MERSENNE;
        for (slot, &(a, b)) in sig.iter_mut().zip(coeffs) {
            let h = (mulmod(a, x) + b) % MERSENNE;
            if h < *slot {
                *slot = h;
            }
        }
    }
    sig
}

/// Hash of one LSH band, salted with its index so equal rows in different bands differ.
fn band_key(rows: &[u64], band: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ band as u64;
    for r in rows {
        for b in r.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Fraction of signature slots that agree: an unbiased estimate of Jaccard similarity.
fn estimated_jaccard(a: &[u32], b: &[u32]) -> f32 {
    let same = a.iter().zip(b).filter(|(x, y)| x == y).count();
    same as f32 / a.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use tpt_llm_shard::{Dtype, ShardWriter};

    fn shard_of(docs: &[Vec<u32>]) -> Vec<u8> {
        let mut w = ShardWriter::new(Cursor::new(Vec::new()), Dtype::U32).unwrap();
        for d in docs {
            w.push_doc(d).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    fn text_doc(seed: u32, len: u32) -> Vec<u32> {
        (0..len).map(|i| (seed * 7919 + i * 31) % 5000).collect()
    }

    #[test]
    fn shuffle_is_a_permutation_and_deterministic() {
        let docs: Vec<Vec<u32>> = (0..50).map(|i| text_doc(i, 10)).collect();
        let bytes = shard_of(&docs);
        let reader = ShardReader::from_bytes(&bytes).unwrap();

        let collect = |seed| {
            let mut s = ShuffledDocs::new(reader, seed);
            let mut seen = Vec::new();
            while let Some(b) = s.next_batch() {
                seen.push(b.doc_index);
            }
            seen
        };
        let a = collect(9);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..50).collect::<Vec<_>>());
        assert_eq!(a, collect(9));
        assert_ne!(a, collect(10));
    }

    #[test]
    fn exact_dedup_keeps_first_copy_only() {
        let docs = vec![vec![1, 2, 3], vec![4], vec![1, 2, 3], vec![1, 2], vec![4]];
        let bytes = shard_of(&docs);
        let reader = ShardReader::from_bytes(&bytes).unwrap();
        assert_eq!(
            dedup_exact(&reader).unwrap(),
            vec![true, true, false, true, false]
        );
    }

    #[test]
    fn minhash_drops_near_duplicates_only() {
        let base = text_doc(1, 200);
        let mut near = base.clone();
        near[100] = 4999; // one token changed: very high Jaccard
        let distinct = text_doc(77, 200);
        let docs = vec![base, distinct, near];
        let bytes = shard_of(&docs);
        let reader = ShardReader::from_bytes(&bytes).unwrap();
        let keep = dedup_minhash(&reader, MinHashConfig::default()).unwrap();
        assert_eq!(keep, vec![true, true, false]);
    }

    #[test]
    fn minhash_keeps_unrelated_documents() {
        let docs: Vec<Vec<u32>> = (0..30).map(|i| text_doc(i * 13 + 5, 120)).collect();
        let bytes = shard_of(&docs);
        let reader = ShardReader::from_bytes(&bytes).unwrap();
        let keep = dedup_minhash(&reader, MinHashConfig::default()).unwrap();
        assert!(keep.iter().all(|&k| k), "unrelated docs should all be kept");
    }

    #[test]
    fn mulmod_matches_u128_reference() {
        let vals = [0u64, 1, 2, MERSENNE - 1, 123_456_789, 987_654_321_987];
        for &a in &vals {
            for &b in &vals {
                let want = ((u128::from(a) * u128::from(b)) % u128::from(MERSENNE)) as u64;
                assert_eq!(mulmod(a % MERSENNE, b % MERSENNE), want);
            }
        }
    }
}
