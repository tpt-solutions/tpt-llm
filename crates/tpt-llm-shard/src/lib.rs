//! Flat mmap-able token shard format (header, token array, doc index) for tpt-llm.
//!
//! # Layout (version 1, little-endian)
//!
//! | Offset | Size | Field |
//! |---|---|---|
//! | 0 | 8 | magic `TPTSHARD` |
//! | 8 | 2 | version (`1`) |
//! | 10 | 1 | dtype: `1` = u16 tokens, `2` = u32 tokens |
//! | 11 | 1 | reserved (`0`) |
//! | 12 | 4 | flags (`0`) |
//! | 16 | 8 | `num_tokens` |
//! | 24 | 8 | `num_docs` |
//! | 32 | 8 | `doc_index_offset` (`48 + num_tokens * width`) |
//! | 40 | 8 | checksum: FNV-1a 64 over the token array then the doc index |
//! | 48 | `num_tokens * width` | token array |
//! | `doc_index_offset` | `num_docs * 8` | doc index: exclusive end token of each document |
//!
//! The format is frozen at version 1. Any layout change bumps the version, and
//! readers reject versions they do not know.
#![warn(missing_docs)]
#![deny(unsafe_code)]

use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::Path;

use tpt_llm_core::TokenSlice;

/// File magic.
pub const MAGIC: [u8; 8] = *b"TPTSHARD";
/// Format version written and accepted by this crate.
pub const VERSION: u16 = 1;
/// Size of the fixed header in bytes.
pub const HEADER_LEN: usize = 48;

const CHECKSUM_OFFSET: usize = 40;

/// Storage width of each token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// 16-bit tokens, vocabularies up to 65 536.
    U16,
    /// 32-bit tokens.
    U32,
}

impl Dtype {
    /// Bytes per token.
    pub fn width(self) -> usize {
        match self {
            Dtype::U16 => 2,
            Dtype::U32 => 4,
        }
    }

    fn code(self) -> u8 {
        match self {
            Dtype::U16 => 1,
            Dtype::U32 => 2,
        }
    }

    fn from_code(code: u8) -> Option<Dtype> {
        match code {
            1 => Some(Dtype::U16),
            2 => Some(Dtype::U32),
            _ => None,
        }
    }
}

/// Errors reading or writing a shard.
#[derive(Debug)]
pub enum ShardError {
    /// An I/O operation failed.
    Io(io::Error),
    /// The file does not start with the shard magic.
    BadMagic,
    /// The version field is not one this crate understands.
    UnsupportedVersion(u16),
    /// The dtype code is not known.
    BadDtype(u8),
    /// The byte slice is shorter than the header or the declared contents.
    Truncated,
    /// The header or doc index is internally inconsistent.
    Corrupt(&'static str),
    /// A token does not fit in the chosen dtype.
    TokenTooLarge {
        /// The offending token ID.
        token: u32,
        /// The dtype it failed to fit.
        dtype: Dtype,
    },
    /// The token array is not aligned for zero-copy access.
    Misaligned,
    /// Zero-copy access needs a little-endian host.
    BigEndianHost,
    /// The stored checksum does not match the contents.
    ChecksumMismatch {
        /// Checksum recorded in the header.
        expected: u64,
        /// Checksum computed over the contents.
        found: u64,
    },
    /// Requested document index is past the end of the shard.
    DocOutOfRange(usize),
}

impl fmt::Display for ShardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShardError::Io(e) => write!(f, "I/O error: {e}"),
            ShardError::BadMagic => write!(f, "not a tpt shard (bad magic)"),
            ShardError::UnsupportedVersion(v) => write!(f, "unsupported shard version {v}"),
            ShardError::BadDtype(d) => write!(f, "unknown dtype code {d}"),
            ShardError::Truncated => write!(f, "shard is truncated"),
            ShardError::Corrupt(why) => write!(f, "corrupt shard: {why}"),
            ShardError::TokenTooLarge { token, dtype } => {
                write!(f, "token {token} does not fit in {dtype:?}")
            }
            ShardError::Misaligned => write!(f, "token array is not aligned for zero-copy access"),
            ShardError::BigEndianHost => {
                write!(f, "zero-copy access requires a little-endian host")
            }
            ShardError::ChecksumMismatch { expected, found } => {
                write!(
                    f,
                    "checksum mismatch: header {expected:#x}, computed {found:#x}"
                )
            }
            ShardError::DocOutOfRange(i) => write!(f, "document {i} is out of range"),
        }
    }
}

impl Error for ShardError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            ShardError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for ShardError {
    fn from(e: io::Error) -> Self {
        ShardError::Io(e)
    }
}

/// FNV-1a 64-bit hash. Simple, dependency-free, and stable across releases.
#[derive(Clone, Copy, Debug)]
struct Fnv1a(u64);

impl Fnv1a {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Fnv1a(Self::OFFSET)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn value(self) -> u64 {
        self.0
    }
}

/// Streams documents into a shard. Tokens go to the sink as they arrive, so
/// only the doc index (8 bytes per document) is held in memory.
#[derive(Debug)]
pub struct ShardWriter<W: Write + Seek> {
    inner: W,
    dtype: Dtype,
    num_tokens: u64,
    doc_ends: Vec<u64>,
    hash: Fnv1a,
    scratch: Vec<u8>,
}

impl<W: Write + Seek> ShardWriter<W> {
    /// Starts a shard, reserving the header. The header is rewritten by [`finish`](Self::finish).
    pub fn new(mut inner: W, dtype: Dtype) -> Result<Self, ShardError> {
        inner.seek(SeekFrom::Start(0))?;
        inner.write_all(&[0u8; HEADER_LEN])?;
        Ok(ShardWriter {
            inner,
            dtype,
            num_tokens: 0,
            doc_ends: Vec::new(),
            hash: Fnv1a::new(),
            scratch: Vec::new(),
        })
    }

    /// Appends one document. Fails without writing if any token does not fit the dtype.
    pub fn push_doc(&mut self, tokens: &[u32]) -> Result<(), ShardError> {
        self.scratch.clear();
        for &t in tokens {
            match self.dtype {
                Dtype::U16 => {
                    let narrow = u16::try_from(t).map_err(|_| ShardError::TokenTooLarge {
                        token: t,
                        dtype: self.dtype,
                    })?;
                    self.scratch.extend_from_slice(&narrow.to_le_bytes());
                }
                Dtype::U32 => self.scratch.extend_from_slice(&t.to_le_bytes()),
            }
        }
        self.hash.update(&self.scratch);
        self.inner.write_all(&self.scratch)?;
        self.num_tokens += tokens.len() as u64;
        self.doc_ends.push(self.num_tokens);
        Ok(())
    }

    /// Writes the doc index and header, then returns the underlying writer.
    pub fn finish(mut self) -> Result<W, ShardError> {
        let width = self.dtype.width() as u64;
        let doc_index_offset = HEADER_LEN as u64 + self.num_tokens * width;

        let mut index = Vec::with_capacity(self.doc_ends.len() * 8);
        for end in &self.doc_ends {
            index.extend_from_slice(&end.to_le_bytes());
        }
        self.hash.update(&index);
        self.inner.write_all(&index)?;

        let mut header = [0u8; HEADER_LEN];
        header[0..8].copy_from_slice(&MAGIC);
        header[8..10].copy_from_slice(&VERSION.to_le_bytes());
        header[10] = self.dtype.code();
        header[16..24].copy_from_slice(&self.num_tokens.to_le_bytes());
        header[24..32].copy_from_slice(&(self.doc_ends.len() as u64).to_le_bytes());
        header[32..40].copy_from_slice(&doc_index_offset.to_le_bytes());
        header[CHECKSUM_OFFSET..].copy_from_slice(&self.hash.value().to_le_bytes());

        self.inner.seek(SeekFrom::Start(0))?;
        self.inner.write_all(&header)?;
        self.inner.seek(SeekFrom::End(0))?;
        self.inner.flush()?;
        Ok(self.inner)
    }
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, ShardError> {
    let raw = bytes.get(offset..offset + 8).ok_or(ShardError::Truncated)?;
    let mut buf = [0u8; 8];
    buf.copy_from_slice(raw);
    Ok(u64::from_le_bytes(buf))
}

/// Read-only view of a shard held in memory. Token slices borrow from the
/// underlying bytes, so nothing is copied.
#[derive(Clone, Copy, Debug)]
pub struct ShardReader<'a> {
    bytes: &'a [u8],
    dtype: Dtype,
    num_tokens: u64,
    num_docs: usize,
    doc_index_offset: usize,
}

impl<'a> ShardReader<'a> {
    /// Validates the header and doc index, then returns a reader.
    ///
    /// Only structure is checked here; call [`verify_checksum`](Self::verify_checksum)
    /// to check the contents. Any input returns an error rather than panicking.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, ShardError> {
        if bytes.len() < HEADER_LEN {
            return Err(ShardError::Truncated);
        }
        if bytes[0..8] != MAGIC {
            return Err(ShardError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != VERSION {
            return Err(ShardError::UnsupportedVersion(version));
        }
        let dtype = Dtype::from_code(bytes[10]).ok_or(ShardError::BadDtype(bytes[10]))?;
        let num_tokens = read_u64(bytes, 16)?;
        let num_docs = read_u64(bytes, 24)?;
        let doc_index_offset = read_u64(bytes, 32)?;

        let token_bytes = num_tokens
            .checked_mul(dtype.width() as u64)
            .ok_or(ShardError::Corrupt("token count overflows"))?;
        let expected_index = (HEADER_LEN as u64)
            .checked_add(token_bytes)
            .ok_or(ShardError::Corrupt("token count overflows"))?;
        if doc_index_offset != expected_index {
            return Err(ShardError::Corrupt(
                "doc index offset does not follow token array",
            ));
        }
        let index_bytes = num_docs
            .checked_mul(8)
            .ok_or(ShardError::Corrupt("doc count overflows"))?;
        let total = expected_index
            .checked_add(index_bytes)
            .ok_or(ShardError::Corrupt("doc count overflows"))?;
        if total != bytes.len() as u64 {
            return Err(ShardError::Corrupt("file length does not match header"));
        }
        let num_docs =
            usize::try_from(num_docs).map_err(|_| ShardError::Corrupt("too many docs"))?;
        let doc_index_offset = usize::try_from(doc_index_offset)
            .map_err(|_| ShardError::Corrupt("offset too large"))?;

        if num_docs == 0 && num_tokens != 0 {
            return Err(ShardError::Corrupt("tokens without documents"));
        }
        let mut prev = 0u64;
        for i in 0..num_docs {
            let end = read_u64(bytes, doc_index_offset + i * 8)?;
            if end < prev || end > num_tokens {
                return Err(ShardError::Corrupt("doc index is not monotonic"));
            }
            prev = end;
        }
        if num_docs > 0 && prev != num_tokens {
            return Err(ShardError::Corrupt("doc index does not cover all tokens"));
        }

        Ok(ShardReader {
            bytes,
            dtype,
            num_tokens,
            num_docs,
            doc_index_offset,
        })
    }

    /// Storage width of the tokens.
    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// Total number of tokens.
    pub fn num_tokens(&self) -> u64 {
        self.num_tokens
    }

    /// Number of documents.
    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    /// Token range `[start, end)` of document `index`, in token units.
    fn doc_bounds(&self, index: usize) -> Result<(usize, usize), ShardError> {
        if index >= self.num_docs {
            return Err(ShardError::DocOutOfRange(index));
        }
        let end = read_u64(self.bytes, self.doc_index_offset + index * 8)? as usize;
        let start = if index == 0 {
            0
        } else {
            read_u64(self.bytes, self.doc_index_offset + (index - 1) * 8)? as usize
        };
        Ok((start, end))
    }

    /// Zero-copy slice of document `index`.
    pub fn doc(&self, index: usize) -> Result<TokenSlice<'a>, ShardError> {
        if cfg!(target_endian = "big") {
            return Err(ShardError::BigEndianHost);
        }
        let (start, end) = self.doc_bounds(index)?;
        let width = self.dtype.width();
        let from = HEADER_LEN + start * width;
        let to = HEADER_LEN + end * width;
        let payload = self.bytes.get(from..to).ok_or(ShardError::Truncated)?;
        match self.dtype {
            Dtype::U16 => bytemuck::try_cast_slice::<u8, u16>(payload)
                .map(TokenSlice::U16)
                .map_err(|_| ShardError::Misaligned),
            Dtype::U32 => bytemuck::try_cast_slice::<u8, u32>(payload)
                .map(TokenSlice::U32)
                .map_err(|_| ShardError::Misaligned),
        }
    }

    /// Checks the stored checksum against the token array and doc index.
    pub fn verify_checksum(&self) -> Result<(), ShardError> {
        let expected = read_u64(self.bytes, CHECKSUM_OFFSET)?;
        let mut hash = Fnv1a::new();
        hash.update(&self.bytes[HEADER_LEN..]);
        let found = hash.value();
        if expected == found {
            Ok(())
        } else {
            Err(ShardError::ChecksumMismatch { expected, found })
        }
    }
}

/// Creates a shard file at `path` from documents provided by `docs`.
pub fn write_file<'d, I>(path: impl AsRef<Path>, dtype: Dtype, docs: I) -> Result<(), ShardError>
where
    I: IntoIterator<Item = &'d [u32]>,
{
    let file = File::create(path)?;
    let mut writer = ShardWriter::new(io::BufWriter::new(file), dtype)?;
    for doc in docs {
        writer.push_doc(doc)?;
    }
    writer
        .finish()?
        .into_inner()
        .map_err(|e| e.into_error())?
        .sync_all()?;
    Ok(())
}

/// Memory-mapped shard file.
pub mod mmap {
    use super::{ShardError, ShardReader};
    use memmap2::Mmap;
    use std::fs::File;
    use std::path::Path;

    /// A shard file mapped read-only into memory.
    #[derive(Debug)]
    pub struct MappedShard {
        map: Mmap,
    }

    impl MappedShard {
        /// Maps the shard at `path`.
        pub fn open(path: impl AsRef<Path>) -> Result<Self, ShardError> {
            let file = File::open(path)?;
            // SAFETY: the mapping is read-only. The caller must not truncate or
            // rewrite the file while it is mapped; shards are immutable once
            // written, which is the contract of this format.
            #[allow(unsafe_code)]
            let map = unsafe { Mmap::map(&file)? };
            Ok(MappedShard { map })
        }

        /// Validated reader over the mapped bytes.
        pub fn reader(&self) -> Result<ShardReader<'_>, ShardError> {
            ShardReader::from_bytes(&self.map)
        }
    }
}

pub use mmap::MappedShard;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn docs() -> Vec<Vec<u32>> {
        vec![vec![1, 2, 3], vec![], vec![40_000, 7], vec![9]]
    }

    fn build(dtype: Dtype, docs: &[Vec<u32>]) -> Vec<u8> {
        let mut w = ShardWriter::new(Cursor::new(Vec::new()), dtype).unwrap();
        for d in docs {
            w.push_doc(d).unwrap();
        }
        w.finish().unwrap().into_inner()
    }

    #[test]
    fn roundtrip_u32() {
        let bytes = build(Dtype::U32, &docs());
        let r = ShardReader::from_bytes(&bytes).unwrap();
        r.verify_checksum().unwrap();
        assert_eq!(r.num_docs(), 4);
        assert_eq!(r.num_tokens(), 6);
        for (i, d) in docs().iter().enumerate() {
            let got: Vec<u32> = r.doc(i).unwrap().iter().collect();
            assert_eq!(&got, d);
        }
    }

    #[test]
    fn roundtrip_u16_and_overflow_rejected() {
        let small = vec![vec![1u32, 65_535], vec![0]];
        let bytes = build(Dtype::U16, &small);
        let r = ShardReader::from_bytes(&bytes).unwrap();
        assert_eq!(r.dtype(), Dtype::U16);
        assert_eq!(
            r.doc(0).unwrap().iter().collect::<Vec<_>>(),
            vec![1, 65_535]
        );

        let mut w = ShardWriter::new(Cursor::new(Vec::new()), Dtype::U16).unwrap();
        let err = w.push_doc(&[65_536]).unwrap_err();
        assert!(matches!(
            err,
            ShardError::TokenTooLarge { token: 65_536, .. }
        ));
    }

    #[test]
    fn checksum_detects_corruption() {
        let mut bytes = build(Dtype::U32, &docs());
        bytes[HEADER_LEN] ^= 0x01;
        let r = ShardReader::from_bytes(&bytes).unwrap();
        assert!(matches!(
            r.verify_checksum(),
            Err(ShardError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn rejects_bad_header() {
        let good = build(Dtype::U32, &docs());
        let mut bad = good.clone();
        bad[0] = b'X';
        assert!(matches!(
            ShardReader::from_bytes(&bad),
            Err(ShardError::BadMagic)
        ));
        let mut bad = good.clone();
        bad[8] = 9;
        assert!(matches!(
            ShardReader::from_bytes(&bad),
            Err(ShardError::UnsupportedVersion(9))
        ));
        assert!(matches!(
            ShardReader::from_bytes(&good[..HEADER_LEN - 1]),
            Err(ShardError::Truncated)
        ));
        assert!(ShardReader::from_bytes(&good[..good.len() - 1]).is_err());
    }

    #[test]
    fn doc_out_of_range() {
        let bytes = build(Dtype::U32, &docs());
        let r = ShardReader::from_bytes(&bytes).unwrap();
        assert!(matches!(r.doc(4), Err(ShardError::DocOutOfRange(4))));
    }

    /// Deterministic mutation fuzz of the header and doc index. Every input must
    /// either parse and read without panicking, or return an error.
    #[test]
    fn fuzz_header_and_index_never_panic() {
        let base = build(Dtype::U32, &docs());
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let mut bytes = base.clone();
            let flips = 1 + (next() % 4) as usize;
            for _ in 0..flips {
                let pos = (next() as usize) % bytes.len().min(HEADER_LEN + 64);
                bytes[pos] = next() as u8;
            }
            if next() % 4 == 0 {
                let keep = (next() as usize) % (bytes.len() + 1);
                bytes.truncate(keep);
            }
            if let Ok(r) = ShardReader::from_bytes(&bytes) {
                let _ = r.verify_checksum();
                for i in 0..r.num_docs() + 1 {
                    let _ = r.doc(i);
                }
            }
        }
    }

    #[test]
    fn random_bytes_and_whole_file_mutations_never_panic() {
        // Stable-toolchain counterpart of the cargo-fuzz target in fuzz/. Covers arbitrary
        // byte strings (some begin with the magic so they pass the first check) and
        // mutations anywhere in a valid file, not only the header.
        let mut state = 0x0bad_c0de_dead_beefu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let valid = build(Dtype::U16, &docs());
        for round in 0..30_000 {
            let bytes: Vec<u8> = if round % 2 == 0 {
                let len = (next() % 256) as usize;
                let mut b: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                if round % 4 == 0 && b.len() >= 8 {
                    b[..8].copy_from_slice(b"TPTSHARD");
                }
                b
            } else {
                let mut b = valid.clone();
                for _ in 0..1 + (next() % 6) as usize {
                    let pos = (next() as usize) % b.len();
                    b[pos] ^= next() as u8 | 1;
                }
                b
            };
            if let Ok(r) = ShardReader::from_bytes(&bytes) {
                let _ = r.verify_checksum();
                for i in 0..r.num_docs() + 1 {
                    let _ = r.doc(i);
                }
            }
        }
    }
}
