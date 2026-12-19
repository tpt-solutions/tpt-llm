//! Core no_std traits (Tensor, Module, Optimizer) for tpt-llm.
//!
//! Shapes are carried in the type system: a [`Matrix<T, R, C>`] has its
//! dimensions as const generics, and a [`Module<Input, Output>`] only accepts
//! the input shape it was written for. Mismatched shapes fail to compile.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod adapters;

/// Rank-2 tensor whose dimensions are part of its type.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix<T, const ROWS: usize, const COLS: usize>(pub [[T; COLS]; ROWS]);

impl<T: Copy + Default, const ROWS: usize, const COLS: usize> Matrix<T, ROWS, COLS> {
    /// A matrix filled with `T::default()`.
    pub fn zeros() -> Self {
        Matrix([[T::default(); COLS]; ROWS])
    }
}

impl<T: Copy, const ROWS: usize, const COLS: usize> Matrix<T, ROWS, COLS> {
    /// Element at `(row, col)`. Bounds are checked by the array indexing.
    pub fn get(&self, row: usize, col: usize) -> T {
        self.0[row][col]
    }
}

/// Anything with a statically known two-dimensional shape.
pub trait Tensor {
    /// Element type.
    type Elem: Copy;
    /// Number of rows, known at compile time.
    const ROWS: usize;
    /// Number of columns, known at compile time.
    const COLS: usize;
}

impl<T: Copy, const ROWS: usize, const COLS: usize> Tensor for Matrix<T, ROWS, COLS> {
    type Elem = T;
    const ROWS: usize = ROWS;
    const COLS: usize = COLS;
}

/// A layer that maps one statically shaped tensor to another.
pub trait Module<Input, Output> {
    /// Applies the layer.
    fn forward(&self, input: &Input) -> Output;
}

/// A parameter update rule. `Parameters` is typically `[f32]` for flat
/// parameter groups or `Matrix<f32, R, C>` for shape-aware rules.
pub trait Optimizer<Parameters: ?Sized> {
    /// Applies one update of `grads` to `params`.
    fn step(&mut self, params: &mut Parameters, grads: &Parameters);
}

/// A borrowed run of token IDs, in the storage width of its shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenSlice<'a> {
    /// 16-bit token IDs (vocabularies up to 65 536).
    U16(&'a [u16]),
    /// 32-bit token IDs.
    U32(&'a [u32]),
}

impl TokenSlice<'_> {
    /// Number of tokens.
    pub fn len(&self) -> usize {
        match self {
            TokenSlice::U16(s) => s.len(),
            TokenSlice::U32(s) => s.len(),
        }
    }

    /// True when there are no tokens.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Token at `index`, widened to `u32`.
    pub fn get(&self, index: usize) -> Option<u32> {
        match self {
            TokenSlice::U16(s) => s.get(index).map(|&t| u32::from(t)),
            TokenSlice::U32(s) => s.get(index).copied(),
        }
    }

    /// Iterates the tokens, widened to `u32`.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len()).filter_map(move |i| self.get(i))
    }
}

/// One zero-copy batch handed out by a [`ZeroCopyStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenBatch<'a> {
    /// Tokens borrowed directly from the underlying storage (usually mmap).
    pub tokens: TokenSlice<'a>,
    /// Index of the source document within its shard.
    pub doc_index: usize,
}

/// A source of token batches that borrows from its own storage, so no batch
/// is copied on the way to the training loop.
pub trait ZeroCopyStream {
    /// Next batch, or `None` at end of stream. The batch borrows `self`, so
    /// it must be dropped before the next call.
    fn next_batch(&mut self) -> Option<TokenBatch<'_>>;
}

/// A tokenizer that emits IDs incrementally instead of building a Vec.
pub trait StreamingTokenizer {
    /// Number of distinct token IDs, including byte-fallback tokens.
    fn vocab_size(&self) -> usize;

    /// Encodes `text`, passing each token ID to `sink` as it is produced.
    fn encode_stream(&self, text: &str, sink: &mut dyn FnMut(u32));
}

/// Errors from collective operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveError {
    /// Fewer live ranks than the quorum requires.
    QuorumLost,
    /// Buffers passed to a collective disagree in length.
    LengthMismatch,
}

/// Rank membership and collective operations for data-parallel training.
pub trait DistributedContext {
    /// This node's rank.
    fn rank(&self) -> usize;
    /// Total number of ranks, including ones that have dropped out.
    fn world_size(&self) -> usize;
    /// Sums `buf` across live ranks in place.
    fn all_reduce_sum(&mut self, buf: &mut [f32]) -> Result<(), CollectiveError>;
}
