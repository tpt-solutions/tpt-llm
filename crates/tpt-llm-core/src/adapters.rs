//! Adapter traits for the tpt-solutions ecosystem crates.
//!
//! These define the seams only. Implementations for tpt-gpu, tpt-crucible,
//! tpt-tessera and tpt-archon are not written yet: none of those crates is
//! published on crates.io, so there is nothing to depend on. A CPU
//! implementation of [`MatmulBackend`] lives in `tpt-llm-model`.

/// Error reported by a backend adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendError {
    /// The backend does not implement the requested operation.
    Unsupported,
    /// Operand sizes do not match the requested dimensions.
    ShapeMismatch,
    /// Backend-specific failure.
    Device,
}

/// Dense f32 matrix multiply: `out[m x n] = a[m x k] * b[k x n]`, row-major.
/// Target for tpt-gpu (hardware execution).
pub trait MatmulBackend {
    /// Writes the product into `out`.
    fn matmul(
        &mut self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError>;
}

/// Compiles a serialized architecture graph into backend instructions.
/// Target for tpt-crucible (FPGA, photonic and other non-GPU hardware).
pub trait GraphCompiler {
    /// Lowers `graph` and returns an opaque program handle.
    fn compile(&mut self, graph: &[u8]) -> Result<u64, BackendError>;
}

/// Peer-to-peer messaging between nodes. Target for tpt-tessera.
pub trait PeerNetwork {
    /// Sends `payload` to peer `to`.
    fn send(&mut self, to: usize, payload: &[u8]) -> Result<(), BackendError>;
    /// Copies the next pending message into `buf`, returning `(sender, length)`.
    fn recv(&mut self, buf: &mut [u8]) -> Result<Option<(usize, usize)>, BackendError>;
}

/// Content-addressed, proof-carrying storage. Target for tpt-archon.
pub trait ProofStore {
    /// Stores `value` under `key`.
    fn put(&mut self, key: &[u8], value: &[u8]) -> Result<(), BackendError>;
    /// Copies the value for `key` into `buf`, returning its length if found.
    fn get(&self, key: &[u8], buf: &mut [u8]) -> Result<Option<usize>, BackendError>;
}
