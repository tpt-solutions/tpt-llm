//! Internal no_std runtime abstraction for tpt-llm (replaces tpt-anima).
//!
//! Clock, RNG and byte I/O are traits so the same code runs on a host, in
//! tpt-anima, or on an embedded target. [`SplitMix64`] is a deterministic RNG
//! for reproducible shuffles and simulations.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

/// Monotonic time source.
pub trait Clock {
    /// Nanoseconds since an arbitrary, fixed epoch.
    fn now_nanos(&self) -> u64;
}

/// Pseudo-random number source.
pub trait Rng {
    /// Next 64 random bits.
    fn next_u64(&mut self) -> u64;

    /// Uniform integer in `0..bound`, without modulo bias.
    ///
    /// # Panics
    /// Panics if `bound` is zero.
    fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "bound must be non-zero");
        let bound = bound as u64;
        let limit = u64::MAX - u64::MAX % bound;
        loop {
            let x = self.next_u64();
            if x < limit {
                return (x % bound) as usize;
            }
        }
    }

    /// Uniform `f32` in `[0, 1)` with 24 bits of precision.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1u32 << 24) as f32)
    }
}

/// Byte-level I/O, implemented by files, sockets, or in-memory buffers.
pub trait ByteIo {
    /// Error type for this transport.
    type Error;

    /// Reads into `buf`, returning the number of bytes read (0 at end of input).
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, Self::Error>;

    /// Writes `buf`, returning the number of bytes accepted.
    fn write(&mut self, buf: &[u8]) -> Result<usize, Self::Error>;
}

/// SplitMix64: small, fast, and fully determined by its seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a generator from `seed`. The same seed gives the same stream.
    pub const fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
}

impl Rng for SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_stream() {
        let mut a = SplitMix64::new(7);
        let mut b = SplitMix64::new(7);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn below_stays_in_range() {
        let mut r = SplitMix64::new(1);
        for _ in 0..10_000 {
            assert!(r.below(7) < 7);
        }
    }

    #[test]
    fn next_f32_in_unit_interval() {
        let mut r = SplitMix64::new(2);
        for _ in 0..10_000 {
            let x = r.next_f32();
            assert!((0.0..1.0).contains(&x));
        }
    }
}
