# tpt-llm-rt

Internal `no_std` runtime abstraction for [tpt-llm](../../README.md). It defines the clock, random-number and byte-I/O traits the rest of the workspace depends on, so the same code can run on a host, inside the tpt-anima runtime, or on an embedded target.

Part of the tpt-llm workspace. Status: early. Marked internal: the API may change without notice while the workspace is pre-release.

## What it provides

- **`Clock`**: a source of time.
- **`Rng`**: a random-number generator trait.
- **`ByteIo`**: byte-level reading and writing.
- **`SplitMix64`**: a deterministic `Rng` (`SplitMix64::new(seed)`). It drives reproducible shuffles in `tpt-llm-data` and reproducible initialisation in `tpt-llm-model`.

## Usage

```rust
use tpt_llm_rt::{Rng, SplitMix64};

let mut rng = SplitMix64::new(42);
let x = rng.below(10);   // same seed, same sequence
```

## Why a separate crate

The workspace started with the tpt-anima runtime in mind. tpt-anima was audited and found not to be `no_std` and not a tensor runtime, so no adapter was added for it. This crate is the working runtime layer; tpt-anima stays an adapter target.

## Features

None. The crate is `no_std` and has no dependencies.

## Related crates

- [tpt-llm-core](../tpt-llm-core/README.md): the traits built on top of these.
- [tpt-llm-data](../tpt-llm-data/README.md): uses `SplitMix64` for shuffling.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
