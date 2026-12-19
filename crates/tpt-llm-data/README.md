# tpt-llm-data

Zero-copy pretraining data pipeline for [tpt-llm](../../README.md). It streams documents out of a mapped token shard in a seeded random order and removes duplicates, exact or near.

Part of the tpt-llm workspace. Status: early, not yet published to crates.io.

## What it provides

- **`ShuffledDocs`**: a `ZeroCopyStream` over a `ShardReader`. Each document is borrowed from the mapped file, not copied. `ShuffledDocs::new(reader, seed)` fixes the order, so the same seed reproduces the same shuffle.
- **`dedup_exact`**: removes byte-identical documents. Returns one flag per document.
- **`dedup_minhash`** with **`MinHashConfig`**: removes near-duplicates using MinHash signatures and LSH banding, against an estimated-Jaccard threshold.

## Usage

Shards come from `tpt-llm-shard`. Depend on this crate by path:

```toml
[dependencies]
tpt-llm-data = { path = "../tpt-llm-data" }
tpt-llm-shard = { path = "../tpt-llm-shard" }
```

Build the stream from a reader, then deduplicate the shard:

```rust
use tpt_llm_data::{dedup_exact, ShuffledDocs};
use tpt_llm_shard::ShardReader;

// `bytes` is the contents of a shard file, e.g. from `MappedShard::open` or `std::fs::read`.
let reader = ShardReader::from_bytes(&bytes)?;
let keep = dedup_exact(&reader)?;   // one flag per document
let docs = ShuffledDocs::new(reader, 42);
```

The `tpt-llm data dedup <shard.tpts> [--minhash]` command reports what each pass keeps.

## Limitations

- The MinHash path is scalar. SIMD through `tpt-math` is not wired up yet.
- Deduplication works on a single shard; it does not coordinate across shards.

## Benchmarks

`examples/bench.rs` measures throughput of the pipeline. Run it with:

```sh
cargo run -p tpt-llm-data --release --example bench
```

Recorded numbers are in [BENCHMARKS.md](../../BENCHMARKS.md).

## Related crates

- [tpt-llm-shard](../tpt-llm-shard/README.md): the shard format this crate reads.
- [tpt-llm-rt](../tpt-llm-rt/README.md): `SplitMix64`, which drives the shuffle.
- [tpt-llm-core](../tpt-llm-core/README.md): the `ZeroCopyStream` trait.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
