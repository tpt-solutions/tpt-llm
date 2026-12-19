# Changelog

All notable changes to `tpt-llm-data` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `ShuffledDocs`: a shuffled, zero-copy `ZeroCopyStream` over a shard.
- `dedup_exact`: removal of byte-identical documents.
- `dedup_minhash` and `MinHashConfig`: near-duplicate removal by MinHash signatures and LSH banding (scalar implementation).
- `examples/bench.rs` throughput benchmark.
