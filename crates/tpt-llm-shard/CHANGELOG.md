# Changelog

All notable changes to `tpt-llm-shard` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- Version 1 shard format: header, magic, dtype (u16/u32), token array, document index, FNV-1a checksum.
- `ShardWriter` (`push_doc`, `finish`) and `write_file`.
- `ShardReader` with zero-copy document slices, and `verify_checksum`.
- `MappedShard` memory-mapped reader (via `memmap2`).
- Mutation and random-input tests for the parser.
- `cargo-fuzz` target for the reader, run weekly in CI.
