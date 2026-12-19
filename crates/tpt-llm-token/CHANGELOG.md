# Changelog

All notable changes to `tpt-llm-token` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `Bpe`: training, encoding and decoding, with word-bounded merges.
- `Unigram`: Viterbi encoding and SentencePiece model loading (`NORMAL`, `USER_DEFINED`, `BYTE` pieces).
- Text model format for `Bpe` and `Unigram`, with exact round trip.
- `Unigram` hard-EM training with pruning.
- `examples/bench.rs` throughput benchmark.
