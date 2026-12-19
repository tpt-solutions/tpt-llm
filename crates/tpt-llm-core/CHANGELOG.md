# Changelog

All notable changes to `tpt-llm-core` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `Matrix<T, ROWS, COLS>` with const-generic dimensions.
- `Tensor`, `Module<Input, Output>` and `Optimizer<Parameters>` traits.
- `ZeroCopyStream`, `StreamingTokenizer` and `DistributedContext` traits, with `TokenSlice`, `TokenBatch` and `CollectiveError`.
- `adapters` module: `MatmulBackend`, `GraphCompiler`, `PeerNetwork`, `ProofStore` and `BackendError`.
