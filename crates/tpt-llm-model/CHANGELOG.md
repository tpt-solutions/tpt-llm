# Changelog

All notable changes to `tpt-llm-model` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `Linear`, `RmsNorm`, causal single-head self-attention, GELU `Mlp` and pre-norm `TransformerBlock`, with a CPU matmul backend (`CpuBackend`).
- Compile-fail tests (`trybuild`) for dimension mismatches.
- `BigramMlp` next-token model with a hand-written backward pass, checked by finite differences, and a training test.
- `MambaBlock`, `RwkvBlock` (RWKV-4) and `HybridBlock` (attention then Mamba) as CPU references, with a streaming `step` API.
- Optional `crucible` feature: `lower_transformer_block` lowers a block to a TPT-IR graph.
