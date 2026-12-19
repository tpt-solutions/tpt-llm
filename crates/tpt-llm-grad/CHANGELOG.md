# Changelog

All notable changes to `tpt-llm-grad` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Tape-based reverse-mode autodiff: matmul, bias, mul, scale, GELU, softmax, cross-entropy, sum, RMSNorm and single-head causal attention, each checked against finite differences.
- Embedding gather, column slice and concat, multi-head causal attention, a pre-norm transformer block and `TinyLm`, with whole-model finite-difference checks.
- Diagonal selective state-space scan (Mamba's recurrence) with backpropagation through time.
- `TinyLm` stacks transformer blocks (`layers` configuration).
- `TinyLm::train_step_batch` averages the gradient over several sequences per step.
- `Tape::clear`, `TinyLm::loss` and tape-reusing step functions.
- Matrix products on a `MatmulBackend`, with CPU fallback counted by `Tape::backend_fallbacks`.
- Mamba block on the tape, matching `tpt-llm-model` to 1e-4.
- RWKV WKV mixing on the tape in stable softmax form, and the full RWKV-4 block (token shift, time and channel mix), matching `tpt-llm-model` to 1e-4.
- SiLU, softplus, exp, row-broadcast multiply, sigmoid and ReLU operations.
- `Arch` selects transformer, Mamba or RWKV blocks for `TinyLm`.
