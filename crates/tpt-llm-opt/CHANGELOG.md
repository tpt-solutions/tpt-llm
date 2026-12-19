# Changelog

All notable changes to `tpt-llm-opt` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- `AdamW`, `Lion`, `Sophia` (with `update_hessian`) and `Muon<R, C>` (Newton–Schulz).
- bf16 rounding; fp16 and FP8 E4M3 rounding functions.
- `Precision` and `AdamW::with_precision`: reduced-precision storage with an f32 master copy.
