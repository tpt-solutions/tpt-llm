# Changelog

All notable changes to `tpt-llm-scale` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Initial workspace scaffold.
- Simulated cluster with quorum-gated all-reduce, data, tensor and pipeline parallelism, and fault injection.
- Heterogeneous cluster simulation with a per-step deadline, straggler exclusion and speed-aware shard assignment.
- Node-dropout re-routing: shards are reassigned each step from live membership.
