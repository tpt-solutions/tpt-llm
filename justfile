# Common tasks. Install `just` (https://github.com/casey/just), then run `just <recipe>`.

# The checks CI runs. Run this before opening a pull request.
check:
    cargo fmt --all --check
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo test --workspace --locked
    cargo deny check licenses bans sources

# Build and run the quickstart pipeline: shard, dedup, train, sample, verify, replay.
quickstart:
    bash examples/quickstart.sh

# Build the CLI in release mode.
build:
    cargo build --release --locked -p tpt-llm

# Rerun the benchmarks and rewrite the timing tables in BENCHMARKS.md.
bench:
    bash examples/update-benchmarks.sh
