#!/usr/bin/env sh
# Builds the playground module and copies it next to index.html.
#
#   sh playground/build.sh          build, then copy tpt_llm_wasm.wasm into playground/
#   node playground/smoke.mjs       run the smoke test on the copied module
#
# Needs the wasm32 target: rustup target add wasm32-unknown-unknown
set -eu

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

cargo build -p tpt-llm-wasm --target wasm32-unknown-unknown --release --locked
cp target/wasm32-unknown-unknown/release/tpt_llm_wasm.wasm playground/
echo "built playground/tpt_llm_wasm.wasm"
