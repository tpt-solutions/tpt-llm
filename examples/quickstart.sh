#!/usr/bin/env bash
# Quickstart: build a shard from the sample corpus, deduplicate it, train a small
# transformer from a config file, sample text, and replay the run to check it.
# Run from anywhere: bash examples/quickstart.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=target/quickstart
mkdir -p "$OUT"
TPT=(cargo run -q --release -p tpt-llm --)

echo "== 1. build a shard (also writes $OUT/sample.tok)"
"${TPT[@]}" shard build examples/data/sample.txt "$OUT/sample.tpts" --vocab 512

echo "== 2. deduplicate"
"${TPT[@]}" data dedup "$OUT/sample.tpts" --minhash

echo "== 3. train from the config file"
"${TPT[@]}" train --config examples/configs/transformer.toml

echo "== 4. sample text from the checkpoint"
"${TPT[@]}" generate "$OUT/transformer.ckpt" --tokenizer "$OUT/sample.tok" \
  --prompt "The lighthouse" --tokens 40 --seed 1

echo "== 5. replay the manifest"
"${TPT[@]}" replay "$OUT/transformer.json"
