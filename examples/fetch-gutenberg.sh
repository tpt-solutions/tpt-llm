#!/usr/bin/env bash
# Downloads public-domain Project Gutenberg books and writes one paragraph per line
# (the format `shard build` reads) to target/gutenberg/corpus.txt.
# Override the book list with IDS="1342 161 ...". Downloads are cached in target/gutenberg/raw.
set -euo pipefail
cd "$(dirname "$0")/.."

IDS="${IDS:-1342 161 158 98 730 1400 1661 2852 2701 84 36 35 345}"
OUT=target/gutenberg
mkdir -p "$OUT/raw"
: > "$OUT/corpus.txt"

for id in $IDS; do
  raw="$OUT/raw/$id.txt"
  if [ ! -s "$raw" ]; then
    curl -fsSL "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" -o "$raw"
  fi
  # Keep the text between the Gutenberg START and END markers, drop CRs, then emit one
  # paragraph per line (paragraphs are separated by blank lines).
  awk '
    /\*\*\* *START OF/ { on = 1; next }
    /\*\*\* *END OF/ { on = 0 }
    on
  ' "$raw" | tr -d '\r' | sed 's/^[[:space:]]*$//' | awk 'BEGIN { RS = "" } { $1 = $1; print }' >> "$OUT/corpus.txt"
  echo "book $id: $(wc -l < "$OUT/corpus.txt") paragraphs so far"
done
echo "wrote $OUT/corpus.txt"
