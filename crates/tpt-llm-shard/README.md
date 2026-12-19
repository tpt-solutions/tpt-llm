# tpt-llm-shard

A flat, memory-mappable token shard format for [tpt-llm](../../README.md): a header, a token array, and a document index. A shard is written once and read back with zero-copy slices.

Part of the tpt-llm workspace. Status: early. Format version 1 is frozen.

## File layout (version 1, little-endian)

| Offset | Size | Field |
|---|---|---|
| 0 | 8 | magic `TPTSHARD` |
| 8 | 2 | version (`1`) |
| 10 | 1 | dtype: `1` = u16 tokens, `2` = u32 tokens |
| 11 | 1 | reserved (`0`) |
| 12 | 4 | flags (`0`) |
| 16 | 8 | `num_tokens` |
| 24 | 8 | `num_docs` |
| 32 | 8 | `doc_index_offset` (`48 + num_tokens * width`) |
| 40 | 8 | checksum: FNV-1a 64 over the token array, then the doc index |
| 48 | `num_tokens * width` | token array |
| `doc_index_offset` | `num_docs * 8` | doc index: exclusive end token of each document |

The format is frozen at version 1. Any layout change bumps the version, and readers reject versions they do not know.

## Usage

Write documents from a list of token slices:

```rust
use tpt_llm_shard::{write_file, Dtype};

let a: &[u32] = &[1, 2, 3];
let b: &[u32] = &[4, 5];
write_file("corpus.tpts", Dtype::U16, [a, b])?;
```

`Dtype::U16` covers vocabularies up to 65,536. Use `Dtype::U32` above that. `ShardWriter` does the same incrementally with `push_doc` and `finish`; it holds the document index in memory, 8 bytes per document.

Read a shard by memory-mapping it:

```rust
use tpt_llm_shard::MappedShard;

let shard = MappedShard::open("corpus.tpts")?;
let reader = shard.reader()?;
```

`ShardReader::from_bytes` reads from any byte slice. Use `verify_checksum` to check the stored FNV-1a checksum.

The CLI builds shards from a text file with one document per line:

```sh
cargo run -p tpt-llm --release -- shard build corpus.txt corpus.tpts --vocab 2048
```

## Robustness

- Reader and writer errors are reported through `ShardError`. Malformed input does not panic.
- Stable tests feed the parser random bytes, magic-prefixed inputs and whole-file mutations (about 50,000 inputs).
- A `cargo-fuzz` target lives in [`fuzz/`](fuzz/). A weekly CI job (`.github/workflows/fuzz.yml`) runs it on Linux for five minutes.

## Features

`MappedShard` is available with the standard library and uses `memmap2`. The reader itself works on a byte slice.

## Related crates

- [tpt-llm-data](../tpt-llm-data/README.md): streams and deduplicates documents from a shard.
- [tpt-llm-token](../tpt-llm-token/README.md): produces the token IDs that go into a shard.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
