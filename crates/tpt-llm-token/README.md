# tpt-llm-token

Streaming tokenizers for [tpt-llm](../../README.md): byte-pair encoding (BPE), Unigram (Viterbi encoding with hard-EM training), and loading of SentencePiece models.

Part of the tpt-llm workspace. Status: early. Formal proofs of the byte-fallback and context-window invariants are not written yet.

## Tokenizers

| Type | Provides |
|---|---|
| `Bpe` | `Bpe::train(corpus, vocab_size)`, `encode`, `decode`, and a text model format through `to_text` and `from_text`. |
| `Unigram` | `Unigram::new`, `encode` (Viterbi), `decode`, `train` (hard-EM with pruning), and `from_sentencepiece_model`. |

Both tokenizers split input into words. Each word starts at an ASCII whitespace byte, and BPE merges never cross a word boundary. Each word is encoded on its own and IDs go to a sink, so working memory is bounded by the longest word rather than by the input length.

Hard-EM training is an approximation of the full EM (forward-backward) that SentencePiece uses.

## Byte fallback

IDs `0..256` (`BYTE_TOKENS`) are always the single bytes. Any byte string can therefore be encoded and decoded losslessly, including text the vocabulary has never seen.

## Usage

```rust
use tpt_llm_token::Bpe;

let corpus = ["the quick brown fox", "the lazy dog"];
let bpe = Bpe::train(&corpus, 300);

let ids = bpe.encode("the quick dog");
assert_eq!(bpe.decode(&ids), "the quick dog");

let text = bpe.to_text();                  // save the model
let restored = Bpe::from_text(&text)?;     // load it back
```

From the CLI:

```sh
cargo run -p tpt-llm --release -- token train corpus.txt model.txt --kind bpe --vocab 2048
cargo run -p tpt-llm --release -- token encode model.txt text.txt
```

`--kind unigram` selects the Unigram trainer. `token encode` prints the token IDs for a text file.

## SentencePiece

`Unigram::from_sentencepiece_model` loads a SentencePiece `ModelProto`. It handles `NORMAL`, `USER_DEFINED` and `BYTE` pieces.

## Benchmarks

```sh
cargo run -p tpt-llm-token --release --example bench
```

The baseline is recorded in [BENCHMARKS.md](../../BENCHMARKS.md).

## Features

None. Depends on `tpt-llm-core` and `libm`.

## Related crates

- [tpt-llm-shard](../tpt-llm-shard/README.md): stores the token IDs this crate produces.
- [tpt-llm-core](../tpt-llm-core/README.md): the `StreamingTokenizer` trait.

## Licence

Dual-licensed under [MIT](../../LICENSE-MIT) or [Apache-2.0](../../LICENSE-APACHE), at your option.
