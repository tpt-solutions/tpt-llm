# Examples

Runnable starting points. Every command here is run from the repository root.

| Path | What it is |
|---|---|
| [quickstart.sh](quickstart.sh), [quickstart.ps1](quickstart.ps1) | End-to-end run: shard, dedup, train, generate, replay. The first run also compiles the release build, which takes a few minutes. |
| [configs/](configs/) | Training configs: `transformer.toml`, `mamba.toml`, `rwkv.toml`, `mlp.toml`, and `transformer-gpu.toml` (needs `--features gpu`). |
| [data/sample.txt](data/sample.txt) | 33 short paragraphs of original text for smoke tests. |
| [fetch-gutenberg.sh](fetch-gutenberg.sh), [fetch-gutenberg.ps1](fetch-gutenberg.ps1) | Download public-domain Project Gutenberg books and write one paragraph per line. |
| [golden/](golden/) | The recorded Windows quickstart manifest. CI replays it to catch changes in training results. |
| [starter/](starter/) | A standalone project that uses the crates as a library. Copy it out to start your own. |

## Quickstart output

`bash examples/quickstart.sh` prints (abridged; the transformer's training lines are the ones to look at):

```text
== 1. build a shard (also writes target/quickstart/sample.tok)
wrote target/quickstart/sample.tpts: 33 docs, vocab 512, dtype U16
wrote tokenizer target/quickstart/sample.tok
== 2. deduplicate
33 docs, exact dedup keeps 33
minhash dedup keeps 33
keeping 33 documents (both filters)
== 3. train from the config file
training Transformer on 48 sequences, 6 validation sequences, batch 4, ctx 32, vocab 512, 49984 parameters, matmul on CPU
step      1  train loss 6.3008  val loss 6.2446
...
step    150  train loss 0.6689  val loss 11.2532
train loss 6.3008 -> 0.6689
validation loss 11.2532 (perplexity 77125.86); uniform guess 6.2383
wrote manifest target/quickstart/transformer.json
== 4. sample text from the checkpoint
The lighthouse n lightin wouin wouit. lightooklastered fortered for onl everyed for toe for to everyed forlow come for the beam and stiand,
== 5. check the record against the files, without retraining
ok   shard checksum 0x5d399ce40f248739 (recorded 0x5d399ce40f248739)
ok   shard body matches its checksum: target/quickstart/sample.tpts
ok   tokenizer target/quickstart/sample.tok (0x45d63b489c7f1a62, recorded 0x45d63b489c7f1a62)
run: 150 steps, 0 rollbacks, parameters 0x077c9b141abfe86b
== 6. replay the manifest
replay matches: 150 steps, parameters 0x77c9b141abfe86b
```

Three things to know about these numbers:

- **The validation loss rises.** The sample has 33 paragraphs. The model learns them, so training loss falls while validation loss rises. That is what a pipeline check should show on a corpus this small. Quality needs a real corpus.
- **The sampled text is poor.** Same reason, and only 150 steps. It is still deterministic for a given seed.
- **Numbers may differ on other machines.** The replay line checks the run against its own manifest on the same machine. Floating-point results can vary between CPUs and compilers, so compare replays on one machine, not across machines.

## Training on a real corpus

The Gutenberg script downloads 13 public-domain novels by default, which gives a few tens of thousands of paragraphs:

```sh
bash examples/fetch-gutenberg.sh          # or: powershell -File examples/fetch-gutenberg.ps1
cargo run --release -p tpt-llm -- shard build target/gutenberg/corpus.txt target/gutenberg/corpus.tpts --vocab 2048
cargo run --release -p tpt-llm -- data dedup target/gutenberg/corpus.tpts --minhash --out target/gutenberg/unique.tpts
cargo run --release -p tpt-llm -- train --config examples/configs/transformer.toml target/gutenberg/unique.tpts
```

Override the book list with `IDS="1342 84 ..."` (bash) or `$env:IDS = '1342 84'` (PowerShell). The benchmark in [BENCHMARKS.md](../BENCHMARKS.md) used a 24-book selection whose IDs are not recorded in the repository; the default list here is a different one.

Each config file names the shard as `target/quickstart/sample.tpts`. Pass a shard on the command line, as above, to use another one.

## Config gallery

Each file in `examples/configs/` is listed here with what it did on one machine: an Intel Core i5-13500 with 16 GB of RAM, Windows 11 Home, and an NVIDIA GeForce RTX 3050 (driver 610.88) for the GPU row. The numbers come from the commands shown and were measured once, so the wall time varies from run to run. Losses are deterministic for a given seed and build.

| Config | Device | Train loss | Validation loss | Wall time |
|---|---|---|---|---|
| `mlp.toml` | CPU | 6.24 → 1.59 | 16.03 | 15.8 s |
| `transformer.toml` | CPU | 6.30 → 0.67 | 11.25 | 0.9 s |
| `mamba.toml` | CPU | 6.24 → 0.54 | 16.32 | 2.6 s |
| `rwkv.toml` | CPU | 6.27 → 0.03 | 18.98 | 2.9 s |
| `transformer-gpu.toml` | GPU | 6.69 → 0.03 | 11.29 | 158 s |

The uniform guess is 6.24. Every validation loss in the table is above it. That is expected for this tiny sample corpus, which the models memorise. The configs are pipeline checks. For quality, train on a real corpus with `examples/fetch-gutenberg.sh`. The GPU row needs a build with `--features gpu,cuda` and the tpt-gpu commit that `Cargo.lock` pins (see `crates/tpt-llm-gpu/README.md`). Each config file repeats its own entry at the top.

## Starter project

```sh
cd examples/starter
cargo run --release
```

It trains a 2-layer transformer on one short sentence, prints the loss, and continues a prompt greedily. It uses the crates as path dependencies, so it works from inside this repository. To use it elsewhere, replace the paths with versions once the crates are published.

## Benchmarks

`bash examples/update-benchmarks.sh` reruns the token and data benchmarks and a small training run, then rewrites the generated tables in [BENCHMARKS.md](../BENCHMARKS.md). The numbers depend on the machine it runs on.
