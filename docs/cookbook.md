# Cookbook

Short recipes for common tasks. Each one is a few commands; the full option list is in
[crates/tpt-llm/README.md](../crates/tpt-llm/README.md). Run commands from the repository
root, or from your project folder after `tpt-llm init`.


## Install or build

    cargo build --release --locked -p tpt-llm     # binary at target/release/tpt-llm
    tpt-llm --version

With Docker: `docker build -t tpt-llm .`, then see the header of the [Dockerfile](../Dockerfile).

## Start a project

    tpt-llm init my-model
    cd my-model

This writes `tpt-llm.toml`, a README with the steps in order, and the `data/` and
`checkpoints/` folders.

## Train on your own notes

Put one paragraph per line in a text file, or one directory of `.txt` files:

    tpt-llm shard build notes/ data/notes.tpts --vocab 2048 --license "my own notes, all rights reserved"
    tpt-llm estimate data/notes.tpts --arch transformer --dim 128 --hidden 256 --heads 4 --layers 4 --ctx 128 --batch 8 --steps 2000
    tpt-llm train data/notes.tpts --arch transformer --dim 128 --hidden 256 --heads 4 --layers 4 --ctx 128 --batch 8 --steps 2000 \
      --tokenizer data/notes.tok --checkpoint checkpoints/notes.ckpt --manifest checkpoints/notes.json --metrics checkpoints/notes.csv
    tpt-llm generate checkpoints/notes.ckpt --tokenizer data/notes.tok --prompt "Today" --tokens 60

`shard build` also writes `data/notes.tok` (the tokenizer) and `data/notes.tpts.card.json`
(which files the shard came from, with hashes, and the licence you declared).

Keep your training settings in a file instead of on the command line. The config from
`tpt-llm init` reads `data/corpus.tpts`, so either name your shard that way or edit `shard`:

    tpt-llm train --config tpt-llm.toml --tokenizer data/corpus.tok

## Use a JSONL export

Each line is one JSON object. `--field` names the key holding the text:

    tpt-llm shard build export.jsonl data/export.tpts --format jsonl --field body --vocab 2048

## Remove duplicates before training

    tpt-llm data dedup data/notes.tpts --minhash --show 5
    tpt-llm data dedup data/notes.tpts --minhash --out data/unique.tpts

`--show` prints a few removed documents, so you can check by eye what the filter is doing.
Train on `data/unique.tpts` once you are happy with it.

## Resume after an interruption

A checkpoint is written every `--checkpoint-every` steps. Run the same command again with
`--resume`, and a larger `--steps`:

    tpt-llm train data/notes.tpts ... --checkpoint checkpoints/notes.ckpt --resume checkpoints/notes.ckpt --steps 4000

A resumed run matches an uninterrupted one bit for bit. It refuses a different shard
unless you pass `--force-shard`, and it keeps the tokenizer it started with.

## Check that a run is what it says it is

After training with `--manifest`:

    tpt-llm verify checkpoints/notes.json      # checks files on disk, fast
    tpt-llm replay checkpoints/notes.json      # retrains from the record and compares every result

`verify` fails if the shard or tokenizer has changed since the run. `replay` also catches
differences in the training itself. It works on the same machine, and across machines only
if the floating-point results match (see [examples/README.md](../examples/README.md)).

## Compare two architectures on one shard

Train each one with the same shard, seed and settings, recording metrics, then put the
curves in one place:

    tpt-llm train data/notes.tpts --arch transformer --steps 1000 --metrics t.csv
    tpt-llm train data/notes.tpts --arch mamba --state 8 --steps 1000 --metrics m.csv
    tpt-llm report t.csv --out transformer.html
    tpt-llm report m.csv --out mamba.html

Compare validation loss at the same step count, and the time each took. `estimate` gives the
expected time before you start.

## Look at a run

    tpt-llm report checkpoints/notes-metrics.csv --out checkpoints/run.html

Open the page in any browser. It works offline. Red dashed lines mark rollbacks.

## Inspect a shard

    tpt-llm shard info data/notes.tpts

## Sample text

    tpt-llm generate checkpoints/notes.ckpt --tokenizer data/notes.tok --prompt "The" --tokens 80 --temperature 0.8 --top-k 40 --seed 1

Temperature 0 gives the most likely next token each time. A higher temperature gives more varied text.

## Check your own model shape

Before a long run, check that gradients agree with finite differences for your settings:

    tpt-llm check-grad --arch transformer --dim 128 --hidden 256 --heads 4 --layers 4 --ctx 32

## Expect the first output to be poor

A few paragraphs are not enough for good text. The sample in `examples/data/` exists to test
the pipeline, not the model. Good output needs a real corpus and a few thousand steps; see
the timings in [BENCHMARKS.md](../BENCHMARKS.md).
