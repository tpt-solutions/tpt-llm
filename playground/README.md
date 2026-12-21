# Browser playground

A small character-level transformer that trains and samples in the browser. The model runs
through WebAssembly, built from `crates/tpt-llm-wasm`, which uses the same training code as
`tpt-llm train`. Nothing is uploaded.

## Run it

```sh
rustup target add wasm32-unknown-unknown   # once
sh playground/build.sh                     # writes playground/tpt_llm_wasm.wasm
python3 -m http.server --directory playground 8000
```

Then open <http://localhost:8000>. Pages opened from `file://` cannot load the module in most
browsers, so serve the folder.

`tpt_llm_wasm.wasm` is git-ignored. Build it before you publish this folder.

## Check it

```sh
node playground/smoke.mjs
```

The smoke test trains on a short text, checks that the loss falls, checks that the samples use
only characters from the text, and checks that an unknown prompt character is refused.

## Model

| | |
|---|---|
| Architecture | pre-norm transformer, 2 layers, width 32, 2 heads |
| Context | 32 characters |
| Vocabulary | the distinct characters of the training text |
| Optimiser | AdamW, learning rate 0.003 |

These settings are the constants at the top of `crates/tpt-llm-wasm/src/lib.rs`. They are
small so that a few hundred steps finish in seconds in a browser tab.

## Interface

The module exports a C ABI, so the page needs no JavaScript glue tool:

| Export | Purpose |
|---|---|
| `alloc(len)`, `free_buf(ptr, len)` | copy bytes in and out of the module's memory |
| `init(ptr, len, seed)` | build a model on UTF-8 text; returns -1 and a reason on failure |
| `train(steps)` | run training steps; returns the loss of the last one |
| `generate(ptr, len, count, temperature)` | continue a prompt; the result is read with `out_ptr` and `out_len` |
| `steps_done()`, `vocab_size()` | progress and vocabulary size |
