// Smoke test for the playground module: loads tpt_llm_wasm.wasm, trains on a short text, and
// checks that the loss falls and the samples use only the training characters.
//
// Run after build.sh:  node playground/smoke.mjs

import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const bytes = await readFile(join(here, "tpt_llm_wasm.wasm"));
const { instance } = await WebAssembly.instantiate(bytes, {});
const wasm = instance.exports;

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function writeBytes(text) {
  const data = encoder.encode(text);
  const ptr = wasm.alloc(data.length);
  new Uint8Array(wasm.memory.buffer, ptr, data.length).set(data);
  return { ptr, len: data.length };
}

function readOutput() {
  const ptr = wasm.out_ptr();
  const len = wasm.out_len();
  return decoder.decode(new Uint8Array(wasm.memory.buffer, ptr, len));
}

const corpus = "the quick brown fox jumps over the lazy dog. ".repeat(12);
const input = writeBytes(corpus);
const status = wasm.init(input.ptr, input.len, 7);
wasm.free_buf(input.ptr, input.len);
if (status !== 0) {
  throw new Error(`init failed: ${readOutput()}`);
}

const first = wasm.train(1);
const last = wasm.train(300);
console.log(`vocab ${wasm.vocab_size()}, steps ${wasm.steps_done()}, loss ${first.toFixed(3)} -> ${last.toFixed(3)}`);
if (!(last < first)) {
  throw new Error("loss did not fall");
}

const prompt = writeBytes("the ");
const code = wasm.generate(prompt.ptr, prompt.len, 80, 0.8);
wasm.free_buf(prompt.ptr, prompt.len);
if (code !== 0) {
  throw new Error(`generate failed: ${readOutput()}`);
}
const text = readOutput();
console.log(`sample: ${JSON.stringify(text)}`);
if (!text.startsWith("the ")) {
  throw new Error("the sample does not start with the prompt");
}
if ([...text].some((c) => !corpus.includes(c))) {
  throw new Error("the sample has characters outside the training text");
}

const bad = writeBytes("Z");
const refused = wasm.generate(bad.ptr, bad.len, 5, 0.5);
wasm.free_buf(bad.ptr, bad.len);
if (refused !== -1) {
  throw new Error("an unknown prompt character should be refused");
}
console.log(`refused: ${readOutput()}`);
console.log("smoke test passed");
