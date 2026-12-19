#![no_main]

use libfuzzer_sys::fuzz_target;
use tpt_llm_shard::ShardReader;

// Any byte string must either be rejected with an error or give a reader whose
// every document can be read without panicking.
fuzz_target!(|data: &[u8]| {
    if let Ok(reader) = ShardReader::from_bytes(data) {
        for i in 0..reader.num_docs() {
            let _ = reader.doc(i);
        }
    }
});
