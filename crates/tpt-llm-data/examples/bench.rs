//! Throughput of shard writing, shuffled streaming and dedup on synthetic documents.
//!
//! Run with: `cargo run --release -p tpt-llm-data --example bench`

use std::io::Cursor;
use std::time::Instant;

use tpt_llm_core::ZeroCopyStream;
use tpt_llm_data::{dedup_exact, dedup_minhash, MinHashConfig, ShuffledDocs};
use tpt_llm_shard::{Dtype, ShardReader, ShardWriter};

fn main() {
    let docs: Vec<Vec<u32>> = (0..20_000u32)
        .map(|d| {
            (0..200u32)
                .map(|i| (d.wrapping_mul(7919) ^ i.wrapping_mul(31)) % 50_000)
                .collect()
        })
        .collect();
    let total_tokens: usize = docs.iter().map(Vec::len).sum();
    println!("{} docs, {} tokens", docs.len(), total_tokens);

    let t = Instant::now();
    let mut w = ShardWriter::new(Cursor::new(Vec::new()), Dtype::U32).expect("writer");
    for d in &docs {
        w.push_doc(d).expect("push");
    }
    let bytes = w.finish().expect("finish").into_inner();
    let secs = t.elapsed().as_secs_f64();
    println!(
        "shard write: {:.1} MB/s ({} bytes)",
        bytes.len() as f64 / secs / 1e6,
        bytes.len()
    );

    let reader = ShardReader::from_bytes(&bytes).expect("valid shard");

    let t = Instant::now();
    let mut stream = ShuffledDocs::new(reader, 1);
    let mut seen = 0usize;
    while let Some(batch) = stream.next_batch() {
        seen += batch.tokens.len();
    }
    println!(
        "shuffled stream: {:.1} M tokens/s",
        seen as f64 / t.elapsed().as_secs_f64() / 1e6
    );

    let t = Instant::now();
    let keep = dedup_exact(&reader).expect("exact dedup");
    println!(
        "exact dedup: {:.2?}, keeps {}",
        t.elapsed(),
        keep.iter().filter(|&&k| k).count()
    );

    let t = Instant::now();
    let keep = dedup_minhash(&reader, MinHashConfig::default()).expect("minhash");
    println!(
        "minhash dedup: {:.2?}, keeps {}",
        t.elapsed(),
        keep.iter().filter(|&&k| k).count()
    );
}
