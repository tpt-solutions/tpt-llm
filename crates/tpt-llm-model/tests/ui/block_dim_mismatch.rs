use tpt_llm_core::{Matrix, Module};
use tpt_llm_model::{CausalSelfAttention, Mlp, RmsNorm, TransformerBlock};

fn main() {
    // A width-8 block...
    let block = TransformerBlock::<8, 16> {
        norm1: RmsNorm::default(),
        attn: CausalSelfAttention::<8>::init(&mut tpt_llm_rt::SplitMix64::new(1)),
        norm2: RmsNorm::default(),
        mlp: Mlp::<8, 16>::init(&mut tpt_llm_rt::SplitMix64::new(2)),
    };
    // ...fed a width-4 sequence.
    let x = Matrix::<f32, 2, 4>::zeros();
    let _: Matrix<f32, 2, 8> = block.forward(&x);
}
