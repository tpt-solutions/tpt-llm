use tpt_llm_core::{Matrix, Module};
use tpt_llm_model::Linear;

fn main() {
    let layer = Linear::<4, 2> { weight: Matrix::zeros(), bias: [0.0; 2] };
    let x = Matrix::<f32, 1, 3>::zeros(); // expects width 4, got 3
    let _ = layer.forward(&x);
}
