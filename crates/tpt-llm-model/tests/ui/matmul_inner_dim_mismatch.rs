use tpt_llm_core::Matrix;
use tpt_llm_model::matmul;

fn main() {
    let a = Matrix([[1.0f32, 2.0, 3.0]]); // 1 x 3
    let b = Matrix([[1.0f32, 2.0]]); // 1 x 2: inner dimension 3 != 1
    let _ = matmul(&a, &b);
}
