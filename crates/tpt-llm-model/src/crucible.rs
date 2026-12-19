//! Lowering of model blocks to the TPT-IR graph used by tpt-crucible.
//!
//! Enabled with the `crucible` feature. The produced graph has weights as
//! constants and the input and output as `[N, D]` tensors. Only the graph
//! structure is checked here, by `Graph::validate`. Shape and dtype checks
//! happen in the backend.

extern crate std;

use std::format;
use std::vec;
use std::vec::Vec;

use tpt_crucible_common::ops::{AttentionAttrs, RmsNormAttrs};
use tpt_crucible_common::{DType, Graph, NodeId, Op, Tensor, TensorDesc};
use tpt_llm_core::Matrix;

use crate::{Linear, Mlp, RmsNorm, TransformerBlock};

fn flat<const R: usize, const C: usize>(m: &Matrix<f32, R, C>) -> Vec<f32> {
    m.0.iter().flat_map(|row| row.iter().copied()).collect()
}

fn constant(g: &mut Graph, name: &str, shape: &[usize], values: &[f32]) -> NodeId {
    g.push(
        name,
        Op::Constant {
            tensor: Tensor::from_f32(shape.to_vec(), values),
        },
        Vec::new(),
    )
}

/// Emits `x W + b` for a [`Linear`] layer. `x` is `[N, I]`.
fn linear<const I: usize, const O: usize>(
    g: &mut Graph,
    prefix: &str,
    layer: &Linear<I, O>,
    x: NodeId,
) -> NodeId {
    let w = constant(
        g,
        &format!("{prefix}.weight"),
        &[I, O],
        &flat(&layer.weight),
    );
    let mm = g.push(format!("{prefix}.matmul"), Op::MatMul, vec![x, w]);
    let b = constant(g, &format!("{prefix}.bias"), &[O], &layer.bias);
    g.push(format!("{prefix}.add"), Op::Add, vec![mm, b])
}

fn rms_norm<const D: usize>(g: &mut Graph, prefix: &str, norm: &RmsNorm<D>, x: NodeId) -> NodeId {
    let w = constant(g, &format!("{prefix}.gain"), &[D], &norm.gain);
    g.push(
        format!("{prefix}.norm"),
        Op::RmsNorm {
            attrs: RmsNormAttrs { eps: norm.eps },
        },
        vec![x, w],
    )
}

fn mlp<const D: usize, const H: usize>(
    g: &mut Graph,
    prefix: &str,
    m: &Mlp<D, H>,
    x: NodeId,
) -> NodeId {
    let up = linear(g, &format!("{prefix}.up"), &m.up, x);
    let act = g.push(format!("{prefix}.gelu"), Op::Gelu, vec![up]);
    linear(g, &format!("{prefix}.down"), &m.down, act)
}

/// Lowers one pre-norm transformer block to a TPT-IR graph.
///
/// Structure: `x + Attn(Norm(x))`, then `h + Mlp(Norm(h))`. Attention is the fused
/// single-head causal op with scale `1/sqrt(D)`.
pub fn lower_transformer_block<const N: usize, const D: usize, const H: usize>(
    block: &TransformerBlock<D, H>,
    name: &str,
) -> Graph {
    let mut g = Graph::new(name);
    let input = g.push(
        "x",
        Op::Input(TensorDesc::new(vec![N, D], DType::F32)),
        Vec::new(),
    );
    g.mark_input(input);

    let n1 = rms_norm(&mut g, "norm1", &block.norm1, input);
    let q = linear(&mut g, "attn.wq", &block.attn.wq, n1);
    let k = linear(&mut g, "attn.wk", &block.attn.wk, n1);
    let v = linear(&mut g, "attn.wv", &block.attn.wv, n1);
    let attn = g.push(
        "attn",
        Op::Attention {
            attrs: AttentionAttrs {
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: D as u32,
                causal: true,
                scale: None,
            },
        },
        vec![q, k, v],
    );
    let attn_out = linear(&mut g, "attn.wo", &block.attn.wo, attn);
    let h = g.push("residual1", Op::Add, vec![input, attn_out]);

    let n2 = rms_norm(&mut g, "norm2", &block.norm2, h);
    let m = mlp(&mut g, "mlp", &block.mlp, n2);
    let y = g.push("residual2", Op::Add, vec![h, m]);

    let out = g.push("y", Op::Output { name: "y".into() }, vec![y]);
    g.mark_output(out);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_rt::SplitMix64;

    #[test]
    fn lowered_block_is_valid_and_round_trips() {
        let mut rng = SplitMix64::new(9);
        let block = TransformerBlock::<8, 16>::init(&mut rng);
        let g = lower_transformer_block::<6, 8, 16>(&block, "block0");
        g.validate().expect("graph is structurally valid");
        assert_eq!(g.inputs.len(), 1);
        assert_eq!(g.outputs.len(), 1);
        let hist = g.op_histogram();
        assert_eq!(hist.get("attention"), Some(&1));
        assert!(hist.get("matmul").copied().unwrap_or(0) >= 6);
        let json = g.to_json_string().expect("serializes");
        assert_eq!(Graph::from_json_str(&json).expect("parses"), g);
    }
}
