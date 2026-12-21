//! The transformer on the GPU, with activations kept in device memory: a forward pass for
//! inference ([`GpuLm::logits`]) and a forward and backward pass for training
//! ([`GpuLm::loss_and_grad`]).
//!
//! [`GpuLm`] uploads a model's parameters and keeps a gradient buffer next to them. The graph
//! is the one `tpt_llm_grad::TinyLm` builds: embedding, pre-norm blocks (RMSNorm, causal
//! multi-head attention, GELU MLP, residuals), and the output head. Only token ids go up, and
//! only logits or a loss and gradients come back.
//!
//! Gradients accumulate: each [`GpuLm::loss_and_grad`] call adds `scale` times its gradient to
//! the buffer. A batch therefore runs one call per sequence, then reads the buffer once.
//!
//! Scope: the transformer architecture only. Mamba and RWKV are not lowered, and the tests
//! compare against the CPU model, which is the reference.

use std::ffi::c_void;
use std::rc::Rc;

use tpt_llm_grad::lm::{tensor_shapes, Arch, LmConfig, TinyLm};
use tpt_llm_grad::{CONV_K, NORM_EPS};

use crate::cuda::{Buf, CudaError, DevPtr, Device, Operand};
use crate::kernels::{ELEM_BLOCK, ROW_BLOCK};

/// Tensors per transformer block in the flat parameter vector.
const TR_BLOCK: usize = 10;
// Position of each transformer tensor within a block, in `tensor_shapes` order.
const LN1: usize = 0;
const WQ: usize = 1;
const WK: usize = 2;
const WV: usize = 3;
const WO: usize = 4;
const LN2: usize = 5;
const W1: usize = 6;
const B1: usize = 7;
const W2: usize = 8;
const B2: usize = 9;

/// Tensors per Mamba block in the flat parameter vector.
const MB_BLOCK: usize = 20;
// Position of each Mamba tensor within a block, in `tensor_shapes` order.
const MB_NORM: usize = 0;
const MB_XW: usize = 1;
const MB_XB: usize = 2;
const MB_ZW: usize = 3;
const MB_ZB: usize = 4;
/// The first of the `CONV_K` conv taps, each `1 × D`, oldest tap first.
const MB_CONV: usize = 5;
const MB_CONV_B: usize = MB_CONV + CONV_K;
const MB_DW: usize = MB_CONV_B + 1;
const MB_DB: usize = MB_DW + 1;
const MB_BW: usize = MB_DB + 1;
const MB_BB: usize = MB_BW + 1;
const MB_CW: usize = MB_BB + 1;
const MB_CB: usize = MB_CW + 1;
const MB_ALOG: usize = MB_CB + 1;
const MB_DSKIP: usize = MB_ALOG + 1;
const MB_OW: usize = MB_DSKIP + 1;
const MB_OB: usize = MB_OW + 1;

/// The address of a kernel argument. The kernel reads the value at this address.
fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

/// Launches a kernel with each argument passed by address. Every argument is evaluated into a
/// temporary that lives until the end of the enclosing statement, which contains the launch.
macro_rules! launch {
    ($dev:expr, $name:expr, $grid:expr, $block:expr, $shared:expr, $($v:expr),+ $(,)?) => {
        $dev.launch(
            $name,
            $grid,
            $block,
            $shared,
            &mut [$(arg(&mut { $v })),+],
        )
    };
}

/// Activations of one transformer block, kept for the backward pass.
#[derive(Debug)]
struct TransformerActs {
    x_in: Buf,
    h: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    /// Attention probabilities, `heads × T × T`, zero above the diagonal.
    probs: Buf,
    attn: Buf,
    x2: Buf,
    h2: Buf,
    /// MLP pre-activation, `T × H`.
    m1: Buf,
    /// MLP after GELU, `T × H`.
    g: Buf,
}

/// Activations of one Mamba block, kept for the backward pass. `T` is the context length, `D`
/// the width and `N` the state size.
#[derive(Debug)]
struct MambaActs {
    x_in: Buf,
    /// RMSNorm of `x_in`, `T × D`.
    u: Buf,
    /// `u · x_w + x_b`, the input branch before the conv, `T × D`.
    xp: Buf,
    /// `u · z_w + z_b`, the gate branch before SiLU, `T × D`.
    z: Buf,
    /// The causal conv of `xp` before SiLU, `T × D`.
    conv: Buf,
    /// `SiLU(conv)`, the scan input, `T × D`.
    xc: Buf,
    /// `xc · delta_w + delta_b` before softplus, `T × D`.
    dpre: Buf,
    /// Softplus of `dpre`, the step sizes, `T × D`.
    delta: Buf,
    /// Input-dependent B, `T × N`.
    bm: Buf,
    /// Input-dependent C, `T × N`.
    cm: Buf,
    /// A = -exp(a_log), `D × N`.
    a: Buf,
    /// Every scan hidden state, `T × D × N`.
    hs: Buf,
    /// Scan output plus the skip term `xc · d_skip`, `T × D`.
    y: Buf,
    /// `SiLU(z)`, the gate, `T × D`.
    g: Buf,
    /// `y · g`, the input of the output projection, `T × D`.
    gated: Buf,
}

/// The activations of one block, whichever architecture it is.
#[derive(Debug)]
enum LayerActs {
    Transformer(TransformerActs),
    Mamba(MambaActs),
}

/// Everything a forward pass produced that the backward pass needs.
#[derive(Debug)]
struct Saved {
    ids: Buf,
    layers: Vec<LayerActs>,
    x_final: Buf,
    logits: Buf,
}

/// A transformer's parameters and gradients on a device.
#[derive(Debug)]
pub struct GpuLm {
    device: Rc<Device>,
    config: LmConfig,
    /// The flat parameter vector, as `TinyLm::params()` lays it out.
    params: Buf,
    /// The flat gradient vector, same layout. Accumulates across calls until cleared.
    grads: Buf,
    /// `(element offset, rows, cols)` of each parameter tensor, in layout order.
    tensors: Vec<(usize, usize, usize)>,
}

fn blocks_for(n: usize, block: u32) -> u32 {
    let blocks = n.div_ceil(block as usize).max(1);
    u32::try_from(blocks).unwrap_or(u32::MAX)
}

fn invalid(msg: impl Into<String>) -> CudaError {
    CudaError::Invalid(msg.into())
}

impl GpuLm {
    /// Uploads `model`. Fails for architectures other than the transformer.
    pub fn new(device: &Rc<Device>, model: &TinyLm) -> Result<Self, CudaError> {
        let config = model.config();
        if config.arch == Arch::Rwkv {
            return Err(invalid(
                "the GPU forward pass covers the transformer and mamba; rwkv runs on the CPU",
            ));
        }
        let mut offset = 0usize;
        let mut tensors = Vec::new();
        for (rows, cols) in tensor_shapes(&config) {
            tensors.push((offset, rows, cols));
            offset += rows * cols;
        }
        if offset != model.params().len() {
            return Err(invalid(format!(
                "model has {} parameters, its layout describes {offset}",
                model.params().len()
            )));
        }
        let params = device.upload(model.params())?;
        let grads = device.zeros(offset)?;
        Ok(GpuLm {
            device: Rc::clone(device),
            config,
            params,
            grads,
            tensors,
        })
    }

    /// The model's configuration.
    pub fn config(&self) -> LmConfig {
        self.config
    }

    /// Replaces the device parameters with `params`, in the same flat layout.
    pub fn set_params(&self, params: &[f32]) -> Result<(), CudaError> {
        self.params.write_f32(params)
    }

    /// Sets the accumulated gradient to zero.
    pub fn clear_grads(&self) -> Result<(), CudaError> {
        self.grads.clear()
    }

    /// The accumulated gradient, in the flat layout.
    pub fn grads(&self) -> Result<Vec<f32>, CudaError> {
        self.grads.read_f32()
    }

    /// Device address of parameter tensor `index`.
    fn tensor(&self, index: usize) -> DevPtr {
        self.params.at(self.tensors[index].0)
    }

    /// Device address of the gradient of parameter tensor `index`.
    fn grad_at(&self, index: usize) -> DevPtr {
        self.grads.at(self.tensors[index].0)
    }

    /// Index of tensor `pos` (one of the constants above) in block `layer`.
    fn block(&self, layer: usize, pos: usize) -> usize {
        1 + layer * self.block_len() + pos
    }

    /// Tensors per block for this architecture.
    fn block_len(&self) -> usize {
        match self.config.arch {
            Arch::Mamba => MB_BLOCK,
            _ => TR_BLOCK,
        }
    }

    /// Index of the output head weight. The head bias is the next index.
    fn head(&self) -> usize {
        1 + self.config.layers * self.block_len()
    }

    fn check_ids(&self, ids: &[usize]) -> Result<(), CudaError> {
        if ids.is_empty() {
            return Err(invalid("no token ids"));
        }
        let vocab = self.config.vocab;
        if let Some(bad) = ids.iter().find(|&&id| id >= vocab) {
            return Err(invalid(format!(
                "token id {bad} is outside the vocabulary of {vocab}"
            )));
        }
        Ok(())
    }

    fn alloc(&self, len: usize) -> Result<Buf, CudaError> {
        self.device.alloc(len)
    }

    /// `out[m×n] = a[m×k] · W[k×n]`, where `W` is parameter tensor `index`.
    fn matmul(
        &self,
        a: DevPtr,
        index: usize,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Buf, CudaError> {
        let out = self.alloc(m * n)?;
        self.device
            .gemm(a, self.tensor(index), out.ptr(), m, k, n)?;
        Ok(out)
    }

    /// Adds parameter `index` (a bias of `cols` values) to every row of `x`, in place.
    fn bias_add(&self, x: &Buf, index: usize, cols: usize) -> Result<(), CudaError> {
        let n = x.len();
        launch!(
            self.device,
            "bias_add",
            blocks_for(n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            x.ptr(),
            self.tensor(index),
            cols as i32,
            n as i32
        )
    }

    /// `grad[index] += column sums of dy` (rows × cols).
    fn bias_grad(&self, dy: &Buf, index: usize, rows: usize, cols: usize) -> Result<(), CudaError> {
        launch!(
            self.device,
            "bias_grad",
            blocks_for(cols, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dy.ptr(),
            self.grad_at(index),
            rows as i32,
            cols as i32
        )
    }

    /// RMSNorm of each row of `x` (`t × d`) with the gain at parameter `index`.
    fn rms_norm(&self, x: &Buf, index: usize, t: usize, d: usize) -> Result<Buf, CudaError> {
        let y = self.alloc(t * d)?;
        launch!(
            self.device,
            "rms_norm",
            t as u32,
            ROW_BLOCK,
            ROW_BLOCK * 4,
            x.ptr(),
            self.tensor(index),
            y.ptr(),
            d as i32,
            NORM_EPS
        )?;
        Ok(y)
    }

    /// Backward of [`Self::rms_norm`]: the input gradient for upstream `dy`, and the gain
    /// gradient accumulated into parameter-gradient `grad_index`.
    fn rms_norm_bwd(
        &self,
        x: &Buf,
        index: usize,
        dy: &Buf,
        grad_index: usize,
        t: usize,
        d: usize,
    ) -> Result<Buf, CudaError> {
        let dx = self.alloc(t * d)?;
        let inv = self.alloc(t)?;
        launch!(
            self.device,
            "rms_norm_bwd",
            t as u32,
            ROW_BLOCK,
            ROW_BLOCK * 4,
            x.ptr(),
            self.tensor(index),
            dy.ptr(),
            dx.ptr(),
            inv.ptr(),
            d as i32,
            NORM_EPS
        )?;
        launch!(
            self.device,
            "rms_gain_bwd",
            blocks_for(d, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            x.ptr(),
            dy.ptr(),
            inv.ptr(),
            self.grad_at(grad_index),
            t as i32,
            d as i32
        )?;
        Ok(dx)
    }

    /// `a + b` for `n` elements, into a new buffer.
    fn add(&self, a: &Buf, b: &Buf, n: usize) -> Result<Buf, CudaError> {
        let out = self.alloc(n)?;
        launch!(
            self.device,
            "add_into",
            blocks_for(n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            a.ptr(),
            b.ptr(),
            out.ptr(),
            n as i32
        )?;
        Ok(out)
    }

    /// Embedding lookup for `t` ids (already on the device) into a `t × d` buffer.
    fn embed(&self, ids: &Buf, t: usize, d: usize) -> Result<Buf, CudaError> {
        let x = self.alloc(t * d)?;
        launch!(
            self.device,
            "embed_gather",
            t as u32,
            ROW_BLOCK,
            0,
            self.tensor(0),
            ids.ptr(),
            x.ptr(),
            d as i32
        )?;
        Ok(x)
    }

    /// Attention probabilities and output for the training forward pass.
    fn attention_saved(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        t: usize,
        d: usize,
        heads: usize,
    ) -> Result<(Buf, Buf), CudaError> {
        let probs = self.alloc(heads * t * t)?;
        let attn = self.alloc(t * d)?;
        let threads = blocks_for(t * heads, ROW_BLOCK);
        launch!(
            self.device,
            "attn_probs",
            threads,
            ROW_BLOCK,
            0,
            q.ptr(),
            k.ptr(),
            probs.ptr(),
            t as i32,
            d as i32,
            heads as i32
        )?;
        launch!(
            self.device,
            "attn_out",
            threads,
            ROW_BLOCK,
            0,
            probs.ptr(),
            v.ptr(),
            attn.ptr(),
            t as i32,
            d as i32,
            heads as i32
        )?;
        Ok((probs, attn))
    }

    /// Logits for every position, `T × vocab`, row-major: the same values as
    /// `TinyLm::logits(ids)` up to floating-point rounding in the matrix products.
    pub fn logits(&self, ids: &[usize]) -> Result<Vec<f32>, CudaError> {
        self.check_ids(ids)?;
        self.forward_saved(ids)?.logits.read_f32()
    }

    /// Element-wise kernel `name` on `n` values: `out = f(x)`.
    fn unary(&self, name: &'static str, x: DevPtr, out: DevPtr, n: usize) -> Result<(), CudaError> {
        launch!(
            self.device,
            name,
            blocks_for(n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            x,
            out,
            n as i32
        )
    }

    /// `out = a · b`, element-wise, over `n` values.
    fn mul(&self, a: &Buf, b: &Buf, out: &Buf, n: usize) -> Result<(), CudaError> {
        launch!(
            self.device,
            "mul_into",
            blocks_for(n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            a.ptr(),
            b.ptr(),
            out.ptr(),
            n as i32
        )
    }

    /// Forward pass that keeps what the backward pass needs.
    fn forward_saved(&self, ids: &[usize]) -> Result<Saved, CudaError> {
        let t = ids.len();
        let d = self.config.dim;
        let vocab = self.config.vocab;
        let ids_i32: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
        let ids_dev = self.device.upload_ids(&ids_i32)?;

        let mut x = self.embed(&ids_dev, t, d)?;
        let mut layers = Vec::with_capacity(self.config.layers);
        for layer in 0..self.config.layers {
            let acts = match self.config.arch {
                Arch::Transformer => {
                    let (next, acts) = self.transformer_forward(layer, x, t)?;
                    x = next;
                    LayerActs::Transformer(acts)
                }
                Arch::Mamba => {
                    let (next, acts) = self.mamba_forward(layer, x, t)?;
                    x = next;
                    LayerActs::Mamba(acts)
                }
                Arch::Rwkv => return Err(invalid("rwkv is not lowered to the GPU")),
            };
            layers.push(acts);
        }
        let head = self.head();
        let logits = self.matmul(x.ptr(), head, t, d, vocab)?;
        self.bias_add(&logits, head + 1, vocab)?;
        Ok(Saved {
            ids: ids_dev,
            layers,
            x_final: x,
            logits,
        })
    }

    /// One transformer block: `x + Attn(Norm(x))`, then `+ MLP(Norm(·))`.
    fn transformer_forward(
        &self,
        layer: usize,
        x_in: Buf,
        t: usize,
    ) -> Result<(Buf, TransformerActs), CudaError> {
        let d = self.config.dim;
        let heads = self.config.heads;
        let hidden = self.config.hidden;
        let at = |pos: usize| self.block(layer, pos);
        let h = self.rms_norm(&x_in, at(LN1), t, d)?;
        let q = self.matmul(h.ptr(), at(WQ), t, d, d)?;
        let k = self.matmul(h.ptr(), at(WK), t, d, d)?;
        let v = self.matmul(h.ptr(), at(WV), t, d, d)?;
        let (probs, attn) = self.attention_saved(&q, &k, &v, t, d, heads)?;
        let o = self.matmul(attn.ptr(), at(WO), t, d, d)?;
        let x2 = self.add(&x_in, &o, t * d)?;

        let h2 = self.rms_norm(&x2, at(LN2), t, d)?;
        let m1 = self.matmul(h2.ptr(), at(W1), t, d, hidden)?;
        self.bias_add(&m1, at(B1), hidden)?;
        let g = self.alloc(t * hidden)?;
        self.unary("gelu_out", m1.ptr(), g.ptr(), t * hidden)?;
        let m2 = self.matmul(g.ptr(), at(W2), t, hidden, d)?;
        self.bias_add(&m2, at(B2), d)?;
        let x_out = self.add(&x2, &m2, t * d)?;
        Ok((
            x_out,
            TransformerActs {
                x_in,
                h,
                q,
                k,
                v,
                probs,
                attn,
                x2,
                h2,
                m1,
                g,
            },
        ))
    }

    /// One Mamba block: `x + out(SSM(conv(x·W_x)) · SiLU(x·W_z) + D·x)`, with `x` normalised
    /// first. Mirrors `tpt_llm_grad::mamba_block`.
    fn mamba_forward(
        &self,
        layer: usize,
        x_in: Buf,
        t: usize,
    ) -> Result<(Buf, MambaActs), CudaError> {
        let d = self.config.dim;
        let n = self.config.state;
        let at = |pos: usize| self.block(layer, pos);
        let u = self.rms_norm(&x_in, at(MB_NORM), t, d)?;
        let xp = self.matmul(u.ptr(), at(MB_XW), t, d, d)?;
        self.bias_add(&xp, at(MB_XB), d)?;
        let z = self.matmul(u.ptr(), at(MB_ZW), t, d, d)?;
        self.bias_add(&z, at(MB_ZB), d)?;

        let conv = self.alloc(t * d)?;
        launch!(
            self.device,
            "conv1d_fwd",
            blocks_for(t * d, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            xp.ptr(),
            self.tensor(at(MB_CONV)),
            self.tensor(at(MB_CONV_B)),
            conv.ptr(),
            t as i32,
            d as i32,
            CONV_K as i32
        )?;
        let xc = self.alloc(t * d)?;
        self.unary("silu_out", conv.ptr(), xc.ptr(), t * d)?;

        // Input-dependent step sizes and the B and C projections.
        let dpre = self.matmul(xc.ptr(), at(MB_DW), t, d, d)?;
        self.bias_add(&dpre, at(MB_DB), d)?;
        let delta = self.alloc(t * d)?;
        self.unary("softplus_out", dpre.ptr(), delta.ptr(), t * d)?;
        let bm = self.matmul(xc.ptr(), at(MB_BW), t, d, n)?;
        self.bias_add(&bm, at(MB_BB), n)?;
        let cm = self.matmul(xc.ptr(), at(MB_CW), t, d, n)?;
        self.bias_add(&cm, at(MB_CB), n)?;

        let a = self.alloc(d * n)?;
        self.unary("neg_exp", self.tensor(at(MB_ALOG)), a.ptr(), d * n)?;
        let hs = self.alloc(t * d * n)?;
        let y_scan = self.alloc(t * d)?;
        launch!(
            self.device,
            "scan_fwd",
            blocks_for(d, ROW_BLOCK),
            ROW_BLOCK,
            0,
            xc.ptr(),
            delta.ptr(),
            a.ptr(),
            bm.ptr(),
            cm.ptr(),
            y_scan.ptr(),
            hs.ptr(),
            t as i32,
            d as i32,
            n as i32
        )?;
        let skip = self.alloc(t * d)?;
        launch!(
            self.device,
            "mul_row",
            blocks_for(t * d, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            xc.ptr(),
            self.tensor(at(MB_DSKIP)),
            skip.ptr(),
            d as i32,
            (t * d) as i32
        )?;
        let y = self.add(&y_scan, &skip, t * d)?;

        let g = self.alloc(t * d)?;
        self.unary("silu_out", z.ptr(), g.ptr(), t * d)?;
        let gated = self.alloc(t * d)?;
        self.mul(&y, &g, &gated, t * d)?;
        let o = self.matmul(gated.ptr(), at(MB_OW), t, d, d)?;
        self.bias_add(&o, at(MB_OB), d)?;
        let x_out = self.add(&x_in, &o, t * d)?;
        Ok((
            x_out,
            MambaActs {
                x_in,
                u,
                xp,
                z,
                conv,
                xc,
                dpre,
                delta,
                bm,
                cm,
                a,
                hs,
                y,
                g,
                gated,
            },
        ))
    }

    /// Backward pass: accumulates `scale` times the gradient of the mean cross-entropy into the
    /// gradient buffer, and returns that mean loss (unscaled).
    fn backward(&self, saved: &Saved, targets: &[usize], scale: f32) -> Result<f32, CudaError> {
        let t = targets.len();
        let d = self.config.dim;
        let vocab = self.config.vocab;
        let targets_i32: Vec<i32> = targets.iter().map(|&i| i as i32).collect();
        let tgt = self.device.upload_ids(&targets_i32)?;

        // Loss and d(logits): (softmax - onehot) / T, times the caller's weight.
        let dlogits = self.alloc(t * vocab)?;
        let nll = self.alloc(t)?;
        let row_scale = scale / t as f32;
        launch!(
            self.device,
            "cross_entropy_bwd",
            blocks_for(t, ROW_BLOCK),
            ROW_BLOCK,
            0,
            saved.logits.ptr(),
            tgt.ptr(),
            dlogits.ptr(),
            nll.ptr(),
            t as i32,
            vocab as i32,
            row_scale
        )?;
        let loss = nll.read_f32()?.iter().sum::<f32>() / t as f32;

        // Output head: logits = x·Wh + bh.
        let head = self.head();
        self.device.gemm_ex(
            Operand::trans(saved.x_final.ptr()),
            Operand::plain(dlogits.ptr()),
            self.grad_at(head),
            (d, t, vocab),
            1.0,
        )?;
        self.bias_grad(&dlogits, head + 1, t, vocab)?;
        let mut dout = self.alloc(t * d)?;
        self.device.gemm_ex(
            Operand::plain(dlogits.ptr()),
            Operand::trans(self.tensor(head)),
            dout.ptr(),
            (t, vocab, d),
            0.0,
        )?;

        for layer in (0..self.config.layers).rev() {
            dout = match &saved.layers[layer] {
                LayerActs::Transformer(acts) => self.transformer_backward(layer, acts, &dout, t)?,
                LayerActs::Mamba(acts) => self.mamba_backward(layer, acts, &dout, t)?,
            };
        }

        launch!(
            self.device,
            "embed_bwd",
            blocks_for(d, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dout.ptr(),
            saved.ids.ptr(),
            self.grad_at(0),
            d as i32,
            t as i32
        )?;
        Ok(loss)
    }

    /// Backward of one transformer block: the gradient with respect to its input, given the
    /// gradient with respect to its output.
    fn transformer_backward(
        &self,
        layer: usize,
        acts: &TransformerActs,
        dout: &Buf,
        t: usize,
    ) -> Result<Buf, CudaError> {
        let d = self.config.dim;
        let heads = self.config.heads;
        let hidden = self.config.hidden;
        let at = |pos: usize| self.block(layer, pos);

        // MLP branch: x_out = x2 + m2, m2 = GELU(h2·W1 + b1)·W2 + b2.
        self.bias_grad(dout, at(B2), t, d)?;
        self.device.gemm_ex(
            Operand::trans(acts.g.ptr()),
            Operand::plain(dout.ptr()),
            self.grad_at(at(W2)),
            (hidden, t, d),
            1.0,
        )?;
        let dg = self.alloc(t * hidden)?;
        self.device.gemm_ex(
            Operand::plain(dout.ptr()),
            Operand::trans(self.tensor(at(W2))),
            dg.ptr(),
            (t, d, hidden),
            0.0,
        )?;
        launch!(
            self.device,
            "gelu_bwd",
            blocks_for(t * hidden, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            acts.m1.ptr(),
            dg.ptr(),
            (t * hidden) as i32
        )?;
        self.bias_grad(&dg, at(B1), t, hidden)?;
        self.device.gemm_ex(
            Operand::trans(acts.h2.ptr()),
            Operand::plain(dg.ptr()),
            self.grad_at(at(W1)),
            (d, t, hidden),
            1.0,
        )?;
        let dh2 = self.alloc(t * d)?;
        self.device.gemm_ex(
            Operand::plain(dg.ptr()),
            Operand::trans(self.tensor(at(W1))),
            dh2.ptr(),
            (t, hidden, d),
            0.0,
        )?;
        let dx2_norm = self.rms_norm_bwd(&acts.x2, at(LN2), &dh2, at(LN2), t, d)?;
        let dx2 = self.add(dout, &dx2_norm, t * d)?;

        // Attention branch: x2 = x_in + attn·Wo.
        self.device.gemm_ex(
            Operand::trans(acts.attn.ptr()),
            Operand::plain(dx2.ptr()),
            self.grad_at(at(WO)),
            (d, t, d),
            1.0,
        )?;
        let dattn = self.alloc(t * d)?;
        self.device.gemm_ex(
            Operand::plain(dx2.ptr()),
            Operand::trans(self.tensor(at(WO))),
            dattn.ptr(),
            (t, d, d),
            0.0,
        )?;
        let ds = self.alloc(heads * t * t)?;
        launch!(
            self.device,
            "attn_dp_ds",
            blocks_for(t * heads, ROW_BLOCK),
            ROW_BLOCK,
            0,
            acts.probs.ptr(),
            dattn.ptr(),
            acts.v.ptr(),
            ds.ptr(),
            t as i32,
            d as i32,
            heads as i32
        )?;
        let dq = self.alloc(t * d)?;
        let dk = self.alloc(t * d)?;
        let dv = self.alloc(t * d)?;
        launch!(
            self.device,
            "attn_dq",
            blocks_for(t * heads, ROW_BLOCK),
            ROW_BLOCK,
            0,
            ds.ptr(),
            acts.k.ptr(),
            dq.ptr(),
            t as i32,
            d as i32,
            heads as i32
        )?;
        launch!(
            self.device,
            "attn_dkdv",
            blocks_for(t * heads, ROW_BLOCK),
            ROW_BLOCK,
            0,
            acts.probs.ptr(),
            ds.ptr(),
            acts.q.ptr(),
            dattn.ptr(),
            dk.ptr(),
            dv.ptr(),
            t as i32,
            d as i32,
            heads as i32
        )?;

        // Projections q, k, v = h·W: each weight gradient is hᵀ·dproj. The input gradient
        // sums dproj·Wᵀ over the three, the first writing and the others accumulating.
        let projections = [(WQ, &dq), (WK, &dk), (WV, &dv)];
        for (pos, dproj) in projections {
            self.device.gemm_ex(
                Operand::trans(acts.h.ptr()),
                Operand::plain(dproj.ptr()),
                self.grad_at(at(pos)),
                (d, t, d),
                1.0,
            )?;
        }
        let dh = self.alloc(t * d)?;
        for (n, (pos, dproj)) in projections.into_iter().enumerate() {
            self.device.gemm_ex(
                Operand::plain(dproj.ptr()),
                Operand::trans(self.tensor(at(pos))),
                dh.ptr(),
                (t, d, d),
                if n == 0 { 0.0 } else { 1.0 },
            )?;
        }
        let dxn = self.rms_norm_bwd(&acts.x_in, at(LN1), &dh, at(LN1), t, d)?;
        self.add(&dx2, &dxn, t * d)
    }

    /// Backward of one Mamba block: the gradient with respect to its input, given the gradient
    /// with respect to its output. The selective scan runs BPTT on the device, one thread per
    /// channel; its B and C gradients are summed over channels afterwards.
    fn mamba_backward(
        &self,
        layer: usize,
        acts: &MambaActs,
        dout: &Buf,
        t: usize,
    ) -> Result<Buf, CudaError> {
        let d = self.config.dim;
        let n = self.config.state;
        let nd = t * d;
        let at = |pos: usize| self.block(layer, pos);

        // Output projection and gate: x_out = x_in + gated·W_o + b_o, gated = y · SiLU(z).
        self.bias_grad(dout, at(MB_OB), t, d)?;
        self.device.gemm_ex(
            Operand::trans(acts.gated.ptr()),
            Operand::plain(dout.ptr()),
            self.grad_at(at(MB_OW)),
            (d, t, d),
            1.0,
        )?;
        let dgated = self.alloc(nd)?;
        self.device.gemm_ex(
            Operand::plain(dout.ptr()),
            Operand::trans(self.tensor(at(MB_OW))),
            dgated.ptr(),
            (t, d, d),
            0.0,
        )?;
        let dy = self.alloc(nd)?;
        self.mul(&dgated, &acts.g, &dy, nd)?;
        let dg = self.alloc(nd)?;
        self.mul(&dgated, &acts.y, &dg, nd)?;
        let dz = self.alloc(nd)?;
        self.unary_bwd("silu_bwd", acts.z.ptr(), dg.ptr(), dz.ptr(), nd)?;

        // Skip path: y = y_scan + xc · d_skip.
        let dxc_skip = self.alloc(nd)?;
        launch!(
            self.device,
            "mul_row",
            blocks_for(nd, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dy.ptr(),
            self.tensor(at(MB_DSKIP)),
            dxc_skip.ptr(),
            d as i32,
            nd as i32
        )?;
        let dy_xc = self.alloc(nd)?;
        self.mul(&dy, &acts.xc, &dy_xc, nd)?;
        self.bias_grad(&dy_xc, at(MB_DSKIP), t, d)?;

        // Selective scan, backward. dA and the carry start at zero; each channel writes its own
        // slab of the B and C gradients.
        let du_scan = self.alloc(nd)?;
        let ddelta = self.alloc(nd)?;
        let da = self.device.zeros(d * n)?;
        let carry = self.device.zeros(d * n)?;
        let db_part = self.alloc(d * t * n)?;
        let dc_part = self.alloc(d * t * n)?;
        launch!(
            self.device,
            "scan_bwd",
            blocks_for(d, ROW_BLOCK),
            ROW_BLOCK,
            0,
            acts.xc.ptr(),
            acts.delta.ptr(),
            acts.a.ptr(),
            acts.bm.ptr(),
            acts.cm.ptr(),
            acts.hs.ptr(),
            dy.ptr(),
            du_scan.ptr(),
            ddelta.ptr(),
            da.ptr(),
            db_part.ptr(),
            dc_part.ptr(),
            carry.ptr(),
            t as i32,
            d as i32,
            n as i32
        )?;
        let db = self.alloc(t * n)?;
        let dc = self.alloc(t * n)?;
        launch!(
            self.device,
            "reduce_over_d",
            blocks_for(t * n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            db_part.ptr(),
            db.ptr(),
            t as i32,
            d as i32,
            n as i32
        )?;
        launch!(
            self.device,
            "reduce_over_d",
            blocks_for(t * n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dc_part.ptr(),
            dc.ptr(),
            t as i32,
            d as i32,
            n as i32
        )?;
        // A = -exp(a_log), so d(a_log) = dA · A.
        launch!(
            self.device,
            "neg_exp_bwd_acc",
            blocks_for(d * n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            da.ptr(),
            acts.a.ptr(),
            self.grad_at(at(MB_ALOG)),
            (d * n) as i32
        )?;

        // delta = softplus(dpre).
        let ddpre = self.alloc(nd)?;
        self.unary_bwd(
            "softplus_bwd",
            acts.dpre.ptr(),
            ddelta.ptr(),
            ddpre.ptr(),
            nd,
        )?;

        // The projections of xc: dpre, B and C.
        self.device.gemm_ex(
            Operand::trans(acts.xc.ptr()),
            Operand::plain(ddpre.ptr()),
            self.grad_at(at(MB_DW)),
            (d, t, d),
            1.0,
        )?;
        self.bias_grad(&ddpre, at(MB_DB), t, d)?;
        self.device.gemm_ex(
            Operand::trans(acts.xc.ptr()),
            Operand::plain(db.ptr()),
            self.grad_at(at(MB_BW)),
            (d, t, n),
            1.0,
        )?;
        self.bias_grad(&db, at(MB_BB), t, n)?;
        self.device.gemm_ex(
            Operand::trans(acts.xc.ptr()),
            Operand::plain(dc.ptr()),
            self.grad_at(at(MB_CW)),
            (d, t, n),
            1.0,
        )?;
        self.bias_grad(&dc, at(MB_CB), t, n)?;

        // Gradient with respect to xc: the scan input, the skip, and the three projections.
        let dxc = self.add(&du_scan, &dxc_skip, nd)?;
        self.device.gemm_ex(
            Operand::plain(ddpre.ptr()),
            Operand::trans(self.tensor(at(MB_DW))),
            dxc.ptr(),
            (t, d, d),
            1.0,
        )?;
        self.device.gemm_ex(
            Operand::plain(db.ptr()),
            Operand::trans(self.tensor(at(MB_BW))),
            dxc.ptr(),
            (t, n, d),
            1.0,
        )?;
        self.device.gemm_ex(
            Operand::plain(dc.ptr()),
            Operand::trans(self.tensor(at(MB_CW))),
            dxc.ptr(),
            (t, n, d),
            1.0,
        )?;

        // xc = SiLU(conv), and conv is the causal depthwise conv of xp.
        let dconv = self.alloc(nd)?;
        self.unary_bwd("silu_bwd", acts.conv.ptr(), dxc.ptr(), dconv.ptr(), nd)?;
        self.bias_grad(&dconv, at(MB_CONV_B), t, d)?;
        launch!(
            self.device,
            "conv1d_bwd_w",
            blocks_for(CONV_K * d, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dconv.ptr(),
            acts.xp.ptr(),
            self.grad_at(at(MB_CONV)),
            t as i32,
            d as i32,
            CONV_K as i32
        )?;
        let dxp = self.alloc(nd)?;
        launch!(
            self.device,
            "conv1d_bwd_x",
            blocks_for(nd, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            dconv.ptr(),
            self.tensor(at(MB_CONV)),
            dxp.ptr(),
            t as i32,
            d as i32,
            CONV_K as i32
        )?;

        // xp = u·x_w + x_b and z = u·z_w + z_b.
        self.bias_grad(&dxp, at(MB_XB), t, d)?;
        self.device.gemm_ex(
            Operand::trans(acts.u.ptr()),
            Operand::plain(dxp.ptr()),
            self.grad_at(at(MB_XW)),
            (d, t, d),
            1.0,
        )?;
        self.bias_grad(&dz, at(MB_ZB), t, d)?;
        self.device.gemm_ex(
            Operand::trans(acts.u.ptr()),
            Operand::plain(dz.ptr()),
            self.grad_at(at(MB_ZW)),
            (d, t, d),
            1.0,
        )?;
        let du = self.alloc(nd)?;
        self.device.gemm_ex(
            Operand::plain(dxp.ptr()),
            Operand::trans(self.tensor(at(MB_XW))),
            du.ptr(),
            (t, d, d),
            0.0,
        )?;
        self.device.gemm_ex(
            Operand::plain(dz.ptr()),
            Operand::trans(self.tensor(at(MB_ZW))),
            du.ptr(),
            (t, d, d),
            1.0,
        )?;

        // u = RMSNorm(x_in), and x_out = x_in + the branch.
        let dxn = self.rms_norm_bwd(&acts.x_in, at(MB_NORM), &du, at(MB_NORM), t, d)?;
        self.add(dout, &dxn, nd)
    }

    /// Element-wise backward kernel `name`: `dx = f'(pre) · dy` over `n` values.
    fn unary_bwd(
        &self,
        name: &'static str,
        pre: DevPtr,
        dy: DevPtr,
        dx: DevPtr,
        n: usize,
    ) -> Result<(), CudaError> {
        launch!(
            self.device,
            name,
            blocks_for(n, ELEM_BLOCK),
            ELEM_BLOCK,
            0,
            pre,
            dy,
            dx,
            n as i32
        )
    }

    /// Mean cross-entropy of `ids` against `targets`, without touching the gradients. For
    /// evaluation on held-out data.
    pub fn loss(&self, ids: &[usize], targets: &[usize]) -> Result<f32, CudaError> {
        if ids.len() != targets.len() {
            return Err(invalid("one target per input"));
        }
        self.check_ids(ids)?;
        if let Some(bad) = targets.iter().find(|&&t| t >= self.config.vocab) {
            return Err(invalid(format!("target {bad} is outside the vocabulary")));
        }
        let t = targets.len();
        let saved = self.forward_saved(ids)?;
        let targets_i32: Vec<i32> = targets.iter().map(|&i| i as i32).collect();
        let tgt = self.device.upload_ids(&targets_i32)?;
        // The kernel also writes d(logits); with a zero scale that is all zeros, and unused.
        let dlogits = self.alloc(t * self.config.vocab)?;
        let nll = self.alloc(t)?;
        launch!(
            self.device,
            "cross_entropy_bwd",
            blocks_for(t, ROW_BLOCK),
            ROW_BLOCK,
            0,
            saved.logits.ptr(),
            tgt.ptr(),
            dlogits.ptr(),
            nll.ptr(),
            t as i32,
            self.config.vocab as i32,
            0.0f32
        )?;
        Ok(nll.read_f32()?.iter().sum::<f32>() / t as f32)
    }

    /// Mean cross-entropy of `ids` against `targets`, with the gradient scaled by `scale` added
    /// to the gradient buffer. Returns the mean loss (unscaled).
    ///
    /// For a batch, call this once per sequence with `scale = 1 / sequences`, then read
    /// [`GpuLm::grads`] once.
    pub fn loss_and_grad(
        &self,
        ids: &[usize],
        targets: &[usize],
        scale: f32,
    ) -> Result<f32, CudaError> {
        if ids.len() != targets.len() {
            return Err(invalid("one target per input"));
        }
        self.check_ids(ids)?;
        if let Some(bad) = targets.iter().find(|&&t| t >= self.config.vocab) {
            return Err(invalid(format!("target {bad} is outside the vocabulary")));
        }
        let saved = self.forward_saved(ids)?;
        self.backward(&saved, targets, scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};

    /// The device, or `None` when the machine has none. With `TPT_GPU_REQUIRED=1` a missing
    /// device fails the test instead of skipping it, so a CI runner that should have a GPU
    /// cannot pass by silently skipping.
    fn device_or_skip() -> Option<Rc<Device>> {
        match Device::open(0) {
            Ok(d) => Some(d),
            Err(e) => {
                if std::env::var("TPT_GPU_REQUIRED").as_deref() == Ok("1") {
                    panic!("TPT_GPU_REQUIRED=1 but no device: {e}");
                }
                eprintln!("no GPU ({e}); skipping");
                None
            }
        }
    }

    fn transformer(vocab: usize, dim: usize, hidden: usize, heads: usize, layers: usize) -> TinyLm {
        TinyLm::new(
            LmConfig {
                vocab,
                dim,
                heads,
                hidden,
                state: 1,
                layers,
                arch: Arch::Transformer,
            },
            7,
        )
    }

    /// Largest absolute difference, and the largest magnitude, between two vectors.
    fn max_diff(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let diff = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        (diff, scale)
    }

    #[test]
    fn device_matmul_matches_the_cpu_reference() {
        let Some(dev) = device_or_skip() else { return };
        let (m, k, n) = (17usize, 23usize, 9usize);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 7 % 13) as f32) * 0.1 - 0.6)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5 % 11) as f32) * 0.2 - 1.0)
            .collect();
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    want[i * n + j] += a[i * k + p] * b[p * n + j];
                }
            }
        }
        let da = dev.upload(&a).unwrap();
        let db = dev.upload(&b).unwrap();
        let dc = dev.alloc(m * n).unwrap();
        dev.gemm(da.ptr(), db.ptr(), dc.ptr(), m, k, n).unwrap();
        let got = dc.read_f32().unwrap();
        let (diff, scale) = max_diff(&got, &want);
        assert!(
            diff <= 1e-4 * scale.max(1.0),
            "gemm error {diff} at scale {scale}"
        );
    }

    #[test]
    fn transposed_gemm_variants_match_the_cpu_reference() {
        let Some(dev) = device_or_skip() else { return };
        let (m, k, n) = (5usize, 7usize, 4usize);
        // Logical A is m×k and B is k×n. The stored copies of transposed operands are built below.
        let a_log: Vec<f32> = (0..m * k)
            .map(|i| ((i * 3 % 7) as f32) * 0.3 - 0.9)
            .collect();
        let b_log: Vec<f32> = (0..k * n)
            .map(|i| ((i * 5 % 9) as f32) * 0.2 - 0.8)
            .collect();
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for p in 0..k {
                for j in 0..n {
                    want[i * n + j] += a_log[i * k + p] * b_log[p * n + j];
                }
            }
        }
        // Stored row-major: Aᵀ is k×m and Bᵀ is n×k.
        let mut a_t = vec![0.0f32; k * m];
        for i in 0..m {
            for p in 0..k {
                a_t[p * m + i] = a_log[i * k + p];
            }
        }
        let mut b_t = vec![0.0f32; n * k];
        for p in 0..k {
            for j in 0..n {
                b_t[j * k + p] = b_log[p * n + j];
            }
        }
        let da = dev.upload(&a_log).unwrap();
        let dat = dev.upload(&a_t).unwrap();
        let db = dev.upload(&b_log).unwrap();
        let dbt = dev.upload(&b_t).unwrap();
        let out = dev.alloc(m * n).unwrap();
        for (a, b) in [
            (Operand::plain(da.ptr()), Operand::plain(db.ptr())),
            (Operand::trans(dat.ptr()), Operand::plain(db.ptr())),
            (Operand::plain(da.ptr()), Operand::trans(dbt.ptr())),
            (Operand::trans(dat.ptr()), Operand::trans(dbt.ptr())),
        ] {
            out.clear().unwrap();
            dev.gemm_ex(a, b, out.ptr(), (m, k, n), 0.0).unwrap();
            let (diff, scale) = max_diff(&out.read_f32().unwrap(), &want);
            assert!(diff <= 1e-4 * scale.max(1.0), "gemm error {diff}");
        }
        // beta = 1 accumulates onto what is there.
        dev.gemm_ex(
            Operand::plain(da.ptr()),
            Operand::plain(db.ptr()),
            out.ptr(),
            (m, k, n),
            1.0,
        )
        .unwrap();
        let doubled: Vec<f32> = want.iter().map(|v| 2.0 * v).collect();
        let (diff, scale) = max_diff(&out.read_f32().unwrap(), &doubled);
        assert!(diff <= 1e-4 * scale.max(1.0), "accumulate error {diff}");
    }

    #[test]
    fn transformer_logits_match_the_cpu_model() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(50, 32, 64, 4, 2);
        let ids: Vec<usize> = (0..24).map(|i| (i * 11 + 3) % 50).collect();
        let want = model.logits(&ids);
        let gpu = GpuLm::new(&dev, &model).unwrap();
        let got = gpu.logits(&ids).unwrap();
        assert_eq!(got.len(), want.len());
        let (diff, scale) = max_diff(&got, &want);
        // Guard against a trivial pass on near-zero logits.
        assert!(
            scale > 1e-2,
            "logits too small to be a meaningful check (scale {scale})"
        );
        assert!(
            diff <= 1e-3 * scale.max(1.0),
            "GPU logits differ from the CPU by {diff} (logit scale {scale})"
        );
    }

    #[test]
    fn deeper_model_and_longer_context_still_match() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(64, 48, 96, 3, 3);
        let ids: Vec<usize> = (0..60).map(|i| (i * 17 + 5) % 64).collect();
        let want = model.logits(&ids);
        let got = GpuLm::new(&dev, &model).unwrap().logits(&ids).unwrap();
        let (diff, scale) = max_diff(&got, &want);
        assert!(
            diff <= 1e-3 * scale.max(1.0),
            "error {diff} at scale {scale}"
        );
    }

    #[test]
    fn a_single_token_is_supported() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(20, 16, 32, 2, 1);
        let want = model.logits(&[4]);
        let got = GpuLm::new(&dev, &model).unwrap().logits(&[4]).unwrap();
        let (diff, scale) = max_diff(&got, &want);
        assert!(diff <= 1e-3 * scale.max(1.0));
    }

    #[test]
    fn out_of_range_ids_are_refused_before_any_launch() {
        let Some(dev) = device_or_skip() else { return };
        let gpu = GpuLm::new(&dev, &transformer(10, 8, 16, 2, 1)).unwrap();
        assert!(matches!(gpu.logits(&[3, 10]), Err(CudaError::Invalid(_))));
        assert!(matches!(gpu.logits(&[]), Err(CudaError::Invalid(_))));
        assert!(matches!(
            gpu.loss_and_grad(&[1, 2], &[3, 10], 1.0),
            Err(CudaError::Invalid(_))
        ));
    }

    #[test]
    fn rwkv_is_not_lowered_yet() {
        let Some(dev) = device_or_skip() else { return };
        let model = TinyLm::new(
            LmConfig {
                vocab: 10,
                dim: 8,
                heads: 1,
                hidden: 8,
                state: 2,
                layers: 1,
                arch: Arch::Rwkv,
            },
            1,
        );
        assert!(matches!(
            GpuLm::new(&dev, &model),
            Err(CudaError::Invalid(_))
        ));
    }

    fn mamba(vocab: usize, dim: usize, state: usize, layers: usize) -> TinyLm {
        TinyLm::new(
            LmConfig {
                vocab,
                dim,
                heads: 1,
                hidden: dim,
                state,
                layers,
                arch: Arch::Mamba,
            },
            11,
        )
    }

    #[test]
    fn mamba_logits_match_the_cpu_model() {
        let Some(dev) = device_or_skip() else { return };
        let model = mamba(30, 16, 4, 2);
        let ids: Vec<usize> = (0..20).map(|i| (i * 7 + 1) % 30).collect();
        let want = model.logits(&ids);
        let got = GpuLm::new(&dev, &model).unwrap().logits(&ids).unwrap();
        let (diff, scale) = max_diff(&got, &want);
        assert!(
            scale > 1e-2,
            "logits too small to be a meaningful check (scale {scale})"
        );
        assert!(
            diff <= 1e-3 * scale.max(1.0),
            "mamba logits differ by {diff} at scale {scale}"
        );
    }

    #[test]
    fn mamba_gradients_match_the_cpu() {
        check_model_grads(&mamba(30, 16, 4, 2), 12);
    }

    /// Gradients against the CPU tape, for one sequence, at a given transformer shape.
    fn check_grads(vocab: usize, dim: usize, hidden: usize, heads: usize, layers: usize, t: usize) {
        check_model_grads(&transformer(vocab, dim, hidden, heads, layers), t);
    }

    /// Gradients against the CPU tape for one sequence of `t` tokens, per parameter tensor.
    fn check_model_grads(model: &TinyLm, t: usize) {
        let Some(dev) = device_or_skip() else { return };
        let vocab = model.config().vocab;
        let ids: Vec<usize> = (0..t).map(|i| (i * 13 + 1) % vocab).collect();
        let targets: Vec<usize> = (0..t).map(|i| (i * 7 + 4) % vocab).collect();
        let mut want = vec![0.0f32; model.num_params()];
        let want_loss = model.loss_and_grad(&ids, &targets, &mut want);

        let gpu = GpuLm::new(&dev, model).unwrap();
        let loss = gpu.loss_and_grad(&ids, &targets, 1.0).unwrap();
        let got = gpu.grads().unwrap();

        assert!(
            (loss - want_loss).abs() <= 1e-4 * want_loss.abs().max(1.0),
            "loss {loss} vs CPU {want_loss}"
        );
        // Checked tensor by tensor, so a small gradient cannot hide under a large one.
        let mut offset = 0;
        for (index, (rows, cols)) in tensor_shapes(&model.config()).into_iter().enumerate() {
            let range = offset..offset + rows * cols;
            offset += rows * cols;
            let (diff, scale) = max_diff(&got[range.clone()], &want[range]);
            assert!(
                diff <= 2e-3 * scale + 1e-7,
                "tensor {index}: gradient error {diff} against its largest value {scale}"
            );
        }
        assert_eq!(offset, model.num_params());
    }

    #[test]
    fn one_layer_gradients_match_the_cpu() {
        check_grads(40, 16, 32, 2, 1, 12);
    }

    #[test]
    fn deep_gradients_match_the_cpu() {
        check_grads(50, 24, 48, 3, 3, 20);
    }

    #[test]
    fn a_batch_accumulates_the_mean_of_its_sequences() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(30, 16, 32, 2, 2);
        let seqs: Vec<(Vec<usize>, Vec<usize>)> = (0..3)
            .map(|s| {
                let ids: Vec<usize> = (0..10).map(|i| (i * 5 + s * 11) % 30).collect();
                let targets: Vec<usize> = (0..10).map(|i| (i * 3 + s + 1) % 30).collect();
                (ids, targets)
            })
            .collect();
        // CPU reference: the mean of the per-sequence gradients, as train_step_batch computes it.
        let n_seq = seqs.len() as f32;
        let mut want = vec![0.0f32; model.num_params()];
        let mut want_loss = 0.0f32;
        for (ids, targets) in &seqs {
            let mut g = vec![0.0f32; model.num_params()];
            want_loss += model.loss_and_grad(ids, targets, &mut g) / n_seq;
            for (w, v) in want.iter_mut().zip(&g) {
                *w += v / n_seq;
            }
        }

        let gpu = GpuLm::new(&dev, &model).unwrap();
        gpu.clear_grads().unwrap();
        let mut loss = 0.0f32;
        for (ids, targets) in &seqs {
            loss += gpu.loss_and_grad(ids, targets, 1.0 / n_seq).unwrap() / n_seq;
        }
        let got = gpu.grads().unwrap();
        assert!((loss - want_loss).abs() <= 1e-4 * want_loss.abs().max(1.0));
        let (diff, scale) = max_diff(&got, &want);
        assert!(
            diff <= 2e-3 * scale,
            "batch gradient error {diff} against {scale}"
        );
    }

    /// Repeated runs give bit-identical gradients: no atomics, fixed reduction orders. Repeated
    /// tokens in the input matter here, since they are the case that could be summed in any order.
    #[test]
    fn gradients_are_bit_reproducible() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(12, 16, 32, 2, 2);
        let ids: Vec<usize> = (0..16).map(|i| (i * 3) % 4).collect();
        let targets: Vec<usize> = (0..16).map(|i| (i * 5 + 1) % 12).collect();
        let gpu = GpuLm::new(&dev, &model).unwrap();
        let mut runs = Vec::new();
        for _ in 0..3 {
            gpu.clear_grads().unwrap();
            gpu.loss_and_grad(&ids, &targets, 1.0).unwrap();
            runs.push(gpu.grads().unwrap());
        }
        for run in &runs[1..] {
            let same = run
                .iter()
                .zip(&runs[0])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "gradients differ between runs");
        }
    }

    #[test]
    fn evaluation_loss_matches_the_cpu() {
        let Some(dev) = device_or_skip() else { return };
        let model = transformer(40, 16, 32, 2, 2);
        let ids: Vec<usize> = (0..14).map(|i| (i * 9 + 2) % 40).collect();
        let targets: Vec<usize> = (0..14).map(|i| (i * 4 + 3) % 40).collect();
        let want = model.loss(&ids, &targets);
        let got = GpuLm::new(&dev, &model)
            .unwrap()
            .loss(&ids, &targets)
            .unwrap();
        assert!(
            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
            "loss {got} vs CPU {want}"
        );
    }

    #[test]
    fn updated_params_give_the_cpu_loss() {
        let Some(dev) = device_or_skip() else { return };
        let mut model = transformer(30, 16, 32, 2, 1);
        let gpu = GpuLm::new(&dev, &model).unwrap();
        let ids: Vec<usize> = (0..10).map(|i| (i * 5) % 30).collect();
        let targets: Vec<usize> = (0..10).map(|i| (i * 3 + 1) % 30).collect();
        // Take a plain gradient step on both and check they agree on the next loss.
        let mut g = vec![0.0f32; model.num_params()];
        model.loss_and_grad(&ids, &targets, &mut g);
        for (p, gi) in model.params_mut().iter_mut().zip(&g) {
            *p -= 0.1 * gi;
        }
        gpu.set_params(model.params()).unwrap();
        gpu.clear_grads().unwrap();
        let gpu_loss = gpu.loss_and_grad(&ids, &targets, 1.0).unwrap();
        let cpu_loss = model.loss(&ids, &targets);
        assert!((gpu_loss - cpu_loss).abs() <= 1e-4 * cpu_loss.abs().max(1.0));
    }
}

/// Timing for the training shape. Ignored by default; run in release with `--ignored`.
#[cfg(test)]
mod bench {
    use super::*;
    use std::time::Instant;
    use tpt_llm_grad::lm::{Arch, LmConfig, TinyLm};

    /// Uses the shape of the first real training run (dim 320, 6 layers, context 128).
    #[test]
    #[ignore]
    fn gpu_and_cpu_time_for_the_training_shape() {
        let dev = Device::open(0).expect("a CUDA device");
        let model = TinyLm::new(
            LmConfig {
                vocab: 2048,
                dim: 320,
                heads: 4,
                hidden: 1280,
                state: 1,
                layers: 6,
                arch: Arch::Transformer,
            },
            3,
        );
        let ids: Vec<usize> = (0..128).map(|i| (i * 37 + 11) % 2048).collect();
        let targets: Vec<usize> = (0..128).map(|i| (i * 41 + 5) % 2048).collect();
        let gpu = GpuLm::new(&dev, &model).unwrap();
        let _ = gpu.logits(&ids).unwrap();
        let _ = gpu.loss_and_grad(&ids, &targets, 1.0).unwrap(); // warm-up

        let runs = 10;
        let t = Instant::now();
        for _ in 0..runs {
            let _ = gpu.logits(&ids).unwrap();
        }
        let fwd_ms = t.elapsed().as_secs_f64() * 1000.0 / runs as f64;

        gpu.clear_grads().unwrap();
        let t = Instant::now();
        for _ in 0..runs {
            let _ = gpu.loss_and_grad(&ids, &targets, 1.0).unwrap();
        }
        gpu.grads().unwrap();
        let step_ms = t.elapsed().as_secs_f64() * 1000.0 / runs as f64;

        let mut g = vec![0.0f32; model.num_params()];
        let t = Instant::now();
        let _ = model.loss_and_grad(&ids, &targets, &mut g);
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "128 tokens, {} params: GPU forward {fwd_ms:.1} ms, GPU forward+backward {step_ms:.1} ms, CPU forward+backward {cpu_ms:.0} ms ({:.1}x)",
            model.num_params(),
            cpu_ms / step_ms
        );
    }
}
