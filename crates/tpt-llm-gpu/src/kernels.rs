//! The CUDA C kernels for the transformer forward pass. They are compiled at runtime with NVRTC
//! (see `cuda.rs`), so no CUDA toolkit is needed to build this crate.
//!
//! Every kernel here is checked against the CPU result in `forward::tests`. Matrix products do
//! not live here: they run through cuBLAS.
//!
//! Layout: all matrices are row-major f32, as in `tpt_llm_grad::Tape`. Token ids are i32.

/// Names of the kernels in [`SOURCE`], looked up once when a device opens.
pub const KERNEL_NAMES: &[&str] = &[
    "embed_gather",
    "rms_norm",
    "add_into",
    "bias_add",
    "gelu_out",
    "gelu_bwd",
    "bias_grad",
    "rms_norm_bwd",
    "rms_gain_bwd",
    "cross_entropy_bwd",
    "embed_bwd",
    "attn_probs",
    "attn_out",
    "attn_dp_ds",
    "attn_dq",
    "attn_dkdv",
    "conv1d_fwd",
    "conv1d_bwd_x",
    "conv1d_bwd_w",
    "silu_out",
    "silu_bwd",
    "softplus_out",
    "softplus_bwd",
    "neg_exp",
    "neg_exp_bwd_acc",
    "mul_into",
    "mul_row",
    "scan_fwd",
    "scan_bwd",
    "reduce_over_d",
    "shift_mix",
    "shift_mix_bwd_x",
    "shift_mix_bwd_mix",
    "exp_out",
    "exp_bwd_acc",
    "sigmoid_out",
    "sigmoid_bwd",
    "relu_sq_out",
    "relu_sq_bwd",
    "wkv_fwd",
    "wkv_bwd",
];

/// Threads per block for the row kernels. Must be a power of two (rms_norm reduces by halving).
pub const ROW_BLOCK: u32 = 128;
/// Threads per block for the element-wise kernels.
pub const ELEM_BLOCK: u32 = 256;

/// The CUDA C source.
pub const SOURCE: &str = r#"
// One block per token: out[t, :] = table[ids[t], :].
extern "C" __global__ void embed_gather(const float* table, const int* ids, float* out, int dim) {
    const float* row = table + (size_t)ids[blockIdx.x] * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        out[(size_t)blockIdx.x * dim + c] = row[c];
    }
}

// One block per row: y = x / sqrt(mean(x^2) + eps) * gain. Matches tpt_llm_grad::Tape::rms_norm.
// Launch with blockDim.x a power of two and shared memory of blockDim.x floats.
extern "C" __global__ void rms_norm(const float* x, const float* gain, float* y, int dim, float eps) {
    extern __shared__ float partial[];
    const float* xr = x + (size_t)blockIdx.x * dim;
    float s = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        s += xr[c] * xr[c];
    }
    partial[threadIdx.x] = s;
    __syncthreads();
    for (unsigned int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            partial[threadIdx.x] += partial[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(partial[0] / (float)dim + eps);
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        y[(size_t)blockIdx.x * dim + c] = xr[c] * inv * gain[c];
    }
}

// out = a + b, element-wise. out may alias a.
extern "C" __global__ void add_into(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// x[i, j] += bias[j] for a row-major matrix with `cols` columns and `n` = rows * cols elements.
extern "C" __global__ void bias_add(float* x, const float* bias, int cols, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += bias[i % cols];
    }
}

// out = gelu(in), out-of-place (the training forward keeps the pre-activation).
extern "C" __global__ void gelu_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = 0.7978845608f;
        float v = in[i];
        out[i] = 0.5f * v * (1.0f + tanhf(c * (v + 0.044715f * v * v * v)));
    }
}

// dy = dy * gelu'(pre), in place. gelu' of the tanh approximation.
extern "C" __global__ void gelu_bwd(const float* pre, float* dy, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = 0.7978845608f;
        float v = pre[i];
        float u = c * (v + 0.044715f * v * v * v);
        float t = tanhf(u);
        float dudv = c * (1.0f + 3.0f * 0.044715f * v * v);
        float d = 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * dudv;
        dy[i] *= d;
    }
}

// grad[c] += sum over rows of dy[r, c]. One thread per column.
extern "C" __global__ void bias_grad(const float* dy, float* grad, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) {
        float s = 0.0f;
        for (int r = 0; r < rows; r++) {
            s += dy[(size_t)r * cols + c];
        }
        grad[c] += s;
    }
}

// Backward of rms_norm, one block per row. dx = gain*inv*dy - x*inv^3/dim * sum(dy*gain*x). The
// row's inv is written to inv_out[row] for rms_gain_bwd. Launch with blockDim.x a power of two and
// blockDim.x floats of shared memory.
extern "C" __global__ void rms_norm_bwd(const float* x, const float* gain, const float* dy,
                                        float* dx, float* inv_out, int dim, float eps) {
    extern __shared__ float partial[];
    const size_t base = (size_t)blockIdx.x * dim;
    const float* xr = x + base;
    const float* dyr = dy + base;
    float* dxr = dx + base;

    float s = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        s += xr[c] * xr[c];
    }
    partial[threadIdx.x] = s;
    __syncthreads();
    for (unsigned int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            partial[threadIdx.x] += partial[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(partial[0] / (float)dim + eps);
    if (threadIdx.x == 0) {
        inv_out[blockIdx.x] = inv;
    }
    __syncthreads();

    s = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        s += dyr[c] * gain[c] * xr[c];
    }
    partial[threadIdx.x] = s;
    __syncthreads();
    for (unsigned int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (threadIdx.x < step) {
            partial[threadIdx.x] += partial[threadIdx.x + step];
        }
        __syncthreads();
    }
    const float dot = partial[0];

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        dxr[c] = inv * gain[c] * dyr[c] - inv * inv * inv * xr[c] * dot / (float)dim;
    }
}

// dgain[c] += sum over rows of dy[r, c] * x[r, c] * inv[r]. One thread per column, rows in a fixed
// order, so the result does not depend on scheduling.
extern "C" __global__ void rms_gain_bwd(const float* x, const float* dy, const float* inv,
                                        float* dgain, int rows, int dim) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < dim) {
        float s = 0.0f;
        for (int r = 0; r < rows; r++) {
            s += dy[(size_t)r * dim + c] * x[(size_t)r * dim + c] * inv[r];
        }
        dgain[c] += s;
    }
}

// Mean cross-entropy backward, one thread per row. Writes dlogits = (softmax - onehot) * scale
// and the row's negative log-likelihood into nll[row]. scale is batch_weight / rows.
extern "C" __global__ void cross_entropy_bwd(const float* logits, const int* targets,
                                             float* dlogits, float* nll, int rows, int vocab,
                                             float scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const float* z = logits + (size_t)r * vocab;
    float* d = dlogits + (size_t)r * vocab;
    int tg = targets[r];
    float mx = -3.402823466e38f;
    for (int c = 0; c < vocab; c++) {
        mx = fmaxf(mx, z[c]);
    }
    float sum = 0.0f;
    for (int c = 0; c < vocab; c++) {
        sum += expf(z[c] - mx);
    }
    nll[r] = logf(sum) + mx - z[tg];
    for (int c = 0; c < vocab; c++) {
        float p = expf(z[c] - mx) / sum;
        d[c] = (p - (c == tg ? 1.0f : 0.0f)) * scale;
    }
}

// dtable[ids[t], c] += dx[t, c]. One thread per column, positions in a fixed order, so repeated
// tokens are summed in the same order on every run.
extern "C" __global__ void embed_bwd(const float* dx, const int* ids, float* dtable, int dim,
                                     int rows) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < dim) {
        for (int t = 0; t < rows; t++) {
            dtable[(size_t)ids[t] * dim + c] += dx[(size_t)t * dim + c];
        }
    }
}

// Attention probabilities for the backward pass, stored per head as probs[h, i, j] (zero for
// j > i). One thread per (query position i, head h). Same arithmetic as the CPU causal attention.
extern "C" __global__ void attn_probs(const float* q, const float* k, float* probs, int t, int dim,
                                      int heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * heads) {
        return;
    }
    const int i = idx / heads;
    const int h = idx % heads;
    const int hd = dim / heads;
    const int off = h * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    float* P = probs + ((size_t)h * t + i) * t;

    float mx = -3.402823466e38f;
    for (int j = 0; j <= i; j++) {
        float dot = 0.0f;
        for (int c = 0; c < hd; c++) {
            dot += q[i * dim + off + c] * k[j * dim + off + c];
        }
        mx = fmaxf(mx, dot * scale);
    }
    float sum = 0.0f;
    for (int j = 0; j <= i; j++) {
        float dot = 0.0f;
        for (int c = 0; c < hd; c++) {
            dot += q[i * dim + off + c] * k[j * dim + off + c];
        }
        sum += expf(dot * scale - mx);
    }
    for (int j = 0; j < t; j++) {
        if (j <= i) {
            float dot = 0.0f;
            for (int c = 0; c < hd; c++) {
                dot += q[i * dim + off + c] * k[j * dim + off + c];
            }
            P[j] = expf(dot * scale - mx) / sum;
        } else {
            P[j] = 0.0f;
        }
    }
}

// out[i, head h] = sum_j probs[h, i, j] * v[j, head h]. One thread per (i, h).
extern "C" __global__ void attn_out(const float* probs, const float* v, float* out, int t, int dim,
                                    int heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * heads) {
        return;
    }
    const int i = idx / heads;
    const int h = idx % heads;
    const int hd = dim / heads;
    const int off = h * hd;
    const float* P = probs + ((size_t)h * t + i) * t;
    for (int c = 0; c < hd; c++) {
        float acc = 0.0f;
        for (int j = 0; j <= i; j++) {
            acc += P[j] * v[j * dim + off + c];
        }
        out[i * dim + off + c] = acc;
    }
}

// Gradient with respect to the scores, dS[h, i, j] = p_ij (dp_ij - sum_k p_ik dp_ik), with
// dp_ij = dout_i . v_j. One thread per (i, h).
extern "C" __global__ void attn_dp_ds(const float* probs, const float* dout, const float* v,
                                      float* ds, int t, int dim, int heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * heads) {
        return;
    }
    const int i = idx / heads;
    const int h = idx % heads;
    const int hd = dim / heads;
    const int off = h * hd;
    const float* P = probs + ((size_t)h * t + i) * t;
    float* D = ds + ((size_t)h * t + i) * t;

    float s = 0.0f;
    for (int j = 0; j <= i; j++) {
        float dp = 0.0f;
        for (int c = 0; c < hd; c++) {
            dp += dout[i * dim + off + c] * v[j * dim + off + c];
        }
        s += P[j] * dp;
    }
    for (int j = 0; j < t; j++) {
        if (j <= i) {
            float dp = 0.0f;
            for (int c = 0; c < hd; c++) {
                dp += dout[i * dim + off + c] * v[j * dim + off + c];
            }
            D[j] = P[j] * (dp - s);
        } else {
            D[j] = 0.0f;
        }
    }
}

// dq[i, head h] = scale * sum_j dS[h, i, j] * k[j, head h]. One thread per (i, h).
extern "C" __global__ void attn_dq(const float* ds, const float* k, float* dq, int t, int dim,
                                   int heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * heads) {
        return;
    }
    const int i = idx / heads;
    const int h = idx % heads;
    const int hd = dim / heads;
    const int off = h * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    const float* D = ds + ((size_t)h * t + i) * t;
    for (int c = 0; c < hd; c++) {
        float acc = 0.0f;
        for (int j = 0; j <= i; j++) {
            acc += D[j] * k[j * dim + off + c];
        }
        dq[i * dim + off + c] = scale * acc;
    }
}

// dk[j, h] = scale * sum_{i>=j} dS[h, i, j] * q[i, h] and dv[j, h] = sum_{i>=j} p[h, i, j] *
// dout[i, h]. One thread per (j, h), so no two threads write the same element.
extern "C" __global__ void attn_dkdv(const float* probs, const float* ds, const float* q,
                                     const float* dout, float* dk, float* dv, int t, int dim,
                                     int heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * heads) {
        return;
    }
    const int j = idx / heads;
    const int h = idx % heads;
    const int hd = dim / heads;
    const int off = h * hd;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int c = 0; c < hd; c++) {
        float ak = 0.0f;
        float av = 0.0f;
        for (int i = j; i < t; i++) {
            ak += ds[((size_t)h * t + i) * t + j] * q[i * dim + off + c];
            av += probs[((size_t)h * t + i) * t + j] * dout[i * dim + off + c];
        }
        dk[j * dim + off + c] = scale * ak;
        dv[j * dim + off + c] = av;
    }
}
// Causal depthwise conv over time. Tap kk (of k) looks back lag = k - 1 - kk steps; taps are
// consecutive k×d blocks in w. out[t, c] = sum_kk w[kk, c] * xp[t - lag, c] + bias[c], with terms
// before the start of the sequence taken as zero. One thread per element.
extern "C" __global__ void conv1d_fwd(const float* xp, const float* w, const float* bias, float* out,
                                      int t, int d, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * d) {
        return;
    }
    int tt = i / d;
    int c = i % d;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk++) {
        int lag = k - 1 - kk;
        if (tt >= lag) {
            acc += w[kk * d + c] * xp[(tt - lag) * d + c];
        }
    }
    out[i] = acc + bias[c];
}

// Gradient of the conv with respect to its input: dxp[s, c] = sum_kk w[kk, c] * dout[s + lag, c].
extern "C" __global__ void conv1d_bwd_x(const float* dout, const float* w, float* dxp, int t, int d,
                                       int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * d) {
        return;
    }
    int s = i / d;
    int c = i % d;
    float acc = 0.0f;
    for (int kk = 0; kk < k; kk++) {
        int src = s + (k - 1 - kk);
        if (src < t) {
            acc += w[kk * d + c] * dout[src * d + c];
        }
    }
    dxp[i] = acc;
}

// Gradient of the conv taps, accumulated: dw[kk, c] += sum_t dout[t, c] * xp[t - lag, c].
// One thread per tap element.
extern "C" __global__ void conv1d_bwd_w(const float* dout, const float* xp, float* dw, int t, int d,
                                       int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k * d) {
        return;
    }
    int kk = i / d;
    int c = i % d;
    int lag = k - 1 - kk;
    float acc = 0.0f;
    for (int tt = lag; tt < t; tt++) {
        acc += dout[tt * d + c] * xp[(tt - lag) * d + c];
    }
    dw[i] += acc;
}

// SiLU, x * sigmoid(x), out-of-place.
extern "C" __global__ void silu_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = x / (1.0f + expf(-x));
    }
}

// dx = dy * silu'(pre).
extern "C" __global__ void silu_bwd(const float* pre, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = pre[i];
        float s = 1.0f / (1.0f + expf(-x));
        dx[i] = dy[i] * (s + x * s * (1.0f - s));
    }
}

// Softplus, ln(1 + e^x), with the same large-x cut-off as tpt_llm_grad.
extern "C" __global__ void softplus_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = x > 20.0f ? x : log1pf(expf(x));
    }
}

// dx = dy * sigmoid(pre), the softplus derivative.
extern "C" __global__ void softplus_bwd(const float* pre, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] = dy[i] / (1.0f + expf(-pre[i]));
    }
}

// out = -exp(in): the Mamba state matrix A = -exp(log(-A)).
extern "C" __global__ void neg_exp(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = -expf(in[i]);
    }
}

// grad += dA * A, the chain rule through A = -exp(a_log). Accumulates.
extern "C" __global__ void neg_exp_bwd_acc(const float* dA, const float* A, float* grad, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        grad[i] += dA[i] * A[i];
    }
}

// out = a * b, element-wise.
extern "C" __global__ void mul_into(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * b[i];
    }
}

// out[i, c] = x[i, c] * w[c] for a row-major matrix with `cols` columns and n elements.
extern "C" __global__ void mul_row(const float* x, const float* w, float* out, int cols, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * w[i % cols];
    }
}

// Selective scan forward, one thread per channel dd. For each step t and state nn:
//   h[t] = exp(delta[t, dd] * A[dd, nn]) * h[t-1] + delta[t, dd] * B[t, nn] * u[t, dd]
//   y[t, dd] = sum_nn C[t, nn] * h[t]
// hs holds every h[t] (t, d, n) for the backward pass.
extern "C" __global__ void scan_fwd(const float* u, const float* delta, const float* A,
                                    const float* B, const float* C, float* y, float* hs, int t,
                                    int d, int n) {
    int dd = blockIdx.x * blockDim.x + threadIdx.x;
    if (dd >= d) {
        return;
    }
    for (int tt = 0; tt < t; tt++) {
        float dl = delta[tt * d + dd];
        float ut = u[tt * d + dd];
        float acc = 0.0f;
        for (int nn = 0; nn < n; nn++) {
            float prev = tt > 0 ? hs[((size_t)(tt - 1) * d + dd) * n + nn] : 0.0f;
            float decay = expf(dl * A[dd * n + nn]);
            float h = decay * prev + dl * B[tt * n + nn] * ut;
            hs[((size_t)tt * d + dd) * n + nn] = h;
            acc += C[tt * n + nn] * h;
        }
        y[tt * d + dd] = acc;
    }
}

// Selective scan backward (backpropagation through time), one thread per channel dd. Writes
// du[t, dd] and ddelta[t, dd] directly. dA[dd, nn] accumulates (zero it first). The B and C
// gradients are per channel: dBpart and dCpart are (d, t, n) slabs, summed by reduce_over_d.
// carry is a zeroed (d, n) scratch buffer.
extern "C" __global__ void scan_bwd(const float* u, const float* delta, const float* A,
                                    const float* B, const float* C, const float* hs,
                                    const float* dy, float* du, float* ddelta, float* dA,
                                    float* dBpart, float* dCpart, float* carry, int t, int d,
                                    int n) {
    int dd = blockIdx.x * blockDim.x + threadIdx.x;
    if (dd >= d) {
        return;
    }
    for (int tt = t - 1; tt >= 0; tt--) {
        float dl = delta[tt * d + dd];
        float ut = u[tt * d + dd];
        float gy = dy[tt * d + dd];
        float acc_u = 0.0f;
        float acc_delta = 0.0f;
        for (int nn = 0; nn < n; nn++) {
            int hi = dd * n + nn;
            float h_t = hs[((size_t)tt * d + dd) * n + nn];
            float h_prev = tt > 0 ? hs[((size_t)(tt - 1) * d + dd) * n + nn] : 0.0f;
            float gh = C[tt * n + nn] * gy + carry[hi];
            float decay = expf(dl * A[hi]);
            size_t slab = ((size_t)dd * t + tt) * n + nn;
            dCpart[slab] = gy * h_t;
            acc_delta += gh * B[tt * n + nn] * ut;
            dBpart[slab] = gh * dl * ut;
            acc_u += gh * dl * B[tt * n + nn];
            float g_decay = gh * h_prev;
            dA[hi] += g_decay * decay * dl;
            acc_delta += g_decay * decay * A[hi];
            carry[hi] = gh * decay;
        }
        du[tt * d + dd] = acc_u;
        ddelta[tt * d + dd] = acc_delta;
    }
}

// out[t, nn] = sum over channels dd of part[dd, t, nn]. One thread per (t, nn).
extern "C" __global__ void reduce_over_d(const float* part, float* out, int t, int d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * n) {
        return;
    }
    int tt = i / n;
    int nn = i % n;
    float acc = 0.0f;
    for (int dd = 0; dd < d; dd++) {
        acc += part[((size_t)dd * t + tt) * n + nn];
    }
    out[i] = acc;
}

// RWKV token shift mix: out = u + mix ⊙ (prev − u), where prev is the previous row of u (zero
// for row 0). `d` is the width and `n` the number of elements, T × d.
extern "C" __global__ void shift_mix(const float* u, const float* mix, float* out, int d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = i % d;
        float prev = i >= d ? u[i - d] : 0.0f;
        out[i] = u[i] + mix[c] * (prev - u[i]);
    }
}

// du += gradient of shift_mix with respect to u. Element i feeds out[i] (weight 1 − mix) and
// out[i + d] (weight mix), so this gathers both. Accumulates.
extern "C" __global__ void shift_mix_bwd_x(const float* dy, const float* mix, float* du, int d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int c = i % d;
        float g = dy[i] * (1.0f - mix[c]);
        if (i + d < n) {
            g += dy[i + d] * mix[c];
        }
        du[i] += g;
    }
}

// dmix[c] += sum over all rows t of dy[t, c] · (prev − u[t, c]), where prev is u[t − 1, c] and
// zero for t = 0 (row 0 still depends on mix, through −u[0]). One thread per column, in fixed row
// order, so the sum is reproducible. Accumulates.
extern "C" __global__ void shift_mix_bwd_mix(const float* dy, const float* u, float* dmix,
                                             int t, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) {
        return;
    }
    float acc = 0.0f;
    for (int tt = 0; tt < t; tt++) {
        float prev = tt >= 1 ? u[(tt - 1) * d + c] : 0.0f;
        acc += dy[tt * d + c] * (prev - u[tt * d + c]);
    }
    dmix[c] += acc;
}

// out = exp(in), element-wise.
extern "C" __global__ void exp_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = expf(in[i]);
    }
}

// grad += dy · y, the chain rule through y = exp(x). Accumulates.
extern "C" __global__ void exp_bwd_acc(const float* dy, const float* y, float* grad, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        grad[i] += dy[i] * y[i];
    }
}

// out = sigmoid(in), element-wise.
extern "C" __global__ void sigmoid_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 1.0f / (1.0f + expf(-in[i]));
    }
}

// dx = dy · y · (1 − y), where y = sigmoid(x) is the saved output.
extern "C" __global__ void sigmoid_bwd(const float* y, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] = dy[i] * y[i] * (1.0f - y[i]);
    }
}

// out = relu(in)², element-wise (the RWKV channel-mix activation).
extern "C" __global__ void relu_sq_out(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = fmaxf(in[i], 0.0f);
        out[i] = r * r;
    }
}

// dx = dy · 2·pre for pre > 0, else 0. The derivative of relu(pre)².
extern "C" __global__ void relu_sq_bwd(const float* pre, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] = pre[i] > 0.0f ? 2.0f * pre[i] * dy[i] : 0.0f;
    }
}

// The WKV logit of position j for query position tt in channel c (see tpt_llm_grad's wkv):
// k[j] − (tt − 1 − j)·rate for j < tt, and first + k[tt] for j = tt.
__device__ float wkv_logit(const float* k, const float* first, const float* rate, int tt, int j,
                           int c, int d) {
    if (j == tt) {
        return first[c] + k[tt * d + c];
    }
    return k[j * d + c] - (float)(tt - 1 - j) * rate[c];
}

// WKV forward, one thread per output element (t, c): a max-subtracted softmax over j ≤ t of the
// logits, then the weighted sum of v. Matches tpt_llm_grad::Tape::wkv.
extern "C" __global__ void wkv_fwd(const float* k, const float* v, const float* rate,
                                   const float* first, float* out, int d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int tt = i / d;
    int c = i % d;
    float mx = -3.402823466e38f;
    for (int j = 0; j <= tt; j++) {
        mx = fmaxf(mx, wkv_logit(k, first, rate, tt, j, c, d));
    }
    float sum = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j <= tt; j++) {
        float e = expf(wkv_logit(k, first, rate, tt, j, c, d) - mx);
        sum += e;
        acc += e * v[j * d + c];
    }
    out[i] = acc / sum;
}

// WKV backward, one thread per channel c, looping over the query positions tt in order. The
// thread owns column c of dk and dv and the scalars drate[c] and dfirst[c], so nothing races and
// the sums run in a fixed order. Everything accumulates (+=), so dk, dv and drate must be zeroed
// by the caller. dfirst is the gradient of the bonus, and drate that of the decay rate.
extern "C" __global__ void wkv_bwd(const float* k, const float* v, const float* rate,
                                   const float* first, const float* dy, float* dk, float* dv,
                                   float* drate, float* dfirst, int t, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) {
        return;
    }
    for (int tt = 0; tt < t; tt++) {
        float g_out = dy[tt * d + c];
        float mx = -3.402823466e38f;
        for (int j = 0; j <= tt; j++) {
            mx = fmaxf(mx, wkv_logit(k, first, rate, tt, j, c, d));
        }
        float sum = 0.0f;
        for (int j = 0; j <= tt; j++) {
            sum += expf(wkv_logit(k, first, rate, tt, j, c, d) - mx);
        }
        // dL/dπ_j = g_out · v[j]; the softmax derivative needs their π-weighted mean.
        float dot = 0.0f;
        for (int j = 0; j <= tt; j++) {
            float p = expf(wkv_logit(k, first, rate, tt, j, c, d) - mx) / sum;
            dot += p * g_out * v[j * d + c];
        }
        for (int j = 0; j <= tt; j++) {
            float p = expf(wkv_logit(k, first, rate, tt, j, c, d) - mx) / sum;
            float gj = g_out * v[j * d + c];
            float dl = p * (gj - dot);
            dv[j * d + c] += p * g_out;
            dk[j * d + c] += dl;
            if (j == tt) {
                dfirst[c] += dl;
            } else {
                drate[c] += -(float)(tt - 1 - j) * dl;
            }
        }
    }
}
"#;
