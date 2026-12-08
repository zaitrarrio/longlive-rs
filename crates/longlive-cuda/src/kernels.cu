// fastwan CUDA kernels (NVRTC, no headers). Activations and weights are bf16
// stored as `unsigned short`; all arithmetic is f32. Each kernel is the CUDA
// twin of the WGSL kernel of the same name in longlive-wgpu, which is verified
// against the CPU reference — keep the two in step.

typedef unsigned short bf16_t;
typedef unsigned long long u64;

__device__ __forceinline__ float ld(const bf16_t* p, long i) {
    return __uint_as_float(((unsigned)p[i]) << 16);
}
__device__ __forceinline__ bf16_t bf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16_t)0x7fc0;  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);                               // round to nearest even
    return (bf16_t)(u >> 16);
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float block_sum256(float v, float* red) {
    const int t = threadIdx.x;
    // warp reduce, then across the 8 warps
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((t & 31) == 0) red[t >> 5] = v;
    __syncthreads();
    float r = 0.0f;
    if (t < 8) r = red[t];
    if (t < 32) for (int o = 4; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    if (t == 0) red[8] = r;
    __syncthreads();
    r = red[8];
    __syncthreads();
    return r;
}

// y[rows, n] = act(y + bias) in place (the epilogue of the cuBLAS GEMM).
extern "C" __global__ void fw_bias_act(u64 y_, const u64 b_, long total, int n, int has_bias, int act) {
    bf16_t* y = (bf16_t*)y_;
    const bf16_t* b = (const bf16_t*)b_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = ld(y, i);
    if (has_bias) v += ld(b, i % n);
    if (act == 1) v = gelu_tanh(v);
    y[i] = bf(v);
}

// mode 0: out = norm(h); mode 1: h += a·gate (or a); out = norm(h).
// mods holds one [slots, dim] table per `period` rows (period 0: one table).
extern "C" __global__ void fw_norm(u64 h_, u64 a_, u64 mods_, u64 w_, u64 b_, u64 out_,
                                int rows, int dim, int mode, int gate, int has_gate,
                                int affine, int scale, int shift, float eps, int period, int slots) {
    __shared__ float red[9];
    bf16_t* h = (bf16_t*)h_;
    const bf16_t *a = (const bf16_t*)a_, *nw = (const bf16_t*)w_, *nb = (const bf16_t*)b_;
    const bf16_t* mods = (const bf16_t*)mods_ + (period ? (long)(blockIdx.x / period) * slots * dim : 0);
    bf16_t* out = (bf16_t*)out_;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const long base = (long)row * dim;
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += 256) {
        float v = ld(h, base + j);
        if (mode == 1) {
            float g = has_gate ? ld(mods, (long)gate * dim + j) : 1.0f;
            v += ld(a, base + j) * g;
            h[base + j] = bf(v);
        }
        s += v;
    }
    // Statistics over the stored (rounded) residual, re-read below.
    const float mean = block_sum256(s, red) / dim;
    float q = 0.0f;
    for (int j = threadIdx.x; j < dim; j += 256) { float d = ld(h, base + j) - mean; q += d * d; }
    const float inv = rsqrtf(block_sum256(q, red) / dim + eps);
    for (int j = threadIdx.x; j < dim; j += 256) {
        const float n = (ld(h, base + j) - mean) * inv;
        const float o = affine ? n * ld(nw, j) + ld(nb, j)
                               : n * (1.0f + ld(mods, (long)scale * dim + j)) + ld(mods, (long)shift * dim + j);
        out[base + j] = bf(o);
    }
}

extern "C" __global__ void fw_head_split(u64 src_, u64 w_, u64 cos_, u64 sin_, u64 out_,
                                      int rows, int stride, int col_off, int heads, int hd,
                                      int has_norm, int has_rope, float eps) {
    __shared__ float red[9];
    const bf16_t *src = (const bf16_t*)src_, *nw = (const bf16_t*)w_;
    const float *cs = (const float*)cos_, *sn = (const float*)sin_;
    bf16_t* out = (bf16_t*)out_;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int width = heads * hd;
    const long base = (long)r * stride + col_off;
    float inv = 1.0f;
    if (has_norm) {
        float s = 0.0f;
        for (int j = threadIdx.x; j < width; j += 256) { float v = ld(src, base + j); s += v * v; }
        inv = rsqrtf(block_sum256(s, red) / width + eps);
    }
    const int half = hd / 2;
    for (int pi = threadIdx.x; pi < width / 2; pi += 256) {
        const int j = 2 * pi, hh = j / hd, c = j % hd;
        float x1 = ld(src, base + j), x2 = ld(src, base + j + 1);
        if (has_norm) { x1 = x1 * inv * ld(nw, j); x2 = x2 * inv * ld(nw, j + 1); }
        if (has_rope) {
            const long ti = (long)r * half + c / 2;
            const float co = cs[ti], si = sn[ti];
            const float y1 = x1 * co - x2 * si, y2 = x1 * si + x2 * co;
            x1 = y1; x2 = y2;
        }
        const long o = ((long)hh * rows + r) * hd + c;
        out[o] = bf(x1);
        out[o + 1] = bf(x2);
    }
}

// Flash attention, scalar f32 math: 64 query rows (one per thread) of one
// head per block; K/V tiles of BK keys in shared memory. Tensor-core (mma)
// attention is the next step: see docs/design.md.
#define BK 32
extern "C" __global__ void fw_attention(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int sq, int sk, int d, float scale) {
    __shared__ float ks[BK * 128];
    __shared__ float vs[BK * 128];
    const bf16_t *q = (const bf16_t*)q_, *k = (const bf16_t*)k_, *v = (const bf16_t*)v_;
    bf16_t* out = (bf16_t*)out_;
    const int h = blockIdx.y, i = blockIdx.x * 64 + threadIdx.x;
    const bool live = i < sq;
    float qr[128], acc[128], s[BK];
    for (int c = 0; c < d; ++c) { qr[c] = live ? ld(q, ((long)h * sq + i) * d + c) * scale : 0.0f; acc[c] = 0.0f; }
    float m = -3.0e38f, l = 0.0f;
    for (int j0 = 0; j0 < sk; j0 += BK) {
        const int nk = min(BK, sk - j0);
        for (int e = threadIdx.x; e < BK * d; e += 64) {
            const int jj = e / d;
            float kv = 0.0f, vv = 0.0f;
            if (jj < nk) { const long g = ((long)h * sk + j0 + jj) * d + (e % d); kv = ld(k, g); vv = ld(v, g); }
            ks[e] = kv; vs[e] = vv;
        }
        __syncthreads();
        if (live) {
            float mt = m;
            for (int jj = 0; jj < nk; ++jj) {
                float dot = 0.0f;
                for (int c = 0; c < d; ++c) dot = fmaf(qr[c], ks[jj * d + c], dot);
                s[jj] = dot; mt = fmaxf(mt, dot);
            }
            const float corr = __expf(m - mt);
            l *= corr;
            for (int c = 0; c < d; ++c) acc[c] *= corr;
            for (int jj = 0; jj < nk; ++jj) {
                const float p = __expf(s[jj] - mt);
                l += p;
                for (int c = 0; c < d; ++c) acc[c] = fmaf(p, vs[jj * d + c], acc[c]);
            }
            m = mt;
        }
        __syncthreads();
    }
    if (live) {
        const float invl = 1.0f / l;
        for (int c = 0; c < d; ++c) out[((long)i * heads + h) * d + c] = bf(acc[c] * invl);
    }
}

extern "C" __global__ void fw_gate_residual(u64 h_, u64 a_, u64 mods_, long n, int dim, int gate, int period, int slots) {
    bf16_t* h = (bf16_t*)h_;
    const bf16_t *a = (const bf16_t*)a_, *mods = (const bf16_t*)mods_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long mt = period ? ((i / dim) / period) * (long)slots * dim : 0;
    h[i] = bf(ld(h, i) + ld(a, i) * ld(mods, mt + (long)gate * dim + i % dim));
}

// out[i] = c0·a + c1·b + c2·c + c3·d over the first k terms (WGSL twin lincomb.wgsl).
extern "C" __global__ void fw_lincomb(u64 out_, u64 a_, u64 b_, u64 c_, u64 d_, long n, int k,
                                      float c0, float c1, float c2, float c3) {
    bf16_t* out = (bf16_t*)out_;
    const bf16_t *a = (const bf16_t*)a_, *b = (const bf16_t*)b_, *c = (const bf16_t*)c_, *d = (const bf16_t*)d_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = c0 * ld(a, i);
    if (k > 1) acc += c1 * ld(b, i);
    if (k > 2) acc += c2 * ld(c, i);
    if (k > 3) acc += c3 * ld(d, i);
    out[i] = bf(acc);
}

extern "C" __global__ void fw_dmd_step(u64 x_, u64 v_, u64 e_, long n, int has_noise, float st, float sn) {
    bf16_t* x = (bf16_t*)x_;
    const bf16_t *v = (const bf16_t*)v_, *e = (const bf16_t*)e_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x0 = ld(x, i) - st * ld(v, i);
    x[i] = bf(has_noise ? (1.0f - sn) * x0 + sn * ld(e, i) : x0);
}

// MemRoPE cache kernels (History Forcing's long-video memory); WGSL twin
// memory.wgsl. fw_rope_heads: one thread per interleaved pair of
// [heads, rows, hd] (cos/sin are f32 tables [rows, hd / 2]).
extern "C" __global__ void fw_rope_heads(u64 src_, u64 dst_, u64 cos_, u64 sin_, int heads, int rows, int hd,
                                         long src_off, long src_stride, long dst_off, long dst_stride) {
    const bf16_t* src = (const bf16_t*)src_;
    bf16_t* dst = (bf16_t*)dst_;
    const float *cs = (const float*)cos_, *sn = (const float*)sin_;
    const int half = hd / 2;
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)heads * rows * half) return;
    const int c = i % half;
    const int r = (i / half) % rows;
    const int h = i / ((long)half * rows);
    const long s = src_off + h * src_stride + (long)r * hd + 2 * c;
    const long o = dst_off + h * dst_stride + (long)r * hd + 2 * c;
    const float co = cs[(long)r * half + c], si = sn[(long)r * half + c];
    const float x1 = ld(src, s), x2 = ld(src, s + 1);
    dst[o] = bf(x1 * co - x2 * si);
    dst[o + 1] = bf(x1 * si + x2 * co);
}

// fw_kv_ema: one 256-thread block per (head, 32 channels); 8 lanes sum the
// source rows, then both memory frames blend towards the mean, in place.
extern "C" __global__ void fw_kv_ema(u64 buf_, int heads, int hd, long head_stride, int src_row, int src_rows,
                                     int dst_row, int frame_rows, float a0, float a1) {
    __shared__ float red[256];
    bf16_t* b = (bf16_t*)buf_;
    const int cpb = (hd + 31) / 32;
    const int h = blockIdx.x / cpb;
    const int ch = (blockIdx.x % cpb) * 32 + threadIdx.x % 32;
    const int lane = threadIdx.x / 32;
    if (h >= heads) return;
    const long base = (long)h * head_stride;
    float acc = 0.0f;
    if (ch < hd)
        for (int r = lane; r < src_rows; r += 8) acc += ld(b, base + (long)(src_row + r) * hd + ch);
    red[threadIdx.x] = acc;
    __syncthreads();
    if (lane == 0) {
        float s = 0.0f;
        for (int l = 0; l < 8; ++l) s += red[l * 32 + threadIdx.x];
        red[threadIdx.x] = s / src_rows;
    }
    __syncthreads();
    const float m = red[threadIdx.x % 32];
    if (ch < hd)
        for (int r = lane; r < 2 * frame_rows; r += 8) {
            const float a = r < frame_rows ? a0 : a1;
            const long o = base + (long)(dst_row + r) * hd + ch;
            b[o] = bf(a * m + (1.0f - a) * ld(b, o));
        }
}

extern "C" __global__ void fw_tanh_clamp(u64 x_, long n, float s) {
    bf16_t* x = (bf16_t*)x_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = bf(tanhf(ld(x, i) / s) * s);
}

// Packed 8-bit RGBA frames (Backend::pack_rgba8), one thread per pixel:
// src [skip + frames, 3·p², h, w] bf16, optional base [skip + frames, h, w]
// packed 8-bit RGBA added (÷255) after a nearest ×p upsample; out is u32.
__device__ __forceinline__ unsigned int fw_q8(float v) {
    return (unsigned int)(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
}
__device__ __forceinline__ float3 fw_pack_sample(const bf16_t* src, const unsigned int* base, long f, long y, long x, int h, int w, int p, int has_base) {
    const long plane = (long)h * w;
    const long at = (y / p) * w + x / p;
    const long s0 = f * 3 * p * p + (y % p) * p + x % p;
    float r = ld(src, s0 * plane + at);
    float g = ld(src, (s0 + p * p) * plane + at);
    float b = ld(src, (s0 + 2 * p * p) * plane + at);
    if (has_base) {
        const unsigned int wd = base[f * plane + at];
        r += (float)(wd & 255u) / 255.0f;
        g += (float)((wd >> 8) & 255u) / 255.0f;
        b += (float)((wd >> 16) & 255u) / 255.0f;
    }
    return make_float3(fminf(fmaxf(r, 0.0f), 1.0f), fminf(fmaxf(g, 0.0f), 1.0f), fminf(fmaxf(b, 0.0f), 1.0f));
}
// `down` (divides p) averages each down×down block after the clamp (×2 = ×4 net + 2×2 box).
extern "C" __global__ void fw_pack_rgba8(u64 src_, u64 base_, u64 out_, long n, int skip, int h, int w, int p, int has_base, int down) {
    const bf16_t* src = (const bf16_t*)src_;
    const unsigned int* base = (const unsigned int*)base_;
    unsigned int* out = (unsigned int*)out_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long ow = (long)w * p / down, oh = (long)h * p / down;
    const long f = i / (oh * ow) + skip;
    const long y = ((i / ow) % oh) * down, x = (i % ow) * down;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int dy = 0; dy < down; dy++)
        for (int dx = 0; dx < down; dx++) {
            const float3 v = fw_pack_sample(src, base, f, y + dy, x + dx, h, w, p, has_base);
            r += v.x; g += v.y; b += v.z;
        }
    const float inv = 1.0f / (float)(down * down);
    out[i] = fw_q8(r * inv) | (fw_q8(g * inv) << 8) | (fw_q8(b * inv) << 16) | 0xff000000u;
}

// Backend::unpack_rgba8: packed RGBA words [frames, plane] (u32) -> planar
// RGB [frames, 3, plane] bf16 as byte / 255.
extern "C" __global__ void fw_unpack_rgba8(u64 src_, u64 out_, long n, long plane) {
    const unsigned int* src = (const unsigned int*)src_;
    bf16_t* out = (bf16_t*)out_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long p = i % plane, fc = i / plane, f = fc / 3, c = fc % 3;
    out[i] = bf((float)((src[f * plane + p] >> (8 * c)) & 255u) / 255.0f);
}

// dir 0: patchify (tokens ← latent), dir 1: unpatchify (latent ← tokens).
extern "C" __global__ void fw_patch(u64 dst_, u64 src_, long n, int c, int t, int hh, int ww, int p, int dir) {
    bf16_t* dst = (bf16_t*)dst_;
    const bf16_t* src = (const bf16_t*)src_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int gw = ww / p, gh = hh / p, f = c * p * p;
    if (dir == 0) {
        const long tok = i / f; const int fi = i % f;
        const int cc = fi / (p * p), kh = (fi / p) % p, kw = fi % p;
        const long tt = tok / (gh * gw); const int yy = (tok / gw) % gh, xg = tok % gw;
        dst[i] = src[((cc * (long)t + tt) * hh + yy * p + kh) * ww + xg * p + kw];
    } else {
        const int xx = i % ww, yy = (i / ww) % hh, tt = (i / ((long)ww * hh)) % t;
        const long cc = i / ((long)ww * hh * t);
        const long tok = ((long)tt * gh + yy / p) * gw + xx / p;
        dst[i] = src[tok * f + ((yy % p) * p + xx % p) * c + cc];
    }
}

// Implicit-GEMM conv2d (see longlive-wgpu conv.wgsl): 64×64 tile, 16×16
// threads, 4×4 outputs per thread at stride 16, K step 16.
extern "C" __global__ void fw_conv2d(u64 a_, u64 b_, u64 w_, u64 bias_, u64 res_, u64 out_,
                                  int frames, int cin_a, int cin_b, int cout, int h, int w,
                                  int up, int k, int has_bias, int ep) {
    __shared__ float xs[16][64];
    __shared__ float wsm[16][64];
    const bf16_t *a = (const bf16_t*)a_, *b = (const bf16_t*)b_, *wt = (const bf16_t*)w_;
    const bf16_t *bias = (const bf16_t*)bias_, *res = (const bf16_t*)res_;
    bf16_t* out = (bf16_t*)out_;
    const int oh = h * up, ow = w * up, kk2 = k * k, kt = (cin_a + cin_b) * kk2, pad = k / 2;
    const long plane = (long)oh * ow, mt = frames * plane;
    const long m0 = ((long)blockIdx.y + (long)blockIdx.z * gridDim.y) * 64;
    const int n0 = blockIdx.x * 64, tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < kt; k0 += 16) {
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * 256, r = e / 16, kk = e % 16, gk = k0 + kk;
            float xv = 0.0f;
            const long m = m0 + r;
            if (m < mt && gk < kt) {
                const long f = m / plane, rr = m % plane;
                const int oy = rr / ow, ox = rr % ow;
                const int ci = gk / kk2, q = gk % kk2, ky = q / k, kx = q % k;
                const int yy = oy + ky - pad, xx = ox + kx - pad;
                if (yy >= 0 && xx >= 0 && yy < oh && xx < ow) {
                    const int sy = yy / up, sx = xx / up;
                    xv = ci < cin_a ? ld(a, ((f * cin_a + ci) * h + sy) * w + sx)
                                    : ld(b, ((f * cin_b + ci - cin_a) * h + sy) * w + sx);
                }
            }
            xs[kk][r] = xv;
            wsm[kk][r] = (n0 + r < cout && gk < kt) ? ld(wt, (long)(n0 + r) * kt + gk) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float av[4], bv[4];
            for (int i = 0; i < 4; ++i) { av[i] = xs[kk][ty + 16 * i]; bv[i] = wsm[kk][tx + 16 * i]; }
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const long m = m0 + ty + 16 * i;
        if (m >= mt) continue;
        const long f = m / plane, px = m % plane;
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n >= cout) continue;
            float v = acc[i][j] + (has_bias ? ld(bias, n) : 0.0f);
            const long o = (f * cout + n) * plane + px;
            if (ep == 1) v = fmaxf(v, 0.0f);
            if (ep == 2) v = fmaxf(v + ld(res, o), 0.0f);
            if (ep == 3 && v < 0.0f) v *= ld(res, n);
            out[o] = bf(v);
        }
    }
}

// Tensor-core flash attention for head_dim 128 (sm_80+): FlashAttention-2
// structure on bf16 mma.sync.m16n8k16 with f32 accumulation. One block = 4
// warps = 64 query rows of one head (16 per warp); K and Vᵀ tiles of 64 keys
// in shared memory; online softmax in base 2. The S accumulator fragments
// are reused directly as the A operand of P·V (the C and A layouts of
// m16n8k16 line up), so P never touches shared memory.
#define MMA_BK 64
#define MMA_D 128
#define KS_STRIDE (MMA_D + 8)
#define VT_STRIDE (MMA_BK + 8)

__device__ __forceinline__ void mma_bf16(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    return (unsigned)bf(lo) | ((unsigned)bf(hi) << 16);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

// Body shared by dense attention (mode 0) and the VSA fine stage (mode 1).
// Mode 1: the block is query tile blockIdx.x (rows via `slot`), key chunk c is
// selected tile sel[h][qt][c], and the epilogue adds coarse[h][qt] · gate.
//
// FlashAttention-2 structure: 4 warps × 16 query rows, 64-key chunks. K and V
// chunks arrive row-major by 16-byte cp.async (invalid keys zero-filled) and
// are pipelined: chunk c+1's K loads during softmax and P·V of chunk c, and
// its V during the next Q·Kᵀ. V fragments come from ldmatrix.trans, so V is
// never transposed in shared memory.
__device__ __forceinline__ void attn_mma_body(int mode, const bf16_t* q, const bf16_t* k, const bf16_t* v, bf16_t* out,
        int heads, int sq, int sk, float scale, const unsigned* slot, const unsigned* sel,
        const float* coarse, const bf16_t* gate, int nb, int topk,
        bf16_t* ks, bf16_t* vs, unsigned char* kvalid) {
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int qt = blockIdx.x;
    const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
    int tok0, tok1;
    if (mode == 0) {
        tok0 = qt * 64 + lr0 < sq ? qt * 64 + lr0 : -1;
        tok1 = qt * 64 + lr1 < sq ? qt * 64 + lr1 : -1;
    } else {
        const unsigned a = slot[qt * 64 + lr0], b = slot[qt * 64 + lr1];
        tok0 = a == 0xffffffffu ? -1 : (int)a;
        tok1 = b == 0xffffffffu ? -1 : (int)b;
    }
    const float sl2 = scale * 1.4426950408889634f;

    unsigned qa[8][4];
    const unsigned* q0 = (const unsigned*)(q + ((long)h * sq + (tok0 < 0 ? 0 : tok0)) * MMA_D);
    const unsigned* q1 = (const unsigned*)(q + ((long)h * sq + (tok1 < 0 ? 0 : tok1)) * MMA_D);
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int c = (kk * 16 + t * 2) >> 1;
        qa[kk][0] = tok0 >= 0 ? q0[c] : 0u;
        qa[kk][1] = tok1 >= 0 ? q1[c] : 0u;
        qa[kk][2] = tok0 >= 0 ? q0[c + 4] : 0u;
        qa[kk][3] = tok1 >= 0 ? q1[c + 4] : 0u;
    }
    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int nchunks = mode == 0 ? (sk + MMA_BK - 1) / MMA_BK : topk;
    const bf16_t* kh = k + (long)h * sk * MMA_D;
    const bf16_t* vh = v + (long)h * sk * MMA_D;
    // Loader: thread → 16-byte column ch of keys (tid>>4) + 8j, j < 8.
    const int ch = tid & 15, krow = tid >> 4;
    auto key_tok = [&](int c, int key) -> int {
        if (mode == 0) return c * MMA_BK + key < sk ? c * MMA_BK + key : -1;
        const unsigned s2 = slot[(long)sel[((long)h * nb + qt) * topk + c] * 64 + key];
        return s2 == 0xffffffffu ? -1 : (int)s2;
    };
    auto load = [&](bf16_t* dst, const bf16_t* src, int c, unsigned char* valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = krow + 8 * j, tk = key_tok(c, key);
            cp_async16(dst + key * KS_STRIDE + ch * 8, src + (long)(tk < 0 ? 0 : tk) * MMA_D + ch * 8, tk >= 0);
            if (valid && ch == 0) valid[key] = tk >= 0;
        }
    };
    load(ks, kh, 0, kvalid);
    cp_async_commit();
    load(vs, vh, 0, 0);
    cp_async_commit();

    for (int c = 0; c < nchunks; ++c) {
        const unsigned char* kv = kvalid + (c & 1) * MMA_BK;
        cp_async_wait1();          // K_c landed (V_c may still be in flight)
        __syncthreads();
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            const bf16_t* kr = ks + (nt * 8 + g) * KS_STRIDE;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const unsigned b0 = *(const unsigned*)(kr + kk * 16 + t * 2);
                const unsigned b1 = *(const unsigned*)(kr + kk * 16 + 8 + t * 2);
                mma_bf16(s[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const bool ok = kv[nt * 8 + t * 2 + cc];
                s[nt][cc] = ok ? s[nt][cc] * sl2 : -1e30f;
                s[nt][2 + cc] = ok ? s[nt][2 + cc] * sl2 : -1e30f;
                mx0 = fmaxf(mx0, s[nt][cc]);
                mx1 = fmaxf(mx1, s[nt][2 + cc]);
            }
        }
        __syncthreads();           // every warp is done with ks
        if (c + 1 < nchunks) load(ks, kh, c + 1, kvalid + ((c + 1) & 1) * MMA_BK);
        cp_async_commit();
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        const float c0 = exp2f(m0 - mx0), c1 = exp2f(m1 - mx1);
        m0 = mx0; m1 = mx1;
        l0 *= c0; l1 *= c1;
        #pragma unroll
        for (int i = 0; i < 16; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
        cp_async_wait1();          // V_c landed (K_{c+1} may still be in flight)
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float p[8];
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                p[cc] = exp2f(s[2 * kk][cc] - (cc < 2 ? m0 : m1));
                p[4 + cc] = exp2f(s[2 * kk + 1][cc] - (cc < 2 ? m0 : m1));
            }
            l0 += p[0] + p[1] + p[4] + p[5];
            l1 += p[2] + p[3] + p[6] + p[7];
            const unsigned a0 = pack_bf16(p[0], p[1]), a1 = pack_bf16(p[2], p[3]);
            const unsigned a2 = pack_bf16(p[4], p[5]), a3 = pack_bf16(p[6], p[7]);
            // ldmatrix.x4.trans: matrices (keys +0..7 | +8..15) × (dims dt·8 | dt·8 + 8).
            const int vkey = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                const unsigned addr = (unsigned)__cvta_generic_to_shared(vs + vkey * KS_STRIDE + dt * 8 + (lane >> 4) * 8);
                unsigned b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_bf16(o[dt], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[dt + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncthreads();           // every warp is done with vs
        if (c + 1 < nchunks) load(vs, vh, c + 1, 0);
        cp_async_commit();
    }
    #pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c = dt * 8 + t * 2;
        float a0 = o[dt][0] * i0, a1 = o[dt][1] * i0, b0 = o[dt][2] * i1, b1 = o[dt][3] * i1;
        if (mode == 1) {
            const float* cr = coarse + ((long)h * nb + qt) * MMA_D + c;
            if (tok0 >= 0) { const bf16_t* gr = gate + ((long)h * sq + tok0) * MMA_D + c; a0 += cr[0] * ld(gr, 0); a1 += cr[1] * ld(gr, 1); }
            if (tok1 >= 0) { const bf16_t* gr = gate + ((long)h * sq + tok1) * MMA_D + c; b0 += cr[0] * ld(gr, 0); b1 += cr[1] * ld(gr, 1); }
        }
        if (tok0 >= 0) *(unsigned*)(out + ((long)tok0 * heads + h) * MMA_D + c) = pack_bf16(a0, a1);
        if (tok1 >= 0) *(unsigned*)(out + ((long)tok1 * heads + h) * MMA_D + c) = pack_bf16(b0, b1);
    }
}

extern "C" __global__ void __launch_bounds__(128) fw_attention_mma(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int sq, int sk, float scale) {
    __shared__ __align__(16) bf16_t ks[MMA_BK * KS_STRIDE];
    __shared__ __align__(16) bf16_t vs[MMA_BK * KS_STRIDE];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_body(0, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, sq, sk, scale,
                  0, 0, 0, 0, 0, 0, ks, vs, kvalid);
}

extern "C" __global__ void __launch_bounds__(128) fw_vsa_fine_mma(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int seq, float scale,
        u64 slot_, u64 sel_, u64 coarse_, u64 gate_, int nb, int topk) {
    __shared__ __align__(16) bf16_t ks[MMA_BK * KS_STRIDE];
    __shared__ __align__(16) bf16_t vs[MMA_BK * KS_STRIDE];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_body(1, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, seq, seq, scale,
                  (const unsigned*)slot_, (const unsigned*)sel_, (const float*)coarse_, (const bf16_t*)gate_, nb, topk, ks, vs, kvalid);
}

// Variants of attn_mma_body for A/B (selected on the host by
// LONGLIVE_CUDA_ATTN_VARIANT; v0 above stays the default until measured):
//   V = 1: two barriers per key chunk instead of four (V_c is issued after
//          the top barrier, K_{c+1} after the V-ready barrier), and the
//          output is rescaled only when some row's running max moved.
//   V = 2: V = 1 plus unpadded shared tiles with an XOR swizzle of the
//          16-byte column chunks (bank-conflict-free for the 32-bit K reads
//          and ldmatrix.trans V reads) and __launch_bounds__(128, 3), for
//          three blocks (12 warps) per SM.
template <int V>
__device__ __forceinline__ int att_sidx(int row, int col) {
    if (V == 2) return row * MMA_D + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7);
    return row * KS_STRIDE + col;
}

template <int V>
__device__ __forceinline__ void attn_mma_v(int mode, const bf16_t* q, const bf16_t* k, const bf16_t* v, bf16_t* out,
        int heads, int sq, int sk, float scale, const unsigned* slot, const unsigned* sel,
        const float* coarse, const bf16_t* gate, int nb, int topk,
        bf16_t* ks, bf16_t* vs, unsigned char* kvalid) {
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int qt = blockIdx.x;
    const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
    int tok0, tok1;
    if (mode == 0) {
        tok0 = qt * 64 + lr0 < sq ? qt * 64 + lr0 : -1;
        tok1 = qt * 64 + lr1 < sq ? qt * 64 + lr1 : -1;
    } else {
        const unsigned a = slot[qt * 64 + lr0], b = slot[qt * 64 + lr1];
        tok0 = a == 0xffffffffu ? -1 : (int)a;
        tok1 = b == 0xffffffffu ? -1 : (int)b;
    }
    const float sl2 = scale * 1.4426950408889634f;
    unsigned qa[8][4];
    const unsigned* q0 = (const unsigned*)(q + ((long)h * sq + (tok0 < 0 ? 0 : tok0)) * MMA_D);
    const unsigned* q1 = (const unsigned*)(q + ((long)h * sq + (tok1 < 0 ? 0 : tok1)) * MMA_D);
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int c = (kk * 16 + t * 2) >> 1;
        qa[kk][0] = tok0 >= 0 ? q0[c] : 0u;
        qa[kk][1] = tok1 >= 0 ? q1[c] : 0u;
        qa[kk][2] = tok0 >= 0 ? q0[c + 4] : 0u;
        qa[kk][3] = tok1 >= 0 ? q1[c + 4] : 0u;
    }
    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    const int nchunks = mode == 0 ? (sk + MMA_BK - 1) / MMA_BK : topk;
    const bf16_t* kh = k + (long)h * sk * MMA_D;
    const bf16_t* vh = v + (long)h * sk * MMA_D;
    const int ch = tid & 15, krow = tid >> 4;
    auto key_tok = [&](int c, int key) -> int {
        if (mode == 0) return c * MMA_BK + key < sk ? c * MMA_BK + key : -1;
        const unsigned s2 = slot[(long)sel[((long)h * nb + qt) * topk + c] * 64 + key];
        return s2 == 0xffffffffu ? -1 : (int)s2;
    };
    auto load = [&](bf16_t* dst, const bf16_t* src, int c, unsigned char* valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = krow + 8 * j, tk = key_tok(c, key);
            cp_async16(dst + att_sidx<V>(key, ch * 8), src + (long)(tk < 0 ? 0 : tk) * MMA_D + ch * 8, tk >= 0);
            if (valid && ch == 0) valid[key] = tk >= 0;
        }
    };
    load(ks, kh, 0, kvalid);
    cp_async_commit();

    for (int c = 0; c < nchunks; ++c) {
        const unsigned char* kvb = kvalid + (c & 1) * MMA_BK;
        cp_async_wait0();          // K_c landed
        __syncthreads();           // ... for everyone; and every warp is past P·V(c-1): vs is free
        load(vs, vh, c, 0);        // V_c streams in during Q·Kᵀ and softmax
        cp_async_commit();
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const unsigned b0 = *(const unsigned*)(ks + att_sidx<V>(nt * 8 + g, kk * 16 + t * 2));
                const unsigned b1 = *(const unsigned*)(ks + att_sidx<V>(nt * 8 + g, kk * 16 + 8 + t * 2));
                mma_bf16(s[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
            }
        }
        float mx0 = m0, mx1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            #pragma unroll
            for (int cc = 0; cc < 2; ++cc) {
                const bool ok = kvb[nt * 8 + t * 2 + cc];
                s[nt][cc] = ok ? s[nt][cc] * sl2 : -1e30f;
                s[nt][2 + cc] = ok ? s[nt][2 + cc] * sl2 : -1e30f;
                mx0 = fmaxf(mx0, s[nt][cc]);
                mx1 = fmaxf(mx1, s[nt][2 + cc]);
            }
        }
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
        }
        // Rescale only when some row of this warp has a new max.
        if (__any_sync(0xffffffffu, mx0 != m0 || mx1 != m1)) {
            const float c0 = exp2f(m0 - mx0), c1 = exp2f(m1 - mx1);
            l0 *= c0; l1 *= c1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
            m0 = mx0; m1 = mx1;
        }
        cp_async_wait0();          // V_c landed
        __syncthreads();           // ... for everyone; and every warp is past Q·Kᵀ(c): ks is free
        if (c + 1 < nchunks) load(ks, kh, c + 1, kvalid + ((c + 1) & 1) * MMA_BK);
        cp_async_commit();         // K_{c+1} streams in during P·V(c)
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            float p[8];
            #pragma unroll
            for (int cc = 0; cc < 4; ++cc) {
                p[cc] = exp2f(s[2 * kk][cc] - (cc < 2 ? m0 : m1));
                p[4 + cc] = exp2f(s[2 * kk + 1][cc] - (cc < 2 ? m0 : m1));
            }
            l0 += p[0] + p[1] + p[4] + p[5];
            l1 += p[2] + p[3] + p[6] + p[7];
            const unsigned a0 = pack_bf16(p[0], p[1]), a1 = pack_bf16(p[2], p[3]);
            const unsigned a2 = pack_bf16(p[4], p[5]), a3 = pack_bf16(p[6], p[7]);
            const int vkey = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            #pragma unroll
            for (int dt = 0; dt < 16; dt += 2) {
                const unsigned addr = (unsigned)__cvta_generic_to_shared(vs + att_sidx<V>(vkey, dt * 8 + (lane >> 4) * 8));
                unsigned b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                mma_bf16(o[dt], a0, a1, a2, a3, b0, b1);
                mma_bf16(o[dt + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }
    #pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c = dt * 8 + t * 2;
        float a0 = o[dt][0] * i0, a1 = o[dt][1] * i0, b0 = o[dt][2] * i1, b1 = o[dt][3] * i1;
        if (mode == 1) {
            const float* cr = coarse + ((long)h * nb + qt) * MMA_D + c;
            if (tok0 >= 0) { const bf16_t* gr = gate + ((long)h * sq + tok0) * MMA_D + c; a0 += cr[0] * ld(gr, 0); a1 += cr[1] * ld(gr, 1); }
            if (tok1 >= 0) { const bf16_t* gr = gate + ((long)h * sq + tok1) * MMA_D + c; b0 += cr[0] * ld(gr, 0); b1 += cr[1] * ld(gr, 1); }
        }
        if (tok0 >= 0) *(unsigned*)(out + ((long)tok0 * heads + h) * MMA_D + c) = pack_bf16(a0, a1);
        if (tok1 >= 0) *(unsigned*)(out + ((long)tok1 * heads + h) * MMA_D + c) = pack_bf16(b0, b1);
    }
}

#define ATT_V1_SMEM (MMA_BK * KS_STRIDE)
#define ATT_V2_SMEM (MMA_BK * MMA_D)
extern "C" __global__ void __launch_bounds__(128) fw_attention_mma_v1(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int sq, int sk, float scale) {
    __shared__ __align__(16) bf16_t ks[ATT_V1_SMEM];
    __shared__ __align__(16) bf16_t vs[ATT_V1_SMEM];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_v<1>(0, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, sq, sk, scale,
                  0, 0, 0, 0, 0, 0, ks, vs, kvalid);
}
extern "C" __global__ void __launch_bounds__(128) fw_vsa_fine_mma_v1(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int seq, float scale,
        u64 slot_, u64 sel_, u64 coarse_, u64 gate_, int nb, int topk) {
    __shared__ __align__(16) bf16_t ks[ATT_V1_SMEM];
    __shared__ __align__(16) bf16_t vs[ATT_V1_SMEM];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_v<1>(1, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, seq, seq, scale,
                  (const unsigned*)slot_, (const unsigned*)sel_, (const float*)coarse_, (const bf16_t*)gate_, nb, topk, ks, vs, kvalid);
}
extern "C" __global__ void __launch_bounds__(128, 3) fw_attention_mma_v2(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int sq, int sk, float scale) {
    __shared__ __align__(16) bf16_t ks[ATT_V2_SMEM];
    __shared__ __align__(16) bf16_t vs[ATT_V2_SMEM];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_v<2>(0, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, sq, sk, scale,
                  0, 0, 0, 0, 0, 0, ks, vs, kvalid);
}
extern "C" __global__ void __launch_bounds__(128, 3) fw_vsa_fine_mma_v2(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int seq, float scale,
        u64 slot_, u64 sel_, u64 coarse_, u64 gate_, int nb, int topk) {
    __shared__ __align__(16) bf16_t ks[ATT_V2_SMEM];
    __shared__ __align__(16) bf16_t vs[ATT_V2_SMEM];
    __shared__ unsigned char kvalid[2 * MMA_BK];
    attn_mma_v<2>(1, (const bf16_t*)q_, (const bf16_t*)k_, (const bf16_t*)v_, (bf16_t*)out_, heads, seq, seq, scale,
                  (const unsigned*)slot_, (const unsigned*)sel_, (const float*)coarse_, (const bf16_t*)gate_, nb, topk, ks, vs, kvalid);
}

// VSA tile means (f32 out): block (tile, head), thread c < d.
extern "C" __global__ void fw_vsa_pool(u64 q_, u64 k_, u64 v_, u64 slot_, u64 bsz_, u64 pooled_, int heads, int seq, int d, int nb) {
    const bf16_t *q = (const bf16_t*)q_, *k = (const bf16_t*)k_, *v = (const bf16_t*)v_;
    const unsigned *slot = (const unsigned*)slot_, *bsz = (const unsigned*)bsz_;
    float* pooled = (float*)pooled_;
    const int t = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    if (c >= d) return;
    const unsigned n = bsz[t];
    float sq = 0.f, sk = 0.f, sv = 0.f;
    for (unsigned i = 0; i < n; ++i) {
        const long idx = ((long)h * seq + slot[t * 64 + i]) * d + c;
        sq += ld(q, idx); sk += ld(k, idx); sv += ld(v, idx);
    }
    const float inv = 1.0f / (float)(n ? n : 1);
    const long o = ((long)h * nb + t) * d + c, plane = (long)heads * nb * d;
    pooled[o] = sq * inv; pooled[plane + o] = sk * inv; pooled[2 * plane + o] = sv * inv;
}

__device__ __forceinline__ unsigned okey(float x) {
    const unsigned b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// VSA coarse stage: block (query tile, head), 256 threads; nb <= 2048,
// d <= 128 and d % 4 == 0. Scores: one warp per key tile (float4 rows,
// shuffle reduce). Top-k: radix select on order-preserving keys, 8 bits per
// pass (4 passes of a 256-bin histogram), then a ballot / prefix-sum
// compaction that writes the selected tiles in ascending order (ties at the
// threshold taken lowest index first, as the CPU reference does).
extern "C" __global__ void __launch_bounds__(256) fw_vsa_coarse(u64 pooled_, u64 coarse_, u64 sel_, int heads, int d, int nb, int topk, float scale) {
    __shared__ float sc[2048];
    __shared__ float qrow[128];
    __shared__ float part[128];
    __shared__ unsigned hist[256];
    __shared__ unsigned wsum[8];
    __shared__ float red[9];
    __shared__ unsigned sh_prefix, sh_need;
    const float* pooled = (const float*)pooled_;
    float* coarse = (float*)coarse_;
    unsigned* sel = (unsigned*)sel_;
    const int qt = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long plane = (long)heads * nb * d, qb = ((long)h * nb + qt) * d;
    if (tid < d) qrow[tid] = pooled[qb + tid];
    __syncthreads();

    // 1. scores
    const int d4 = d >> 2;
    for (int kt = warp; kt < nb; kt += 8) {
        const float4* kr = (const float4*)(pooled + plane + ((long)h * nb + kt) * d);
        float dot = 0.f;
        for (int c = lane; c < d4; c += 32) {
            const float4 kv = kr[c];
            dot += qrow[4 * c] * kv.x + qrow[4 * c + 1] * kv.y + qrow[4 * c + 2] * kv.z + qrow[4 * c + 3] * kv.w;
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sc[kt] = dot * scale;
    }
    __syncthreads();

    // 2. radix select of the topk-th largest key
    unsigned prefix = 0u, mask = 0u, need = (unsigned)topk;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        hist[tid] = 0u;
        __syncthreads();
        for (int kt = tid; kt < nb; kt += 256) {
            const unsigned key = okey(sc[kt]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (warp == 0) {
            // lane l owns bins 255-8l .. 248-8l (descending).
            unsigned c[8], s = 0u;
            #pragma unroll
            for (int b = 0; b < 8; ++b) { c[b] = hist[255 - 8 * lane - b]; s += c[b]; }
            unsigned incl = s;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const unsigned excl = incl - s;
            const unsigned hit = __ballot_sync(0xffffffffu, incl >= need && excl < need);
            if (lane == __ffs(hit) - 1) {
                unsigned above = excl;
                int b = 0;
                for (; b < 7 && above + c[b] < need; ++b) above += c[b];
                const unsigned bin = 255u - 8u * lane - b;
                sh_prefix = prefix | (bin << shift);
                sh_need = need - above;
            }
        }
        __syncthreads();
        prefix = sh_prefix; need = sh_need; mask |= 255u << shift;
        __syncthreads();
    }
    // prefix = threshold key T; take every key > T and the first `need` keys == T.

    // 3. stable compaction in ascending kt
    unsigned* o = sel + ((long)h * nb + qt) * topk;
    const unsigned lt = (1u << lane) - 1u;
    unsigned base_eq = 0u, base_sel = 0u;
    for (int c0 = 0; c0 < nb; c0 += 256) {
        const int kt = c0 + tid;
        const unsigned key = kt < nb ? okey(sc[kt]) : 0u;
        const bool eq = kt < nb && key == prefix, gt = kt < nb && key > prefix;
        unsigned b = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) wsum[warp] = __popc(b);
        __syncthreads();
        unsigned woff = 0u, tot = 0u;
        for (int w = 0; w < 8; ++w) { if (w < warp) woff += wsum[w]; tot += wsum[w]; }
        const unsigned tie_rank = base_eq + woff + __popc(b & lt);
        base_eq += tot;
        __syncthreads();
        const bool take = gt || (eq && tie_rank < need);
        b = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wsum[warp] = __popc(b);
        __syncthreads();
        woff = 0u; tot = 0u;
        for (int w = 0; w < 8; ++w) { if (w < warp) woff += wsum[w]; tot += wsum[w]; }
        if (take) o[base_sel + woff + __popc(b & lt)] = (unsigned)kt;
        base_sel += tot;
        __syncthreads();
    }

    // 4. coarse output: softmax over the tile means, all 256 threads.
    float mx = -3.0e38f;
    for (int kt = tid; kt < nb; kt += 256) mx = fmaxf(mx, sc[kt]);
    for (int s2 = 16; s2 > 0; s2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s2));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float z = 0.f;
    for (int kt = tid; kt < nb; kt += 256) { const float e = __expf(sc[kt] - m); sc[kt] = e; z += e; }
    const float zt = block_sum256(z, red);   // syncs, so sc[] holds the weights
    const int c = tid & 127, half = tid >> 7, mid = (nb + 1) >> 1;
    float acc = 0.f;
    if (c < d) {
        const float* vp = pooled + 2 * plane + (long)h * nb * d + c;
        for (int kt = half ? mid : 0; kt < (half ? nb : mid); ++kt) acc = fmaf(sc[kt], vp[(long)kt * d], acc);
        if (half) part[c] = acc;
    }
    __syncthreads();
    if (!half && c < d) coarse[qb + c] = (acc + part[c]) / zt;
}

// Scalar VSA fine stage (any d <= 128, any SM): 64 threads = the 64 slots of
// query tile blockIdx.x; selected tiles streamed through shared memory in
// halves of 32 keys.
extern "C" __global__ void fw_vsa_fine(u64 q_, u64 k_, u64 v_, u64 out_, int heads, int seq, int d, float scale,
        u64 slot_, u64 sel_, u64 coarse_, u64 gate_, int nb, int topk) {
    __shared__ float kss[32 * 128];
    __shared__ float vss[32 * 128];
    __shared__ int ktok[32];
    const bf16_t *q = (const bf16_t*)q_, *k = (const bf16_t*)k_, *v = (const bf16_t*)v_, *gate = (const bf16_t*)gate_;
    const unsigned *slot = (const unsigned*)slot_, *sel = (const unsigned*)sel_;
    const float* coarse = (const float*)coarse_;
    bf16_t* out = (bf16_t*)out_;
    const int qt = blockIdx.x, h = blockIdx.y;
    const unsigned qs = slot[qt * 64 + threadIdx.x];
    const bool live = qs != 0xffffffffu;
    float qr[128], acc[128];
    for (int c = 0; c < d; ++c) { qr[c] = live ? ld(q, ((long)h * seq + qs) * d + c) * scale : 0.f; acc[c] = 0.f; }
    float m = -1e30f, l = 0.f;
    for (int ci = 0; ci < topk; ++ci) {
        const unsigned tile = sel[((long)h * nb + qt) * topk + ci];
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (threadIdx.x < 32) { const unsigned s = slot[tile * 64 + half * 32 + threadIdx.x]; ktok[threadIdx.x] = s == 0xffffffffu ? -1 : (int)s; }
            __syncthreads();
            for (int e = threadIdx.x; e < 32 * d; e += 64) {
                const int j = e / d, c = e % d;
                const int kt = ktok[j];
                kss[e] = kt >= 0 ? ld(k, ((long)h * seq + kt) * d + c) : 0.f;
                vss[e] = kt >= 0 ? ld(v, ((long)h * seq + kt) * d + c) : 0.f;
            }
            __syncthreads();
            if (live) {
                for (int j = 0; j < 32; ++j) {
                    if (ktok[j] < 0) continue;
                    float dot = 0.f;
                    for (int c = 0; c < d; ++c) dot = fmaf(qr[c], kss[j * d + c], dot);
                    const float mn = fmaxf(m, dot), corr = __expf(m - mn), p = __expf(dot - mn);
                    l = l * corr + p;
                    for (int c = 0; c < d; ++c) acc[c] = acc[c] * corr + p * vss[j * d + c];
                    m = mn;
                }
            }
        }
    }
    if (live) {
        const float* cr = coarse + ((long)h * nb + qt) * d;
        for (int c = 0; c < d; ++c)
            out[((long)qs * heads + h) * d + c] = bf(acc[c] / l + cr[c] * ld(gate, ((long)h * seq + qs) * d + c));
    }
}

// int8 weight-only (longlive_core::quant::Q8): codes packed 2 per u16 word,
// one f32 scale per `group` columns. Expands to bf16 `q · s` for cuBLAS — the
// twin of `load_w` in the WGSL `_q8` GEMMs.
extern "C" __global__ void fw_dequant_q8(u64 out_, u64 q_, u64 s_, long n, int group) {
    bf16_t* out = (bf16_t*)out_;
    const signed char* q = (const signed char*)q_;
    const float* s = (const float*)s_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = bf((float)q[i] * s[i / group]);
}

// 4-bit weight-only (longlive_core::quant::Q4): codes packed 2 per byte (low
// nibble first), (scale, zero) f32 pairs per `group` columns. Expands to
// bf16 `(q − zero) · scale` — the twin of the WGSL `_q4` GEMMs' `load_w`.
extern "C" __global__ void fw_dequant_q4(u64 out_, u64 q_, u64 sz_, long n, int group) {
    bf16_t* out = (bf16_t*)out_;
    const unsigned char* q = (const unsigned char*)q_;
    const float* sz = (const float*)sz_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c = (float)((q[i >> 1] >> ((i & 1) * 4)) & 15);
    long g = i / group;
    out[i] = bf((c - sz[2 * g + 1]) * sz[2 * g]);
}

// ================================================================ MXFP8 / NVFP4 block-scaled linears
// (longlive_core::quant::{Mxfp8, Nvfp4}; h3-rs's kernels.) Everything below up
// to the "end MXFP8 / NVFP4" line belongs to the block-scaled formats.

// f32 -> E4M3 as cvt.rn.satfinite: round to nearest even, saturate past 448,
// NaN -> 0x7F. Bit-exact twin of `quant::e4m3_satfinite`.
__device__ __forceinline__ unsigned mx_e4m3(float x) {
    unsigned u = __float_as_uint(x);
    unsigned sign = (u >> 24) & 0x80u;
    unsigned a = u & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return sign | 0x7Fu;
    if (a >= 0x43E00000u) return sign | 0x7Eu;
    if (a < 0x3C800000u) return sign | (unsigned)rintf(__uint_as_float(a) * 512.0f);
    int e = (int)(a >> 23) - 127;
    unsigned m = (a >> 20) & 7u;
    unsigned rem = a & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) { m += 1u; if (m == 8u) { m = 0u; e += 1; } }
    return sign | ((unsigned)(e + 7) << 3) | m;
}
// E4M3 byte -> f32 (`quant::e4m3_decode`), powers of two by bit pattern.
__device__ __forceinline__ float mx_e4m3_decode(unsigned b) {
    const unsigned e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 15u && m == 7u) return __int_as_float(0x7FC00000);
    float v = e == 0u ? (float)m * (1.0f / 512.0f) : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}
// E8M0 block exponent: the smallest power of two keeping amax within 448. Returns the biased byte; *inv = 2^-e.
__device__ __forceinline__ unsigned mx_e8m0(float amax, float* inv) {
    int bits = __float_as_int(amax);
    int e0 = ((bits >> 23) & 0xFF) - 135;
    float threshold = __int_as_float(((e0 + 135) << 23) | 0x600000);
    int e = e0 + (amax > threshold ? 1 : 0);
    if (e < -127) e = -127;
    *inv = __int_as_float((127 - e) << 23);
    return (unsigned)(e + 127);
}
// 2^(byte - 127) for an E8M0 byte (byte 0 is the subnormal 2^-127).
__device__ __forceinline__ float mx_e8m0_value(unsigned byte) {
    return byte == 0u ? __uint_as_float(0x400000u) : __uint_as_float(byte << 23);
}
// cuBLASLt VEC32_UE8M0 / VEC16_UE4M3 (torch SWIZZLE_32_4_4) position of the scale of (row, group).
__device__ __forceinline__ long mx_scale_offset(long row, long group, long column_blocks) {
    long tile = (row / 128) * column_blocks + (group / 4);
    return tile * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (group % 4);
}
// One warp per 32-column block of x[rows, k] (bf16): block max, E8M0 scale, E4M3 codes.
// mode 0: codes (u8 [rows, k]) + swizzled scales (u8) for the FP8 GEMM;
// mode 1: the decoded values back to bf16 in `out` (the emulation path; equals the CPU reference exactly,
//         since E4M3 × 2^e is representable in bf16). Twin of `mx_act.wgsl`.
extern "C" __global__ void fw_mx_quant(u64 x_, long blocks, int k, u64 codes_, u64 scales_, u64 out_, int mode) {
    const bf16_t* x = (const bf16_t*)x_;
    const long blk = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= blocks) return;
    const int lane = threadIdx.x & 31;
    const int groups = k >> 5;
    const long row = blk / groups;
    const int g = (int)(blk - row * groups);
    const long idx = row * k + (long)g * 32 + lane;
    const float v = ld(x, idx);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float inv;
    const unsigned byte = mx_e8m0(amax, &inv);
    const unsigned code = mx_e4m3(v * inv);
    if (mode == 0) {
        ((unsigned char*)codes_)[idx] = (unsigned char)code;
        if (lane == 0) ((unsigned char*)scales_)[mx_scale_offset(row, g, (groups + 3) >> 2)] = (unsigned char)byte;
    } else {
        ((bf16_t*)out_)[idx] = bf(mx_e4m3_decode(code) * mx_e8m0_value(byte));
    }
}
// Eight consecutive elements per thread (one 16-byte load), four threads per
// 32-column block: the same math as fw_mx_quant for 16-byte-aligned rows.
// No early return: the 4-lane reductions need every lane of the warp.
extern "C" __global__ void fw_mx_quant8(u64 x_, long total, int k, u64 codes_, u64 scales_, u64 out_, int mode) {
    const long i0 = ((long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const bool valid = i0 < total;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    if (valid) raw = *(const uint4*)((const bf16_t*)x_ + i0);
    float v[8];
    v[0] = __uint_as_float(raw.x << 16); v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
    v[2] = __uint_as_float(raw.y << 16); v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    v[4] = __uint_as_float(raw.z << 16); v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
    v[6] = __uint_as_float(raw.w << 16); v[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (!valid) return;
    float inv;
    const unsigned byte = mx_e8m0(amax, &inv);
    if (mode == 0) {
        unsigned c[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = mx_e4m3(v[j] * inv);
        uint2 packed = make_uint2(c[0] | (c[1] << 8) | (c[2] << 16) | (c[3] << 24), c[4] | (c[5] << 8) | (c[6] << 16) | (c[7] << 24));
        *(uint2*)((unsigned char*)codes_ + i0) = packed;
        if ((threadIdx.x & 3) == 0) {
            const long row = i0 / k; const int g = (int)((i0 - row * k) >> 5);
            ((unsigned char*)scales_)[mx_scale_offset(row, g, ((k >> 5) + 3) >> 2)] = (unsigned char)byte;
        }
    } else {
        const float scale = mx_e8m0_value(byte);
        unsigned o[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = bf(mx_e4m3_decode(mx_e4m3(v[j] * inv)) * scale);
        *(uint4*)((bf16_t*)out_ + i0) = make_uint4(o[0] | (o[1] << 16), o[2] | (o[3] << 16), o[4] | (o[5] << 16), o[6] | (o[7] << 16));
    }
}
// Expand MXFP8 weight codes + swizzled scales to bf16 (the emulation path before Blackwell).
extern "C" __global__ void fw_dequant_mxfp8(u64 out_, u64 codes_, u64 scales_, long n, int k) {
    bf16_t* out = (bf16_t*)out_;
    const unsigned char* q = (const unsigned char*)codes_;
    const unsigned char* sc = (const unsigned char*)scales_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long row = i / k; const int c = (int)(i - row * k);
    const int groups = k >> 5;
    const unsigned e = sc[mx_scale_offset(row, c >> 5, (groups + 3) >> 2)];
    out[i] = bf(mx_e4m3_decode(q[i]) * mx_e8m0_value(e));
}

// NVFP4: E2M1 codes 2 per byte, one E4M3 scale per 16 columns, one alpha.
// E2M1 code (sign in bit 3) -> f32: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float e2m1(unsigned c) {
    const unsigned m = c & 7u;
    const float v = m < 2u ? 0.5f * (float)m : __uint_as_float((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    return (c & 8u) ? -v : v;
}
// Expand to bf16 as `(e2m1 · e4m3) · alpha`. first_high: the even column in
// the high nibble (ComfyUI); swz: the scales in cuBLASLt's VEC16_UE4M3 tiles
// (a W4A4 weight), else row-major. Rows from row0 on (one launch per part of
// a matrix whose parts keep their own tensor scale); out starts at row0.
extern "C" __global__ void fw_dequant_nvfp4(u64 out_, u64 q_, u64 s_, long n, int cols, float alpha, int first_high, int swz,
                                            long row0) {
    bf16_t* out = (bf16_t*)out_;
    const unsigned char* q = (const unsigned char*)q_;
    const unsigned char* s = (const unsigned char*)s_;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long gi = row0 * cols + i;
    const long r = gi / cols; const int c = (int)(gi - r * cols);
    const int shift = ((int)(gi & 1) ^ first_high) * 4;
    const unsigned code = (q[gi >> 1] >> shift) & 15u;
    const long si = swz ? mx_scale_offset(r, c / 16, ((cols / 16) + 3) / 4) : r * (cols / 16) + c / 16;
    out[i] = bf(__fmul_rn(__fmul_rn(e2m1(code), mx_e4m3_decode(s[si])), alpha));
}
// The W4A4 per-call state: s[0] the activation maximum (float bits), s[1] the GEMM's alpha, s[2] its beta (0),
// s[4..8] the alphas of a fused matrix's parts (fw_nv_quant writes them).
extern "C" __global__ void fw_nv_prep(u64 s_) {
    unsigned* s = (unsigned*)s_;
    s[0] = 0u;
    s[1] = 0u;
    s[2] = 0u;
}
// max |x| over n bf16 values into s[0]: non-negative floats order like their bits, so a global atomicMax
// on the bits works (WGSL has no float atomics and reduces in passes: nv_amax.wgsl), and a NaN
// (0x7FC00000 after fabsf) wins as in the reference.
extern "C" __global__ void fw_nv_amax(u64 x_, long n, u64 s_) {
    const bf16_t* x = (const bf16_t*)x_;
    float m = 0.0f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const float v = fabsf(ld(x, i));
        if (v > m || v != v) m = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float t = __shfl_xor_sync(0xffffffffu, m, o);
        if (t > m || t != t) m = t;
    }
    __shared__ float wm[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) wm[w] = m;
    __syncthreads();
    if (w == 0) {
        m = lane < (int)(blockDim.x >> 5) ? wm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            const float t = __shfl_xor_sync(0xffffffffu, m, o);
            if (t > m || t != t) m = t;
        }
        if (lane == 0) atomicMax((unsigned*)s_, __float_as_uint(m));
    }
}
// f32 -> E2M1 code (sign in bit 3), round to nearest even, saturate at ±6, NaN -> 0: quant::e2m1_code.
__device__ __forceinline__ unsigned nv_e2m1(float v) {
    const float a = fabsf(v);
    unsigned m;
    if (a != a || a <= 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a <= 2.5f) m = 4u;
    else if (a < 3.5f) m = 5u;
    else if (a <= 5.0f) m = 6u;
    else m = 7u;
    return (m != 0u && signbit(v)) ? (m | 8u) : m;
}
// ---- the LongLive 2.0 NVFP4 release's recipes (quant::{fp4_global, fp4_block}): 0 h3, 1 TransformerEngine,
// 2 FourOverSix (MSE). Every f32 step correctly rounded and uncontracted (__f*_rn), the error sum an FMA.
__device__ __forceinline__ void fp4_global(int recipe, float amax, float* enc, float* dec) {
    const float fmax = 3.402823466e38f;
    if (recipe == 1) {
        const float e = fminf(__fdiv_rn(2688.0f, amax), fmax);
        if (amax == 0.0f || e == 0.0f || e != e) { *enc = 1.0f; *dec = 1.0f; }
        else { *enc = e; *dec = __fdiv_rn(1.0f, e); }
        return;
    }
    *enc = 0.0f;
    *dec = 0.0f;
    if (!(amax > 0.0f && amax <= fmax)) return;
    if (recipe == 2) { *enc = __fdiv_rn(1536.0f, amax); *dec = __fdiv_rn(1.0f, *enc); }
    else { *enc = __fdiv_rn(2688.0f, amax); *dec = __fdiv_rn(amax, 2688.0f); }
}
// min(1 / (scale · decode), FLT_MAX).
__device__ __forceinline__ float fp4_inv(float sf, float dec) {
    return fminf(__fdiv_rn(1.0f, __fmul_rn(sf, dec)), 3.402823466e38f);
}
// FourOverSix's running error: `((e2m1 · scale) · amax) / 1536 − x` squared into e, one rounding.
__device__ __forceinline__ float fos_err(float x, float sf, float inv, float amax, float e) {
    const float val = __fdiv_rn(__fmul_rn(__fmul_rn(e2m1(nv_e2m1(__fmul_rn(x, inv))), sf), amax), 1536.0f);
    const float d = __fsub_rn(val, x);
    return __fmaf_rn(d, d, e);
}
// A 16-value block's E4M3 scale byte under recipe 1 / 2, *inv the codes' multiplier (codes e2m1(x · inv)).
__device__ __forceinline__ unsigned fp4_scale(int recipe, const float* v, float bmax, float amax, float enc, float dec,
                                              float* inv) {
    if (recipe == 1) {
        const unsigned sb = mx_e4m3(__fmul_rn(bmax, __fmul_rn(enc, __int_as_float(0x3E2AAAAB))));
        *inv = fp4_inv(mx_e4m3_decode(sb), dec);
        return sb;
    }
    if (!(amax > 0.0f)) { *inv = 0.0f; return 0u; }
    const float high = __fmul_rn(__fdiv_rn(bmax, 6.0f), enc);
    const unsigned s4 = mx_e4m3(__fmul_rn(high, 1.5f)), s6 = mx_e4m3(high);
    const float sf4 = mx_e4m3_decode(s4), sf6 = mx_e4m3_decode(s6);
    const float i4 = fp4_inv(sf4, dec), i6 = fp4_inv(sf6, dec);
    float e4 = 0.0f, e6 = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        e4 = fos_err(v[j], sf4, i4, amax, e4);
        e6 = fos_err(v[j], sf6, i6, amax, e6);
    }
    if (e4 < e6) { *inv = i4; return s4; }
    *inv = i6;
    return s6;
}
// ---- end release recipes
// One thread per 16-column block of x[rows, k] (bf16), with the call's maximum in s[0]:
// scale byte e4m3(amax_b / 6 · encode), codes e2m1(v · (encode / scale)) (quant::nvfp4_block: the same
// f32 operations in the same order, correctly rounded, no contraction). Twin of `nv_act.wgsl`.
// mode 0: codes two per byte (even column low) + VEC16_UE4M3 scales for the FP4 GEMM, and alpha_w · decode
//         into s[1]; mode 1: the decoded values e2m1 · scale · decode back to bf16 (the emulation path).
extern "C" __global__ void fw_nv_quant(u64 x_, long blocks, int k, u64 s_, int recipe, float a0, float a1, float a2,
                                       float a3, u64 codes_, u64 scales_, u64 out_, int mode) {
    const bf16_t* x = (const bf16_t*)x_;
    const long blk = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= blocks) return;
    const float amax = __uint_as_float(((const unsigned*)s_)[0]);
    float enc, dec;
    fp4_global(recipe, amax, &enc, &dec);
    if (blk == 0 && mode == 0) {
        float* st = (float*)s_;
        st[1] = __fmul_rn(dec, a0);
        st[4] = __fmul_rn(dec, a0);
        st[5] = __fmul_rn(dec, a1);
        st[6] = __fmul_rn(dec, a2);
        st[7] = __fmul_rn(dec, a3);
    }
    const int groups = k >> 4;
    const long row = blk / groups;
    const int g = (int)(blk - row * groups);
    const long base = row * k + (long)g * 16;
    float v[16];
    float bmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = ld(x, base + j);
        const float a = fabsf(v[j]);
        if (a > bmax || a != a) bmax = a;
    }
    // h3: codes e2m1(v · (encode / scale)), none for a zero scale; the release recipes: e2m1(v · inv).
    unsigned sb;
    float m;
    bool zero = false;
    if (recipe == 0) {
        sb = mx_e4m3(__fmul_rn(__fdiv_rn(bmax, 6.0f), enc));
        const float sf0 = mx_e4m3_decode(sb);
        zero = !(sf0 > 0.0f);
        m = zero ? 0.0f : __fdiv_rn(enc, sf0);
    } else {
        sb = fp4_scale(recipe, v, bmax, amax, enc, dec, &m);
    }
    const float sf = mx_e4m3_decode(sb);
    if (mode == 0) {
        unsigned char* c = (unsigned char*)codes_ + base / 2;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const unsigned lo = zero ? 0u : nv_e2m1(__fmul_rn(v[2 * j], m));
            const unsigned hi = zero ? 0u : nv_e2m1(__fmul_rn(v[2 * j + 1], m));
            c[j] = (unsigned char)(lo | (hi << 4));
        }
        ((unsigned char*)scales_)[mx_scale_offset(row, g, (groups + 3) >> 2)] = (unsigned char)sb;
    } else {
        bf16_t* out = (bf16_t*)out_;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const unsigned code = zero ? 0u : nv_e2m1(__fmul_rn(v[j], m));
            out[base + j] = bf(__fmul_rn(__fmul_rn(e2m1(code), sf), dec));
        }
    }
}

// ---- 4-bit K/V cache (the release's kv_quant; quant::{kv4_quantize, kv4_value, Kv4Layout}). Twins of
// kv4_amax.wgsl / kv4_store.wgsl / kv4_load.wgsl.
// max |x| over rows [from, from + len) of every head of x ([heads, n, d], bf16) into s[0] (bits, atomicMax).
extern "C" __global__ void fw_kv4_amax(u64 x_, long n, long from, long len, int heads, int d, u64 s_) {
    const bf16_t* x = (const bf16_t*)x_;
    const long per = len * d, total = (long)heads * per;
    float m = 0.0f;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        const long h = i / per;
        const float v = fabsf(ld(x, (h * n + from) * d + (i - h * per)));
        if (v > m || v != v) m = v;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float t = __shfl_xor_sync(0xffffffffu, m, o);
        if (t > m || t != t) m = t;
    }
    __shared__ float wm[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) wm[w] = m;
    __syncthreads();
    if (w == 0) {
        m = lane < (int)(blockDim.x >> 5) ? wm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            const float t = __shfl_xor_sync(0xffffffffu, m, o);
            if (t > m || t != t) m = t;
        }
        if (lane == 0) atomicMax((unsigned*)s_, __float_as_uint(m));
    }
}
// Rows [from, from + len) of every head into the 4-bit cache at dst_row, FourOverSix with the maximum in s[0].
// One thread per 64 channels of a row: four blocks, eight code words, one scale word; the row's maximum slot
// from head 0's first thread.
extern "C" __global__ void fw_kv4_store(u64 x_, long n, long from, long len, int heads, int d, u64 s_, u64 dst_,
                                        long dst_row, long stride, long s_off, long a_off) {
    const bf16_t* x = (const bf16_t*)x_;
    unsigned* dst = (unsigned*)dst_;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int per_row = d / 64;
    if (t >= (long)heads * len * per_row) return;
    const int q = (int)(t % per_row);
    const long hr = t / per_row;
    const long i = hr % len, h = hr / len;
    const long src = (h * n + from + i) * d + q * 64;
    const long ri = h * stride + dst_row + i;
    const float amax = __uint_as_float(((const unsigned*)s_)[0]);
    float enc, dec;
    fp4_global(2, amax, &enc, &dec);
    unsigned scales = 0u;
    for (int b = 0; b < 4; b++) {
        float v[16];
        float bmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            v[j] = ld(x, src + b * 16 + j);
            const float a = fabsf(v[j]);
            if (a > bmax || a != a) bmax = a;
        }
        float inv;
        const unsigned sb = fp4_scale(2, v, bmax, amax, enc, dec, &inv);
        unsigned w0 = 0u, w1 = 0u;
        if (amax > 0.0f) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                w0 |= nv_e2m1(__fmul_rn(v[j], inv)) << (4 * j);
                w1 |= nv_e2m1(__fmul_rn(v[8 + j], inv)) << (4 * j);
            }
        }
        scales |= sb << (8 * b);
        const long cw = ri * (d / 8) + q * 8 + b * 2;
        dst[cw] = w0;
        dst[cw + 1] = w1;
    }
    dst[s_off + ri * per_row + q] = scales;
    if (h == 0 && q == 0) dst[a_off + dst_row + i] = __float_as_uint(amax);
}
// Rows [row, row + len) of every head of the 4-bit cache decoded into dst ([heads, dst_stride, d], bf16) at
// dst_row: bf16((e2m1 · scale) · (amax · f32(1/1536))). One thread per code word.
extern "C" __global__ void fw_kv4_load(u64 src_, int heads, int d, long stride, long row, long len, u64 dst_,
                                       long dst_row, long dst_stride, long s_off, long a_off) {
    const unsigned* src = (const unsigned*)src_;
    bf16_t* dst = (bf16_t*)dst_;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int words = d / 8;
    if (t >= (long)heads * len * words) return;
    const int c8 = (int)(t % words);
    const long hr = t / words;
    const long i = hr % len, h = hr / len;
    const long ri = h * stride + row + i;
    const unsigned codes = src[ri * words + c8];
    const int g = c8 / 2;
    const unsigned sb = (src[s_off + ri * (d / 64) + g / 4] >> (8 * (g % 4))) & 255u;
    const float sf = mx_e4m3_decode(sb);
    const float gs = __fmul_rn(__uint_as_float(src[a_off + row + i]), __int_as_float(0x3A2AAAAB));
    const long o = (h * dst_stride + dst_row + i) * d + c8 * 8;
#pragma unroll
    for (int j = 0; j < 8; j++) dst[o + j] = bf(__fmul_rn(__fmul_rn(e2m1((codes >> (4 * j)) & 15u), sf), gs));
}
// ---- end 4-bit K/V cache

// ---- TriAttention (longlive_core::triattn): one thread per (head, scored
// row) of a bf16 K cache `[heads, stride, d]`. RoPE is inverted at the row's
// tail-anchored position, phi is the phase of q̄ · conj(k) per frequency
// pair, cos(δ·ω + φ) is summed over the temporal pairs for the geometric
// offsets δ (mean or max over them) plus the (|q| − |q̄|)·|k| term; f32
// scores into out[out_off + h·rows + r]. Spatial pairs see no offset.
extern "C" __global__ void fw_kv_tri_scores(u64 k_, int heads, long stride, int d, long row0, int rows, u64 stats_,
                                            long stats_off, u64 omega_, int tpf, int grid_w, long pos0, long cur_end,
                                            int offsets, int agg_max, int tc, int hc, u64 out_, long out_off) {
    const bf16_t* k = (const bf16_t*)k_;
    const float* stats = (const float*)stats_ + stats_off;
    const float* omega = (const float*)omega_;
    float* out = (float*)out_ + out_off;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long)heads * rows) return;
    const int r = (int)(t % rows);
    const int h = (int)(t / rows);
    const int freq = d / 2;
    const long pos = pos0 + r;
    const float frame = (float)(pos / tpf);
    const int rem = (int)(pos % tpf);
    const float hh = (float)(rem / grid_w), ww = (float)(rem % grid_w);
    const float delta0 = (float)cur_end - frame;
    const float* q_re = stats + (long)h * freq;
    const float* q_im = stats + (long)(heads + h) * freq;
    const float* q_abs = stats + (long)(2 * heads + h) * freq;
    const long rbase = ((long)h * stride + row0 + r) * d;
    double base[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    double extra = 0;
    for (int f = 0; f < freq; f++) {
        const float coord = f < tc ? frame : (f < tc + hc ? hh : ww);
        const float w = omega[f];
        const float ang = coord * w;
        float sa, ca;
        sincosf(ang, &sa, &ca);
        const float kr = ld(k, rbase + 2 * f), ki = ld(k, rbase + 2 * f + 1);
        const float pr = kr * ca + ki * sa;
        const float pi = ki * ca - kr * sa;
        const float qr = q_re[f], qi = q_im[f];
        const float phi = atan2f(qi * pr - qr * pi, qr * pr + qi * pi);
        const float kabs = hypotf(pr, pi);
        const float qm = hypotf(qr, qi);
        const float amp = qm * kabs;
        extra += (double)((q_abs[f] - qm) * kabs);
        const float wt = f < tc ? w : 0.0f;
#pragma unroll
        for (int o = 0; o < 8; o++) {
            if (o < offsets) base[o] += (double)(amp * cosf((delta0 + (float)(1 << o)) * wt + phi));
        }
    }
    float acc = agg_max ? __int_as_float(0xff800000) : 0.0f;  // -inf
#pragma unroll
    for (int o = 0; o < 8; o++) {
        if (o < offsets) {
            const float c = (float)(base[o] + extra);
            acc = agg_max ? fmaxf(acc, c) : acc + c;
        }
    }
    out[(long)h * rows + r] = agg_max ? acc : acc / (float)offsets;
}

// dst[h, j] = src[h, keep[keep_off + h·n + j]]: one thread per pair of bf16.
extern "C" __global__ void fw_kv_gather(u64 src_, int heads, long stride, int d, u64 keep_, long keep_off, int n,
                                        u64 dst_) {
    const unsigned* src = (const unsigned*)src_;
    const unsigned* keep = (const unsigned*)keep_ + keep_off;
    unsigned* dst = (unsigned*)dst_;
    const long t = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const int words = d / 2;
    if (t >= (long)heads * n * words) return;
    const int c = (int)(t % words);
    const long hj = t / words;
    const int j = (int)(hj % n);
    const int h = (int)(hj / n);
    const long r = keep[(long)h * n + j];
    dst[((long)h * stride + j) * words + c] = src[((long)h * stride + r) * words + c];
}
// ---- end TriAttention
// ================================================================ end MXFP8 / NVFP4

// Tensor-core implicit-GEMM conv (sm_80+), same contract as fw_conv2d:
// M = output pixels (frames·oh·ow), N = cout, K = (cin_a + cin_b)·k² in
// (ci, ky, kx) order, bf16 mma.sync.m16n8k16 with f32 accumulation.
// Block tile 128 (M) × 64 (N) × 32 (K), 4 warps as 2 × 2, 64 × 32 per warp.
// Each thread owns one pixel row of the A tile: its (f, oy, ox) is computed
// once, and (ci, ky, kx) advance by counting, so the gather has no divisions.
// The next K tile is fetched into registers while the current one is used.
#define CV_BM 128
#define CV_BN 64
#define CV_BK 32
#define CV_LD 20   // u32 words per smem row: 32 bf16 + 8 pad; conflict-free fragment reads

extern "C" __global__ void __launch_bounds__(128) fw_conv2d_mma(
        u64 a_, u64 b_, u64 w_, u64 bias_, u64 res_, u64 out_,
        int frames, int cin_a, int cin_b, int cout, int h, int w,
        int up, int k, int has_bias, int ep) {
    __shared__ unsigned As[CV_BM * CV_LD];
    __shared__ unsigned Bs[CV_BN * CV_LD];
    const unsigned short *a = (const unsigned short*)a_, *b = (const unsigned short*)b_;
    const unsigned short *wt = (const unsigned short*)w_;
    const bf16_t *bias = (const bf16_t*)bias_, *res = (const bf16_t*)res_;
    bf16_t* out = (bf16_t*)out_;
    const int oh = h * up, ow = w * up, kk2 = k * k, kt = (cin_a + cin_b) * kk2, pad = k / 2;
    const long plane = (long)oh * ow, mt = (long)frames * plane;
    const long m0 = ((long)blockIdx.y + (long)blockIdx.z * gridDim.y) * CV_BM;
    const int n0 = blockIdx.x * CV_BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1, g = lane >> 2, t = lane & 3;

    // This thread's A row: one output pixel.
    const long m = m0 + tid;
    const bool mok = m < mt;
    long fa = 0, fb = 0;
    int oy = 0, ox = 0;
    if (mok) {
        const long f = m / plane, rr = m - f * plane;
        oy = (int)(rr / ow); ox = (int)(rr - (long)oy * ow);
        fa = f * cin_a * (long)h * w;
        fb = f * (long)cin_b * h * w;
    }
    const long hw = (long)h * w;
    // B: 64 rows × 32 k; thread → row tid/2, k half (tid&1)·16.
    const int bn = tid >> 1, bh = (tid & 1) * 16;
    const bool bok = n0 + bn < cout;
    const unsigned short* wrow = wt + (long)(n0 + bn) * kt;

    unsigned ra[16], rb[8];
    auto fetch = [&](int k0) {
        // A: 32 consecutive k of this pixel, (ci, ky, kx) counted from k0.
        int ci = k0 / kk2, q = k0 - ci * kk2, ky = q / k, kx = q - ky * k;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            unsigned v[2];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int gk = k0 + 2 * p + e;
                unsigned short x = 0;
                if (mok && gk < kt) {
                    const int yy = oy + ky - pad, xx = ox + kx - pad;
                    if (yy >= 0 && xx >= 0 && yy < oh && xx < ow) {
                        const int sy = up == 2 ? yy >> 1 : yy, sx = up == 2 ? xx >> 1 : xx;
                        x = ci < cin_a ? a[fa + ci * hw + (long)sy * w + sx]
                                       : b[fb + (ci - cin_a) * hw + (long)sy * w + sx];
                    }
                }
                v[e] = x;
                if (++kx == k) { kx = 0; if (++ky == k) { ky = 0; ++ci; } }
            }
            ra[p] = v[0] | (v[1] << 16);
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int gk = k0 + bh + 2 * p;
            const unsigned lo = (bok && gk < kt) ? wrow[gk] : 0u;
            const unsigned hi = (bok && gk + 1 < kt) ? wrow[gk + 1] : 0u;
            rb[p] = lo | (hi << 16);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    fetch(0);
    for (int k0 = 0; k0 < kt; k0 += CV_BK) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) As[tid * CV_LD + p] = ra[p];
        #pragma unroll
        for (int p = 0; p < 8; ++p) Bs[bn * CV_LD + (bh >> 1) + p] = rb[p];
        __syncthreads();
        if (k0 + CV_BK < kt) fetch(k0 + CV_BK);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kw = ks * 8 + t;   // u32 column of k = ks·16 + 2t
            unsigned bf[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn * 32 + j * 8 + g;
                bf[j][0] = Bs[n * CV_LD + kw];
                bf[j][1] = Bs[n * CV_LD + kw + 4];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = wm * 64 + i * 16 + g;
                const unsigned a0 = As[r0 * CV_LD + kw], a1 = As[(r0 + 8) * CV_LD + kw];
                const unsigned a2 = As[r0 * CV_LD + kw + 4], a3 = As[(r0 + 8) * CV_LD + kw + 4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a0, a1, a2, a3, bf[j][0], bf[j][1]);
            }
        }
        __syncthreads();
    }

    // Epilogue: c0,c1 = (row g, cols 2t, 2t+1); c2,c3 = row g + 8.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int hrow = 0; hrow < 2; ++hrow) {
            const long mm = m0 + wm * 64 + i * 16 + g + hrow * 8;
            if (mm >= mt) continue;
            const long f = mm / plane, px = mm - f * plane;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + wn * 32 + j * 8 + 2 * t + c;
                    if (n >= cout) continue;
                    float v = acc[i][j][hrow * 2 + c] + (has_bias ? ld(bias, n) : 0.0f);
                    const long o = (f * cout + n) * plane + px;
                    if (ep == 1) v = fmaxf(v, 0.0f);
                    if (ep == 2) v = fmaxf(v + ld(res, o), 0.0f);
                    if (ep == 3 && v < 0.0f) v *= ld(res, n);
                    out[o] = bf(v);
                }
            }
        }
    }
}

// ---- Wan VAE encoder ----

// Implicit-GEMM 3-D conv over one frame-major volume `[t, cin, h, w]` (see
// longlive-wgpu conv3d.wgsl): M = ot·oh·ow output voxels, N = cout, K =
// cin·kt·kh·kw in (ci, dt, dy, dx) order. Zero padding (pt / ph / pw in
// front, the back implied by the input bounds) and strides by address.
// Output `[ot, cout, oh, ow]`; epilogue 0 none, 1 relu, 2 add + relu, 4 add.
// 64×64 tile, 16×16 threads, 4×4 outputs per thread at stride 16, K step 16.
extern "C" __global__ void fw_conv3d(u64 x_, u64 w_, u64 bias_, u64 res_, u64 out_,
                                     int cin, int cout, int t, int h, int w,
                                     int kt, int kh, int kw, int st, int sh, int sw,
                                     int pt, int ph, int pw, int ot, int oh, int ow,
                                     int has_bias, int ep) {
    __shared__ float xs[16][64];
    __shared__ float wsm[16][64];
    const bf16_t *x = (const bf16_t*)x_, *wt = (const bf16_t*)w_;
    const bf16_t *bias = (const bf16_t*)bias_, *res = (const bf16_t*)res_;
    bf16_t* out = (bf16_t*)out_;
    const int klen = cin * kt * kh * kw;
    const long plane = (long)oh * ow, mt = (long)ot * plane;
    const long m0 = ((long)blockIdx.y + (long)blockIdx.z * gridDim.y) * 64;
    const int n0 = blockIdx.x * 64, tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < klen; k0 += 16) {
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * 256, r = e / 16, kk = e % 16, gk = k0 + kk;
            float xv = 0.0f;
            const long m = m0 + r;
            if (m < mt && gk < klen) {
                const long to = m / plane, rr = m % plane;
                const int oy = rr / ow, ox = rr % ow;
                const int dx = gk % kw, r1 = gk / kw, dy = r1 % kh, r2 = r1 / kh;
                const int dt = r2 % kt, ci = r2 / kt;
                const long ti = to * st + dt - pt;
                const int yi = oy * sh + dy - ph, xi = ox * sw + dx - pw;
                if (ti >= 0 && yi >= 0 && xi >= 0 && ti < t && yi < h && xi < w)
                    xv = ld(x, ((ti * cin + ci) * h + yi) * (long)w + xi);
            }
            xs[kk][r] = xv;
            wsm[kk][r] = (n0 + r < cout && gk < klen) ? ld(wt, (long)(n0 + r) * klen + gk) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float av[4], bv[4];
            for (int i = 0; i < 4; ++i) { av[i] = xs[kk][ty + 16 * i]; bv[i] = wsm[kk][tx + 16 * i]; }
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const long m = m0 + ty + 16 * i;
        if (m >= mt) continue;
        const long to = m / plane, px = m % plane;
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tx + 16 * j;
            if (n >= cout) continue;
            float v = acc[i][j] + (has_bias ? ld(bias, n) : 0.0f);
            const long o = (to * cout + n) * plane + px;
            if (ep == 1) v = fmaxf(v, 0.0f);
            if (ep == 2) v = fmaxf(v + ld(res, o), 0.0f);
            if (ep == 4) v += ld(res, o);
            out[o] = bf(v);
        }
    }
}

// Tensor-core twin of fw_conv3d (sm_80+), the fw_conv2d_mma structure: block
// tile 128 (M) × 64 (N) × 32 (K), 4 warps as 2 × 2, bf16 m16n8k16 with f32
// accumulation. Each thread owns one output voxel of the A tile: (to, oy, ox)
// computed once, (ci, dt, dy, dx) advanced by counting.
extern "C" __global__ void __launch_bounds__(128) fw_conv3d_mma(
        u64 x_, u64 w_, u64 bias_, u64 res_, u64 out_,
        int cin, int cout, int t, int h, int w,
        int kt, int kh, int kw, int st, int sh, int sw,
        int pt, int ph, int pw, int ot, int oh, int ow,
        int has_bias, int ep) {
    __shared__ unsigned As[CV_BM * CV_LD];
    __shared__ unsigned Bs[CV_BN * CV_LD];
    const unsigned short *x = (const unsigned short*)x_, *wt = (const unsigned short*)w_;
    const bf16_t *bias = (const bf16_t*)bias_, *res = (const bf16_t*)res_;
    bf16_t* out = (bf16_t*)out_;
    const int khw = kh * kw, ktaps = kt * khw, klen = cin * ktaps;
    const long plane = (long)oh * ow, mt = (long)ot * plane;
    const long m0 = ((long)blockIdx.y + (long)blockIdx.z * gridDim.y) * CV_BM;
    const int n0 = blockIdx.x * CV_BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1, g = lane >> 2, tq = lane & 3;

    // This thread's A row: one output voxel, as its top-left-front input tap.
    const long m = m0 + tid;
    const bool mok = m < mt;
    long t0 = 0;
    int y0 = 0, x0 = 0;
    if (mok) {
        const long to = m / plane, rr = m - to * plane;
        const int oy = (int)(rr / ow), ox = (int)(rr - (long)oy * ow);
        t0 = to * st - pt;
        y0 = oy * sh - ph;
        x0 = ox * sw - pw;
    }
    const long hw = (long)h * w, fstride = (long)cin * hw;
    // B: 64 rows × 32 k; thread → row tid/2, k half (tid&1)·16.
    const int bn = tid >> 1, bh = (tid & 1) * 16;
    const bool bok = n0 + bn < cout;
    const unsigned short* wrow = wt + (long)(n0 + bn) * klen;

    unsigned ra[16], rb[8];
    auto fetch = [&](int k0) {
        int ci = k0 / ktaps, q = k0 - ci * ktaps;
        int dt = q / khw;
        q -= dt * khw;
        int dy = q / kw, dx = q - dy * kw;
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            unsigned v[2];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int gk = k0 + 2 * p + e;
                unsigned short xv = 0;
                if (mok && gk < klen) {
                    const long ti = t0 + dt;
                    const int yi = y0 + dy, xi = x0 + dx;
                    if (ti >= 0 && yi >= 0 && xi >= 0 && ti < t && yi < h && xi < w)
                        xv = x[ti * fstride + ci * hw + (long)yi * w + xi];
                }
                v[e] = xv;
                if (++dx == kw) { dx = 0; if (++dy == kh) { dy = 0; if (++dt == kt) { dt = 0; ++ci; } } }
            }
            ra[p] = v[0] | (v[1] << 16);
        }
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int gk = k0 + bh + 2 * p;
            const unsigned lo = (bok && gk < klen) ? wrow[gk] : 0u;
            const unsigned hi = (bok && gk + 1 < klen) ? wrow[gk + 1] : 0u;
            rb[p] = lo | (hi << 16);
        }
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    fetch(0);
    for (int k0 = 0; k0 < klen; k0 += CV_BK) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) As[tid * CV_LD + p] = ra[p];
        #pragma unroll
        for (int p = 0; p < 8; ++p) Bs[bn * CV_LD + (bh >> 1) + p] = rb[p];
        __syncthreads();
        if (k0 + CV_BK < klen) fetch(k0 + CV_BK);
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kc = ks * 8 + tq;   // u32 column of k = ks·16 + 2tq
            unsigned bfr[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn * 32 + j * 8 + g;
                bfr[j][0] = Bs[n * CV_LD + kc];
                bfr[j][1] = Bs[n * CV_LD + kc + 4];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r0 = wm * 64 + i * 16 + g;
                const unsigned a0 = As[r0 * CV_LD + kc], a1 = As[(r0 + 8) * CV_LD + kc];
                const unsigned a2 = As[r0 * CV_LD + kc + 4], a3 = As[(r0 + 8) * CV_LD + kc + 4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma_bf16(acc[i][j], a0, a1, a2, a3, bfr[j][0], bfr[j][1]);
            }
        }
        __syncthreads();
    }

    // Epilogue: c0,c1 = (row g, cols 2tq, 2tq+1); c2,c3 = row g + 8.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int hrow = 0; hrow < 2; ++hrow) {
            const long mm = m0 + wm * 64 + i * 16 + g + hrow * 8;
            if (mm >= mt) continue;
            const long to = mm / plane, px = mm - to * plane;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int n = n0 + wn * 32 + j * 8 + 2 * tq + c;
                    if (n >= cout) continue;
                    float v = acc[i][j][hrow * 2 + c] + (has_bias ? ld(bias, n) : 0.0f);
                    const long o = (to * cout + n) * plane + px;
                    if (ep == 1) v = fmaxf(v, 0.0f);
                    if (ep == 2) v = fmaxf(v + ld(res, o), 0.0f);
                    if (ep == 4) v += ld(res, o);
                    out[o] = bf(v);
                }
            }
        }
    }
}

// ---- frame-major conv3d / conv2d as im2col + cuBLAS (ltx-rs's path) --------
// fw_im2col_fm: the column block of output frames f0 + blockIdx.z, pixels
// p0 .. p0 + mc of each: col[z][k][m] (row stride ld, frame stride fstride)
// for k = (ci, dt, dy, dx) over a frame-major input (frame ti = [cin_a
// channels of a | cin_b of b], each h × w as stored). The input is read
// through a nearest ×`up` upsample (conv2d's `upsample`): the logical frame
// is (h·up) × (w·up) and padding applies to it. Zero outside the volume.
// Each thread fills 8 consecutive pixels (one index decode, then (oy, ox)
// advanced by counting) with one 16-byte store: ld and fstride are multiples
// of 8, so every store is aligned and stays inside its row (m < mc ≤ ld);
// pixels past mc write zeros into the row's padding.
extern "C" __global__ void fw_im2col_fm(u64 a_, u64 b_, u64 col_, int mc, int ld, long fstride, int p0, int f0,
                                        int cin_a, int cin_b, int t, int h, int w, int up,
                                        int kt, int kh, int kw, int st, int sh, int sw,
                                        int pt, int ph, int pw, int oh, int ow) {
    const unsigned short *a = (const unsigned short*)a_, *b = (const unsigned short*)b_;
    const int k = blockIdx.y;
    const int dx = k % kw, dy = (k / kw) % kh, dt = (k / (kw * kh)) % kt, ci = k / (kw * kh * kt);
    const int fo = f0 + blockIdx.z;
    const int ti = fo * st + dt - pt;
    const long hw = (long)h * w;
    const unsigned short* src = nullptr;
    if (ti >= 0 && ti < t)
        src = ci < cin_a ? a + ((long)ti * cin_a + ci) * hw : b + ((long)ti * cin_b + (ci - cin_a)) * hw;
    unsigned short* row = (unsigned short*)col_ + (long)blockIdx.z * fstride + (long)k * ld;
    const int lh = h * up, lw = w * up;
    for (int m = (blockIdx.x * blockDim.x + threadIdx.x) * 8; m < mc; m += gridDim.x * blockDim.x * 8) {
        const int gp = p0 + m;
        int oy = gp / ow, ox = gp - oy * ow;
        unsigned short v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short e = 0;
            if (src && m + j < mc) {
                const int yy = oy * sh + dy - ph, xx = ox * sw + dx - pw;
                if (yy >= 0 && xx >= 0 && yy < lh && xx < lw) e = src[(long)(yy / up) * w + xx / up];
            }
            v[j] = e;
            if (++ox == ow) { ox = 0; ++oy; }
        }
        uint4 q;
        q.x = v[0] | ((unsigned)v[1] << 16);
        q.y = v[2] | ((unsigned)v[3] << 16);
        q.z = v[4] | ((unsigned)v[5] << 16);
        q.w = v[6] | ((unsigned)v[7] << 16);
        *(uint4*)(row + m) = q;
    }
}

// fw_conv_epilogue_fm: in place on a frame-major out [frames, cout, plane]:
// + bias[co], then the conv epilogue (1 relu, 2 relu(y + res), 3 PReLU with
// res = slopes[cout], 4 y + res; res otherwise in out's layout).
extern "C" __global__ void fw_conv_epilogue_fm(u64 out_, u64 bias_, u64 res_, long n, long plane, int cout,
                                               int has_bias, int ep) {
    bf16_t* out = (bf16_t*)out_;
    const bf16_t *bias = (const bf16_t*)bias_, *res = (const bf16_t*)res_;
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int co = (int)((i / plane) % cout);
    float v = ld(out, i) + (has_bias ? ld(bias, co) : 0.0f);
    if (ep == 1) v = fmaxf(v, 0.0f);
    if (ep == 2) v = fmaxf(v + ld(res, i), 0.0f);
    if (ep == 3 && v < 0.0f) v *= ld(res, co);
    if (ep == 4) v += ld(res, i);
    out[i] = bf(v);
}

// Per location of a frame-major `[t, c, hw]` volume: RMS norm over the c
// channels, `x / sqrt(mean_c x² + eps) · gamma[c]`, then SiLU when `silu`
// (see channel_norm.wgsl). One thread per location.
extern "C" __global__ void fw_channel_norm(u64 x_, u64 gamma_, u64 out_, long n, int c, long hw,
                                           int has_gamma, float eps, int silu) {
    const bf16_t *x = (const bf16_t*)x_, *gamma = (const bf16_t*)gamma_;
    bf16_t* out = (bf16_t*)out_;
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const long f = id / hw, l = id - f * hw, base = f * c * hw + l;
    float q = 0.0f;
    for (int ci = 0; ci < c; ++ci) {
        const float v = ld(x, base + ci * hw);
        q = fmaf(v, v, q);
    }
    const float inv = 1.0f / sqrtf(q / (float)c + eps);
    for (int ci = 0; ci < c; ++ci) {
        float y = ld(x, base + ci * hw) * inv * (has_gamma ? ld(gamma, ci) : 1.0f);
        if (silu) y = y / (1.0f + expf(-y));
        out[base + ci * hw] = bf(y);
    }
}

// diffusers AvgDown3D (+ a residual) over a frame-major `[t, c, h, w]` volume
// (see avg_down3d.wgsl). One thread per output element of `[ot, co, oh, ow]`.
extern "C" __global__ void fw_avg_down3d(u64 x_, u64 add_, u64 out_, long n, int c, int h, int w,
                                         int st, int sh, int sw, int group, int front, int co,
                                         int has_add) {
    const bf16_t *x = (const bf16_t*)x_, *add = (const bf16_t*)add_;
    bf16_t* out = (bf16_t*)out_;
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int oh = h / sh, ow = w / sw;
    const int xo = id % ow;
    const long r = id / ow;
    const int yo = r % oh, cc = (r / oh) % co;
    const long to = r / ((long)oh * co);
    float acc = 0.0f;
    for (int j = 0; j < group; ++j) {
        const int ch = cc * group + j;
        const int kw = ch % sw, kh = (ch / sw) % sh, kt = (ch / (sw * sh)) % st;
        const int ci = ch / (sw * sh * st);
        const long tp = to * st + kt;
        if (tp >= front)
            acc += ld(x, (((tp - front) * c + ci) * h + yo * sh + kh) * (long)w + xo * sw + kw);
    }
    float v = acc / (float)group;
    if (has_add) v += ld(add, id);
    out[id] = bf(v);
}

// diffusers DupUp3D (+ a residual) over a frame-major `[t, c, h, w]` volume,
// the inverse rearrangement of fw_avg_down3d (see dup_up3d.wgsl). One thread
// per output element of `[ot, co, oh, ow]`.
extern "C" __global__ void fw_dup_up3d(u64 x_, u64 add_, u64 out_, long n, int c, int h, int w,
                                       int st, int sh, int sw, int repeats, int drop, int co,
                                       int has_add) {
    const bf16_t *x = (const bf16_t*)x_, *add = (const bf16_t*)add_;
    bf16_t* out = (bf16_t*)out_;
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n) return;
    const int oh = h * sh, ow = w * sw;
    const int xo = id % ow;
    const long r = id / ow;
    const int yo = r % oh, cc = (r / oh) % co;
    const long tf = r / ((long)oh * co) + drop;
    const long ti = tf / st;
    const int kt = tf % st;
    const int ci = (((cc * st + kt) * sh + yo % sh) * sw + xo % sw) / repeats;
    float v = ld(x, ((ti * c + ci) * h + yo / sh) * (long)w + xo / sw);
    if (has_add) v += ld(add, id);
    out[id] = bf(v);
}

// Attention for wide heads, 128 < d ≤ 1024, d % 4 == 0 (see attn_wide.wgsl):
// one 128-thread block per (query row, head), the scaled query row in shared
// memory, one key per thread per 128-key chunk, the chunk's max and sum
// reduced in shared memory, thread t accumulating channels 4t..4t+3 and
// 512+4t..512+4t+3. Online softmax; output `[sq, heads·d]`.
extern "C" __global__ void __launch_bounds__(128) fw_attn_wide(u64 q_, u64 k_, u64 v_, u64 out_,
                                                               int heads, int sq, int sk, int d,
                                                               float scale) {
    __shared__ float4 qs[256];
    __shared__ float ps[128];
    __shared__ float red[128];
    const bf16_t *q = (const bf16_t*)q_, *k = (const bf16_t*)k_, *v = (const bf16_t*)v_;
    bf16_t* out = (bf16_t*)out_;
    const long i = (long)blockIdx.x + (long)blockIdx.z * gridDim.x;
    const int hd = blockIdx.y, t = threadIdx.x, d4 = d / 4;
    const bool live = i < sq, lo = t < d4, hi = t + 128 < d4;
    const long qb = ((long)hd * sq + i) * d;
    float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f), q1 = q0;
    if (live && lo) {
        const long b = qb + 4 * t;
        q0 = make_float4(ld(q, b) * scale, ld(q, b + 1) * scale, ld(q, b + 2) * scale, ld(q, b + 3) * scale);
    }
    if (live && hi) {
        const long b = qb + 4 * (t + 128);
        q1 = make_float4(ld(q, b) * scale, ld(q, b + 1) * scale, ld(q, b + 2) * scale, ld(q, b + 3) * scale);
    }
    qs[t] = q0;
    qs[t + 128] = q1;
    float m = -3.0e38f, l = 0.0f;
    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
    __syncthreads();
    for (int j0 = 0; j0 < sk; j0 += 128) {
        const int j = j0 + t;
        float s = -3.0e38f;
        if (j < sk) {
            const long kb = ((long)hd * sk + j) * d;
            float sc = 0.0f;
            for (int c = 0; c < d4; ++c) {
                const float4 qq = qs[c];
                const long b = kb + 4 * c;
                sc += qq.x * ld(k, b) + qq.y * ld(k, b + 1) + qq.z * ld(k, b + 2) + qq.w * ld(k, b + 3);
            }
            s = sc;
        }
        red[t] = s;
        __syncthreads();
        for (int wdt = 64; wdt > 0; wdt >>= 1) {
            if (t < wdt) red[t] = fmaxf(red[t], red[t + wdt]);
            __syncthreads();
        }
        const float mt = fmaxf(m, red[0]);
        __syncthreads();
        const float pj = j < sk ? expf(s - mt) : 0.0f;
        ps[t] = pj;
        red[t] = pj;
        __syncthreads();
        for (int wdt = 64; wdt > 0; wdt >>= 1) {
            if (t < wdt) red[t] += red[t + wdt];
            __syncthreads();
        }
        const float corr = expf(m - mt);
        l = l * corr + red[0];
        m = mt;
        a0.x *= corr; a0.y *= corr; a0.z *= corr; a0.w *= corr;
        a1.x *= corr; a1.y *= corr; a1.z *= corr; a1.w *= corr;
        const int nk = min(128, sk - j0);
        for (int jj = 0; jj < nk; ++jj) {
            const float p = ps[jj];
            const long vb = ((long)hd * sk + j0 + jj) * d;
            if (lo) {
                const long b = vb + 4 * t;
                a0.x += p * ld(v, b); a0.y += p * ld(v, b + 1); a0.z += p * ld(v, b + 2); a0.w += p * ld(v, b + 3);
            }
            if (hi) {
                const long b = vb + 4 * (t + 128);
                a1.x += p * ld(v, b); a1.y += p * ld(v, b + 1); a1.z += p * ld(v, b + 2); a1.w += p * ld(v, b + 3);
            }
        }
        __syncthreads();
    }
    if (!live) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const long ob = (i * heads + hd) * (long)d;
    if (lo) {
        const long o = ob + 4 * t;
        out[o] = bf(a0.x * inv); out[o + 1] = bf(a0.y * inv); out[o + 2] = bf(a0.z * inv); out[o + 3] = bf(a0.w * inv);
    }
    if (hi) {
        const long o = ob + 4 * (t + 128);
        out[o] = bf(a1.x * inv); out[o + 1] = bf(a1.y * inv); out[o + 2] = bf(a1.z * inv); out[o + 3] = bf(a1.w * inv);
    }
}
