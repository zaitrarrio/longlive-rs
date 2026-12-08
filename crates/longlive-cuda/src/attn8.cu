
// ---------------------------------------------------------------- 8-bit attention
// longlive_core::attn8 (h3-rs's --qk8 / --pv8 kernels, dense mode only: no
// mask, no GQA, no VSA). Appended to kernels.cu (lib.rs concatenates them).

// m16n8k32 int8 × int8 → int32 (sm_80+): A = 16×32 row, B = 32×8 col.
__device__ __forceinline__ void mma_s8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// m16n8k32 e4m3 × e4m3 → f32 (sm_89+). Below sm_89 the host never launches a
// kernel that reaches it.
__device__ __forceinline__ void mma_e4m3(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm volatile("trap;");
#endif
}
// Two f32 → packed E4M3 (cvt.rn.satfinite on sm_89+; mx_e4m3, its twin and
// quant::e4m3_satfinite's, elsewhere), hi in the upper byte.
__device__ __forceinline__ unsigned pack_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return mx_e4m3(lo) | (mx_e4m3(hi) << 8);
#endif
}

#define A8_BK 32

// Dense attention with INT8 Q·Kᵀ (h3-rs's attn_mma2_body, mode 0, Q8): 128
// query rows per block, 32 rows per warp, keys in 32-key chunks double
// buffered with cp.async. q8 / k8 hold the int8 codes of Q and of K − mean(K)
// ([heads][sq][D] / [heads][sk][D] bytes), qsc / ksc one scale per (head,
// 64-row tile); K chunks stage as int8 (16-byte chunks swizzled by the row),
// scores come out of mma.s8 as int32 scaled by the two tiles' qsc·ksc. P·V
// is bf16 from V.
// PV8: FP8 P·V as in longlive_core::attn8::attention_pv8_reference. v8t holds
// V − mean(V) as E4M3 codes transposed per head to [D][sk padded to 32] with
// the keys of every 32-key chunk in mma B-fragment order (fw_attn_v8), vmean
// [heads][D] and vsc [heads] its mean and scale. Running maxima are rounded
// up to integers (rescales exact powers of two), P = exp2(s − ⌈m⌉ + 6)
// rounded to E4M3 for the mma and summed exactly for l, and the epilogue
// applies vsc / l and adds the mean back.
template <int D, bool PV8>
__device__ __forceinline__ void attn8_body(const bf16_t* v, bf16_t* out, int heads, int sq, int sk, float scale,
        const signed char* q8, const signed char* k8, const float* qsc, const float* ksc,
        unsigned char* ks8, bf16_t* vs, unsigned char* kvalid,
        const unsigned char* v8t, const float* vmean, const float* vsc, unsigned char* vs8) {
    constexpr int VSTR = D + 8;
    constexpr int DT = D / 8;         // 8-wide dim tiles of the output
    constexpr int CH = D / 8;         // 16-byte chunks per bf16 V row
    constexpr int NTHR = 128;
    constexpr int QR = 128;           // query rows per block
    constexpr int RP = NTHR / CH;     // V rows loaded per pass
    constexpr int NT = A8_BK / 8;     // n-tiles of S per chunk (4)
    constexpr int KK8 = D / 32, CH8 = D / 16, RP8 = NTHR / CH8, NJ8 = A8_BK / RP8;
    const int h = blockIdx.y, qt = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    int tok[2][2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int lr = warp * 32 + mt * 16 + hh * 8 + g;
            tok[mt][hh] = qt * QR + lr < sq ? qt * QR + lr : -1;
        }
    }
    const float sl2 = scale * 1.4426950408889634f;
    // A fragment of k32 step kk: bytes kk·32 + 4t.. of the thread's two rows.
    auto at8 = [](int row, int chunk) -> int { return row * D + ((chunk ^ (row & (CH8 - 1))) << 4); };
    unsigned qa8[2][KK8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const unsigned* q80 = (const unsigned*)(q8 + ((long)h * sq + (tok[mt][0] < 0 ? 0 : tok[mt][0])) * D);
        const unsigned* q81 = (const unsigned*)(q8 + ((long)h * sq + (tok[mt][1] < 0 ? 0 : tok[mt][1])) * D);
        #pragma unroll
        for (int kk = 0; kk < KK8; ++kk) {
            qa8[mt][kk][0] = tok[mt][0] >= 0 ? q80[kk * 8 + t] : 0u;
            qa8[mt][kk][1] = tok[mt][1] >= 0 ? q81[kk * 8 + t] : 0u;
            qa8[mt][kk][2] = tok[mt][0] >= 0 ? q80[kk * 8 + 4 + t] : 0u;
            qa8[mt][kk][3] = tok[mt][1] >= 0 ? q81[kk * 8 + 4 + t] : 0u;
        }
    }
    // The warp's 32 rows lie inside one 64-row scale tile.
    const int nqt = (sq + 63) / 64;
    const float qs8 = qsc[(long)h * nqt + min((qt * QR + warp * 32) / 64, nqt - 1)];
    float o[2][DT][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int i = 0; i < DT; ++i) o[mt][i][0] = o[mt][i][1] = o[mt][i][2] = o[mt][i][3] = 0.0f;
    float m[2][2], l[2][2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) { m[mt][0] = m[mt][1] = -1e30f; l[mt][0] = l[mt][1] = 0.0f; }

    const int nchunks = (sk + A8_BK - 1) / A8_BK;
    const bf16_t* vbase = v + (long)h * sk * D;
    const int ch = tid % CH, vrow = tid / CH;
    auto key_tok = [&](int c, int key) -> int { return c * A8_BK + key < sk ? c * A8_BK + key : -1; };
    auto load_v = [&](int c) {
        #pragma unroll
        for (int j = 0; j < (PV8 ? 1 : A8_BK / RP); ++j) {
            const int key = vrow + RP * j, tk = key_tok(c, key);
            cp_async16(vs + key * VSTR + ch * 8, vbase + (long)(tk < 0 ? 0 : tk) * D + ch * 8, tk >= 0);
        }
    };
    // int8 K rows of chunk c into ks8 (zero-filled padding), with the valid mask.
    const int ch8 = tid % CH8, krow8 = tid / CH8;
    const signed char* k8base = k8 + (long)h * sk * D;
    auto load8 = [&](int c, unsigned char* valid) {
        #pragma unroll
        for (int j = 0; j < NJ8; ++j) {
            const int key = krow8 + RP8 * j, tk = key_tok(c, key);
            cp_async16(ks8 + at8(key, ch8), k8base + (long)(tk < 0 ? 0 : tk) * D + ch8 * 16, tk >= 0);
            if (ch8 == 0) valid[key] = tk >= 0;
        }
    };
    // FP8 V: chunk c of the transposed codes is D rows × 32 bytes (two 16-byte
    // halves per row, swizzled by bit 2 of the row so ldmatrix.x2 over eight
    // rows hits eight different banks). Zero codes pad keys ≥ sk.
    const int skp = (sk + A8_BK - 1) / A8_BK * A8_BK;
    const unsigned char* v8base = PV8 ? v8t + (long)h * D * skp : 0;
    auto at8v = [](int r, int half) -> int { return r * 32 + ((half ^ ((r >> 2) & 1)) << 4); };
    auto load_v8 = [&](int c) {
        #pragma unroll
        for (int j = 0; j < (PV8 ? (2 * D) / NTHR : 1); ++j) {
            const int idx = tid + NTHR * j, r = idx >> 1, half = idx & 1;
            cp_async16(vs8 + at8v(r, half), v8base + (long)r * skp + c * A8_BK + half * 16, true);
        }
    };
    if (nchunks > 0) {
        load8(0, kvalid);
        cp_async_commit();
        if constexpr (PV8) load_v8(0); else load_v(0);
        cp_async_commit();
    }

    for (int c = 0; c < nchunks; ++c) {
        const unsigned char* kv = kvalid + (c & 1) * A8_BK;
        cp_async_wait1();          // K_c landed (V_c may still be in flight)
        __syncthreads();
        float s[2][NT][4];
        {
            // The chunk's 32 keys lie inside one 64-row K scale tile.
            const int nkt = (sk + 63) / 64;
            const float f8 = qs8 * ksc[(long)h * nkt + min((c * A8_BK) / 64, nkt - 1)];
            const unsigned k8base_l = (unsigned)__cvta_generic_to_shared(ks8) + (lane & 7) * D;
            const int rsw = (lane & 7) & (CH8 - 1), mhalf = (lane >> 3) & 1;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int kk = 0; kk < KK8; ++kk) {
                    const unsigned addr = k8base_l + nt * 8 * D + (((2 * kk + mhalf) ^ rsw) << 4);
                    unsigned b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                    mma_s8(a0, qa8[0][kk][0], qa8[0][kk][1], qa8[0][kk][2], qa8[0][kk][3], b0, b1);
                    mma_s8(a1, qa8[1][kk][0], qa8[1][kk][1], qa8[1][kk][2], qa8[1][kk][3], b0, b1);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) { s[0][nt][i] = (float)a0[i] * f8; s[1][nt][i] = (float)a1[i] * f8; }
            }
        }
        float mx[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            mx[mt][0] = m[mt][0]; mx[mt][1] = m[mt][1];
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                #pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const bool ok = kv[nt * 8 + t * 2 + cc];
                    s[mt][nt][cc] = ok ? s[mt][nt][cc] * sl2 : -1e30f;
                    s[mt][nt][2 + cc] = ok ? s[mt][nt][2 + cc] * sl2 : -1e30f;
                    mx[mt][0] = fmaxf(mx[mt][0], s[mt][nt][cc]);
                    mx[mt][1] = fmaxf(mx[mt][1], s[mt][nt][2 + cc]);
                }
            }
        }
        __syncthreads();           // every warp is done with ks8
        if (c + 1 < nchunks) load8(c + 1, kvalid + ((c + 1) & 1) * A8_BK);
        cp_async_commit();
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                mx[mt][0] = fmaxf(mx[mt][0], __shfl_xor_sync(0xffffffffu, mx[mt][0], off));
                mx[mt][1] = fmaxf(mx[mt][1], __shfl_xor_sync(0xffffffffu, mx[mt][1], off));
            }
            if constexpr (PV8) {
                // Finite maxima only: a row with no key yet keeps -1e30.
                mx[mt][0] = mx[mt][0] > -1e29f ? ceilf(mx[mt][0]) : mx[mt][0];
                mx[mt][1] = mx[mt][1] > -1e29f ? ceilf(mx[mt][1]) : mx[mt][1];
            }
            const float c0 = exp2f(m[mt][0] - mx[mt][0]), c1 = exp2f(m[mt][1] - mx[mt][1]);
            m[mt][0] = mx[mt][0]; m[mt][1] = mx[mt][1];
            l[mt][0] *= c0; l[mt][1] *= c1;
            #pragma unroll
            for (int i = 0; i < DT; ++i) { o[mt][i][0] *= c0; o[mt][i][1] *= c0; o[mt][i][2] *= c1; o[mt][i][3] *= c1; }
        }
        cp_async_wait1();          // V_c landed (K_{c+1} may still be in flight)
        __syncthreads();
        if constexpr (PV8) {
            // One k32 step covers the chunk. A fragment of row g: bytes (keys)
            // 4t..4t+3 of the virtual k order, i.e. keys {2t, 2t+1, 8+2t, 9+2t}
            // of the chunk (S n-tiles 0 and 1 of this thread) for a0 / a1 and
            // the same +16 (n-tiles 2 and 3) for a2 / a3. fw_attn_v8 stores V
            // in that key order, so B comes straight from ldmatrix over the
            // transposed rows: lanes 0-7 the first 16 bytes of rows d0..d0+7,
            // lanes 8-15 the second.
            unsigned a[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float p[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    #pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        p[nt][cc] = exp2f(s[mt][nt][cc] - (cc < 2 ? m[mt][0] : m[mt][1]) + 6.0f);
                    }
                }
                l[mt][0] += p[0][0] + p[0][1] + p[1][0] + p[1][1] + p[2][0] + p[2][1] + p[3][0] + p[3][1];
                l[mt][1] += p[0][2] + p[0][3] + p[1][2] + p[1][3] + p[2][2] + p[2][3] + p[3][2] + p[3][3];
                a[mt][0] = pack_e4m3x2(p[0][0], p[0][1]) | (pack_e4m3x2(p[1][0], p[1][1]) << 16);
                a[mt][1] = pack_e4m3x2(p[0][2], p[0][3]) | (pack_e4m3x2(p[1][2], p[1][3]) << 16);
                a[mt][2] = pack_e4m3x2(p[2][0], p[2][1]) | (pack_e4m3x2(p[3][0], p[3][1]) << 16);
                a[mt][3] = pack_e4m3x2(p[2][2], p[2][3]) | (pack_e4m3x2(p[3][2], p[3][3]) << 16);
            }
            const unsigned vs8_l = (unsigned)__cvta_generic_to_shared(vs8);
            const int lr = lane & 7, lhalf = (lane >> 3) & 1;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                const int r = dt * 8 + lr;
                const unsigned addr = vs8_l + r * 32 + ((lhalf ^ ((r >> 2) & 1)) << 4);
                unsigned b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma_e4m3(o[0][dt], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
                mma_e4m3(o[1][dt], a[1][0], a[1][1], a[1][2], a[1][3], b0, b1);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < A8_BK / 16; ++kk) {
                unsigned a[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float p[8];
                    #pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        p[cc] = exp2f(s[mt][2 * kk][cc] - (cc < 2 ? m[mt][0] : m[mt][1]));
                        p[4 + cc] = exp2f(s[mt][2 * kk + 1][cc] - (cc < 2 ? m[mt][0] : m[mt][1]));
                    }
                    l[mt][0] += p[0] + p[1] + p[4] + p[5];
                    l[mt][1] += p[2] + p[3] + p[6] + p[7];
                    a[mt][0] = pack_bf16(p[0], p[1]); a[mt][1] = pack_bf16(p[2], p[3]);
                    a[mt][2] = pack_bf16(p[4], p[5]); a[mt][3] = pack_bf16(p[6], p[7]);
                }
                const int vkey = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                #pragma unroll
                for (int dt = 0; dt < DT; dt += 2) {
                    const unsigned addr = (unsigned)__cvta_generic_to_shared(vs + vkey * VSTR + dt * 8 + (lane >> 4) * 8);
                    unsigned b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                    mma_bf16(o[0][dt], a[0][0], a[0][1], a[0][2], a[0][3], b0, b1);
                    mma_bf16(o[0][dt + 1], a[0][0], a[0][1], a[0][2], a[0][3], b2, b3);
                    mma_bf16(o[1][dt], a[1][0], a[1][1], a[1][2], a[1][3], b0, b1);
                    mma_bf16(o[1][dt + 1], a[1][0], a[1][1], a[1][2], a[1][3], b2, b3);
                }
            }
        }
        __syncthreads();           // every warp is done with vs / vs8
        if (c + 1 < nchunks) { if constexpr (PV8) load_v8(c + 1); else load_v(c + 1); }
        cp_async_commit();
    }
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            l[mt][0] += __shfl_xor_sync(0xffffffffu, l[mt][0], off);
            l[mt][1] += __shfl_xor_sync(0xffffffffu, l[mt][1], off);
        }
        const float vscale = PV8 ? vsc[h] : 1.0f;
        const float i0 = l[mt][0] > 0.0f ? vscale / l[mt][0] : 0.0f, i1 = l[mt][1] > 0.0f ? vscale / l[mt][1] : 0.0f;
        const int tok0 = tok[mt][0], tok1 = tok[mt][1];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            const int cidx = dt * 8 + t * 2;
            float a0 = o[mt][dt][0] * i0, a1 = o[mt][dt][1] * i0, b0 = o[mt][dt][2] * i1, b1 = o[mt][dt][3] * i1;
            if constexpr (PV8) {
                const float m0 = vmean[(long)h * D + cidx], m1 = vmean[(long)h * D + cidx + 1];
                a0 += m0; a1 += m1; b0 += m0; b1 += m1;
            }
            if (tok0 >= 0) *(unsigned*)(out + ((long)tok0 * heads + h) * D + cidx) = pack_bf16(a0, a1);
            if (tok1 >= 0) *(unsigned*)(out + ((long)tok1 * heads + h) * D + cidx) = pack_bf16(b0, b1);
        }
    }
}

#define ATTN_QK8_KERNEL(D)                                                                                           \
extern "C" __global__ void __launch_bounds__(128) fw_attention_qk8_##D(u64 v_, u64 out_, int heads, int sq, int sk, \
        float scale, u64 q8_, u64 k8_, u64 qsc_, u64 ksc_) {                                                         \
    __shared__ __align__(16) unsigned char ks8[A8_BK * D];                                                           \
    __shared__ __align__(16) bf16_t vs[A8_BK * (D + 8)];                                                             \
    __shared__ unsigned char kvalid[2 * A8_BK];                                                                      \
    attn8_body<D, false>((const bf16_t*)v_, (bf16_t*)out_, heads, sq, sk, scale, (const signed char*)q8_,          \
                         (const signed char*)k8_, (const float*)qsc_, (const float*)ksc_, ks8, vs, kvalid, 0, 0, 0,  \
                         0);                                                                                         \
}
ATTN_QK8_KERNEL(64)
ATTN_QK8_KERNEL(128)

#define ATTN_PV8_KERNEL(D)                                                                                           \
extern "C" __global__ void __launch_bounds__(128) fw_attention_pv8_##D(u64 out_, int heads, int sq, int sk,         \
        float scale, u64 q8_, u64 k8_, u64 qsc_, u64 ksc_, u64 v8t_, u64 vmean_, u64 vsc_) {                         \
    __shared__ __align__(16) unsigned char ks8[A8_BK * D];                                                           \
    __shared__ __align__(16) unsigned char vs8[A8_BK * D];                                                           \
    __shared__ unsigned char kvalid[2 * A8_BK];                                                                      \
    attn8_body<D, true>((const bf16_t*)0, (bf16_t*)out_, heads, sq, sk, scale, (const signed char*)q8_,            \
                        (const signed char*)k8_, (const float*)qsc_, (const float*)ksc_, ks8, (bf16_t*)0, kvalid,    \
                        (const unsigned char*)v8t_, (const float*)vmean_, (const float*)vsc_, vs8);                  \
}
ATTN_PV8_KERNEL(64)
ATTN_PV8_KERNEL(128)

// Per-head channel mean of X ([heads][seq][d] bf16; K for INT8 Q·Kᵀ, V for
// FP8 P·V). Two fixed-shape stages so the sum order never depends on
// scheduling: grid (nch, heads) writes one partial row sum per token chunk,
// grid (heads) folds the chunks.
extern "C" __global__ void fw_attn_kmean(u64 k_, u64 part_, int seq, int d, int nch) {
    const bf16_t* k = (const bf16_t*)k_ + (long)blockIdx.y * seq * d;
    float* part = (float*)part_ + ((long)blockIdx.y * nch + blockIdx.x) * d;
    const int cs = (seq + nch - 1) / nch, t0 = blockIdx.x * cs, t1 = min(seq, t0 + cs);
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int tok = t0;
        for (; tok + 4 <= t1; tok += 4) {
            a0 += ld(k, (long)tok * d + c); a1 += ld(k, (long)(tok + 1) * d + c);
            a2 += ld(k, (long)(tok + 2) * d + c); a3 += ld(k, (long)(tok + 3) * d + c);
        }
        for (; tok < t1; ++tok) a0 += ld(k, (long)tok * d + c);
        part[c] = (a0 + a1) + (a2 + a3);
    }
}
extern "C" __global__ void fw_attn_kmean2(u64 part_, u64 kmean_, int seq, int d, int nch) {
    const float* part = (const float*)part_ + (long)blockIdx.x * nch * d;
    float* kmean = (float*)kmean_ + (long)blockIdx.x * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < nch; ++i) acc += part[(long)i * d + c];
        kmean[c] = acc / (float)max(seq, 1);
    }
}

// longlive_core::attn8::attn_qk8_round: one 64-row tile of X ([heads][seq][d]
// bf16) per block (tile, head), 256 threads: the tile's scale max|x − mean| /
// 127 (mean = kmean[head] for K, none for Q) to sc[head][tile], then the int8
// codes (round to nearest even, clamped to ±127) to x8.
extern "C" __global__ void __launch_bounds__(256) fw_attn_qk8_quant(u64 x_, u64 kmean_, u64 x8_, u64 sc_, int seq, int d, int has_mean) {
    __shared__ float red[8];
    __shared__ float scs;
    const bf16_t* x = (const bf16_t*)x_;
    const int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* km = has_mean ? (const float*)kmean_ + (long)h * d : 0;
    signed char* x8 = (signed char*)x8_;
    const int row0 = t * 64, rows = min(64, seq - row0), n = rows * d;
    const long base = ((long)h * seq + row0) * d;
    float mx = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = ld(x, base + i) - (km ? km[i % d] : 0.0f);
        mx = fmaxf(mx, fabsf(v));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
        scs = m / 127.0f;
        ((float*)sc_)[(long)h * gridDim.x + t] = scs;
    }
    __syncthreads();
    const float inv = scs > 0.0f ? 1.0f / scs : 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = ld(x, base + i) - (km ? km[i % d] : 0.0f);
        x8[base + i] = (signed char)max(-127, min(127, __float2int_rn(v * inv)));
    }
}

// longlive_core::attn8::attn_v8_round, device side. fw_attn_v8_max: one block
// per (64-key chunk, head), 256 threads, writes max|v − mean| per block to
// part[head][chunk]; fw_attn_v8: one block per (32-key chunk, head), d
// threads (thread = channel): reduces the chunk maxima to vsc[head] = max /
// 448 and writes the chunk's E4M3 codes of (v − mean) / vsc transposed into
// v8t[head][channel][skp] with the 32 keys in mma B-fragment order: position
// 4j + i holds key {2j, 2j+1, 8+2j, 9+2j}[i] for j < 4 and the same + 16 for
// j ≥ 4. Keys ≥ sk are code 0.
extern "C" __global__ void __launch_bounds__(256) fw_attn_v8_max(u64 v_, u64 vmean_, u64 part_, int sk, int d) {
    __shared__ float red[8];
    const bf16_t* v = (const bf16_t*)v_;
    const float* vm = (const float*)vmean_ + (long)blockIdx.y * d;
    const int row0 = blockIdx.x * 64, rows = min(64, sk - row0), n = rows * d;
    const long base = ((long)blockIdx.y * sk + row0) * d;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float mx = 0.0f;
    for (int i = tid; i < n; i += 256) mx = fmaxf(mx, fabsf(ld(v, base + i) - vm[i % d]));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = red[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
        ((float*)part_)[(long)blockIdx.y * gridDim.x + blockIdx.x] = m;
    }
}
extern "C" __global__ void __launch_bounds__(128) fw_attn_v8(u64 v_, u64 vmean_, u64 part_, int nparts, u64 vsc_, u64 v8t_, int sk, int d) {
    __shared__ float scs;
    const bf16_t* v = (const bf16_t*)v_;
    const int h = blockIdx.y, c = blockIdx.x, tid = threadIdx.x;
    const float* vm = (const float*)vmean_ + (long)h * d;
    const int skp = gridDim.x * A8_BK;
    if (tid == 0) {
        const float* part = (const float*)part_ + (long)h * nparts;
        float m = 0.0f;
        for (int i = 0; i < nparts; ++i) m = fmaxf(m, part[i]);
        scs = m / 448.0f;
        if (c == 0) ((float*)vsc_)[h] = scs;
    }
    __syncthreads();
    if (tid >= d) return;
    const float inv = scs > 0.0f ? 1.0f / scs : 0.0f, mean = vm[tid];
    unsigned char* dst = (unsigned char*)v8t_ + ((long)h * d + tid) * skp + (long)c * A8_BK;
    unsigned words[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned w = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int jj = j & 3, key = (j >> 2) * 16 + (i < 2 ? 2 * jj + i : 8 + 2 * jj + (i - 2));
            const int pos = c * A8_BK + key;
            const unsigned code = pos < sk ? mx_e4m3((ld(v, ((long)h * sk + pos) * d + tid) - mean) * inv) : 0u;
            w |= code << (8 * i);
        }
        words[j] = w;
    }
    uint4* o = (uint4*)dst;
    uint4 w0; w0.x = words[0]; w0.y = words[1]; w0.z = words[2]; w0.w = words[3];
    uint4 w1; w1.x = words[4]; w1.y = words[5]; w1.z = words[6]; w1.w = words[7];
    o[0] = w0;
    o[1] = w1;
}
