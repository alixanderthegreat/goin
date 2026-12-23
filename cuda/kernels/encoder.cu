// What the small text models need beside goinfer's kernels: the embedder, and the reranker.
//
// encoder.ptx is this file compiled by NVRTC 12.9 for compute_75.
//
// The attention is goinfer's tower_attn_seg.cu (MIT, see LICENSE-goinfer), changed: it also takes heads of 128 values, and can be
// causal; its switches for planted defects are gone. The rest is goin's own.

#define TS_NEG_INF __int_as_float(0xff800000)

// encoder_attn_hd{128,256,512}: softmax(scale * q k^T) v within each segment, for texts packed one after another. segs is the segments'
// first rows, and the end of the last. q and out are [rows][nH * HD], k and v [rows][nKV * HD]: head h reads those of h / (nH / nKV). sl2 is
// scale * log2(e). If causal is set a row sees only the rows up to its own.
//
// Grid: x = ceil(longest segment / BQ), y = nH, z = segments; 256 threads as 16 (ty) x 16 (tx). Thread (ty, tx) has the queries ty + 16 r, and
// the keys tx and tx + 16 of a tile of 32. Queries and keys are staged 32 values wide, and the softmax is taken as the tiles go by, in base 2.
#define TS_NT 256
#define TS_BK 32
#define TS_DC 32
#define TS_QS (TS_DC + 4)

__device__ __forceinline__ float ts_dot4(float4 a, float4 b, float acc)
{
    acc = __fmaf_rn(a.x, b.x, acc);
    acc = __fmaf_rn(a.y, b.y, acc);
    acc = __fmaf_rn(a.z, b.z, acc);
    return __fmaf_rn(a.w, b.w, acc);
}

template <int HD, int BQ>
__device__ __forceinline__ void tower_attn_seg_body(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out,
                                                    const int* __restrict__ segs, int nH, int nKV, float sl2, int causal)
{
    constexpr int RQ = BQ / 16;
    constexpr int NJ = HD / 64;
    constexpr int VK = (8192 / HD) < TS_BK ? 8192 / HD : TS_BK;
    const int STAGE = (BQ + TS_BK) * TS_QS > VK * HD ? (BQ + TS_BK) * TS_QS : VK * HD;
    __shared__ __align__(16) float st[STAGE];
    __shared__ float Ps[TS_BK * (BQ + 1)];   // [key][query]
    float* Qc = st;
    float* Kc = st + BQ * TS_QS;
    float* Vc = st;

    const int seg = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BQ;
    const int base = segs[seg], T = segs[seg + 1] - base;
    if (q0 >= T) return;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const long qstride = (long)nH * HD, kstride = (long)nKV * HD;
    const int g = h / (nH / nKV);
    const float* qh = q + (long)base * qstride + (long)h * HD;
    const float* kh = k + (long)base * kstride + (long)g * HD;
    const float* vh = v + (long)base * kstride + (long)g * HD;
    float* oh = out + (long)base * qstride + (long)h * HD;
    const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);

    float m[RQ], l[RQ], acc[RQ][NJ * 4];
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        m[r] = TS_NEG_INF;
        l[r] = 0.f;
#pragma unroll
        for (int j = 0; j < NJ * 4; ++j) acc[r][j] = 0.f;
    }
    const int nTiles = (T + TS_BK - 1) / TS_BK;
    for (int kt = 0; kt < nTiles; ++kt) {
        const int k0 = kt * TS_BK;
        float s[RQ][2];
#pragma unroll
        for (int r = 0; r < RQ; ++r) { s[r][0] = 0.f; s[r][1] = 0.f; }
        for (int d0 = 0; d0 < HD; d0 += TS_DC) {
            for (int idx = tid; idx < (BQ + TS_BK) * (TS_DC / 4); idx += TS_NT) {   // Q rows, then K rows, 8 float4 each
                const int r = idx / (TS_DC / 4), c = (idx % (TS_DC / 4)) * 4;
                float4 x = zero4;
                if (r < BQ) {
                    if (q0 + r < T) x = *reinterpret_cast<const float4*>(qh + (long)(q0 + r) * qstride + d0 + c);
                } else if (k0 + r - BQ < T) {
                    x = *reinterpret_cast<const float4*>(kh + (long)(k0 + r - BQ) * kstride + d0 + c);
                }
                *reinterpret_cast<float4*>(&st[r * TS_QS + c]) = x;
            }
            __syncthreads();
            for (int dd = 0; dd < TS_DC; dd += 4) {
                const float4 k0v = *reinterpret_cast<const float4*>(&Kc[tx * TS_QS + dd]);
                const float4 k1v = *reinterpret_cast<const float4*>(&Kc[(tx + 16) * TS_QS + dd]);
#pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    const float4 qv = *reinterpret_cast<const float4*>(&Qc[(ty + 16 * r) * TS_QS + dd]);
                    s[r][0] = ts_dot4(qv, k0v, s[r][0]);
                    s[r][1] = ts_dot4(qv, k1v, s[r][1]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < RQ; ++r) {
            const int limit = causal ? min(T, q0 + ty + 16 * r + 1) : T;   // the keys this query sees
            const float a0 = (k0 + tx < limit) ? __fmul_rn(s[r][0], sl2) : TS_NEG_INF;
            const float a1 = (k0 + tx + 16 < limit) ? __fmul_rn(s[r][1], sl2) : TS_NEG_INF;
            float mt = fmaxf(a0, a1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float mn = fmaxf(m[r], mt);
            const float alpha = exp2f(m[r] - mn);
            const float p0 = exp2f(a0 - mn), p1 = exp2f(a1 - mn);
            float ps = __fadd_rn(p0, p1);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            l[r] = __fmaf_rn(l[r], alpha, ps);
            m[r] = mn;
#pragma unroll
            for (int j = 0; j < NJ * 4; ++j) acc[r][j] = __fmul_rn(acc[r][j], alpha);
            Ps[tx * (BQ + 1) + ty + 16 * r] = p0;
            Ps[(tx + 16) * (BQ + 1) + ty + 16 * r] = p1;
        }
#pragma unroll
        for (int kc = 0; kc < TS_BK; kc += VK) {
            for (int idx = tid; idx < VK * (HD / 4); idx += TS_NT) {   // V keys k0+kc .. +VK -> Vc[key][d]
                const int kk = idx / (HD / 4), c = (idx % (HD / 4)) * 4;
                const int key = k0 + kc + kk;
                *reinterpret_cast<float4*>(&Vc[kk * HD + c]) = key < T ? *reinterpret_cast<const float4*>(vh + (long)key * kstride + c) : zero4;
            }
            __syncthreads();
#pragma unroll 2
            for (int kk = 0; kk < VK; ++kk) {
                float p[RQ];
#pragma unroll
                for (int r = 0; r < RQ; ++r) p[r] = Ps[(kc + kk) * (BQ + 1) + ty + 16 * r];
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const float4 vv = *reinterpret_cast<const float4*>(&Vc[kk * HD + j * 64 + tx * 4]);
#pragma unroll
                    for (int r = 0; r < RQ; ++r) {
                        acc[r][j * 4 + 0] = __fmaf_rn(p[r], vv.x, acc[r][j * 4 + 0]);
                        acc[r][j * 4 + 1] = __fmaf_rn(p[r], vv.y, acc[r][j * 4 + 1]);
                        acc[r][j * 4 + 2] = __fmaf_rn(p[r], vv.z, acc[r][j * 4 + 2]);
                        acc[r][j * 4 + 3] = __fmaf_rn(p[r], vv.w, acc[r][j * 4 + 3]);
                    }
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        const int row = q0 + ty + 16 * r;
        if (row >= T) continue;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            float4 o;
            o.x = __fdiv_rn(acc[r][j * 4 + 0], l[r]);
            o.y = __fdiv_rn(acc[r][j * 4 + 1], l[r]);
            o.z = __fdiv_rn(acc[r][j * 4 + 2], l[r]);
            o.w = __fdiv_rn(acc[r][j * 4 + 3], l[r]);
            *reinterpret_cast<float4*>(oh + (long)row * qstride + j * 64 + tx * 4) = o;
        }
    }
}

#define ENTRY(HD, BQ) \
extern "C" __global__ void __launch_bounds__(TS_NT, 2) encoder_attn_hd##HD(const float* __restrict__ q, const float* __restrict__ k, \
    const float* __restrict__ v, float* __restrict__ out, const int* __restrict__ segs, int nH, int nKV, float sl2, int causal) \
{ tower_attn_seg_body<HD, BQ>(q, k, v, out, segs, nH, nKV, sl2, causal); }
ENTRY(128, 64)
ENTRY(256, 64)
ENTRY(512, 32)

// encoder_norm divides rows of n values by their root mean square, and multiplies them by w, if there is one: y = x / sqrt(mean(x^2) + eps) * w.
// If add is set, y gets that added, and then all of it is multiplied by scale. Grid: a block a row, 128 threads.
extern "C" __global__ void encoder_norm(const float* x, const float* __restrict__ w, float* y, int n, float eps, int add, float scale) {
    __shared__ float part[4];
    const int t = threadIdx.x;
    x += (long)blockIdx.x * n;
    y += (long)blockIdx.x * n;
    float sum = 0.f;
    for (int i = t; i < n; i += 128) sum += x[i] * x[i];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((t & 31) == 0) part[t >> 5] = sum;
    __syncthreads();
    const float by = 1.f / sqrtf((part[0] + part[1] + part[2] + part[3]) / n + eps);
    for (int i = t; i < n; i += 128) {
        const float v = x[i] * by * (w ? w[i] : 1.f);
        y[i] = add ? (y[i] + v) * scale : v;
    }
}

// encoder_gate multiplies the activation of n values of x by those of y: GELU's tanh approximation, or SiLU if silu is set.
extern "C" __global__ void encoder_gate(float* __restrict__ x, const float* __restrict__ y, int n, int silu) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = y[i] * (silu ? v / (1.f + expf(-v)) : 0.5f * v * (1.f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v))));
}
