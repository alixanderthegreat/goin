// Products on f16 tensor cores with sums in f32: those that mix the streams, whose weights are int4, and those with f32 weights.
//
// mix.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define MIX_ROWS 64 // rows of either side a block
#define MIX_K 32    // columns a step stages: a group of the weights, which have one scale
#define MIX_LD 40   // a staged row, with padding that spreads the loads over the banks
#define MIX_TM 2    // tiles a warp, 16 rows of x by 8 of w. The 8 warps are 2 by 4
#define MIX_TN 2

extern "C" {

__device__ __forceinline__ unsigned int mix_pair(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned int*>(&h);
}

__device__ __forceinline__ unsigned int mix_at(const __half* x, int i) { return *reinterpret_cast<const unsigned int*>(x + i); }

__device__ __forceinline__ float mix_sigmoid(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// mix_stage_x stages MIX_K columns of 64 rows of x from m0 on.
__device__ __forceinline__ void mix_stage_x(__half* sx, const float* x, int m0, int count, int cols, int k0, int id) {
    for (int i = id; i < MIX_ROWS * 8; i += 256) {
        const int r = i >> 3, at = (i & 7) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m0 + r < count) v = *reinterpret_cast<const float4*>(x + (long)(m0 + r) * cols + k0 + at);
        *reinterpret_cast<uint2*>(sx + r * MIX_LD + at) = make_uint2(mix_pair(v.x, v.y), mix_pair(v.z, v.w));
    }
}

// mix_stage_w stages one word, 8 columns, of row n of the weights. Values 0-3 are in the low halves of its bytes, 4-7 in the high ones.
__device__ __forceinline__ void mix_stage_w(__half* row, const unsigned int* codes, const __half* scales, long n, int cols, int k0, int word, bool real) {
    unsigned int v = 0x88888888u, h[4]; // zeros
    float scale = 0.f;
    if (real) {
        v = codes[n * (cols >> 3) + (k0 >> 3) + word];
        scale = __half2float(scales[n * (cols >> 5) + (k0 >> 5)]);
    }
#pragma unroll
    for (int p = 0; p < 4; p++) {
        const int shift = 16 * (p & 1) + 4 * (p >> 1);
        h[p] = mix_pair(__fmul_rn((float)((int)((v >> shift) & 15u) - 8), scale), __fmul_rn((float)((int)((v >> (shift + 8)) & 15u) - 8), scale));
    }
    *reinterpret_cast<uint4*>(row + word * 8) = make_uint4(h[0], h[1], h[2], h[3]);
}

// mix_step adds the products of the staged columns to a warp's sums. c[i][j][e] is row wm + 16*i + g + e/2*8, column wn + 8*j + 2*t + e%2.
__device__ __forceinline__ void mix_step(float (&c)[MIX_TM][MIX_TN][4], const __half* sx, const __half* sw, int wm, int wn, int g, int t) {
#pragma unroll
    for (int k = 0; k < MIX_K; k += 16) {
        unsigned int a[MIX_TM][4], b[MIX_TN][2];
#pragma unroll
        for (int i = 0; i < MIX_TM; i++) {
            const int at = (wm + i * 16 + g) * MIX_LD + k + 2 * t;
            a[i][0] = mix_at(sx, at);
            a[i][1] = mix_at(sx, at + 8 * MIX_LD);
            a[i][2] = mix_at(sx, at + 8);
            a[i][3] = mix_at(sx, at + 8 * MIX_LD + 8);
        }
#pragma unroll
        for (int j = 0; j < MIX_TN; j++) {
            const int at = (wn + j * 8 + g) * MIX_LD + k + 2 * t;
            b[j][0] = mix_at(sw, at);
            b[j][1] = mix_at(sw, at + 8);
        }
#pragma unroll
        for (int i = 0; i < MIX_TM; i++)
#pragma unroll
            for (int j = 0; j < MIX_TN; j++)
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
                    : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
    }
}

// mix_down sets y[m][n] to the sum over k of w[n][k] * x[m][k]. w is rounded to f16 and the products are summed in
// f32. w is codes ([rows][cols/8] words) and scales ([rows][cols/32]).
// A long sum takes a block many steps, so with parts over 1 the blocks have a part of it each, and y is [parts][m][n], for mix_act.
// cols / parts is a multiple of 32. Grid: (ceil(rows / 64), ceil(count / 64), parts), 256 threads.
__global__ void __launch_bounds__(256) mix_down(const unsigned int* __restrict__ codes, const __half* __restrict__ scales,
                                              const __half* __restrict__ x, int rows, int cols, int count, int parts,
                                              float* __restrict__ y) {
    __shared__ __align__(16) __half sx[MIX_ROWS * MIX_LD];
    __shared__ __align__(16) __half sw[MIX_ROWS * MIX_LD];
    const int id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    const int part = blockIdx.z, share = cols / parts;
    const int m0 = blockIdx.y * MIX_ROWS, n0 = blockIdx.x * MIX_ROWS, wm = (warp >> 2) * MIX_TM * 16, wn = (warp & 3) * MIX_TN * 8;
    float c[MIX_TM][MIX_TN][4];
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    for (int k0 = part * share; k0 < (part + 1) * share; k0 += MIX_K) {
        for (int i = id; i < MIX_ROWS * 8; i += 256) {
            const int r = i >> 3, at = (i & 7) * 4;
            uint2 v = make_uint2(0u, 0u);
            if (m0 + r < count) v = *reinterpret_cast<const uint2*>(x + (long)(m0 + r) * cols + k0 + at);
            *reinterpret_cast<uint2*>(sx + r * MIX_LD + at) = v;
        }
        for (int i = id; i < MIX_ROWS * 4; i += 256)
            mix_stage_w(sw + (i >> 2) * MIX_LD, codes, scales, n0 + (i >> 2), cols, k0, i & 3, n0 + (i >> 2) < rows);
        __syncthreads();
        mix_step(c, sx, sw, wm, wn, g, t);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = m0 + wm + i * 16 + g + (e >> 1) * 8, n = n0 + wn + j * 8 + 2 * t + (e & 1);
                if (m < count && n < rows) y[((long)part * count + m) * rows + n] = c[i][j][e];
            }
}

// mul_plain sets y[m][n] to the sum over k of w[n][k] * x[m][k]. Both are rounded to f16, and none may be over 65504. cols is a multiple of 32.
// Grid: (ceil(rows / 64), ceil(count / 64)), 256 threads.
__global__ void __launch_bounds__(256) mul_plain(const float* __restrict__ w, const float* __restrict__ x, int rows, int cols, int count,
                                                 float* __restrict__ y) {
    __shared__ __align__(16) __half sx[MIX_ROWS * MIX_LD];
    __shared__ __align__(16) __half sw[MIX_ROWS * MIX_LD];
    const int id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    const int m0 = blockIdx.y * MIX_ROWS, n0 = blockIdx.x * MIX_ROWS, wm = (warp >> 2) * MIX_TM * 16, wn = (warp & 3) * MIX_TN * 8;
    float c[MIX_TM][MIX_TN][4];
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += MIX_K) {
        mix_stage_x(sx, x, m0, count, cols, k0, id);
        mix_stage_x(sw, w, n0, rows, cols, k0, id);
        __syncthreads();
        mix_step(c, sx, sw, wm, wn, g, t);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = m0 + wm + i * 16 + g + (e >> 1) * 8, n = n0 + wn + j * 8 + 2 * t + (e & 1);
                if (m < count && n < rows) y[(long)m * rows + n] = c[i][j][e];
            }
}

// mix_act adds up the parts of n sums, in order, and sets y to silu(sum * by). Grid: (ceil(n / 256), 1), 256 threads.
__global__ void __launch_bounds__(256) mix_act(const float* __restrict__ x, int n, int parts, float by, float* __restrict__ y) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float sum = x[i];
    for (int p = 1; p < parts; p++) sum = __fadd_rn(sum, x[(long)p * n + i]);
    sum = __fmul_rn(sum, by);
    y[i] = __fmul_rn(sum, mix_sigmoid(sum));
}

// mix_up is the product with w = up, of x in f32, no value of it over 65504, and the mixing after it: y[m][i] is the mean over the 4 streams s of
// sigmoid((w x)[m][s*n + i]) * norm[m][s*n + i]. A block has 16 i of all the streams, a column of warps each.
// Grid: (n / 16, ceil(count / 64)), 256 threads.
__global__ void __launch_bounds__(256) mix_up(const unsigned int* __restrict__ codes, const __half* __restrict__ scales,
                                              const float* __restrict__ x, const __half* __restrict__ norm, int n, int cols, int count,
                                              float* __restrict__ y) {
    __shared__ __align__(16) float all[4 * MIX_ROWS * 16]; // first the two sides, then what each stream gives
    __half* sx = reinterpret_cast<__half*>(all);
    __half* sw = sx + MIX_ROWS * MIX_LD;
    const int id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    const int m0 = blockIdx.y * MIX_ROWS, i0 = blockIdx.x * 16, wm = (warp >> 2) * MIX_TM * 16, wn = (warp & 3) * MIX_TN * 8;
    float c[MIX_TM][MIX_TN][4];
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += MIX_K) {
        mix_stage_x(sx, x, m0, count, cols, k0, id);
        for (int i = id; i < MIX_ROWS * 4; i += 256) {
            const int r = i >> 2;
            mix_stage_w(sw + r * MIX_LD, codes, scales, (long)(r >> 4) * n + i0 + (r & 15), cols, k0, i & 3, true);
        }
        __syncthreads();
        mix_step(c, sx, sw, wm, wn, g, t);
        __syncthreads();
    }
    const int s = warp & 3;
#pragma unroll
    for (int i = 0; i < MIX_TM; i++)
#pragma unroll
        for (int j = 0; j < MIX_TN; j++)
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const int r = wm + i * 16 + g + e * 4, at = j * 8 + 2 * t;
                float2 v = make_float2(0.f, 0.f);
                if (m0 + r < count) v = __half22float2(*reinterpret_cast<const __half2*>(norm + ((long)(m0 + r) * 4 + s) * n + i0 + at));
                all[(s * MIX_ROWS + r) * 16 + at] = __fmul_rn(v.x, mix_sigmoid(c[i][j][e]));
                all[(s * MIX_ROWS + r) * 16 + at + 1] = __fmul_rn(v.y, mix_sigmoid(c[i][j][e + 1]));
            }
    __syncthreads();
    for (int i = id; i < MIX_ROWS * 16; i += 256) {
        const int r = i >> 4;
        if (m0 + r >= count) break;
        const float sum = __fadd_rn(__fadd_rn(all[i], all[i + MIX_ROWS * 16]), __fadd_rn(all[i + 2 * MIX_ROWS * 16], all[i + 3 * MIX_ROWS * 16]));
        y[(long)(m0 + r) * n + i0 + (i & 15)] = __fmul_rn(sum, 0.25f);
    }
}

// mix_pre is q4_hc_pre_rows (qwen4_rows.cu) for 4 streams of n <= 2048 values, a multiple of 4, with sums in f32 and norm in f16. It brings
// the streams up to date: each is first, if there is one, or gets sub, if there is one, by its gate. Then with a scale it norms them:
// each stream's root mean square is made 1. With a weight it sets inject, 4 numbers a row, to weight times all of the row's norm.
// A warp has a stream of a row. Grid: (ceil(rows / 2), 1), 256 threads.
__global__ void __launch_bounds__(256) mix_pre(float* __restrict__ streams, const float* __restrict__ first, const float* __restrict__ sub,
                                               const float* gates, const float* __restrict__ scale, const float* __restrict__ weight,
                                               __half* __restrict__ norm, float* inject, int n, int rows, float eps) {
    __shared__ float parts[2][4][4];
    const int lane = threadIdx.x & 31, s = (threadIdx.x >> 5) & 3, half = threadIdx.x >> 7, m = blockIdx.x * 2 + half;
    if (m < rows) {
        const long at = ((long)m * 4 + s) * n;
        const float gate = sub ? __fmul_rn(2.f, mix_sigmoid(__fmul_rn(gates[m * 4 + s], 0.25f))) : 0.f;
        float4 v[16];
        float sum = 0.f;
#pragma unroll
        for (int u = 0; u < 16; u++) {
            const int i = (u * 32 + lane) * 4;
            if (i >= n) break;
            float4 x = *reinterpret_cast<const float4*>(first ? first + (long)m * n + i : streams + at + i);
            if (!first && sub) {
                const float4 y = *reinterpret_cast<const float4*>(sub + (long)m * n + i);
                x = make_float4(__fmaf_rn(y.x, gate, x.x), __fmaf_rn(y.y, gate, x.y), __fmaf_rn(y.z, gate, x.z), __fmaf_rn(y.w, gate, x.w));
            }
            if (first || sub) *reinterpret_cast<float4*>(streams + at + i) = x;
            v[u] = x;
            sum = __fmaf_rn(x.x, x.x, __fmaf_rn(x.y, x.y, __fmaf_rn(x.z, x.z, __fmaf_rn(x.w, x.w, sum))));
        }
        if (scale) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
            const float by = __frsqrt_rn(__fadd_rn(__fdiv_rn(sum, (float)n), eps));
            float all[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int u = 0; u < 16; u++) {
                const int i = (u * 32 + lane) * 4;
                if (i >= n) break;
                const float4 w = *reinterpret_cast<const float4*>(scale + s * n + i);
                const float4 x = make_float4(__fmul_rn(__fmul_rn(v[u].x, by), __fadd_rn(1.f, w.x)), __fmul_rn(__fmul_rn(v[u].y, by), __fadd_rn(1.f, w.y)),
                                             __fmul_rn(__fmul_rn(v[u].z, by), __fadd_rn(1.f, w.z)), __fmul_rn(__fmul_rn(v[u].w, by), __fadd_rn(1.f, w.w)));
                *reinterpret_cast<uint2*>(norm + at + i) = make_uint2(mix_pair(x.x, x.y), mix_pair(x.z, x.w));
                if (weight)
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float4 y = *reinterpret_cast<const float4*>(weight + ((long)q * 4 + s) * n + i);
                        all[q] = __fmaf_rn(y.x, x.x, __fmaf_rn(y.y, x.y, __fmaf_rn(y.z, x.z, __fmaf_rn(y.w, x.w, all[q]))));
                    }
            }
            if (weight)
#pragma unroll
                for (int q = 0; q < 4; q++) {
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) all[q] = __fadd_rn(all[q], __shfl_xor_sync(0xffffffffu, all[q], o));
                    if (lane == 0) parts[half][s][q] = all[q];
                }
        }
    }
    if (!scale || !weight) return;
    __syncthreads();
    if (m < rows && s == 0 && lane < 4)
        inject[m * 4 + lane] = __fadd_rn(__fadd_rn(parts[half][0][lane], parts[half][1][lane]), __fadd_rn(parts[half][2][lane], parts[half][3][lane]));
}

} // extern "C"
