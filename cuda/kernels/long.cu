// What takes the time in long prompts besides the big products: the index scores and the layers with a recurrence.
//
// long.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define IDX_ROWS 64  // queries a block, each with 4 heads
#define IDX_KEYS 128 // keys a block
#define IDX_K 32     // dimensions a step stages
#define IDX_LD 40    // a staged row, with padding that spreads the loads over the banks

extern "C" {

__device__ __forceinline__ uint2 idx_halves(float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const unsigned int*>(&a), *reinterpret_cast<const unsigned int*>(&b));
}

__device__ __forceinline__ unsigned int idx_at(const __half* x, int i) { return *reinterpret_cast<const unsigned int*>(x + i); }

// index_scores is qsa_idx_scores on f16 tensor cores: scores[row][key] is by times the sum over 4 heads of what is above 0 of
// q[row][head] . keys[key], for the keys whose tokens are all before the row's end. dim is a multiple of 32.
// Grid: (ceil(wide / 128), ceil(rows / 64)), 256 threads: 4 by 2 warps with 16 queries and 64 keys each.
__global__ void __launch_bounds__(256) index_scores(const float* __restrict__ q, const float* __restrict__ keys, int dim, int block, int start,
                                                    int rows, float by, int wide, float* __restrict__ scores) {
    __shared__ __align__(16) __half sq[IDX_ROWS * 4 * IDX_LD]; // [head][row]
    __shared__ __align__(16) __half sk[IDX_KEYS * IDX_LD];
    const int id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    const int r0 = blockIdx.y * IDX_ROWS, k0 = blockIdx.x * IDX_KEYS;
    const int count = (start + min(r0 + IDX_ROWS, rows)) / block; // keys the last row may see
    if (k0 >= count) return;
    const int wr = (warp >> 1) * 16, wk = (warp & 1) * 64;
    float c[4][8][4];
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) c[h][j][e] = 0.f;
    for (int d = 0; d < dim; d += IDX_K) {
        for (int i = id; i < IDX_ROWS * 4 * 8; i += 256) {
            const int r = i >> 3, at = (i & 7) * 4, row = r0 + (r & (IDX_ROWS - 1));
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row < rows) v = *reinterpret_cast<const float4*>(q + ((long)row * 4 + r / IDX_ROWS) * dim + d + at);
            *reinterpret_cast<uint2*>(sq + r * IDX_LD + at) = idx_halves(v);
        }
        for (int i = id; i < IDX_KEYS * 8; i += 256) {
            const int r = i >> 3, at = (i & 7) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k0 + r < count) v = *reinterpret_cast<const float4*>(keys + (long)(k0 + r) * dim + d + at);
            *reinterpret_cast<uint2*>(sk + r * IDX_LD + at) = idx_halves(v);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < IDX_K; k += 16) {
            unsigned int b[8][2];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int at = (wk + j * 8 + g) * IDX_LD + k + 2 * t;
                b[j][0] = idx_at(sk, at);
                b[j][1] = idx_at(sk, at + 8);
            }
#pragma unroll
            for (int h = 0; h < 4; h++) {
                const int at = (h * IDX_ROWS + wr + g) * IDX_LD + k + 2 * t;
                const unsigned int a0 = idx_at(sq, at), a1 = idx_at(sq, at + 8 * IDX_LD), a2 = idx_at(sq, at + 8), a3 = idx_at(sq, at + 8 * IDX_LD + 8);
#pragma unroll
                for (int j = 0; j < 8; j++)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(c[h][j][0]), "+f"(c[h][j][1]), "+f"(c[h][j][2]), "+f"(c[h][j][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[j][0]), "r"(b[j][1]));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int row = r0 + wr + g + (e >> 1) * 8, key = k0 + wk + j * 8 + 2 * t + (e & 1);
            if (row >= rows || key >= (start + row + 1) / block) continue;
            float sum = fmaxf(c[0][j][e], 0.f);
#pragma unroll
            for (int h = 1; h < 4; h++) sum = __fadd_rn(sum, fmaxf(c[h][j][e], 0.f));
            scores[(long)row * wide + key] = __fmul_rn(sum, by);
        }
}

#define REC_ROWS 16 // rows a step of the recurrence
#define REC_LD 136  // a staged row of 128, with padding
#define REC_W 24    // a staged row of 16, with padding

#define REC_MMA(c, a0, a1, a2, a3, b0, b1)                                                                                                \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"              \
                 : "+f"((c)[0]), "+f"((c)[1]), "+f"((c)[2]), "+f"((c)[3])                                                                 \
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))

// recall is delta_rule_rows (deltanet.cu) for keys and values of 128, 16 rows a step on f16 tensor cores. For a head's state S and each
// row m in order, delta_rule_rows does
//   S *= fade[m];  d[m] = (v[m] - S k[m]) * rate[m];  S += d[m] k[m]^T;  y[m] = S q[m].
// Here a step first takes S K and S Q for all of its rows, and what its rows do to each other comes from the products of their keys and
// queries: with w[j] = d[j] * fade[j+1] * .. * fade[m], S k[m] is fade[0] * .. * fade[m] * (S K)[m] + the sum of w[j] * (k[j] . k[m]) over
// the rows j before m, and y[m] likewise. Then S gets all of it at once, W K^T. S itself stays f32, in registers.
// Grid: (heads, 1), 128 threads. rep heads have the same keys and queries.
__global__ void __launch_bounds__(128) recall(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                              const float* __restrict__ rates, float* __restrict__ state, float* __restrict__ y, int heads,
                                              int rep, int first, int keys, int all, int rows) {
    __shared__ __align__(16) __half skq[2 * REC_ROWS * REC_LD]; // the keys, then the queries
    __shared__ __align__(16) __half ss[128 * REC_LD];           // the state, and later in a step what follows
    float* products = reinterpret_cast<float*>(ss);             // [128][2 * REC_ROWS]: S K and S Q
    float* pairs = products + 128 * 2 * REC_ROWS;               // [2 * REC_ROWS][REC_ROWS]: a key or a query times a key
    __half* sw = reinterpret_cast<__half*>(pairs + 2 * REC_ROWS * REC_ROWS); // [128][REC_W]: W
    const int head = blockIdx.x, id = threadIdx.x, warp = id >> 5, g = (id & 31) >> 2, t = id & 3;
    float* own = state + (long)head * 128 * 128;
    k += head / rep * 128, q += head / rep * 128, v += first + head * 128 + id, rates += head * 2, y += head * 128 + id;
    float s[2][16][4]; // of rows warp*32 + i*16 + g + e/2*8 and columns j*8 + 2*t + e%2
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const float2 x = *reinterpret_cast<const float2*>(own + (warp * 32 + i * 16 + g + e * 4) * 128 + j * 8 + 2 * t);
                s[i][j][e] = x.x, s[i][j][e + 1] = x.y;
            }
    for (int m0 = 0; m0 < rows; m0 += REC_ROWS) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = id + u * 128, r = i >> 5, m = m0 + (r & (REC_ROWS - 1)), at = (i & 31) * 4;
            const float4 x = *reinterpret_cast<const float4*>((r < REC_ROWS ? k : q) + (long)min(m, rows - 1) * keys + at);
            *reinterpret_cast<uint2*>(skq + r * REC_LD + at) = idx_halves(x); // what is past the last row is there but not used
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 16; j++)
#pragma unroll
                for (int e = 0; e < 4; e += 2)
                    *reinterpret_cast<__half2*>(ss + (warp * 32 + i * 16 + g + e * 4) * REC_LD + j * 8 + 2 * t) = __floats2half2_rn(s[i][j][e], s[i][j][e + 1]);
        __syncthreads();
        float p[2][4][4], pair[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            pair[e] = 0.f;
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) p[i][j][e] = 0.f;
        }
#pragma unroll 1
        for (int d = 0; d < 128; d += 16) {
            const int c = d + 2 * t;
            unsigned int b[4][2];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                b[j][0] = idx_at(skq, (j * 8 + g) * REC_LD + c);
                b[j][1] = idx_at(skq, (j * 8 + g) * REC_LD + c + 8);
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int at = (warp * 32 + i * 16 + g) * REC_LD + c;
                const unsigned int a0 = idx_at(ss, at), a1 = idx_at(ss, at + 8 * REC_LD), a2 = idx_at(ss, at + 8), a3 = idx_at(ss, at + 8 * REC_LD + 8);
#pragma unroll
                for (int j = 0; j < 4; j++) REC_MMA(p[i][j], a0, a1, a2, a3, b[j][0], b[j][1]);
            }
            const int at = g * REC_LD + c, to = (warp * 8 + g) * REC_LD + c;
            REC_MMA(pair, idx_at(skq, at), idx_at(skq, at + 8 * REC_LD), idx_at(skq, at + 8), idx_at(skq, at + 8 * REC_LD + 8), idx_at(skq, to),
                    idx_at(skq, to + 8));
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 4; e++) {
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) products[(warp * 32 + i * 16 + g + (e >> 1) * 8) * 2 * REC_ROWS + j * 8 + 2 * t + (e & 1)] = p[i][j][e];
            pairs[(warp * 8 + 2 * t + (e & 1)) * REC_ROWS + g + (e >> 1) * 8] = pair[e];
        }
        float w[REC_ROWS], past = 1.f; // past is how much is left of S
        float2 rate[REC_ROWS];
#pragma unroll
        for (int m = 0; m < REC_ROWS; m++) { // all at once, as each takes long to come
            const long at = min(m0 + m, rows - 1);
            w[m] = v[at * all];
            rate[m] = *reinterpret_cast<const float2*>(rates + at * heads * 2);
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < REC_ROWS; m++) {
            const bool real = m0 + m < rows;
            const float fade = real ? rate[m].y : 1.f;
            past = __fmul_rn(past, fade);
            float dot = __fmul_rn(past, products[id * 2 * REC_ROWS + m]), out = __fmul_rn(past, products[id * 2 * REC_ROWS + REC_ROWS + m]);
#pragma unroll
            for (int j = 0; j < m; j++) {
                w[j] = __fmul_rn(w[j], fade);
                dot = __fmaf_rn(w[j], pairs[m * REC_ROWS + j], dot);
                out = __fmaf_rn(w[j], pairs[(REC_ROWS + m) * REC_ROWS + j], out);
            }
            w[m] = real ? __fmul_rn(__fsub_rn(w[m], dot), rate[m].x) : 0.f;
            if (real) y[(long)(m0 + m) * heads * 128] = __fmaf_rn(w[m], pairs[(REC_ROWS + m) * REC_ROWS + m], out);
        }
#pragma unroll
        for (int j = 0; j < REC_ROWS; j += 2) *reinterpret_cast<__half2*>(sw + id * REC_W + j) = __floats2half2_rn(w[j], w[j + 1]);
        __syncthreads();
        unsigned int a[2][4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int at = (warp * 32 + i * 16 + g) * REC_W + 2 * t;
            a[i][0] = idx_at(sw, at), a[i][1] = idx_at(sw, at + 8 * REC_W), a[i][2] = idx_at(sw, at + 8), a[i][3] = idx_at(sw, at + 8 * REC_W + 8);
        }
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const __half* x = skq + 2 * t * REC_LD + j * 8 + g; // columns of the keys
            const __half2 b0 = __halves2half2(x[0], x[REC_LD]), b1 = __halves2half2(x[8 * REC_LD], x[9 * REC_LD]);
#pragma unroll
            for (int i = 0; i < 2; i++) {
#pragma unroll
                for (int e = 0; e < 4; e++) s[i][j][e] = __fmul_rn(s[i][j][e], past);
                REC_MMA(s[i][j], a[i][0], a[i][1], a[i][2], a[i][3], *reinterpret_cast<const unsigned int*>(&b0), *reinterpret_cast<const unsigned int*>(&b1));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 16; j++)
#pragma unroll
            for (int e = 0; e < 4; e += 2)
                *reinterpret_cast<float2*>(own + (warp * 32 + i * 16 + g + e * 4) * 128 + j * 8 + 2 * t) = make_float2(s[i][j][e], s[i][j][e + 1]);
}

__device__ __forceinline__ float long_sigmoid(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// conv_rows is delta_conv_rows (deltanet.cu) with 4 taps, 16 rows a block: y[m][c] = silu(the sum over j of w[c][j] * x[m-3+j][c]). past has
// the 3 rows before the first, and stays as it is. Grid: (ceil(n / 256), ceil(rows / 16)), 256 threads.
__global__ void __launch_bounds__(256) conv_rows(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ past,
                                                 float* __restrict__ y, int n, int rows) {
    const int c = blockIdx.x * 256 + threadIdx.x, m0 = blockIdx.y * 16;
    if (c >= n) return;
    const float4 by = *reinterpret_cast<const float4*>(w + c * 4);
    float a[3];
#pragma unroll
    for (int j = 0; j < 3; j++) a[j] = m0 ? x[(long)(m0 - 3 + j) * n + c] : past[j * n + c];
#pragma unroll
    for (int m = m0; m < m0 + 16; m++) {
        if (m >= rows) return;
        const float now = x[(long)m * n + c];
        const float sum = __fmaf_rn(by.z, a[2], __fmaf_rn(by.y, a[1], __fmaf_rn(by.x, a[0], __fmul_rn(by.w, now))));
        y[(long)m * n + c] = __fmul_rn(sum, long_sigmoid(sum));
        a[0] = a[1], a[1] = a[2], a[2] = now;
    }
}

// out_norm is q4_gnorm_sig_rows (qwen4_rows.cu) in f32, a warp a row of a head: each head's root mean square is made 1, and z gates it.
// size is a multiple of 4. Grid: (heads, ceil(rows / 8)), 256 threads.
__global__ void __launch_bounds__(256) out_norm(const float* __restrict__ x, const float* __restrict__ z, const float* __restrict__ scale,
                                                float* __restrict__ y, int heads, int size, int rows, float eps) {
    const int lane = threadIdx.x & 31, m = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (m >= rows) return;
    const long at = ((long)m * heads + blockIdx.x) * size;
    float sum = 0.f;
    for (int i = lane * 4; i < size; i += 128) {
        const float4 a = *reinterpret_cast<const float4*>(x + at + i);
        sum = __fmaf_rn(a.x, a.x, __fmaf_rn(a.y, a.y, __fmaf_rn(a.z, a.z, __fmaf_rn(a.w, a.w, sum))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, o));
    const float by = __frsqrt_rn(__fadd_rn(__fdiv_rn(sum, (float)size), eps));
    for (int i = lane * 4; i < size; i += 128) {
        const float4 a = *reinterpret_cast<const float4*>(x + at + i), b = *reinterpret_cast<const float4*>(z + at + i);
        const float4 c = *reinterpret_cast<const float4*>(scale + i);
        *reinterpret_cast<float4*>(y + at + i) =
            make_float4(__fmul_rn(__fmul_rn(__fmul_rn(a.x, by), c.x), long_sigmoid(b.x)), __fmul_rn(__fmul_rn(__fmul_rn(a.y, by), c.y), long_sigmoid(b.y)),
                        __fmul_rn(__fmul_rn(__fmul_rn(a.z, by), c.z), long_sigmoid(b.z)), __fmul_rn(__fmul_rn(__fmul_rn(a.w, by), c.w), long_sigmoid(b.w)));
    }
}

} // extern "C"
