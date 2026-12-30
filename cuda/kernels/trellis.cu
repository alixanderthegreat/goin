// Products with matrices in Basalt's STQ-Trellis form (PAIR1, a window of 16 bits), for any number of tokens ("rows") at once.
//
// trellis.go has the form: w = diag(out) * H * t * H * diag(in), with H the Hadamard transform of every 128 values. So a product is
// four kernels: trellis_in makes H * diag(in) * x, trellis_bytes turns that to int8, trellis_mul multiplies by t, which it decodes as it
// goes, and trellis_out does the rest. trellis_glu does what is between the products of a SwiGLU. A block of trellis_mul makes 32
// outputs, and each of its 4 warps takes a quarter of the inputs; for many rows it makes 128.
//
// The products are in int8: t in 127 steps up to the most it can be, and a token's transformed inputs in 127 up to the largest of them.
// That loses about 1% of a product. The sums are whole numbers, so a token gets the same bits whatever batch it is in.
//
// It follows stq_pair_common.cuh, stq_dense.cu and stq_dense_ws.cu of Basalt (github.com/jesdga95/basalt), Copyright (c) 2026 Jesús
// Gulfo, MIT License; see LICENSE-basalt.
//
// trellis.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define HAD 128
#define WARPS 4

// hadamard is the transform of 128 values, one a thread.
__device__ __forceinline__ float hadamard(float v, float* shared, int id) {
#pragma unroll
    for (int n = 1; n < 32; n <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, n);
        v = id & n ? o - v : v + o;
    }
#pragma unroll
    for (int n = 32; n < HAD; n <<= 1) {
        shared[id] = v;
        __syncthreads();
        const float o = shared[id ^ n];
        v = id & n ? o - v : v + o;
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

// half_store keeps a block of 128 of a row's inputs, one a thread: scaled to at most 64, with what to multiply by again in inv,
// [blocks][rows]. x is [tiles of 16][rows][16], and its 16 are in the order that the tensor cores take them: a lane of four has
// inputs 2i, 2i+1, 2i+8 and 2i+9.
__device__ __forceinline__ void half_store(float v, float* most, __half* x, float* inv, int block, int row, int rows, int id) {
    float m = fabsf(v);
#pragma unroll
    for (int n = 16; n; n >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, n));
    if ((id & 31) == 0) most[id >> 5] = m;
    __syncthreads();
    m = fmaxf(fmaxf(most[0], most[1]), fmaxf(most[2], most[3]));
    const int e = m >= 0x1p-100f ? (int)(__float_as_uint(m) >> 23 & 0xff) - 126 : 0; // m < 2^e
    const float scale = m >= 0x1p-100f ? __uint_as_float((unsigned)(127 + 6 - e) << 23) : 0.f;
    const int i = id & 15, at = ((i & 7) >> 1) * 4 + (i & 1) + (i >> 3) * 2;
    x[(((long)block * 8 + (id >> 4)) * rows + row) * 16 + at] = __float2half_rn(v * scale);
    if (id == 0) inv[(long)block * rows + row] = m >= 0x1p-100f ? __uint_as_float((unsigned)(127 + e - 6) << 23) : 0.f;
}

// Windows finds the four windows of a tile that a lane turns into weights, in the one or two pairs of words that hold them.
template <int PAIRS>
struct Windows {
    int at[2 * PAIRS], turn[PAIRS], back[4];

    static __device__ __forceinline__ int end(int rate, int j) { return ((j + 1) * rate) >> 4; }

    __device__ __forceinline__ Windows(int lane, int rate) {
        const int from = end(rate, 8 * lane - 1);
#pragma unroll
        for (int p = 0; p < PAIRS; p++) {
            const int last = PAIRS == 1 ? 7 : 4 * p + 3, e = from + end(rate, last), high = (e - 1) >> 5;
            at[2 * p] = high;
            at[2 * p + 1] = high ? high - 1 : rate / 2 - 1;
            turn[p] = ((high + 1) << 5) - e;
#pragma unroll
            for (int j = PAIRS == 1 ? 0 : 2 * p; j < (PAIRS == 1 ? 4 : 2 * p + 2); j++) back[j] = end(rate, last) - end(rate, 2 * j + 1);
        }
    }

    // four gives an output's weights for four inputs, as int8.
    __device__ __forceinline__ unsigned four(const unsigned (&v)[PAIRS], int j, unsigned mult, unsigned first, unsigned second, __half2 times) const {
        const __half2 whole = __halves2half2(__ushort_as_half(0x5e00), __ushort_as_half(0x5e00)); // 384, whose last bit is a quarter
        __half2 r[2];
#pragma unroll
        for (int k = 0; k < 2; k++, j++) {
            const unsigned h = (v[PAIRS == 1 ? 0 : j >> 1] >> back[j] & 0xffffu) * mult;
            const unsigned h0 = h & first, h1 = __funnelshift_l(h, h, 3) & second;
            const unsigned low = __byte_perm(h0, h1, 0x5410), high = __byte_perm(h0, h1, 0x7632);
            r[k] = __hfma2(__hadd2(*(const __half2*)&low, *(const __half2*)&high), times, whole);
        }
        return __byte_perm(*(const unsigned*)&r[0], *(const unsigned*)&r[1], 0x6420);
    }

    // bytes gives the tensor cores' first operand in int8: the weights of two outputs for eight inputs each, of a tile and the next.
    __device__ __forceinline__ void bytes(const unsigned* tile, int n, unsigned mult, unsigned first, unsigned second, __half2 times,
                                          unsigned (&a)[4]) const {
#pragma unroll
        for (int t = 0; t < 2; t++, tile += n) {
            unsigned v[PAIRS];
#pragma unroll
            for (int p = 0; p < PAIRS; p++) v[p] = __funnelshift_r(tile[at[2 * p]], tile[at[2 * p + 1]], turn[p]);
            a[2 * t] = four(v, 0, mult, first, second, times);
            a[2 * t + 1] = four(v, 2, mult, first, second, times);
        }
    }
};

__device__ __forceinline__ void mma(int (&d)[4], const unsigned (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// times_of is what the sum of two halves of a weight is multiplied by to come out in quarters, up to 127 of them, and back_of undoes it.
__device__ __forceinline__ __half2 times_of(float most) { return __float2half2_rn(4096.f * 31.7f / most); }
__device__ __forceinline__ float back_of(__half2 times) { return 1.f / (__half2float(__low2half(times)) * (4.f / 4096.f)); }

// mul is for up to 8 * EIGHTS rows in a block. most is the largest weight there is. RATE is the matrix's, or 0 to take it from rate;
// PAIRS is 1 for rates to 42, else 2.
template <int EIGHTS, int RATE, int PAIRS>
__device__ __forceinline__ void mul(const unsigned* __restrict__ codes, const uint4* __restrict__ x, const float* __restrict__ scale,
                                    float* __restrict__ y, int outs, int cols, int rows, int rate, unsigned mult, unsigned first,
                                    unsigned second, float most) {
    __shared__ union {
        uint4 tiles[WARPS][2][64];           // 4 tiles each, of at most 256 bytes
        int parts[2][WARPS][8 * EIGHTS][16]; // once the tiles are done with
    } shared;
    const int n = RATE ? RATE : rate, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, band = blockIdx.x, start = blockIdx.y * 8 * EIGHTS;
    const Windows<PAIRS> windows(lane, n);
    const int halves = cols / 64, from = warp * halves / WARPS, to = (warp + 1) * halves / WARPS;
    const uint4* tiles = (const uint4*)(codes + (long)band * (cols / 16) * n);
    const __half2 times = times_of(most);
    const int two = lane >> 2, four = lane & 3; // of the outputs, two and two + 8; of 32 inputs, four from 4 * four on, and 16 further
    int sums[2][EIGHTS][4] = {};

    auto fetch = [&](int stage, int half) {
        const uint4* src = tiles + (long)half * n + lane;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(&shared.tiles[warp][stage][lane]);
        if (lane < n) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
        if ((!RATE || RATE > 32) && lane + 32 < n) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 512), "l"(src + 32));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    if (from < to) fetch(0, from);
    int stage = 0;
#pragma unroll 1
    for (int half = from; half < to; half++) {
        if (half + 1 < to) {
            fetch(stage ^ 1, half + 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncwarp();
        const unsigned* tile = (const unsigned*)shared.tiles[warp][stage];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uint2 v[EIGHTS];
#pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                const unsigned* r = (const unsigned*)(x + ((long)(2 * half + i) * rows + min(start + 8 * e + two, rows - 1)) * 2);
                v[e] = make_uint2(r[four], r[4 + four]);
            }
#pragma unroll
            for (int o = 0; o < 2; o++) {
                unsigned a[4];
                windows.bytes(tile + 2 * i * n + o * (n >> 1), n, mult, first, second, times, a);
#pragma unroll
                for (int e = 0; e < EIGHTS; e++) mma(sums[o][e], a, v[e]);
            }
        }
        __syncwarp();
        stage ^= 1;
    }
    __syncthreads();
    const int here = min(8 * EIGHTS, rows - start);
#pragma unroll
    for (int e = 0; e < EIGHTS; e++) {
#pragma unroll
        for (int o = 0; o < 2; o++) {
            const int row = 8 * e + 2 * four;
            shared.parts[o][warp][row][two] = sums[o][e][0];
            shared.parts[o][warp][row + 1][two] = sums[o][e][1];
            shared.parts[o][warp][row][two + 8] = sums[o][e][2];
            shared.parts[o][warp][row + 1][two + 8] = sums[o][e][3];
        }
    }
    __syncthreads();
    const float back = back_of(times);
    for (int i = threadIdx.x; i < 32 * here; i += 32 * WARPS) {
        const int row = i >> 5, o = i & 31;
        int v = shared.parts[o >> 4][0][row][o & 15];
#pragma unroll
        for (int w = 1; w < WARPS; w++) v += shared.parts[o >> 4][w][row][o & 15];
        y[(long)(start + row) * outs + 32 * band + o] = (float)v * (scale[start + row] * back);
    }
}

// mul_wide is for many rows: a block makes 128 outputs for 128 of them, 32 a warp.
template <int RATE, int PAIRS>
__device__ __forceinline__ void mul_wide(const unsigned* __restrict__ codes, const uint4* __restrict__ x, const float* __restrict__ scale,
                                         float* __restrict__ y, int outs, int cols, int rows, int rate, unsigned mult, unsigned first,
                                         unsigned second, float most) {
    constexpr int EIGHTS = 16, ROWS = 8 * EIGHTS;
    __shared__ uint4 tiles[2][WARPS][64], in[2][2][ROWS][2]; // 64 inputs each: 4 tiles
    const int n = RATE ? RATE : rate, id = threadIdx.x, lane = id & 31, warp = id >> 5, band = blockIdx.x * WARPS + warp;
    const int start = blockIdx.y * ROWS, halves = cols / 64, two = lane >> 2, four = lane & 3;
    const Windows<PAIRS> windows(lane, n);
    const uint4* __restrict__ from = (const uint4*)(codes + (long)band * (cols / 16) * n);
    const __half2 times = times_of(most);
    int sums[2][EIGHTS][4] = {};

    auto copy = [](uint4* to, const uint4* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(src));
    };
    auto fetch = [&](int half) {
        const int stage = half & 1;
        if (lane < n) copy(&tiles[stage][warp][lane], from + (long)half * n + lane);
        if ((!RATE || RATE > 32) && lane + 32 < n) copy(&tiles[stage][warp][lane + 32], from + (long)half * n + lane + 32);
#pragma unroll
        for (int i = id; i < 4 * ROWS; i += 32 * WARPS) {
            const int row = i / 2 % ROWS, part = i / (2 * ROWS);
            copy(&in[stage][part][row][i & 1], x + ((long)(2 * half + part) * rows + min(start + row, rows - 1)) * 2 + (i & 1));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    fetch(0);
#pragma unroll 1
    for (int half = 0; half < halves; half++) {
        if (half + 1 < halves) {
            fetch(half + 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        const unsigned* tile = (const unsigned*)tiles[half & 1][warp];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            uint2 v[EIGHTS];
#pragma unroll
            for (int e = 0; e < EIGHTS; e++) {
                const unsigned* r = (const unsigned*)in[half & 1][i][8 * e + two];
                v[e] = make_uint2(r[four], r[4 + four]);
            }
#pragma unroll
            for (int o = 0; o < 2; o++) {
                unsigned a[4];
                windows.bytes(tile + 2 * i * n + o * (n >> 1), n, mult, first, second, times, a);
#pragma unroll
                for (int e = 0; e < EIGHTS; e++) mma(sums[o][e], a, v[e]);
            }
        }
        __syncthreads();
    }
    const float back = back_of(times);
    y += (long)band * 32 + two;
#pragma unroll
    for (int e = 0; e < EIGHTS; e++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int row = start + 8 * e + 2 * four + k;
            if (row >= rows) continue;
            const float s = scale[row] * back;
            float* to = y + (long)row * outs;
            to[0] = (float)sums[0][e][k] * s, to[8] = (float)sums[0][e][k + 2] * s;
            to[16] = (float)sums[1][e][k] * s, to[24] = (float)sums[1][e][k + 2] * s;
        }
    }
}

extern "C" {

// A block takes 128 values of one row: x is [rows][cols].
__global__ void __launch_bounds__(HAD) trellis_in(const float* __restrict__ x, const __half* __restrict__ in, __half* __restrict__ y,
                                                  float* __restrict__ inv, int cols, int rows) {
    __shared__ float shared[HAD], most[4];
    const int id = threadIdx.x, i = blockIdx.x * HAD + id;
    const float v = hadamard(x[(long)blockIdx.y * cols + i] * __half2float(in[i]), shared, id);
    half_store(v, most, y, inv, blockIdx.x, blockIdx.y, rows, id);
}

// A block takes a row of what trellis_in made to int8, with one scale: y is [blocks of 32][rows][32], in the same order.
__global__ void __launch_bounds__(256) trellis_bytes(const __half* __restrict__ x, const float* __restrict__ inv, unsigned* __restrict__ y,
                                                     float* __restrict__ scale, int cols, int rows) {
    __shared__ float shared[8];
    const int id = threadIdx.x, row = blockIdx.x;
    const unsigned* from = (const unsigned*)x;
    auto four = [&](int i, float2& a, float2& b) { // the values of word i of y: x has 8 words to a tile of 16
        const float s = inv[(long)(i / 32) * rows + row];
        const uint2 w = *(const uint2*)(from + ((long)(i / 4) * rows + row) * 8 + i % 4 * 2);
        a = __half22float2(*(const __half2*)&w.x), b = __half22float2(*(const __half2*)&w.y);
        a.x *= s, a.y *= s, b.x *= s, b.y *= s;
    };
    float m = 0.f;
    float2 a, b;
    for (int i = id; i < cols / 4; i += 256) {
        four(i, a, b);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
#pragma unroll
    for (int n = 16; n; n >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, n));
    if ((id & 31) == 0) shared[id >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, shared[i]);
    const float s = m > 0x1p-100f ? 127.f / m : 0.f;
    for (int i = id; i < cols / 4; i += 256) {
        four(i, a, b);
        const int p = __float2int_rn(a.x * s) & 255, q = __float2int_rn(a.y * s) & 255, r = __float2int_rn(b.x * s) & 255;
        y[((long)(i / 8) * rows + row) * 8 + i % 8] = p | q << 8 | r << 16 | __float2int_rn(b.y * s) << 24;
    }
    if (id == 0) scale[row] = m / 127.f;
}

// trellis_out makes the 128 outputs of a block: y is [rows][stride], and has them from first on.
__global__ void __launch_bounds__(HAD) trellis_out(const float* __restrict__ x, const __half* __restrict__ out, float* __restrict__ y, int outs,
                                                   int stride, int first) {
    __shared__ float shared[HAD];
    const int id = threadIdx.x, i = blockIdx.x * HAD + id;
    y[(long)blockIdx.y * stride + first + i] = hadamard(x[(long)blockIdx.y * outs + i], shared, id) * __half2float(out[i]);
}

// trellis_glu goes from the products of two matrices to the next one's input, for the 128 values of a block and one row: trellis_out for
// both, silu(first) * second, and trellis_in. a and b are [rows][cols]. It gives the same bits as those one after the other, without a
// trip through the card's memory between them.
__global__ void __launch_bounds__(HAD) trellis_glu(const float* __restrict__ a, const __half* __restrict__ out_a, const float* __restrict__ b,
                                                   const __half* __restrict__ out_b, const __half* __restrict__ in, __half* __restrict__ y,
                                                   float* __restrict__ inv, int cols, int rows) {
    __shared__ float shared[HAD], most[4];
    const int id = threadIdx.x, i = blockIdx.x * HAD + id;
    const long at = (long)blockIdx.y * cols + i;
    const float gate = hadamard(a[at], shared, id) * __half2float(out_a[i]), v = hadamard(b[at], shared, id) * __half2float(out_b[i]);
    const float x = gate / (1.f + expf(-gate)) * v; // as muse_glu
    half_store(hadamard(x * __half2float(in[i]), shared, id), most, y, inv, blockIdx.x, blockIdx.y, rows, id);
}

#define MUL(NAME, SM, ...)                                                                                                                  \
    __global__ void __launch_bounds__(32 * WARPS, SM) NAME(const unsigned* __restrict__ codes, const uint4* __restrict__ x,                 \
                                                           const float* __restrict__ scale, float* __restrict__ y, int outs, int cols,     \
                                                           int rows, int rate, unsigned mult, unsigned first, unsigned second,             \
                                                           float most) {                                                                   \
        __VA_ARGS__(codes, x, scale, y, outs, cols, rows, rate, mult, first, second, most);                                                 \
    }
// For up to 8 rows, for up to 16, and for more, 128 to a block.
#define MULS(NAME, RATE, PAIRS)                         \
    MUL(trellis_mul8_##NAME, 6, mul<1, RATE, PAIRS>)    \
    MUL(trellis_mul16_##NAME, 4, mul<2, RATE, PAIRS>)   \
    MUL(trellis_mul128_##NAME, 2, mul_wide<RATE, PAIRS>)

MULS(low, 0, 1)
MULS(44, 44, 2)
MULS(46, 46, 2)
MULS(48, 48, 2)
MULS(50, 50, 2)
MULS(52, 52, 2)
MULS(54, 54, 2)
MULS(56, 56, 2)
MULS(58, 58, 2)
MULS(60, 60, 2)
MULS(62, 62, 2)
MULS(64, 64, 2)
}
