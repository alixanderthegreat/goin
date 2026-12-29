// Products with matrices in Basalt's STQ-Trellis form (PAIR1, a window of 16 bits), for any number of tokens ("rows") at once.
//
// trellis.go has the form: w = diag(out) * H * t * H * diag(in), with H the Hadamard transform of every 128 values. So a product is
// three kernels: trellis_in makes H * diag(in) * x, trellis_mul multiplies by t, which it decodes as it goes, and trellis_out does the
// rest. A block of trellis_mul makes 32 outputs, and each of its 4 warps takes a quarter of the inputs; for many rows it makes 128.
//
// The inputs are f16, scaled by a power of two for each 128, so that the sum over 128 of them fits f16 too: the tensor cores add those
// in f16, and the blocks of 128 are added in f32. The order is the same whatever batch a token is in, so it gets the same bits.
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

    // read gives the tensor cores' first operand: the weights of two outputs for four inputs each.
    __device__ __forceinline__ void read(const unsigned* tile, unsigned mult, unsigned first, unsigned second, unsigned (&a)[4]) const {
        unsigned v[PAIRS], w[4];
#pragma unroll
        for (int p = 0; p < PAIRS; p++) v[p] = __funnelshift_r(tile[at[2 * p]], tile[at[2 * p + 1]], turn[p]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const unsigned h = (v[PAIRS == 1 ? 0 : j >> 1] >> back[j] & 0xffffu) * mult;
            const unsigned h0 = h & first, h1 = __funnelshift_l(h, h, 3) & second;
            const unsigned low = __byte_perm(h0, h1, 0x5410), high = __byte_perm(h0, h1, 0x7632);
            const __half2 k = __halves2half2(__ushort_as_half(0x6c00), __ushort_as_half(0x6c00)); // 4096
            const __half2 sum = __hmul2(__hadd2(*(const __half2*)&low, *(const __half2*)&high), k);
            w[j] = *(const unsigned*)&sum;
        }
        a[0] = w[0], a[1] = w[2], a[2] = w[1], a[3] = w[3];
    }
};

__device__ __forceinline__ void mma(unsigned (&d)[2], const unsigned (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void fold(float (&sum)[4], const unsigned (&d)[2], float s0, float s1) {
    const float2 a = __half22float2(*(const __half2*)&d[0]), b = __half22float2(*(const __half2*)&d[1]);
    sum[0] = fmaf(a.x, s0, sum[0]);
    sum[1] = fmaf(a.y, s1, sum[1]);
    sum[2] = fmaf(b.x, s0, sum[2]);
    sum[3] = fmaf(b.y, s1, sum[3]);
}

// mul is for up to 8 * EIGHTS rows in a block. RATE is the matrix's, or 0 to take it from rate; PAIRS is 1 for rates to 42, else 2.
template <int EIGHTS, int RATE, int PAIRS>
__device__ __forceinline__ void mul(const unsigned* __restrict__ codes, const uint2* __restrict__ x, const float* __restrict__ inv,
                                    float* __restrict__ y, int outs, int cols, int rows, int rate, unsigned mult, unsigned first,
                                    unsigned second) {
    __shared__ union {
        uint4 tiles[WARPS][2][64];             // 4 pairs of tiles each, of at most 256 bytes
        float parts[2][WARPS][8 * EIGHTS][16]; // once the tiles are done with
    } shared;
    const int n = RATE ? RATE : rate, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, band = blockIdx.x, start = blockIdx.y * 8 * EIGHTS;
    const Windows<PAIRS> windows(lane, n);
    const int blocks = cols / HAD, from = warp * blocks / WARPS, to = (warp + 1) * blocks / WARPS;
    const uint4* tiles = (const uint4*)(codes + (long)band * (cols / 16) * n);
    const int two = lane >> 2, four = lane & 3; // of the outputs, two and two + 8; of the inputs, from 2 * four on
    float sums[2][EIGHTS][4] = {};

    auto fetch = [&](int stage, int half) {
        const uint4* src = tiles + (long)half * n + lane;
        const unsigned dst = (unsigned)__cvta_generic_to_shared(&shared.tiles[warp][stage][lane]);
        if (lane < n) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
        if ((!RATE || RATE > 32) && lane + 32 < n) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 512), "l"(src + 32));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    if (from < to) fetch(0, 2 * from);
    int stage = 0;
#pragma unroll 1
    for (int b = from; b < to; b++) {
        unsigned part[2][EIGHTS][2] = {};
#pragma unroll 1
        for (int half = 0; half < 2; half++) {
            const bool more = !half || b + 1 < to;
            if (more) {
                fetch(stage ^ 1, 2 * b + half + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncwarp();
            const unsigned* tile = (const unsigned*)shared.tiles[warp][stage];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint2 in[EIGHTS];
#pragma unroll
                for (int e = 0; e < EIGHTS; e++)
                    in[e] = x[((long)(8 * b + 4 * half + i) * rows + min(start + 8 * e + two, rows - 1)) * 4 + four];
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    unsigned a[4];
                    windows.read(tile + i * n + o * (n >> 1), mult, first, second, a);
#pragma unroll
                    for (int e = 0; e < EIGHTS; e++) mma(part[o][e], a, in[e]);
                }
            }
            __syncwarp();
            stage ^= 1;
        }
#pragma unroll
        for (int e = 0; e < EIGHTS; e++) {
            const float s0 = inv[(long)b * rows + min(start + 8 * e + 2 * four, rows - 1)];
            const float s1 = inv[(long)b * rows + min(start + 8 * e + 2 * four + 1, rows - 1)];
            fold(sums[0][e], part[0][e], s0, s1);
            fold(sums[1][e], part[1][e], s0, s1);
        }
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
    for (int i = threadIdx.x; i < 32 * here; i += 32 * WARPS) {
        const int row = i >> 5, o = i & 31;
        float v = shared.parts[o >> 4][0][row][o & 15];
#pragma unroll
        for (int w = 1; w < WARPS; w++) v += shared.parts[o >> 4][w][row][o & 15];
        y[(long)(start + row) * outs + 32 * band + o] = v;
    }
}

// mul_wide is for many rows: a block makes 128 outputs for 64 of them, 32 a warp, and all its warps share the inputs it reads. Each
// goes over all the inputs, and keeps what every quarter of them adds up to apart, as mul does with its warps: the same bits come out.
template <int RATE, int PAIRS>
__device__ __forceinline__ void mul_wide(const unsigned* __restrict__ codes, const uint4* __restrict__ x, const float* __restrict__ inv,
                                         float* __restrict__ y, int outs, int cols, int rows, int rate, unsigned mult, unsigned first,
                                         unsigned second) {
    constexpr int EIGHTS = 8, ROWS = 8 * EIGHTS;
    __shared__ uint4 tiles[2][WARPS][64], in[2][4][ROWS][2]; // half a block of 128 inputs each: 4 tiles
    const int n = RATE ? RATE : rate, id = threadIdx.x, lane = id & 31, warp = id >> 5, band = blockIdx.x * WARPS + warp;
    const int start = blockIdx.y * ROWS, blocks = cols / HAD, two = lane >> 2, four = lane & 3;
    const Windows<PAIRS> windows(lane, n);
    const uint4* __restrict__ from = (const uint4*)(codes + (long)band * (cols / 16) * n);
    float sums[2][EIGHTS][4] = {}, total[2][EIGHTS][4] = {}; // in registers, as two blocks have to fit an SM's shared memory

    auto copy = [](uint4* to, const uint4* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(to)), "l"(src));
    };
    auto fetch = [&](int stage, int half) {
        if (lane < n) copy(&tiles[stage][warp][lane], from + (long)half * n + lane);
        if ((!RATE || RATE > 32) && lane + 32 < n) copy(&tiles[stage][warp][lane + 32], from + (long)half * n + lane + 32);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int row = min(start + (id >> 1), rows - 1);
            copy(&in[stage][i][id >> 1][id & 1], x + ((long)(4 * half + i) * rows + row) * 2 + (id & 1));
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    fetch(0, 0);
    int stage = 0, quarter = 0;
#pragma unroll 1
    for (int b = 0; b < blocks; b++) {
        unsigned part[2][EIGHTS][2] = {};
#pragma unroll 1
        for (int half = 0; half < 2; half++) {
            if (!half || b + 1 < blocks) {
                fetch(stage ^ 1, 2 * b + half + 1);
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
            const unsigned* tile = (const unsigned*)tiles[stage][warp];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                uint2 v[EIGHTS];
#pragma unroll
                for (int e = 0; e < EIGHTS; e++) v[e] = ((const uint2*)in[stage][i][8 * e + two])[four];
#pragma unroll
                for (int o = 0; o < 2; o++) {
                    unsigned a[4];
                    windows.read(tile + i * n + o * (n >> 1), mult, first, second, a);
#pragma unroll
                    for (int e = 0; e < EIGHTS; e++) mma(part[o][e], a, v[e]);
                }
            }
            __syncthreads();
            stage ^= 1;
        }
#pragma unroll
        for (int e = 0; e < EIGHTS; e++) {
            const float s0 = inv[(long)b * rows + min(start + 8 * e + 2 * four, rows - 1)];
            const float s1 = inv[(long)b * rows + min(start + 8 * e + 2 * four + 1, rows - 1)];
            fold(sums[0][e], part[0][e], s0, s1);
            fold(sums[1][e], part[1][e], s0, s1);
        }
        // A quarter ends before block (quarter + 1) * blocks / WARPS. With fewer than 4 blocks some have none, and add nothing.
        for (; quarter < WARPS && b + 1 >= (quarter + 1) * blocks / WARPS; quarter++) {
#pragma unroll
            for (int j = 0; j < 8 * EIGHTS; j++) {
                float &t = total[j / (4 * EIGHTS)][j / 4 % EIGHTS][j % 4], &v = sums[j / (4 * EIGHTS)][j / 4 % EIGHTS][j % 4];
                t += v;
                v = 0.f;
            }
        }
    }
    y += (long)band * 32 + two;
#pragma unroll
    for (int e = 0; e < EIGHTS; e++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int row = start + 8 * e + 2 * four + k;
            if (row >= rows) continue;
            float* to = y + (long)row * outs;
            to[0] = total[0][e][k], to[8] = total[0][e][k + 2];
            to[16] = total[1][e][k], to[24] = total[1][e][k + 2];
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

// The same for the 128 outputs of a block: y is [rows][stride], and has them from first on.
__global__ void __launch_bounds__(HAD) trellis_out(const float* __restrict__ x, const __half* __restrict__ out, float* __restrict__ y, int outs,
                                                   int stride, int first) {
    __shared__ float shared[HAD];
    const int id = threadIdx.x, i = blockIdx.x * HAD + id;
    y[(long)blockIdx.y * stride + first + i] = hadamard(x[(long)blockIdx.y * outs + i], shared, id) * __half2float(out[i]);
}

#define MUL(NAME, EIGHTS, RATE, PAIRS, SM)                                                                                                  \
    __global__ void __launch_bounds__(32 * WARPS, SM) NAME(const unsigned* __restrict__ codes, const uint2* __restrict__ x,                 \
                                                           const float* __restrict__ inv, float* __restrict__ y, int outs, int cols,       \
                                                           int rows, int rate, unsigned mult, unsigned first, unsigned second) {           \
        mul<EIGHTS, RATE, PAIRS>(codes, x, inv, y, outs, cols, rows, rate, mult, first, second);                                            \
    }
#define WIDE(NAME, RATE, PAIRS)                                                                                                             \
    __global__ void __launch_bounds__(32 * WARPS, 2) NAME(const unsigned* __restrict__ codes, const uint4* __restrict__ x,                  \
                                                          const float* __restrict__ inv, float* __restrict__ y, int outs, int cols,        \
                                                          int rows, int rate, unsigned mult, unsigned first, unsigned second) {            \
        mul_wide<RATE, PAIRS>(codes, x, inv, y, outs, cols, rows, rate, mult, first, second);                                               \
    }
// For up to 8 rows, for up to 16, and for more, 64 to a block.
#define MULS(NAME, RATE, PAIRS)                  \
    MUL(trellis_mul8_##NAME, 1, RATE, PAIRS, 6)  \
    MUL(trellis_mul16_##NAME, 2, RATE, PAIRS, 4) \
    WIDE(trellis_mul64_##NAME, RATE, PAIRS)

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
