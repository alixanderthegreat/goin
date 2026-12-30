// Muse Glimmer's layers, for any number of tokens ("rows") at once.
//
// Weights are Meta's int4 as they are stored: a byte holds two codes, the first in its low half, and every 256 of a row share a scale
// and an offset, both f16, here side by side in one word: a weight is (code + offset) * scale. Keys and values are kept in pages of 64
// tokens, [page][64][heads * dim], in f16 or, to compare with the CPU, f32.
//
// A token gets the same bits whatever batch it is in: every sum of floats is made in an order that depends on nothing else. It matters
// because the last bit of an input can move it to the next int8.
//
// muse.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define GROUP_WORDS 32 // 8 codes each
#define PAGE 64
#define MAX_DIM 128  // of a head; it must divide 256
#define MAX_GROUP 16 // query heads to a head of keys
#define NOTHING __int_as_float(0xff800000) // minus infinity

extern "C" {

__device__ __forceinline__ float warp_sum(float v) {
    for (int b = 16; b; b >>= 1) v += __shfl_xor_sync(0xffffffffu, v, b);
    return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
    for (int b = 16; b; b >>= 1) v += __shfl_xor_sync(0xffffffffu, v, b);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int b = 16; b; b >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, b));
    return v;
}

// The two are for blocks of 256 threads.
__device__ __forceinline__ float block_sum(float v, float* shared, int id) {
    v = warp_sum(v);
    if ((id & 31) == 0) shared[id >> 5] = v;
    __syncthreads();
    v = 0.f;
    for (int i = 0; i < 8; i++) v += shared[i];
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max(float v, float* shared, int id) {
    v = warp_max(v);
    if ((id & 31) == 0) shared[id >> 5] = v;
    __syncthreads();
    v = shared[0];
    for (int i = 1; i < 8; i++) v = fmaxf(v, shared[i]);
    __syncthreads();
    return v;
}

__device__ __forceinline__ float half_at(unsigned int bits) {
    const unsigned short h = (unsigned short)bits;
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ void cache(void* p, long i, float v, int half) {
    if (half)
        static_cast<__half*>(p)[i] = __float2half_rn(v);
    else
        static_cast<float*>(p)[i] = v;
}

// One block a row: y = w * x / rms(x), or y += that. w may be none.
__global__ void muse_norm(const float* __restrict__ x, const float* __restrict__ w, float* y, int n, float eps, int add) {
    __shared__ float shared[8];
    const int id = threadIdx.x;
    x += (long)blockIdx.x * n;
    y += (long)blockIdx.x * n;
    float sum = 0.f;
    for (int i = id; i < n; i += 256) sum = fmaf(x[i], x[i], sum);
    const float k = 1.f / sqrtf(block_sum(sum, shared, id) / (float)n + eps);
    for (int i = id; i < n; i += 256) {
        const float v = x[i] * (w ? w[i] : 1.f) * k;
        y[i] = add ? y[i] + v : v;
    }
}

// One block a row: x as int8 with one f16 scale. A word of q holds every other value of 8, as a word of codes has them in its bytes'
// low halves, and the next word those between. sums has the sum of each 256.
__global__ void muse_quant(const float* __restrict__ x, int n, unsigned int* q, float* scale, int* sums) {
    __shared__ float shared[8];
    const int id = threadIdx.x, lane = id & 31;
    x += (long)blockIdx.x * n;
    q += (long)blockIdx.x * (n >> 2);
    sums += (long)blockIdx.x * (n >> 8);
    float most = 0.f;
    for (int i = id; i < n; i += 256) most = fmaxf(most, fabsf(x[i]));
    const float s = __half2float(__float2half_rn(fmaxf(block_max(most, shared, id) / 127.f, 5.9604644775390625e-8f)));
    if (id == 0) scale[blockIdx.x] = s;
    for (int g = id >> 5; g < n >> 8; g += 8) {
        const int word = g * GROUP_WORDS + lane;
        unsigned int part[2] = {0, 0};
        int sum = 0;
        for (int j = 0; j < 8; j++) {
            const int v = max(-127, min(127, (int)rintf(x[word * 8 + j] / s)));
            sum += v;
            part[j & 1] |= (unsigned int)(v & 255) << (j >> 1) * 8;
        }
        q[2 * word] = part[0];
        q[2 * word + 1] = part[1];
        sum = warp_sum_int(sum);
        if (lane == 0) sums[g] = sum;
    }
}

// y[row][i] = row i of the weights times row of a quantized x, on the int8 tensor cores of an Ampere card or a newer one. Each group's sum
// is a whole number, and then they are added up in order. A block takes W rows of the weights by M of x, a warp 16 by M. Both sides are staged STAGE columns at a time as bytes in the order that
// q has. Grid: (ceil(count / W), ceil(rows / M)), 2 W threads.

__device__ __forceinline__ unsigned int shared_at(const void* p) { return static_cast<unsigned int>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void load4(unsigned int (&r)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

__device__ __forceinline__ void mma(int (&c)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

}
template <int W, int M, int STAGE>
__device__ __forceinline__ void mul_rows(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales,
                                                   const unsigned int* __restrict__ q, const float* __restrict__ qscale,
                                                   const int* __restrict__ sums, float* __restrict__ y, int count, int cols, int rows) {
    constexpr int STRIDE = STAGE + 16, CW = STAGE / 32, CX = STAGE / 16; // spreads the loads over the banks; how many threads load a row
    constexpr int WS = CW / 2, XS = (M * CX + 2 * W - 1) / (2 * W);
    __shared__ __align__(16) unsigned char sw[W * STRIDE], sx[M * STRIDE];
    __shared__ float scale[W], offset[W], sum[M];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, r = lane >> 2, t = lane & 3;
    const int i0 = blockIdx.x * W, m0 = blockIdx.y * M, groups = cols >> 8;
    const unsigned int w0 = shared_at(sw), x0 = shared_at(sx);
    int c[M / 8][4];
    float acc[M / 8][4];
#pragma unroll
    for (int j = 0; j < M / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[j][e] = 0, acc[j][e] = 0.f;
    uint4 nw[WS], nx[XS]; // the next stage's, which are on their way while this one is worked on
    auto fetch = [&](int k0) {
#pragma unroll
        for (int n = 0; n < WS; n++) {
            const int e = n * 2 * W + id, i = i0 + e / CW;
            nw[n] = make_uint4(0, 0, 0, 0);
            if (i < count) nw[n] = *reinterpret_cast<const uint4*>(codes + (long)i * (cols >> 3) + (k0 >> 3) + e % CW * 4);
        }
#pragma unroll
        for (int n = 0; n < XS; n++) {
            const int e = n * 2 * W + id, m = m0 + e / CX;
            nx[n] = make_uint4(0, 0, 0, 0);
            if (e < M * CX && m < rows) nx[n] = *reinterpret_cast<const uint4*>(q + (long)m * (cols >> 2) + (k0 >> 2) + e % CX * 4);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += STAGE) {
#pragma unroll
        for (int n = 0; n < WS; n++) { // 32 codes each
            const int e = n * 2 * W + id, i = e / CW, at = e % CW;
            uint4* to = reinterpret_cast<uint4*>(sw + i * STRIDE + at * 32);
            const unsigned int low = 0x0f0f0f0fu;
            const uint4 v = nw[n];
            to[0] = make_uint4(v.x & low, v.x >> 4 & low, v.y & low, v.y >> 4 & low);
            to[1] = make_uint4(v.z & low, v.z >> 4 & low, v.w & low, v.w >> 4 & low);
        }
#pragma unroll
        for (int n = 0; n < XS; n++) { // 16 inputs each
            const int e = n * 2 * W + id;
            if (e < M * CX) *reinterpret_cast<uint4*>(sx + e / CX * STRIDE + e % CX * 16) = nx[n];
        }
        const bool whole = (k0 + STAGE) % 256 == 0; // this ends a group
        if (whole && id < W) {
            const unsigned int v = i0 + id < count ? scales[(long)(i0 + id) * groups + (k0 >> 8)] : 0;
            scale[id] = half_at(v);
            offset[id] = half_at(v >> 16);
        }
        if (whole && id < M) sum[id] = m0 + id < rows ? (float)sums[(long)(m0 + id) * groups + (k0 >> 8)] : 0.f;
        if (k0 + STAGE < cols) fetch(k0 + STAGE);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < STAGE; k += 32) {
            unsigned int a[4];
            load4(a, w0 + (warp * 16 + (lane & 15)) * STRIDE + k + (lane >> 4) * 16);
#pragma unroll
            for (int j = 0; j < M / 8; j += 2) {
                unsigned int b[4];
                load4(b, x0 + ((j + (lane >> 4)) * 8 + (lane & 7)) * STRIDE + k + (lane >> 3 & 1) * 16);
                mma(c[j], a, b[0], b[1]);
                mma(c[j + 1], a, b[2], b[3]);
            }
        }
        if (whole) {
#pragma unroll
            for (int j = 0; j < M / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int i = warp * 16 + r + (e >> 1) * 8, m = j * 8 + 2 * t + (e & 1);
                    acc[j][e] = fmaf(fmaf(offset[i], sum[m], (float)c[j][e]), scale[i], acc[j][e]);
                    c[j][e] = 0;
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < M / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = i0 + warp * 16 + r + (e >> 1) * 8, m = m0 + j * 8 + 2 * t + (e & 1);
            if (i < count && m < rows) y[(long)m * count + i] = acc[j][e] * qscale[m];
        }
}

extern "C" {
__global__ void __launch_bounds__(128) muse_mul_rows(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales,
                                                   const unsigned int* __restrict__ q, const float* __restrict__ qscale,
                                                   const int* __restrict__ sums, float* __restrict__ y, int count, int cols, int rows) {
    mul_rows<64, 64, 256>(codes, scales, q, qscale, sums, y, count, cols, rows);
}

// For a few rows: they take no longer than one, which is as long as it takes to read the weights.
__global__ void __launch_bounds__(128) muse_mul_few(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales,
                                                   const unsigned int* __restrict__ q, const float* __restrict__ qscale,
                                                   const int* __restrict__ sums, float* __restrict__ y, int count, int cols, int rows) {
    mul_rows<64, 16, 256>(codes, scales, q, qscale, sums, y, count, cols, rows);
}

// The same with x as it is, and the weights rounded to bf16, as the reference has them.
__global__ void muse_mul_exact(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales, const float* __restrict__ x,
                               float* __restrict__ y, int count, int cols) {
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = blockIdx.y;
    if (i >= count) return;
    const int groups = cols >> 8;
    codes += (long)i * (cols >> 3) + lane;
    scales += (long)i * groups;
    x += (long)row * cols + lane * 8;
    float sum = 0.f;
    for (int g = 0; g < groups; g++) {
        const unsigned int w = codes[g * GROUP_WORDS];
        const float scale = half_at(scales[g]), offset = half_at(scales[g] >> 16);
        for (int j = 0; j < 8; j++) {
            const unsigned int b = __float_as_uint(((float)(w >> 4 * j & 15u) + offset) * scale);
            sum = fmaf(__uint_as_float((b + 0x7fffu + (b >> 16 & 1u)) & 0xffff0000u), x[g * 256 + j], sum);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) y[(long)row * count + i] = sum;
}

// pairs is [rows][2][n]: y = silu(first) * second.
__global__ void muse_glu(const float* __restrict__ pairs, float* __restrict__ y, int n, int rows) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)n * rows) return;
    const long at = i / n * 2 * n + i % n;
    const float v = pairs[at];
    y[i] = v / (1.f + expf(-v)) * pairs[at + n];
}

// in is what the attention's matrix makes for a row: queries of every head, their gates if there are any, then keys and values. A block of
// dim threads takes one head of blockIdx.y's token: it norms and turns a query in place, or a key on its way to the cache, with its value.
// The norms' weights may be none. forks is for the tokens of a fork (stage_path), or none.
__global__ void muse_heads(float* in, void* keys, void* values, const int* __restrict__ table, const float* __restrict__ freq,
                           const float* __restrict__ wq, const float* __restrict__ wk, int heads, int gates, int kv, int dim, int pos, float eps,
                           float scale, int turns, int half, const unsigned int* __restrict__ forks) {
    __shared__ float shared[MAX_DIM];
    const int id = threadIdx.x, h = blockIdx.x, row = blockIdx.y, n = dim >> 1, cell = pos + row;
    pos += forks ? __popc(forks[row]) - 1 : row;
    in += (long)row * (heads + gates + 2 * kv) * dim;
    float* x = in + (h < heads ? h : gates + h) * dim; // the gates are between the queries and the keys
    shared[id] = x[id];
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < dim; i++) sum = fmaf(shared[i], shared[i], sum);
    const float k = (h < heads ? scale : 1.f) / sqrtf(sum / (float)dim + eps);
    const float* w = h < heads ? wq : wk;
    if (w) {
        __syncthreads();
        shared[id] *= w[id];
        __syncthreads();
    }
    float v = shared[id];
    if (turns) {
        float s, c;
        sincosf((float)pos * freq[id % n], &s, &c);
        const float other = shared[id < n ? id + n : id - n];
        v = id < n ? v * c - other * s : v * c + other * s;
    }
    v *= k;
    if (h < heads) {
        x[id] = v;
        return;
    }
    const long at = ((long)table[cell >> 6] * PAGE + (cell & 63)) * kv * dim + (h - heads) * dim + id;
    cache(keys, at, v, half);
    cache(values, at, in[(gates + h + kv) * dim + id], half);
}

// What tokens find in the cache, on the f16 tensor cores of an Ampere card or a newer one. A block takes STRETCH pages of the cache
// (blockIdx.x, from page first on, a multiple of STRETCH), 4 tokens (blockIdx.y) and one head of keys (blockIdx.z) with the queries that
// share it, a token a warp. It goes page by page, and keeps for each query the highest score so far, and by that the sum of the weights
// and the weighted sum of the values, which go to ends[stretch][row][head] and parts[stretch][row][head]. A page that a token must not
// see changes nothing, so its bits don't depend on the batch. It sees none before token low, and with ahead set those of the batch after it.
// in has stride values a row, the queries first.
// Grid: (stretches, ceil(rows / 4), kv), 128 threads.
#define STRETCH 16
#define QUERIES 64                // of 4 tokens
#define HALVES (MAX_DIM + 8)      // a staged row, with padding that spreads the loads over the banks
#define LOWEST (-3.402823466e+38f) // finite, as what is taken from itself must give 0

__device__ __forceinline__ void load4_turned(unsigned int (&r)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

__device__ __forceinline__ void mma_half(float (&c)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int two_halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned int*>(&h);
}

// The keys or values of one page and head, zeros where there is nothing yet: only the first count tokens of the page are there.
__device__ __forceinline__ void stage_page(__half* to, const __half* from, int kv, int dim, int count, int id) {
#pragma unroll
    for (int n = id; n < PAGE * MAX_DIM / 8; n += 128) {
        const int s = n / (MAX_DIM / 8), d = n % (MAX_DIM / 8) * 8;
        if (d >= dim) continue;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (s < count) v = *reinterpret_cast<const uint4*>(from + (long)s * kv * dim + d);
        *reinterpret_cast<uint4*>(to + s * HALVES + d) = v;
    }
}

} // extern "C"

// Where the tokens of a fork are: row t of a batch is in the cell of pos + t, and in forks[t] are the rows on its path, itself the last,
// a bit for each. So its place is pos + the count of those before it, and there it gets the bits that it has when its path is the batch.
__device__ __forceinline__ void stage_path(__half* to, const __half* from, const int* table, int kv, int dim, int start, int pos,
                                           unsigned int path, int id) {
#pragma unroll
    for (int n = id; n < PAGE * MAX_DIM / 8; n += 128) {
        const int s = n / (MAX_DIM / 8), d = n % (MAX_DIM / 8) * 8;
        if (d >= dim) continue;
        uint4 v = make_uint4(0, 0, 0, 0);
        int cell = start + s;
        if (cell - pos < __popc(path)) {
            if (cell >= pos) {
                unsigned int rest = path;
                for (int skip = cell - pos; skip > 0; skip--) rest &= rest - 1;
                cell = pos + __ffs(rest) - 1;
            }
            v = *reinterpret_cast<const uint4*>(from + ((long)table[cell >> 6] * PAGE + (cell & 63)) * kv * dim + d);
        }
        *reinterpret_cast<uint4*>(to + s * HALVES + d) = v;
    }
}

template <bool FORKED>
__device__ __forceinline__ void attend(const float* __restrict__ in, const __half* __restrict__ keys, const __half* __restrict__ values,
                                       const int* __restrict__ table, float* __restrict__ parts, float2* __restrict__ ends, int heads,
                                       int kv, int dim, int stride, int pos, int rows, int first, int window, int low, int ahead,
                                       float scale, const unsigned int* __restrict__ forks) {
    __shared__ __align__(16) __half sq[QUERIES * HALVES], sc[PAGE * HALVES];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, r = lane >> 2, t = lane & 3, group = heads / kv;
    const int row0 = blockIdx.y * 4, row = row0 + warp;
    const bool real = row < rows;
    const unsigned int fork = FORKED && real ? forks[row] : 0;
    const int now = pos + (FORKED && real ? __popc(fork) - 1 : row), there = pos + rows, last = ahead ? there - 1 : now;
#pragma unroll
    for (int n = id; n < QUERIES * MAX_DIM / 4; n += 128) {
        const int q = n / (MAX_DIM / 4), d = n % (MAX_DIM / 4) * 4, m = row0 + q / MAX_GROUP, h = q % MAX_GROUP;
        if (d >= dim) continue;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (m < rows && h < group) v = *reinterpret_cast<const float4*>(in + (long)m * stride + (blockIdx.z * group + h) * dim + d);
        *reinterpret_cast<uint2*>(sq + q * HALVES + d) = make_uint2(two_halves(v.x, v.y), two_halves(v.z, v.w));
    }
    float most[2] = {LOWEST, LOWEST}, total[2] = {0.f, 0.f}, sum[MAX_DIM / 8][4]; // of rows r and r + 8
#pragma unroll
    for (int j = 0; j < MAX_DIM / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) sum[j][e] = 0.f;
    const unsigned int q0 = shared_at(sq + (warp * MAX_GROUP + (lane & 15)) * HALVES + (lane >> 4) * 8);
    const unsigned int k0 = shared_at(sc + ((lane >> 4) * 8 + (lane & 7)) * HALVES + (lane >> 3 & 1) * 8);
    const unsigned int v0 = shared_at(sc + (lane & 15) * HALVES + (lane >> 4) * 8);
    int from = first + blockIdx.x * STRETCH;
    const int to = min(from + STRETCH, (((ahead ? rows : min(row0 + 4, rows)) - 1 + pos) >> 6) + 1);
    if (window) from = max(from, max(0, pos + (FORKED ? 0 : row0) - window + 1) >> 6);
    for (int page = from; page < to; page++) {
        const long at = (long)table[page] * PAGE * kv * dim + blockIdx.z * dim;
        const int start = page * PAGE;
        // From pos on every token has a path of its own, and so its own page: a warp at a time.
        const int turns = FORKED && start + PAGE > pos ? 4 : 1;
        for (int turn = 0; turn < turns; turn++) {
            const bool mine = real && (turns == 1 || turn == warp);
            const unsigned int path = turns > 1 && row0 + turn < rows ? forks[row0 + turn] : 0;
            __syncthreads();
            if (turns > 1)
                stage_path(sc, keys + blockIdx.z * dim, table, kv, dim, start, pos, path, id);
            else
                stage_page(sc, keys + at, kv, dim, there - start, id);
            __syncthreads();
            float c[PAGE / 8][4];
#pragma unroll
            for (int j = 0; j < PAGE / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) c[j][e] = 0.f;
            if (mine) {
#pragma unroll
                for (int k = 0; k < MAX_DIM; k += 16) {
                    if (k >= dim) break;
                    unsigned int a[4], b[4];
                    load4(a, q0 + k * 2);
#pragma unroll
                    for (int j = 0; j < PAGE / 8; j += 2) {
                        load4(b, k0 + (j * 8 * HALVES + k) * 2);
                        mma_half(c[j], a, b[0], b[1]);
                        mma_half(c[j + 1], a, b[2], b[3]);
                    }
                }
            }
            __syncthreads();
            if (turns > 1)
                stage_path(sc, values + blockIdx.z * dim, table, kv, dim, start, pos, path, id);
            else
                stage_page(sc, values + at, kv, dim, there - start, id);
            __syncthreads();
            if (!mine) continue;
            float high[2] = {most[0], most[1]};
#pragma unroll
            for (int j = 0; j < PAGE / 8; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int key = start + j * 8 + 2 * t + (e & 1);
                    c[j][e] = key <= last && key >= low && (window == 0 || key > now - window) ? c[j][e] * scale : NOTHING;
                    high[e >> 1] = fmaxf(high[e >> 1], c[j][e]);
                }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                high[i] = fmaxf(high[i], __shfl_xor_sync(0xffffffffu, high[i], 1));
                high[i] = fmaxf(high[i], __shfl_xor_sync(0xffffffffu, high[i], 2));
                const float fade = expf(most[i] - high[i]);
                most[i] = high[i];
                total[i] *= fade;
#pragma unroll
                for (int j = 0; j < MAX_DIM / 8; j++) sum[j][2 * i] *= fade, sum[j][2 * i + 1] *= fade;
                float add = 0.f;
#pragma unroll
                for (int j = 0; j < PAGE / 8; j++)
#pragma unroll
                    for (int e = 2 * i; e < 2 * i + 2; e++) add += c[j][e] = expf(c[j][e] - high[i]);
                add += __shfl_xor_sync(0xffffffffu, add, 1);
                add += __shfl_xor_sync(0xffffffffu, add, 2);
                total[i] += add;
            }
#pragma unroll
            for (int k = 0; k < PAGE; k += 16) { // the scores lie in the threads just as the weights must
                const int j = k / 8;
                const unsigned int a[4] = {two_halves(c[j][0], c[j][1]), two_halves(c[j][2], c[j][3]), two_halves(c[j + 1][0], c[j + 1][1]),
                                           two_halves(c[j + 1][2], c[j + 1][3])};
#pragma unroll
                for (int d = 0; d < MAX_DIM / 8; d += 2) {
                    if (d * 8 >= dim) break;
                    unsigned int b[4];
                    load4_turned(b, v0 + (k * HALVES + d * 8) * 2);
                    mma_half(sum[d], a, b[0], b[1]);
                    mma_half(sum[d + 1], a, b[2], b[3]);
                }
            }
        }
    }
    if (!real) return;
    const long out = ((long)blockIdx.x * rows + row) * heads + blockIdx.z * group + r;
#pragma unroll
    for (int i = 0; i < 2; i++) {
        if (r + 8 * i >= group) continue;
        if (t == 0) ends[out + 8 * i] = make_float2(most[i], total[i]);
#pragma unroll
        for (int j = 0; j < MAX_DIM / 8; j++) {
            if (j * 8 >= dim) break;
            *reinterpret_cast<float2*>(parts + (out + 8 * i) * dim + j * 8 + 2 * t) = make_float2(sum[j][2 * i], sum[j][2 * i + 1]);
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(128) muse_attend(const float* __restrict__ in, const __half* __restrict__ keys,
                                                   const __half* __restrict__ values, const int* __restrict__ table,
                                                   float* __restrict__ parts, float2* __restrict__ ends, int heads, int kv, int dim,
                                                   int stride, int pos, int rows, int first, int window, int low, int ahead, float scale) {
    attend<false>(in, keys, values, table, parts, ends, heads, kv, dim, stride, pos, rows, first, window, low, ahead, scale, nullptr);
}

// The same for the tokens of a fork.
__global__ void __launch_bounds__(128) muse_attend_forks(const float* __restrict__ in, const __half* __restrict__ keys,
                                                         const __half* __restrict__ values, const int* __restrict__ table,
                                                         float* __restrict__ parts, float2* __restrict__ ends, int heads, int kv, int dim,
                                                         int stride, int pos, int rows, int first, int window, int low, int ahead,
                                                         float scale, const unsigned int* __restrict__ forks) {
    attend<true>(in, keys, values, table, parts, ends, heads, kv, dim, stride, pos, rows, first, window, low, ahead, scale, forks);
}

// Moves what a layer keeps of the rows in kept, a bit for each, together: the first to the cell of pos, and so on. A thread has a word of all.
__global__ void muse_keep(unsigned int* keys, unsigned int* values, const int* __restrict__ table, int words, int pos, unsigned int kept) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    for (int to = pos; kept; kept &= kept - 1, to++) {
        const int from = pos + __ffs(kept) - 1;
        if (from == to) continue;
        const long a = ((long)table[from >> 6] * PAGE + (from & 63)) * words + i, b = ((long)table[to >> 6] * PAGE + (to & 63)) * words + i;
        keys[b] = keys[a];
        values[b] = values[a];
    }
}

// The stretches together, times the sigmoid of the gate if in is there, with stride values a row.
__global__ void muse_join(const float* __restrict__ parts, const float2* __restrict__ ends, const float* __restrict__ in, float* __restrict__ y,
                          int stretches, int heads, int dim, int stride, int rows) {
    const int n = heads * dim;
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x, all = (long)n * rows;
    if (i >= all) return;
    float most = LOWEST, total = 0.f, sum = 0.f;
    for (int s = 0; s < stretches; s++) most = fmaxf(most, ends[s * (all / dim) + i / dim].x);
    for (int s = 0; s < stretches; s++) {
        const float2 end = ends[s * (all / dim) + i / dim];
        const float by = expf(end.x - most);
        total = fmaf(end.y, by, total);
        sum = fmaf(parts[s * all + i], by, sum);
    }
    y[i] = sum / total / (in ? 1.f + expf(-in[i / n * stride + n + i % n]) : 1.f);
}

// The next three do the same in f32, with a cache in f32, to compare with the CPU. A block takes one page of keys (blockIdx.x, from page
// first on), with the queries that share them (blockIdx.z) of one token (blockIdx.y). scores is [rows][heads][pages * 64], and what a
// token must not see gets -inf.
__global__ void muse_scores(const float* __restrict__ in, const float* __restrict__ keys, const int* __restrict__ table, float* __restrict__ scores,
                            int heads, int kv, int dim, int pos, int first, int window, float scale) {
    __shared__ float key[PAGE * MAX_DIM], query[MAX_GROUP * MAX_DIM];
    const int id = threadIdx.x, group = heads / kv, page = first + blockIdx.x, n = gridDim.x * PAGE;
    const long row = blockIdx.y, from = (long)table[page] * PAGE * kv * dim + blockIdx.z * dim;
    pos += blockIdx.y;
    for (int i = id; i < PAGE * dim; i += 256) key[i] = keys[from + (long)(i / dim) * kv * dim + i % dim];
    const float* q = in + row * 2 * (heads + kv) * dim + blockIdx.z * group * dim;
    for (int i = id; i < group * dim; i += 256) query[i] = q[i];
    __syncthreads();
    for (int i = id; i < group * PAGE; i += 256) {
        const int h = i / PAGE, s = i % PAGE, at = page * PAGE + s;
        float sum = NOTHING;
        if (at <= pos && (window == 0 || at > pos - window)) {
            sum = 0.f;
            for (int j = 0; j < dim; j++) sum = fmaf(query[h * dim + j], key[s * dim + j], sum);
            sum *= scale;
        }
        scores[(row * heads + blockIdx.z * group + h) * n + blockIdx.x * PAGE + s] = sum;
    }
}

// One block for every n scores. The first is of a token whose position is a multiple of 256, so a thread adds up the same ones in any batch.
__global__ void muse_softmax(float* scores, int n) {
    __shared__ float shared[8];
    const int id = threadIdx.x;
    scores += (long)blockIdx.x * n;
    float most = NOTHING, sum = 0.f;
    for (int i = id; i < n; i += 256) most = fmaxf(most, scores[i]);
    most = block_max(most, shared, id);
    for (int i = id; i < n; i += 256) sum += scores[i] = expf(scores[i] - most);
    sum = 1.f / block_sum(sum, shared, id);
    for (int i = id; i < n; i += 256) scores[i] *= sum;
}

// y[row][head] is the weighted sum of the values, times the sigmoid of the gate. A block of dim threads takes one head (blockIdx.x) of
// one token (blockIdx.y).
__global__ void muse_gather(const float* __restrict__ weights, const float* __restrict__ values, const int* __restrict__ table,
                            const float* __restrict__ in, float* __restrict__ y, int heads, int kv, int dim, int pos, int first, int window, int pages) {
    const int id = threadIdx.x, h = blockIdx.x;
    const long row = blockIdx.y;
    pos += blockIdx.y;
    weights += (row * heads + h) * pages * PAGE;
    values += h / (heads / kv) * dim + id;
    float sum = 0.f;
    for (int key = max(first * PAGE, window ? pos - window + 1 : 0); key <= pos; key++) {
        const int page = key >> 6;
        sum = fmaf(weights[key - first * PAGE], values[((long)table[page] * PAGE + (key & 63)) * kv * dim], sum);
    }
    y[(row * heads + h) * dim + id] = sum / (1.f + expf(-in[(row * 2 * (heads + kv) + heads + h) * dim + id]));
}

// Logits, bent so that none passes cap.
__global__ void muse_cap(float* x, int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * scale / cap);
}
}
