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

__device__ __forceinline__ float cached(const void* p, long i, int half) {
    return half ? __half2float(static_cast<const __half*>(p)[i]) : static_cast<const float*>(p)[i];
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

// y[row][i] = row i of the weights times a quantized x. A warp takes one i, and blockIdx.y is the row. Each group's sum is a whole
// number, and then they are added up in order, as muse_mul_rows does it.
__global__ void muse_mul(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales, const int2* __restrict__ q,
                         const float* __restrict__ qscale, const int* __restrict__ sums, float* __restrict__ y, int count, int cols) {
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), row = blockIdx.y;
    if (i >= count) return;
    const int groups = cols >> 8;
    codes += (long)i * (cols >> 3) + lane;
    scales += (long)i * groups;
    q += (long)row * (cols >> 3) + lane;
    sums += (long)row * groups;
    float sum = 0.f;
    for (int g = 0; g < groups; g++) {
        const unsigned int w = codes[g * GROUP_WORDS];
        const int2 v = q[g * GROUP_WORDS];
        const int dot = warp_sum_int(__dp4a((int)(w >> 4 & 0x0f0f0f0fu), v.y, __dp4a((int)(w & 0x0f0f0f0fu), v.x, 0)));
        sum = fmaf(fmaf(half_at(scales[g] >> 16), (float)sums[g], (float)dot), half_at(scales[g]), sum);
    }
    if (lane == 0) y[(long)row * count + i] = sum * qscale[row];
}

// muse_mul for many rows, on the int8 tensor cores of an Ampere card or a newer one: the same whole sums, folded a group at a time. A
// block takes 64 rows of the weights by 64 of x, a warp 16 by 64. Both sides are staged 128 columns at a time as bytes in the order that
// q has. Grid: (ceil(count / 64), ceil(rows / 64)), 128 threads.
#define TILE 64
#define STAGE 128
#define STRIDE (STAGE + 16) // spreads the loads over the banks

__device__ __forceinline__ unsigned int shared_at(const void* p) { return static_cast<unsigned int>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void load4(unsigned int (&r)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

__device__ __forceinline__ void mma(int (&c)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) muse_mul_rows(const unsigned int* __restrict__ codes, const unsigned int* __restrict__ scales,
                                                   const unsigned int* __restrict__ q, const float* __restrict__ qscale,
                                                   const int* __restrict__ sums, float* __restrict__ y, int count, int cols, int rows) {
    __shared__ __align__(16) unsigned char sw[TILE * STRIDE], sx[TILE * STRIDE];
    __shared__ float scale[TILE], offset[TILE], sum[TILE];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, r = lane >> 2, t = lane & 3;
    const int i0 = blockIdx.x * TILE, m0 = blockIdx.y * TILE, groups = cols >> 8;
    const unsigned int w0 = shared_at(sw), x0 = shared_at(sx);
    int c[TILE / 8][4];
    float acc[TILE / 8][4];
#pragma unroll
    for (int j = 0; j < TILE / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) c[j][e] = 0, acc[j][e] = 0.f;
    for (int k0 = 0; k0 < cols; k0 += STAGE) {
#pragma unroll
        for (int n = id; n < TILE * 4; n += 128) { // 32 codes each
            const int i = n >> 2, at = n & 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (i0 + i < count) v = *reinterpret_cast<const uint4*>(codes + (long)(i0 + i) * (cols >> 3) + (k0 >> 3) + at * 4);
            uint4* to = reinterpret_cast<uint4*>(sw + i * STRIDE + at * 32);
            const unsigned int low = 0x0f0f0f0fu;
            to[0] = make_uint4(v.x & low, v.x >> 4 & low, v.y & low, v.y >> 4 & low);
            to[1] = make_uint4(v.z & low, v.z >> 4 & low, v.w & low, v.w >> 4 & low);
        }
#pragma unroll
        for (int n = id; n < TILE * 8; n += 128) { // 16 inputs each
            const int m = n >> 3, at = n & 7;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + m < rows) v = *reinterpret_cast<const uint4*>(q + (long)(m0 + m) * (cols >> 2) + (k0 >> 2) + at * 4);
            *reinterpret_cast<uint4*>(sx + m * STRIDE + at * 16) = v;
        }
        const bool whole = k0 & STAGE; // this ends a group
        if (whole && id < TILE) {
            const int g = k0 >> 8;
            const unsigned int v = i0 + id < count ? scales[(long)(i0 + id) * groups + g] : 0;
            scale[id] = half_at(v);
            offset[id] = half_at(v >> 16);
            sum[id] = m0 + id < rows ? (float)sums[(long)(m0 + id) * groups + g] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < STAGE; k += 32) {
            unsigned int a[4];
            load4(a, w0 + (warp * 16 + (lane & 15)) * STRIDE + k + (lane >> 4) * 16);
#pragma unroll
            for (int j = 0; j < TILE / 8; j += 2) {
                unsigned int b[4];
                load4(b, x0 + ((j + (lane >> 4)) * 8 + (lane & 7)) * STRIDE + k + (lane >> 3 & 1) * 16);
                mma(c[j], a, b[0], b[1]);
                mma(c[j + 1], a, b[2], b[3]);
            }
        }
        if (whole) {
#pragma unroll
            for (int j = 0; j < TILE / 8; j++)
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
    for (int j = 0; j < TILE / 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int i = i0 + warp * 16 + r + (e >> 1) * 8, m = m0 + j * 8 + 2 * t + (e & 1);
            if (i < count && m < rows) y[(long)m * count + i] = acc[j][e] * qscale[m];
        }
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

// in is what the attention's matrix makes for a row: queries and gates of every head, then keys and values. A block of dim threads
// takes one head of blockIdx.y's token: it norms and turns a query in place, or a key on its way to the cache, with its value.
__global__ void muse_heads(float* in, void* keys, void* values, const int* __restrict__ table, const float* __restrict__ freq, int heads, int kv,
                           int dim, int pos, float eps, float scale, int turns, int half) {
    __shared__ float shared[MAX_DIM];
    const int id = threadIdx.x, h = blockIdx.x, row = blockIdx.y, n = dim >> 1;
    pos += row;
    in += (long)row * 2 * (heads + kv) * dim;
    float* x = in + (h < heads ? h : heads + h) * dim; // the gates are between the queries and the keys
    shared[id] = x[id];
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < dim; i++) sum = fmaf(shared[i], shared[i], sum);
    const float k = (h < heads ? scale : 1.f) / sqrtf(sum / (float)dim + eps);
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
    const long at = ((long)table[pos >> 6] * PAGE + (pos & 63)) * kv * dim + (h - heads) * dim + id;
    cache(keys, at, v, half);
    cache(values, at, in[(2 * heads + h - heads + kv) * dim + id], half);
}

// A block takes one page of keys (blockIdx.x, from page first on), with the queries that share them (blockIdx.z) of one token
// (blockIdx.y). scores is [rows][heads][pages * 64], and what a token must not see gets -inf.
__global__ void muse_scores(const float* __restrict__ in, const void* __restrict__ keys, const int* __restrict__ table, float* __restrict__ scores,
                            int heads, int kv, int dim, int pos, int first, int window, float scale, int half) {
    __shared__ float key[PAGE * MAX_DIM], query[MAX_GROUP * MAX_DIM];
    const int id = threadIdx.x, group = heads / kv, page = first + blockIdx.x, n = gridDim.x * PAGE;
    const long row = blockIdx.y, from = (long)table[page] * PAGE * kv * dim + blockIdx.z * dim;
    pos += blockIdx.y;
    for (int i = id; i < PAGE * dim; i += 256) key[i] = cached(keys, from + (long)(i / dim) * kv * dim + i % dim, half);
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

// parts[split][row][head] is the weighted sum of the values in a split's pages (blockIdx.x), of each pages. A page
// has a sum of its own, and these are added in order, here or in muse_gate: so it makes no difference how many pages a split has.
__global__ void muse_gather(const float* __restrict__ weights, const void* __restrict__ values, const int* __restrict__ table, float* __restrict__ parts,
                            int heads, int kv, int dim, int pos, int first, int window, int each, int pages, int half) {
    const int id = threadIdx.x, group = heads / kv, n = pages * PAGE, count = (group * dim + 255) / 256, d = id % dim;
    const long row = blockIdx.y, head = row * heads + blockIdx.z * group;
    pos += blockIdx.y;
    float sum[MAX_GROUP * MAX_DIM / 256] = {0.f};
    const int from = blockIdx.x * each, to = min(from + each, pages);
    for (int page = from; page < to; page++) {
        const long at = (long)table[first + page] * PAGE * kv * dim + blockIdx.z * dim + d;
        float part[MAX_GROUP * MAX_DIM / 256] = {0.f};
        for (int s = 0; s < PAGE; s++) {
            const int key = (first + page) * PAGE + s;
            if (key > pos || window != 0 && key <= pos - window) continue; // what is there may not even be a number
            const float v = cached(values, at + (long)s * kv * dim, half);
            for (int k = 0; k < count; k++) {
                const int h = (id + k * 256) / dim;
                if (h < group) part[k] = fmaf(weights[(head + h) * n + page * PAGE + s], v, part[k]);
            }
        }
        for (int k = 0; k < count; k++) sum[k] += part[k];
    }
    parts += ((long)blockIdx.x * gridDim.y * heads + head) * dim;
    for (int k = 0; k < count; k++)
        if (id + k * 256 < group * dim) parts[id + k * 256] = sum[k];
}

// The splits together, times the sigmoid of the gate.
__global__ void muse_gate(const float* __restrict__ parts, const float* __restrict__ in, float* __restrict__ y, int splits, int heads, int kv, int dim,
                          int rows) {
    const int n = heads * dim;
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x, all = (long)n * rows;
    if (i >= all) return;
    float sum = 0.f;
    for (int s = 0; s < splits; s++) sum += parts[s * all + i];
    y[i] = sum / (1.f + expf(-in[i / n * 2 * (heads + kv) * dim + n + i % n]));
}

// Logits, bent so that none passes cap.
__global__ void muse_cap(float* x, int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] * scale / cap);
}
}
