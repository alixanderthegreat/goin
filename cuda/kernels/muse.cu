// Muse Glimmer's layers, for any number of tokens ("rows") at once.
//
// Weights are Meta's int4 as they are stored: a byte holds two codes, the first in its low half, and every 256 of a row share a scale
// and an offset, both f16, here side by side in one word: a weight is (code + offset) * scale. Keys and values are kept in pages of 64
// tokens, [page][64][heads * dim], in f16 or, to compare with the CPU, f32.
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

// y[row][i] = row i of the weights times a quantized x. A warp takes one i, and blockIdx.y is the row.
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
        const int dot = __dp4a((int)(w >> 4 & 0x0f0f0f0fu), v.y, __dp4a((int)(w & 0x0f0f0f0fu), v.x, 0));
        sum = fmaf((float)dot, half_at(scales[g]), sum);
    }
    for (int g = lane; g < groups; g += 32) sum = fmaf(half_at(scales[g]) * half_at(scales[g] >> 16), (float)sums[g], sum);
    sum = warp_sum(sum);
    if (lane == 0) y[(long)row * count + i] = sum * qscale[row];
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

// One block for every n scores.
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

// parts[split][row][head] is the weighted sum of the values in a split's pages (blockIdx.x), of each pages.
__global__ void muse_gather(const float* __restrict__ weights, const void* __restrict__ values, const int* __restrict__ table, float* __restrict__ parts,
                            int heads, int kv, int dim, int pos, int first, int window, int each, int pages, int half) {
    const int id = threadIdx.x, group = heads / kv, n = pages * PAGE, count = (group * dim + 255) / 256, d = id % dim;
    const long row = blockIdx.y, head = row * heads + blockIdx.z * group;
    pos += blockIdx.y;
    float sum[MAX_GROUP * MAX_DIM / 256] = {0.f};
    const int from = blockIdx.x * each, to = min(from + each, pages);
    for (int page = from; page < to; page++) {
        const long at = (long)table[first + page] * PAGE * kv * dim + blockIdx.z * dim + d;
        for (int s = 0; s < PAGE; s++) {
            const int key = (first + page) * PAGE + s;
            if (key > pos || window != 0 && key <= pos - window) continue; // what is there may not even be a number
            const float v = cached(values, at + (long)s * kv * dim, half);
            for (int k = 0; k < count; k++) {
                const int h = (id + k * 256) / dim;
                if (h < group) sum[k] = fmaf(weights[(head + h) * n + page * PAGE + s], v, sum[k]);
            }
        }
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
