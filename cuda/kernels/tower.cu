// Muse Glimmer's picture tower on the tensor cores. Everything between two kernels is f16, but for the sum that the layers add to, and
// queries, keys and values before they are turned. Every product adds up in f32. What a patch gets doesn't depend on how many there are.
//
// tower.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

__device__ __forceinline__ unsigned int shared_at(const void* p) { return static_cast<unsigned int>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void load4(unsigned int (&r)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

// The same with rows for columns.
__device__ __forceinline__ void turn4(unsigned int (&r)[4], unsigned int at) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

__device__ __forceinline__ void mma(float (&c)[4], const unsigned int (&a)[4], unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned int*>(&h);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int b = 1; b <= 2; b <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, b));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int b = 1; b <= 2; b <<= 1) v += __shfl_xor_sync(0xffffffffu, v, b);
    return v;
}

__device__ __forceinline__ float gelu(float v) { return 0.5f * v * erfcf(-0.70710678118654752f * v); }

// y[m][n] = row n of the weights times row m of x, plus bias[n]. how: 0 sets y, 1 adds to it, 2 sets it to the GELU as f16. A block makes
// 128 by 128 of y, a warp 32 by 64. It works on STAGE columns, whole cache lines of both sides, while the next are on their way.
// cols is a multiple of 8. Grid: (ceil(count / 128), ceil(rows / 128)), 256 threads.
#define STAGE 64
#define STRIDE (STAGE + 8) // spreads the loads over the banks
#define SIDE 128

extern "C" {

__global__ void __launch_bounds__(256) tower_mul(const __half* __restrict__ w, const __half* __restrict__ x, const float* __restrict__ bias, void* y,
                                                 int count, int cols, int rows, int how) {
    constexpr int EACH = SIDE * STAGE / 8 / 256; // eights of a side that a thread loads
    __shared__ __align__(16) __half sw[SIDE * STRIDE], sx[SIDE * STRIDE];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * SIDE, m0 = blockIdx.y * SIDE, wn = (warp & 3) * 32, wm = (warp >> 2) * 64;
    const unsigned int w0 = shared_at(sw), x0 = shared_at(sx);
    float c[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    uint4 nw[EACH], nx[EACH];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < EACH; i++) {
            const int e = i * 256 + id, at = e / 8, k = k0 + e % 8 * 8;
            nw[i] = nx[i] = make_uint4(0, 0, 0, 0);
            if (n0 + at < count && k < cols) nw[i] = *reinterpret_cast<const uint4*>(w + (long)(n0 + at) * cols + k);
            if (m0 + at < rows && k < cols) nx[i] = *reinterpret_cast<const uint4*>(x + (long)(m0 + at) * cols + k);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += STAGE) {
#pragma unroll
        for (int i = 0; i < EACH; i++) {
            const int e = i * 256 + id, to = e / 8 * STRIDE + e % 8 * 8;
            *reinterpret_cast<uint4*>(sw + to) = nw[i];
            *reinterpret_cast<uint4*>(sx + to) = nx[i];
        }
        if (k0 + STAGE < cols) fetch(k0 + STAGE);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < STAGE; k += 16) {
            unsigned int b[2][4];
#pragma unroll
            for (int j = 0; j < 2; j++) load4(b[j], w0 + ((wn + (2 * j + (lane >> 4)) * 8 + (lane & 7)) * STRIDE + k + (lane >> 3 & 1) * 8) * 2);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned int a[4];
                load4(a, x0 + ((wm + i * 16 + (lane & 15)) * STRIDE + k + (lane >> 4) * 8) * 2);
#pragma unroll
                for (int j = 0; j < 4; j++) mma(c[i][j], a, b[j / 2][j % 2 * 2], b[j / 2][j % 2 * 2 + 1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e += 2) { // two neighbours of a row
                const int m = m0 + wm + i * 16 + g + e * 4, n = n0 + wn + j * 8 + 2 * t;
                if (m >= rows || n >= count) continue;
                const long at = (long)m * count + n;
                const float u = c[i][j][e] + bias[n], v = c[i][j][e + 1] + bias[n + 1];
                if (how == 2) {
                    *reinterpret_cast<unsigned int*>(static_cast<__half*>(y) + at) = halves(gelu(u), gelu(v));
                } else {
                    float2* to = reinterpret_cast<float2*>(static_cast<float*>(y) + at);
                    const float2 old = how == 1 ? *to : make_float2(0.f, 0.f);
                    *to = make_float2(old.x + u, old.y + v);
                }
            }
}

// A layer norm of rows of n values, as vision_norm, to f16.
__global__ void tower_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, __half* __restrict__ y, int n, float eps) {
    __shared__ float part[256];
    const int t = threadIdx.x;
    x += (long)blockIdx.x * n;
    y += (long)blockIdx.x * n;
    float mean = 0.f, scale = 1.f;
    for (int pass = 0; pass < 2; pass++) {
        float sum = 0.f;
        for (int i = t; i < n; i += 256) {
            const float d = x[i] - mean;
            sum += pass ? d * d : d;
        }
        part[t] = sum;
        __syncthreads();
        for (int o = 128; o > 0; o >>= 1) {
            if (t < o) part[t] += part[t + o];
            __syncthreads();
        }
        if (pass) scale = 1.f / sqrtf(part[0] / n + eps);
        else mean = part[0] / n;
        __syncthreads();
    }
    for (int i = t; i < n; i += 256) y[i] = __float2half_rn((x[i] - mean) * scale * w[i] + b[i]);
}

// x is [rows][heads][2 half] and y the same by heads first, in f16. With cs and sn, [rows][half], every head is turned as vision_rope does.
__global__ void tower_heads(const float* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn, __half* __restrict__ y, int heads,
                            int half, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * heads * half) return;
    const int d = i % half, h = i / half % heads, row = i / half / heads;
    x += ((long)row * heads + h) * 2 * half + d;
    y += ((long)h * rows + row) * 2 * half + d;
    float a = x[0], b = x[half];
    if (cs) {
        const float c = cs[(long)row * half + d], s = sn[(long)row * half + d], first = a;
        a = first * c - b * s;
        b = b * c + first * s;
    }
    y[0] = __float2half_rn(a);
    y[half] = __float2half_rn(b);
}

#define HEAD 96
#define KEYS 64
#define ACROSS (HEAD + 8)

// Every query looks at every key: y = softmax(scale * q k) v for heads of 96. q, k and v are [heads][stride][96] and y [n][heads][96], all f16. A
// block is 128 queries of a head, a warp 16. The softmax goes on from one tile of keys to the next: what is summed so far is scaled down when a
// larger score comes. Grid: (ceil(n / 128), heads), 256 threads.
__global__ void __launch_bounds__(256) tower_attend(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
                                                    __half* __restrict__ y, int heads, int stride, int n, float scale) {
    __shared__ __align__(16) __half sk[KEYS * ACROSS], sv[KEYS * ACROSS];
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31, g = lane >> 2, t = lane & 3, h = blockIdx.y;
    const int q0 = blockIdx.x * 128 + warp * 16;
    const unsigned int k0 = shared_at(sk), v0 = shared_at(sv);
    const long skip = (long)h * stride * HEAD;
    q += skip;
    k += skip;
    v += skip;
    unsigned int a[HEAD / 16][4];
#pragma unroll
    for (int d = 0; d < HEAD / 16; d++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int row = q0 + g + (e & 1) * 8;
            a[d][e] = row < n ? *reinterpret_cast<const unsigned int*>(q + (long)row * HEAD + d * 16 + (e >> 1) * 8 + 2 * t) : 0;
        }
    constexpr int EACH = KEYS * HEAD / 8 / 256; // eights a thread loads
    uint4 nk[EACH], nv[EACH];
    auto fetch = [&](int at) {
#pragma unroll
        for (int i = 0; i < EACH; i++) {
            const int e = i * 256 + id;
            nk[i] = nv[i] = make_uint4(0, 0, 0, 0);
            if (at + e / (HEAD / 8) < n) {
                nk[i] = reinterpret_cast<const uint4*>(k + (long)at * HEAD)[e];
                nv[i] = reinterpret_cast<const uint4*>(v + (long)at * HEAD)[e];
            }
        }
    };
    float most[2] = {-1e30f, -1e30f}, total[2] = {0.f, 0.f}, sum[HEAD / 8][4];
#pragma unroll
    for (int d = 0; d < HEAD / 8; d++)
#pragma unroll
        for (int e = 0; e < 4; e++) sum[d][e] = 0.f;
    fetch(0);
    for (int at = 0; at < n; at += KEYS) {
#pragma unroll
        for (int i = 0; i < EACH; i++) {
            const int e = i * 256 + id, to = e / (HEAD / 8) * ACROSS + e % (HEAD / 8) * 8;
            *reinterpret_cast<uint4*>(sk + to) = nk[i];
            *reinterpret_cast<uint4*>(sv + to) = nv[i];
        }
        if (at + KEYS < n) fetch(at + KEYS);
        __syncthreads();
        float s[KEYS / 8][4];
#pragma unroll
        for (int j = 0; j < KEYS / 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) s[j][e] = 0.f;
#pragma unroll
        for (int j = 0; j < KEYS / 8; j += 2)
#pragma unroll
            for (int d = 0; d < HEAD / 16; d++) {
                unsigned int b[4];
                load4(b, k0 + (((j + (lane >> 4)) * 8 + (lane & 7)) * ACROSS + d * 16 + (lane >> 3 & 1) * 8) * 2);
                mma(s[j], a[d], b[0], b[1]);
                mma(s[j + 1], a[d], b[2], b[3]);
            }
        float now[2] = {-1e30f, -1e30f};
#pragma unroll
        for (int j = 0; j < KEYS / 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                s[j][e] = at + j * 8 + 2 * t + (e & 1) < n ? s[j][e] * scale : -1e30f;
                now[e >> 1] = fmaxf(now[e >> 1], s[j][e]);
            }
        float shrink[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            now[r] = fmaxf(most[r], warp_max(now[r]));
            shrink[r] = __expf(most[r] - now[r]);
            most[r] = now[r];
        }
        float more[2] = {0.f, 0.f};
        unsigned int p[KEYS / 16][4];
#pragma unroll
        for (int j = 0; j < KEYS / 8; j++)
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const float x = __expf(s[j][2 * r] - now[r]), z = __expf(s[j][2 * r + 1] - now[r]);
                more[r] += x + z;
                p[j / 2][j % 2 * 2 + r] = halves(x, z);
            }
#pragma unroll
        for (int r = 0; r < 2; r++) total[r] = total[r] * shrink[r] + warp_sum(more[r]);
#pragma unroll
        for (int d = 0; d < HEAD / 8; d++)
#pragma unroll
            for (int e = 0; e < 4; e++) sum[d][e] *= shrink[e >> 1];
#pragma unroll
        for (int j = 0; j < KEYS / 16; j++)
#pragma unroll
            for (int d = 0; d < HEAD / 8; d += 2) {
                unsigned int b[4];
                turn4(b, v0 + ((j * 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * ACROSS + (d + (lane >> 4)) * 8) * 2);
                mma(sum[d], p[j], b[0], b[1]);
                mma(sum[d + 1], p[j], b[2], b[3]);
            }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        const int row = q0 + g + r * 8;
        if (row >= n) continue;
        const float k = 1.f / total[r];
        __half* to = y + ((long)row * heads + h) * HEAD + 2 * t;
#pragma unroll
        for (int d = 0; d < HEAD / 8; d++) *reinterpret_cast<unsigned int*>(to + d * 8) = halves(sum[d][2 * r] * k, sum[d][2 * r + 1] * k);
    }
}

}  // extern "C"
