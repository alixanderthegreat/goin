// What the DFlash-2 drafter has that Muse Glimmer hasn't. Its other parts are done by muse.cu's kernels.
//
// dflash.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define ROWS 16

__device__ __forceinline__ __half2 halves(float a, float b) { return __halves2half2(__float2half_rn(a), __float2half_rn(b)); }

extern "C" {

__global__ void dflash_add(const float* __restrict__ x, float* __restrict__ y, int n, int add) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = add ? y[i] + x[i] : x[i];
}

// y = a row of x times weights of its own, channel by channel, and the row before times others; or y += that. base is [now, before][n],
// and own [rows][stride] has what the row adds to them for each group of channels, [now, before][n / group].
__global__ void dflash_mix(const float* __restrict__ x, const float* __restrict__ base, const float* __restrict__ own, float* __restrict__ y, int n,
                           int group, int stride, int rows, int add) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x, row = at / n, i = at % n;
    if (row >= rows) return;
    own += row * stride + i / group;
    float v = (base[i] + own[0]) * x[at];
    if (row) v = fmaf(base[n + i] + own[n / group], x[at - n], v);
    y[at] = add ? y[at] + v : v;
}

// y = w times each of up to ROWS rows of x: w is [outs][n] in f16, x [rows][n] and y [rows][outs], with n a multiple of 64 and outs of 16.
// x is rounded to f16, as the tensor cores have it.
// For so few rows the tensor cores would mostly wait for w, so a block of 256 threads makes 16 outputs, each warp from an eighth of n.
__global__ void __launch_bounds__(256) dflash_few(const uint4* __restrict__ w, const float4* __restrict__ x, float* __restrict__ y, int n, int outs,
                                                  int rows) {
    __shared__ float parts[8][ROWS][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, o = lane & 7, first = blockIdx.x * 16;
    const uint4 *w0 = w + (long)(first + o) * (n / 8), *w1 = w0 + (long)8 * (n / 8);
    float sum[2][ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) sum[0][r] = sum[1][r] = 0.f;
    for (int i = warp * (n / 32) / 8 * 4 + (lane >> 3), to = (warp + 1) * (n / 32) / 8 * 4; i < to; i += 4) { // by eights
        const uint4 h[2] = {w0[i], w1[i]};
        float v[2][8];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const unsigned int all[4] = {h[k].x, h[k].y, h[k].z, h[k].w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&all[j]));
                v[k][2 * j] = f.x, v[k][2 * j + 1] = f.y;
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= rows) break;
            const float4 a = x[(long)r * (n / 4) + 2 * i], b = x[(long)r * (n / 4) + 2 * i + 1];
            const float2 p = __half22float2(halves(a.x, a.y)), q = __half22float2(halves(a.z, a.w));
            const float2 c = __half22float2(halves(b.x, b.y)), d = __half22float2(halves(b.z, b.w));
            const float u[8] = {p.x, p.y, q.x, q.y, c.x, c.y, d.x, d.y};
#pragma unroll
            for (int k = 0; k < 2; k++)
#pragma unroll
                for (int j = 0; j < 8; j++) sum[k][r] = fmaf(v[k][j], u[j], sum[k][r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; r++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
            float s = sum[k][r];
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            if (lane < 8) parts[warp][r][8 * k + o] = s;
        }
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * rows; i += 256) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++) s += parts[k][i >> 4][i & 15];
        y[(long)(i >> 4) * outs + first + (i & 15)] = s;
    }
}

// One block a row of n logits: those that may be among the top highest go to found, [rows][1 + room], as their count, which may be above
// room, and then each token beside its logit. They are the ones as high as the top-th of the threads' own highest: at least top, and
// seldom many more.
__global__ void dflash_best(const float* __restrict__ x, int2* __restrict__ found, int n, int top, int room) {
    __shared__ float high[256], least;
    const int id = threadIdx.x;
    x += (long)blockIdx.x * n;
    found += (long)blockIdx.x * (1 + room);
    float most = __int_as_float(0xff800000);
    for (int i = id; i < n; i += 256) most = fmaxf(most, x[i]);
    high[id] = most;
    if (id == 0) found[0].x = 0;
    __syncthreads();
    int before = 0;
    for (int i = 0; i < 256; i++) before += high[i] > most || (high[i] == most && i < id);
    if (before == top - 1) least = most;
    __syncthreads();
    for (int i = id; i < n; i += 256)
        if (x[i] >= least) {
            const int at = atomicAdd(&found[0].x, 1);
            if (at < room) found[1 + at] = make_int2(i, __float_as_int(x[i]));
        }
}

}
