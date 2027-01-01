// The search for the bits of a trellis's tiles, which trellis_write.go describes and does on the CPU.
//
// trellis_seek takes a tile with each block of 256 threads. Each thread has every 256th state, and for it tries all the windows that end
// in it. The costs of the states before and after a pair are in the block's memory, and the ways back in the card's.
//
// The arrangement, a thread for some of the states and every window of theirs tried by its hash, is that of the search of sushi
// (github.com/beamivalice/sushi), Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu, MIT License; see LICENSE-sushi. The code is goin's.
//
// trellis_sums is a plain product in f32, which a matrix's tiles need between them, and trellis_turn turns a batch of inputs on its side.
//
// seek.ptx is this file compiled by NVRTC 12.9 for compute_80.

#include <cuda_fp16.h>

#define PAIRS 128
#define LANES 256
#define STATES 2048 // the most: at rate 40
#define NEVER 1e30f

// weights are the two that a window stands for.
__device__ __forceinline__ float2 weights(unsigned h, int turn, unsigned first, unsigned second) {
    union { unsigned u; __half2 h; } a, b;
    a.u = h & first;
    b.u = ((h << turn) | (h >> (32 - turn))) & second;
    const float x = __half2float(__hadd(__low2half(a.h), __high2half(a.h)));
    const float y = __half2float(__hadd(__low2half(b.h), __high2half(b.h)));
    return make_float2(x * 4096.f, y * 4096.f);
}

// trellis_seek writes the codes of the tiles for 16 inputs, over all outputs, a block each. want has their weights as they should be, and got
// gets what the codes stand for: both have a row of n inputs for each output, and begin at the first of these 16. off gets how far got is from
// plain, which want was before anything was added to it. wide is the words of codes between two bands of 32 outputs. back has room for
// PAIRS * STATES values of 16 bits for each tile.
extern "C" __global__ void trellis_seek(const float* want, const float* plain, float* got, float* off, unsigned* codes,
                                        unsigned short* back, int n, int wide, int rate, unsigned mult, int turn, unsigned first,
                                        unsigned second) {
    __shared__ float cost[2][STATES];
    __shared__ int edge;
    const int lane = threadIdx.x, tile = blockIdx.x;
    const size_t at0 = (size_t)tile * 16 * n;
    want += at0;
    plain += at0;
    got += at0;
    off += at0;
    codes += (size_t)(tile / 2) * wide + tile % 2 * (rate / 2);
    back += (size_t)tile * PAIRS * STATES;
#define END(j) (((j) * rate) >> 3)
    for (int pass = 0; pass < 2; pass++) {
        const int begin = pass ? 0 : PAIRS / 2; // the first time from half a turn before the end, to half a turn after it
        float *before = cost[0], *now = cost[1];
        for (int i = lane; i < STATES; i += LANES) before[i] = pass && i != edge ? NEVER : 0.f;
        __syncthreads();
        for (int step = 0; step < PAIRS; step++) {
            const int j = (begin + step) & (PAIRS - 1), after = (j + 1) & (PAIRS - 1);
            const int k = END(j + 1) - END(j), drops = END(after + 1) - END(after), keeps = 16 - drops;
            const int in = j / 4 % 4 * 2 + j % 2 * 8, out = j / 16 + j % 4 / 2 * 8;
            const float x = want[out * n + in], y = want[out * n + in + 1];
            const unsigned more = mult << keeps;
            for (int e = lane; e < 1 << keeps; e += LANES) {
                float best = NEVER * 2;
                int from = 0;
                unsigned h = e * mult;
#pragma unroll 8
                for (int top = 0; top < 1 << drops; top++) {
                    const float2 w = weights(h, turn, first, second);
                    const float a = w.x - x, b = w.y - y, c = fmaf(b, b, fmaf(a, a, before[(top << keeps | e) >> k]));
                    from = c < best ? top : from;
                    best = fminf(c, best);
                    h += more;
                }
                now[e] = best;
                back[j * STATES + e] = from;
            }
            __syncthreads();
            float* t = before;
            before = now;
            now = t;
        }
        if (lane == 0) {
            const int keeps = 16 - (END(begin + 1) - END(begin));
            int at = pass ? edge : 0;
            if (!pass)
                for (int i = 1; i < 1 << keeps; i++)
                    if (before[i] < before[at]) at = i;
            unsigned words[32];
            if (pass)
                for (int i = 0; i < rate / 2; i++) words[i] = 0;
            for (int j = pass ? PAIRS - 1 : PAIRS + begin - 1; j >= (pass ? 0 : PAIRS); j--) {
                const int p = j & (PAIRS - 1), after = (p + 1) & (PAIRS - 1), end = END(p + 1), k = end - END(p);
                const unsigned window = (unsigned)back[p * STATES + at] << (16 - (END(after + 1) - END(after))) | at;
                if (pass) {
                    const float2 w = weights(window * mult, turn, first, second);
                    const int in = p / 4 % 4 * 2 + p % 2 * 8, out = p / 16 + p % 4 / 2 * 8;
                    const int o = out * n + in;
                    got[o] = w.x;
                    got[o + 1] = w.y;
                    off[o] = plain[o] - w.x;
                    off[o + 1] = plain[o + 1] - w.y;
                    for (int b = 0; b < k; b++) words[(end - 1 - b) / 32] |= (window >> b & 1) << (31 - (end - 1 - b) % 32);
                }
                at = window >> k;
            }
            if (pass)
                for (int i = 0; i < rate / 2; i++) codes[i] = words[i];
            edge = at;
        }
        __syncthreads();
    }
}

#define SIDE 32 // the rows of each matrix in a block, and the columns it takes at once

// trellis_sums adds by times the sum over k of a[m][k] * w[i][k] to y[m][i], for rows m and i and for cols values of k, a multiple of 4.
// Grid: (ceil(outs / 32), ceil(rows / 32)), 256 threads.
extern "C" __global__ void trellis_sums(const float* a, int aStride, const float* w, int wStride, float* y, int yStride, int rows, int outs,
                                        int cols, float by) {
    __shared__ __align__(16) float sa[SIDE * SIDE];
    __shared__ __align__(16) float sw[SIDE * SIDE];
    const int id = threadIdx.x, m0 = blockIdx.y * SIDE, i0 = blockIdx.x * SIDE;
    const int m = id / 16 * 2, i = id % 16 * 2; // a thread has 2 x 2 of the sums
    float s00 = 0, s01 = 0, s10 = 0, s11 = 0;
    for (int k0 = 0; k0 < cols; k0 += SIDE) {
        const int r = id / 8, c = id % 8 * 4;
        float4 x = make_float4(0, 0, 0, 0), v = x;
        if (k0 + c < cols) {
            if (m0 + r < rows) x = *(const float4*)(a + (size_t)(m0 + r) * aStride + k0 + c);
            if (i0 + r < outs) v = *(const float4*)(w + (size_t)(i0 + r) * wStride + k0 + c);
        }
        *(float4*)(sa + r * SIDE + c) = x;
        *(float4*)(sw + r * SIDE + c) = v;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < SIDE; k++) {
            const float a0 = sa[m * SIDE + k], a1 = sa[(m + 1) * SIDE + k], w0 = sw[i * SIDE + k], w1 = sw[(i + 1) * SIDE + k];
            s00 += a0 * w0;
            s01 += a0 * w1;
            s10 += a1 * w0;
            s11 += a1 * w1;
        }
        __syncthreads();
    }
    const int row = m0 + m, out = i0 + i;
    if (row < rows && out < outs) y[(size_t)row * yStride + out] += by * s00;
    if (row < rows && out + 1 < outs) y[(size_t)row * yStride + out + 1] += by * s01;
    if (row + 1 < rows && out < outs) y[(size_t)(row + 1) * yStride + out] += by * s10;
    if (row + 1 < rows && out + 1 < outs) y[(size_t)(row + 1) * yStride + out + 1] += by * s11;
}

// trellis_turn writes row r of x, of n values, times by, to column first + r of two matrices of stride columns, one in f16 and one in f32.
// Grid: (ceil(n / 256), rows), 256 threads.
extern "C" __global__ void trellis_turn(const float* x, int n, float by, __half* half, float* full, int stride, int first) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= n) return;
    const float v = fminf(fmaxf(x[(size_t)r * n + i] * by, -60000.f), 60000.f);
    half[(size_t)i * stride + first + r] = __float2half_rn(v);
    full[(size_t)i * stride + first + r] = v;
}
