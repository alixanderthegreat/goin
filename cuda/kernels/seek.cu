// The search for the bits of a trellis's tiles, which trellis_write.go describes and does on the CPU.
//
// trellis_seek takes a tile with each block of 256 threads. Each thread has every 256th state, and for it tries all the windows that end
// in it. The costs of the states before and after a pair are in the block's memory, and the ways back in the card's.
//
// The arrangement, a thread for some of the states and every window of theirs tried by its hash, is that of the search of sushi
// (github.com/beamivalice/sushi), Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu, MIT License; see LICENSE-sushi. The code is goin's.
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

// trellis_seek writes the codes of each of the tiles in want, which has 16 inputs of 16 outputs for each, and their weights to got.
// back has room for PAIRS * STATES values of 16 bits for a tile.
extern "C" __global__ void trellis_seek(const float* want, unsigned* codes, float* got, unsigned short* back, int rate, unsigned mult,
                                        int turn, unsigned first, unsigned second) {
    __shared__ float cost[2][STATES];
    __shared__ int edge;
    const int lane = threadIdx.x, tile = blockIdx.x;
    want += tile * 256;
    got += tile * 256;
    codes += tile * (rate / 2);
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
            const float x = want[in * 16 + out], y = want[in * 16 + 16 + out];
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
                    got[in * 16 + out] = w.x;
                    got[in * 16 + 16 + out] = w.y;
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
