// What a check of a few guessed tokens adds to a step's kernels. It is goin's own.
//
// check.ptx is this file compiled by NVRTC 12.9 for compute_75.

extern "C" {

// check_inject is q4_hc_inject (qwen4.cu) for many rows, with its bits: hyper[m][s*n + j] += sub[m][j] * 2*sigmoid(inj[m][s] * part).
// Grid: (ceil(streams*n / threads), rows). There may be up to 32 streams, and no more than a block has threads.
__global__ void check_inject(float* __restrict__ hyper, const float* __restrict__ sub, const float* __restrict__ inj, int n, int streams,
                             float part) {
    __shared__ float gate[32];
    const int t = threadIdx.x, all = streams * n;
    const long m = blockIdx.y;
    if (t < streams) gate[t] = __fmul_rn(2.0f, (float)(1.0 / (1.0 + exp(-(double)__fmul_rn(inj[m * streams + t], part)))));
    __syncthreads();
    const int at = blockIdx.x * blockDim.x + t;
    if (at >= all) return;
    const int s = at / n;
    float* y = hyper + m * all + at;
    *y = __fadd_rn(*y, __fmul_rn(sub[m * n + at - s * n], gate[s]));
}

} // extern "C"
