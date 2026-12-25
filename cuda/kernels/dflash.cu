// What the DFlash-2 drafter has that Muse Glimmer hasn't. Its other parts are done by muse.cu's kernels.
//
// dflash.ptx is this file compiled by NVRTC 12.9 for compute_80.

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
