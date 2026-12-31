// What makes sound of sound tokens: the small kernels around the matrix products of MiniCPM-o's flow and vocoder. They are goin's own.
// A sequence is rows of c values, and may be several of the same length after each other.
//
// sound.ptx is this file compiled by NVRTC 12.9 for compute_75.

#define HEAD 64
#define KEYS 1536

extern "C" {

// sound_rows makes a convolution a matrix product: row t of y has, for every value of x's rows, the k places that t looks at,
// t * stride + j * dilation - lag, where every row of x counts for up places. Before a sequence are the lag / up rows of past, or
// zeros if there are none, and after it zeros. n is how many values it makes, out rows for each sequence.
__global__ void sound_rows(const float* __restrict__ x, const float* __restrict__ past, float* __restrict__ y, int rows, int out, int c, int k,
                           int dilation, int stride, int up, int lag, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int wide = c * k, row = (int)(i / wide), at = (int)(i % wide), part = row / out, before = lag / up;
    const int u = (row % out) * stride + (at % k) * dilation - lag;
    float v = 0.f;
    if (u >= rows * up) v = 0.f;
    else if (u >= 0) v = x[((long)part * rows + u / up) * c + at / k];
    else if (past) v = past[((long)part * before + before - (-u + up - 1) / up) * c + at / k];
    y[i] = v;
}

// sound_last keeps the last rows of every sequence.
__global__ void sound_last(const float* __restrict__ x, float* __restrict__ past, int rows, int keep, int c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int part = i / (keep * c);
    past[i] = x[((long)part * rows + rows - keep) * c + i % (keep * c)];
}

// sound_put writes the rows of every sequence to their places in y, which has room rows for each.
__global__ void sound_put(const float* __restrict__ x, float* __restrict__ y, const int* __restrict__ to, int rows, int room, int c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = i / c;
    y[((long)(row / rows) * room + to[row % rows]) * c + i % c] = x[i];
}

// sound_mix sets x to a * x + b * y, or to b * y if a is zero.
__global__ void sound_mix(float* x, const float* y, float a, float b, long n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (a == 0.f ? 0.f : a * x[i]) + b * y[i];
}

// sound_gate adds y to x, each of a row's values by its own share.
__global__ void sound_gate(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ share, int c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += share[i % c] * y[i];
}

// sound_act is an activation: 0 a ReLU that leaks, 1 Mish, 2 Swish.
__global__ void sound_act(float* x, int kind, float leak, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (kind == 0) x[i] = v < 0.f ? leak * v : v;
    else if (kind == 1) x[i] = v * tanhf(v > 20.f ? v : log1pf(expf(v)));
    else x[i] = v / (1.f + expf(-v));
}

// sound_snake is y = x + sin(a x)^2 / a, with an a for each of a row's values.
__global__ void sound_snake(const float* __restrict__ x, float* __restrict__ y, const float* __restrict__ a, int c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float w = a[i % c], s = sinf(x[i] * w);
    y[i] = x[i] + s * s / (w + 1e-9f);
}

// sound_attend is attention for head blockIdx.x of row blockIdx.y over n keys, of which key j is row at[j] of k and v. With p there is
// also what the distance to a key gives: (q + u) k + (q + w) p, where row far + d of p is for a key d places back and the first row is
// first places after key 0. Block: 256 threads.
__global__ void sound_attend(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out,
                             const int* __restrict__ at, int heads, int n, const float* __restrict__ u, const float* __restrict__ w,
                             const float* __restrict__ p, int far, int first) {
    __shared__ float score[KEYS];
    __shared__ float part[4 * HEAD];
    const int t = threadIdx.x, d = t % HEAD, group = t / HEAD, c = heads * HEAD, off = blockIdx.x * HEAD, row = blockIdx.y;
    q += (long)row * c + off;
    // Four groups of threads take a key each, a thread for every value of the head.
    const float one = q[d] + (p ? u[off + d] : 0.f), two = p ? q[d] + w[off + d] : 0.f;
    for (int j = group; j < n; j += 4) {
        float s = one * k[(long)at[j] * c + off + d];
        if (p) s += two * p[(long)(far + first + row - j) * c + off + d];
        s = __shfl_xor_sync(0xffffffffu, s, 16) + s;
        s = __shfl_xor_sync(0xffffffffu, s, 8) + s;
        s = __shfl_xor_sync(0xffffffffu, s, 4) + s;
        s = __shfl_xor_sync(0xffffffffu, s, 2) + s;
        s = __shfl_xor_sync(0xffffffffu, s, 1) + s;
        if (d % 32 == 0) part[t] = s;
        __syncthreads();
        if (d == 0) score[j] = (s + part[t + 32]) * 0.125f;
        __syncthreads();
    }
    // The last round may be for fewer keys than there are groups: the others wait as often.
    if (n % 4 && group >= n % 4) { __syncthreads(); __syncthreads(); }
    float most = -3.4e38f;
    for (int j = t; j < n; j += 256) most = fmaxf(most, score[j]);
    part[t] = most;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (t < o) part[t] = fmaxf(part[t], part[t + o]);
        __syncthreads();
    }
    most = part[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = t; j < n; j += 256) sum += score[j] = expf(score[j] - most);
    part[t] = sum;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (t < o) part[t] += part[t + o];
        __syncthreads();
    }
    sum = part[0];
    __syncthreads();
    float y = 0.f;
    for (int j = group; j < n; j += 4) y += score[j] * v[(long)at[j] * c + off + d];
    part[t] = y;
    __syncthreads();
    if (t < HEAD) out[(long)row * c + off + d] = (part[t] + part[t + HEAD] + part[t + 2 * HEAD] + part[t + 3 * HEAD]) / sum;
}

}  // extern "C"
