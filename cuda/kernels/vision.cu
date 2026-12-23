// The small kernels of the picture tower. Unlike the others here they are goin's own.
//
// vision.ptx is this file compiled by NVRTC 12.9 for compute_75.

extern "C" {

// vision_norm is a layer norm of rows of n values, y = (x - mean) / sqrt(variance + eps) * w + b. Grid: a block a row, 256 threads.
__global__ void vision_norm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ y,
                            int n, float eps) {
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
    for (int i = t; i < n; i += 256) y[i] = (x[i] - mean) * scale * w[i] + b[i];
}

// vision_gelu replaces n values with their GELU: the exact one, or its tanh approximation.
__global__ void vision_gelu(float* x, int n, int exact) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = exact ? 0.5f * v * erfcf(-0.70710678118654752f * v) : 0.5f * v * (1.f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
}

// vision_rope rotates every head of x, [rows][heads][2*half], by its row of cs and sn, [rows][half]. n is rows * heads * half.
__global__ void vision_rope(float* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn, int heads, int half, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int d = i % half, head = i / half, at = head / heads * half + d;
    float* p = x + (long)head * 2 * half + d;
    const float a = p[0], b = p[half], c = cs[at], s = sn[at];
    p[0] = a * c - b * s;
    p[half] = b * c + a * s;
}

}  // extern "C"
