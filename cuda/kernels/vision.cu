// The small kernels of the picture tower. Unlike the others here they are goin's own.
//
// vision.ptx is this file compiled by NVRTC 12.9 for compute_75.

#include <cuda_fp16.h>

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

// vision_unpack makes f16 of n pairs of weights in groups of 32: code * scale + low for int4 codes, the first of two in the low half
// of a byte, or code * scale for int8 ones if low is null. They are rounded to bf16 on the way, as the reference has them.
__global__ void vision_unpack(const unsigned char* __restrict__ codes, const __half* __restrict__ scales, const __half* __restrict__ low,
                              __half2* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float scale = __half2float(scales[i / 16]), least = low ? __half2float(low[i / 16]) : 0.f;
    float v[2];
    for (int j = 0; j < 2; j++) {
        const int code = low ? codes[i] >> 4 * j & 15 : (int)((const signed char*)codes)[2 * i + j];
        const unsigned int b = __float_as_uint(__fmaf_rn((float)code, scale, least));
        v[j] = __uint_as_float((b + 0x7fffu + (b >> 16 & 1u)) & 0xffff0000u);
    }
    out[i] = __floats2half2_rn(v[0], v[1]);
}

// vision_fold makes tokens of four patches each, or of four averages of so many: value c of the four in a row, then value c + 1. from
// has the patches' rows in x, those of a token after each other. n is how many values it makes.
__global__ void vision_fold(const float* __restrict__ x, const int* __restrict__ from, float* __restrict__ out, int width, int many, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int token = i / (4 * width), at = i % (4 * width);
    from += (token * 4 + at % 4) * many;
    float sum = 0.f;
    for (int j = 0; j < many; j++) sum += x[(long)from[j] * width + at / 4];
    out[i] = sum / many;
}

}  // extern "C"
