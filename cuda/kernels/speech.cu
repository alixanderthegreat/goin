// What Whisper needs beside goinfer's kernels. This one is goin's own.
//
// speech.ptx is this file compiled by NVRTC 12.9 for compute_75.

// speech_add adds the n values of y to x.
extern "C" __global__ void speech_add(float* __restrict__ x, const float* __restrict__ y, int n) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
