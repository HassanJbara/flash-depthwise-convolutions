// Parallel-build slice: f32 depthwise-1D kernels for K in [115, 127].
#include "../kernels/dw_1d.cuh"

void dw1d_f32_slice3(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_smem_f32<115, 127>(c, d, k, x, w, o, N, stream, axis);
}
