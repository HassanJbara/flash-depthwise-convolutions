// Parallel-build slice: f32 depthwise-1D kernels for K in [3, 63].
// One K-range per translation unit so ninja compiles the tree across cores.
#include "../kernels/dw_1d.cuh"

void dw1d_f32_slice0(int c, int d, int k, const float *x, const float *w, float *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_smem_f32<3, 63>(c, d, k, x, w, o, N, stream, axis, use_3d);
}
