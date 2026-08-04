// Parallel-build slice: fused backward (dX + dW in one pass) for K in [3, 63].
// One K-range per translation unit so ninja compiles the tree across cores.
#include "../kernels/dw_1d_back.cuh"

void dw1d_fused_back_f32_slice0(int c, int d, int k, const float *x, const float *w, const float *v,
                                float *dW, float *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_fused_back_f32_rt<3, 63>(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
}
