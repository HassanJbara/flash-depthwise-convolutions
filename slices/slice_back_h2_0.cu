// Parallel-build slice: fused h2 backward (dX + dW in one pass) for K in [3, 63].
// One K-range per translation unit so ninja compiles the tree across cores.
#include "../kernels/dw_1d_back.cuh"

void dw1d_fused_back_h2_slice0(int c, int d, int k, const half *x, const half *w, const half *v,
                               float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis)
{
    dispatch_fused_back_h2_rt<3, 63>(c, d, k, x, w, v, dW, dX, N, stream, axis);
}
