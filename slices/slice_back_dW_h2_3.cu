// Parallel-build slice: register-tiled split-K h2 dW backward for K in [115, 127].
#include "../kernels/dw_1d_back.cuh"

void dw1d_dW_h2_r_slice3(int c, int d, int k, const half *x, const half *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_dW_h2_r_rt<115, 127>(c, d, k, x, v, dW, N, stream, axis, use_3d);
}
