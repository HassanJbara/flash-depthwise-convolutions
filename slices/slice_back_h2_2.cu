// Parallel-build slice: fused h2 backward (dX + dW in one pass) for K in [93, 113].
#include "../kernels/dw_1d_back.cuh"

void dw1d_fused_back_h2_slice2(int c, int d, int k, const half *x, const half *w, const half *v,
                               float *dW, half *dX, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_fused_back_h2_rt<93, 113>(c, d, k, x, w, v, dW, dX, N, stream, axis, use_3d);
}
