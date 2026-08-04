// Parallel-build slice: register-tiled split-K dW backward for K in [93, 113].
#include "../kernels/dw_1d_back.cuh"

void dw1d_dW_f32_r_slice2(int c, int d, int k, const float *x, const float *v, float *dW, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_dW_f32_r_rt<93, 113>(c, d, k, x, v, dW, N, stream, axis, use_3d);
}
