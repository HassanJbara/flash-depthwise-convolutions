// Parallel-build slice: fp16 pipelined depthwise-1D kernels for K in [115, 127].
#include "../kernels/dw_1d.cuh"

void dw1d_pipe_h2_slice3(int c, int d, int k, const half *x, const half *w, half *o, int N, cudaStream_t stream, Dw1dAxis axis, bool use_3d)
{
    dispatch_smem_pipe_h2<115, 127>(c, d, k, x, w, o, N, stream, axis, use_3d);
}
