#include "tcbwd.cuh"
#include <cstdio>
#include <vector>
#include <algorithm>
static char *flushbuf;
template <class F> float timeit(F f, int it = 20)
{
    for (int i = 0; i < 10; i++) f();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int i = 0; i < it; i++) {
        cudaMemsetAsync(flushbuf, 0, 128 << 20);
        cudaEventRecord(a); f(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[it / 2];
}
const int D = 256, C = 64;
__global__ void initk(half *p, size_t n, unsigned seed) { for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = __float2half((float)(((i + seed) * 2654435761u) % 1000) / 500.f - 1.f); }
// reference dW[k][c] in fp32 (double-free): one block per (k, c)
__global__ void refdw(const half *x, const half *v, float *dW, int K, int C, int D, long long lines, int T)
{
    const int k = blockIdx.x, c = blockIdx.y, pad = (K - 1) / 2;
    float s = 0.f;
    for (long long i = threadIdx.x; i < lines * D; i += blockDim.x) {
        const long long line = i / D; const int d = i % D; const int p = d + k - pad;
        if (p < 0 || p >= D) continue;
        const long long li = line / T, ti = line % T;
        s += __half2float(v[((li * D + d) * T + ti) * C + c]) * __half2float(x[((li * D + p) * T + ti) * C + c]);
    }
    __shared__ float red[256]; red[threadIdx.x] = s; __syncthreads();
    for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
    if (!threadIdx.x) dW[k * C + c] = red[0];
}
__global__ void cmpk(const half *a, const half *b, size_t n, float *out) { float m = 0, r = 0; for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { m = fmaxf(m, fabsf(__half2float(a[i]) - __half2float(b[i]))); r = fmaxf(r, fabsf(__half2float(a[i]))); } atomicMax((int *)&out[0], __float_as_int(m)); atomicMax((int *)&out[1], __float_as_int(r)); }
half *X, *V, *Wt, *DX, *DX2; float *REF, *O, *O2, *CM; size_t NN; long long LINES = 64LL * 256;
template <int K, int DB, int G, int NBUF, int PR, int SDB, int SG>
void run(bool wa)
{
    const int T = wa ? 1 : D;
    refdw<<<dim3(K, C), 256>>>(X, V, REF, K, C, D, LINES, T);
    float tf = timeit([&] { cudaMemsetAsync(O, 0, K * C * 4); launch_bwd_tc<K, DB, G, NBUF, half, PR>(X, V, Wt, DX, O, C, D, LINES, T); });
    cudaError_t e = cudaGetLastError();
    float tsx = timeit([&] { launch_tc3<K, SDB, SG, 32, 2, half, true, 8>(V, Wt, DX2, C, D, LINES, T); });
    float tsw = timeit([&] { cudaMemsetAsync(O2, 0, K * C * 4); launch_dw_tc<K, 128, 32, half, 2>(X, V, O2, C, D, LINES, T); });
    cudaMemset(CM, 0, 8); cmpk<<<512, 256>>>(DX2, DX, NN, CM);
    float cm[2]; cudaMemcpy(cm, CM, 8, cudaMemcpyDeviceToHost);
    std::vector<float> A(K * C), B(K * C); cudaMemcpy(A.data(), REF, K * C * 4, cudaMemcpyDeviceToHost); cudaMemcpy(B.data(), O, K * C * 4, cudaMemcpyDeviceToHost);
    double mx = 0, mr = 0; for (int i = 0; i < K * C; i++) { mx = std::max(mx, (double)fabs(A[i] - B[i])); mr = std::max(mr, (double)fabs(A[i])); }
    printf("K=%3d %c DB=%d G=%d NBUF=%d PR=%d smem=%zuK  fused %.3f ms | sep %.3f (dX %.3f + dW %.3f) | dXerr %.1e dWerr %.1e %s\n", K, wa ? 'W' : 'H', DB, G, NBUF, PR,
           tcb_smem<K, DB, NBUF, PR>() / 1024, tf, tsx + tsw, tsx, tsw, cm[0] / cm[1], mx / mr, cudaGetErrorString(e));
}
int main()
{
    cudaMalloc(&flushbuf, 128 << 20);
    NN = LINES * D * C;
    cudaMalloc(&X, NN * 2); cudaMalloc(&V, NN * 2); cudaMalloc(&DX, NN * 2); cudaMalloc(&DX2, NN * 2); cudaMalloc(&Wt, 128 * C * 2);
    cudaMalloc(&REF, 128 * C * 4); cudaMalloc(&O, 128 * C * 4); cudaMalloc(&O2, 128 * C * 4); cudaMalloc(&CM, 8);
    initk<<<1024, 256>>>(X, NN, 0); initk<<<1024, 256>>>(V, NN, 12345); initk<<<64, 256>>>(Wt, 128 * C, 777);
    for (int wa = 1; wa >= 0; wa--) {
        RUNS
    }
}
