#include "tcdw.cuh"
#include <cstdio>
#include <vector>
#include <algorithm>
static char *flushbuf;
template <class F> float timeit(F f, int it = 20)
{
    for (int i = 0; i < 3; i++) f();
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
template <int K, int DB, int G, int NST>
void run(half *x, half *v, float *ref, float *o, bool wa, long long lines)
{
    const int T = wa ? 1 : D;
    refdw<<<dim3(K, C), 256>>>(x, v, ref, K, C, D, lines, T);
    float tn = timeit([&] { cudaMemsetAsync(o, 0, K * C * 4); launch_dw_tc<K, DB, G, half, NST>(x, v, o, C, D, lines, T); });
    cudaError_t e = cudaGetLastError();
    std::vector<float> A(K * C), B(K * C); cudaMemcpy(A.data(), ref, K * C * 4, cudaMemcpyDeviceToHost); cudaMemcpy(B.data(), o, K * C * 4, cudaMemcpyDeviceToHost);
    double mx = 0, mr = 0; for (int i = 0; i < K * C; i++) { mx = std::max(mx, (double)fabs(A[i] - B[i])); mr = std::max(mr, (double)fabs(A[i])); }
    printf("dwtc K=%3d %c DB=%d G=%d NST=%d smem=%zuK  %.3f ms  (read floor %.2f)  relerr %.2e  %s\n", K, wa ? 'W' : 'H', DB, G, NST, tcdw_smem<K, DB, NST>() / 1024, tn, lines * D * C * 4 / 1.555e9, mx / mr, cudaGetErrorString(e));
}
int main()
{
    cudaMalloc(&flushbuf, 128 << 20);
    long long lines = 64LL * 256; size_t n = lines * D * C;
    half *x, *v; float *ref, *o;
    cudaMalloc(&x, n * 2); cudaMalloc(&v, n * 2); cudaMalloc(&ref, 128 * C * 4); cudaMalloc(&o, 128 * C * 4);
    initk<<<1024, 256>>>(x, n, 0); initk<<<1024, 256>>>(v, n, 12345);
    for (int wa = 1; wa >= 0; wa--) {run<3,128,32,2>(x, v, ref, o, wa, lines); run<15,128,32,2>(x, v, ref, o, wa, lines); run<31,128,32,2>(x, v, ref, o, wa, lines); run<63,128,32,2>(x, v, ref, o, wa, lines); run<127,128,32,2>(x, v, ref, o, wa, lines);}
}
