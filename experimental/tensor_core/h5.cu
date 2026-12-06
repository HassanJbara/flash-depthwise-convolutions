#include "tc3.cuh"
#include "tcdw.cuh"
#include "kernels/fwd/dw_1d_half.cuh"
#include <cstdio>
#include <vector>
#include <algorithm>
static char *flushbuf;
template <class F> float timeit(F f, int it = 30)
{
    for (int i = 0; i < 5; i++) f();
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
const int C = 64;
half *x, *w, *o;
template <int K, int DB, int G, int CB, int NBUF, int PR = 0>
void f(int D, long long lines, bool wa)
{
    if (tc3_smem<K, DB, CB, NBUF, PR>() > 160 * 1024) return;
    int T = wa ? 1 : D;
    float tn = timeit([&] { launch_tc3<K, DB, G, CB, NBUF, half, false, PR>(x, w, o, C, D, lines, T); });
    printf("  K=%3d D=%4d %c DB=%3d G=%2d CB=%d NB=%d PR=%d  %.4f ms  floor %.4f  %s\n", K, D, wa ? 'W' : 'H', DB, G, CB, NBUF, PR, tn, lines * D * C * 4 / 1.555e9, cudaGetErrorString(cudaGetLastError()));
}
int main()
{
    cudaMalloc(&flushbuf, 128 << 20);
    size_t n = 64ull * 256 * 256 * C;
    cudaMalloc(&x, n * 2); cudaMalloc(&o, n * 2); cudaMalloc(&w, 128 * C * 2);
    cudaMemset(x, 0, n * 2); cudaMemset(w, 0, 128 * C * 2);
    CMPS
}
