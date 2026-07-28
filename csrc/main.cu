#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "kernels/dw_1d.cuh"

// ---- host reference + harness ----------------------------------------------

// alongH selects the working axis: false = W (convolve along col, mirrors Dw1dAxis::W),
// true = H (convolve along row, mirrors Dw1dAxis::H).
#ifndef SKIP_REF
static void cpu_dw1d(const float *x, const float *w, float *out, int N, int C, int D, int K, bool alongH)
{
    const int r = K / 2;
    int T = alongH ? D : 1; // trailingIdx range for the working axis
    for (long long p = 0; p < (long long)N * D; ++p)
    {
        const long long leadingIdx = p / T;
        const long long trailingIdx = p % T;

        for (int working = 0; working < D; ++working)
            for (int c = 0; c < C; ++c)
            {
                float s = 0.f;
                for (int kx = 0; kx < K; ++kx)
                {
                    int workingIdx = working + kx - r;
                    if (workingIdx >= 0 && workingIdx < D)
                        s += x[((long long)(leadingIdx * D + workingIdx) * T + trailingIdx) * C + c] * w[kx * C + c];
                }
                out[((long long)(leadingIdx * D + working) * T + trailingIdx) * C + c] = s;
            }
    }
}
#endif

int main(int argc, char **argv)
{
#ifndef NVAL
#define NVAL 8
#endif
    constexpr int N = NVAL, C = 64;
    const int RX = RXV;
    // D is a runtime arg now (the kernels support any D>=3): argv[2], default 128.
    int D = (argc >= 3) ? atoi(argv[2]) : 128;
    if (D < 3)
    {
        fprintf(stderr, "D must be >= 3 (got %d)\n", D);
        return 1;
    }

    // input on host
    std::vector<float> hx((size_t)N * D * D * C), ho((size_t)N * D * D * C);
    srand(1234);
    for (auto &v : hx)
        v = (rand() / (float)RAND_MAX) * 2.f - 1.f;

    // device f32 buffers
    float *dx, *dw, *dof;
    cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dof, hx.size() * 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    // half buffers
    std::vector<half> hxh(hx.size());
    for (size_t i = 0; i < hx.size(); ++i)
        hxh[i] = __float2half(hx[i]);
    half *dxh, *dwh, *doh;
    cudaMalloc(&dxh, hx.size() * 2);
    cudaMalloc(&doh, hx.size() * 2);
    cudaMemcpy(dxh, hxh.data(), hx.size() * 2, cudaMemcpyHostToDevice);

    auto run_case = [&](int K, int iters, int warmup, Dw1dAxis axis)
    {
        const bool alongH = (axis == Dw1dAxis::H);
        const char *axisName = alongH ? "H" : "W";

        // weights
        std::vector<float> hw((size_t)K * C);
        for (auto &v : hw)
            v = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        std::vector<half> hwh(hw.size());
        for (size_t i = 0; i < hw.size(); ++i)
            hwh[i] = __float2half(hw[i]);
        cudaMalloc(&dw, hw.size() * 4);
        cudaMalloc(&dwh, hw.size() * 2);
        cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwh, hwh.data(), hw.size() * 2, cudaMemcpyHostToDevice);

        const int coltiles = D / RX;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

#ifndef SKIP_REF
        // CPU reference (shared by all correctness checks)
        std::vector<float> ref(hx.size());
        cpu_dw1d(hx.data(), hw.data(), ref.data(), N, C, D, K, alongH);
        double maxref = 1e-9;
        for (size_t i = 0; i < ref.size(); ++i)
            maxref = std::max(maxref, (double)std::fabs(ref[i]));
#endif
        std::vector<half> ohh(hx.size());

        (void)coltiles;

        // ---- full-row smem variants (reuse dof/doh; register outputs already checked) ----
        // smem f32
        for (int i = 0; i < warmup; ++i)
            dispatch_smem_f32_mt(C, D, K, dx, dw, dof, N, 0, axis);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i)
            dispatch_smem_f32_mt(C, D, K, dx, dw, dof, N, 0, axis);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float msmf = 0;
        cudaEventElapsedTime(&msmf, e0, e1);
        msmf /= iters;
#ifndef SKIP_REF
        cudaMemcpy(ho.data(), dof, hx.size() * 4, cudaMemcpyDeviceToHost);
        double maxrelsf = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            maxrelsf = std::max(maxrelsf, (double)std::fabs(ho[i] - ref[i]));
        bool oksf = (maxrelsf / maxref) < 1e-3;
#endif

        // ---- smem double-buffered cp.async pipeline, h2 (deployed via p3d.dw_1d_half_pipe) ----
        for (int i = 0; i < warmup; ++i)
            dispatch_smem_pipe_h2_mt(C, D, K, dxh, dwh, doh, N, 0, axis);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i)
            dispatch_smem_pipe_h2_mt(C, D, K, dxh, dwh, doh, N, 0, axis);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float msrh = 0;
        cudaEventElapsedTime(&msrh, e0, e1);
        msrh /= iters;
#ifndef SKIP_REF
        cudaMemcpy(ohh.data(), doh, hx.size() * 2, cudaMemcpyDeviceToHost);
        double maxdrh = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            maxdrh = std::max(maxdrh, (double)std::fabs(__half2float(ohh[i]) - ref[i]));
        bool okrh = (maxdrh / maxref) < 5e-2;
#endif

        double bytes = 2.0 * (double)N * C * D * D;
#ifndef SKIP_REF
        printf("%2d,%3d,%4d K=%3d RX=%d G=%d axis=%s | smem_f32  %8.4f ms %6.1f GB/s %s (relf %.1e) | pipe_h2  %8.4f ms %6.1f GB/s %s (relh %.1e)\n",
               N, C, D, K, RX, GVAL, axisName, msmf, bytes * 4 / 1e6 / msmf, oksf ? "ok" : "BAD", maxrelsf / maxref,
               msrh, bytes * 2 / 1e6 / msrh, okrh ? "ok" : "BAD", maxdrh / maxref);
#else
        printf("%2d,%3d,%4d K=%3d RX=%d G=%d axis=%s | smem_f32  %8.4f ms %6.1f GB/s | pipe_h2  %8.4f ms %6.1f GB/s\n",
               N, C, D, K, RX, GVAL, axisName, msmf, bytes * 4 / 1e6 / msmf, msrh, bytes * 2 / 1e6 / msrh);
#endif

        cudaFree(dw);
        cudaFree(dwh);
    };

    if (argc >= 2)
    {
        int K = atoi(argv[1]);
        int iters = argc >= 4 ? atoi(argv[3]) : 50;
        int warmup = argc >= 5 ? atoi(argv[4]) : 10;
        for (Dw1dAxis axis : {Dw1dAxis::W, Dw1dAxis::H})
            run_case(K, iters, warmup, axis);
    }
    else
    {
        printf("1D depthwise (W and H axes), NHWC, RX=%d G=%d\n", RX, GVAL);
        for (int K = 3; K <= D; K += 4) // K > D is a degenerate conv (window wider than the row)
            for (Dw1dAxis axis : {Dw1dAxis::W, Dw1dAxis::H})
                run_case(K, 50, 10, axis);
    }

    return 0;
}
