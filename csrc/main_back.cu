// A/B harness for the 1D depthwise conv BACKWARD pass (dw_1d_back.cuh):
//   A) fused    : dw1d_fused_back_f32           -> dX + dW in one pass (v loaded once, ~3x traffic)
//   B) separate : forward kernel (reversed w) for dX  +  register-tiled dw1d_dW_f32_r for dW
//                 (v loaded twice, ~4x traffic; atomic dw1d_dW_f32 kept as the reference baseline)
// Both are checked against a CPU reference (dW and dX), then timed. GB/s uses each approach's
// own ideal traffic so it reads as achieved DRAM bandwidth; the head-to-head is the ms + speedup.
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math -DNVAL=8  main_back.cu -o /tmp/dwback
//   (use -DNVAL=64 for honest DRAM numbers: N=8 f32 working set is ~100MB > 48MB L2, still
//    DRAM-bound, but N=64 is the convention used for the forward benchmarks.)
// Run:   /tmp/dwback [K] [iters] [warmup]      (no args -> sweeps K=3..127)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "kernels/dw_1d.cuh"
#include "kernels/dw_1d_back.cuh"

// ---- CPU reference: dW[K][C] and dX[N][D][D][C] from x, w, v ----------------
static void cpu_dw1d_back(const float *x, const float *w, const float *v,
                          float *dW, float *dX, int N, int C, int D, int K)
{
    const int r = K / 2;
    for (long long i = 0; i < (long long)K * C; ++i)
        dW[i] = 0.f;

    for (int n = 0; n < N; ++n)
        for (int row = 0; row < D; ++row)
            for (int col = 0; col < D; ++col)
                for (int c = 0; c < C; ++c)
                {
                    const float vv = v[((long long)(n * D + row) * D + col) * C + c];
                    // dW: contract v[col] * x[col+kx-r] over all (n,row,col)
                    for (int kx = 0; kx < K; ++kx)
                    {
                        const int gcol = col + kx - r;
                        if (gcol >= 0 && gcol < D)
                            dW[(long long)kx * C + c] += vv * x[((long long)(n * D + row) * D + gcol) * C + c];
                    }
                }

    for (int n = 0; n < N; ++n)
        for (int row = 0; row < D; ++row)
            for (int col = 0; col < D; ++col) // col = col' (dX output column)
                for (int c = 0; c < C; ++c)
                {
                    float s = 0.f;
                    for (int kx = 0; kx < K; ++kx)
                    {
                        const int gcol = col - kx + r; // v index for dX
                        if (gcol >= 0 && gcol < D)
                            s += v[((long long)(n * D + row) * D + gcol) * C + c] * w[(long long)kx * C + c];
                    }
                    dX[((long long)(n * D + row) * D + col) * C + c] = s;
                }
}

static double rel_err(const std::vector<float> &got, const std::vector<float> &ref)
{
    double maxref = 1e-30, maxdiff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        maxref = std::max(maxref, (double)std::fabs(ref[i]));
        maxdiff = std::max(maxdiff, (double)std::fabs((double)got[i] - (double)ref[i]));
    }
    return maxdiff / maxref;
}

int main(int argc, char **argv)
{
#ifndef NVAL
#define NVAL 8
#endif
#ifndef KCT
#define KCT 16 // register-tiled dW: kx taps per chunk (cap; dispatcher drops to 8 for K>121)
#endif
    constexpr int N = NVAL, C = 64, D = 128;
    const int RX = RXV;
    constexpr int KMAX = 128;

    const size_t tens = (size_t)N * D * D * C; // per-tensor element count
    std::vector<float> hx(tens), hv(tens);
    srand(1234);
    for (auto &e : hx)
        e = (rand() / (float)RAND_MAX) * 2.f - 1.f;
    for (auto &e : hv)
        e = (rand() / (float)RAND_MAX) * 2.f - 1.f;

    float *d_x, *d_v, *d_dX, *d_dW, *d_w, *d_wrev;
    cudaMalloc(&d_x, tens * 4);
    cudaMalloc(&d_v, tens * 4);
    cudaMalloc(&d_dX, tens * 4);
    cudaMalloc(&d_dW, (size_t)KMAX * C * 4);
    cudaMalloc(&d_w, (size_t)KMAX * C * 4);
    cudaMalloc(&d_wrev, (size_t)KMAX * C * 4);
    cudaMemcpy(d_x, hx.data(), tens * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, hv.data(), tens * 4, cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    std::vector<float> hW_ref((size_t)KMAX * C), hX_ref(tens);
    std::vector<float> hW((size_t)KMAX * C), hX(tens);

    auto run_case = [&](int K, int iters, int warmup)
    {
        std::vector<float> hw((size_t)K * C), hwrev((size_t)K * C);
        for (auto &e : hw)
            e = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        for (int kx = 0; kx < K; ++kx)
            for (int c = 0; c < C; ++c)
                hwrev[(size_t)kx * C + c] = hw[(size_t)(K - 1 - kx) * C + c]; // reversed -> forward gives dX
        cudaMemcpy(d_w, hw.data(), (size_t)K * C * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wrev, hwrev.data(), (size_t)K * C * 4, cudaMemcpyHostToDevice);

        cpu_dw1d_back(hx.data(), hw.data(), hv.data(), hW_ref.data(), hX_ref.data(), N, C, D, K);
        std::vector<float> Wref(hW_ref.begin(), hW_ref.begin() + (size_t)K * C);

        // op lambdas (one launch each)
        constexpr int DBF = dw1d_dbf(D, RX);
        auto fused = [&]
        { dispatch_fused_back_f32<C, DBF, RX>(K, d_x, d_w, d_v, d_dW, d_dX, N, D); };
        auto dX = [&]
        { dispatch_smem_f32_cd<C, D, RX>(K, d_v, d_wrev, d_dX, N); }; // forward(v, reversed w)
        auto dWo = [&]
        { dispatch_dW_f32<C, DBF, RX>(K, d_x, d_v, d_dW, N, D); };
        auto dWc = [&]
        { dispatch_dW_f32_r<C, DBF, RX, KCT>(K, d_x, d_v, d_dW, N, D); };

        auto check_dW = [&](double &rel)
        {
            cudaMemcpy(hW.data(), d_dW, (size_t)K * C * 4, cudaMemcpyDeviceToHost);
            std::vector<float> W(hW.begin(), hW.begin() + (size_t)K * C);
            rel = rel_err(W, Wref);
        };
        auto check_dX = [&](double &rel)
        {
            cudaMemcpy(hX.data(), d_dX, tens * 4, cudaMemcpyDeviceToHost);
            rel = rel_err(hX, hX_ref);
        };
        auto time_it = [&](auto &&fn, bool zero_dW)
        {
            for (int i = 0; i < warmup; ++i)
                fn();
            cudaDeviceSynchronize();
            if (zero_dW)
                cudaMemset(d_dW, 0, (size_t)K * C * 4); // values accumulate over iters; ms unaffected
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i)
                fn();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return ms / iters;
        };

        // ---- correctness ----
        double relWa, relXa, relWb, relXb, relWc, relXc;
        cudaMemset(d_dW, 0, (size_t)K * C * 4);
        fused();
        cudaDeviceSynchronize();
        check_dW(relWa);
        check_dX(relXa);
        cudaMemset(d_dW, 0, (size_t)K * C * 4);
        dX();
        dWo();
        cudaDeviceSynchronize();
        check_dW(relWb);
        check_dX(relXb);
        cudaMemset(d_dW, 0, (size_t)K * C * 4);
        dX();
        dWc();
        cudaDeviceSynchronize();
        check_dW(relWc);
        check_dX(relXc);
        bool okA = relWa < 2e-3 && relXa < 1e-3; // fused (dX+dW, one pass)
        bool okB = relWb < 2e-3 && relXb < 1e-3; // separate: forward dX + atomic dW
        bool okC = relWc < 2e-3 && relXc < 1e-3; // separate: forward dX + register-tiled dW

        // ---- timings (isolate each kernel; separate total = dX + its dW) ----
        float msF = time_it(fused, true);
        float msDX = time_it(dX, false);
        float msDWo = time_it(dWo, true); // atomic-partial dW (reference)
        float msDWc = time_it(dWc, true); // register-tiled dW (winner)
        float msC = msDX + msDWc;         // separate path = forward dX + register-tiled dW
        float best = msF < msC ? msF : msC;

        const double data = (double)tens * 4; // one tensor in bytes
        auto gb = [&](double mult, float ms)
        { return mult * data / 1e6 / ms; };
        printf("K=%3d | fused %7.3f ms %5.0f %s | sepR %7.3f ms %5.0f %s | best %s (%.2fx vs fused)\n",
               K, msF, gb(3, msF), okA ? "ok" : "BAD",
               msC, gb(4, msC), okC ? "ok" : "BAD",
               best == msF ? "fused" : "sepR", msF / best);
        printf("        dW-only: atomic %7.3f ms %5.0f GB/s %s  rtile %7.3f ms %5.0f GB/s %s (%.2fx)  | dX %7.3f ms %5.0f GB/s  (relW a%.0e b%.0e c%.0e)\n",
               msDWo, gb(2, msDWo), okB ? "ok" : "BAD", msDWc, gb(2, msDWc), okC ? "ok" : "BAD",
               msDWo / msDWc, msDX, gb(2, msDX), relWa, relWb, relWc);
    };

    if (argc >= 2)
    {
        int K = atoi(argv[1]);
        int iters = argc >= 3 ? atoi(argv[2]) : 50;
        int warmup = argc >= 4 ? atoi(argv[3]) : 10;
        run_case(K, iters, warmup);
    }
    else
    {
        printf("1D depthwise BACKWARD (along W), NHWC, N=%d C=%d D=%d RX=%d\n", N, C, D, RX);
        for (int K = 3; K <= D - 1; K += 4)
            run_case(K, 50, 10);
    }

    cudaFree(d_x);
    cudaFree(d_v);
    cudaFree(d_dX);
    cudaFree(d_dW);
    cudaFree(d_w);
    cudaFree(d_wrev);
    return 0;
}
