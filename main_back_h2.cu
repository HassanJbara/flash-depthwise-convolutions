// A/B harness for the 1D depthwise conv BACKWARD pass, FP16 (half2) path (dw_1d_back.cuh):
//   A) fused    : dw1d_fused_back_h2      -> dX + dW in one pass (v loaded once, ~3x traffic)
//   B) separate : forward pipe-h2 (reversed w) for dX  +  register-tiled dw1d_dW_h2_r for dW
// half2 I/O with float2 accumulation (the forward h2 learning); the dW reduction runs into an
// fp32 scratch (dispatch_back_h2 down-converts it to fp16). Every result is checked against a
// CPU reference built from the SAME half-rounded inputs, then timed. GB/s uses each approach's
// own ideal fp16 traffic so it reads as achieved DRAM bandwidth; the head-to-head is ms + speedup.
//
// Build: nvcc -arch=sm_89 -O3 --use_fast_math -DNVAL=64 main_back_h2.cu -o /tmp/dwbackh2
//   (N=8 default keeps the CPU reference fast; use -DNVAL=64 for the honest DRAM numbers used
//    by the forward benchmarks — the fp16 working set is ~50MB > 48MB L2 at N=64.)
// Run:   /tmp/dwbackh2 [K] [iters] [warmup]      (no args -> sweeps K=3..127)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "kernels/dw_1d.cuh"
#include "kernels/dw_1d_back.cuh"

// ---- CPU reference: dW[K][C] and dX[N][D][D][C] from x, w, v (float; the half-rounded values) --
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
#define KCT 16 // register-tiled dW: kx taps per chunk (cap; dispatcher lowers it to keep 2 blocks/SM)
#endif
    constexpr int N = NVAL, C = 64, D = 128;
    const int RX = RXV;
    constexpr int KMAX = 128;

    const size_t tens = (size_t)N * D * D * C; // per-tensor element count
    // Draw float inputs, round to half; the CPU reference uses the half-rounded floats so the
    // only kernel/reference difference is accumulation (order + the final half store on dX).
    std::vector<float> hx(tens), hv(tens);
    std::vector<half> hxh(tens), hvh(tens);
    srand(1234);
    for (size_t i = 0; i < tens; ++i)
    {
        float rr = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        hxh[i] = __float2half(rr);
        hx[i] = __half2float(hxh[i]);
    }
    for (size_t i = 0; i < tens; ++i)
    {
        float rr = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        hvh[i] = __float2half(rr);
        hv[i] = __half2float(hvh[i]);
    }

    half *d_x, *d_v, *d_w, *d_wrev, *d_dX, *d_dWh;
    float *d_dWf; // fp32 scratch the dW kernels accumulate into
    cudaMalloc(&d_x, tens * 2);
    cudaMalloc(&d_v, tens * 2);
    cudaMalloc(&d_dX, tens * 2);
    cudaMalloc(&d_w, (size_t)KMAX * C * 2);
    cudaMalloc(&d_wrev, (size_t)KMAX * C * 2);
    cudaMalloc(&d_dWh, (size_t)KMAX * C * 2);
    cudaMalloc(&d_dWf, (size_t)KMAX * C * 4);
    cudaMemcpy(d_x, hxh.data(), tens * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, hvh.data(), tens * 2, cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    std::vector<float> hW_ref((size_t)KMAX * C), hX_ref(tens);
    std::vector<float> hWf((size_t)KMAX * C), hX(tens);
    std::vector<half> hWh((size_t)KMAX * C), hXh(tens);

    auto run_case = [&](int K, int iters, int warmup)
    {
        std::vector<float> hw((size_t)K * C);
        std::vector<half> hwh((size_t)K * C), hwrev((size_t)K * C);
        for (size_t i = 0; i < (size_t)K * C; ++i)
        {
            float rr = (rand() / (float)RAND_MAX) * 2.f - 1.f;
            hwh[i] = __float2half(rr);
            hw[i] = __half2float(hwh[i]);
        }
        for (int kx = 0; kx < K; ++kx)
            for (int c = 0; c < C; ++c)
                hwrev[(size_t)kx * C + c] = hwh[(size_t)(K - 1 - kx) * C + c]; // reversed -> forward gives dX
        cudaMemcpy(d_w, hwh.data(), (size_t)K * C * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wrev, hwrev.data(), (size_t)K * C * 2, cudaMemcpyHostToDevice);

        cpu_dw1d_back(hx.data(), hw.data(), hv.data(), hW_ref.data(), hX_ref.data(), N, C, D, K);
        std::vector<float> Wref(hW_ref.begin(), hW_ref.begin() + (size_t)K * C);

        // op lambdas (one launch each)
        constexpr int DBF = dw1d_dbf(D, RX);
        auto fused = [&]
        { dispatch_fused_back_h2<C, DBF, RX>(K, d_x, d_w, d_v, d_dWf, d_dX, N, D); };
        auto dX = [&]
        { dispatch_smem_pipe_h2_cd<C, D, RX>(K, d_v, d_wrev, d_dX, N); }; // forward(v, reversed w)
        auto dWo = [&]
        { dispatch_dW_h2<C, DBF, RX>(K, d_x, d_v, d_dWf, N, D); };
        auto dWc = [&]
        { dispatch_dW_h2_r<C, DBF, RX, KCT>(K, d_x, d_v, d_dWf, N, D); };

        auto check_dWf = [&](double &rel)
        {
            cudaMemcpy(hWf.data(), d_dWf, (size_t)K * C * 4, cudaMemcpyDeviceToHost);
            std::vector<float> W(hWf.begin(), hWf.begin() + (size_t)K * C);
            rel = rel_err(W, Wref);
        };
        auto check_dX = [&](double &rel)
        {
            cudaMemcpy(hXh.data(), d_dX, tens * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < tens; ++i)
                hX[i] = __half2float(hXh[i]);
            rel = rel_err(hX, hX_ref);
        };
        auto time_it = [&](auto &&fn, bool zero_dW)
        {
            for (int i = 0; i < warmup; ++i)
                fn();
            cudaDeviceSynchronize();
            if (zero_dW)
                cudaMemset(d_dWf, 0, (size_t)K * C * 4); // values accumulate over iters; ms unaffected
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
        double relWa, relXa, relWb, relXb, relWc, relXc, relWe;
        cudaMemset(d_dWf, 0, (size_t)K * C * 4);
        fused();
        cudaDeviceSynchronize();
        check_dWf(relWa);
        check_dX(relXa);
        cudaMemset(d_dWf, 0, (size_t)K * C * 4);
        dX();
        dWo();
        cudaDeviceSynchronize();
        check_dWf(relWb);
        check_dX(relXb);
        cudaMemset(d_dWf, 0, (size_t)K * C * 4);
        dX();
        dWc();
        cudaDeviceSynchronize();
        check_dWf(relWc);
        check_dX(relXc);
        // end-to-end (down-converted half dW + envelope selection) via dispatch_back_h2
        dispatch_back_h2<C, D, RX, KCT>(K, d_x, d_w, d_dX, d_dWh, d_v, N);
        cudaDeviceSynchronize();
        cudaMemcpy(hWh.data(), d_dWh, (size_t)K * C * 2, cudaMemcpyDeviceToHost);
        {
            std::vector<float> W((size_t)K * C);
            for (size_t i = 0; i < (size_t)K * C; ++i)
                W[i] = __half2float(hWh[i]);
            relWe = rel_err(W, Wref);
        }
        bool okA = relWa < 3e-3 && relXa < 8e-3; // fused (dX+dW, one pass), fp32-scratch dW
        bool okB = relWb < 3e-3 && relXb < 8e-3; // separate: forward dX + atomic dW
        bool okC = relWc < 3e-3 && relXc < 8e-3; // separate: forward dX + register-tiled dW
        bool okE = relWe < 1e-2;                 // end-to-end half dW (after down-convert)

        // ---- timings (isolate each kernel; separate total = dX + its dW) ----
        float msF = time_it(fused, true);
        float msDX = time_it(dX, false);
        float msDWo = time_it(dWo, true); // atomic-partial dW (reference)
        float msDWc = time_it(dWc, true); // register-tiled dW
        float msDWbest = msDWo < msDWc ? msDWo : msDWc;
        float msC = msDX + msDWbest; // separate path = forward dX + best dW
        float best = msF < msC ? msF : msC;

        const double data = (double)tens * 2; // one fp16 tensor in bytes
        auto gb = [&](double mult, float ms)
        { return mult * data / 1e6 / ms; };
        printf("K=%3d | fused %7.3f ms %5.0f %s | sepR %7.3f ms %5.0f %s | best %s (%.2fx vs fused) | e2e dW %s (relW %.0e)\n",
               K, msF, gb(3, msF), okA ? "ok" : "BAD",
               msC, gb(4, msC), okC ? "ok" : "BAD",
               best == msF ? "fused" : "sepR", msF / best, okE ? "ok" : "BAD", relWe);
        printf("        dW-only: atomic %7.3f ms %5.0f %s  rtile %7.3f ms %5.0f %s (%.2fx vs atomic)  | dX %7.3f ms %5.0f  (relW a%.0e c%.0e relX a%.0e c%.0e)\n",
               msDWo, gb(2, msDWo), okB ? "ok" : "BAD", msDWc, gb(2, msDWc), okC ? "ok" : "BAD",
               msDWo / msDWc,
               msDX, gb(2, msDX), relWa, relWc, relXa, relXc);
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
        printf("1D depthwise BACKWARD FP16 (along W), NHWC, N=%d C=%d D=%d RX=%d\n", N, C, D, RX);
        for (int K = 3; K <= D - 1; K += 4)
            run_case(K, 50, 10);
    }

    cudaFree(d_x);
    cudaFree(d_v);
    cudaFree(d_dX);
    cudaFree(d_w);
    cudaFree(d_wrev);
    cudaFree(d_dWh);
    cudaFree(d_dWf);
    return 0;
}
