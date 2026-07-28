#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#include "kernels/fused_dw_1d.cuh"

#ifndef SB_DEF
#define SB_DEF 2 // slab size (images) for the L2-resident two-pass; override with -DSB_DEF=N
#endif

// ---- host reference: separable depthwise, W conv then H conv ----------------
// Mirrors the device path exactly: first a 1D depthwise along W (within each row),
// then a 1D depthwise along H (within each image), both zero-padded at the borders.
// w_w and w_h are independent tap sets. Layout is NHWC: idx = ((n*D + h)*D + w)*C + c.
static void cpu_fused_wh(const float *x, const float *w_w, const float *w_h,
                         float *out, int N, int C, int D, int K)
{
    const int r = K / 2;
    std::vector<float> mid((size_t)N * D * D * C);

    // pass 1: convolve along width
    for (int n = 0; n < N; ++n)
        for (int h = 0; h < D; ++h)
            for (int w = 0; w < D; ++w)
                for (int c = 0; c < C; ++c)
                {
                    float s = 0.f;
                    for (int kx = 0; kx < K; ++kx)
                    {
                        int gcol = w + kx - r;
                        if (gcol >= 0 && gcol < D)
                            s += x[((long long)(n * D + h) * D + gcol) * C + c] * w_w[kx * C + c];
                    }
                    mid[((long long)(n * D + h) * D + w) * C + c] = s;
                }

    // pass 2: convolve along height
    for (int n = 0; n < N; ++n)
        for (int h = 0; h < D; ++h)
            for (int w = 0; w < D; ++w)
                for (int c = 0; c < C; ++c)
                {
                    float s = 0.f;
                    for (int ky = 0; ky < K; ++ky)
                    {
                        int grow = h + ky - r;
                        if (grow >= 0 && grow < D)
                            s += mid[((long long)(n * D + grow) * D + w) * C + c] * w_h[ky * C + c];
                    }
                    out[((long long)(n * D + h) * D + w) * C + c] = s;
                }
}

int main(int argc, char **argv)
{
#ifndef NVAL
#define NVAL 8
#endif
    constexpr int N = NVAL, C = 64, D = 128;
    constexpr double TOL = 2e-3; // relative tolerance (two-stage fp32 accumulation)

    // input on host
    std::vector<float> hx((size_t)N * D * D * C), ho(hx.size()), ho2(hx.size());
    srand(1234);
    for (auto &v : hx)
        v = (rand() / (float)RAND_MAX) * 2.f - 1.f;

    // device buffers: input, intermediate (two-pass), output
    float *dx, *dmid, *dof, *dw_w, *dw_h;
    cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dmid, hx.size() * 4);
    cudaMalloc(&dof, hx.size() * 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);

    auto run_case = [&](int K, int iters, int warmup)
    {
        const int REF_KHI = 23; // CPU ref is O(N*D*D*C*K): only compute/validate for small K
        const bool do_ref = (K <= REF_KHI);

        // independent width / height tap sets
        std::vector<float> hw_w((size_t)K * C), hw_h((size_t)K * C);
        for (auto &v : hw_w)
            v = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        for (auto &v : hw_h)
            v = (rand() / (float)RAND_MAX) * 2.f - 1.f;
        cudaMalloc(&dw_w, hw_w.size() * 4);
        cudaMalloc(&dw_h, hw_h.size() * 4);
        cudaMemcpy(dw_w, hw_w.data(), hw_w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw_h, hw_h.data(), hw_h.size() * 4, cudaMemcpyHostToDevice);

        // CPU reference (only for K within the fused range)
        std::vector<float> ref;
        double maxref = 1e-9;
        if (do_ref)
        {
            ref.resize(hx.size());
            cpu_fused_wh(hx.data(), hw_w.data(), hw_h.data(), ref.data(), N, C, D, K);
            for (size_t i = 0; i < ref.size(); ++i)
                maxref = std::max(maxref, (double)std::fabs(ref[i]));
        }

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        // logical (input + output) traffic; two-pass moves ~2x this, ideal fusion ~1x
        double bytes = 2.0 * (double)N * C * D * D * 4.0;

        // ---- baseline whole-batch two-pass: W (dx->dmid) then H (dmid->dof), no L2 blocking.
        //      Uses the SAME unified dw1d_f32 (axis=W then axis=H) as the fused path below, so the
        //      only thing the comparison measures is the slab/L2 reuse, not a kernel difference.
        cudaMemset(dof, 0, hx.size() * 4);
        cudaMemset(dmid, 0, hx.size() * 4);
        for (int i = 0; i < warmup; ++i)
            dispatch_smem_f32(C, D, K, dx, dw_w, dmid, N, 0, Dw1dAxis::W);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i)
            dispatch_smem_f32(C, D, K, dx, dw_w, dmid, N, 0, Dw1dAxis::W);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_w = 0;
        cudaEventElapsedTime(&ms_w, e0, e1);
        ms_w /= iters;
        for (int i = 0; i < warmup; ++i)
            dispatch_smem_f32(C, D, K, dmid, dw_h, dof, N, 0, Dw1dAxis::H);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i)
            dispatch_smem_f32(C, D, K, dmid, dw_h, dof, N, 0, Dw1dAxis::H);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_h = 0;
        cudaEventElapsedTime(&ms_h, e0, e1);
        ms_h /= iters;
        float ms_two = ms_w + ms_h;
        cudaMemcpy(ho.data(), dof, hx.size() * 4, cudaMemcpyDeviceToHost); // whole-batch output
        double maxo = 1e-9;
        for (size_t i = 0; i < ho.size(); ++i)
            maxo = std::max(maxo, (double)std::fabs(ho[i]));
        double rt = 0;
        bool ok_two = true;
        if (do_ref)
        {
            for (size_t i = 0; i < ref.size(); ++i)
                rt = std::max(rt, (double)std::fabs(ho[i] - ref[i]));
            rt /= maxref;
            ok_two = rt < TOL;
        }

        // ---- fused separable W->H: ONE call. dispatch_fused_wh internally slab-blocks the batch
        //      through a small L2-resident scratch (SB images) so each slab's W-pass output never
        //      round-trips DRAM before its H-pass. Same flat-in-K unified kernel under the hood;
        //      the caller sees none of the slabbing, scratch, or two-pass split.
        auto fused_pass = [&]()
        { dispatch_fused_wh<SB_DEF>(C, D, K, dx, dw_w, dw_h, dof, N); };
        for (int i = 0; i < warmup; ++i)
            fused_pass();
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i)
            fused_pass();
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_fused = 0;
        cudaEventElapsedTime(&ms_fused, e0, e1);
        ms_fused /= iters;
        cudaMemcpy(ho2.data(), dof, hx.size() * 4, cudaMemcpyDeviceToHost);
        double rs = 0; // fused must reproduce the whole-batch two-pass output
        for (size_t i = 0; i < ho2.size(); ++i)
            rs = std::max(rs, (double)std::fabs(ho2[i] - ho[i]));
        rs /= maxo;
        bool ok_fused = rs < TOL;

        double gb2 = bytes / 1e6 / ms_two;
        double gbf = bytes / 1e6 / ms_fused;
        printf("K=%3d | 2pass %6.4f ms %5.1f GB/s %s | fused %6.4f ms %5.1f %s (%.2fx)\n",
               K, ms_two, gb2, do_ref ? (ok_two ? "ok" : "BAD") : "\u2014",
               ms_fused, gbf, ok_fused ? "ok" : "BAD", ms_two / ms_fused);

        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dw_w);
        cudaFree(dw_h);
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
        printf("separable depthwise W->H: whole-batch 2pass vs fused (internal L2-slab), NHWC (N=%d C=%d D=%d)\n", N, C, D);
        int Ks[] = {3, 7, 11, 15, 19, 23, 31, 47, 63, 79, 95, 111, 127};
        for (int K : Ks)
            run_case(K, 50, 10);
    }

    cudaFree(dx);
    cudaFree(dmid);
    cudaFree(dof);
    return 0;
}
