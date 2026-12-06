#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/c/shim.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <tuple>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>

// Route the fused slab scratch through PyTorch's caching allocator (see dw_1d_fused.cuh).
template <class T>
static inline void dw1d_scratch_alloc(T **p, size_t bytes, cudaStream_t stream)
{
    *p = static_cast<T *>(c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(bytes, stream));
}
#define DW1D_SCRATCH_ALLOC(pp, bytes, stream) dw1d_scratch_alloc((pp), (bytes), (stream))
#define DW1D_SCRATCH_FREE(p, stream) c10::cuda::CUDACachingAllocator::raw_delete((p))

#include "../kernels/common.cuh"
#include "../kernels/bwd/dw_1d_f32_back.cuh"
#include "../kernels/bwd/dw_1d_half_back.cuh"
#include "../kernels/dw_1d_fused.cuh"

// Optional slab-size override for the fused W->H path (tuning/benchmarking): DW1D_FUSED_SB=<n>.
// Read once; <=0 or unset keeps the built-in heuristic.
static int dw1d_fused_sb_override()
{
    static const int sb = []
    {
        const char *v = std::getenv("DW1D_FUSED_SB");
        return v ? std::atoi(v) : 0;
    }();
    return sb;
}

// Pure slab-size rule (powers of two in [1, 32]). The fused path pays off only when HBM is slow
// relative to the per-slab fixed costs (launches, W->H drain): measured on L4 (300 GB/s), fused
// with L2-resident slabs is up to 2x faster than separate, while on A100 (1.55 TB/s) reuse never
// wins and the whole-batch slab (SB=32, launch amortization) is fastest. With slow HBM, the best
// SB on L4 keeps each slab buffer (mid, and dmid in the backward) at ~L2/6.
static inline int dw1d_fused_sb_rule(long long l2_bytes, double hbm_gbs, long long plane_bytes)
{
    if (hbm_gbs <= 0.0 || hbm_gbs > 1000.0 || l2_bytes <= 0 || plane_bytes <= 0)
        return 32;
    const long long fit = (l2_bytes / 6) / plane_bytes;
    int sb = 1;
    while (sb < 32 && 2LL * sb <= fit)
        sb *= 2;
    return sb;
}

// SB for the current device, unless DW1D_FUSED_SB overrides it. plane_bytes = one W-pass
// intermediate plane (H * Wout * C * sizeof(E)).
static int dw1d_fused_sb(int device, long long plane_bytes)
{
    if (dw1d_fused_sb_override() > 0)
        return dw1d_fused_sb_override();
    static long long l2[64];
    static double bw[64];
    if (device < 0 || device >= 64)
        return 32;
    if (l2[device] == 0)
    {
        int l2b = 0, clk_khz = 0, bus_bits = 0;
        cudaDeviceGetAttribute(&l2b, cudaDevAttrL2CacheSize, device);
        cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, device);
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
        bw[device] = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9; // DDR: 2 transfers per clock
        l2[device] = l2b > 0 ? l2b : -1;
    }
    return dw1d_fused_sb_rule(l2[device], bw[device], plane_bytes);
}

// 16-bit element type E (half / __nv_bfloat16) -> torch dtype + c10 storage type.
template <typename E>
struct Dw1dTorchType;
template <>
struct Dw1dTorchType<float>
{
    static constexpr auto kType = torch::headeronly::ScalarType::Float;
    using C10 = float;
};
template <>
struct Dw1dTorchType<half>
{
    static constexpr auto kType = torch::headeronly::ScalarType::Half;
    using C10 = c10::Half;
};
template <>
struct Dw1dTorchType<__nv_bfloat16>
{
    static constexpr auto kType = torch::headeronly::ScalarType::BFloat16;
    using C10 = c10::BFloat16;
};

template <typename E>
static inline const E *dw1d_cptr(const torch::stable::Tensor &t)
{
    return reinterpret_cast<const E *>(t.const_data_ptr<typename Dw1dTorchType<E>::C10>());
}

template <typename E>
static inline E *dw1d_mptr(torch::stable::Tensor &t)
{
    return reinterpret_cast<E *>(t.mutable_data_ptr<typename Dw1dTorchType<E>::C10>());
}

using Dw1dForwardResult = std::tuple<torch::stable::Tensor, std::optional<torch::stable::Tensor>>;
static void dw1d_check_channels(int channels)
{
    STD_TORCH_CHECK(dw1d_channels_supported(channels), "C must be 3 or follow the compiled channel range: ",
                    DW1D_C_MIN, " + n * ", DW1D_C_STEP, " up to ", DW1D_C_MAX);
}

using Dw1dBackwardResult = std::tuple<torch::stable::Tensor, torch::stable::Tensor,
                                    std::optional<torch::stable::Tensor>>;
using Dw1dFusedBackwardResult = std::tuple<torch::stable::Tensor, torch::stable::Tensor,
                                         torch::stable::Tensor, std::optional<torch::stable::Tensor>,
                                         std::optional<torch::stable::Tensor>>;

static std::optional<torch::stable::Tensor> dw1d_bias(
    const torch::stable::Tensor &x, const std::optional<torch::stable::Tensor> &bias)
{
    if (!bias)
        return std::nullopt;
    STD_TORCH_CHECK(bias->dim() == 1 && bias->size(0) == x.size(x.dim() - 1), "bias must have shape (C,)");
    STD_TORCH_CHECK(bias->device() == x.device() && bias->scalar_type() == x.scalar_type(),
                    "bias must match the input device and dtype");
    return torch::stable::contiguous(*bias);
}

static std::optional<torch::stable::Tensor> dw1d_bias_gradient(const torch::stable::Tensor &x, bool requested)
{
    if (!requested)
        return std::nullopt;
    return torch::stable::empty(std::vector<int64_t>{x.size(x.dim() - 1)}, x.scalar_type(), std::nullopt, x.device());
}

static std::optional<torch::stable::Tensor> dw1d_save(const torch::stable::Tensor &out, int64_t activation, bool save)
{
    STD_TORCH_CHECK(activation >= 0 && activation <= 2, "activation must be 0 (none), 1 (relu), or 2 (silu)");
    if (activation && save)
        return torch::stable::empty_like(out);
    return std::nullopt;
}

static std::optional<torch::stable::Tensor> dw1d_saved(const torch::stable::Tensor &grad,
                                                       const std::optional<torch::stable::Tensor> &state, int64_t activation)
{
    STD_TORCH_CHECK(activation >= 0 && activation <= 2, "Invalid activation");
    if (!activation)
        return std::nullopt;
    STD_TORCH_CHECK(state.has_value(), "Activated backward requires saved preactivation");
    STD_TORCH_CHECK(state->sizes() == grad.sizes() && state->device() == grad.device() && state->scalar_type() == grad.scalar_type(), "Preactivation must match gradient shape, device, and dtype");
    return torch::stable::contiguous(*state);
}

// Spatial extents in memory order (2D {H,W}, 3D {Z,H,W}) -- the layout the kernels index with.
static inline int dw1d_spatial_of(const torch::stable::Tensor &x, bool use_3d, int *sp)
{
    const int rank = use_3d ? 3 : 2;
    for (int i = 0; i < rank; ++i)
        sp[i] = (int)x.size(1 + i);
    return rank;
}

// ---- f32 ops (guarded by DW1D_DTYPES_F32 from the DW1D_DTYPES build filter; the h2
// template ops below are guarded per-dtype at their implicit instantiations, and all
// guards mirror gen_slices.py's family filter so a reduced wheel links) -------------
#if DW1D_DTYPES_F32
Dw1dForwardResult dw_1d_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width), 1 (height), or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int D = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    // Working axis is the tensor dim whose extent shrinks to Dout at stride>1: for 2D
    // (N,H,W,C) that's dim 2 (W) or dim 1 (H); for 3D (N,Z,H,W,C) dim 3 (W), 2 (H), 1 (Z).
    const int working_dim = rank - axis;
    const int Dout = dw1d_stride_dout(D, (int)stride);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    float *out_ptr = out.mutable_data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_save(out, activation, save);
    auto bias_contig = dw1d_bias(x, bias);
    dispatch_smem_f32_mt(C, sp, rank, K, x_ptr, w_ptr, out_ptr, N, stream, dw_axis, (int)stride,
                         static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<float>(*state) : nullptr,
                         bias_contig ? dw1d_cptr<float>(*bias_contig) : nullptr);
    return {out, state};
}

#if DW1D_CAUSAL
Dw1dForwardResult dw_1d_causal_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1, "Expected x to have shape (N, 1, L, C)");
    STD_TORCH_CHECK(w.dim() == 2, "Expected w to have shape (K, C)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    const int N = x_contig.size(0);
    const int L = x_contig.size(2);
    const int C = x_contig.size(3);
    const int K = w_contig.size(0);
    STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
    dw1d_check_channels(C);
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX,
                    "K must be in [", DW1D_K_MIN, ", ", DW1D_K_MAX, "]");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C)");

    const int sp[2] = {1, L};
    torch::stable::Tensor out = torch::stable::empty(
        x_contig.sizes(), x_contig.scalar_type(), std::nullopt, x_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
    auto state = dw1d_save(out, activation, save);
    auto bias_contig = dw1d_bias(x, bias);
    dispatch_smem_f32_causal_mt(C, sp, 2, K, x_contig.const_data_ptr<float>(),
                                w_contig.const_data_ptr<float>(), out.mutable_data_ptr<float>(),
                                N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<float>(*state) : nullptr,
                                bias_contig ? dw1d_cptr<float>(*bias_contig) : nullptr);
    return {out, state};
}

Dw1dBackwardResult dw_1d_causal_back_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt, const bool bias_grad = false)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device() == x.device() && grad.device() == x.device());
    STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1, "Expected x to have shape (N, 1, L, C)");
    STD_TORCH_CHECK(grad.dim() == 4 && grad.sizes() == x.sizes(), "Expected grad to match x");
    STD_TORCH_CHECK(w.dim() == 2, "Expected w to have shape (K, C)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    const int N = x_contig.size(0);
    const int L = x_contig.size(2);
    const int C = x_contig.size(3);
    const int K = w_contig.size(0);
    STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
    dw1d_check_channels(C);
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX,
                    "K must be in [", DW1D_K_MIN, ", ", DW1D_K_MAX, "]");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C)");

    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    const int sp[2] = {1, L};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
    cudaMemsetAsync(dW.mutable_data_ptr<float>(), 0, (size_t)K * C * sizeof(float), stream);
    auto state = dw1d_saved(grad, preactivation, activation);
    auto dbias = dw1d_bias_gradient(x, bias_grad);
    if (dbias)
        cudaMemsetAsync(dw1d_mptr<float>(*dbias), 0, (size_t)C * sizeof(float), stream);
    dispatch_dX_f32_causal_mt(C, sp, 2, K, w_contig.const_data_ptr<float>(),
                              grad_contig.const_data_ptr<float>(), dX.mutable_data_ptr<float>(),
                              N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<float>(*state) : nullptr);
    dispatch_dW_f32_r_causal_mt(C, sp, 2, K, x_contig.const_data_ptr<float>(),
                                grad_contig.const_data_ptr<float>(), dW.mutable_data_ptr<float>(),
                                N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<float>(*state) : nullptr,
                                dbias ? dw1d_mptr<float>(*dbias) : nullptr);
    return {dX, dW, dbias};
}
#endif // DW1D_CAUSAL
#endif // DW1D_DTYPES_F32

#if DW1D_CAUSAL
template <typename E>
Dw1dForwardResult dw_1d_causal_cuda_h2(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device() == x.device());
    STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1, "Expected x to have shape (N, 1, L, C)");
    STD_TORCH_CHECK(w.dim() == 2, "Expected w to have shape (K, C)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    const int N = x_contig.size(0);
    const int L = x_contig.size(2);
    const int C = x_contig.size(3);
    const int K = w_contig.size(0);
    STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
    dw1d_check_channels(C);
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX,
                    "K must be in [", DW1D_K_MIN, ", ", DW1D_K_MAX, "]");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C)");

    const int sp[2] = {1, L};
    torch::stable::Tensor out = torch::stable::empty(
        x_contig.sizes(), x_contig.scalar_type(), std::nullopt, x_contig.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
    auto state = dw1d_save(out, activation, save);
    auto bias_contig = dw1d_bias(x, bias);
    dispatch_smem_pipe_h2_causal_mt(C, sp, 2, K, dw1d_cptr<E>(x_contig),
                                    dw1d_cptr<E>(w_contig), dw1d_mptr<E>(out),
                                    N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<E>(*state) : nullptr,
                                    bias_contig ? dw1d_cptr<E>(*bias_contig) : nullptr);
    return {out, state};
}

template <typename E>
Dw1dBackwardResult dw_1d_causal_back_cuda_h2(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt, const bool bias_grad = false)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(grad.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device() == x.device() && grad.device() == x.device());
    STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1, "Expected x to have shape (N, 1, L, C)");
    STD_TORCH_CHECK(grad.dim() == 4 && grad.sizes() == x.sizes(), "Expected grad to match x");
    STD_TORCH_CHECK(w.dim() == 2, "Expected w to have shape (K, C)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    const int N = x_contig.size(0);
    const int L = x_contig.size(2);
    const int C = x_contig.size(3);
    const int K = w_contig.size(0);
    STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
    dw1d_check_channels(C);
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX,
                    "K must be in [", DW1D_K_MIN, ", ", DW1D_K_MAX, "]");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C)");

    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    const int sp[2] = {1, L};
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
    auto state = dw1d_saved(grad, preactivation, activation);
    auto dbias = dw1d_bias_gradient(x, bias_grad);
    float *dWf = nullptr;
    const long long count = (long long)K * C;
    const long long total = count + (dbias ? C : 0);
    cudaMallocAsync(&dWf, total * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, total * sizeof(float), stream);
    dispatch_dX_h2_causal_mt(C, sp, 2, K, dw1d_cptr<E>(w_contig),
                             dw1d_cptr<E>(grad_contig), dw1d_mptr<E>(dX),
                             N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<E>(*state) : nullptr);
    dispatch_dW_h2_r_causal_mt(C, sp, 2, K, dw1d_cptr<E>(x_contig),
                               dw1d_cptr<E>(grad_contig), dWf,
                               N, stream, Dw1dAxis::W, 1, static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<E>(*state) : nullptr,
                               dbias ? dWf + count : nullptr);
    if (dbias)
        dw1d_cast_gradients<<<(total + 255) / 256, 256, 0, stream>>>(dWf, dw1d_mptr<E>(dW), count, dw1d_mptr<E>(*dbias), C);
    else
        dw1d_cast_f32_to<<<(count + 255) / 256, 256, 0, stream>>>(dWf, dw1d_mptr<E>(dW), count);
    cudaFreeAsync(dWf, stream);
    return {dX, dW, dbias};
}

#endif // DW1D_CAUSAL

#if DW1D_DTYPES_F32
Dw1dForwardResult dw_1d_fused_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false,
    const int64_t stride_w = 1,
    const int64_t stride_h = 1,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_h = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w_w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w_h.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_h.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w_w.dim() == 2);
    STD_TORCH_CHECK(w_h.dim() == 2);
    STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4, "stride_w must be an integer in [1, 4]");
    STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4, "stride_h must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0, "H and W must be positive integers");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
    const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[rank] = Wout;
    out_sizes[rank - 1] = Hout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_w_ptr = w_w_contig.const_data_ptr<float>();
    const float *w_h_ptr = w_h_contig.const_data_ptr<float>();
    float *out_ptr = out.mutable_data_ptr<float>();

    // Slab size from L2 size and HBM bandwidth (see dw1d_fused_sb_rule).
    const int SBsel = dw1d_fused_sb(x.get_device_index(), (long long)sp[rank - 2] * Wout * C * (long long)sizeof(float));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_save(out, activation, save);
    auto bias_w_contig = dw1d_bias(x, bias_w);
    auto bias_h_contig = dw1d_bias(x, bias_h);
    dispatch_fused_wh(C, sp, rank, K, (int)stride_w, (int)stride_h, x_ptr, w_w_ptr, w_h_ptr, out_ptr, N, stream, SBsel,
                      static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<float>(*state) : nullptr,
                      bias_w_contig ? dw1d_cptr<float>(*bias_w_contig) : nullptr,
                      bias_h_contig ? dw1d_cptr<float>(*bias_h_contig) : nullptr);
    return {out, state};
}
#endif // DW1D_DTYPES_F32

#if DW1D_DTYPES_F32
Dw1dFusedBackwardResult dw_1d_fused_back_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false,
    const int64_t stride_w = 1,
    const int64_t stride_h = 1, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const bool bias_grad_w = false, const bool bias_grad_h = false)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w_w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w_h.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_h.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w_w.dim() == 2);
    STD_TORCH_CHECK(w_h.dim() == 2);
    STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4, "stride_w must be an integer in [1, 4]");
    STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4, "stride_h must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW_w = torch::stable::empty_like(w_w_contig);
    torch::stable::Tensor dW_h = torch::stable::empty_like(w_h_contig);

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_w_ptr = w_w_contig.const_data_ptr<float>();
    const float *w_h_ptr = w_h_contig.const_data_ptr<float>();
    const float *grad_ptr = grad_contig.const_data_ptr<float>();
    float *dX_ptr = dX.mutable_data_ptr<float>();
    float *dW_w_ptr = dW_w.mutable_data_ptr<float>();
    float *dW_h_ptr = dW_h.mutable_data_ptr<float>();

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0, "H and W must be positive integers");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(0) == K && w_h_contig.size(1) == C, "Expected w_h to have shape (K, C) matching w_w");

    const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
    const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
    STD_TORCH_CHECK(grad_contig.size(rank) == Wout, "Expected grad's W extent to be ", Wout, " (W=", sp[rank - 1], ", stride_w=", stride_w, "), but got ", grad_contig.size(rank));
    STD_TORCH_CHECK(grad_contig.size(rank - 1) == Hout, "Expected grad's H extent to be ", Hout, " (H=", sp[rank - 2], ", stride_h=", stride_h, "), but got ", grad_contig.size(rank - 1));

    // Slab size from L2 size and HBM bandwidth (see dw1d_fused_sb_rule).
    const int SB = dw1d_fused_sb(x.get_device_index(), (long long)sp[rank - 2] * Wout * C * (long long)sizeof(float));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_saved(grad, preactivation, activation);
    auto bias_w_contig = dw1d_bias(x, bias_w);
    auto dbias_w = dw1d_bias_gradient(x, bias_grad_w);
    auto dbias_h = dw1d_bias_gradient(x, bias_grad_h);
    dispatch_fused_wh_back(C, sp, rank, K, (int)stride_w, (int)stride_h, x_ptr, w_w_ptr, w_h_ptr, grad_ptr, dX_ptr, dW_w_ptr, dW_h_ptr, N, stream, SB,
                           static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<float>(*state) : nullptr,
                           bias_w_contig ? dw1d_cptr<float>(*bias_w_contig) : nullptr,
                           dbias_w ? dw1d_mptr<float>(*dbias_w) : nullptr, dbias_h ? dw1d_mptr<float>(*dbias_h) : nullptr);
    return {dX, dW_w, dW_h, dbias_w, dbias_h};
}
#endif // DW1D_DTYPES_F32

#if DW1D_DTYPES_F32
Dw1dBackwardResult dw_1d_back_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis,
    const bool use_3d = false,
    const int64_t stride = 1, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt, const bool bias_grad = false)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width) or 1 (height) or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    const float *grad_ptr = grad_contig.const_data_ptr<float>();
    float *dW_ptr = dW.mutable_data_ptr<float>();
    float *dX_ptr = dX.mutable_data_ptr<float>();

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int D = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Dout = dw1d_stride_dout(D, (int)stride);
    STD_TORCH_CHECK(grad_contig.size(working_dim) == Dout, "Expected grad's working axis to have extent ", Dout, " (D=", D, ", stride=", stride, "), but got ", grad_contig.size(working_dim));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_saved(grad, preactivation, activation);
    auto dbias = dw1d_bias_gradient(x, bias_grad);
    dispatch_back_f32(C, sp, rank, K, x_ptr, w_ptr, dX_ptr, dW_ptr, grad_ptr, N, stream, dw_axis, true, (int)stride,
                      static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<float>(*state) : nullptr,
                      dbias ? dw1d_mptr<float>(*dbias) : nullptr);
    return {dX, dW, dbias};
}
#endif // DW1D_DTYPES_F32

// ---- transposed / upsampling 1D depthwise ----------------------------------------------
// The dX backward gather IS the strided transposed conv (every (opos,kx) maps to exactly one
// ipos = opos*S + kx - r), so this reuses dw1d_dX_f32 unchanged -- no weight flip, no new
// slices. Dout = (D-1)/S + 1 is not invertible (S candidates), hence the explicit
// output_padding, matching F.conv_transpose*d: out = (Din-1)*S + 1 + output_padding for odd K
// with padding = K/2. Requiring output_padding < stride is exactly what makes the round trip
// dw1d_stride_dout(out, S) == Din hold.
static inline int dw1d_transposed_out(int Din, int stride, int output_padding)
{
    return (Din - 1) * stride + 1 + output_padding;
}

#if DW1D_DTYPES_F32
torch::stable::Tensor dw_1d_transposed_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1,
    const int64_t output_padding = 0)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width), 1 (height), or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");
    STD_TORCH_CHECK(output_padding >= 0 && output_padding < stride, "output_padding must be in [0, stride)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int Din = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(Din > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Dfull = dw1d_transposed_out(Din, (int)stride, (int)output_padding);

    // The kernel indexes its D-space from the OUTPUT extents; only the working entry differs.
    int sp_out[3];
    for (int i = 0; i < rank; ++i)
        sp_out[i] = sp[i];
    sp_out[rank - 1 - axis] = Dfull;

    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dfull;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    float *out_ptr = out.mutable_data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    // x occupies the gather's `v` (Dout-space) slot; `out` its dX (D-space) slot.
    dispatch_dX_f32_mt(C, sp_out, rank, K, w_ptr, x_ptr, out_ptr, N, stream, dw_axis, (int)stride);
    return out;
}
#endif // DW1D_DTYPES_F32

// Backward of the transposed op: grad_x is the PLAIN forward conv of grad (the transposed
// conv's adjoint), and grad_w reuses the dW reduction with x := grad (D-space) and
// v := the transposed op's input (Dout-space).
#if DW1D_DTYPES_F32
std::tuple<torch::stable::Tensor, torch::stable::Tensor> dw_1d_transposed_back_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis,
    const bool use_3d = false,
    const int64_t stride = 1)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Float);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width) or 1 (height) or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    // grad lives in the transposed op's OUTPUT (D) space, which is what both kernels index.
    int sp[3];
    const int rank = dw1d_spatial_of(grad_contig, use_3d, sp);

    int N = x_contig.size(0);
    int Dfull = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(Dfull > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Din = dw1d_stride_dout(Dfull, (int)stride);
    STD_TORCH_CHECK(x_contig.size(working_dim) == Din, "Expected x's working axis to have extent ", Din, " for grad extent ", Dfull, " at stride ", stride, ", but got ", x_contig.size(working_dim));

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    const float *grad_ptr = grad_contig.const_data_ptr<float>();
    float *dW_ptr = dW.mutable_data_ptr<float>();
    float *dX_ptr = dX.mutable_data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_smem_f32_mt(C, sp, rank, K, grad_ptr, w_ptr, dX_ptr, N, stream, dw_axis, (int)stride);
    // The dW router accumulates with atomicAdd and does NOT zero (only dispatch_back_f32 does).
    cudaMemsetAsync(dW_ptr, 0, (size_t)K * C * sizeof(float), stream);
    dispatch_dW_f32_r_mt(C, sp, rank, K, grad_ptr, x_ptr, dW_ptr, N, stream, dw_axis, (int)stride);
    return std::make_tuple(dX, dW);
}
#endif // DW1D_DTYPES_F32

template <typename E>
Dw1dForwardResult dw_1d_cuda_h2(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width) or 1 (height) or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int D = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Dout = dw1d_stride_dout(D, (int)stride);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_ptr = dw1d_cptr<E>(w_contig);
    E *out_ptr = dw1d_mptr<E>(out);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_save(out, activation, save);
    auto bias_contig = dw1d_bias(x, bias);
    dispatch_smem_pipe_h2_mt(C, sp, rank, K, x_ptr, w_ptr, out_ptr, N, stream, dw_axis, (int)stride,
                             static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<E>(*state) : nullptr,
                             bias_contig ? dw1d_cptr<E>(*bias_contig) : nullptr);
    return {out, state};
}

template <typename E>
Dw1dForwardResult dw_1d_fused_h2_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false,
    const int64_t stride_w = 1,
    const int64_t stride_h = 1,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_h = std::nullopt)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w_w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w_h.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_h.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w_w.dim() == 2);
    STD_TORCH_CHECK(w_h.dim() == 2);
    STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4, "stride_w must be an integer in [1, 4]");
    STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4, "stride_h must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0, "H and W must be positive integers");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
    const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[rank] = Wout;
    out_sizes[rank - 1] = Hout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_w_ptr = dw1d_cptr<E>(w_w_contig);
    const E *w_h_ptr = dw1d_cptr<E>(w_h_contig);
    E *out_ptr = dw1d_mptr<E>(out);

    // Slab size from L2 size and HBM bandwidth (see dw1d_fused_sb_rule).
    const int SBsel = dw1d_fused_sb(x.get_device_index(), (long long)sp[rank - 2] * Wout * C * (long long)sizeof(E));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_save(out, activation, save);
    auto bias_w_contig = dw1d_bias(x, bias_w);
    auto bias_h_contig = dw1d_bias(x, bias_h);
    dispatch_fused_wh_h2(C, sp, rank, K, (int)stride_w, (int)stride_h, x_ptr, w_w_ptr, w_h_ptr, out_ptr, N, stream, SBsel,
                         static_cast<Dw1dActivation>(activation), state ? dw1d_mptr<E>(*state) : nullptr,
                         bias_w_contig ? dw1d_cptr<E>(*bias_w_contig) : nullptr,
                         bias_h_contig ? dw1d_cptr<E>(*bias_h_contig) : nullptr);
    return {out, state};
}

template <typename E>
Dw1dFusedBackwardResult dw_1d_fused_back_h2_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false,
    const int64_t stride_w = 1,
    const int64_t stride_h = 1, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const bool bias_grad_w = false, const bool bias_grad_h = false)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w_w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w_h.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(grad.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w_h.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w_w.dim() == 2);
    STD_TORCH_CHECK(w_h.dim() == 2);
    STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4, "stride_w must be an integer in [1, 4]");
    STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4, "stride_h must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW_w = torch::stable::empty_like(w_w_contig);
    torch::stable::Tensor dW_h = torch::stable::empty_like(w_h_contig);

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_w_ptr = dw1d_cptr<E>(w_w_contig);
    const E *w_h_ptr = dw1d_cptr<E>(w_h_contig);
    const E *grad_ptr = dw1d_cptr<E>(grad_contig);
    E *dX_ptr = dw1d_mptr<E>(dX);
    E *dW_w_ptr = dw1d_mptr<E>(dW_w);
    E *dW_h_ptr = dw1d_mptr<E>(dW_h);

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0, "H and W must be positive integers");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
    const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
    STD_TORCH_CHECK(grad_contig.size(rank) == Wout, "Expected grad's W extent to be ", Wout, " (W=", sp[rank - 1], ", stride_w=", stride_w, "), but got ", grad_contig.size(rank));
    STD_TORCH_CHECK(grad_contig.size(rank - 1) == Hout, "Expected grad's H extent to be ", Hout, " (H=", sp[rank - 2], ", stride_h=", stride_h, "), but got ", grad_contig.size(rank - 1));

    // Slab size from L2 size and HBM bandwidth (see dw1d_fused_sb_rule).
    const int SB = dw1d_fused_sb(x.get_device_index(), (long long)sp[rank - 2] * Wout * C * (long long)sizeof(E));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_saved(grad, preactivation, activation);
    auto bias_w_contig = dw1d_bias(x, bias_w);
    auto dbias_w = dw1d_bias_gradient(x, bias_grad_w);
    auto dbias_h = dw1d_bias_gradient(x, bias_grad_h);
    dispatch_fused_wh_back_h2(C, sp, rank, K, (int)stride_w, (int)stride_h, x_ptr, w_w_ptr, w_h_ptr, grad_ptr, dX_ptr, dW_w_ptr, dW_h_ptr, N, stream, SB,
                              static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<E>(*state) : nullptr,
                              bias_w_contig ? dw1d_cptr<E>(*bias_w_contig) : nullptr,
                              dbias_w ? dw1d_mptr<E>(*dbias_w) : nullptr, dbias_h ? dw1d_mptr<E>(*dbias_h) : nullptr);
    return {dX, dW_w, dW_h, dbias_w, dbias_h};
}

template <typename E>
Dw1dBackwardResult dw_1d_back_cuda_h2(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis,
    const bool use_3d = false,
    const int64_t stride = 1, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt, const bool bias_grad = false)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(grad.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width) or 1 (height)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_ptr = dw1d_cptr<E>(w_contig);
    const E *grad_ptr = dw1d_cptr<E>(grad_contig);
    E *dW_ptr = dw1d_mptr<E>(dW);
    E *dX_ptr = dw1d_mptr<E>(dX);

    int N = x_contig.size(0);
    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);
    int D = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Dout = dw1d_stride_dout(D, (int)stride);
    STD_TORCH_CHECK(grad_contig.size(working_dim) == Dout, "Expected grad's working axis to have extent ", Dout, " (D=", D, ", stride=", stride, "), but got ", grad_contig.size(working_dim));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    auto state = dw1d_saved(grad, preactivation, activation);
    auto dbias = dw1d_bias_gradient(x, bias_grad);
    dispatch_back_h2_mt(C, sp, rank, K, x_ptr, w_ptr, dX_ptr, dW_ptr, grad_ptr, N, stream, dw_axis, (int)stride,
                        static_cast<Dw1dActivation>(activation), state ? dw1d_cptr<E>(*state) : nullptr,
                        dbias ? dw1d_mptr<E>(*dbias) : nullptr);
    return {dX, dW, dbias};
}

// ---- transposed / upsampling, 16-bit (mirrors the f32 pair above) ---------------------
template <typename E>
torch::stable::Tensor dw_1d_transposed_h2_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1,
    const int64_t output_padding = 0)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width), 1 (height), or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");
    STD_TORCH_CHECK(output_padding >= 0 && output_padding < stride, "output_padding must be in [0, stride)");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    int sp[3];
    const int rank = dw1d_spatial_of(x_contig, use_3d, sp);

    int N = x_contig.size(0);
    int Din = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(Din > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Dfull = dw1d_transposed_out(Din, (int)stride, (int)output_padding);

    int sp_out[3];
    for (int i = 0; i < rank; ++i)
        sp_out[i] = sp[i];
    sp_out[rank - 1 - axis] = Dfull;

    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dfull;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_ptr = dw1d_cptr<E>(w_contig);
    E *out_ptr = dw1d_mptr<E>(out);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_dX_h2_mt(C, sp_out, rank, K, w_ptr, x_ptr, out_ptr, N, stream, dw_axis, (int)stride);
    return out;
}

template <typename E>
std::tuple<torch::stable::Tensor, torch::stable::Tensor> dw_1d_transposed_back_h2_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis,
    const bool use_3d = false,
    const int64_t stride = 1)
{
    STD_TORCH_CHECK(x.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(w.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(grad.scalar_type() == Dw1dTorchType<E>::kType);
    STD_TORCH_CHECK(x.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(w.device().type() == torch::headeronly::DeviceType::CUDA);
    STD_TORCH_CHECK(grad.device().type() == torch::headeronly::DeviceType::CUDA);
    if (use_3d)
    {
        STD_TORCH_CHECK(x.dim() == 5, "Expected 5D input for 3D mode, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 5, "Expected 5D grad for 3D mode, but got ", grad.dim(), "D");
    }
    else
    {
        STD_TORCH_CHECK(x.dim() == 4, "Expected 4D input, but got ", x.dim(), "D");
        STD_TORCH_CHECK(grad.dim() == 4, "Expected 4D grad, but got ", grad.dim(), "D");
    }
    STD_TORCH_CHECK(w.dim() == 2);
    STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2, "axis must be 0 (width) or 1 (height) or 2 (depth)");
    STD_TORCH_CHECK(axis != 2 || use_3d, "axis=2 (depth) is only valid for 3D mode");
    STD_TORCH_CHECK(stride >= 1 && stride <= 4, "stride must be an integer in [1, 4]");

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_contig = torch::stable::contiguous(w);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
    Dw1dAxis dw_axis = (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H
                                                               : Dw1dAxis::Z;

    int sp[3];
    const int rank = dw1d_spatial_of(grad_contig, use_3d, sp);

    int N = x_contig.size(0);
    int Dfull = sp[rank - 1 - axis];
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    dw1d_check_channels(C);
    STD_TORCH_CHECK(Dfull > 0, "D must be a positive integer");
    STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX, "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = rank - axis;
    const int Din = dw1d_stride_dout(Dfull, (int)stride);
    STD_TORCH_CHECK(x_contig.size(working_dim) == Din, "Expected x's working axis to have extent ", Din, " for grad extent ", Dfull, " at stride ", stride, ", but got ", x_contig.size(working_dim));

    const E *x_ptr = dw1d_cptr<E>(x_contig);
    const E *w_ptr = dw1d_cptr<E>(w_contig);
    const E *grad_ptr = dw1d_cptr<E>(grad_contig);
    E *dX_ptr = dw1d_mptr<E>(dX);
    E *dW_ptr = dw1d_mptr<E>(dW);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_smem_pipe_h2_mt(C, sp, rank, K, grad_ptr, w_ptr, dX_ptr, N, stream, dw_axis, (int)stride);

    // The 16-bit dW reduction must accumulate in fp32 (thousands of split-K partials), so it runs
    // into a scratch buffer that is down-converted at the end.
    float *dWf = nullptr;
    cudaMallocAsync(&dWf, (size_t)K * C * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)K * C * sizeof(float), stream);
    dispatch_dW_h2_r_mt(C, sp, rank, K, grad_ptr, x_ptr, dWf, N, stream, dw_axis, (int)stride);
    const long long n = (long long)K * C;
    const int nthr = 256, nblk = (int)((n + nthr - 1) / nthr);
    dw1d_cast_f32_to<<<nblk, nthr, 0, stream>>>(dWf, dW_ptr, n);
    cudaFreeAsync(dWf, stream);
    return std::make_tuple(dX, dW);
}

STABLE_TORCH_LIBRARY(flash_depthwise, m)
{
#if DW1D_DTYPES_F32
    m.def("dw_1d(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
#if DW1D_CAUSAL
    m.def("dw_1d_causal(Tensor x, Tensor w, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_causal_back(Tensor grad, Tensor x, Tensor w, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
#endif
#endif
#if DW1D_DTYPES_FP16
#if DW1D_CAUSAL
    m.def("dw_1d_causal_half(Tensor x, Tensor w, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_causal_back_half(Tensor grad, Tensor x, Tensor w, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
#endif
    m.def("dw_1d_half_pipe(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_fused_half(Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, bool save=False, Tensor? bias_w=None, Tensor? bias_h=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_fused_back_half(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, Tensor? preactivation=None, Tensor? bias_w=None, bool bias_grad_w=False, bool bias_grad_h=False) -> (Tensor, Tensor, Tensor, Tensor?, Tensor?)");
    m.def("dw_1d_back_half(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
    m.def("dw_1d_transposed_half(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int output_padding=0) -> Tensor");
    m.def("dw_1d_transposed_back_half(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> (Tensor, Tensor)");
#endif
#if DW1D_DTYPES_F32
    m.def("dw_1d_fused(Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, bool save=False, Tensor? bias_w=None, Tensor? bias_h=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_fused_back(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, Tensor? preactivation=None, Tensor? bias_w=None, bool bias_grad_w=False, bool bias_grad_h=False) -> (Tensor, Tensor, Tensor, Tensor?, Tensor?)");
    m.def("dw_1d_back(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
    m.def("dw_1d_transposed(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int output_padding=0) -> Tensor");
    m.def("dw_1d_transposed_back(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> (Tensor, Tensor)");
#endif
#if DW1D_DTYPES_BF16
#if DW1D_CAUSAL
    m.def("dw_1d_causal_bf16(Tensor x, Tensor w, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_causal_back_bf16(Tensor grad, Tensor x, Tensor w, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
#endif
    m.def("dw_1d_bf16(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_fused_bf16(Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, bool save=False, Tensor? bias_w=None, Tensor? bias_h=None) -> (Tensor, Tensor?)");
    m.def("dw_1d_fused_back_bf16(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, bool use_3d, int stride_w=1, int stride_h=1, int activation=0, Tensor? preactivation=None, Tensor? bias_w=None, bool bias_grad_w=False, bool bias_grad_h=False) -> (Tensor, Tensor, Tensor, Tensor?, Tensor?)");
    m.def("dw_1d_back_bf16(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int activation=0, Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, Tensor?)");
    m.def("dw_1d_transposed_bf16(Tensor x, Tensor w, int axis, bool use_3d, int stride=1, int output_padding=0) -> Tensor");
    m.def("dw_1d_transposed_back_bf16(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> (Tensor, Tensor)");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(flash_depthwise, CUDA, m)
{
#if DW1D_DTYPES_F32
    m.impl("dw_1d", TORCH_BOX(&dw_1d_cuda));
#if DW1D_CAUSAL
    m.impl("dw_1d_causal", TORCH_BOX(&dw_1d_causal_cuda));
    m.impl("dw_1d_causal_back", TORCH_BOX(&dw_1d_causal_back_cuda));
#endif
#endif
#if DW1D_DTYPES_FP16
#if DW1D_CAUSAL
    m.impl("dw_1d_causal_half", TORCH_BOX(&dw_1d_causal_cuda_h2<half>));
    m.impl("dw_1d_causal_back_half", TORCH_BOX(&dw_1d_causal_back_cuda_h2<half>));
#endif
    m.impl("dw_1d_half_pipe", TORCH_BOX(&dw_1d_cuda_h2<half>));
    m.impl("dw_1d_fused_half", TORCH_BOX(&dw_1d_fused_h2_cuda<half>));
    m.impl("dw_1d_fused_back_half", TORCH_BOX(&dw_1d_fused_back_h2_cuda<half>));
    m.impl("dw_1d_back_half", TORCH_BOX(&dw_1d_back_cuda_h2<half>));
    m.impl("dw_1d_transposed_half", TORCH_BOX(&dw_1d_transposed_h2_cuda<half>));
    m.impl("dw_1d_transposed_back_half", TORCH_BOX(&dw_1d_transposed_back_h2_cuda<half>));
#endif
#if DW1D_DTYPES_F32
    m.impl("dw_1d_fused", TORCH_BOX(&dw_1d_fused_cuda));
    m.impl("dw_1d_fused_back", TORCH_BOX(&dw_1d_fused_back_cuda));
    m.impl("dw_1d_back", TORCH_BOX(&dw_1d_back_cuda));
    m.impl("dw_1d_transposed", TORCH_BOX(&dw_1d_transposed_cuda));
    m.impl("dw_1d_transposed_back", TORCH_BOX(&dw_1d_transposed_back_cuda));
#endif
#if DW1D_DTYPES_BF16
#if DW1D_CAUSAL
    m.impl("dw_1d_causal_bf16", TORCH_BOX(&dw_1d_causal_cuda_h2<__nv_bfloat16>));
    m.impl("dw_1d_causal_back_bf16", TORCH_BOX(&dw_1d_causal_back_cuda_h2<__nv_bfloat16>));
#endif
    m.impl("dw_1d_bf16", TORCH_BOX(&dw_1d_cuda_h2<__nv_bfloat16>));
    m.impl("dw_1d_fused_bf16", TORCH_BOX(&dw_1d_fused_h2_cuda<__nv_bfloat16>));
    m.impl("dw_1d_fused_back_bf16", TORCH_BOX(&dw_1d_fused_back_h2_cuda<__nv_bfloat16>));
    m.impl("dw_1d_back_bf16", TORCH_BOX(&dw_1d_back_cuda_h2<__nv_bfloat16>));
    m.impl("dw_1d_transposed_bf16", TORCH_BOX(&dw_1d_transposed_h2_cuda<__nv_bfloat16>));
    m.impl("dw_1d_transposed_back_bf16", TORCH_BOX(&dw_1d_transposed_back_h2_cuda<__nv_bfloat16>));
#endif
}