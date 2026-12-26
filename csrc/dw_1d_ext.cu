#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>

#include <cstdlib>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

// Route scratch buffers through PyTorch's caching allocator (see
// dw_1d_fused.cuh).
template <class T>
static inline void dw1d_scratch_alloc(T **p, size_t bytes,
                                      cudaStream_t stream) {
  *p = static_cast<T *>(
      c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(bytes, stream));
}
#define DW1D_SCRATCH_ALLOC(pp, bytes, stream)                                  \
  dw1d_scratch_alloc((pp), (bytes), (stream))
#define DW1D_SCRATCH_FREE(p, stream)                                           \
  c10::cuda::CUDACachingAllocator::raw_delete((p))

#include "../kernels/common.cuh"

#include "../kernels/bwd/dw_1d_f32_back.cuh"
#include "../kernels/bwd/dw_1d_half_back.cuh"
#include "../kernels/dw_1d_fused.cuh"

// Optional slab-size override for the fused W->H path (tuning/benchmarking):
// DW1D_FUSED_SB=<n>. Read once; <=0 or unset keeps the built-in heuristic.
static int dw1d_fused_sb_override() {
  static const int sb = [] {
    const char *v = std::getenv("DW1D_FUSED_SB");
    return v ? std::atoi(v) : 0;
  }();
  return sb;
}

// Pure slab-size rule (powers of two in [1, 32]). The fused path pays off only
// when HBM is slow relative to per-slab fixed costs: on L4 (300 GB/s),
// L2-resident slabs (~L2/6 per buffer) win; on A100 (>1 TB/s), whole-batch
// SB=32 wins.
static inline int dw1d_fused_sb_rule(long long l2_bytes, double hbm_gbs,
                                     long long plane_bytes) {
  if (hbm_gbs <= 0.0 || hbm_gbs > 1000.0 || l2_bytes <= 0 || plane_bytes <= 0)
    return 32;
  const long long fit = (l2_bytes / 6) / plane_bytes;
  int sb = 1;
  while (sb < 32 && 2LL * sb <= fit)
    sb *= 2;
  return sb;
}

static int dw1d_fused_sb(int device, long long plane_bytes) {
  if (dw1d_fused_sb_override() > 0)
    return dw1d_fused_sb_override();
  static long long l2[64];
  static double bw[64];
  if (device < 0 || device >= 64)
    return 32;
  if (l2[device] == 0) {
    int l2b = 0, clk_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&l2b, cudaDevAttrL2CacheSize, device);
    cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, device);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
    bw[device] = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;
    l2[device] = l2b > 0 ? l2b : -1;
  }
  return dw1d_fused_sb_rule(l2[device], bw[device], plane_bytes);
}

template <typename E> struct Dw1dTorchType;
template <> struct Dw1dTorchType<float> {
  static constexpr auto kType = torch::headeronly::ScalarType::Float;
  using C10 = float;
};
template <> struct Dw1dTorchType<half> {
  static constexpr auto kType = torch::headeronly::ScalarType::Half;
  using C10 = c10::Half;
};
template <> struct Dw1dTorchType<__nv_bfloat16> {
  static constexpr auto kType = torch::headeronly::ScalarType::BFloat16;
  using C10 = c10::BFloat16;
};

template <typename E> struct Dw1dTypeTag {
  using type = E;
};

template <typename Fn>
static auto dw1d_dispatch_dtype(torch::headeronly::ScalarType dtype, Fn &&fn) {
  switch (dtype) {
#if DW1D_DTYPES_F32
  case torch::headeronly::ScalarType::Float:
    return fn(Dw1dTypeTag<float>{});
#endif
#if DW1D_DTYPES_FP16
  case torch::headeronly::ScalarType::Half:
    return fn(Dw1dTypeTag<half>{});
#endif
#if DW1D_DTYPES_BF16
  case torch::headeronly::ScalarType::BFloat16:
    return fn(Dw1dTypeTag<__nv_bfloat16>{});
#endif
  default:
    throw std::runtime_error(
        "Unsupported or uncompiled dtype for flash_depthwise");
  }
}

template <typename E>
static inline const E *dw1d_cptr(const torch::stable::Tensor &t) {
  return reinterpret_cast<const E *>(
      t.const_data_ptr<typename Dw1dTorchType<E>::C10>());
}

template <typename E> static inline E *dw1d_mptr(torch::stable::Tensor &t) {
  return reinterpret_cast<E *>(
      t.mutable_data_ptr<typename Dw1dTorchType<E>::C10>());
}

using Dw1dForwardResult =
    std::tuple<torch::stable::Tensor, std::optional<torch::stable::Tensor>>;
using Dw1dBackwardResult =
    std::tuple<torch::stable::Tensor, torch::stable::Tensor,
               std::optional<torch::stable::Tensor>>;
using Dw1dFusedBackwardResult =
    std::tuple<torch::stable::Tensor, torch::stable::Tensor,
               torch::stable::Tensor, std::optional<torch::stable::Tensor>,
               std::optional<torch::stable::Tensor>>;

static void dw1d_check_channels(int channels) {
  STD_TORCH_CHECK(dw1d_channels_supported(channels),
                  "C must be 3 or follow the compiled channel range: ",
                  DW1D_C_MIN, " + n * ", DW1D_C_STEP, " up to ", DW1D_C_MAX);
}

static Dw1dAxis dw1d_parse_axis(int axis, int64_t ndim) {
  STD_TORCH_CHECK(axis == 0 || axis == 1 || axis == 2,
                  "axis must be 0 (width), 1 (height), or 2 (depth)");
  STD_TORCH_CHECK(axis != 2 || ndim == 5,
                  "axis=2 (depth) is only valid for 5D input");
  return (axis == 0) ? Dw1dAxis::W : (axis == 1) ? Dw1dAxis::H : Dw1dAxis::Z;
}

template <typename E>
static void dw1d_check_tensor(const torch::stable::Tensor &t) {
  STD_TORCH_CHECK(t.scalar_type() == Dw1dTorchType<E>::kType);
  STD_TORCH_CHECK(t.device().type() == torch::headeronly::DeviceType::CUDA);
}

static int dw1d_check_weight(const torch::stable::Tensor &w, int C,
                             const char *name = "w") {
  STD_TORCH_CHECK(w.dim() == 2, "Expected ", name, " to have shape (K, C)");
  int K = w.size(0);
  STD_TORCH_CHECK(K >= DW1D_K_MIN && K <= DW1D_K_MAX,
                  "K must be >= ", DW1D_K_MIN, ", and <= ", DW1D_K_MAX);
  STD_TORCH_CHECK(w.size(1) == C, "Expected ", name,
                  " to have shape (K, C), but got (", w.size(0), ", ",
                  w.size(1), ")");
  return K;
}

static std::optional<torch::stable::Tensor>
dw1d_bias(const torch::stable::Tensor &x,
          const std::optional<torch::stable::Tensor> &bias) {
  if (!bias)
    return std::nullopt;
  STD_TORCH_CHECK(bias->dim() == 1 && bias->size(0) == x.size(x.dim() - 1),
                  "bias must have shape (C,)");
  STD_TORCH_CHECK(bias->device() == x.device() &&
                      bias->scalar_type() == x.scalar_type(),
                  "bias must match the input device and dtype");
  return torch::stable::contiguous(*bias);
}

static std::optional<torch::stable::Tensor>
dw1d_bias_gradient(const torch::stable::Tensor &x, bool requested) {
  if (!requested)
    return std::nullopt;
  return torch::stable::empty(std::vector<int64_t>{x.size(x.dim() - 1)},
                              x.scalar_type(), std::nullopt, x.device());
}

static std::optional<torch::stable::Tensor>
dw1d_save(const torch::stable::Tensor &out, int64_t activation, bool save) {
  STD_TORCH_CHECK(activation >= 0 && activation <= 2,
                  "activation must be 0 (none), 1 (relu), or 2 (silu)");
  if (activation && save)
    return torch::stable::empty_like(out);
  return std::nullopt;
}

static std::optional<torch::stable::Tensor>
dw1d_saved(const torch::stable::Tensor &grad,
           const std::optional<torch::stable::Tensor> &state,
           int64_t activation) {
  STD_TORCH_CHECK(activation >= 0 && activation <= 2, "Invalid activation");
  if (!activation)
    return std::nullopt;
  STD_TORCH_CHECK(state.has_value(),
                  "Activated backward requires saved preactivation");
  STD_TORCH_CHECK(state->sizes() == grad.sizes() &&
                      state->device() == grad.device() &&
                      state->scalar_type() == grad.scalar_type(),
                  "Preactivation must match gradient shape, device, and dtype");
  return torch::stable::contiguous(*state);
}

// Spatial extents in memory order (2D {H,W}, 3D {Z,H,W}).
static inline int dw1d_spatial_of(const torch::stable::Tensor &x, int *sp) {
  const int rank = (int)x.dim() - 2;
  for (int i = 0; i < rank; ++i)
    sp[i] = (int)x.size(1 + i);
  return rank;
}

static inline int dw1d_transposed_out(int Din, int stride, int output_padding) {
  return (Din - 1) * stride + 1 + output_padding;
}

// ---- single-axis forward & backward ----------------------------------------

template <typename E>
static Dw1dForwardResult
dw_1d_cuda(const torch::stable::Tensor &x, const torch::stable::Tensor &w,
           const int axis = 0, const int64_t stride = 1,
           const int64_t activation = 0, const bool save = false,
           const std::optional<torch::stable::Tensor> &bias = std::nullopt) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  Dw1dAxis dw_axis = dw1d_parse_axis(axis, x.dim());
  STD_TORCH_CHECK(stride >= 1 && stride <= 4,
                  "stride must be an integer in [1, 4]");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);

  int sp[3];
  const int rank = dw1d_spatial_of(x_contig, sp);
  const int N = x_contig.size(0);
  const int D = sp[rank - 1 - axis];
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(D > 0, "D must be a positive integer");
  const int K = dw1d_check_weight(w_contig, C);

  const int working_dim = rank - axis;
  const int Dout = dw1d_stride_dout(D, (int)stride);
  std::vector<int64_t> out_sizes(x_contig.sizes().begin(),
                                 x_contig.sizes().end());
  out_sizes[working_dim] = Dout;
  torch::stable::Tensor out = torch::stable::empty(
      out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_save(out, activation, save);
  auto bias_contig = dw1d_bias(x, bias);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_smem_f32_mt(
        C, sp, rank, K, dw1d_cptr<float>(x_contig), dw1d_cptr<float>(w_contig),
        dw1d_mptr<float>(out), N, stream, dw_axis, (int)stride, act,
        state ? dw1d_mptr<float>(*state) : nullptr,
        bias_contig ? dw1d_cptr<float>(*bias_contig) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_smem_pipe_h2_mt(
        C, sp, rank, K, dw1d_cptr<E>(x_contig), dw1d_cptr<E>(w_contig),
        dw1d_mptr<E>(out), N, stream, dw_axis, (int)stride, act,
        state ? dw1d_mptr<E>(*state) : nullptr,
        bias_contig ? dw1d_cptr<E>(*bias_contig) : nullptr);
#endif
  }
  return {out, state};
}

template <typename E>
static Dw1dBackwardResult dw_1d_back_cuda(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int axis, const int64_t stride = 1,
    const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const bool bias_grad = false) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  dw1d_check_tensor<E>(grad);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  STD_TORCH_CHECK(grad.dim() == x.dim(), "Expected ", x.dim(),
                  "D grad, but got ", grad.dim(), "D");
  Dw1dAxis dw_axis = dw1d_parse_axis(axis, x.dim());
  STD_TORCH_CHECK(stride >= 1 && stride <= 4,
                  "stride must be an integer in [1, 4]");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);
  torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
  torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
  torch::stable::Tensor dW = torch::stable::empty_like(w_contig);

  int sp[3];
  const int rank = dw1d_spatial_of(x_contig, sp);
  const int N = x_contig.size(0);
  const int D = sp[rank - 1 - axis];
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(D > 0, "D must be a positive integer");
  const int K = dw1d_check_weight(w_contig, C);

  const int working_dim = rank - axis;
  const int Dout = dw1d_stride_dout(D, (int)stride);
  STD_TORCH_CHECK(grad_contig.size(working_dim) == Dout,
                  "Expected grad's working axis to have extent ", Dout,
                  " (D=", D, ", stride=", stride, "), but got ",
                  grad_contig.size(working_dim));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_saved(grad, preactivation, activation);
  auto dbias = dw1d_bias_gradient(x, bias_grad);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_back_f32(C, sp, rank, K, dw1d_cptr<float>(x_contig),
                      dw1d_cptr<float>(w_contig), dw1d_mptr<float>(dX),
                      dw1d_mptr<float>(dW), dw1d_cptr<float>(grad_contig), N,
                      stream, dw_axis, true, (int)stride, act,
                      state ? dw1d_cptr<float>(*state) : nullptr,
                      dbias ? dw1d_mptr<float>(*dbias) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_back_h2_mt(C, sp, rank, K, dw1d_cptr<E>(x_contig),
                        dw1d_cptr<E>(w_contig), dw1d_mptr<E>(dX),
                        dw1d_mptr<E>(dW), dw1d_cptr<E>(grad_contig), N, stream,
                        dw_axis, (int)stride, act,
                        state ? dw1d_cptr<E>(*state) : nullptr,
                        dbias ? dw1d_mptr<E>(*dbias) : nullptr);
#endif
  }
  return {dX, dW, dbias};
}

// ---- causal 1D forward & backward ------------------------------------------

#if DW1D_CAUSAL
template <typename E>
static Dw1dForwardResult dw_1d_causal_cuda(
    const torch::stable::Tensor &x, const torch::stable::Tensor &w,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  STD_TORCH_CHECK(w.device() == x.device());
  STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1,
                  "Expected x to have shape (N, 1, L, C)");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);
  const int N = x_contig.size(0);
  const int L = x_contig.size(2);
  const int C = x_contig.size(3);
  STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
  dw1d_check_channels(C);
  const int K = dw1d_check_weight(w_contig, C);

  const int sp[2] = {1, L};
  torch::stable::Tensor out =
      torch::stable::empty(x_contig.sizes(), x_contig.scalar_type(),
                           std::nullopt, x_contig.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_save(out, activation, save);
  auto bias_contig = dw1d_bias(x, bias);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_smem_f32_causal_mt(
        C, sp, 2, K, dw1d_cptr<float>(x_contig), dw1d_cptr<float>(w_contig),
        dw1d_mptr<float>(out), N, stream, Dw1dAxis::W, 1, act,
        state ? dw1d_mptr<float>(*state) : nullptr,
        bias_contig ? dw1d_cptr<float>(*bias_contig) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_smem_pipe_h2_causal_mt(
        C, sp, 2, K, dw1d_cptr<E>(x_contig), dw1d_cptr<E>(w_contig),
        dw1d_mptr<E>(out), N, stream, Dw1dAxis::W, 1, act,
        state ? dw1d_mptr<E>(*state) : nullptr,
        bias_contig ? dw1d_cptr<E>(*bias_contig) : nullptr);
#endif
  }
  return {out, state};
}

template <typename E>
static Dw1dBackwardResult dw_1d_causal_back_cuda(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const bool bias_grad = false) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  dw1d_check_tensor<E>(grad);
  STD_TORCH_CHECK(w.device() == x.device() && grad.device() == x.device());
  STD_TORCH_CHECK(x.dim() == 4 && x.size(1) == 1,
                  "Expected x to have shape (N, 1, L, C)");
  STD_TORCH_CHECK(grad.dim() == 4 && grad.sizes() == x.sizes(),
                  "Expected grad to match x");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);
  torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
  const int N = x_contig.size(0);
  const int L = x_contig.size(2);
  const int C = x_contig.size(3);
  STD_TORCH_CHECK(N > 0 && L > 0, "N and L must be positive");
  dw1d_check_channels(C);
  const int K = dw1d_check_weight(w_contig, C);

  torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
  torch::stable::Tensor dW = torch::stable::empty_like(w_contig);
  const int sp[2] = {1, L};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_saved(grad, preactivation, activation);
  auto dbias = dw1d_bias_gradient(x, bias_grad);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    cudaMemsetAsync(dw1d_mptr<float>(dW), 0, (size_t)K * C * sizeof(float),
                    stream);
    if (dbias)
      cudaMemsetAsync(dw1d_mptr<float>(*dbias), 0, (size_t)C * sizeof(float),
                      stream);
    dispatch_dX_f32_causal_mt(C, sp, 2, K, dw1d_cptr<float>(w_contig),
                              dw1d_cptr<float>(grad_contig),
                              dw1d_mptr<float>(dX), N, stream, Dw1dAxis::W, 1,
                              act, state ? dw1d_cptr<float>(*state) : nullptr);
    dispatch_dW_f32_r_causal_mt(C, sp, 2, K, dw1d_cptr<float>(x_contig),
                                dw1d_cptr<float>(grad_contig),
                                dw1d_mptr<float>(dW), N, stream, Dw1dAxis::W, 1,
                                act, state ? dw1d_cptr<float>(*state) : nullptr,
                                dbias ? dw1d_mptr<float>(*dbias) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    float *dWf = nullptr;
    const long long count = (long long)K * C;
    const long long total = count + (dbias ? C : 0);
    DW1D_SCRATCH_ALLOC(&dWf, (size_t)total * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)total * sizeof(float), stream);
    dispatch_dX_h2_causal_mt(C, sp, 2, K, dw1d_cptr<E>(w_contig),
                             dw1d_cptr<E>(grad_contig), dw1d_mptr<E>(dX), N,
                             stream, Dw1dAxis::W, 1, act,
                             state ? dw1d_cptr<E>(*state) : nullptr);
    dispatch_dW_h2_r_causal_mt(
        C, sp, 2, K, dw1d_cptr<E>(x_contig), dw1d_cptr<E>(grad_contig), dWf, N,
        stream, Dw1dAxis::W, 1, act, state ? dw1d_cptr<E>(*state) : nullptr,
        dbias ? dWf + count : nullptr);
    if (dbias)
      dw1d_cast_gradients<<<(total + 255) / 256, 256, 0, stream>>>(
          dWf, dw1d_mptr<E>(dW), count, dw1d_mptr<E>(*dbias), C);
    else
      dw1d_cast_f32_to<<<(count + 255) / 256, 256, 0, stream>>>(
          dWf, dw1d_mptr<E>(dW), count);
    DW1D_SCRATCH_FREE(dWf, stream);
#endif
  }
  return {dX, dW, dbias};
}
#endif // DW1D_CAUSAL

// ---- fused W->H forward & backward -----------------------------------------

template <typename E>
static Dw1dForwardResult dw_1d_fused_cuda(
    const torch::stable::Tensor &x, const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h, const int64_t stride_w = 1,
    const int64_t stride_h = 1, const int64_t activation = 0,
    const bool save = false,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_h = std::nullopt) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w_w);
  dw1d_check_tensor<E>(w_h);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4,
                  "stride_w must be an integer in [1, 4]");
  STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4,
                  "stride_h must be an integer in [1, 4]");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
  torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);

  int sp[3];
  const int rank = dw1d_spatial_of(x_contig, sp);
  const int N = x_contig.size(0);
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0,
                  "H and W must be positive integers");
  const int K = dw1d_check_weight(w_w_contig, C, "w_w");
  STD_TORCH_CHECK(w_h_contig.dim() == 2 && w_h_contig.size(0) == K &&
                      w_h_contig.size(1) == C,
                  "Expected w_h to have shape (K, C) matching w_w");

  const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
  const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
  std::vector<int64_t> out_sizes(x_contig.sizes().begin(),
                                 x_contig.sizes().end());
  out_sizes[rank] = Wout;
  out_sizes[rank - 1] = Hout;
  torch::stable::Tensor out = torch::stable::empty(
      out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

  const int SBsel =
      dw1d_fused_sb(x.get_device_index(),
                    (long long)sp[rank - 2] * Wout * C * (long long)sizeof(E));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_save(out, activation, save);
  auto bias_w_contig = dw1d_bias(x, bias_w);
  auto bias_h_contig = dw1d_bias(x, bias_h);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_fused_wh(
        C, sp, rank, K, (int)stride_w, (int)stride_h,
        dw1d_cptr<float>(x_contig), dw1d_cptr<float>(w_w_contig),
        dw1d_cptr<float>(w_h_contig), dw1d_mptr<float>(out), N, stream, SBsel,
        act, state ? dw1d_mptr<float>(*state) : nullptr,
        bias_w_contig ? dw1d_cptr<float>(*bias_w_contig) : nullptr,
        bias_h_contig ? dw1d_cptr<float>(*bias_h_contig) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_fused_wh_h2(
        C, sp, rank, K, (int)stride_w, (int)stride_h, dw1d_cptr<E>(x_contig),
        dw1d_cptr<E>(w_w_contig), dw1d_cptr<E>(w_h_contig), dw1d_mptr<E>(out),
        N, stream, SBsel, act, state ? dw1d_mptr<E>(*state) : nullptr,
        bias_w_contig ? dw1d_cptr<E>(*bias_w_contig) : nullptr,
        bias_h_contig ? dw1d_cptr<E>(*bias_h_contig) : nullptr);
#endif
  }
  return {out, state};
}

template <typename E>
static Dw1dFusedBackwardResult dw_1d_fused_back_cuda(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w, const torch::stable::Tensor &w_h,
    const int64_t stride_w = 1, const int64_t stride_h = 1,
    const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const bool bias_grad_w = false, const bool bias_grad_h = false) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w_w);
  dw1d_check_tensor<E>(w_h);
  dw1d_check_tensor<E>(grad);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  STD_TORCH_CHECK(grad.dim() == x.dim(), "Expected ", x.dim(),
                  "D grad, but got ", grad.dim(), "D");
  STD_TORCH_CHECK(stride_w >= 1 && stride_w <= 4,
                  "stride_w must be an integer in [1, 4]");
  STD_TORCH_CHECK(stride_h >= 1 && stride_h <= 4,
                  "stride_h must be an integer in [1, 4]");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
  torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
  torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
  torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
  torch::stable::Tensor dW_w = torch::stable::empty_like(w_w_contig);
  torch::stable::Tensor dW_h = torch::stable::empty_like(w_h_contig);

  int sp[3];
  const int rank = dw1d_spatial_of(x_contig, sp);
  const int N = x_contig.size(0);
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(sp[rank - 1] > 0 && sp[rank - 2] > 0,
                  "H and W must be positive integers");
  const int K = dw1d_check_weight(w_w_contig, C, "w_w");
  STD_TORCH_CHECK(w_h_contig.dim() == 2 && w_h_contig.size(0) == K &&
                      w_h_contig.size(1) == C,
                  "Expected w_h to have shape (K, C) matching w_w");

  const int Wout = dw1d_stride_dout(sp[rank - 1], (int)stride_w);
  const int Hout = dw1d_stride_dout(sp[rank - 2], (int)stride_h);
  STD_TORCH_CHECK(grad_contig.size(rank) == Wout,
                  "Expected grad's W extent to be ", Wout, " (W=", sp[rank - 1],
                  ", stride_w=", stride_w, "), but got ",
                  grad_contig.size(rank));
  STD_TORCH_CHECK(grad_contig.size(rank - 1) == Hout,
                  "Expected grad's H extent to be ", Hout, " (H=", sp[rank - 2],
                  ", stride_h=", stride_h, "), but got ",
                  grad_contig.size(rank - 1));

  const int SB =
      dw1d_fused_sb(x.get_device_index(),
                    (long long)sp[rank - 2] * Wout * C * (long long)sizeof(E));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());
  auto state = dw1d_saved(grad, preactivation, activation);
  auto bias_w_contig = dw1d_bias(x, bias_w);
  auto dbias_w = dw1d_bias_gradient(x, bias_grad_w);
  auto dbias_h = dw1d_bias_gradient(x, bias_grad_h);
  const auto act = static_cast<Dw1dActivation>(activation);

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_fused_wh_back(
        C, sp, rank, K, (int)stride_w, (int)stride_h,
        dw1d_cptr<float>(x_contig), dw1d_cptr<float>(w_w_contig),
        dw1d_cptr<float>(w_h_contig), dw1d_cptr<float>(grad_contig),
        dw1d_mptr<float>(dX), dw1d_mptr<float>(dW_w), dw1d_mptr<float>(dW_h), N,
        stream, SB, act, state ? dw1d_cptr<float>(*state) : nullptr,
        bias_w_contig ? dw1d_cptr<float>(*bias_w_contig) : nullptr,
        dbias_w ? dw1d_mptr<float>(*dbias_w) : nullptr,
        dbias_h ? dw1d_mptr<float>(*dbias_h) : nullptr);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_fused_wh_back_h2(
        C, sp, rank, K, (int)stride_w, (int)stride_h, dw1d_cptr<E>(x_contig),
        dw1d_cptr<E>(w_w_contig), dw1d_cptr<E>(w_h_contig),
        dw1d_cptr<E>(grad_contig), dw1d_mptr<E>(dX), dw1d_mptr<E>(dW_w),
        dw1d_mptr<E>(dW_h), N, stream, SB, act,
        state ? dw1d_cptr<E>(*state) : nullptr,
        bias_w_contig ? dw1d_cptr<E>(*bias_w_contig) : nullptr,
        dbias_w ? dw1d_mptr<E>(*dbias_w) : nullptr,
        dbias_h ? dw1d_mptr<E>(*dbias_h) : nullptr);
#endif
  }
  return {dX, dW_w, dW_h, dbias_w, dbias_h};
}

// ---- transposed / upsampling 1D depthwise ----------------------------------
// The dX backward gather IS the strided transposed conv (every (opos,kx) maps
// to exactly one ipos = opos*S + kx - r), so forward reuses dw1d_dX_* unchanged
// and backward reuses the plain forward conv (for grad_x) + dW reduction.

template <typename E>
static torch::stable::Tensor
dw_1d_transposed_cuda(const torch::stable::Tensor &x,
                      const torch::stable::Tensor &w, const int axis = 0,
                      const int64_t stride = 1,
                      const int64_t output_padding = 0) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  Dw1dAxis dw_axis = dw1d_parse_axis(axis, x.dim());
  STD_TORCH_CHECK(stride >= 1 && stride <= 4,
                  "stride must be an integer in [1, 4]");
  STD_TORCH_CHECK(output_padding >= 0 && output_padding < stride,
                  "output_padding must be in [0, stride)");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);

  int sp[3];
  const int rank = dw1d_spatial_of(x_contig, sp);
  const int N = x_contig.size(0);
  const int Din = sp[rank - 1 - axis];
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(Din > 0, "D must be a positive integer");
  const int K = dw1d_check_weight(w_contig, C);

  const int working_dim = rank - axis;
  const int Dfull = dw1d_transposed_out(Din, (int)stride, (int)output_padding);

  int sp_out[3];
  for (int i = 0; i < rank; ++i)
    sp_out[i] = sp[i];
  sp_out[rank - 1 - axis] = Dfull;

  std::vector<int64_t> out_sizes(x_contig.sizes().begin(),
                                 x_contig.sizes().end());
  out_sizes[working_dim] = Dfull;
  torch::stable::Tensor out = torch::stable::empty(
      out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_dX_f32_mt(C, sp_out, rank, K, dw1d_cptr<float>(w_contig),
                       dw1d_cptr<float>(x_contig), dw1d_mptr<float>(out), N,
                       stream, dw_axis, (int)stride);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_dX_h2_mt(C, sp_out, rank, K, dw1d_cptr<E>(w_contig),
                      dw1d_cptr<E>(x_contig), dw1d_mptr<E>(out), N, stream,
                      dw_axis, (int)stride);
#endif
  }
  return out;
}

template <typename E>
static std::tuple<torch::stable::Tensor, torch::stable::Tensor>
dw_1d_transposed_back_cuda(const torch::stable::Tensor &grad,
                           const torch::stable::Tensor &x,
                           const torch::stable::Tensor &w, const int axis,
                           const int64_t stride = 1) {
  dw1d_check_tensor<E>(x);
  dw1d_check_tensor<E>(w);
  dw1d_check_tensor<E>(grad);
  STD_TORCH_CHECK(x.dim() == 4 || x.dim() == 5,
                  "Expected 4D or 5D input, but got ", x.dim(), "D");
  STD_TORCH_CHECK(grad.dim() == x.dim(), "Expected ", x.dim(),
                  "D grad, but got ", grad.dim(), "D");
  Dw1dAxis dw_axis = dw1d_parse_axis(axis, x.dim());
  STD_TORCH_CHECK(stride >= 1 && stride <= 4,
                  "stride must be an integer in [1, 4]");

  torch::stable::Tensor x_contig = torch::stable::contiguous(x);
  torch::stable::Tensor w_contig = torch::stable::contiguous(w);
  torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
  torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
  torch::stable::Tensor dW = torch::stable::empty_like(w_contig);

  int sp[3];
  const int rank = dw1d_spatial_of(grad_contig, sp);
  const int N = x_contig.size(0);
  const int Dfull = sp[rank - 1 - axis];
  const int C = x_contig.size(x_contig.dim() - 1);

  dw1d_check_channels(C);
  STD_TORCH_CHECK(Dfull > 0, "D must be a positive integer");
  const int K = dw1d_check_weight(w_contig, C);

  const int working_dim = rank - axis;
  const int Din = dw1d_stride_dout(Dfull, (int)stride);
  STD_TORCH_CHECK(x_contig.size(working_dim) == Din,
                  "Expected x's working axis to have extent ", Din,
                  " for grad extent ", Dfull, " at stride ", stride,
                  ", but got ", x_contig.size(working_dim));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

  if constexpr (std::is_same_v<E, float>) {
#if DW1D_DTYPES_F32
    dispatch_smem_f32_mt(C, sp, rank, K, dw1d_cptr<float>(grad_contig),
                         dw1d_cptr<float>(w_contig), dw1d_mptr<float>(dX), N,
                         stream, dw_axis, (int)stride);
    cudaMemsetAsync(dw1d_mptr<float>(dW), 0, (size_t)K * C * sizeof(float),
                    stream);
    dispatch_dW_f32_r_mt(C, sp, rank, K, dw1d_cptr<float>(grad_contig),
                         dw1d_cptr<float>(x_contig), dw1d_mptr<float>(dW), N,
                         stream, dw_axis, (int)stride);
#endif
  } else {
#if DW1D_DTYPES_FP16 || DW1D_DTYPES_BF16
    dispatch_smem_pipe_h2_mt(C, sp, rank, K, dw1d_cptr<E>(grad_contig),
                             dw1d_cptr<E>(w_contig), dw1d_mptr<E>(dX), N,
                             stream, dw_axis, (int)stride);
    float *dWf = nullptr;
    const long long n = (long long)K * C;
    DW1D_SCRATCH_ALLOC(&dWf, (size_t)n * sizeof(float), stream);
    cudaMemsetAsync(dWf, 0, (size_t)n * sizeof(float), stream);
    dispatch_dW_h2_r_mt(C, sp, rank, K, dw1d_cptr<E>(grad_contig),
                        dw1d_cptr<E>(x_contig), dWf, N, stream, dw_axis,
                        (int)stride);
    dw1d_cast_f32_to<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        dWf, dw1d_mptr<E>(dW), n);
    DW1D_SCRATCH_FREE(dWf, stream);
#endif
  }
  return std::make_tuple(dX, dW);
}

// ---- dtype-dispatched PyTorch op entry points ------------------------------

static Dw1dForwardResult
dw_1d_op(const torch::stable::Tensor &x, const torch::stable::Tensor &w,
         const int64_t axis = 0, const int64_t stride = 1,
         const int64_t activation = 0, const bool save = false,
         const std::optional<torch::stable::Tensor> &bias = std::nullopt) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_cuda<E>(x, w, (int)axis, stride, activation, save, bias);
  });
}

static Dw1dBackwardResult dw_1d_back_op(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t axis,
    const int64_t stride = 1, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const bool bias_grad = false) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_back_cuda<E>(grad, x, w, (int)axis, stride, activation,
                              preactivation, bias_grad);
  });
}

#if DW1D_CAUSAL
static Dw1dForwardResult dw_1d_causal_op(
    const torch::stable::Tensor &x, const torch::stable::Tensor &w,
    const int64_t activation = 0, const bool save = false,
    const std::optional<torch::stable::Tensor> &bias = std::nullopt) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_causal_cuda<E>(x, w, activation, save, bias);
  });
}

static Dw1dBackwardResult dw_1d_causal_back_op(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w, const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const bool bias_grad = false) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_causal_back_cuda<E>(grad, x, w, activation, preactivation,
                                     bias_grad);
  });
}
#endif // DW1D_CAUSAL

static Dw1dForwardResult dw_1d_fused_op(
    const torch::stable::Tensor &x, const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h, const int64_t stride_w = 1,
    const int64_t stride_h = 1, const int64_t activation = 0,
    const bool save = false,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_h = std::nullopt) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_fused_cuda<E>(x, w_w, w_h, stride_w, stride_h, activation,
                               save, bias_w, bias_h);
  });
}

static Dw1dFusedBackwardResult dw_1d_fused_back_op(
    const torch::stable::Tensor &grad, const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w, const torch::stable::Tensor &w_h,
    const int64_t stride_w = 1, const int64_t stride_h = 1,
    const int64_t activation = 0,
    const std::optional<torch::stable::Tensor> &preactivation = std::nullopt,
    const std::optional<torch::stable::Tensor> &bias_w = std::nullopt,
    const bool bias_grad_w = false, const bool bias_grad_h = false) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_fused_back_cuda<E>(grad, x, w_w, w_h, stride_w, stride_h,
                                    activation, preactivation, bias_w,
                                    bias_grad_w, bias_grad_h);
  });
}

static torch::stable::Tensor
dw_1d_transposed_op(const torch::stable::Tensor &x,
                    const torch::stable::Tensor &w, const int64_t axis = 0,
                    const int64_t stride = 1,
                    const int64_t output_padding = 0) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_transposed_cuda<E>(x, w, (int)axis, stride, output_padding);
  });
}

static std::tuple<torch::stable::Tensor, torch::stable::Tensor>
dw_1d_transposed_back_op(const torch::stable::Tensor &grad,
                         const torch::stable::Tensor &x,
                         const torch::stable::Tensor &w, const int64_t axis,
                         const int64_t stride = 1) {
  return dw1d_dispatch_dtype(x.scalar_type(), [&](auto tag) {
    using E = typename decltype(tag)::type;
    return dw_1d_transposed_back_cuda<E>(grad, x, w, (int)axis, stride);
  });
}

STABLE_TORCH_LIBRARY(flash_depthwise, m) {
  m.def("dw_1d(Tensor x, Tensor w, int axis, int stride=1, int activation=0, "
        "bool save=False, Tensor? bias=None) -> (Tensor, Tensor?)");
  m.def("dw_1d_back(Tensor grad, Tensor x, Tensor w, int axis, int stride=1, "
        "int activation=0, Tensor? preactivation=None, bool bias_grad=False) "
        "-> (Tensor, Tensor, Tensor?)");
  m.def("dw_1d_fused(Tensor x, Tensor w_w, Tensor w_h, int stride_w=1, int "
        "stride_h=1, int activation=0, bool save=False, Tensor? bias_w=None, "
        "Tensor? bias_h=None) -> (Tensor, Tensor?)");
  m.def("dw_1d_fused_back(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, int "
        "stride_w=1, int stride_h=1, int activation=0, Tensor? "
        "preactivation=None, Tensor? bias_w=None, bool bias_grad_w=False, bool "
        "bias_grad_h=False) -> (Tensor, Tensor, Tensor, Tensor?, Tensor?)");
  m.def("dw_1d_transposed(Tensor x, Tensor w, int axis, int stride=1, int "
        "output_padding=0) -> Tensor");
  m.def("dw_1d_transposed_back(Tensor grad, Tensor x, Tensor w, int axis, int "
        "stride=1) -> (Tensor, Tensor)");
#if DW1D_CAUSAL
  m.def("dw_1d_causal(Tensor x, Tensor w, int activation=0, bool save=False, "
        "Tensor? bias=None) -> (Tensor, Tensor?)");
  m.def("dw_1d_causal_back(Tensor grad, Tensor x, Tensor w, int activation=0, "
        "Tensor? preactivation=None, bool bias_grad=False) -> (Tensor, Tensor, "
        "Tensor?)");
#endif
}

STABLE_TORCH_LIBRARY_IMPL(flash_depthwise, CUDA, m) {
  m.impl("dw_1d", TORCH_BOX(&dw_1d_op));
  m.impl("dw_1d_back", TORCH_BOX(&dw_1d_back_op));
  m.impl("dw_1d_fused", TORCH_BOX(&dw_1d_fused_op));
  m.impl("dw_1d_fused_back", TORCH_BOX(&dw_1d_fused_back_op));
  m.impl("dw_1d_transposed", TORCH_BOX(&dw_1d_transposed_op));
  m.impl("dw_1d_transposed_back", TORCH_BOX(&dw_1d_transposed_back_op));
#if DW1D_CAUSAL
  m.impl("dw_1d_causal", TORCH_BOX(&dw_1d_causal_op));
  m.impl("dw_1d_causal_back", TORCH_BOX(&dw_1d_causal_back_op));
#endif
}
