#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/csrc/stable/c/shim.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <tuple>
#include <vector>

#include "../kernels/dw_1d.cuh"
#include "../kernels/dw_1d_back.cuh"
#include "../kernels/fused_dw_1d.cuh"

torch::stable::Tensor dw_1d_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1)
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

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    // Working axis is the tensor dim whose extent shrinks to Dout at stride>1: for 2D
    // (N,H,W,C) that's dim 2 (W) or dim 1 (H); for 3D (N,Z,H,W,C) dim 3 (W), 2 (H), 1 (Z).
    const int working_dim = use_3d ? (3 - axis) : (2 - axis);
    const int Dout = dw1d_stride_dout(D, (int)stride);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    float *out_ptr = out.mutable_data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_smem_f32_mt(C, D, K, x_ptr, w_ptr, out_ptr, N, stream, dw_axis, use_3d, (int)stride);
    return out;
}

torch::stable::Tensor dw_1d_fused_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false)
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

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
    torch::stable::Tensor out = torch::stable::empty_like(x_contig);

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_w_ptr = w_w_contig.const_data_ptr<float>();
    const float *w_h_ptr = w_h_contig.const_data_ptr<float>();
    float *out_ptr = out.mutable_data_ptr<float>();

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_fused_wh_adaptive(C, D, K, x_ptr, w_w_ptr, w_h_ptr, out_ptr, N, stream, use_3d);
    return out;
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor> dw_1d_fused_back_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false)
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

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(0) == K && w_h_contig.size(1) == C, "Expected w_h to have shape (K, C) matching w_w");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_fused_wh_back_adaptive(C, D, K, x_ptr, w_w_ptr, w_h_ptr, grad_ptr, dX_ptr, dW_w_ptr, dW_h_ptr, N, stream, use_3d);
    return std::make_tuple(dX, dW_w, dW_h);
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor> dw_1d_back_cuda(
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

    const float *x_ptr = x_contig.const_data_ptr<float>();
    const float *w_ptr = w_contig.const_data_ptr<float>();
    const float *grad_ptr = grad_contig.const_data_ptr<float>();
    float *dW_ptr = dW.mutable_data_ptr<float>();
    float *dX_ptr = dX.mutable_data_ptr<float>();

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = use_3d ? (3 - axis) : (2 - axis);
    const int Dout = dw1d_stride_dout(D, (int)stride);
    STD_TORCH_CHECK(grad_contig.size(working_dim) == Dout, "Expected grad's working axis to have extent ", Dout, " (D=", D, ", stride=", stride, "), but got ", grad_contig.size(working_dim));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_back_f32(C, D, K, x_ptr, w_ptr, dX_ptr, dW_ptr, grad_ptr, N, stream, dw_axis, true, use_3d, (int)stride);
    return std::make_tuple(dX, dW);
}

torch::stable::Tensor dw_1d_cuda_half_pipe(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis = 0,
    const bool use_3d = false,
    const int64_t stride = 1)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Half);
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

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = use_3d ? (3 - axis) : (2 - axis);
    const int Dout = dw1d_stride_dout(D, (int)stride);
    std::vector<int64_t> out_sizes(x_contig.sizes().begin(), x_contig.sizes().end());
    out_sizes[working_dim] = Dout;
    torch::stable::Tensor out = torch::stable::empty(out_sizes, x_contig.scalar_type(), std::nullopt, x_contig.device());

    const half *x_ptr = reinterpret_cast<const half *>(x_contig.const_data_ptr<c10::Half>());
    const half *w_ptr = reinterpret_cast<const half *>(w_contig.const_data_ptr<c10::Half>());
    half *out_ptr = reinterpret_cast<half *>(out.mutable_data_ptr<c10::Half>());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_smem_pipe_h2_mt(C, D, K, x_ptr, w_ptr, out_ptr, N, stream, dw_axis, use_3d, (int)stride);
    return out;
}

torch::stable::Tensor dw_1d_fused_half_cuda(
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w_w.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w_h.scalar_type() == torch::headeronly::ScalarType::Half);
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

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
    torch::stable::Tensor out = torch::stable::empty_like(x_contig);

    const half *x_ptr = reinterpret_cast<const half *>(x_contig.const_data_ptr<c10::Half>());
    const half *w_w_ptr = reinterpret_cast<const half *>(w_w_contig.const_data_ptr<c10::Half>());
    const half *w_h_ptr = reinterpret_cast<const half *>(w_h_contig.const_data_ptr<c10::Half>());
    half *out_ptr = reinterpret_cast<half *>(out.mutable_data_ptr<c10::Half>());

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_fused_wh_h2_adaptive(C, D, K, x_ptr, w_w_ptr, w_h_ptr, out_ptr, N, stream, use_3d);
    return out;
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor> dw_1d_fused_back_half_cuda(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w_w,
    const torch::stable::Tensor &w_h,
    const bool use_3d = false)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w_w.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w_h.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Half);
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

    torch::stable::Tensor x_contig = torch::stable::contiguous(x);
    torch::stable::Tensor w_w_contig = torch::stable::contiguous(w_w);
    torch::stable::Tensor w_h_contig = torch::stable::contiguous(w_h);
    torch::stable::Tensor grad_contig = torch::stable::contiguous(grad);
    torch::stable::Tensor dX = torch::stable::empty_like(x_contig);
    torch::stable::Tensor dW_w = torch::stable::empty_like(w_w_contig);
    torch::stable::Tensor dW_h = torch::stable::empty_like(w_h_contig);

    const half *x_ptr = reinterpret_cast<const half *>(x_contig.const_data_ptr<c10::Half>());
    const half *w_w_ptr = reinterpret_cast<const half *>(w_w_contig.const_data_ptr<c10::Half>());
    const half *w_h_ptr = reinterpret_cast<const half *>(w_h_contig.const_data_ptr<c10::Half>());
    const half *grad_ptr = reinterpret_cast<const half *>(grad_contig.const_data_ptr<c10::Half>());
    half *dX_ptr = reinterpret_cast<half *>(dX.mutable_data_ptr<c10::Half>());
    half *dW_w_ptr = reinterpret_cast<half *>(dW_w.mutable_data_ptr<c10::Half>());
    half *dW_h_ptr = reinterpret_cast<half *>(dW_h.mutable_data_ptr<c10::Half>());

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_w_contig.size(1) == C, "Expected w_w to have shape (K, C), but got (", w_w_contig.size(0), ", ", w_w_contig.size(1), ")");
    STD_TORCH_CHECK(w_h_contig.size(1) == C, "Expected w_h to have shape (K, C), but got (", w_h_contig.size(0), ", ", w_h_contig.size(1), ")");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_fused_wh_back_h2_adaptive(C, D, K, x_ptr, w_w_ptr, w_h_ptr, grad_ptr, dX_ptr, dW_w_ptr, dW_h_ptr, N, stream, use_3d);
    return std::make_tuple(dX, dW_w, dW_h);
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor> dw_1d_back_cuda_half(
    const torch::stable::Tensor &grad,
    const torch::stable::Tensor &x,
    const torch::stable::Tensor &w,
    const int axis,
    const bool use_3d = false,
    const int64_t stride = 1)
{
    STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(w.scalar_type() == torch::headeronly::ScalarType::Half);
    STD_TORCH_CHECK(grad.scalar_type() == torch::headeronly::ScalarType::Half);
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

    const half *x_ptr = reinterpret_cast<const half *>(x_contig.const_data_ptr<c10::Half>());
    const half *w_ptr = reinterpret_cast<const half *>(w_contig.const_data_ptr<c10::Half>());
    const half *grad_ptr = reinterpret_cast<const half *>(grad_contig.const_data_ptr<c10::Half>());
    half *dW_ptr = reinterpret_cast<half *>(dW.mutable_data_ptr<c10::Half>());
    half *dX_ptr = reinterpret_cast<half *>(dX.mutable_data_ptr<c10::Half>());

    int N = x_contig.size(0);
    int D = x_contig.size(1);
    int C = use_3d ? x_contig.size(4) : x_contig.size(3);
    int K = w_contig.size(0);

    STD_TORCH_CHECK(C > 0 && C <= 128 && C % 32 == 0, "C must be a positive multiple of 32 and less than or equal to 128");
    STD_TORCH_CHECK(D > 0, "D must be a positive integer");
    if (use_3d)
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2) && x_contig.size(2) == x_contig.size(3), "Expected cubic input for 3D mode, but got D != H != W");
    }
    else
    {
        STD_TORCH_CHECK(x_contig.size(1) == x_contig.size(2), "Expected square input, but got D != H");
    }
    STD_TORCH_CHECK(K % 2 == 1 && K >= 3 && K <= 127, "K must be odd, >= 3, and <= 127");
    STD_TORCH_CHECK(w_contig.size(1) == C, "Expected w to have shape (K, C), but got (", w_contig.size(0), ", ", w_contig.size(1), ")");

    const int working_dim = use_3d ? (3 - axis) : (2 - axis);
    const int Dout = dw1d_stride_dout(D, (int)stride);
    STD_TORCH_CHECK(grad_contig.size(working_dim) == Dout, "Expected grad's working axis to have extent ", Dout, " (D=", D, ", stride=", stride, "), but got ", grad_contig.size(working_dim));

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device_index());

    dispatch_back_h2_mt(C, D, K, x_ptr, w_ptr, dX_ptr, dW_ptr, grad_ptr, N, stream, dw_axis, use_3d, (int)stride);
    return std::make_tuple(dX, dW);
}

STABLE_TORCH_LIBRARY(flash_depthwise, m)
{
    m.def("dw_1d(Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> Tensor");
    m.def("dw_1d_half_pipe(Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> Tensor");
    m.def("dw_1d_fused(Tensor x, Tensor w_w, Tensor w_h, bool use_3d) -> Tensor");
    m.def("dw_1d_fused_half(Tensor x, Tensor w_w, Tensor w_h, bool use_3d) -> Tensor");
    m.def("dw_1d_fused_back(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, bool use_3d) -> (Tensor, Tensor, Tensor)");
    m.def("dw_1d_fused_back_half(Tensor grad, Tensor x, Tensor w_w, Tensor w_h, bool use_3d) -> (Tensor, Tensor, Tensor)");
    m.def("dw_1d_back(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> (Tensor, Tensor)");
    m.def("dw_1d_back_half(Tensor grad, Tensor x, Tensor w, int axis, bool use_3d, int stride=1) -> (Tensor, Tensor)");
}

STABLE_TORCH_LIBRARY_IMPL(flash_depthwise, CUDA, m)
{
    m.impl("dw_1d", TORCH_BOX(&dw_1d_cuda));
    m.impl("dw_1d_half_pipe", TORCH_BOX(&dw_1d_cuda_half_pipe));
    m.impl("dw_1d_fused", TORCH_BOX(&dw_1d_fused_cuda));
    m.impl("dw_1d_fused_half", TORCH_BOX(&dw_1d_fused_half_cuda));
    m.impl("dw_1d_fused_back", TORCH_BOX(&dw_1d_fused_back_cuda));
    m.impl("dw_1d_fused_back_half", TORCH_BOX(&dw_1d_fused_back_half_cuda));
    m.impl("dw_1d_back", TORCH_BOX(&dw_1d_back_cuda));
    m.impl("dw_1d_back_half", TORCH_BOX(&dw_1d_back_cuda_half));
}