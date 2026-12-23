// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Optional PyTorch / torch_npu pybind11 binding for deep_ep_experimental.mhmoe_ffn._C

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "mhmoe_ffn_host.hpp"

namespace py = pybind11;

namespace {

MhMoeFfn::ActivationType ParseActivation(const std::string& act)
{
    if (act == "gelu" || act == "GELU") return MhMoeFfn::ActivationType::GELU;
    if (act == "swiglu" || act == "SwiGLU") return MhMoeFfn::ActivationType::SWIGLU;
    if (act == "swiglu7" || act == "SwiGLU7") return MhMoeFfn::ActivationType::SWIGLU7;
    throw std::invalid_argument("Unsupported activation: " + act + " (expected 'gelu', 'swiglu', or 'swiglu7')");
}

MhMoeFfn::UnpermutePolicy ParseUMode(const std::string& mode)
{
    if (mode == "fill") return MhMoeFfn::UnpermutePolicy::FILL;
    if (mode == "barrier") return MhMoeFfn::UnpermutePolicy::BARRIER;
    if (mode == "original") return MhMoeFfn::UnpermutePolicy::ORIGINAL;
    throw std::invalid_argument("Unsupported u_mode: " + mode);
}

uint64_t PyQueryWorkspaceBytes(uint32_t num_tokens, uint32_t heads_local, uint32_t head_dim,
                               uint32_t num_routed_experts, uint32_t top_k, uint32_t expert_inter_dim,
                               const std::string& activation, uint32_t num_shared_experts,
                               uint32_t shared_inter_dim, uint32_t tile_m, uint32_t tile_n, uint32_t block_dim)
{
    MhMoeFfn::MhMoeFfnConfig cfg;
    cfg.numTokens = num_tokens;
    cfg.headsLocal = heads_local;
    cfg.headDim = head_dim;
    cfg.numRoutedExperts = num_routed_experts;
    cfg.topK = top_k;
    cfg.expertInterDim = expert_inter_dim;
    cfg.activation = ParseActivation(activation);
    cfg.numSharedExperts = num_shared_experts;
    cfg.sharedInterDim = shared_inter_dim;
    cfg.tileM = tile_m;
    cfg.tileN = tile_n;
    cfg.blockDim = block_dim;
    return MhMoeFfn::QueryMhMoeFfnWorkspaceBytes(cfg);
}

void PyMhMoeFfnCvForward(torch::Tensor y, const torch::Tensor& x, const torch::Tensor& topk_ids,
                         const torch::Tensor& topk_weights, const torch::Tensor& routed_w1,
                         const torch::Tensor& routed_w1_scale, const torch::Tensor& routed_w2,
                         const torch::Tensor& routed_w2_scale, c10::optional<torch::Tensor> shared_x_fp8,
                         c10::optional<torch::Tensor> shared_x_scale, c10::optional<torch::Tensor> shared_w1,
                         c10::optional<torch::Tensor> shared_w1_scale, c10::optional<torch::Tensor> shared_w2,
                         c10::optional<torch::Tensor> shared_w2_scale, c10::optional<torch::Tensor> shared_y,
                         torch::Tensor workspace, uint32_t heads_local, const std::string& activation,
                         const std::string& u_mode, uint32_t tile_m, uint32_t tile_n, uint32_t block_dim)
{
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be contiguous [mTotal, D]");
    TORCH_CHECK(y.dim() == 2 && y.is_contiguous() && y.sizes() == x.sizes(), "y must match x shape");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous(), "topk_ids must be contiguous [mTotal, topK]");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.is_contiguous(), "topk_weights must be contiguous [mTotal, topK]");
    TORCH_CHECK(routed_w1.dim() == 3 && routed_w2.dim() == 3, "routed_w1/w2 must be 3D [E, N, K/2]");

    const uint32_t mTotal = static_cast<uint32_t>(x.size(0));
    TORCH_CHECK(heads_local > 0U && (mTotal % heads_local) == 0U, "mTotal must be divisible by heads_local");

    MhMoeFfn::MhMoeFfnConfig cfg;
    cfg.numTokens = mTotal / heads_local;
    cfg.headsLocal = heads_local;
    cfg.headDim = static_cast<uint32_t>(x.size(1));
    cfg.numRoutedExperts = static_cast<uint32_t>(routed_w1.size(0));
    cfg.topK = static_cast<uint32_t>(topk_ids.size(1));
    cfg.activation = ParseActivation(activation);
    const uint32_t branches = (cfg.activation == MhMoeFfn::ActivationType::GELU) ? 1U : 2U;
    cfg.expertInterDim = static_cast<uint32_t>(routed_w1.size(1)) / branches;
    cfg.uMode = ParseUMode(u_mode);
    cfg.tileM = tile_m;
    cfg.tileN = tile_n;
    cfg.blockDim = block_dim;

    MhMoeFfn::MhMoeFfnDeviceBuffers bufs;
    bufs.x = x.data_ptr();
    bufs.topkIds = topk_ids.data_ptr();
    bufs.topkWeights = topk_weights.data_ptr();
    bufs.routedW1 = routed_w1.data_ptr();
    bufs.routedW1Scale = routed_w1_scale.data_ptr();
    bufs.routedW2 = routed_w2.data_ptr();
    bufs.routedW2Scale = routed_w2_scale.data_ptr();
    bufs.y = y.data_ptr();
    bufs.workspace = workspace.data_ptr();
    bufs.workspaceBytes = static_cast<uint64_t>(workspace.numel()) * workspace.element_size();

    if (shared_w1.has_value()) {
        TORCH_CHECK(shared_x_fp8.has_value() && shared_x_scale.has_value() && shared_w1_scale.has_value() &&
                        shared_w2.has_value() && shared_w2_scale.has_value(),
                    "Pre-quantized shared_x_fp8/shared_x_scale and all shared expert weights/scales must be provided");
        cfg.numSharedExperts = static_cast<uint32_t>(shared_w1->size(0));
        cfg.sharedInterDim = static_cast<uint32_t>(shared_w1->size(1)) / branches;
        cfg.sharedNumTokens = static_cast<uint32_t>(shared_x_fp8->size(0));
        cfg.sharedHiddenDim = static_cast<uint32_t>(shared_x_fp8->size(1));
        bufs.sharedXFp8 = shared_x_fp8->data_ptr();
        bufs.sharedXScale = shared_x_scale->data_ptr();
        bufs.sharedW1 = shared_w1->data_ptr();
        bufs.sharedW1Scale = shared_w1_scale->data_ptr();
        bufs.sharedW2 = shared_w2->data_ptr();
        bufs.sharedW2Scale = shared_w2_scale->data_ptr();
        if (shared_y.has_value()) {
            bufs.sharedY = shared_y->data_ptr();
        }
    } else {
        cfg.numSharedExperts = 0U;
        cfg.sharedInterDim = 0U;
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    MhMoeFfn::LaunchMhMoeFfnCv(cfg, bufs, stream, 0ULL);
}

}  // namespace

PYBIND11_MODULE(_C, m)
{
    m.doc() = "Ascend950 MH-MoE FFN CV Fused Operator (Scheme 1 HBM writeback, 4-bit routed / 8-bit shared)";
    m.def("query_workspace_bytes", &PyQueryWorkspaceBytes, py::arg("num_tokens"), py::arg("heads_local"),
          py::arg("head_dim"), py::arg("num_routed_experts"), py::arg("top_k"), py::arg("expert_inter_dim"),
          py::arg("activation") = "gelu", py::arg("num_shared_experts") = 0, py::arg("shared_inter_dim") = 0,
          py::arg("tile_m") = 256, py::arg("tile_n") = 256, py::arg("block_dim") = 32);
    m.def("mhmoe_ffn_cv_forward", &PyMhMoeFfnCvForward, py::arg("y"), py::arg("x"), py::arg("topk_ids"),
          py::arg("topk_weights"), py::arg("routed_w1"), py::arg("routed_w1_scale"), py::arg("routed_w2"),
          py::arg("routed_w2_scale"), py::arg("shared_x_fp8") = py::none(), py::arg("shared_x_scale") = py::none(),
          py::arg("shared_w1") = py::none(), py::arg("shared_w1_scale") = py::none(), py::arg("shared_w2") = py::none(),
          py::arg("shared_w2_scale") = py::none(), py::arg("shared_y") = py::none(), py::arg("workspace"),
          py::arg("heads_local") = 1, py::arg("activation") = "gelu", py::arg("u_mode") = "fill",
          py::arg("tile_m") = 256, py::arg("tile_n") = 256, py::arg("block_dim") = 32);
}
