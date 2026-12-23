// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Device kernel entry point and C launch symbol for libmhmoe_ffn_kernel.so.

#if __has_include("version/asc_devkit_version.h")
#include "version/asc_devkit_version.h"
#endif
#if __has_include("basic_api/kernel_basic_intf.h")
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "../mhmoe_ffn_tiling.hpp"
#if defined(__NPU_DEVICE__) && defined(__DAV_C310__)
#include "mhmoe_ffn_cv_kernel.hpp"
#endif

using namespace AscendC;

__schedmode__(1) __global__ __mix__(1, 2) void mhmoe_ffn_cv_kernel(
    GM_ADDR x, GM_ADDR shared_x_fp8, GM_ADDR shared_x_scale, GM_ADDR topk_ids, GM_ADDR topk_weights, GM_ADDR routed_w1,
    GM_ADDR routed_w1_scale, GM_ADDR routed_w2, GM_ADDR routed_w2_scale, GM_ADDR shared_w1, GM_ADDR shared_w1_scale,
    GM_ADDR shared_w2, GM_ADDR shared_w2_scale, GM_ADDR y, GM_ADDR shared_y, GM_ADDR workspace,
    MhMoeFfn::MhMoeFfnTilingData tiling, uint64_t ffts_addr)
{
#if defined(__NPU_DEVICE__) && defined(__DAV_C310__)
    InitSocState();
    if (ffts_addr != 0ULL) {
        SetSyncBaseAddr(ffts_addr);
    }
    MhMoeFfn::Device::MhMoeFfnCvKernel op;
    op.Init(x, shared_x_fp8, shared_x_scale, topk_ids, topk_weights, routed_w1, routed_w1_scale, routed_w2,
            routed_w2_scale, shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, y, shared_y, workspace, &tiling);
    op.Process();
#else
    (void)x;
    (void)shared_x_fp8;
    (void)shared_x_scale;
    (void)topk_ids;
    (void)topk_weights;
    (void)routed_w1;
    (void)routed_w1_scale;
    (void)routed_w2;
    (void)routed_w2_scale;
    (void)shared_w1;
    (void)shared_w1_scale;
    (void)shared_w2;
    (void)shared_w2_scale;
    (void)y;
    (void)shared_y;
    (void)workspace;
    (void)tiling;
    (void)ffts_addr;
#endif
}

extern "C" __attribute__((visibility("default"))) void mhmoe_ffn_cv_kernel_do(
    uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* x, uint8_t* shared_x_fp8, uint8_t* shared_x_scale,
    uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* routed_w1, uint8_t* routed_w1_scale, uint8_t* routed_w2,
    uint8_t* routed_w2_scale, uint8_t* shared_w1, uint8_t* shared_w1_scale, uint8_t* shared_w2,
    uint8_t* shared_w2_scale, uint8_t* y, uint8_t* shared_y, uint8_t* workspace, const uint8_t* tiling_host,
    uint64_t ffts_addr)
{
    (void)ub_bytes;
    const auto& tiling = *reinterpret_cast<const MhMoeFfn::MhMoeFfnTilingData*>(tiling_host);
    mhmoe_ffn_cv_kernel<<<block_dim, nullptr, stream>>>(
        x, shared_x_fp8, shared_x_scale, topk_ids, topk_weights, routed_w1, routed_w1_scale, routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, y, shared_y, workspace, tiling, ffts_addr);
}
