// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Host-side launch declaration and workspace/tiling helper API.

#ifndef MHMOE_FFN_HOST_HPP
#define MHMOE_FFN_HOST_HPP

#include <cstdint>
#include <string>
#include "mhmoe_ffn_tiling.hpp"

extern "C" void mhmoe_ffn_cv_kernel_do(uint32_t block_dim, uint32_t ub_bytes, void* stream, uint8_t* x,
                                       uint8_t* shared_x_fp8, uint8_t* shared_x_scale, uint8_t* topk_ids,
                                       uint8_t* topk_weights, uint8_t* routed_w1, uint8_t* routed_w1_scale,
                                       uint8_t* routed_w2, uint8_t* routed_w2_scale, uint8_t* shared_w1,
                                       uint8_t* shared_w1_scale, uint8_t* shared_w2, uint8_t* shared_w2_scale,
                                       uint8_t* y, uint8_t* shared_y, uint8_t* workspace, const uint8_t* tiling_host,
                                       uint64_t ffts_addr);

namespace MhMoeFfn {

struct MhMoeFfnDeviceBuffers {
    void* x = nullptr;                 // BF16 [mTotal, D] (routed branch input)
    void* sharedXFp8 = nullptr;        // MXFP8 uint8 [sharedM, sharedD] (pre-quantized shared input, nullable if S==0)
    void* sharedXScale = nullptr;      // E8M0 uint8 [sharedM, ScaleCols(sharedD)] (nullable if S==0)
    void* topkIds = nullptr;           // int32 [mTotal, topK]
    void* topkWeights = nullptr;       // FP32 [mTotal, topK]
    void* routedW1 = nullptr;          // MXFP4 packed uint8 [E, branches * I, D / 2]
    void* routedW1Scale = nullptr;     // E8M0 uint8 [E, branches * I, ScaleCols(D)]
    void* routedW2 = nullptr;          // MXFP4 packed uint8 [E, D, I / 2]
    void* routedW2Scale = nullptr;     // E8M0 uint8 [E, D, ScaleCols(I)]
    void* sharedW1 = nullptr;          // MXFP8 uint8 [S, branches * SI, sharedD] (nullable if S==0)
    void* sharedW1Scale = nullptr;     // E8M0 uint8 [S, branches * SI, ScaleCols(sharedD)]
    void* sharedW2 = nullptr;          // MXFP8 uint8 [S, sharedD, SI]
    void* sharedW2Scale = nullptr;     // E8M0 uint8 [S, sharedD, ScaleCols(SI)]
    void* y = nullptr;                 // BF16 [mTotal, D] (routed output; or routed+shared if sharedY==nullptr)
    void* sharedY = nullptr;           // BF16 [S, sharedM, sharedD] (optional separate per-shared-expert output)
    void* workspace = nullptr;         // uint8 [tiling.totalWorkspaceBytes]
    uint64_t workspaceBytes = 0ULL;
};

// Validates config & buffers, computes tiling, and launches the AscendC __mix__(1, 2) kernel.
// Throws std::invalid_argument on validation failure.
void LaunchMhMoeFfnCv(const MhMoeFfnConfig& cfg, const MhMoeFfnDeviceBuffers& bufs, void* stream,
                      uint64_t fftsAddr = 0ULL);

// Returns required workspace size in bytes for a given config.
uint64_t QueryMhMoeFfnWorkspaceBytes(const MhMoeFfnConfig& cfg);

}  // namespace MhMoeFfn

#endif  // MHMOE_FFN_HOST_HPP
