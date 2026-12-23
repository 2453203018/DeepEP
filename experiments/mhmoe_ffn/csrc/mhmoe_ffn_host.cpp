// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator

#include "mhmoe_ffn_host.hpp"

#include <stdexcept>
#include <string>

namespace MhMoeFfn {

uint64_t QueryMhMoeFfnWorkspaceBytes(const MhMoeFfnConfig& cfg)
{
    MhMoeFfnTilingData tiling{};
    const char* err = nullptr;
    if (!BuildMhMoeFfnTiling(cfg, tiling, &err)) {
        throw std::invalid_argument(std::string("Invalid MhMoeFfnConfig: ") + (err ? err : "unknown error"));
    }
    return tiling.totalWorkspaceBytes;
}

void LaunchMhMoeFfnCv(const MhMoeFfnConfig& cfg, const MhMoeFfnDeviceBuffers& bufs, void* stream, uint64_t fftsAddr)
{
    MhMoeFfnTilingData tiling{};
    const char* err = nullptr;
    if (!BuildMhMoeFfnTiling(cfg, tiling, &err)) {
        throw std::invalid_argument(std::string("Invalid MhMoeFfnConfig: ") + (err ? err : "unknown error"));
    }

    if (bufs.x == nullptr || bufs.topkIds == nullptr || bufs.topkWeights == nullptr || bufs.routedW1 == nullptr ||
        bufs.routedW1Scale == nullptr || bufs.routedW2 == nullptr || bufs.routedW2Scale == nullptr ||
        bufs.y == nullptr || bufs.workspace == nullptr) {
        throw std::invalid_argument("MhMoeFfnDeviceBuffers has null required pointer");
    }
    if (cfg.numSharedExperts > 0U &&
        (bufs.sharedXFp8 == nullptr || bufs.sharedXScale == nullptr || bufs.sharedW1 == nullptr ||
         bufs.sharedW1Scale == nullptr || bufs.sharedW2 == nullptr || bufs.sharedW2Scale == nullptr)) {
        throw std::invalid_argument(
            "Shared expert input (sharedXFp8/sharedXScale) and weight/scale pointers must be non-null when "
            "numSharedExperts > 0");
    }
    if (cfg.numSharedExperts > 0U && (tiling.sharedM != tiling.mTotal || tiling.sharedD != tiling.headDim) &&
        bufs.sharedY == nullptr) {
        throw std::invalid_argument(
            "sharedY output buffer must be non-null when shared shape [sharedM, sharedD] differs from routed "
            "[mTotal, headDim]");
    }
    if (bufs.workspaceBytes < tiling.totalWorkspaceBytes) {
        throw std::invalid_argument("Workspace too small: required=" + std::to_string(tiling.totalWorkspaceBytes) +
                                    " provided=" + std::to_string(bufs.workspaceBytes));
    }

    constexpr uint32_t kAscend950UbBytes = 256U * 1024U;
    mhmoe_ffn_cv_kernel_do(
        tiling.blockDim, kAscend950UbBytes, stream, static_cast<uint8_t*>(bufs.x),
        static_cast<uint8_t*>(bufs.sharedXFp8), static_cast<uint8_t*>(bufs.sharedXScale),
        static_cast<uint8_t*>(bufs.topkIds), static_cast<uint8_t*>(bufs.topkWeights),
        static_cast<uint8_t*>(bufs.routedW1), static_cast<uint8_t*>(bufs.routedW1Scale),
        static_cast<uint8_t*>(bufs.routedW2), static_cast<uint8_t*>(bufs.routedW2Scale),
        static_cast<uint8_t*>(bufs.sharedW1), static_cast<uint8_t*>(bufs.sharedW1Scale),
        static_cast<uint8_t*>(bufs.sharedW2), static_cast<uint8_t*>(bufs.sharedW2Scale), static_cast<uint8_t*>(bufs.y),
        static_cast<uint8_t*>(bufs.sharedY), static_cast<uint8_t*>(bufs.workspace),
        reinterpret_cast<const uint8_t*>(&tiling), fftsAddr);
}

}  // namespace MhMoeFfn
