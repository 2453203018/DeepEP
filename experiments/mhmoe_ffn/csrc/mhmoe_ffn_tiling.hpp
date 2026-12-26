// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Design reference: mh_moe-2.html (TAB 8: InitRouting + FFN + Unpermute CV Fusion, Scheme 1 HBM writeback)
// Precision contract: Routed experts = 4-bit (MXFP4 E2M1 + E8M0), Shared experts = 8-bit (MXFP8 E4M3FN + E8M0)

#ifndef MHMOE_FFN_TILING_HPP
#define MHMOE_FFN_TILING_HPP

#include <cstddef>
#include <cstdint>

namespace MhMoeFfn {

// Activation type matching mh_moe-2.html (GELU default, SwiGLU supported)
enum class ActivationType : uint32_t {
    GELU = 0,
    SWIGLU = 1,
    SWIGLU7 = 2,
};

// Unpermute scheduling policy matching mh_moe-2.html cvExpert.uMode
enum class UnpermutePolicy : uint32_t {
    FILL = 0,      // Grouped FFN + early gap-fill unpermute (recommended)
    BARRIER = 1,   // Grouped FFN + full-chunk barrier unpermute
    ORIGINAL = 2,  // Monolithic FFN + full-chunk unpermute
};

// Constants for Ascend 950 (dav-3510) MX quantization & tiling alignment
constexpr uint32_t kMxGroupSize = 32U;
constexpr uint32_t kMxScalePairGroup = 64U;  // E8M0 scales stored in pairs: ceil(K / 64) * 2
constexpr uint32_t kAlign512 = 512U;
constexpr uint32_t kDefaultTileM = 256U;
constexpr uint32_t kDefaultTileN = 256U;
constexpr uint32_t kMaxSlots = 4U;

#if defined(__CCE__) || defined(__NPU_DEVICE__)
#define MHMOE_HD __host__ __aicore__
#else
#define MHMOE_HD
#endif

MHMOE_HD constexpr inline uint64_t CeilDivU64(uint64_t a, uint64_t b)
{
    return (a + b - 1ULL) / b;
}

MHMOE_HD constexpr inline uint64_t AlignUpU64(uint64_t a, uint64_t align)
{
    return CeilDivU64(a, align) * align;
}

MHMOE_HD constexpr inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (a + b - 1U) / b;
}

MHMOE_HD constexpr inline uint32_t AlignUpU32(uint32_t a, uint32_t align)
{
    return CeilDivU32(a, align) * align;
}

MHMOE_HD constexpr inline uint32_t ScaleColsForDim(uint32_t dim)
{
    return CeilDivU32(dim, kMxScalePairGroup) * 2U;
}

// Host <-> Device ABI struct passed by value to the AscendC __mix__(1, 2) kernel.
// Trivially copyable, 8-byte aligned.
struct MhMoeFfnTilingData {
    // Problem dimensions (local to this card after A2A)
    uint32_t numTokens;          // T: tokens after A2A per head
    uint32_t headsLocal;         // P: local heads on this card
    uint32_t mTotal;             // T * P: total local sub-vector rows
    uint32_t headDim;            // D: head dimension (multiple of 64)
    uint32_t numRoutedExperts;   // E: routed experts per head
    uint32_t topK;               // k: top-k routed experts per sub-vector
    uint32_t expertInterDim;     // I: routed expert intermediate width (multiple of 64)
    uint32_t activation;         // ActivationType (0=GELU, 1=SWIGLU, 2=SWIGLU7)

    // Shared expert branch (8-bit MXFP8; supports unsplit full-hidden [sharedM, sharedD])
    uint32_t numSharedExperts;   // S: shared experts count (>= 0)
    uint32_t sharedInterDim;     // SI: shared expert intermediate width (multiple of 64)
    uint32_t sharedM;            // Shared expert token count (e.g., entry seq=8K while routed mTotal=96K)
    uint32_t sharedD;            // Shared expert hidden dim (e.g., unsplit H=3072 while routed headDim=256)

    // Scheme 1 (HBM/L2 writeback) CV pipeline & tiling parameters
    uint32_t chunkTokens;        // q: outer chunk tokens (default = numTokens)
    uint32_t tileM;              // BM: expert M-tile (default = 256)
    uint32_t tileN;              // w: activation column slice & GMM2 N-tile width (default = 256)
    uint32_t numSlots;           // outer in-flight chunk slots (1..4, default = 2)
    uint32_t slotA;              // GMM1 -> ActQ ring buffer slots (1..4, default = 2)
    uint32_t slotB;              // ActQ -> GMM2 HBM/L2 writeback slots (1..4, default = 2)
    uint32_t uMode;              // UnpermutePolicy (0=FILL, 1=BARRIER, 2=ORIGINAL)
    uint32_t uRows;              // Unpermute grouping rows (default = 256)
    uint32_t splitAct;           // 1 = split shared ActQ into actRows chunks to gap-fill Cube
    uint32_t actRows;            // max rows per shared ActQ chunk (default = 64)
    uint32_t blockDim;           // AIC core count (each AIC paired with 2 AIVs)
    uint32_t stage2SchedStride;  // Max 8B Stage 2 tasks reserved per AIC core in offStage2Sched

    // Precomputed workspace byte offsets (all 512B aligned)
    uint64_t offExpertCounts;       // int32 [E]
    uint64_t offExpertOffsets;      // int32 [E + 1]
    uint64_t offExpertWriteCursor;  // int32 [2 * blockDim, E] (per-AIV local histogram / prefix offsets)
    uint64_t offPermutedRowIdx;     // int32 [mTotal * k] (maps permuted row -> srcRow * k + slot)
    uint64_t offInverseRowMap;      // int32 [mTotal * k] (maps srcRow * k + slot -> permuted row)
    uint64_t offRoutedXFp4;         // uint8 [mTotal * k, D / 2] (MXFP4 packed)
    uint64_t offRoutedXScale;       // uint8 [mTotal * k, ScaleColsForDim(D)] (E8M0)
    uint64_t offSlotAGmm1Out;       // bf16  [slotA, blockDim, BM, branches * w]
    uint64_t offSlotBActFp4;        // uint8 [slotB, blockDim, BM, I / 2] (Scheme 1 HBM writeback)
    uint64_t offSlotBActScale;      // uint8 [slotB, blockDim, BM, ScaleColsForDim(I)] (E8M0)
    uint64_t offRoutedOutBf16;      // bf16  [mTotal * k, D] (GMM2 output before Unpermute)
    uint64_t offSharedGmm1Out;      // bf16  [S * mTotal, branches * SI]
    uint64_t offSharedActFp8;       // uint8 [S * mTotal, SI] (Scheme 1 HBM writeback, MXFP8)
    uint64_t offSharedActScale;     // uint8 [S * mTotal, ScaleColsForDim(SI)] (E8M0)
    uint64_t offSharedOutBf16;      // bf16  [S * mTotal, D]
    uint64_t offStage2Sched;        // uint32 phaseEnd[blockDim*3] (512B-aligned) + packed 8B tasks[blockDim*stride]
    uint64_t offSyncFlags;          // int32 [sync flag area for cross-core CV pipeline]
    uint64_t totalWorkspaceBytes;

    // Convenience helpers usable on both host and device
    MHMOE_HD constexpr uint32_t Branches() const
    {
        return activation == static_cast<uint32_t>(ActivationType::GELU) ? 1U : 2U;
    }

    MHMOE_HD constexpr uint64_t TotalRoutes() const
    {
        return static_cast<uint64_t>(mTotal) * static_cast<uint64_t>(topK);
    }

    MHMOE_HD constexpr uint32_t RoutedGmm1Slices() const
    {
        return CeilDivU32(expertInterDim, tileN);
    }

    MHMOE_HD constexpr uint32_t RoutedGmm2NTiles() const
    {
        return CeilDivU32(headDim, tileN);
    }

    MHMOE_HD constexpr uint32_t SharedGmm1Slices() const
    {
        return numSharedExperts > 0U ? CeilDivU32(sharedInterDim, tileN) : 0U;
    }

    // Ascend 950 hardware L0C -> UB (CopyL0CToUBMode::SPLIT_M, dualDstCtl = 1) direct CV path:
    // Eliminates Routed GMM1 -> ActQ HBM/L2 slotA write+read traffic (6.04 GB) and 14.7 MB workspace!
    MHMOE_HD constexpr bool UseRoutedL0CToUb() const
    {
        return (activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) && (tileM <= 256U) && (tileN == 256U);
    }

    // Ascend 950 hardware L0C -> UB direct CV path for Shared GMM1 (256x256 -> UB[0..128KB)):
    // Eliminates Shared GMM1 -> SharedActQ HBM write+read traffic (640 MB) and 320 MB workspace!
    MHMOE_HD constexpr bool UseSharedGmm1L0CToUb() const
    {
        return (numSharedExperts > 0U) && UseRoutedL0CToUb() && (topK == 6U) && (headDim <= 512U) &&
               (sharedInterDim > 0U) && ((sharedInterDim % 256U) == 0U) && (sharedM >= 32U) &&
               (sharedM != mTotal || sharedD != headDim) && (uRows != 2U) && (uRows != 3U) && (uRows != 101U) &&
               (uRows != 102U);
    }

    // Ascend 950 Hybrid Wave-Pair (GMM1=256x128 + GMM2=128x256, L0C->UB):
    // Pins X+XScale for 2 waves in L1A, reuses W1 2x in L1B+L0B, and runs single-tile 128x256 GMM2
    // (1x slotB read + 4x W2 L1 reuse + contiguous 256-col GM write) on 32K (>=1024 rows/expert) & small E!
    MHMOE_HD constexpr bool UseRoutedWavePair() const
    {
        return UseRoutedL0CToUb() && (headDim == 256U) && (slotB >= 2U) && (topK == 6U) &&
               ((TotalRoutes() >= static_cast<uint64_t>(numRoutedExperts) * 1024ULL) || (numRoutedExperts <= 32U)) &&
               (uRows != 2U) && (uRows != 3U) && (uRows != 101U) && (uRows != 102U);
    }
};

// Host-side configuration input before computing offsets
struct MhMoeFfnConfig {
    uint32_t numTokens = 0U;
    uint32_t headsLocal = 1U;
    uint32_t headDim = 1024U;
    uint32_t numRoutedExperts = 256U;
    uint32_t topK = 20U;
    uint32_t expertInterDim = 1536U;
    ActivationType activation = ActivationType::GELU;

    uint32_t numSharedExperts = 2U;
    uint32_t sharedInterDim = 1536U;
    uint32_t sharedNumTokens = 0U;  // 0 => defaults to mTotal
    uint32_t sharedHiddenDim = 0U;  // 0 => defaults to headDim

    uint32_t chunkTokens = 0U;  // 0 => full numTokens
    uint32_t tileM = kDefaultTileM;
    uint32_t tileN = kDefaultTileN;
    uint32_t numSlots = 2U;
    uint32_t slotA = 2U;
    uint32_t slotB = 2U;
    UnpermutePolicy uMode = UnpermutePolicy::FILL;
    uint32_t uRows = 256U;
    bool splitAct = true;
    uint32_t actRows = 64U;
    uint32_t blockDim = 32U;
};

// Validates config and populates MhMoeFfnTilingData including all 512B-aligned workspace offsets.
// Returns true on success; on failure writes a short diagnostic message if errOut != nullptr.
inline bool BuildMhMoeFfnTiling(const MhMoeFfnConfig& cfg, MhMoeFfnTilingData& out,
                                const char** errOut = nullptr)
{
    auto fail = [&](const char* msg) -> bool {
        if (errOut != nullptr) *errOut = msg;
        return false;
    };

    if (cfg.numTokens == 0U || cfg.headsLocal == 0U) return fail("numTokens and headsLocal must be > 0");
    if (cfg.headDim == 0U || (cfg.headDim % 64U) != 0U) return fail("headDim must be a positive multiple of 64");
    if (cfg.numRoutedExperts == 0U) return fail("numRoutedExperts must be > 0");
    if (cfg.topK == 0U || cfg.topK > cfg.numRoutedExperts) return fail("topK must be in [1, numRoutedExperts]");
    if (cfg.expertInterDim == 0U || (cfg.expertInterDim % 64U) != 0U) {
        return fail("expertInterDim must be a positive multiple of 64");
    }
    if (cfg.numSharedExperts > 0U && (cfg.sharedInterDim == 0U || (cfg.sharedInterDim % 64U) != 0U)) {
        return fail("sharedInterDim must be a positive multiple of 64 when numSharedExperts > 0");
    }
    if (cfg.tileM == 0U || (cfg.tileM % 16U) != 0U) return fail("tileM must be a positive multiple of 16");
    if (cfg.tileN == 0U || (cfg.tileN % 64U) != 0U) return fail("tileN must be a positive multiple of 64");
    if (cfg.numSlots == 0U || cfg.numSlots > kMaxSlots) return fail("numSlots must be in [1, 4]");
    if (cfg.slotA == 0U || cfg.slotA > 3U) return fail("slotA must be in [1, 3]");
    if (cfg.slotB == 0U || cfg.slotB > 2U) return fail("slotB must be in [1, 2]");
    if (cfg.blockDim == 0U) return fail("blockDim must be > 0");

    out = MhMoeFfnTilingData{};
    out.numTokens = cfg.numTokens;
    out.headsLocal = cfg.headsLocal;
    out.mTotal = cfg.numTokens * cfg.headsLocal;
    out.headDim = cfg.headDim;
    out.numRoutedExperts = cfg.numRoutedExperts;
    out.topK = cfg.topK;
    out.expertInterDim = cfg.expertInterDim;
    out.activation = static_cast<uint32_t>(cfg.activation);
    out.numSharedExperts = cfg.numSharedExperts;
    out.sharedInterDim = cfg.numSharedExperts > 0U ? cfg.sharedInterDim : 0U;
    out.sharedM = (cfg.sharedNumTokens > 0U) ? cfg.sharedNumTokens : out.mTotal;
    out.sharedD = (cfg.sharedHiddenDim > 0U) ? cfg.sharedHiddenDim : out.headDim;
    if (out.numSharedExperts > 0U && (out.sharedD == 0U || (out.sharedD % 64U) != 0U)) {
        return fail("sharedHiddenDim must be a positive multiple of 64 when numSharedExperts > 0");
    }

    out.chunkTokens = (cfg.chunkTokens == 0U || cfg.chunkTokens > cfg.numTokens) ? cfg.numTokens : cfg.chunkTokens;
    out.tileM = cfg.tileM;
    out.tileN = cfg.tileN;
    out.numSlots = cfg.numSlots;
    out.slotA = cfg.slotA;
    out.slotB = cfg.slotB;
    out.uMode = static_cast<uint32_t>(cfg.uMode);
    out.uRows = cfg.uRows == 0U ? 256U : cfg.uRows;
    out.splitAct = cfg.splitAct ? 1U : 0U;
    out.actRows = cfg.actRows == 0U ? 64U : cfg.actRows;
    out.blockDim = cfg.blockDim;

    const uint64_t routes = out.TotalRoutes();
    const uint64_t D = out.headDim;
    const uint64_t I = out.expertInterDim;
    const uint64_t S = out.numSharedExperts;
    const uint64_t SI = out.sharedInterDim;
    const uint64_t branches = out.Branches();
    const uint64_t scaleColsD = ScaleColsForDim(out.headDim);
    const uint64_t scaleColsI = ScaleColsForDim(out.expertInterDim);
    const uint64_t scaleColsSI = S > 0U ? ScaleColsForDim(out.sharedInterDim) : 0U;

    uint64_t cursor = 0ULL;
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        const uint64_t offset = cursor;
        cursor += AlignUpU64(bytes == 0ULL ? 64ULL : bytes, kAlign512);
        return offset;
    };

    out.offExpertCounts = alloc(static_cast<uint64_t>(out.numRoutedExperts) * sizeof(int32_t));
    out.offExpertOffsets = alloc((static_cast<uint64_t>(out.numRoutedExperts) + 1ULL) * sizeof(int32_t));
    // Per-AIV local counts [totalAivs, E] + per-AIV local offsets [totalAivs, E]
    const uint64_t totalAivs = static_cast<uint64_t>(out.blockDim) * 2ULL;
    out.offExpertWriteCursor = alloc(2ULL * totalAivs * static_cast<uint64_t>(out.numRoutedExperts) * sizeof(int32_t));
    // Used in barrier-free pipeline to store bucket-ordered topkWeights [routes] + srcRowId [mTotal]
    out.offPermutedRowIdx = alloc((routes + static_cast<uint64_t>(out.mTotal)) * sizeof(int32_t));
    out.offInverseRowMap = alloc(routes * sizeof(int32_t));

    // Routed input after InitRouting: 4-bit MXFP4 packed (D/2 bytes/row) + E8M0 scale
    out.offRoutedXFp4 = alloc(routes * (D / 2ULL));
    out.offRoutedXScale = alloc(routes * scaleColsD);

    // Scheme 1 ring buffers:
    // slotA: GMM1 -> ActQ column slice [slotA, blockDim, BM, branches * w]
    //        When UseRoutedL0CToUb() is true, GMM1 streams L0C -> UB directly (ZERO slotA HBM/L2 workspace!).
    out.offSlotAGmm1Out = out.UseRoutedL0CToUb()
                              ? alloc(64ULL)
                              : alloc(static_cast<uint64_t>(out.slotA) * out.blockDim * out.tileM * branches *
                                      out.tileN * 2ULL);
    // slotB: ActQ -> GMM2 MXFP4 full-row activation [slotB*(wavePair?2:1), blockDim, BM, I / 2] + scales
    const uint64_t effSlotBWaves = static_cast<uint64_t>(out.slotB) * (out.UseRoutedWavePair() ? 2ULL : 1ULL);
    out.offSlotBActFp4 = alloc(effSlotBWaves * out.blockDim * out.tileM * (I / 2ULL));
    out.offSlotBActScale = alloc(effSlotBWaves * out.blockDim * out.tileM * scaleColsI);

    // Routed GMM2 output: BF16 [routes, D]
    out.offRoutedOutBf16 = alloc(routes * D * 2ULL);

    // Shared expert branch (8-bit MXFP8; input sharedXFp8/sharedXScale [sharedM, sharedD] is pre-quantized by caller)
    const uint64_t shM = out.sharedM;
    const uint64_t shD = out.sharedD;
    const bool separateSharedY = (S > 0U) && (shM != out.mTotal || shD != D);
    if (S > 0U) {
        const uint64_t shMStride = out.UseSharedGmm1L0CToUb() ? AlignUpU64(shM, 32ULL) : shM;
        out.offSharedGmm1Out = out.UseSharedGmm1L0CToUb() ? alloc(64ULL) : alloc(S * shM * branches * SI * 2ULL);
        out.offSharedActFp8 = alloc(S * shMStride * SI);
        out.offSharedActScale = alloc(S * shMStride * scaleColsSI);
        // When separateSharedY, SharedGMM2 writes directly to user output sharedY [S, sharedM, sharedD]
        out.offSharedOutBf16 = separateSharedY ? cursor : alloc(S * shM * shD * 2ULL);
    } else {
        out.offSharedGmm1Out = cursor;
        out.offSharedActFp8 = cursor;
        out.offSharedActScale = cursor;
        out.offSharedOutBf16 = cursor;
    }

    // Stage 2 per-phase 32-way parallel schedule (computed by subBlockIdx==0 AIVs in ~3us inside ShActTail):
    //   header: phaseEnd[blockDim][16] (64B-aligned per AIC -> zero false sharing; aligned to 512B)
    //   body:   tasks[blockDim][stage2SchedStride * 2] (8B/task: {w0, rowStart0}; stride multiple of 8 -> 64B-aligned)
    const uint64_t maxStage2TasksTotal = (routes / out.tileM) + static_cast<uint64_t>(out.numRoutedExperts) + 1ULL;
    const uint64_t schedStride = AlignUpU64(CeilDivU64(maxStage2TasksTotal, out.blockDim) + 32ULL, 8ULL);
    out.stage2SchedStride = static_cast<uint32_t>(schedStride);
    const uint64_t schedHeaderBytes = AlignUpU64(static_cast<uint64_t>(out.blockDim) * 64ULL, kAlign512);
    const uint64_t schedBodyBytes = static_cast<uint64_t>(out.blockDim) * schedStride * 2ULL * sizeof(uint32_t);
    out.offStage2Sched = alloc(schedHeaderBytes + schedBodyBytes);

    // Cross-core CV synchronization flags (per AIC core * slots + global barriers)
    const uint64_t syncWords = static_cast<uint64_t>(out.blockDim) * 64ULL + 1024ULL;
    out.offSyncFlags = alloc(syncWords * sizeof(int32_t));
    out.totalWorkspaceBytes = cursor;
    return true;
}

}  // namespace MhMoeFfn

#endif  // MHMOE_FFN_TILING_HPP
