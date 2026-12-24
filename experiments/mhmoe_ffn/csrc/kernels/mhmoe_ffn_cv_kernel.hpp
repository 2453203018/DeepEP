// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Persistent __mix__(1, 2) CV-fused kernel for MH-MoE FFN (InitRouting + Routed FFN + Shared FFN + Unpermute)
// Scheme 1: Activation quantized outputs written back to HBM/L2 (slotB) before GMM2.
// Precision: Routed experts = 4-bit MXFP4, Shared experts = 8-bit MXFP8.

#ifndef MHMOE_FFN_CV_KERNEL_HPP
#define MHMOE_FFN_CV_KERNEL_HPP

#if defined(__NPU_DEVICE__) && defined(__DAV_C310__)

#include "mhmoe_ffn_activation.hpp"
#include "mhmoe_ffn_mx_matmul.hpp"
#include "mhmoe_ffn_routed_mmad.hpp"
#include "../mhmoe_ffn_tiling.hpp"

namespace MhMoeFfn::Device {

// Hardware Ascend 950 (A5 / dav-3510) FFTS flag allocation:
//   Mode 4 (intra-block 1 AIC <-> 2 AIVs, AIV1 automatically offset by +16):
//     0..2:   AIC -> AIV (slotA[0..2] ready in HBM/L2, supports slotA <= 3)
//     3..5:   AIV -> AIC (slotA[0..2] consumed, free for reuse)
//     6..7:   AIV -> AIC (slotB[0..1] full row written back to HBM/L2, supports slotB <= 2)
//     8..9:   AIC -> AIV (slotB[0..1] consumed by GMM2, free for reuse)
//     12:     AIV -> AIC global barrier arrival
//     13:     AIC -> AIV global barrier release
//     14:     AIC -> AIV SharedGMM2 done (fused Stage 3+4)
//   Mode 0x0 (all-core same-type barrier):
//     10: AIV inter-block barrier
//     11: AIC inter-block barrier
constexpr uint8_t kIntraBlockMode = 4U;
constexpr uint16_t kAiv1FlagOffset = 16U;
constexpr uint16_t kFlagGmm1ReadyBase = 0U;   // 0..2
constexpr uint16_t kFlagSlotAFreeBase = 3U;   // 3..5
constexpr uint16_t kFlagSlotBReadyBase = 6U;  // 6..7
constexpr uint16_t kFlagSlotBFreeBase = 8U;   // 8..9
constexpr uint16_t kFlagAivBarrier = 10U;
constexpr uint16_t kFlagAicBarrier = 11U;
constexpr uint16_t kFlagBarrierAivToAic = 12U;
constexpr uint16_t kFlagBarrierAicToAiv = 13U;
constexpr uint16_t kFlagSharedGmm2Done = 14U;
constexpr uint16_t kFlagShGmm1RbReady = 15U;  // AIC -> AIV pipelined SharedGMM1 row-block / final-slice ready

// Sub-row tile size for UB-resident activation + quantization:
//   - GM slotA mode: 16 rows = 16KB inUb (smoothest L2 CV overlap)
//   - L0C -> UB double-buffered mode (w=128, ubSlots=2): 128 rows = 32KB actUb (entire half-tile in 1 shot!)
constexpr uint32_t kActSubRows = 16U;
constexpr uint32_t kUbTileN = 128U;
constexpr uint32_t kUbSlots = 2U;
constexpr uint32_t kUbSlotBytes = 65536U;   // 64 KB per ping-pong UB slot: [0..32KB) gate + [32KB..64KB) up
constexpr uint32_t kUbGateToUpBytes = 32768U;

// Static UB layout for AIV operations (all 256B aligned, total <= 232 KB < 256 KB UB)
struct AivUbLayout {
    static constexpr uint32_t kUbTotalBytes = 256U * 1024U;
    static constexpr uint32_t kInBufOffset = 0U;             // 64 KB: BF16 input (gate+up or x row)
    static constexpr uint32_t kActBufOffset = 64U * 1024U;   // 32 KB: BF16 activation output
    static constexpr uint32_t kQuantOutOffset = 96U * 1024U; // 16 KB: FP4/FP8 quantized output
    static constexpr uint32_t kScaleOutOffset = 112U * 1024U; // 8 KB: packed E8M0 scale
    static constexpr uint32_t kMaxExpOffset = 120U * 1024U;   // 8 KB: maxExp scratch
    static constexpr uint32_t kRecipOffset = 128U * 1024U;    // 8 KB: recipScale scratch
    static constexpr uint32_t kFp32AccOffset = 136U * 1024U;  // 32 KB: FP32 accumulator for Unpermute
    static constexpr uint32_t kAuxBufOffset = 168U * 1024U;   // 32 KB: auxiliary BF16 / int32 buffer (ping)
    static constexpr uint32_t kAuxBuf1Offset = 200U * 1024U;  // 32 KB: auxiliary BF16 / int32 buffer (pong)
    static constexpr uint32_t kMetaBufOffset = 232U * 1024U;  // 16 KB: per-row topk_ids / invMap / weights in UB
};

class MhMoeFfnCvKernel {
public:
    __aicore__ inline MhMoeFfnCvKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sharedXFp8, GM_ADDR sharedXScale, GM_ADDR topkIds,
                                GM_ADDR topkWeights, GM_ADDR routedW1, GM_ADDR routedW1Scale, GM_ADDR routedW2,
                                GM_ADDR routedW2Scale, GM_ADDR sharedW1, GM_ADDR sharedW1Scale, GM_ADDR sharedW2,
                                GM_ADDR sharedW2Scale, GM_ADDR y, GM_ADDR sharedY, GM_ADDR workspace,
                                const MhMoeFfnTilingData* tiling)
    {
        xGm_ = x;
        sharedXFp8Gm_ = sharedXFp8;
        sharedXScaleGm_ = sharedXScale;
        topkIdsGm_ = topkIds;
        topkWeightsGm_ = topkWeights;
        routedW1Gm_ = routedW1;
        routedW1ScaleGm_ = routedW1Scale;
        routedW2Gm_ = routedW2;
        routedW2ScaleGm_ = routedW2Scale;
        sharedW1Gm_ = sharedW1;
        sharedW1ScaleGm_ = sharedW1Scale;
        sharedW2Gm_ = sharedW2;
        sharedW2ScaleGm_ = sharedW2Scale;
        yGm_ = y;
        sharedYGm_ = sharedY;
        wsGm_ = workspace;
        t_ = *tiling;

        blockIdx_ = AscendC::GetBlockIdx();
        subBlockIdx_ = AscendC::GetSubBlockIdx();
        if constexpr (g_coreType == AscendC::AIC) {
            aicId_ = blockIdx_;
            aivGlobalId_ = 0U;
            totalAivs_ = t_.blockDim * 2U;
        } else {
            aicId_ = blockIdx_ / 2U;
            aivGlobalId_ = blockIdx_;
            totalAivs_ = t_.blockDim * 2U;
        }
    }

    __aicore__ inline void MarkAiv(uint32_t idx)
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (aivGlobalId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[idx] = AscendC::GetSystemCycle();
            }
        }
    }

    __aicore__ inline void MarkAic(uint32_t idx)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            if (aicId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[8U + idx] = AscendC::GetSystemCycle();
            }
        }
    }

    __aicore__ inline bool UseBarrierFreePipeline() const
    {
        const bool separateSharedY =
            (t_.numSharedExperts > 0U) && (sharedYGm_ != nullptr || t_.sharedM != t_.mTotal || t_.sharedD != t_.headDim);
        return separateSharedY && t_.UseRoutedL0CToUb() && (t_.topK == 6U) && (t_.headDim <= 512U) &&
               (t_.uRows != 2U) && (t_.uRows != 3U) && (t_.uRows != 101U) && (t_.uRows != 102U);
    }

    __aicore__ inline void Process()
    {
        MarkAiv(0U);
        MarkAic(0U);

        if (UseBarrierFreePipeline()) {
            ProcessBarrierFree();
            return;
        }

        // =====================================================================
        // Stage 1: InitRouting (AIV MXFP4) overlapped directly with Shared GMM1 (AIC MXFP8)
        //          (Shared input sharedXFp8/sharedXScale is pre-quantized MXFP8 by caller!)
        // =====================================================================
        MarkAiv(1U);
        MarkAic(1U);

        // AIC runs Shared GMM1 (MXFP8) concurrently with 64-AIV InitRouting (MXFP4)
        uint64_t coreS1Start = 0ULL;
        uint64_t coreS1End = 0ULL;
        if (t_.uRows == 100U) coreS1Start = AscendC::GetSystemCycle();
        if constexpr (g_coreType == AscendC::AIC) {
            if (t_.numSharedExperts > 0U) {
                RunSharedGmm1MxFp8();
            }
            if (t_.uRows == 100U) coreS1End = AscendC::GetSystemCycle();
            MarkAic(2U);
        } else {
            RunInitRoutingAndQuantMxFp4();
            if (t_.uRows == 100U) coreS1End = AscendC::GetSystemCycle();
            MarkAiv(2U);
        }
        SyncAllMixCores();
        MarkAiv(3U);
        MarkAic(3U);
        if (t_.uRows == 101U) return;

        // =====================================================================
        // Stage 2: Routed Experts FFN CV Pipeline (4-bit MXFP4, Scheme 1 HBM writeback)
        // =====================================================================
        uint64_t coreS2Start = 0ULL;
        uint64_t coreS2End = 0ULL;
        if (t_.uRows == 100U) coreS2Start = AscendC::GetSystemCycle();
        if constexpr (g_coreType == AscendC::AIC) {
            RunRoutedFfnCubeRange(0U, t_.numRoutedExperts);
            if (t_.uRows == 100U) coreS2End = AscendC::GetSystemCycle();
            MarkAic(4U);
        } else {
            RunRoutedActQAndSharedActQRange(0U, t_.numRoutedExperts);
            if (t_.uRows == 100U) coreS2End = AscendC::GetSystemCycle();
            MarkAiv(4U);
        }
        SyncAllMixCores();
        MarkAiv(5U);
        MarkAic(5U);
        if (t_.uRows == 102U) return;

        // =====================================================================
        // Stage 3 (+ optional Stage 4 Fused AddShared when same-shape):
        //   - Separate sharedY mode (shared [S, sharedM, sharedD] vs routed [mTotal, D]):
        //     AIC runs SharedGMM2 writing directly into sharedY [S, sharedM, sharedD] (no SumSharedY in kernel),
        //     while AIV runs 100% continuous Unpermute into y [mTotal, D] in full parallel!
        //   - Same-shape fused mode (shared [mTotal, D] added directly into y [mTotal, D]):
        //     AIC notifies paired AIVs via kFlagSharedGmm2Done and AIV fuses AddShared into Unpermute.
        // =====================================================================
        const bool separateSharedY =
            (t_.numSharedExperts > 0U) && (sharedYGm_ != nullptr || t_.sharedM != t_.mTotal || t_.sharedD != t_.headDim);
        uint64_t coreS3Start = 0ULL;
        uint64_t coreS3End = 0ULL;
        if (t_.uRows == 100U) coreS3Start = AscendC::GetSystemCycle();
        if constexpr (g_coreType == AscendC::AIC) {
            if (t_.numSharedExperts > 0U) {
                if (aicId_ == 0U) {
                    reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[25U] = AscendC::GetSystemCycle();
                }
                RunSharedGmm2MxFp8();
                AscendC::PipeBarrier<PIPE_ALL>();
                if (aicId_ == 0U) {
                    reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[26U] = AscendC::GetSystemCycle();
                }
                if (!separateSharedY) {
                    AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicBarrier);
                    AscendC::CrossCoreWaitFlag(kFlagAicBarrier);
                    AicNotifyPairedAivs<PIPE_FIX>(kFlagSharedGmm2Done);
                }
                if (aicId_ == 0U) {
                    reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[27U] = AscendC::GetSystemCycle();
                }
            }
            if (t_.uRows == 100U) coreS3End = AscendC::GetSystemCycle();
            MarkAic(6U);
        } else {
            RunUnpermuteAndFusedAddShared();
            if (t_.uRows == 100U) coreS3End = AscendC::GetSystemCycle();
            MarkAiv(6U);
        }
        SyncAllMixCores();
        MarkAiv(7U);
        MarkAic(7U);
        if (t_.uRows == 100U) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            if constexpr (g_coreType == AscendC::AIC) {
                const uint32_t base = 64U + aicId_ * 8U;
                prof[base + 0U] = coreS1End - coreS1Start;
                prof[base + 1U] = coreS2End - coreS2Start;
                prof[base + 2U] = coreS3End - coreS3Start;
            } else {
                const uint32_t base = 320U + aivGlobalId_ * 8U;
                prof[base + 0U] = coreS1End - coreS1Start;
                prof[base + 1U] = coreS2End - coreS2Start;
                prof[base + 2U] = coreS3End - coreS3Start;
            }
            AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                AscendC::GlobalTensor<uint64_t>());
        }
        if constexpr (g_coreType == AscendC::AIV) {
            if (aivGlobalId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[16U] = AscendC::GetSystemCycle();
                AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<uint64_t>());
            }
        } else {
            if (aicId_ == 0U) {
                AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<uint64_t>());
            }
        }
    }

private:
    __aicore__ inline GM_ADDR WsPtr(uint64_t byteOffset) const { return wsGm_ + byteOffset; }

    // Hardware all-AIV barrier (does NOT block AIC)
    __aicore__ inline void SyncAllAivOnly()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(kFlagAivBarrier);
            AscendC::CrossCoreWaitFlag(kFlagAivBarrier);
        }
    }

    // Hardware all-AIC barrier (does NOT block AIV)
    __aicore__ inline void SyncAllAicOnly()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicBarrier);
            AscendC::CrossCoreWaitFlag(kFlagAicBarrier);
        }
    }

    // Hardware all-core (AIC + AIV) global barrier matching pto/npu/a5/SyncAll.hpp (Mode 4 + Mode 0x0)
    __aicore__ inline void SyncAllMixCores()
    {
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (g_coreType == AscendC::AIV) {
            // Notify paired AIC (AIV0 -> flag, AIV1 -> flag + 16)
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagBarrierAivToAic);
            // Wait for paired AIC release after all-AIC barrier
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
        } else {
            // Wait for BOTH paired AIV0 and AIV1
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAivToAic);
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAivToAic + kAiv1FlagOffset);
            // All-AIC hardware barrier
            AscendC::CrossCoreSetFlag<0x0, PIPE_FIX>(kFlagAicBarrier);
            AscendC::CrossCoreWaitFlag(kFlagAicBarrier);
            // Release BOTH paired AIV0 and AIV1
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_FIX>(kFlagBarrierAicToAiv);
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_FIX>(kFlagBarrierAicToAiv + kAiv1FlagOffset);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Intra-block Mode 4 helpers for AIC <-> paired (AIV0, AIV1)
    template <pipe_t Pipe>
    __aicore__ inline void AicNotifyPairedAivs(uint16_t flagId)
    {
        AscendC::CrossCoreSetFlag<kIntraBlockMode, Pipe>(flagId);
        AscendC::CrossCoreSetFlag<kIntraBlockMode, Pipe>(flagId + kAiv1FlagOffset);
    }

    template <pipe_t Pipe>
    __aicore__ inline void AicWaitPairedAivs(uint16_t flagId)
    {
        AscendC::CrossCoreWaitFlag<kIntraBlockMode, Pipe>(flagId);
        AscendC::CrossCoreWaitFlag<kIntraBlockMode, Pipe>(flagId + kAiv1FlagOffset);
    }

    // -------------------------------------------------------------------------
    // AIV (64-way parallel): InitRouting
    //   1) Each AIV computes local expert histogram over its contiguous token slice
    //   2) Hardware AIV-only barrier + prefix-sum into expertOffsets & per-AIV localOffsets
    //   3) Hardware AIV-only barrier + 64-AIV parallel MXFP4 quantize-once & scatter
    // -------------------------------------------------------------------------
    __aicore__ inline void RunInitRoutingAndQuantMxFp4()
    {
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t k = t_.topK;
        const uint32_t D = t_.headDim;
        const uint32_t scaleColsD = ScaleColsForDim(D);

        __gm__ int32_t* countsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertCounts));
        __gm__ int32_t* offsetsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertOffsets));
        __gm__ int32_t* localCountsBase = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertWriteCursor));
        __gm__ int32_t* localOffsetsBase = localCountsBase + static_cast<uint64_t>(totalAivs_) * E;
        __gm__ int32_t* invMapGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offInverseRowMap));
        __gm__ const int32_t* topkIds = reinterpret_cast<__gm__ const int32_t*>(topkIdsGm_);

        // Contiguous token range owned by this AIV
        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myRowStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myRowEnd = (myRowStart + rowsPerAiv < t_.mTotal) ? (myRowStart + rowsPerAiv) : t_.mTotal;

        // Step 1: Per-AIV local histogram in UB (hardware dhistv2 when E <= 256, ~50x faster than scalar!)
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[17U] = AscendC::GetSystemCycle();
        }
        AscendC::LocalTensor<int32_t> localCntUb(AscendC::TPosition::VECCALC, AivUbLayout::kAuxBufOffset, E);
        AscendC::Duplicate(localCntUb, static_cast<int32_t>(0), E);
        AscendC::PipeBarrier<PIPE_ALL>();

        __ubuf__ int32_t* localCntPtr = reinterpret_cast<__ubuf__ int32_t*>(localCntUb.GetPhyAddr());
        AscendC::GlobalTensor<int32_t> topkIdsGlobal;
        topkIdsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkIdsGm_));
        // Reserve 16384 ints (+256 tail guard) for hardware histogram
        AscendC::LocalTensor<int32_t> idsBatchUb(AscendC::TPosition::VECIN, AivUbLayout::kInBufOffset, 16384U);
        __ubuf__ int32_t* idsBatchPtr = reinterpret_cast<__ubuf__ int32_t*>(idsBatchUb.GetPhyAddr());
        const uint32_t batchMaxRows = (k > 0U) ? ((16128U / k) > 0U ? (16128U / k) : 1U) : 1U;
        AscendC::DataCopyPadExtParams<int32_t> kPadZero{false, 0, 0, 0};

        if (E <= 256U) {
            AscendC::LocalTensor<uint16_t> histTmpUb(AscendC::TPosition::VECCALC, AivUbLayout::kAuxBuf1Offset, 256U);
            __ubuf__ uint16_t* histTmpPtr = reinterpret_cast<__ubuf__ uint16_t*>(histTmpUb.GetPhyAddr());
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                RunHardwareHistogram256(reinterpret_cast<__ubuf__ uint32_t*>(idsBatchPtr), histTmpPtr, elems, E);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (uint32_t e = 0U; e < E; ++e) {
                    localCntPtr[e] += static_cast<int32_t>(histTmpPtr[e]);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            }
        } else {
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                for (uint32_t idx = 0U; idx < elems; ++idx) {
                    const int32_t eid = idsBatchPtr[idx];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                        localCntPtr[eid] += 1;
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // Copy local histogram to GM [aivGlobalId_, E]
        AscendC::GlobalTensor<int32_t> localCountsGm;
        localCountsGm.SetGlobalBuffer(localCountsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams cntOutParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(localCountsGm, localCntUb, cntOutParams);
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[18U] = AscendC::GetSystemCycle();
        }

        // Step 2: UB-accelerated prefix-sum across (E, totalAivs_) — ZERO scalar GM accesses!
        // AIV 0 loads entire [totalAivs, E] table via ONE DMA (64*256*4 = 64KB) into UB,
        // computes offsets & localOffsets in UB, and DMA-writes back!
        if (aivGlobalId_ == 0U) {
            const uint32_t tableElems = totalAivs_ * E;
            AscendC::GlobalTensor<int32_t> allCntGm;
            allCntGm.SetGlobalBuffer(localCountsBase);
            AscendC::GlobalTensor<int32_t> allOffGm;
            allOffGm.SetGlobalBuffer(localOffsetsBase);
            AscendC::GlobalTensor<int32_t> globalCntGm;
            globalCntGm.SetGlobalBuffer(countsGm);
            AscendC::GlobalTensor<int32_t> globalOffGm;
            globalOffGm.SetGlobalBuffer(offsetsGm);

            // Fits UB directly when totalAivs * E <= 24576 (96KB each for cnt & off; 64*256 = 16384 = 64KB!)
            if (tableElems <= 24576U && E <= 4096U) {
                AscendC::LocalTensor<int32_t> cntTblUb(AscendC::TPosition::VECIN, 0U, tableElems);
                AscendC::LocalTensor<int32_t> offTblUb(AscendC::TPosition::VECOUT, 98304U, tableElems);
                AscendC::LocalTensor<int32_t> expCntUb(AscendC::TPosition::VECOUT, 196608U, E);
                AscendC::LocalTensor<int32_t> expOffUb(AscendC::TPosition::VECOUT, 212992U, E + 1U);

                AscendC::DataCopyExtParams tblParams{1, static_cast<uint32_t>(tableElems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(cntTblUb, allCntGm, tblParams, kPadZero);

                if ((E & 7U) == 0U) {
                    // Vectorized prefix-sum across 64 AIV rows in UB (~0.005 ms vs ~0.24 ms scalar!)
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                    AscendC::Duplicate(expCntUb, static_cast<int32_t>(0), E);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Adds(offTblUb[rowOff], expCntUb, static_cast<int32_t>(0), E);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(expCntUb, expCntUb, cntTblUb[rowOff], E);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());
                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        globalAcc += eCntPtr[e];
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Add(offTblUb[rowOff], offTblUb[rowOff], expOffUb, E);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                    __ubuf__ int32_t* cntPtr = reinterpret_cast<__ubuf__ int32_t*>(cntTblUb.GetPhyAddr());
                    __ubuf__ int32_t* offPtr = reinterpret_cast<__ubuf__ int32_t*>(offTblUb.GetPhyAddr());
                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());

                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        int32_t expTotal = 0;
                        for (uint32_t a = 0U; a < totalAivs_; ++a) {
                            const uint32_t idx = a * E + e;
                            offPtr[idx] = globalAcc + expTotal;
                            expTotal += cntPtr[idx];
                        }
                        eCntPtr[e] = expTotal;
                        globalAcc += expTotal;
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                }

                AscendC::DataCopyPad(allOffGm, offTblUb, tblParams);
                AscendC::DataCopyExtParams eCntP{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyExtParams eOffP{1, static_cast<uint32_t>((E + 1U) * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(globalCntGm, expCntUb, eCntP);
                AscendC::DataCopyPad(globalOffGm, expOffUb, eOffP);
            } else {
                int32_t globalAcc = 0;
                for (uint32_t e = 0U; e < E; ++e) {
                    offsetsGm[e] = globalAcc;
                    int32_t expTotal = 0;
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const int32_t c = localCountsBase[static_cast<uint64_t>(a) * E + e];
                        localOffsetsBase[static_cast<uint64_t>(a) * E + e] = globalAcc + expTotal;
                        expTotal += c;
                    }
                    countsGm[e] = expTotal;
                    globalAcc += expTotal;
                }
                offsetsGm[E] = globalAcc;
                AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<int32_t>());
            }
        }
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[19U] = AscendC::GetSystemCycle();
        }

        // Step 3: 64-AIV parallel MXFP4 quantize-once per source token + scatter to permuted rows
        AscendC::GlobalTensor<int32_t> myLocalOffGm;
        myLocalOffGm.SetGlobalBuffer(localOffsetsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams offInParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> offPadParams{false, 0, 0, 0};
        AscendC::DataCopyPad(localCntUb, myLocalOffGm, offInParams, offPadParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        AscendC::GlobalTensor<bfloat16_t> xGlobal;
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGm_));
        AscendC::GlobalTensor<int8_t> routedXDataGm;
        routedXDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXFp4)));
        AscendC::GlobalTensor<int8_t> routedXScaleGm;
        routedXScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXScale)));
        AscendC::GlobalTensor<int32_t> invMapGlobal;
        invMapGlobal.SetGlobalBuffer(invMapGm);

        const uint32_t qRowBytes = D >> 1U;
        const bool fastDataCopyQ = ((qRowBytes & 31U) == 0U);
        const bool fastDataCopyS = ((scaleColsD & 31U) == 0U);
        // For D=256 (scaleColsD=8), pad each row's 8B scale to 32B via vector Gather so we still batch 32 rows!
        const bool padScale8 = (!fastDataCopyS && scaleColsD == 8U && fastDataCopyQ);
        const uint32_t qBatchRows =
            fastDataCopyS ? ((16384U / D > 0U) ? ((16384U / D > 16U) ? 16U : (16384U / D)) : 1U)
                          : (padScale8 ? 32U : 1U);
        const uint32_t slotElems = qBatchRows * D;
        const uint32_t slotQBytes = qBatchRows * qRowBytes;
        const uint32_t slotScales = qBatchRows * (padScale8 ? 32U : scaleColsD);

        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, slotElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 32768U, slotElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 65536U, slotQBytes);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 73728U, slotQBytes);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 81920U, slotScales);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 86016U, slotScales);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 90112U, qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 98304U, qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint32_t> padIdxUb(AscendC::TPosition::VECCALC, 139264U, padScale8 ? (32U * 8U) : 8U);
        AscendC::LocalTensor<int8_t> sRawUb(AscendC::TPosition::VECCALC, 143360U, padScale8 ? (32U * 8U) : 32U);
        if (padScale8) {
            __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(padIdxUb.GetPhyAddr());
            for (uint32_t r = 0U; r < 32U; ++r) {
                pIdx[r * 8U + 0U] = r * 8U;
                pIdx[r * 8U + 1U] = r * 8U + 4U;
                for (uint32_t c = 2U; c < 8U; ++c) pIdx[r * 8U + c] = 0U;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }

        // Copy per-AIV expert write offsets into scalar stack (1-cycle access vs 15-ns UB bus!)
        int32_t localOffStack[256];
        const bool useLocalStack = (E <= 256U);
        if (useLocalStack) {
            for (uint32_t e = 0U; e < E; ++e) {
                localOffStack[e] = localCntPtr[e];
            }
        }

        // Batch buffer for topkIds & invMap (up to 4096 ints = 16KB each; placed in free UB [106496..139264])
        constexpr uint32_t kRouteBatchCap = 4096U;
        const uint32_t rBatchRows = (k > 0U && (kRouteBatchCap / k) > 0U) ? (kRouteBatchCap / k) : 1U;
        AscendC::LocalTensor<int32_t> batchIdsUb(AscendC::TPosition::VECIN, 106496U, kRouteBatchCap);
        AscendC::LocalTensor<int32_t> batchInvUb(AscendC::TPosition::VECOUT, 122880U, kRouteBatchCap);
        __ubuf__ int32_t* batchIdsPtr = reinterpret_cast<__ubuf__ int32_t*>(batchIdsUb.GetPhyAddr());
        __ubuf__ int32_t* batchInvPtr = reinterpret_cast<__ubuf__ int32_t*>(batchInvUb.GetPhyAddr());

        for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += rBatchRows) {
            const uint32_t cntR = (rBase + rBatchRows <= myRowEnd) ? rBatchRows : (myRowEnd - rBase);
            const uint32_t elems = cntR * k;
            AscendC::DataCopyExtParams bParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(batchIdsUb, topkIdsGlobal[static_cast<uint64_t>(rBase) * k], bParams, kPadZero);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(4);

            // Software-pipelined 16-row ping-pong: single-pass scalar invMap (from 1-cycle stack!) + MTE3 scatter
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

            uint32_t bIter = 0U;
            for (uint32_t i = 0U; i < cntR; i += qBatchRows, ++bIter) {
                const uint32_t curRows = (i + qBatchRows <= cntR) ? qBatchRows : (cntR - i);
                const uint32_t curElems = curRows * D;
                const uint32_t p = bIter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, xGlobal[static_cast<uint64_t>(rBase + i) * D], curElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(
                    reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(padScale8 ? sRawUb.GetPhyAddr() : sOutUb.GetPhyAddr()),
                    curElems);
                if (padScale8) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::LocalTensor<uint32_t> sRawU32(AscendC::TPosition::VECCALC, 143360U, curRows * 2U);
                    AscendC::LocalTensor<uint32_t> sPadU32(AscendC::TPosition::VECOUT, (p == 0U) ? 81920U : 86016U,
                                                           curRows * 8U);
                    AscendC::Gather(sPadU32, sRawU32, padIdxUb, 0U, curRows * 8U);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                if (useLocalStack && fastDataCopyQ && (fastDataCopyS || padScale8) && ((k & 1U) == 0U)) {
                    __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchIdsPtr);
                    __ubuf__ uint64_t* inv64 = reinterpret_cast<__ubuf__ uint64_t*>(batchInvPtr);
                    const uint32_t halfK = k >> 1U;
                    const uint32_t sUbRowStride = padScale8 ? 32U : scaleColsD;
                    const AscendC::DataCopyExtParams sc8Params{1, scaleColsD, 0, 0, 0};
                    for (uint32_t j = 0U; j < curRows; ++j) {
                        const uint32_t pairBase = ((i + j) * k) >> 1U;
                        const uint32_t qOff = j * qRowBytes;
                        const uint32_t sOff = j * sUbRowStride;
                        for (uint32_t sp = 0U; sp < halfK; ++sp) {
                            const uint64_t idPair = ids64[pairBase + sp];
                            const int32_t e0 = static_cast<int32_t>(idPair & 0xFFFFFFFFULL);
                            const int32_t e1 = static_cast<int32_t>(idPair >> 32U);
                            const int32_t p0 = (e0 >= 0 && static_cast<uint32_t>(e0) < E) ? (localOffStack[e0]++) : -1;
                            const int32_t p1 = (e1 >= 0 && static_cast<uint32_t>(e1) < E) ? (localOffStack[e1]++) : -1;
                            inv64[pairBase + sp] = (static_cast<uint64_t>(static_cast<uint32_t>(p0))) |
                                                   (static_cast<uint64_t>(static_cast<uint32_t>(p1)) << 32U);
                            if (p0 >= 0) {
                                const uint64_t p0U = static_cast<uint64_t>(p0);
                                AscendC::DataCopy(routedXDataGm[p0U * qRowBytes], qOutUb[qOff], qRowBytes);
                                if (fastDataCopyS) {
                                    AscendC::DataCopy(routedXScaleGm[p0U * scaleColsD], sOutUb[sOff], scaleColsD);
                                } else {
                                    AscendC::DataCopyPad(routedXScaleGm[p0U * scaleColsD], sOutUb[sOff], sc8Params);
                                }
                            }
                            if (p1 >= 0) {
                                const uint64_t p1U = static_cast<uint64_t>(p1);
                                AscendC::DataCopy(routedXDataGm[p1U * qRowBytes], qOutUb[qOff], qRowBytes);
                                if (fastDataCopyS) {
                                    AscendC::DataCopy(routedXScaleGm[p1U * scaleColsD], sOutUb[sOff], scaleColsD);
                                } else {
                                    AscendC::DataCopyPad(routedXScaleGm[p1U * scaleColsD], sOutUb[sOff], sc8Params);
                                }
                            }
                        }
                    }
                } else {
                    for (uint32_t j = 0U; j < curRows; ++j) {
                        const uint32_t rowBaseIdx = (i + j) * k;
                        const uint32_t qOff = j * qRowBytes;
                        const uint32_t sOff = j * scaleColsD;
                        for (uint32_t s = 0U; s < k; ++s) {
                            const int32_t eid = batchIdsPtr[rowBaseIdx + s];
                            int32_t permRow = -1;
                            if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                                permRow = useLocalStack ? (localOffStack[eid]++) : (localCntPtr[eid]++);
                            }
                            batchInvPtr[rowBaseIdx + s] = permRow;
                            if (permRow >= 0) {
                                const uint64_t pRowU64 = static_cast<uint64_t>(permRow);
                                if (fastDataCopyQ) {
                                    AscendC::DataCopy(routedXDataGm[pRowU64 * qRowBytes], qOutUb[qOff], qRowBytes);
                                } else {
                                    AscendC::LocalTensor<int8_t> qSlice = qOutUb[qOff];
                                    StoreQuantSliceToGm<fp4x2_e2m1_t>(routedXDataGm, qSlice, 1U,
                                                                      static_cast<uint32_t>(permRow), 0U, D, D);
                                }
                                if (fastDataCopyS) {
                                    AscendC::DataCopy(routedXScaleGm[pRowU64 * scaleColsD], sOutUb[sOff], scaleColsD);
                                } else {
                                    AscendC::LocalTensor<int8_t> sSlice = sOutUb[sOff];
                                    StoreScaleSliceToGm(routedXScaleGm, sSlice, 1U, static_cast<uint32_t>(permRow), 0U,
                                                        scaleColsD, D);
                                }
                            }
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(4);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(4);
            AscendC::DataCopyPad(invMapGlobal[static_cast<uint64_t>(rBase) * k], batchInvUb, bParams);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // -------------------------------------------------------------------------
    // AIC: Shared Experts GMM1 (8-bit MXFP8, operates on [sharedM, sharedD]!)
    // -------------------------------------------------------------------------
    __aicore__ inline void RunSharedGmm1MxFp8()
    {
        SharedMxFp8Matmul mm;
        const uint32_t shM = t_.sharedM;
        const uint32_t shD = t_.sharedD;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t branches = t_.Branches();
        const uint32_t outN = branches * SI;
        const uint32_t BM = t_.tileM;
        const uint32_t w = t_.tileN;
        const uint32_t scaleColsShD = ScaleColsForDim(shD);
        const uint64_t w1ExpertBytes = static_cast<uint64_t>(outN) * shD;
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(outN) * scaleColsShD;
        const uint64_t outExpertBytes = static_cast<uint64_t>(shM) * outN * 2ULL;

        const uint32_t mTiles = CeilDivU32(shM, BM);
        const uint32_t nTiles = CeilDivU32(outN, w);
        const uint32_t totalTasks = t_.numSharedExperts * mTiles * nTiles;

        for (uint32_t task = aicId_; task < totalTasks; task += t_.blockDim) {
            const uint32_t nIdx = task % nTiles;
            const uint32_t tmp = task / nTiles;
            const uint32_t mIdx = tmp % mTiles;
            const uint32_t sIdx = tmp / mTiles;

            const uint32_t mStart = mIdx * BM;
            const uint32_t mCount = (mStart + BM <= shM) ? BM : (shM - mStart);
            const uint32_t nStart = nIdx * w;
            const uint32_t nCount = (nStart + w <= outN) ? w : (outN - nStart);

            if (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
                mm.template ComputeTile<half>(
                    sharedXFp8Gm_, sharedXScaleGm_,
                    sharedW1Gm_ + sIdx * w1ExpertBytes, sharedW1ScaleGm_ + sIdx * w1ScaleExpertBytes,
                    WsPtr(t_.offSharedGmm1Out) + sIdx * outExpertBytes,
                    mCount, nCount, shD, outN, outN, mStart, nStart, mStart, nStart,
                    AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                mm.ComputeTile(sharedXFp8Gm_, sharedXScaleGm_,
                               sharedW1Gm_ + sIdx * w1ExpertBytes, sharedW1ScaleGm_ + sIdx * w1ScaleExpertBytes,
                               WsPtr(t_.offSharedGmm1Out) + sIdx * outExpertBytes,
                               mCount, nCount, shD, outN, outN, mStart, nStart, mStart, nStart,
                               AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
    }

    // -------------------------------------------------------------------------
    // AIC: Shared Experts GMM2 (8-bit MXFP8, operates on [sharedM, SI] -> [sharedM, sharedD]!)
    // -------------------------------------------------------------------------
    __aicore__ inline void RunSharedGmm2MxFp8()
    {
        SharedMxFp8Matmul mm;
        const uint32_t shM = t_.sharedM;
        const uint32_t shD = t_.sharedD;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t w = t_.tileN;
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        const uint64_t actExpertBytes = static_cast<uint64_t>(shM) * SI;
        const uint64_t actScaleExpertBytes = static_cast<uint64_t>(shM) * scaleColsSI;
        const uint64_t w2ExpertBytes = static_cast<uint64_t>(shD) * SI;
        const uint64_t w2ScaleExpertBytes = static_cast<uint64_t>(shD) * scaleColsSI;
        const uint64_t outExpertBytes = static_cast<uint64_t>(shM) * shD * 2ULL;

        const uint32_t mTiles = CeilDivU32(shM, BM);
        const uint32_t nTiles = CeilDivU32(shD, w);
        const uint32_t totalTasks = t_.numSharedExperts * mTiles * nTiles;
        const bool directSharedY = (sharedYGm_ != nullptr);
        GM_ADDR outBase = directSharedY ? sharedYGm_ : WsPtr(t_.offSharedOutBf16);
        const AscendC::CacheMode outCache =
            directSharedY ? AscendC::CacheMode::CACHE_MODE_DISABLE : AscendC::CacheMode::CACHE_MODE_NORMAL;

        for (uint32_t task = aicId_; task < totalTasks; task += t_.blockDim) {
            const uint32_t nIdx = task % nTiles;
            const uint32_t tmp = task / nTiles;
            const uint32_t mIdx = tmp % mTiles;
            const uint32_t sIdx = tmp / mTiles;

            const uint32_t mStart = mIdx * BM;
            const uint32_t mCount = (mStart + BM <= shM) ? BM : (shM - mStart);
            const uint32_t nStart = nIdx * w;
            const uint32_t nCount = (nStart + w <= shD) ? w : (shD - nStart);

            mm.ComputeTile(WsPtr(t_.offSharedActFp8) + sIdx * actExpertBytes,
                           WsPtr(t_.offSharedActScale) + sIdx * actScaleExpertBytes,
                           sharedW2Gm_ + sIdx * w2ExpertBytes, sharedW2ScaleGm_ + sIdx * w2ScaleExpertBytes,
                           outBase + sIdx * outExpertBytes,
                           mCount, nCount, SI, shD, shD, mStart, nStart, mStart, nStart,
                           AscendC::CacheMode::CACHE_MODE_NORMAL, outCache);
        }
    }

    template <typename MatmulT>
    __aicore__ inline void RunRoutedGmm2Wave(MatmulT& mm, uint32_t eId, uint32_t rowsCnt, uint32_t rowStart,
                                             uint32_t bsSlot, uint32_t g2NTiles, uint32_t w, uint32_t I, uint32_t D,
                                             uint64_t w2ExpertBytes, uint64_t w2ScaleExpertBytes,
                                             uint64_t slotBCoreDataBytes, uint64_t slotBDataStride,
                                             uint64_t slotBCoreScaleBytes, uint64_t slotBScaleStride)
    {
        AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + bsSlot);
        if (t_.uRows != 3U) {
            GM_ADDR slotBDataPtr = WsPtr(t_.offSlotBActFp4) + bsSlot * slotBDataStride + aicId_ * slotBCoreDataBytes;
            GM_ADDR slotBScalePtr = WsPtr(t_.offSlotBActScale) + bsSlot * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
            for (uint32_t n = 0U; n < g2NTiles; ++n) {
                const uint32_t colD = n * w;
                const uint32_t dW = (colD + w <= D) ? w : (D - colD);
                const AscendC::CacheMode slotBMode =
                    (n + 1U == g2NTiles) ? AscendC::CacheMode::CACHE_MODE_LAST : AscendC::CacheMode::CACHE_MODE_NORMAL;
                // Streaming write-bypass (CACHE_MODE_DISABLE) on 1.34GB routedOutBf16 prevents L2 eviction!
                mm.ComputeTile(slotBDataPtr, slotBScalePtr, routedW2Gm_ + eId * w2ExpertBytes,
                               routedW2ScaleGm_ + eId * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16), rowsCnt, dW, I, D,
                               D, 0U, colD, rowStart, colD, slotBMode, AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        AicNotifyPairedAivs<PIPE_MTE2>(kFlagSlotBFreeBase + bsSlot);
    }

    // -------------------------------------------------------------------------
    // AIC: Double-Buffered L0C -> UB (256x128, L0C_STAGES=2, ubSlots=2) Routed FFN CV Pipeline
    // -------------------------------------------------------------------------
    __aicore__ inline void RunRoutedFfnCubeRangeUb(uint32_t eBegin, uint32_t eEnd)
    {
        RoutedMxFp4MatmulUb mm;
        const uint32_t D = t_.headDim;
        const uint32_t I = t_.expertInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t wUb = kUbTileN;
        const uint32_t g1Slices = CeilDivU32(I, wUb);
        const uint32_t g2NTiles = CeilDivU32(D, wUb);
        const uint32_t scaleColsD = ScaleColsForDim(D);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t w1ExpertBytes = static_cast<uint64_t>(2U) * I * (D / 2ULL);
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(2U) * I * scaleColsD;
        const uint64_t w2ExpertBytes = static_cast<uint64_t>(D) * (I / 2ULL);
        const uint64_t w2ScaleExpertBytes = static_cast<uint64_t>(D) * scaleColsI;

        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        uint32_t waveIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localWaveIdx = 0U;

        bool hasPendingGmm2 = false;
        uint32_t prevE = 0U;
        uint32_t prevRows = 0U;
        uint32_t prevGlobalRowStart = 0U;
        uint32_t prevBs = 0U;

        const bool profDetail = ((t_.uRows == 100U || t_.uRows == 106U) && aicId_ == 0U);
        uint64_t accGmm1Cyc = 0ULL;
        uint64_t accGmm2Cyc = 0ULL;

        for (uint32_t e = eBegin; e < eEnd; ++e) {
            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows; tileOff += BM) {
                const bool mine = (waveIdx % t_.blockDim) == aicId_;
                ++waveIdx;
                if (!mine) continue;

                const uint32_t rows = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t globalRowStart = eStart + tileOff;
                const uint32_t bs = localWaveIdx % t_.slotB;
                ++localWaveIdx;

                uint64_t tG1 = 0ULL;
                if (profDetail) tG1 = AscendC::GetSystemCycle();
                for (uint32_t s = 0U; s < g1Slices; ++s) {
                    const uint32_t colStart = s * wUb;
                    const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
                    const uint32_t as = sliceCounter & 1U;
                    if (sliceCounter >= kUbSlots) {
                        AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
                    }
                    ++sliceCounter;

                    if (t_.uRows != 3U) {
                        const AscendC::CacheMode lastSliceMode =
                            (s + 1U == g1Slices) ? AscendC::CacheMode::CACHE_MODE_LAST
                                                 : AscendC::CacheMode::CACHE_MODE_NORMAL;
                        const uint32_t gateUbOff = as * kUbSlotBytes;
                        const uint32_t upUbOff = gateUbOff + kUbGateToUpBytes;
                        mm.template ComputeTileToUb<half>(
                            WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                            routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                            gateUbOff, rows, colW, D, 2U * I, wUb, globalRowStart, colStart,
                            AscendC::CacheMode::CACHE_MODE_NORMAL);
                        mm.template ComputeTileToUb<half>(
                            WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                            routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                            upUbOff, rows, colW, D, 2U * I, wUb, globalRowStart, I + colStart,
                            lastSliceMode);
                    }
                    AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + as);
                }
                if (profDetail) accGmm1Cyc += (AscendC::GetSystemCycle() - tG1);

                uint64_t tG2 = 0ULL;
                if (profDetail) tG2 = AscendC::GetSystemCycle();
                if (hasPendingGmm2 && t_.slotB >= 2U) {
                    RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, wUb, I, D,
                                      w2ExpertBytes, w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride,
                                      slotBCoreScaleBytes, slotBScaleStride);
                }
                if (t_.slotB >= 2U) {
                    hasPendingGmm2 = true;
                    prevE = e;
                    prevRows = rows;
                    prevGlobalRowStart = globalRowStart;
                    prevBs = bs;
                } else {
                    RunRoutedGmm2Wave(mm, e, rows, globalRowStart, bs, g2NTiles, wUb, I, D, w2ExpertBytes,
                                      w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                                      slotBScaleStride);
                }
                if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - tG2);
            }
        }

        if (hasPendingGmm2) {
            uint64_t tG2 = 0ULL;
            if (profDetail) tG2 = AscendC::GetSystemCycle();
            RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, wUb, I, D, w2ExpertBytes,
                              w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                              slotBScaleStride);
            if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - tG2);
        }

        const uint32_t trailingA = (sliceCounter < kUbSlots) ? sliceCounter : kUbSlots;
        for (uint32_t i = 0U; i < trailingA; ++i) {
            const uint32_t as = (sliceCounter - trailingA + i) & 1U;
            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
        }
        if (profDetail) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            prof[40U] = accGmm1Cyc;
            prof[41U] = accGmm2Cyc;
            prof[42U] = localWaveIdx;
        }
    }

    // -------------------------------------------------------------------------
    // AIC: Routed Experts FFN CV Pipeline for expert range [eBegin, eEnd)
    // -------------------------------------------------------------------------
    __aicore__ inline void RunRoutedFfnCubeRange(uint32_t eBegin, uint32_t eEnd)
    {
        if (t_.UseRoutedL0CToUb()) {
            RunRoutedFfnCubeRangeUb(eBegin, eEnd);
            return;
        }
        RoutedMxFp4Matmul mm;
        const uint32_t D = t_.headDim;
        const uint32_t I = t_.expertInterDim;
        const uint32_t branches = t_.Branches();
        const uint32_t BM = t_.tileM;
        const uint32_t w = t_.tileN;
        const uint32_t g1Slices = t_.RoutedGmm1Slices();
        const uint32_t g2NTiles = t_.RoutedGmm2NTiles();
        const uint32_t scaleColsD = ScaleColsForDim(D);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t w1ExpertBytes = static_cast<uint64_t>(branches) * I * (D / 2ULL);
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(branches) * I * scaleColsD;
        const uint64_t w2ExpertBytes = static_cast<uint64_t>(D) * (I / 2ULL);
        const uint64_t w2ScaleExpertBytes = static_cast<uint64_t>(D) * scaleColsI;

        const uint64_t slotACoreBytes = static_cast<uint64_t>(BM) * branches * w * 2ULL;
        const uint64_t slotAStrideBytes = static_cast<uint64_t>(t_.blockDim) * slotACoreBytes;
        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        uint32_t waveIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localWaveIdx = 0U;

        // 1-wave delayed GMM2 state (Scheme 1 wave-pipelined CV overlap):
        bool hasPendingGmm2 = false;
        uint32_t prevE = 0U;
        uint32_t prevRows = 0U;
        uint32_t prevGlobalRowStart = 0U;
        uint32_t prevBs = 0U;

        const bool profDetail = ((t_.uRows == 100U || t_.uRows == 106U) && aicId_ == 0U);
        const uint32_t effSlotA = t_.slotA;
        uint64_t accGmm1Cyc = 0ULL;
        uint64_t accGmm2Cyc = 0ULL;

        for (uint32_t e = eBegin; e < eEnd; ++e) {
            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows; tileOff += BM) {
                const bool mine = (waveIdx % t_.blockDim) == aicId_;
                ++waveIdx;
                if (!mine) continue;

                const uint32_t rows = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t globalRowStart = eStart + tileOff;
                const uint32_t bs = localWaveIdx % t_.slotB;
                ++localWaveIdx;

                uint64_t tG1 = 0ULL;
                if (profDetail) tG1 = AscendC::GetSystemCycle();
                // 1) GMM1 column-slice loop
                for (uint32_t s = 0U; s < g1Slices; ++s) {
                    const uint32_t colStart = s * w;
                    const uint32_t colW = (colStart + w <= I) ? w : (I - colStart);
                    const uint32_t as = sliceCounter % effSlotA;
                    if (sliceCounter >= effSlotA) {
                        AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
                    }
                    ++sliceCounter;

                    if (t_.uRows != 3U) {
                        const AscendC::CacheMode lastSliceMode =
                            (s + 1U == g1Slices) ? AscendC::CacheMode::CACHE_MODE_LAST
                                                 : AscendC::CacheMode::CACHE_MODE_NORMAL;
                        GM_ADDR slotAPtr =
                            WsPtr(t_.offSlotAGmm1Out) + as * slotAStrideBytes + aicId_ * slotACoreBytes;
                        if (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
                            mm.template ComputeTile<half>(
                                WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                                routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                slotAPtr, rows, colW, D, 2U * I, 2U * w, globalRowStart, colStart, 0U, 0U,
                                AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_NORMAL);
                            mm.template ComputeTile<half>(
                                WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                                routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                slotAPtr, rows, colW, D, 2U * I, 2U * w, globalRowStart, I + colStart, 0U, w,
                                lastSliceMode, AscendC::CacheMode::CACHE_MODE_NORMAL);
                        } else if (branches == 2U) {
                            mm.ComputeTile(WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                                           routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                           slotAPtr, rows, colW, D, 2U * I, 2U * w, globalRowStart, colStart, 0U, 0U,
                                           AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_NORMAL);
                            mm.ComputeTile(WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                                           routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                           slotAPtr, rows, colW, D, 2U * I, 2U * w, globalRowStart, I + colStart, 0U, w,
                                           lastSliceMode, AscendC::CacheMode::CACHE_MODE_NORMAL);
                        } else {
                            mm.ComputeTile(WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                                           routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                           slotAPtr, rows, colW, D, I, w, globalRowStart, colStart, 0U, 0U,
                                           lastSliceMode, AscendC::CacheMode::CACHE_MODE_NORMAL);
                        }
                    }
                    AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + as);
                }
                if (profDetail) accGmm1Cyc += (AscendC::GetSystemCycle() - tG1);

                // 2) Execute PREVIOUS wave's GMM2 now (overlaps with CURRENT wave's ActQ!)
                uint64_t tG2 = 0ULL;
                if (profDetail) tG2 = AscendC::GetSystemCycle();
                if (hasPendingGmm2 && t_.slotB >= 2U) {
                    RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, w, I, D,
                                      w2ExpertBytes, w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride,
                                      slotBCoreScaleBytes, slotBScaleStride);
                }

                if (t_.slotB >= 2U) {
                    hasPendingGmm2 = true;
                    prevE = e;
                    prevRows = rows;
                    prevGlobalRowStart = globalRowStart;
                    prevBs = bs;
                } else {
                    RunRoutedGmm2Wave(mm, e, rows, globalRowStart, bs, g2NTiles, w, I, D, w2ExpertBytes,
                                      w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                                      slotBScaleStride);
                }
                if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - tG2);
            }
        }

        // Epilogue: flush final pending wave's GMM2
        if (hasPendingGmm2) {
            uint64_t tG2 = 0ULL;
            if (profDetail) tG2 = AscendC::GetSystemCycle();
            RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, w, I, D, w2ExpertBytes,
                              w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                              slotBScaleStride);
            if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - tG2);
        }

        // Drain final pending SlotAFree flags so FFTS counters return to 0 cleanly
        const uint32_t trailingA = (sliceCounter < effSlotA) ? sliceCounter : effSlotA;
        for (uint32_t i = 0U; i < trailingA; ++i) {
            const uint32_t as = (sliceCounter - trailingA + i) % effSlotA;
            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
        }
        if (profDetail) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            prof[40U] = accGmm1Cyc;
            prof[41U] = accGmm2Cyc;
            prof[42U] = localWaveIdx;
        }
    }

    // -------------------------------------------------------------------------
    // Dual AIV: Routed ActQ for [eBegin, eEnd) + wave-end coalesced slotBScale + Shared ActQ gap-fill
    //   ZERO V_S stalls inside ProcessActQuantBlock, AND ZERO 8-byte strided HBM writes to slotBScale!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunRoutedActQAndSharedActQRange(uint32_t eBegin, uint32_t eEnd)
    {
        const uint32_t I = t_.expertInterDim;
        const uint32_t branches = t_.Branches();
        const uint32_t BM = t_.tileM;
        const uint32_t w = t_.tileN;
        const uint32_t g1Slices = t_.RoutedGmm1Slices();
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t slotACoreBytes = static_cast<uint64_t>(BM) * branches * w * 2ULL;
        const uint64_t slotAStrideBytes = static_cast<uint64_t>(t_.blockDim) * slotACoreBytes;
        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        const bool useL0CToUb = t_.UseRoutedL0CToUb();
        const uint32_t totalSharedRows = t_.numSharedExperts * t_.sharedM;
        // In L0C->UB mode, smaller 8-row SharedActQ chunks (~3.8us) hide completely behind AIC's ~4us GMM2 wave!
        const uint32_t autoChunk = useL0CToUb
                                       ? ((totalSharedRows <= 32768U) ? ((t_.mTotal > 49152U) ? 8U : 12U) : 16U)
                                       : ((totalSharedRows <= 32768U) ? 32U : 14U);
        const uint32_t sharedChunk = (t_.actRows >= 64U) ? autoChunk : t_.actRows;
        uint32_t sharedNextRow = aivGlobalId_ * sharedChunk;

        // Precompute hardware vgather byte-offset table ONCE for wave-end coalesced slotBScale:
        //   - L0C -> UB mode (w=128, ubSlots=2): sliceScale=4B (1 uint32/row/slice), waveSl [188416..204800] (512B/slice)
        //   - GM slotA mode  (w=256):            sliceScale=8B (2 uint32/row/slice), waveSl [147456..163840] (1024B/slice)
        const uint32_t effW = useL0CToUb ? kUbTileN : w;
        const uint32_t effG1Slices = useL0CToUb ? CeilDivU32(I, kUbTileN) : g1Slices;
        const uint32_t waveSlBase = useL0CToUb ? 188416U : 147456U;
        const uint32_t wavePackBase = useL0CToUb ? 204800U : 163840U;
        const uint32_t scaleGatherIdxBase = useL0CToUb ? 221184U : 180224U;
        const uint32_t maxHalfRows = (BM + 1U) / 2U;
        const uint32_t wordsPerRowSlice = useL0CToUb ? 1U : 2U;
        const uint32_t bytesPerSliceBuf = useL0CToUb ? 512U : 1024U;
        const bool canVecCoalesceScale =
            useL0CToUb
                ? ((I % kUbTileN == 0U) && effG1Slices <= 32U && maxHalfRows <= 128U && scaleColsI == effG1Slices * 4U)
                : (w == 256U && (I % w == 0U) && g1Slices <= 16U && maxHalfRows <= 128U && scaleColsI == g1Slices * 8U);
        AscendC::LocalTensor<uint32_t> scaleGatherIdxUb(
            AscendC::TPosition::VECCALC, scaleGatherIdxBase,
            canVecCoalesceScale ? (maxHalfRows * wordsPerRowSlice * effG1Slices) : 32U);
        if (canVecCoalesceScale && t_.uRows != 2U) {
            __ubuf__ uint32_t* idxPtr = reinterpret_cast<__ubuf__ uint32_t*>(scaleGatherIdxUb.GetPhyAddr());
            if (useL0CToUb) {
                for (uint32_t r = 0U; r < maxHalfRows; ++r) {
                    const uint32_t dstRowBase = r * effG1Slices;
                    for (uint32_t s = 0U; s < effG1Slices; ++s) {
                        idxPtr[dstRowBase + s] = s * bytesPerSliceBuf + r * 4U;
                    }
                }
            } else {
                for (uint32_t r = 0U; r < maxHalfRows; ++r) {
                    const uint32_t dstRowBase = r * (2U * g1Slices);
                    for (uint32_t s = 0U; s < g1Slices; ++s) {
                        const uint32_t srcBase = s * 1024U + r * 8U;
                        idxPtr[dstRowBase + s * 2U] = srcBase;
                        idxPtr[dstRowBase + s * 2U + 1U] = srcBase + 4U;
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }
        if (useL0CToUb && t_.uRows == 3U) {
            // Vec-only diagnostic skips AIC GMM1 -> zero UB[0..128KB] once so FP16 Exp/Div never sees NaN/Inf
            AscendC::LocalTensor<half> zeroUb(AscendC::TPosition::VECCALC, 0U, 65536U);
            AscendC::Duplicate(zeroUb, static_cast<half>(0.0F), 65536U);
            AscendC::PipeBarrier<PIPE_V>();
        }

        uint32_t waveIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localWaveIdx = 0U;

        const bool profDetail = (t_.uRows == 100U && aivGlobalId_ == 0U);
        uint64_t accActQCyc = 0ULL;
        uint64_t accGatherCyc = 0ULL;
        uint64_t accShInLoopCyc = 0ULL;
        uint64_t accShEpiCyc = 0ULL;
        uint64_t accWaitBCyc = 0ULL;
        uint64_t inLoopShChunks = 0ULL;
        uint64_t epiShChunks = 0ULL;
        const bool asyncWaveScale = canVecCoalesceScale && (t_.uRows != 2U);
        const bool persistPingPong = (t_.uRows != 2U);
        uint32_t pingIter = 0U;
        if (asyncWaveScale) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(5);
        }
        if (persistPingPong) {
            if (!useL0CToUb) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
        }

        for (uint32_t e = eBegin; e < eEnd; ++e) {
            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows; tileOff += BM) {
                const bool mine = (waveIdx % t_.blockDim) == aicId_;
                ++waveIdx;
                if (!mine) continue;

                const uint32_t rows = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t bs = localWaveIdx % t_.slotB;
                if (localWaveIdx >= t_.slotB) {
                    uint64_t tWb = 0ULL;
                    if (profDetail) tWb = AscendC::GetSystemCycle();
                    AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + bs);
                    if (profDetail) accWaitBCyc += (AscendC::GetSystemCycle() - tWb);
                }
                ++localWaveIdx;

                const uint32_t halfRows =
                    useL0CToUb ? ((rows <= 16U) ? rows : (((rows + 31U) >> 5U) << 4U)) : ((rows + 1U) / 2U);
                const uint32_t myRowStart = (subBlockIdx_ == 0U) ? 0U : halfRows;
                const uint32_t myRowCount =
                    (subBlockIdx_ == 0U) ? halfRows : ((rows > halfRows) ? (rows - halfRows) : 0U);

                GM_ADDR slotBDataPtr = WsPtr(t_.offSlotBActFp4) + bs * slotBDataStride + aicId_ * slotBCoreDataBytes;
                GM_ADDR slotBScalePtr =
                    WsPtr(t_.offSlotBActScale) + bs * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                const bool useCoalesce = canVecCoalesceScale && (myRowCount > 0U);

                // Decide BEFORE slices whether this wave will run SharedActQ (so L0C->UB holds UB lock across SharedActQ!)
                const uint32_t shWaveMask = useL0CToUb ? ((t_.mTotal > 49152U) ? 1U : 0U)
                                                       : ((t_.mTotal > 49152U) ? 7U : 1U);
                const bool runSharedThisWave =
                    ((totalSharedRows > 32768U) || (((localWaveIdx - 1U) & shWaveMask) == 0U)) &&
                    (t_.numSharedExperts > 0U) && (t_.splitAct != 0U) && (t_.uRows != 2U) &&
                    (sharedNextRow < totalSharedRows);

                uint64_t tAq = 0ULL;
                if (profDetail) tAq = AscendC::GetSystemCycle();
                if (myRowCount > 0U && t_.uRows != 2U) {
                    if (useL0CToUb) {
                        ProcessRoutedWaveSlicesUb(sliceCounter, pingIter, effG1Slices, effW, I, scaleColsI,
                                                  slotBDataPtr, slotBScalePtr, myRowStart, myRowCount, useCoalesce,
                                                  waveSlBase, runSharedThisWave);
                    } else {
                        ProcessRoutedWaveSlices(sliceCounter, pingIter, g1Slices, w, I, scaleColsI, branches,
                                                slotAStrideBytes, slotACoreBytes, slotBDataPtr, slotBScalePtr,
                                                myRowStart, myRowCount, useCoalesce);
                    }
                } else {
                    for (uint32_t s = 0U; s < effG1Slices; ++s) {
                        if (useL0CToUb) {
                            const uint32_t as = sliceCounter & 1U;
                            ++sliceCounter;
                            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + as);
                            if (!(runSharedThisWave && (s + kUbSlots >= effG1Slices))) {
                                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                            }
                        } else {
                            const uint32_t as = sliceCounter % t_.slotA;
                            ++sliceCounter;
                            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagGmm1ReadyBase + as);
                            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE2>(kFlagSlotAFreeBase + as);
                        }
                    }
                }
                if (profDetail) accActQCyc += (AscendC::GetSystemCycle() - tAq);

                // Async Vector Gather + ONE contiguous DataCopy to slotBScale (NO synchronous MTE3 wait!)
                if (useCoalesce && t_.uRows != 2U) {
                    uint64_t tG = 0ULL;
                    if (profDetail) tG = AscendC::GetSystemCycle();
                    const uint32_t waveScBytes = myRowCount * scaleColsI;
                    const uint32_t gatherElems = myRowCount * wordsPerRowSlice * effG1Slices;
                    AscendC::LocalTensor<uint32_t> allSlicesU32(
                        AscendC::TPosition::VECCALC, waveSlBase, effG1Slices * (bytesPerSliceBuf >> 2U));
                    AscendC::LocalTensor<uint32_t> wavePackU32(AscendC::TPosition::VECOUT, wavePackBase, gatherElems);
                    AscendC::LocalTensor<int8_t> wavePackI8(AscendC::TPosition::VECOUT, wavePackBase, waveScBytes);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(5);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Gather(wavePackU32, allSlicesU32, scaleGatherIdxUb, 0U, gatherElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
                    AscendC::GlobalTensor<int8_t> dstScaleGm;
                    dstScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(slotBScalePtr));
                    const uint64_t gmOff = static_cast<uint64_t>(myRowStart) * scaleColsI;
                    if ((waveScBytes & 31U) == 0U && (gmOff & 31ULL) == 0ULL) {
                        AscendC::DataCopy(dstScaleGm[gmOff], wavePackI8, waveScBytes);
                    } else {
                        AscendC::DataCopyExtParams scParams{1, waveScBytes, 0, 0, 0};
                        AscendC::DataCopyPad(dstScaleGm[gmOff], wavePackI8, scParams);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(5);
                    if (profDetail) accGatherCyc += (AscendC::GetSystemCycle() - tG);
                }

                // Signal AIC that full [rows, I] activation is written back to HBM/L2 slotB[bs]
                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBReadyBase + bs);

                // Gap-fill Shared ActQ smoothly spread across waves (~10 calls of 32 rows)
                if (runSharedThisWave) {
                    uint64_t tSh = 0ULL;
                    if (profDetail) tSh = AscendC::GetSystemCycle();
                    // Drain persistent routed ping-pong events only on the few waves running SharedActQ
                    if (!useL0CToUb) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
                    const uint32_t chunkCnt = (sharedNextRow + sharedChunk <= totalSharedRows)
                                                  ? sharedChunk
                                                  : (totalSharedRows - sharedNextRow);
                    ProcessSharedActQuantRange(sharedNextRow, chunkCnt);
                    sharedNextRow += totalAivs_ * sharedChunk;
                    if (useL0CToUb) {
                        // Release BOTH held L0C->UB ping-pong slots ONLY AFTER SharedActQ finishes using UB[0..147KB]!
                        AscendC::PipeBarrier<PIPE_ALL>();
                        const uint32_t heldCnt = (effG1Slices < kUbSlots) ? effG1Slices : kUbSlots;
                        for (uint32_t hi = 0U; hi < heldCnt; ++hi) {
                            const uint32_t hAs = (sliceCounter - heldCnt + hi) & 1U;
                            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + hAs);
                        }
                    } else {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
                    if (profDetail) {
                        accShInLoopCyc += (AscendC::GetSystemCycle() - tSh);
                        ++inLoopShChunks;
                    }
                }
            }
        }

        if (persistPingPong) {
            if (!useL0CToUb) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        }
        if (asyncWaveScale) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(5);
        }

        // Drain final pending SlotBFree flags so FFTS counters return to 0 cleanly
        const uint32_t trailingB = (localWaveIdx < t_.slotB) ? localWaveIdx : t_.slotB;
        for (uint32_t i = 0U; i < trailingB; ++i) {
            const uint32_t bs = (localWaveIdx - trailingB + i) % t_.slotB;
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + bs);
        }

        // Drain any remaining Shared ActQ chunks
        if (t_.numSharedExperts > 0U && t_.uRows != 2U) {
            uint64_t tEpi = 0ULL;
            if (profDetail) tEpi = AscendC::GetSystemCycle();
            if (t_.splitAct != 0U) {
                while (sharedNextRow < totalSharedRows) {
                    const uint32_t chunkCnt = (sharedNextRow + sharedChunk <= totalSharedRows)
                                                  ? sharedChunk
                                                  : (totalSharedRows - sharedNextRow);
                    ProcessSharedActQuantRange(sharedNextRow, chunkCnt);
                    sharedNextRow += totalAivs_ * sharedChunk;
                    if (profDetail) ++epiShChunks;
                }
            } else {
                const uint32_t perAiv = CeilDivU32(totalSharedRows, totalAivs_);
                const uint32_t rStart = aivGlobalId_ * perAiv;
                if (rStart < totalSharedRows) {
                    const uint32_t rCnt =
                        (rStart + perAiv <= totalSharedRows) ? perAiv : (totalSharedRows - rStart);
                    ProcessSharedActQuantRange(rStart, rCnt);
                }
            }
            if (profDetail) accShEpiCyc += (AscendC::GetSystemCycle() - tEpi);
        }
        if (profDetail) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            prof[32U] = accGatherCyc;
            prof[33U] = accShInLoopCyc;
            prof[34U] = accShEpiCyc;
            prof[35U] = accActQCyc;
            prof[36U] = accWaitBCyc;
            prof[37U] = localWaveIdx;
            prof[38U] = inLoopShChunks;
            prof[39U] = epiShChunks;
        }
    }

    // Ascend 950 double-buffered L0C -> UB (w=128, ubSlots=2, L0C_STAGES=2) Routed ActQ pipeline:
    //   ZERO slotA MTE2 reads! AIC Fixpipe writes FP16 gate/up into alternating UB ping-pong slots:
    //     Slot 0: [0..32KB) gate, [32KB..64KB) up;  Slot 1: [64KB..96KB) gate, [96KB..128KB) up
    //   Processes all 128 half-tile rows in ONE pass (2 contiguous 128-col rows = 256 contiguous elems for DIST_DINTLV_B16!)
    //   and releases kFlagSlotAFreeBase+as IMMEDIATELY after SwiGLU7 reads UB -> 100% Cube/Vector overlap!
    __aicore__ inline void ProcessRoutedWaveSlicesUb(uint32_t& sliceCounter, uint32_t& iter, uint32_t g1Slices,
                                                     uint32_t wUb, uint32_t I, uint32_t scaleColsI, GM_ADDR dstQuantGm,
                                                     GM_ADDR dstScaleGm, uint32_t rowStart, uint32_t rowCount,
                                                     bool useCoalesce, uint32_t waveSlBase, bool holdLastSliceUb)
    {
        const uint32_t maxOutElems = 128U * wUb;  // 128 * 128 = 16384 elems (32 KB BF16)
        const uint32_t maxScaleElems = maxOutElems / 32U;

        AscendC::GlobalTensor<int8_t> dstData;
        dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstQuantGm));
        AscendC::GlobalTensor<int8_t> dstScale;
        dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstScaleGm));

        // UB layout (total 232 KB < 256 KB, 100% disjoint from waveSl/wavePack/gatherIdx at [188416..237568]):
        //   [0..65536)       Slot 0: gate0[128,128] (32KB) + up0[128,128] (32KB)
        //   [65536..131072)  Slot 1: gate1[128,128] (32KB) + up1[128,128] (32KB)
        //   [131072..163840) actUb     bf16[128, 128]      (32 KB)
        //   [163840..172032) qOutUb0   int8[128, 64]       (8 KB)
        //   [172032..180224) qOutUb1   int8[128, 64]       (8 KB)
        //   [180224..182272) maxExpUb  uint16[128 * 4]     (2 KB)
        //   [182272..184320) recipUb   uint16[128 * 4]     (2 KB)
        //   [184320..186368) sOutUb0   int8[128 * 4]       (2 KB)
        //   [186368..188416) sOutUb1   int8[128 * 4]       (2 KB)
        AscendC::LocalTensor<half> gateUb0(AscendC::TPosition::VECCALC, 0U, maxOutElems);
        AscendC::LocalTensor<half> upUb0(AscendC::TPosition::VECCALC, kUbGateToUpBytes, maxOutElems);
        AscendC::LocalTensor<half> gateUb1(AscendC::TPosition::VECCALC, kUbSlotBytes, maxOutElems);
        AscendC::LocalTensor<half> upUb1(AscendC::TPosition::VECCALC, kUbSlotBytes + kUbGateToUpBytes, maxOutElems);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 131072U, maxOutElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 163840U, maxOutElems >> 1U);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 172032U, maxOutElems >> 1U);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 180224U, maxScaleElems);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 182272U, maxScaleElems);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 184320U, maxScaleElems);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 186368U, maxScaleElems);

        __ubuf__ half* gatePtr0 = reinterpret_cast<__ubuf__ half*>(gateUb0.GetPhyAddr());
        __ubuf__ half* upPtr0 = reinterpret_cast<__ubuf__ half*>(upUb0.GetPhyAddr());
        __ubuf__ half* gatePtr1 = reinterpret_cast<__ubuf__ half*>(gateUb1.GetPhyAddr());
        __ubuf__ half* upPtr1 = reinterpret_cast<__ubuf__ half*>(upUb1.GetPhyAddr());
        __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
        __ubuf__ uint16_t* maxExpPtr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr());
        __ubuf__ uint16_t* recipPtr = reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr());

        for (uint32_t s = 0U; s < g1Slices; ++s, ++iter) {
            const uint32_t colStart = s * wUb;
            const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
            const uint32_t sliceScaleCols = colW / 32U;
            const uint32_t as = sliceCounter & 1U;
            ++sliceCounter;
            const bool releaseThisSlice = !(holdLastSliceUb && (s + kUbSlots >= g1Slices));

            // Wait directly on PIPE_V for AIC L0C -> UB Fixpipe into slot `as` (ZERO MTE2!)
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + as);

            __ubuf__ half* gateSlotPtr = (as == 0U) ? gatePtr0 : gatePtr1;
            __ubuf__ half* upSlotPtr = (as == 0U) ? upPtr0 : upPtr1;

            const uint32_t p = iter & 1U;
            auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
            auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;
            AscendC::LocalTensor<int8_t> waveSlUb(AscendC::TPosition::VECOUT,
                                                  useCoalesce ? (waveSlBase + s * 512U) : waveSlBase,
                                                  useCoalesce ? (rowCount * sliceScaleCols) : 32U);
            __ubuf__ int8_t* scaleDstPtr =
                useCoalesce ? reinterpret_cast<__ubuf__ int8_t*>(waveSlUb.GetPhyAddr())
                            : reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr());
            __ubuf__ int8_t* qOutPtr = reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr());

            if (colW == 128U) {
                const uint32_t evenRows = rowCount & ~1U;
                const bool hasOddTail = ((rowCount & 1U) != 0U);
                if (evenRows > 0U) {
                    // 2 contiguous 128-col rows = 256 contiguous elems (32-elem MX groups never cross 128-col rows!)
                    RunSwiGlu7Fp16AndMaxExpDeintlv(gateSlotPtr, upSlotPtr, actPtr, maxExpPtr, evenRows >> 1U, 256U,
                                                   256U);
                    if (!hasOddTail && releaseThisSlice) {
                        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                    QuantizeDeintlvUbFromMaxExp<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr, scaleDstPtr,
                                                              evenRows * 128U);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                }
                if (hasOddTail) {
                    AscendC::PipeBarrier<PIPE_V>();
                    RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr + evenRows * 128U, upSlotPtr + evenRows * 128U, actPtr, 1U,
                                             128U, 128U, 128U);
                    if (releaseThisSlice) {
                        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    // Write odd row's 4B scale to 32B-aligned scratch (actPtr + 8192) then scalar-copy to scaleDstPtr!
                    __ubuf__ int8_t* oddScTmp = reinterpret_cast<__ubuf__ int8_t*>(actPtr + 8192U);
                    QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr + evenRows * 64U, oddScTmp,
                                                     128U);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(6);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(6);
                    reinterpret_cast<__ubuf__ uint32_t*>(scaleDstPtr)[evenRows] =
                        reinterpret_cast<__ubuf__ uint32_t*>(oddScTmp)[0];
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(6);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(6);
                }
            } else {
                RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr, upSlotPtr, actPtr, rowCount, colW, wUb, colW);
                if (releaseThisSlice) {
                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr, scaleDstPtr, rowCount * colW);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
            StoreQuantSliceToGm<fp4x2_e2m1_t>(dstData, qOutUb, rowCount, rowStart, colStart, I, colW);
            if (!useCoalesce) {
                StoreScaleSliceToGm(dstScale, sOutUb, rowCount, rowStart, colStart, scaleColsI, colW);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
        }
    }

    // Persistent cross-wave & cross-slice ping-pong pipeline over all g1Slices of one wave:
    //   Caller arms V_MTE2(0/1) & MTE3_V(0/1) ONCE across waves -> eliminates wave cold-starts & MTE3 drains!
    __aicore__ inline void ProcessRoutedWaveSlices(uint32_t& sliceCounter, uint32_t& iter, uint32_t g1Slices,
                                                   uint32_t w, uint32_t I, uint32_t scaleColsI, uint32_t branches,
                                                   uint64_t slotAStrideBytes, uint64_t slotACoreBytes,
                                                   GM_ADDR dstQuantGm, GM_ADDR dstScaleGm, uint32_t rowStart,
                                                   uint32_t rowCount, bool useCoalesce)
    {
        const uint32_t srcRowStride = branches * w;
        const uint32_t halfSrcStride = w;
        const uint32_t maxInElems = kActSubRows * srcRowStride;
        const uint32_t maxOutElems = kActSubRows * w;
        const uint32_t maxScaleElems = maxOutElems / 32U;

        AscendC::GlobalTensor<int8_t> dstData;
        dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstQuantGm));
        AscendC::GlobalTensor<int8_t> dstScale;
        dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstScaleGm));

        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, maxInElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 32768U, maxInElems);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 65536U, maxOutElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 98304U, maxOutElems);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 114688U, maxOutElems);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 131072U, maxScaleElems);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 135168U, maxScaleElems);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 139264U, maxScaleElems);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 143360U, maxScaleElems);

        const bool isSwiGlu7 = (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7));

        for (uint32_t s = 0U; s < g1Slices; ++s) {
            const uint32_t colStart = s * w;
            const uint32_t colW = (colStart + w <= I) ? w : (I - colStart);
            const uint32_t sliceScaleCols = colW / 32U;
            const uint32_t as = sliceCounter % t_.slotA;
            ++sliceCounter;

            // Only PIPE_MTE2 waits for next slice; PIPE_V & PIPE_MTE3 keep draining previous slice concurrently!
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagGmm1ReadyBase + as);

            GM_ADDR slotAPtr = WsPtr(t_.offSlotAGmm1Out) + as * slotAStrideBytes + aicId_ * slotACoreBytes;
            AscendC::GlobalTensor<bfloat16_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(slotAPtr));
            srcGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_LAST);

            AscendC::LocalTensor<int8_t> waveSlUb(AscendC::TPosition::VECOUT,
                                                  useCoalesce ? (147456U + s * 1024U) : 147456U,
                                                  useCoalesce ? (rowCount * sliceScaleCols) : 32U);
            __ubuf__ int8_t* waveSlPtr = reinterpret_cast<__ubuf__ int8_t*>(waveSlUb.GetPhyAddr());
            const bool fusedSwi7 = isSwiGlu7 && ((colW & 255U) == 0U);

            for (uint32_t rOff = 0U; rOff < rowCount; rOff += kActSubRows, ++iter) {
                const uint32_t subR = (rOff + kActSubRows <= rowCount) ? kActSubRows : (rowCount - rOff);
                const uint32_t curRow = rowStart + rOff;
                const uint32_t elemCount = subR * colW;
                const uint32_t p = iter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, srcGm[static_cast<uint64_t>(curRow) * srcRowStride], subR * srcRowStride);
                if (rOff + kActSubRows >= rowCount) {
                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE2>(kFlagSlotAFreeBase + as);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);

                __ubuf__ bfloat16_t* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr());
                __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
                __ubuf__ int8_t* scaleDstPtr =
                    useCoalesce ? (waveSlPtr + rOff * sliceScaleCols)
                                : reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr());

                if (fusedSwi7) {
                    __ubuf__ half* inHalfPtr = reinterpret_cast<__ubuf__ half*>(inUb.GetPhyAddr());
                    RunSwiGlu7Fp16AndMaxExpDeintlv(inHalfPtr, inHalfPtr + halfSrcStride, actPtr,
                                                   reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()), subR,
                                                   colW, srcRowStride);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                    AscendC::PipeBarrier<PIPE_V>();
                    QuantizeDeintlvUbFromMaxExp<fp4x2_e2m1_t>(
                        actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()), scaleDstPtr, elemCount);
                } else {
                    if (isSwiGlu7) {
                        __ubuf__ half* inHalfPtr = reinterpret_cast<__ubuf__ half*>(inUb.GetPhyAddr());
                        RunSwiGlu7Fp16ToBf16Tile(inHalfPtr, inHalfPtr + halfSrcStride, actPtr, subR, colW,
                                                 srcRowStride, colW);
                    } else if (branches == 2U) {
                        RunSwiGluBf16Tile(inPtr, inPtr + halfSrcStride, actPtr, subR, colW, srcRowStride, colW);
                    } else {
                        RunGeluBf16Tile(inPtr, actPtr, subR, colW, srcRowStride, colW);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                    AscendC::PipeBarrier<PIPE_V>();
                    QuantizeUbBf16ToMx<fp4x2_e2m1_t>(
                        actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()), scaleDstPtr, elemCount);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                StoreQuantSliceToGm<fp4x2_e2m1_t>(dstData, qOutUb, subR, curRow, colStart, I, colW);
                if (!useCoalesce) {
                    StoreScaleSliceToGm(dstScale, sOutUb, subR, curRow, colStart, scaleColsI, colW);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
        }
    }

    template <typename QuantType>
    __aicore__ inline void ProcessActQuantBlock(GM_ADDR srcGmm1Gm, GM_ADDR dstQuantGm, GM_ADDR dstScaleGm,
                                                uint32_t rowStart, uint32_t rowCount, uint32_t srcRowStride,
                                                uint32_t dstColOffset, uint32_t sliceCols, uint32_t dstTotalCols,
                                                uint32_t dstTotalScaleCols, uint32_t waveSliceScaleUbOff = 0U,
                                                uint16_t slotAFreeFlag = 0xFFFFU)
    {
        const uint32_t branches = t_.Branches();
        AscendC::GlobalTensor<bfloat16_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(srcGmm1Gm));
        // Hardware-optimal L2 eviction policy for read-once slotA:
        //   GELU (7.3MB fits L2): CACHE_MODE_LAST (hits L2 + evicts cleanly -> 99.4% of Cube-only!)
        //   SwiGLU (14.7MB): CACHE_MODE_DISABLE avoids dead-line writebacks
        srcGm.SetL2CacheHint((branches == 1U) ? AscendC::CacheMode::CACHE_MODE_LAST
                                              : AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> dstData;
        dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstQuantGm));
        AscendC::GlobalTensor<int8_t> dstScale;
        dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dstScaleGm));

        const uint32_t halfSrcStride = srcRowStride / branches;
        const uint32_t maxInElems = kActSubRows * srcRowStride;
        const uint32_t maxOutElems = kActSubRows * sliceCols;
        const uint32_t maxScaleElems = maxOutElems / 32U;
        const uint32_t sliceScaleCols = sliceCols / 32U;

        // Pure MTE2 <-> V <-> MTE3 ping-pong UB layout (ZERO V_S stalls!):
        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, maxInElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 32768U, maxInElems);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 65536U, maxOutElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 98304U, maxOutElems);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 114688U, maxOutElems);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 131072U, maxScaleElems);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 135168U, maxScaleElems);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 139264U, maxScaleElems);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 143360U, maxScaleElems);
        const bool deferScaleToWaveEnd = (waveSliceScaleUbOff != 0U);
        AscendC::LocalTensor<int8_t> waveSlUb(AscendC::TPosition::VECOUT,
                                              deferScaleToWaveEnd ? waveSliceScaleUbOff : 147456U,
                                              deferScaleToWaveEnd ? (rowCount * sliceScaleCols) : 32U);
        __ubuf__ int8_t* waveSlPtr = reinterpret_cast<__ubuf__ int8_t*>(waveSlUb.GetPhyAddr());

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

        uint32_t iter = 0U;
        for (uint32_t rOff = 0U; rOff < rowCount; rOff += kActSubRows, ++iter) {
            const uint32_t subR = (rOff + kActSubRows <= rowCount) ? kActSubRows : (rowCount - rOff);
            const uint32_t curRow = rowStart + rOff;
            const uint32_t elemCount = subR * sliceCols;
            const uint32_t p = iter & 1U;
            auto& inUb = (p == 0U) ? inUb0 : inUb1;
            auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
            auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
            AscendC::DataCopy(inUb, srcGm[static_cast<uint64_t>(curRow) * srcRowStride], subR * srcRowStride);
            if (slotAFreeFlag != 0xFFFFU && (rOff + kActSubRows >= rowCount)) {
                // Early release of slotA immediately after final MTE2 read (before V finishes ~1.5us later!)
                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE2>(slotAFreeFlag);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);

            __ubuf__ bfloat16_t* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr());
            __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
            if (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
                RunSwiGlu7Bf16Tile(inPtr, inPtr + halfSrcStride, actPtr, subR, sliceCols, srcRowStride, sliceCols);
            } else if (branches == 2U) {
                RunSwiGluBf16Tile(inPtr, inPtr + halfSrcStride, actPtr, subR, sliceCols, srcRowStride, sliceCols);
            } else {
                RunGeluBf16Tile(inPtr, actPtr, subR, sliceCols, srcRowStride, sliceCols);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
            AscendC::PipeBarrier<PIPE_V>();

            __ubuf__ int8_t* scaleDstPtr = deferScaleToWaveEnd ? (waveSlPtr + rOff * sliceScaleCols)
                                                               : reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr());
            QuantizeUbBf16ToMx<QuantType>(actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()), scaleDstPtr,
                                          elemCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
            StoreQuantSliceToGm<QuantType>(dstData, qOutUb, subR, curRow, dstColOffset, dstTotalCols, sliceCols);
            if (!deferScaleToWaveEnd) {
                StoreScaleSliceToGm(dstScale, sOutUb, subR, curRow, dstColOffset, dstTotalScaleCols, sliceCols);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }

    __aicore__ inline void ProcessSharedActQuantRange(uint32_t rowStart, uint32_t rowCount)
    {
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t branches = t_.Branches();
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        const uint32_t fullStride = branches * SI;

        // Fast contiguous full-row ping-pong path (eliminates 12x strided DataCopyPad per chunk!)
        if (SI <= 2048U && (SI & 255U) == 0U) {
            const uint32_t maxSub = (16384U / fullStride);  // 4 rows for SwiGLU SI=1536 (24KB), 8 for GELU (24KB)
            const uint32_t subStep = (maxSub >= 8U) ? 8U : ((maxSub >= 4U) ? 4U : ((maxSub > 0U) ? maxSub : 1U));
            const uint32_t maxInElems = subStep * fullStride;
            const uint32_t maxOutElems = subStep * SI;
            const uint32_t maxScaleElems = subStep * scaleColsSI;

            AscendC::GlobalTensor<bfloat16_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedGmm1Out)));
            srcGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::GlobalTensor<int8_t> dstData;
            dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
            dstData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::GlobalTensor<int8_t> dstScale;
            dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));
            dstScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, maxInElems);
            AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 32768U, maxInElems);
            AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 65536U, maxOutElems);
            AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 98304U, maxOutElems);
            AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 114688U, maxOutElems);
            AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 131072U, maxScaleElems);
            AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 135168U, maxScaleElems);
            AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 139264U, maxScaleElems);
            AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 143360U, maxScaleElems);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

            uint32_t iter = 0U;
            for (uint32_t rOff = 0U; rOff < rowCount; rOff += subStep, ++iter) {
                const uint32_t subR = (rOff + subStep <= rowCount) ? subStep : (rowCount - rOff);
                const uint32_t curRow = rowStart + rOff;
                const uint32_t elemCount = subR * SI;
                const uint32_t scBytes = subR * scaleColsSI;
                const uint32_t p = iter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, srcGm[static_cast<uint64_t>(curRow) * fullStride], subR * fullStride);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                __ubuf__ bfloat16_t* inPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr());
                __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
                if (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
                    __ubuf__ half* inHalfPtr = reinterpret_cast<__ubuf__ half*>(inUb.GetPhyAddr());
                    RunSwiGlu7Fp16AndMaxExpDeintlv(inHalfPtr, inHalfPtr + SI, actPtr,
                                                   reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()), subR,
                                                   SI, fullStride);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                    AscendC::PipeBarrier<PIPE_V>();
                    QuantizeDeintlvUbFromMaxExp<fp8_e4m3fn_t>(
                        actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr()), elemCount);
                } else {
                    if (branches == 2U) {
                        RunSwiGluBf16Tile(inPtr, inPtr + SI, actPtr, subR, SI, fullStride, SI);
                    } else {
                        RunGeluBf16Tile(inPtr, actPtr, subR, SI, fullStride, SI);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                    AscendC::PipeBarrier<PIPE_V>();

                    QuantizeUbBf16ToMx<fp8_e4m3fn_t>(actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                                                     reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                                                     reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                                                     reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr()),
                                                     elemCount);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(dstData[static_cast<uint64_t>(curRow) * SI], qOutUb, elemCount);
                const uint64_t scOff = static_cast<uint64_t>(curRow) * scaleColsSI;
                if ((scBytes & 31U) == 0U && (scOff & 31ULL) == 0ULL) {
                    AscendC::DataCopy(dstScale[scOff], sOutUb, scBytes);
                } else {
                    AscendC::DataCopyExtParams scP{1, scBytes, 0, 0, 0};
                    AscendC::DataCopyPad(dstScale[scOff], sOutUb, scP);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            return;
        }

        const uint32_t w = t_.tileN;
        for (uint32_t col = 0U; col < SI; col += w) {
            const uint32_t colW = (col + w <= SI) ? w : (SI - col);
            ProcessSharedActQuantSlice(rowStart, rowCount, col, colW, SI, scaleColsSI);
        }
    }

    __aicore__ inline void ProcessSharedActQuantSlice(uint32_t rowStart, uint32_t rowCount, uint32_t colOffset,
                                                      uint32_t sliceCols, uint32_t SI, uint32_t scaleColsSI)
    {
        const uint32_t branches = t_.Branches();
        const uint32_t fullStride = branches * SI;
        AscendC::GlobalTensor<bfloat16_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedGmm1Out)));
        AscendC::GlobalTensor<int8_t> dstData;
        dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
        AscendC::GlobalTensor<int8_t> dstScale;
        dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));

        for (uint32_t rOff = 0U; rOff < rowCount; rOff += kActSubRows) {
            const uint32_t subR = (rOff + kActSubRows <= rowCount) ? kActSubRows : (rowCount - rOff);
            const uint32_t curRow = rowStart + rOff;
            const uint32_t elemCount = subR * sliceCols;
            const uint32_t scaleCount = elemCount / 32U;

            AscendC::LocalTensor<bfloat16_t> gateUb(AscendC::TPosition::VECIN, AivUbLayout::kInBufOffset, elemCount);
            AscendC::LocalTensor<bfloat16_t> upUb(AscendC::TPosition::VECIN,
                                                  AivUbLayout::kInBufOffset + 32U * 1024U, elemCount);
            AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, AivUbLayout::kActBufOffset, elemCount);
            AscendC::LocalTensor<int8_t> qOutUb(AscendC::TPosition::VECOUT, AivUbLayout::kQuantOutOffset, elemCount);
            AscendC::LocalTensor<int8_t> sOutUb(AscendC::TPosition::VECOUT, AivUbLayout::kScaleOutOffset, scaleCount);
            AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, AivUbLayout::kMaxExpOffset,
                                                    scaleCount);
            AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, AivUbLayout::kRecipOffset, scaleCount);

            AscendC::DataCopyExtParams loadParams{static_cast<uint16_t>(subR),
                                                  static_cast<uint32_t>(sliceCols * 2U),
                                                  static_cast<uint32_t>((fullStride - sliceCols) * 2U), 0U, 0U};
            AscendC::DataCopyPadExtParams<bfloat16_t> padParams{false, 0, 0, static_cast<bfloat16_t>(0)};
            AscendC::DataCopyPad(gateUb, srcGm[static_cast<uint64_t>(curRow) * fullStride + colOffset], loadParams,
                                 padParams);
            if (branches == 2U) {
                AscendC::DataCopyPad(upUb, srcGm[static_cast<uint64_t>(curRow) * fullStride + SI + colOffset],
                                     loadParams, padParams);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            __ubuf__ bfloat16_t* gatePtr = reinterpret_cast<__ubuf__ bfloat16_t*>(gateUb.GetPhyAddr());
            __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
            if (t_.activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
                __ubuf__ half* gHalfPtr = reinterpret_cast<__ubuf__ half*>(gateUb.GetPhyAddr());
                __ubuf__ half* uHalfPtr = reinterpret_cast<__ubuf__ half*>(upUb.GetPhyAddr());
                RunSwiGlu7Fp16ToBf16Tile(gHalfPtr, uHalfPtr, actPtr, subR, sliceCols, sliceCols, sliceCols);
            } else if (branches == 2U) {
                __ubuf__ bfloat16_t* upPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(upUb.GetPhyAddr());
                RunSwiGluBf16Tile(gatePtr, upPtr, actPtr, subR, sliceCols, sliceCols, sliceCols);
            } else {
                RunGeluBf16Tile(gatePtr, actPtr, subR, sliceCols, sliceCols, sliceCols);
            }
            AscendC::PipeBarrier<PIPE_V>();

            QuantizeUbBf16ToMx<fp8_e4m3fn_t>(actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                                             reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr()), elemCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

            StoreQuantSliceToGm<fp8_e4m3fn_t>(dstData, qOutUb, subR, curRow, colOffset, SI, sliceCols);
            StoreScaleSliceToGm(dstScale, sOutUb, subR, curRow, colOffset, scaleColsSI, sliceCols);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
    }

    // -------------------------------------------------------------------------
    // AIV: Stage 3 + Stage 4 Fused Unpermute & AddShared
    //   1) Unpermute first 45% of AIV's rows while AIC finishes SharedGMM2 (~0.38 ms)
    //   2) Wait kFlagSharedGmm2Done (0 ms wait!) -> Unpermute remaining 55% with AddShared FUSED in accUb!
    //   3) Run batched AddShared ONLY on the first 45% of rows (eliminates Stage 3->4 global barrier & 55% of y R/W!)
    // -------------------------------------------------------------------------
    __aicore__ inline void RunUnpermuteAndFusedAddShared()
    {
        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myRowStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myRowEnd = (myRowStart + rowsPerAiv < t_.mTotal) ? (myRowStart + rowsPerAiv) : t_.mTotal;
        const uint32_t myRows = (myRowStart < myRowEnd) ? (myRowEnd - myRowStart) : 0U;

        if (t_.numSharedExperts == 0U) {
            if (myRows > 0U) {
                RunUnpermuteRange(myRowStart, myRowEnd, false);
            }
            return;
        }

        __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));

        // Separate unsplit shared experts path (e.g., MAGI-2-preview: shared [S, 8K, 3072], routed [96K, 256]):
        //   SharedGMM2 writes directly to sharedY [S, sharedM, sharedD]; SumSharedY is handled outside this kernel.
        //   AIV only runs 100% continuous Unpermute into y [mTotal, D] in parallel with AIC SharedGMM2.
        if (sharedYGm_ != nullptr || t_.sharedM != t_.mTotal || t_.sharedD != t_.headDim) {
            if (aivGlobalId_ == 0U) prof[20U] = AscendC::GetSystemCycle();
            if (myRows > 0U) {
                RunUnpermuteRange(myRowStart, myRowEnd, false);
            }
            if (aivGlobalId_ == 0U) {
                prof[21U] = AscendC::GetSystemCycle();
                prof[22U] = prof[21U];
                prof[23U] = prof[21U];
                prof[24U] = prof[21U];
            }
            return;
        }

        // Same-shape fused path (shared [mTotal, D] added directly into y [mTotal, D]):
        // Split at ~36% so SharedGMM2 finishes right before the split point!
        const uint32_t splitRows = (myRows * 36U) / 100U;
        const uint32_t splitRow = myRowStart + splitRows;

        if (aivGlobalId_ == 0U) prof[20U] = AscendC::GetSystemCycle();
        if (myRowStart < splitRow) {
            RunUnpermuteRange(myRowStart, splitRow, false);
        }
        if (aivGlobalId_ == 0U) prof[21U] = AscendC::GetSystemCycle();
        // Wait for AIC to signal SharedGMM2 done (arrived while unpermuting first 36%!)
        AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagSharedGmm2Done);
        if (aivGlobalId_ == 0U) prof[22U] = AscendC::GetSystemCycle();
        if (splitRow < myRowEnd) {
            RunUnpermuteRange(splitRow, myRowEnd, true);
        }
        if (aivGlobalId_ == 0U) prof[23U] = AscendC::GetSystemCycle();
        if (myRowStart < splitRow) {
            RunAddSharedRange(myRowStart, splitRow);
        }
        if (aivGlobalId_ == 0U) prof[24U] = AscendC::GetSystemCycle();
    }

    // -------------------------------------------------------------------------
    // AIV: Unpermute (28-deep kDepth=7 batched MTE2 prefetch ring + 4-row fused regbase Axpy +
    //                 zero-drain 16-row contiguous sharedOut prefetch on event 7 + L2 bypass on 1.34GB routedOut!)
    // -------------------------------------------------------------------------
    __aicore__ inline void RunUnpermuteRange(uint32_t myRowStart, uint32_t myRowEnd, bool fuseAddShared)
    {
        const uint32_t D = t_.headDim;
        const uint32_t k = t_.topK;
        const uint32_t S = fuseAddShared ? t_.numSharedExperts : 0U;

        AscendC::GlobalTensor<int32_t> invMapGlobal;
        invMapGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offInverseRowMap)));
        AscendC::GlobalTensor<float> topkWeightsGlobal;
        topkWeightsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topkWeightsGm_));
        AscendC::GlobalTensor<bfloat16_t> routedOutGm;
        routedOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offRoutedOutBf16)));
        routedOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<bfloat16_t> sharedOutGm;
        sharedOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedOutBf16)));
        AscendC::GlobalTensor<bfloat16_t> yOutGm;
        yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(yGm_));
        yOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        constexpr uint32_t kDepth = 7U;  // Events 0..6 for 28 in-flight 2KB gathers; Event 7 for 16-row sharedOut!
        constexpr uint32_t kMetaCap = 4096U;
        const bool batchedSh2 = (S == 2U && D <= 1024U);
        const uint32_t metaBatchRows = (k > 0U && (kMetaCap / k) > 0U) ? (kMetaCap / k) : 1U;
        AscendC::LocalTensor<int32_t> batchInvUb(AscendC::TPosition::VECIN, 139264U, kMetaCap);
        AscendC::LocalTensor<float> batchWtUb(AscendC::TPosition::VECIN, 155648U, kMetaCap);
        __ubuf__ int32_t* batchInvPtr = reinterpret_cast<__ubuf__ int32_t*>(batchInvUb.GetPhyAddr());
        __ubuf__ float* batchWtPtr = reinterpret_cast<__ubuf__ float*>(batchWtUb.GetPhyAddr());

        AscendC::DataCopyPadExtParams<int32_t> kIntPad{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> kFltPad{false, 0, 0, 0.0F};

        // Fast 6-row-per-slot path for MAGI-2-preview (topK == 6, D <= 512):
        //   7 ring slots * 6 rows/slot = 42 in-flight gathers (21KB UB at D=256), 1 slot = 1 full output token!
        if (k == 6U && D <= 512U) {
            const uint32_t slotBytes = 6U * D * 2U;
            AscendC::LocalTensor<bfloat16_t> inRing[kDepth];
            for (uint32_t q = 0U; q < kDepth; ++q) {
                inRing[q] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, q * slotBytes, 6U * D);
            }
            AscendC::LocalTensor<float> accUb(AscendC::TPosition::VECCALC, 114688U, D);
            AscendC::LocalTensor<bfloat16_t> outRing[2];
            outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 122880U, D);
            outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 131072U, D);
            AscendC::LocalTensor<bfloat16_t> shBuf0(AscendC::TPosition::VECIN, 172032U, batchedSh2 ? (16U * D) : D);
            AscendC::LocalTensor<bfloat16_t> shBuf1(AscendC::TPosition::VECIN, 204800U, batchedSh2 ? (16U * D) : D);
            __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
            __ubuf__ bfloat16_t* sh0Ptr = reinterpret_cast<__ubuf__ bfloat16_t*>(shBuf0.GetPhyAddr());
            __ubuf__ bfloat16_t* sh1Ptr = reinterpret_cast<__ubuf__ bfloat16_t*>(shBuf1.GetPhyAddr());
            __ubuf__ const uint64_t* inv64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchInvPtr);
            __ubuf__ const uint64_t* wt64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtPtr);
            int32_t slotP[kDepth][6];

            for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += metaBatchRows) {
                const uint32_t cntR = (rBase + metaBatchRows <= myRowEnd) ? metaBatchRows : (myRowEnd - rBase);
                const uint32_t elems = cntR * 6U;
                AscendC::DataCopyExtParams intParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyExtParams fltParams{1, static_cast<uint32_t>(elems * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(batchInvUb, invMapGlobal[static_cast<uint64_t>(rBase) * 6U], intParams, kIntPad);
                AscendC::DataCopyPad(batchWtUb, topkWeightsGlobal[static_cast<uint64_t>(rBase) * 6U], fltParams, kFltPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
                for (uint32_t q = 0U; q < kDepth; ++q) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(q);
                }
                if (batchedSh2) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                }

                uint32_t prefetchI = 0U;
                const uint32_t initPrefetch = (cntR < kDepth) ? cntR : kDepth;
                for (; prefetchI < initPrefetch; ++prefetchI) {
                    const uint32_t slot = prefetchI % kDepth;
                    const uint32_t pBase = prefetchI * 3U;
                    const uint64_t p01 = inv64[pBase + 0U];
                    const uint64_t p23 = inv64[pBase + 1U];
                    const uint64_t p45 = inv64[pBase + 2U];
                    const int32_t ps[6] = {
                        static_cast<int32_t>(p01 & 0xFFFFFFFFULL), static_cast<int32_t>(p01 >> 32U),
                        static_cast<int32_t>(p23 & 0xFFFFFFFFULL), static_cast<int32_t>(p23 >> 32U),
                        static_cast<int32_t>(p45 & 0xFFFFFFFFULL), static_cast<int32_t>(p45 >> 32U)};
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
                    for (uint32_t u = 0U; u < 6U; ++u) {
                        slotP[slot][u] = ps[u];
                        if (ps[u] >= 0) {
                            AscendC::DataCopy(inRing[slot][u * D], routedOutGm[static_cast<uint64_t>(ps[u]) * D], D);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
                }

                for (uint32_t i = 0U; i < cntR; ++i) {
                    const uint32_t row = rBase + i;
                    const uint32_t slot = i % kDepth;
                    const uint32_t wBase = i * 3U;
                    bool accInited = false;

                    if (batchedSh2 && ((i & 15U) == 0U)) {
                        const uint32_t shCnt = (i + 16U <= cntR) ? 16U : (cntR - i);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                        AscendC::DataCopy(shBuf0, sharedOutGm[static_cast<uint64_t>(row) * D], shCnt * D);
                        AscendC::DataCopy(shBuf1, sharedOutGm[(static_cast<uint64_t>(t_.mTotal) + row) * D], shCnt * D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
                    }

                    const uint64_t w01 = wt64[wBase + 0U];
                    const uint64_t w23 = wt64[wBase + 1U];
                    const uint64_t w45 = wt64[wBase + 2U];
                    const uint32_t wb[6] = {static_cast<uint32_t>(w01 & 0xFFFFFFFFULL),
                                            static_cast<uint32_t>(w01 >> 32U),
                                            static_cast<uint32_t>(w23 & 0xFFFFFFFFULL),
                                            static_cast<uint32_t>(w23 >> 32U),
                                            static_cast<uint32_t>(w45 & 0xFFFFFFFFULL),
                                            static_cast<uint32_t>(w45 >> 32U)};
                    const float ws[6] = {
                        (slotP[slot][0] >= 0) ? *reinterpret_cast<const float*>(&wb[0]) : 0.0F,
                        (slotP[slot][1] >= 0) ? *reinterpret_cast<const float*>(&wb[1]) : 0.0F,
                        (slotP[slot][2] >= 0) ? *reinterpret_cast<const float*>(&wb[2]) : 0.0F,
                        (slotP[slot][3] >= 0) ? *reinterpret_cast<const float*>(&wb[3]) : 0.0F,
                        (slotP[slot][4] >= 0) ? *reinterpret_cast<const float*>(&wb[4]) : 0.0F,
                        (slotP[slot][5] >= 0) ? *reinterpret_cast<const float*>(&wb[5]) : 0.0F};

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                    __ubuf__ bfloat16_t* slotBase = reinterpret_cast<__ubuf__ bfloat16_t*>(inRing[slot].GetPhyAddr());
                    if (!fuseAddShared && slotP[slot][0] >= 0 && slotP[slot][1] >= 0 && slotP[slot][2] >= 0 &&
                        slotP[slot][3] >= 0 && slotP[slot][4] >= 0 && slotP[slot][5] >= 0) {
                        const uint32_t outId = i & 1U;
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outId);
                        ReduceWeighted6Bf16ToBf16(
                            reinterpret_cast<__ubuf__ bfloat16_t*>(outRing[outId].GetPhyAddr()), slotBase, D, ws[0],
                            ws[1], ws[2], ws[3], ws[4], ws[5]);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);
                        if (prefetchI < cntR) {
                            const uint32_t pSlot = prefetchI % kDepth;
                            const uint32_t npBase = prefetchI * 3U;
                            const uint64_t np01 = inv64[npBase + 0U];
                            const uint64_t np23 = inv64[npBase + 1U];
                            const uint64_t np45 = inv64[npBase + 2U];
                            const int32_t nps[6] = {
                                static_cast<int32_t>(np01 & 0xFFFFFFFFULL), static_cast<int32_t>(np01 >> 32U),
                                static_cast<int32_t>(np23 & 0xFFFFFFFFULL), static_cast<int32_t>(np23 >> 32U),
                                static_cast<int32_t>(np45 & 0xFFFFFFFFULL), static_cast<int32_t>(np45 >> 32U)};
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pSlot);
                            for (uint32_t u = 0U; u < 6U; ++u) {
                                slotP[pSlot][u] = nps[u];
                                if (nps[u] >= 0) {
                                    AscendC::DataCopy(inRing[pSlot][u * D],
                                                      routedOutGm[static_cast<uint64_t>(nps[u]) * D], D);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pSlot);
                            ++prefetchI;
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
                        AscendC::DataCopy(yOutGm[static_cast<uint64_t>(row) * D], outRing[outId], D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outId);
                        continue;
                    }
                    if (slotP[slot][0] >= 0 && slotP[slot][1] >= 0 && slotP[slot][2] >= 0 && slotP[slot][3] >= 0) {
                        AccumWeighted4Bf16Rows(accPtr, slotBase, slotBase + D, slotBase + 2U * D, slotBase + 3U * D,
                                               ws[0], ws[1], ws[2], ws[3], D, true);
                        accInited = true;
                        AscendC::PipeBarrier<PIPE_V>();
                        if (slotP[slot][4] >= 0) {
                            AccumWeightedBf16Row(accPtr, slotBase + 4U * D, ws[4], D, false);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        if (slotP[slot][5] >= 0) {
                            AccumWeightedBf16Row(accPtr, slotBase + 5U * D, ws[5], D, false);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        for (uint32_t u = 0U; u < 6U; ++u) {
                            if (slotP[slot][u] >= 0) {
                                AccumWeightedBf16Row(accPtr, slotBase + u * D, ws[u], D, !accInited);
                                accInited = true;
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);

                    if (prefetchI < cntR) {
                        const uint32_t pSlot = prefetchI % kDepth;
                        const uint32_t npBase = prefetchI * 3U;
                        const uint64_t np01 = inv64[npBase + 0U];
                        const uint64_t np23 = inv64[npBase + 1U];
                        const uint64_t np45 = inv64[npBase + 2U];
                        const int32_t nps[6] = {
                            static_cast<int32_t>(np01 & 0xFFFFFFFFULL), static_cast<int32_t>(np01 >> 32U),
                            static_cast<int32_t>(np23 & 0xFFFFFFFFULL), static_cast<int32_t>(np23 >> 32U),
                            static_cast<int32_t>(np45 & 0xFFFFFFFFULL), static_cast<int32_t>(np45 >> 32U)};
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pSlot);
                        for (uint32_t u = 0U; u < 6U; ++u) {
                            slotP[pSlot][u] = nps[u];
                            if (nps[u] >= 0) {
                                AscendC::DataCopy(inRing[pSlot][u * D],
                                                  routedOutGm[static_cast<uint64_t>(nps[u]) * D], D);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pSlot);
                        ++prefetchI;
                    }

                    if (batchedSh2) {
                        const uint32_t shSub = i & 15U;
                        if (shSub == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
                        }
                        AccumWeightedBf16Row(accPtr, sh0Ptr + shSub * D, 1.0F, D, !accInited);
                        accInited = true;
                        AscendC::PipeBarrier<PIPE_V>();
                        AccumWeightedBf16Row(accPtr, sh1Ptr + shSub * D, 1.0F, D, false);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (shSub == 15U || i + 1U == cntR) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                        }
                    } else if (S > 0U) {
                        for (uint32_t s = 0U; s < S; ++s) {
                            const uint64_t shOff = (static_cast<uint64_t>(s) * t_.mTotal + row) * D;
                            AscendC::DataCopy(shBuf0, sharedOutGm[shOff], D);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
                            AccumWeightedBf16Row(accPtr, sh0Ptr, 1.0F, D, !accInited);
                            accInited = true;
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                        }
                    }

                    if (!accInited) {
                        AscendC::Duplicate(accUb, 0.0F, D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    const uint32_t outId = i & 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outId);
                    AscendC::Cast(outRing[outId], accUb, AscendC::RoundMode::CAST_RINT, D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
                    AscendC::DataCopy(yOutGm[static_cast<uint64_t>(row) * D], outRing[outId], D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outId);
                }

                for (uint32_t q = 0U; q < kDepth; ++q) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(q);
                }
                if (batchedSh2) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        // Fast 4-row-per-slot path (when (k % 4 == 0) && D <= 2048):
        if ((k & 3U) == 0U && k > 0U && D <= 2048U) {
            const uint32_t slotBytes = 4U * D * 2U;  // 8KB for D=1024 (56KB total), 16KB for D=2048 (112KB total)
            AscendC::LocalTensor<bfloat16_t> inRing[kDepth];
            for (uint32_t q = 0U; q < kDepth; ++q) {
                inRing[q] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, q * slotBytes, 4U * D);
            }
            AscendC::LocalTensor<float> accUb(AscendC::TPosition::VECCALC, 114688U, D);
            AscendC::LocalTensor<bfloat16_t> outRing[2];
            outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 122880U, D);
            outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 131072U, D);
            AscendC::LocalTensor<bfloat16_t> shBuf0(AscendC::TPosition::VECIN, 172032U, batchedSh2 ? (16U * D) : D);
            AscendC::LocalTensor<bfloat16_t> shBuf1(AscendC::TPosition::VECIN, 204800U, batchedSh2 ? (16U * D) : D);
            __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
            __ubuf__ bfloat16_t* sh0Ptr = reinterpret_cast<__ubuf__ bfloat16_t*>(shBuf0.GetPhyAddr());
            __ubuf__ bfloat16_t* sh1Ptr = reinterpret_cast<__ubuf__ bfloat16_t*>(shBuf1.GetPhyAddr());
            const uint32_t groupsPerRow = k >> 2U;
            __ubuf__ const uint64_t* inv64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchInvPtr);
            __ubuf__ const uint64_t* wt64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtPtr);
            int32_t slotP[kDepth][4];

            for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += metaBatchRows) {
                const uint32_t cntR = (rBase + metaBatchRows <= myRowEnd) ? metaBatchRows : (myRowEnd - rBase);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams intParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyExtParams fltParams{1, static_cast<uint32_t>(elems * sizeof(float)), 0, 0, 0};
                AscendC::DataCopyPad(batchInvUb, invMapGlobal[static_cast<uint64_t>(rBase) * k], intParams, kIntPad);
                AscendC::DataCopyPad(batchWtUb, topkWeightsGlobal[static_cast<uint64_t>(rBase) * k], fltParams, kFltPad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
                for (uint32_t q = 0U; q < kDepth; ++q) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(q);
                }
                if (batchedSh2) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                }

                const uint32_t totalGroups = cntR * groupsPerRow;
                uint32_t prefetchG = 0U;
                const uint32_t initPrefetch = (totalGroups < kDepth) ? totalGroups : kDepth;
                for (; prefetchG < initPrefetch; ++prefetchG) {
                    const uint32_t slot = prefetchG % kDepth;
                    const uint32_t pairOff = prefetchG << 1U;
                    const uint64_t p01 = inv64[pairOff];
                    const uint64_t p23 = inv64[pairOff + 1U];
                    const int32_t p0 = static_cast<int32_t>(p01 & 0xFFFFFFFFULL);
                    const int32_t p1 = static_cast<int32_t>(p01 >> 32U);
                    const int32_t p2 = static_cast<int32_t>(p23 & 0xFFFFFFFFULL);
                    const int32_t p3 = static_cast<int32_t>(p23 >> 32U);
                    slotP[slot][0] = p0;
                    slotP[slot][1] = p1;
                    slotP[slot][2] = p2;
                    slotP[slot][3] = p3;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
                    if (p0 >= 0) AscendC::DataCopy(inRing[slot][0U], routedOutGm[static_cast<uint64_t>(p0) * D], D);
                    if (p1 >= 0) AscendC::DataCopy(inRing[slot][D], routedOutGm[static_cast<uint64_t>(p1) * D], D);
                    if (p2 >= 0) AscendC::DataCopy(inRing[slot][2U * D], routedOutGm[static_cast<uint64_t>(p2) * D], D);
                    if (p3 >= 0) AscendC::DataCopy(inRing[slot][3U * D], routedOutGm[static_cast<uint64_t>(p3) * D], D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
                }

                uint32_t consumeG = 0U;
                for (uint32_t i = 0U; i < cntR; ++i) {
                    const uint32_t row = rBase + i;
                    bool accInited = false;

                    // Prefetch 16 contiguous rows of sharedOut[0..1] on event 7 while routed gathers run!
                    if (batchedSh2 && ((i & 15U) == 0U)) {
                        const uint32_t shCnt = (i + 16U <= cntR) ? 16U : (cntR - i);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                        AscendC::DataCopy(shBuf0, sharedOutGm[static_cast<uint64_t>(row) * D], shCnt * D);
                        AscendC::DataCopy(shBuf1, sharedOutGm[(static_cast<uint64_t>(t_.mTotal) + row) * D], shCnt * D);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
                    }

                    for (uint32_t g = 0U; g < groupsPerRow; ++g, ++consumeG) {
                        const uint32_t slot = consumeG % kDepth;
                        const uint32_t pairOff = consumeG << 1U;
                        const int32_t p0 = slotP[slot][0];
                        const int32_t p1 = slotP[slot][1];
                        const int32_t p2 = slotP[slot][2];
                        const int32_t p3 = slotP[slot][3];
                        const uint64_t w01 = wt64[pairOff];
                        const uint64_t w23 = wt64[pairOff + 1U];
                        const uint32_t w0Bits = static_cast<uint32_t>(w01 & 0xFFFFFFFFULL);
                        const uint32_t w1Bits = static_cast<uint32_t>(w01 >> 32U);
                        const uint32_t w2Bits = static_cast<uint32_t>(w23 & 0xFFFFFFFFULL);
                        const uint32_t w3Bits = static_cast<uint32_t>(w23 >> 32U);
                        const float w0 = (p0 >= 0) ? *reinterpret_cast<const float*>(&w0Bits) : 0.0F;
                        const float w1 = (p1 >= 0) ? *reinterpret_cast<const float*>(&w1Bits) : 0.0F;
                        const float w2 = (p2 >= 0) ? *reinterpret_cast<const float*>(&w2Bits) : 0.0F;
                        const float w3 = (p3 >= 0) ? *reinterpret_cast<const float*>(&w3Bits) : 0.0F;

                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                        __ubuf__ bfloat16_t* slotBase = reinterpret_cast<__ubuf__ bfloat16_t*>(inRing[slot].GetPhyAddr());
                        if (p0 >= 0 && p1 >= 0 && p2 >= 0 && p3 >= 0) {
                            AccumWeighted4Bf16Rows(accPtr, slotBase, slotBase + D, slotBase + 2U * D, slotBase + 3U * D,
                                                   w0, w1, w2, w3, D, !accInited);
                            accInited = true;
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            const int32_t ps[4] = {p0, p1, p2, p3};
                            const float ws[4] = {w0, w1, w2, w3};
                            for (uint32_t u = 0U; u < 4U; ++u) {
                                if (ps[u] >= 0) {
                                    AccumWeightedBf16Row(accPtr, slotBase + u * D, ws[u], D, !accInited);
                                    accInited = true;
                                    AscendC::PipeBarrier<PIPE_V>();
                                }
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);

                        if (prefetchG < totalGroups) {
                            const uint32_t pSlot = prefetchG % kDepth;
                            const uint32_t pPairOff = prefetchG << 1U;
                            const uint64_t np01 = inv64[pPairOff];
                            const uint64_t np23 = inv64[pPairOff + 1U];
                            const int32_t np0 = static_cast<int32_t>(np01 & 0xFFFFFFFFULL);
                            const int32_t np1 = static_cast<int32_t>(np01 >> 32U);
                            const int32_t np2 = static_cast<int32_t>(np23 & 0xFFFFFFFFULL);
                            const int32_t np3 = static_cast<int32_t>(np23 >> 32U);
                            slotP[pSlot][0] = np0;
                            slotP[pSlot][1] = np1;
                            slotP[pSlot][2] = np2;
                            slotP[pSlot][3] = np3;
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pSlot);
                            if (np0 >= 0) AscendC::DataCopy(inRing[pSlot][0U], routedOutGm[static_cast<uint64_t>(np0) * D], D);
                            if (np1 >= 0) AscendC::DataCopy(inRing[pSlot][D], routedOutGm[static_cast<uint64_t>(np1) * D], D);
                            if (np2 >= 0) AscendC::DataCopy(inRing[pSlot][2U * D], routedOutGm[static_cast<uint64_t>(np2) * D], D);
                            if (np3 >= 0) AscendC::DataCopy(inRing[pSlot][3U * D], routedOutGm[static_cast<uint64_t>(np3) * D], D);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pSlot);
                            ++prefetchG;
                        }
                    }

                    // Fuse AddShared directly into FP32 accUb (ZERO extra ring drains!)
                    if (batchedSh2) {
                        const uint32_t shSub = i & 15U;
                        if (shSub == 0U) {
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
                        }
                        AccumWeightedBf16Row(accPtr, sh0Ptr + shSub * D, 1.0F, D, !accInited);
                        accInited = true;
                        AscendC::PipeBarrier<PIPE_V>();
                        AccumWeightedBf16Row(accPtr, sh1Ptr + shSub * D, 1.0F, D, false);
                        AscendC::PipeBarrier<PIPE_V>();
                        if (shSub == 15U || i + 1U == cntR) {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                        }
                    } else if (S > 0U) {
                        for (uint32_t s = 0U; s < S; ++s) {
                            const uint64_t shOff = (static_cast<uint64_t>(s) * t_.mTotal + row) * D;
                            AscendC::DataCopy(shBuf0, sharedOutGm[shOff], D);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
                            AccumWeightedBf16Row(accPtr, sh0Ptr, 1.0F, D, !accInited);
                            accInited = true;
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(7);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                        }
                    }

                    if (!accInited) {
                        AscendC::Duplicate(accUb, 0.0F, D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    const uint32_t outId = i & 1U;
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outId);
                    AscendC::Cast(outRing[outId], accUb, AscendC::RoundMode::CAST_RINT, D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
                    AscendC::DataCopy(yOutGm[static_cast<uint64_t>(row) * D], outRing[outId], D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outId);
                }

                for (uint32_t q = 0U; q < kDepth; ++q) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(q);
                }
                if (batchedSh2) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(7);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            return;
        }

        // Generic 6-deep fallback for k % 4 != 0 or D > 2048
        constexpr uint32_t kFbDepth = 6U;
        AscendC::LocalTensor<bfloat16_t> inRing[kFbDepth];
        for (uint32_t q = 0U; q < kFbDepth; ++q) {
            inRing[q] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, q * 8192U, D);
        }
        AscendC::LocalTensor<float> accUb(AscendC::TPosition::VECCALC, 65536U, D);
        AscendC::LocalTensor<bfloat16_t> outRing[2];
        outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 81920U, D);
        outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 90112U, D);
        AscendC::LocalTensor<bfloat16_t> shBuf(AscendC::TPosition::VECIN, 98304U, D);
        __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());

        for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += metaBatchRows) {
            const uint32_t cntR = (rBase + metaBatchRows <= myRowEnd) ? metaBatchRows : (myRowEnd - rBase);
            const uint32_t elems = cntR * k;
            AscendC::DataCopyExtParams intParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyExtParams fltParams{1, static_cast<uint32_t>(elems * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPad(batchInvUb, invMapGlobal[static_cast<uint64_t>(rBase) * k], intParams, kIntPad);
            AscendC::DataCopyPad(batchWtUb, topkWeightsGlobal[static_cast<uint64_t>(rBase) * k], fltParams, kFltPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            for (uint32_t q = 0U; q < kFbDepth; ++q) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(q);
            }

            uint32_t prefetchIdx = 0U;
            const uint32_t totalItems = cntR * k;
            const uint32_t initPrefetch = (totalItems < kFbDepth) ? totalItems : kFbDepth;
            for (; prefetchIdx < initPrefetch; ++prefetchIdx) {
                const uint32_t slot = prefetchIdx % kFbDepth;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
                const int32_t pRow = batchInvPtr[prefetchIdx];
                if (pRow >= 0) {
                    AscendC::DataCopy(inRing[slot], routedOutGm[static_cast<uint64_t>(pRow) * D], D);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
            }

            uint32_t consumeIdx = 0U;
            for (uint32_t i = 0U; i < cntR; ++i) {
                const uint32_t row = rBase + i;
                bool accInited = false;

                for (uint32_t s = 0U; s < k; ++s, ++consumeIdx) {
                    const uint32_t slot = consumeIdx % kFbDepth;
                    const int32_t pRow = batchInvPtr[consumeIdx];
                    const float weight = batchWtPtr[consumeIdx];

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                    if (pRow >= 0) {
                        AccumWeightedBf16Row(accPtr, reinterpret_cast<__ubuf__ bfloat16_t*>(inRing[slot].GetPhyAddr()),
                                             weight, D, !accInited);
                        accInited = true;
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);

                    if (prefetchIdx < totalItems) {
                        const uint32_t pSlot = prefetchIdx % kFbDepth;
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pSlot);
                        const int32_t nextPRow = batchInvPtr[prefetchIdx];
                        if (nextPRow >= 0) {
                            AscendC::DataCopy(inRing[pSlot], routedOutGm[static_cast<uint64_t>(nextPRow) * D], D);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pSlot);
                        ++prefetchIdx;
                    }
                }

                for (uint32_t s = 0U; s < S; ++s) {
                    const uint64_t shOff = (static_cast<uint64_t>(s) * t_.mTotal + row) * D;
                    AscendC::DataCopy(shBuf, sharedOutGm[shOff], D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
                    AccumWeightedBf16Row(accPtr, reinterpret_cast<__ubuf__ bfloat16_t*>(shBuf.GetPhyAddr()), 1.0F, D,
                                         !accInited);
                    accInited = true;
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(6);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(6);
                }

                if (!accInited) {
                    AscendC::Duplicate(accUb, 0.0F, D);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                const uint32_t outId = i & 1U;
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outId);
                AscendC::Cast(outRing[outId], accUb, AscendC::RoundMode::CAST_RINT, D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
                AscendC::DataCopy(yOutGm[static_cast<uint64_t>(row) * D], outRing[outId], D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outId);
            }

            for (uint32_t q = 0U; q < kFbDepth; ++q) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(q);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // -------------------------------------------------------------------------
    // AIV: Batched ping-pong Add Shared Experts output [S, mTotal, D] into y[myStart..myEnd, D]
    // -------------------------------------------------------------------------
    __aicore__ inline void RunAddSharedRange(uint32_t myStart, uint32_t myEnd)
    {
        const uint32_t D = t_.headDim;
        const uint32_t maxBatch = (8192U / D > 0U) ? ((8192U / D > 8U) ? 8U : (8192U / D)) : 1U;
        const uint32_t slotElems = maxBatch * D;

        AscendC::GlobalTensor<bfloat16_t> sharedOutGm;
        sharedOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedOutBf16)));
        AscendC::GlobalTensor<bfloat16_t> yOutGm;
        yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(yGm_));

        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, slotElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 16384U, slotElems);
        AscendC::LocalTensor<float> accUb(AscendC::TPosition::VECCALC, 32768U, slotElems);
        AscendC::LocalTensor<float> tmpFp32Ub(AscendC::TPosition::VECCALC, 65536U, slotElems);
        AscendC::LocalTensor<bfloat16_t> outUb0(AscendC::TPosition::VECOUT, 98304U, slotElems);
        AscendC::LocalTensor<bfloat16_t> outUb1(AscendC::TPosition::VECOUT, 114688U, slotElems);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);

        uint32_t iter = 0U;
        for (uint32_t row = myStart; row < myEnd; row += maxBatch, ++iter) {
            const uint32_t cnt = (row + maxBatch <= myEnd) ? maxBatch : (myEnd - row);
            const uint32_t elems = cnt * D;

            // Load y into inUb0
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(inUb0, yOutGm[static_cast<uint64_t>(row) * D], elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);

            // Prefetch shared expert 0 into inUb1 while casting y
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::DataCopy(inUb1, sharedOutGm[static_cast<uint64_t>(row) * D], elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Cast(accUb, inUb0, AscendC::RoundMode::CAST_NONE, elems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);

            for (uint32_t s = 0U; s < t_.numSharedExperts; ++s) {
                const uint32_t curBuf = (s + 1U) & 1U;
                const uint32_t nextBuf = curBuf ^ 1U;
                if (s + 1U < t_.numSharedExperts) {
                    const uint64_t nextOff = (static_cast<uint64_t>(s + 1U) * t_.mTotal + row) * D;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nextBuf);
                    AscendC::DataCopy((nextBuf == 0U) ? inUb0 : inUb1, sharedOutGm[nextOff], elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(nextBuf);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(curBuf);
                AscendC::Cast(tmpFp32Ub, (curBuf == 0U) ? inUb0 : inUb1, AscendC::RoundMode::CAST_NONE, elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(curBuf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accUb, accUb, tmpFp32Ub, elems);
                AscendC::PipeBarrier<PIPE_V>();
            }

            const uint32_t outId = iter & 1U;
            auto& outUb = (outId == 0U) ? outUb0 : outUb1;
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2U + outId);
            AscendC::Cast(outUb, accUb, AscendC::RoundMode::CAST_RINT, elems);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
            AscendC::DataCopy(yOutGm[static_cast<uint64_t>(row) * D], outUb, elems);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2U + outId);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
    }

    // =========================================================================
    // BARRIER-FREE STAGE-OVERLAPPED CV PIPELINE (MAGI-2-preview SwiGLU7, L0C->UB)
    //   1) Eliminates Stage 1->2 and Stage 2->3 SyncAllMixCores() barriers!
    //   2) Stage 1: AIC streams SharedGMM1 row-blocks (final rb slice-pipelined);
    //      AIV reserves UB [0..94KB) for InitRouting + [131KB..221KB) for SharedActQ,
    //      overlapping InitRouting (MTE3-bound) with SharedActQ (VEC+MTE2-bound),
    //      and finishes 100% of SharedActQ before RoutedFFN starts (zero SharedActQ in Stage 2!).
    //   3) Stage 2: AIC runs RoutedFFN (L0C->UB) with two 0.3us all-AIC checkpoints
    //      (eChk1, eChk2) and immediately launches SharedGMM2 upon finishing RoutedFFN!
    //      AIV reserves UB [0..197KB) for RoutedActQ + [198KB..240KB) for Early Unpermute,
    //      overlapping Early Unpermute (MTE2-bound, idle pipe in Stage 2!) with RoutedActQ (VEC-bound)!
    //   4) Stage 3: Remaining ~65% Unpermute hides 100% behind SharedGMM2!
    // =========================================================================
    __aicore__ inline void ComputeEarlyUnpCheckpoints(bool& enableEarlyUnp, uint32_t& eReady1, uint32_t& eChk1,
                                                      bool& hasChk2, uint32_t& eReady2, uint32_t& eChk2) const
    {
        const uint32_t E = t_.numRoutedExperts;
        enableEarlyUnp = (E >= 16U);
        if (enableEarlyUnp && E >= 64U && ((E & 15U) == 0U)) {
            // Align checkpoints to 16-expert boundaries (16*6 = 96 = 3*32 pairs -> 0% AIC skew & 0 pending flush!):
            // eReady1=176 (10.6%), eChk1=192 -> 12 wave-pairs left; eReady2=208 (28.8%), eChk2=224 -> 6 wave-pairs!
            eReady1 = ((E * 11U) / 16U) & ~15U;
            eChk1 = (eReady1 + 16U < E) ? (eReady1 + 16U) : eReady1;
            eReady2 = ((E * 13U) / 16U) & ~15U;
            eChk2 = (eReady2 + 16U < E) ? (eReady2 + 16U) : eReady2;
        } else {
            eReady1 = enableEarlyUnp ? ((E * 5U) / 8U) : E;
            eChk1 = enableEarlyUnp ? ((eReady1 + 4U < E) ? (eReady1 + 4U) : eReady1) : E;
            eReady2 = enableEarlyUnp ? ((E * 27U) / 32U) : E;
            eChk2 = enableEarlyUnp ? ((eReady2 + 4U < E) ? (eReady2 + 4U) : eReady2) : E;
        }
        hasChk2 = enableEarlyUnp && (eReady2 > eReady1) && (eChk2 > eChk1) && (eChk2 < E);
        if (!hasChk2) {
            eReady2 = eReady1;
            eChk2 = E;
        }
    }

    __aicore__ inline void ProcessBarrierFree()
    {
        bool enableEarlyUnp = false;
        bool hasChk2 = false;
        uint32_t eReady1 = 0U, eChk1 = 0U, eReady2 = 0U, eChk2 = 0U;
        const bool disableEarlyUnp = (t_.uRows == 105U || t_.uRows == 106U || t_.uRows == 107U);
        const bool useSharedUb = t_.UseSharedGmm1L0CToUb();
        ComputeEarlyUnpCheckpoints(enableEarlyUnp, eReady1, eChk1, hasChk2, eReady2, eChk2);
        if (disableEarlyUnp) {
            enableEarlyUnp = false;
            hasChk2 = false;
            eReady1 = t_.numRoutedExperts;
            eReady2 = t_.numRoutedExperts;
            eChk1 = t_.numRoutedExperts;
            eChk2 = t_.numRoutedExperts;
        }

        MarkAiv(1U);
        MarkAic(1U);

        if constexpr (g_coreType == AscendC::AIC) {
            // Phase 1: SharedGMM1 (L0C->UB direct 256x256 CV path when enabled, eliminating 640 MB HBM traffic!)
            if (useSharedUb) {
                RunSharedGmm1MxFp8UbPipelined();
            } else {
                RunSharedGmm1MxFp8Pipelined();
            }
            MarkAic(2U);

            // Wait for 64-AIV InitRoutingDone (and SharedActDone when useSharedUb!)
            AicWaitPairedAivs<PIPE_MTE2>(kFlagBarrierAivToAic);
            MarkAic(3U);

            // Phase 2: Routed FFN (L0C->UB) with Wave-Pair L1A+L1B pinning & early-unpermute checkpoints
            if (t_.UseRoutedWavePair()) {
                RunRoutedFfnCubeRangeWavePair(enableEarlyUnp, eReady1, eChk1, hasChk2, eReady2, eChk2);
            } else {
                RunRoutedFfnCubeRangeUbPipelined(enableEarlyUnp, eReady1, eChk1, hasChk2, eReady2, eChk2);
            }
            MarkAic(4U);

            // All-AIC visibility barrier + notify AIVs that ALL routed experts are in GM
            SyncAllAicOnly();
            AicNotifyPairedAivs<PIPE_FIX>(kFlagBarrierAicToAiv);
            MarkAic(5U);

            // When not useSharedUb, wait for SharedActDone; when useSharedUb, already guaranteed in Phase 1!
            if (!useSharedUb) {
                AicWaitPairedAivs<PIPE_MTE2>(kFlagBarrierAivToAic);
            }
            if (aicId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[48U] = AscendC::GetSystemCycle();
            }
            RunSharedGmm2MxFp8();
            AscendC::PipeBarrier<PIPE_ALL>();
            if (aicId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[49U] = AscendC::GetSystemCycle();
            }
            MarkAic(6U);
        } else {
            // Phase 1: InitRouting (bucketed [b0|b1|b2]) overlapped in UB with SharedActQ (L0C->UB direct when enabled!)
            if (useSharedUb) {
                RunInitRoutingAndSharedActQUbPipelined(eReady1, eReady2);
            } else {
                RunInitRoutingAndSharedActQPipelined(eReady1, eReady2);
            }
            MarkAiv(3U);

            // Phase 2: Routed ActQ (L0C->UB) co-resident in UB with Early Unpermute (overlaps MTE2 & VEC!)
            uint32_t earlyCursor = 0U;
            if (t_.UseRoutedWavePair()) {
                RunRoutedActQWavePairWithEarlyUnpermute(enableEarlyUnp, eChk1, hasChk2, eChk2, earlyCursor);
            } else {
                RunRoutedActQWithEarlyUnpermute(enableEarlyUnp, eChk1, hasChk2, eChk2, earlyCursor);
            }
            MarkAiv(4U);

            // Wait for AIC RoutedAllDone (usually already ready!) then finish remaining Unpermute behind SharedGMM2
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
            MarkAiv(5U);

            const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
            const uint32_t myRowStart = aivGlobalId_ * rowsPerAiv;
            const uint32_t myRowEnd = (myRowStart + rowsPerAiv < t_.mTotal) ? (myRowStart + rowsPerAiv) : t_.mTotal;
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            if (aivGlobalId_ == 0U) {
                prof[20U] = AscendC::GetSystemCycle();
                prof[28U] = (earlyCursor > myRowStart) ? (earlyCursor - myRowStart) : 0U;
                prof[29U] = (myRowEnd > myRowStart) ? (myRowEnd - myRowStart) : 0U;
            }
            if (earlyCursor < myRowEnd) {
                RunUnpermuteIndexedRange(earlyCursor, myRowEnd);
            }
            if (aivGlobalId_ == 0U) {
                prof[21U] = AscendC::GetSystemCycle();
                prof[22U] = prof[21U];
                prof[23U] = prof[21U];
                prof[24U] = prof[21U];
            }
            MarkAiv(6U);
        }

        // Single final global barrier at kernel exit
        SyncAllMixCores();
        MarkAiv(7U);
        MarkAic(7U);
        if constexpr (g_coreType == AscendC::AIV) {
            if (aivGlobalId_ == 0U) {
                reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[16U] = AscendC::GetSystemCycle();
                AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<uint64_t>());
            }
        } else {
            if (aicId_ == 0U) {
                AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<uint64_t>());
            }
        }
    }

    // -------------------------------------------------------------------------
    // Shared GMM1 balanced 4-chunk schedule:
    //   Aligns every chunk to rbUnit = blockDim / gcd(blockDim, nTiles) (16 rbs on 32 AIC, nTiles=10)
    //   so EVERY AIC does EXACTLY equal tiles per chunk (ZERO load imbalance!), with ONLY 4 chunks
    //   (3 internal syncs vs 15!) and CACHE_MODE_DISABLE on streaming buffers so SharedGMM1 W1/X stay 100% in L2!
    // -------------------------------------------------------------------------
    __aicore__ inline uint32_t ComputeSharedChunks4(uint32_t totalRbs, uint32_t nTiles, uint32_t (&rbEnds)[4]) const
    {
        if (totalRbs == 0U) return 0U;
        uint32_t a = t_.blockDim;
        uint32_t b = nTiles;
        while (b != 0U) {
            const uint32_t rem = a % b;
            a = b;
            b = rem;
        }
        const uint32_t rbUnit = (a > 0U) ? (t_.blockDim / a) : t_.blockDim;
        if ((t_.sharedM % t_.tileM) != 0U || rbUnit == 0U || (totalRbs % rbUnit) != 0U || totalRbs < 4U * rbUnit) {
            rbEnds[0] = totalRbs;
            return 1U;
        }
        const uint32_t units = totalRbs / rbUnit;
        // 4 aligned chunks: ~25% (overlaps InitRouting), ~62.5%, ~93.75%, 100% (final 1 rbUnit = ~10us tail!)
        const uint32_t u0 = (units / 4U > 0U) ? (units / 4U) : 1U;
        const uint32_t u1 = (units * 5U) / 8U;
        const uint32_t u2 = units - 1U;
        if (u0 < u1 && u1 < u2) {
            rbEnds[0] = u0 * rbUnit;
            rbEnds[1] = u1 * rbUnit;
            rbEnds[2] = u2 * rbUnit;
            rbEnds[3] = totalRbs;
            return 4U;
        }
        // 4 exact equal chunks (e.g., seq=8K: units=4 -> 16, 32, 48, 64 rbs!)
        rbEnds[0] = rbUnit;
        rbEnds[1] = 2U * rbUnit;
        rbEnds[2] = 3U * rbUnit;
        rbEnds[3] = totalRbs;
        return 4U;
    }

    // -------------------------------------------------------------------------
    // AIC: Pipelined Shared GMM1 using EXACT baseline L2-optimal task order
    //      with 4 rbUnit-aligned chunks and CACHE_MODE_DISABLE streaming write!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunSharedGmm1MxFp8Pipelined()
    {
        SharedMxFp8Matmul mm;
        const uint32_t shM = t_.sharedM;
        const uint32_t shD = t_.sharedD;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t outN = 2U * SI;
        const uint32_t BM = t_.tileM;
        const uint32_t w = t_.tileN;
        const uint32_t scaleColsShD = ScaleColsForDim(shD);
        const uint64_t w1ExpertBytes = static_cast<uint64_t>(outN) * shD;
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(outN) * scaleColsShD;
        const uint64_t outExpertBytes = static_cast<uint64_t>(shM) * outN * 2ULL;

        const uint32_t mTiles = CeilDivU32(shM, BM);
        const uint32_t nTiles = CeilDivU32(outN, w);
        const uint32_t totalRbs = t_.numSharedExperts * mTiles;
        uint32_t rbEnds[4] = {0U, 0U, 0U, 0U};
        const uint32_t numChunks = ComputeSharedChunks4(totalRbs, nTiles, rbEnds);

        uint32_t rbBegin = 0U;
        for (uint32_t c = 0U; c < numChunks; ++c) {
            const uint32_t rbEnd = rbEnds[c];
            const uint32_t taskBegin = rbBegin * nTiles;
            const uint32_t taskEnd = rbEnd * nTiles;
            for (uint32_t task = taskBegin + aicId_; task < taskEnd; task += t_.blockDim) {
                const uint32_t nIdx = task % nTiles;
                const uint32_t rb = task / nTiles;
                const uint32_t mIdx = rb % mTiles;
                const uint32_t sIdx = rb / mTiles;

                const uint32_t mStart = mIdx * BM;
                const uint32_t mCount = (mStart + BM <= shM) ? BM : (shM - mStart);
                const uint32_t nStart = nIdx * w;
                const uint32_t nCount = (nStart + w <= outN) ? w : (outN - nStart);

                mm.template ComputeTile<half>(
                    sharedXFp8Gm_, sharedXScaleGm_,
                    sharedW1Gm_ + sIdx * w1ExpertBytes, sharedW1ScaleGm_ + sIdx * w1ScaleExpertBytes,
                    WsPtr(t_.offSharedGmm1Out) + sIdx * outExpertBytes,
                    mCount, nCount, shD, outN, outN, mStart, nStart, mStart, nStart,
                    AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
            SyncAllAicOnly();
            AicNotifyPairedAivs<PIPE_FIX>(kFlagShGmm1RbReady);
            rbBegin = rbEnd;
        }
    }

    // -------------------------------------------------------------------------
    // AIC: Direct L0C -> UB (256x256, TileK=384, L0C_STAGES=1, 128KB UB!) Shared GMM1
    //      Eliminates ALL 640 MB offSharedGmm1Out HBM traffic, ALL mid-Stage-1 barriers,
    //      and places sIdx inside mIdx so S=2 shared experts reuse sharedXFp8 2x in L2 cache!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunSharedGmm1MxFp8UbPipelined()
    {
        SharedMxFp8MatmulUb mm;
        const uint32_t shM = t_.sharedM;
        const uint32_t shD = t_.sharedD;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t outN = 2U * SI;
        constexpr uint32_t kShUbM = 256U;
        constexpr uint32_t kShUbW = 256U;
        const uint32_t scaleColsShD = ScaleColsForDim(shD);
        const uint64_t w1ExpertBytes = static_cast<uint64_t>(outN) * shD;
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(outN) * scaleColsShD;

        const uint32_t mTiles = CeilDivU32(shM, kShUbM);
        const uint32_t nPairs = SI / kShUbW;
        const uint32_t S = t_.numSharedExperts;
        const uint32_t totalPairs = S * mTiles * nPairs;

        uint32_t localPair = 0U;
        for (uint32_t pairTask = aicId_; pairTask < totalPairs; pairTask += t_.blockDim, ++localPair) {
            const uint32_t pIdx = pairTask % nPairs;
            const uint32_t sp = pairTask / nPairs;
            const uint32_t sIdx = sp % S;
            const uint32_t mIdx = sp / S;

            const uint32_t mStart = mIdx * kShUbM;
            const uint32_t mCount = (mStart + kShUbM <= shM) ? kShUbM : (shM - mStart);
            const uint32_t colStart = pIdx * kShUbW;

            if (localPair >= 1U) {
                AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + 0U);
            }
            mm.template ComputeTileToUb<half>(
                sharedXFp8Gm_, sharedXScaleGm_,
                sharedW1Gm_ + sIdx * w1ExpertBytes, sharedW1ScaleGm_ + sIdx * w1ScaleExpertBytes,
                0U, mCount, kShUbW, shD, outN, kShUbW, mStart, colStart,
                AscendC::CacheMode::CACHE_MODE_NORMAL);
            mm.template ComputeTileToUb<half>(
                sharedXFp8Gm_, sharedXScaleGm_,
                sharedW1Gm_ + sIdx * w1ExpertBytes, sharedW1ScaleGm_ + sIdx * w1ScaleExpertBytes,
                65536U, mCount, kShUbW, shD, outN, kShUbW, mStart, SI + colStart,
                AscendC::CacheMode::CACHE_MODE_NORMAL);
            AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + 0U);
        }
        if (localPair > 0U) {
            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + 0U);
        }
    }

    // -------------------------------------------------------------------------
    // AIV Helper: Consume ONE (gate, up) 128x256 pair directly from UB[0..128KB)
    //             using micro-scratch UB[229376..248832) and events 2, 3, 6 (100% disjoint from InitRouting!)
    // -------------------------------------------------------------------------
    __aicore__ inline void ConsumeSharedPairFromUb(
        uint32_t pairTask, uint32_t nPairs, uint32_t S, uint32_t shM, uint32_t SI,
        uint32_t scaleColsSI, uint32_t& shSubIter, AscendC::GlobalTensor<int8_t>& shDstData,
        AscendC::GlobalTensor<int8_t>& shDstScale, __ubuf__ half* gateUbPtr, __ubuf__ half* upUbPtr,
        __ubuf__ bfloat16_t* shActPtr, AscendC::LocalTensor<int8_t>& shQUb0, AscendC::LocalTensor<int8_t>& shQUb1,
        __ubuf__ uint16_t* shMaxExpPtr, __ubuf__ uint16_t* shRecipPtr, AscendC::LocalTensor<int8_t>& shScaleAllUb)
    {
        constexpr uint32_t kShUbM = 256U;
        constexpr uint32_t kShUbW = 256U;
        constexpr uint32_t kSubRows = 16U;
        const uint32_t pIdx = pairTask % nPairs;
        const uint32_t sp = pairTask / nPairs;
        const uint32_t sIdx = sp % S;
        const uint32_t mIdx = sp / S;
        const uint32_t mStart = mIdx * kShUbM;
        const uint32_t mCount = (mStart + kShUbM <= shM) ? kShUbM : (shM - mStart);
        const uint32_t halfRows = (mCount <= 16U) ? mCount : (((mCount + 31U) >> 5U) << 4U);
        const uint32_t myRowOff = (subBlockIdx_ == 0U) ? 0U : halfRows;
        const uint32_t myRowCount =
            (subBlockIdx_ == 0U) ? halfRows : ((mCount > halfRows) ? (mCount - halfRows) : 0U);
        const uint32_t globalRowStart = sIdx * shM + mStart + myRowOff;
        const uint32_t colStart = pIdx * kShUbW;

        AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + 0U);
        if (myRowCount == 0U) {
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + 0U);
            return;
        }

        __ubuf__ int8_t* scaleAllPtr = reinterpret_cast<__ubuf__ int8_t*>(shScaleAllUb.GetPhyAddr());
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6);
        for (uint32_t rOff = 0U; rOff < myRowCount; rOff += kSubRows, ++shSubIter) {
            const uint32_t subR = (rOff + kSubRows <= myRowCount) ? kSubRows : (myRowCount - rOff);
            const uint32_t spEv = shSubIter & 1U;
            const uint32_t ev = 2U + spEv;
            auto& qU = (spEv == 0U) ? shQUb0 : shQUb1;

            RunSwiGlu7Fp16AndMaxExpDeintlv(gateUbPtr + rOff * kShUbW, upUbPtr + rOff * kShUbW, shActPtr, shMaxExpPtr,
                                           subR, kShUbW, kShUbW);
            if (rOff + kSubRows >= myRowCount) {
                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + 0U);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
            QuantizeDeintlvUbFromMaxExp<fp8_e4m3fn_t>(shActPtr, shMaxExpPtr, shRecipPtr,
                                                      reinterpret_cast<__ubuf__ int8_t*>(qU.GetPhyAddr()),
                                                      scaleAllPtr + rOff * 8U, subR * kShUbW);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
            StoreQuantSliceToGm<fp8_e4m3fn_t>(shDstData, qU, subR, globalRowStart + rOff, colStart, SI, kShUbW);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(6);
        StoreScaleSliceToGm(shDstScale, shScaleAllUb, myRowCount, globalRowStart, colStart, scaleColsSI, kShUbW);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);
    }

    // -------------------------------------------------------------------------
    // AIV: Stage 1 Co-Resident InitRouting UB[131KB..225KB) + SharedActQ L0C->UB UB[0..128KB) & [229KB..249KB)
    //      ZERO offSharedGmm1Out MTE2 reads! Step 1+2 finish in ~20us (before AIC's first 45us SlotAFree wait)!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunInitRoutingAndSharedActQUbPipelined(uint32_t eReady1, uint32_t eReady2)
    {
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t k = 6U;
        const uint32_t D = t_.headDim;
        const uint32_t scaleColsD = ScaleColsForDim(D);
        constexpr uint32_t kInitUbBase = 131072U;  // Disjoint from AIC L0C->UB [0..128KB)!

        __gm__ int32_t* countsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertCounts));
        __gm__ int32_t* offsetsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertOffsets));
        __gm__ int32_t* localCountsBase = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertWriteCursor));
        __gm__ int32_t* localOffsetsBase = localCountsBase + static_cast<uint64_t>(totalAivs_) * E;
        __gm__ int32_t* invMapGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offInverseRowMap));
        __gm__ float* orderedWtsGmPtr = reinterpret_cast<__gm__ float*>(WsPtr(t_.offPermutedRowIdx));
        __gm__ int32_t* orderedRowGmPtr =
            reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offPermutedRowIdx)) + t_.TotalRoutes();

        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myRowStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myRowEnd = (myRowStart + rowsPerAiv < t_.mTotal) ? (myRowStart + rowsPerAiv) : t_.mTotal;
        const uint32_t myRows = (myRowEnd > myRowStart) ? (myRowEnd - myRowStart) : 0U;

        myEarly1Count_ = 0U;
        myEarly2Count_ = 0U;
        myLateCount_ = 0U;

        // Step 1: Fast hardware dhistv2 ONLY in UB[131KB..201KB) (~12us so Step 1+2 clear before AIC's 45us wait!)
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[17U] = AscendC::GetSystemCycle();
        }
        AscendC::LocalTensor<int32_t> localCntUb(AscendC::TPosition::VECCALC, kInitUbBase + 65536U, E);
        AscendC::Duplicate(localCntUb, static_cast<int32_t>(0), E);
        AscendC::PipeBarrier<PIPE_ALL>();

        __ubuf__ int32_t* localCntPtr = reinterpret_cast<__ubuf__ int32_t*>(localCntUb.GetPhyAddr());
        AscendC::GlobalTensor<int32_t> topkIdsGlobal;
        topkIdsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkIdsGm_));
        AscendC::LocalTensor<int32_t> idsBatchUb(AscendC::TPosition::VECIN, kInitUbBase, 16384U);
        __ubuf__ int32_t* idsBatchPtr = reinterpret_cast<__ubuf__ int32_t*>(idsBatchUb.GetPhyAddr());
        const uint32_t batchMaxRows = 16128U / k;
        AscendC::DataCopyPadExtParams<int32_t> kPadZero{false, 0, 0, 0};

        if (E <= 256U) {
            AscendC::LocalTensor<uint16_t> histTmpUb(AscendC::TPosition::VECCALC, kInitUbBase + 69632U, 256U);
            __ubuf__ uint16_t* histTmpPtr = reinterpret_cast<__ubuf__ uint16_t*>(histTmpUb.GetPhyAddr());
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                RunHardwareHistogram256(reinterpret_cast<__ubuf__ uint32_t*>(idsBatchPtr), histTmpPtr, elems, E);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (uint32_t e = 0U; e < E; ++e) {
                    localCntPtr[e] += static_cast<int32_t>(histTmpPtr[e]);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            }
        } else {
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                for (uint32_t idx = 0U; idx < elems; ++idx) {
                    const int32_t eid = idsBatchPtr[idx];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E) localCntPtr[eid] += 1;
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::GlobalTensor<int32_t> localCountsGm;
        localCountsGm.SetGlobalBuffer(localCountsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams cntOutParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(localCountsGm, localCntUb, cntOutParams);
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[18U] = AscendC::GetSystemCycle();
        }

        // Step 2: In-place vectorized UB prefix-sum in UB[131KB..225KB) (~8us, ZERO writes below 128KB!)
        if (aivGlobalId_ == 0U) {
            const uint32_t tableElems = totalAivs_ * E;
            AscendC::GlobalTensor<int32_t> allCntGm, allOffGm, globalCntGm, globalOffGm;
            allCntGm.SetGlobalBuffer(localCountsBase);
            allOffGm.SetGlobalBuffer(localOffsetsBase);
            globalCntGm.SetGlobalBuffer(countsGm);
            globalOffGm.SetGlobalBuffer(offsetsGm);

            if (tableElems <= 20480U && E <= 1024U) {
                AscendC::LocalTensor<int32_t> tblUb(AscendC::TPosition::VECCALC, kInitUbBase, tableElems);
                AscendC::LocalTensor<int32_t> expCntUb(AscendC::TPosition::VECOUT, kInitUbBase + 81920U, E);
                AscendC::LocalTensor<int32_t> tmpRowUb(AscendC::TPosition::VECCALC, kInitUbBase + 86016U, E);
                AscendC::LocalTensor<int32_t> expOffUb(AscendC::TPosition::VECOUT, kInitUbBase + 90112U, E + 1U);

                AscendC::DataCopyExtParams tblParams{1, static_cast<uint32_t>(tableElems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(tblUb, allCntGm, tblParams, kPadZero);

                if ((E & 7U) == 0U) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Duplicate(expCntUb, static_cast<int32_t>(0), E);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Adds(tmpRowUb, tblUb[rowOff], static_cast<int32_t>(0), E);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(tblUb[rowOff], expCntUb, static_cast<int32_t>(0), E);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(expCntUb, expCntUb, tmpRowUb, E);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());
                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        globalAcc += eCntPtr[e];
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Add(tblUb[rowOff], tblUb[rowOff], expOffUb, E);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    __ubuf__ int32_t* tblPtr = reinterpret_cast<__ubuf__ int32_t*>(tblUb.GetPhyAddr());
                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());
                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        int32_t expTotal = 0;
                        for (uint32_t a = 0U; a < totalAivs_; ++a) {
                            const uint32_t idx = a * E + e;
                            const int32_t cVal = tblPtr[idx];
                            tblPtr[idx] = globalAcc + expTotal;
                            expTotal += cVal;
                        }
                        eCntPtr[e] = expTotal;
                        globalAcc += expTotal;
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                }
                AscendC::DataCopyPad(allOffGm, tblUb, tblParams);
                AscendC::DataCopyExtParams eCntP{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyExtParams eOffP{1, static_cast<uint32_t>((E + 1U) * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(globalCntGm, expCntUb, eCntP);
                AscendC::DataCopyPad(globalOffGm, expOffUb, eOffP);
            } else {
                int32_t globalAcc = 0;
                for (uint32_t e = 0U; e < E; ++e) {
                    offsetsGm[e] = globalAcc;
                    int32_t expTotal = 0;
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const int32_t c = localCountsBase[static_cast<uint64_t>(a) * E + e];
                        localOffsetsBase[static_cast<uint64_t>(a) * E + e] = globalAcc + expTotal;
                        expTotal += c;
                    }
                    countsGm[e] = expTotal;
                    globalAcc += expTotal;
                }
                offsetsGm[E] = globalAcc;
                AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<int32_t>());
            }
        }
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[19U] = AscendC::GetSystemCycle();
        }

        // Set up co-resident L0C->UB SharedActQ tensors in UB[0..128KB) & micro-scratch [229KB..249KB)
        const uint32_t shM = t_.sharedM;
        const uint32_t SI = t_.sharedInterDim;
        constexpr uint32_t kShUbM = 256U;
        constexpr uint32_t kShUbW = 256U;
        const uint32_t mTiles = CeilDivU32(shM, kShUbM);
        const uint32_t nPairs = SI / kShUbW;
        const uint32_t S = t_.numSharedExperts;
        const uint32_t totalPairs = S * mTiles * nPairs;
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        uint32_t nextPairTask = aicId_;
        uint32_t shSubIter = 0U;

        AscendC::GlobalTensor<int8_t> shDstData;
        shDstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
        shDstData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> shDstScale;
        shDstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));
        shDstScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        AscendC::LocalTensor<half> shGateUb(AscendC::TPosition::VECCALC, 0U, 128U * kShUbW);
        AscendC::LocalTensor<half> shUpUb(AscendC::TPosition::VECCALC, 65536U, 128U * kShUbW);
        AscendC::LocalTensor<bfloat16_t> shActUb(AscendC::TPosition::VECCALC, 229376U, 16U * kShUbW);
        AscendC::LocalTensor<int8_t> shQUb0(AscendC::TPosition::VECOUT, 237568U, 16U * kShUbW);
        AscendC::LocalTensor<int8_t> shQUb1(AscendC::TPosition::VECOUT, 241664U, 16U * kShUbW);
        AscendC::LocalTensor<uint16_t> shMaxExpUb(AscendC::TPosition::VECCALC, 245760U, 16U * 8U);
        AscendC::LocalTensor<uint16_t> shRecipUb(AscendC::TPosition::VECCALC, 246272U, 16U * 8U);
        AscendC::LocalTensor<int8_t> shScaleAllUb(AscendC::TPosition::VECOUT, 246784U, 128U * 8U);
        __ubuf__ half* shGatePtr = reinterpret_cast<__ubuf__ half*>(shGateUb.GetPhyAddr());
        __ubuf__ half* shUpPtr = reinterpret_cast<__ubuf__ half*>(shUpUb.GetPhyAddr());
        __ubuf__ bfloat16_t* shActPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(shActUb.GetPhyAddr());
        __ubuf__ uint16_t* shMaxExpPtr = reinterpret_cast<__ubuf__ uint16_t*>(shMaxExpUb.GetPhyAddr());
        __ubuf__ uint16_t* shRecipPtr = reinterpret_cast<__ubuf__ uint16_t*>(shRecipUb.GetPhyAddr());

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);

        // Compute per-AIV bucket counts (interleaving Pair 0 halfway through so AIC NEVER stalls at t=45us!)
        constexpr uint32_t kCntBatchRows = 1024U;
        uint32_t cntBatchIdx = 0U;
        for (uint32_t r = myRowStart; r < myRowEnd; r += kCntBatchRows, ++cntBatchIdx) {
            const uint32_t cntR = (r + kCntBatchRows <= myRowEnd) ? kCntBatchRows : (myRowEnd - r);
            AscendC::DataCopyExtParams bP{1, static_cast<uint32_t>(cntR * k * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], bP, kPadZero);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(idsBatchPtr);
            for (uint32_t tIdx = 0U; tIdx < cntR; ++tIdx) {
                const uint64_t p01 = ids64[tIdx * 3U + 0U];
                const uint64_t p23 = ids64[tIdx * 3U + 1U];
                const uint64_t p45 = ids64[tIdx * 3U + 2U];
                int32_t mx = static_cast<int32_t>(p01 & 0xFFFFFFFFULL);
                int32_t v = static_cast<int32_t>(p01 >> 32U);
                if (v > mx) mx = v;
                v = static_cast<int32_t>(p23 & 0xFFFFFFFFULL);
                if (v > mx) mx = v;
                v = static_cast<int32_t>(p23 >> 32U);
                if (v > mx) mx = v;
                v = static_cast<int32_t>(p45 & 0xFFFFFFFFULL);
                if (v > mx) mx = v;
                v = static_cast<int32_t>(p45 >> 32U);
                if (v > mx) mx = v;
                if (mx < static_cast<int32_t>(eReady1)) {
                    ++myEarly1Count_;
                } else if (mx < static_cast<int32_t>(eReady2)) {
                    ++myEarly2Count_;
                } else {
                    ++myLateCount_;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            if (nextPairTask < totalPairs && cntBatchIdx == 0U && myRows > kCntBatchRows) {
                ConsumeSharedPairFromUb(nextPairTask, nPairs, S, shM, SI, scaleColsSI, shSubIter,
                                        shDstData, shDstScale, shGatePtr, shUpPtr, shActPtr,
                                        shQUb0, shQUb1, shMaxExpPtr, shRecipPtr, shScaleAllUb);
                nextPairTask += t_.blockDim;
            }
        }

        // Step 3: Compacted InitRouting in UB[131072..225280) + co-resident SharedActQ from UB[0..128KB)!
        AscendC::LocalTensor<int32_t> myOffUb(AscendC::TPosition::VECCALC, kInitUbBase + 90112U, E);
        AscendC::GlobalTensor<int32_t> myLocalOffGm;
        myLocalOffGm.SetGlobalBuffer(localOffsetsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams offInParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(myOffUb, myLocalOffGm, offInParams, kPadZero);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t localOffStack[256];
        const bool useLocalStack = (E <= 256U);
        __ubuf__ int32_t* myOffPtr = reinterpret_cast<__ubuf__ int32_t*>(myOffUb.GetPhyAddr());
        if (useLocalStack) {
            for (uint32_t e = 0U; e < E; ++e) localOffStack[e] = myOffPtr[e];
        }

        AscendC::GlobalTensor<bfloat16_t> xGlobal;
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGm_));
        xGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<float> topkWtsGlobal;
        topkWtsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topkWeightsGm_));
        topkWtsGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> routedXDataGm;
        routedXDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXFp4)));
        routedXDataGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> routedXScaleGm;
        routedXScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXScale)));
        routedXScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int32_t> invMapGlobal;
        invMapGlobal.SetGlobalBuffer(invMapGm);
        invMapGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<float> orderedWtsGlobal;
        orderedWtsGlobal.SetGlobalBuffer(orderedWtsGmPtr);
        orderedWtsGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int32_t> orderedRowGlobal;
        orderedRowGlobal.SetGlobalBuffer(orderedRowGmPtr);
        orderedRowGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        const uint32_t qRowBytes = D >> 1U;
        const bool fastDataCopyQ = ((qRowBytes & 31U) == 0U);
        const bool fastDataCopyS = ((scaleColsD & 31U) == 0U);
        const bool padScale8 = (!fastDataCopyS && scaleColsD == 8U && fastDataCopyQ);
        const uint32_t qBatchRows = (D <= 256U) ? (padScale8 || fastDataCopyS ? 32U : 1U)
                                                : ((8192U / D > 0U) ? (8192U / D) : 1U);
        const uint32_t slotElems = qBatchRows * D;
        const uint32_t slotQBytes = qBatchRows * qRowBytes;
        const uint32_t slotScales = qBatchRows * (padScale8 ? 32U : scaleColsD);

        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, kInitUbBase + 0U, slotElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, kInitUbBase + 16384U, slotElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, kInitUbBase + 32768U, slotQBytes);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, kInitUbBase + 36864U, slotQBytes);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, kInitUbBase + 40960U, slotScales);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, kInitUbBase + 45056U, slotScales);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, kInitUbBase + 49152U,
                                                qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, kInitUbBase + 53248U,
                                               qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint32_t> padIdxUb(AscendC::TPosition::VECCALC, kInitUbBase + 57344U,
                                                padScale8 ? (32U * 8U) : 8U);
        AscendC::LocalTensor<int8_t> sRawUb(AscendC::TPosition::VECCALC, kInitUbBase + 58368U,
                                            padScale8 ? (32U * 8U) : 32U);
        if (padScale8) {
            __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(padIdxUb.GetPhyAddr());
            for (uint32_t r = 0U; r < 32U; ++r) {
                pIdx[r * 8U + 0U] = r * 8U;
                pIdx[r * 8U + 1U] = r * 8U + 4U;
                for (uint32_t c = 2U; c < 8U; ++c) pIdx[r * 8U + c] = 0U;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }

        constexpr uint32_t kRBatchRows = 128U;
        AscendC::LocalTensor<int32_t> batchIdsUb(AscendC::TPosition::VECIN, kInitUbBase + 61440U, kRBatchRows * k);
        AscendC::LocalTensor<float> batchWtsUb(AscendC::TPosition::VECIN, kInitUbBase + 65536U, kRBatchRows * k);
        AscendC::LocalTensor<int32_t> stInvUb[3] = {
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 69632U, kRBatchRows * k),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 72704U, kRBatchRows * k),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 75776U, kRBatchRows * k)};
        AscendC::LocalTensor<float> stWtUb[3] = {
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, kInitUbBase + 78848U, kRBatchRows * k),
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, kInitUbBase + 81920U, kRBatchRows * k),
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, kInitUbBase + 84992U, kRBatchRows * k)};
        AscendC::LocalTensor<int32_t> stRowUb[3] = {
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 88064U, kRBatchRows),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 88576U, kRBatchRows),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, kInitUbBase + 89088U, kRBatchRows)};
        __ubuf__ const uint64_t* bIds64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchIdsUb.GetPhyAddr());
        __ubuf__ const uint64_t* bWts64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtsUb.GetPhyAddr());
        __ubuf__ uint64_t* stInv64[3] = {
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[2].GetPhyAddr())};
        __ubuf__ uint64_t* stWt64[3] = {
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[2].GetPhyAddr())};
        __ubuf__ int32_t* stRowPtr[3] = {
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[2].GetPhyAddr())};

        uint32_t gmCurB[3] = {myRowStart, myRowStart + myEarly1Count_, myRowStart + myEarly1Count_ + myEarly2Count_};
        AscendC::DataCopyPadExtParams<float> kFltPad{false, 0, 0, 0.0F};

        uint32_t subBatchCnt = 0U;
        for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += kRBatchRows) {
            const uint32_t cntR = (rBase + kRBatchRows <= myRowEnd) ? kRBatchRows : (myRowEnd - rBase);
            const uint32_t elems = cntR * k;
            AscendC::DataCopyExtParams bParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(batchIdsUb, topkIdsGlobal[static_cast<uint64_t>(rBase) * k], bParams, kPadZero);
            AscendC::DataCopyPad(batchWtsUb, topkWtsGlobal[static_cast<uint64_t>(rBase) * k], bParams, kFltPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(4);

            uint32_t bCnt[3] = {0U, 0U, 0U};

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

            const uint32_t sUbRowStride = padScale8 ? 32U : scaleColsD;
            const AscendC::DataCopyExtParams sc8Params{1, scaleColsD, 0, 0, 0};

            uint32_t bIter = 0U;
            for (uint32_t i = 0U; i < cntR; i += qBatchRows, ++bIter, ++subBatchCnt) {
                const uint32_t curRows = (i + qBatchRows <= cntR) ? qBatchRows : (cntR - i);
                const uint32_t curElems = curRows * D;
                const uint32_t p = bIter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, xGlobal[static_cast<uint64_t>(rBase + i) * D], curElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(
                    reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(padScale8 ? sRawUb.GetPhyAddr() : sOutUb.GetPhyAddr()),
                    curElems);
                if (padScale8) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::LocalTensor<uint32_t> sRawU32(AscendC::TPosition::VECCALC, kInitUbBase + 58368U,
                                                           curRows * 2U);
                    AscendC::LocalTensor<uint32_t> sPadU32(AscendC::TPosition::VECOUT,
                                                           kInitUbBase + ((p == 0U) ? 40960U : 45056U), curRows * 8U);
                    AscendC::Gather(sPadU32, sRawU32, padIdxUb, 0U, curRows * 8U);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                for (uint32_t j = 0U; j < curRows; ++j) {
                    const uint32_t tokIdx = i + j;
                    const uint32_t pairBase = tokIdx * 3U;
                    const uint32_t qOff = j * qRowBytes;
                    const uint32_t sOff = j * sUbRowStride;

                    const uint64_t id01 = bIds64[pairBase + 0U];
                    const uint64_t id23 = bIds64[pairBase + 1U];
                    const uint64_t id45 = bIds64[pairBase + 2U];
                    const int32_t es[6] = {
                        static_cast<int32_t>(id01 & 0xFFFFFFFFULL), static_cast<int32_t>(id01 >> 32U),
                        static_cast<int32_t>(id23 & 0xFFFFFFFFULL), static_cast<int32_t>(id23 >> 32U),
                        static_cast<int32_t>(id45 & 0xFFFFFFFFULL), static_cast<int32_t>(id45 >> 32U)};
                    int32_t ps[6];
                    int32_t mx = -1;
                    for (uint32_t s = 0U; s < 6U; ++s) {
                        const int32_t eid = es[s];
                        int32_t pRow = -1;
                        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                            pRow = useLocalStack ? (localOffStack[eid]++) : (myOffPtr[eid]++);
                            if (eid > mx) mx = eid;
                        }
                        ps[s] = pRow;
                        if (pRow >= 0) {
                            const uint64_t pU = static_cast<uint64_t>(pRow);
                            AscendC::DataCopy(routedXDataGm[pU * qRowBytes], qOutUb[qOff], qRowBytes);
                            if (fastDataCopyS) {
                                AscendC::DataCopy(routedXScaleGm[pU * scaleColsD], sOutUb[sOff], scaleColsD);
                            } else {
                                AscendC::DataCopyPad(routedXScaleGm[pU * scaleColsD], sOutUb[sOff], sc8Params);
                            }
                        }
                    }

                    const uint32_t bId =
                        (mx < static_cast<int32_t>(eReady1)) ? 0U : ((mx < static_cast<int32_t>(eReady2)) ? 1U : 2U);
                    const uint32_t dstL = bCnt[bId]++;
                    stInv64[bId][dstL * 3U + 0U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[0])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[1])) << 32U);
                    stInv64[bId][dstL * 3U + 1U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[2])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[3])) << 32U);
                    stInv64[bId][dstL * 3U + 2U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[4])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[5])) << 32U);
                    stWt64[bId][dstL * 3U + 0U] = bWts64[pairBase + 0U];
                    stWt64[bId][dstL * 3U + 1U] = bWts64[pairBase + 1U];
                    stWt64[bId][dstL * 3U + 2U] = bWts64[pairBase + 2U];
                    stRowPtr[bId][dstL] = static_cast<int32_t>(rBase + tokIdx);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);

                // Every 2nd sub-batch starting at 0 (~33us ~= 30us AIC 256x256 pair period), drain 1 L0C->UB pair!
                if (nextPairTask < totalPairs && ((subBatchCnt & 1U) == 0U)) {
                    ConsumeSharedPairFromUb(nextPairTask, nPairs, S, shM, SI, scaleColsSI, shSubIter,
                                            shDstData, shDstScale, shGatePtr, shUpPtr, shActPtr,
                                            shQUb0, shQUb1, shMaxExpPtr, shRecipPtr, shScaleAllUb);
                    nextPairTask += t_.blockDim;
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(4);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(4);
            for (uint32_t bId = 0U; bId < 3U; ++bId) {
                const uint32_t cb = bCnt[bId];
                if (cb > 0U) {
                    AscendC::DataCopyExtParams invP{1, static_cast<uint32_t>(cb * 6U * sizeof(int32_t)), 0, 0, 0};
                    AscendC::DataCopyExtParams rowP{1, static_cast<uint32_t>(cb * sizeof(int32_t)), 0, 0, 0};
                    AscendC::DataCopyPad(invMapGlobal[static_cast<uint64_t>(gmCurB[bId]) * 6U], stInvUb[bId], invP);
                    AscendC::DataCopyPad(orderedWtsGlobal[static_cast<uint64_t>(gmCurB[bId]) * 6U], stWtUb[bId], invP);
                    AscendC::DataCopyPad(orderedRowGlobal[gmCurB[bId]], stRowUb[bId], rowP);
                    gmCurB[bId] += cb;
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(4);
        }
        MarkAiv(2U);

        // Drain all remaining SharedGMM1 L0C->UB pairs cleanly
        while (nextPairTask < totalPairs) {
            ConsumeSharedPairFromUb(nextPairTask, nPairs, S, shM, SI, scaleColsSI, shSubIter,
                                    shDstData, shDstScale, shGatePtr, shUpPtr, shActPtr, shQUb0,
                                    shQUb1, shMaxExpPtr, shRecipPtr, shScaleAllUb);
            nextPairTask += t_.blockDim;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6);

        // Single all-AIV barrier guarantees BOTH InitRoutingDone AND SharedActDone before signaling AIC!
        SyncAllAivOnly();
        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagBarrierAivToAic);
    }

    // -------------------------------------------------------------------------
    // AIV Helper: Full-row SharedActQ placed at UB [ubBase .. ubBase + 90KB)
    //             Uses ubBase = 131072 -> 100% disjoint from BOTH InitRouting [0..94KB)
    //             AND AIC L0C->UB [0..128KB)!
    // -------------------------------------------------------------------------
    __aicore__ inline void ProcessSharedActQuantRangeAtUb(uint32_t rowStart, uint32_t rowCount, uint32_t ubBase)
    {
        if (rowCount == 0U) return;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        const uint32_t fullStride = 2U * SI;

        if (SI <= 2048U && (SI & 255U) == 0U) {
            const uint32_t maxSub = (12288U / fullStride);  // 4 rows for SI=1280 (20KB <= 24KB slot!)
            const uint32_t subStep = (maxSub >= 4U) ? 4U : ((maxSub > 0U) ? maxSub : 1U);
            const uint32_t maxInElems = subStep * fullStride;
            const uint32_t maxOutElems = subStep * SI;
            const uint32_t maxScaleElems = subStep * scaleColsSI;

            AscendC::GlobalTensor<bfloat16_t> srcGm;
            srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedGmm1Out)));
            srcGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::GlobalTensor<int8_t> dstData;
            dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
            dstData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            AscendC::GlobalTensor<int8_t> dstScale;
            dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));
            dstScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, ubBase + 0U, maxInElems);
            AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, ubBase + 24576U, maxInElems);
            AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, ubBase + 49152U, maxOutElems);
            AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, ubBase + 65536U, maxOutElems);
            AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, ubBase + 73728U, maxOutElems);
            AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, ubBase + 81920U, maxScaleElems);
            AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, ubBase + 83968U, maxScaleElems);
            AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, ubBase + 86016U, maxScaleElems);
            AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, ubBase + 88064U, maxScaleElems);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

            uint32_t iter = 0U;
            for (uint32_t rOff = 0U; rOff < rowCount; rOff += subStep, ++iter) {
                const uint32_t subR = (rOff + subStep <= rowCount) ? subStep : (rowCount - rOff);
                const uint32_t curRow = rowStart + rOff;
                const uint32_t elemCount = subR * SI;
                const uint32_t scBytes = subR * scaleColsSI;
                const uint32_t p = iter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, srcGm[static_cast<uint64_t>(curRow) * fullStride], subR * fullStride);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                __ubuf__ half* inHalfPtr = reinterpret_cast<__ubuf__ half*>(inUb.GetPhyAddr());
                __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
                RunSwiGlu7Fp16AndMaxExpDeintlv(inHalfPtr, inHalfPtr + SI, actPtr,
                                               reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()), subR, SI,
                                               fullStride);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::PipeBarrier<PIPE_V>();
                QuantizeDeintlvUbFromMaxExp<fp8_e4m3fn_t>(
                    actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr()), elemCount);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                AscendC::DataCopy(dstData[static_cast<uint64_t>(curRow) * SI], qOutUb, elemCount);
                const uint64_t scOff = static_cast<uint64_t>(curRow) * scaleColsSI;
                if ((scBytes & 31U) == 0U && (scOff & 31ULL) == 0ULL) {
                    AscendC::DataCopy(dstScale[scOff], sOutUb, scBytes);
                } else {
                    AscendC::DataCopyExtParams scP{1, scBytes, 0, 0, 0};
                    AscendC::DataCopyPad(dstScale[scOff], sOutUb, scP);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            return;
        }
        // Fallback for non-256-aligned SI (requires ubBase == 0)
        ProcessSharedActQuantRange(rowStart, rowCount);
    }

    // -------------------------------------------------------------------------
    // AIV Helper: 256-col ping-pong SharedActQ slice at ubBase = 131072 (52 KB total)
    //             100% disjoint from AIC L0C->UB [0..128KB) so final slice overlaps Wave 0 RoutedGMM1!
    // -------------------------------------------------------------------------
    __aicore__ inline void ProcessSharedActQuantSlice256AtUb(uint32_t rowStart, uint32_t rowCount, uint32_t colOffset,
                                                             uint32_t ubBase)
    {
        if (rowCount == 0U) return;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t fullStride = 2U * SI;
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        constexpr uint32_t kSliceCols = 256U;
        constexpr uint32_t kSubRows = 16U;
        constexpr uint32_t kMaxElems = kSubRows * kSliceCols;  // 4096 elems = 8 KB

        AscendC::GlobalTensor<bfloat16_t> srcGm;
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedGmm1Out)));
        AscendC::GlobalTensor<int8_t> dstData;
        dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
        AscendC::GlobalTensor<int8_t> dstScale;
        dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));

        AscendC::LocalTensor<bfloat16_t> gateUb0(AscendC::TPosition::VECIN, ubBase + 0U, kMaxElems);
        AscendC::LocalTensor<bfloat16_t> gateUb1(AscendC::TPosition::VECIN, ubBase + 8192U, kMaxElems);
        AscendC::LocalTensor<bfloat16_t> upUb0(AscendC::TPosition::VECIN, ubBase + 16384U, kMaxElems);
        AscendC::LocalTensor<bfloat16_t> upUb1(AscendC::TPosition::VECIN, ubBase + 24576U, kMaxElems);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, ubBase + 32768U, kMaxElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, ubBase + 40960U, kMaxElems);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, ubBase + 45056U, kMaxElems);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, ubBase + 49152U, kMaxElems / 32U);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, ubBase + 50176U, kMaxElems / 32U);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, ubBase + 51200U, kMaxElems / 32U);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, ubBase + 52224U, kMaxElems / 32U);

        AscendC::DataCopyPadExtParams<bfloat16_t> padZero{false, 0, 0, static_cast<bfloat16_t>(0)};

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

        uint32_t iter = 0U;
        for (uint32_t rOff = 0U; rOff < rowCount; rOff += kSubRows, ++iter) {
            const uint32_t subR = (rOff + kSubRows <= rowCount) ? kSubRows : (rowCount - rOff);
            const uint32_t curRow = rowStart + rOff;
            const uint32_t elemCount = subR * kSliceCols;
            const uint32_t p = iter & 1U;
            auto& gateUb = (p == 0U) ? gateUb0 : gateUb1;
            auto& upUb = (p == 0U) ? upUb0 : upUb1;
            auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
            auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

            AscendC::DataCopyExtParams loadP{static_cast<uint16_t>(subR),
                                             static_cast<uint32_t>(kSliceCols * 2U),
                                             static_cast<uint32_t>((fullStride - kSliceCols) * 2U), 0U, 0U};

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
            AscendC::DataCopyPad(gateUb, srcGm[static_cast<uint64_t>(curRow) * fullStride + colOffset], loadP, padZero);
            AscendC::DataCopyPad(upUb, srcGm[static_cast<uint64_t>(curRow) * fullStride + SI + colOffset], loadP,
                                 padZero);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
            __ubuf__ half* gPtr = reinterpret_cast<__ubuf__ half*>(gateUb.GetPhyAddr());
            __ubuf__ half* uPtr = reinterpret_cast<__ubuf__ half*>(upUb.GetPhyAddr());
            __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
            RunSwiGlu7Fp16AndMaxExpDeintlv(gPtr, uPtr, actPtr,
                                           reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()), subR,
                                           kSliceCols, kSliceCols);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
            AscendC::PipeBarrier<PIPE_V>();
            QuantizeDeintlvUbFromMaxExp<fp8_e4m3fn_t>(
                actPtr, reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int8_t*>(sOutUb.GetPhyAddr()), elemCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
            StoreQuantSliceToGm<fp8_e4m3fn_t>(dstData, qOutUb, subR, curRow, colOffset, SI, kSliceCols);
            StoreScaleSliceToGm(dstScale, sOutUb, subR, curRow, colOffset, scaleColsSI, kSliceCols);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
    }

    __aicore__ inline void GetSharedChunkSlice(uint32_t chunkIdx, uint32_t numChunks, const uint32_t (&rbEnds)[4],
                                               uint32_t BM, uint32_t totalSharedRows, uint32_t& outStart,
                                               uint32_t& outCount) const
    {
        const uint32_t chunkRowBegin = (numChunks == 1U || chunkIdx == 0U) ? 0U : (rbEnds[chunkIdx - 1U] * BM);
        const uint32_t chunkRowEnd = (numChunks == 1U) ? totalSharedRows : (rbEnds[chunkIdx] * BM);
        const uint32_t chunkRows = (chunkRowEnd > chunkRowBegin) ? (chunkRowEnd - chunkRowBegin) : 0U;
        const uint32_t perAiv = CeilDivU32(chunkRows, totalAivs_);
        const uint32_t localStart = aivGlobalId_ * perAiv;
        if (localStart >= chunkRows) {
            outStart = chunkRowEnd;
            outCount = 0U;
        } else {
            outStart = chunkRowBegin + localStart;
            outCount = (localStart + perAiv <= chunkRows) ? perAiv : (chunkRows - localStart);
        }
    }

    __aicore__ inline void StepCoResidentShAct(
        uint32_t& shCurRow, uint32_t shEndRow, uint32_t& shIter, uint32_t shSubStep, uint32_t SI, uint32_t fullStride,
        uint32_t scaleColsSI, AscendC::GlobalTensor<bfloat16_t>& shSrcGm, AscendC::GlobalTensor<int8_t>& shDstData,
        AscendC::GlobalTensor<int8_t>& shDstScale, AscendC::LocalTensor<bfloat16_t>& shInUb0,
        AscendC::LocalTensor<bfloat16_t>& shInUb1, AscendC::LocalTensor<bfloat16_t>& shActUb,
        AscendC::LocalTensor<int8_t>& shQUb0, AscendC::LocalTensor<int8_t>& shQUb1,
        AscendC::LocalTensor<int8_t>& shSUb0, AscendC::LocalTensor<int8_t>& shSUb1,
        AscendC::LocalTensor<uint16_t>& shMaxExp, AscendC::LocalTensor<uint16_t>& shRecip)
    {
        const uint32_t subR = (shCurRow + shSubStep <= shEndRow) ? shSubStep : (shEndRow - shCurRow);
        const uint32_t elemCount = subR * SI;
        const uint32_t scBytes = subR * scaleColsSI;
        const uint32_t sp = shIter & 1U;
        const uint32_t ev = 2U + sp;  // Events 2, 3 (100% disjoint from InitRouting's 0, 1!)
        auto& inU = (sp == 0U) ? shInUb0 : shInUb1;
        auto& qU = (sp == 0U) ? shQUb0 : shQUb1;
        auto& sU = (sp == 0U) ? shSUb0 : shSUb1;

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
        AscendC::DataCopy(inU, shSrcGm[static_cast<uint64_t>(shCurRow) * fullStride], subR * fullStride);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
        __ubuf__ half* inHalfPtr = reinterpret_cast<__ubuf__ half*>(inU.GetPhyAddr());
        __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(shActUb.GetPhyAddr());
        RunSwiGlu7Fp16AndMaxExpDeintlv(inHalfPtr, inHalfPtr + SI, actPtr,
                                       reinterpret_cast<__ubuf__ uint16_t*>(shMaxExp.GetPhyAddr()), subR, SI,
                                       fullStride);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
        AscendC::PipeBarrier<PIPE_V>();
        QuantizeDeintlvUbFromMaxExp<fp8_e4m3fn_t>(
            actPtr, reinterpret_cast<__ubuf__ uint16_t*>(shMaxExp.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(shRecip.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(qU.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int8_t*>(sU.GetPhyAddr()), elemCount);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev);
        AscendC::DataCopy(shDstData[static_cast<uint64_t>(shCurRow) * SI], qU, elemCount);
        const uint64_t scOff = static_cast<uint64_t>(shCurRow) * scaleColsSI;
        if ((scBytes & 31U) == 0U && (scOff & 31ULL) == 0ULL) {
            AscendC::DataCopy(shDstScale[scOff], sU, scBytes);
        } else {
            AscendC::DataCopyExtParams scP{1, scBytes, 0, 0, 0};
            AscendC::DataCopyPad(shDstScale[scOff], sU, scP);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev);

        shCurRow += subR;
        ++shIter;
    }

    // -------------------------------------------------------------------------
    // AIV: Pipelined InitRouting (bucketed [b0|b1|b2] into UB[0..94KB))
    //      co-resident with SharedActQ in UB[131KB..221KB) (events 2,3 vs 0,1)!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunInitRoutingAndSharedActQPipelined(uint32_t eReady1, uint32_t eReady2)
    {
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t k = 6U;
        const uint32_t D = t_.headDim;
        const uint32_t scaleColsD = ScaleColsForDim(D);

        __gm__ int32_t* countsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertCounts));
        __gm__ int32_t* offsetsGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertOffsets));
        __gm__ int32_t* localCountsBase = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offExpertWriteCursor));
        __gm__ int32_t* localOffsetsBase = localCountsBase + static_cast<uint64_t>(totalAivs_) * E;
        __gm__ int32_t* invMapGm = reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offInverseRowMap));
        __gm__ float* orderedWtsGmPtr = reinterpret_cast<__gm__ float*>(WsPtr(t_.offPermutedRowIdx));
        __gm__ int32_t* orderedRowGmPtr =
            reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offPermutedRowIdx)) + t_.TotalRoutes();

        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myRowStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myRowEnd = (myRowStart + rowsPerAiv < t_.mTotal) ? (myRowStart + rowsPerAiv) : t_.mTotal;
        const uint32_t myRows = (myRowEnd > myRowStart) ? (myRowEnd - myRowStart) : 0U;

        myEarly1Count_ = 0U;
        myEarly2Count_ = 0U;
        myLateCount_ = 0U;

        // Step 1: Hardware histogram + single-pass bucket counts (b0: maxE<eReady1, b1: <eReady2, b2: >=eReady2)
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[17U] = AscendC::GetSystemCycle();
        }
        AscendC::LocalTensor<int32_t> localCntUb(AscendC::TPosition::VECCALC, AivUbLayout::kAuxBufOffset, E);
        AscendC::Duplicate(localCntUb, static_cast<int32_t>(0), E);
        AscendC::PipeBarrier<PIPE_ALL>();

        __ubuf__ int32_t* localCntPtr = reinterpret_cast<__ubuf__ int32_t*>(localCntUb.GetPhyAddr());
        AscendC::GlobalTensor<int32_t> topkIdsGlobal;
        topkIdsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topkIdsGm_));
        AscendC::LocalTensor<int32_t> idsBatchUb(AscendC::TPosition::VECIN, AivUbLayout::kInBufOffset, 16384U);
        __ubuf__ int32_t* idsBatchPtr = reinterpret_cast<__ubuf__ int32_t*>(idsBatchUb.GetPhyAddr());
        const uint32_t batchMaxRows = 16128U / k;
        AscendC::DataCopyPadExtParams<int32_t> kPadZero{false, 0, 0, 0};

        if (E <= 256U) {
            AscendC::LocalTensor<uint16_t> histTmpUb(AscendC::TPosition::VECCALC, AivUbLayout::kAuxBuf1Offset, 256U);
            __ubuf__ uint16_t* histTmpPtr = reinterpret_cast<__ubuf__ uint16_t*>(histTmpUb.GetPhyAddr());
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                RunHardwareHistogram256(reinterpret_cast<__ubuf__ uint32_t*>(idsBatchPtr), histTmpPtr, elems, E);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (uint32_t e = 0U; e < E; ++e) {
                    localCntPtr[e] += static_cast<int32_t>(histTmpPtr[e]);
                }
                __ubuf__ const uint64_t* ids64 = reinterpret_cast<__ubuf__ const uint64_t*>(idsBatchPtr);
                for (uint32_t tIdx = 0U; tIdx < cntR; ++tIdx) {
                    const uint64_t p01 = ids64[tIdx * 3U + 0U];
                    const uint64_t p23 = ids64[tIdx * 3U + 1U];
                    const uint64_t p45 = ids64[tIdx * 3U + 2U];
                    int32_t m0 = static_cast<int32_t>(p01 & 0xFFFFFFFFULL);
                    int32_t m1 = static_cast<int32_t>(p01 >> 32U);
                    int32_t m2 = static_cast<int32_t>(p23 & 0xFFFFFFFFULL);
                    int32_t m3 = static_cast<int32_t>(p23 >> 32U);
                    int32_t m4 = static_cast<int32_t>(p45 & 0xFFFFFFFFULL);
                    int32_t m5 = static_cast<int32_t>(p45 >> 32U);
                    int32_t mx = (m0 > m1) ? m0 : m1;
                    if (m2 > mx) mx = m2;
                    if (m3 > mx) mx = m3;
                    if (m4 > mx) mx = m4;
                    if (m5 > mx) mx = m5;
                    if (mx < static_cast<int32_t>(eReady1)) {
                        ++myEarly1Count_;
                    } else if (mx < static_cast<int32_t>(eReady2)) {
                        ++myEarly2Count_;
                    } else {
                        ++myLateCount_;
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            }
        } else {
            for (uint32_t r = myRowStart; r < myRowEnd; r += batchMaxRows) {
                const uint32_t cntR = (r + batchMaxRows <= myRowEnd) ? batchMaxRows : (myRowEnd - r);
                const uint32_t elems = cntR * k;
                AscendC::DataCopyExtParams batchParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(idsBatchUb, topkIdsGlobal[static_cast<uint64_t>(r) * k], batchParams, kPadZero);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                for (uint32_t tIdx = 0U; tIdx < cntR; ++tIdx) {
                    int32_t mx = -1;
                    for (uint32_t s = 0U; s < k; ++s) {
                        const int32_t eid = idsBatchPtr[tIdx * k + s];
                        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                            localCntPtr[eid] += 1;
                            if (eid > mx) mx = eid;
                        }
                    }
                    if (mx < static_cast<int32_t>(eReady1)) {
                        ++myEarly1Count_;
                    } else if (mx < static_cast<int32_t>(eReady2)) {
                        ++myEarly2Count_;
                    } else {
                        ++myLateCount_;
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::GlobalTensor<int32_t> localCountsGm;
        localCountsGm.SetGlobalBuffer(localCountsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams cntOutParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(localCountsGm, localCntUb, cntOutParams);
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[18U] = AscendC::GetSystemCycle();
        }

        // Step 2: Vectorized UB prefix-sum on AIV 0
        if (aivGlobalId_ == 0U) {
            const uint32_t tableElems = totalAivs_ * E;
            AscendC::GlobalTensor<int32_t> allCntGm, allOffGm, globalCntGm, globalOffGm;
            allCntGm.SetGlobalBuffer(localCountsBase);
            allOffGm.SetGlobalBuffer(localOffsetsBase);
            globalCntGm.SetGlobalBuffer(countsGm);
            globalOffGm.SetGlobalBuffer(offsetsGm);

            if (tableElems <= 24576U && E <= 4096U) {
                AscendC::LocalTensor<int32_t> cntTblUb(AscendC::TPosition::VECIN, 0U, tableElems);
                AscendC::LocalTensor<int32_t> offTblUb(AscendC::TPosition::VECOUT, 98304U, tableElems);
                AscendC::LocalTensor<int32_t> expCntUb(AscendC::TPosition::VECOUT, 196608U, E);
                AscendC::LocalTensor<int32_t> expOffUb(AscendC::TPosition::VECOUT, 212992U, E + 1U);

                AscendC::DataCopyExtParams tblParams{1, static_cast<uint32_t>(tableElems * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(cntTblUb, allCntGm, tblParams, kPadZero);

                if ((E & 7U) == 0U) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                    AscendC::Duplicate(expCntUb, static_cast<int32_t>(0), E);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Adds(offTblUb[rowOff], expCntUb, static_cast<int32_t>(0), E);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(expCntUb, expCntUb, cntTblUb[rowOff], E);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());
                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        globalAcc += eCntPtr[e];
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const uint32_t rowOff = a * E;
                        AscendC::Add(offTblUb[rowOff], offTblUb[rowOff], expOffUb, E);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    __ubuf__ int32_t* cntPtr = reinterpret_cast<__ubuf__ int32_t*>(cntTblUb.GetPhyAddr());
                    __ubuf__ int32_t* offPtr = reinterpret_cast<__ubuf__ int32_t*>(offTblUb.GetPhyAddr());
                    __ubuf__ int32_t* eCntPtr = reinterpret_cast<__ubuf__ int32_t*>(expCntUb.GetPhyAddr());
                    __ubuf__ int32_t* eOffPtr = reinterpret_cast<__ubuf__ int32_t*>(expOffUb.GetPhyAddr());
                    int32_t globalAcc = 0;
                    for (uint32_t e = 0U; e < E; ++e) {
                        eOffPtr[e] = globalAcc;
                        int32_t expTotal = 0;
                        for (uint32_t a = 0U; a < totalAivs_; ++a) {
                            const uint32_t idx = a * E + e;
                            offPtr[idx] = globalAcc + expTotal;
                            expTotal += cntPtr[idx];
                        }
                        eCntPtr[e] = expTotal;
                        globalAcc += expTotal;
                    }
                    eOffPtr[E] = globalAcc;
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                }
                AscendC::DataCopyPad(allOffGm, offTblUb, tblParams);
                AscendC::DataCopyExtParams eCntP{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyExtParams eOffP{1, static_cast<uint32_t>((E + 1U) * sizeof(int32_t)), 0, 0, 0};
                AscendC::DataCopyPad(globalCntGm, expCntUb, eCntP);
                AscendC::DataCopyPad(globalOffGm, expOffUb, eOffP);
            } else {
                int32_t globalAcc = 0;
                for (uint32_t e = 0U; e < E; ++e) {
                    offsetsGm[e] = globalAcc;
                    int32_t expTotal = 0;
                    for (uint32_t a = 0U; a < totalAivs_; ++a) {
                        const int32_t c = localCountsBase[static_cast<uint64_t>(a) * E + e];
                        localOffsetsBase[static_cast<uint64_t>(a) * E + e] = globalAcc + expTotal;
                        expTotal += c;
                    }
                    countsGm[e] = expTotal;
                    globalAcc += expTotal;
                }
                offsetsGm[E] = globalAcc;
                AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(
                    AscendC::GlobalTensor<int32_t>());
            }
        }
        SyncAllAivOnly();
        if (aivGlobalId_ == 0U) {
            reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags))[19U] = AscendC::GetSystemCycle();
        }

        // SharedGMM1 chunk schedule (exact match with RunSharedGmm1MxFp8Pipelined)
        const uint32_t shM = t_.sharedM;
        const uint32_t SI = t_.sharedInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t mTiles = CeilDivU32(shM, BM);
        const uint32_t nTiles = CeilDivU32(2U * SI, t_.tileN);
        const uint32_t totalRbs = t_.numSharedExperts * mTiles;
        const uint32_t totalSharedRows = t_.numSharedExperts * shM;
        uint32_t rbEnds[4] = {0U, 0U, 0U, 0U};
        const uint32_t numShChunks = ComputeSharedChunks4(totalRbs, nTiles, rbEnds);

        // Step 3: Compacted InitRouting in UB[0..94KB) + CO-RESIDENT SharedActQ in UB[131KB..221KB)!
        AscendC::LocalTensor<int32_t> myOffUb(AscendC::TPosition::VECCALC, 90112U, E);
        AscendC::GlobalTensor<int32_t> myLocalOffGm;
        myLocalOffGm.SetGlobalBuffer(localOffsetsBase + static_cast<uint64_t>(aivGlobalId_) * E);
        AscendC::DataCopyExtParams offInParams{1, static_cast<uint32_t>(E * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(myOffUb, myLocalOffGm, offInParams, kPadZero);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t localOffStack[256];
        const bool useLocalStack = (E <= 256U);
        __ubuf__ int32_t* myOffPtr = reinterpret_cast<__ubuf__ int32_t*>(myOffUb.GetPhyAddr());
        if (useLocalStack) {
            for (uint32_t e = 0U; e < E; ++e) localOffStack[e] = myOffPtr[e];
        }

        AscendC::GlobalTensor<bfloat16_t> xGlobal;
        xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(xGm_));
        xGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<float> topkWtsGlobal;
        topkWtsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topkWeightsGm_));
        topkWtsGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> routedXDataGm;
        routedXDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXFp4)));
        routedXDataGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> routedXScaleGm;
        routedXScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offRoutedXScale)));
        routedXScaleGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int32_t> invMapGlobal;
        invMapGlobal.SetGlobalBuffer(invMapGm);
        invMapGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<float> orderedWtsGlobal;
        orderedWtsGlobal.SetGlobalBuffer(orderedWtsGmPtr);
        orderedWtsGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int32_t> orderedRowGlobal;
        orderedRowGlobal.SetGlobalBuffer(orderedRowGmPtr);
        orderedRowGlobal.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        const uint32_t qRowBytes = D >> 1U;
        const bool fastDataCopyQ = ((qRowBytes & 31U) == 0U);
        const bool fastDataCopyS = ((scaleColsD & 31U) == 0U);
        const bool padScale8 = (!fastDataCopyS && scaleColsD == 8U && fastDataCopyQ);
        const uint32_t qBatchRows = (D <= 256U) ? (padScale8 || fastDataCopyS ? 32U : 1U)
                                                : ((8192U / D > 0U) ? (8192U / D) : 1U);  // <= 16KB/slot!
        const uint32_t slotElems = qBatchRows * D;
        const uint32_t slotQBytes = qBatchRows * qRowBytes;
        const uint32_t slotScales = qBatchRows * (padScale8 ? 32U : scaleColsD);

        // Compacted InitRouting UB [0..94KB)
        AscendC::LocalTensor<bfloat16_t> inUb0(AscendC::TPosition::VECIN, 0U, slotElems);
        AscendC::LocalTensor<bfloat16_t> inUb1(AscendC::TPosition::VECIN, 16384U, slotElems);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 32768U, slotQBytes);
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 36864U, slotQBytes);
        AscendC::LocalTensor<int8_t> sOutUb0(AscendC::TPosition::VECOUT, 40960U, slotScales);
        AscendC::LocalTensor<int8_t> sOutUb1(AscendC::TPosition::VECOUT, 45056U, slotScales);
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 49152U, qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 53248U, qBatchRows * scaleColsD);
        AscendC::LocalTensor<uint32_t> padIdxUb(AscendC::TPosition::VECCALC, 57344U, padScale8 ? (32U * 8U) : 8U);
        AscendC::LocalTensor<int8_t> sRawUb(AscendC::TPosition::VECCALC, 58368U, padScale8 ? (32U * 8U) : 32U);
        if (padScale8) {
            __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(padIdxUb.GetPhyAddr());
            for (uint32_t r = 0U; r < 32U; ++r) {
                pIdx[r * 8U + 0U] = r * 8U;
                pIdx[r * 8U + 1U] = r * 8U + 4U;
                for (uint32_t c = 2U; c < 8U; ++c) pIdx[r * 8U + c] = 0U;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }

        constexpr uint32_t kRBatchRows = 128U;  // 128*6*4B = 3072B per aligned bucket buffer!
        AscendC::LocalTensor<int32_t> batchIdsUb(AscendC::TPosition::VECIN, 61440U, kRBatchRows * k);
        AscendC::LocalTensor<float> batchWtsUb(AscendC::TPosition::VECIN, 65536U, kRBatchRows * k);
        AscendC::LocalTensor<int32_t> stInvUb[3] = {
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 69632U, kRBatchRows * k),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 72704U, kRBatchRows * k),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 75776U, kRBatchRows * k)};
        AscendC::LocalTensor<float> stWtUb[3] = {
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, 78848U, kRBatchRows * k),
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, 81920U, kRBatchRows * k),
            AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, 84992U, kRBatchRows * k)};
        AscendC::LocalTensor<int32_t> stRowUb[3] = {
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 88064U, kRBatchRows),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 88576U, kRBatchRows),
            AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECOUT, 89088U, kRBatchRows)};
        __ubuf__ const uint64_t* bIds64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchIdsUb.GetPhyAddr());
        __ubuf__ const uint64_t* bWts64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtsUb.GetPhyAddr());
        __ubuf__ uint64_t* stInv64[3] = {
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stInvUb[2].GetPhyAddr())};
        __ubuf__ uint64_t* stWt64[3] = {
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint64_t*>(stWtUb[2].GetPhyAddr())};
        __ubuf__ int32_t* stRowPtr[3] = {
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[0].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[1].GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(stRowUb[2].GetPhyAddr())};

        uint32_t gmCurB[3] = {myRowStart, myRowStart + myEarly1Count_, myRowStart + myEarly1Count_ + myEarly2Count_};
        AscendC::DataCopyPadExtParams<float> kFltPad{false, 0, 0, 0.0F};

        // Co-resident SharedActQ in UB[131072..221184) overlapped with InitRouting Step 3 MTE3 scatter!
        // Enabled when numShChunks >= 4 (Chunk 0 = 16 rbs arrives at t~75us on 32K/8K during InitRouting Step 3!).
        constexpr uint32_t kShUbBase = 131072U;
        const bool enableInterleaveSh =
            (numShChunks >= 4U) && (SI <= 2048U) && ((SI & 255U) == 0U) && (myRows >= 512U);
        const uint32_t totalRBatches = CeilDivU32(myRows, kRBatchRows);
        const uint32_t shStartBatch = totalRBatches / 2U;
        uint32_t nextShChunk = 0U;
        bool shActive = false;
        uint32_t shCurRow = 0U;
        uint32_t shEndRow = 0U;
        uint32_t shIter = 0U;

        const uint32_t fullStride = 2U * SI;
        const uint32_t scaleColsSI = ScaleColsForDim(SI);
        const uint32_t shSubStep = 4U;
        AscendC::GlobalTensor<bfloat16_t> shSrcGm;
        shSrcGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offSharedGmm1Out)));
        shSrcGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> shDstData;
        shDstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActFp8)));
        shDstData.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<int8_t> shDstScale;
        shDstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WsPtr(t_.offSharedActScale)));
        shDstScale.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::LocalTensor<bfloat16_t> shInUb0(AscendC::TPosition::VECIN, kShUbBase + 0U, shSubStep * fullStride);
        AscendC::LocalTensor<bfloat16_t> shInUb1(AscendC::TPosition::VECIN, kShUbBase + 24576U, shSubStep * fullStride);
        AscendC::LocalTensor<bfloat16_t> shActUb(AscendC::TPosition::VECCALC, kShUbBase + 49152U, shSubStep * SI);
        AscendC::LocalTensor<int8_t> shQUb0(AscendC::TPosition::VECOUT, kShUbBase + 65536U, shSubStep * SI);
        AscendC::LocalTensor<int8_t> shQUb1(AscendC::TPosition::VECOUT, kShUbBase + 73728U, shSubStep * SI);
        AscendC::LocalTensor<int8_t> shSUb0(AscendC::TPosition::VECOUT, kShUbBase + 81920U, shSubStep * scaleColsSI);
        AscendC::LocalTensor<int8_t> shSUb1(AscendC::TPosition::VECOUT, kShUbBase + 83968U, shSubStep * scaleColsSI);
        AscendC::LocalTensor<uint16_t> shMaxExp(AscendC::TPosition::VECCALC, kShUbBase + 86016U,
                                                shSubStep * scaleColsSI);
        AscendC::LocalTensor<uint16_t> shRecip(AscendC::TPosition::VECCALC, kShUbBase + 88064U,
                                               shSubStep * scaleColsSI);

        uint32_t rBatchIdx = 0U;
        for (uint32_t rBase = myRowStart; rBase < myRowEnd; rBase += kRBatchRows, ++rBatchIdx) {
            // Once Chunk 0 (~25%) has arrived, interleave SharedActQ in UB with InitRouting MTE3 scatter!
            if (enableInterleaveSh && !shActive && rBatchIdx == shStartBatch) {
                AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagShGmm1RbReady);
                uint32_t rbStart = 0U, rbCnt = 0U;
                GetSharedChunkSlice(0U, numShChunks, rbEnds, BM, totalSharedRows, rbStart, rbCnt);
                nextShChunk = 1U;
                if (rbCnt > 0U) {
                    shCurRow = rbStart;
                    shEndRow = rbStart + rbCnt;
                    shActive = true;
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
                }
            }

            const uint32_t cntR = (rBase + kRBatchRows <= myRowEnd) ? kRBatchRows : (myRowEnd - rBase);
            const uint32_t elems = cntR * k;
            AscendC::DataCopyExtParams bParams{1, static_cast<uint32_t>(elems * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(batchIdsUb, topkIdsGlobal[static_cast<uint64_t>(rBase) * k], bParams, kPadZero);
            AscendC::DataCopyPad(batchWtsUb, topkWtsGlobal[static_cast<uint64_t>(rBase) * k], bParams, kFltPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(4);

            uint32_t bCnt[3] = {0U, 0U, 0U};

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

            const uint32_t sUbRowStride = padScale8 ? 32U : scaleColsD;
            const AscendC::DataCopyExtParams sc8Params{1, scaleColsD, 0, 0, 0};

            uint32_t bIter = 0U;
            for (uint32_t i = 0U; i < cntR; i += qBatchRows, ++bIter) {
                const uint32_t curRows = (i + qBatchRows <= cntR) ? qBatchRows : (cntR - i);
                const uint32_t curElems = curRows * D;
                const uint32_t p = bIter & 1U;
                auto& inUb = (p == 0U) ? inUb0 : inUb1;
                auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                auto& sOutUb = (p == 0U) ? sOutUb0 : sOutUb1;

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::DataCopy(inUb, xGlobal[static_cast<uint64_t>(rBase + i) * D], curElems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(p);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(
                    reinterpret_cast<__ubuf__ bfloat16_t*>(inUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ int8_t*>(padScale8 ? sRawUb.GetPhyAddr() : sOutUb.GetPhyAddr()),
                    curElems);
                if (padScale8) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::LocalTensor<uint32_t> sRawU32(AscendC::TPosition::VECCALC, 58368U, curRows * 2U);
                    AscendC::LocalTensor<uint32_t> sPadU32(AscendC::TPosition::VECOUT, (p == 0U) ? 40960U : 45056U,
                                                           curRows * 8U);
                    AscendC::Gather(sPadU32, sRawU32, padIdxUb, 0U, curRows * 8U);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(p);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                for (uint32_t j = 0U; j < curRows; ++j) {
                    const uint32_t tokIdx = i + j;
                    const uint32_t pairBase = tokIdx * 3U;
                    const uint32_t qOff = j * qRowBytes;
                    const uint32_t sOff = j * sUbRowStride;

                    const uint64_t id01 = bIds64[pairBase + 0U];
                    const uint64_t id23 = bIds64[pairBase + 1U];
                    const uint64_t id45 = bIds64[pairBase + 2U];
                    const int32_t es[6] = {
                        static_cast<int32_t>(id01 & 0xFFFFFFFFULL), static_cast<int32_t>(id01 >> 32U),
                        static_cast<int32_t>(id23 & 0xFFFFFFFFULL), static_cast<int32_t>(id23 >> 32U),
                        static_cast<int32_t>(id45 & 0xFFFFFFFFULL), static_cast<int32_t>(id45 >> 32U)};
                    int32_t ps[6];
                    int32_t mx = -1;
                    for (uint32_t s = 0U; s < 6U; ++s) {
                        const int32_t eid = es[s];
                        int32_t pRow = -1;
                        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                            pRow = useLocalStack ? (localOffStack[eid]++) : (myOffPtr[eid]++);
                            if (eid > mx) mx = eid;
                        }
                        ps[s] = pRow;
                        if (pRow >= 0) {
                            const uint64_t pU = static_cast<uint64_t>(pRow);
                            AscendC::DataCopy(routedXDataGm[pU * qRowBytes], qOutUb[qOff], qRowBytes);
                            if (fastDataCopyS) {
                                AscendC::DataCopy(routedXScaleGm[pU * scaleColsD], sOutUb[sOff], scaleColsD);
                            } else {
                                AscendC::DataCopyPad(routedXScaleGm[pU * scaleColsD], sOutUb[sOff], sc8Params);
                            }
                        }
                    }

                    const uint32_t bId =
                        (mx < static_cast<int32_t>(eReady1)) ? 0U : ((mx < static_cast<int32_t>(eReady2)) ? 1U : 2U);
                    const uint32_t dstL = bCnt[bId]++;
                    stInv64[bId][dstL * 3U + 0U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[0])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[1])) << 32U);
                    stInv64[bId][dstL * 3U + 1U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[2])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[3])) << 32U);
                    stInv64[bId][dstL * 3U + 2U] =
                        static_cast<uint64_t>(static_cast<uint32_t>(ps[4])) |
                        (static_cast<uint64_t>(static_cast<uint32_t>(ps[5])) << 32U);
                    stWt64[bId][dstL * 3U + 0U] = bWts64[pairBase + 0U];
                    stWt64[bId][dstL * 3U + 1U] = bWts64[pairBase + 1U];
                    stWt64[bId][dstL * 3U + 2U] = bWts64[pairBase + 2U];
                    stRowPtr[bId][dstL] = static_cast<int32_t>(rBase + tokIdx);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);

                // Overlap 4 rows of SharedActQ (VEC + MTE2 on events 2,3) while InitRouting MTE3 scatter drains!
                if (shActive && shCurRow < shEndRow) {
                    StepCoResidentShAct(shCurRow, shEndRow, shIter, shSubStep, SI, fullStride, scaleColsSI, shSrcGm,
                                        shDstData, shDstScale, shInUb0, shInUb1, shActUb, shQUb0, shQUb1, shSUb0,
                                        shSUb1, shMaxExp, shRecip);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(4);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(4);
            for (uint32_t bId = 0U; bId < 3U; ++bId) {
                const uint32_t cb = bCnt[bId];
                if (cb > 0U) {
                    AscendC::DataCopyExtParams invP{1, static_cast<uint32_t>(cb * 6U * sizeof(int32_t)), 0, 0, 0};
                    AscendC::DataCopyExtParams rowP{1, static_cast<uint32_t>(cb * sizeof(int32_t)), 0, 0, 0};
                    AscendC::DataCopyPad(invMapGlobal[static_cast<uint64_t>(gmCurB[bId]) * 6U], stInvUb[bId], invP);
                    AscendC::DataCopyPad(orderedWtsGlobal[static_cast<uint64_t>(gmCurB[bId]) * 6U], stWtUb[bId], invP);
                    AscendC::DataCopyPad(orderedRowGlobal[gmCurB[bId]], stRowUb[bId], rowP);
                    gmCurB[bId] += cb;
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(4);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(4);
        }

        // Drain any remaining rows of co-resident rb 0 before exiting InitRouting
        if (shActive) {
            while (shCurRow < shEndRow) {
                StepCoResidentShAct(shCurRow, shEndRow, shIter, shSubStep, SI, fullStride, scaleColsSI, shSrcGm,
                                    shDstData, shDstScale, shInUb0, shInUb1, shActUb, shQUb0, shQUb1, shSUb0, shSUb1,
                                    shMaxExp, shRecip);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
        }

        MarkAiv(2U);

        // Finish all remaining SharedGMM1 chunks BEFORE releasing AIC into Stage 2 (prevents UB[128..192KB) race
        // with Stage 2's 3rd L0C->UB slot on small !useSharedUb shapes like shM < 32!)
        for (uint32_t c = nextShChunk; c < numShChunks; ++c) {
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagShGmm1RbReady);
            uint32_t cStart = 0U, cCnt = 0U;
            GetSharedChunkSlice(c, numShChunks, rbEnds, BM, totalSharedRows, cStart, cCnt);
            if (cCnt > 0U) {
                ProcessSharedActQuantRangeAtUb(cStart, cCnt, kShUbBase);
            }
        }

        // Single all-AIV sync guarantees BOTH InitRouting & SharedActQ finished and UB[0..256KB) is 100% free!
        SyncAllAivOnly();
        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagBarrierAivToAic);
        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagBarrierAivToAic);
    }

    // -------------------------------------------------------------------------
    // AIC: Persistent Routed FFN (L0C->UB) with L1A-resident GMM1 (skips 18/20 X MTE2 loads/wave!)
    //      + 4-deep L1B prefetch + ZERO per-wave pipeline drains!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunRoutedFfnCubeRangeUbPipelined(bool enableEarlyUnp, uint32_t eReady1, uint32_t eChk1,
                                                            bool hasChk2, uint32_t eReady2, uint32_t eChk2)
    {
        RoutedGmm1UbMatmul mm;
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t D = t_.headDim;
        const uint32_t I = t_.expertInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t wUb = kUbTileN;
        const uint32_t g1Slices = CeilDivU32(I, wUb);
        const uint32_t g2NTiles = CeilDivU32(D, wUb);
        const uint32_t scaleColsD = ScaleColsForDim(D);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t w1ExpertBytes = static_cast<uint64_t>(2U) * I * (D / 2ULL);
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(2U) * I * scaleColsD;
        const uint64_t w2ExpertBytes = static_cast<uint64_t>(D) * (I / 2ULL);
        const uint64_t w2ScaleExpertBytes = static_cast<uint64_t>(D) * scaleColsI;

        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        uint32_t waveIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localWaveIdx = 0U;

        bool hasPendingGmm2 = false;
        uint32_t prevE = 0U;
        uint32_t prevRows = 0U;
        uint32_t prevGlobalRowStart = 0U;
        uint32_t prevBs = 0U;

        const bool profDetail = ((t_.uRows == 100U || t_.uRows == 106U) && aicId_ == 0U);
        const bool splitGmm2 = (t_.slotB >= 2U) && (g2NTiles == 2U) && (g1Slices >= 8U);
        uint64_t accGmm1Cyc = 0ULL;
        uint64_t accGmm2Cyc = 0ULL;

        for (uint32_t e = 0U; e < E; ++e) {
            if ((enableEarlyUnp && e == eChk1) || (hasChk2 && e == eChk2)) {
                const uint32_t readyBound = (e == eChk1) ? eReady1 : eReady2;
                if (hasPendingGmm2 && prevE < readyBound) {
                    uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                    mm.RestoreStatus();
                    RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, wUb, I, D,
                                      w2ExpertBytes, w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride,
                                      slotBCoreScaleBytes, slotBScaleStride);
                    if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
                    hasPendingGmm2 = false;
                }
                SyncAllAicOnly();
                AicNotifyPairedAivs<PIPE_FIX>(kFlagBarrierAicToAiv);
            }

            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows; tileOff += BM) {
                const bool mine = (waveIdx % t_.blockDim) == aicId_;
                ++waveIdx;
                if (!mine) continue;

                const uint32_t rows = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t globalRowStart = eStart + tileOff;
                const uint32_t bs = localWaveIdx % t_.slotB;
                ++localWaveIdx;

                const bool interleavePrevGmm2 = splitGmm2 && hasPendingGmm2;
                uint64_t t1 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                // Persistent L1A-resident 256x128 GMM1 + symmetric interleaved GMM2 (n=0 after s=2, n=1 after s=7):
                // Eliminates BOTH AIC SlotAFree stalls (during s=0..9) AND AIV idle gaps (during 4.1us GMM2 lump)!
                for (uint32_t s = 0U; s < g1Slices; ++s) {
                    const uint32_t colStart = s * wUb;
                    const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
                    const uint32_t as = sliceCounter & 1U;
                    if (sliceCounter >= kUbSlots) {
                        AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
                    }
                    ++sliceCounter;

                    const AscendC::CacheMode xMode =
                        (s + 2U >= g1Slices) ? AscendC::CacheMode::CACHE_MODE_LAST
                                             : AscendC::CacheMode::CACHE_MODE_NORMAL;
                    const uint32_t gateUbOff = as * kUbSlotBytes;
                    const uint32_t upUbOff = gateUbOff + kUbGateToUpBytes;
                    mm.template ComputeTileToUb<half>(
                        WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                        routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                        gateUbOff, rows, colW, D, 2U * I, wUb, globalRowStart, colStart, xMode);
                    mm.template ComputeTileToUb<half>(
                        WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale),
                        routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                        upUbOff, rows, colW, D, 2U * I, wUb, globalRowStart, I + colStart, xMode);
                    AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + as);

                    if (interleavePrevGmm2 && (s == 2U || s == 7U)) {
                        uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                        if (profDetail) accGmm1Cyc += (t2 - t1);
                        GM_ADDR slotBDataPtr =
                            WsPtr(t_.offSlotBActFp4) + prevBs * slotBDataStride + aicId_ * slotBCoreDataBytes;
                        GM_ADDR slotBScalePtr =
                            WsPtr(t_.offSlotBActScale) + prevBs * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                        if (s == 2U) {
                            AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevBs);
                            mm.RestoreStatus();
                            mm.ComputeTile(slotBDataPtr, slotBScalePtr, routedW2Gm_ + prevE * w2ExpertBytes,
                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16),
                                           prevRows, wUb, I, D, D, 0U, 0U, prevGlobalRowStart, 0U,
                                           AscendC::CacheMode::CACHE_MODE_NORMAL,
                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                        } else {
                            mm.RestoreStatus();
                            mm.ComputeTile(slotBDataPtr, slotBScalePtr, routedW2Gm_ + prevE * w2ExpertBytes,
                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16),
                                           prevRows, D - wUb, I, D, D, 0U, wUb, prevGlobalRowStart, wUb,
                                           AscendC::CacheMode::CACHE_MODE_LAST,
                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                            AicNotifyPairedAivs<PIPE_MTE2>(kFlagSlotBFreeBase + prevBs);
                        }
                        mm.RestoreStatus();
                        if (profDetail) {
                            t1 = AscendC::GetSystemCycle();
                            accGmm2Cyc += (t1 - t2);
                        }
                    }
                }
                if (profDetail) accGmm1Cyc += (AscendC::GetSystemCycle() - t1);

                uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                if (!interleavePrevGmm2 && hasPendingGmm2 && t_.slotB >= 2U) {
                    mm.RestoreStatus();
                    RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, wUb, I, D,
                                      w2ExpertBytes, w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride,
                                      slotBCoreScaleBytes, slotBScaleStride);
                }
                if (t_.slotB >= 2U) {
                    hasPendingGmm2 = true;
                    prevE = e;
                    prevRows = rows;
                    prevGlobalRowStart = globalRowStart;
                    prevBs = bs;
                } else {
                    mm.RestoreStatus();
                    RunRoutedGmm2Wave(mm, e, rows, globalRowStart, bs, g2NTiles, wUb, I, D, w2ExpertBytes,
                                      w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                                      slotBScaleStride);
                }
                if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
            }
        }

        if (hasPendingGmm2) {
            uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
            mm.RestoreStatus();
            RunRoutedGmm2Wave(mm, prevE, prevRows, prevGlobalRowStart, prevBs, g2NTiles, wUb, I, D, w2ExpertBytes,
                              w2ScaleExpertBytes, slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                              slotBScaleStride);
            if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
        }

        const uint32_t trailingA = (sliceCounter < kUbSlots) ? sliceCounter : kUbSlots;
        for (uint32_t i = 0U; i < trailingA; ++i) {
            const uint32_t as = (sliceCounter - trailingA + i) & 1U;
            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
        }
        if (profDetail) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            prof[40U] = accGmm1Cyc;
            prof[41U] = accGmm2Cyc;
            prof[42U] = localWaveIdx;
        }
    }

    // -------------------------------------------------------------------------
    // AIC: Wave-Pair L1A+L1B-Resident Routed FFN (MhMoeRoutedWavePairMatmul)
    //      - Pins X+XScale for 2 waves (w0,w1) in disjoint L1[0..68KB) across ALL 10 slices & interleaved GMM2!
    //      - Reuses W1+W1Scale 2x across (w0,w1) -> 2.8x less GMM1 MTE2!
    //      - Interleaves 4 GMM2(256x128) tiles at s=1,3,5,7 (or 2 at s=2,7 for single-wave) -> 0us bubbles!
    // -------------------------------------------------------------------------
    __aicore__ inline void FlushPendingWavePairGmm2(
        MhMoeRoutedWavePairMatmul& mm, bool prevIsPair, uint32_t prevE, uint32_t prevRows0, uint32_t prevRowStart0,
        uint32_t prevRows1, uint32_t prevRowStart1, uint32_t prevPairSlot, uint32_t wUb, uint32_t I, uint32_t D,
        uint64_t w2ExpertBytes, uint64_t w2ScaleExpertBytes, uint64_t slotBCoreDataBytes, uint64_t slotBDataStride,
        uint64_t slotBCoreScaleBytes, uint64_t slotBScaleStride)
    {
        AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevPairSlot);
        if (t_.uRows != 107U) {
            const uint32_t bs0 = prevPairSlot * 2U;
            GM_ADDR sB0Data = WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
            GM_ADDR sB0Scale = WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
            mm.ComputeGmm2TileToGm(sB0Data, sB0Scale, routedW2Gm_ + prevE * w2ExpertBytes,
                                   routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16), prevRows0,
                                   wUb, I, D, D, 0U, prevRowStart0, 0U, false, AscendC::CacheMode::CACHE_MODE_NORMAL,
                                   AscendC::CacheMode::CACHE_MODE_DISABLE);
            mm.ComputeGmm2TileToGm(sB0Data, sB0Scale, routedW2Gm_ + prevE * w2ExpertBytes,
                                   routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16), prevRows0,
                                   D - wUb, I, D, D, wUb, prevRowStart0, wUb, false, AscendC::CacheMode::CACHE_MODE_LAST,
                                   AscendC::CacheMode::CACHE_MODE_DISABLE);
            if (prevIsPair) {
                const uint32_t bs1 = bs0 + 1U;
                GM_ADDR sB1Data = WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                GM_ADDR sB1Scale = WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                mm.ComputeGmm2TileToGm(sB1Data, sB1Scale, routedW2Gm_ + prevE * w2ExpertBytes,
                                       routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16),
                                       prevRows1, wUb, I, D, D, 0U, prevRowStart1, 0U, false,
                                       AscendC::CacheMode::CACHE_MODE_NORMAL, AscendC::CacheMode::CACHE_MODE_DISABLE);
                mm.ComputeGmm2TileToGm(sB1Data, sB1Scale, routedW2Gm_ + prevE * w2ExpertBytes,
                                       routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, WsPtr(t_.offRoutedOutBf16),
                                       prevRows1, D - wUb, I, D, D, wUb, prevRowStart1, wUb, false,
                                       AscendC::CacheMode::CACHE_MODE_LAST, AscendC::CacheMode::CACHE_MODE_DISABLE);
            }
        }
        AicNotifyPairedAivs<PIPE_MTE2>(kFlagSlotBFreeBase + prevPairSlot);
    }

    __aicore__ inline void RunRoutedFfnCubeRangeWavePair(bool enableEarlyUnp, uint32_t eReady1, uint32_t eChk1,
                                                         bool hasChk2, uint32_t eReady2, uint32_t eChk2)
    {
        MhMoeRoutedWavePairMatmul mm;
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t D = 256U;
        const uint32_t I = t_.expertInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t wUb = kUbTileN;
        const uint32_t g1Slices = CeilDivU32(I, wUb);
        const uint32_t scaleColsD = ScaleColsForDim(D);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t w1ExpertBytes = static_cast<uint64_t>(2U) * I * (D / 2ULL);
        const uint64_t w1ScaleExpertBytes = static_cast<uint64_t>(2U) * I * scaleColsD;
        const uint64_t w2ExpertBytes = static_cast<uint64_t>(D) * (I / 2ULL);
        const uint64_t w2ScaleExpertBytes = static_cast<uint64_t>(D) * scaleColsI;

        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        uint32_t pairIdx = 0U;
        uint32_t singleIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localTaskIdx = 0U;
        uint32_t localWaveCnt = 0U;

        bool hasPending = false;
        bool prevIsPair = false;
        uint32_t prevE = 0U, prevRows0 = 0U, prevRowStart0 = 0U, prevRows1 = 0U, prevRowStart1 = 0U, prevPairSlot = 0U;

        const bool profDetail = ((t_.uRows == 100U || t_.uRows == 106U) && aicId_ == 0U);
        const bool canInterleaveGmm2 = (g1Slices >= 8U);
        uint64_t accGmm1Cyc = 0ULL;
        uint64_t accGmm2Cyc = 0ULL;

        for (uint32_t e = 0U; e < E; ++e) {
            if ((enableEarlyUnp && e == eChk1) || (hasChk2 && e == eChk2)) {
                const uint32_t readyBound = (e == eChk1) ? eReady1 : eReady2;
                if (hasPending && prevE < readyBound) {
                    uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                    FlushPendingWavePairGmm2(mm, prevIsPair, prevE, prevRows0, prevRowStart0, prevRows1, prevRowStart1,
                                             prevPairSlot, wUb, I, D, w2ExpertBytes, w2ScaleExpertBytes,
                                             slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                                             slotBScaleStride);
                    if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
                    hasPending = false;
                }
                SyncAllAicOnly();
                AicNotifyPairedAivs<PIPE_FIX>(kFlagBarrierAicToAiv);
            }

            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows;) {
                const bool isPair = (tileOff + BM < eRows);
                const bool mine =
                    isPair ? ((pairIdx++ % t_.blockDim) == aicId_) : ((singleIdx++ % t_.blockDim) == aicId_);
                const uint32_t rows0 = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t rowStart0 = eStart + tileOff;
                const uint32_t rows1 = isPair ? ((tileOff + 2U * BM <= eRows) ? BM : (eRows - tileOff - BM)) : 0U;
                const uint32_t rowStart1 = eStart + tileOff + BM;
                tileOff += isPair ? (2U * BM) : BM;
                if (!mine) continue;

                const uint32_t pairSlot = localTaskIdx & 1U;
                ++localTaskIdx;
                localWaveCnt += isPair ? 2U : 1U;

                // Evenly spaced 256x128 double-buffered L0C GMM2:
                //   - g1Slices >= 10 (I=1280): s=2,4,7,9 (cyclic gaps 3,2,3,2 -> eliminates s=8,9,0,1 burst stall!)
                //   - g1Slices == 8  (I=1024): s=1,3,5,7 (cyclic gaps 2,2,2,2!)
                //   - !prevIsPair:             s=4,9 (or s=2,7 for g1Slices<10)
                const uint32_t g2s0 = (g1Slices >= 10U) ? 2U : 1U;
                const uint32_t g2s1 = (g1Slices >= 10U) ? 4U : 3U;
                const uint32_t g2s2 = (g1Slices >= 10U) ? 7U : 5U;
                const uint32_t g2s3 = (g1Slices >= 10U) ? 9U : 7U;
                const uint32_t sg2s0 = (g1Slices >= 10U) ? 4U : 2U;
                const uint32_t sg2s1 = (g1Slices >= 10U) ? 9U : 7U;
                const bool interleavePrev = canInterleaveGmm2 && hasPending && (isPair || !prevIsPair);
                uint32_t lastLoadL0AS = 0U;
                for (uint32_t ss = 1U; ss < g1Slices; ++ss) {
                    const bool prevHadGmm2 =
                        interleavePrev &&
                        ((prevIsPair && (ss - 1U == g2s0 || ss - 1U == g2s1 || ss - 1U == g2s2 || ss - 1U == g2s3)) ||
                         (!prevIsPair && (ss - 1U == sg2s0 || ss - 1U == sg2s1)));
                    if (prevHadGmm2) lastLoadL0AS = ss;
                }

                uint64_t t1 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                // Async prefetch X+XScale for w0 (and w1) + slice 0 W1_gate/W1_up BEFORE s=0!
                if (t_.uRows != 107U && g1Slices > 0U) {
                    const uint32_t colW0 = (wUb <= I) ? wUb : I;
                    mm.PrefetchGmm1A(WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale), rows0, rowStart0, 0U,
                                     AscendC::CacheMode::CACHE_MODE_LAST);
                    if (isPair) {
                        mm.PrefetchGmm1A(WsPtr(t_.offRoutedXFp4), WsPtr(t_.offRoutedXScale), rows1, rowStart1, 1U,
                                         AscendC::CacheMode::CACHE_MODE_LAST);
                    }
                    mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes, colW0,
                                     2U * I, 0U, 0U, AscendC::CacheMode::CACHE_MODE_NORMAL);
                    mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes, colW0,
                                     2U * I, I, 1U, AscendC::CacheMode::CACHE_MODE_NORMAL);
                }

                constexpr uint32_t kWpUbSlots = 3U;
                for (uint32_t s = 0U; s < g1Slices; ++s) {
                    const uint32_t colStart = s * wUb;
                    const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
                    const uint32_t bG = (s & 1U) * 2U;
                    const uint32_t bU = bG + 1U;
                    const bool gmm2After =
                        interleavePrev &&
                        ((prevIsPair && (s == g2s0 || s == g2s1 || s == g2s2 || s == g2s3)) ||
                         (!prevIsPair && (s == sg2s0 || s == sg2s1)));
                    const bool gmm2Before =
                        (s > 0U) && interleavePrev &&
                        ((prevIsPair && (s - 1U == g2s0 || s - 1U == g2s1 || s - 1U == g2s2 || s - 1U == g2s3)) ||
                         (!prevIsPair && (s - 1U == sg2s0 || s - 1U == sg2s1)));
                    const bool loadL0A = (s == 0U) || gmm2Before;
                    const bool waitL1A = (s == 0U);
                    const bool releaseL1A = loadL0A && (s == lastLoadL0AS);
                    const bool releaseL0A = (s + 1U == g1Slices) || gmm2After;

                    // Prefetch slice s+1 W1_gate/W1_up into alternate g1L1B slots while s computes (when no GMM2 after s)
                    if (t_.uRows != 107U && (s + 1U < g1Slices) && !gmm2After) {
                        const uint32_t nextColStart = (s + 1U) * wUb;
                        const uint32_t nextColW = (nextColStart + wUb <= I) ? wUb : (I - nextColStart);
                        const uint32_t nbG = ((s + 1U) & 1U) * 2U;
                        mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                         nextColW, 2U * I, nextColStart, nbG, AscendC::CacheMode::CACHE_MODE_NORMAL);
                        mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                         nextColW, 2U * I, I + nextColStart, nbG + 1U,
                                         AscendC::CacheMode::CACHE_MODE_NORMAL);
                    }

                    // Wave 0 (releases g1L1B[bG/bU] immediately after CopyL1ToL0B -> ALL MTE2 events 2..5 free!)
                    const uint32_t as0 = sliceCounter % kWpUbSlots;
                    if (sliceCounter >= kWpUbSlots) {
                        AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as0);
                    }
                    ++sliceCounter;
                    const uint32_t gateUb0 = as0 * kUbSlotBytes;
                    const uint32_t upUb0 = gateUb0 + kUbGateToUpBytes;
                    if (t_.uRows != 107U) {
                        mm.ComputeGmm1TileToUbPinned(gateUb0, rows0, colW, wUb, 0U, loadL0A, waitL1A, releaseL1A, false,
                                                     bG, true, true, true, !isPair);
                        mm.ComputeGmm1TileToUbPinned(upUb0, rows0, colW, wUb, 0U, false, false, false, releaseL0A, bU,
                                                     true, true, true, !isPair);
                    }
                    AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + as0);

                    // Preload GMM2 kL1Idx=0 on PIPE_MTE2 in parallel with w1_gate/w1_up Mmad -> ZERO GMM2 cold start!
                    bool gmm2K0Preloaded = false;
                    if (gmm2After && isPair) {
                        const uint32_t bs0 = prevPairSlot * 2U;
                        const uint32_t bs1 = bs0 + 1U;
                        if (prevIsPair) {
                            if (s == g2s0) {
                                AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevPairSlot);
                                if (t_.uRows != 107U) {
                                    GM_ADDR sB0D =
                                        WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                    GM_ADDR sB0S = WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride +
                                                   aicId_ * slotBCoreScaleBytes;
                                    mm.PrefetchGmm2K0(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                      routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows0, wUb, I,
                                                      D, 0U, AscendC::CacheMode::CACHE_MODE_NORMAL);
                                    gmm2K0Preloaded = true;
                                }
                            } else if (s == g2s1 && t_.uRows != 107U) {
                                GM_ADDR sB0D =
                                    WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                GM_ADDR sB0S =
                                    WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                                mm.PrefetchGmm2K0(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                  routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows0, D - wUb, I,
                                                  D, wUb, AscendC::CacheMode::CACHE_MODE_LAST);
                                gmm2K0Preloaded = true;
                            } else if (s == g2s2 && t_.uRows != 107U) {
                                GM_ADDR sB1D =
                                    WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                GM_ADDR sB1S =
                                    WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                                mm.PrefetchGmm2K0(sB1D, sB1S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                  routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows1, wUb, I, D,
                                                  0U, AscendC::CacheMode::CACHE_MODE_NORMAL);
                                gmm2K0Preloaded = true;
                            } else if (s == g2s3 && t_.uRows != 107U) {
                                GM_ADDR sB1D =
                                    WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                GM_ADDR sB1S =
                                    WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                                mm.PrefetchGmm2K0(sB1D, sB1S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                  routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows1, D - wUb, I,
                                                  D, wUb, AscendC::CacheMode::CACHE_MODE_LAST);
                                gmm2K0Preloaded = true;
                            }
                        } else {
                            GM_ADDR sB0D =
                                WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                            GM_ADDR sB0S =
                                WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                            if (s == sg2s0) {
                                AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevPairSlot);
                                if (t_.uRows != 107U) {
                                    mm.PrefetchGmm2K0(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                      routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows0, wUb, I,
                                                      D, 0U, AscendC::CacheMode::CACHE_MODE_NORMAL);
                                    gmm2K0Preloaded = true;
                                }
                            } else if (t_.uRows != 107U) {
                                mm.PrefetchGmm2K0(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                  routedW2ScaleGm_ + prevE * w2ScaleExpertBytes, prevRows0, D - wUb, I,
                                                  D, wUb, AscendC::CacheMode::CACHE_MODE_LAST);
                                gmm2K0Preloaded = true;
                            }
                        }
                    }

                    // Wave 1 (L0A[1] pinned; ZERO CopyL1ToL0B & ZERO MTE2 — overlaps PrefetchGmm2K0!)
                    if (isPair) {
                        const uint32_t as1 = sliceCounter % kWpUbSlots;
                        if (sliceCounter >= kWpUbSlots) {
                            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as1);
                        }
                        ++sliceCounter;
                        const uint32_t gateUb1 = as1 * kUbSlotBytes;
                        const uint32_t upUb1 = gateUb1 + kUbGateToUpBytes;
                        if (t_.uRows != 107U) {
                            mm.ComputeGmm1TileToUbPinned(gateUb1, rows1, colW, wUb, 1U, loadL0A, waitL1A, releaseL1A,
                                                         false, bG, false, false, false, true);
                            mm.ComputeGmm1TileToUbPinned(upUb1, rows1, colW, wUb, 1U, false, false, false, releaseL0A,
                                                         bU, false, false, false, true);
                        }
                        AicNotifyPairedAivs<PIPE_FIX>(kFlagGmm1ReadyBase + as1);
                    }

                    // Interleaved 256x128 double-buffered L0C GMM2 in disjoint L1[136..352KB)!
                    if (gmm2After) {
                        const uint32_t bs0 = prevPairSlot * 2U;
                        const uint32_t bs1 = bs0 + 1U;
                        uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                        if (profDetail) accGmm1Cyc += (t2 - t1);
                        if (prevIsPair) {
                            if (s == g2s0) {
                                if (!isPair) AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevPairSlot);
                                if (t_.uRows != 107U) {
                                    GM_ADDR sB0D =
                                        WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                    GM_ADDR sB0S = WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride +
                                                   aicId_ * slotBCoreScaleBytes;
                                    mm.ComputeGmm2TileToGm(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows0, wUb, I, D, D, 0U,
                                                           prevRowStart0, 0U, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_NORMAL,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                            } else if (s == g2s1) {
                                if (t_.uRows != 107U) {
                                    GM_ADDR sB0D =
                                        WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                    GM_ADDR sB0S = WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride +
                                                   aicId_ * slotBCoreScaleBytes;
                                    mm.ComputeGmm2TileToGm(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows0, D - wUb, I, D, D, wUb,
                                                           prevRowStart0, wUb, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_LAST,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                            } else if (s == g2s2) {
                                if (t_.uRows != 107U) {
                                    GM_ADDR sB1D =
                                        WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                    GM_ADDR sB1S = WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride +
                                                   aicId_ * slotBCoreScaleBytes;
                                    mm.ComputeGmm2TileToGm(sB1D, sB1S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows1, wUb, I, D, D, 0U,
                                                           prevRowStart1, 0U, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_NORMAL,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                            } else {
                                if (t_.uRows != 107U) {
                                    GM_ADDR sB1D =
                                        WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                                    GM_ADDR sB1S = WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride +
                                                   aicId_ * slotBCoreScaleBytes;
                                    mm.ComputeGmm2TileToGm(sB1D, sB1S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows1, D - wUb, I, D, D, wUb,
                                                           prevRowStart1, wUb, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_LAST,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                                AicNotifyPairedAivs<PIPE_MTE2>(kFlagSlotBFreeBase + prevPairSlot);
                            }
                        } else {
                            GM_ADDR sB0D =
                                WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes;
                            GM_ADDR sB0S =
                                WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                            if (s == sg2s0) {
                                if (!isPair) AicWaitPairedAivs<PIPE_MTE2>(kFlagSlotBReadyBase + prevPairSlot);
                                if (t_.uRows != 107U) {
                                    mm.ComputeGmm2TileToGm(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows0, wUb, I, D, D, 0U,
                                                           prevRowStart0, 0U, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_NORMAL,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                            } else {
                                if (t_.uRows != 107U) {
                                    mm.ComputeGmm2TileToGm(sB0D, sB0S, routedW2Gm_ + prevE * w2ExpertBytes,
                                                           routedW2ScaleGm_ + prevE * w2ScaleExpertBytes,
                                                           WsPtr(t_.offRoutedOutBf16), prevRows0, D - wUb, I, D, D, wUb,
                                                           prevRowStart0, wUb, gmm2K0Preloaded,
                                                           AscendC::CacheMode::CACHE_MODE_LAST,
                                                           AscendC::CacheMode::CACHE_MODE_DISABLE);
                                }
                                AicNotifyPairedAivs<PIPE_MTE2>(kFlagSlotBFreeBase + prevPairSlot);
                            }
                        }
                        if (profDetail) {
                            t1 = AscendC::GetSystemCycle();
                            accGmm2Cyc += (t1 - t2);
                        }
                        // Immediately prefetch slice s+1 W1_gate/W1_up on PIPE_MTE2 (overlaps GMM2's final Mmad/Fixpipe!)
                        if (t_.uRows != 107U && (s + 1U < g1Slices)) {
                            const uint32_t nextColStart = (s + 1U) * wUb;
                            const uint32_t nextColW = (nextColStart + wUb <= I) ? wUb : (I - nextColStart);
                            const uint32_t nbG = ((s + 1U) & 1U) * 2U;
                            mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                             nextColW, 2U * I, nextColStart, nbG,
                                             AscendC::CacheMode::CACHE_MODE_NORMAL);
                            mm.PrefetchGmm1B(routedW1Gm_ + e * w1ExpertBytes, routedW1ScaleGm_ + e * w1ScaleExpertBytes,
                                             nextColW, 2U * I, I + nextColStart, nbG + 1U,
                                             AscendC::CacheMode::CACHE_MODE_NORMAL);
                        }
                    }
                }
                if (profDetail) accGmm1Cyc += (AscendC::GetSystemCycle() - t1);

                if (!interleavePrev && hasPending) {
                    uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
                    FlushPendingWavePairGmm2(mm, prevIsPair, prevE, prevRows0, prevRowStart0, prevRows1, prevRowStart1,
                                             prevPairSlot, wUb, I, D, w2ExpertBytes, w2ScaleExpertBytes,
                                             slotBCoreDataBytes, slotBDataStride, slotBCoreScaleBytes,
                                             slotBScaleStride);
                    if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
                }
                hasPending = true;
                prevIsPair = isPair;
                prevE = e;
                prevRows0 = rows0;
                prevRowStart0 = rowStart0;
                prevRows1 = rows1;
                prevRowStart1 = rowStart1;
                prevPairSlot = pairSlot;
            }
        }

        if (hasPending) {
            uint64_t t2 = profDetail ? AscendC::GetSystemCycle() : 0ULL;
            FlushPendingWavePairGmm2(mm, prevIsPair, prevE, prevRows0, prevRowStart0, prevRows1, prevRowStart1,
                                     prevPairSlot, wUb, I, D, w2ExpertBytes, w2ScaleExpertBytes, slotBCoreDataBytes,
                                     slotBDataStride, slotBCoreScaleBytes, slotBScaleStride);
            if (profDetail) accGmm2Cyc += (AscendC::GetSystemCycle() - t2);
        }

        constexpr uint32_t kWpUbSlotsDrain = 3U;
        const uint32_t trailingA = (sliceCounter < kWpUbSlotsDrain) ? sliceCounter : kWpUbSlotsDrain;
        for (uint32_t i = 0U; i < trailingA; ++i) {
            const uint32_t as = (sliceCounter - trailingA + i) % kWpUbSlotsDrain;
            AicWaitPairedAivs<PIPE_FIX>(kFlagSlotAFreeBase + as);
        }
        if (profDetail) {
            __gm__ uint64_t* prof = reinterpret_cast<__gm__ uint64_t*>(WsPtr(t_.offSyncFlags));
            prof[40U] = accGmm1Cyc;
            prof[41U] = accGmm2Cyc;
            prof[42U] = localWaveCnt;
        }
    }

    // -------------------------------------------------------------------------
    // AIV: Co-Resident Early Unpermute state inside UB[earlyBase .. earlyBase + 42KB)
    //      Exclusive PIPE_MTE2 (events 0..5) + PIPE_MTE3 (events 2,3) -> ZERO conflict with RoutedActQ!
    // -------------------------------------------------------------------------
    struct EarlyUnpCtx {
        static constexpr uint32_t kMaxDepth = 6U;
        static constexpr uint32_t kMetaBatch = 256U;
        uint32_t ubBase{0U};
        uint32_t depth{6U};
        uint32_t metaBatch{kMetaBatch};
        uint32_t D{256U};
        uint32_t cursor{0U};
        uint32_t prefetchCur{0U};
        uint32_t limit{0U};
        uint32_t cap{0U};
        uint32_t myRowEnd{0U};
        uint32_t metaBase{0U};
        uint32_t metaEnd{0U};
        uint32_t tokensPerSlice{2U};
        bool enabled{false};
        bool ringArmed{false};
        int32_t slotP[kMaxDepth][6];
        float slotW[kMaxDepth][6];
        int32_t slotRowId[kMaxDepth];
        AscendC::GlobalTensor<int32_t> invMapGlobal;
        AscendC::GlobalTensor<float> orderedWtsGlobal;
        AscendC::GlobalTensor<int32_t> orderedRowGlobal;
        AscendC::GlobalTensor<bfloat16_t> routedOutGm;
        AscendC::GlobalTensor<bfloat16_t> yOutGm;
        AscendC::LocalTensor<bfloat16_t> inRing[kMaxDepth];
        AscendC::LocalTensor<float> accUb;
        AscendC::LocalTensor<bfloat16_t> outRing[2];
        AscendC::LocalTensor<int32_t> batchInvUb;
        AscendC::LocalTensor<float> batchWtUb;
        AscendC::LocalTensor<int32_t> batchRowUb;

        __aicore__ inline void Init(uint32_t base, uint32_t headDim, uint32_t rowStart, uint32_t rowEnd,
                                    uint32_t earlyCap, GM_ADDR invGm, GM_ADDR ordWtsGm, GM_ADDR ordRowGm,
                                    GM_ADDR routedOutAddr, GM_ADDR yAddr)
        {
            ubBase = base;
            D = headDim;
            const bool ultraCompact = (base + 14592U > 262144U);
            const bool compactMode = !ultraCompact && (base + 41984U > 262144U);
            depth = ultraCompact ? 3U : (compactMode ? 3U : ((headDim <= 256U) ? 6U : 4U));
            metaBatch = ultraCompact ? 24U : (compactMode ? 64U : kMetaBatch);
            cursor = rowStart;
            prefetchCur = rowStart;
            limit = rowStart;
            cap = earlyCap;
            myRowEnd = rowEnd;
            metaBase = rowStart;
            metaEnd = rowStart;
            const uint32_t needBytes = ultraCompact ? 11488U : (compactMode ? 14592U : 41984U);
            enabled = ((!ultraCompact && !compactMode) || (headDim <= 256U)) && (base + needBytes <= 262144U) &&
                      (earlyCap > rowStart);
            ringArmed = false;
            if (!enabled) return;

            invMapGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(invGm));
            orderedWtsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ordWtsGm));
            orderedRowGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ordRowGm));
            routedOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(routedOutAddr));
            routedOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(yAddr));
            yOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

            const uint32_t slotBytes = 6U * D * 2U;
            for (uint32_t q = 0U; q < depth; ++q) {
                inRing[q] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, base + q * slotBytes, 6U * D);
            }
            if (ultraCompact) {
                // Ultra-compact 11.2 KB depth=3 layout (co-resident with 3 x 64 KB L0C->UB slots + 32 KB actUb!)
                // accUb (only touched on invalid slotP < 0 fallback) aliases actUb+16KB (disjoint from wavePack0/1)!
                accUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, 212992U, D);
                outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 9216U, D);
                outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 9728U, D);
                batchInvUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 10240U, metaBatch * 6U);
                batchWtUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECIN, base + 10816U, metaBatch * 6U);
                batchRowUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 11392U, metaBatch);
            } else if (compactMode) {
                // Compact 14.5 KB layout
                accUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, base + 9216U, D);
                outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 10240U, D);
                outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 10752U, D);
                batchInvUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 11264U, metaBatch * 6U);
                batchWtUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECIN, base + 12800U, metaBatch * 6U);
                batchRowUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 14336U, metaBatch);
            } else {
                accUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, base + 24576U, D);
                outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 26624U, D);
                outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, base + 27648U, D);
                batchInvUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 28672U, metaBatch * 6U);
                batchWtUb = AscendC::LocalTensor<float>(AscendC::TPosition::VECIN, base + 34816U, metaBatch * 6U);
                batchRowUb = AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECIN, base + 40960U, metaBatch);
            }
        }

        __aicore__ inline void EnsureMetaLoaded()
        {
            if (prefetchCur < metaEnd) return;
            const uint32_t remain = (myRowEnd > prefetchCur) ? (myRowEnd - prefetchCur) : 0U;
            const uint32_t cntR = (remain < metaBatch) ? remain : metaBatch;
            if (cntR == 0U) return;
            AscendC::DataCopyPadExtParams<int32_t> kIntPad{false, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> kFltPad{false, 0, 0, 0.0F};
            AscendC::DataCopyExtParams p6{1, static_cast<uint32_t>(cntR * 6U * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyExtParams p1{1, static_cast<uint32_t>(cntR * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(batchInvUb, invMapGlobal[static_cast<uint64_t>(prefetchCur) * 6U], p6, kIntPad);
            AscendC::DataCopyPad(batchWtUb, orderedWtsGlobal[static_cast<uint64_t>(prefetchCur) * 6U], p6, kFltPad);
            AscendC::DataCopyPad(batchRowUb, orderedRowGlobal[prefetchCur], p1, kIntPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(7);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
            metaBase = prefetchCur;
            metaEnd = prefetchCur + cntR;
        }

        __aicore__ inline void PrefetchOne()
        {
            if (prefetchCur >= limit) return;
            EnsureMetaLoaded();
            const uint32_t slot = prefetchCur % depth;
            const uint32_t localIdx = prefetchCur - metaBase;
            __ubuf__ const uint64_t* inv64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchInvUb.GetPhyAddr());
            __ubuf__ const uint64_t* wt64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtUb.GetPhyAddr());
            __ubuf__ const int32_t* rowPtr = reinterpret_cast<__ubuf__ const int32_t*>(batchRowUb.GetPhyAddr());

            const uint64_t p01 = inv64[localIdx * 3U + 0U];
            const uint64_t p23 = inv64[localIdx * 3U + 1U];
            const uint64_t p45 = inv64[localIdx * 3U + 2U];
            const uint64_t w01 = wt64[localIdx * 3U + 0U];
            const uint64_t w23 = wt64[localIdx * 3U + 1U];
            const uint64_t w45 = wt64[localIdx * 3U + 2U];
            const int32_t ps[6] = {
                static_cast<int32_t>(p01 & 0xFFFFFFFFULL), static_cast<int32_t>(p01 >> 32U),
                static_cast<int32_t>(p23 & 0xFFFFFFFFULL), static_cast<int32_t>(p23 >> 32U),
                static_cast<int32_t>(p45 & 0xFFFFFFFFULL), static_cast<int32_t>(p45 >> 32U)};
            const uint32_t wb[6] = {
                static_cast<uint32_t>(w01 & 0xFFFFFFFFULL), static_cast<uint32_t>(w01 >> 32U),
                static_cast<uint32_t>(w23 & 0xFFFFFFFFULL), static_cast<uint32_t>(w23 >> 32U),
                static_cast<uint32_t>(w45 & 0xFFFFFFFFULL), static_cast<uint32_t>(w45 >> 32U)};

            slotRowId[slot] = rowPtr[localIdx];
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
            for (uint32_t u = 0U; u < 6U; ++u) {
                slotP[slot][u] = ps[u];
                slotW[slot][u] = (ps[u] >= 0) ? *reinterpret_cast<const float*>(&wb[u]) : 0.0F;
                if (ps[u] >= 0) {
                    AscendC::DataCopy(inRing[slot][u * D], routedOutGm[static_cast<uint64_t>(ps[u]) * D], D);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
            ++prefetchCur;
        }

        __aicore__ inline void ConsumeOne()
        {
            if (cursor >= prefetchCur) return;
            const uint32_t slot = cursor % depth;
            const uint32_t outId = cursor & 1U;
            const uint32_t outEv = 2U + outId;  // Events 2, 3 (disjoint from RoutedActQ's 0, 1, 5!)
            const int32_t dstRow = slotRowId[slot];

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outEv);
            __ubuf__ bfloat16_t* slotBase = reinterpret_cast<__ubuf__ bfloat16_t*>(inRing[slot].GetPhyAddr());
            if (slotP[slot][0] >= 0 && slotP[slot][1] >= 0 && slotP[slot][2] >= 0 && slotP[slot][3] >= 0 &&
                slotP[slot][4] >= 0 && slotP[slot][5] >= 0) {
                ReduceWeighted6Bf16ToBf16(reinterpret_cast<__ubuf__ bfloat16_t*>(outRing[outId].GetPhyAddr()), slotBase,
                                          D, slotW[slot][0], slotW[slot][1], slotW[slot][2], slotW[slot][3],
                                          slotW[slot][4], slotW[slot][5]);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
            } else {
                __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
                bool accInited = false;
                for (uint32_t u = 0U; u < 6U; ++u) {
                    if (slotP[slot][u] >= 0) {
                        AccumWeightedBf16Row(accPtr, slotBase + u * D, slotW[slot][u], D, !accInited);
                        accInited = true;
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                if (!accInited) {
                    AscendC::Duplicate(accUb, 0.0F, D);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(outRing[outId], accUb, AscendC::RoundMode::CAST_RINT, D);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outEv);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outEv);
            AscendC::DataCopy(yOutGm[static_cast<uint64_t>(dstRow) * D], outRing[outId], D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outEv);
            ++cursor;
        }

        __aicore__ inline void RaiseLimit(uint32_t newReadyEnd, uint32_t pace)
        {
            if (!enabled) return;
            const uint32_t bounded = (newReadyEnd < cap) ? newReadyEnd : cap;
            if (bounded > limit) limit = bounded;
            tokensPerSlice = pace;
            if (limit > cursor && !ringArmed) {
                ringArmed = true;
                for (uint32_t q = 0U; q < depth; ++q) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(q);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
            }
            while (ringArmed && (prefetchCur - cursor) < depth && prefetchCur < limit) {
                PrefetchOne();
            }
        }

        __aicore__ inline void StepN(uint32_t n)
        {
            if (!ringArmed || cursor >= limit) return;
            for (uint32_t t = 0U; t < n && cursor < prefetchCur; ++t) {
                ConsumeOne();
                if (prefetchCur < limit) {
                    PrefetchOne();
                }
            }
        }

        __aicore__ inline void StepSlice() { StepN(tokensPerSlice); }

        __aicore__ inline void Drain()
        {
            if (!ringArmed) return;
            while (cursor < prefetchCur) {
                ConsumeOne();
            }
            for (uint32_t q = 0U; q < depth; ++q) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(q);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
            AscendC::PipeBarrier<PIPE_ALL>();
            ringArmed = false;
        }
    };

    // -------------------------------------------------------------------------
    // AIV: Stage 2 RoutedActQ (L0C->UB, compacted [0..197KB)) + Co-Resident Early Unpermute ([198KB..240KB))
    //      ZERO SharedActQ in Stage 2! Early Unpermute uses idle PIPE_MTE2 in parallel with RoutedActQ PIPE_V!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunRoutedActQWithEarlyUnpermute(bool enableEarlyUnp, uint32_t eChk1, bool hasChk2,
                                                           uint32_t eChk2, uint32_t& outEarlyCursor)
    {
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t I = t_.expertInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t wUb = kUbTileN;
        const uint32_t effG1Slices = CeilDivU32(I, wUb);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        // Compacted RoutedActQ scale coalesce layout:
        //   [0..131072) L0C->UB slots, [131072..163840) actUb, [163840..180224) qOut0/1,
        //   [180224..181248) maxExp, [181248..182272) recip,
        //   then waveSl, wavePack, gatherIdx compacted dynamically!
        const uint32_t maxHalfRows = (BM + 1U) / 2U;
        const bool canVecCoalesceScale =
            ((I % wUb) == 0U) && (effG1Slices <= 32U) && (maxHalfRows <= 128U) && (scaleColsI == effG1Slices * 4U);
        const uint32_t waveSlBase = 182272U;
        const uint32_t waveSlBytes = effG1Slices * 512U;
        const uint32_t wavePackBase = AlignUpU32(waveSlBase + waveSlBytes, 512U);
        const uint32_t wavePackBytes = AlignUpU32(maxHalfRows * scaleColsI, 512U);
        const uint32_t scaleGatherIdxBase = AlignUpU32(wavePackBase + wavePackBytes, 512U);
        const uint32_t gatherIdxBytes = AlignUpU32(maxHalfRows * effG1Slices * 4U, 512U);
        const uint32_t earlyUnpUbBase = AlignUpU32(scaleGatherIdxBase + gatherIdxBytes, 1024U);

        AscendC::LocalTensor<uint32_t> scaleGatherIdxUb(
            AscendC::TPosition::VECCALC, scaleGatherIdxBase,
            canVecCoalesceScale ? (maxHalfRows * effG1Slices) : 32U);
        if (canVecCoalesceScale) {
            __ubuf__ uint32_t* idxPtr = reinterpret_cast<__ubuf__ uint32_t*>(scaleGatherIdxUb.GetPhyAddr());
            for (uint32_t r = 0U; r < maxHalfRows; ++r) {
                const uint32_t dstRowBase = r * effG1Slices;
                for (uint32_t s = 0U; s < effG1Slices; ++s) {
                    idxPtr[dstRowBase + s] = s * 512U + r * 4U;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }

        // Initialize Early Unpermute context in UB[earlyUnpUbBase .. earlyUnpUbBase + 42KB)
        // Target early cap = 31% of this AIV's tokens (leaves ~69% = ~600us <= 611us SharedGMM2!)
        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myTokStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myTokEnd = (myTokStart + rowsPerAiv < t_.mTotal) ? (myTokStart + rowsPerAiv) : t_.mTotal;
        const uint32_t myTokRows = (myTokEnd > myTokStart) ? (myTokEnd - myTokStart) : 0U;
        const uint32_t earlyCap =
            myTokStart + ((myTokRows * 31U) / 100U > 0U ? (myTokRows * 31U) / 100U : myTokRows);

        EarlyUnpCtx earlyUnp;
        if (enableEarlyUnp && canVecCoalesceScale) {
            earlyUnp.Init(earlyUnpUbBase, t_.headDim, myTokStart, myTokEnd, earlyCap,
                          WsPtr(t_.offInverseRowMap), WsPtr(t_.offPermutedRowIdx),
                          WsPtr(t_.offPermutedRowIdx) + t_.TotalRoutes() * sizeof(int32_t),
                          WsPtr(t_.offRoutedOutBf16), yGm_);
        } else {
            earlyUnp.cursor = myTokStart;
            earlyUnp.enabled = false;
        }

        AscendC::LocalTensor<half> gateUb0(AscendC::TPosition::VECCALC, 0U, 128U * wUb);
        AscendC::LocalTensor<half> upUb0(AscendC::TPosition::VECCALC, kUbGateToUpBytes, 128U * wUb);
        AscendC::LocalTensor<half> gateUb1(AscendC::TPosition::VECCALC, kUbSlotBytes, 128U * wUb);
        AscendC::LocalTensor<half> upUb1(AscendC::TPosition::VECCALC, kUbSlotBytes + kUbGateToUpBytes, 128U * wUb);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 131072U, 128U * wUb);
        AscendC::LocalTensor<int8_t> qOutUb0(AscendC::TPosition::VECOUT, 163840U, 128U * (wUb >> 1U));
        AscendC::LocalTensor<int8_t> qOutUb1(AscendC::TPosition::VECOUT, 172032U, 128U * (wUb >> 1U));
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 180224U, 128U * 4U);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 181248U, 128U * 4U);
        __ubuf__ half* gatePtr0 = reinterpret_cast<__ubuf__ half*>(gateUb0.GetPhyAddr());
        __ubuf__ half* upPtr0 = reinterpret_cast<__ubuf__ half*>(upUb0.GetPhyAddr());
        __ubuf__ half* gatePtr1 = reinterpret_cast<__ubuf__ half*>(gateUb1.GetPhyAddr());
        __ubuf__ half* upPtr1 = reinterpret_cast<__ubuf__ half*>(upUb1.GetPhyAddr());
        __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
        __ubuf__ uint16_t* maxExpPtr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr());
        __ubuf__ uint16_t* recipPtr = reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr());

        if (canVecCoalesceScale) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(5);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);

        uint32_t waveIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localWaveIdx = 0U;
        uint32_t pingIter = 0U;
        bool pastChk2 = false;

        for (uint32_t e = 0U; e < E; ++e) {
            if (enableEarlyUnp && e == eChk1) {
                AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
                earlyUnp.RaiseLimit(myTokStart + myEarly1Count_, 2U);
            } else if (hasChk2 && e == eChk2) {
                AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
                earlyUnp.RaiseLimit(myTokStart + myEarly1Count_ + myEarly2Count_, 3U);
                pastChk2 = true;
            }

            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows; tileOff += BM) {
                const bool mine = (waveIdx % t_.blockDim) == aicId_;
                ++waveIdx;
                if (!mine) continue;

                const uint32_t rows = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t bs = localWaveIdx % t_.slotB;
                if (localWaveIdx >= t_.slotB) {
                    AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + bs);
                }
                ++localWaveIdx;

                const uint32_t halfRows = (rows <= 16U) ? rows : (((rows + 31U) >> 5U) << 4U);
                const uint32_t myRowStart = (subBlockIdx_ == 0U) ? 0U : halfRows;
                const uint32_t myRowCount =
                    (subBlockIdx_ == 0U) ? halfRows : ((rows > halfRows) ? (rows - halfRows) : 0U);

                GM_ADDR slotBDataPtr = WsPtr(t_.offSlotBActFp4) + bs * slotBDataStride + aicId_ * slotBCoreDataBytes;
                GM_ADDR slotBScalePtr =
                    WsPtr(t_.offSlotBActScale) + bs * slotBScaleStride + aicId_ * slotBCoreScaleBytes;
                const bool useCoalesce = canVecCoalesceScale && (myRowCount > 0U);

                AscendC::GlobalTensor<int8_t> dstData;
                dstData.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(slotBDataPtr));
                AscendC::GlobalTensor<int8_t> dstScale;
                dstScale.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(slotBScalePtr));

                if (myRowCount > 0U) {
                    for (uint32_t s = 0U; s < effG1Slices; ++s, ++pingIter) {
                        const uint32_t colStart = s * wUb;
                        const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
                        const uint32_t as = sliceCounter & 1U;
                        ++sliceCounter;

                        AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + as);
                        __ubuf__ half* gateSlotPtr = (as == 0U) ? gatePtr0 : gatePtr1;
                        __ubuf__ half* upSlotPtr = (as == 0U) ? upPtr0 : upPtr1;

                        const uint32_t p = pingIter & 1U;
                        auto& qOutUb = (p == 0U) ? qOutUb0 : qOutUb1;
                        AscendC::LocalTensor<int8_t> waveSlUb(AscendC::TPosition::VECOUT,
                                                              useCoalesce ? (waveSlBase + s * 512U) : waveSlBase,
                                                              rowCountSafeScale(myRowCount, colW));
                        __ubuf__ int8_t* scaleDstPtr = reinterpret_cast<__ubuf__ int8_t*>(waveSlUb.GetPhyAddr());
                        __ubuf__ int8_t* qOutPtr = reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr());

                        if (colW == 128U) {
                            const uint32_t evenRows = myRowCount & ~1U;
                            const bool hasOddTail = ((myRowCount & 1U) != 0U);
                            if (evenRows > 0U) {
                                RunSwiGlu7Fp16AndMaxExpDeintlv(gateSlotPtr, upSlotPtr, actPtr, maxExpPtr,
                                                               evenRows >> 1U, 256U, 256U);
                                if (!hasOddTail) {
                                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                                }
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                                QuantizeDeintlvUbFromMaxExp<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr,
                                                                          scaleDstPtr, evenRows * 128U);
                            } else {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                            }
                            if (hasOddTail) {
                                AscendC::PipeBarrier<PIPE_V>();
                                RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr + evenRows * 128U, upSlotPtr + evenRows * 128U,
                                                         actPtr, 1U, 128U, 128U, 128U);
                                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                                AscendC::PipeBarrier<PIPE_V>();
                                __ubuf__ int8_t* oddScTmp = reinterpret_cast<__ubuf__ int8_t*>(actPtr + 8192U);
                                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr + evenRows * 64U,
                                                                 oddScTmp, 128U);
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(6);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(6);
                                reinterpret_cast<__ubuf__ uint32_t*>(scaleDstPtr)[evenRows] =
                                    reinterpret_cast<__ubuf__ uint32_t*>(oddScTmp)[0];
                                AscendC::SetFlag<AscendC::HardEvent::S_V>(6);
                                AscendC::WaitFlag<AscendC::HardEvent::S_V>(6);
                            }
                        } else {
                            RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr, upSlotPtr, actPtr, myRowCount, colW, wUb, colW);
                            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(p);
                            QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr, scaleDstPtr,
                                                             myRowCount * colW);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(p);

                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(p);
                        StoreQuantSliceToGm<fp4x2_e2m1_t>(dstData, qOutUb, myRowCount, myRowStart, colStart, I, colW);
                        if (!useCoalesce) {
                            StoreScaleSliceToGm(dstScale, waveSlUb, myRowCount, myRowStart, colStart, scaleColsI, colW);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(p);

                        // Hide EarlyUnp inside symmetric GMM2 shadows (s=2,7 get 5 toks; other slices get 1..2!)
                        if (s == 2U || s == 7U) {
                            earlyUnp.StepN(5U);
                        } else if (s + 1U < effG1Slices) {
                            earlyUnp.StepN(pastChk2 ? 2U : 1U);
                        }
                    }
                } else {
                    for (uint32_t s = 0U; s < effG1Slices; ++s) {
                        const uint32_t as = sliceCounter & 1U;
                        ++sliceCounter;
                        AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + as);
                        AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                        if (s == 2U || s == 7U) {
                            earlyUnp.StepN(5U);
                        } else if (s + 1U < effG1Slices) {
                            earlyUnp.StepN(pastChk2 ? 2U : 1U);
                        }
                    }
                }

                if (useCoalesce) {
                    const uint32_t waveScBytes = myRowCount * scaleColsI;
                    const uint32_t gatherElems = myRowCount * effG1Slices;
                    AscendC::LocalTensor<uint32_t> allSlicesU32(AscendC::TPosition::VECCALC, waveSlBase,
                                                                effG1Slices * 128U);
                    AscendC::LocalTensor<uint32_t> wavePackU32(AscendC::TPosition::VECOUT, wavePackBase, gatherElems);
                    AscendC::LocalTensor<int8_t> wavePackI8(AscendC::TPosition::VECOUT, wavePackBase, waveScBytes);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(5);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Gather(wavePackU32, allSlicesU32, scaleGatherIdxUb, 0U, gatherElems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
                    const uint64_t gmOff = static_cast<uint64_t>(myRowStart) * scaleColsI;
                    if ((waveScBytes & 31U) == 0U && (gmOff & 31ULL) == 0ULL) {
                        AscendC::DataCopy(dstScale[gmOff], wavePackI8, waveScBytes);
                    } else {
                        AscendC::DataCopyExtParams scParams{1, waveScBytes, 0, 0, 0};
                        AscendC::DataCopyPad(dstScale[gmOff], wavePackI8, scParams);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(5);
                }

                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBReadyBase + bs);
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
        if (canVecCoalesceScale) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(5);
        }

        // Drain any remaining prefetched Early Unpermute tokens & release ring events
        earlyUnp.Drain();
        outEarlyCursor = earlyUnp.cursor;

        // Drain final pending SlotBFree flags so FFTS counters return to 0 cleanly
        const uint32_t trailingB = (localWaveIdx < t_.slotB) ? localWaveIdx : t_.slotB;
        for (uint32_t i = 0U; i < trailingB; ++i) {
            const uint32_t bs = (localWaveIdx - trailingB + i) % t_.slotB;
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + bs);
        }
    }

    // -------------------------------------------------------------------------
    // AIV Helpers for Wave-Pair Stage 2 (L0C->UB + Co-Resident Early Unpermute)
    // -------------------------------------------------------------------------
    __aicore__ inline void ProcessWaveSliceUb(
        uint32_t& sliceCounter, uint32_t s, uint32_t colStart, uint32_t colW, uint32_t wUb, uint32_t I,
        uint32_t scaleColsI, uint32_t myRowStart, uint32_t myRowCount, bool useCoalesce, uint32_t waveSlBase,
        AscendC::GlobalTensor<int8_t>& dstData, AscendC::GlobalTensor<int8_t>& dstScale, __ubuf__ half* gatePtr0,
        __ubuf__ half* upPtr0, __ubuf__ half* gatePtr1, __ubuf__ half* upPtr1, __ubuf__ half* gatePtr2,
        __ubuf__ half* upPtr2, __ubuf__ bfloat16_t* actPtr, AscendC::LocalTensor<int8_t>& qOutUb,
        __ubuf__ uint16_t* maxExpPtr, __ubuf__ uint16_t* recipPtr)
    {
        constexpr uint32_t kWpUbSlots = 3U;
        const uint32_t as = sliceCounter % kWpUbSlots;
        ++sliceCounter;
        AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_V>(kFlagGmm1ReadyBase + as);
        if (myRowCount == 0U || t_.uRows == 106U) {
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
            return;
        }

        __ubuf__ half* gateSlotPtr = (as == 0U) ? gatePtr0 : ((as == 1U) ? gatePtr1 : gatePtr2);
        __ubuf__ half* upSlotPtr = (as == 0U) ? upPtr0 : ((as == 1U) ? upPtr1 : upPtr2);
        AscendC::LocalTensor<int8_t> waveSlUb(AscendC::TPosition::VECOUT,
                                              useCoalesce ? (waveSlBase + s * 512U) : waveSlBase,
                                              rowCountSafeScale(myRowCount, colW));
        __ubuf__ int8_t* scaleDstPtr = reinterpret_cast<__ubuf__ int8_t*>(waveSlUb.GetPhyAddr());
        __ubuf__ int8_t* qOutPtr = reinterpret_cast<__ubuf__ int8_t*>(qOutUb.GetPhyAddr());

        // Full 128-row single-shot 2-pass SwiGLU7 + Scale + Quant (ZERO chunking! Single 8KB qOutUb overlaps SwiGLU7!)
        if (colW == 128U) {
            const uint32_t evenRows = myRowCount & ~1U;
            const bool hasOddTail = ((myRowCount & 1U) != 0U);
            if (evenRows > 0U) {
                RunSwiGlu7Fp16AndMaxExpDeintlv(gateSlotPtr, upSlotPtr, actPtr, maxExpPtr, evenRows >> 1U, 256U, 256U);
                if (!hasOddTail) {
                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                }
                AscendC::PipeBarrier<PIPE_V>();
                const uint32_t scCnt = evenRows * 4U;
                ComputeMxE8M0ScaleFinite<fp4x2_e2m1_t>(maxExpPtr, reinterpret_cast<__ubuf__ uint16_t*>(scaleDstPtr),
                                                       recipPtr, scCnt, static_cast<uint16_t>((scCnt + 127U) / 128U));
                AscendC::PipeBarrier<PIPE_V>();
                // Previous slice's StoreQuantSliceToGm (0.65us) finished behind 0.70us SwiGLU7+Scale -> 0us wait!
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                QuantizeDeintlvBf16ToMxFp4(actPtr, recipPtr, qOutPtr, evenRows * 128U,
                                           static_cast<uint16_t>((evenRows * 128U + 255U) / 256U));
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
            if (hasOddTail) {
                AscendC::PipeBarrier<PIPE_V>();
                RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr + evenRows * 128U, upSlotPtr + evenRows * 128U, actPtr, 1U, 128U,
                                         128U, 128U);
                AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
                AscendC::PipeBarrier<PIPE_V>();
                __ubuf__ int8_t* oddScTmp = reinterpret_cast<__ubuf__ int8_t*>(actPtr + 8192U);
                QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr + evenRows * 64U, oddScTmp,
                                                 128U);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(6);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(6);
                reinterpret_cast<__ubuf__ uint32_t*>(scaleDstPtr)[evenRows] =
                    reinterpret_cast<__ubuf__ uint32_t*>(oddScTmp)[0];
                AscendC::SetFlag<AscendC::HardEvent::S_V>(6);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(6);
            }
        } else {
            RunSwiGlu7Fp16ToBf16Tile(gateSlotPtr, upSlotPtr, actPtr, myRowCount, colW, wUb, colW);
            AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_V>(kFlagSlotAFreeBase + as);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            QuantizeUbBf16ToMx<fp4x2_e2m1_t>(actPtr, maxExpPtr, recipPtr, qOutPtr, scaleDstPtr, myRowCount * colW);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        StoreQuantSliceToGm<fp4x2_e2m1_t>(dstData, qOutUb, myRowCount, myRowStart, colStart, I, colW);
        if (!useCoalesce) {
            StoreScaleSliceToGm(dstScale, waveSlUb, myRowCount, myRowStart, colStart, scaleColsI, colW);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    }

    __aicore__ inline void FlushCoalescedWaveScaleUb(
        uint32_t myRowStart, uint32_t myRowCount, uint32_t effG1Slices, uint32_t scaleColsI, uint32_t waveSlBase,
        uint32_t wavePackBase, AscendC::LocalTensor<uint32_t>& scaleGatherIdxUb,
        AscendC::GlobalTensor<int8_t>& dstScale)
    {
        if (myRowCount == 0U) return;
        const uint32_t waveScBytes = myRowCount * scaleColsI;
        const uint32_t gatherElems = myRowCount * effG1Slices;
        AscendC::LocalTensor<uint32_t> allSlicesU32(AscendC::TPosition::VECCALC, waveSlBase, effG1Slices * 128U);
        AscendC::LocalTensor<uint32_t> wavePackU32(AscendC::TPosition::VECOUT, wavePackBase, gatherElems);
        AscendC::LocalTensor<int8_t> wavePackI8(AscendC::TPosition::VECOUT, wavePackBase, waveScBytes);
        AscendC::PipeBarrier<PIPE_V>();
        // 16-row chunked Gather uses only 640 B scaleGatherIdxUb (unlocks depth=3 EarlyUnpCtx!) via srcBaseAddr!
        for (uint32_t rBase = 0U; rBase < myRowCount; rBase += 16U) {
            const uint32_t cR = (rBase + 16U <= myRowCount) ? 16U : (myRowCount - rBase);
            AscendC::Gather(wavePackU32[rBase * effG1Slices], allSlicesU32, scaleGatherIdxUb, rBase * 4U,
                            cR * effG1Slices);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
        const uint64_t gmOff = static_cast<uint64_t>(myRowStart) * scaleColsI;
        if ((waveScBytes & 31U) == 0U && (gmOff & 31ULL) == 0ULL) {
            AscendC::DataCopy(dstScale[gmOff], wavePackI8, waveScBytes);
        } else {
            AscendC::DataCopyExtParams scParams{1, waveScBytes, 0, 0, 0};
            AscendC::DataCopyPad(dstScale[gmOff], wavePackI8, scParams);
        }
    }

    __aicore__ inline void RunRoutedActQWavePairWithEarlyUnpermute(bool enableEarlyUnp, uint32_t eChk1, bool hasChk2,
                                                                   uint32_t eChk2, uint32_t& outEarlyCursor)
    {
        const uint32_t E = t_.numRoutedExperts;
        const uint32_t I = t_.expertInterDim;
        const uint32_t BM = t_.tileM;
        const uint32_t wUb = kUbTileN;
        const uint32_t effG1Slices = CeilDivU32(I, wUb);
        const uint32_t scaleColsI = ScaleColsForDim(I);

        const uint64_t slotBCoreDataBytes = static_cast<uint64_t>(BM) * (I / 2ULL);
        const uint64_t slotBDataStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreDataBytes;
        const uint64_t slotBCoreScaleBytes = static_cast<uint64_t>(BM) * scaleColsI;
        const uint64_t slotBScaleStride = static_cast<uint64_t>(t_.blockDim) * slotBCoreScaleBytes;

        __gm__ const int32_t* offsetsGm = reinterpret_cast<__gm__ const int32_t*>(WsPtr(t_.offExpertOffsets));

        // Triple-buffered 3 x 64 KB L0C->UB slots [0..192KB) + FULL 32 KB 128-row actUb + depth=3 EarlyUnpCtx!
        //   [0..196608)      : 3 x 64KB L0C->UB slots (gate+up)
        //   [196608..229376) : 32KB full-128-row actUb (disjoint wavePack0 [0..5KB) + wavePack1 [5..10KB) alias here!)
        //   [229376..237568) : 8KB single-buffered qOutUb (overlapped behind SwiGLU7+Scale + EarlyUnp!)
        //   [237568..239616) : 2KB maxExpUb + recipUb
        //   [239616..249856) : 10KB waveSl0 + waveSl1
        //   [249856..250496) : 640B 16-row scaleGatherIdx
        //   [250496..261984) : 11.2KB depth=3 EarlyUnpCtx (metaBatch=24 -> 255.8 KB <= 256 KB!)
        const uint32_t maxHalfRows = (BM + 1U) / 2U;
        const bool canVecCoalesceScale =
            ((I % wUb) == 0U) && (effG1Slices <= 10U) && (maxHalfRows <= 128U) && (scaleColsI == effG1Slices * 4U);
        const uint32_t waveSl0Base = 239616U;
        const uint32_t waveSlBytes = effG1Slices * 512U;
        const uint32_t waveSl1Base = AlignUpU32(waveSl0Base + waveSlBytes, 512U);
        const uint32_t wavePack0Base = 196608U;  // Aliases actUb[0..5KB) cleanly after s-loop!
        const uint32_t wavePack1Base = 201728U;  // Aliases actUb[5..10KB) -> overlaps w0 & w1 MTE3 stores!
        const uint32_t scaleGatherIdxBase = AlignUpU32(waveSl1Base + waveSlBytes, 512U);
        const uint32_t gatherIdxBytes = AlignUpU32(16U * effG1Slices * 4U, 64U);
        const uint32_t earlyUnpUbBase = AlignUpU32(scaleGatherIdxBase + gatherIdxBytes, 64U);

        AscendC::LocalTensor<uint32_t> scaleGatherIdxUb(
            AscendC::TPosition::VECCALC, scaleGatherIdxBase,
            canVecCoalesceScale ? (16U * effG1Slices) : 32U);
        if (canVecCoalesceScale) {
            __ubuf__ uint32_t* idxPtr = reinterpret_cast<__ubuf__ uint32_t*>(scaleGatherIdxUb.GetPhyAddr());
            for (uint32_t r = 0U; r < 16U; ++r) {
                const uint32_t dstRowBase = r * effG1Slices;
                for (uint32_t s = 0U; s < effG1Slices; ++s) {
                    idxPtr[dstRowBase + s] = s * 512U + r * 4U;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(5);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(5);
        }

        // Target early cap = 29% of tokens -> leaves ~71% = ~600us <= 611us SharedGMM2!
        const uint32_t rowsPerAiv = CeilDivU32(t_.mTotal, totalAivs_);
        const uint32_t myTokStart = aivGlobalId_ * rowsPerAiv;
        const uint32_t myTokEnd = (myTokStart + rowsPerAiv < t_.mTotal) ? (myTokStart + rowsPerAiv) : t_.mTotal;
        const uint32_t myTokRows = (myTokEnd > myTokStart) ? (myTokEnd - myTokStart) : 0U;
        const uint32_t earlyCap =
            myTokStart + ((myTokRows * 29U) / 100U > 0U ? (myTokRows * 29U) / 100U : myTokRows);

        EarlyUnpCtx earlyUnp;
        if (enableEarlyUnp && canVecCoalesceScale) {
            earlyUnp.Init(earlyUnpUbBase, t_.headDim, myTokStart, myTokEnd, earlyCap,
                          WsPtr(t_.offInverseRowMap), WsPtr(t_.offPermutedRowIdx),
                          WsPtr(t_.offPermutedRowIdx) + t_.TotalRoutes() * sizeof(int32_t),
                          WsPtr(t_.offRoutedOutBf16), yGm_);
        } else {
            earlyUnp.cursor = myTokStart;
            earlyUnp.enabled = false;
        }

        AscendC::LocalTensor<half> gateUb0(AscendC::TPosition::VECCALC, 0U, 128U * wUb);
        AscendC::LocalTensor<half> upUb0(AscendC::TPosition::VECCALC, kUbGateToUpBytes, 128U * wUb);
        AscendC::LocalTensor<half> gateUb1(AscendC::TPosition::VECCALC, kUbSlotBytes, 128U * wUb);
        AscendC::LocalTensor<half> upUb1(AscendC::TPosition::VECCALC, kUbSlotBytes + kUbGateToUpBytes, 128U * wUb);
        AscendC::LocalTensor<half> gateUb2(AscendC::TPosition::VECCALC, 2U * kUbSlotBytes, 128U * wUb);
        AscendC::LocalTensor<half> upUb2(AscendC::TPosition::VECCALC, 2U * kUbSlotBytes + kUbGateToUpBytes, 128U * wUb);
        AscendC::LocalTensor<bfloat16_t> actUb(AscendC::TPosition::VECCALC, 196608U, 128U * wUb);
        AscendC::LocalTensor<int8_t> qOutUb(AscendC::TPosition::VECOUT, 229376U, 128U * (wUb >> 1U));
        AscendC::LocalTensor<uint16_t> maxExpUb(AscendC::TPosition::VECCALC, 237568U, 128U * 4U);
        AscendC::LocalTensor<uint16_t> recipUb(AscendC::TPosition::VECCALC, 238592U, 128U * 4U);
        __ubuf__ half* gatePtr0 = reinterpret_cast<__ubuf__ half*>(gateUb0.GetPhyAddr());
        __ubuf__ half* upPtr0 = reinterpret_cast<__ubuf__ half*>(upUb0.GetPhyAddr());
        __ubuf__ half* gatePtr1 = reinterpret_cast<__ubuf__ half*>(gateUb1.GetPhyAddr());
        __ubuf__ half* upPtr1 = reinterpret_cast<__ubuf__ half*>(upUb1.GetPhyAddr());
        __ubuf__ half* gatePtr2 = reinterpret_cast<__ubuf__ half*>(gateUb2.GetPhyAddr());
        __ubuf__ half* upPtr2 = reinterpret_cast<__ubuf__ half*>(upUb2.GetPhyAddr());
        __ubuf__ bfloat16_t* actPtr = reinterpret_cast<__ubuf__ bfloat16_t*>(actUb.GetPhyAddr());
        __ubuf__ uint16_t* maxExpPtr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpUb.GetPhyAddr());
        __ubuf__ uint16_t* recipPtr = reinterpret_cast<__ubuf__ uint16_t*>(recipUb.GetPhyAddr());

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);

        uint32_t pairIdx = 0U;
        uint32_t singleIdx = 0U;
        uint32_t sliceCounter = 0U;
        uint32_t localTaskIdx = 0U;
        bool pastChk2 = false;

        for (uint32_t e = 0U; e < E; ++e) {
            if (enableEarlyUnp && e == eChk1) {
                AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
                earlyUnp.RaiseLimit(myTokStart + myEarly1Count_, 2U);
            } else if (hasChk2 && e == eChk2) {
                AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE2>(kFlagBarrierAicToAiv);
                earlyUnp.RaiseLimit(myTokStart + myEarly1Count_ + myEarly2Count_, 3U);
                pastChk2 = true;
            }

            const uint32_t eStart = static_cast<uint32_t>(offsetsGm[e]);
            const uint32_t eEndRow = static_cast<uint32_t>(offsetsGm[e + 1U]);
            const uint32_t eRows = eEndRow - eStart;
            for (uint32_t tileOff = 0U; tileOff < eRows;) {
                const bool isPair = (tileOff + BM < eRows);
                const bool mine =
                    isPair ? ((pairIdx++ % t_.blockDim) == aicId_) : ((singleIdx++ % t_.blockDim) == aicId_);
                const uint32_t rows0 = (tileOff + BM <= eRows) ? BM : (eRows - tileOff);
                const uint32_t rows1 = isPair ? ((tileOff + 2U * BM <= eRows) ? BM : (eRows - tileOff - BM)) : 0U;
                tileOff += isPair ? (2U * BM) : BM;
                if (!mine) continue;

                const uint32_t pairSlot = localTaskIdx & 1U;
                if (localTaskIdx >= 2U) {
                    AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + pairSlot);
                }
                ++localTaskIdx;

                const uint32_t half0 = (rows0 <= 16U) ? rows0 : (((rows0 + 31U) >> 5U) << 4U);
                const uint32_t myStart0 = (subBlockIdx_ == 0U) ? 0U : half0;
                const uint32_t myCnt0 = (subBlockIdx_ == 0U) ? half0 : ((rows0 > half0) ? (rows0 - half0) : 0U);
                const uint32_t half1 = (rows1 <= 16U) ? rows1 : (((rows1 + 31U) >> 5U) << 4U);
                const uint32_t myStart1 = (subBlockIdx_ == 0U) ? 0U : half1;
                const uint32_t myCnt1 =
                    isPair ? ((subBlockIdx_ == 0U) ? half1 : ((rows1 > half1) ? (rows1 - half1) : 0U)) : 0U;

                const uint32_t bs0 = pairSlot * 2U;
                const uint32_t bs1 = bs0 + 1U;
                AscendC::GlobalTensor<int8_t> dstData0, dstScale0, dstData1, dstScale1;
                dstData0.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    WsPtr(t_.offSlotBActFp4) + bs0 * slotBDataStride + aicId_ * slotBCoreDataBytes));
                dstScale0.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                    WsPtr(t_.offSlotBActScale) + bs0 * slotBScaleStride + aicId_ * slotBCoreScaleBytes));
                if (isPair) {
                    dstData1.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                        WsPtr(t_.offSlotBActFp4) + bs1 * slotBDataStride + aicId_ * slotBCoreDataBytes));
                    dstScale1.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(
                        WsPtr(t_.offSlotBActScale) + bs1 * slotBScaleStride + aicId_ * slotBCoreScaleBytes));
                }

                for (uint32_t s = 0U; s < effG1Slices; ++s) {
                    const uint32_t colStart = s * wUb;
                    const uint32_t colW = (colStart + wUb <= I) ? wUb : (I - colStart);
                    ProcessWaveSliceUb(sliceCounter, s, colStart, colW, wUb, I, scaleColsI, myStart0, myCnt0,
                                       canVecCoalesceScale, waveSl0Base, dstData0, dstScale0, gatePtr0, upPtr0,
                                       gatePtr1, upPtr1, gatePtr2, upPtr2, actPtr, qOutUb, maxExpPtr, recipPtr);
                    // Zero-stall EarlyUnp (<= depth=3!): inRing[0..2] arrived behind w0's 1.05us PIPE_V!
                    earlyUnp.StepN(pastChk2 ? 3U : 2U);
                    if (isPair) {
                        ProcessWaveSliceUb(sliceCounter, s, colStart, colW, wUb, I, scaleColsI, myStart1, myCnt1,
                                           canVecCoalesceScale, waveSl1Base, dstData1, dstScale1, gatePtr0, upPtr0,
                                           gatePtr1, upPtr1, gatePtr2, upPtr2, actPtr, qOutUb, maxExpPtr, recipPtr);
                        // On last slice, defer EarlyUnp until AFTER FlushCoalescedWaveScaleUb to hide scale MTE3!
                        if (s + 1U < effG1Slices) {
                            earlyUnp.StepN(pastChk2 ? 3U : 2U);
                        }
                    }
                }

                if (canVecCoalesceScale && t_.uRows != 106U) {
                    // Disjoint wavePack0 [0..5KB) & wavePack1 [5..10KB) inside actUb overlap w0 & w1 MTE3 stores!
                    FlushCoalescedWaveScaleUb(myStart0, myCnt0, effG1Slices, scaleColsI, waveSl0Base, wavePack0Base,
                                              scaleGatherIdxUb, dstScale0);
                    if (isPair) {
                        FlushCoalescedWaveScaleUb(myStart1, myCnt1, effG1Slices, scaleColsI, waveSl1Base, wavePack1Base,
                                                  scaleGatherIdxUb, dstScale1);
                    }
                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBReadyBase + pairSlot);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(5);
                    // Hide scale MTE3 drain AND s=9 GMM2 behind <= depth=3 EarlyUnp tokens (0us MTE2_V stall)!
                    if (isPair) {
                        earlyUnp.StepN(pastChk2 ? 3U : 2U);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(5);
                } else {
                    if (isPair) {
                        earlyUnp.StepN(pastChk2 ? 3U : 2U);
                    }
                    AscendC::CrossCoreSetFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBReadyBase + pairSlot);
                }
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

        earlyUnp.Drain();
        outEarlyCursor = earlyUnp.cursor;

        const uint32_t trailingB = (localTaskIdx < 2U) ? localTaskIdx : 2U;
        for (uint32_t i = 0U; i < trailingB; ++i) {
            const uint32_t ps = (localTaskIdx - trailingB + i) & 1U;
            AscendC::CrossCoreWaitFlag<kIntraBlockMode, PIPE_MTE3>(kFlagSlotBFreeBase + ps);
        }
    }

    static __aicore__ inline uint32_t rowCountSafeScale(uint32_t rows, uint32_t colW)
    {
        const uint32_t n = rows * (colW / 32U);
        return (n > 32U) ? n : 32U;
    }

    // -------------------------------------------------------------------------
    // AIV: Stage 3 Remaining Unpermute over bucket-ordered range [idxStart, idxEnd)
    //      Reads contiguous bucket-ordered (invMap, weights, srcRowId) + fused ReduceWeighted6Bf16ToBf16!
    // -------------------------------------------------------------------------
    __aicore__ inline void RunUnpermuteIndexedRange(uint32_t idxStart, uint32_t idxEnd)
    {
        const uint32_t D = t_.headDim;
        AscendC::GlobalTensor<int32_t> invMapGlobal;
        invMapGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offInverseRowMap)));
        AscendC::GlobalTensor<float> orderedWtsGlobal;
        orderedWtsGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(WsPtr(t_.offPermutedRowIdx)));
        AscendC::GlobalTensor<int32_t> orderedRowGlobal;
        orderedRowGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(WsPtr(t_.offPermutedRowIdx)) +
                                         t_.TotalRoutes());
        AscendC::GlobalTensor<bfloat16_t> routedOutGm;
        routedOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(WsPtr(t_.offRoutedOutBf16)));
        routedOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        AscendC::GlobalTensor<bfloat16_t> yOutGm;
        yOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(yGm_));
        yOutGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        constexpr uint32_t kDepth = 7U;
        constexpr uint32_t kMetaRows = 682U;  // 682 * 6 = 4092 ints (16 KB)
        const uint32_t slotBytes = 6U * D * 2U;

        AscendC::LocalTensor<bfloat16_t> inRing[kDepth];
        for (uint32_t q = 0U; q < kDepth; ++q) {
            inRing[q] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECIN, q * slotBytes, 6U * D);
        }
        AscendC::LocalTensor<float> accUb(AscendC::TPosition::VECCALC, 114688U, D);
        AscendC::LocalTensor<bfloat16_t> outRing[2];
        outRing[0] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 122880U, D);
        outRing[1] = AscendC::LocalTensor<bfloat16_t>(AscendC::TPosition::VECOUT, 131072U, D);
        AscendC::LocalTensor<int32_t> batchInvUb(AscendC::TPosition::VECIN, 139264U, kMetaRows * 6U);
        AscendC::LocalTensor<float> batchWtUb(AscendC::TPosition::VECIN, 155648U, kMetaRows * 6U);
        AscendC::LocalTensor<int32_t> batchRowUb(AscendC::TPosition::VECIN, 172032U, kMetaRows);

        __ubuf__ const uint64_t* inv64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchInvUb.GetPhyAddr());
        __ubuf__ const uint64_t* wt64 = reinterpret_cast<__ubuf__ const uint64_t*>(batchWtUb.GetPhyAddr());
        __ubuf__ const int32_t* rowPtr = reinterpret_cast<__ubuf__ const int32_t*>(batchRowUb.GetPhyAddr());
        __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(accUb.GetPhyAddr());
        AscendC::DataCopyPadExtParams<int32_t> kIntPad{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> kFltPad{false, 0, 0, 0.0F};
        int32_t slotP[kDepth][6];

        for (uint32_t rBase = idxStart; rBase < idxEnd; rBase += kMetaRows) {
            const uint32_t cntR = (rBase + kMetaRows <= idxEnd) ? kMetaRows : (idxEnd - rBase);
            AscendC::DataCopyExtParams p6{1, static_cast<uint32_t>(cntR * 6U * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyExtParams p1{1, static_cast<uint32_t>(cntR * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPad(batchInvUb, invMapGlobal[static_cast<uint64_t>(rBase) * 6U], p6, kIntPad);
            AscendC::DataCopyPad(batchWtUb, orderedWtsGlobal[static_cast<uint64_t>(rBase) * 6U], p6, kFltPad);
            AscendC::DataCopyPad(batchRowUb, orderedRowGlobal[rBase], p1, kIntPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            for (uint32_t q = 0U; q < kDepth; ++q) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(q);
            }

            uint32_t prefetchI = 0U;
            const uint32_t initPrefetch = (cntR < kDepth) ? cntR : kDepth;
            for (; prefetchI < initPrefetch; ++prefetchI) {
                const uint32_t slot = prefetchI % kDepth;
                const uint32_t pBase = prefetchI * 3U;
                const uint64_t p01 = inv64[pBase + 0U];
                const uint64_t p23 = inv64[pBase + 1U];
                const uint64_t p45 = inv64[pBase + 2U];
                const int32_t ps[6] = {
                    static_cast<int32_t>(p01 & 0xFFFFFFFFULL), static_cast<int32_t>(p01 >> 32U),
                    static_cast<int32_t>(p23 & 0xFFFFFFFFULL), static_cast<int32_t>(p23 >> 32U),
                    static_cast<int32_t>(p45 & 0xFFFFFFFFULL), static_cast<int32_t>(p45 >> 32U)};
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
                for (uint32_t u = 0U; u < 6U; ++u) {
                    slotP[slot][u] = ps[u];
                    if (ps[u] >= 0) {
                        AscendC::DataCopy(inRing[slot][u * D], routedOutGm[static_cast<uint64_t>(ps[u]) * D], D);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(slot);
            }

            for (uint32_t i = 0U; i < cntR; ++i) {
                const int32_t dstRow = rowPtr[i];
                const uint32_t slot = i % kDepth;
                const uint32_t wBase = i * 3U;
                const uint64_t w01 = wt64[wBase + 0U];
                const uint64_t w23 = wt64[wBase + 1U];
                const uint64_t w45 = wt64[wBase + 2U];
                const uint32_t wb[6] = {
                    static_cast<uint32_t>(w01 & 0xFFFFFFFFULL), static_cast<uint32_t>(w01 >> 32U),
                    static_cast<uint32_t>(w23 & 0xFFFFFFFFULL), static_cast<uint32_t>(w23 >> 32U),
                    static_cast<uint32_t>(w45 & 0xFFFFFFFFULL), static_cast<uint32_t>(w45 >> 32U)};
                const float ws[6] = {
                    (slotP[slot][0] >= 0) ? *reinterpret_cast<const float*>(&wb[0]) : 0.0F,
                    (slotP[slot][1] >= 0) ? *reinterpret_cast<const float*>(&wb[1]) : 0.0F,
                    (slotP[slot][2] >= 0) ? *reinterpret_cast<const float*>(&wb[2]) : 0.0F,
                    (slotP[slot][3] >= 0) ? *reinterpret_cast<const float*>(&wb[3]) : 0.0F,
                    (slotP[slot][4] >= 0) ? *reinterpret_cast<const float*>(&wb[4]) : 0.0F,
                    (slotP[slot][5] >= 0) ? *reinterpret_cast<const float*>(&wb[5]) : 0.0F};

                const uint32_t outId = i & 1U;
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outId);
                __ubuf__ bfloat16_t* slotBase = reinterpret_cast<__ubuf__ bfloat16_t*>(inRing[slot].GetPhyAddr());
                if (slotP[slot][0] >= 0 && slotP[slot][1] >= 0 && slotP[slot][2] >= 0 && slotP[slot][3] >= 0 &&
                    slotP[slot][4] >= 0 && slotP[slot][5] >= 0) {
                    ReduceWeighted6Bf16ToBf16(reinterpret_cast<__ubuf__ bfloat16_t*>(outRing[outId].GetPhyAddr()),
                                              slotBase, D, ws[0], ws[1], ws[2], ws[3], ws[4], ws[5]);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                } else {
                    bool accInited = false;
                    for (uint32_t u = 0U; u < 6U; ++u) {
                        if (slotP[slot][u] >= 0) {
                            AccumWeightedBf16Row(accPtr, slotBase + u * D, ws[u], D, !accInited);
                            accInited = true;
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slot);
                    if (!accInited) {
                        AscendC::Duplicate(accUb, 0.0F, D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Cast(outRing[outId], accUb, AscendC::RoundMode::CAST_RINT, D);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outId);

                if (prefetchI < cntR) {
                    const uint32_t pSlot = prefetchI % kDepth;
                    const uint32_t npBase = prefetchI * 3U;
                    const uint64_t np01 = inv64[npBase + 0U];
                    const uint64_t np23 = inv64[npBase + 1U];
                    const uint64_t np45 = inv64[npBase + 2U];
                    const int32_t nps[6] = {
                        static_cast<int32_t>(np01 & 0xFFFFFFFFULL), static_cast<int32_t>(np01 >> 32U),
                        static_cast<int32_t>(np23 & 0xFFFFFFFFULL), static_cast<int32_t>(np23 >> 32U),
                        static_cast<int32_t>(np45 & 0xFFFFFFFFULL), static_cast<int32_t>(np45 >> 32U)};
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(pSlot);
                    for (uint32_t u = 0U; u < 6U; ++u) {
                        slotP[pSlot][u] = nps[u];
                        if (nps[u] >= 0) {
                            AscendC::DataCopy(inRing[pSlot][u * D], routedOutGm[static_cast<uint64_t>(nps[u]) * D], D);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(pSlot);
                    ++prefetchI;
                }

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outId);
                AscendC::DataCopy(yOutGm[static_cast<uint64_t>(dstRow) * D], outRing[outId], D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outId);
            }

            for (uint32_t q = 0U; q < kDepth; ++q) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(q);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    GM_ADDR xGm_{nullptr};
    GM_ADDR sharedXFp8Gm_{nullptr};
    GM_ADDR sharedXScaleGm_{nullptr};
    GM_ADDR topkIdsGm_{nullptr};
    GM_ADDR topkWeightsGm_{nullptr};
    GM_ADDR routedW1Gm_{nullptr};
    GM_ADDR routedW1ScaleGm_{nullptr};
    GM_ADDR routedW2Gm_{nullptr};
    GM_ADDR routedW2ScaleGm_{nullptr};
    GM_ADDR sharedW1Gm_{nullptr};
    GM_ADDR sharedW1ScaleGm_{nullptr};
    GM_ADDR sharedW2Gm_{nullptr};
    GM_ADDR sharedW2ScaleGm_{nullptr};
    GM_ADDR yGm_{nullptr};
    GM_ADDR sharedYGm_{nullptr};
    GM_ADDR wsGm_{nullptr};
    MhMoeFfnTilingData t_{};

    uint32_t blockIdx_{0U};
    uint32_t subBlockIdx_{0U};
    uint32_t aicId_{0U};
    uint32_t aivGlobalId_{0U};
    uint32_t totalAivs_{0U};
    uint32_t myEarly1Count_{0U};
    uint32_t myEarly2Count_{0U};
    uint32_t myLateCount_{0U};
};

}  // namespace MhMoeFfn::Device

#endif  // defined(__NPU_DEVICE__) && defined(__DAV_C310__)
#endif  // MHMOE_FFN_CV_KERNEL_HPP
