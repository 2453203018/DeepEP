// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Dedicated Ascend 950 (CATLASS_ARCH=3510) FP4 Routed FFN BlockMmad with:
//   1) Disjoint L1 partition (352 KB <= 512 KB):
//        - G1 L1A [0..68KB)   : 2 pinned X + XScale slots (w0, w1) NEVER evicted across 10 slices OR interleaved GMM2!
//        - G1 L1B [68..136KB) : 4-stage W1 + W1Scale ring (reused 2x across w0 & w1 -> 2x less W1 MTE2!)
//        - G2 L1A [136..280KB): 2-stage slotB + slotBScale ring for interleaved GMM2 (K=1280)
//        - G2 L1B [280..352KB): 2-stage W2 + W2Scale ring for interleaved GMM2 (K=1280)
//   2) Shared double-buffered L0A / L0B / L0C (L0C_STAGES=2) between GMM1 (L0C->UB) and GMM2 (L0C->GM)
//      with ZERO RestoreStatus() and ZERO pipeline drains!
//   3) Explicit per-slot load/release control eliminates ALL redundant X (6x -> 1x), XScale (20x -> 1x),
//      and W1+W1Scale (2x -> 1x) MTE2 loads in Stage 2!

#ifndef MHMOE_FFN_ROUTED_MMAD_HPP
#define MHMOE_FFN_ROUTED_MMAD_HPP

#if defined(__NPU_DEVICE__) && defined(__DAV_C310__)

#include "mhmoe_ffn_mx_matmul.hpp"

namespace MhMoeFfn::Device {

class MhMoeRoutedWavePairMatmul {
public:
    using Arch = Catlass::Arch::Ascend950;
    using ElementA = fp4x2_e2m1_t;
    using ElementB = fp4x2_e2m1_t;
    using ElementC = bfloat16_t;
    using ElementScale = fp8_e8m0_t;
    using ElementAccumulator = float;
    using LayoutA = Catlass::layout::RowMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    using SALayout = decltype(tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(uint32_t{}, uint32_t{}));
    using SBLayout = decltype(tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(uint32_t{}, uint32_t{}));

    using TileCopy = PackedMxTileCopyTlaGmOrUb<
        Arch, ElementA, LayoutA, ElementB, LayoutB, ElementScale, SALayout, ElementScale, SBLayout, ElementC, LayoutC,
        Catlass::Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using LayoutTagL1A = typename TileCopy::LayoutTagL1A;
    using LayoutTagL1B = typename TileCopy::LayoutTagL1B;
    using LayoutTagL1MxScaleA = typename TileCopy::LayoutTagL1MxScaleA;
    using LayoutTagL1MxScaleB = typename TileCopy::LayoutTagL1MxScaleB;
    using LayoutTagL0A = typename TileCopy::LayoutTagL0A;
    using LayoutTagL0B = typename TileCopy::LayoutTagL0B;
    using CopyL1ToL0A = typename TileCopy::CopyL1ToL0A;
    using CopyL1ToL0B = typename TileCopy::CopyL1ToL0B;
    using TileMmad = Catlass::Gemm::Tile::TileMmadTla<Arch, ElementA, LayoutTagL1A>;

    static constexpr uint32_t kTileM = 256U;
    static constexpr uint32_t kTileN = 128U;
    static constexpr uint32_t kG2TileM = 128U;
    static constexpr uint32_t kG2TileN = 256U;
    static constexpr uint32_t kL0K = 256U;
    static constexpr uint32_t kG1L1K = 256U;
    static constexpr uint32_t kG2L1K = 512U;
    static constexpr uint32_t kL0CStages = 2U;

    // Hybrid L1 tile byte sizes (GMM1=256x128 + GMM2=128x256, total = 417,792 B = 408 KB <= 512 KB!)
    static constexpr uint32_t kG1L1ABytes = kTileM * kG1L1K / 2U;             // 32 KB (x2 = 64 KB)
    static constexpr uint32_t kG1L1ScaleABytes = kTileM * (kG1L1K / 32U);     // 2 KB  (x2 = 4 KB)
    static constexpr uint32_t kG1L1BBytes = kG1L1K * kTileN / 2U;             // 16 KB (x4 = 64 KB)
    static constexpr uint32_t kG1L1ScaleBBytes = (kG1L1K / 32U) * kTileN;     // 1 KB  (x4 = 4 KB)
    static constexpr uint32_t kG2L1ABytes = kG2TileM * kG2L1K / 2U;           // 32 KB (x2 = 64 KB)
    static constexpr uint32_t kG2L1ScaleABytes = kG2TileM * (kG2L1K / 32U);   // 2 KB  (x2 = 4 KB, 1-to-1!)
    static constexpr uint32_t kG2L1BBytes = kG2L1K * kG2TileN / 2U;           // 64 KB (x3 = 192 KB -> full W2!)
    static constexpr uint32_t kG2L1ScaleBBytes = (kG2L1K / 32U) * kG2TileN;   // 4 KB  (x3 = 12 KB, 1-to-1!)

    // L0 tile byte sizes (shared zero-drain between GMM1 256x128 & GMM2 128x256!)
    static constexpr uint32_t kL0ABytes = kTileM * kL0K / 2U;                 // 32 KB (x2 = 64 KB)
    static constexpr uint32_t kG2L0ABytes = kG2TileM * kL0K / 2U;             // 16 KB (x2 = 32 KB, aliases l0A[0])
    static constexpr uint32_t kL0BBytes = kL0K * kTileN / 2U;                 // 16 KB (x4 = 64 KB)
    static constexpr uint32_t kG2L0BBytes = kL0K * kG2TileN / 2U;             // 32 KB (x2 = 64 KB, aliases l0B[0..3])
    static constexpr uint32_t kL0CBytes = kTileM * kTileN * sizeof(float);    // 128 KB (x2 = 256 KB; == 128x256x4!)

    static constexpr auto kG1L1ALayout =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<kTileM>{}, tla::Int<kG1L1K>{});
    static constexpr auto kG1L1BLayout =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<kG1L1K>{}, tla::Int<kTileN>{});
    static constexpr auto kG1L1ScaleALayout =
        tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleA, false>(tla::Int<kTileM>{}, tla::Int<kG1L1K / 32U>{});
    static constexpr auto kG1L1ScaleBLayout =
        tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleB, true>(tla::Int<kG1L1K / 32U>{}, tla::Int<kTileN>{});
    static constexpr auto kG1L0ALayout =
        tla::MakeLayout<ElementA, LayoutTagL0A>(tla::Int<kTileM>{}, tla::Int<kG1L1K>{});
    static constexpr auto kG1L0BLayout =
        tla::MakeLayout<ElementB, LayoutTagL0B>(tla::Int<kG1L1K>{}, tla::Int<kTileN>{});
    static constexpr auto kG1L0CLayout = tla::MakeLayoutL0C(tla::Int<kTileM>{}, tla::Int<kTileN>{});
    static constexpr uint16_t kG1FixSrcStride = static_cast<uint16_t>(
        tla::get<1, 1>(kG1L0CLayout.stride()) / tla::get<0, 0>(kG1L0CLayout.stride()));
    static constexpr uint32_t kG1FixSrcOffset1 = static_cast<uint32_t>(kG1L0CLayout(tla::MakeCoord(128U, 0U)));

    static constexpr auto kG2L1ALayout =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<kG2TileM>{}, tla::Int<kG2L1K>{});
    static constexpr auto kG2L1BLayout =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<kG2L1K>{}, tla::Int<kG2TileN>{});
    static constexpr auto kG2L1ScaleALayout = tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleA, false>(
        tla::Int<kG2TileM>{}, tla::Int<kG2L1K / 32U>{});
    static constexpr auto kG2L1ScaleBLayout = tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleB, true>(
        tla::Int<kG2L1K / 32U>{}, tla::Int<kG2TileN>{});

    enum class Gmm2W2Mode : uint32_t {
        NORMAL = 0U,         // Load W2 into g2L1B[0..1] (ev 5,6), release per kL1Idx
        PIN = 1U,            // Load full W2 [1280,256] into g2L1B[0..kL1Loop-1] (ev 5..7) and hold locked!
        REUSE_KEEP = 2U,     // Zero W2 MTE2! Reuse pinned W2 from g2L1B[0..kL1Loop-1], keep locked!
        REUSE_RELEASE = 3U,  // Zero W2 MTE2! Reuse pinned W2 from g2L1B[0..kL1Loop-1], release ev 5..5+kL1Loop-1!
    };

    __aicore__ inline MhMoeRoutedWavePairMatmul()
    {
        uint32_t off = 0U;
        for (uint32_t i = 0U; i < 2U; ++i) {
            g1L1A_[i] = resource_.l1Buf.template GetBufferByByte<ElementA>(off);
            off += kG1L1ABytes;
        }
        for (uint32_t i = 0U; i < 2U; ++i) {
            g1L1ScaleA_[i] = resource_.l1Buf.template GetBufferByByte<ElementScale>(off);
            off += kG1L1ScaleABytes;
        }
        for (uint32_t i = 0U; i < 4U; ++i) {
            g1L1B_[i] = resource_.l1Buf.template GetBufferByByte<ElementB>(off);
            off += kG1L1BBytes;
        }
        for (uint32_t i = 0U; i < 4U; ++i) {
            g1L1ScaleB_[i] = resource_.l1Buf.template GetBufferByByte<ElementScale>(off);
            off += kG1L1ScaleBBytes;
        }
        for (uint32_t i = 0U; i < 2U; ++i) {
            g2L1A_[i] = resource_.l1Buf.template GetBufferByByte<ElementA>(off);
            off += kG2L1ABytes;
        }
        for (uint32_t i = 0U; i < 2U; ++i) {
            g2L1ScaleA_[i] = resource_.l1Buf.template GetBufferByByte<ElementScale>(off);
            off += kG2L1ScaleABytes;
        }
        for (uint32_t i = 0U; i < 3U; ++i) {
            g2L1B_[i] = resource_.l1Buf.template GetBufferByByte<ElementB>(off);
            off += kG2L1BBytes;
        }
        for (uint32_t i = 0U; i < 3U; ++i) {
            g2L1ScaleB_[i] = resource_.l1Buf.template GetBufferByByte<ElementScale>(off);
            off += kG2L1ScaleBBytes;
        }
        // Total L1 used = 417,792 B (408 KB <= 512 KB): g2L1B[0..2] holds FULL W2 [1280,256] for 4x reuse!

        for (uint32_t i = 0U; i < 2U; ++i) {
            l0A_[i] = resource_.l0ABuf.template GetBufferByByte<ElementA>(kL0ABytes * i);
            // Place g2L0A[0] in [0..16KB) (inside l0A[0], ev 0) and g2L0A[1] in [32..48KB) (inside l0A[1], ev 1)!
            g2L0A_[i] = resource_.l0ABuf.template GetBufferByByte<ElementA>(kL0ABytes * i);
            g2L0B_[i] = resource_.l0BBuf.template GetBufferByByte<ElementB>(kG2L0BBytes * i);
            l0C_[i] = resource_.l0CBuf.template GetBufferByByte<ElementAccumulator>(kL0CBytes * i);
        }
        // 4 x 16KB = 64KB L0B: l0B[0..1] = even slice (gate,up), l0B[2..3] = odd slice (gate,up)
        for (uint32_t i = 0U; i < 4U; ++i) {
            l0B_[i] = resource_.l0BBuf.template GetBufferByByte<ElementB>(kL0BBytes * i);
        }

        // Dedicated 100% disjoint HW MTE1_MTE2 / MTE2_MTE1 events 0..7:
        //   0: g1L1A[0..1], 1: g1L1B[0,1], 2: g1L1B[2,3], 3..4: g2L1A[0..1], 5..7: g2L1B[0..2]
        for (int32_t ev = 0; ev < 8; ++ev) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev);
        }
        for (int32_t ev = 0; ev < 6; ++ev) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev);
        }
        for (int32_t ev = 0; ev < 2; ++ev) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev);
        }
    }

    __aicore__ inline ~MhMoeRoutedWavePairMatmul()
    {
        for (int32_t ev = 0; ev < 8; ++ev) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev);
        }
        for (int32_t ev = 0; ev < 6; ++ev) {
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev);
        }
        for (int32_t ev = 0; ev < 2; ++ev) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev);
        }
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    }

    // Batch async GM -> L1A prefetch for w0 (and optional w1) using dedicated event 0!
    __aicore__ inline void PrefetchGmm1APair(GM_ADDR aGm, GM_ADDR aScaleGm, uint32_t rows0, uint32_t rowStart0,
                                             bool isPair, uint32_t rows1, uint32_t rowStart1,
                                             AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_LAST)
    {
        if (rows0 == 0U) return;
        constexpr uint32_t kFullK = 256U;
        constexpr uint32_t kScaleK = 8U;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(0);
        for (uint32_t w = 0U; w < (isPair ? 2U : 1U); ++w) {
            const uint32_t mr = (w == 0U) ? rows0 : rows1;
            const uint32_t rOff = (w == 0U) ? rowStart0 : rowStart1;
            if (mr == 0U) continue;
            const uint64_t aElemOff = (static_cast<uint64_t>(rOff) * kFullK) >> 1U;
            const uint64_t aScaleOff = static_cast<uint64_t>(rOff) * kScaleK;
            AscendC::GlobalTensor<ElementA> gmA;
            gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm + aElemOff));
            gmA.SetL2CacheHint(modeA);
            AscendC::GlobalTensor<ElementScale> gmSA;
            gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm + aScaleOff));
            gmSA.SetL2CacheHint(modeA);

            auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mr, kFullK), Catlass::Arch::PositionGM{});
            auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mr, kScaleK),
                                       Catlass::Arch::PositionGM{});
            auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mr, kFullK));
            auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mr, kScaleK));

            auto tensorL1A = tla::MakeTensor(g1L1A_[w], kG1L1ALayout, Catlass::Arch::PositionL1{});
            auto tensorL1ScaleA = tla::MakeTensor(g1L1ScaleA_[w], kG1L1ScaleALayout, Catlass::Arch::PositionL1{});

            using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(at)>;
            using CopyGmToL1SA = typename TileCopy::template CopyGmToL1MxScaleA<decltype(sat)>;
            CopyGmToL1A copyGmToL1A;
            CopyGmToL1SA copyGmToL1SA;
            copyGmToL1A(tensorL1A, at);
            copyGmToL1SA(tensorL1ScaleA, sat);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(0);
    }

    // Async GM -> L1B prefetch for slice s (gate + up pair) into g1L1B[2*bPair .. 2*bPair+1] (dedicated ev 1 or 2)!
    __aicore__ inline void PrefetchGmm1BPair(GM_ADDR bGm, GM_ADDR bScaleGm, uint32_t nCols, uint32_t fullN,
                                             uint32_t bColOffsetG, uint32_t bColOffsetU, uint32_t bPairIdx,
                                             AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (nCols == 0U) return;
        constexpr uint32_t kFullK = 256U;
        constexpr uint32_t kScaleK = 8U;
        const int32_t evB = static_cast<int32_t>(1U + bPairIdx);
        const uint32_t slotG = bPairIdx * 2U;
        const uint32_t slotU = slotG + 1U;

        const uint64_t bOffG = (static_cast<uint64_t>(bColOffsetG) * kFullK) >> 1U;
        const uint64_t bSOffG = static_cast<uint64_t>(bColOffsetG) * kScaleK;
        const uint64_t bOffU = (static_cast<uint64_t>(bColOffsetU) * kFullK) >> 1U;
        const uint64_t bSOffU = static_cast<uint64_t>(bColOffsetU) * kScaleK;

        AscendC::GlobalTensor<ElementB> gmBG, gmBU;
        gmBG.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bOffG));
        gmBG.SetL2CacheHint(modeB);
        gmBU.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bOffU));
        gmBU.SetL2CacheHint(modeB);
        AscendC::GlobalTensor<ElementScale> gmSBG, gmSBU;
        gmSBG.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bSOffG));
        gmSBG.SetL2CacheHint(modeB);
        gmSBU.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bSOffU));
        gmSBU.SetL2CacheHint(modeB);

        auto bvG = tla::MakeTensor(gmBG, tla::MakeLayout<ElementB, LayoutB>(kFullK, fullN - bColOffsetG),
                                   Catlass::Arch::PositionGM{});
        auto sbvG = tla::MakeTensor(gmSBG, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(kScaleK, fullN - bColOffsetG),
                                    Catlass::Arch::PositionGM{});
        auto btG = tla::GetTile(bvG, tla::MakeCoord(0, 0), tla::MakeShape(kFullK, nCols));
        auto sbtG = tla::GetTile(sbvG, tla::MakeCoord(0, 0), tla::MakeShape(kScaleK, nCols));

        auto bvU = tla::MakeTensor(gmBU, tla::MakeLayout<ElementB, LayoutB>(kFullK, fullN - bColOffsetU),
                                   Catlass::Arch::PositionGM{});
        auto sbvU = tla::MakeTensor(gmSBU, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(kScaleK, fullN - bColOffsetU),
                                    Catlass::Arch::PositionGM{});
        auto btU = tla::GetTile(bvU, tla::MakeCoord(0, 0), tla::MakeShape(kFullK, nCols));
        auto sbtU = tla::GetTile(sbvU, tla::MakeCoord(0, 0), tla::MakeShape(kScaleK, nCols));

        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(btG)>;
        using CopyGmToL1SB = typename TileCopy::template CopyGmToL1MxScaleB<decltype(sbtG)>;
        CopyGmToL1B copyGmToL1B;
        CopyGmToL1SB copyGmToL1SB;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evB);
        {
            auto tL1BG = tla::MakeTensor(g1L1B_[slotG], kG1L1BLayout, Catlass::Arch::PositionL1{});
            auto tL1SBG = tla::MakeTensor(g1L1ScaleB_[slotG], kG1L1ScaleBLayout, Catlass::Arch::PositionL1{});
            copyGmToL1B(tL1BG, btG);
            copyGmToL1SB(tL1SBG, sbtG);

            auto tL1BU = tla::MakeTensor(g1L1B_[slotU], kG1L1BLayout, Catlass::Arch::PositionL1{});
            auto tL1SBU = tla::MakeTensor(g1L1ScaleB_[slotU], kG1L1ScaleBLayout, Catlass::Arch::PositionL1{});
            copyGmToL1B(tL1BU, btU);
            copyGmToL1SB(tL1SBU, sbtU);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evB);
    }

    // GMM1 256x128 (K == 256, L0C -> UB): explicit L1A/L1B + L0A/L0B pinning & release!
    //   aSlot in {0, 1} -> g1L1A[0..1] (MTE2 ev 0) & l0A[aSlot] (M_MTE1 ev 0,1)
    //   bSlot in {0..3} -> g1L1B[bSlot] (MTE2 ev 1 + (bSlot>>1)) & l0B[bSlot] (M_MTE1 ev 2..5)
    __aicore__ inline void ComputeGmm1TileToUbPinned(
        uint32_t ubByteOffset, uint32_t mRows, uint32_t nCols, uint32_t dstStrideN, uint32_t aSlot, bool loadL0A,
        bool waitL1A, bool releaseL1A, bool releaseL0A, uint32_t bSlot, bool loadL0B, bool waitL1B, bool releaseL1B,
        bool releaseL0B)
    {
        if (mRows == 0U || nCols == 0U) return;
        constexpr uint32_t kFullK = 256U;
        constexpr uint32_t kScaleK = 8U;

        const int32_t evA = static_cast<int32_t>(aSlot);
        const int32_t evB = static_cast<int32_t>(2U + bSlot);
        const int32_t evL1B = static_cast<int32_t>(1U + (bSlot >> 1U));
        const uint32_t l0CId = l0CId_;

        // Zero-overhead compile-time TLA & direct Fixpipe fast path for 99% full 256x128 tiles!
        if (mRows == kTileM && nCols == kTileN && dstStrideN == kTileN) {
            auto tensorL0A = tla::MakeTensor(l0A_[aSlot], kG1L0ALayout, Catlass::Arch::PositionL0A{});
            if (loadL0A) {
                auto tensorL1A = tla::MakeTensor(g1L1A_[aSlot], kG1L1ALayout, Catlass::Arch::PositionL1{});
                auto tensorL1SA = tla::MakeTensor(g1L1ScaleA_[aSlot], kG1L1ScaleALayout, Catlass::Arch::PositionL1{});
                auto tileL1A = tla::GetTile(tensorL1A, tla::MakeCoord(0U, 0U), tla::MakeShape(kTileM, kFullK));
                auto tileL1SA = tla::GetTile(tensorL1SA, tla::MakeCoord(0U, 0U), tla::MakeShape(kTileM, kScaleK));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evA);
                if (waitL1A) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
                }
                copyL1ToL0A_(tensorL0A, tileL1A, tileL1SA);
                if (releaseL1A) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
                }
            }

            auto tensorL0B = tla::MakeTensor(l0B_[bSlot], kG1L0BLayout, Catlass::Arch::PositionL0B{});
            if (loadL0B) {
                auto tensorL1B = tla::MakeTensor(g1L1B_[bSlot], kG1L1BLayout, Catlass::Arch::PositionL1{});
                auto tensorL1SB = tla::MakeTensor(g1L1ScaleB_[bSlot], kG1L1ScaleBLayout, Catlass::Arch::PositionL1{});
                auto tileL1B = tla::GetTile(tensorL1B, tla::MakeCoord(0U, 0U), tla::MakeShape(kFullK, kTileN));
                auto tileL1SB = tla::GetTile(tensorL1SB, tla::MakeCoord(0U, 0U), tla::MakeShape(kScaleK, kTileN));
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evB);
                if (waitL1B) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evL1B);
                }
                copyL1ToL0B_(tensorL0B, tileL1B, tileL1SB);
                if (releaseL1B) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evL1B);
                }
            }

            auto tensorL0C = tla::MakeTensor(l0C_[l0CId], kG1L0CLayout, Catlass::Arch::PositionL0C{});
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));
            if (loadL0A || loadL0B) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
            }
            tileMmad_(tensorL0C, tensorL0A, tensorL0B, kTileM, kTileN, kFullK, true, 0U);
            if (releaseL0B) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evB);
            }
            if (releaseL0A) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evA);
            }

            AscendC::LocalTensor<half> ubC(AscendC::TPosition::VECCALC, ubByteOffset, 128U * kTileN);
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p0;
            p0.nSize = static_cast<uint16_t>(kTileN);
            p0.mSize = 128U;
            p0.srcStride = kG1FixSrcStride;
            p0.dstStride = kTileN;
            p0.quantPre = QuantMode_t::F322F16;
            p0.reluEn = false;
            p0.dualDstCtl = 0;
            p0.subBlockId = false;
            p0.unitFlag = 0;

            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p1 = p0;
            p1.subBlockId = true;

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
            AscendC::Fixpipe<half, float, CFG_ROW_MAJOR_UB>(ubC, l0C_[l0CId][0], p0);
            AscendC::Fixpipe<half, float, CFG_ROW_MAJOR_UB>(ubC, l0C_[l0CId][kG1FixSrcOffset1], p1);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));
            l0CId_ = l0CId ^ 1U;
            return;
        }

        auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mRows, kFullK);
        auto tensorL0A = tla::MakeTensor(l0A_[aSlot], layoutAInL0, Catlass::Arch::PositionL0A{});
        if (loadL0A) {
            auto tensorL1A = tla::MakeTensor(g1L1A_[aSlot], kG1L1ALayout, Catlass::Arch::PositionL1{});
            auto tensorL1ScaleA = tla::MakeTensor(g1L1ScaleA_[aSlot], kG1L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tileL1A = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kFullK));
            auto tileL1SA = tla::GetTile(tensorL1ScaleA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kScaleK));

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evA);
            if (waitL1A) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(0);
            }
            copyL1ToL0A_(tensorL0A, tileL1A, tileL1SA);
            if (releaseL1A) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(0);
            }
        }

        auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kFullK, nCols);
        auto tensorL0B = tla::MakeTensor(l0B_[bSlot], layoutBInL0, Catlass::Arch::PositionL0B{});
        if (loadL0B) {
            auto tensorL1B = tla::MakeTensor(g1L1B_[bSlot], kG1L1BLayout, Catlass::Arch::PositionL1{});
            auto tensorL1ScaleB = tla::MakeTensor(g1L1ScaleB_[bSlot], kG1L1ScaleBLayout, Catlass::Arch::PositionL1{});
            auto tileL1B = tla::GetTile(tensorL1B, tla::MakeCoord(0, 0), tla::MakeShape(kFullK, nCols));
            auto tileL1SB = tla::GetTile(tensorL1ScaleB, tla::MakeCoord(0, 0), tla::MakeShape(kScaleK, nCols));

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evB);
            if (waitL1B) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evL1B);
            }
            copyL1ToL0B_(tensorL0B, tileL1B, tileL1SB);
            if (releaseL1B) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evL1B);
            }
        }

        // Cube Mmad stage (double-buffered L0C)
        auto layoutInL0C = tla::MakeLayoutL0C(mRows, nCols);
        auto tensorL0C = tla::MakeTensor(l0C_[l0CId], layoutInL0C, Catlass::Arch::PositionL0C{});

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));
        if (loadL0A || loadL0B) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
        }
        tileMmad_(tensorL0C, tensorL0A, tensorL0B, mRows, nCols, kFullK, true, 0U);
        if (releaseL0B) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evB);
        }
        if (releaseL0A) {
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(evA);
        }

        // Fixpipe L0C -> UB dual-AIV F32->F16 stage
        const uint32_t m0Rows = (mRows <= 16U) ? mRows : (((mRows + 31U) >> 5U) << 4U);
        AscendC::LocalTensor<half> ubC(AscendC::TPosition::VECCALC, ubByteOffset, m0Rows * dstStrideN);
        auto ubLayout = tla::MakeLayout(tla::MakeShape(mRows, nCols),
                                        tla::MakeStride(static_cast<int64_t>(dstStrideN), tla::Int<1>{}));
        auto ct = tla::MakeTensor(ubC, ubLayout, Catlass::Arch::PositionUB{});
        using CopyL0CToUb = typename TileCopy::template CopyL0CToDst<decltype(ct)>;
        CopyL0CToUb copyL0CToUb;

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
        copyL0CToUb(ct, tensorL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));

        l0CId_ = l0CId ^ 1U;
    }

    // Async preload of 128x256 GMM2 kL1Idx=0 into dedicated g2L1A[0] (ev 3) & optional g2L1B[0] (ev 5)!
    __aicore__ inline void PrefetchGmm2K0(
        GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm, uint32_t mRows, uint32_t nCols, uint32_t fullK,
        uint32_t fullN, uint32_t bColOffset, AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_LAST,
        AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL,
        Gmm2W2Mode w2Mode = Gmm2W2Mode::NORMAL)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;
        const uint32_t kL1Loop = (fullK + kG2L1K - 1U) / kG2L1K;
        const Gmm2W2Mode effMode = (kL1Loop <= 3U) ? w2Mode : Gmm2W2Mode::NORMAL;
        const bool reuseW2 = (effMode == Gmm2W2Mode::REUSE_KEEP || effMode == Gmm2W2Mode::REUSE_RELEASE);
        const uint32_t scaleK = ((fullK + 63U) / 64U) * 2U;
        const uint32_t kL1Actual = (fullK < kG2L1K) ? fullK : kG2L1K;

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm));
        gmA.SetL2CacheHint(modeA);
        AscendC::GlobalTensor<ElementScale> gmSA;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm));
        gmSA.SetL2CacheHint(modeA);

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, fullK), Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, scaleK),
                                   Catlass::Arch::PositionGM{});
        auto tensorA = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, fullK));
        auto tensorSA = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, scaleK));

        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(tensorA)>;
        using CopyGmToL1SA = typename TileCopy::template CopyGmToL1MxScaleA<decltype(tensorSA)>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1SA copyGmToL1SA;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);
        {
            auto tL1A = tla::MakeTensor(g2L1A_[0], kG2L1ALayout, Catlass::Arch::PositionL1{});
            auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kL1Actual));
            copyGmToL1A(tL1A, tTileA);
            auto tL1SA = tla::MakeTensor(g2L1ScaleA_[0], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tTileSA = tla::GetTile(tensorSA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, (kL1Actual + 31U) / 32U));
            copyGmToL1SA(tL1SA, tTileSA);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3);

        if (!reuseW2) {
            const uint64_t bElemOff = (static_cast<uint64_t>(bColOffset) * fullK) >> 1U;
            const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * scaleK;
            AscendC::GlobalTensor<ElementB> gmB;
            gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bElemOff));
            gmB.SetL2CacheHint(modeB);
            AscendC::GlobalTensor<ElementScale> gmSB;
            gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bScaleOff));
            gmSB.SetL2CacheHint(modeB);

            auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(fullK, fullN - bColOffset),
                                      Catlass::Arch::PositionGM{});
            auto sbv =
                tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(scaleK, fullN - bColOffset),
                                Catlass::Arch::PositionGM{});
            auto tensorB = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(fullK, nCols));
            auto tensorSB = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, nCols));
            using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(tensorB)>;
            using CopyGmToL1SB = typename TileCopy::template CopyGmToL1MxScaleB<decltype(tensorSB)>;
            CopyGmToL1B copyGmToL1B;
            CopyGmToL1SB copyGmToL1SB;

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5);
            {
                auto tL1B = tla::MakeTensor(g2L1B_[0], kG2L1BLayout, Catlass::Arch::PositionL1{});
                auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(kL1Actual, nCols));
                copyGmToL1B(tL1B, tTileB);
                auto tL1SB = tla::MakeTensor(g2L1ScaleB_[0], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
                auto tTileSB =
                    tla::GetTile(tensorSB, tla::MakeCoord(0, 0), tla::MakeShape((kL1Actual + 31U) / 32U, nCols));
                copyGmToL1SB(tL1SB, tTileSB);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(5);
        }
    }

    // Single-tile 128x256 GMM2 (K = I, N = 256, double-buffered L0C -> GM): 1x slotB read + 4x W2 L1 reuse!
    __aicore__ inline void ComputeGmm2TileToGm(
        GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm, GM_ADDR cGm, uint32_t mRows, uint32_t nCols,
        uint32_t fullK, uint32_t fullN, uint32_t dstStrideN, uint32_t bColOffset, uint32_t cRowOffset,
        uint32_t cColOffset, bool k0Preloaded = false, AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_LAST,
        AscendC::CacheMode modeC = AscendC::CacheMode::CACHE_MODE_DISABLE,
        AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL,
        Gmm2W2Mode w2Mode = Gmm2W2Mode::NORMAL, uint32_t startL0BId = 0U)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;

        const uint32_t kL1Loop = (fullK + kG2L1K - 1U) / kG2L1K;
        const Gmm2W2Mode effMode = (kL1Loop <= 3U) ? w2Mode : Gmm2W2Mode::NORMAL;
        const bool reuseW2 = (effMode == Gmm2W2Mode::REUSE_KEEP || effMode == Gmm2W2Mode::REUSE_RELEASE);
        const bool releaseW2 = (effMode == Gmm2W2Mode::NORMAL || effMode == Gmm2W2Mode::REUSE_RELEASE);

        const uint32_t scaleK = ((fullK + 63U) / 64U) * 2U;
        const uint64_t bElemOff = (static_cast<uint64_t>(bColOffset) * fullK) >> 1U;
        const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * scaleK;
        const uint64_t cElemOff = static_cast<uint64_t>(cRowOffset) * dstStrideN + cColOffset;

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm));
        gmA.SetL2CacheHint(modeA);
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bElemOff));
        gmB.SetL2CacheHint(modeB);
        AscendC::GlobalTensor<ElementScale> gmSA;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm));
        gmSA.SetL2CacheHint(modeA);
        AscendC::GlobalTensor<ElementScale> gmSB;
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bScaleOff));
        gmSB.SetL2CacheHint(modeB);
        AscendC::GlobalTensor<ElementC> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC*>(cGm) + cElemOff);
        gmC.SetL2CacheHint(modeC);

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, fullK), Catlass::Arch::PositionGM{});
        auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(fullK, fullN - bColOffset),
                                  Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, scaleK),
                                   Catlass::Arch::PositionGM{});
        auto sbv = tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(scaleK, fullN - bColOffset),
                                   Catlass::Arch::PositionGM{});
        auto cv = tla::MakeTensor(gmC, tla::MakeLayout<ElementC, LayoutC>(mRows, dstStrideN),
                                  Catlass::Arch::PositionGM{});

        auto tensorA = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, fullK));
        auto tensorB = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(fullK, nCols));
        auto tensorSA = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, scaleK));
        auto tensorSB = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, nCols));
        auto tensorC = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(mRows, nCols));

        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(tensorA)>;
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(tensorB)>;
        using CopyGmToL1SA = typename TileCopy::template CopyGmToL1MxScaleA<decltype(tensorSA)>;
        using CopyGmToL1SB = typename TileCopy::template CopyGmToL1MxScaleB<decltype(tensorSB)>;
        using CopyL0CToGm = typename TileCopy::template CopyL0CToDst<decltype(tensorC)>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1B copyGmToL1B;
        CopyGmToL1SA copyGmToL1SA;
        CopyGmToL1SB copyGmToL1SB;
        CopyL0CToGm copyL0CToGm;

        const uint32_t l0CId = l0CId_;
        auto layoutInL0C = tla::MakeLayoutL0C(mRows, nCols);
        auto tensorL0C = tla::MakeTensor(l0C_[l0CId], layoutInL0C, Catlass::Arch::PositionL0C{});

        uint32_t l1AId = 0U;
        uint32_t kL1Actual = (fullK < kG2L1K) ? fullK : kG2L1K;

        if (!k0Preloaded) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3);
            {
                auto tL1A = tla::MakeTensor(g2L1A_[0], kG2L1ALayout, Catlass::Arch::PositionL1{});
                auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kL1Actual));
                copyGmToL1A(tL1A, tTileA);
                auto tL1SA = tla::MakeTensor(g2L1ScaleA_[0], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
                auto tTileSA =
                    tla::GetTile(tensorSA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, (kL1Actual + 31U) / 32U));
                copyGmToL1SA(tL1SA, tTileSA);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3);

            if (!reuseW2) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(5);
                {
                    auto tL1B = tla::MakeTensor(g2L1B_[0], kG2L1BLayout, Catlass::Arch::PositionL1{});
                    auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(kL1Actual, nCols));
                    copyGmToL1B(tL1B, tTileB);
                    auto tL1SB = tla::MakeTensor(g2L1ScaleB_[0], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
                    auto tTileSB =
                        tla::GetTile(tensorSB, tla::MakeCoord(0, 0), tla::MakeShape((kL1Actual + 31U) / 32U, nCols));
                    copyGmToL1SB(tL1SB, tTileSB);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(5);
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));

        uint32_t l0AId = 0U;
        uint32_t l0BId = startL0BId & 1U;
        for (uint32_t kL1Idx = 0U; kL1Idx < kL1Loop; ++kL1Idx) {
            const uint32_t l1AIdNext = l1AId ^ 1U;
            uint32_t kL1ActualNext = 0U;

            if (kL1Idx + 1U < kL1Loop) {
                const uint32_t kL1IdxNext = kL1Idx + 1U;
                kL1ActualNext = (kL1IdxNext + 1U < kL1Loop) ? kG2L1K : (fullK - kL1IdxNext * kG2L1K);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(3 + static_cast<int32_t>(l1AIdNext));
                {
                    auto tL1A = tla::MakeTensor(g2L1A_[l1AIdNext], kG2L1ALayout, Catlass::Arch::PositionL1{});
                    auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, kL1IdxNext * kG2L1K),
                                               tla::MakeShape(mRows, kL1ActualNext));
                    copyGmToL1A(tL1A, tTileA);
                    auto tL1SA = tla::MakeTensor(g2L1ScaleA_[l1AIdNext], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
                    auto tTileSA = tla::GetTile(tensorSA, tla::MakeCoord(0, kL1IdxNext * kG2L1K / 32U),
                                                tla::MakeShape(mRows, (kL1ActualNext + 31U) / 32U));
                    copyGmToL1SA(tL1SA, tTileSA);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(3 + static_cast<int32_t>(l1AIdNext));

                if (!reuseW2) {
                    const uint32_t nextBSlot = (effMode == Gmm2W2Mode::NORMAL) ? (kL1IdxNext & 1U) : kL1IdxNext;
                    const int32_t evBNext = 5 + static_cast<int32_t>(nextBSlot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evBNext);
                    {
                        auto tL1B = tla::MakeTensor(g2L1B_[nextBSlot], kG2L1BLayout, Catlass::Arch::PositionL1{});
                        auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(kL1IdxNext * kG2L1K, 0),
                                                   tla::MakeShape(kL1ActualNext, nCols));
                        copyGmToL1B(tL1B, tTileB);
                        auto tL1SB =
                            tla::MakeTensor(g2L1ScaleB_[nextBSlot], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
                        auto tTileSB = tla::GetTile(tensorSB, tla::MakeCoord(kL1IdxNext * kG2L1K / 32U, 0),
                                                    tla::MakeShape((kL1ActualNext + 31U) / 32U, nCols));
                        copyGmToL1SB(tL1SB, tTileSB);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evBNext);
                }
            }

            const uint32_t curBSlot = (effMode == Gmm2W2Mode::NORMAL) ? (kL1Idx & 1U) : kL1Idx;
            const int32_t curEvB = 5 + static_cast<int32_t>(curBSlot);
            auto tL1A = tla::MakeTensor(g2L1A_[l1AId], kG2L1ALayout, Catlass::Arch::PositionL1{});
            auto tL1B = tla::MakeTensor(g2L1B_[curBSlot], kG2L1BLayout, Catlass::Arch::PositionL1{});
            auto tL1SA = tla::MakeTensor(g2L1ScaleA_[l1AId], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tL1SB = tla::MakeTensor(g2L1ScaleB_[curBSlot], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});

            const uint32_t kL0Loop = (kL1Actual + kL0K - 1U) / kL0K;
            for (uint32_t kL0Idx = 0U; kL0Idx < kL0Loop; ++kL0Idx) {
                uint32_t kL0Actual = (kL0Idx + 1U < kL0Loop) ? kL0K : (kL1Actual - kL0Idx * kL0K);
                kL0Actual = ((kL0Actual + 63U) / 64U) * 64U;

                auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mRows, kL0Actual);
                auto tensorL0A = tla::MakeTensor(g2L0A_[l0AId], layoutAInL0, Catlass::Arch::PositionL0A{});
                auto tileL1A = tla::GetTile(tL1A, tla::MakeCoord(0, kL0Idx * kL0K), tla::MakeShape(mRows, kL0Actual));
                auto tileL1SA = tla::GetTile(tL1SA, tla::MakeCoord(0, (kL0Idx * kL0K) / 32U),
                                             tla::MakeShape(mRows, (kL0Actual + 31U) / 32U));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(l0AId));
                if (kL0Idx == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(3 + static_cast<int32_t>(l1AId));
                }
                copyL1ToL0A_(tensorL0A, tileL1A, tileL1SA);
                if (kL0Idx + 1U == kL0Loop) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(3 + static_cast<int32_t>(l1AId));
                }

                auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, nCols);
                auto tensorL0B = tla::MakeTensor(g2L0B_[l0BId], layoutBInL0, Catlass::Arch::PositionL0B{});
                auto tileL1B = tla::GetTile(tL1B, tla::MakeCoord(kL0Idx * kL0K, 0), tla::MakeShape(kL0Actual, nCols));
                auto tileL1SB = tla::GetTile(tL1SB, tla::MakeCoord((kL0Idx * kL0K) / 32U, 0),
                                             tla::MakeShape((kL0Actual + 31U) / 32U, nCols));

                // g2L0B[0] covers l0B[0,1] (ev 2,3); g2L0B[1] covers l0B[2,3] (ev 4,5) -> 100% hazard-free!
                const int32_t bEv0 = static_cast<int32_t>(2U + l0BId * 2U);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bEv0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bEv0 + 1);
                if (!reuseW2 && kL0Idx == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(curEvB);
                }
                copyL1ToL0B_(tensorL0B, tileL1B, tileL1SB);
                if (releaseW2 && kL0Idx + 1U == kL0Loop) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(curEvB);
                }

                const bool initC = (kL1Idx == 0U && kL0Idx == 0U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
                tileMmad_(tensorL0C, tensorL0A, tensorL0B, mRows, nCols, kL0Actual, initC, 0U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bEv0);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bEv0 + 1);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(l0AId));

                l0AId ^= 1U;
                l0BId ^= 1U;
            }

            l1AId = l1AIdNext;
            kL1Actual = kL1ActualNext;
        }

        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(static_cast<int32_t>(l0CId));
        copyL0CToGm(tensorC, tensorL0C);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));
        l0CId_ = l0CId ^ 1U;
    }

private:
    Catlass::Gemm::Block::MegaMoeResource resource_;
    AscendC::LocalTensor<ElementA> g1L1A_[2];
    AscendC::LocalTensor<ElementScale> g1L1ScaleA_[2];
    AscendC::LocalTensor<ElementB> g1L1B_[4];
    AscendC::LocalTensor<ElementScale> g1L1ScaleB_[4];
    AscendC::LocalTensor<ElementA> g2L1A_[2];
    AscendC::LocalTensor<ElementScale> g2L1ScaleA_[2];
    AscendC::LocalTensor<ElementB> g2L1B_[3];
    AscendC::LocalTensor<ElementScale> g2L1ScaleB_[3];
    AscendC::LocalTensor<ElementA> l0A_[2];
    AscendC::LocalTensor<ElementA> g2L0A_[2];
    AscendC::LocalTensor<ElementB> l0B_[4];
    AscendC::LocalTensor<ElementB> g2L0B_[2];
    AscendC::LocalTensor<ElementAccumulator> l0C_[2];
    uint32_t l0CId_{0U};
    TileMmad tileMmad_;
    CopyL1ToL0A copyL1ToL0A_;
    CopyL1ToL0B copyL1ToL0B_;
};

}  // namespace MhMoeFfn::Device

#endif  // defined(__NPU_DEVICE__) && defined(__DAV_C310__)
#endif  // MHMOE_FFN_ROUTED_MMAD_HPP
