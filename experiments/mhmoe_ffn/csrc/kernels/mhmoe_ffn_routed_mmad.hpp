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
    static constexpr uint32_t kL0K = 256U;
    static constexpr uint32_t kG1L1K = 256U;
    static constexpr uint32_t kG2L1K = 512U;
    static constexpr uint32_t kG2ScaleFactorK = 2U;
    static constexpr uint32_t kL0CStages = 2U;

    // L1 tile byte sizes (total = 352 KB <= 512 KB!)
    static constexpr uint32_t kG1L1ABytes = kTileM * kG1L1K / 2U;             // 32 KB
    static constexpr uint32_t kG1L1ScaleABytes = kTileM * (kG1L1K / 32U);     // 2 KB
    static constexpr uint32_t kG1L1BBytes = kG1L1K * kTileN / 2U;             // 16 KB
    static constexpr uint32_t kG1L1ScaleBBytes = (kG1L1K / 32U) * kTileN;     // 1 KB
    static constexpr uint32_t kG2L1ABytes = kTileM * kG2L1K / 2U;             // 64 KB
    static constexpr uint32_t kG2L1ScaleABytes = kTileM * (kG2L1K / 32U) * kG2ScaleFactorK;  // 8 KB
    static constexpr uint32_t kG2L1BBytes = kG2L1K * kTileN / 2U;             // 32 KB
    static constexpr uint32_t kG2L1ScaleBBytes = (kG2L1K / 32U) * kTileN * kG2ScaleFactorK;  // 4 KB

    // L0 tile byte sizes
    static constexpr uint32_t kL0ABytes = kTileM * kL0K / 2U;                 // 32 KB
    static constexpr uint32_t kL0BBytes = kL0K * kTileN / 2U;                 // 16 KB (4 slots = 64 KB)
    static constexpr uint32_t kL0CBytes = kTileM * kTileN * sizeof(float);    // 128 KB (2 slots = 256 KB)

    static constexpr auto kG1L1ALayout =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<kTileM>{}, tla::Int<kG1L1K>{});
    static constexpr auto kG1L1BLayout =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<kG1L1K>{}, tla::Int<kTileN>{});
    static constexpr auto kG1L1ScaleALayout =
        tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleA, false>(tla::Int<kTileM>{}, tla::Int<kG1L1K / 32U>{});
    static constexpr auto kG1L1ScaleBLayout =
        tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleB, true>(tla::Int<kG1L1K / 32U>{}, tla::Int<kTileN>{});

    static constexpr auto kG2L1ALayout =
        tla::MakeLayout<ElementA, LayoutTagL1A>(tla::Int<kTileM>{}, tla::Int<kG2L1K>{});
    static constexpr auto kG2L1BLayout =
        tla::MakeLayout<ElementB, LayoutTagL1B>(tla::Int<kG2L1K>{}, tla::Int<kTileN>{});
    static constexpr auto kG2L1ScaleALayout = tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleA, false>(
        tla::Int<kTileM>{}, tla::Int<(kG2L1K / 32U) * kG2ScaleFactorK>{});
    static constexpr auto kG2L1ScaleBLayout = tla::MakeMxScaleLayout<ElementScale, LayoutTagL1MxScaleB, true>(
        tla::Int<(kG2L1K / 32U) * kG2ScaleFactorK>{}, tla::Int<kTileN>{});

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
        for (uint32_t i = 0U; i < 2U; ++i) {
            g2L1B_[i] = resource_.l1Buf.template GetBufferByByte<ElementB>(off);
            off += kG2L1BBytes;
        }
        for (uint32_t i = 0U; i < 2U; ++i) {
            g2L1ScaleB_[i] = resource_.l1Buf.template GetBufferByByte<ElementScale>(off);
            off += kG2L1ScaleBBytes;
        }
        // Total L1 used = 360,448 B (352 KB <= 512 KB)

        for (uint32_t i = 0U; i < 2U; ++i) {
            l0A_[i] = resource_.l0ABuf.template GetBufferByByte<ElementA>(kL0ABytes * i);
            l0C_[i] = resource_.l0CBuf.template GetBufferByByte<ElementAccumulator>(kL0CBytes * i);
        }
        // 4 x 16KB = 64KB L0B: l0B[0..1] = slice s (gate,up), l0B[2..3] = slice s+1 (gate,up)
        for (uint32_t i = 0U; i < 4U; ++i) {
            l0B_[i] = resource_.l0BBuf.template GetBufferByByte<ElementB>(kL0BBytes * i);
        }

        // Initialize all hardware pipe events cleanly
        for (int32_t ev = 0; ev < 6; ++ev) {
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
        for (int32_t ev = 0; ev < 6; ++ev) {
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

    // Async GM -> L1A prefetch for GMM1 (K == 256): issues MTE2 DMA ahead of MTE1!
    __aicore__ inline void PrefetchGmm1A(GM_ADDR aGm, GM_ADDR aScaleGm, uint32_t mRows, uint32_t aRowOffset,
                                         uint32_t aSlot, AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_LAST)
    {
        if (mRows == 0U) return;
        constexpr uint32_t kFullK = 256U;
        constexpr uint32_t kScaleK = 8U;
        const int32_t evA = static_cast<int32_t>(aSlot);

        const uint64_t aElemOff = (static_cast<uint64_t>(aRowOffset) * kFullK) >> 1U;
        const uint64_t aScaleOff = static_cast<uint64_t>(aRowOffset) * kScaleK;
        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm + aElemOff));
        gmA.SetL2CacheHint(modeA);
        AscendC::GlobalTensor<ElementScale> gmSA;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm + aScaleOff));
        gmSA.SetL2CacheHint(modeA);

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, kFullK), Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, kScaleK),
                                   Catlass::Arch::PositionGM{});
        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kFullK));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kScaleK));

        auto tensorL1A = tla::MakeTensor(g1L1A_[aSlot], kG1L1ALayout, Catlass::Arch::PositionL1{});
        auto tensorL1ScaleA = tla::MakeTensor(g1L1ScaleA_[aSlot], kG1L1ScaleALayout, Catlass::Arch::PositionL1{});

        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(at)>;
        using CopyGmToL1SA = typename TileCopy::template CopyGmToL1MxScaleA<decltype(sat)>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1SA copyGmToL1SA;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evA);
        copyGmToL1A(tensorL1A, at);
        copyGmToL1SA(tensorL1ScaleA, sat);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evA);
    }

    // Async GM -> L1B prefetch for GMM1 (K == 256): issues MTE2 DMA into g1L1B[bSlot] ahead of MTE1!
    __aicore__ inline void PrefetchGmm1B(GM_ADDR bGm, GM_ADDR bScaleGm, uint32_t nCols, uint32_t fullN,
                                         uint32_t bColOffset, uint32_t bSlot,
                                         AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (nCols == 0U) return;
        constexpr uint32_t kFullK = 256U;
        constexpr uint32_t kScaleK = 8U;
        const int32_t evB = static_cast<int32_t>(2U + bSlot);

        const uint64_t bElemOff = (static_cast<uint64_t>(bColOffset) * kFullK) >> 1U;
        const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * kScaleK;
        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bElemOff));
        gmB.SetL2CacheHint(modeB);
        AscendC::GlobalTensor<ElementScale> gmSB;
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bScaleOff));
        gmSB.SetL2CacheHint(modeB);

        auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(kFullK, fullN - bColOffset),
                                  Catlass::Arch::PositionGM{});
        auto sbv = tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(kScaleK, fullN - bColOffset),
                                   Catlass::Arch::PositionGM{});
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(kFullK, nCols));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(kScaleK, nCols));

        auto tensorL1B = tla::MakeTensor(g1L1B_[bSlot], kG1L1BLayout, Catlass::Arch::PositionL1{});
        auto tensorL1ScaleB = tla::MakeTensor(g1L1ScaleB_[bSlot], kG1L1ScaleBLayout, Catlass::Arch::PositionL1{});

        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(bt)>;
        using CopyGmToL1SB = typename TileCopy::template CopyGmToL1MxScaleB<decltype(sbt)>;
        CopyGmToL1B copyGmToL1B;
        CopyGmToL1SB copyGmToL1SB;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(evB);
        copyGmToL1B(tensorL1B, bt);
        copyGmToL1SB(tensorL1ScaleB, sbt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(evB);
    }

    // GMM1 (K == 256, L0C -> UB): explicit L1A/L1B + L0A/L0B pinning & release!
    //   aSlot in {0, 1} -> g1L1A[aSlot] (MTE2 ev 0,1) & l0A[aSlot] (M_MTE1 ev 0,1)
    //   bSlot in {0..3} -> g1L1B[bSlot] (MTE2 ev 2..5) & l0B[bSlot] (M_MTE1 ev 2..5)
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
        const uint32_t l0CId = l0CId_;

        auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mRows, kFullK);
        auto tensorL0A = tla::MakeTensor(l0A_[aSlot], layoutAInL0, Catlass::Arch::PositionL0A{});
        if (loadL0A) {
            auto tensorL1A = tla::MakeTensor(g1L1A_[aSlot], kG1L1ALayout, Catlass::Arch::PositionL1{});
            auto tensorL1ScaleA = tla::MakeTensor(g1L1ScaleA_[aSlot], kG1L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tileL1A = tla::GetTile(tensorL1A, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kFullK));
            auto tileL1SA = tla::GetTile(tensorL1ScaleA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kScaleK));

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(evA);
            if (waitL1A) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evA);
            }
            copyL1ToL0A_(tensorL0A, tileL1A, tileL1SA);
            if (releaseL1A) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evA);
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
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(evB);
            }
            copyL1ToL0B_(tensorL0B, tileL1B, tileL1SB);
            if (releaseL1B) {
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(evB);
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

    // Async preload of GMM2 kL1Idx=0 (slotB + W2) into disjoint g2L1A[0] (ev 2) & g2L1B[0] (ev 4)
    // Run on PIPE_MTE2 in parallel with w1_gate/w1_up Mmad -> eliminates 100% of GMM2 cold-start stalls!
    __aicore__ inline void PrefetchGmm2K0(
        GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm, uint32_t mRows, uint32_t nCols, uint32_t fullK,
        uint32_t fullN, uint32_t bColOffset, AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_NORMAL,
        AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;
        const uint32_t scaleK = ((fullK + 63U) / 64U) * 2U;
        const uint64_t bElemOff = (static_cast<uint64_t>(bColOffset) * fullK) >> 1U;
        const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * scaleK;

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

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, fullK), Catlass::Arch::PositionGM{});
        auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(fullK, fullN - bColOffset),
                                  Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, scaleK),
                                   Catlass::Arch::PositionGM{});
        auto sbv = tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(scaleK, fullN - bColOffset),
                                   Catlass::Arch::PositionGM{});
        auto tensorA = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, fullK));
        auto tensorB = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(fullK, nCols));
        auto tensorSA = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, scaleK));
        auto tensorSB = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, nCols));

        using CopyGmToL1A = typename TileCopy::template CopyGmToL1A<decltype(tensorA)>;
        using CopyGmToL1B = typename TileCopy::template CopyGmToL1B<decltype(tensorB)>;
        using CopyGmToL1SA = typename TileCopy::template CopyGmToL1MxScaleA<decltype(tensorSA)>;
        using CopyGmToL1SB = typename TileCopy::template CopyGmToL1MxScaleB<decltype(tensorSB)>;
        CopyGmToL1A copyGmToL1A;
        CopyGmToL1B copyGmToL1B;
        CopyGmToL1SA copyGmToL1SA;
        CopyGmToL1SB copyGmToL1SB;

        const uint32_t l1ScaleTileK = kG2L1K * kG2ScaleFactorK;
        const uint32_t kL1Actual = (fullK < kG2L1K) ? fullK : kG2L1K;
        const uint32_t kL1ScaleActual = (fullK < l1ScaleTileK) ? fullK : l1ScaleTileK;

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2);
        {
            auto tL1A = tla::MakeTensor(g2L1A_[0], kG2L1ALayout, Catlass::Arch::PositionL1{});
            auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kL1Actual));
            copyGmToL1A(tL1A, tTileA);
            auto tL1SA = tla::MakeTensor(g2L1ScaleA_[0], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tTileSA =
                tla::GetTile(tensorSA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, (kL1ScaleActual + 31U) / 32U));
            copyGmToL1SA(tL1SA, tTileSA);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2);

        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4);
        {
            auto tL1B = tla::MakeTensor(g2L1B_[0], kG2L1BLayout, Catlass::Arch::PositionL1{});
            auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(kL1Actual, nCols));
            copyGmToL1B(tL1B, tTileB);
            auto tL1SB = tla::MakeTensor(g2L1ScaleB_[0], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
            auto tTileSB =
                tla::GetTile(tensorSB, tla::MakeCoord(0, 0), tla::MakeShape((kL1ScaleActual + 31U) / 32U, nCols));
            copyGmToL1SB(tL1SB, tTileSB);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(4);
    }

    // GMM2 (K = I, N <= 128, double-buffered L0C -> GM): ZERO L0C drain! Optional preloaded kL1Idx=0!
    __aicore__ inline void ComputeGmm2TileToGm(
        GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm, GM_ADDR cGm, uint32_t mRows, uint32_t nCols,
        uint32_t fullK, uint32_t fullN, uint32_t dstStrideN, uint32_t bColOffset, uint32_t cRowOffset,
        uint32_t cColOffset, bool k0Preloaded = false, AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_NORMAL,
        AscendC::CacheMode modeC = AscendC::CacheMode::CACHE_MODE_DISABLE,
        AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;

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
        uint32_t l1BId = 0U;
        uint32_t l1ScaleAId = 0U;
        uint32_t l1ScaleBId = 0U;

        const uint32_t kL1Loop = (fullK + kG2L1K - 1U) / kG2L1K;
        const uint32_t kL1ScaleLoop = (kL1Loop + kG2ScaleFactorK - 1U) / kG2ScaleFactorK;
        const uint32_t l1ScaleTileK = kG2L1K * kG2ScaleFactorK;
        uint32_t kL1Actual = (fullK < kG2L1K) ? fullK : kG2L1K;
        const uint32_t kL1ScaleActual = (fullK < l1ScaleTileK) ? fullK : l1ScaleTileK;

        if (!k0Preloaded) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2 + static_cast<int32_t>(l1AId));
            {
                auto tL1A = tla::MakeTensor(g2L1A_[l1AId], kG2L1ALayout, Catlass::Arch::PositionL1{});
                auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, kL1Actual));
                copyGmToL1A(tL1A, tTileA);
                auto tL1SA = tla::MakeTensor(g2L1ScaleA_[l1ScaleAId], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
                auto tTileSA =
                    tla::GetTile(tensorSA, tla::MakeCoord(0, 0), tla::MakeShape(mRows, (kL1ScaleActual + 31U) / 32U));
                copyGmToL1SA(tL1SA, tTileSA);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + static_cast<int32_t>(l1AId));

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4 + static_cast<int32_t>(l1BId));
            {
                auto tL1B = tla::MakeTensor(g2L1B_[l1BId], kG2L1BLayout, Catlass::Arch::PositionL1{});
                auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(0, 0), tla::MakeShape(kL1Actual, nCols));
                copyGmToL1B(tL1B, tTileB);
                auto tL1SB = tla::MakeTensor(g2L1ScaleB_[l1ScaleBId], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
                auto tTileSB =
                    tla::GetTile(tensorSB, tla::MakeCoord(0, 0), tla::MakeShape((kL1ScaleActual + 31U) / 32U, nCols));
                copyGmToL1SB(tL1SB, tTileSB);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(4 + static_cast<int32_t>(l1BId));
        }

        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(static_cast<int32_t>(l0CId));

        uint32_t l0AId = 0U;
        uint32_t l0BId = 0U;
        for (uint32_t kL1Idx = 0U; kL1Idx < kL1Loop; ++kL1Idx) {
            const uint32_t l1AIdNext = l1AId ^ 1U;
            const uint32_t l1BIdNext = l1BId ^ 1U;
            const uint32_t l1ScaleAIdNext = l1ScaleAId ^ 1U;
            const uint32_t l1ScaleBIdNext = l1ScaleBId ^ 1U;
            uint32_t kL1ActualNext = 0U;

            if (kL1Idx + 1U < kL1Loop) {
                const uint32_t kL1IdxNext = kL1Idx + 1U;
                kL1ActualNext = (kL1IdxNext + 1U < kL1Loop) ? kG2L1K : (fullK - kL1IdxNext * kG2L1K);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(2 + static_cast<int32_t>(l1AIdNext));
                {
                    auto tL1A = tla::MakeTensor(g2L1A_[l1AIdNext], kG2L1ALayout, Catlass::Arch::PositionL1{});
                    auto tTileA = tla::GetTile(tensorA, tla::MakeCoord(0, kL1IdxNext * kG2L1K),
                                               tla::MakeShape(mRows, kL1ActualNext));
                    copyGmToL1A(tL1A, tTileA);
                    if ((kL1IdxNext % kG2ScaleFactorK) == 0U) {
                        const uint32_t kScIdx = kL1IdxNext / kG2ScaleFactorK;
                        const uint32_t kScAct =
                            (kScIdx + 1U < kL1ScaleLoop) ? l1ScaleTileK : (fullK - kScIdx * l1ScaleTileK);
                        auto tL1SA =
                            tla::MakeTensor(g2L1ScaleA_[l1ScaleAIdNext], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
                        auto tTileSA = tla::GetTile(tensorSA, tla::MakeCoord(0, kScIdx * l1ScaleTileK / 32U),
                                                    tla::MakeShape(mRows, (kScAct + 31U) / 32U));
                        copyGmToL1SA(tL1SA, tTileSA);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(2 + static_cast<int32_t>(l1AIdNext));

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(4 + static_cast<int32_t>(l1BIdNext));
                {
                    auto tL1B = tla::MakeTensor(g2L1B_[l1BIdNext], kG2L1BLayout, Catlass::Arch::PositionL1{});
                    auto tTileB = tla::GetTile(tensorB, tla::MakeCoord(kL1IdxNext * kG2L1K, 0),
                                               tla::MakeShape(kL1ActualNext, nCols));
                    copyGmToL1B(tL1B, tTileB);
                    if ((kL1IdxNext % kG2ScaleFactorK) == 0U) {
                        const uint32_t kScIdx = kL1IdxNext / kG2ScaleFactorK;
                        const uint32_t kScAct =
                            (kScIdx + 1U < kL1ScaleLoop) ? l1ScaleTileK : (fullK - kScIdx * l1ScaleTileK);
                        auto tL1SB =
                            tla::MakeTensor(g2L1ScaleB_[l1ScaleBIdNext], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});
                        auto tTileSB = tla::GetTile(tensorSB, tla::MakeCoord(kScIdx * l1ScaleTileK / 32U, 0),
                                                    tla::MakeShape((kScAct + 31U) / 32U, nCols));
                        copyGmToL1SB(tL1SB, tTileSB);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(4 + static_cast<int32_t>(l1BIdNext));
            }

            auto tL1A = tla::MakeTensor(g2L1A_[l1AId], kG2L1ALayout, Catlass::Arch::PositionL1{});
            auto tL1B = tla::MakeTensor(g2L1B_[l1BId], kG2L1BLayout, Catlass::Arch::PositionL1{});
            auto tL1SA = tla::MakeTensor(g2L1ScaleA_[l1ScaleAId], kG2L1ScaleALayout, Catlass::Arch::PositionL1{});
            auto tL1SB = tla::MakeTensor(g2L1ScaleB_[l1ScaleBId], kG2L1ScaleBLayout, Catlass::Arch::PositionL1{});

            const uint32_t l0kOffset = kG2L1K * (kL1Idx % kG2ScaleFactorK);
            const uint32_t kL0Loop = (kL1Actual + kL0K - 1U) / kL0K;
            for (uint32_t kL0Idx = 0U; kL0Idx < kL0Loop; ++kL0Idx) {
                uint32_t kL0Actual = (kL0Idx + 1U < kL0Loop) ? kL0K : (kL1Actual - kL0Idx * kL0K);
                kL0Actual = ((kL0Actual + 63U) / 64U) * 64U;

                auto layoutAInL0 = tla::MakeLayout<ElementA, LayoutTagL0A>(mRows, kL0Actual);
                auto tensorL0A = tla::MakeTensor(l0A_[l0AId], layoutAInL0, Catlass::Arch::PositionL0A{});
                auto tileL1A = tla::GetTile(tL1A, tla::MakeCoord(0, kL0Idx * kL0K), tla::MakeShape(mRows, kL0Actual));
                auto tileL1SA = tla::GetTile(tL1SA, tla::MakeCoord(0, (l0kOffset + kL0Idx * kL0K) / 32U),
                                             tla::MakeShape(mRows, (kL0Actual + 31U) / 32U));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(l0AId));
                if (kL0Idx == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(2 + static_cast<int32_t>(l1AId));
                }
                copyL1ToL0A_(tensorL0A, tileL1A, tileL1SA);
                if (kL0Idx + 1U == kL0Loop) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(2 + static_cast<int32_t>(l1AId));
                }

                auto layoutBInL0 = tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, nCols);
                auto tensorL0B = tla::MakeTensor(l0B_[l0BId], layoutBInL0, Catlass::Arch::PositionL0B{});
                auto tileL1B = tla::GetTile(tL1B, tla::MakeCoord(kL0Idx * kL0K, 0), tla::MakeShape(kL0Actual, nCols));
                auto tileL1SB = tla::GetTile(tL1SB, tla::MakeCoord((l0kOffset + kL0Idx * kL0K) / 32U, 0),
                                             tla::MakeShape((kL0Actual + 31U) / 32U, nCols));

                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(2U + l0BId));
                if (kL0Idx == 0U) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(4 + static_cast<int32_t>(l1BId));
                }
                copyL1ToL0B_(tensorL0B, tileL1B, tileL1SB);
                if (kL0Idx + 1U == kL0Loop) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(4 + static_cast<int32_t>(l1BId));
                }

                const bool initC = (kL1Idx == 0U && kL0Idx == 0U);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(static_cast<int32_t>(l0CId));
                tileMmad_(tensorL0C, tensorL0A, tensorL0B, mRows, nCols, kL0Actual, initC, 0U);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(2U + l0BId));
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(static_cast<int32_t>(l0AId));

                l0AId ^= 1U;
                l0BId ^= 1U;
            }

            l1AId = l1AIdNext;
            l1BId = l1BIdNext;
            kL1Actual = kL1ActualNext;
            if (((kL1Idx + 1U) % kG2ScaleFactorK == 0U) || (kL1Idx + 1U == kL1Loop)) {
                l1ScaleAId = l1ScaleAIdNext;
                l1ScaleBId = l1ScaleBIdNext;
            }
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
    AscendC::LocalTensor<ElementB> g2L1B_[2];
    AscendC::LocalTensor<ElementScale> g2L1ScaleB_[2];
    AscendC::LocalTensor<ElementA> l0A_[2];
    AscendC::LocalTensor<ElementB> l0B_[4];
    AscendC::LocalTensor<ElementAccumulator> l0C_[2];
    uint32_t l0AId_{0U};
    uint32_t l0BId_{0U};
    uint32_t l0CId_{0U};
    TileMmad tileMmad_;
    CopyL1ToL0A copyL1ToL0A_;
    CopyL1ToL0B copyL1ToL0B_;
};

}  // namespace MhMoeFfn::Device

#endif  // defined(__NPU_DEVICE__) && defined(__DAV_C310__)
#endif  // MHMOE_FFN_ROUTED_MMAD_HPP
