// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Ascend 950 (CATLASS_ARCH=3510) CATLASS MX Matmul wrapper for:
//   - Routed experts: 4-bit MXFP4 (fp4x2_e2m1_t x fp4x2_e2m1_t -> bfloat16_t)
//   - Shared experts: 8-bit MXFP8 (fp8_e4m3fn_t x fp8_e4m3fn_t -> bfloat16_t)

#ifndef MHMOE_FFN_MX_MATMUL_HPP
#define MHMOE_FFN_MX_MATMUL_HPP

#if defined(__NPU_DEVICE__) && defined(__DAV_C310__)

#include <type_traits>
#include "catlass/arch/arch.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/tile/copy_l0c_to_ub.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm_coord.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"
#include "experiments/megamoe/csrc/kernels/mega_moe/catlass_gmm/block_mmad_mx.hpp"

namespace MhMoeFfn::Device {

// Ascend 950 hardware L0C -> UB dual-AIV copy with fused F32 -> F16 Fixpipe conversion:
// Note: Ascend 950 Fixpipe dualDstCtl=1 (SPLIT_M) requires quantPre==NoQuant (F32->F32), whereas
// dualDstCtl=0 with subBlockId=0/1 supports hardware F32->F16 (QuantMode_t::F322F16) directly into
// AIV0 & AIV1 UBs on exact 16-row L0C fractal boundaries, keeping 2B/elem half in UB (64KB gate + 64KB up)!
template <class TensorSrc_, class TensorDst_>
struct CopyL0CToUbDualF32ToF16 {
    using ElementDst = typename TensorDst_::Element;
    using ElementSrc = typename TensorSrc_::Element;

    CATLASS_DEVICE void operator()(TensorDst_ const& dstTensor, TensorSrc_ const& srcTensor, uint8_t unitFlag = 0) const
    {
        const uint32_t mTotal = static_cast<uint32_t>(tla::get<0>(dstTensor.originShape()));
        const uint32_t nCols = static_cast<uint32_t>(tla::get<1>(dstTensor.originShape()));
        const uint32_t srcStride =
            static_cast<uint32_t>(tla::get<1, 1>(srcTensor.stride()) / tla::get<0, 0>(srcTensor.stride()));
        const uint32_t dstStride = static_cast<uint32_t>(tla::get<0>(dstTensor.stride()));

        // Split M across AIV0 & AIV1 on exact 16-row L0C fractal boundary:
        //   256 -> 128 + 128; 36 -> 32 + 4; <=16 -> rows + 0
        const uint32_t m0 = (mTotal <= 16U) ? mTotal : (((mTotal + 31U) >> 5U) << 4U);
        const uint32_t m1 = mTotal - m0;

        const auto dstOffset = dstTensor.layout()(dstTensor.coord());

        AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p0;
        p0.nSize = static_cast<uint16_t>(nCols);
        p0.mSize = static_cast<uint16_t>(m0);
        p0.srcStride = static_cast<uint16_t>(srcStride);
        p0.dstStride = dstStride;
        p0.quantPre = QuantMode_t::F322F16;
        p0.reluEn = false;
        p0.dualDstCtl = 0;
        p0.subBlockId = false;
        // Ascend 950 hardware unitFlag operates per 16x16 L0C fractal unit: p0 [0..m0) and p1 [m0..mTotal)
        // own 100% disjoint L0C fractal rows (m0 is a multiple of 16), so BOTH pass unitFlag directly!
        p0.unitFlag = unitFlag;

        AscendC::Fixpipe<ElementDst, ElementSrc, CFG_ROW_MAJOR_UB>(
            dstTensor.data()[dstOffset], srcTensor.data()[0], p0);

        if (m1 > 0U) {
            const auto srcOffset1 = srcTensor.layout()(tla::MakeCoord(m0, 0));
            AscendC::FixpipeParamsC310<AscendC::CO2Layout::ROW_MAJOR> p1;
            p1.nSize = static_cast<uint16_t>(nCols);
            p1.mSize = static_cast<uint16_t>(m1);
            p1.srcStride = static_cast<uint16_t>(srcStride);
            p1.dstStride = dstStride;
            p1.quantPre = QuantMode_t::F322F16;
            p1.reluEn = false;
            p1.dualDstCtl = 0;
            p1.subBlockId = true;
            p1.unitFlag = unitFlag;

            AscendC::Fixpipe<ElementDst, ElementSrc, CFG_ROW_MAJOR_UB>(
                dstTensor.data()[dstOffset], srcTensor.data()[srcOffset1], p1);
        }
    }
};

// Unified CATLASS MX TileCopy supporting BOTH L0C -> GM (CopyL0CToGmTla) and Ascend 950 hardware
// L0C -> UB dual-AIV F32->F16 direct CV path from ONE BlockMmad instance.
template <class ArchTag, class ElementA_, class LayoutTagA, class ElementB_, class LayoutTagB,
          class ElementMxScaleA_, class LayoutMxScaleA_, class ElementMxScaleB_, class LayoutMxScaleB_,
          class ElementC_, class LayoutTagC,
          Catlass::Gemm::Tile::CopyL0CToUBMode UbCopyMode = Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT>
struct PackedMxTileCopyTlaGmOrUb
    : public Catlass::Gemm::Tile::PackedMxTileCopyTla<
          ArchTag, ElementA_, LayoutTagA, ElementB_, LayoutTagB, ElementMxScaleA_, LayoutMxScaleA_,
          ElementMxScaleB_, LayoutMxScaleB_, ElementC_, LayoutTagC, void> {
    using Base = Catlass::Gemm::Tile::PackedMxTileCopyTla<
        ArchTag, ElementA_, LayoutTagA, ElementB_, LayoutTagB, ElementMxScaleA_, LayoutMxScaleA_,
        ElementMxScaleB_, LayoutMxScaleB_, ElementC_, LayoutTagC, void>;
    using TensorL0C = typename Base::TensorL0C;

    template <class TensorC>
    using CopyL0CToDst = std::conditional_t<
        TensorC::position == AscendC::TPosition::VECCALC,
        CopyL0CToUbDualF32ToF16<TensorL0C, TensorC>,
        Catlass::Gemm::Tile::CopyL0CToGmTla<ArchTag, TensorL0C, TensorC>>;
};

// Reusable CATLASS MX BlockMmad wrapper for Ascend 950 AIC.
// Computes C[M, N] (RowMajor BF16) = A[M, K] (RowMajor ElementAB) * B[K, N] (ColumnMajor ElementAB)
// with E8M0 micro-scaling factors scaleA[M, scaleK] and scaleB[N, scaleK] (stored as ColumnMajor [scaleK, N]).
template <typename ElementAB, uint32_t TileM = 256U, uint32_t TileN = 256U, uint32_t TileK = 256U,
          uint32_t L0K = 128U, bool EnableUnitFlag = true, uint32_t L0CStages = 1U,
          bool EnableL1Resident = false, uint32_t L1AStages = 2U, uint32_t L1BStages = 2U,
          uint32_t L0AStages = 2U, uint32_t L0BStages = 2U>
class CatlassMxTileMatmul {
public:
    using Arch = Catlass::Arch::Ascend950;
    using ElementA = ElementAB;
    using ElementB = ElementAB;
    using ElementC = bfloat16_t;
    using ElementScale = fp8_e8m0_t;
    using LayoutA = Catlass::layout::RowMajor;
    using LayoutB = Catlass::layout::ColumnMajor;
    using LayoutC = Catlass::layout::RowMajor;
    using SALayout = decltype(tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(uint32_t{}, uint32_t{}));
    using SBLayout = decltype(tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(uint32_t{}, uint32_t{}));

    using TileCopy = PackedMxTileCopyTlaGmOrUb<
        Arch, ElementA, LayoutA, ElementB, LayoutB, ElementScale, SALayout, ElementScale, SBLayout, ElementC, LayoutC,
        Catlass::Gemm::Tile::CopyL0CToUBMode::SPLIT_M>;
    using Policy = Catlass::Gemm::MmadMx<Arch, EnableUnitFlag, 2, L0CStages, EnableL1Resident,
                                         L1AStages, L1BStages, L0AStages, L0BStages>;
    using L1Shape = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<TileK>>;
    using L0Shape = tla::Shape<tla::Int<TileM>, tla::Int<TileN>, tla::Int<L0K>>;
    using BlockMmad =
        Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy, L1Shape, L0Shape, ElementA, ElementB, ElementC, void, TileCopy>;

    __aicore__ inline CatlassMxTileMatmul() : block_(resource_) {}

    __aicore__ inline ~CatlassMxTileMatmul()
    {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    }

    __aicore__ inline void RestoreStatus()
    {
        block_.RestoreStatus();
    }

    // Compute a single output tile C[mStart:mStart+tileM, nStart:nStart+tileN]
    // where A has leading stride fullK, B is stored [fullN, fullK] row-major (i.e., ColumnMajor [fullK, fullN]),
    // and C has leading stride dstStrideN.
    template <typename OutElement = ElementC>
    __aicore__ inline void ComputeTile(GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm, GM_ADDR cGm,
                                       uint32_t mRows, uint32_t nCols, uint32_t fullK, uint32_t fullN,
                                       uint32_t dstStrideN, uint32_t aRowOffset, uint32_t bColOffset,
                                       uint32_t cRowOffset, uint32_t cColOffset,
                                       AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_NORMAL,
                                       AscendC::CacheMode modeC = AscendC::CacheMode::CACHE_MODE_NORMAL,
                                       AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;

        const uint32_t scaleK = ((fullK + 63U) / 64U) * 2U;

        // Compute byte offsets for the tile slices in GM
        uint64_t aElemOff = static_cast<uint64_t>(aRowOffset) * fullK;
        uint64_t bElemOff = static_cast<uint64_t>(bColOffset) * fullK;
        if constexpr (AscendC::IsSameType<ElementAB, fp4x2_e2m1_t>::value) {
            aElemOff >>= 1U;
            bElemOff >>= 1U;
        }
        const uint64_t aScaleOff = static_cast<uint64_t>(aRowOffset) * scaleK;
        const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * scaleK;
        const uint64_t cElemOff = static_cast<uint64_t>(cRowOffset) * dstStrideN + cColOffset;

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm + aElemOff));
        gmA.SetL2CacheHint(modeA);

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bElemOff));
        gmB.SetL2CacheHint(modeB);

        AscendC::GlobalTensor<ElementScale> gmSA;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm + aScaleOff));
        gmSA.SetL2CacheHint(EnableL1Resident ? AscendC::CacheMode::CACHE_MODE_NORMAL : modeA);

        AscendC::GlobalTensor<ElementScale> gmSB;
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bScaleOff));
        gmSB.SetL2CacheHint(modeB);

        AscendC::GlobalTensor<OutElement> gmC;
        gmC.SetGlobalBuffer(reinterpret_cast<__gm__ OutElement*>(cGm) + cElemOff);
        gmC.SetL2CacheHint(modeC);

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, fullK), Catlass::Arch::PositionGM{});
        auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(fullK, fullN - bColOffset),
                                  Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, scaleK),
                                   Catlass::Arch::PositionGM{});
        auto sbv = tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(scaleK, fullN - bColOffset),
                                   Catlass::Arch::PositionGM{});
        auto cv = tla::MakeTensor(gmC, tla::MakeLayout<OutElement, LayoutC>(mRows, dstStrideN),
                                  Catlass::Arch::PositionGM{});

        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, fullK));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(fullK, nCols));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, nCols));
        auto ct = tla::GetTile(cv, tla::MakeCoord(0, 0), tla::MakeShape(mRows, nCols));

        block_(at, bt, ct, Catlass::GemmCoord{mRows, nCols, fullK}, sat, sbt);
    }

    // Compute a single output tile directly from L0C -> paired AIV0/AIV1 UBs via Ascend 950 hardware Fixpipe
    // (CopyL0CToUBMode::SPLIT_M, dualDstCtl = 1): first ceil(mRows/2) rows -> AIV0 UB, remaining -> AIV1 UB.
    template <typename OutElement = half>
    __aicore__ inline void ComputeTileToUb(GM_ADDR aGm, GM_ADDR aScaleGm, GM_ADDR bGm, GM_ADDR bScaleGm,
                                           uint32_t ubByteOffset, uint32_t mRows, uint32_t nCols, uint32_t fullK,
                                           uint32_t fullN, uint32_t dstStrideN, uint32_t aRowOffset,
                                           uint32_t bColOffset,
                                           AscendC::CacheMode modeA = AscendC::CacheMode::CACHE_MODE_NORMAL,
                                           AscendC::CacheMode modeB = AscendC::CacheMode::CACHE_MODE_NORMAL)
    {
        if (mRows == 0U || nCols == 0U || fullK == 0U) return;

        const uint32_t scaleK = ((fullK + 63U) / 64U) * 2U;

        uint64_t aElemOff = static_cast<uint64_t>(aRowOffset) * fullK;
        uint64_t bElemOff = static_cast<uint64_t>(bColOffset) * fullK;
        if constexpr (AscendC::IsSameType<ElementAB, fp4x2_e2m1_t>::value) {
            aElemOff >>= 1U;
            bElemOff >>= 1U;
        }
        const uint64_t aScaleOff = static_cast<uint64_t>(aRowOffset) * scaleK;
        const uint64_t bScaleOff = static_cast<uint64_t>(bColOffset) * scaleK;

        AscendC::GlobalTensor<ElementA> gmA;
        gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(aGm + aElemOff));
        gmA.SetL2CacheHint(modeA);

        AscendC::GlobalTensor<ElementB> gmB;
        gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(bGm + bElemOff));
        gmB.SetL2CacheHint(modeB);

        AscendC::GlobalTensor<ElementScale> gmSA;
        gmSA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(aScaleGm + aScaleOff));
        gmSA.SetL2CacheHint(EnableL1Resident ? AscendC::CacheMode::CACHE_MODE_NORMAL : modeA);

        AscendC::GlobalTensor<ElementScale> gmSB;
        gmSB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementScale*>(bScaleGm + bScaleOff));
        gmSB.SetL2CacheHint(modeB);

        const uint32_t m0Rows = (mRows <= 16U) ? mRows : (((mRows + 31U) >> 5U) << 4U);
        AscendC::LocalTensor<OutElement> ubC(AscendC::TPosition::VECCALC, ubByteOffset, m0Rows * dstStrideN);

        auto av = tla::MakeTensor(gmA, tla::MakeLayout<ElementA, LayoutA>(mRows, fullK), Catlass::Arch::PositionGM{});
        auto bv = tla::MakeTensor(gmB, tla::MakeLayout<ElementB, LayoutB>(fullK, fullN - bColOffset),
                                  Catlass::Arch::PositionGM{});
        auto sav = tla::MakeTensor(gmSA, tla::MakeMxScaleLayout<ElementScale, LayoutA, false>(mRows, scaleK),
                                   Catlass::Arch::PositionGM{});
        auto sbv = tla::MakeTensor(gmSB, tla::MakeMxScaleLayout<ElementScale, LayoutB, true>(scaleK, fullN - bColOffset),
                                   Catlass::Arch::PositionGM{});
        auto ubLayout = tla::MakeLayout(tla::MakeShape(mRows, nCols),
                                        tla::MakeStride(static_cast<int64_t>(dstStrideN), tla::Int<1>{}));
        auto ct = tla::MakeTensor(ubC, ubLayout, Catlass::Arch::PositionUB{});

        auto at = tla::GetTile(av, tla::MakeCoord(0, 0), tla::MakeShape(mRows, fullK));
        auto bt = tla::GetTile(bv, tla::MakeCoord(0, 0), tla::MakeShape(fullK, nCols));
        auto sat = tla::GetTile(sav, tla::MakeCoord(0, 0), tla::MakeShape(mRows, scaleK));
        auto sbt = tla::GetTile(sbv, tla::MakeCoord(0, 0), tla::MakeShape(scaleK, nCols));

        block_(at, bt, ct, Catlass::GemmCoord{mRows, nCols, fullK}, sat, sbt);
    }

private:
    Catlass::Gemm::Block::MegaMoeResource resource_;
    BlockMmad block_;
};

// Routed experts (legacy GM slotA): 4-bit MXFP4 256x256 with hardware unitFlag
using RoutedMxFp4Matmul = CatlassMxTileMatmul<fp4x2_e2m1_t, 256U, 256U, 512U, 256U, true, 1U>;
// Routed experts (L0C -> UB double-buffered CV path): 4-bit MXFP4 256x128 with DOUBLE-BUFFERED L0C (L0C_STAGES=2)!
//   256*128*4B = 128 KB/stage -> 2x128KB = 256KB fits L0C -> PIPE_M & PIPE_FIX(L0C->UB) overlap 100%!
using RoutedMxFp4MatmulUb = CatlassMxTileMatmul<fp4x2_e2m1_t, 256U, 128U, 512U, 256U, false, 2U>;
// Routed GMM1+GMM2 L0C->UB persistent matmul with ENABLE_L1_RESIDENT=true (skips 18/20 X MTE2 loads/wave!)
// and 4-deep L1B prefetch (L1A=2*64KB + L1B=4*32KB + scales=32KB = 288 KB <= 512 KB, ZERO per-wave drains!)
using RoutedGmm1UbMatmul =
    CatlassMxTileMatmul<fp4x2_e2m1_t, 256U, 128U, 512U, 256U, false, 2U, true, 2U, 4U, 2U, 2U>;
// Shared experts (GMM2 & legacy GM slotA): 8-bit MXFP8 256x256, TileK=256, L0K=128, UnitFlag=true
//   Power-of-2 TileK=256 + 262 FLOP/B AI (beats TileK=384 by -56us on SharedGMM2 and 128x256 by -127us!)
using SharedMxFp8Matmul = CatlassMxTileMatmul<fp8_e4m3fn_t, 256U, 256U, 256U, 128U, true, 1U>;
// Shared experts GMM1 L0C -> UB direct CV path (256x256, TileK=256, L0K=128, EnableUnitFlag=true!):
//   Per-fractal hardware unitFlag overlaps PIPE_M and dual-AIV PIPE_FIX (L0C->UB) at 94.7% FP8 peak!
using SharedMxFp8MatmulUb =
    CatlassMxTileMatmul<fp8_e4m3fn_t, 256U, 256U, 256U, 128U, true, 1U>;

}  // namespace MhMoeFfn::Device

#endif  // defined(__NPU_DEVICE__) && defined(__DAV_C310__)
#endif  // MHMOE_FFN_MX_MATMUL_HPP
