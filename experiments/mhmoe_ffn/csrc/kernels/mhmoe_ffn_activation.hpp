// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Ascend 950 (__DAV_C310__) regbase SwiGLU and GELU (TANH approximation) + MXFP4/MXFP8 quantization.

#ifndef MHMOE_FFN_ACTIVATION_HPP
#define MHMOE_FFN_ACTIVATION_HPP

#if defined(__DAV_C310__)

#include "mhmoe_ffn_mx_quant.hpp"

namespace MhMoeFfn::Device {

constexpr uint32_t kVecLenFp32 = 64U;   // 256B / 4B on Ascend 950
constexpr uint32_t kVecLenFp16 = 128U;  // 256B / 2B on Ascend 950 (2x SIMD width!)
constexpr AscendC::Reg::CastTrait kCastBf16ToFp32Unpack = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kCastFp32ToBf16Pack = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastBf16ToFp16 = {
    AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastFp16ToBf16 = {
    AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// Single-instruction Ascend 950 hardware vexp / vdiv (INTRINSIC avoids multi-op 1-ULP software refinement!)
static constexpr AscendC::Reg::ExpSpecificMode kFastExpMode = {
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::ExpAlgo::INTRINSIC};
static constexpr AscendC::Reg::DivSpecificMode kFastDivMode = {
    AscendC::Reg::MaskMergeMode::ZEROING, false, AscendC::DivAlgo::INTRINSIC};

// GELU (TANH approximation) using 128-wide FP16 (2x SIMD throughput vs FP32!) with safe clamping:
//   FP16 has 10-bit mantissa (vs BF16 7-bit & FP4 1-bit); clamping xc in [-4.5, 4.5] and expArg in [-10.5, 10.5]
//   guarantees zero FP16 overflow/underflow while keeping cos=0.999999 against FP32 golden.
__aicore__ inline void RunGeluBf16Tile(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst,
                                       uint32_t rows, uint32_t cols, uint32_t srcStride, uint32_t dstStride)
{
    const half kA = static_cast<half>(-1.5957691216F);
    const half kB = static_cast<half>(-0.0713548163F);
    const half kOne = static_cast<half>(1.0F);
    const half kXcMax = static_cast<half>(4.5F);
    const half kXcMin = static_cast<half>(-4.5F);
    const half kExpMax = static_cast<half>(10.5F);
    const half kExpMin = static_cast<half>(-10.5F);

    if (srcStride == cols && dstStride == cols && ((rows * cols) & 255U) == 0U) {
        const uint16_t pairLoops = static_cast<uint16_t>((rows * cols) / (2U * kVecLenFp16));
        int64_t step = static_cast<int64_t>(kVecLenFp16);
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> inA, inB, outA, outB;
            AscendC::Reg::RegTensor<half> xA, xB, xcA, xcB, x2A, x2B, tA, tB, argA, argB, eA, eB, dA, dB, yA, yB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t i = 0; i < pairLoops; ++i) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(inA, src, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(inB, src, step);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(xA, inA, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(xB, inB, fullMask);

                AscendC::Reg::Mins(xcA, xA, kXcMax, fullMask);
                AscendC::Reg::Mins(xcB, xB, kXcMax, fullMask);
                AscendC::Reg::Maxs(xcA, xcA, kXcMin, fullMask);
                AscendC::Reg::Maxs(xcB, xcB, kXcMin, fullMask);

                AscendC::Reg::Mul(x2A, xcA, xcA, fullMask);
                AscendC::Reg::Mul(x2B, xcB, xcB, fullMask);
                AscendC::Reg::Muls(tA, x2A, kB, fullMask);
                AscendC::Reg::Muls(tB, x2B, kB, fullMask);
                AscendC::Reg::Adds(tA, tA, kA, fullMask);
                AscendC::Reg::Adds(tB, tB, kA, fullMask);
                AscendC::Reg::Mul(argA, tA, xcA, fullMask);
                AscendC::Reg::Mul(argB, tB, xcB, fullMask);

                AscendC::Reg::Mins(argA, argA, kExpMax, fullMask);
                AscendC::Reg::Mins(argB, argB, kExpMax, fullMask);
                AscendC::Reg::Maxs(argA, argA, kExpMin, fullMask);
                AscendC::Reg::Maxs(argB, argB, kExpMin, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(eA, argA, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(eB, argB, fullMask);
                AscendC::Reg::Adds(dA, eA, kOne, fullMask);
                AscendC::Reg::Adds(dB, eB, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(yA, xA, dA, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(yB, xB, dB, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outA, yA, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outB, yB, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, outA, step,
                                                                                                fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, outB, step,
                                                                                                fullMask);
            }
        }
        return;
    }

    constexpr float kAF = -1.5957691216F;
    constexpr float kBF = -0.0713548163F;
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> inReg, outReg;
        AscendC::Reg::RegTensor<float> xReg, x2Reg, polyReg, expArgReg, expReg, denomReg, yReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t r = 0; r < rowLoops; ++r) {
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, srcStride, v, kVecLenFp32);
                AscendC::Reg::AddrReg outOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, v, kVecLenFp32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inReg, src, inOff);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xReg, inReg, fullMask);

                AscendC::Reg::Mul(x2Reg, xReg, xReg, fullMask);
                AscendC::Reg::Muls(polyReg, x2Reg, kBF, fullMask);
                AscendC::Reg::Adds(polyReg, polyReg, kAF, fullMask);
                AscendC::Reg::Mul(expArgReg, polyReg, xReg, fullMask);
                AscendC::Reg::Exp<float, &kFastExpMode>(expReg, expArgReg, fullMask);
                AscendC::Reg::Adds(denomReg, expReg, 1.0F, fullMask);
                AscendC::Reg::Div<float, &kFastDivMode>(yReg, xReg, denomReg, fullMask);

                AscendC::Reg::Cast<bfloat16_t, float, kCastFp32ToBf16Pack>(outReg, yReg, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, outReg, outOff,
                                                                                           fullMask);
            }
        }
    }
}

// SwiGLU: silu(gate) * up = (gate / (1 + exp(-gate))) * up using 128-wide FP16 (2x SIMD throughput!)
__aicore__ inline void RunSwiGluBf16Tile(__ubuf__ bfloat16_t* gateSrc, __ubuf__ bfloat16_t* upSrc,
                                         __ubuf__ bfloat16_t* dst, uint32_t rows, uint32_t cols,
                                         uint32_t srcStride, uint32_t dstStride)
{
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    if (cols == 2U * kVecLenFp16) {
        const half kOne = static_cast<half>(1.0F);
        const half kExpMax = static_cast<half>(10.5F);
        const half kExpMin = static_cast<half>(-10.5F);
        __ubuf__ bfloat16_t* gateSrcB = gateSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* upSrcB = upSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* dstB = dst + kVecLenFp16;
        int64_t sStep = static_cast<int64_t>(srcStride);
        int64_t dStep = static_cast<int64_t>(dstStride);
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> gInA, gInB, uInA, uInB, outA, outB;
            AscendC::Reg::RegTensor<half> gA, gB, uA, uB, nA, nB, eA, eB, dA, dB, sA, sB, yA, yB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t r = 0; r < rowLoops; ++r) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(gInA, gateSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(gInB, gateSrcB, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(uInA, upSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(uInB, upSrcB, sStep);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gA, gInA, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gB, gInB, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uA, uInA, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uB, uInB, fullMask);

                AscendC::Reg::Neg(nA, gA, fullMask);
                AscendC::Reg::Neg(nB, gB, fullMask);
                AscendC::Reg::Mins(nA, nA, kExpMax, fullMask);
                AscendC::Reg::Mins(nB, nB, kExpMax, fullMask);
                AscendC::Reg::Maxs(nA, nA, kExpMin, fullMask);
                AscendC::Reg::Maxs(nB, nB, kExpMin, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(eA, nA, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(eB, nB, fullMask);
                AscendC::Reg::Adds(dA, eA, kOne, fullMask);
                AscendC::Reg::Adds(dB, eB, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(sA, gA, dA, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(sB, gB, dB, fullMask);
                AscendC::Reg::Mul(yA, sA, uA, fullMask);
                AscendC::Reg::Mul(yB, sB, uB, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outA, yA, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outB, yB, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, outA, dStep,
                                                                                                fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dstB, outB, dStep,
                                                                                                fullMask);
            }
        }
        return;
    }
    if ((cols & 255U) == 0U) {
        const half kOne = static_cast<half>(1.0F);
        const half kExpMax = static_cast<half>(10.5F);
        const half kExpMin = static_cast<half>(-10.5F);
        const uint16_t pairLoops = static_cast<uint16_t>(cols / (2U * kVecLenFp16));
        __ubuf__ bfloat16_t* gateSrcB = gateSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* upSrcB = upSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* dstB = dst + kVecLenFp16;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> gInA, gInB, uInA, uInB, outA, outB;
            AscendC::Reg::RegTensor<half> gA, gB, uA, uB, nA, nB, eA, eB, dA, dB, sA, sB, yA, yB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t r = 0; r < rowLoops; ++r) {
                for (uint16_t vp = 0; vp < pairLoops; ++vp) {
                    AscendC::Reg::AddrReg inOff =
                        AscendC::Reg::CreateAddrReg<bfloat16_t>(r, srcStride, vp, 2U * kVecLenFp16);
                    AscendC::Reg::AddrReg outOff =
                        AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, vp, 2U * kVecLenFp16);
                    AscendC::Reg::DataCopy<bfloat16_t>(gInA, gateSrc, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(gInB, gateSrcB, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(uInA, upSrc, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(uInB, upSrcB, inOff);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gA, gInA, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gB, gInB, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uA, uInA, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uB, uInB, fullMask);

                    AscendC::Reg::Neg(nA, gA, fullMask);
                    AscendC::Reg::Neg(nB, gB, fullMask);
                    AscendC::Reg::Mins(nA, nA, kExpMax, fullMask);
                    AscendC::Reg::Mins(nB, nB, kExpMax, fullMask);
                    AscendC::Reg::Maxs(nA, nA, kExpMin, fullMask);
                    AscendC::Reg::Maxs(nB, nB, kExpMin, fullMask);

                    AscendC::Reg::Exp<half, &kFastExpMode>(eA, nA, fullMask);
                    AscendC::Reg::Exp<half, &kFastExpMode>(eB, nB, fullMask);
                    AscendC::Reg::Adds(dA, eA, kOne, fullMask);
                    AscendC::Reg::Adds(dB, eB, kOne, fullMask);
                    AscendC::Reg::Div<half, &kFastDivMode>(sA, gA, dA, fullMask);
                    AscendC::Reg::Div<half, &kFastDivMode>(sB, gB, dB, fullMask);
                    AscendC::Reg::Mul(yA, sA, uA, fullMask);
                    AscendC::Reg::Mul(yB, sB, uB, fullMask);

                    AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outA, yA, fullMask);
                    AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outB, yB, fullMask);
                    AscendC::Reg::DataCopy<bfloat16_t>(dst, outA, outOff, fullMask);
                    AscendC::Reg::DataCopy<bfloat16_t>(dstB, outB, outOff, fullMask);
                }
            }
        }
        return;
    }

    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> gateReg, upReg, outReg;
        AscendC::Reg::RegTensor<float> gFp32, uFp32, negReg, expReg, denomReg, siluReg, yReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t r = 0; r < rowLoops; ++r) {
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, srcStride, v, kVecLenFp32);
                AscendC::Reg::AddrReg outOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, v, kVecLenFp32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateReg, gateSrc, inOff);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upReg, upSrc, inOff);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(gFp32, gateReg, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(uFp32, upReg, fullMask);

                AscendC::Reg::Neg(negReg, gFp32, fullMask);
                AscendC::Reg::Exp<float, &kFastExpMode>(expReg, negReg, fullMask);
                AscendC::Reg::Adds(denomReg, expReg, 1.0F, fullMask);
                AscendC::Reg::Div<float, &kFastDivMode>(siluReg, gFp32, denomReg, fullMask);
                AscendC::Reg::Mul(yReg, siluReg, uFp32, fullMask);

                AscendC::Reg::Cast<bfloat16_t, float, kCastFp32ToBf16Pack>(outReg, yReg, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, outReg, outOff,
                                                                                           fullMask);
            }
        }
    }
}

// MAGI-2-preview SwiGLU7 (exact match to SandAI-org/MAGI-2-preview _swiglu7_fwd & swiglu7):
//   gate_clamped = min(gate, 7.0), up_clamped = clamp(up, -7.0, 7.0)
//   out = gate_clamped * sigmoid(1.702 * gate_clamped) * (up_clamped + 1.0)
// Fast 128-wide FP16 path (2x SIMD throughput; lower-clamping gate at -7.0 keeps exp(-1.702*g) safe with <2e-4 err).
__aicore__ inline void RunSwiGlu7Bf16Tile(__ubuf__ bfloat16_t* gateSrc, __ubuf__ bfloat16_t* upSrc,
                                          __ubuf__ bfloat16_t* dst, uint32_t rows, uint32_t cols,
                                          uint32_t srcStride, uint32_t dstStride)
{
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    if (cols == 2U * kVecLenFp16) {
        const half kOne = static_cast<half>(1.0F);
        const half kLimit = static_cast<half>(7.0F);
        const half kNegLimit = static_cast<half>(-7.0F);
        const half kNegAlpha = static_cast<half>(-1.702F);
        const half kExpMax = static_cast<half>(10.5F);
        __ubuf__ bfloat16_t* gateSrcB = gateSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* upSrcB = upSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* dstB = dst + kVecLenFp16;
        int64_t sStep = static_cast<int64_t>(srcStride);
        int64_t dStep = static_cast<int64_t>(dstStride);
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> gInA, gInB, uInA, uInB, outA, outB;
            AscendC::Reg::RegTensor<half> gA, gB, uA, uB, nA, nB, eA, eB, dA, dB, sA, sB, yA, yB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t r = 0; r < rowLoops; ++r) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(gInA, gateSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(gInB, gateSrcB, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(uInA, upSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(uInB, upSrcB, sStep);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gA, gInA, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gB, gInB, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uA, uInA, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uB, uInB, fullMask);

                AscendC::Reg::Mins(gA, gA, kLimit, fullMask);
                AscendC::Reg::Mins(gB, gB, kLimit, fullMask);
                AscendC::Reg::Maxs(gA, gA, kNegLimit, fullMask);
                AscendC::Reg::Maxs(gB, gB, kNegLimit, fullMask);

                AscendC::Reg::Muls(nA, gA, kNegAlpha, fullMask);
                AscendC::Reg::Muls(nB, gB, kNegAlpha, fullMask);
                AscendC::Reg::Mins(nA, nA, kExpMax, fullMask);
                AscendC::Reg::Mins(nB, nB, kExpMax, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(eA, nA, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(eB, nB, fullMask);
                AscendC::Reg::Adds(dA, eA, kOne, fullMask);
                AscendC::Reg::Adds(dB, eB, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(sA, gA, dA, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(sB, gB, dB, fullMask);

                AscendC::Reg::Mins(uA, uA, kLimit, fullMask);
                AscendC::Reg::Mins(uB, uB, kLimit, fullMask);
                AscendC::Reg::Maxs(uA, uA, kNegLimit, fullMask);
                AscendC::Reg::Maxs(uB, uB, kNegLimit, fullMask);
                AscendC::Reg::Adds(uA, uA, kOne, fullMask);
                AscendC::Reg::Adds(uB, uB, kOne, fullMask);

                AscendC::Reg::Mul(yA, sA, uA, fullMask);
                AscendC::Reg::Mul(yB, sB, uB, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outA, yA, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outB, yB, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dst, outA, dStep,
                                                                                                fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(dstB, outB, dStep,
                                                                                                fullMask);
            }
        }
        return;
    }
    if ((cols & 255U) == 0U) {
        const half kOne = static_cast<half>(1.0F);
        const half kLimit = static_cast<half>(7.0F);
        const half kNegLimit = static_cast<half>(-7.0F);
        const half kNegAlpha = static_cast<half>(-1.702F);
        const half kExpMax = static_cast<half>(10.5F);
        const uint16_t pairLoops = static_cast<uint16_t>(cols / (2U * kVecLenFp16));
        __ubuf__ bfloat16_t* gateSrcB = gateSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* upSrcB = upSrc + kVecLenFp16;
        __ubuf__ bfloat16_t* dstB = dst + kVecLenFp16;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> gInA, gInB, uInA, uInB, outA, outB;
            AscendC::Reg::RegTensor<half> gA, gB, uA, uB, nA, nB, eA, eB, dA, dB, sA, sB, yA, yB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            for (uint16_t r = 0; r < rowLoops; ++r) {
                for (uint16_t vp = 0; vp < pairLoops; ++vp) {
                    AscendC::Reg::AddrReg inOff =
                        AscendC::Reg::CreateAddrReg<bfloat16_t>(r, srcStride, vp, 2U * kVecLenFp16);
                    AscendC::Reg::AddrReg outOff =
                        AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, vp, 2U * kVecLenFp16);
                    AscendC::Reg::DataCopy<bfloat16_t>(gInA, gateSrc, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(gInB, gateSrcB, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(uInA, upSrc, inOff);
                    AscendC::Reg::DataCopy<bfloat16_t>(uInB, upSrcB, inOff);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gA, gInA, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(gB, gInB, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uA, uInA, fullMask);
                    AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(uB, uInB, fullMask);

                    AscendC::Reg::Mins(gA, gA, kLimit, fullMask);
                    AscendC::Reg::Mins(gB, gB, kLimit, fullMask);
                    AscendC::Reg::Maxs(gA, gA, kNegLimit, fullMask);
                    AscendC::Reg::Maxs(gB, gB, kNegLimit, fullMask);

                    AscendC::Reg::Muls(nA, gA, kNegAlpha, fullMask);
                    AscendC::Reg::Muls(nB, gB, kNegAlpha, fullMask);
                    AscendC::Reg::Mins(nA, nA, kExpMax, fullMask);
                    AscendC::Reg::Mins(nB, nB, kExpMax, fullMask);

                    AscendC::Reg::Exp<half, &kFastExpMode>(eA, nA, fullMask);
                    AscendC::Reg::Exp<half, &kFastExpMode>(eB, nB, fullMask);
                    AscendC::Reg::Adds(dA, eA, kOne, fullMask);
                    AscendC::Reg::Adds(dB, eB, kOne, fullMask);
                    AscendC::Reg::Div<half, &kFastDivMode>(sA, gA, dA, fullMask);
                    AscendC::Reg::Div<half, &kFastDivMode>(sB, gB, dB, fullMask);

                    AscendC::Reg::Mins(uA, uA, kLimit, fullMask);
                    AscendC::Reg::Mins(uB, uB, kLimit, fullMask);
                    AscendC::Reg::Maxs(uA, uA, kNegLimit, fullMask);
                    AscendC::Reg::Maxs(uB, uB, kNegLimit, fullMask);
                    AscendC::Reg::Adds(uA, uA, kOne, fullMask);
                    AscendC::Reg::Adds(uB, uB, kOne, fullMask);

                    AscendC::Reg::Mul(yA, sA, uA, fullMask);
                    AscendC::Reg::Mul(yB, sB, uB, fullMask);

                    AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outA, yA, fullMask);
                    AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(outB, yB, fullMask);
                    AscendC::Reg::DataCopy<bfloat16_t>(dst, outA, outOff, fullMask);
                    AscendC::Reg::DataCopy<bfloat16_t>(dstB, outB, outOff, fullMask);
                }
            }
        }
        return;
    }

    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> gateReg, upReg, outReg;
        AscendC::Reg::RegTensor<float> gFp32, uFp32, negReg, expReg, denomReg, siluReg, yReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t r = 0; r < rowLoops; ++r) {
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, srcStride, v, kVecLenFp32);
                AscendC::Reg::AddrReg outOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, v, kVecLenFp32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(gateReg, gateSrc, inOff);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(upReg, upSrc, inOff);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(gFp32, gateReg, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(uFp32, upReg, fullMask);

                AscendC::Reg::Mins(gFp32, gFp32, 7.0F, fullMask);
                AscendC::Reg::Muls(negReg, gFp32, -1.702F, fullMask);
                AscendC::Reg::Exp<float, &kFastExpMode>(expReg, negReg, fullMask);
                AscendC::Reg::Adds(denomReg, expReg, 1.0F, fullMask);
                AscendC::Reg::Div<float, &kFastDivMode>(siluReg, gFp32, denomReg, fullMask);

                AscendC::Reg::Mins(uFp32, uFp32, 7.0F, fullMask);
                AscendC::Reg::Maxs(uFp32, uFp32, -7.0F, fullMask);
                AscendC::Reg::Adds(uFp32, uFp32, 1.0F, fullMask);
                AscendC::Reg::Mul(yReg, siluReg, uFp32, fullMask);

                AscendC::Reg::Cast<bfloat16_t, float, kCastFp32ToBf16Pack>(outReg, yReg, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, outReg, outOff,
                                                                                           fullMask);
            }
        }
    }
}

// Pure 16-bit FP16 SwiGLU7 + ComputeMxGroupMaxExp in ONE register pass (ZERO FP32, ZERO BF16->FP16 input casts!):
//   GMM1 writes native 16-bit FP16 (half) directly into internal slotA / offSharedGmm1Out via Cube FixPipe.
//   AIV loads FP16 directly via DIST_DINTLV_B16, computes SwiGLU7 in 128-wide FP16 (2-row unrolled),
//   converts final output to BF16 (required by Ascend950 hardware Cast<fp4x2_e2m1_t, bfloat16_t>),
//   and computes per-32-element max BF16 exponent in-register!
__aicore__ inline void RunSwiGlu7Fp16AndMaxExpDeintlv(__ubuf__ half* gateSrc, __ubuf__ half* upSrc,
                                                      __ubuf__ bfloat16_t* actDeintlvDst, __ubuf__ uint16_t* maxExpDst,
                                                      uint32_t rows, uint32_t cols, uint32_t srcStride)
{
    const half kOne = static_cast<half>(1.0F);
    const half kLimit = static_cast<half>(7.0F);
    const half kNegLimitG = static_cast<half>(-6.15F);  // -6.15 * -1.702 = 10.467 -> exp <= 35136 < FP16 max!
    const half kNegLimitU = static_cast<half>(-7.0F);
    const half kNegAlpha = static_cast<half>(-1.702F);
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    int64_t halfStep = 128;
    int64_t scStep = kScaleElemsPerDataLoop;  // 8

    if (cols == 2U * kVecLenFp16) {
        int64_t sStep = static_cast<int64_t>(srcStride);
        const uint16_t pairRows = rowLoops >> 1U;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<half> g0a, g1a, u0a, u1a, e0a, e1a;
            AscendC::Reg::RegTensor<half> g0b, g1b, u0b, u1b, e0b, e1b;
            AscendC::Reg::RegTensor<bfloat16_t> out0a, out1a, out0b, out1b;
            AscendC::Reg::RegTensor<uint16_t> expMaskReg, maxEa, maxEb;
            AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::UnalignReg unalignReg;

            // 2-row unrolled (512 elems/iter): ZERO input BF16->FP16 casts!
            for (uint16_t r = 0; r < pairRows; ++r) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0a, g1a, gateSrc, sStep);
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0b, g1b, gateSrc, sStep);
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0a, u1a, upSrc, sStep);
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0b, u1b, upSrc, sStep);

                AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
                AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
                AscendC::Reg::Mins(g0b, g0b, kLimit, fullMask);
                AscendC::Reg::Mins(g1b, g1b, kLimit, fullMask);
                AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g0b, g0b, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1b, g1b, kNegLimitG, fullMask);

                AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e0b, g0b, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1b, g1b, kNegAlpha, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e0b, e0b, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1b, e1b, fullMask);

                // Hide Exp latency completely with u-branch clamp + bias + Mul(g, u+1)!
                AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
                AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
                AscendC::Reg::Mins(u0b, u0b, kLimit, fullMask);
                AscendC::Reg::Mins(u1b, u1b, kLimit, fullMask);
                AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u0b, u0b, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1b, u1b, kNegLimitU, fullMask);
                AscendC::Reg::MulDstAdd(u0a, g0a, g0a, fullMask);
                AscendC::Reg::MulDstAdd(u1a, g1a, g1a, fullMask);
                AscendC::Reg::MulDstAdd(u0b, g0b, g0b, fullMask);
                AscendC::Reg::MulDstAdd(u1b, g1b, g1b, fullMask);

                AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
                AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
                AscendC::Reg::Adds(e0b, e0b, kOne, fullMask);
                AscendC::Reg::Adds(e1b, e1b, kOne, fullMask);

                AscendC::Reg::Div<half, &kFastDivMode>(g0a, u0a, e0a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1a, u1a, e1a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0b, u0b, e0b, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1b, u1b, e1b, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0a, g0a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1a, g1a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0b, g0b, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1b, g1b, fullMask);

                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out0a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out1a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out0b, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out1b, halfStep, fullMask);

                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out0a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out1a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out0b, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out1b, expMaskReg, fullMask);
                AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)u0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)u1a, fullMask);
                AscendC::Reg::Max(maxEb, (AscendC::Reg::RegTensor<uint16_t>&)u0b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)u1b, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEb, maxEb, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEa, unalignReg, scStep);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEb, unalignReg, scStep);
            }
            if ((rowLoops & 1U) != 0U) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0a, g1a, gateSrc, sStep);
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0a, u1a, upSrc, sStep);
                AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
                AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
                AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
                AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
                AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
                AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
                AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
                AscendC::Reg::MulDstAdd(u0a, g0a, g0a, fullMask);
                AscendC::Reg::MulDstAdd(u1a, g1a, g1a, fullMask);
                AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
                AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0a, u0a, e0a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1a, u1a, e1a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0a, g0a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1a, g1a, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out0a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out1a, halfStep, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out0a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out1a, expMaskReg, fullMask);
                AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)u0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)u1a, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEa, unalignReg, scStep);
            }
            AscendC::Reg::DataCopyUnAlignPost(maxExpDst, unalignReg, 0);
        }
        return;
    }

    // General multi-256 column path (e.g., Shared Experts SI=1280 = 5 * 256): ZERO input BF16->FP16 casts!
    const uint16_t pairLoops = static_cast<uint16_t>(cols / (2U * kVecLenFp16));
    int64_t chunkStep = 256;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<half> g0, g1, u0, u1, e0, e1;
        AscendC::Reg::RegTensor<bfloat16_t> out0, out1;
        AscendC::Reg::RegTensor<uint16_t> expMaskReg, maxE;
        AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignReg unalignReg;

        for (uint16_t r = 0; r < rowLoops; ++r) {
            __ubuf__ half* gRow = gateSrc + static_cast<uint32_t>(r) * srcStride;
            __ubuf__ half* uRow = upSrc + static_cast<uint32_t>(r) * srcStride;
            for (uint16_t vp = 0; vp < pairLoops; ++vp) {
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0, g1, gRow, chunkStep);
                AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0, u1, uRow, chunkStep);

                AscendC::Reg::Mins(g0, g0, kLimit, fullMask);
                AscendC::Reg::Mins(g1, g1, kLimit, fullMask);
                AscendC::Reg::Maxs(g0, g0, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1, g1, kNegLimitG, fullMask);

                AscendC::Reg::Muls(e0, g0, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1, g1, kNegAlpha, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(e0, e0, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1, e1, fullMask);

                AscendC::Reg::Mins(u0, u0, kLimit, fullMask);
                AscendC::Reg::Mins(u1, u1, kLimit, fullMask);
                AscendC::Reg::Maxs(u0, u0, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1, u1, kNegLimitU, fullMask);
                AscendC::Reg::MulDstAdd(u0, g0, g0, fullMask);
                AscendC::Reg::MulDstAdd(u1, g1, g1, fullMask);

                AscendC::Reg::Adds(e0, e0, kOne, fullMask);
                AscendC::Reg::Adds(e1, e1, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0, u0, e0, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1, u1, e1, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0, g0, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1, g1, fullMask);

                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out0, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out1, halfStep, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out0, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1,
                                  (AscendC::Reg::RegTensor<uint16_t>&)out1, expMaskReg, fullMask);
                AscendC::Reg::Max(maxE, (AscendC::Reg::RegTensor<uint16_t>&)u0,
                                  (AscendC::Reg::RegTensor<uint16_t>&)u1, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxE, maxE, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxE, unalignReg, scStep);
            }
        }
        AscendC::Reg::DataCopyUnAlignPost(maxExpDst, unalignReg, 0);
    }
}

// 1-Pass Fused FP16 SwiGLU7 -> In-Register E8M0 Scale + 4-Step Interleave Broadcast -> Direct MXFP4 Store!
// Eliminates the 32 KB actUb write, 32 KB actUb reload, and 2 PipeBarrier<PIPE_V>() per 128x128 wave slice!
// Input: gateSrc/upSrc contiguous [2*rowPairs, 128] FP16 (2 rows = 256 elems per unit, 2x unrolled = 4 rows/iter).
// Output: qOutDst [2*rowPairs, 64] packed MXFP4, rawScU16Scratch [2*rowPairs*4] uint16 E8M0 scales (pack via PackMxScalesU16ToU8).
__aicore__ inline void RunSwiGlu7Fp16ToMxFp4Direct(__ubuf__ half* gateSrc, __ubuf__ half* upSrc,
                                                   __ubuf__ int8_t* qOutDst, __ubuf__ uint16_t* rawScU16Scratch,
                                                   uint32_t rowPairs)
{
    const half kOne = static_cast<half>(1.0F);
    const half kLimit = static_cast<half>(7.0F);
    const half kNegLimitG = static_cast<half>(-6.15F);
    const half kNegLimitU = static_cast<half>(-7.0F);
    const half kNegAlpha = static_cast<half>(-1.702F);
    const uint16_t pairIters = static_cast<uint16_t>(rowPairs >> 1U);
    int64_t inStep = 256;
    int64_t scStep = kScaleElemsPerDataLoop;  // 8
    int64_t outStep = kFp4OutBytesPerStore;   // 64

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<half> g0a, g1a, u0a, u1a, e0a, e1a;
        AscendC::Reg::RegTensor<half> g0b, g1b, u0b, u1b, e0b, e1b;
        AscendC::Reg::RegTensor<bfloat16_t> out0a, out1a, out0b, out1b;
        AscendC::Reg::RegTensor<uint16_t> expMaskReg, outMaxExpReg, expBiasReg;
        AscendC::Reg::RegTensor<uint16_t> maxEa, maxEb, shEa, shEb, outScEa, outScEb, recEa, recEb, tmpR;
        AscendC::Reg::RegTensor<fp4x2_e2m1_t> oa0, oa1, ob0, ob1;
        AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
        AscendC::Reg::Duplicate(outMaxExpReg, kFp4E2M1MaxExp);
        AscendC::Reg::Duplicate(expBiasReg, kBf16ExpBias);
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignReg unalignReg;

        for (uint16_t r = 0; r < pairIters; ++r) {
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0a, g1a, gateSrc, inStep);
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0b, g1b, gateSrc, inStep);
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0a, u1a, upSrc, inStep);
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0b, u1b, upSrc, inStep);

            AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
            AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
            AscendC::Reg::Mins(g0b, g0b, kLimit, fullMask);
            AscendC::Reg::Mins(g1b, g1b, kLimit, fullMask);
            AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
            AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
            AscendC::Reg::Maxs(g0b, g0b, kNegLimitG, fullMask);
            AscendC::Reg::Maxs(g1b, g1b, kNegLimitG, fullMask);

            AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
            AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
            AscendC::Reg::Muls(e0b, g0b, kNegAlpha, fullMask);
            AscendC::Reg::Muls(e1b, g1b, kNegAlpha, fullMask);

            AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
            AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
            AscendC::Reg::Exp<half, &kFastExpMode>(e0b, e0b, fullMask);
            AscendC::Reg::Exp<half, &kFastExpMode>(e1b, e1b, fullMask);

            AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
            AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
            AscendC::Reg::Mins(u0b, u0b, kLimit, fullMask);
            AscendC::Reg::Mins(u1b, u1b, kLimit, fullMask);
            AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
            AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
            AscendC::Reg::Maxs(u0b, u0b, kNegLimitU, fullMask);
            AscendC::Reg::Maxs(u1b, u1b, kNegLimitU, fullMask);
            AscendC::Reg::MulDstAdd(u0a, g0a, g0a, fullMask);
            AscendC::Reg::MulDstAdd(u1a, g1a, g1a, fullMask);
            AscendC::Reg::MulDstAdd(u0b, g0b, g0b, fullMask);
            AscendC::Reg::MulDstAdd(u1b, g1b, g1b, fullMask);

            AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
            AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
            AscendC::Reg::Adds(e0b, e0b, kOne, fullMask);
            AscendC::Reg::Adds(e1b, e1b, kOne, fullMask);

            AscendC::Reg::Div<half, &kFastDivMode>(g0a, u0a, e0a, fullMask);
            AscendC::Reg::Div<half, &kFastDivMode>(g1a, u1a, e1a, fullMask);
            AscendC::Reg::Div<half, &kFastDivMode>(g0b, u0b, e0b, fullMask);
            AscendC::Reg::Div<half, &kFastDivMode>(g1b, u1b, e1b, fullMask);

            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0a, g0a, fullMask);
            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1a, g1a, fullMask);
            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0b, g0b, fullMask);
            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1b, g1b, fullMask);

            // In-register per-32 max exponent -> E8M0 scale + reciprocal scale (ZERO actUb write/reload!)
            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0a,
                              (AscendC::Reg::RegTensor<uint16_t>&)out0a, expMaskReg, fullMask);
            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1a,
                              (AscendC::Reg::RegTensor<uint16_t>&)out1a, expMaskReg, fullMask);
            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0b,
                              (AscendC::Reg::RegTensor<uint16_t>&)out0b, expMaskReg, fullMask);
            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1b,
                              (AscendC::Reg::RegTensor<uint16_t>&)out1b, expMaskReg, fullMask);
            AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)u0a,
                              (AscendC::Reg::RegTensor<uint16_t>&)u1a, fullMask);
            AscendC::Reg::Max(maxEb, (AscendC::Reg::RegTensor<uint16_t>&)u0b,
                              (AscendC::Reg::RegTensor<uint16_t>&)u1b, fullMask);
            AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
            AscendC::Reg::ReduceMaxWithDataBlock(maxEb, maxEb, fullMask);

            AscendC::Reg::Max(maxEa, maxEa, outMaxExpReg, fullMask);
            AscendC::Reg::Max(maxEb, maxEb, outMaxExpReg, fullMask);
            AscendC::Reg::Sub(shEa, maxEa, outMaxExpReg, fullMask);
            AscendC::Reg::Sub(shEb, maxEb, outMaxExpReg, fullMask);
            AscendC::Reg::ShiftRights(outScEa, shEa, kBf16ExpShift, fullMask);
            AscendC::Reg::ShiftRights(outScEb, shEb, kBf16ExpShift, fullMask);
            AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                rawScU16Scratch, outScEa, unalignReg, scStep);
            AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                rawScU16Scratch, outScEb, unalignReg, scStep);

            AscendC::Reg::Sub(recEa, expBiasReg, shEa, fullMask);
            AscendC::Reg::Sub(recEb, expBiasReg, shEb, fullMask);

            // 4-step in-register broadcast: [s0..s7] (8 lanes) -> [s0x16, s1x16, ..., s7x16] (128 lanes)!
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEb, tmpR, recEb, recEb);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEb, tmpR, recEb, recEb);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEb, tmpR, recEb, recEb);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEb, tmpR, recEb, recEb);

            AscendC::Reg::Mul(out0a, out0a, (AscendC::Reg::RegTensor<bfloat16_t>&)recEa, fullMask);
            AscendC::Reg::Mul(out1a, out1a, (AscendC::Reg::RegTensor<bfloat16_t>&)recEa, fullMask);
            AscendC::Reg::Mul(out0b, out0b, (AscendC::Reg::RegTensor<bfloat16_t>&)recEb, fullMask);
            AscendC::Reg::Mul(out1b, out1b, (AscendC::Reg::RegTensor<bfloat16_t>&)recEb, fullMask);
            AscendC::Reg::Interleave(out0a, out1a, out0a, out1a);
            AscendC::Reg::Interleave(out0b, out1b, out0b, out1b);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa0, out0a, fullMask);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa1, out1a, fullMask);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(ob0, out0b, fullMask);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(ob1, out1b, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)oa0, outStep, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)oa1, outStep, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)ob0, outStep, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)ob1, outStep, fullMask);
        }

        if ((rowPairs & 1U) != 0U) {
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(g0a, g1a, gateSrc, inStep);
            AscendC::Reg::DataCopy<half, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(u0a, u1a, upSrc, inStep);
            AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
            AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
            AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
            AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
            AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
            AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
            AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
            AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
            AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
            AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
            AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
            AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
            AscendC::Reg::MulDstAdd(u0a, g0a, g0a, fullMask);
            AscendC::Reg::MulDstAdd(u1a, g1a, g1a, fullMask);
            AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
            AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
            AscendC::Reg::Div<half, &kFastDivMode>(g0a, u0a, e0a, fullMask);
            AscendC::Reg::Div<half, &kFastDivMode>(g1a, u1a, e1a, fullMask);
            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0a, g0a, fullMask);
            AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1a, g1a, fullMask);

            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u0a,
                              (AscendC::Reg::RegTensor<uint16_t>&)out0a, expMaskReg, fullMask);
            AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)u1a,
                              (AscendC::Reg::RegTensor<uint16_t>&)out1a, expMaskReg, fullMask);
            AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)u0a,
                              (AscendC::Reg::RegTensor<uint16_t>&)u1a, fullMask);
            AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
            AscendC::Reg::Max(maxEa, maxEa, outMaxExpReg, fullMask);
            AscendC::Reg::Sub(shEa, maxEa, outMaxExpReg, fullMask);
            AscendC::Reg::ShiftRights(outScEa, shEa, kBf16ExpShift, fullMask);
            AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                rawScU16Scratch, outScEa, unalignReg, scStep);
            AscendC::Reg::Sub(recEa, expBiasReg, shEa, fullMask);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Interleave(recEa, tmpR, recEa, recEa);
            AscendC::Reg::Mul(out0a, out0a, (AscendC::Reg::RegTensor<bfloat16_t>&)recEa, fullMask);
            AscendC::Reg::Mul(out1a, out1a, (AscendC::Reg::RegTensor<bfloat16_t>&)recEa, fullMask);
            AscendC::Reg::Interleave(out0a, out1a, out0a, out1a);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa0, out0a, fullMask);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa1, out1a, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)oa0, outStep, fullMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                qOutDst, (AscendC::Reg::RegTensor<int8_t>&)oa1, outStep, fullMask);
        }
        AscendC::Reg::DataCopyUnAlignPost(rawScU16Scratch, unalignReg, 0);
    }
}

__aicore__ inline void PackMxScalesU16ToU8(__ubuf__ uint16_t* rawScU16, __ubuf__ uint16_t* packedU8Dst,
                                           uint32_t scaleCount)
{
    const uint16_t scaleLoops = static_cast<uint16_t>((scaleCount + 127U) / 128U);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> scReg;
        AscendC::Reg::MaskReg scaleMask;
        for (uint16_t i = 0; i < scaleLoops; ++i) {
            scaleMask = AscendC::Reg::UpdateMask<uint16_t>(scaleCount);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                scReg, rawScU16, kScaleElemsPerVec);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK_B16>(
                packedU8Dst, scReg, kScalePackElems, scaleMask);
        }
    }
}

// Pure 16-bit FP16 SwiGLU7 fallback for non-256-multiple column widths (ZERO FP32!)
__aicore__ inline void RunSwiGlu7Fp16ToBf16Tile(__ubuf__ half* gateSrc, __ubuf__ half* upSrc,
                                               __ubuf__ bfloat16_t* dst, uint32_t rows, uint32_t cols,
                                               uint32_t srcStride, uint32_t dstStride)
{
    const half kOne = static_cast<half>(1.0F);
    const half kLimit = static_cast<half>(7.0F);
    const half kNegLimitG = static_cast<half>(-6.15F);  // -6.15 * -1.702 = 10.467 -> exp <= 35136 < FP16 max!
    const half kNegLimitU = static_cast<half>(-7.0F);
    const half kNegAlpha = static_cast<half>(-1.702F);
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    const uint16_t vecLoops = static_cast<uint16_t>((cols + kVecLenFp16 - 1U) / kVecLenFp16);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<half> g, u, e;
        AscendC::Reg::RegTensor<bfloat16_t> out;
        for (uint16_t r = 0; r < rowLoops; ++r) {
            uint32_t rem = cols;
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<half>(rem);
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<half>(r, srcStride, v, kVecLenFp16);
                AscendC::Reg::AddrReg outOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(r, dstStride, v, kVecLenFp16);
                AscendC::Reg::DataCopy<half>(g, gateSrc, inOff);
                AscendC::Reg::DataCopy<half>(u, upSrc, inOff);
                AscendC::Reg::Mins(g, g, kLimit, m);
                AscendC::Reg::Maxs(g, g, kNegLimitG, m);
                AscendC::Reg::Muls(e, g, kNegAlpha, m);
                AscendC::Reg::Exp<half, &kFastExpMode>(e, e, m);
                AscendC::Reg::Mins(u, u, kLimit, m);
                AscendC::Reg::Maxs(u, u, kNegLimitU, m);
                AscendC::Reg::Adds(u, u, kOne, m);
                AscendC::Reg::Mul(g, g, u, m);
                AscendC::Reg::Adds(e, e, kOne, m);
                AscendC::Reg::Div<half, &kFastDivMode>(g, g, e, m);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out, g, m);
                AscendC::Reg::DataCopy<bfloat16_t>(dst, out, outOff, m);
            }
        }
    }
}

// FUSED SwiGLU7 + ComputeMxGroupMaxExp in ONE register pass (128-wide FP16, DIST_DINTLV_B16 loads!):
//   1) Loads 256 BF16 gate & 256 BF16 up in 2 UB loads (instead of 4) already deinterleaved (even/odd).
//   2) Interleaves up-clamp+bias between Exp and Div to hide SFU latency.
//   3) Computes per-32-element max BF16 exponent directly from (out0, out1) registers and stores
//      deinterleaved [out0, out1] to actDst (100% eliminating ComputeMxGroupMaxExp UB reload & PipeBarrier!).
__aicore__ inline void RunSwiGlu7AndMaxExpDeintlv(__ubuf__ bfloat16_t* gateSrc, __ubuf__ bfloat16_t* upSrc,
                                                  __ubuf__ bfloat16_t* actDeintlvDst, __ubuf__ uint16_t* maxExpDst,
                                                  uint32_t rows, uint32_t cols, uint32_t srcStride)
{
    const half kOne = static_cast<half>(1.0F);
    const half kLimit = static_cast<half>(7.0F);
    const half kNegLimitG = static_cast<half>(-6.15F);  // -6.15 * -1.702 = 10.467 -> exp <= 35136 < FP16 max!
    const half kNegLimitU = static_cast<half>(-7.0F);
    const half kNegAlpha = static_cast<half>(-1.702F);
    const uint16_t rowLoops = static_cast<uint16_t>(rows);
    int64_t halfStep = 128;
    int64_t scStep = kScaleElemsPerDataLoop;  // 8

    if (cols == 2U * kVecLenFp16) {
        int64_t sStep = static_cast<int64_t>(srcStride);
        const uint16_t pairRows = rowLoops >> 1U;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> gIn0a, gIn1a, uIn0a, uIn1a;
            AscendC::Reg::RegTensor<bfloat16_t> gIn0b, gIn1b, uIn0b, uIn1b;
            AscendC::Reg::RegTensor<half> g0a, g1a, u0a, u1a, e0a, e1a;
            AscendC::Reg::RegTensor<half> g0b, g1b, u0b, u1b, e0b, e1b;
            AscendC::Reg::RegTensor<uint16_t> expMaskReg, maxEa, maxEb;
            AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::UnalignReg unalignReg;

            // 2-row unrolled (512 elems/iter): hides Exp & Div SFU latency and computes t = g * (u+1) BEFORE Div!
            for (uint16_t r = 0; r < pairRows; ++r) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(gIn0a, gIn1a, gateSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(gIn0b, gIn1b, gateSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(uIn0a, uIn1a, upSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(uIn0b, uIn1b, upSrc, sStep);

                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g0a, gIn0a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g1a, gIn1a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g0b, gIn0b, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g1b, gIn1b, fullMask);

                AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
                AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
                AscendC::Reg::Mins(g0b, g0b, kLimit, fullMask);
                AscendC::Reg::Mins(g1b, g1b, kLimit, fullMask);
                AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g0b, g0b, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1b, g1b, kNegLimitG, fullMask);

                AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e0b, g0b, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1b, g1b, kNegAlpha, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e0b, e0b, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1b, e1b, fullMask);

                // Hide Exp latency completely with u-branch Cast + clamp + bias + Mul(g, u+1)!
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u0a, uIn0a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u1a, uIn1a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u0b, uIn0b, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u1b, uIn1b, fullMask);
                AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
                AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
                AscendC::Reg::Mins(u0b, u0b, kLimit, fullMask);
                AscendC::Reg::Mins(u1b, u1b, kLimit, fullMask);
                AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u0b, u0b, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1b, u1b, kNegLimitU, fullMask);
                AscendC::Reg::Adds(u0a, u0a, kOne, fullMask);
                AscendC::Reg::Adds(u1a, u1a, kOne, fullMask);
                AscendC::Reg::Adds(u0b, u0b, kOne, fullMask);
                AscendC::Reg::Adds(u1b, u1b, kOne, fullMask);
                AscendC::Reg::Mul(g0a, g0a, u0a, fullMask);
                AscendC::Reg::Mul(g1a, g1a, u1a, fullMask);
                AscendC::Reg::Mul(g0b, g0b, u0b, fullMask);
                AscendC::Reg::Mul(g1b, g1b, u1b, fullMask);

                AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
                AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
                AscendC::Reg::Adds(e0b, e0b, kOne, fullMask);
                AscendC::Reg::Adds(e1b, e1b, kOne, fullMask);

                // Direct Div(g*(u+1), 1+exp(-alpha*g)) removes Mul from post-Div critical path!
                AscendC::Reg::Div<half, &kFastDivMode>(g0a, g0a, e0a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1a, g1a, e1a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0b, g0b, e0b, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1b, g1b, e1b, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn0a, g0a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn1a, g1a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn0b, g0b, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn1b, g1b, fullMask);

                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn0a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn1a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn0b, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn1b, halfStep, fullMask);

                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn0a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn1a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn1a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn0b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn0b, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn1b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn1b, expMaskReg, fullMask);
                AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)uIn0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)uIn1a, fullMask);
                AscendC::Reg::Max(maxEb, (AscendC::Reg::RegTensor<uint16_t>&)uIn0b,
                                  (AscendC::Reg::RegTensor<uint16_t>&)uIn1b, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEb, maxEb, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEa, unalignReg, scStep);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEb, unalignReg, scStep);
            }
            if ((rowLoops & 1U) != 0U) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(gIn0a, gIn1a, gateSrc, sStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(uIn0a, uIn1a, upSrc, sStep);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g0a, gIn0a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g1a, gIn1a, fullMask);
                AscendC::Reg::Mins(g0a, g0a, kLimit, fullMask);
                AscendC::Reg::Mins(g1a, g1a, kLimit, fullMask);
                AscendC::Reg::Maxs(g0a, g0a, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1a, g1a, kNegLimitG, fullMask);
                AscendC::Reg::Muls(e0a, g0a, kNegAlpha, fullMask);
                AscendC::Reg::Muls(e1a, g1a, kNegAlpha, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e0a, e0a, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1a, e1a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u0a, uIn0a, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u1a, uIn1a, fullMask);
                AscendC::Reg::Mins(u0a, u0a, kLimit, fullMask);
                AscendC::Reg::Mins(u1a, u1a, kLimit, fullMask);
                AscendC::Reg::Maxs(u0a, u0a, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1a, u1a, kNegLimitU, fullMask);
                AscendC::Reg::MulDstAdd(u0a, g0a, g0a, fullMask);
                AscendC::Reg::MulDstAdd(u1a, g1a, g1a, fullMask);
                AscendC::Reg::Adds(e0a, e0a, kOne, fullMask);
                AscendC::Reg::Adds(e1a, e1a, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0a, u0a, e0a, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1a, u1a, e1a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn0a, g0a, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(gIn1a, g1a, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn0a, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, gIn1a, halfStep, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn0a, expMaskReg, fullMask);
                AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)uIn1a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)gIn1a, expMaskReg, fullMask);
                AscendC::Reg::Max(maxEa, (AscendC::Reg::RegTensor<uint16_t>&)uIn0a,
                                  (AscendC::Reg::RegTensor<uint16_t>&)uIn1a, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxEa, maxEa, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxEa, unalignReg, scStep);
            }
            AscendC::Reg::DataCopyUnAlignPost(maxExpDst, unalignReg, 0);
        }
        return;
    }

    // General multi-256 column path (e.g., Shared Experts SI=1280 = 5 * 256)
    const uint16_t pairLoops = static_cast<uint16_t>(cols / (2U * kVecLenFp16));
    int64_t chunkStep = 256;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> gIn0, gIn1, uIn0, uIn1, out0, out1;
        AscendC::Reg::RegTensor<half> g0, g1, u0, u1, n0, n1, e0, e1;
        AscendC::Reg::RegTensor<uint16_t> expMaskReg, exp0, exp1, maxE;
        AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<half, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::UnalignReg unalignReg;

        for (uint16_t r = 0; r < rowLoops; ++r) {
            __ubuf__ bfloat16_t* gRow = gateSrc + static_cast<uint32_t>(r) * srcStride;
            __ubuf__ bfloat16_t* uRow = upSrc + static_cast<uint32_t>(r) * srcStride;
            for (uint16_t vp = 0; vp < pairLoops; ++vp) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(gIn0, gIn1, gRow, chunkStep);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_DINTLV_B16>(uIn0, uIn1, uRow, chunkStep);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g0, gIn0, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(g1, gIn1, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u0, uIn0, fullMask);
                AscendC::Reg::Cast<half, bfloat16_t, kCastBf16ToFp16>(u1, uIn1, fullMask);

                AscendC::Reg::Mins(g0, g0, kLimit, fullMask);
                AscendC::Reg::Mins(g1, g1, kLimit, fullMask);
                AscendC::Reg::Maxs(g0, g0, kNegLimitG, fullMask);
                AscendC::Reg::Maxs(g1, g1, kNegLimitG, fullMask);

                AscendC::Reg::Muls(n0, g0, kNegAlpha, fullMask);
                AscendC::Reg::Muls(n1, g1, kNegAlpha, fullMask);

                AscendC::Reg::Exp<half, &kFastExpMode>(e0, n0, fullMask);
                AscendC::Reg::Exp<half, &kFastExpMode>(e1, n1, fullMask);

                AscendC::Reg::Mins(u0, u0, kLimit, fullMask);
                AscendC::Reg::Mins(u1, u1, kLimit, fullMask);
                AscendC::Reg::Maxs(u0, u0, kNegLimitU, fullMask);
                AscendC::Reg::Maxs(u1, u1, kNegLimitU, fullMask);
                AscendC::Reg::Adds(u0, u0, kOne, fullMask);
                AscendC::Reg::Adds(u1, u1, kOne, fullMask);

                AscendC::Reg::Adds(e0, e0, kOne, fullMask);
                AscendC::Reg::Adds(e1, e1, kOne, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g0, g0, e0, fullMask);
                AscendC::Reg::Div<half, &kFastDivMode>(g1, g1, e1, fullMask);

                AscendC::Reg::Mul(g0, g0, u0, fullMask);
                AscendC::Reg::Mul(g1, g1, u1, fullMask);

                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out0, g0, fullMask);
                AscendC::Reg::Cast<bfloat16_t, half, kCastFp16ToBf16>(out1, g1, fullMask);

                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out0, halfStep, fullMask);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    actDeintlvDst, out1, halfStep, fullMask);
                AscendC::Reg::And(exp0, (AscendC::Reg::RegTensor<uint16_t>&)out0, expMaskReg, fullMask);
                AscendC::Reg::And(exp1, (AscendC::Reg::RegTensor<uint16_t>&)out1, expMaskReg, fullMask);
                AscendC::Reg::Max(maxE, exp0, exp1, fullMask);
                AscendC::Reg::ReduceMaxWithDataBlock(maxE, maxE, fullMask);
                AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                    maxExpDst, maxE, unalignReg, scStep);
            }
        }
        AscendC::Reg::DataCopyUnAlignPost(maxExpDst, unalignReg, 0);
    }
}

// Fused 6-row weighted BF16 -> FP32 accumulate -> BF16 cast in ONE __VEC_SCOPE__:
//   dst = bf16(w0*s0 + w1*s1 + w2*s2 + w3*s3 + w4*s4 + w5*s5)
//   ZERO intermediate FP32 accUb traffic and ZERO PipeBarrier<PIPE_V>() per token!
__aicore__ inline void ReduceWeighted6Bf16ToBf16(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* base, uint32_t cols,
                                                 float w0, float w1, float w2, float w3, float w4, float w5)
{
    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    int64_t step = static_cast<int64_t>(kVecLenFp32);
    __ubuf__ bfloat16_t* s0 = base;
    __ubuf__ bfloat16_t* s1 = base + cols;
    __ubuf__ bfloat16_t* s2 = base + 2U * cols;
    __ubuf__ bfloat16_t* s3 = base + 3U * cols;
    __ubuf__ bfloat16_t* s4 = base + 4U * cols;
    __ubuf__ bfloat16_t* s5 = base + 5U * cols;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> in0, in1, in2, outReg;
        AscendC::Reg::RegTensor<float> x0, x1, x2, accReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < vecLoops; ++i) {
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in0, s0, step);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in1, s1, step);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in2, s2, step);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x0, in0, fullMask);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x1, in1, fullMask);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x2, in2, fullMask);
            AscendC::Reg::Muls(accReg, x0, w0, fullMask);
            AscendC::Reg::Axpy(accReg, x1, w1, fullMask);
            AscendC::Reg::Axpy(accReg, x2, w2, fullMask);

            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in0, s3, step);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in1, s4, step);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in2, s5, step);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x0, in0, fullMask);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x1, in1, fullMask);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x2, in2, fullMask);
            AscendC::Reg::Axpy(accReg, x0, w3, fullMask);
            AscendC::Reg::Axpy(accReg, x1, w4, fullMask);
            AscendC::Reg::Axpy(accReg, x2, w5, fullMask);

            AscendC::Reg::Cast<bfloat16_t, float, kCastFp32ToBf16Pack>(outReg, accReg, fullMask);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, outReg, step, fullMask);
        }
    }
}

//   acc += w0*s0 + w1*s1 + w2*s2 + w3*s3 (loads acc once, accumulates 4 rows in registers, stores acc once)
__aicore__ inline void AccumWeighted4Bf16Rows(__ubuf__ float* acc, __ubuf__ bfloat16_t* s0, __ubuf__ bfloat16_t* s1,
                                              __ubuf__ bfloat16_t* s2, __ubuf__ bfloat16_t* s3, float w0, float w1,
                                              float w2, float w3, uint32_t cols, bool isFirst)
{
    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    int64_t step = static_cast<int64_t>(kVecLenFp32);
    __ubuf__ float* accRd = acc;
    __ubuf__ float* accWr = acc;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> in0, in1, in2, in3;
        AscendC::Reg::RegTensor<float> x0, x1, x2, x3, accReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        if (isFirst) {
            for (uint16_t i = 0; i < vecLoops; ++i) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in0, s0, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in1, s1, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in2, s2, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in3, s3, step);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x0, in0, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x1, in1, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x2, in2, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x3, in3, fullMask);
                AscendC::Reg::Muls(accReg, x0, w0, fullMask);
                AscendC::Reg::Axpy(accReg, x1, w1, fullMask);
                AscendC::Reg::Axpy(accReg, x2, w2, fullMask);
                AscendC::Reg::Axpy(accReg, x3, w3, fullMask);
                AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accReg, step,
                                                                                           fullMask);
            }
        } else {
            for (uint16_t i = 0; i < vecLoops; ++i) {
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in0, s0, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in1, s1, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in2, s2, step);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                       AscendC::Reg::LoadDist::DIST_UNPACK_B16>(in3, s3, step);
                AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accReg, accRd, step);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x0, in0, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x1, in1, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x2, in2, fullMask);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(x3, in3, fullMask);
                AscendC::Reg::Axpy(accReg, x0, w0, fullMask);
                AscendC::Reg::Axpy(accReg, x1, w1, fullMask);
                AscendC::Reg::Axpy(accReg, x2, w2, fullMask);
                AscendC::Reg::Axpy(accReg, x3, w3, fullMask);
                AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accReg, step,
                                                                                           fullMask);
            }
        }
    }
}

// Fused regbase BF16 -> FP32 weighted accumulation for Unpermute (2x unrolled + Axpy):
//   if (isFirst): acc[i] = weight * float(src[i])
//   else:         acc[i] += weight * float(src[i])
__aicore__ inline void AccumWeightedBf16Row(__ubuf__ float* acc, __ubuf__ bfloat16_t* src, float weight,
                                            uint32_t cols, bool isFirst)
{
    if ((cols & 127U) == 0U) {
        const uint16_t pairLoops = static_cast<uint16_t>(cols / (2U * kVecLenFp32));
        int64_t step = static_cast<int64_t>(kVecLenFp32);
        __ubuf__ float* accRd = acc;
        __ubuf__ float* accWr = acc;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<bfloat16_t> inA, inB;
            AscendC::Reg::RegTensor<float> xA, xB, accA, accB;
            AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            if (isFirst) {
                for (uint16_t i = 0; i < pairLoops; ++i) {
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                           AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inA, src, step);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                           AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inB, src, step);
                    AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xA, inA, fullMask);
                    AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xB, inB, fullMask);
                    AscendC::Reg::Muls(accA, xA, weight, fullMask);
                    AscendC::Reg::Muls(accB, xB, weight, fullMask);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accA, step,
                                                                                               fullMask);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accB, step,
                                                                                               fullMask);
                }
            } else {
                for (uint16_t i = 0; i < pairLoops; ++i) {
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                           AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inA, src, step);
                    AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                           AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inB, src, step);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accA, accRd, step);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accB, accRd, step);
                    AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xA, inA, fullMask);
                    AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xB, inB, fullMask);
                    AscendC::Reg::Axpy(accA, xA, weight, fullMask);
                    AscendC::Reg::Axpy(accB, xB, weight, fullMask);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accA, step,
                                                                                               fullMask);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(accWr, accB, step,
                                                                                               fullMask);
                }
            }
        }
        return;
    }

    const uint16_t vecLoops = static_cast<uint16_t>(cols / kVecLenFp32);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> inReg;
        AscendC::Reg::RegTensor<float> xReg, wReg, accReg;
        AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        if (isFirst) {
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(0, 0, v, kVecLenFp32);
                AscendC::Reg::AddrReg accOff = AscendC::Reg::CreateAddrReg<float>(0, 0, v, kVecLenFp32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inReg, src, inOff);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xReg, inReg, fullMask);
                AscendC::Reg::Muls(wReg, xReg, weight, fullMask);
                AscendC::Reg::DataCopy<float>(acc, wReg, accOff, fullMask);
            }
        } else {
            for (uint16_t v = 0; v < vecLoops; ++v) {
                AscendC::Reg::AddrReg inOff = AscendC::Reg::CreateAddrReg<bfloat16_t>(0, 0, v, kVecLenFp32);
                AscendC::Reg::AddrReg accOff = AscendC::Reg::CreateAddrReg<float>(0, 0, v, kVecLenFp32);
                AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(inReg, src, inOff);
                AscendC::Reg::DataCopy<float>(accReg, acc, accOff);
                AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Unpack>(xReg, inReg, fullMask);
                AscendC::Reg::Axpy(accReg, xReg, weight, fullMask);
                AscendC::Reg::DataCopy<float>(acc, accReg, accOff, fullMask);
            }
        }
    }
}

// Hardware 256-bin histogram on Ascend 950 (dhistv2: 256 uint8 expert IDs per vector instruction!).
// Accumulates frequency of int32 expert IDs in [0, E) (E <= 256) into uint16_t histOut[256] (zeroed internally).
__aicore__ inline void RunHardwareHistogram256(__ubuf__ uint32_t* idsU32, __ubuf__ uint16_t* histOutU16,
                                               uint32_t elemCount, uint32_t E)
{
    const uint16_t loops = static_cast<uint16_t>((elemCount + 255U) / 256U);
    uint32_t rem = elemCount;
    const bool needBin1 = (E > 128U);
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg fullU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg fullU16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<uint16_t> histP0, histP1;
        AscendC::Reg::Duplicate(histP0, static_cast<uint16_t>(0), fullU16);
        if (needBin1) {
            AscendC::Reg::Duplicate(histP1, static_cast<uint16_t>(0), fullU16);
        }
        int64_t stepU32 = 64;
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::Reg::MaskReg maskU8 = AscendC::Reg::UpdateMask<uint8_t>(rem);
            AscendC::Reg::RegTensor<uint32_t> p0, p1, p2, p3;
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p0, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p1, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p2, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p3, idsU32, stepU32);

            AscendC::Reg::RegTensor<uint16_t> u16a, u16b, u16tmp;
            AscendC::Reg::DeInterleave(u16a, u16tmp, (AscendC::Reg::RegTensor<uint16_t>&)p0,
                                       (AscendC::Reg::RegTensor<uint16_t>&)p1);
            AscendC::Reg::DeInterleave(u16b, u16tmp, (AscendC::Reg::RegTensor<uint16_t>&)p2,
                                       (AscendC::Reg::RegTensor<uint16_t>&)p3);
            AscendC::Reg::RegTensor<uint8_t> b8Reg, b8tmp;
            AscendC::Reg::DeInterleave(b8Reg, b8tmp, (AscendC::Reg::RegTensor<uint8_t>&)u16a,
                                       (AscendC::Reg::RegTensor<uint8_t>&)u16b);

            AscendC::Reg::Histograms<uint8_t, uint16_t, AscendC::Reg::HistogramsBinType::BIN0,
                                     AscendC::Reg::HistogramsType::FREQUENCY>(histP0, b8Reg, maskU8);
            if (needBin1) {
                AscendC::Reg::Histograms<uint8_t, uint16_t, AscendC::Reg::HistogramsBinType::BIN1,
                                         AscendC::Reg::HistogramsType::FREQUENCY>(histP1, b8Reg, maskU8);
            }
        }
        int64_t stepU16 = 128;
        AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(histOutU16, histP0, stepU16,
                                                                                      fullU16);
        if (needBin1) {
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(histOutU16, histP1, stepU16,
                                                                                          fullU16);
        }
        (void)fullU32;
    }
}

// Multi-head bank-verified 256-bin hardware histogram (for E > 256, e.g., H=3 E=768 with 256 experts/head).
// Computes 256-bin histogram of (id & 0xFF) AND verifies in the SAME register pass that every valid ID in
// [0, elemCount) lies in [expectedBank*256, expectedBank*256 + 255]. Writes 8 uint16 block-max flags to
// badOutU16[0..7] (all zero <=> 100% bank-pure, histOutU16[0..255] is exact for bank expectedBank).
__aicore__ inline void RunHardwareHistogramBank256(__ubuf__ uint32_t* idsU32, __ubuf__ uint16_t* histOutU16,
                                                   __ubuf__ uint16_t* badOutU16, uint32_t elemCount,
                                                   uint32_t expectedBank)
{
    const uint16_t loops = static_cast<uint16_t>((elemCount + 255U) / 256U);
    uint32_t remU8 = elemCount;
    uint32_t remU16 = elemCount;
    const uint16_t expBankHi = static_cast<uint16_t>((expectedBank & 0xFFU) << 8U);
    const uint16_t expHi16 = static_cast<uint16_t>(expectedBank >> 8U);
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg fullU16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<uint16_t> histP0, histP1, badAcc, oneReg, hiMaskReg, expBankReg, expHiReg;
        AscendC::Reg::Duplicate(histP0, static_cast<uint16_t>(0), fullU16);
        AscendC::Reg::Duplicate(histP1, static_cast<uint16_t>(0), fullU16);
        AscendC::Reg::Duplicate(badAcc, static_cast<uint16_t>(0), fullU16);
        AscendC::Reg::Duplicate(oneReg, static_cast<uint16_t>(1), fullU16);
        AscendC::Reg::Duplicate(hiMaskReg, static_cast<uint16_t>(0xFF00U), fullU16);
        AscendC::Reg::Duplicate(expBankReg, expBankHi, fullU16);
        AscendC::Reg::Duplicate(expHiReg, expHi16, fullU16);
        int64_t stepU32 = 64;
        for (uint16_t i = 0; i < loops; ++i) {
            AscendC::Reg::MaskReg maskU8 = AscendC::Reg::UpdateMask<uint8_t>(remU8);
            AscendC::Reg::MaskReg maskU16a = AscendC::Reg::UpdateMask<uint16_t>(remU16);
            AscendC::Reg::MaskReg maskU16b = AscendC::Reg::UpdateMask<uint16_t>(remU16);
            AscendC::Reg::RegTensor<uint32_t> p0, p1, p2, p3;
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p0, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p1, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p2, idsU32, stepU32);
            AscendC::Reg::DataCopy<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(p3, idsU32, stepU32);

            AscendC::Reg::RegTensor<uint16_t> u16a, u16b, hiA, hiB, bankTmp;
            AscendC::Reg::DeInterleave(u16a, hiA, (AscendC::Reg::RegTensor<uint16_t>&)p0,
                                       (AscendC::Reg::RegTensor<uint16_t>&)p1);
            AscendC::Reg::DeInterleave(u16b, hiB, (AscendC::Reg::RegTensor<uint16_t>&)p2,
                                       (AscendC::Reg::RegTensor<uint16_t>&)p3);

            AscendC::Reg::MaskReg neMask;
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(neMask, hiA, expHiReg, maskU16a);
            AscendC::Reg::Select<uint16_t>(badAcc, oneReg, badAcc, neMask);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(neMask, hiB, expHiReg, maskU16b);
            AscendC::Reg::Select<uint16_t>(badAcc, oneReg, badAcc, neMask);
            AscendC::Reg::And(bankTmp, u16a, hiMaskReg, maskU16a);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(neMask, bankTmp, expBankReg, maskU16a);
            AscendC::Reg::Select<uint16_t>(badAcc, oneReg, badAcc, neMask);
            AscendC::Reg::And(bankTmp, u16b, hiMaskReg, maskU16b);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(neMask, bankTmp, expBankReg, maskU16b);
            AscendC::Reg::Select<uint16_t>(badAcc, oneReg, badAcc, neMask);

            AscendC::Reg::RegTensor<uint8_t> b8Reg, b8tmp;
            AscendC::Reg::DeInterleave(b8Reg, b8tmp, (AscendC::Reg::RegTensor<uint8_t>&)u16a,
                                       (AscendC::Reg::RegTensor<uint8_t>&)u16b);
            AscendC::Reg::Histograms<uint8_t, uint16_t, AscendC::Reg::HistogramsBinType::BIN0,
                                     AscendC::Reg::HistogramsType::FREQUENCY>(histP0, b8Reg, maskU8);
            AscendC::Reg::Histograms<uint8_t, uint16_t, AscendC::Reg::HistogramsBinType::BIN1,
                                     AscendC::Reg::HistogramsType::FREQUENCY>(histP1, b8Reg, maskU8);
        }
        int64_t stepU16 = 128;
        AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(histOutU16, histP0, stepU16,
                                                                                      fullU16);
        AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(histOutU16, histP1, stepU16,
                                                                                      fullU16);
        AscendC::Reg::ReduceMaxWithDataBlock(badAcc, badAcc, fullU16);
        AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(badOutU16, badAcc, stepU16,
                                                                                      fullU16);
    }
}

// Store quantized MX data (FP4 packed or FP8) from UB to GM HBM/L2 slotB buffer.
template <typename QuantType>
__aicore__ inline void StoreQuantSliceToGm(AscendC::GlobalTensor<int8_t>& dstGm, AscendC::LocalTensor<int8_t>& srcUb,
                                           uint32_t rows, uint32_t rowOffset, uint32_t colOffset,
                                           uint32_t totalCols, uint32_t sliceCols)
{
    AscendC::DataCopyExtParams params{1, 0, 0, 0, 0};
    params.blockCount = static_cast<uint16_t>(rows);
    uint64_t gmElemOffset = static_cast<uint64_t>(rowOffset) * totalCols + colOffset;
    if constexpr (AscendC::IsSameType<QuantType, fp4x2_e2m1_t>::value) {
        params.blockLen = sliceCols >> 1U;
        params.dstStride = (totalCols - sliceCols) >> 1U;
        gmElemOffset >>= 1U;
    } else {
        params.blockLen = sliceCols;
        params.dstStride = totalCols - sliceCols;
    }
    AscendC::DataCopyPad(dstGm[gmElemOffset], srcUb, params);
}

// Store compact E8M0 scales from UB to GM HBM/L2 slotB scale buffer.
__aicore__ inline void StoreScaleSliceToGm(AscendC::GlobalTensor<int8_t>& dstScaleGm,
                                           AscendC::LocalTensor<int8_t>& srcScaleUb, uint32_t rows,
                                           uint32_t rowOffset, uint32_t colOffset, uint32_t totalScaleCols,
                                           uint32_t sliceCols)
{
    const uint32_t sliceScaleCols = ((sliceCols + 63U) / 64U) * 2U;
    const uint32_t scaleColOffset = colOffset / 32U;
    const uint64_t gmOffset = static_cast<uint64_t>(rowOffset) * totalScaleCols + scaleColOffset;
    AscendC::DataCopyExtParams params{0, 0, 0, 0, 0};
    params.blockCount = static_cast<uint16_t>(rows);
    params.blockLen = sliceScaleCols;
    params.srcStride = 0U;
    params.dstStride = totalScaleCols - sliceScaleCols;
    AscendC::DataCopyPad<int8_t, AscendC::PaddingMode::Compact>(dstScaleGm[gmOffset], srcScaleUb, params);
}

}  // namespace MhMoeFfn::Device

#endif  // defined(__DAV_C310__)
#endif  // MHMOE_FFN_ACTIVATION_HPP
