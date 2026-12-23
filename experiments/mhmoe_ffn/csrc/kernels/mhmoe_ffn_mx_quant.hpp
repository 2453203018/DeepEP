// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Ascend 950 (__DAV_C310__) regbase MXFP4 (routed experts) & MXFP8 (shared experts) dynamic quantization.

#ifndef MHMOE_FFN_MX_QUANT_HPP
#define MHMOE_FFN_MX_QUANT_HPP

#if defined(__DAV_C310__)

#if __has_include("basic_api/kernel_basic_intf.h")
#include "basic_api/kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace MhMoeFfn::Device {

// MX quantization constants for Ascend 950 256B vector registers
constexpr uint16_t kBf16ExpMask = 0x7F80U;
constexpr uint16_t kFp8NanExp = 0x00FFU;
constexpr uint16_t kBf16ExpBias = 0x7F00U;
constexpr int16_t kBf16ExpShift = 7;
constexpr uint16_t kBf16NanVal = 0x7F81U;
constexpr uint16_t kSpecialExpThresh = 0x0040U;

constexpr uint16_t kFp8E4M3MaxExp = 0x0400U;  // max normal exp = 8 -> biased 8 << 7
constexpr uint16_t kFp4E2M1MaxExp = 0x0100U;  // max normal exp = 2 -> biased 2 << 7

constexpr int64_t kDataElemsPerLoop = 256;
constexpr int64_t kScaleElemsPerDataLoop = 8;  // 256 / 32
constexpr int64_t kScaleElemsPerVec = 128;
constexpr int64_t kScalePackElems = 64;
constexpr int64_t kFp4OutBytesPerStore = 64;

constexpr AscendC::Reg::CastTrait kCastBf16ToFp32Zero = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kCastBf16ToFp32One = {
    AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kCastFp32ToFp8Zero = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastFp32ToFp8One = {
    AscendC::Reg::RegLayout::ONE, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastFp32ToFp8Two = {
    AscendC::Reg::RegLayout::TWO, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastFp32ToFp8Three = {
    AscendC::Reg::RegLayout::THREE, AscendC::Reg::SatMode::SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr AscendC::Reg::CastTrait kCastBf16ToFp4 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename OutputType>
__aicore__ inline uint16_t GetMxOutputMaxExp()
{
    if constexpr (AscendC::IsSameType<OutputType, fp8_e4m3fn_t>::value) {
        return kFp8E4M3MaxExp;
    } else {
        return kFp4E2M1MaxExp;
    }
}

// Step 1: Compute per-32-element maximum BF16 exponent across a contiguous buffer.
__aicore__ inline void ComputeMxGroupMaxExp(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* maxExp,
                                            uint32_t dataCount, uint16_t dataLoopCount)
{
    int64_t inStep = kDataElemsPerLoop;
    int64_t scStep = kScaleElemsPerDataLoop;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<bfloat16_t> inReg0, inReg1;
        AscendC::Reg::RegTensor<uint16_t> expReg0, expReg1;
        AscendC::Reg::RegTensor<uint16_t> expMaskReg, maxExpReg;
        AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
        AscendC::Reg::MaskReg mask0, mask1;
        AscendC::Reg::UnalignReg unalignReg;
        for (uint16_t i = 0; i < dataLoopCount; ++i) {
            mask0 = AscendC::Reg::UpdateMask<bfloat16_t>(dataCount);
            mask1 = AscendC::Reg::UpdateMask<bfloat16_t>(dataCount);
            (void)mask1;
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(inReg0, inReg1, input, inStep);
            AscendC::Reg::And(expReg0, (AscendC::Reg::RegTensor<uint16_t>&)inReg0, expMaskReg, mask0);
            AscendC::Reg::And(expReg1, (AscendC::Reg::RegTensor<uint16_t>&)inReg1, expMaskReg, mask0);
            AscendC::Reg::Max(maxExpReg, expReg0, expReg1, mask0);
            AscendC::Reg::ReduceMaxWithDataBlock(maxExpReg, maxExpReg, mask0);
            AscendC::Reg::DataCopyUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExp, maxExpReg, unalignReg, scStep);
        }
        AscendC::Reg::DataCopyUnAlignPost(maxExp, unalignReg, 0);
    }
}

// Step 2: Convert per-group max exponents into packed E8M0 output scales and BF16 reciprocal scales.
template <typename OutputType>
__aicore__ inline void ComputeMxE8M0Scale(__ubuf__ uint16_t* maxExp, __ubuf__ uint16_t* outScale,
                                          __ubuf__ uint16_t* recipScale, uint32_t scaleCount,
                                          uint16_t scaleLoopCount)
{
    const uint16_t outMaxExp = GetMxOutputMaxExp<OutputType>();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> expMaskReg, maxExpReg;
        AscendC::Reg::Duplicate(expMaskReg, kBf16ExpMask);
        AscendC::Reg::MaskReg validMask, nonzeroMask, scaleMask;
        AscendC::Reg::RegTensor<uint16_t> outMaxExpReg, sharedExpReg, outScaleReg;
        AscendC::Reg::RegTensor<uint16_t> expBiasReg, recipReg;
        AscendC::Reg::Duplicate(outMaxExpReg, outMaxExp);
        AscendC::Reg::Duplicate(expBiasReg, kBf16ExpBias);
        AscendC::Reg::RegTensor<uint16_t> nanExpReg, zeroReg, bf16NanReg, specReg;
        AscendC::Reg::Duplicate(nanExpReg, kFp8NanExp);
        AscendC::Reg::Duplicate(zeroReg, 0);
        AscendC::Reg::Duplicate(bf16NanReg, kBf16NanVal);
        AscendC::Reg::Duplicate(specReg, kSpecialExpThresh);
        AscendC::Reg::MaskReg belowMaxMask, specMask;
        for (uint16_t i = 0; i < scaleLoopCount; ++i) {
            scaleMask = AscendC::Reg::UpdateMask<uint16_t>(scaleCount);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpReg, maxExp, kScaleElemsPerVec);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(validMask, maxExpReg, expMaskReg, scaleMask);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::NE>(nonzeroMask, maxExpReg, zeroReg, scaleMask);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::LE>(belowMaxMask, maxExpReg, outMaxExpReg, scaleMask);
            AscendC::Reg::Select<uint16_t>(maxExpReg, outMaxExpReg, maxExpReg, belowMaxMask);
            AscendC::Reg::Sub(sharedExpReg, maxExpReg, outMaxExpReg, scaleMask);
            AscendC::Reg::ShiftRights(outScaleReg, sharedExpReg, kBf16ExpShift, scaleMask);
            AscendC::Reg::Select<uint16_t>(outScaleReg, outScaleReg, nanExpReg, validMask);
            AscendC::Reg::Select<uint16_t>(outScaleReg, outScaleReg, zeroReg, nonzeroMask);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK_B16>(
                outScale, outScaleReg, kScalePackElems, scaleMask);

            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::EQ>(specMask, sharedExpReg, expBiasReg, scaleMask);
            AscendC::Reg::Sub(recipReg, expBiasReg, sharedExpReg, scaleMask);
            AscendC::Reg::Select<uint16_t>(recipReg, recipReg, bf16NanReg, validMask);
            AscendC::Reg::Select<uint16_t>(recipReg, recipReg, zeroReg, nonzeroMask);
            AscendC::Reg::Select<uint16_t>(recipReg, specReg, recipReg, specMask);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                recipScale, recipReg, kScaleElemsPerVec, scaleMask);
        }
    }
}

// Step 3a: Quantize BF16 -> MXFP4 (fp4x2_e2m1_t) for routed experts (4-bit).
__aicore__ inline void QuantizeBf16ToMxFp4(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* recipScale,
                                           __ubuf__ int8_t* output, uint32_t dataCount, uint16_t dataLoopCount)
{
    int64_t scStep = kScaleElemsPerDataLoop;
    int64_t inStep = kDataElemsPerLoop;
    int64_t outStep = kFp4OutBytesPerStore;
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg dataMask;
        AscendC::Reg::RegTensor<uint16_t> recipReg;
        AscendC::Reg::RegTensor<bfloat16_t> inReg0, inReg1;
        AscendC::Reg::RegTensor<fp4x2_e2m1_t> outReg0, outReg1;
        for (uint16_t i = 0; i < dataLoopCount; ++i) {
            dataMask = AscendC::Reg::UpdateMask<bfloat16_t>(dataCount);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(inReg0, inReg1, input, inStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipReg, recipScale, scStep);
            AscendC::Reg::Mul(inReg0, inReg0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, dataMask);
            AscendC::Reg::Mul(inReg1, inReg1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, dataMask);
            AscendC::Reg::Interleave(inReg0, inReg1, inReg0, inReg1);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(outReg0, inReg0, dataMask);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(outReg1, inReg1, dataMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)outReg0, outStep, dataMask);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)outReg1, outStep, dataMask);
        }
    }
}

// Step 3b: Quantize BF16 -> MXFP8 (fp8_e4m3fn_t) for shared experts (8-bit).
__aicore__ inline void QuantizeBf16ToMxFp8(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* recipScale,
                                           __ubuf__ int8_t* output, uint32_t dataCount, uint16_t dataLoopCount)
{
    (void)dataCount;
    int64_t scStep = kScaleElemsPerDataLoop;
    int64_t inStep = kDataElemsPerLoop;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> recipReg;
        AscendC::Reg::RegTensor<bfloat16_t> inReg0, inReg1;
        AscendC::Reg::RegTensor<float> fp32L0R0, fp32L1R0, fp32L0R1, fp32L1R1;
        AscendC::Reg::RegTensor<fp8_e4m3fn_t> outL0R0, outL1R0, outL0R1, outL1R1;
        AscendC::Reg::MaskReg fullB16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg fullB8 = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < dataLoopCount; ++i) {
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_DINTLV_B16>(inReg0, inReg1, input, inStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipReg, recipScale, scStep);
            AscendC::Reg::Mul(inReg0, inReg0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, fullB16);
            AscendC::Reg::Mul(inReg1, inReg1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Zero>(fp32L0R0, inReg0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32One>(fp32L1R0, inReg0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Zero>(fp32L0R1, inReg1, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32One>(fp32L1R1, inReg1, fullB16);
            // Clamp to FP8 E4M3FN finite range [-448.0, 448.0] so exponent=8 mantissa=1.75..1.99 never encodes NaN (0x7F/0xFF)
            constexpr float kFp8E4M3MaxVal = 448.0F;
            AscendC::Reg::Mins(fp32L0R0, fp32L0R0, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L0R0, fp32L0R0, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L1R0, fp32L1R0, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L1R0, fp32L1R0, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L0R1, fp32L0R1, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L0R1, fp32L0R1, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L1R1, fp32L1R1, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L1R1, fp32L1R1, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(outL0R0, fp32L0R0, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Two>(outL1R0, fp32L1R0, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(outL0R1, fp32L0R1, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Three>(outL1R1, fp32L1R1, fullB16);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL1R0, fullB8);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R1, fullB8);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL1R1, fullB8);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_NORM_B8>(
                output, (AscendC::Reg::RegTensor<int8_t>&)outL0R0, inStep, fullB8);
        }
    }
}

// Fast finite-range E8M0 scale helper for bounded activations (e.g., SwiGLU7 in [-56, +56]: no NaN/Inf/overflow)
template <typename OutputType>
__aicore__ inline void ComputeMxE8M0ScaleFinite(__ubuf__ uint16_t* maxExp, __ubuf__ uint16_t* outScale,
                                                __ubuf__ uint16_t* recipScale, uint32_t scaleCount,
                                                uint16_t scaleLoopCount)
{
    const uint16_t outMaxExp = GetMxOutputMaxExp<OutputType>();
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> maxExpReg, outMaxExpReg, sharedExpReg, outScaleReg, expBiasReg, recipReg;
        AscendC::Reg::Duplicate(outMaxExpReg, outMaxExp);
        AscendC::Reg::Duplicate(expBiasReg, kBf16ExpBias);
        AscendC::Reg::MaskReg belowMaxMask, scaleMask;
        for (uint16_t i = 0; i < scaleLoopCount; ++i) {
            scaleMask = AscendC::Reg::UpdateMask<uint16_t>(scaleCount);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                maxExpReg, maxExp, kScaleElemsPerVec);
            AscendC::Reg::Compare<uint16_t, AscendC::CMPMODE::LE>(belowMaxMask, maxExpReg, outMaxExpReg, scaleMask);
            AscendC::Reg::Select<uint16_t>(maxExpReg, outMaxExpReg, maxExpReg, belowMaxMask);
            AscendC::Reg::Sub(sharedExpReg, maxExpReg, outMaxExpReg, scaleMask);
            AscendC::Reg::ShiftRights(outScaleReg, sharedExpReg, kBf16ExpShift, scaleMask);
            AscendC::Reg::Sub(recipReg, expBiasReg, sharedExpReg, scaleMask);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK_B16>(
                outScale, outScaleReg, kScalePackElems, scaleMask);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(
                recipScale, recipReg, kScaleElemsPerVec, scaleMask);
        }
    }
}

// Step 3a (deinterleaved UB input: [even128, odd128] per 256 elems, 2x unrolled for ILP): Quantize BF16 -> MXFP4
__aicore__ inline void QuantizeDeintlvBf16ToMxFp4(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* recipScale,
                                                  __ubuf__ int8_t* output, uint32_t dataCount, uint16_t dataLoopCount)
{
    (void)dataCount;
    int64_t scStep = kScaleElemsPerDataLoop;
    int64_t halfStep = 128;
    int64_t outStep = kFp4OutBytesPerStore;
    const uint16_t pairLoops = dataLoopCount >> 1U;
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg fullB16 = AscendC::Reg::CreateMask<bfloat16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<uint16_t> recipA, recipB;
        AscendC::Reg::RegTensor<bfloat16_t> a0, a1, b0, b1;
        AscendC::Reg::RegTensor<fp4x2_e2m1_t> oa0, oa1, ob0, ob1;
        for (uint16_t i = 0; i < pairLoops; ++i) {
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(a0, input, halfStep);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(a1, input, halfStep);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(b0, input, halfStep);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(b1, input, halfStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipA, recipScale, scStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipB, recipScale, scStep);
            AscendC::Reg::Mul(a0, a0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipA, fullB16);
            AscendC::Reg::Mul(a1, a1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipA, fullB16);
            AscendC::Reg::Mul(b0, b0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipB, fullB16);
            AscendC::Reg::Mul(b1, b1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipB, fullB16);
            AscendC::Reg::Interleave(a0, a1, a0, a1);
            AscendC::Reg::Interleave(b0, b1, b0, b1);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa0, a0, fullB16);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa1, a1, fullB16);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(ob0, b0, fullB16);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(ob1, b1, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)oa0, outStep, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)oa1, outStep, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)ob0, outStep, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)ob1, outStep, fullB16);
        }
        if ((dataLoopCount & 1U) != 0U) {
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(a0, input, halfStep);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(a1, input, halfStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipA, recipScale, scStep);
            AscendC::Reg::Mul(a0, a0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipA, fullB16);
            AscendC::Reg::Mul(a1, a1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipA, fullB16);
            AscendC::Reg::Interleave(a0, a1, a0, a1);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa0, a0, fullB16);
            AscendC::Reg::Cast<fp4x2_e2m1_t, bfloat16_t, kCastBf16ToFp4>(oa1, a1, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)oa0, outStep, fullB16);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                output, (AscendC::Reg::RegTensor<int8_t>&)oa1, outStep, fullB16);
        }
    }
}

// Step 3b (deinterleaved UB input: [even128, odd128] per 256 elems): Quantize BF16 -> MXFP8
__aicore__ inline void QuantizeDeintlvBf16ToMxFp8(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* recipScale,
                                                  __ubuf__ int8_t* output, uint32_t dataCount, uint16_t dataLoopCount)
{
    (void)dataCount;
    int64_t scStep = kScaleElemsPerDataLoop;
    int64_t halfStep = 128;
    int64_t inStep = kDataElemsPerLoop;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<uint16_t> recipReg;
        AscendC::Reg::RegTensor<bfloat16_t> inReg0, inReg1;
        AscendC::Reg::RegTensor<float> fp32L0R0, fp32L1R0, fp32L0R1, fp32L1R1;
        AscendC::Reg::RegTensor<fp8_e4m3fn_t> outL0R0, outL1R0, outL0R1, outL1R1;
        AscendC::Reg::MaskReg fullB16 = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg fullB8 = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
        for (uint16_t i = 0; i < dataLoopCount; ++i) {
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(inReg0, input, halfStep);
            AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(inReg1, input, halfStep);
            AscendC::Reg::DataCopy<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::LoadDist::DIST_E2B_B16>(recipReg, recipScale, scStep);
            AscendC::Reg::Mul(inReg0, inReg0, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, fullB16);
            AscendC::Reg::Mul(inReg1, inReg1, (AscendC::Reg::RegTensor<bfloat16_t>&)recipReg, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Zero>(fp32L0R0, inReg0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32One>(fp32L1R0, inReg0, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32Zero>(fp32L0R1, inReg1, fullB16);
            AscendC::Reg::Cast<float, bfloat16_t, kCastBf16ToFp32One>(fp32L1R1, inReg1, fullB16);
            constexpr float kFp8E4M3MaxVal = 448.0F;
            AscendC::Reg::Mins(fp32L0R0, fp32L0R0, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L0R0, fp32L0R0, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L1R0, fp32L1R0, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L1R0, fp32L1R0, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L0R1, fp32L0R1, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L0R1, fp32L0R1, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Mins(fp32L1R1, fp32L1R1, kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Maxs(fp32L1R1, fp32L1R1, -kFp8E4M3MaxVal, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Zero>(outL0R0, fp32L0R0, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Two>(outL1R0, fp32L1R0, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8One>(outL0R1, fp32L0R1, fullB16);
            AscendC::Reg::Cast<fp8_e4m3fn_t, float, kCastFp32ToFp8Three>(outL1R1, fp32L1R1, fullB16);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL1R0, fullB8);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R1, fullB8);
            AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL0R0,
                              (AscendC::Reg::RegTensor<uint8_t>&)outL1R1, fullB8);
            AscendC::Reg::DataCopy<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                   AscendC::Reg::StoreDist::DIST_NORM_B8>(
                output, (AscendC::Reg::RegTensor<int8_t>&)outL0R0, inStep, fullB8);
        }
    }
}

// Quantize from pre-computed maxExp + deinterleaved BF16 UB (skips ComputeMxGroupMaxExp UB reload & PipeBarrier!)
template <typename OutputType>
__aicore__ inline void QuantizeDeintlvUbFromMaxExp(__ubuf__ bfloat16_t* actDeintlv, __ubuf__ uint16_t* maxExpScratch,
                                                   __ubuf__ uint16_t* recipScaleScratch, __ubuf__ int8_t* outData,
                                                   __ubuf__ int8_t* outScale, uint32_t elemCount)
{
    const uint32_t scaleCount = elemCount / 32U;
    const uint16_t dataLoops = static_cast<uint16_t>((elemCount + 255U) / 256U);
    const uint16_t scaleLoops = static_cast<uint16_t>((scaleCount + 127U) / 128U);
    ComputeMxE8M0ScaleFinite<OutputType>(maxExpScratch, reinterpret_cast<__ubuf__ uint16_t*>(outScale),
                                         recipScaleScratch, scaleCount, scaleLoops);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (AscendC::IsSameType<OutputType, fp8_e4m3fn_t>::value) {
        QuantizeDeintlvBf16ToMxFp8(actDeintlv, recipScaleScratch, outData, elemCount, dataLoops);
    } else {
        QuantizeDeintlvBf16ToMxFp4(actDeintlv, recipScaleScratch, outData, elemCount, dataLoops);
    }
}

// Unified UB-resident BF16 -> MX (FP4 or FP8) quantization helper.
// Requires elemCount to be a multiple of 64 (guaranteed by D, I, SI, w constraints).
template <typename OutputType>
__aicore__ inline void QuantizeUbBf16ToMx(__ubuf__ bfloat16_t* input, __ubuf__ uint16_t* maxExpScratch,
                                          __ubuf__ uint16_t* recipScaleScratch, __ubuf__ int8_t* outData,
                                          __ubuf__ int8_t* outScale, uint32_t elemCount)
{
    const uint32_t scaleCount = elemCount / 32U;
    const uint16_t dataLoops = static_cast<uint16_t>((elemCount + 255U) / 256U);
    const uint16_t scaleLoops = static_cast<uint16_t>((scaleCount + 127U) / 128U);
    ComputeMxGroupMaxExp(input, maxExpScratch, elemCount, dataLoops);
    AscendC::PipeBarrier<PIPE_V>();
    ComputeMxE8M0Scale<OutputType>(maxExpScratch, reinterpret_cast<__ubuf__ uint16_t*>(outScale),
                                   recipScaleScratch, scaleCount, scaleLoops);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (AscendC::IsSameType<OutputType, fp4x2_e2m1_t>::value) {
        QuantizeBf16ToMxFp4(input, recipScaleScratch, outData, elemCount, dataLoops);
    } else {
        QuantizeBf16ToMxFp8(input, recipScaleScratch, outData, elemCount, dataLoops);
    }
}

}  // namespace MhMoeFfn::Device

#endif  // defined(__DAV_C310__)
#endif  // MHMOE_FFN_MX_QUANT_HPP
