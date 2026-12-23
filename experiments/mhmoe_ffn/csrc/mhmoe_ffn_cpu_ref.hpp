// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Bit-accurate CPU golden reference for MH-MoE FFN (InitRouting + Routed 4-bit MXFP4 FFN
// + Shared 8-bit MXFP8 FFN + Unpermute), matching Ascend 950 group-32 E8M0 MX quantization.

#ifndef MHMOE_FFN_CPU_REF_HPP
#define MHMOE_FFN_CPU_REF_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "mhmoe_ffn_tiling.hpp"

namespace MhMoeFfn::CpuRef {

inline uint16_t FloatToBf16(float f)
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<uint16_t>(u >> 16U);
}

inline float Bf16ToFloat(uint16_t b)
{
    const uint32_t u = static_cast<uint32_t>(b) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float E8M0ToFloat(uint8_t e8m0)
{
    if (e8m0 == 0U) return 0.0F;
    if (e8m0 == 0xFFU) return NAN;
    const uint32_t u = static_cast<uint32_t>(e8m0) << 23U;
    float f = 0.0F;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// FP4 E2M1 magnitude lookup table: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
constexpr float kFp4E2M1Mag[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};

inline uint8_t FloatToFp4E2M1Nibble(float v)
{
    const uint8_t sign = (v < 0.0F) ? 0x8U : 0x0U;
    const float a = std::fabs(v);
    uint8_t bestIdx = 0U;
    float bestDiff = std::fabs(a - kFp4E2M1Mag[0]);
    for (uint8_t i = 1U; i < 8U; ++i) {
        const float diff = std::fabs(a - kFp4E2M1Mag[i]);
        if (diff < bestDiff || (diff == bestDiff && (i % 2U == 0U))) {
            bestDiff = diff;
            bestIdx = i;
        }
    }
    return static_cast<uint8_t>(sign | bestIdx);
}

inline float Fp4E2M1NibbleToFloat(uint8_t nib)
{
    const float mag = kFp4E2M1Mag[nib & 0x7U];
    return (nib & 0x8U) ? -mag : mag;
}

// FP8 E4M3FN encode/decode (bias=7, max normal=448.0)
inline uint8_t FloatToFp8E4M3Fn(float v)
{
    if (std::isnan(v)) return 0x7FU;
    const uint8_t sign = std::signbit(v) ? 0x80U : 0x00U;
    float a = std::fabs(v);
    if (a == 0.0F) return sign;
    if (a >= 448.0F) return static_cast<uint8_t>(sign | 0x7EU);

    // Nearest representable E4M3FN value
    int exp = 0;
    float m = std::frexp(a, &exp);  // a = m * 2^exp, m in [0.5, 1)
    int eUnbiased = exp - 1;        // a = (2*m) * 2^eUnbiased, 2*m in [1, 2)
    int eBiased = eUnbiased + 7;
    if (eBiased <= 0) {
        // Subnormal: step = 2^-9
        const int q = static_cast<int>(std::nearbyint(a * 512.0F));
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | (1U << 3U));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int mant = static_cast<int>(std::nearbyint((2.0F * m - 1.0F) * 8.0F));
    if (mant >= 8) {
        mant = 0;
        eBiased += 1;
    }
    if (eBiased >= 15 && mant >= 7) {
        return static_cast<uint8_t>(sign | 0x7EU);  // saturate to 448.0
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(eBiased) << 3U) | static_cast<uint8_t>(mant));
}

inline float Fp8E4M3FnToFloat(uint8_t b)
{
    const float s = (b & 0x80U) ? -1.0F : 1.0F;
    const uint8_t e = (b >> 3U) & 0xFU;
    const uint8_t m = b & 0x7U;
    if (e == 15U && m == 7U) return NAN;
    if (e == 0U) {
        return s * std::ldexp(static_cast<float>(m), -9);
    }
    return s * std::ldexp(1.0F + static_cast<float>(m) / 8.0F, static_cast<int>(e) - 7);
}

// Quantize a BF16 row [cols] into packed MXFP4 [cols/2] + E8M0 scale [ScaleColsForDim(cols)]
inline void QuantizeRowMxFp4(const uint16_t* rowBf16, uint32_t cols, uint8_t* outPacked, uint8_t* outScale)
{
    const uint32_t scaleCols = ScaleColsForDim(cols);
    std::fill(outScale, outScale + scaleCols, static_cast<uint8_t>(0U));
    std::fill(outPacked, outPacked + (cols / 2U), static_cast<uint8_t>(0U));

    for (uint32_t g = 0U; g < cols / kMxGroupSize; ++g) {
        uint16_t maxExp = 0U;
        for (uint32_t j = 0U; j < kMxGroupSize; ++j) {
            const uint16_t expBits = rowBf16[g * kMxGroupSize + j] & 0x7F80U;
            if (expBits > maxExp) maxExp = expBits;
        }
        uint8_t scaleE8M0 = 0U;
        float invScale = 0.0F;
        if (maxExp > 0U && maxExp < 0x7F80U) {
            const uint16_t clamped = std::max<uint16_t>(maxExp, 0x0100U);
            const uint16_t sharedExp = static_cast<uint16_t>(clamped - 0x0100U);  // FP4 max exp = 2 (0x0100)
            scaleE8M0 = static_cast<uint8_t>(sharedExp >> 7U);
            const float sc = E8M0ToFloat(scaleE8M0);
            invScale = (sc > 0.0F) ? (1.0F / sc) : 0.0F;
        }
        outScale[g] = scaleE8M0;

        for (uint32_t j = 0U; j < kMxGroupSize; j += 2U) {
            const float v0 = Bf16ToFloat(rowBf16[g * kMxGroupSize + j]) * invScale;
            const float v1 = Bf16ToFloat(rowBf16[g * kMxGroupSize + j + 1U]) * invScale;
            const uint8_t n0 = FloatToFp4E2M1Nibble(v0);
            const uint8_t n1 = FloatToFp4E2M1Nibble(v1);
            outPacked[(g * kMxGroupSize + j) / 2U] = static_cast<uint8_t>((n1 << 4U) | (n0 & 0xFU));
        }
    }
}

// Quantize a BF16 row [cols] into MXFP8 [cols] + E8M0 scale [ScaleColsForDim(cols)]
inline void QuantizeRowMxFp8(const uint16_t* rowBf16, uint32_t cols, uint8_t* outFp8, uint8_t* outScale)
{
    const uint32_t scaleCols = ScaleColsForDim(cols);
    std::fill(outScale, outScale + scaleCols, static_cast<uint8_t>(0U));
    std::fill(outFp8, outFp8 + cols, static_cast<uint8_t>(0U));

    for (uint32_t g = 0U; g < cols / kMxGroupSize; ++g) {
        uint16_t maxExp = 0U;
        for (uint32_t j = 0U; j < kMxGroupSize; ++j) {
            const uint16_t expBits = rowBf16[g * kMxGroupSize + j] & 0x7F80U;
            if (expBits > maxExp) maxExp = expBits;
        }
        uint8_t scaleE8M0 = 0U;
        float invScale = 0.0F;
        if (maxExp > 0U && maxExp < 0x7F80U) {
            const uint16_t clamped = std::max<uint16_t>(maxExp, 0x0400U);
            const uint16_t sharedExp = static_cast<uint16_t>(clamped - 0x0400U);  // FP8 E4M3 max exp = 8 (0x0400)
            scaleE8M0 = static_cast<uint8_t>(sharedExp >> 7U);
            const float sc = E8M0ToFloat(scaleE8M0);
            invScale = (sc > 0.0F) ? (1.0F / sc) : 0.0F;
        }
        outScale[g] = scaleE8M0;

        for (uint32_t j = 0U; j < kMxGroupSize; ++j) {
            const float v = Bf16ToFloat(rowBf16[g * kMxGroupSize + j]) * invScale;
            outFp8[g * kMxGroupSize + j] = FloatToFp8E4M3Fn(v);
        }
    }
}

inline void DequantizeRowMxFp4(const uint8_t* packed, const uint8_t* scale, uint32_t cols, float* outFp32)
{
    for (uint32_t g = 0U; g < cols / kMxGroupSize; ++g) {
        const float sc = E8M0ToFloat(scale[g]);
        for (uint32_t j = 0U; j < kMxGroupSize; j += 2U) {
            const uint8_t byte = packed[(g * kMxGroupSize + j) / 2U];
            outFp32[g * kMxGroupSize + j] = Fp4E2M1NibbleToFloat(byte & 0xFU) * sc;
            outFp32[g * kMxGroupSize + j + 1U] = Fp4E2M1NibbleToFloat((byte >> 4U) & 0xFU) * sc;
        }
    }
}

inline void DequantizeRowMxFp8(const uint8_t* fp8, const uint8_t* scale, uint32_t cols, float* outFp32)
{
    for (uint32_t g = 0U; g < cols / kMxGroupSize; ++g) {
        const float sc = E8M0ToFloat(scale[g]);
        for (uint32_t j = 0U; j < kMxGroupSize; ++j) {
            outFp32[g * kMxGroupSize + j] = Fp8E4M3FnToFloat(fp8[g * kMxGroupSize + j]) * sc;
        }
    }
}

inline float GeluTanhApprox(float x)
{
    constexpr float kGeluCoeff = 0.044715F;
    constexpr float kNegTwoSqrt2OverPi = -1.5957691216F;
    const float poly = x + kGeluCoeff * x * x * x;
    return x / (1.0F + std::exp(kNegTwoSqrt2OverPi * poly));
}

inline float SwiGluScalar(float gate, float up)
{
    return (gate / (1.0F + std::exp(-gate))) * up;
}

inline float SwiGlu7Scalar(float gate, float up)
{
    constexpr float kAlpha = 1.702F;
    constexpr float kLimit = 7.0F;
    constexpr float kBias = 1.0F;
    const float g = std::min(gate, kLimit);
    const float u = std::max(-kLimit, std::min(up, kLimit));
    return (g / (1.0F + std::exp(-kAlpha * g))) * (u + kBias);
}

inline float ApplyActivationScalar(uint32_t activation, float gate, float up)
{
    if (activation == static_cast<uint32_t>(ActivationType::SWIGLU7)) {
        return SwiGlu7Scalar(gate, up);
    }
    if (activation == static_cast<uint32_t>(ActivationType::SWIGLU)) {
        return SwiGluScalar(gate, up);
    }
    return GeluTanhApprox(gate);
}

// End-to-end quantized CPU reference mirroring the AscendC kernel:
//   - InitRouting -> MXFP4 routed X
//   - Routed experts: MXFP4 GMM1 -> GELU/SwiGLU -> MXFP4 ActQ (HBM writeback) -> MXFP4 GMM2
//   - Shared experts: MXFP8 X -> MXFP8 GMM1 -> GELU/SwiGLU -> MXFP8 ActQ (HBM writeback) -> MXFP8 GMM2
//   - Unpermute (FP32 weighted combine) + Shared residual add -> BF16 y
inline std::vector<uint16_t> RunQuantizedReference(
    const MhMoeFfnTilingData& t, const std::vector<uint16_t>& xBf16, const std::vector<int32_t>& topkIds,
    const std::vector<float>& topkWeights, const std::vector<uint8_t>& routedW1Fp4,
    const std::vector<uint8_t>& routedW1Scale, const std::vector<uint8_t>& routedW2Fp4,
    const std::vector<uint8_t>& routedW2Scale, const std::vector<uint8_t>& sharedW1Fp8,
    const std::vector<uint8_t>& sharedW1Scale, const std::vector<uint8_t>& sharedW2Fp8,
    const std::vector<uint8_t>& sharedW2Scale)
{
    const uint32_t mTotal = t.mTotal;
    const uint32_t D = t.headDim;
    const uint32_t E = t.numRoutedExperts;
    const uint32_t k = t.topK;
    const uint32_t I = t.expertInterDim;
    const uint32_t branches = t.Branches();
    const uint32_t scD = ScaleColsForDim(D);
    const uint32_t scI = ScaleColsForDim(I);

    // 1. InitRouting: count, prefix-sum, permute, and MXFP4-quantize each token once
    std::vector<int32_t> counts(E, 0);
    for (uint64_t r = 0ULL; r < t.TotalRoutes(); ++r) {
        if (topkIds[r] >= 0 && static_cast<uint32_t>(topkIds[r]) < E) {
            counts[static_cast<uint32_t>(topkIds[r])] += 1;
        }
    }
    std::vector<int32_t> offsets(E + 1U, 0);
    for (uint32_t e = 0U; e < E; ++e) offsets[e + 1U] = offsets[e] + counts[e];
    std::vector<int32_t> cursor = offsets;
    std::vector<int32_t> invMap(t.TotalRoutes(), -1);
    for (uint64_t r = 0ULL; r < t.TotalRoutes(); ++r) {
        const int32_t eid = topkIds[r];
        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
            invMap[r] = cursor[static_cast<uint32_t>(eid)]++;
        }
    }

    std::vector<uint8_t> routedXData(t.TotalRoutes() * (D / 2U), 0U);
    std::vector<uint8_t> routedXScale(t.TotalRoutes() * scD, 0U);
    std::vector<uint8_t> tokFp4(D / 2U);
    std::vector<uint8_t> tokSc(scD);
    for (uint32_t row = 0U; row < mTotal; ++row) {
        QuantizeRowMxFp4(&xBf16[row * D], D, tokFp4.data(), tokSc.data());
        for (uint32_t s = 0U; s < k; ++s) {
            const int32_t permRow = invMap[row * k + s];
            if (permRow >= 0) {
                std::memcpy(&routedXData[static_cast<size_t>(permRow) * (D / 2U)], tokFp4.data(), D / 2U);
                std::memcpy(&routedXScale[static_cast<size_t>(permRow) * scD], tokSc.data(), scD);
            }
        }
    }

    // 2. Routed experts FFN (4-bit MXFP4 GMM1 -> Act -> MXFP4 quant -> MXFP4 GMM2)
    std::vector<uint16_t> routedOutBf16(t.TotalRoutes() * D, 0U);
    std::vector<float> xDeq(D), w1Deq(D), w2Deq(I), actDeq(I);
    std::vector<uint16_t> g1Row(branches * I), actRowBf16(I);
    std::vector<uint8_t> actFp4(I / 2U), actSc(scI);

    for (uint32_t e = 0U; e < E; ++e) {
        const int32_t rStart = offsets[e];
        const int32_t rEnd = offsets[e + 1U];
        if (rStart == rEnd) continue;
        const size_t w1Base = static_cast<size_t>(e) * branches * I * (D / 2U);
        const size_t w1ScBase = static_cast<size_t>(e) * branches * I * scD;
        const size_t w2Base = static_cast<size_t>(e) * D * (I / 2U);
        const size_t w2ScBase = static_cast<size_t>(e) * D * scI;

        for (int32_t r = rStart; r < rEnd; ++r) {
            DequantizeRowMxFp4(&routedXData[static_cast<size_t>(r) * (D / 2U)],
                               &routedXScale[static_cast<size_t>(r) * scD], D, xDeq.data());
            for (uint32_t n = 0U; n < branches * I; ++n) {
                DequantizeRowMxFp4(&routedW1Fp4[w1Base + static_cast<size_t>(n) * (D / 2U)],
                                   &routedW1Scale[w1ScBase + static_cast<size_t>(n) * scD], D, w1Deq.data());
                float acc = 0.0F;
                for (uint32_t d = 0U; d < D; ++d) acc += xDeq[d] * w1Deq[d];
                g1Row[n] = FloatToBf16(acc);
            }
            for (uint32_t c = 0U; c < I; ++c) {
                const float gVal = Bf16ToFloat(g1Row[c]);
                const float uVal = (branches == 2U) ? Bf16ToFloat(g1Row[I + c]) : 0.0F;
                actRowBf16[c] = FloatToBf16(ApplyActivationScalar(t.activation, gVal, uVal));
            }
            QuantizeRowMxFp4(actRowBf16.data(), I, actFp4.data(), actSc.data());
            DequantizeRowMxFp4(actFp4.data(), actSc.data(), I, actDeq.data());

            for (uint32_t d = 0U; d < D; ++d) {
                DequantizeRowMxFp4(&routedW2Fp4[w2Base + static_cast<size_t>(d) * (I / 2U)],
                                   &routedW2Scale[w2ScBase + static_cast<size_t>(d) * scI], I, w2Deq.data());
                float acc = 0.0F;
                for (uint32_t c = 0U; c < I; ++c) acc += actDeq[c] * w2Deq[c];
                routedOutBf16[static_cast<size_t>(r) * D + d] = FloatToBf16(acc);
            }
        }
    }

    // 3. Unpermute (weighted combine in FP32)
    std::vector<float> yAcc(static_cast<size_t>(mTotal) * D, 0.0F);
    for (uint32_t row = 0U; row < mTotal; ++row) {
        for (uint32_t s = 0U; s < k; ++s) {
            const int32_t permRow = invMap[row * k + s];
            if (permRow < 0) continue;
            const float w = topkWeights[row * k + s];
            for (uint32_t d = 0U; d < D; ++d) {
                yAcc[row * D + d] += w * Bf16ToFloat(routedOutBf16[static_cast<size_t>(permRow) * D + d]);
            }
        }
    }

    // 4. Shared experts (8-bit MXFP8 GMM1 -> Act -> MXFP8 quant -> MXFP8 GMM2) + residual add
    //    (Only fused into y when shared shape matches routed shape [mTotal, D])
    if (t.numSharedExperts > 0U && t.sharedM == mTotal && t.sharedD == D) {
        const uint32_t S = t.numSharedExperts;
        const uint32_t SI = t.sharedInterDim;
        const uint32_t scSI = ScaleColsForDim(SI);

        std::vector<uint8_t> shXData(static_cast<size_t>(mTotal) * D);
        std::vector<uint8_t> shXScale(static_cast<size_t>(mTotal) * scD);
        for (uint32_t row = 0U; row < mTotal; ++row) {
            QuantizeRowMxFp8(&xBf16[row * D], D, &shXData[row * D], &shXScale[row * scD]);
        }

        std::vector<float> shXDeq(D), shW1Deq(D), shW2Deq(SI), shActDeq(SI);
        std::vector<uint16_t> shG1Row(branches * SI), shActBf16(SI);
        std::vector<uint8_t> shActFp8(SI), shActSc(scSI);

        for (uint32_t s = 0U; s < S; ++s) {
            const size_t w1Base = static_cast<size_t>(s) * branches * SI * D;
            const size_t w1ScBase = static_cast<size_t>(s) * branches * SI * scD;
            const size_t w2Base = static_cast<size_t>(s) * D * SI;
            const size_t w2ScBase = static_cast<size_t>(s) * D * scSI;

            for (uint32_t row = 0U; row < mTotal; ++row) {
                DequantizeRowMxFp8(&shXData[row * D], &shXScale[row * scD], D, shXDeq.data());
                for (uint32_t n = 0U; n < branches * SI; ++n) {
                    DequantizeRowMxFp8(&sharedW1Fp8[w1Base + static_cast<size_t>(n) * D],
                                       &sharedW1Scale[w1ScBase + static_cast<size_t>(n) * scD], D, shW1Deq.data());
                    float acc = 0.0F;
                    for (uint32_t d = 0U; d < D; ++d) acc += shXDeq[d] * shW1Deq[d];
                    shG1Row[n] = FloatToBf16(acc);
                }
                for (uint32_t c = 0U; c < SI; ++c) {
                    const float gVal = Bf16ToFloat(shG1Row[c]);
                    const float uVal = (branches == 2U) ? Bf16ToFloat(shG1Row[SI + c]) : 0.0F;
                    shActBf16[c] = FloatToBf16(ApplyActivationScalar(t.activation, gVal, uVal));
                }
                QuantizeRowMxFp8(shActBf16.data(), SI, shActFp8.data(), shActSc.data());
                DequantizeRowMxFp8(shActFp8.data(), shActSc.data(), SI, shActDeq.data());

                for (uint32_t d = 0U; d < D; ++d) {
                    DequantizeRowMxFp8(&sharedW2Fp8[w2Base + static_cast<size_t>(d) * SI],
                                       &sharedW2Scale[w2ScBase + static_cast<size_t>(d) * scSI], SI, shW2Deq.data());
                    float acc = 0.0F;
                    for (uint32_t c = 0U; c < SI; ++c) acc += shActDeq[c] * shW2Deq[c];
                    yAcc[row * D + d] += Bf16ToFloat(FloatToBf16(acc));
                }
            }
        }
    }

    std::vector<uint16_t> yBf16(static_cast<size_t>(mTotal) * D);
    for (size_t i = 0; i < yBf16.size(); ++i) {
        yBf16[i] = FloatToBf16(yAcc[i]);
    }
    return yBf16;
}

// Standalone quantized CPU reference for unsplit Shared Experts [S, sharedM, sharedD] (pre-quantized MXFP8 input)
inline std::vector<uint16_t> RunSharedQuantizedReference(
    const MhMoeFfnTilingData& t, const std::vector<uint8_t>& sharedXFp8, const std::vector<uint8_t>& sharedXScale,
    const std::vector<uint8_t>& sharedW1Fp8, const std::vector<uint8_t>& sharedW1Scale,
    const std::vector<uint8_t>& sharedW2Fp8, const std::vector<uint8_t>& sharedW2Scale)
{
    const uint32_t shM = t.sharedM;
    const uint32_t shD = t.sharedD;
    const uint32_t S = t.numSharedExperts;
    const uint32_t SI = t.sharedInterDim;
    const uint32_t branches = t.Branches();
    const uint32_t scShD = ScaleColsForDim(shD);
    const uint32_t scSI = ScaleColsForDim(SI);

    std::vector<uint16_t> outBf16(static_cast<size_t>(S) * shM * shD, 0U);
    if (S == 0U) {
        return outBf16;
    }

    std::vector<float> shXDeq(shD), shW1Deq(shD), shW2Deq(SI), shActDeq(SI);
    std::vector<uint16_t> shG1Row(branches * SI), shActBf16(SI);
    std::vector<uint8_t> shActFp8(SI), shActSc(scSI);

    for (uint32_t s = 0U; s < S; ++s) {
        const size_t w1Base = static_cast<size_t>(s) * branches * SI * shD;
        const size_t w1ScBase = static_cast<size_t>(s) * branches * SI * scShD;
        const size_t w2Base = static_cast<size_t>(s) * shD * SI;
        const size_t w2ScBase = static_cast<size_t>(s) * shD * scSI;
        const size_t outBase = static_cast<size_t>(s) * shM * shD;

        for (uint32_t row = 0U; row < shM; ++row) {
            DequantizeRowMxFp8(&sharedXFp8[static_cast<size_t>(row) * shD],
                               &sharedXScale[static_cast<size_t>(row) * scShD], shD, shXDeq.data());
            for (uint32_t n = 0U; n < branches * SI; ++n) {
                DequantizeRowMxFp8(&sharedW1Fp8[w1Base + static_cast<size_t>(n) * shD],
                                   &sharedW1Scale[w1ScBase + static_cast<size_t>(n) * scShD], shD, shW1Deq.data());
                float acc = 0.0F;
                for (uint32_t d = 0U; d < shD; ++d) acc += shXDeq[d] * shW1Deq[d];
                shG1Row[n] = FloatToBf16(acc);
            }
            for (uint32_t c = 0U; c < SI; ++c) {
                const float gVal = Bf16ToFloat(shG1Row[c]);
                const float uVal = (branches == 2U) ? Bf16ToFloat(shG1Row[SI + c]) : 0.0F;
                shActBf16[c] = FloatToBf16(ApplyActivationScalar(t.activation, gVal, uVal));
            }
            QuantizeRowMxFp8(shActBf16.data(), SI, shActFp8.data(), shActSc.data());
            DequantizeRowMxFp8(shActFp8.data(), shActSc.data(), SI, shActDeq.data());

            for (uint32_t d = 0U; d < shD; ++d) {
                DequantizeRowMxFp8(&sharedW2Fp8[w2Base + static_cast<size_t>(d) * SI],
                                   &sharedW2Scale[w2ScBase + static_cast<size_t>(d) * scSI], SI, shW2Deq.data());
                float acc = 0.0F;
                for (uint32_t c = 0U; c < SI; ++c) acc += shActDeq[c] * shW2Deq[c];
                outBf16[outBase + static_cast<size_t>(row) * shD + d] = FloatToBf16(acc);
            }
        }
    }
    return outBf16;
}

}  // namespace MhMoeFfn::CpuRef

#endif  // MHMOE_FFN_CPU_REF_HPP
