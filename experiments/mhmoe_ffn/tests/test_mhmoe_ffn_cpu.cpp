// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// CPU unit tests for tiling/workspace ABI, MXFP4 (routed) & MXFP8 (shared) quantization,
// GELU/SwiGLU activation, and end-to-end MH-MoE FFN numerical equivalence vs FP32 golden.

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "mhmoe_ffn_cpu_ref.hpp"
#include "mhmoe_ffn_tiling.hpp"

namespace {

using namespace MhMoeFfn;
using namespace MhMoeFfn::CpuRef;

double CosineSimilarity(const std::vector<float>& a, const std::vector<float>& b)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

bool TestTilingAndWorkspaceDefaultSpec()
{
    // Exact default configuration from mh_moe-2.html:
    // seqLen=524288, numCards=16, SP_HP hpSize=4 => tokensAfterA2A = 524288 / 4 = 131072, headsLocal = 1,
    // headDim = 1024 (4096 / 4), E = 256, topK = 20, I = 1536, GELU, S = 2, SI = 1536, BM = 256, w = 256
    MhMoeFfnConfig cfg;
    cfg.numTokens = 4096U;
    cfg.headsLocal = 1U;
    cfg.headDim = 1024U;
    cfg.numRoutedExperts = 256U;
    cfg.topK = 20U;
    cfg.expertInterDim = 1536U;
    cfg.activation = ActivationType::GELU;
    cfg.numSharedExperts = 2U;
    cfg.sharedInterDim = 1536U;
    cfg.tileM = 256U;
    cfg.tileN = 256U;
    cfg.slotA = 2U;
    cfg.slotB = 2U;
    cfg.blockDim = 32U;

    MhMoeFfnTilingData t{};
    const char* err = nullptr;
    if (!BuildMhMoeFfnTiling(cfg, t, &err)) {
        std::cerr << "[FAIL] BuildMhMoeFfnTiling failed: " << (err ? err : "") << "\n";
        return false;
    }

    auto checkAlign = [](uint64_t off, const char* name) {
        if ((off % kAlign512) != 0ULL) {
            std::cerr << "[FAIL] Offset " << name << " not 512B aligned: " << off << "\n";
            return false;
        }
        return true;
    };

    bool ok = true;
    ok &= checkAlign(t.offExpertCounts, "offExpertCounts");
    ok &= checkAlign(t.offExpertOffsets, "offExpertOffsets");
    ok &= checkAlign(t.offRoutedXFp4, "offRoutedXFp4");
    ok &= checkAlign(t.offSlotAGmm1Out, "offSlotAGmm1Out");
    ok &= checkAlign(t.offSlotBActFp4, "offSlotBActFp4");
    ok &= checkAlign(t.offSlotBActScale, "offSlotBActScale");
    ok &= checkAlign(t.offSharedGmm1Out, "offSharedGmm1Out");
    ok &= checkAlign(t.offSharedActFp8, "offSharedActFp8");
    ok &= checkAlign(t.offSyncFlags, "offSyncFlags");
    ok &= (t.RoutedGmm1Slices() == 6U);  // 1536 / 256 = 6
    ok &= (t.RoutedGmm2NTiles() == 4U);  // 1024 / 256 = 4
    ok &= (t.Branches() == 1U);
    ok &= (t.totalWorkspaceBytes > t.offSyncFlags);

    // Invalid config should be rejected cleanly
    MhMoeFfnConfig bad = cfg;
    bad.headDim = 100U;
    MhMoeFfnTilingData tBad{};
    if (BuildMhMoeFfnTiling(bad, tBad, &err)) {
        std::cerr << "[FAIL] Expected invalid headDim=100 to fail validation\n";
        return false;
    }

    std::cout << "[PASS] TestTilingAndWorkspaceDefaultSpec (workspace="
              << (t.totalWorkspaceBytes / (1024.0 * 1024.0)) << " MiB, G1_slices=" << t.RoutedGmm1Slices()
              << ", G2_ntiles=" << t.RoutedGmm2NTiles() << ")\n";
    return ok;
}

bool TestMxFp4AndMxFp8QuantRoundtrip()
{
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0F, 1.5F);
    const uint32_t dim = 256U;
    std::vector<float> orig(dim);
    std::vector<uint16_t> bf16(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        orig[i] = dist(rng);
        bf16[i] = FloatToBf16(orig[i]);
    }

    std::vector<uint8_t> fp4Data(dim / 2U), fp4Sc(ScaleColsForDim(dim));
    std::vector<uint8_t> fp8Data(dim), fp8Sc(ScaleColsForDim(dim));
    std::vector<float> fp4Rec(dim), fp8Rec(dim);

    QuantizeRowMxFp4(bf16.data(), dim, fp4Data.data(), fp4Sc.data());
    DequantizeRowMxFp4(fp4Data.data(), fp4Sc.data(), dim, fp4Rec.data());

    QuantizeRowMxFp8(bf16.data(), dim, fp8Data.data(), fp8Sc.data());
    DequantizeRowMxFp8(fp8Data.data(), fp8Sc.data(), dim, fp8Rec.data());

    const double cos4 = CosineSimilarity(orig, fp4Rec);
    const double cos8 = CosineSimilarity(orig, fp8Rec);
    if (cos4 < 0.96 || cos8 < 0.998) {
        std::cerr << "[FAIL] Quant roundtrip cosine too low: MXFP4=" << cos4 << " MXFP8=" << cos8 << "\n";
        return false;
    }
    std::cout << "[PASS] TestMxFp4AndMxFp8QuantRoundtrip (MXFP4 cos=" << cos4 << ", MXFP8 cos=" << cos8 << ")\n";
    return true;
}

bool TestEndToEndFfnReference(ActivationType act, uint32_t numShared)
{
    MhMoeFfnConfig cfg;
    cfg.numTokens = 16U;
    cfg.headsLocal = 2U;
    cfg.headDim = 64U;
    cfg.numRoutedExperts = 8U;
    cfg.topK = 2U;
    cfg.expertInterDim = 64U;
    cfg.activation = act;
    cfg.numSharedExperts = numShared;
    cfg.sharedInterDim = 64U;
    cfg.tileM = 16U;
    cfg.tileN = 64U;
    cfg.blockDim = 2U;

    MhMoeFfnTilingData t{};
    if (!BuildMhMoeFfnTiling(cfg, t)) return false;

    std::mt19937 rng(act == ActivationType::GELU ? 101 : 202);
    std::normal_distribution<float> dist(0.0F, 0.4F);

    const uint32_t mTotal = t.mTotal;
    const uint32_t D = t.headDim;
    const uint32_t E = t.numRoutedExperts;
    const uint32_t k = t.topK;
    const uint32_t I = t.expertInterDim;
    const uint32_t branches = t.Branches();
    const uint32_t scD = ScaleColsForDim(D);
    const uint32_t scI = ScaleColsForDim(I);

    // Input X (FP32 + BF16)
    std::vector<float> xFp32(mTotal * D);
    std::vector<uint16_t> xBf16(mTotal * D);
    for (size_t i = 0; i < xFp32.size(); ++i) {
        xFp32[i] = dist(rng);
        xBf16[i] = FloatToBf16(xFp32[i]);
    }

    // Routing topk_ids & normalized topk_weights
    std::vector<int32_t> topkIds(mTotal * k);
    std::vector<float> topkWeights(mTotal * k);
    for (uint32_t r = 0; r < mTotal; ++r) {
        topkIds[r * k + 0] = static_cast<int32_t>((r * 3U) % E);
        topkIds[r * k + 1] = static_cast<int32_t>((r * 3U + 1U) % E);
        topkWeights[r * k + 0] = 0.65F;
        topkWeights[r * k + 1] = 0.35F;
    }

    // Routed weights (FP32 golden + MXFP4 quantized)
    std::vector<float> rw1Fp32(E * branches * I * D), rw2Fp32(E * D * I);
    std::vector<uint8_t> rw1Fp4(E * branches * I * (D / 2U)), rw1Sc(E * branches * I * scD);
    std::vector<uint8_t> rw2Fp4(E * D * (I / 2U)), rw2Sc(E * D * scI);
    std::vector<uint16_t> tmpBf16(std::max(D, I));

    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t n = 0; n < branches * I; ++n) {
            for (uint32_t d = 0; d < D; ++d) {
                const float v = dist(rng) * 0.25F;
                rw1Fp32[(e * branches * I + n) * D + d] = v;
                tmpBf16[d] = FloatToBf16(v);
            }
            QuantizeRowMxFp4(tmpBf16.data(), D, &rw1Fp4[(e * branches * I + n) * (D / 2U)],
                             &rw1Sc[(e * branches * I + n) * scD]);
        }
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t c = 0; c < I; ++c) {
                const float v = dist(rng) * 0.25F;
                rw2Fp32[(e * D + d) * I + c] = v;
                tmpBf16[c] = FloatToBf16(v);
            }
            QuantizeRowMxFp4(tmpBf16.data(), I, &rw2Fp4[(e * D + d) * (I / 2U)], &rw2Sc[(e * D + d) * scI]);
        }
    }

    // Shared weights (FP32 golden + MXFP8 quantized)
    const uint32_t SI = t.sharedInterDim;
    const uint32_t scSI = numShared > 0U ? ScaleColsForDim(SI) : 0U;
    std::vector<float> sw1Fp32(numShared * branches * SI * D), sw2Fp32(numShared * D * SI);
    std::vector<uint8_t> sw1Fp8(numShared * branches * SI * D), sw1Sc(numShared * branches * SI * scD);
    std::vector<uint8_t> sw2Fp8(numShared * D * SI), sw2Sc(numShared * D * scSI);
    for (uint32_t s = 0; s < numShared; ++s) {
        for (uint32_t n = 0; n < branches * SI; ++n) {
            for (uint32_t d = 0; d < D; ++d) {
                const float v = dist(rng) * 0.25F;
                sw1Fp32[(s * branches * SI + n) * D + d] = v;
                tmpBf16[d] = FloatToBf16(v);
            }
            QuantizeRowMxFp8(tmpBf16.data(), D, &sw1Fp8[(s * branches * SI + n) * D],
                             &sw1Sc[(s * branches * SI + n) * scD]);
        }
        for (uint32_t d = 0; d < D; ++d) {
            for (uint32_t c = 0; c < SI; ++c) {
                const float v = dist(rng) * 0.25F;
                sw2Fp32[(s * D + d) * SI + c] = v;
                tmpBf16[c] = FloatToBf16(v);
            }
            QuantizeRowMxFp8(tmpBf16.data(), SI, &sw2Fp8[(s * D + d) * SI], &sw2Sc[(s * D + d) * scSI]);
        }
    }

    // Run quantized reference (routed 4-bit MXFP4 + shared 8-bit MXFP8)
    const auto yQuantBf16 =
        RunQuantizedReference(t, xBf16, topkIds, topkWeights, rw1Fp4, rw1Sc, rw2Fp4, rw2Sc, sw1Fp8, sw1Sc, sw2Fp8,
                              sw2Sc);
    std::vector<float> yQuant(yQuantBf16.size());
    for (size_t i = 0; i < yQuantBf16.size(); ++i) yQuant[i] = Bf16ToFloat(yQuantBf16[i]);

    // Compute unquantized FP32 golden
    std::vector<float> yGolden(mTotal * D, 0.0F);
    for (uint32_t r = 0; r < mTotal; ++r) {
        for (uint32_t slot = 0; slot < k; ++slot) {
            const uint32_t e = static_cast<uint32_t>(topkIds[r * k + slot]);
            const float w = topkWeights[r * k + slot];
            std::vector<float> g1(branches * I, 0.0F);
            for (uint32_t n = 0; n < branches * I; ++n) {
                for (uint32_t d = 0; d < D; ++d) {
                    g1[n] += xFp32[r * D + d] * rw1Fp32[(e * branches * I + n) * D + d];
                }
            }
            std::vector<float> actOut(I);
            for (uint32_t c = 0; c < I; ++c) {
                actOut[c] = ApplyActivationScalar(t.activation, g1[c], (branches == 2U) ? g1[I + c] : 0.0F);
            }
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0F;
                for (uint32_t c = 0; c < I; ++c) acc += actOut[c] * rw2Fp32[(e * D + d) * I + c];
                yGolden[r * D + d] += w * acc;
            }
        }
        for (uint32_t s = 0; s < numShared; ++s) {
            std::vector<float> g1(branches * SI, 0.0F);
            for (uint32_t n = 0; n < branches * SI; ++n) {
                for (uint32_t d = 0; d < D; ++d) {
                    g1[n] += xFp32[r * D + d] * sw1Fp32[(s * branches * SI + n) * D + d];
                }
            }
            std::vector<float> actOut(SI);
            for (uint32_t c = 0; c < SI; ++c) {
                actOut[c] = ApplyActivationScalar(t.activation, g1[c], (branches == 2U) ? g1[SI + c] : 0.0F);
            }
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0F;
                for (uint32_t c = 0; c < SI; ++c) acc += actOut[c] * sw2Fp32[(s * D + d) * SI + c];
                yGolden[r * D + d] += acc;
            }
        }
    }

    const double cos = CosineSimilarity(yGolden, yQuant);
    // 4-bit routed FFN typically yields cosine >= 0.94; with 8-bit shared branch cosine >= 0.97
    const double minCos = (numShared > 0U) ? 0.96 : 0.92;
    const char* actName = (act == ActivationType::GELU) ? "GELU"
                                                        : (act == ActivationType::SWIGLU7 ? "SwiGLU7" : "SwiGLU");
    const std::string tag = std::string(actName) + "_S" + std::to_string(numShared);
    if (cos < minCos) {
        std::cerr << "[FAIL] TestEndToEndFfnReference(" << tag << ") cosine=" << cos << " < " << minCos << "\n";
        return false;
    }
    std::cout << "[PASS] TestEndToEndFfnReference(" << tag << ") cosine=" << cos << "\n";
    return true;
}

}  // namespace

int main()
{
    bool ok = true;
    ok &= TestTilingAndWorkspaceDefaultSpec();
    ok &= TestMxFp4AndMxFp8QuantRoundtrip();
    ok &= TestEndToEndFfnReference(ActivationType::GELU, 0U);
    ok &= TestEndToEndFfnReference(ActivationType::GELU, 2U);
    ok &= TestEndToEndFfnReference(ActivationType::SWIGLU, 0U);
    ok &= TestEndToEndFfnReference(ActivationType::SWIGLU, 2U);
    ok &= TestEndToEndFfnReference(ActivationType::SWIGLU7, 0U);
    ok &= TestEndToEndFfnReference(ActivationType::SWIGLU7, 2U);
    if (!ok) {
        std::cerr << "One or more MH-MoE FFN CPU tests FAILED.\n";
        return 1;
    }
    std::cout << "All MH-MoE FFN CPU tests PASSED.\n";
    return 0;
}
