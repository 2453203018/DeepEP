// Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
// Pure AscendCL hardware accuracy verification & MFU benchmark on Ascend 950DT.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "acl/acl.h"

extern "C" int rtGetAiCoreCount(uint32_t* aiCoreCnt);

#include "mhmoe_ffn_cpu_ref.hpp"
#include "mhmoe_ffn_host.hpp"
#include "mhmoe_ffn_tiling.hpp"

#define ACL_CHECK(expr)                                                                                   \
    do {                                                                                                  \
        aclError _err = (expr);                                                                           \
        if (_err != ACL_SUCCESS) {                                                                        \
            std::cerr << "[ACL ERROR] " << #expr << " failed with code " << _err << " at line " << __LINE__ \
                      << std::endl;                                                                       \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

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

double RelL2Error(const std::vector<float>& ref, const std::vector<float>& got)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct NpuRunResult {
    double minMs = 0.0;
    double medianMs = 0.0;
    double meanMs = 0.0;
    double cosVsQuantRef = 0.0;
    double relL2VsQuantRef = 0.0;
    double maxAbsDiff = 0.0;
};

NpuRunResult RunCaseOnNpu(const MhMoeFfnConfig& cfg, aclrtStream stream, uint64_t fftsAddr, bool verifyAccuracy,
                          int warmupIters, int benchIters, bool randomRouting = false)
{
    MhMoeFfnTilingData t{};
    const char* err = nullptr;
    if (!BuildMhMoeFfnTiling(cfg, t, &err)) {
        std::cerr << "Invalid config: " << (err ? err : "unknown") << std::endl;
        std::exit(1);
    }

    const uint32_t mTotal = t.mTotal;
    const uint32_t D = t.headDim;
    const uint32_t E = t.numRoutedExperts;
    const uint32_t k = t.topK;
    const uint32_t I = t.expertInterDim;
    const uint32_t S = t.numSharedExperts;
    const uint32_t SI = t.sharedInterDim;
    const uint32_t shM = t.sharedM;
    const uint32_t shD = t.sharedD;
    const bool separateSharedY = (S > 0U && (shM != mTotal || shD != D));
    const uint32_t branches = t.Branches();
    const uint32_t scD = ScaleColsForDim(D);
    const uint32_t scShD = ScaleColsForDim(shD);
    const uint32_t scI = ScaleColsForDim(I);
    const uint32_t scSI = S > 0U ? ScaleColsForDim(SI) : 0U;

    const size_t xBytes = static_cast<size_t>(mTotal) * D * 2ULL;
    const size_t sxFp8Bytes = S > 0U ? static_cast<size_t>(shM) * shD : 64ULL;
    const size_t sxScBytes = S > 0U ? static_cast<size_t>(shM) * scShD : 64ULL;
    const size_t idsBytes = static_cast<size_t>(mTotal) * k * sizeof(int32_t);
    const size_t wtsBytes = static_cast<size_t>(mTotal) * k * sizeof(float);
    const size_t rw1Bytes = static_cast<size_t>(E) * branches * I * (D / 2ULL);
    const size_t rw1ScBytes = static_cast<size_t>(E) * branches * I * scD;
    const size_t rw2Bytes = static_cast<size_t>(E) * D * (I / 2ULL);
    const size_t rw2ScBytes = static_cast<size_t>(E) * D * scI;
    const size_t sw1Bytes = S > 0U ? static_cast<size_t>(S) * branches * SI * shD : 64ULL;
    const size_t sw1ScBytes = S > 0U ? static_cast<size_t>(S) * branches * SI * scShD : 64ULL;
    const size_t sw2Bytes = S > 0U ? static_cast<size_t>(S) * shD * SI : 64ULL;
    const size_t sw2ScBytes = S > 0U ? static_cast<size_t>(S) * shD * scSI : 64ULL;
    const size_t yBytes = xBytes;
    const size_t shYBytes = separateSharedY ? (static_cast<size_t>(S) * shM * shD * 2ULL) : 64ULL;

    // Host buffers
    std::vector<uint16_t> hX(static_cast<size_t>(mTotal) * D);
    std::vector<uint8_t> hSharedXFp8(sxFp8Bytes, 0U), hSharedXSc(sxScBytes, 0U);
    std::vector<int32_t> hIds(static_cast<size_t>(mTotal) * k);
    std::vector<float> hWts(static_cast<size_t>(mTotal) * k);
    std::vector<uint8_t> hRw1(rw1Bytes), hRw1Sc(rw1ScBytes), hRw2(rw2Bytes), hRw2Sc(rw2ScBytes);
    std::vector<uint8_t> hSw1(sw1Bytes), hSw1Sc(sw1ScBytes), hSw2(sw2Bytes), hSw2Sc(sw2ScBytes);
    std::vector<uint16_t> hY(static_cast<size_t>(mTotal) * D, 0U);
    std::vector<uint16_t> hSharedY(separateSharedY ? (static_cast<size_t>(S) * shM * shD) : 32ULL, 0U);

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0F, 0.5F);

    // Balanced routing (or random distinct top-k routing when randomRouting == true).
    // For multi-head (headsLocal > 1 and E % headsLocal == 0), each head h owns disjoint experts [h*E_h, (h+1)*E_h).
    const bool perHeadRouting = (cfg.headsLocal > 1U) && ((E % cfg.headsLocal) == 0U);
    const uint32_t ePerHead = perHeadRouting ? (E / cfg.headsLocal) : E;
    const uint32_t sHead = perHeadRouting ? cfg.numTokens : mTotal;
    if (randomRouting) {
        std::uniform_int_distribution<uint32_t> eDist(0U, ePerHead - 1U);
        std::uniform_real_distribution<float> wDist(0.1F, 1.0F);
        for (uint32_t r = 0U; r < mTotal; ++r) {
            const uint32_t headIdx = perHeadRouting ? (r / sHead) : 0U;
            const uint32_t eBase = headIdx * ePerHead;
            float wSum = 0.0F;
            for (uint32_t s = 0U; s < k; ++s) {
                uint32_t localE = eDist(rng);
                bool dup = true;
                while (dup) {
                    dup = false;
                    for (uint32_t prev = 0U; prev < s; ++prev) {
                        if (hIds[static_cast<size_t>(r) * k + prev] == static_cast<int32_t>(eBase + localE)) {
                            localE = (localE + 1U) % ePerHead;
                            dup = true;
                            break;
                        }
                    }
                }
                hIds[static_cast<size_t>(r) * k + s] = static_cast<int32_t>(eBase + localE);
                const float wv = wDist(rng);
                hWts[static_cast<size_t>(r) * k + s] = wv;
                wSum += wv;
            }
            for (uint32_t s = 0U; s < k; ++s) {
                hWts[static_cast<size_t>(r) * k + s] /= wSum;
            }
        }
    } else {
        for (uint32_t r = 0U; r < mTotal; ++r) {
            const uint32_t headIdx = perHeadRouting ? (r / sHead) : 0U;
            const uint32_t rLocal = perHeadRouting ? (r % sHead) : r;
            const uint32_t eBase = headIdx * ePerHead;
            const uint32_t baseE = (rLocal * k) % ePerHead;
            const float wVal = 1.0F / static_cast<float>(k);
            for (uint32_t s = 0U; s < k; ++s) {
                hIds[static_cast<size_t>(r) * k + s] = static_cast<int32_t>(eBase + ((baseE + s) % ePerHead));
                hWts[static_cast<size_t>(r) * k + s] = wVal;
            }
        }
    }

    if (verifyAccuracy) {
        for (size_t i = 0; i < hX.size(); ++i) hX[i] = FloatToBf16(dist(rng));
        std::vector<uint16_t> tmp(std::max({D, shD, I, SI > 0U ? SI : 64U}));
        if (S > 0U) {
            for (uint32_t r = 0U; r < shM; ++r) {
                if (!separateSharedY) {
                    QuantizeRowMxFp8(&hX[static_cast<size_t>(r) * D], D, &hSharedXFp8[static_cast<size_t>(r) * D],
                                     &hSharedXSc[static_cast<size_t>(r) * scD]);
                } else {
                    for (uint32_t d = 0U; d < shD; ++d) tmp[d] = FloatToBf16(dist(rng));
                    QuantizeRowMxFp8(tmp.data(), shD, &hSharedXFp8[static_cast<size_t>(r) * shD],
                                     &hSharedXSc[static_cast<size_t>(r) * scShD]);
                }
            }
        }
        for (uint32_t e = 0U; e < E; ++e) {
            for (uint32_t n = 0U; n < branches * I; ++n) {
                for (uint32_t d = 0U; d < D; ++d) tmp[d] = FloatToBf16(dist(rng) * 0.25F);
                QuantizeRowMxFp4(tmp.data(), D, &hRw1[(e * branches * I + n) * (D / 2U)],
                                 &hRw1Sc[(e * branches * I + n) * scD]);
            }
            for (uint32_t d = 0U; d < D; ++d) {
                for (uint32_t c = 0U; c < I; ++c) tmp[c] = FloatToBf16(dist(rng) * 0.25F);
                QuantizeRowMxFp4(tmp.data(), I, &hRw2[(e * D + d) * (I / 2U)], &hRw2Sc[(e * D + d) * scI]);
            }
        }
        for (uint32_t s = 0U; s < S; ++s) {
            for (uint32_t n = 0U; n < branches * SI; ++n) {
                for (uint32_t d = 0U; d < shD; ++d) tmp[d] = FloatToBf16(dist(rng) * 0.25F);
                QuantizeRowMxFp8(tmp.data(), shD, &hSw1[(s * branches * SI + n) * shD],
                                 &hSw1Sc[(s * branches * SI + n) * scShD]);
            }
            for (uint32_t d = 0U; d < shD; ++d) {
                for (uint32_t c = 0U; c < SI; ++c) tmp[c] = FloatToBf16(dist(rng) * 0.25F);
                QuantizeRowMxFp8(tmp.data(), SI, &hSw2[(s * shD + d) * SI], &hSw2Sc[(s * shD + d) * scSI]);
            }
        }
    } else {
        // Fast deterministic fill for large-scale 8K benchmark (valid finite BF16/FP4/FP8/E8M0 values)
        const uint16_t bfOneHalf = FloatToBf16(0.5F);
        std::fill(hX.begin(), hX.end(), bfOneHalf);
        if (S > 0U) {
            std::fill(hSharedXFp8.begin(), hSharedXFp8.end(), FloatToFp8E4M3Fn(0.5F));
            std::fill(hSharedXSc.begin(), hSharedXSc.end(), static_cast<uint8_t>(127U));
        }
        std::fill(hRw1.begin(), hRw1.end(), static_cast<uint8_t>(0x22U));  // FP4 1.0 packed
        std::fill(hRw1Sc.begin(), hRw1Sc.end(), static_cast<uint8_t>(125U));  // E8M0 2^-2
        std::fill(hRw2.begin(), hRw2.end(), static_cast<uint8_t>(0x22U));
        std::fill(hRw2Sc.begin(), hRw2Sc.end(), static_cast<uint8_t>(125U));
        std::fill(hSw1.begin(), hSw1.end(), FloatToFp8E4M3Fn(0.25F));
        std::fill(hSw1Sc.begin(), hSw1Sc.end(), static_cast<uint8_t>(125U));
        std::fill(hSw2.begin(), hSw2.end(), FloatToFp8E4M3Fn(0.25F));
        std::fill(hSw2Sc.begin(), hSw2Sc.end(), static_cast<uint8_t>(125U));
    }

    // Allocate device memory
    MhMoeFfnDeviceBuffers dBufs{};
    dBufs.workspaceBytes = t.totalWorkspaceBytes;
    ACL_CHECK(aclrtMalloc(&dBufs.x, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedXFp8, sxFp8Bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedXScale, sxScBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.topkIds, idsBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.topkWeights, wtsBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.routedW1, rw1Bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.routedW1Scale, rw1ScBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.routedW2, rw2Bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.routedW2Scale, rw2ScBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedW1, sw1Bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedW1Scale, sw1ScBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedW2, sw2Bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.sharedW2Scale, sw2ScBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMalloc(&dBufs.y, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    if (separateSharedY) {
        ACL_CHECK(aclrtMalloc(&dBufs.sharedY, shYBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ACL_CHECK(aclrtMalloc(&dBufs.workspace, t.totalWorkspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    ACL_CHECK(aclrtMemcpy(dBufs.x, xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedXFp8, sxFp8Bytes, hSharedXFp8.data(), sxFp8Bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedXScale, sxScBytes, hSharedXSc.data(), sxScBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.topkIds, idsBytes, hIds.data(), idsBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.topkWeights, wtsBytes, hWts.data(), wtsBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.routedW1, rw1Bytes, hRw1.data(), rw1Bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.routedW1Scale, rw1ScBytes, hRw1Sc.data(), rw1ScBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.routedW2, rw2Bytes, hRw2.data(), rw2Bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.routedW2Scale, rw2ScBytes, hRw2Sc.data(), rw2ScBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedW1, sw1Bytes, hSw1.data(), sw1Bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedW1Scale, sw1ScBytes, hSw1Sc.data(), sw1ScBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedW2, sw2Bytes, hSw2.data(), sw2Bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(dBufs.sharedW2Scale, sw2ScBytes, hSw2Sc.data(), sw2ScBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemset(dBufs.y, yBytes, 0, yBytes));
    if (separateSharedY) {
        ACL_CHECK(aclrtMemset(dBufs.sharedY, shYBytes, 0, shYBytes));
    }
    ACL_CHECK(aclrtMemset(dBufs.workspace, t.totalWorkspaceBytes, 0, t.totalWorkspaceBytes));

    // Warmup
    for (int i = 0; i < warmupIters; ++i) {
        LaunchMhMoeFfnCv(cfg, dBufs, stream, fftsAddr);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    // Timed benchmark using hardware aclrtEvent timestamps
    aclrtEvent evStart = nullptr, evEnd = nullptr;
    ACL_CHECK(aclrtCreateEvent(&evStart));
    ACL_CHECK(aclrtCreateEvent(&evEnd));
    std::vector<double> timesMs;
    timesMs.reserve(benchIters);
    for (int i = 0; i < benchIters; ++i) {
        ACL_CHECK(aclrtRecordEvent(evStart, stream));
        LaunchMhMoeFfnCv(cfg, dBufs, stream, fftsAddr);
        ACL_CHECK(aclrtRecordEvent(evEnd, stream));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        float elapsedMs = 0.0F;
        ACL_CHECK(aclrtEventElapsedTime(&elapsedMs, evStart, evEnd));
        timesMs.push_back(static_cast<double>(elapsedMs));
    }
    ACL_CHECK(aclrtDestroyEvent(evStart));
    ACL_CHECK(aclrtDestroyEvent(evEnd));

    NpuRunResult res{};
    if (!timesMs.empty()) {
        std::vector<double> sorted = timesMs;
        std::sort(sorted.begin(), sorted.end());
        res.minMs = sorted.front();
        res.medianMs = sorted[sorted.size() / 2];
        double sum = 0.0;
        for (double v : timesMs) sum += v;
        res.meanMs = sum / static_cast<double>(timesMs.size());
    }

    if (verifyAccuracy) {
        ACL_CHECK(aclrtMemcpy(hY.data(), yBytes, dBufs.y, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const auto refY = RunQuantizedReference(t, hX, hIds, hWts, hRw1, hRw1Sc, hRw2, hRw2Sc, hSw1, hSw1Sc, hSw2,
                                                hSw2Sc);
        std::vector<float> gotF(hY.size()), refF(refY.size());
        double maxDiff = 0.0;
        size_t nonFinite = 0;
        for (size_t i = 0; i < hY.size(); ++i) {
            gotF[i] = Bf16ToFloat(hY[i]);
            refF[i] = Bf16ToFloat(refY[i]);
            if (!std::isfinite(gotF[i])) {
                ++nonFinite;
            } else if (std::isfinite(refF[i])) {
                maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(gotF[i]) - static_cast<double>(refF[i])));
            }
        }
        res.cosVsQuantRef = CosineSimilarity(refF, gotF);
        res.relL2VsQuantRef = RelL2Error(refF, gotF);
        res.maxAbsDiff = maxDiff;
        if (nonFinite > 0 || res.cosVsQuantRef < 0.999) {
            std::cerr << "[NPU ACC FAIL] routed y: nonFinite=" << nonFinite << ", cos=" << res.cosVsQuantRef
                      << ", relL2=" << res.relL2VsQuantRef << ", maxAbsDiff=" << res.maxAbsDiff << "\n";
            std::exit(2);
        }
        if (separateSharedY) {
            ACL_CHECK(aclrtMemcpy(hSharedY.data(), shYBytes, dBufs.sharedY, shYBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            const auto refShY = RunSharedQuantizedReference(t, hSharedXFp8, hSharedXSc, hSw1, hSw1Sc, hSw2, hSw2Sc);
            std::vector<float> gotS(hSharedY.size()), refS(refShY.size());
            double maxShDiff = 0.0;
            size_t shNonFin = 0;
            for (size_t i = 0; i < hSharedY.size(); ++i) {
                gotS[i] = Bf16ToFloat(hSharedY[i]);
                refS[i] = Bf16ToFloat(refShY[i]);
                if (!std::isfinite(gotS[i])) ++shNonFin;
                else if (std::isfinite(refS[i])) maxShDiff = std::max(maxShDiff, std::fabs(double(gotS[i]) - double(refS[i])));
            }
            const double shCos = CosineSimilarity(refS, gotS);
            const double shRel = RelL2Error(refS, gotS);
            std::cout << std::fixed << std::setprecision(6) << "  [NPU ACC sharedY " << S << "x" << shM << "x" << shD
                      << "] cos=" << shCos << ", relL2=" << shRel << ", maxAbsDiff=" << maxShDiff << "\n";
            if (shNonFin > 0 || shCos < 0.999) {
                std::cerr << "[NPU ACC FAIL] sharedY: nonFinite=" << shNonFin << ", cos=" << shCos << "\n";
                std::exit(2);
            }
        }
    }

    // Read hardware cycle breakdown from offSyncFlags
    if (!verifyAccuracy) {
        std::vector<uint64_t> prof(800, 0ULL);
        const size_t copyBytes = (cfg.uRows == 100U) ? (prof.size() * sizeof(uint64_t)) : (56U * sizeof(uint64_t));
        ACL_CHECK(aclrtMemcpy(prof.data(), copyBytes, static_cast<uint8_t*>(dBufs.workspace) + t.offSyncFlags,
                              copyBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        const double totCyc = (prof[16] > prof[0]) ? static_cast<double>(prof[16] - prof[0]) : 1.0;
        auto toMs = [&](uint64_t a, uint64_t b) {
            return (b >= a) ? (static_cast<double>(b - a) / totCyc) * res.medianMs : 0.0;
        };
        auto cycToMs = [&](uint64_t c) { return (static_cast<double>(c) / totCyc) * res.medianMs; };
        std::cout << std::fixed << std::setprecision(3)
                  << "  [STAGE BREAKDOWN (est ms from sys_cnt)]\n"
                  << "    Stage1 InitRouting(V): " << toMs(prof[1], prof[2]) << " ms (s1=" << toMs(prof[17], prof[18])
                  << ", s2=" << toMs(prof[18], prof[19]) << ", s3=" << toMs(prof[19], prof[2])
                  << ") | SharedGMM1(C): " << toMs(prof[9], prof[10]) << " ms | Wall: " << toMs(prof[1], prof[3])
                  << " ms\n"
                  << "    Stage2 RoutedActQ(V):  " << toMs(prof[3], prof[4]) << " ms | RoutedFFN(C):  "
                  << toMs(prof[11], prof[12]) << " ms | Wall: " << toMs(prof[3], prof[5]) << " ms\n";
        if (separateSharedY) {
            const uint64_t shG2Start = (prof[48] > 0ULL) ? prof[48] : ((prof[30] > 0ULL) ? prof[30] : prof[25]);
            const uint64_t shG2End = (prof[49] > 0ULL) ? prof[49] : ((prof[31] > 0ULL) ? prof[31] : prof[26]);
            std::cout << "    Stage3 Unpermute(V):   " << toMs(prof[5], prof[6])
                      << " ms (remUnp=" << toMs(prof[20], prof[21])
                      << ", earlyUnp=" << prof[28] << "/" << prof[29] << " toks) | SharedGMM2(C): "
                      << toMs(shG2Start, shG2End) << " ms | Wall: " << toMs(prof[5], prof[7]) << " ms\n"
                      << "    [BARRIER-FREE TIMELINE (AIV0 / AIC0 from t=0)]\n"
                      << "      AIV0: InitRout=" << toMs(prof[1], prof[2])
                      << " ms, ShActTail=" << toMs(prof[2], prof[3])
                      << " ms, RoutedActQ+EarlyUnp=" << toMs(prof[3], prof[4])
                      << " ms, WaitRouted=" << toMs(prof[4], prof[5])
                      << " ms, RemUnp=" << toMs(prof[5], prof[6]) << " ms\n"
                      << "      AIC0: ShGMM1=" << toMs(prof[9], prof[10])
                      << " ms, WaitInit=" << toMs(prof[10], prof[11])
                      << " ms, RoutedFFN=" << toMs(prof[11], prof[12])
                      << " ms, WaitShAct=" << toMs(prof[13], shG2Start)
                      << " ms, ShGMM2=" << toMs(shG2Start, shG2End) << " ms\n";
        } else {
            std::cout << "    Stage3+4 Unp+AddSh(V): " << toMs(prof[5], prof[6])
                      << " ms (unp36=" << toMs(prof[20], prof[21]) << ", waitGmm2=" << toMs(prof[21], prof[22])
                      << ", unp64Fuse=" << toMs(prof[22], prof[23]) << ", addSh36=" << toMs(prof[23], prof[24])
                      << ") | SharedGMM2(C): " << toMs(prof[25], prof[26]) << " ms (+notify="
                      << toMs(prof[26], prof[27]) << ") | Wall: " << toMs(prof[5], prof[7]) << " ms\n";
        }
        if (cfg.uRows == 100U || cfg.uRows == 105U || cfg.uRows == 106U) {
            std::cout << "  [FINE-GRAINED TRACE (uRows=" << cfg.uRows << ", sys_cnt_freq="
                      << (totCyc / (res.medianMs * 1e3)) << " MHz)]\n"
                      << "    AIC0 Stage2 (" << prof[42] << " waves): GMM1=" << cycToMs(prof[40])
                      << " ms, GMM2=" << cycToMs(prof[41]) << " ms, sum=" << cycToMs(prof[40] + prof[41]) << " ms\n";
        }
        if (cfg.uRows == 100U) {
            std::cout << "    AIV0 Stage2 (" << prof[37] << " waves): WaitSlotBFree=" << cycToMs(prof[36])
                      << " ms, RoutedActQ=" << cycToMs(prof[35]) << " ms, WaveGatherScale=" << cycToMs(prof[32])
                      << " ms, SharedActQ_inLoop(" << prof[38] << " chunks)=" << cycToMs(prof[33])
                      << " ms, SharedActQ_epilogue(" << prof[39] << " chunks)=" << cycToMs(prof[34]) << " ms\n";
            auto printStats = [&](const char* name, uint32_t startIdx, uint32_t nCores, uint32_t field) {
                std::vector<double> vals;
                for (uint32_t c = 0; c < nCores; ++c) vals.push_back(cycToMs(prof[startIdx + c * 8U + field]));
                std::sort(vals.begin(), vals.end());
                double sum = 0.0;
                for (double v : vals) sum += v;
                std::cout << "    LoadBalance " << name << " (" << nCores << " cores): min=" << vals.front()
                          << " ms, med=" << vals[nCores / 2] << " ms, avg=" << (sum / nCores)
                          << " ms, max=" << vals.back() << " ms (skew=" << (vals.back() - vals.front()) << " ms)\n";
            };
            printStats("AIC Stage1 SharedGMM1", 64U, cfg.blockDim, 0U);
            printStats("AIC Stage2 RoutedFFN ", 64U, cfg.blockDim, 1U);
            printStats("AIC Stage3 SharedGMM2", 64U, cfg.blockDim, 2U);
            printStats("AIV Stage1 InitRout  ", 320U, cfg.blockDim * 2U, 0U);
            printStats("AIV Stage2 ActQ      ", 320U, cfg.blockDim * 2U, 1U);
            printStats("AIV Stage3+4 UnpAddSh", 320U, cfg.blockDim * 2U, 2U);
        }
    }

    aclrtFree(dBufs.x);
    aclrtFree(dBufs.sharedXFp8);
    aclrtFree(dBufs.sharedXScale);
    aclrtFree(dBufs.topkIds);
    aclrtFree(dBufs.topkWeights);
    aclrtFree(dBufs.routedW1);
    aclrtFree(dBufs.routedW1Scale);
    aclrtFree(dBufs.routedW2);
    aclrtFree(dBufs.routedW2Scale);
    aclrtFree(dBufs.sharedW1);
    aclrtFree(dBufs.sharedW1Scale);
    aclrtFree(dBufs.sharedW2);
    aclrtFree(dBufs.sharedW2Scale);
    aclrtFree(dBufs.y);
    if (dBufs.sharedY != nullptr) aclrtFree(dBufs.sharedY);
    aclrtFree(dBufs.workspace);
    return res;
}

void PrintBenchSummary(const std::string& label, const MhMoeFfnConfig& cfg, const NpuRunResult& r)
{
    const double branches = (cfg.activation == ActivationType::GELU) ? 1.0 : 2.0;
    const double mTotal = static_cast<double>(cfg.numTokens) * cfg.headsLocal;
    const double D = cfg.headDim;
    const double I = cfg.expertInterDim;
    const double k = cfg.topK;
    const double S = cfg.numSharedExperts;
    const double SI = cfg.sharedInterDim;
    const double shM = (cfg.sharedNumTokens > 0U) ? static_cast<double>(cfg.sharedNumTokens) : mTotal;
    const double shD = (cfg.sharedHiddenDim > 0U) ? static_cast<double>(cfg.sharedHiddenDim) : D;

    // Exact FLOPs (GMM1 + GMM2 for routed [mTotal, D] + shared [shM, shD])
    const double routedFlops = 2.0 * mTotal * k * (branches * D * I + I * D);
    const double sharedFlops = 2.0 * S * shM * (branches * shD * SI + SI * shD);
    const double totalFlops = routedFlops + sharedFlops;

    // Ascend 950DT @ 1650 MHz per-AIC peaks: FP4 = 54.0625 TFLOPS/AIC (1730T @ 32 AIC, 1513.75T @ 28 AIC)
    const double peakFp4Tflops = 1730.0 * (static_cast<double>(cfg.blockDim) / 32.0);
    const double peakFp8Tflops = 865.0 * (static_cast<double>(cfg.blockDim) / 32.0);
    const double idealMs = (routedFlops / (peakFp4Tflops * 1e12) + sharedFlops / (peakFp8Tflops * 1e12)) * 1e3;

    const double mfuMixedMed = (idealMs / r.medianMs) * 100.0;
    const double mfuFp4Med = ((totalFlops / (peakFp4Tflops * 1e12)) * 1e3 / r.medianMs) * 100.0;
    const double achievedTflops = (totalFlops / 1e12) / (r.medianMs * 1e-3);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== [NPU BENCH] " << label << " ===\n";
    std::cout << "  Shape: routed=[" << static_cast<uint64_t>(mTotal) << ", " << cfg.headDim
              << "] (H=" << cfg.headsLocal << "x" << cfg.numTokens << ", E=" << cfg.numRoutedExperts
              << ", topK=" << cfg.topK << ", I=" << cfg.expertInterDim
              << "), shared=[" << static_cast<uint64_t>(shM) << ", " << static_cast<uint32_t>(shD)
              << "] (S=" << cfg.numSharedExperts << ", SI=" << cfg.sharedInterDim
              << "), act=" << (cfg.activation == ActivationType::SWIGLU7 ? "SwiGLU7"
                                                                        : (cfg.activation == ActivationType::SWIGLU
                                                                               ? "SwiGLU"
                                                                               : "GELU"))
              << ", AIC=" << cfg.blockDim << " (FP4_peak=" << peakFp4Tflops << "T, FP8_peak=" << peakFp8Tflops
              << "T)\n";
    std::cout << "  FLOPs: " << (totalFlops / 1e12) << " TFLOPs (routed=" << (routedFlops / 1e12)
              << ", shared=" << (sharedFlops / 1e12) << "), ideal_peak_time=" << idealMs << " ms\n";
    std::cout << "  Measured Latency: min=" << r.minMs << " ms, median=" << r.medianMs << " ms, mean=" << r.meanMs
              << " ms\n";
    std::cout << "  Achieved Throughput: " << achievedTflops << " TFLOPS\n";
    std::cout << "  Measured MFU (mixed FP4/FP8 peak): " << std::setprecision(2) << mfuMixedMed << "%\n";
    std::cout << "  Measured MFU (vs FP4 peak):        " << mfuFp4Med << "%\n\n";
}

}  // namespace

int main(int argc, char** argv)
{
    int deviceId = 0;
    bool diagRoofline = false;
    bool runProfile = false;
    bool runStageProf = false;
    bool runSeq32k = false;
    bool runHp4Only = false;
    bool runH1Only = false;
    bool runH3_28 = false;
    bool runMsprofH3 = false;
    bool runMsprofH3_28 = false;
    bool randomBench = false;
    bool accOnly = false;
    uint32_t stageProfTokens = 98304U;
    uint32_t stageProfSharedTokens = 8192U;
    bool skipAcc = false;
    if (argc > 1) deviceId = std::atoi(argv[1]);
    for (int a = 2; a < argc; ++a) {
        if (std::string(argv[a]) == "--diag") diagRoofline = true;
        else if (std::string(argv[a]) == "--profile") runProfile = true;
        else if (std::string(argv[a]) == "--seq32k") runSeq32k = true;
        else if (std::string(argv[a]) == "--hp4") runHp4Only = true;
        else if (std::string(argv[a]) == "--h1") runH1Only = true;
        else if (std::string(argv[a]) == "--h3-28") runH3_28 = true;
        else if (std::string(argv[a]) == "--msprof-h3") runMsprofH3 = true;
        else if (std::string(argv[a]) == "--msprof-h3-28") runMsprofH3_28 = true;
        else if (std::string(argv[a]) == "--random-routing") randomBench = true;
        else if (std::string(argv[a]) == "--acc-only") accOnly = true;
        else if (std::string(argv[a]) == "--stage-prof") runStageProf = true;
        else if (std::string(argv[a]) == "--stage-prof-hp4") {
            runStageProf = true;
            stageProfTokens = 32768U;
        } else if (std::string(argv[a]) == "--stage-prof-32k-hp4") {
            runStageProf = true;
            stageProfTokens = 131072U;
            stageProfSharedTokens = 32768U;
        } else if (std::string(argv[a]) == "--stage-prof-32k-hp12") {
            runStageProf = true;
            stageProfTokens = 393216U;
            stageProfSharedTokens = 32768U;
        }
        else if (std::string(argv[a]) == "--skip-acc") skipAcc = true;
    }

    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    const uint64_t fftsAddr = 0ULL;
    uint32_t aiCoreCnt = 32U;
    if (rtGetAiCoreCount(&aiCoreCnt) != 0 || aiCoreCnt == 0U) {
        aiCoreCnt = 32U;
    }
    std::cout << "[INFO] Ascend950DT single-card benchmark on device=" << deviceId << ", aiCoreCount=" << aiCoreCnt
              << "\n";

    if (runStageProf) {
        for (uint32_t mode : {101U, 102U, 0U}) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = stageProfTokens;
            cfg.headsLocal = 1U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 256U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = stageProfSharedTokens;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.uRows = mode;
            cfg.blockDim = aiCoreCnt;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 2, 3);
            std::cout << "[STAGE_PROF mode=" << mode << "] median=" << std::fixed << std::setprecision(3) << r.medianMs
                      << " ms\n";
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (runMsprofH3 || runMsprofH3_28 || runH3_28) {
        MhMoeFfnConfig cfg;
        cfg.numTokens = 121010U;
        cfg.headsLocal = 3U;
        cfg.headDim = 256U;
        cfg.numRoutedExperts = 768U;
        cfg.topK = 6U;
        cfg.expertInterDim = 1280U;
        cfg.activation = ActivationType::SWIGLU7;
        cfg.numSharedExperts = 2U;
        cfg.sharedInterDim = 1280U;
        cfg.sharedNumTokens = 30253U;
        cfg.sharedHiddenDim = 3072U;
        cfg.tileM = 256U;
        cfg.tileN = 256U;
        cfg.blockDim = (runH3_28 || runMsprofH3_28) ? 28U : aiCoreCnt;
        const int warmup = (runMsprofH3 || runMsprofH3_28) ? 2 : 3;
        const int iters = (runMsprofH3 || runMsprofH3_28) ? 5 : 10;
        const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, warmup, iters, randomBench);
        PrintBenchSummary(
            std::string("MAGI-2-preview 540p SP4 (H=3, ") +
                ((runH3_28 || runMsprofH3_28) ? "28-AIC" : "32-AIC") +
                (randomBench ? ", RANDOM" : ", BALANCED") +
                "): Routed [3x121010=363030, 256] E=768 + Shared [2, 30253, 3072]",
            cfg, r);
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (runHp4Only) {
        struct H3Shape {
            uint32_t shM;
            uint32_t sHead;
            const char* name;
        };
        const H3Shape shapes[3] = {
            {30253U, 121010U, "540p SP4 (PR#1175 3mod, H=3): Routed [3x121010=363030, 256] E=768 + Shared [2, 30253, 3072]"},
            {32768U, 131072U, "seq=32K hp=4 (H=3): Routed [3x128K=384K, 256] E=768 + Shared [2, 32K, 3072]"},
            {8192U, 32768U, "seq=8K hp=4 (H=3): Routed [3x32K=96K, 256] E=768 + Shared [2, 8K, 3072]"},
        };
        for (const auto& sh : shapes) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = sh.sHead;
            cfg.headsLocal = 3U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 768U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = sh.shM;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.blockDim = aiCoreCnt;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10, randomBench);
            PrintBenchSummary(
                std::string("MAGI-2-preview ") + sh.name + (randomBench ? " [RANDOM]" : " [BALANCED]"), cfg, r);
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (runH1Only) {
        for (uint32_t seq : {32768U, 8192U}) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = seq * 4U;
            cfg.headsLocal = 1U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 256U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = seq;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.blockDim = aiCoreCnt;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10, randomBench);
            PrintBenchSummary(
                (seq == 32768U)
                    ? (randomBench ? "MAGI-2-preview (seq=32K, hp=4, H=1, RANDOM): Routed [128K, 256] + Shared [2, 32K, 3072]"
                                   : "MAGI-2-preview (seq=32K, hp=4, H=1): Routed [128K, 256] + Shared [2, 32K, 3072] (S=2, SwiGLU7)")
                    : (randomBench ? "MAGI-2-preview (seq=8K, hp=4, H=1, RANDOM): Routed [32K, 256] + Shared [2, 8K, 3072]"
                                   : "MAGI-2-preview (seq=8K, hp=4, H=1): Routed [32K, 256] + Shared [2, 8K, 3072] (S=2, SwiGLU7)"),
                cfg, r);
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (runSeq32k) {
        for (uint32_t hp : {4U, 12U}) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = 32768U * hp;
            cfg.headsLocal = 1U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 256U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = 32768U;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.blockDim = aiCoreCnt;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10);
            PrintBenchSummary(
                (hp == 4U)
                    ? "MAGI-2-preview (seq=32K, hp=4): Routed [128K, 256] + Shared [2, 32K, 3072] (S=2, SwiGLU7)"
                    : "MAGI-2-preview (seq=32K, hp=12): Routed [384K, 256] + Shared [2, 32K, 3072] (S=2, SwiGLU7)",
                cfg, r);
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (runProfile) {
        for (uint32_t mode : {100U, 105U, 106U, 107U}) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = 121010U;
            cfg.headsLocal = 3U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 768U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = 30253U;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.uRows = mode;
            cfg.blockDim = aiCoreCnt;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 5, randomBench);
            const char* lbl = (mode == 100U) ? "[PROFILE 540p SP4 H=3 FULL]"
                                             : (mode == 105U ? "[PROFILE 540p SP4 H=3 EarlyUnp-OFF]"
                                                             : (mode == 106U ? "[PROFILE 540p SP4 H=3 Stage2 CUBE-ONLY]"
                                                                             : "[PROFILE 540p SP4 H=3 Stage2 VEC-ONLY]"));
            PrintBenchSummary(lbl, cfg, r);
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    if (diagRoofline) {
        for (uint32_t mode : {2U, 3U}) {
            MhMoeFfnConfig cfg;
            cfg.numTokens = 98304U;
            cfg.headsLocal = 1U;
            cfg.headDim = 256U;
            cfg.numRoutedExperts = 256U;
            cfg.topK = 6U;
            cfg.expertInterDim = 1280U;
            cfg.activation = ActivationType::SWIGLU7;
            cfg.numSharedExperts = 2U;
            cfg.sharedInterDim = 1280U;
            cfg.sharedNumTokens = 8192U;
            cfg.sharedHiddenDim = 3072U;
            cfg.tileM = 256U;
            cfg.tileN = 256U;
            cfg.blockDim = aiCoreCnt;
            cfg.uRows = mode;
            const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 2, 5);
            PrintBenchSummary(mode == 2U ? "[DIAG CUBE-ONLY Stage2] MAGI-2 Routed 96Kx256 + Shared 8Kx3072 (SwiGLU7)"
                                         : "[DIAG VEC-ONLY Stage2] MAGI-2 Routed 96Kx256 + Shared 8Kx3072 (SwiGLU7)",
                              cfg, r);
        }
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }

    // -------------------------------------------------------------------------
    // 1. Hardware Accuracy Verification (MAGI-2-preview: Routed D=256 k=6 I=1280 + Unsplit Shared H=3072 S=2 SI=1280)
    // -------------------------------------------------------------------------
    if (!skipAcc) {
        std::cerr << "[RUN ACC 1/4] accCfg3 (1024x256, E=32 RANDOM, shM=1024 full-overlap)...\n" << std::flush;
        MhMoeFfnConfig accCfg3;
        accCfg3.numTokens = 1024U;
        accCfg3.headsLocal = 1U;
        accCfg3.headDim = 256U;
        accCfg3.numRoutedExperts = 32U;
        accCfg3.topK = 6U;
        accCfg3.expertInterDim = 512U;
        accCfg3.activation = ActivationType::SWIGLU7;
        accCfg3.numSharedExperts = 2U;
        accCfg3.sharedInterDim = 256U;
        accCfg3.sharedNumTokens = 1024U;
        accCfg3.sharedHiddenDim = 512U;
        accCfg3.tileM = 256U;
        accCfg3.tileN = 256U;
        accCfg3.blockDim = 1U;
        const auto res3 = RunCaseOnNpu(accCfg3, stream, fftsAddr, true, 1, 2, true);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC FULL-OVERLAP] SwiGLU7 (routed 1024x256 + shared 1024x512, S=2): routed_y cos="
                  << res3.cosVsQuantRef << ", relL2=" << res3.relL2VsQuantRef << ", maxAbsDiff=" << res3.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res3.medianMs << " ms" << std::endl;

        std::cerr << "[RUN ACC 2/4] accCfg2 (256x256, E=32 RANDOM odd-rows, shM=16)...\n" << std::flush;
        MhMoeFfnConfig accCfg2;
        accCfg2.numTokens = 256U;
        accCfg2.headsLocal = 1U;
        accCfg2.headDim = 256U;
        accCfg2.numRoutedExperts = 32U;
        accCfg2.topK = 6U;
        accCfg2.expertInterDim = 1280U;
        accCfg2.activation = ActivationType::SWIGLU7;
        accCfg2.numSharedExperts = 2U;
        accCfg2.sharedInterDim = 1280U;
        accCfg2.sharedNumTokens = 16U;
        accCfg2.sharedHiddenDim = 3072U;
        accCfg2.tileM = 256U;
        accCfg2.tileN = 256U;
        accCfg2.blockDim = aiCoreCnt;
        const auto res2 = RunCaseOnNpu(accCfg2, stream, fftsAddr, true, 1, 2, true);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC RANDOM E=32] SwiGLU7 (routed 256x256 + shared 16x3072, S=2): routed_y cos="
                  << res2.cosVsQuantRef << ", relL2=" << res2.relL2VsQuantRef << ", maxAbsDiff=" << res2.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res2.medianMs << " ms" << std::endl;

        std::cerr << "[RUN ACC 3/4] accCfg4 (1024x256, E=8, I=1280, shM=512, blockDim=2 FULL Wave-Pair+Interleave+SharedUB)...\n"
                  << std::flush;
        MhMoeFfnConfig accCfg4;
        accCfg4.numTokens = 1024U;
        accCfg4.headsLocal = 1U;
        accCfg4.headDim = 256U;
        accCfg4.numRoutedExperts = 8U;
        accCfg4.topK = 6U;
        accCfg4.expertInterDim = 1280U;
        accCfg4.activation = ActivationType::SWIGLU7;
        accCfg4.numSharedExperts = 2U;
        accCfg4.sharedInterDim = 256U;
        accCfg4.sharedNumTokens = 512U;
        accCfg4.sharedHiddenDim = 512U;
        accCfg4.tileM = 256U;
        accCfg4.tileN = 256U;
        accCfg4.blockDim = 2U;
        const auto res4 = RunCaseOnNpu(accCfg4, stream, fftsAddr, true, 1, 2, true);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC WAVE-PAIR] SwiGLU7 (routed 1024x256 I=1280 + shared 512x512, S=2): routed_y cos="
                  << res4.cosVsQuantRef << ", relL2=" << res4.relL2VsQuantRef << ", maxAbsDiff=" << res4.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res4.medianMs << " ms" << std::endl;

        std::cerr << "[RUN ACC 4/6] accCfg (96x256, E=16, shM=8)...\n" << std::flush;
        MhMoeFfnConfig accCfg;
        accCfg.numTokens = 96U;
        accCfg.headsLocal = 1U;
        accCfg.headDim = 256U;
        accCfg.numRoutedExperts = 16U;
        accCfg.topK = 6U;
        accCfg.expertInterDim = 1280U;
        accCfg.activation = ActivationType::SWIGLU7;
        accCfg.numSharedExperts = 2U;
        accCfg.sharedInterDim = 1280U;
        accCfg.sharedNumTokens = 8U;
        accCfg.sharedHiddenDim = 3072U;
        accCfg.tileM = 256U;
        accCfg.tileN = 256U;
        accCfg.blockDim = aiCoreCnt;
        const auto res = RunCaseOnNpu(accCfg, stream, fftsAddr, true, 1, 3);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC] MAGI-2-preview SwiGLU7 (routed 96x256 + shared 8x3072, S=2): routed_y cos="
                  << res.cosVsQuantRef << ", relL2=" << res.relL2VsQuantRef << ", maxAbsDiff=" << res.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res.medianMs << " ms" << std::endl;

        std::cerr << "[RUN ACC 5/6] accCfg5 (H=3, 3x128=384x256, E=768 RANDOM per-head, odd shM=301, 32-AIC)...\n"
                  << std::flush;
        MhMoeFfnConfig accCfg5;
        accCfg5.numTokens = 128U;
        accCfg5.headsLocal = 3U;
        accCfg5.headDim = 256U;
        accCfg5.numRoutedExperts = 768U;
        accCfg5.topK = 6U;
        accCfg5.expertInterDim = 1280U;
        accCfg5.activation = ActivationType::SWIGLU7;
        accCfg5.numSharedExperts = 2U;
        accCfg5.sharedInterDim = 1280U;
        accCfg5.sharedNumTokens = 301U;  // odd 256+45 -> tests 32+13 split & sIdx=1 scale offset!
        accCfg5.sharedHiddenDim = 3072U;
        accCfg5.tileM = 256U;
        accCfg5.tileN = 256U;
        accCfg5.blockDim = aiCoreCnt;
        const auto res5 = RunCaseOnNpu(accCfg5, stream, fftsAddr, true, 1, 2, true);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC H=3 E=768 ODD-SHM] SwiGLU7 (routed 3x128x256 E=768 + shared 301x3072, S=2): routed_y cos="
                  << res5.cosVsQuantRef << ", relL2=" << res5.relL2VsQuantRef << ", maxAbsDiff=" << res5.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res5.medianMs << " ms" << std::endl;

        std::cerr << "[RUN ACC 6/6] accCfg6 (H=3, 3x128=384x256, E=24 Wave-Pair RANDOM per-head, odd shM=301, 2-AIC)...\n"
                  << std::flush;
        MhMoeFfnConfig accCfg6;
        accCfg6.numTokens = 128U;
        accCfg6.headsLocal = 3U;
        accCfg6.headDim = 256U;
        accCfg6.numRoutedExperts = 24U;
        accCfg6.topK = 6U;
        accCfg6.expertInterDim = 1280U;
        accCfg6.activation = ActivationType::SWIGLU7;
        accCfg6.numSharedExperts = 2U;
        accCfg6.sharedInterDim = 256U;
        accCfg6.sharedNumTokens = 301U;
        accCfg6.sharedHiddenDim = 512U;
        accCfg6.tileM = 256U;
        accCfg6.tileN = 256U;
        accCfg6.blockDim = 2U;
        const auto res6 = RunCaseOnNpu(accCfg6, stream, fftsAddr, true, 1, 2, true);
        std::cout << std::fixed << std::setprecision(6)
                  << "[NPU ACC H=3 WAVE-PAIR] SwiGLU7 (routed 3x128x256 E=24 + shared 301x512, S=2): routed_y cos="
                  << res6.cosVsQuantRef << ", relL2=" << res6.relL2VsQuantRef << ", maxAbsDiff=" << res6.maxAbsDiff
                  << ", median=" << std::setprecision(3) << res6.medianMs << " ms" << std::endl;
    }
    if (accOnly) {
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(deviceId));
        ACL_CHECK(aclFinalize());
        return 0;
    }
    std::cout << "\n";

    // -------------------------------------------------------------------------
    // 2. Real Hardware MFU Benchmark: MAGI-2-preview (entry seq = 8K)
    //    Shared experts: unsplit [8K, 3072], S=2, SI=1280 (8-bit MXFP8, pre-quantized)
    //    Routed experts: full HP-gathered seq [96K, 256] (hp=12), E=256, topK=6, I=1280 (4-bit MXFP4)
    // -------------------------------------------------------------------------
    {
        MhMoeFfnConfig cfg;
        cfg.numTokens = 98304U;
        cfg.headsLocal = 1U;
        cfg.headDim = 256U;
        cfg.numRoutedExperts = 256U;
        cfg.topK = 6U;
        cfg.expertInterDim = 1280U;
        cfg.activation = ActivationType::SWIGLU7;
        cfg.numSharedExperts = 2U;
        cfg.sharedInterDim = 1280U;
        cfg.sharedNumTokens = 8192U;
        cfg.sharedHiddenDim = 3072U;
        cfg.tileM = 256U;
        cfg.tileN = 256U;
        cfg.blockDim = aiCoreCnt;
        const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10);
        PrintBenchSummary("MAGI-2-preview (hp=12): Routed [96K, 256] + Shared [2, 8K, 3072] (S=2, SwiGLU7)", cfg, r);
    }
    {
        MhMoeFfnConfig cfg;
        cfg.numTokens = 32768U;
        cfg.headsLocal = 1U;
        cfg.headDim = 256U;
        cfg.numRoutedExperts = 256U;
        cfg.topK = 6U;
        cfg.expertInterDim = 1280U;
        cfg.activation = ActivationType::SWIGLU7;
        cfg.numSharedExperts = 2U;
        cfg.sharedInterDim = 1280U;
        cfg.sharedNumTokens = 8192U;
        cfg.sharedHiddenDim = 3072U;
        cfg.tileM = 256U;
        cfg.tileN = 256U;
        cfg.blockDim = aiCoreCnt;
        const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10);
        PrintBenchSummary("MAGI-2-preview (hp=4 单头): Routed [32K, 256] + Shared [2, 8K, 3072] (S=2, SwiGLU7)", cfg, r);
    }
    {
        MhMoeFfnConfig cfg;
        cfg.numTokens = 98304U;
        cfg.headsLocal = 1U;
        cfg.headDim = 256U;
        cfg.numRoutedExperts = 256U;
        cfg.topK = 6U;
        cfg.expertInterDim = 1280U;
        cfg.activation = ActivationType::SWIGLU7;
        cfg.numSharedExperts = 0U;
        cfg.sharedInterDim = 1280U;
        cfg.tileM = 256U;
        cfg.tileN = 256U;
        cfg.blockDim = aiCoreCnt;
        const auto r = RunCaseOnNpu(cfg, stream, fftsAddr, false, 3, 10);
        PrintBenchSummary("MAGI-2-preview 仅路由对照: Routed [96K, 256] (S=0, SwiGLU7)", cfg, r);
    }

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(deviceId));
    ACL_CHECK(aclFinalize());
    return 0;
}
