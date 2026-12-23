# MH-MoE FFN CV Fused Operator (AscendC / Ascend 950)

AscendC `__mix__(1, 2)` CV-fused implementation of the MH-MoE expert FFN pipeline (`InitRouting + Routed FFN + Shared FFN + Unpermute`), following **Scheme 1 (activation written back to HBM/L2)** from the MH-MoE FFN CV modeling spec:

- **Routed Experts (4-bit MXFP4)**: `fp4x2_e2m1_t` + group-32 `fp8_e8m0_t` scales for `GMM1`, `GELU`/`SwiGLU + MXFP4 ActQ` (written back to HBM/L2 `slotB`), and `GMM2`.
- **Shared Experts (8-bit MXFP8)**: `fp8_e4m3fn_t` + group-32 `fp8_e8m0_t` scales for `Shared GMM1` (overlapped with `InitRouting`), `Shared ActQ` (gap-filled in AIV during routed `GMM2`), and `Shared GMM2` (overlapped with `Unpermute`).
- **CV Pipeline**:
  - Stage 1: AIV `Shared Input Quant (MXFP8)` → AIC `Shared GMM1 (MXFP8)` overlapped with AIV `InitRouting (MXFP4)`.
  - Stage 2: Per-wave AIC `Routed GMM1 (MXFP4)` column slices (`w = 256`) → `slotA` → Dual AIV `ActQ (GELU/SwiGLU + MXFP4)` writeback to HBM/L2 `slotB` → AIC `Routed GMM2 (MXFP4)` N-tiles (`w = 256`), with AIV gap-filling `Shared ActQ (MXFP8)` chunks.
  - Stage 3: AIC `Shared GMM2 (MXFP8)` overlapped with AIV `Unpermute` (FP32 weighted combine) → final shared residual add to `y[mTotal, D]` (BF16).

## Standalone Build (Ascend 950 / CANN 9.2.1)

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S experiments/mhmoe_ffn -B build/mhmoe_ffn \
    -DASCEND_HOME_PATH=/usr/local/Ascend/cann \
    -DCATLASS_ROOT=$PWD/third-party/catlass
cmake --build build/mhmoe_ffn -j
./build/mhmoe_ffn/mhmoe_ffn_cpu_tests
```

## DeepEP Integrated Build (with PyTorch / torch_npu)

Enable `-DDEEPEP_BUILD_MHMOE_FFN=ON` (and `-DMHMOE_FFN_BUILD_TORCH=ON`) from the root `CMakeLists.txt`.
