// SPDX-License-Identifier: Apache-2.0
// Per-model modular TPC kernel library entry points.
// Build each model family's shared library with one of:
//   -DG2E_TPC_MOD_QWEN35   (Qwen3.8-27B / Qwen3.5 + DSpeed + DSpine)
//   -DG2E_TPC_MOD_QWEN4    (Qwen4-35B-A3B-FP8 + Qwen3.8-Flash-Next)
//   -DG2E_TPC_MOD_INKLING  (Inkling-2-Mini + DSpark + Vision)
//   -DG2E_TPC_MOD_H3       (MiniMax-H3 Video/Image + Qwen-Image-2.1)
//   -DG2E_TPC_MOD_MISTRAL5 (Mistral 5 / NemoChonk-Nano-95B-A7B MXFP4)
// so editing or relinking one model's TPC kernels never changes another model's .so or Synapse recipe cache.

#include <cstring>

// Base ops shared across all models (src/ops.cpp)
#include "add_rmsnorm_quant_bf16_gaudi2.hpp"
#include "row_quant_f8_gaudi2.hpp"
#include "silu_mul_quant_bf16_gaudi2.hpp"

#if defined(G2E_TPC_MOD_QWEN35)
#include "gated_norm_quant_bf16_gaudi2.hpp"
#include "gdn_packed_decode_f32_gaudi2.hpp"
#include "gdn_prefill_shared_gaudi2.hpp"
#include "gdn_spec_prep_bf16_gaudi2.hpp"
#include "gdn_tree_f32_gaudi2.hpp"
#include "masked_softmax_bf16_gaudi2.hpp"
#include "silu_and_mul_bf16_gaudi2.hpp"
#include "spec_conv_bf16_gaudi2.hpp"
#elif defined(G2E_TPC_MOD_QWEN4_MOE) || defined(G2E_TPC_MOD_QWEN4_EXP)
#include "gdn_packed_decode_f32_gaudi2.hpp"
#include "gdn_prefill_shared_gaudi2.hpp"
#include "q4e_gaudi2.hpp"
#include "spec_conv_bf16_gaudi2.hpp"
#elif defined(G2E_TPC_MOD_INKLING)
#include "inkling_gaudi2.hpp"
#elif defined(G2E_TPC_MOD_H3)
#include "h3_adaln_bf16_gaudi2.hpp"
#elif defined(G2E_TPC_MOD_MISTRAL5)
#include "m5_gaudi2.hpp"
#else
#error "Define one of G2E_TPC_MOD_QWEN35, G2E_TPC_MOD_QWEN4_*, G2E_TPC_MOD_INKLING, G2E_TPC_MOD_H3, G2E_TPC_MOD_MISTRAL5"
#endif

namespace {

using GetNameFn = void (*)(char[tpc_lib_api::MAX_NODE_NAME]);
using InstantiateFn = tpc_lib_api::GlueCodeReturn (*)(
    tpc_lib_api::HabanaKernelParams*, tpc_lib_api::HabanaKernelInstantiation*);

struct KernelEntry {
    GetNameFn get_name;
    InstantiateFn instantiate;
};

template <class K>
void static_name(char dst[tpc_lib_api::MAX_NODE_NAME]) {
    std::strcpy(dst, K::name);
}

#if defined(G2E_TPC_MOD_QWEN35) || defined(G2E_TPC_MOD_QWEN4_MOE) || defined(G2E_TPC_MOD_QWEN4_EXP)
template <class K>
void call_name(char dst[tpc_lib_api::MAX_NODE_NAME]) {
    K{}.GetKernelName(dst);
}
#endif

template <class K>
tpc_lib_api::GlueCodeReturn run_kernel(
    tpc_lib_api::HabanaKernelParams* p, tpc_lib_api::HabanaKernelInstantiation* i) {
    return K{}.GetGcDefinitions(p, i);
}

#define K_STATIC(T) {static_name<T>, run_kernel<T>}
#define K_CALL(T)   {call_name<T>, run_kernel<T>}

constexpr KernelEntry kKernels[] = {
    // Shared base ops (ops.cpp)
    K_STATIC(AddRmsNormQuantBf16Gaudi2),
    K_STATIC(SiluMulQuantBf16Gaudi2),
    K_STATIC(SiluMulQuantDqBf16Gaudi2),
    K_STATIC(Q4eRowQuantF8Gaudi2),

#if defined(G2E_TPC_MOD_QWEN35)
    K_CALL(GdnPackedDecodeF32Gaudi2),
    K_STATIC(SiluAndMulBf16Gaudi2),
    K_STATIC(SpecConvBf16Gaudi2),
    K_STATIC(GatedNormQuantBf16Gaudi2),
    K_STATIC(RowQuantBf16Gaudi2),
    K_STATIC(MaskedSoftmaxBf16Gaudi2),
    K_STATIC(MaskedSoftmaxBf16mGaudi2),
    K_STATIC(MaskedSoftmaxF16Gaudi2),
    K_STATIC(MaskedSoftmaxBf16F8Gaudi2),
    K_STATIC(AttnQkvPrepBf16Gaudi2),
    K_STATIC(AttnQkvPrepF8Gaudi2),
    K_STATIC(GdnPrefillDecayPrepBf16Gaudi2),
    K_STATIC(GdnSpecPrepBf16Gaudi2),
    K_STATIC(GdnSpecPrepBatchBf16Gaudi2),
    K_STATIC(GdnMtpWyoF32Gaudi2),
    K_STATIC(GdnMtpWyo8F32Gaudi2),
    K_STATIC(GdnMtpWyodF32Gaudi2),
    K_STATIC(GdnMtpWyod8F32Gaudi2),
    K_STATIC(GdnStateCommitF32Gaudi2),
    K_STATIC(RowSoftmaxStatsF32Gaudi2),
    K_STATIC(RowSoftmaxStatsCmaxF32Gaudi2),
    K_STATIC(GdnPrefillConvPrepBf16Gaudi2),
    K_STATIC(GdnPrefillGateQuantBf16Gaudi2),
    K_STATIC(DSpineBridgeNormBf16Gaudi2),
    K_STATIC(DSpineBridgeCodesBf16Gaudi2),
    K_STATIC(DSpineBridgeGateBf16Gaudi2),
    K_STATIC(DSpineBridgePostBf16Gaudi2),
    K_STATIC(DSpineQkvPrepBf16Gaudi2),
    K_STATIC(Q35Topk64StatsF32Gaudi2),
    K_STATIC(DSpeedAttnSmBf16Gaudi2),
    K_STATIC(DSpeedAttnMergeQ8Bf16Gaudi2),
    K_STATIC(DSpeedBridgeGateBf16Gaudi2),
    K_STATIC(DSpeedBridgePostQ8Bf16Gaudi2),
    K_STATIC(GdnTreeConvPrepBf16Gaudi2),
    K_STATIC(GdnTreeVerifyF32Gaudi2),
    K_STATIC(GdnTreeWyodF32Gaudi2),
    K_STATIC(GdnTreeCommitF32Gaudi2),
#elif defined(G2E_TPC_MOD_QWEN4_MOE) || defined(G2E_TPC_MOD_QWEN4_EXP)
    K_CALL(GdnPackedDecodeF32Gaudi2),
    K_STATIC(SpecConvBf16Gaudi2),
    K_STATIC(AttnQkvPrepBf16Gaudi2),
    K_STATIC(AttnQkvPrepF8Gaudi2),
    K_STATIC(GdnPrefillDecayPrepBf16Gaudi2),
    K_STATIC(Q4eHcNormBf16Gaudi2),
    K_STATIC(Q4eHcMixBf16Gaudi2),
    K_STATIC(Q4eHcInjectBf16Gaudi2),
    K_STATIC(Q4ePleGateBf16Gaudi2),
    K_STATIC(Q4ePleConvBf16Gaudi2),
    K_STATIC(Q4eGdnNormSigBf16Gaudi2),
    K_STATIC(Q4eRoute512Gaudi2),
    K_STATIC(Q4eMoeUpNvf4Gaudi2),
    K_STATIC(Q4eMoeDnNvf4Gaudi2),
    K_STATIC(Q4eMoeCombineHcBf16Gaudi2),
    K_STATIC(Q4eQsaIdxPrepBf16Gaudi2),
    K_STATIC(Q4eQsaScoreGaudi2),
    K_STATIC(Q4eQsaGatherKvBf16Gaudi2),
    K_STATIC(Q4eQsaMaskBf16Gaudi2),
    K_STATIC(Q4eKvCommitBf16Gaudi2),
    K_STATIC(Q4eHcMeanBf16Gaudi2),
    K_STATIC(Q4eGdnDecayInv64Bf16Gaudi2),
    K_STATIC(Q4eGdnDeltaSubBf16Gaudi2),
    K_STATIC(Q4eGdnStateUpdF32Bf16Gaudi2),
    K_STATIC(Q4eGdnBaPrepF32Gaudi2),
    K_STATIC(Q4eGdnConvQkvzBf16Gaudi2),
    K_STATIC(Q4eGdnNormSigQ8Gaudi2),
    K_STATIC(Q4eQsaBscToMaskBf16Gaudi2),
    K_STATIC(Q4eHcMixQ8Bf16Gaudi2),
    K_STATIC(Q4eHcSiluQtrBf16Gaudi2),
    K_STATIC(Q4eQsaGateQ8Gaudi2),
    K_STATIC(Q4eGdnConvQkvzF8sBf16Gaudi2),
    K_STATIC(Q4eGdnNormSigQ8F8sGaudi2),
    K_STATIC(Q4eHcInjectF8sBf16Gaudi2),
    K_STATIC(Q4eHcInjV8Bf16Gaudi2),
    K_STATIC(Q4eQsaRowThrGaudi2),
    K_STATIC(Q4eQsaTileSelectGaudi2),
    K_STATIC(Q4eQsaTileMaskBf16Gaudi2),
    K_STATIC(Q4eQsaTileGatherKvBf16Gaudi2),
    K_STATIC(Q4eHcInjectNormBf16Gaudi2),
    K_STATIC(Q4eHcSiluQtrF8sQ8Bf16Gaudi2),
    K_STATIC(Q4eHcMixQ8F8sBf16Gaudi2),
#if defined(G2E_TPC_MOD_QWEN4_MOE)
    K_STATIC(Q4mHcInjectNormQ8Bf16Gaudi2),
    K_STATIC(Q4mGdnWidenVbBf16Gaudi2),
    K_STATIC(Q4mGdnStateUpdBf16Gaudi2),
    K_STATIC(Q4mQsaScoreBf16Gaudi2),
    K_STATIC(Q4mQsaScoreTilemaxBf16Gaudi2),
    K_STATIC(Q4mGdnDecayX16Bf16Gaudi2),
    K_STATIC(Q4mHcInjectNormF8sQ8Bf16Gaudi2),
#endif
#elif defined(G2E_TPC_MOD_INKLING)
    K_STATIC(InkConvBf16Gaudi2),
    K_STATIC(InkConvDynBf16Gaudi2),
    K_STATIC(InkQprepBf16Gaudi2),
    K_STATIC(InkQprepTauBf16Gaudi2),
    K_STATIC(InkKvCommitBf16Gaudi2),
    K_STATIC(InkMixGaudi2),
    K_STATIC(InkMixF32pGaudi2),
    K_STATIC(InkRouteGaudi2),
    K_STATIC(InkMgGaudi2),
    K_STATIC(InkMgOutGaudi2),
    K_STATIC(InkMgOutLutGaudi2),
    K_STATIC(InkAttnSm16Gaudi2),
    K_STATIC(InkAttnSm16fGaudi2),
    K_STATIC(InkNvf4DeqBf16Gaudi2),
    K_STATIC(InkMxfp8DeqBf16Gaudi2),
#elif defined(G2E_TPC_MOD_H3)
    K_STATIC(H3AdalnRmsNormQuantBf16Gaudi2),
    K_STATIC(H3GateAdalnRmsNormQuantBf16Gaudi2),
    K_STATIC(H3GateResidualBf16Gaudi2),
    K_STATIC(H3QkNormRopeBf16Gaudi2),
    K_STATIC(H3MaxFreeExpBf16Gaudi2),
    K_STATIC(H3FastSoftmaxFp8Gaudi2),
    K_STATIC(H3SiluMulQuantDualBf16Gaudi2),
    K_STATIC(H3VvaeQkNormRopeBf16Gaudi2),
    K_STATIC(H3VvaeScaleAddNormQuantBf16Gaudi2),
    K_STATIC(H3VvaeRmsNormQuantBf16Gaudi2),
    K_STATIC(H3RowQuantBf16Gaudi2),
    K_STATIC(H3VvaeBiasSiluMulQuantDqBf16Gaudi2),
    K_STATIC(H3QkNormRopePrepBf16Gaudi2),
    K_STATIC(H3QuantV256Bf16Gaudi2),
#elif defined(G2E_TPC_MOD_MISTRAL5)
    K_STATIC(M5WideReadNormGaudi2),
    K_STATIC(M5WideWriteGaudi2),
    K_STATIC(M5ClampedRelu2Gaudi2),
    K_STATIC(M5Route512Gaudi2),
    K_STATIC(M5MoeUpMxfp4Gaudi2),
    K_STATIC(M5MoeDnMxfp4Gaudi2),
    K_STATIC(M5MoeCombineNormGaudi2),
    K_STATIC(M5Mxfp4DeqBf16Gaudi2),
    K_STATIC(M5GdpConvSiluGaudi2),
    K_STATIC(M5GdpRecurF32Gaudi2),
    K_STATIC(M5GdpOnormGaudi2),
    K_STATIC(M5LayernormGaudi2),
    K_STATIC(M5KvCommitGaudi2),
    K_STATIC(M5IdxScoreGaudi2),
    K_STATIC(M5MqaGatherKvGaudi2),
    K_STATIC(M5MqaMaskGaudi2),
    K_STATIC(M5MqaSparseMaskGaudi2),
    K_STATIC(M5RowQuantF8Gaudi2),
    K_STATIC(M5WideReadNormF8Gaudi2),
    K_STATIC(M5ClampedRelu2F8Gaudi2),
    K_STATIC(M5GdpChunk16PrepGaudi2),
    K_STATIC(M5GdpChunk16WyGaudi2),
#endif
};

#undef K_STATIC
#undef K_CALL

constexpr uint32_t kKernelCount = sizeof(kKernels) / sizeof(kKernels[0]);

}  // namespace

extern "C" {

tpc_lib_api::GlueCodeReturn GetKernelGuids(
    tpc_lib_api::DeviceId deviceId,
    uint32_t* kernelCount,
    tpc_lib_api::GuidInfo* guids)
{
    if (kernelCount == nullptr) return tpc_lib_api::GLUE_FAILED;
    if (deviceId != tpc_lib_api::DEVICE_ID_GAUDI2) {
        *kernelCount = 0;
        return tpc_lib_api::GLUE_SUCCESS;
    }
    const uint32_t capacity = *kernelCount;
    *kernelCount = kKernelCount;
    if (guids == nullptr || capacity == 0) return tpc_lib_api::GLUE_SUCCESS;
    if (capacity < kKernelCount) return tpc_lib_api::GLUE_FAILED;
    std::memset(guids, 0, kKernelCount * sizeof(tpc_lib_api::GuidInfo));
    for (uint32_t i = 0; i < kKernelCount; ++i) {
        kKernels[i].get_name(guids[i].name);
    }
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(
    tpc_lib_api::HabanaKernelParams* params,
    tpc_lib_api::HabanaKernelInstantiation* instance)
{
    if (!params || !instance) return tpc_lib_api::GLUE_FAILED;
    char kernelName[tpc_lib_api::MAX_NODE_NAME];
    for (uint32_t i = 0; i < kKernelCount; ++i) {
        kKernels[i].get_name(kernelName);
        if (std::strcmp(params->guid.name, kernelName) == 0) {
            return kKernels[i].instantiate(params, instance);
        }
    }
    return tpc_lib_api::GLUE_NODE_NOT_FOUND;
}

tpc_lib_api::GlueCodeReturn GetShapeInference(
    tpc_lib_api::DeviceId,
    tpc_lib_api::ShapeInferenceParams*,
    tpc_lib_api::ShapeInferenceOutput*)
{
    return tpc_lib_api::GLUE_SUCCESS;
}

}  // extern "C"
