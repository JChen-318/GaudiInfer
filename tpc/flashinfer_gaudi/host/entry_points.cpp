// SPDX-License-Identifier: Apache-2.0
// Kernel database of the GaudiInfer TPC library: the GUIDs the engine launches and their glue.
#include <cstring>

#include "add_rmsnorm_quant_bf16_gaudi2.hpp"
#include "gated_norm_quant_bf16_gaudi2.hpp"
#include "gdn_packed_decode_f32_gaudi2.hpp"
#include "gdn_prefill_shared_gaudi2.hpp"
#include "gdn_spec_prep_bf16_gaudi2.hpp"
#include "gdn_tree_f32_gaudi2.hpp"
#include "h3_adaln_bf16_gaudi2.hpp"
#include "inkling_gaudi2.hpp"
#include "masked_softmax_bf16_gaudi2.hpp"
#include "q4e_gaudi2.hpp"
#include "row_quant_f8_gaudi2.hpp"
#include "silu_and_mul_bf16_gaudi2.hpp"
#include "silu_mul_quant_bf16_gaudi2.hpp"
#include "spec_conv_bf16_gaudi2.hpp"

namespace {
template <class K>
tpc_lib_api::GlueCodeReturn glue(tpc_lib_api::HabanaKernelParams* params, tpc_lib_api::HabanaKernelInstantiation* instance)
{
    return K{}.GetGcDefinitions(params, instance);
}
template <class K>
void static_name(char* out) { std::strcpy(out, K::name); }
template <class K>
void call_name(char* out) { K{}.GetKernelName(out); }

struct Entry {
    void (*name)(char*);
    tpc_lib_api::GlueCodeReturn (*glue)(tpc_lib_api::HabanaKernelParams*, tpc_lib_api::HabanaKernelInstantiation*);
};

constexpr Entry kKernels[] = {
    {&static_name<AddRmsNormQuantBf16Gaudi2>, &glue<AddRmsNormQuantBf16Gaudi2>},
    {&static_name<AttnQkvPrepBf16Gaudi2>, &glue<AttnQkvPrepBf16Gaudi2>},
    {&static_name<AttnQkvPrepF8Gaudi2>, &glue<AttnQkvPrepF8Gaudi2>},
    {&static_name<Q4eGdnBaPrepF32Gaudi2>, &glue<Q4eGdnBaPrepF32Gaudi2>},
    {&static_name<Q4eGdnConvQkvzBf16Gaudi2>, &glue<Q4eGdnConvQkvzBf16Gaudi2>},
    {&static_name<Q4eGdnConvQkvzF8sBf16Gaudi2>, &glue<Q4eGdnConvQkvzF8sBf16Gaudi2>},
    {&static_name<Q4eGdnDecayInv64Bf16Gaudi2>, &glue<Q4eGdnDecayInv64Bf16Gaudi2>},
    {&static_name<Q4eGdnDeltaSubBf16Gaudi2>, &glue<Q4eGdnDeltaSubBf16Gaudi2>},
    {&static_name<Q4eGdnNormSigBf16Gaudi2>, &glue<Q4eGdnNormSigBf16Gaudi2>},
    {&static_name<Q4eGdnNormSigQ8F8sGaudi2>, &glue<Q4eGdnNormSigQ8F8sGaudi2>},
    {&static_name<Q4eGdnNormSigQ8Gaudi2>, &glue<Q4eGdnNormSigQ8Gaudi2>},
    {&static_name<Q4eGdnStateUpdF32Bf16Gaudi2>, &glue<Q4eGdnStateUpdF32Bf16Gaudi2>},
    {&static_name<Q4eHcInjV8Bf16Gaudi2>, &glue<Q4eHcInjV8Bf16Gaudi2>},
    {&static_name<Q4eHcInjectBf16Gaudi2>, &glue<Q4eHcInjectBf16Gaudi2>},
    {&static_name<Q4eHcInjectF8sBf16Gaudi2>, &glue<Q4eHcInjectF8sBf16Gaudi2>},
    {&static_name<Q4eHcInjectNormBf16Gaudi2>, &glue<Q4eHcInjectNormBf16Gaudi2>},
    {&static_name<Q4eHcMeanBf16Gaudi2>, &glue<Q4eHcMeanBf16Gaudi2>},
    {&static_name<Q4eHcMixBf16Gaudi2>, &glue<Q4eHcMixBf16Gaudi2>},
    {&static_name<Q4eHcMixQ8Bf16Gaudi2>, &glue<Q4eHcMixQ8Bf16Gaudi2>},
    {&static_name<Q4eHcMixQ8F8sBf16Gaudi2>, &glue<Q4eHcMixQ8F8sBf16Gaudi2>},
    {&static_name<Q4eHcNormBf16Gaudi2>, &glue<Q4eHcNormBf16Gaudi2>},
    {&static_name<Q4eHcSiluQtrBf16Gaudi2>, &glue<Q4eHcSiluQtrBf16Gaudi2>},
    {&static_name<Q4eHcSiluQtrF8sQ8Bf16Gaudi2>, &glue<Q4eHcSiluQtrF8sQ8Bf16Gaudi2>},
    {&static_name<Q4eKvCommitBf16Gaudi2>, &glue<Q4eKvCommitBf16Gaudi2>},
    {&static_name<Q4eMoeCombineHcBf16Gaudi2>, &glue<Q4eMoeCombineHcBf16Gaudi2>},
    {&static_name<Q4eMoeDnNvf4Gaudi2>, &glue<Q4eMoeDnNvf4Gaudi2>},
    {&static_name<Q4eMoeUpNvf4Gaudi2>, &glue<Q4eMoeUpNvf4Gaudi2>},
    {&static_name<Q4ePleConvBf16Gaudi2>, &glue<Q4ePleConvBf16Gaudi2>},
    {&static_name<Q4ePleGateBf16Gaudi2>, &glue<Q4ePleGateBf16Gaudi2>},
    {&static_name<Q4eQsaBscToMaskBf16Gaudi2>, &glue<Q4eQsaBscToMaskBf16Gaudi2>},
    {&static_name<Q4eQsaGateQ8Gaudi2>, &glue<Q4eQsaGateQ8Gaudi2>},
    {&static_name<Q4eQsaGatherKvBf16Gaudi2>, &glue<Q4eQsaGatherKvBf16Gaudi2>},
    {&static_name<Q4eQsaIdxPrepBf16Gaudi2>, &glue<Q4eQsaIdxPrepBf16Gaudi2>},
    {&static_name<Q4eQsaMaskBf16Gaudi2>, &glue<Q4eQsaMaskBf16Gaudi2>},
    {&static_name<Q4eQsaRowThrGaudi2>, &glue<Q4eQsaRowThrGaudi2>},
    {&static_name<Q4eQsaScoreGaudi2>, &glue<Q4eQsaScoreGaudi2>},
    {&static_name<Q4eQsaTileGatherKvBf16Gaudi2>, &glue<Q4eQsaTileGatherKvBf16Gaudi2>},
    {&static_name<Q4eQsaTileMaskBf16Gaudi2>, &glue<Q4eQsaTileMaskBf16Gaudi2>},
    {&static_name<Q4eQsaTileSelectGaudi2>, &glue<Q4eQsaTileSelectGaudi2>},
    {&static_name<Q4eRoute512Gaudi2>, &glue<Q4eRoute512Gaudi2>},
    {&static_name<Q4eRowQuantF8Gaudi2>, &glue<Q4eRowQuantF8Gaudi2>},
    {&static_name<Q4mGdnDecayX16Bf16Gaudi2>, &glue<Q4mGdnDecayX16Bf16Gaudi2>},
    {&static_name<Q4mGdnStateUpdBf16Gaudi2>, &glue<Q4mGdnStateUpdBf16Gaudi2>},
    {&static_name<Q4mGdnWidenVbBf16Gaudi2>, &glue<Q4mGdnWidenVbBf16Gaudi2>},
    {&static_name<Q4mHcInjectNormF8sQ8Bf16Gaudi2>, &glue<Q4mHcInjectNormF8sQ8Bf16Gaudi2>},
    {&static_name<Q4mHcInjectNormQ8Bf16Gaudi2>, &glue<Q4mHcInjectNormQ8Bf16Gaudi2>},
    {&static_name<Q4mQsaScoreBf16Gaudi2>, &glue<Q4mQsaScoreBf16Gaudi2>},
    {&static_name<Q4mQsaScoreTilemaxBf16Gaudi2>, &glue<Q4mQsaScoreTilemaxBf16Gaudi2>},
    {&static_name<DSpeedAttnMergeQ8Bf16Gaudi2>, &glue<DSpeedAttnMergeQ8Bf16Gaudi2>},
    {&static_name<DSpeedAttnSmBf16Gaudi2>, &glue<DSpeedAttnSmBf16Gaudi2>},
    {&static_name<DSpeedBridgeGateBf16Gaudi2>, &glue<DSpeedBridgeGateBf16Gaudi2>},
    {&static_name<DSpeedBridgePostQ8Bf16Gaudi2>, &glue<DSpeedBridgePostQ8Bf16Gaudi2>},
    {&static_name<DSpineBridgeCodesBf16Gaudi2>, &glue<DSpineBridgeCodesBf16Gaudi2>},
    {&static_name<DSpineBridgeGateBf16Gaudi2>, &glue<DSpineBridgeGateBf16Gaudi2>},
    {&static_name<DSpineBridgeNormBf16Gaudi2>, &glue<DSpineBridgeNormBf16Gaudi2>},
    {&static_name<DSpineBridgePostBf16Gaudi2>, &glue<DSpineBridgePostBf16Gaudi2>},
    {&static_name<DSpineQkvPrepBf16Gaudi2>, &glue<DSpineQkvPrepBf16Gaudi2>},
    {&static_name<GatedNormQuantBf16Gaudi2>, &glue<GatedNormQuantBf16Gaudi2>},
    {&call_name<GdnPackedDecodeF32Gaudi2>, &glue<GdnPackedDecodeF32Gaudi2>},
    {&static_name<GdnMtpWyo8F32Gaudi2>, &glue<GdnMtpWyo8F32Gaudi2>},
    {&static_name<GdnMtpWyoF32Gaudi2>, &glue<GdnMtpWyoF32Gaudi2>},
    {&static_name<GdnMtpWyod8F32Gaudi2>, &glue<GdnMtpWyod8F32Gaudi2>},
    {&static_name<GdnMtpWyodF32Gaudi2>, &glue<GdnMtpWyodF32Gaudi2>},
    {&static_name<GdnPrefillConvPrepBf16Gaudi2>, &glue<GdnPrefillConvPrepBf16Gaudi2>},
    {&static_name<GdnPrefillDecayPrepBf16Gaudi2>, &glue<GdnPrefillDecayPrepBf16Gaudi2>},
    {&static_name<GdnPrefillGateQuantBf16Gaudi2>, &glue<GdnPrefillGateQuantBf16Gaudi2>},
    {&static_name<GdnSpecPrepBatchBf16Gaudi2>, &glue<GdnSpecPrepBatchBf16Gaudi2>},
    {&static_name<GdnSpecPrepBf16Gaudi2>, &glue<GdnSpecPrepBf16Gaudi2>},
    {&static_name<GdnStateCommitF32Gaudi2>, &glue<GdnStateCommitF32Gaudi2>},
    {&static_name<GdnTreeCommitF32Gaudi2>, &glue<GdnTreeCommitF32Gaudi2>},
    {&static_name<GdnTreeConvPrepBf16Gaudi2>, &glue<GdnTreeConvPrepBf16Gaudi2>},
    {&static_name<GdnTreeWyodF32Gaudi2>, &glue<GdnTreeWyodF32Gaudi2>},
    {&static_name<H3AdalnRmsNormQuantBf16Gaudi2>, &glue<H3AdalnRmsNormQuantBf16Gaudi2>},
    {&static_name<H3FastSoftmaxFp8Gaudi2>, &glue<H3FastSoftmaxFp8Gaudi2>},
    {&static_name<H3GateAdalnRmsNormQuantBf16Gaudi2>, &glue<H3GateAdalnRmsNormQuantBf16Gaudi2>},
    {&static_name<H3GateResidualBf16Gaudi2>, &glue<H3GateResidualBf16Gaudi2>},
    {&static_name<H3MaxFreeExpBf16Gaudi2>, &glue<H3MaxFreeExpBf16Gaudi2>},
    {&static_name<H3QkNormRopeBf16Gaudi2>, &glue<H3QkNormRopeBf16Gaudi2>},
    {&static_name<H3QkNormRopePrepBf16Gaudi2>, &glue<H3QkNormRopePrepBf16Gaudi2>},
    {&static_name<H3QuantV256Bf16Gaudi2>, &glue<H3QuantV256Bf16Gaudi2>},
    {&static_name<H3RowQuantBf16Gaudi2>, &glue<H3RowQuantBf16Gaudi2>},
    {&static_name<H3SiluMulQuantDualBf16Gaudi2>, &glue<H3SiluMulQuantDualBf16Gaudi2>},
    {&static_name<H3VvaeBiasSiluMulQuantDqBf16Gaudi2>, &glue<H3VvaeBiasSiluMulQuantDqBf16Gaudi2>},
    {&static_name<H3VvaeQkNormRopeBf16Gaudi2>, &glue<H3VvaeQkNormRopeBf16Gaudi2>},
    {&static_name<H3VvaeRmsNormQuantBf16Gaudi2>, &glue<H3VvaeRmsNormQuantBf16Gaudi2>},
    {&static_name<H3VvaeScaleAddNormQuantBf16Gaudi2>, &glue<H3VvaeScaleAddNormQuantBf16Gaudi2>},
    {&static_name<InkAttnSm16Gaudi2>, &glue<InkAttnSm16Gaudi2>},
    {&static_name<InkAttnSm16fGaudi2>, &glue<InkAttnSm16fGaudi2>},
    {&static_name<InkConvBf16Gaudi2>, &glue<InkConvBf16Gaudi2>},
    {&static_name<InkConvDynBf16Gaudi2>, &glue<InkConvDynBf16Gaudi2>},
    {&static_name<InkKvCommitBf16Gaudi2>, &glue<InkKvCommitBf16Gaudi2>},
    {&static_name<InkMgGaudi2>, &glue<InkMgGaudi2>},
    {&static_name<InkMgOutGaudi2>, &glue<InkMgOutGaudi2>},
    {&static_name<InkMgOutLutGaudi2>, &glue<InkMgOutLutGaudi2>},
    {&static_name<InkMixF32pGaudi2>, &glue<InkMixF32pGaudi2>},
    {&static_name<InkMixGaudi2>, &glue<InkMixGaudi2>},
    {&static_name<InkMxfp8DeqBf16Gaudi2>, &glue<InkMxfp8DeqBf16Gaudi2>},
    {&static_name<InkNvf4DeqBf16Gaudi2>, &glue<InkNvf4DeqBf16Gaudi2>},
    {&static_name<InkQprepBf16Gaudi2>, &glue<InkQprepBf16Gaudi2>},
    {&static_name<InkQprepTauBf16Gaudi2>, &glue<InkQprepTauBf16Gaudi2>},
    {&static_name<InkRouteGaudi2>, &glue<InkRouteGaudi2>},
    {&static_name<MaskedSoftmaxBf16F8Gaudi2>, &glue<MaskedSoftmaxBf16F8Gaudi2>},
    {&static_name<MaskedSoftmaxBf16Gaudi2>, &glue<MaskedSoftmaxBf16Gaudi2>},
    {&static_name<MaskedSoftmaxBf16mGaudi2>, &glue<MaskedSoftmaxBf16mGaudi2>},
    {&static_name<MaskedSoftmaxF16Gaudi2>, &glue<MaskedSoftmaxF16Gaudi2>},
    {&static_name<Q35Topk64StatsF32Gaudi2>, &glue<Q35Topk64StatsF32Gaudi2>},
    {&static_name<RowQuantBf16Gaudi2>, &glue<RowQuantBf16Gaudi2>},
    {&static_name<RowSoftmaxStatsCmaxF32Gaudi2>, &glue<RowSoftmaxStatsCmaxF32Gaudi2>},
    {&static_name<SiluAndMulBf16Gaudi2>, &glue<SiluAndMulBf16Gaudi2>},
    {&static_name<SiluMulQuantBf16Gaudi2>, &glue<SiluMulQuantBf16Gaudi2>},
    {&static_name<SiluMulQuantDqBf16Gaudi2>, &glue<SiluMulQuantDqBf16Gaudi2>},
    {&static_name<SpecConvBf16Gaudi2>, &glue<SpecConvBf16Gaudi2>},
};
constexpr uint32_t kCount = sizeof(kKernels) / sizeof(kKernels[0]);
}  // namespace

extern "C" {
tpc_lib_api::GlueCodeReturn GetKernelGuids(tpc_lib_api::DeviceId deviceId, uint32_t* kernelCount,
                                           tpc_lib_api::GuidInfo* guids)
{
    if (kernelCount == nullptr) return tpc_lib_api::GLUE_FAILED;
    if (deviceId != tpc_lib_api::DEVICE_ID_GAUDI2) {
        *kernelCount = 0;
        return tpc_lib_api::GLUE_SUCCESS;
    }
    const uint32_t capacity = *kernelCount;
    *kernelCount = kCount;
    if (guids == nullptr || capacity == 0) return tpc_lib_api::GLUE_SUCCESS;
    if (capacity < kCount) return tpc_lib_api::GLUE_FAILED;
    std::memset(guids, 0, kCount * sizeof(tpc_lib_api::GuidInfo));
    for (uint32_t i = 0; i < kCount; ++i) kKernels[i].name(guids[i].name);
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(tpc_lib_api::HabanaKernelParams* params,
                                                 tpc_lib_api::HabanaKernelInstantiation* instance)
{
    if (!params || !instance) return tpc_lib_api::GLUE_FAILED;
    char name[tpc_lib_api::MAX_NODE_NAME];
    for (const auto& k : kKernels) {
        k.name(name);
        if (std::strcmp(params->guid.name, name) == 0) return k.glue(params, instance);
    }
    return tpc_lib_api::GLUE_NODE_NOT_FOUND;
}

tpc_lib_api::GlueCodeReturn GetShapeInference(tpc_lib_api::DeviceId, tpc_lib_api::ShapeInferenceParams*,
                                              tpc_lib_api::ShapeInferenceOutput*)
{
    return tpc_lib_api::GLUE_SUCCESS;
}
}  // extern "C"
