// SPDX-License-Identifier: Apache-2.0
// Host glue for Qwen4Exp (Qwen3.8-Flash-Next NVFP4) custom Gaudi2 TPC kernels.
#include <cstring>
#include <initializer_list>
#include "q4e_gaudi2.hpp"

#define Q4E_ELF(K) extern unsigned char _binary_##K##_o_start; extern unsigned char _binary_##K##_o_end;
Q4E_ELF(q4e_hc_norm_bf16_gaudi2)
Q4E_ELF(q4e_hc_mix_bf16_gaudi2)
Q4E_ELF(q4e_hc_inject_bf16_gaudi2)
Q4E_ELF(q4e_ple_gate_bf16_gaudi2)
Q4E_ELF(q4e_ple_conv_bf16_gaudi2)
Q4E_ELF(q4e_gdn_norm_sig_bf16_gaudi2)
Q4E_ELF(q4e_route512_gaudi2)
Q4E_ELF(q4e_moe_up_nvf4_gaudi2)
Q4E_ELF(q4e_moe_dn_nvf4_gaudi2)
Q4E_ELF(q4e_moe_combine_hc_bf16_gaudi2)
Q4E_ELF(q4e_qsa_idx_prep_bf16_gaudi2)
Q4E_ELF(q4e_qsa_score_gaudi2)
Q4E_ELF(q4e_qsa_gather_kv_bf16_gaudi2)
Q4E_ELF(q4e_qsa_mask_bf16_gaudi2)
Q4E_ELF(q4e_kv_commit_bf16_gaudi2)
Q4E_ELF(q4e_hc_mean_bf16_gaudi2)
Q4E_ELF(q4e_gdn_decay_inv64_bf16_gaudi2)
Q4E_ELF(q4e_row_quant_f8_gaudi2)
Q4E_ELF(q4e_gdn_delta_sub_bf16_gaudi2)
Q4E_ELF(q4e_gdn_state_upd_f32_bf16_gaudi2)
Q4E_ELF(q4e_gdn_ba_prep_f32_gaudi2)
Q4E_ELF(q4e_gdn_conv_qkvz_bf16_gaudi2)
Q4E_ELF(q4e_gdn_norm_sig_q8_gaudi2)
Q4E_ELF(q4e_qsa_bsc_to_mask_bf16_gaudi2)
Q4E_ELF(q4e_hc_mix_q8_bf16_gaudi2)
Q4E_ELF(q4e_hc_silu_qtr_bf16_gaudi2)
Q4E_ELF(q4e_qsa_gate_q8_gaudi2)
Q4E_ELF(q4e_gdn_conv_qkvz_f8s_bf16_gaudi2)
Q4E_ELF(q4e_gdn_norm_sig_q8_f8s_gaudi2)
Q4E_ELF(q4e_hc_inject_f8s_bf16_gaudi2)
Q4E_ELF(q4e_hc_inj_v8_bf16_gaudi2)
Q4E_ELF(q4e_qsa_row_thr_gaudi2)
Q4E_ELF(q4e_qsa_tile_select_gaudi2)
Q4E_ELF(q4e_qsa_tile_mask_bf16_gaudi2)
Q4E_ELF(q4e_qsa_tile_gather_kv_bf16_gaudi2)
Q4E_ELF(q4e_hc_inject_norm_bf16_gaudi2)
Q4E_ELF(q4m_hc_inject_norm_q8_bf16_gaudi2)
Q4E_ELF(q4m_gdn_widen_vb_bf16_gaudi2)
Q4E_ELF(q4m_gdn_state_upd_bf16_gaudi2)
Q4E_ELF(q4m_qsa_score_bf16_gaudi2)
Q4E_ELF(q4m_qsa_score_tilemax_bf16_gaudi2)
Q4E_ELF(q4m_gdn_decay_x16_bf16_gaudi2)
Q4E_ELF(q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2)
Q4E_ELF(q4e_hc_mix_q8_f8s_bf16_gaudi2)
Q4E_ELF(q4m_hc_inject_norm_f8s_q8_bf16_gaudi2)

namespace {
using namespace tpc_lib_api;

void Map(TensorAccessPattern& pattern, unsigned dim, unsigned indexDim, int a, int first, int last) {
    pattern.allRequired = false;
    pattern.mapping[dim].indexSpaceDim = indexDim;
    pattern.mapping[dim].a = a;
    pattern.mapping[dim].start_b = first;
    pattern.mapping[dim].end_b = last;
}

struct Spec {
    unsigned inputs, outputs;
    const TensorDataType* in_types;
    const TensorDataType* out_types;
    unsigned params_bytes;
    unsigned char* elf_begin;
    unsigned char* elf_end;
};

GlueCodeReturn glue(HabanaKernelParams* in, HabanaKernelInstantiation* out, const Spec& s, unsigned rank,
                    const uint64_t* index_space) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != s.inputs) { in->inputTensorNr = s.inputs; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != s.outputs) { in->outputTensorNr = s.outputs; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    for (unsigned i = 0; i < s.inputs; ++i)
        if (in->inputTensors[i].geometry.dataType != s.in_types[i]) return GLUE_INCOMPATIBLE_DATA_TYPE;
    for (unsigned i = 0; i < s.outputs; ++i)
        if (in->outputTensors[i].geometry.dataType != s.out_types[i]) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (s.params_bytes) {
        if (!in->nodeParams.nodeParams || in->nodeParams.nodeParamsSize != s.params_bytes) return GLUE_FAILED;
        std::memcpy(out->kernel.scalarParams, in->nodeParams.nodeParams, s.params_bytes);
    }
    out->kernel.paramsNr = s.params_bytes / 4;
    out->indexSpaceRank = rank;
    for (unsigned d = 0; d < rank; ++d) out->indexSpaceGeometry[d] = index_space[d];
    for (unsigned i = 0; i < s.inputs; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    for (unsigned i = 0; i < s.outputs; ++i) out->outputTensorAccessPattern[i].allRequired = true;
    const unsigned size = unsigned(s.elf_end - s.elf_begin);
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s.elf_begin, size);
    return GLUE_SUCCESS;
}

constexpr TensorDataType B = DATA_BF16, F = DATA_F32, I = DATA_I32, U = DATA_U8, F8 = DATA_F8_143;
}  // namespace

GlueCodeReturn Q4eHcNormBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_q4e_hc_norm_bf16_gaudi2_o_start, &_binary_q4e_hc_norm_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t total = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t G = (total == 10240 || total == 8192) ? 4ull : 1ull;
    const uint64_t GS = total / G;
    const uint64_t idx[2] = {G, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, int(GS), 0, int(GS - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, int(GS), 0, int(GS - 1));
    Map(out->outputTensorAccessPattern[0], 0, 0, int(GS), 0, int(GS - 1));
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcMixBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B}, ot[] = {B};
    const Spec s{2, 1, it, ot, 0, &_binary_q4e_hc_mix_bf16_gaudi2_o_start, &_binary_q4e_hc_mix_bf16_gaudi2_o_end};
    if (!in || in->outputTensorNr < 1) return GLUE_FAILED;
    const uint64_t H = in->outputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->outputTensors[0].geometry.maxSizes[1];
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t idx[2] = {H / 128, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i = 0; i < 2; ++i) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->inputTensorAccessPattern[i], 1, 1, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcInjectBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 0, &_binary_q4e_hc_inject_bf16_gaudi2_o_start, &_binary_q4e_hc_inject_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[1].geometry.maxSizes[1];
    const uint64_t HC = in->inputTensors[2].geometry.maxSizes[0];
    const uint64_t idx[2] = {H / 128, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, int(HC - 1));
    Map(out->inputTensorAccessPattern[2], 1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4ePleGateBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 0, &_binary_q4e_ple_gate_bf16_gaudi2_o_start, &_binary_q4e_ple_gate_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const uint64_t T = in->inputTensors[2].geometry.maxSizes[1];
    const uint64_t idx[2] = {4, T};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn Q4ePleConvBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, B, B}, ot[] = {B, B};
    const Spec s{5, 2, it, ot, 0, &_binary_q4e_ple_conv_bf16_gaudi2_o_start, &_binary_q4e_ple_conv_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t C = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t idx[1] = {C / 128};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eGdnNormSigBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_q4e_gdn_norm_sig_bf16_gaudi2_o_start, &_binary_q4e_gdn_norm_sig_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t HV = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[2];
    const uint64_t idx[2] = {HV, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->inputTensorAccessPattern[0], 2, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eRoute512Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {I, F};
    const Spec s{1, 2, it, ot, 0, &_binary_q4e_route512_gaudi2_o_start, &_binary_q4e_route512_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eMoeUpNvf4Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I, U, F8, F}, ot[] = {B};
    const Spec s{5, 1, it, ot, 0, &_binary_q4e_moe_up_nvf4_gaudi2_o_start, &_binary_q4e_moe_up_nvf4_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const uint64_t NG = in->inputTensors[2].geometry.maxSizes[0] / 256;
    const uint64_t J = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[1].geometry.maxSizes[1];
    const uint64_t idx[1] = {NG * J * T};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eMoeDnNvf4Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I, U, F8, F}, ot[] = {B};
    const Spec s{5, 1, it, ot, 0, &_binary_q4e_moe_dn_nvf4_gaudi2_o_start, &_binary_q4e_moe_dn_nvf4_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const uint64_t NG = in->inputTensors[2].geometry.maxSizes[0] / 256;
    const uint64_t J = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[1].geometry.maxSizes[1];
    const uint64_t idx[1] = {NG * J * T};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eMoeCombineHcBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, F, B, B, B, B}, ot[] = {B};
    const Spec s{6, 1, it, ot, 0, &_binary_q4e_moe_combine_hc_bf16_gaudi2_o_start, &_binary_q4e_moe_combine_hc_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[2];
    const uint64_t idx[2] = {H / 128, T};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn Q4eQsaIdxPrepBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, F, F, B, F, I}, ot[] = {B, B, B, F};
    const Spec s{8, 4, it, ot, 4, &_binary_q4e_qsa_idx_prep_bf16_gaudi2_o_start, &_binary_q4e_qsa_idx_prep_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t idx[1] = {(T >= 16 && (T & 3) == 0) ? (T >> 2) : 1ull};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    out->outputTensorAccessPattern[1].sparseAccess = 1;
    out->outputTensorAccessPattern[1].fullyWritten = 0;
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaScoreGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, I}, ot[] = {F};
    const Spec s{2, 1, it, ot, 0, &_binary_q4e_qsa_score_gaudi2_o_start, &_binary_q4e_qsa_score_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t NB = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[2];
    const uint64_t idx[2] = {NB / 64, T};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn Q4eQsaGatherKvBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, B, B, I}, ot[] = {B, B, B};
    const Spec s{4, 3, it, ot, 0, &_binary_q4e_qsa_gather_kv_bf16_gaudi2_o_start, &_binary_q4e_qsa_gather_kv_bf16_gaudi2_o_end};
    const uint64_t idx[2] = {513, 2};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn Q4eQsaMaskBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, I}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_q4e_qsa_mask_bf16_gaudi2_o_start, &_binary_q4e_qsa_mask_bf16_gaudi2_o_end};
    if (!in || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& og = in->outputTensors[0].geometry;
    const uint64_t Sb = og.maxSizes[0];
    const uint64_t T = og.maxSizes[1];
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(Sb - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    for (unsigned d = 2; d < og.dims; ++d) Map(out->outputTensorAccessPattern[0], d, 0, 0, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eKvCommitBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, I}, ot[] = {B, B};
    const Spec s{3, 2, it, ot, 0, &_binary_q4e_kv_commit_bf16_gaudi2_o_start, &_binary_q4e_kv_commit_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& k = in->inputTensors[0].geometry;
    const uint64_t idx[2] = {k.maxSizes[2], k.maxSizes[1]};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned o = 0; o < 2; ++o) {
        out->outputTensorAccessPattern[o].sparseAccess = 1;
        out->outputTensorAccessPattern[o].fullyWritten = 0;
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcMeanBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {B};
    const Spec s{1, 1, it, ot, 4, &_binary_q4e_hc_mean_bf16_gaudi2_o_start, &_binary_q4e_hc_mean_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t outW = in->outputTensors[0].geometry.maxSizes[0];
    const uint64_t H = HC_H / 4;
    const uint64_t idx[2] = {H / 128, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(outW - 1));
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    out->outputTensorAccessPattern[0].sparseAccess = 1;
    out->outputTensorAccessPattern[0].fullyWritten = 0;
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnDecayInv64Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, B, F, F};
    static const TensorDataType ot[] = {B, B, B, B, B, B, F};
    const Spec s{4, 7, it, ot, 0, &_binary_q4e_gdn_decay_inv64_bf16_gaudi2_o_start, &_binary_q4e_gdn_decay_inv64_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 4) return GLUE_FAILED;
    const auto& kk = in->inputTensors[0].geometry;
    const auto& cum = in->inputTensors[2].geometry;
    if (kk.dims != 3 || kk.maxSizes[0] != 64 || kk.maxSizes[1] != 64 || cum.dims != 2 || cum.maxSizes[0] != 64)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t BV = cum.maxSizes[1], BK = kk.maxSizes[2];
    if (!BK || !BV || (BV % BK) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {BV};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {2u, 3u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 63);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 0, 0, 31);
        Map(out->outputTensorAccessPattern[o], 2, 0, 1, 0, 0);
    }
    for (unsigned o = 2; o < 6; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 63);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[6], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[6], 1, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[6], 2, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mGdnDecayX16Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, F};
    static const TensorDataType ot[] = {B, B, B, B, B, B, B, B, F};
    const Spec s{4, 9, it, ot, 0, &_binary_q4m_gdn_decay_x16_bf16_gaudi2_o_start, &_binary_q4m_gdn_decay_x16_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 4) return GLUE_FAILED;
    const auto& kk = in->inputTensors[0].geometry;
    const auto& cum = in->inputTensors[2].geometry;
    if (kk.dims != 3 || kk.maxSizes[0] != 128 || kk.maxSizes[1] != 32 || cum.dims != 2 || cum.maxSizes[0] != 64)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t BV = cum.maxSizes[1], BK = kk.maxSizes[2];
    if (!BK || !BV || (BV % BK) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {BV};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {2u, 3u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 63);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    // 0: x16_out [128, 2, BV, 4]
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 0, 0, 0, 1);
    Map(out->outputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 3, 0, 0, 0, 3);
    // 1: aoff_out [128, 2, BV, 2]
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[1], 1, 0, 0, 0, 1);
    Map(out->outputTensorAccessPattern[1], 2, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 3, 0, 0, 0, 1);
    // 2: abot_out [128, 8, BV]
    Map(out->outputTensorAccessPattern[2], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[2], 1, 0, 0, 0, 7);
    Map(out->outputTensorAccessPattern[2], 2, 0, 1, 0, 0);
    // 3: p_out [128, 32, BV]
    Map(out->outputTensorAccessPattern[3], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[3], 1, 0, 0, 0, 31);
    Map(out->outputTensorAccessPattern[3], 2, 0, 1, 0, 0);
    // 4..7: ws, gm, tl, bt [64, BV]
    for (unsigned o = 4; o < 8; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 63);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    // 8: gl_out [1, 1, BV]
    Map(out->outputTensorAccessPattern[8], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[8], 1, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[8], 2, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eRowQuantF8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {F8, F};
    const Spec s{1, 2, it, ot, 0, &_binary_q4e_row_quant_f8_gaudi2_o_start, &_binary_q4e_row_quant_f8_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& x = in->inputTensors[0].geometry;
    if (x.dims != 2 || x.maxSizes[0] == 0 || (x.maxSizes[0] % 64) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t K = x.maxSizes[0], M = x.maxSizes[1];
    const uint64_t idx[1] = {M};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(K - 1));
    Map(out->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(K - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, int(in->outputTensors[1].geometry.maxSizes[0] - 1));
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnDeltaSubBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F}, ot[] = {B};
    const Spec s{2, 1, it, ot, 0, &_binary_q4e_gdn_delta_sub_bf16_gaudi2_o_start, &_binary_q4e_gdn_delta_sub_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const auto& ug = in->inputTensors[0].geometry;
    if (ug.dims != 3 || ug.maxSizes[0] != 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t C = ug.maxSizes[1], HV = ug.maxSizes[2];
    const uint64_t idx[2] = {C, HV};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i = 0; i < 2; ++i) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 127);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
        Map(out->inputTensorAccessPattern[i], 2, 1, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 2, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnStateUpdF32Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F, F}, ot[] = {F, B};
    const Spec s{3, 2, it, ot, 0, &_binary_q4e_gdn_state_upd_f32_bf16_gaudi2_o_start, &_binary_q4e_gdn_state_upd_f32_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const auto& sg = in->inputTensors[0].geometry;
    if (sg.dims != 3 || sg.maxSizes[0] != 128 || sg.maxSizes[1] != 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = sg.maxSizes[2];
    const uint64_t idx[2] = {128, HV};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {0u, 2u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 127);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
        Map(out->inputTensorAccessPattern[i], 2, 1, 1, 0, 0);
    }
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[1], 1, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[1], 2, 1, 1, 0, 0);
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
        Map(out->outputTensorAccessPattern[o], 2, 1, 1, 0, 0);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnBaPrepF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F, F}, ot[] = {F, F};
    const Spec s{3, 2, it, ot, 0, &_binary_q4e_gdn_ba_prep_f32_gaudi2_o_start, &_binary_q4e_gdn_ba_prep_f32_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const auto& bag = in->inputTensors[0].geometry;
    const auto& dtg = in->inputTensors[1].geometry;
    const uint64_t HV = dtg.maxSizes[0], T = bag.maxSizes[1];
    if (bag.dims != 2 || HV == 0 || HV > 64 || bag.maxSizes[0] != 2 * HV) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(2 * HV - 1));
    Map(out->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(HV - 1));
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnConvQkvzBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B, B, B, B};
    const Spec s{3, 4, it, ot, 0, &_binary_q4e_gdn_conv_qkvz_bf16_gaudi2_o_start, &_binary_q4e_gdn_conv_qkvz_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 4) return GLUE_FAILED;
    const auto& qkvz = in->inputTensors[0].geometry;
    const auto& cin  = in->inputTensors[1].geometry;
    const auto& qc   = in->outputTensors[0].geometry;
    const auto& vc   = in->outputTensors[2].geometry;
    if (qkvz.dims != 2 || cin.dims != 2 || qc.dims != 3 || qc.maxSizes[0] != 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t B = cin.maxSizes[1] / 3;
    const uint64_t T_tot = qkvz.maxSizes[1], C_chunk = qc.maxSizes[1];
    if (!B || (cin.maxSizes[1] % 3) || !C_chunk || (C_chunk & 3) || (T_tot % (B * C_chunk))) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t N_seq = T_tot / (B * C_chunk);
    const uint64_t N_tot = N_seq * B;
    if ((qc.maxSizes[2] % N_tot) || (vc.maxSizes[2] % N_tot)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t HK = qc.maxSizes[2] / N_tot, HV = vc.maxSizes[2] / N_tot;
    const uint64_t G = (N_seq >= 16) ? 8ull : ((N_seq >= 4) ? 4ull : 1ull);
    const uint64_t ngroups = (N_seq + G - 1) / G;
    const uint64_t idx[1] = {ngroups * B * (2 * HK + HV)};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eGdnNormSigQ8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {F8, F};
    if (!in || !out || in->inputTensorNr < 3) return GLUE_FAILED;
    const unsigned pbytes = in->nodeParams.nodeParamsSize;
    if (pbytes != 4 && pbytes != 8) return GLUE_FAILED;
    const Spec s{3, 2, it, ot, pbytes, &_binary_q4e_gdn_norm_sig_q8_gaudi2_o_start, &_binary_q4e_gdn_norm_sig_q8_gaudi2_o_end};
    const auto& ocg = in->inputTensors[0].geometry;
    const auto& qg  = in->inputTensors[1].geometry;
    if (ocg.dims != 3 || ocg.maxSizes[0] != 128 || qg.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t C_chunk = ocg.maxSizes[1], BV = ocg.maxSizes[2];
    const uint64_t Wq = qg.maxSizes[0], T = qg.maxSizes[1];
    if (!C_chunk || (T % C_chunk)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t N = T / C_chunk;
    if (BV % N) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = BV / N;
    if (!HV || HV > 64 || (HV & 3) || Wq < HV * 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    if (pbytes == 4) {
        out->kernel.scalarParams[1] = 1;
        out->kernel.paramsNr = 2;
    }
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, int(Wq - 1));
    Map(out->inputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(HV * 128 - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaBscToMaskBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, I}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_q4e_qsa_bsc_to_mask_bf16_gaudi2_o_start, &_binary_q4e_qsa_bsc_to_mask_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& ig = in->inputTensors[0].geometry;
    const auto& og = in->outputTensors[0].geometry;
    const uint64_t NB = ig.maxSizes[0], T = og.maxSizes[1], Sb = og.maxSizes[0];
    if (ig.dims != 2 || og.dims != 2 || ig.maxSizes[1] != T || (NB & 63) || NB > 16384 || (Sb & 255))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0],  0, 0, 0, 0, int(NB - 1));
    Map(out->inputTensorAccessPattern[0],  1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(Sb - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcMixQ8Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B}, ot[] = {B, F8, F};
    const Spec s{2, 3, it, ot, 4, &_binary_q4e_hc_mix_q8_bf16_gaudi2_o_start, &_binary_q4e_hc_mix_q8_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 3) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H    = in->outputTensors[0].geometry.maxSizes[0];
    const uint64_t T    = in->outputTensors[0].geometry.maxSizes[1];
    const uint64_t sc_w = in->outputTensors[2].geometry.maxSizes[0];
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i = 0; i < 2; ++i) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(H - 1));
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[2], 0, 0, 0, 0, int(sc_w - 1));
    Map(out->outputTensorAccessPattern[2], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcSiluQtrBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {B};
    const Spec s{1, 1, it, ot, 0, &_binary_q4e_hc_silu_qtr_bf16_gaudi2_o_start, &_binary_q4e_hc_silu_qtr_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t R = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t nc = (R + 127) / 128;
    const uint64_t idx[2] = {nc, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaGateQ8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {F8, F};
    const Spec s{3, 2, it, ot, 0, &_binary_q4e_qsa_gate_q8_gaudi2_o_start, &_binary_q4e_qsa_gate_q8_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 2) return GLUE_FAILED;
    const auto& og0 = in->inputTensors[0].geometry;
    const auto& gg  = in->inputTensors[2].geometry;
    const uint64_t G = og0.maxSizes[2];
    const uint64_t W = 2 * G * 256;
    if (og0.dims != 3 || og0.maxSizes[0] != 256 || (G != 8 && G != 12) || gg.dims != 2 || gg.maxSizes[0] != W)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t T = gg.maxSizes[1];
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i = 0; i < 2; ++i) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 255);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
        Map(out->inputTensorAccessPattern[i], 2, 0, 0, 0, int(G - 1));
    }
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, int(W - 1));
    Map(out->inputTensorAccessPattern[2], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(W - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eGdnConvQkvzF8sBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, B, B}, ot[] = {B, B, B, B};
    const Spec s{5, 4, it, ot, 0, &_binary_q4e_gdn_conv_qkvz_f8s_bf16_gaudi2_o_start, &_binary_q4e_gdn_conv_qkvz_f8s_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 5 || in->outputTensorNr < 4) return GLUE_FAILED;
    const auto& qkvz = in->inputTensors[0].geometry;
    const auto& qc   = in->outputTensors[0].geometry;
    const auto& vc   = in->outputTensors[2].geometry;
    if (qkvz.dims != 2 || qc.dims != 3 || qc.maxSizes[0] != 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t T = qkvz.maxSizes[1], C_chunk = qc.maxSizes[1];
    if (!C_chunk || (C_chunk & 3) || (T % C_chunk)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t N = T / C_chunk;
    if ((qc.maxSizes[2] % N) || (vc.maxSizes[2] % N)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t HK = qc.maxSizes[2] / N, HV = vc.maxSizes[2] / N;
    if ((HK & 3) || (HV & 3)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t nquads = (2 * HK + HV) >> 2;
    const uint64_t G = (N >= 32) ? 4ull : ((N >= 8) ? 2ull : 1ull);
    const uint64_t ngroups = (N + G - 1) / G;
    const uint64_t idx[1] = {ngroups * nquads};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn Q4eGdnNormSigQ8F8sGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, F, B}, ot[] = {F8, F};
    const Spec s{5, 2, it, ot, 4, &_binary_q4e_gdn_norm_sig_q8_f8s_gaudi2_o_start, &_binary_q4e_gdn_norm_sig_q8_f8s_gaudi2_o_end};
    if (!in || in->inputTensorNr < 5) return GLUE_FAILED;
    const auto& ocg = in->inputTensors[0].geometry;
    const auto& qg  = in->inputTensors[1].geometry;
    if (ocg.dims != 3 || ocg.maxSizes[0] != 128 || qg.dims != 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t C_chunk = ocg.maxSizes[1], BV = ocg.maxSizes[2];
    const uint64_t Wq = qg.maxSizes[0], T = qg.maxSizes[1];
    if (!C_chunk || (T % C_chunk)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t N = T / C_chunk;
    if (BV % N) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = BV / N;
    if (!HV || HV > 64 || (HV & 3) || Wq < HV * 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, int(Wq - 1));
    Map(out->inputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[3], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(HV * 128 - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcInjectF8sBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, F, B}, ot[] = {B};
    const Spec s{5, 1, it, ot, 0, &_binary_q4e_hc_inject_f8s_bf16_gaudi2_o_start, &_binary_q4e_hc_inject_f8s_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 5) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H    = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[1].geometry.maxSizes[1];
    const uint64_t HC   = in->inputTensors[4].geometry.maxSizes[0];
    const uint64_t idx[2] = {H / 128, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[2], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[3], 0, 1, 0, 0, 0);
    Map(out->inputTensorAccessPattern[3], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[4], 0, 0, 0, 0, int(HC - 1));
    Map(out->inputTensorAccessPattern[4], 1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcInjV8Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B}, ot[] = {B};
    const Spec s{2, 1, it, ot, 0, &_binary_q4e_hc_inj_v8_bf16_gaudi2_o_start, &_binary_q4e_hc_inj_v8_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t idx[1] = {(T + 31) / 32};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 0, 32, 0, 31);
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaRowThrGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, I}, ot[] = {F};
    const Spec s{2, 1, it, ot, 4, &_binary_q4e_qsa_row_thr_gaudi2_o_start, &_binary_q4e_qsa_row_thr_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& ig = in->inputTensors[0].geometry;
    const uint64_t NB = ig.maxSizes[0], T = ig.maxSizes[1];
    if (ig.dims != 2 || (NB & 63) || NB > 16384) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0],  0, 0, 0, 0, int(NB - 1));
    Map(out->inputTensorAccessPattern[0],  1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 63);
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaTileSelectGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, I}, ot[] = {I};
    const Spec s{2, 1, it, ot, 8, &_binary_q4e_qsa_tile_select_gaudi2_o_start, &_binary_q4e_qsa_tile_select_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& ig = in->inputTensors[0].geometry;
    const auto& og = in->outputTensors[0].geometry;
    const uint64_t NB = ig.maxSizes[0], M_sel = og.maxSizes[0], N_TILES = og.maxSizes[1];
    if (ig.dims != 2 || og.dims != 2 || (NB & 63) || NB > 262144 || (M_sel & 63)) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t idx[1] = {N_TILES};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0],  0, 0, 0, 0, int(NB - 1));
    Map(out->inputTensorAccessPattern[0],  1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(M_sel - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaTileMaskBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, I}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_q4e_qsa_tile_mask_bf16_gaudi2_o_start, &_binary_q4e_qsa_tile_mask_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& sg = in->inputTensors[0].geometry;
    const auto& og = in->outputTensors[0].geometry;
    const uint64_t M_sel = sg.maxSizes[0], Q_TILE = og.maxSizes[1], N_TILES = og.maxSizes[2];
    if (sg.dims != 2 || og.dims != 3 || (M_sel & 63) || M_sel > 2048) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t idx[2] = {Q_TILE, N_TILES};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0],  0, 0, 0, 0, int(M_sel - 1));
    Map(out->inputTensorAccessPattern[0],  1, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(M_sel * 4 - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 2, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eQsaTileGatherKvBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, B, B}, ot[] = {B, B, B, B};
    const Spec s{3, 4, it, ot, 0, &_binary_q4e_qsa_tile_gather_kv_bf16_gaudi2_o_start, &_binary_q4e_qsa_tile_gather_kv_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 4) return GLUE_FAILED;
    const auto& sg = in->inputTensors[0].geometry;
    const uint64_t M_sel = sg.maxSizes[0], N_TILES = sg.maxSizes[1];
    if (sg.dims != 2 || (M_sel & 7)) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {M_sel / 8, N_TILES};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 8, 0, 7);
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    for (unsigned o = 0; o < 4; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 255);
        Map(out->outputTensorAccessPattern[o], 1, 0, 32, 0, 31);
        Map(out->outputTensorAccessPattern[o], 2, 1, 1, 0, 0);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcInjectNormBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, B}, ot[] = {B, B};
    const Spec s{4, 2, it, ot, 4, &_binary_q4e_hc_inject_norm_bf16_gaudi2_o_start, &_binary_q4e_hc_inject_norm_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 4 || in->outputTensorNr < 2) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H    = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[0].geometry.maxSizes[1];
    if ((H != 2048 && H != 2560) || HC_H != 4 * H) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (T < 48) {
        // Flat 1D grid [4*T] -> always enters 1D branch cleanly (avoids T<=24 TPC-0 start={0,0}/end={1,1} collision!).
        const uint64_t idx[1] = {4ull * T};
        return glue(in, out, s, 1, idx);
    }
    const uint64_t idx[2] = {1ull, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    // Split T>=48 across all 24 TPCs (>=2 tokens/TPC -> end[1]>=2 always): each TPC preloads norm_w & reads y ONCE!
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, int(H - 1));
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, 3);
    Map(out->inputTensorAccessPattern[2], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, int(HC_H - 1));
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->outputTensorAccessPattern[o], 1, 1, 1, 0, 0);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mHcInjectNormQ8Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, B}, ot[] = {B, B, F8, F};
    const Spec s{4, 4, it, ot, 4, &_binary_q4m_hc_inject_norm_q8_bf16_gaudi2_o_start, &_binary_q4m_hc_inject_norm_q8_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 4 || in->outputTensorNr < 4) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H    = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[0].geometry.maxSizes[1];
    if (H != 2048 || HC_H != 8192 || T < 48) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {1ull, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, int(H - 1));
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, 3);
    Map(out->inputTensorAccessPattern[2], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, int(HC_H - 1));
    for (unsigned o = 0; o < 3; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->outputTensorAccessPattern[o], 1, 1, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[3], 0, 0, 0, 0, 63);
    Map(out->outputTensorAccessPattern[3], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mGdnWidenVbBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, B, B, B, B}, ot[] = {B, B, B, B};
    const Spec s{7, 4, it, ot, 0, &_binary_q4m_gdn_widen_vb_bf16_gaudi2_o_start, &_binary_q4m_gdn_widen_vb_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 7 || in->outputTensorNr < 4) return GLUE_FAILED;
    const auto& kg = in->inputTensors[1].geometry;
    const auto& vg = in->inputTensors[2].geometry;
    if (kg.dims != 3 || vg.dims != 3 || kg.maxSizes[0] != 128 || kg.maxSizes[1] != 64 ||
        vg.maxSizes[0] != 128 || vg.maxSizes[1] != 64) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t BK = kg.maxSizes[2], BV = vg.maxSizes[2];
    if (BK == 0 || (BV % BK) != 0 || (BV / BK) > 4) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const int REP = int(BV / BK);
    const uint64_t idx[1] = {BK};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {0u, 1u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 127);
        Map(out->inputTensorAccessPattern[i], 1, 0, 0, 0, 63);
        Map(out->inputTensorAccessPattern[i], 2, 0, 1, 0, 0);
    }
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[2], 1, 0, 0, 0, 63);
    Map(out->inputTensorAccessPattern[2], 2, 0, REP, 0, REP - 1);
    for (unsigned i = 3; i < 7; ++i) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 63);
        Map(out->inputTensorAccessPattern[i], 1, 0, REP, 0, REP - 1);
    }
    for (unsigned o = 0; o < 4; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 0, 0, 63);
        Map(out->outputTensorAccessPattern[o], 2, 0, REP, 0, REP - 1);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mGdnStateUpdBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F, B}, ot[] = {F, B};
    const Spec s{3, 2, it, ot, 0, &_binary_q4m_gdn_state_upd_bf16_gaudi2_o_start, &_binary_q4m_gdn_state_upd_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 2) return GLUE_FAILED;
    const auto& sg = in->inputTensors[0].geometry;
    if (sg.dims != 3 || sg.maxSizes[0] != 128 || sg.maxSizes[1] != 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = sg.maxSizes[2];
    const uint64_t idx[2] = {128, HV};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {0u, 2u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 127);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
        Map(out->inputTensorAccessPattern[i], 2, 1, 1, 0, 0);
    }
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[1], 1, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[1], 2, 1, 1, 0, 0);
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
        Map(out->outputTensorAccessPattern[o], 2, 1, 1, 0, 0);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mQsaScoreBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I}, ot[] = {F};
    const Spec s{2, 1, it, ot, 0, &_binary_q4m_qsa_score_bf16_gaudi2_o_start, &_binary_q4m_qsa_score_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const uint64_t NB = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T  = in->inputTensors[0].geometry.maxSizes[2];
    if ((NB & 127ull) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {NB / 128, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 0, 0, 0, 3);
    Map(out->inputTensorAccessPattern[0], 2, 1, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mQsaScoreTilemaxBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I}, ot[] = {F};
    const Spec s{2, 1, it, ot, 8, &_binary_q4m_qsa_score_tilemax_bf16_gaudi2_o_start, &_binary_q4m_qsa_score_tilemax_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2 || in->outputTensorNr < 1) return GLUE_FAILED;
    const uint64_t NB = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T  = in->inputTensors[0].geometry.maxSizes[2];
    const uint64_t NT = in->outputTensors[0].geometry.maxSizes[1];
    if ((NB & 127ull) != 0 || NT == 0 || (T % NT) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t QT = T / NT;
    if (QT != 128ull && QT != 256ull) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {NB / 128, NT};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 0, 0, 0, 3);
    Map(out->inputTensorAccessPattern[0], 2, 1, int(QT), 0, int(QT - 1));
    Map(out->outputTensorAccessPattern[0], 0, 0, 128, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcSiluQtrF8sQ8Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, F, F}, ot[] = {F8, F};
    const Spec s{3, 2, it, ot, 0, &_binary_q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2_o_start, &_binary_q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 2) return GLUE_FAILED;
    const auto& dg = in->inputTensors[0].geometry;
    const auto& wg = in->inputTensors[2].geometry;
    const uint64_t R = dg.maxSizes[0], T = dg.maxSizes[1], RP = wg.maxSizes[0];
    if (dg.dims != 2 || (R != 256 && R != 320) || T == 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {(R == 256) ? T : ((T + 3) / 4)};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    const int step = (R == 256) ? 1 : 4;
    Map(out->inputTensorAccessPattern[0],  0, 0, 0, 0, int(R - 1));
    Map(out->inputTensorAccessPattern[0],  1, 0, step, 0, step - 1);
    Map(out->inputTensorAccessPattern[1],  0, 0, 0, 0, int(in->inputTensors[1].geometry.maxSizes[0] - 1));
    Map(out->inputTensorAccessPattern[1],  1, 0, step, 0, step - 1);
    Map(out->inputTensorAccessPattern[2],  0, 0, 0, 0, int(RP - 1));
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(R - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, step, 0, step - 1);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, int(in->outputTensors[1].geometry.maxSizes[0] - 1));
    Map(out->outputTensorAccessPattern[1], 1, 0, step, 0, step - 1);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4eHcMixQ8F8sBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, B}, ot[] = {B, F8, F};
    const Spec s{4, 3, it, ot, 4, &_binary_q4e_hc_mix_q8_f8s_bf16_gaudi2_o_start, &_binary_q4e_hc_mix_q8_f8s_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 4 || in->outputTensorNr < 3) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[0].geometry.maxSizes[1];
    const uint64_t H    = in->outputTensors[0].geometry.maxSizes[0];
    if ((H != 2048 && H != 2560) || HC_H != 4 * H || T == 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {T};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned i : {0u, 1u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, int(in->inputTensors[2].geometry.maxSizes[0] - 1));
    Map(out->inputTensorAccessPattern[2], 1, 0, 1, 0, 0);
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, int(HC_H - 1));
    for (unsigned o : {0u, 1u}) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(H - 1));
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[2], 0, 0, 0, 0, int(in->outputTensors[2].geometry.maxSizes[0] - 1));
    Map(out->outputTensorAccessPattern[2], 1, 0, 1, 0, 0);
    return GLUE_SUCCESS;
}

GlueCodeReturn Q4mHcInjectNormF8sQ8Bf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B, B, F, B}, ot[] = {B, B, F8, F};
    const Spec s{6, 4, it, ot, 4, &_binary_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2_o_start, &_binary_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 6 || in->outputTensorNr < 4) return GLUE_FAILED;
    const uint64_t HC_H = in->inputTensors[0].geometry.maxSizes[0];
    const uint64_t H    = in->inputTensors[1].geometry.maxSizes[0];
    const uint64_t T    = in->inputTensors[0].geometry.maxSizes[1];
    if (H != 2048 || HC_H != 8192 || T < 48) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {1ull, T};
    const auto rc = glue(in, out, s, 2, idx);
    if (rc != GLUE_SUCCESS) return rc;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[0], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[1], 0, 0, 0, 0, int(H - 1));
    Map(out->inputTensorAccessPattern[1], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[2], 0, 0, 0, 0, 3);
    Map(out->inputTensorAccessPattern[2], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, int(HC_H - 1));
    Map(out->inputTensorAccessPattern[4], 0, 0, 0, 0, 0);
    Map(out->inputTensorAccessPattern[4], 1, 1, 1, 0, 0);
    Map(out->inputTensorAccessPattern[5], 0, 0, 0, 0, int(H - 1));
    for (unsigned o = 0; o < 3; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, int(HC_H - 1));
        Map(out->outputTensorAccessPattern[o], 1, 1, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[3], 0, 0, 0, 0, 63);
    Map(out->outputTensorAccessPattern[3], 1, 1, 1, 0, 0);
    return GLUE_SUCCESS;
}
