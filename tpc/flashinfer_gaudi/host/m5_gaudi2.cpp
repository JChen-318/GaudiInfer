// SPDX-License-Identifier: Apache-2.0
// Glue for Mistral 5 (NemoChonk) Gaudi2 TPC kernels (kernels/m5_*.c).
#include <cstring>
#include "m5_gaudi2.hpp"

#define M5_ELF(K) extern unsigned char _binary_##K##_o_start; extern unsigned char _binary_##K##_o_end;
M5_ELF(m5_wide_read_norm_gaudi2)
M5_ELF(m5_wide_write_gaudi2)
M5_ELF(m5_clamped_relu2_gaudi2)
M5_ELF(m5_route512_gaudi2)
M5_ELF(m5_moe_up_mxfp4_gaudi2)
M5_ELF(m5_moe_dn_mxfp4_gaudi2)
M5_ELF(m5_moe_combine_norm_gaudi2)
M5_ELF(m5_mxfp4_deq_bf16_gaudi2)
M5_ELF(m5_gdp_conv_silu_gaudi2)
M5_ELF(m5_gdp_recur_f32_gaudi2)
M5_ELF(m5_gdp_onorm_gaudi2)
M5_ELF(m5_layernorm_gaudi2)
M5_ELF(m5_kv_commit_gaudi2)
M5_ELF(m5_idx_score_gaudi2)
M5_ELF(m5_mqa_gather_kv_gaudi2)
M5_ELF(m5_mqa_mask_gaudi2)
M5_ELF(m5_mqa_sparse_mask_gaudi2)
M5_ELF(m5_row_quant_f8_gaudi2)
M5_ELF(m5_wide_read_norm_f8_gaudi2)
M5_ELF(m5_clamped_relu2_f8_gaudi2)
M5_ELF(m5_gdp_chunk16_prep_gaudi2)
M5_ELF(m5_gdp_chunk16_wy_gaudi2)
#undef M5_ELF

namespace {
using namespace tpc_lib_api;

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

constexpr TensorDataType B = DATA_BF16, F = DATA_F32, I = DATA_I32, U = DATA_U8, E8 = DATA_F8_143;
}  // namespace

GlueCodeReturn M5WideReadNormGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, F, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_wide_read_norm_gaudi2_o_start, &_binary_m5_wide_read_norm_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5WideWriteGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, F}, ot[] = {B};
    const Spec s{4, 1, it, ot, 4, &_binary_m5_wide_write_gaudi2_o_start, &_binary_m5_wide_write_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const auto& u = in->inputTensors[1].geometry;
    if (u.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {u.maxSizes[0] / 128, u.maxSizes[1]};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn M5ClampedRelu2Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {B};
    const Spec s{1, 1, it, ot, 4, &_binary_m5_clamped_relu2_gaudi2_o_start, &_binary_m5_clamped_relu2_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& x = in->inputTensors[0].geometry;
    if (x.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {x.maxSizes[0] / 128, x.maxSizes[1]};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn M5Route512Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F}, ot[] = {I, F};
    const Spec s{2, 2, it, ot, 4, &_binary_m5_route512_gaudi2_o_start, &_binary_m5_route512_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5MoeUpMxfp4Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I, U, U}, ot[] = {B};
    const Spec s{4, 1, it, ot, 4, &_binary_m5_moe_up_mxfp4_gaudi2_o_start, &_binary_m5_moe_up_mxfp4_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3) return GLUE_FAILED;
    const auto& ig = in->inputTensors[1].geometry;
    const auto& wg = in->inputTensors[2].geometry;
    if (wg.maxSizes[0] % 256) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {(wg.maxSizes[0] / 256) * ig.maxSizes[0] * ig.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5MoeDnMxfp4Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, I, U, U}, ot[] = {B};
    const Spec s{4, 1, it, ot, 0, &_binary_m5_moe_dn_mxfp4_gaudi2_o_start, &_binary_m5_moe_dn_mxfp4_gaudi2_o_end};
    if (!in || in->inputTensorNr < 3 || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& ig = in->inputTensors[1].geometry;
    const auto& wg = in->inputTensors[2].geometry;
    const auto& og = in->outputTensors[0].geometry;
    if (wg.maxSizes[0] % 256 || !ig.maxSizes[0] || (og.maxSizes[1] % ig.maxSizes[0])) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t ks = og.maxSizes[1] / ig.maxSizes[0];
    const uint64_t idx[1] = {(wg.maxSizes[0] / 256) * ig.maxSizes[0] * ks * ig.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5MoeCombineNormGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, F, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_moe_combine_norm_gaudi2_o_start, &_binary_m5_moe_combine_norm_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[1].geometry.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5Mxfp4DeqBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {U, U, I}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_mxfp4_deq_bf16_gaudi2_o_start, &_binary_m5_mxfp4_deq_bf16_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& wg = in->inputTensors[0].geometry;
    if (wg.maxSizes[0] % 256) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {(wg.maxSizes[0] / 256) * wg.maxSizes[2]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5GdpConvSiluGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B, B};
    const Spec s{3, 2, it, ot, 0, &_binary_m5_gdp_conv_silu_gaudi2_o_start, &_binary_m5_gdp_conv_silu_gaudi2_o_end};
    if (!in || in->inputTensorNr < 2) return GLUE_FAILED;
    const auto& cg = in->inputTensors[1].geometry;
    if (cg.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {cg.maxSizes[0] / 128};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5GdpRecurF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, B, B, F, F}, ot[] = {F, F};
    const Spec s{5, 2, it, ot, 0, &_binary_m5_gdp_recur_f32_gaudi2_o_start, &_binary_m5_gdp_recur_f32_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[2]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5GdpOnormGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, B, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_gdp_onorm_gaudi2_o_start, &_binary_m5_gdp_onorm_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& yg = in->inputTensors[0].geometry;
    if (yg.maxSizes[1] % 2) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {yg.maxSizes[1] / 2, yg.maxSizes[2]};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn M5LayernormGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, B}, ot[] = {B};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_layernorm_gaudi2_o_start, &_binary_m5_layernorm_gaudi2_o_end};
    if (!in || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& og = in->outputTensors[0].geometry;
    if (og.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t idx[1] = {og.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5KvCommitGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, I}, ot[] = {B, B, B};
    const Spec s{3, 3, it, ot, 0, &_binary_m5_kv_commit_gaudi2_o_start, &_binary_m5_kv_commit_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[1]};
    const auto rc = glue(in, out, s, 1, idx);
    if (rc != GLUE_SUCCESS) return rc;
    for (unsigned o = 0; o < 3; ++o) {
        out->outputTensorAccessPattern[o].sparseAccess = 1;
        out->outputTensorAccessPattern[o].fullyWritten = 0;
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn M5IdxScoreGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, B, I}, ot[] = {F};
    const Spec s{3, 1, it, ot, 4, &_binary_m5_idx_score_gaudi2_o_start, &_binary_m5_idx_score_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& sg = in->inputTensors[0].geometry;
    if (sg.maxSizes[0] % 64) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {sg.maxSizes[0] / 64, sg.maxSizes[2]};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn M5MqaGatherKvGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, B, B}, ot[] = {B, B};
    const Spec s{3, 2, it, ot, 0, &_binary_m5_mqa_gather_kv_gaudi2_o_start, &_binary_m5_mqa_gather_kv_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& tg = in->inputTensors[0].geometry;
    if (tg.maxSizes[0] % 8) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {tg.maxSizes[0] / 8};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5MqaMaskGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {I, I}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_m5_mqa_mask_gaudi2_o_start, &_binary_m5_mqa_mask_gaudi2_o_end};
    if (!in || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& mg = in->outputTensors[0].geometry;
    if (mg.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t idx[1] = {mg.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5MqaSparseMaskGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, I}, ot[] = {B};
    const Spec s{2, 1, it, ot, 4, &_binary_m5_mqa_sparse_mask_gaudi2_o_start, &_binary_m5_mqa_sparse_mask_gaudi2_o_end};
    if (!in || in->outputTensorNr < 1) return GLUE_FAILED;
    const auto& mg = in->outputTensors[0].geometry;
    if (mg.maxSizes[0] % 128) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t idx[1] = {mg.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5RowQuantF8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {E8, F};
    const Spec s{1, 2, it, ot, 0, &_binary_m5_row_quant_f8_gaudi2_o_start, &_binary_m5_row_quant_f8_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& xg = in->inputTensors[0].geometry;
    if (xg.maxSizes[0] % 64) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {xg.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5WideReadNormF8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, F, B}, ot[] = {B, E8, F};
    const Spec s{3, 3, it, ot, 4, &_binary_m5_wide_read_norm_f8_gaudi2_o_start, &_binary_m5_wide_read_norm_f8_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5ClampedRelu2F8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B}, ot[] = {E8, F};
    const Spec s{1, 2, it, ot, 4, &_binary_m5_clamped_relu2_f8_gaudi2_o_start, &_binary_m5_clamped_relu2_f8_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& xg = in->inputTensors[0].geometry;
    if (xg.maxSizes[0] % 256) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[1] = {xg.maxSizes[1]};
    return glue(in, out, s, 1, idx);
}

GlueCodeReturn M5GdpChunk16PrepGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {B, B, F, F}, ot[] = {B, B, B, B, B, B, F, F, F};
    const Spec s{4, 9, it, ot, 0, &_binary_m5_gdp_chunk16_prep_gaudi2_o_start, &_binary_m5_gdp_chunk16_prep_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const auto& qg = in->inputTensors[0].geometry;
    if (qg.maxSizes[1] % 16) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t idx[2] = {24, qg.maxSizes[1] / 16};
    return glue(in, out, s, 2, idx);
}

GlueCodeReturn M5GdpChunk16WyGaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    static const TensorDataType it[] = {F, F, F, F}, ot[] = {B, B};
    const Spec s{4, 2, it, ot, 0, &_binary_m5_gdp_chunk16_wy_gaudi2_o_start, &_binary_m5_gdp_chunk16_wy_gaudi2_o_end};
    if (!in || in->inputTensorNr < 1) return GLUE_FAILED;
    const uint64_t idx[1] = {in->inputTensors[0].geometry.maxSizes[2]};
    return glue(in, out, s, 1, idx);
}
