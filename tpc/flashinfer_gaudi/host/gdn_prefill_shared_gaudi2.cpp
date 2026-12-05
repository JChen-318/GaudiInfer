// SPDX-License-Identifier: Apache-2.0
#include "gdn_prefill_shared_gaudi2.hpp"

#include <cstring>
#include <initializer_list>

extern unsigned char _binary_attn_qkv_prep_bf16_gaudi2_o_start;
extern unsigned char _binary_attn_qkv_prep_bf16_gaudi2_o_end;
extern unsigned char _binary_attn_qkv_prep_f8_gaudi2_o_start;
extern unsigned char _binary_attn_qkv_prep_f8_gaudi2_o_end;
extern unsigned char _binary_gdn_prefill_decay_prep_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_prefill_decay_prep_bf16_gaudi2_o_end;

namespace {
using namespace tpc_lib_api;
bool Is(const Tensor& t, TensorDataType type, std::initializer_list<uint64_t> sizes)
{
    if (t.geometry.dataType != type || t.geometry.dims != sizes.size()) return false;
    unsigned d = 0;
    for (uint64_t s : sizes)
        if (t.geometry.maxSizes[d++] != s) return false;
    return true;
}
void Map(TensorAccessPattern& pattern, unsigned dim, unsigned indexDim, int a, int first, int last)
{
    pattern.mapping[dim].indexSpaceDim = indexDim;
    pattern.mapping[dim].a = a;
    pattern.mapping[dim].start_b = first;
    pattern.mapping[dim].end_b = last;
}
GlueCodeReturn Elf(HabanaKernelInstantiation* out, unsigned char* begin, unsigned char* end)
{
    const unsigned size = static_cast<unsigned>(end - begin);
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, begin, size);
    return GLUE_SUCCESS;
}

GlueCodeReturn AttnQkvPrepDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out,
                                      TensorDataType kv_type, unsigned char* elf, unsigned char* elf_end)
{
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 4) { in->outputTensorNr = 4; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& qkv = in->inputTensors[0].geometry;
    const auto& qn = in->inputTensors[1].geometry;
    const auto& kn = in->inputTensors[2].geometry;
    const auto& cs = in->inputTensors[3].geometry;
    const auto& sn = in->inputTensors[4].geometry;
    const auto& qo = in->outputTensors[0].geometry;
    const auto& go = in->outputTensors[1].geometry;
    const auto& ko = in->outputTensors[2].geometry;
    const auto& vo = in->outputTensors[3].geometry;
    if (qkv.dataType != DATA_BF16 || qn.dataType != DATA_BF16 || kn.dataType != DATA_BF16 ||
        cs.dataType != DATA_F32 || sn.dataType != DATA_F32)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (qo.dataType != DATA_BF16 || go.dataType != DATA_BF16 || ko.dataType != kv_type || vo.dataType != kv_type)
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (qkv.dims != 2 || qo.dims != 3 || ko.dims != 3) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t W = qkv.maxSizes[0], R = qkv.maxSizes[1];
    const uint64_t NH = qo.maxSizes[1], KV = ko.maxSizes[2];
    if (!R || !NH || !KV || W != NH * 512 + KV * 512) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->inputTensors[1], DATA_BF16, {256}) || !Is(in->inputTensors[2], DATA_BF16, {256}) ||
        !Is(in->inputTensors[3], DATA_F32, {32, R}) || !Is(in->inputTensors[4], DATA_F32, {32, R}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->outputTensors[0], DATA_BF16, {256, NH, R}) ||
        !Is(in->outputTensors[1], DATA_BF16, {NH * 256, R}) ||
        !Is(in->outputTensors[2], kv_type, {256, R, KV}) ||
        !Is(in->outputTensors[3], kv_type, {256, R, KV}))
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    float eps = 1e-6f;
    if (in->nodeParams.nodeParams && in->nodeParams.nodeParamsSize == sizeof(float))
        std::memcpy(&eps, in->nodeParams.nodeParams, sizeof(float));
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = R;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, static_cast<int>(W) - 1);
    Map(out->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    out->inputTensorAccessPattern[1].allRequired = true;
    out->inputTensorAccessPattern[2].allRequired = true;
    Map(out->inputTensorAccessPattern[3], 0, 0, 0, 0, 31);
    Map(out->inputTensorAccessPattern[3], 1, 0, 1, 0, 0);
    Map(out->inputTensorAccessPattern[4], 0, 0, 0, 0, 31);
    Map(out->inputTensorAccessPattern[4], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 255);
    Map(out->outputTensorAccessPattern[0], 1, 0, 0, 0, static_cast<int>(NH) - 1);
    Map(out->outputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, static_cast<int>(NH * 256) - 1);
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    for (unsigned o = 2; o < 4; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 255);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
        Map(out->outputTensorAccessPattern[o], 2, 0, 0, 0, static_cast<int>(KV) - 1);
    }
    out->kernel.paramsNr = 1;
    std::memcpy(out->kernel.scalarParams, &eps, sizeof(float));
    return Elf(out, elf, elf_end);
}
}  // namespace

GlueCodeReturn AttnQkvPrepBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    return AttnQkvPrepDefinitions(in, out, DATA_BF16, &_binary_attn_qkv_prep_bf16_gaudi2_o_start,
                                  &_binary_attn_qkv_prep_bf16_gaudi2_o_end);
}

GlueCodeReturn AttnQkvPrepF8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    return AttnQkvPrepDefinitions(in, out, DATA_F8_143, &_binary_attn_qkv_prep_f8_gaudi2_o_start,
                                  &_binary_attn_qkv_prep_f8_gaudi2_o_end);
}

GlueCodeReturn GdnPrefillDecayPrepBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    if (in->inputTensorNr != 4) { in->inputTensorNr = 4; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 8) { in->outputTensorNr = 8; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& kk = in->inputTensors[0].geometry;
    const auto& cum = in->inputTensors[2].geometry;
    if (kk.dataType != DATA_BF16 || kk.dims != 3 || kk.maxSizes[0] != 128 || kk.maxSizes[1] != 32)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (cum.dataType != DATA_F32 || cum.dims != 2 || cum.maxSizes[0] != 64) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t BV = cum.maxSizes[1], BK = kk.maxSizes[2];
    if (!BK || !BV || (BV % BK) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->inputTensors[1], DATA_BF16, {128, 32, BK}) ||
        !Is(in->inputTensors[3], DATA_F32, {64, BV}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    for (unsigned o = 0; o < 3; ++o)
        if (!Is(in->outputTensors[o], DATA_BF16, {128, 32, BV})) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    for (unsigned o = 3; o < 7; ++o)
        if (!Is(in->outputTensors[o], DATA_BF16, {64, BV})) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    if (!Is(in->outputTensors[7], DATA_F32, {1, 1, BV})) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = BV;
    out->inputTensorAccessPattern[0].allRequired = true;
    out->inputTensorAccessPattern[1].allRequired = true;
    for (unsigned i : {2u, 3u}) {
        Map(out->inputTensorAccessPattern[i], 0, 0, 0, 0, 63);
        Map(out->inputTensorAccessPattern[i], 1, 0, 1, 0, 0);
    }
    for (unsigned o = 0; o < 3; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 0, 0, 31);
        Map(out->outputTensorAccessPattern[o], 2, 0, 1, 0, 0);
    }
    for (unsigned o = 3; o < 7; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 63);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
    }
    Map(out->outputTensorAccessPattern[7], 0, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[7], 1, 0, 0, 0, 0);
    Map(out->outputTensorAccessPattern[7], 2, 0, 1, 0, 0);
    out->kernel.paramsNr = 0;
    return Elf(out, &_binary_gdn_prefill_decay_prep_bf16_gaudi2_o_start, &_binary_gdn_prefill_decay_prep_bf16_gaudi2_o_end);
}
