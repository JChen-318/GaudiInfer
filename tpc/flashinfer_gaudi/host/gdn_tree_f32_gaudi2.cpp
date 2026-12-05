// SPDX-License-Identifier: Apache-2.0
#include "gdn_tree_f32_gaudi2.hpp"

#include <cstring>
#include <initializer_list>

extern unsigned char _binary_gdn_tree_conv_prep_bf16_gaudi2_o_start;
extern unsigned char _binary_gdn_tree_conv_prep_bf16_gaudi2_o_end;
extern unsigned char _binary_gdn_tree_verify_f32_gaudi2_o_start;
extern unsigned char _binary_gdn_tree_verify_f32_gaudi2_o_end;
extern unsigned char _binary_gdn_tree_wyod_f32_gaudi2_o_start;
extern unsigned char _binary_gdn_tree_wyod_f32_gaudi2_o_end;
extern unsigned char _binary_gdn_tree_commit_f32_gaudi2_o_start;
extern unsigned char _binary_gdn_tree_commit_f32_gaudi2_o_end;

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
}  // namespace

GlueCodeReturn GdnTreeConvPrepBf16Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    if (in->inputTensorNr != 3) { in->inputTensorNr = 3; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& seq = in->inputTensors[0].geometry;
    const auto& xout = in->outputTensors[0].geometry;
    const auto& vout = in->outputTensors[1].geometry;
    if (seq.dataType != DATA_BF16 || seq.dims != 2 || seq.maxSizes[1] < 4) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t C = seq.maxSizes[0], N = seq.maxSizes[1] - 3;
    if (!C || (C % 128) != 0 || !N || N > 32) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->inputTensors[1], DATA_BF16, {C, 4}) || !Is(in->inputTensors[2], DATA_I32, {N, 7}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (xout.dataType != DATA_F32 || xout.dims != 3 || xout.maxSizes[0] != 128 || xout.maxSizes[1] != 2 * N)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    if (vout.dataType != DATA_F32 || vout.dims != 3 || vout.maxSizes[0] != 128 || vout.maxSizes[2] != N)
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const uint64_t HK = xout.maxSizes[2], HV = vout.maxSizes[1];
    if (!HK || !HV || (HV % HK) != 0 || (2 * HK + HV) * 128 != C) return GLUE_INCOMPATIBLE_OUTPUT_SIZE;
    const int rep = static_cast<int>(HV / HK);

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = HK;
    for (unsigned i = 0; i < 3; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 0, 0, 0, static_cast<int>(2 * N) - 1);
    Map(out->outputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[1], 1, 0, rep, 0, rep - 1);
    Map(out->outputTensorAccessPattern[1], 2, 0, 0, 0, static_cast<int>(N) - 1);
    out->kernel.paramsNr = 0;
    return Elf(out, &_binary_gdn_tree_conv_prep_bf16_gaudi2_o_start, &_binary_gdn_tree_conv_prep_bf16_gaudi2_o_end);
}

GlueCodeReturn GdnTreeVerifyF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    if (in->inputTensorNr != 7) { in->inputTensorNr = 7; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto& sg = in->inputTensors[0].geometry;
    const auto& qg = in->inputTensors[1].geometry;
    const auto& vg = in->inputTensors[3].geometry;
    if (sg.dataType != DATA_F32 || sg.dims != 3 || sg.maxSizes[0] != 128 || sg.maxSizes[1] != 128 || !sg.maxSizes[2])
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (qg.dataType != DATA_F32 || qg.dims != 3 || qg.maxSizes[0] != 128 || !qg.maxSizes[1] || !qg.maxSizes[2] ||
        qg.maxSizes[2] > 32)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = sg.maxSizes[2], HK = qg.maxSizes[1], N = qg.maxSizes[2];
    if (HV % HK != 0 || vg.maxSizes[1] != HV) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->inputTensors[2], DATA_F32, {128, HK, N}) ||
        !Is(in->inputTensors[3], DATA_F32, {128, HV, N}) ||
        !Is(in->inputTensors[4], DATA_F32, {HV, N}) ||
        !Is(in->inputTensors[5], DATA_F32, {HV, N}) ||
        !Is(in->inputTensors[6], DATA_I32, {N, 7}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->outputTensors[0], DATA_F32, {128, HV, N}) ||
        !Is(in->outputTensors[1], DATA_F32, {128, HV, N}))
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = HV;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    for (unsigned i = 1; i < 7; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
        Map(out->outputTensorAccessPattern[o], 2, 0, 0, 0, static_cast<int>(N) - 1);
    }
    out->kernel.paramsNr = 0;
    return Elf(out, &_binary_gdn_tree_verify_f32_gaudi2_o_start, &_binary_gdn_tree_verify_f32_gaudi2_o_end);
}

GlueCodeReturn GdnTreeWyodF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    if (in->inputTensorNr != 6) { in->inputTensorNr = 6; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto* t = in->inputTensors;
    const auto& vg = t[4].geometry;
    const auto& gg = t[3].geometry;
    if (vg.dataType != DATA_F32 || vg.dims != 3 || vg.maxSizes[0] != 128 || !vg.maxSizes[1] || !vg.maxSizes[2] ||
        vg.maxSizes[2] > 32)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (gg.dataType != DATA_F32 || gg.dims != 3 || !gg.maxSizes[2]) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t HV = vg.maxSizes[1], N = vg.maxSizes[2], HK = gg.maxSizes[2];
    if (HV % HK != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t REP = HV / HK;
    if (!Is(t[0], DATA_F32, {HV, N}) ||
        !Is(t[1], DATA_F32, {HV, N}) ||
        !Is(t[2], DATA_F32, {REP * 128, 2 * N, HK}) ||
        !Is(t[3], DATA_F32, {2 * N, 2 * N, HK}) ||
        !Is(t[5], DATA_I32, {N, 7}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->outputTensors[0], DATA_F32, {128, HV, N}) ||
        !Is(in->outputTensors[1], DATA_F32, {128, HV, N}))
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = HV;  // 48 value heads = 2 exact waves on 24 TPCs
    for (unsigned i = 0; i < 6; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    for (unsigned o = 0; o < 2; ++o) {
        Map(out->outputTensorAccessPattern[o], 0, 0, 0, 0, 127);
        Map(out->outputTensorAccessPattern[o], 1, 0, 1, 0, 0);
        Map(out->outputTensorAccessPattern[o], 2, 0, 0, 0, static_cast<int>(N) - 1);
    }
    out->kernel.paramsNr = 0;
    return Elf(out, &_binary_gdn_tree_wyod_f32_gaudi2_o_start, &_binary_gdn_tree_wyod_f32_gaudi2_o_end);
}

GlueCodeReturn GdnTreeCommitF32Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out)
{
    if (in->inputTensorNr != 5) { in->inputTensorNr = 5; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 1) { in->outputTensorNr = 1; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    const auto* t = in->inputTensors;
    const auto& sg = t[0].geometry;
    const auto& dg = t[2].geometry;
    if (sg.dataType != DATA_F32 || sg.dims != 3 || sg.maxSizes[0] != 128 || sg.maxSizes[1] != 128 ||
        sg.maxSizes[2] == 0 || sg.maxSizes[2] % 48 != 0)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t NG = sg.maxSizes[2] / 48;
    if (dg.dataType != DATA_F32 || dg.dims != 4 || dg.maxSizes[0] != 128 || dg.maxSizes[1] != 48 ||
        dg.maxSizes[2] == 0 || dg.maxSizes[2] > 32 || dg.maxSizes[3] != NG)
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t N = dg.maxSizes[2];
    if (!Is(t[1], DATA_F32, {128, 2 * N, 16, NG}) ||
        !Is(t[3], DATA_F32, {48, N, NG}) ||
        !Is(t[4], DATA_I32, {33}))
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    if (!Is(in->outputTensors[0], DATA_F32, {128, 128, NG * 48}))
        return GLUE_INCOMPATIBLE_OUTPUT_SIZE;

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = NG * 48;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[0], 1, 0, 0, 0, 127);
    Map(out->inputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    for (unsigned i = 1; i < 5; ++i) out->inputTensorAccessPattern[i].allRequired = true;
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[0], 1, 0, 0, 0, 127);
    Map(out->outputTensorAccessPattern[0], 2, 0, 1, 0, 0);
    out->kernel.paramsNr = 0;
    return Elf(out, &_binary_gdn_tree_commit_f32_gaudi2_o_start, &_binary_gdn_tree_commit_f32_gaudi2_o_end);
}
