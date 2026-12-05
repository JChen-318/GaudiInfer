// SPDX-License-Identifier: Apache-2.0
// Shared row-wise BF16 -> FP8 (E4M3) quantizer glue used across models (ops, dspeed, qwen4).
#include <cstring>
#include "row_quant_f8_gaudi2.hpp"

extern unsigned char _binary_q4e_row_quant_f8_gaudi2_o_start;
extern unsigned char _binary_q4e_row_quant_f8_gaudi2_o_end;

namespace {
using namespace tpc_lib_api;

void Map(TensorAccessPattern& pattern, unsigned dim, unsigned indexDim, int a, int first, int last) {
    pattern.allRequired = false;
    pattern.mapping[dim].indexSpaceDim = indexDim;
    pattern.mapping[dim].a = a;
    pattern.mapping[dim].start_b = first;
    pattern.mapping[dim].end_b = last;
}
}  // namespace

GlueCodeReturn Q4eRowQuantF8Gaudi2::GetGcDefinitions(HabanaKernelParams* in, HabanaKernelInstantiation* out) {
    if (!in || !out) return GLUE_FAILED;
    if (in->inputTensorNr != 1) { in->inputTensorNr = 1; return GLUE_INCOMPATIBLE_INPUT_COUNT; }
    if (in->outputTensorNr != 2) { in->outputTensorNr = 2; return GLUE_INCOMPATIBLE_OUTPUT_COUNT; }
    if (in->inputTensors[0].geometry.dataType != DATA_BF16) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (in->outputTensors[0].geometry.dataType != DATA_F8_143) return GLUE_INCOMPATIBLE_DATA_TYPE;
    if (in->outputTensors[1].geometry.dataType != DATA_F32) return GLUE_INCOMPATIBLE_DATA_TYPE;
    const auto& x = in->inputTensors[0].geometry;
    if (x.dims != 2 || x.maxSizes[0] == 0 || (x.maxSizes[0] % 64) != 0) return GLUE_INCOMPATIBLE_INPUT_SIZE;
    const uint64_t K = x.maxSizes[0], M = x.maxSizes[1];
    out->kernel.paramsNr = 0;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = M;
    out->inputTensorAccessPattern[0].allRequired = true;
    out->outputTensorAccessPattern[0].allRequired = true;
    out->outputTensorAccessPattern[1].allRequired = true;
    Map(out->inputTensorAccessPattern[0], 0, 0, 0, 0, int(K - 1));
    Map(out->inputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[0], 0, 0, 0, 0, int(K - 1));
    Map(out->outputTensorAccessPattern[0], 1, 0, 1, 0, 0);
    Map(out->outputTensorAccessPattern[1], 0, 0, 0, 0, int(in->outputTensors[1].geometry.maxSizes[0] - 1));
    Map(out->outputTensorAccessPattern[1], 1, 0, 1, 0, 0);
    const unsigned size = unsigned(&_binary_q4e_row_quant_f8_gaudi2_o_end - &_binary_q4e_row_quant_f8_gaudi2_o_start);
    const unsigned capacity = out->kernel.elfSize;
    out->kernel.elfSize = size;
    if (capacity < size) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, &_binary_q4e_row_quant_f8_gaudi2_o_start, size);
    return GLUE_SUCCESS;
}
