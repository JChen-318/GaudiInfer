// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tpc_kernel_lib_interface.h"

struct Q4eRowQuantF8Gaudi2 {
    static constexpr const char* name = "custom_q4e_row_quant_f8_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(
        tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out);
};
