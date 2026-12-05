// SPDX-License-Identifier: Apache-2.0
// Shared GDN/attention prefill glue used by both Qwen3.5/Qwen3.8-27B and Qwen4 families.
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

struct AttnQkvPrepBf16Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_attn_qkv_prep_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};

struct AttnQkvPrepF8Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_attn_qkv_prep_f8_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};

struct GdnPrefillDecayPrepBf16Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_gdn_prefill_decay_prep_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};
