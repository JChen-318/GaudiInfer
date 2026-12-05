// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

struct GdnTreeConvPrepBf16Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_gdn_tree_conv_prep_bf16_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};

struct GdnTreeVerifyF32Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_gdn_tree_verify_f32_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};

struct GdnTreeWyodF32Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_gdn_tree_wyod_f32_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};

struct GdnTreeCommitF32Gaudi2 {
    static constexpr const char* name = "flashinfer_gaudi_gdn_tree_commit_f32_gaudi2";
    tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* in,
                                                 tpc_lib_api::HabanaKernelInstantiation* out);
};
