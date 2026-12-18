// SPDX-License-Identifier: Apache-2.0
// Glue for Mistral 5 (NemoChonk) Gaudi2 TPC kernels (kernels/m5_*.c).
#pragma once
#include "gc_interface.h"
#include "tpc_kernel_lib_interface.h"

#define M5_KERNEL(CLASS, GUID)                                                                     \
    class CLASS {                                                                                  \
    public:                                                                                        \
        static constexpr const char* name = GUID;                                                  \
        tpc_lib_api::GlueCodeReturn GetGcDefinitions(tpc_lib_api::HabanaKernelParams* params,      \
                                                     tpc_lib_api::HabanaKernelInstantiation* instance); \
    };

M5_KERNEL(M5WideReadNormGaudi2,    "custom_m5_wide_read_norm_gaudi2")
M5_KERNEL(M5WideWriteGaudi2,       "custom_m5_wide_write_gaudi2")
M5_KERNEL(M5ClampedRelu2Gaudi2,    "custom_m5_clamped_relu2_gaudi2")
M5_KERNEL(M5Route512Gaudi2,        "custom_m5_route512_gaudi2")
M5_KERNEL(M5MoeUpMxfp4Gaudi2,      "custom_m5_moe_up_mxfp4_gaudi2")
M5_KERNEL(M5MoeDnMxfp4Gaudi2,      "custom_m5_moe_dn_mxfp4_gaudi2")
M5_KERNEL(M5MoeCombineNormGaudi2,  "custom_m5_moe_combine_norm_gaudi2")
M5_KERNEL(M5Mxfp4DeqBf16Gaudi2,    "custom_m5_mxfp4_deq_bf16_gaudi2")
M5_KERNEL(M5GdpConvSiluGaudi2,     "custom_m5_gdp_conv_silu_gaudi2")
M5_KERNEL(M5GdpRecurF32Gaudi2,     "custom_m5_gdp_recur_f32_gaudi2")
M5_KERNEL(M5GdpOnormGaudi2,        "custom_m5_gdp_onorm_gaudi2")
M5_KERNEL(M5LayernormGaudi2,       "custom_m5_layernorm_gaudi2")
M5_KERNEL(M5KvCommitGaudi2,        "custom_m5_kv_commit_gaudi2")
M5_KERNEL(M5IdxScoreGaudi2,        "custom_m5_idx_score_gaudi2")
M5_KERNEL(M5MqaGatherKvGaudi2,     "custom_m5_mqa_gather_kv_gaudi2")
M5_KERNEL(M5MqaMaskGaudi2,         "custom_m5_mqa_mask_gaudi2")
M5_KERNEL(M5MqaSparseMaskGaudi2,   "custom_m5_mqa_sparse_mask_gaudi2")
M5_KERNEL(M5RowQuantF8Gaudi2,      "custom_m5_row_quant_f8_gaudi2")
M5_KERNEL(M5WideReadNormF8Gaudi2,  "custom_m5_wide_read_norm_f8_gaudi2")
M5_KERNEL(M5ClampedRelu2F8Gaudi2,  "custom_m5_clamped_relu2_f8_gaudi2")
M5_KERNEL(M5GdpChunk16PrepGaudi2,  "custom_m5_gdp_chunk16_prep_gaudi2")
M5_KERNEL(M5GdpChunk16WyGaudi2,    "custom_m5_gdp_chunk16_wy_gaudi2")

#undef M5_KERNEL
