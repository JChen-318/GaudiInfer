// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tpc_kernel_lib_interface.h"

#define Q4E_DECL(Class, Guid) \
    struct Class { \
        static constexpr const char* name = Guid; \
        tpc_lib_api::GlueCodeReturn GetGcDefinitions( \
            tpc_lib_api::HabanaKernelParams* in, tpc_lib_api::HabanaKernelInstantiation* out); \
    };

Q4E_DECL(Q4eHcNormBf16Gaudi2,        "custom_q4e_hc_norm_bf16_gaudi2")
Q4E_DECL(Q4eHcMixBf16Gaudi2,         "custom_q4e_hc_mix_bf16_gaudi2")
Q4E_DECL(Q4eHcInjectBf16Gaudi2,      "custom_q4e_hc_inject_bf16_gaudi2")
Q4E_DECL(Q4ePleGateBf16Gaudi2,       "custom_q4e_ple_gate_bf16_gaudi2")
Q4E_DECL(Q4ePleConvBf16Gaudi2,       "custom_q4e_ple_conv_bf16_gaudi2")
Q4E_DECL(Q4eGdnNormSigBf16Gaudi2,    "custom_q4e_gdn_norm_sig_bf16_gaudi2")
Q4E_DECL(Q4eRoute512Gaudi2,          "custom_q4e_route512_gaudi2")
Q4E_DECL(Q4eMoeUpNvf4Gaudi2,         "custom_q4e_moe_up_nvf4_gaudi2")
Q4E_DECL(Q4eMoeDnNvf4Gaudi2,         "custom_q4e_moe_dn_nvf4_gaudi2")
Q4E_DECL(Q4eMoeCombineHcBf16Gaudi2,  "custom_q4e_moe_combine_hc_bf16_gaudi2")
Q4E_DECL(Q4eQsaIdxPrepBf16Gaudi2,    "custom_q4e_qsa_idx_prep_bf16_gaudi2")
Q4E_DECL(Q4eQsaScoreGaudi2,          "custom_q4e_qsa_score_gaudi2")
Q4E_DECL(Q4eQsaGatherKvBf16Gaudi2,   "custom_q4e_qsa_gather_kv_bf16_gaudi2")
Q4E_DECL(Q4eQsaMaskBf16Gaudi2,       "custom_q4e_qsa_mask_bf16_gaudi2")
Q4E_DECL(Q4eKvCommitBf16Gaudi2,      "custom_q4e_kv_commit_bf16_gaudi2")
Q4E_DECL(Q4eHcMeanBf16Gaudi2,        "custom_q4e_hc_mean_bf16_gaudi2")
Q4E_DECL(Q4eGdnDecayInv64Bf16Gaudi2, "custom_q4e_gdn_decay_inv64_bf16_gaudi2")
Q4E_DECL(Q4eRowQuantF8Gaudi2,        "custom_q4e_row_quant_f8_gaudi2")
Q4E_DECL(Q4eGdnDeltaSubBf16Gaudi2,   "custom_q4e_gdn_delta_sub_bf16_gaudi2")
Q4E_DECL(Q4eGdnStateUpdF32Bf16Gaudi2,"custom_q4e_gdn_state_upd_f32_bf16_gaudi2")
Q4E_DECL(Q4eGdnBaPrepF32Gaudi2,      "custom_q4e_gdn_ba_prep_f32_gaudi2")
Q4E_DECL(Q4eGdnConvQkvzBf16Gaudi2,    "custom_q4e_gdn_conv_qkvz_bf16_gaudi2")
Q4E_DECL(Q4eGdnNormSigQ8Gaudi2,       "custom_q4e_gdn_norm_sig_q8_gaudi2")
Q4E_DECL(Q4eQsaBscToMaskBf16Gaudi2,   "custom_q4e_qsa_bsc_to_mask_bf16_gaudi2")
Q4E_DECL(Q4eHcMixQ8Bf16Gaudi2,        "custom_q4e_hc_mix_q8_bf16_gaudi2")
Q4E_DECL(Q4eHcSiluQtrBf16Gaudi2,      "custom_q4e_hc_silu_qtr_bf16_gaudi2")
Q4E_DECL(Q4eQsaGateQ8Gaudi2,          "custom_q4e_qsa_gate_q8_gaudi2")
Q4E_DECL(Q4eGdnConvQkvzF8sBf16Gaudi2, "custom_q4e_gdn_conv_qkvz_f8s_bf16_gaudi2")
Q4E_DECL(Q4eGdnNormSigQ8F8sGaudi2,    "custom_q4e_gdn_norm_sig_q8_f8s_gaudi2")
Q4E_DECL(Q4eHcInjectF8sBf16Gaudi2,    "custom_q4e_hc_inject_f8s_bf16_gaudi2")
Q4E_DECL(Q4eHcInjV8Bf16Gaudi2,        "custom_q4e_hc_inj_v8_bf16_gaudi2")
Q4E_DECL(Q4eQsaRowThrGaudi2,          "custom_q4e_qsa_row_thr_gaudi2")
Q4E_DECL(Q4eQsaTileSelectGaudi2,      "custom_q4e_qsa_tile_select_gaudi2")
Q4E_DECL(Q4eQsaTileMaskBf16Gaudi2,    "custom_q4e_qsa_tile_mask_bf16_gaudi2")
Q4E_DECL(Q4eQsaTileGatherKvBf16Gaudi2,"custom_q4e_qsa_tile_gather_kv_bf16_gaudi2")
Q4E_DECL(Q4eHcInjectNormBf16Gaudi2,  "custom_q4e_hc_inject_norm_bf16_gaudi2")
Q4E_DECL(Q4mHcInjectNormQ8Bf16Gaudi2,"custom_q4m_hc_inject_norm_q8_bf16_gaudi2")
Q4E_DECL(Q4mGdnWidenVbBf16Gaudi2,    "custom_q4m_gdn_widen_vb_bf16_gaudi2")
Q4E_DECL(Q4mGdnStateUpdBf16Gaudi2,   "custom_q4m_gdn_state_upd_bf16_gaudi2")
Q4E_DECL(Q4mQsaScoreBf16Gaudi2,      "custom_q4m_qsa_score_bf16_gaudi2")
Q4E_DECL(Q4mQsaScoreTilemaxBf16Gaudi2,"custom_q4m_qsa_score_tilemax_bf16_gaudi2")
Q4E_DECL(Q4mGdnDecayX16Bf16Gaudi2,   "custom_q4m_gdn_decay_x16_bf16_gaudi2")
Q4E_DECL(Q4eHcSiluQtrF8sQ8Bf16Gaudi2,"custom_q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2")
Q4E_DECL(Q4eHcMixQ8F8sBf16Gaudi2,    "custom_q4e_hc_mix_q8_f8s_bf16_gaudi2")
Q4E_DECL(Q4mHcInjectNormF8sQ8Bf16Gaudi2,"custom_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2")

#undef Q4E_DECL
