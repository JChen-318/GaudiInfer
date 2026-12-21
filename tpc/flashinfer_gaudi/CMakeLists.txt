# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.18)
project(flashinfer_gaudi_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_program(TPC_COMPILER tpc-clang REQUIRED)
find_program(ELF_OBJCOPY objcopy REQUIRED)
set(TPC_INCLUDE_DIR "/usr/lib/habanatools/include" CACHE PATH "TPC compiler include directory")
set(HABANA_INCLUDE_DIR "/usr/include/habanalabs" CACHE PATH "Gaudi host API include directory")

set(TPC_EMBEDDED_OBJECTS)
set(TPC_DIRECT_QWEN35)
set(TPC_DIRECT_QWEN4_MOE)
set(TPC_DIRECT_QWEN4_EXP)
set(TPC_DIRECT_INKLING)
set(TPC_DIRECT_H3)
set(TPC_DIRECT_MISTRAL5)
set(TPC_DIRECT_MUSE15)
set(WY_EXTRA "" CACHE STRING "extra tpc-clang flags for experiments")
separate_arguments(WY_EXTRA)
foreach(KERNEL
        add_rmsnorm_quant_bf16_gaudi2
        add_rmsnorm_quant_bf16_gaudi2_dq
        add_rmsnorm_quant_bf16_gaudi2_no_norm
        add_rmsnorm_quant_bf16_gaudi2_small
        attn_qkv_prep_bf16_gaudi2
        attn_qkv_prep_f8_gaudi2
        direct_attn_q_pack_bf16_gaudi2
        direct_attn_q_pack_f8_gaudi2
        direct_attn_tile_step_bf16_gaudi2
        direct_attn_tile_step_f8_gaudi2
        direct_conv_commit_bf16_gaudi2
        direct_dq_add_rmsnorm_quant_bf16_gaudi2
        direct_dq_add_rmsnorm_quant_dual_bf16_gaudi2
        direct_dq_attn_qkv_prep_bf16_gaudi2
        direct_dq_attn_qkv_prep_f8_gaudi2
        direct_dq_finalize_bf16_gaudi2
        direct_dq_mul_quant_bf16_gaudi2
        direct_dq_silu_bf16_gaudi2
        direct_dq_tree_attn_qkv_prep_bf16_gaudi2
        direct_dq_tree_attn_qkv_prep_f8_gaudi2
        direct_embed_norm_quant_bf16_gaudi2
        direct_gdn_ba_siluz_bf16_gaudi2
        direct_gdn_dq_spec_prep_bf16_gaudi2
        direct_gdn_dq_tree_prep_bf16_gaudi2
        direct_gdn_norm_mul_quant_bf16_gaudi2
        direct_kv_scatter_bf16_gaudi2
        direct_kv_scatter_f8_gaudi2
        direct_sigmoid_mul_quant_bf16_gaudi2
        direct_tree_attn_tile_step_bf16_gaudi2
        direct_tree_attn_tile_step_f8_gaudi2
        direct_tree_kv_commit_bf16_gaudi2
        direct_tree_kv_commit_f8_gaudi2
        dspeed_attn_merge_q8_bf16_gaudi2
        dspeed_attn_sm_bf16_gaudi2
        dspeed_bridge_gate_bf16_gaudi2
        dspeed_bridge_post_q8_bf16_gaudi2
        dspine_bridge_codes_bf16_gaudi2
        dspine_bridge_gate_bf16_gaudi2
        dspine_bridge_norm_bf16_gaudi2
        dspine_bridge_post_bf16_gaudi2
        dspine_qkv_prep_bf16_gaudi2
        gated_norm_quant_bf16_gaudi2
        gdn_mtp_wyo8_f32_gaudi2
        gdn_mtp_wyo_f32_gaudi2
        gdn_mtp_wyod8_f32_gaudi2
        gdn_mtp_wyod_f32_gaudi2
        gdn_packed_decode_f32_gaudi2
        gdn_prefill_conv_prep_bf16_gaudi2
        gdn_prefill_decay_prep_bf16_gaudi2
        gdn_prefill_gate_quant_bf16_gaudi2
        gdn_spec_prep_batch_bf16_gaudi2
        gdn_spec_prep_bf16_gaudi2
        gdn_state_commit_f32_gaudi2
        gdn_tree_commit_f32_gaudi2
        gdn_tree_conv_prep_bf16_gaudi2
        gdn_tree_verify_f32_gaudi2
        gdn_tree_wyod_f32_gaudi2
        h3_adaln_rmsnorm_quant_bf16_gaudi2
        h3_direct_attn_step_fp8_gaudi2
        h3_fast_softmax_fp8_gaudi2
        h3_gate_adaln_rmsnorm_quant_bf16_gaudi2
        h3_gate_residual_bf16_gaudi2
        h3_maxfree_exp_bf16_gaudi2
        h3_qk_norm_rope_bf16_gaudi2
        h3_qk_norm_rope_prep_bf16_gaudi2
        h3_quant_v256_bf16_gaudi2
        h3_row_quant_bf16_gaudi2
        h3_silu_mul_quant_dual_bf16_gaudi2
        h3_silu_mul_quant_dual_dq_bf16_gaudi2
        h3_vvae_bias_silu_mul_quant_dq_bf16_gaudi2
        h3_vvae_qk_norm_rope_bf16_gaudi2
        h3_vvae_rmsnorm_quant_bf16_gaudi2
        h3_vvae_scale_add_norm_quant_bf16_gaudi2
        ink_act_bf16_gaudi2
        ink_attn_far_step_gaudi2
        ink_attn_sm16_gaudi2
        ink_attn_sm16_near_gaudi2
        ink_attn_sm16b_gaudi2
        ink_attn_sm16f_gaudi2
        ink_attn_sm16fb_gaudi2
        ink_attn_sm16w_gaudi2
        ink_conv_bf16_gaudi2
        ink_conv_dyn_bf16_gaudi2
        ink_conv_dyn_hm2_bf16_gaudi2
        ink_conv_dyn_hm_bf16_gaudi2
        ink_conv_hm2_bf16_gaudi2
        ink_conv_hm_bf16_gaudi2
        ink_conv_resa_bf16_gaudi2
        ink_conv_resm_bf16_gaudi2
        ink_dattn_b_gaudi2
        ink_dattn_b_near_max_gaudi2
        ink_dattn_far_gaudi2
        ink_dattn_gaudi2
        ink_dattn_near_max_gaudi2
        ink_dattn_v_gaudi2
        ink_dattn_vf_gaudi2
        ink_dembed_gaudi2
        ink_dfar_acc3_gaudi2
        ink_dfar_acc_gaudi2
        ink_dfar_pv_gaudi2
        ink_dfar_sm_gaudi2
        ink_dgate_b_full_gaudi2
        ink_dgate_b_gaudi2
        ink_dgate_f32_gaudi2
        ink_dgate_far3_gaudi2
        ink_dgate_far_gaudi2
        ink_dgate_gaudi2
        ink_dgate_v_gaudi2
        ink_dgate_vf_gaudi2
        ink_dgram_gaudi2
        ink_dgram_msg_gaudi2
        ink_dmg_fgy_gaudi2
        ink_dmgn_gaudi2
        ink_dmgy_gaudi2
        ink_dmid_b_gaudi2
        ink_dmid_gaudi2
        ink_dmoe_dn9_mxf8_gaudi2
        ink_dmoe_dn9_nvf4_gaudi2
        ink_dmoe_up9_mxf8_gaudi2
        ink_dmoe_up9_nvf4_gaudi2
        ink_dnorm_f32p_gaudi2
        ink_dnorm_gaudi2
        ink_dnorm_msg_f32p_gaudi2
        ink_dnorm_msg_gaudi2
        ink_dpost_b_full_gaudi2
        ink_dpost_b_gaudi2
        ink_dpost_full_gaudi2
        ink_dpost_gaudi2
        ink_dpost_v_gaudi2
        ink_dpost_vf_gaudi2
        ink_droute1_b_gaudi2
        ink_droute1_gaudi2
        ink_dsoftcap_argmax_b_gaudi2
        ink_dsoftcap_argmax_gaudi2
        ink_dtail_rw_b_gaudi2
        ink_dtail_rw_dgram_gaudi2
        ink_dtail_rw_dgram_msg_gaudi2
        ink_dtail_rw_gaudi2
        ink_kv_commit_b4_gaudi2
        ink_kv_commit_bf16_gaudi2
        ink_kv_commit_d1_gaudi2
        ink_mg_gaudi2
        ink_mg_out_gaudi2
        ink_mg_out_lut_gaudi2
        ink_mg_out_pade_gaudi2
        ink_mix_f32p_gaudi2
        ink_mix_gaudi2
        ink_moe_combine_bf16_gaudi2
        ink_mxfp8_deq_bf16_gaudi2
        ink_nvf4_deq_bf16_gaudi2
        ink_pcopy_gaudi2
        ink_pfar_head_io_gaudi2
        ink_pgate_far_gaudi2
        ink_pgate_gaudi2
        ink_pnorm_gaudi2
        ink_prprep_gaudi2
        ink_prprep_tau_gaudi2
        ink_qprep_bf16_gaudi2
        ink_qprep_tau_bf16_gaudi2
        ink_rollback_gaudi2
        ink_route_gaudi2
        ink_rplan_dyn_slots_bf16_gaudi2
        ink_rplan_dyn_tab_bf16_gaudi2
        ink_rplan_hist_gaudi2
        ink_sgather_bf16_gaudi2
        ink_vmoe_dn_mxf8_gaudi2
        ink_vmoe_dn_nvf4_gaudi2
        ink_vmoe_plan_gaudi2
        ink_vmoe_up_mxf8_gaudi2
        ink_vmoe_up_nvf4_gaudi2
        ink_zero_gaudi2
        m5_argmax_f32_gaudi2
        m5_bf16_to_f32_gaudi2
        m5_clamped_relu2_f8_gaudi2
        m5_clamped_relu2_f8s_f8_gaudi2
        m5_clamped_relu2_gaudi2
        m5_embed_wide_gaudi2
        m5_fp8_rescale_bf16_gaudi2
        m5_fp8_rescale_q8_gaudi2
        m5_fp8_wide_write_gaudi2
        m5_gdp_chunk16_prep_gaudi2
        m5_gdp_chunk16_wy_gaudi2
        m5_gdp_conv_silu_batch_f8s_gaudi2
        m5_gdp_conv_silu_f8s_gaudi2
        m5_gdp_conv_silu_gaudi2
        m5_gdp_onorm_f8s_f8_gaudi2
        m5_gdp_onorm_gaudi2
        m5_gdp_recur_batch_f32_gaudi2
        m5_gdp_recur_f32_gaudi2
        m5_idx_score_gaudi2
        m5_idx_score_off_f8_gaudi2
        m5_idx_score_off_gaudi2
        m5_idx_topk2048_gaudi2
        m5_img_inject_wide_gaudi2
        m5_iq_quant_f8_gaudi2
        m5_kv_commit_gaudi2
        m5_layernorm_gaudi2
        m5_logits_topk_f32_gaudi2
        m5_moe_combine_norm_f8_gaudi2
        m5_moe_combine_norm_gaudi2
        m5_moe_dn_mxfp4_f8_gaudi2
        m5_moe_dn_mxfp4_f8_v32_gaudi2
        m5_moe_dn_mxfp4_f8_v4_gaudi2
        m5_moe_dn_mxfp4_gaudi2
        m5_moe_plan4_gaudi2
        m5_moe_planN_gaudi2
        m5_moe_up_mxfp4_f8_gaudi2
        m5_moe_up_mxfp4_f8_v32_gaudi2
        m5_moe_up_mxfp4_f8_v4_gaudi2
        m5_moe_up_mxfp4_gaudi2
        m5_mqa_gather_kv_gaudi2
        m5_mqa_mask_gaudi2
        m5_mqa_qkv_commit_f8ik_gaudi2
        m5_mqa_qkv_commit_f8s_gaudi2
        m5_mqa_softmax_gaudi2
        m5_mqa_sparse_mask_gaudi2
        m5_mtp_add_norm_f8_gaudi2
        m5_mtp_in_batch_f8_gaudi2
        m15_embed_norm_q8_gaudi2
        m15_embed_norm_q8_mm_gaudi2
        m15_post_add_norm_q8_gaudi2
        m15_qkv_prep_commit_gaudi2
        m15_attn_sm_tile_gaudi2
        m15_attn_sm_tile_f8_gaudi2
        m15_attn_sm_unm_f8_gaudi2
        m15_attn_sm_wrp_f8_gaudi2
        m15_attn_sm_caus_f8_gaudi2
        m15_attn_sm_1pass_f8_gaudi2
        m15_attn_sm_1pass_wrp_f8_gaudi2
        m15_attn_acc_gate_q8_gaudi2
        m15_attn_acc_gate_f8_gaudi2
        m15_swiglu_q8_gaudi2
        m15_lm_softcap_topk_gaudi2
        m15_df2_embed_gaudi2
        m15_df2_norm_f8s_q8_gaudi2
        m15_df2_gconv_q8_gaudi2
        m15_df2_ctx_kv_prep_f8s_gaudi2
        m15_df2_qkv_prep_f8s_gaudi2
        m15_df2_sm_gaudi2
        m15_df2_attn_merge_q8_gaudi2
        m15_df2_top16_part_gaudi2
        m15_df2_top16_part_f8s_gaudi2
        m15_df2_select_gaudi2
        m15_quant_rows_bf16_f8_gaudi2
        m15_sdpa_merge_gate_q8_gaudi2
        m15_pan_2tok_gaudi2
        m15_swiglu_2tok_gaudi2
        m15_qkv_fast_f8_gaudi2
        m15_vc_ctx_kv_raw_gaudi2
        m15_vc_copy_q_gaudi2
        m15_vc_blkmean_f8_gaudi2
        m15_vc_score_qk_gaudi2
        m15_vc_score_sm_gaudi2
        m15_vc_topk_sel_gaudi2
        m15_vc_gather_rerope_gaudi2
        m5_mtp_in_f8_gaudi2
        m5_mtp_res_dual_norm_f8_gaudi2
        m5_mxfp4_deq_bf16_gaudi2
        m5_pf_clamped_relu2_gaudi2
        m5_pf_combine_norm_gaudi2
        m5_pf_deq_sram_gaudi2
        m5_pf_gather_gaudi2
        m5_pf_gdp_seq1_gaudi2
        m5_pf_gdp_state_gaudi2
        m5_pf_hist_gaudi2
        m5_pf_idx_tilemax_f8_gaudi2
        m5_pf_idx_tilemax_gaudi2
        m5_pf_idx_topk2048_1tpc_gaudi2
        m5_pf_mqa_softmax_gaudi2
        m5_pf_rplan_base_gaudi2
        m5_pf_rplan_vec_gaudi2
        m5_route512_gaudi2
        m5_row_quant_f8_gaudi2
        m5_snap_commit_gaudi2
        m5_wide_read_dual_norm_f8_gaudi2
        m5_wide_read_norm_f8_gaudi2
        m5_wide_read_norm_gaudi2
        m5_wide_write_gaudi2
        masked_softmax_bf16_f8_gaudi2
        masked_softmax_bf16_gaudi2
        masked_softmax_bf16m_gaudi2
        masked_softmax_f16_gaudi2
        q35_rerank8_bf16_gaudi2
        q35_topk64_stats_f32_gaudi2
        q35_topk8_part_f8s_gaudi2
        q4e_argmax_f32_gaudi2
        q4e_argmax_v8_f32_gaudi2
        q4e_argmax_v8_f8s_gaudi2
        q4e_blk16_quant_f8_gaudi2
        q4e_conv_path_commit_bf16_gaudi2
        q4e_df2_attn_merge_bf16_gaudi2
        q4e_df2_attn_merge_q8_bf16_gaudi2
        q4e_df2_ctx_kv_prep_bf16_gaudi2
        q4e_df2_ctx_kv_prep_f8s_bf16_gaudi2
        q4e_df2_embed_bf16_gaudi2
        q4e_df2_fuse_succ_dv_gaudi2
        q4e_df2_fuse_succ_gaudi2
        q4e_df2_gconv_bf16_gaudi2
        q4e_df2_gconv_f8s_bf16_gaudi2
        q4e_df2_gconv_norm_bf16_gaudi2
        q4e_df2_gconv_q8_bf16_gaudi2
        q4e_df2_norm_bf16_gaudi2
        q4e_df2_norm_f8s_q8_bf16_gaudi2
        q4e_df2_qkv_prep_bf16_gaudi2
        q4e_df2_qkv_prep_f8s_bf16_gaudi2
        q4e_df2_select_gaudi2
        q4e_df2_sm_bf16_gaudi2
        q4e_df2_swiglu_bf16_gaudi2
        q4e_df2_swiglu_f8s_q8_bf16_gaudi2
        q4e_df2_top16_part_f8s_gaudi2
        q4e_df2_top16_part_gaudi2
        q4e_df2_tree16_gaudi2
        q4e_df2_vc_ctx_kv_raw_bf16_gaudi2
        q4e_df2_vc_ctx_kv_raw_f8s_bf16_gaudi2
        q4e_df2_vc_build_sel_gaudi2
        q4e_df2_vc_gather_rerope_gaudi2
        q4e_df2_vc_bsc_pool_gaudi2
        q4e_df2_vc_sm_topk_sel_gaudi2
        q4e_embed_hc_bf16_gaudi2
        q4e_fp8_rescale_bf16_gaudi2
        q4e_fp8_rescale_f32_gaudi2
        q4e_gdn_ba_prep_f32_gaudi2
        q4e_gdn_ba_v8_bf16_gaudi2
        q4e_gdn_chunk16_prep_f32_gaudi2
        q4e_gdn_chunk16_solve_bf16_gaudi2
        q4e_gdn_chunk16_solve_f8s_bf16_gaudi2
        q4e_gdn_chunk8_prep_f32_gaudi2
        q4e_gdn_chunk8_solve_bf16_gaudi2
        q4e_gdn_conv_qkvz_bf16_gaudi2
        q4e_gdn_conv_qkvz_f8s_bf16_gaudi2
        q4e_gdn_conv_rank16_commit_f32_gaudi2
        q4e_gdn_conv_step_bf16_gaudi2
        q4e_gdn_conv_v16_tree_bf16_gaudi2
        q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2
        q4e_gdn_conv_v8_bf16_gaudi2
        q4e_gdn_decay_inv64_bf16_gaudi2
        q4e_gdn_delta_sub_bf16_gaudi2
        q4e_gdn_norm_sig_bf16_gaudi2
        q4e_gdn_norm_sig_q8_f8s_gaudi2
        q4e_gdn_norm_sig_q8_gaudi2
        q4e_gdn_rank16_commit_f32_gaudi2
        q4e_gdn_rank8_commit_f32_gaudi2
        q4e_gdn_ssm_sig_bf16_gaudi2
        q4e_gdn_ssm_v8_bf16_gaudi2
        q4e_gdn_state_upd_f32_bf16_gaudi2
        q4e_hc_down_silu_bf16_gaudi2
        q4e_hc_inj_v8_bf16_gaudi2
        q4e_hc_inject_bf16_gaudi2
        q4e_hc_inject_f8s_bf16_gaudi2
        q4e_hc_inject_norm_bf16_gaudi2
        q4e_hc_inject_norm_f8s_bf16_gaudi2
        q4e_hc_inject_norm_f8s_q8_bf16_gaudi2
        q4e_hc_mean_bf16_gaudi2
        q4e_hc_mix_bf16_gaudi2
        q4e_hc_mix_q8_bf16_gaudi2
        q4e_hc_mix_q8_f8s_bf16_gaudi2
        q4e_hc_norm_bf16_gaudi2
        q4e_hc_silu_qtr_bf16_gaudi2
        q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2
        q4e_hc_up_mix_bf16_gaudi2
        q4e_img_scatter_bf16_gaudi2
        q4e_kv_commit_bf16_gaudi2
        q4e_kv_compact_bf16_gaudi2
        q4e_mlp_gsh_bf16_gaudi2
        q4e_mlp_shg_bf16_gaudi2
        q4e_moe_combine_hc_bf16_gaudi2
        q4e_moe_combine_hc_norm_bf16_gaudi2
        q4e_moe_combine_hc_norm_q8_bf16_gaudi2
        q4e_moe_dn_f8_m12_gaudi2
        q4e_moe_dn_f8_m1_gaudi2
        q4e_moe_dn_f8_m2_gaudi2
        q4e_moe_dn_f8_m4_gaudi2
        q4e_moe_dn_nvf4_gaudi2
        q4e_moe_dn_u4_m1_gaudi2
        q4e_moe_dn_u4_m2_gaudi2
        q4e_moe_dn_u4_m4_gaudi2
        q4e_moe_plan3_gaudi2
        q4e_moe_plan_hyb_gaudi2
        q4e_moe_plan_m12_gaudi2
        q4e_moe_up_f8_m12_row_gaudi2
        q4e_moe_up_f8_m1_gaudi2
        q4e_moe_up_f8_m1_row_gaudi2
        q4e_moe_up_f8_m2_gaudi2
        q4e_moe_up_f8_m2_row_gaudi2
        q4e_moe_up_f8_m4_gaudi2
        q4e_moe_up_f8_m4_row_gaudi2
        q4e_moe_up_nvf4_gaudi2
        q4e_moe_up_u4_m1_gaudi2
        q4e_moe_up_u4_m2_gaudi2
        q4e_moe_up_u4_m4_gaudi2
        q4e_pf_combine_hc_bf16_gaudi2
        q4e_pf_combine_hc_f8_gaudi2
        q4e_pf_combine_hc_f8b_gaudi2
        q4e_pf_combine_hc_norm_f8b_gaudi2
        q4e_pf_deq_sram_f8_gaudi2
        q4e_pf_deq_sram_gaudi2
        q4e_pf_gather_bf16_gaudi2
        q4e_pf_gather_f8_copy_gaudi2
        q4e_pf_gather_f8_gaudi2
        q4e_pf_hist_gaudi2
        q4e_pf_rplan_base_gaudi2
        q4e_pf_rplan_gaudi2
        q4e_pf_rplan_vec_gaudi2
        q4e_pf_swiglu_g_bf16_gaudi2
        q4e_pf_swiglu_g_f8_gaudi2
        q4e_pf_swiglu_g_f8b_gaudi2
        q4e_ple_conv_bf16_gaudi2
        q4e_ple_conv_v16_tree_bf16_gaudi2
        q4e_ple_gate_bf16_gaudi2
        q4e_qsa_bsc_to_mask_bf16_gaudi2
        q4e_qsa_gate_bf16_gaudi2
        q4e_qsa_gate_q8_gaudi2
        q4e_qsa_gate_v8_bf16_gaudi2
        q4e_qsa_gate_v8_q8_bf16_gaudi2
        q4e_qsa_gather_kv_bf16_gaudi2
        q4e_qsa_gather_kv_v16_tree_bf16_gaudi2
        q4e_qsa_idx_commit_bf16_gaudi2
        q4e_qsa_idx_prep_bf16_gaudi2
        q4e_qsa_idx_qonly_bf16_gaudi2
        q4e_qsa_mask_bf16_gaudi2
        q4e_qsa_qpack_v8_bf16_gaudi2
        q4e_qsa_row_thr_gaudi2
        q4e_qsa_score_gaudi2
        q4e_qsa_score_v16_max_gaudi2
        q4e_qsa_sm_bf16_gaudi2
        q4e_qsa_sm_v16_tree_bf16_gaudi2
        q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2
        q4e_qsa_sm_v8_bf16_gaudi2
        q4e_qsa_tile_gather_kv_bf16_gaudi2
        q4e_qsa_tile_mask_bf16_gaudi2
        q4e_qsa_tile_select_gaudi2
        q4e_qsa_topk512_gaudi2
        q4e_qsa_union_topk_v16_gaudi2
        q4e_qsa_utk_hist_gaudi2
        q4e_qsa_utk_merge_gaudi2
        q4e_qsa_utk_reduce_gaudi2
        q4e_qsa_utk_scatter_gaudi2
        q4e_route512_gaudi2
        q4e_route512_hist_gaudi2
        q4e_row_quant_f8_gaudi2
        q4e_sh_act_bf16_gaudi2
        q4e_sh_act_f8s_bf16_gaudi2
        q4e_taps_compact_bf16_gaudi2
        q4e_topk64_part_f8s_gaudi2
        q4e_v16_hmoe_gather_f8_gaudi2
        q4e_v16_hmoe_scatter_gaudi2
        q4e_v16_hmoe_swiglu_f8_gaudi2
        q4m_gdn_ba_v16_bf16_gaudi2
        q4m_gdn_chunk16_solve_raw_gaudi2
        q4m_gdn_commit_batch_f32_gaudi2
        q4m_gdn_conv_f8s_bf16_gaudi2
        q4m_gdn_conv_prep_v16_f8s_gaudi2
        q4m_gdn_decay_x16_bf16_gaudi2
        q4m_gdn_norm_sig_q8_f8s_gaudi2
        q4m_gdn_solve_norm_mk_gaudi2
        q4m_gdn_ssm_raw_t1_gaudi2
        q4m_gdn_state_upd_bf16_gaudi2
        q4m_gdn_widen_vb_bf16_gaudi2
        q4m_hc_down_inj_f8_gaudi2
        q4m_hc_down_v16_f8_gaudi2
        q4m_hc_fused_t1_gaudi2
        q4m_hc_fused_v_gaudi2
        q4m_hc_inj_mt_bf16_gaudi2
        q4m_hc_inject_norm_f8s_q8_bf16_gaudi2
        q4m_hc_inject_norm_q8_bf16_gaudi2
        q4m_hc_inject_norm_split_gaudi2
        q4m_hc_mix_q8_shg_f8s_bf16_gaudi2
        q4m_hc_silu_up_mix_q8_v4_gaudi2
        q4m_hc_up_mix_f8_gaudi2
        q4m_hc_up_mix_q8_t1_gaudi2
        q4m_moe_combine_p4_hc_norm_q8_gaudi2
        q4m_moe_combine_tap_hc_norm_q8_gaudi2
        q4m_moe_dn_f8b128_m12_gaudi2
        q4m_moe_dn_f8b128_m4_gaudi2
        q4m_moe_dn_t1_gaudi2
        q4m_moe_fused4_f8b128_gaudi2
        q4m_moe_fused_f8b128_gaudi2
        q4m_moe_plan256_gaudi2
        q4m_moe_plan_up_dn_mk_gaudi2
        q4m_moe_up_f8b128_m12_gaudi2
        q4m_moe_up_f8b128_m4_gaudi2
        q4m_moe_up_t1_gaudi2
        q4m_mtp_post_add_norm_q8_gaudi2
        q4m_mtp_pre_norm_q8_gaudi2
        q4m_pf_combine_hc_norm_bf16_gaudi2
        q4m_pf_deq_f8b128_bf16_gaudi2
        q4m_pf_deq_f8b128_f8_gaudi2
        q4m_pf_gather_f8_gaudi2
        q4m_pf_gdn_merge128_sram_gaudi2
        q4m_pf_gdn_sram_upd_gaudi2
        q4m_pf_gdn_sub_add_bf16_gaudi2
        q4m_pf_qsa_pack_iq_s2_bf16_gaudi2
        q4m_pf_qsa_score_tilemax_sram_gaudi2
        q4m_pf_qsa_tile_select_bf16_gaudi2
        q4m_pf_swiglu_bf16_gaudi2
        q4m_pf_swiglu_f8_gaudi2
        q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2
        q4m_qsa_score_bf16_gaudi2
        q4m_qsa_score_off_gaudi2
        q4m_qsa_score_tilemax_bf16_gaudi2
        q4m_qsa_tk512_hist_gaudi2
        q4m_qsa_tk512_merge_gaudi2
        q4m_qsa_tk512_reduce_gaudi2
        q4m_qsa_tk512_scatter_gaudi2
        q4m_route256_gaudi2
        q4m_route256_hist_gaudi2
        q4m_route_moe_up_t1_gaudi2
        q4m_route_plan256_v16_gaudi2
        q4m_sh_act_f8s_q8_gaudi2
        row_quant_bf16_gaudi2
        row_softmax_stats_cmax_f32_gaudi2
        row_softmax_stats_f32_gaudi2
        silu_and_mul_bf16_gaudi2
        silu_mul_quant_bf16_gaudi2
        silu_mul_quant_dq_bf16_gaudi2
        spec_conv_bf16_gaudi2)
    set(TPC_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERNEL}.c")
    set(TPC_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}.o")
    set(TPC_EMBEDDED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/${KERNEL}_embedded.o")
    set(TPC_EXTRA_DEPENDENCIES)
    set(TPC_EXTRA_FLAGS)
    if(KERNEL MATCHES "^add_rmsnorm_quant_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h")
    endif()
    if(KERNEL STREQUAL "gdn_mtp_wy8_f32_gaudi2" OR KERNEL STREQUAL "gdn_mtp_wyo_f32_gaudi2" OR
       KERNEL STREQUAL "gdn_mtp_wyo8_f32_gaudi2" OR KERNEL STREQUAL "gdn_mtp_wyod_f32_gaudi2" OR
       KERNEL STREQUAL "gdn_mtp_wyod8_f32_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_mtp_wy_f32_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "masked_softmax_bf16m_gaudi2" OR KERNEL STREQUAL "masked_softmax_bf16_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/masked_softmax_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "gdn_spec_prep_batch_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gdn_spec_prep_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "attn_qkv_prep_bf16_gaudi2" OR KERNEL STREQUAL "attn_qkv_prep_f8_gaudi2" OR
       KERNEL STREQUAL "gdn_tree_conv_prep_bf16_gaudi2" OR
       KERNEL STREQUAL "direct_embed_norm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "direct_dq_add_rmsnorm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "direct_dq_add_rmsnorm_quant_dual_bf16_gaudi2" OR
       KERNEL STREQUAL "dspine_bridge_norm_bf16_gaudi2" OR
       KERNEL STREQUAL "dspine_bridge_codes_bf16_gaudi2" OR
       KERNEL STREQUAL "dspine_bridge_post_bf16_gaudi2" OR
       KERNEL STREQUAL "dspeed_bridge_post_q8_bf16_gaudi2" OR
       KERNEL STREQUAL "dspine_qkv_prep_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h")
    endif()
    if(KERNEL STREQUAL "attn_qkv_prep_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attn_qkv_prep_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_attn_tile_step_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_attn_tile_step_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_attn_q_pack_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_attn_q_pack_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_dq_attn_qkv_prep_bf16_gaudi2" OR KERNEL STREQUAL "direct_dq_attn_qkv_prep_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h")
    endif()
    if(KERNEL STREQUAL "direct_dq_attn_qkv_prep_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_dq_attn_qkv_prep_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_kv_scatter_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_kv_scatter_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_gdn_dq_tree_prep_bf16_gaudi2" OR
       KERNEL STREQUAL "direct_dq_tree_attn_qkv_prep_bf16_gaudi2" OR
       KERNEL STREQUAL "direct_dq_tree_attn_qkv_prep_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h")
    endif()
    if(KERNEL STREQUAL "direct_dq_tree_attn_qkv_prep_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_dq_tree_attn_qkv_prep_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_tree_attn_tile_step_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_tree_attn_tile_step_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "direct_tree_kv_commit_f8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/direct_tree_kv_commit_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "add_rmsnorm_quant_bf16_gaudi2_small" OR
       KERNEL STREQUAL "add_rmsnorm_quant_bf16_gaudi2_no_norm" OR
       KERNEL STREQUAL "add_rmsnorm_quant_bf16_gaudi2_dq")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/add_rmsnorm_quant_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "h3_adaln_rmsnorm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_gate_adaln_rmsnorm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_qk_norm_rope_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_maxfree_exp_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_fast_softmax_fp8_gaudi2" OR
       KERNEL STREQUAL "h3_direct_attn_step_fp8_gaudi2" OR
       KERNEL STREQUAL "h3_vvae_qk_norm_rope_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_vvae_scale_add_norm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_vvae_rmsnorm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_row_quant_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h")
    endif()
    if(KERNEL STREQUAL "h3_vvae_rmsnorm_quant_bf16_gaudi2" OR
       KERNEL STREQUAL "h3_row_quant_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_vvae_scale_add_norm_quant_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "h3_silu_mul_quant_dual_dq_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_vvae_bias_silu_mul_quant_dq_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "h3_gate_adaln_rmsnorm_quant_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/h3_adaln_rmsnorm_quant_bf16_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_mg_out_lut_gaudi2" OR KERNEL STREQUAL "ink_mg_out_gaudi2" OR KERNEL STREQUAL "ink_mg_out_pade_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_mg_gaudi2.c")
    endif()
    if(KERNEL MATCHES "^ink_attn_sm16")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_attn_row16_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_attn_roww_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_attn_sm16_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_attn_sm16f_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_mix_gaudi2" OR KERNEL STREQUAL "ink_mix_f32p_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_mix_row_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_mix_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_dmoe_up9_nvf4_gaudi2" OR KERNEL STREQUAL "ink_dmoe_up9_mxf8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dmoe_up9_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_dmoe_dn9_nvf4_gaudi2" OR KERNEL STREQUAL "ink_dmoe_dn9_mxf8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dmoe_dn9_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_vmoe_up_nvf4_gaudi2" OR KERNEL STREQUAL "ink_vmoe_up_mxf8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_vmoe_up_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_vmoe_dn_nvf4_gaudi2" OR KERNEL STREQUAL "ink_vmoe_dn_mxf8_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_vmoe_dn_gaudi2.c")
    endif()
    if(KERNEL STREQUAL "ink_mxfp8_deq_bf16_gaudi2")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_nvf4_deq_bf16_gaudi2.c")
    endif()
    if(KERNEL MATCHES "^ink_")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_conv_bf16_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_qprep_bf16_gaudi2.c"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_mix_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_mg_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_math_gaudi2.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dmix_gaudi2.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dgram_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dnorm_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dpost_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dattn_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dgate_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dpost_v_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dattn_v_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dgate_v_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dpost_b_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dattn_b_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_dgate_b_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_droute1_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_lin_gaudi2.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_prprep_gaudi2.c" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_pgate_gaudi2.c")
    endif()
    if(KERNEL MATCHES "^q4e_" OR KERNEL MATCHES "^q4m_")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bf16_sig_lut_gaudi2.h")
    endif()
    if(KERNEL MATCHES "^m5_")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/m5_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_math_gaudi2.h")
    endif()
    if(KERNEL MATCHES "^m15_")
        list(APPEND TPC_EXTRA_DEPENDENCIES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/m15_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/m5_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/norm_math_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/bf16_sig_lut_gaudi2.h"
             "${CMAKE_CURRENT_SOURCE_DIR}/kernels/ink_math_gaudi2.h")
    endif()
    add_custom_command(
        OUTPUT "${TPC_OBJECT}"
        COMMAND "${TPC_COMPILER}" -Wall -Werror -O2 -march=gaudi2 ${TPC_EXTRA_FLAGS} ${WY_EXTRA}
                -I"${TPC_INCLUDE_DIR}" "${TPC_SOURCE}" -c -o "${TPC_OBJECT}"
        DEPENDS "${TPC_SOURCE}" ${TPC_EXTRA_DEPENDENCIES}
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${TPC_EMBEDDED_OBJECT}"
        COMMAND "${ELF_OBJCOPY}" -I binary -O elf64-x86-64 -B i386:x86-64
                "${KERNEL}.o" "${KERNEL}_embedded.o"
        DEPENDS "${TPC_OBJECT}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        VERBATIM
    )
    set_source_files_properties("${TPC_EMBEDDED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    list(APPEND TPC_EMBEDDED_OBJECTS "${TPC_EMBEDDED_OBJECT}")
    if(KERNEL MATCHES "^direct_" OR KERNEL MATCHES "^q35_" OR
       KERNEL STREQUAL "gdn_mtp_wyod_f32_gaudi2" OR KERNEL STREQUAL "gdn_state_commit_f32_gaudi2" OR
       KERNEL STREQUAL "gdn_tree_commit_f32_gaudi2" OR KERNEL STREQUAL "gdn_tree_wyod_f32_gaudi2")
        list(APPEND TPC_DIRECT_QWEN35 "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^q4e_" OR KERNEL STREQUAL "attn_qkv_prep_bf16_gaudi2")
        list(APPEND TPC_DIRECT_QWEN4_EXP "${TPC_OBJECT}")
        list(APPEND TPC_DIRECT_QWEN4_MOE "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^q4m_")
        list(APPEND TPC_DIRECT_QWEN4_MOE "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^ink_")
        list(APPEND TPC_DIRECT_INKLING "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^h3_")
        list(APPEND TPC_DIRECT_H3 "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^m5_")
        list(APPEND TPC_DIRECT_MISTRAL5 "${TPC_OBJECT}")
    endif()
    if(KERNEL MATCHES "^m15_")
        list(APPEND TPC_DIRECT_MUSE15 "${TPC_OBJECT}")
    endif()
endforeach()

# Per-model DirectRuntime .o dependency targets so building one model only compiles its own TPC kernels.
add_custom_target(g2e_tpc_qwen35_objs    DEPENDS ${TPC_DIRECT_QWEN35})
add_custom_target(g2e_tpc_qwen4_moe_objs DEPENDS ${TPC_DIRECT_QWEN4_MOE})
add_custom_target(g2e_tpc_qwen4_exp_objs DEPENDS ${TPC_DIRECT_QWEN4_EXP})
add_custom_target(g2e_tpc_inkling_objs   DEPENDS ${TPC_DIRECT_INKLING})
add_custom_target(g2e_tpc_h3_objs        DEPENDS ${TPC_DIRECT_H3})
add_custom_target(g2e_tpc_mistral5_objs  DEPENDS ${TPC_DIRECT_MISTRAL5})
add_custom_target(g2e_tpc_muse15_objs    DEPENDS ${TPC_DIRECT_MUSE15})

function(g2e_add_tpc_module TARGET_NAME MOD_MACRO)
    cmake_parse_arguments(MOD "" "" "SOURCES;KERNELS" ${ARGN})
    set(MOD_EMB_OBJS)
    foreach(K ${MOD_KERNELS})
        list(APPEND MOD_EMB_OBJS "${CMAKE_CURRENT_BINARY_DIR}/${K}_embedded.o")
    endforeach()
    add_library(${TARGET_NAME} SHARED
        host/entry_points_modular.cpp
        host/add_rmsnorm_quant_bf16_gaudi2.cpp
        host/silu_mul_quant_bf16_gaudi2.cpp
        host/row_quant_f8_gaudi2.cpp
        ${MOD_SOURCES}
        "${CMAKE_CURRENT_BINARY_DIR}/add_rmsnorm_quant_bf16_gaudi2_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/add_rmsnorm_quant_bf16_gaudi2_small_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/add_rmsnorm_quant_bf16_gaudi2_no_norm_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/add_rmsnorm_quant_bf16_gaudi2_dq_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/silu_mul_quant_bf16_gaudi2_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/silu_mul_quant_dq_bf16_gaudi2_embedded.o"
        "${CMAKE_CURRENT_BINARY_DIR}/q4e_row_quant_f8_gaudi2_embedded.o"
        ${MOD_EMB_OBJS}
    )
    target_compile_definitions(${TARGET_NAME} PRIVATE ${MOD_MACRO}=1)
    target_include_directories(${TARGET_NAME} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/host"
        "${TPC_INCLUDE_DIR}"
        "${HABANA_INCLUDE_DIR}"
    )
    target_compile_options(${TARGET_NAME} PRIVATE -Wall -Wextra -Werror -fno-strict-aliasing)
    target_link_options(${TARGET_NAME} PRIVATE -Wl,-z,noexecstack)
endfunction()

# Isolated per-model TPC shared libraries (loaded via g2e::set_default_tpc_lib):
# editing/relinking any model family leaves all other families' .so bytes and recipe caches untouched.
g2e_add_tpc_module(g2e_tpc_qwen35 G2E_TPC_MOD_QWEN35
    SOURCES
        host/gdn_packed_decode_f32_gaudi2.cpp
        host/gdn_prefill_shared_gaudi2.cpp
        host/gdn_spec_prep_bf16_gaudi2.cpp
        host/gdn_tree_f32_gaudi2.cpp
        host/gated_norm_quant_bf16_gaudi2.cpp
        host/masked_softmax_bf16_gaudi2.cpp
        host/silu_and_mul_bf16_gaudi2.cpp
        host/spec_conv_bf16_gaudi2.cpp
    KERNELS
        gdn_packed_decode_f32_gaudi2
        attn_qkv_prep_bf16_gaudi2
        attn_qkv_prep_f8_gaudi2
        gdn_prefill_decay_prep_bf16_gaudi2
        gdn_spec_prep_bf16_gaudi2
        gdn_spec_prep_batch_bf16_gaudi2
        gdn_mtp_wyo_f32_gaudi2
        gdn_mtp_wyo8_f32_gaudi2
        gdn_mtp_wyod_f32_gaudi2
        gdn_mtp_wyod8_f32_gaudi2
        gdn_state_commit_f32_gaudi2
        row_softmax_stats_f32_gaudi2
        row_softmax_stats_cmax_f32_gaudi2
        gdn_prefill_conv_prep_bf16_gaudi2
        gdn_prefill_gate_quant_bf16_gaudi2
        dspine_bridge_norm_bf16_gaudi2
        dspine_bridge_codes_bf16_gaudi2
        dspine_bridge_gate_bf16_gaudi2
        dspine_bridge_post_bf16_gaudi2
        dspine_qkv_prep_bf16_gaudi2
        q35_topk64_stats_f32_gaudi2
        dspeed_attn_sm_bf16_gaudi2
        dspeed_attn_merge_q8_bf16_gaudi2
        dspeed_bridge_gate_bf16_gaudi2
        dspeed_bridge_post_q8_bf16_gaudi2
        gdn_tree_conv_prep_bf16_gaudi2
        gdn_tree_verify_f32_gaudi2
        gdn_tree_wyod_f32_gaudi2
        gdn_tree_commit_f32_gaudi2
        gated_norm_quant_bf16_gaudi2
        row_quant_bf16_gaudi2
        masked_softmax_bf16_gaudi2
        masked_softmax_bf16m_gaudi2
        masked_softmax_bf16_f8_gaudi2
        masked_softmax_f16_gaudi2
        silu_and_mul_bf16_gaudi2
        spec_conv_bf16_gaudi2
)

set(G2E_QWEN4_EXP_KERNELS
    gdn_packed_decode_f32_gaudi2
    attn_qkv_prep_bf16_gaudi2
    attn_qkv_prep_f8_gaudi2
    gdn_prefill_decay_prep_bf16_gaudi2
    spec_conv_bf16_gaudi2
    q4e_gdn_ba_prep_f32_gaudi2
    q4e_gdn_conv_qkvz_bf16_gaudi2
    q4e_gdn_conv_qkvz_f8s_bf16_gaudi2
    q4e_gdn_decay_inv64_bf16_gaudi2
    q4e_gdn_delta_sub_bf16_gaudi2
    q4e_gdn_norm_sig_bf16_gaudi2
    q4e_gdn_norm_sig_q8_f8s_gaudi2
    q4e_gdn_norm_sig_q8_gaudi2
    q4e_gdn_state_upd_f32_bf16_gaudi2
    q4e_hc_inj_v8_bf16_gaudi2
    q4e_hc_inject_bf16_gaudi2
    q4e_hc_inject_f8s_bf16_gaudi2
    q4e_hc_inject_norm_bf16_gaudi2
    q4e_hc_mean_bf16_gaudi2
    q4e_hc_mix_bf16_gaudi2
    q4e_hc_mix_q8_bf16_gaudi2
    q4e_hc_mix_q8_f8s_bf16_gaudi2
    q4e_hc_norm_bf16_gaudi2
    q4e_hc_silu_qtr_bf16_gaudi2
    q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2
    q4e_kv_commit_bf16_gaudi2
    q4e_moe_combine_hc_bf16_gaudi2
    q4e_moe_dn_nvf4_gaudi2
    q4e_moe_up_nvf4_gaudi2
    q4e_ple_conv_bf16_gaudi2
    q4e_ple_gate_bf16_gaudi2
    q4e_qsa_bsc_to_mask_bf16_gaudi2
    q4e_qsa_gate_q8_gaudi2
    q4e_qsa_gather_kv_bf16_gaudi2
    q4e_qsa_idx_prep_bf16_gaudi2
    q4e_qsa_mask_bf16_gaudi2
    q4e_qsa_row_thr_gaudi2
    q4e_qsa_score_gaudi2
    q4e_qsa_tile_gather_kv_bf16_gaudi2
    q4e_qsa_tile_mask_bf16_gaudi2
    q4e_qsa_tile_select_gaudi2
    q4e_route512_gaudi2
)

g2e_add_tpc_module(g2e_tpc_qwen4_exp G2E_TPC_MOD_QWEN4_EXP
    SOURCES
        host/gdn_packed_decode_f32_gaudi2.cpp
        host/gdn_prefill_shared_gaudi2.cpp
        host/spec_conv_bf16_gaudi2.cpp
        host/q4e_gaudi2.cpp
    KERNELS ${G2E_QWEN4_EXP_KERNELS}
)
target_compile_definitions(g2e_tpc_qwen4_exp PRIVATE G2E_TPC_NO_Q4M=1)

g2e_add_tpc_module(g2e_tpc_qwen4_moe G2E_TPC_MOD_QWEN4_MOE
    SOURCES
        host/gdn_packed_decode_f32_gaudi2.cpp
        host/gdn_prefill_shared_gaudi2.cpp
        host/spec_conv_bf16_gaudi2.cpp
        host/q4e_gaudi2.cpp
    KERNELS
        ${G2E_QWEN4_EXP_KERNELS}
        q4m_gdn_decay_x16_bf16_gaudi2
        q4m_gdn_state_upd_bf16_gaudi2
        q4m_gdn_widen_vb_bf16_gaudi2
        q4m_hc_inject_norm_f8s_q8_bf16_gaudi2
        q4m_hc_inject_norm_q8_bf16_gaudi2
        q4m_qsa_score_bf16_gaudi2
        q4m_qsa_score_tilemax_bf16_gaudi2
)

g2e_add_tpc_module(g2e_tpc_inkling G2E_TPC_MOD_INKLING
    SOURCES
        host/inkling_gaudi2.cpp
    KERNELS
        ink_attn_sm16_gaudi2
        ink_attn_sm16f_gaudi2
        ink_conv_bf16_gaudi2
        ink_conv_dyn_bf16_gaudi2
        ink_kv_commit_bf16_gaudi2
        ink_mg_gaudi2
        ink_mg_out_gaudi2
        ink_mg_out_lut_gaudi2
        ink_mix_f32p_gaudi2
        ink_mix_gaudi2
        ink_mxfp8_deq_bf16_gaudi2
        ink_nvf4_deq_bf16_gaudi2
        ink_qprep_bf16_gaudi2
        ink_qprep_tau_bf16_gaudi2
        ink_route_gaudi2
)

g2e_add_tpc_module(g2e_tpc_h3 G2E_TPC_MOD_H3
    SOURCES
        host/h3_adaln_bf16_gaudi2.cpp
    KERNELS
        h3_adaln_rmsnorm_quant_bf16_gaudi2
        h3_fast_softmax_fp8_gaudi2
        h3_gate_adaln_rmsnorm_quant_bf16_gaudi2
        h3_gate_residual_bf16_gaudi2
        h3_maxfree_exp_bf16_gaudi2
        h3_qk_norm_rope_bf16_gaudi2
        h3_qk_norm_rope_prep_bf16_gaudi2
        h3_quant_v256_bf16_gaudi2
        h3_row_quant_bf16_gaudi2
        h3_silu_mul_quant_dual_bf16_gaudi2
        h3_silu_mul_quant_dual_dq_bf16_gaudi2
        h3_vvae_bias_silu_mul_quant_dq_bf16_gaudi2
        h3_vvae_qk_norm_rope_bf16_gaudi2
        h3_vvae_rmsnorm_quant_bf16_gaudi2
        h3_vvae_scale_add_norm_quant_bf16_gaudi2
)

g2e_add_tpc_module(g2e_tpc_mistral5 G2E_TPC_MOD_MISTRAL5
    SOURCES
        host/m5_gaudi2.cpp
    KERNELS
        m5_wide_read_norm_gaudi2
        m5_wide_write_gaudi2
        m5_clamped_relu2_gaudi2
        m5_route512_gaudi2
        m5_moe_up_mxfp4_gaudi2
        m5_moe_dn_mxfp4_gaudi2
        m5_moe_combine_norm_gaudi2
        m5_mxfp4_deq_bf16_gaudi2
        m5_gdp_conv_silu_gaudi2
        m5_gdp_recur_f32_gaudi2
        m5_gdp_onorm_gaudi2
        m5_layernorm_gaudi2
        m5_kv_commit_gaudi2
        m5_idx_score_gaudi2
        m5_mqa_gather_kv_gaudi2
        m5_mqa_mask_gaudi2
        m5_row_quant_f8_gaudi2
        m5_wide_read_norm_f8_gaudi2
        m5_clamped_relu2_f8_gaudi2
        m5_gdp_chunk16_prep_gaudi2
        m5_gdp_chunk16_wy_gaudi2
        m5_pf_hist_gaudi2
        m5_pf_rplan_vec_gaudi2
        m5_pf_rplan_base_gaudi2
        m5_pf_gather_gaudi2
        m5_pf_deq_sram_gaudi2
        m5_pf_clamped_relu2_gaudi2
        m5_pf_combine_norm_gaudi2
        m5_embed_wide_gaudi2
        m5_img_inject_wide_gaudi2
        m5_fp8_rescale_bf16_gaudi2
        m5_fp8_wide_write_gaudi2
        m5_mqa_softmax_gaudi2
        m5_argmax_f32_gaudi2
        m5_bf16_to_f32_gaudi2
        m5_gdp_conv_silu_f8s_gaudi2
        m5_gdp_onorm_f8s_f8_gaudi2
        m5_clamped_relu2_f8s_f8_gaudi2
        m5_moe_combine_norm_f8_gaudi2
        m5_mqa_sparse_mask_gaudi2
        m5_mtp_in_f8_gaudi2
        m5_mtp_res_dual_norm_f8_gaudi2
        m5_mtp_add_norm_f8_gaudi2
        m5_wide_read_dual_norm_f8_gaudi2
        m5_mqa_qkv_commit_f8s_gaudi2
        m5_fp8_rescale_q8_gaudi2
        m5_moe_plan4_gaudi2
        m5_moe_up_mxfp4_f8_gaudi2
        m5_moe_dn_mxfp4_f8_gaudi2
        m5_moe_up_mxfp4_f8_v4_gaudi2
        m5_moe_dn_mxfp4_f8_v4_gaudi2
        m5_snap_commit_gaudi2
        m5_idx_score_off_gaudi2
        m5_idx_topk2048_gaudi2
        m5_pf_gdp_seq1_gaudi2
        m5_pf_gdp_state_gaudi2
        m5_pf_idx_tilemax_gaudi2
        m5_pf_idx_topk2048_1tpc_gaudi2
        m5_pf_mqa_softmax_gaudi2
        m5_logits_topk_f32_gaudi2
        m5_mqa_qkv_commit_f8ik_gaudi2
        m5_iq_quant_f8_gaudi2
        m5_idx_score_off_f8_gaudi2
        m5_pf_idx_tilemax_f8_gaudi2
        m5_moe_planN_gaudi2
        m5_moe_up_mxfp4_f8_v32_gaudi2
        m5_moe_dn_mxfp4_f8_v32_gaudi2
        m5_gdp_conv_silu_batch_f8s_gaudi2
        m5_gdp_recur_batch_f32_gaudi2
        m5_mtp_in_batch_f8_gaudi2
        m15_embed_norm_q8_gaudi2
        m15_embed_norm_q8_mm_gaudi2
        m15_post_add_norm_q8_gaudi2
        m15_qkv_prep_commit_gaudi2
        m15_attn_sm_tile_gaudi2
        m15_attn_sm_tile_f8_gaudi2
        m15_attn_sm_unm_f8_gaudi2
        m15_attn_sm_wrp_f8_gaudi2
        m15_attn_sm_caus_f8_gaudi2
        m15_attn_sm_1pass_f8_gaudi2
        m15_attn_sm_1pass_wrp_f8_gaudi2
        m15_attn_acc_gate_q8_gaudi2
        m15_attn_acc_gate_f8_gaudi2
        m15_swiglu_q8_gaudi2
        m15_lm_softcap_topk_gaudi2
        m15_df2_embed_gaudi2
        m15_df2_norm_f8s_q8_gaudi2
        m15_df2_gconv_q8_gaudi2
        m15_df2_ctx_kv_prep_f8s_gaudi2
        m15_df2_qkv_prep_f8s_gaudi2
        m15_df2_sm_gaudi2
        m15_df2_attn_merge_q8_gaudi2
        m15_df2_top16_part_gaudi2
        m15_df2_top16_part_f8s_gaudi2
        m15_df2_select_gaudi2
        m15_quant_rows_bf16_f8_gaudi2
        m15_sdpa_merge_gate_q8_gaudi2
        m15_pan_2tok_gaudi2
        m15_swiglu_2tok_gaudi2
        m15_qkv_fast_f8_gaudi2
        m15_vc_ctx_kv_raw_gaudi2
        m15_vc_copy_q_gaudi2
        m15_vc_blkmean_f8_gaudi2
        m15_vc_score_qk_gaudi2
        m15_vc_score_sm_gaudi2
        m15_vc_topk_sel_gaudi2
        m15_vc_gather_rerope_gaudi2
)

add_library(
    flashinfer_gaudi_kernels
    SHARED
    host/entry_points.cpp
    host/add_rmsnorm_quant_bf16_gaudi2.cpp
    host/gated_norm_quant_bf16_gaudi2.cpp
    host/gdn_packed_decode_f32_gaudi2.cpp
    host/gdn_prefill_shared_gaudi2.cpp
    host/gdn_spec_prep_bf16_gaudi2.cpp
    host/gdn_tree_f32_gaudi2.cpp
    host/h3_adaln_bf16_gaudi2.cpp
    host/inkling_gaudi2.cpp
    host/masked_softmax_bf16_gaudi2.cpp
    host/q4e_gaudi2.cpp
    host/row_quant_f8_gaudi2.cpp
    host/silu_and_mul_bf16_gaudi2.cpp
    host/silu_mul_quant_bf16_gaudi2.cpp
    host/spec_conv_bf16_gaudi2.cpp
    ${TPC_EMBEDDED_OBJECTS}
)
target_include_directories(
    flashinfer_gaudi_kernels
    PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/host"
    "${TPC_INCLUDE_DIR}"
    "${HABANA_INCLUDE_DIR}"
)
target_compile_options(flashinfer_gaudi_kernels PRIVATE -Wall -Wextra -Werror -fno-strict-aliasing)
target_link_options(flashinfer_gaudi_kernels PRIVATE -Wl,-z,noexecstack)
