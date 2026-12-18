// Direct MME + TPC + SRAM fast decode path (T = 1) + on-device FP8 dense bank for Qwen4-35B-A3B-FP8 (Qwen4Moe).
// Runs all 40 layers (30 GDN-sigmoid + 10 QSA dense/O(1)-sparse, 100% native FP8 dense/HC/MoE) + Layer-1 PLE +
// FP8 LM head in ONE hardware-chained DirectRuntime::run_chain() submission with all activations in 48 MiB SRAM.
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/qwen4_moe.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace g2e {

namespace {

std::string Lw(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor tt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (auto s : sizes) t.sizes[i++] = s;
    for (; i < 5; ++i) t.sizes[i] = 1;
    return t;
}

template <typename P>
std::vector<uint32_t> srf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

// Always returns exact active_tpcs = min(tpcs, grid[sdim]) so SOB wait counts can NEVER mismatch!
uint32_t add_tpc(DirectPlan& P, uint64_t isa, std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs, std::array<uint32_t, 5> grid, uint32_t sdim,
                 uint32_t tpcs, int wait_sob, uint32_t wait_tgt, int sig_sob,
                 uint32_t cmd = 0xa, std::span<const int> tags = {},
                 uint32_t split_base = 0, uint32_t tpc_start = 0) {
    const uint32_t act = std::min(tpcs, grid[sdim]);
    P.add_tpc_grid(isa, tensors, srfs, grid, sdim, act, wait_sob, wait_tgt, sig_sob, cmd, tags, split_base, {}, tpc_start);
    return act;
}

}  // namespace

Qwen4MoeDirect::Qwen4MoeDirect(Qwen4Moe& m) : m_(m) {
    if (const char* e = std::getenv("G2E_Q4M_DIRECT"); e && std::string(e) == "0") return;
    if (!std::getenv("SCAL_CFG_FILE_PATH") && !std::getenv("SCAL_CONFIG_FILE_PATH")) {
        std::fprintf(stderr, "[q4m_direct] disabled (SCAL_CONFIG_FILE_PATH not set)\n");
        return;
    }

    const char* dd = std::getenv("G2E_Q4M_MME_DIR");
    mme_dir_ = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4m";
    if (!std::filesystem::exists(mme_dir_ + "/d_gdn_qkvz_f8")) {
        std::fprintf(stderr, "[q4m_direct] disabled (MME descriptors not found in %s)\n", mme_dir_.c_str());
        return;
    }

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    static const char* kKernels[] = {
        "q4e_embed_hc_bf16_gaudi2",
        "q4e_hc_norm_bf16_gaudi2",
        "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
        "q4e_hc_mix_q8_f8s_bf16_gaudi2",
        "q4e_hc_inj_v8_bf16_gaudi2",
        "q4e_hc_inject_bf16_gaudi2",
        "q4e_hc_inject_norm_f8s_q8_bf16_gaudi2",
        "q4e_ple_gate_bf16_gaudi2",
        "q4e_ple_conv_bf16_gaudi2",
        "q4e_gdn_conv_step_bf16_gaudi2",
        "q4e_gdn_ssm_sig_bf16_gaudi2",
        "attn_qkv_prep_bf16_gaudi2",
        "q4e_kv_commit_bf16_gaudi2",
        "q4e_qsa_idx_prep_bf16_gaudi2",
        "q4e_qsa_score_gaudi2",
        "q4m_qsa_score_off_gaudi2",
        "q4e_qsa_topk512_gaudi2",
        "q4e_qsa_gather_kv_bf16_gaudi2",
        "q4e_qsa_sm_bf16_gaudi2",
        "q4e_qsa_gate_bf16_gaudi2",
        "q4e_qsa_gate_q8_gaudi2",
        "q4e_qsa_gate_v8_q8_bf16_gaudi2",
        "q4e_sh_act_f8s_bf16_gaudi2",
        "q4e_mlp_shg_bf16_gaudi2",
        "q4e_moe_combine_hc_norm_q8_bf16_gaudi2",
        "q4e_hc_mean_bf16_gaudi2",
        "q4e_row_quant_f8_gaudi2",
        "q4e_fp8_rescale_bf16_gaudi2",
        "q4e_fp8_rescale_f32_gaudi2",
        "q4e_argmax_f32_gaudi2",
        "q4e_argmax_v8_f8s_gaudi2",
        "q4e_topk64_part_f8s_gaudi2",
        "q4m_hc_down_inj_f8_gaudi2",
        "q4m_hc_up_mix_f8_gaudi2",
        "q4m_gdn_ba_v16_bf16_gaudi2",
        "q4m_route256_gaudi2",
        "q4m_moe_up_f8b128_m12_gaudi2",
        "q4m_moe_up_t1_gaudi2",
        "q4m_moe_dn_f8b128_m12_gaudi2",
        "q4m_moe_dn_t1_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4m_direct] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    rt_ = std::make_unique<DirectRuntime>(m_.dev_);
    // tpc_merge stays off: measured 2026-12-07 it gives no gain in real plans (the scheduler already runs ahead of
    // kernels >= ~5 us) and bigger merged ECBs make per-round patch uploads ~0.5 ms slower at T=1.
    rt_->set_options({.spin_wait = true, .mme_diff = true, .pdma_patches = true});
    for (const char* k : kKernels) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    if (std::filesystem::exists(tpc_dir + "/q4e_img_scatter_bf16_gaudi2.o")) {
        isa_["q4e_img_scatter_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_img_scatter_bf16_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4e_hc_mix_q8_bf16_gaudi2.o")) {
        isa_["q4e_hc_mix_q8_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_hc_mix_q8_bf16_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_gdn_conv_f8s_bf16_gaudi2.o")) {
        isa_["q4m_gdn_conv_f8s_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_gdn_conv_f8s_bf16_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_gdn_ssm_raw_t1_gaudi2.o")) {
        isa_["q4m_gdn_ssm_raw_t1_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_gdn_ssm_raw_t1_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_gdn_norm_sig_q8_f8s_gaudi2.o")) {
        isa_["q4m_gdn_norm_sig_q8_f8s_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_gdn_norm_sig_q8_f8s_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2.o")) {
        isa_["q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_route_moe_up_t1_gaudi2.o")) {
        isa_["q4m_route_moe_up_t1_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_route_moe_up_t1_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_moe_fused_f8b128_gaudi2.o")) {
        isa_["q4m_moe_fused_f8b128_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_moe_fused_f8b128_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_moe_fused4_f8b128_gaudi2.o")) {
        isa_["q4m_moe_fused4_f8b128_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_moe_fused4_f8b128_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_moe_combine_p4_hc_norm_q8_gaudi2.o")) {
        isa_["q4m_moe_combine_p4_hc_norm_q8_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_moe_combine_p4_hc_norm_q8_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_gdn_solve_norm_mk_gaudi2.o")) {
        isa_["q4m_gdn_solve_norm_mk_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_gdn_solve_norm_mk_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_moe_plan_up_dn_mk_gaudi2.o")) {
        isa_["q4m_moe_plan_up_dn_mk_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_moe_plan_up_dn_mk_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_moe_combine_tap_hc_norm_q8_gaudi2.o")) {
        isa_["q4m_moe_combine_tap_hc_norm_q8_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_moe_combine_tap_hc_norm_q8_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_gdn_commit_batch_f32_gaudi2.o")) {
        isa_["q4m_gdn_commit_batch_f32_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_gdn_commit_batch_f32_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_hc_fused_t1_gaudi2.o")) {
        isa_["q4m_hc_fused_t1_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_fused_t1_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_hc_fused_v_gaudi2.o")) {
        isa_["q4m_hc_fused_v_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_fused_v_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_hc_silu_up_mix_q8_v4_gaudi2.o")) {
        isa_["q4m_hc_silu_up_mix_q8_v4_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_silu_up_mix_q8_v4_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4m_hc_up_mix_q8_t1_gaudi2.o")) {
        isa_["q4m_hc_up_mix_q8_t1_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_up_mix_q8_t1_gaudi2.o");
    }
    // Verify hc_inject_norm split across S TPCs per token (bit-identical; opt-in via G2E_Q4M_HCINJ_SPLIT).
    if (std::filesystem::exists(tpc_dir + "/q4m_hc_inject_norm_split_gaudi2.o")) {
        isa_["q4m_hc_inject_norm_split_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_inject_norm_split_gaudi2.o");
        // Off by default. 1 = S from split_factor(V); s1|s2|s4 = force S (s1: one TPC per token, pipelined loads).
        const char* e = std::getenv("G2E_Q4M_HCINJ_SPLIT");
        const std::string ev = e ? e : "";
        hcinj_split_ = ev == "1" || ev == "s1" || ev == "s2" || ev == "s4";
        if (ev.size() == 2 && ev[0] == 's') hcinj_force_s_ = uint32_t(ev[1] - '0');
    }
    const bool want_tk_par = !(std::getenv("G2E_Q4M_TK_PAR") && std::string(std::getenv("G2E_Q4M_TK_PAR")) == "0");
    if (want_tk_par) {
        static const char* kTkKernels[] = {
            "q4m_qsa_tk512_hist_gaudi2",
            "q4m_qsa_tk512_reduce_gaudi2",
            "q4m_qsa_tk512_scatter_gaudi2",
            "q4m_qsa_tk512_merge_gaudi2",
        };
        bool ok = true;
        for (const char* k : kTkKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok = false; break; }
        }
        if (ok) {
            for (const char* k : kTkKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            t1_tk_par_ready_ = true;
        }
    }

    static const char* kMmeReq[] = {
        "d_hc_down_f8", "d_hc_up_f8",
        "d_ple_key_f8", "d_ple_val_f8",
        "d_gdn_qkvz_f8", "d_out_4096_f8", "d_qsa_qkv_idx_f8",
        "d_mlp_gsh_f8", "d_mlp_shdn", "d_lmhead_f8",
        "d_qk1_256", "d_pv1_256", "d_qk1_512", "d_pv1_512",
        "d_qk1_1024", "d_pv1_1024", "d_qk1_2048", "d_pv1_2048",
        "d_qk1_2176", "d_pv1_2176",
        "d_idx_1024", "d_idx_2048", "d_idx_4096", "d_idx_8192",
        "d_idx_16384", "d_idx_32768", "d_idx_65536",
    };
    for (const char* n : kMmeReq) {
        const std::string dir = mme_dir_ + "/" + n;
        if (!std::filesystem::exists(dir)) {
            std::fprintf(stderr, "[q4m_direct] disabled (missing MME template %s)\n", dir.c_str());
            rt_.reset();
            return;
        }
        mme_[n] = MmeTemplate::load_dir(dir);
    }
    if (std::filesystem::exists(mme_dir_ + "/d_hc_up")) {
        mme_["d_hc_up"] = MmeTemplate::load_dir(mme_dir_ + "/d_hc_up");
    }
    auto env_flag = [](const char* k, bool def) {
        const char* v = std::getenv(k);
        return (v && *v) ? (std::string(v) != "0") : def;
    };
    const bool want_hc3 = env_flag("G2E_Q4M_HC3", true);
    hc1_t1_ = env_flag("G2E_Q4M_HC1_T1", true) &&
              m_.cfg_.hidden == 2048u && m_.cfg_.hc_hidden() == 8192u && m_.cfg_.hc_lowrank == 256u &&
              isa_.count("q4m_hc_fused_t1_gaudi2") != 0;
    if (const char* e = std::getenv("G2E_Q4M_HC1_V"); e && *e && std::string(e) != "0" &&
        m_.cfg_.hidden == 2048u && m_.cfg_.hc_hidden() == 8192u && m_.cfg_.hc_lowrank == 256u &&
        isa_.count("q4m_hc_fused_v_gaudi2") != 0) {
        hc1_v_ = true;
        const int mv = std::atoi(e);
        hc1_v_max_ = (mv >= 4) ? uint32_t(mv) : 16u;
    }
    hc2_v_ = env_flag("G2E_Q4M_HC2_V", false) &&
             m_.cfg_.hidden == 2048u && m_.cfg_.hc_hidden() == 8192u && m_.cfg_.hc_lowrank == 256u &&
             isa_.count("q4m_hc_silu_up_mix_q8_v4_gaudi2") != 0;
    hc2_t1_ = env_flag("G2E_Q4M_HC2_T1", true) &&
              m_.cfg_.hidden == 2048u && m_.cfg_.hc_hidden() == 8192u && m_.cfg_.hc_lowrank == 256u &&
              isa_.count("q4m_hc_up_mix_q8_t1_gaudi2") != 0 &&
              isa_.count("q4m_hc_down_inj_f8_gaudi2") != 0;
    hc3_t1_ = env_flag("G2E_Q4M_HC3_T1", want_hc3) &&
              mme_.count("d_hc_up") != 0 &&
              isa_.count("q4e_hc_mix_q8_bf16_gaudi2") != 0 &&
              isa_.count("q4m_hc_down_inj_f8_gaudi2") != 0;
    gdn_conv_f8s_ = env_flag("G2E_Q4M_GDN_F8S", true) &&
                    isa_.count("q4m_gdn_conv_f8s_bf16_gaudi2") != 0;
    gdn_bal_t1_   = env_flag("G2E_Q4M_GDN_BAL", true) &&
                    m_.cfg_.lin_v_heads == 32 && m_.cfg_.lin_k_dim == 128 && m_.cfg_.lin_v_dim == 128 &&
                    m_.cfg_.gdn_conv_channels() == 8192 &&
                    isa_.count("q4m_gdn_ssm_raw_t1_gaudi2") != 0 &&
                    isa_.count("q4m_gdn_norm_sig_q8_f8s_gaudi2") != 0;
    qsa_prep_f8s_ = env_flag("G2E_Q4M_QSA_F8S", true) &&
                    isa_.count("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2") != 0;
    if (const char* e = std::getenv("G2E_Q4M_MOE_FUSED"); e && *e) {
        const int mv = std::atoi(e);
        if (mv == 5 && isa_.count("q4m_moe_fused4_f8b128_gaudi2") && isa_.count("q4m_moe_combine_p4_hc_norm_q8_gaudi2")) {
            moe_fused_mode_ = 5;
        } else if (mv > 0 && mv != 5 && isa_.count("q4m_moe_fused_f8b128_gaudi2")) {
            moe_fused_mode_ = mv;
        }
    }

    // Allocate T=1 + MTP activation scratch in SRAM [0 .. ~4.2 MiB) (leaves [5..16 MiB) for Verify, [16..24 MiB) for DFlash2!)
    const auto& c = m_.cfg_;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t F = c.moe_inter, J = c.topk, E = c.experts;
    const uint64_t SEL_S = 2176;
    const uint64_t MAX_NB = std::max<uint64_t>(1024, m_.blk_cap(m_.max_ctx_));

    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = align256(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    s_.h0          = take(HC_H * 2);
    s_.h1          = take(HC_H * 2);
    s_.hn          = take(HC_H * 2);
    s_.hc_d0       = take(R * 2);
    s_.hc_d1       = take(R * 2);
    s_.hc_d1_sc    = take(64 * 4);
    s_.hc_u        = take(HC_H * 2);
    s_.x_in        = take(H * 2);
    s_.inj_raw     = take(c.hc_count * 2);
    s_.ple_k       = take(HC_H * 2);
    s_.ple_v       = take(H * 2);
    s_.ple_kn      = take(HC_H * 2);
    s_.ple_qn      = take(HC_H * 2);
    s_.ple_gv      = take(HC_H * 2);
    s_.ple_gvn     = take(HC_H * 2);
    s_.gdn_qkvz    = take((c.gdn_conv_channels() + c.lin_v_heads * c.lin_v_dim) * 2);
    s_.gdn_ba      = take(2 * c.lin_v_heads * 2);
    s_.gdn_qkv_c   = take(c.gdn_conv_channels() * 2);
    s_.gdn_part    = take(3ull * 8ull * c.lin_v_dim * 2);
    s_.attn_gated  = take(NH * D * 2);
    s_.y_out       = take(H * 2);
    s_.qsa_qkv_idx = take((NH * 2 * D + 2 * KV * D + (c.indexer_heads + 1) * c.indexer_dim) * 2);
    s_.qsa_q       = take(NH * D * 2);
    s_.qsa_gate    = take(NH * D * 2);
    s_.qsa_k_new   = take(KV * D * 2);
    s_.qsa_v_new   = take(KV * D * 2);
    s_.qsa_idx_q   = take(c.indexer_heads * c.indexer_dim * 2);
    s_.qsa_topb    = take(c.block_topk() * 4);
    s_.qsa_sel_k   = take(KV * SEL_S * D * 2);
    s_.qsa_sel_v   = take(KV * SEL_S * D * 2);
    s_.qsa_mask_tmp= take(SEL_S * 2);
    s_.qsa_sc      = take(NH * SEL_S * 2);
    s_.qsa_probs   = take(NH * SEL_S * 2);
    s_.qsa_pv      = take(NH * D * 2);
    s_.mlp_gsh     = take((E + 2 * c.shared_inter) * 2);
    s_.mlp_sh_gate = take(256);
    s_.mlp_sh_act  = take(c.shared_inter * 2);
    s_.mlp_sh_sc   = take(64 * 4);
    s_.mlp_sh_dn   = take(H * 2);
    s_.mlp_idx     = take(64ull * 16ull * 4ull);   // 4 KiB: row 0 [0..7] = u_exp, rows 0..15 = per-TPC fused route sentinel!
    s_.mlp_rw      = take(J * 4);
    s_.mlp_act_f8  = take(256ull * (F / 128) * J); // 8 KiB
    s_.mlp_act_sc  = take(uint64_t(F / 128) * J * 4); // 128 B contiguous (1 L0D line!)
    s_.mlp_ys      = take(J * H * 2);
    s_.xq_f8       = take(HC_H);                  // 8 KiB (covers 8192, 4096, 2048!)
    s_.xq_sc       = take(64 * 4);
    s_.mtp_ef8     = take(H);
    s_.mtp_esc     = take(64 * 4);
    s_.mtp_hf8     = take(HC_H);
    s_.mtp_hsc     = take(4 * 64 * 4);
    s_.mtp_eraw    = take(H * 2);
    s_.mtp_hraw    = take(HC_H * 2);
    s_.mtp_h0      = take(HC_H * 2);
    s_.mtp_h1      = take(HC_H * 2);

    const bool use_sram = !(std::getenv("G2E_Q4M_DIRECT_SRAM") && std::string(std::getenv("G2E_Q4M_DIRECT_SRAM")) == "0");
    uint64_t base = 0;
    if (use_sram && at <= (5ull << 20) && (5ull << 20) <= rt_->sram_usable()) {
        base = align256(rt_->sram_base());
        sram_scratch_ = true;
    } else {
        scratch_hbm_ = DeviceBuffer(m_.dev_, at);
        base = scratch_hbm_.address();
    }
    for (uint64_t* f : {
             &s_.h0, &s_.h1, &s_.hn, &s_.hc_d0, &s_.hc_d1, &s_.hc_d1_sc, &s_.hc_u, &s_.x_in, &s_.inj_raw,
             &s_.ple_k, &s_.ple_v, &s_.ple_kn, &s_.ple_qn, &s_.ple_gv, &s_.ple_gvn,
             &s_.gdn_qkvz, &s_.gdn_ba, &s_.gdn_qkv_c, &s_.gdn_part, &s_.attn_gated, &s_.y_out,
             &s_.qsa_qkv_idx, &s_.qsa_q, &s_.qsa_gate, &s_.qsa_k_new, &s_.qsa_v_new,
             &s_.qsa_idx_q, &s_.qsa_topb,
             &s_.qsa_sel_k, &s_.qsa_sel_v, &s_.qsa_mask_tmp,
             &s_.qsa_sc, &s_.qsa_probs, &s_.qsa_pv,
             &s_.mlp_gsh, &s_.mlp_sh_gate, &s_.mlp_sh_act, &s_.mlp_sh_sc, &s_.mlp_sh_dn,
             &s_.mlp_idx, &s_.mlp_rw, &s_.mlp_act_f8, &s_.mlp_act_sc, &s_.mlp_ys,
             &s_.xq_f8, &s_.xq_sc,
             &s_.mtp_ef8, &s_.mtp_esc, &s_.mtp_hf8, &s_.mtp_hsc,
             &s_.mtp_eraw, &s_.mtp_hraw, &s_.mtp_h0, &s_.mtp_h1}) {
        *f += base;
    }
    // Keep variable-length sparse indexer score buffers in HBM (ping-pong 2x65536 = 2 MiB max even at 1M context!)
    t1_idx_sc_    = DeviceBuffer(m_.dev_, align256(2ull * c.indexer_heads * std::min<uint64_t>(MAX_NB, 65536ull) * 4ull));
    t1_bsc_       = DeviceBuffer(m_.dev_, align256(MAX_NB * 4));
    if (t1_tk_par_ready_) v_utk_scr_ = DeviceBuffer(m_.dev_, align256(kUtkScrBytes));
    s_.qsa_idx_sc = t1_idx_sc_.address();
    s_.qsa_bsc    = t1_bsc_.address();

    // Build static T=1 MoE constant queue buffers (MAX_U=8, MAX_M=8 -> u_sh=5, 0 planner launch!)
    {
        t1_moe_const_ = DeviceBuffer(m_.dev_, 4 * 256);
        t1_u_m1_   = t1_moe_const_.address() + 0;
        t1_u_m2_   = t1_moe_const_.address() + 256;
        t1_u_tok_  = t1_moe_const_.address() + 512;
        t1_u_slot_ = t1_moe_const_.address() + 768;
        std::vector<int32_t> buf(256, 0);  // 1024 B
        // u_m1[0..7] = (u << 5) | 0, u_m1[8] = 8
        for (int u = 0; u < 8; ++u) buf[u] = (u << 5);
        buf[8] = 8;
        // u_m2[8] = 0 (already zeroed)
        // u_tok[MAX_M=8, MAX_U=8] = 0 (already zeroed)
        // u_slot[m=0, u] = u -> at offset 192 + u * 8
        for (int u = 0; u < 8; ++u) buf[192 + u * 8] = u;
        rt_->pdma_h2d_sync(buf.data(), t1_moe_const_.address(), 1024);
    }

    ctrl_dev_    = DeviceBuffer(m_.dev_, align256(kCtrlBytes));
    logits_dev_  = DeviceBuffer(m_.dev_, uint64_t(c.vocab) * 4);
    am_dev_      = DeviceBuffer(m_.dev_, 512);
    topk_t1_dev_ = DeviceBuffer(m_.dev_, 64ull * 1024ull);
    ctrl_host_.assign(kCtrlBytes, 0);
    ready_ = true;
}

Qwen4MoeDirect::~Qwen4MoeDirect() = default;

void Qwen4MoeDirect::finish_init() {
    if (!ready_) return;
    init_fp8_dense();
    init_sram_weights();
    if (hc_sync_t1_ == 0) {
        constexpr uint64_t kT1Sync = 4ull * 256ull;
        hc_sync_hbm_ = DeviceBuffer(m_.dev_, kT1Sync);
        std::vector<uint8_t> z(kT1Sync, 0);
        rt_->pdma_h2d_sync(z.data(), hc_sync_hbm_.address(), z.size());
        hc_sync_t1_ = hc_sync_hbm_.address();
    }
    if (split_sync_ == 0) {
        split_sync_hbm_ = DeviceBuffer(m_.dev_, kSplitSyncBytes);
        std::vector<uint8_t> z(kSplitSyncBytes, 0);
        rt_->pdma_h2d_sync(z.data(), split_sync_hbm_.address(), z.size());
        split_sync_ = split_sync_hbm_.address();
    }
    if (mk_sync_ == 0) {
        mk_sync_hbm_ = DeviceBuffer(m_.dev_, kMkSyncBytes);
        std::vector<uint8_t> z(kMkSyncBytes, 0);
        rt_->pdma_h2d_sync(z.data(), mk_sync_hbm_.address(), z.size());
        mk_sync_ = mk_sync_hbm_.address();
    }
    init_verify();
    init_mtp();
    init_pf();
    // Timing-only ablation: G2E_Q4M_ABLATE=k1,k2,... swaps those TPC kernels for the empty kernel G2E_Q4M_NOOP_ELF,
    // so a profile shows what each kernel costs inside the real plans (dependency/launch cost stays). Outputs become
    // garbage: never set this outside profiling, and never list kernels that produce indices (routing/plans).
    if (const char* ab = std::getenv("G2E_Q4M_ABLATE"); ab && *ab) {
        const char* ne = std::getenv("G2E_Q4M_NOOP_ELF");
        if (!ne || !*ne) throw std::runtime_error("q4m_direct: G2E_Q4M_ABLATE needs G2E_Q4M_NOOP_ELF");
        const uint64_t noop = rt_->load_tpc_elf(ne);
        std::string list(ab);
        for (size_t p = 0; p < list.size();) {
            size_t q = list.find(',', p);
            if (q == std::string::npos) q = list.size();
            const std::string k = list.substr(p, q - p);
            if (!k.empty()) {
                if (!isa_.count(k)) throw std::runtime_error("q4m_direct: G2E_Q4M_ABLATE: unknown kernel " + k);
                isa_[k] = noop;
                std::fprintf(stderr, "[q4m_direct] ABLATE %s -> noop (timing only, outputs invalid)\n", k.c_str());
            }
            p = q + 1;
        }
    }
    std::fprintf(stderr,
                 "[q4m_direct] ready (scratch=%.2f MiB %s, sram_w=%zu+%zu+%zu+%zu, chain=%d, fp8_dense=%d, verify=%d, mtp=%d, pf=%d, hc1=%d, hc2=%d, hc3=%d/%d, rp=%d(m%d,f%d), gf8=%d, qf8=%d, %zu MME, %zu TPC)\n",
                 double(s_.mtp_h1 + m_.cfg_.hc_hidden() * 2 - (sram_scratch_ ? align256(rt_->sram_base()) : scratch_hbm_.address())) / double(1u << 20),
                 sram_scratch_ ? "SRAM" : "HBM", sram_w_.size(), sram_snat_.size(), sram_sint_.size(), sram_sbf16_.size(),
                 rt_->chain_enabled() ? 1 : 0,
                 fp8_dense_ready_ ? 1 : 0, v_ready_ ? 1 : 0, mtp_ready_ ? 1 : 0, pf_ready_ ? 1 : 0,
                 hc1_t1_ ? 1 : 0, hc2_t1_ ? 1 : 0, hc3_t1_ ? 1 : 0, hc3_v_ ? 1 : 0, fused_rp_ ? 1 : 0, plan_mode_, moe_fused_mode_,
                 gdn_conv_f8s_ ? 1 : 0, qsa_prep_f8s_ ? 1 : 0, mme_.size(), isa_.size());
}

const Qwen4MoeDirect::Fp8Weight* Qwen4MoeDirect::find_fp8_weight(const std::string& name) const {
    auto it = fp8_w_.find(name);
    return (it != fp8_w_.end()) ? &it->second : nullptr;
}
uint64_t Qwen4MoeDirect::fp8_q_addr(const std::string& name) const { return fp8_w_q_.address() + fp8_w_.at(name).q_off; }
uint64_t Qwen4MoeDirect::hc_up_f8_t_addr(const std::string& name) const {
    return hc_up_f8_t_.address() + hc_up_f8_t_off_.at(name);
}
uint64_t Qwen4MoeDirect::fp8_snat_addr(const std::string& name, bool use_sram) const {
    if (use_sram) {
        if (auto it = sram_snat_.find(name); it != sram_snat_.end()) return it->second;
    }
    return fp8_w_snat_.address() + fp8_w_.at(name).snat_off;
}
uint64_t Qwen4MoeDirect::fp8_snat_bf16_addr(const std::string& name, bool use_sram) const {
    if (use_sram) {
        if (auto it = sram_sbf16_.find(name); it != sram_sbf16_.end()) return it->second;
    }
    return fp8_w_snat_bf16_.address() + fp8_w_.at(name).snat_bf16_off;
}
uint64_t Qwen4MoeDirect::fp8_sint_addr(const std::string& name, bool use_sram) const {
    if (use_sram) {
        if (auto it = sram_sint_.find(name); it != sram_sint_.end()) return it->second;
    }
    return fp8_w_sint_.address() + fp8_w_.at(name).sint_off;
}
uint64_t Qwen4MoeDirect::weight_addr(const std::string& name) const {
    if (auto it = sram_w_.find(name); it != sram_w_.end()) return it->second;
    return m_.w_.arena().address() + m_.w_.at(name).offset;
}

void Qwen4MoeDirect::restore_sram_weights() {
    if (!sram_w_dirty_ || sram_w_bytes_ == 0 || sram_w_stage_.address() == 0) return;
    rt_->copy_sync(sram_w_stage_.address(), sram_w_start_, sram_w_bytes_);
    sram_w_dirty_ = false;
}

bool Qwen4MoeDirect::verify_ready(uint32_t V) const {
    if (!v_ready_) return false;
    return mme_.count("v" + std::to_string(V) + "_gdn_qkvz_f8") != 0;
}

std::string Qwen4MoeDirect::summary() const {
    if (!ready_) return "off";
    return std::string("Direct FP8 MME+TPC+") + (sram_scratch_ ? "SRAM" : "HBM") +
           (mtp_ready_ ? "+MTP" : "") + (pf_ready_ ? "+PF" : "");
}

void Qwen4MoeDirect::scatter_image_features(uint64_t src_addr, uint64_t dst_addr, uint32_t n_tok) {
    if (!img_scatter_ready() || n_tok == 0) return;
    DirectPlan P(*rt_);
    const uint32_t H = m_.cfg_.hidden;
    const DirectTpcTensor t[] = {
        tt(src_addr, DType::BF16, {H, n_tok}),
        tt(dst_addr, DType::BF16, {4 * H, n_tok}),
    };
    add_tpc(P, isa_.at("q4e_img_scatter_bf16_gaudi2"), t, {}, {n_tok, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
    P.prepare();
    P.run();
}

void Qwen4MoeDirect::init_fp8_dense() {
    if (!ready_ || !rt_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    std::vector<std::string> names;
    names.reserve(512);
    auto add_if = [&](const std::string& nm) {
        if (!m_.w_.has(nm)) return;
        const auto& e = m_.w_.at(nm);
        if (e.dtype != DType::BF16 || e.shape.size() != 2 || (e.shape[1] % 64) != 0) return;
        names.push_back(nm);
    };
    for (uint32_t L = 0; L < c.layers; ++L) {
        add_if(Lw(L, "ahc.down"));
        add_if(Lw(L, "ahc.up"));
        add_if(Lw(L, "mhc.down"));
        add_if(Lw(L, "mhc.up"));
        if (!c.is_qsa[L]) {
            add_if(Lw(L, "gdn.qkvz"));
            add_if(Lw(L, "gdn.out"));
        } else {
            add_if(Lw(L, "attn.qkv_idx"));
            add_if(Lw(L, "attn.o"));
        }
        add_if(Lw(L, "mlp.gate_sh"));
        add_if(Lw(L, "mlp.sh_dn"));
        if (c.ple.enabled && L == c.ple.layer_idx) {
            add_if(Lw(L, "ple.key_proj"));
            add_if(Lw(L, "ple.value_proj"));
        }
    }
    add_if("final_hc.down");
    add_if("final_hc.up");
    add_if("lm_head");
    if (c.has_mtp) {
        add_if("mtp.fc_emb");
        add_if("mtp.fc_hid");
        add_if("mtp.L0.ahc.down");
        add_if("mtp.L0.ahc.up");
        add_if("mtp.L0.mhc.down");
        add_if("mtp.L0.mhc.up");
        add_if("mtp.L0.attn.qkv_idx");
        add_if("mtp.L0.attn.o");
        add_if("mtp.L0.mlp.gate_sh");
        add_if("mtp.L0.mlp.sh_dn");
        add_if("mtp.final_hc.down");
        add_if("mtp.final_hc.up");
    }

    uint64_t q_bytes = 0, snat_bytes = 0, snat_bf16_bytes = 0, sint_bytes = 0;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<std::string>> by_shape;
    for (const auto& nm : names) {
        const auto& e = m_.w_.at(nm);
        Fp8Weight fw{};
        fw.N = uint32_t(e.shape[0]);
        fw.K = uint32_t(e.shape[1]);
        fw.N_pad = (fw.N + 127u) & ~127u;
        fw.q_off = q_bytes;
        fw.snat_off = snat_bytes;
        fw.snat_bf16_off = snat_bf16_bytes;
        fw.sint_off = sint_bytes;
        q_bytes = align256(q_bytes + uint64_t(fw.N) * fw.K);
        snat_bytes = align256(snat_bytes + uint64_t(fw.N) * 4ull);
        snat_bf16_bytes = align256(snat_bf16_bytes + uint64_t(fw.N_pad) * 2ull);
        sint_bytes = align256(sint_bytes + uint64_t(fw.N_pad) * 4ull);
        fp8_w_.emplace(nm, fw);
        by_shape[{fw.K, fw.N}].push_back(nm);
    }

    fp8_w_q_         = DeviceBuffer(m_.dev_, q_bytes);
    fp8_w_snat_      = DeviceBuffer(m_.dev_, snat_bytes);
    fp8_w_snat_bf16_ = DeviceBuffer(m_.dev_, snat_bf16_bytes);
    fp8_w_sint_      = DeviceBuffer(m_.dev_, sint_bytes);

    const uint64_t arena   = m_.w_.arena().address();
    const uint64_t q_base  = fp8_w_q_.address();
    const uint64_t sn_base = fp8_w_snat_.address();
    const uint64_t rq_isa  = isa_.at("q4e_row_quant_f8_gaudi2");
    for (const auto& [kn, list] : by_shape) {
        const uint32_t K = kn.first, N = kn.second;
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {
            tt(arena, DType::BF16, {K, N}),
            tt(q_base, DType::F8, {K, N}),
            tt(sn_base, DType::F32, {1, N}),
        };
        const int tags[] = {0, 1, 2};
        add_tpc(P, rq_isa, t, {}, {N, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, tags);
        P.prepare();
        for (const auto& nm : list) {
            const auto& e  = m_.w_.at(nm);
            const auto& fw = fp8_w_.at(nm);
            P.patch_addr(0, arena + e.offset);
            P.patch_addr(1, q_base + fw.q_off);
            P.patch_addr(2, sn_base + fw.snat_off);
            P.run();
        }
    }

    HostBuffer h_nat(m_.dev_, snat_bytes);
    HostBuffer h_bf16(m_.dev_, snat_bf16_bytes);
    HostBuffer h_int(m_.dev_, sint_bytes);
    std::memset(h_bf16.data(), 0, snat_bf16_bytes);
    std::memset(h_int.data(), 0, sint_bytes);
    m_.stream_.download(fp8_w_snat_, 0, h_nat, 0, snat_bytes);
    m_.stream_.synchronize();
    const auto* nat_b = h_nat.as<const uint8_t>();
    auto* bf16_b = h_bf16.as<uint8_t>();
    auto* int_b  = h_int.as<uint8_t>();
    auto f32_to_bf16_rne = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return uint16_t(u >> 16);
    };
    std::vector<float> padded;
    for (const auto& [nm, fw] : fp8_w_) {
        padded.assign(fw.N_pad, 0.0f);
        std::memcpy(padded.data(), nat_b + fw.snat_off, size_t(fw.N) * sizeof(float));
        if (nm == "lm_head") lm_w_scale_host_.assign(padded.begin(), padded.begin() + fw.N);
        auto* dst_bf = reinterpret_cast<uint16_t*>(bf16_b + fw.snat_bf16_off);
        for (uint32_t i = 0; i < fw.N_pad; ++i) dst_bf[i] = f32_to_bf16_rne(padded[i]);
        const auto inter = DirectRuntime::interleave_f32_scales(padded);
        std::memcpy(int_b + fw.sint_off, inter.data(), inter.size() * sizeof(float));
    }
    m_.stream_.upload(h_bf16, 0, fp8_w_snat_bf16_, 0, snat_bf16_bytes);
    m_.stream_.upload(h_int, 0, fp8_w_sint_, 0, sint_bytes);
    m_.stream_.synchronize();

    // Build pre-transposed contiguous-512B-stride W_up_f8_T [256 (ev=g0/g2, od=g1/g3), 2 (pair), NC (cg), R (k)]!
    if (c.hc_hidden() == 4u * c.hidden && (c.hidden % 128u) == 0) {
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank, NC = H / 128u;
        const uint64_t one_bytes = align256(uint64_t(HC_H) * R);
        std::vector<std::string> up_names;
        up_names.reserve(96);
        for (const auto& nm : names) {
            if (nm.size() >= 3 && nm.compare(nm.size() - 3, 3, ".up") == 0) {
                const auto& fw = fp8_w_.at(nm);
                if (fw.N == HC_H && fw.K == R) up_names.push_back(nm);
            }
        }
        if (!up_names.empty()) {
            const uint64_t tot_bytes = uint64_t(up_names.size()) * one_bytes;
            hc_up_f8_t_ = DeviceBuffer(m_.dev_, tot_bytes);
            HostBuffer h_up_src(m_.dev_, tot_bytes);
            HostBuffer h_up_dst(m_.dev_, tot_bytes);
            for (size_t i = 0; i < up_names.size(); ++i) {
                const auto& fw = fp8_w_.at(up_names[i]);
                hc_up_f8_t_off_[up_names[i]] = uint64_t(i) * one_bytes;
                m_.stream_.download(fp8_w_q_, fw.q_off, h_up_src, uint64_t(i) * one_bytes, uint64_t(HC_H) * R);
            }
            m_.stream_.synchronize();
            const auto* src_base = h_up_src.as<const uint8_t>();
            auto* dst_base = h_up_dst.as<uint8_t>();
            for (size_t i = 0; i < up_names.size(); ++i) {
                const uint8_t* src = src_base + uint64_t(i) * one_bytes;
                uint8_t* dst = dst_base + uint64_t(i) * one_bytes;
                for (uint32_t k = 0; k < R; ++k) {
                    for (uint32_t cg = 0; cg < NC; ++cg) {
                        const uint32_t col0 = cg * 128u;
                        for (uint32_t pair = 0; pair < 2u; ++pair) {
                            const uint32_t g_ev = pair * 2u;
                            const uint32_t g_od = pair * 2u + 1u;
                            uint8_t* out = dst + (((uint64_t(k) * NC + cg) * 2ull + pair) * 256ull);
                            const uint8_t* s_ev = src + uint64_t(g_ev * H + col0) * R + k;
                            const uint8_t* s_od = src + uint64_t(g_od * H + col0) * R + k;
                            for (uint32_t lane = 0; lane < 128u; ++lane) {
                                out[2u * lane + 0u] = s_ev[uint64_t(lane) * R];
                                out[2u * lane + 1u] = s_od[uint64_t(lane) * R];
                            }
                        }
                    }
                }
            }
            m_.stream_.upload(h_up_dst, 0, hc_up_f8_t_, 0, tot_bytes);
            m_.stream_.synchronize();
        }
    }

    fp8_dense_ready_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[q4m_fp8_dense] quantized %zu weights (%.2f GiB FP8 + %.1f MiB scales + %zu W_up_f8_T=%.1f MiB) in %.1f ms\n",
                 fp8_w_.size(), double(q_bytes) / double(1ull << 30),
                 double(snat_bytes + snat_bf16_bytes + sint_bytes) / double(1ull << 20),
                 hc_up_f8_t_off_.size(), double(hc_up_f8_t_.size()) / double(1ull << 20), ms);
}

void Qwen4MoeDirect::init_sram_weights() {
    if (!ready_ || !rt_ || !sram_scratch_ || !fp8_dense_ready_) return;
    if (const char* e = std::getenv("G2E_Q4M_SRAM_WEIGHTS"); e && std::string(e) == "0") return;

    // Disjoint permanent SRAM weight window: [34.75 MiB .. sram_usable) (~13.25 MiB on 48 MiB Gaudi2 SRAM; uses 12.41 MiB!)
    // Safely clear of T=1 [0..5), Verify [5..16), DFlash2 [16..21), AND Rolling-SRAM Prefill [0..34.63)!
    const uint64_t sram_off   = (34ull << 20) + (768ull << 10);
    const uint64_t sram_start = align256(rt_->sram_base() + sram_off);
    const uint64_t sram_end   = rt_->sram_base() + rt_->sram_usable();
    if (sram_start + (1ull << 20) > sram_end) return;
    const uint64_t budget = sram_end - sram_start;

    struct CopyItem {
        const DeviceBuffer* src = nullptr;
        uint64_t src_off = 0, dst_rel = 0, bytes = 0;
    };
    std::vector<CopyItem> items;
    items.reserve(1024);
    uint64_t at = 0;

    auto pin_sbf16 = [&](const std::string& nm) {
        auto it = fp8_w_.find(nm);
        if (it == fp8_w_.end() || sram_sbf16_.count(nm)) return;
        const uint64_t sz = uint64_t(it->second.N_pad) * 2ull;
        const uint64_t al = align256(sz);
        if (at + al > budget) return;
        sram_sbf16_[nm] = sram_start + at;
        items.push_back({&fp8_w_snat_bf16_, it->second.snat_bf16_off, at, sz});
        at += al;
    };
    auto pin_sint = [&](const std::string& nm) {
        auto it = fp8_w_.find(nm);
        if (it == fp8_w_.end() || sram_sint_.count(nm)) return;
        const uint64_t sz = uint64_t(it->second.N_pad) * 4ull;
        const uint64_t al = align256(sz);
        if (at + al > budget) return;
        sram_sint_[nm] = sram_start + at;
        items.push_back({&fp8_w_sint_, it->second.sint_off, at, sz});
        at += al;
    };
    auto pin_snat = [&](const std::string& nm) {
        auto it = fp8_w_.find(nm);
        if (it == fp8_w_.end() || sram_snat_.count(nm)) return;
        const uint64_t sz = uint64_t(it->second.N) * 4ull;
        const uint64_t al = align256(sz);
        if (at + al > budget) return;
        sram_snat_[nm] = sram_start + at;
        items.push_back({&fp8_w_snat_, it->second.snat_off, at, sz});
        at += al;
    };
    auto pin_w = [&](const std::string& nm) {
        if (!m_.w_.has(nm) || sram_w_.count(nm)) return;
        const auto& e = m_.w_.at(nm);
        if (!e.resident || e.bytes == 0) return;
        const uint64_t al = align256(e.bytes);
        if (at + al > budget) return;
        sram_w_[nm] = sram_start + at;
        items.push_back({&m_.w_.arena(), e.offset, at, e.bytes});
        at += al;
    };

    const auto& c = m_.cfg_;
    // Priority 1: HC up BF16 scales (read 81x by 1-TPC/V-TPC hc_mix_q8!) + HC down & dense sint scales (read 200x!)
    for (uint32_t L = 0; L < c.layers; ++L) {
        pin_sbf16(Lw(L, "ahc.up"));
        pin_sbf16(Lw(L, "mhc.up"));
        pin_snat(Lw(L, "ahc.down"));
        pin_snat(Lw(L, "mhc.down"));
        pin_sint(Lw(L, "ahc.down"));
        pin_sint(Lw(L, "mhc.down"));
        pin_sint(Lw(L, "mlp.gate_sh"));
        if (!c.is_qsa[L]) {
            pin_sint(Lw(L, "gdn.qkvz"));
            pin_sint(Lw(L, "gdn.out"));
        } else {
            pin_sint(Lw(L, "attn.qkv_idx"));
            pin_sint(Lw(L, "attn.o"));
        }
        if (c.ple.enabled && L == c.ple.layer_idx) {
            pin_sint(Lw(L, "ple.key_proj"));
            pin_sint(Lw(L, "ple.value_proj"));
        }
    }
    pin_sbf16("final_hc.up");
    pin_snat("final_hc.down");
    pin_sint("final_hc.down");
    if (c.has_mtp) {
        pin_sbf16("mtp.L0.ahc.up");
        pin_sbf16("mtp.L0.mhc.up");
        pin_sbf16("mtp.final_hc.up");
        pin_sint("mtp.fc_emb");
        pin_sint("mtp.fc_hid");
        pin_sint("mtp.L0.ahc.down");
        pin_sint("mtp.L0.mhc.down");
        pin_sint("mtp.L0.attn.qkv_idx");
        pin_sint("mtp.L0.attn.o");
        pin_sint("mtp.L0.mlp.gate_sh");
        pin_sint("mtp.final_hc.down");
    }

    // Priority 2: All norms, GDN conv/decay/dt, QSA q/k/idx norms, shared-expert gates, PLE conv/norms
    for (uint32_t L = 0; L < c.layers; ++L) {
        pin_w(Lw(L, "ahc.norm"));
        pin_w(Lw(L, "mhc.norm"));
        pin_w(Lw(L, "mlp.sh_gate"));
        if (!c.is_qsa[L]) {
            pin_w(Lw(L, "gdn.conv"));
            pin_w(Lw(L, "gdn.neg_a"));
            pin_w(Lw(L, "gdn.dt_bias"));
            pin_w(Lw(L, "gdn.norm"));
        } else {
            pin_w(Lw(L, "attn.q_norm"));
            pin_w(Lw(L, "attn.k_norm"));
            pin_w(Lw(L, "attn.idx_qn"));
            pin_w(Lw(L, "attn.idx_kn"));
        }
        if (c.ple.enabled && L == c.ple.layer_idx) {
            pin_w(Lw(L, "ple.norm_query"));
            pin_w(Lw(L, "ple.norm_key"));
            pin_w(Lw(L, "ple.norm_conv"));
            pin_w(Lw(L, "ple.conv_w"));
        }
    }
    pin_w("final_hc.norm");
    if (c.has_mtp) {
        pin_w("mtp.pre_fc_norm_emb");
        pin_w("mtp.pre_fc_norm_hid");
        pin_w("mtp.L0.ahc.norm");
        pin_w("mtp.L0.mhc.norm");
        pin_w("mtp.L0.attn.q_norm");
        pin_w("mtp.L0.attn.k_norm");
        pin_w("mtp.L0.attn.idx_qn");
        pin_w("mtp.L0.attn.idx_kn");
        pin_w("mtp.L0.mlp.sh_gate");
        pin_w("mtp.final_hc.norm");
    }

    // Priority 3: All 82x hc.inj [8192, 4] BF16 (64 KiB each = 5.13 MiB, read 80x by 1-TPC hc_inj_v8!)
    for (uint32_t L = 0; L < c.layers; ++L) {
        pin_w(Lw(L, "ahc.inj"));
        pin_w(Lw(L, "mhc.inj"));
    }
    if (c.has_mtp) {
        pin_w("mtp.L0.ahc.inj");
        pin_w("mtp.L0.mhc.inj");
    }

    // Reserve permanent zero-initialized 1 KiB SRAM sync slot for T=1 fused HC barriers!
    // Automatically re-zeroed inside restore_sram_weights() after any Rolling-SRAM Prefill!
    constexpr uint64_t kT1SyncBytes = 4ull * 256ull;
    uint64_t sync_rel = 0, sync_bytes = 0;
    if (at + kT1SyncBytes <= budget) {
        sync_rel = at;
        sync_bytes = kT1SyncBytes;
        hc_sync_t1_ = sram_start + sync_rel;
        at += sync_bytes;
        // Split-kernel sync right after it: same zeroed range (also re-zeroed after Rolling-SRAM prefill).
        if (at + kSplitSyncBytes <= budget) {
            split_sync_ = sram_start + at;
            sync_bytes += kSplitSyncBytes;
            at += kSplitSyncBytes;
        }
        // Megakernel & self-fence sync right after split_sync_: auto-zeroed at init & restore_sram_weights().
        if (at + kMkSyncBytes <= budget) {
            mk_sync_ = sram_start + at;
            sync_bytes += kMkSyncBytes;
            at += kMkSyncBytes;
        }
    }

    if (at == 0) return;
    sram_w_stage_ = DeviceBuffer(m_.dev_, at);
    sram_w_start_ = sram_start;
    sram_w_bytes_ = at;
    for (const auto& it : items) {
        m_.stream_.copy(*it.src, it.src_off, sram_w_stage_, it.dst_rel, it.bytes);
    }
    m_.stream_.synchronize();
    if (sync_bytes > 0) {
        std::vector<uint8_t> zeros(sync_bytes, 0);
        rt_->pdma_h2d_sync(zeros.data(), sram_w_stage_.address() + sync_rel, sync_bytes);
    }
    rt_->copy_sync(sram_w_stage_.address(), sram_w_start_, sram_w_bytes_);
    sram_w_dirty_ = false;
    std::fprintf(stderr, "[q4m_sram_w] pinned %zu weights + %zu sint + %zu sbf16 = %.2f / %.2f MiB SRAM ([%.1f .. %.2f MiB))\n",
                 sram_w_.size(), sram_sint_.size(), sram_sbf16_.size(),
                 double(at) / double(1u << 20), double(budget) / double(1u << 20),
                 double(sram_off) / double(1u << 20), double(sram_off + at) / double(1u << 20));
}

void Qwen4MoeDirect::on_slot_resized(uint32_t slot) {
    for (auto it = qsa_attn_plans_.begin(); it != qsa_attn_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = qsa_attn_plans_.erase(it);
        else ++it;
    }
    for (auto it = mtp_t1_plans_.begin(); it != mtp_t1_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = mtp_t1_plans_.erase(it);
        else ++it;
    }
    mtp_kv_only_plans_.clear();
    mtp_v4_plans_.clear();
    mtp_v4_gather_plans_.clear();
    v_qsa_idx_commit_plans_.clear();
    v_kv_qsa_commit_plans_.clear();
    v_qsa_compact_plans_.clear();
    for (auto& [_, ent] : v_qsa_attn_plans_) {
        ent.last_addr0 = ent.last_addr1 = ent.last_addr2 = 0;
    }
}

void Qwen4MoeDirect::prepare_plan(DirectPlan& P, int protect_mode, uint32_t keep_V) {
    auto try_prep = [&]() -> bool {
        try {
            P.prepare();
            return true;
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("plan alloc failed") == std::string::npos) throw;
            return false;
        }
    };
    if (try_prep()) return;

    auto drop_pf_light = [&]() -> bool {
        bool any = !pf_plan_a1_.empty() || !pf_plan_ahc_.empty() || !pf_plan_a2_.empty() ||
                   !pf_swiglu_plans_.empty() || !pf_combine_plan_.empty();
        pf_plan_a1_.clear();
        pf_plan_ahc_.clear();
        pf_plan_a2_.clear();
        pf_swiglu_plans_.clear();
        pf_combine_plan_.clear();
        pf_cached_bi_ = UINT32_MAX;
        return any;
    };
    auto drop_pf_chunks = [&]() -> bool {
        bool any = !pf_w13_chunks_.empty() || !pf_w2_chunks_.empty();
        pf_w13_chunks_.clear();
        pf_w2_chunks_.clear();
        return any;
    };
    auto drop_pfg = [&]() -> bool {
        bool any = bool(pfg_init_plan_) || bool(pfg_fini_plan_) || !pfg_pp_plans_.empty() ||
                   bool(pfq_pack_plan_) || !pfq_chunk_plans_.empty() || bool(pfq_sel_plan_) || bool(pfq_gather_plan_);
        for (auto& b : pfg_body_) if (b) { any = true; b.reset(); }
        pfg_init_plan_.reset();
        pfg_fini_plan_.reset();
        pfg_pp_plans_.clear();
        pf_gdn_plans_built_ = false;
        pfq_pack_plan_.reset();
        pfq_chunk_plans_.clear();
        pfq_sel_plan_.reset();
        pfq_gather_plan_.reset();
        pfq_cached_key_ = {};
        pfq_gather_key_ = {};
        return any;
    };
    auto drop_t1 = [&]() -> bool {
        bool any = !qsa_attn_plans_.empty() || !gdn_plans_.empty() || !qsa_moe_plans_.empty() ||
                   bool(embed_plan_) || bool(ple_plan_) || bool(head_plan_[0]) || bool(head_plan_[1]) || bool(head_plan_[2]);
        qsa_attn_plans_.clear();
        gdn_plans_.clear();
        qsa_moe_plans_.clear();
        embed_plan_.reset();
        ple_plan_.reset();
        head_plan_[0].reset();
        head_plan_[1].reset();
        head_plan_[2].reset();
        return any;
    };
    auto drop_mtp = [&]() -> bool {
        bool any = !mtp_t1_plans_.empty() || !mtp_kv_only_plans_.empty() ||
                   !mtp_v4_plans_.empty() || !mtp_v4_gather_plans_.empty();
        mtp_t1_plans_.clear();
        mtp_kv_only_plans_.clear();
        mtp_v4_plans_.clear();
        mtp_v4_gather_plans_.clear();
        return any;
    };
    auto drop_verify_body = [&]() -> bool {
        bool any = !v_qsa_attn_plans_.empty() || !v_gdn_plans_.empty() || !v_qsa_moe_plans_.empty() ||
                   !v_embed_plans_.empty() || !v_ple_plans_.empty() || !v_head_plans_.empty();
        v_qsa_attn_plans_.clear();
        v_gdn_plans_.clear();
        v_qsa_moe_plans_.clear();
        v_embed_plans_.clear();
        v_ple_plans_.clear();
        v_head_plans_.clear();
        return any;
    };
    auto drop_verify_all = [&]() -> bool {
        bool any = drop_verify_body() || !v_gdn_commit_plans_.empty() ||
                   !v_qsa_idx_commit_plans_.empty() || !v_kv_qsa_commit_plans_.empty() || !v_qsa_compact_plans_.empty() ||
                   bool(v_taps_compact_plan_) || bool(v_hc_compact_plan_) || bool(v_taps_hc_compact_plan_);
        v_gdn_commit_plans_.clear();
        v_qsa_idx_commit_plans_.clear();
        v_kv_qsa_commit_plans_.clear();
        v_qsa_compact_plans_.clear();
        v_taps_compact_plan_.reset();
        v_hc_compact_plan_.reset();
        v_taps_hc_compact_plan_.reset();
        return any;
    };
    auto drop_verify_other_v = [&]() -> bool {
        bool any = false;
        auto erase_other_tuple = [&](auto& mp) {
            for (auto it = mp.begin(); it != mp.end(); ) {
                if (std::get<0>(it->first) != keep_V) { it = mp.erase(it); any = true; }
                else ++it;
            }
        };
        auto erase_other_key = [&](auto& mp) {
            for (auto it = mp.begin(); it != mp.end(); ) {
                if (it->first != keep_V) { it = mp.erase(it); any = true; }
                else ++it;
            }
        };
        erase_other_tuple(v_qsa_attn_plans_);
        erase_other_tuple(v_gdn_plans_);
        erase_other_tuple(v_qsa_moe_plans_);
        erase_other_key(v_embed_plans_);
        for (auto it = v_ple_plans_.begin(); it != v_ple_plans_.end(); ) {
            if (it->first.first != keep_V) { it = v_ple_plans_.erase(it); any = true; }
            else ++it;
        }
        erase_other_tuple(v_gdn_commit_plans_);
        for (auto it = v_head_plans_.begin(); it != v_head_plans_.end(); ) {
            if (it->first.first != keep_V) { it = v_head_plans_.erase(it); any = true; }
            else ++it;
        }
        return any;
    };

    std::fprintf(stderr, "[q4m_direct] SCAL ECB pool full (mode=%d V=%u), evicting idle plan caches...\n",
                 protect_mode, keep_V);
    if (protect_mode == 1) {
        // Verify active: evict prefill -> T1 -> MTP -> other-V verify plans (never touches live keep_V chain!)
        if (drop_pf_light() && try_prep()) return;
        if (drop_pf_chunks() && try_prep()) return;
        if (drop_pfg() && try_prep()) return;
        if (drop_t1() && try_prep()) return;
        if (drop_mtp() && try_prep()) return;
        if (keep_V > 0 && drop_verify_other_v() && try_prep()) return;
    } else if (protect_mode == 2 || protect_mode == 4) {
        // Prefill active: evict verify -> T1 -> MTP -> (if MoE, pfg; if GDN, pf_light/chunks)
        if (drop_verify_all() && try_prep()) return;
        if (drop_t1() && try_prep()) return;
        if (drop_mtp() && try_prep()) return;
        if (protect_mode == 2 && drop_pfg() && try_prep()) return;
        if (protect_mode == 4 && drop_pf_light() && try_prep()) return;
        if (protect_mode == 4 && drop_pf_chunks() && try_prep()) return;
    } else if (protect_mode == 3) {
        // MTP active (may be called inside commit_verify holding raw pointers to v_*_commit_*/compact_*!):
        // evict prefill -> T1 -> verify body ONLY (never evict live commit_verify plans!)
        if (drop_pf_light() && try_prep()) return;
        if (drop_pf_chunks() && try_prep()) return;
        if (drop_pfg() && try_prep()) return;
        if (drop_t1() && try_prep()) return;
        if (drop_verify_body() && try_prep()) return;
    } else {
        // T=1 active: evict prefill -> verify -> MTP
        if (drop_pf_light() && try_prep()) return;
        if (drop_pf_chunks() && try_prep()) return;
        if (drop_pfg() && try_prep()) return;
        if (drop_verify_all() && try_prep()) return;
        if (drop_mtp() && try_prep()) return;
    }
    P.prepare();  // final attempt (rethrows if genuinely out of memory)
}

void Qwen4MoeDirect::clear_layer_plans() {
    gdn_plans_.clear();
    qsa_attn_plans_.clear();
    qsa_moe_plans_.clear();
    head_plan_[0].reset();
    head_plan_[1].reset();
    head_plan_[2].reset();
    v_gdn_plans_.clear();
    v_qsa_moe_plans_.clear();
    v_taps_compact_plan_.reset();
    pfq_pack_plan_.reset();
    pfq_chunk_plans_.clear();
    pfq_sel_plan_.reset();
    pfq_cached_key_ = {};
}

uint32_t Qwen4MoeDirect::dense_bucket(uint32_t rows) const {
    for (uint32_t b : {256u, 512u, 1024u, 2048u})
        if (rows <= b) return b;
    return 2048u;
}

uint32_t Qwen4MoeDirect::block_bucket(uint32_t nb) const {
    for (uint32_t b : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 196608u, 262144u})
        if (nb <= b) return std::min(b, m_.blk_cap(m_.cap_));
    return m_.blk_cap(m_.cap_);
}

// --------------------------------------------------------------------------------------------------------- T=1 Helpers
uint32_t Qwen4MoeDirect::append_hc_read_t1(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                                           int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                                           bool hn_ready, bool quant_x, int sig_inj, uint32_t* inj_sig_out) {
    const auto& c = m_.cfg_;
    auto W = [&](const char* part) { return weight_addr(w_pref + part); };
    const uint32_t HC_H = c.hc_hidden(), R = c.hc_lowrank, H = c.hidden;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = srf(c.eps);
    if (inj_sig_out) *inj_sig_out = 0u;

    int prev_sob = wait_sob;
    uint32_t prev_cnt = wait_tgt;
    if (!hn_ready) {
        const int s_hn = nsob++;
        const DirectTpcTensor tn[] = {tt(h_in, bf, {HC_H, 1}), tt(W("norm"), bf, {HC_H}), tt(s_.hn, bf, {HC_H, 1})};
        const uint32_t c_hn = add_tpc(P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tn, seps, {4, 1, 1, 1, 1}, 0, 4,
                                      prev_sob, prev_cnt, s_hn);
        const int s_q = nsob++;
        const DirectTpcTensor tq[] = {tt(s_.hn, bf, {HC_H, 1}), tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1})};
        prev_cnt = add_tpc(P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {1, 1, 1, 1, 1}, 0, 1, s_hn, c_hn, s_q);
        prev_sob = s_q;
    }

    if (hc1_t1_ && P.lane() == 0 && hc_sync_t1_ != 0 && has_hc_up_f8_t(w_pref + "up")) {
        // 1-Stage Fully-Fused HC (V15): ALL 3 stages + 2 SOB handoffs collapsed into ONE 24-TPC kernel!
        // Safe exclusively on lane 0 (all 24 TPCs co-scheduled with zero cross-lane contention!).
        struct { int32_t with_inj; int32_t write_bf16; } prm{with_inj ? 1 : 0, (with_inj || !quant_x) ? 1 : 0};
        const uint64_t w_inj_addr = with_inj ? W("inj") : s_.hn;
        const DirectTpcTensor t[] = {
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_q_addr(w_pref + "down"), f8, {HC_H, R}), tt(fp8_snat_addr(w_pref + "down"), f32, {R}),
            tt(s_.hn, bf, {HC_H, 1}), tt(w_inj_addr, bf, {HC_H, c.hc_count}),
            tt(hc_up_f8_t_addr(w_pref + "up"), f8, {256u, 2u, H / 128u, R}),
            tt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
            tt(hc_sync_t1_, i32, {64u, 4u}),
            tt(s_.inj_raw, bf, {c.hc_count, 1}),
            tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4m_hc_fused_t1_gaudi2"), t, srf(prm),
                       {24u, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cnt, sig_x);
    }

    if (hc2_t1_ && P.lane() == 0 && hc_sync_t1_ != 0 && has_hc_up_f8_t(w_pref + "up")) {
        // 2-Stage Fused HC (V15): 24-TPC hc_down_inj_f8 (14 KiB L0I) -> 16-TPC hc_up_mix_q8_t1 (<8 KiB L0I, 1-line Barrier 2)!
        // Eliminates MME d_hc_up + 1 SOB + hc_mix_q8_bf16 with BOTH kernels hot inside 16 KiB TPC L0I!
        const int s_d1 = nsob++;
        const int32_t wi = with_inj ? 1 : 0;
        const uint64_t w_inj_addr = with_inj ? W("inj") : s_.hn;
        const DirectTpcTensor td[] = {
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_q_addr(w_pref + "down"), f8, {HC_H, R}), tt(fp8_snat_addr(w_pref + "down"), f32, {R}),
            tt(s_.hn, bf, {HC_H, 1}), tt(w_inj_addr, bf, {HC_H, c.hc_count}),
            tt(s_.hc_d1, bf, {R, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
        };
        const uint32_t c_d1 = add_tpc(P, isa_.at("q4m_hc_down_inj_f8_gaudi2"), td, srf(wi),
                                      {24u, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cnt, s_d1);

        const int32_t wbf = (with_inj || !quant_x) ? 1 : 0;
        const DirectTpcTensor tu[] = {
            tt(s_.hc_d1, bf, {R, 1}),
            tt(hc_up_f8_t_addr(w_pref + "up"), f8, {256u, 2u, H / 128u, R}),
            tt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
            tt(s_.hn, bf, {HC_H, 1}),
            tt(hc_sync_t1_, i32, {64u, 4u}),
            tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4m_hc_up_mix_q8_t1_gaudi2"), tu, srf(wbf),
                       {16u, 1, 1, 1, 1}, 0, 16, s_d1, c_d1, sig_x);
    }

    if (hc3_t1_) {
        // 3-Stage Fused HC: 24-TPC FP8 hc_down+silu(0.25x)[+inj] -> BF16 MME d_hc_up -> 1-TPC hc_mix_q8_bf16!
        // Eliminates ALL 81 hc_silu_q8 launches + 81 SOB handoffs + 80 hc_inj launches (strictly higher precision!).
        const int s_d1 = nsob++;
        const int32_t wi = with_inj ? 1 : 0;
        const uint64_t w_inj_addr = with_inj ? W("inj") : s_.hn;
        const DirectTpcTensor td[] = {
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_q_addr(w_pref + "down"), f8, {HC_H, R}), tt(fp8_snat_addr(w_pref + "down"), f32, {R}),
            tt(s_.hn, bf, {HC_H, 1}), tt(w_inj_addr, bf, {HC_H, c.hc_count}),
            tt(s_.hc_d1, bf, {R, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
        };
        const uint32_t c_d1 = add_tpc(P, isa_.at("q4m_hc_down_inj_f8_gaudi2"), td, srf(wi),
                                      {24u, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cnt, s_d1);

        const int s_u = nsob++;
        const auto& t_up = mme_.at("d_hc_up");
        P.add_mme(t_up, s_.hc_d1, W("up"), s_.hc_u, 0, s_d1, c_d1, s_u);

        const int32_t wbf = (with_inj || !quant_x) ? 1 : 0;
        const DirectTpcTensor tm[] = {
            tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}),
            tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), tm, srf(wbf),
                       {1, 1, 1, 1, 1}, 0, 1, s_u, t_up.signal_count, sig_x);
    }

    // MME FP8 HC Down (overlapped with TPC HC Inj on TPC 23!) -> Fused SiLU+Quant -> MME FP8 HC Up -> Fused Mix+Quant!
    const int s_d1 = nsob++;
    const uint64_t d1_sc_addr = s_.xq_sc;
    const int s_d0 = nsob++;
    const auto& t_dn = mme_.at("d_hc_down_f8");
    P.add_mme(t_dn, s_.xq_f8, fp8_q_addr(w_pref + "down"), s_.hc_d0, 0, prev_sob, prev_cnt, s_d0);
    uint32_t c_inj = 0;
    if (with_inj) {
        const int inj_sob = (sig_inj >= 0) ? sig_inj : s_d0;
        const uint32_t inj_tpc0 = (sig_inj >= 0) ? 23u : 0u;
        const DirectTpcTensor ti[] = {tt(s_.hn, bf, {HC_H, 1}), tt(W("inj"), bf, {HC_H, c.hc_count}), tt(s_.inj_raw, bf, {c.hc_count})};
        c_inj = add_tpc(P, isa_.at("q4e_hc_inj_v8_bf16_gaudi2"), ti, {}, {1, 1, 1, 1, 1}, 0, 1, prev_sob, prev_cnt, inj_sob, 0xa, {}, 0, inj_tpc0);
        if (inj_sig_out && sig_inj >= 0) *inj_sig_out = c_inj;
    }
    const DirectTpcTensor td1[] = {
        tt(s_.hc_d0, bf, {R, 1}), tt(s_.xq_sc, f32, {64, 1}),
        tt(fp8_sint_addr(w_pref + "down"), f32, {R}),
        tt(s_.hc_d1, f8, {R, 1}), tt(s_.xq_sc, f32, {64, 1}),
    };
    const uint32_t d0_wait = t_dn.signal_count + ((sig_inj >= 0) ? 0u : c_inj);
    const uint32_t c_d1 = add_tpc(P, isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), td1, {},
                                  {1, 1, 1, 1, 1}, 0, 1, s_d0, d0_wait, s_d1);

    const int s_u = nsob++;
    const auto& t_up = mme_.at("d_hc_up_f8");
    P.add_mme(t_up, s_.hc_d1, fp8_q_addr(w_pref + "up"), s_.hc_u, 0, s_d1, c_d1, s_u);

    const int32_t wbf = (with_inj || !quant_x) ? 1 : 0;
    const DirectTpcTensor tm[] = {
        tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}),
        tt(d1_sc_addr, f32, {64, 1}), tt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
        tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
    };
    return add_tpc(P, isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), tm, srf(wbf),
                   {1, 1, 1, 1, 1}, 0, 1, s_u, t_up.signal_count, sig_x);
}

void Qwen4MoeDirect::append_moe_t1(DirectPlan& P, int& nsob, const std::string& lp, uint64_t h_mid, uint64_t h_out,
                                   int wait_sob, uint32_t wait_tgt, int final_sig,
                                   const std::string& next_ahc_norm, uint64_t tap_dst, int32_t tap_idx) {
    const auto& c = m_.cfg_;
    auto W = [&](const char* part) { return weight_addr(lp + part); };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;

    // 1. MLP HC read (mhc.norm + q8 already fused!; hc_inj fused or decoupled onto s_moe!)
    const int s_moe = nsob++;
    const int s_xm = nsob++;
    uint32_t c_minj = 0;
    const uint32_t c_xm = append_hc_read_t1(P, nsob, h_mid, lp + "mhc.", wait_sob, wait_tgt, s_xm, true, true, true, s_moe, &c_minj);

    // 2. MME d_mlp_gsh_f8 OVERLAPPED with TPC q4e_mlp_shg (decoupled onto s_moe on TPC 23!)
    const int s_gsh = nsob++;
    const auto& t_gsh = mme_.at("d_mlp_gsh_f8");
    P.add_mme(t_gsh, s_.xq_f8, fp8_q_addr(lp + "mlp.gate_sh"), s_.mlp_gsh, 0, s_xm, c_xm, s_gsh);
    const DirectTpcTensor tshg[] = {tt(s_.x_in, bf, {H, 1}), tt(W("mlp.sh_gate"), bf, {H, 1}), tt(s_.mlp_sh_gate, bf, {1, 1})};
    const uint32_t c_shg = add_tpc(P, isa_.at("q4e_mlp_shg_bf16_gaudi2"), tshg, {}, {1, 1, 1, 1, 1}, 0, 1, s_xm, c_xm, s_moe, 0xa, {}, 0, 23);
    const uint32_t gsh_cnt = t_gsh.signal_count;

    // 3. Parallel: q4e_sh_act_f8s (SwiGLU + shared act!) + EITHER fused route+moe_up_t1 OR legacy route256 -> moe_up_t1!
    const bool use_fused_rt1 = isa_.count("q4m_route_moe_up_t1_gaudi2") != 0 &&
                               !(std::getenv("G2E_Q4M_FUSED_RT1") && std::string(std::getenv("G2E_Q4M_FUSED_RT1")) == "0");
    const int s_sha = nsob++;
    {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_gsh, bf, {E + 2 * c.shared_inter, 1}),
            tt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
            tt(s_.xq_sc, f32, {64, 1}),
            tt(s_.mlp_sh_act, bf, {c.shared_inter, 1}),
        };
        add_tpc(P, isa_.at("q4e_sh_act_f8s_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_gsh, gsh_cnt, s_sha, 0xa, {}, 0, 23);
    }

    // 4. Exact BF16 MME d_mlp_shdn (0% critical path!) OVERLAPPED with 16/24-TPC Native [128,128]-Block FP8 MoE Up+Dn!
    const auto& t_shdn = mme_.at("d_mlp_shdn");
    P.add_mme(t_shdn, s_.mlp_sh_act, W("mlp.sh_dn"), s_.mlp_sh_dn, 0, s_sha, 1, s_moe);

    const int s_up = nsob++;
    if (use_fused_rt1) {
        const DirectTpcTensor t[] = {
            tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(s_.mlp_gsh, bf, {E + 2 * c.shared_inter, 1}),
            tt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
            tt(s_.mlp_idx, i32, {64, 16}), tt(s_.mlp_rw, f32, {J, 1}),
            tt(W("w13.q"), f8, {2 * F, H, E}), tt(W("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
            tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
        };
        add_tpc(P, isa_.at("q4m_route_moe_up_t1_gaudi2"), t, {}, {16, 1, 1, 1, 1}, 0, 16, s_gsh, gsh_cnt, s_up);
    } else {
        const int s_rt = nsob++;
        {
            const int32_t use_f8s = 1;
            const DirectTpcTensor t[] = {
                tt(s_.mlp_gsh, bf, {E + 2 * c.shared_inter, 1}),
                tt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                tt(s_.xq_sc, f32, {64, 1}),
                tt(s_.mlp_idx, i32, {J, 1}),
                tt(s_.mlp_rw, f32, {J, 1}),
            };
            add_tpc(P, isa_.at("q4m_route256_gaudi2"), t, srf(use_f8s), {1, 1, 1, 1, 1}, 0, 1, s_gsh, gsh_cnt, s_rt);
        }
        {
            const DirectTpcTensor t[] = {
                tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(s_.mlp_idx, i32, {J + 1}),
                tt(W("w13.q"), f8, {2 * F, H, E}), tt(W("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
            };
            add_tpc(P, isa_.at("q4m_moe_up_t1_gaudi2"), t, {}, {16, 1, 1, 1, 1}, 0, 16, s_rt, 1, s_up);
        }
    }

    // 5. 24-TPC Native [128,128]-Block FP8 MoE Down!
    uint32_t c_dn = 0;
    {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
            tt(s_.mlp_idx, i32, {J + 1}),
            tt(W("w2.q"), f8, {H, F, E}), tt(W("w2.s"), f32, {(H / 128) * (F / 128), E}),
            tt(s_.mlp_ys, bf, {H, J, 1}),
        };
        c_dn = add_tpc(P, isa_.at("q4m_moe_dn_t1_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_up, 16, s_moe);
    }

    // 6. Fused MoE Combine + Shared Expert + MLP HC Inject + Next-Layer HC Norm + Per-Row FP8 Quant!
    const bool has_tap = (tap_dst != 0 && tap_idx >= 0);
    const int s_cb = has_tap ? nsob++ : final_sig;
    const uint64_t next_nw = weight_addr(next_ahc_norm);
    const DirectTpcTensor tcb[] = {
        tt(s_.mlp_ys, bf, {H, J, 1}), tt(s_.mlp_rw, f32, {J, 1}),
        tt(s_.mlp_sh_dn, bf, {H, 1}), tt(s_.mlp_sh_gate, bf, {1, 1}),
        tt(h_mid, bf, {HC_H, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
        tt(next_nw, bf, {HC_H}),
        tt(h_out, bf, {HC_H, 1}), tt(s_.hn, bf, {HC_H, 1}),
        tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
    };
    const uint32_t c_cb = add_tpc(P, isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), tcb, srf(c.eps),
                                  {1, 1, 1, 1, 1}, 0, 1, s_moe, t_shdn.signal_count + c_dn + c_minj + c_shg, s_cb);

    if (has_tap) {
        // Capture DFlash2 tap: mean over 4 HC streams -> [5*H, 1] at slot tap_idx
        const DirectTpcTensor tt_tap[] = {tt(h_out, bf, {HC_H, 1}), tt(tap_dst, bf, {5 * H, 1})};
        add_tpc(P, isa_.at("q4e_hc_mean_bf16_gaudi2"), tt_tap, srf(tap_idx), {H / 128, 1, 1, 1, 1}, 0, 16, s_cb, c_cb, final_sig);
    }
}

DirectPlan& Qwen4MoeDirect::get_embed_plan() {
    if (embed_plan_) return *embed_plan_;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    const uint64_t emb_addr = arena + m_.w_.at("embed").offset;
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    int nsob = 0;
    const int s_emb = nsob++;
    const DirectTpcTensor te[] = {
        tt(emb_addr, bf, {c.hidden, c.vocab}),
        tt(ctrl_dev_.address() + kOffIds, DType::I32, {1}),
        tt(s_.h0, bf, {c.hc_hidden(), 1}),
    };
    const uint32_t c_emb = add_tpc(*P, isa_.at("q4e_embed_hc_bf16_gaudi2"), te, {}, {c.hidden / 128, 1, 1, 1, 1}, 0, 16, -1, 0, s_emb);
    // Pre-compute L0.ahc norm + FP8 quant so every layer L=0..39 enters with hn/xq_f8/xq_sc ready!
    const int s_hn = nsob++;
    const DirectTpcTensor tn[] = {
        tt(s_.h0, bf, {c.hc_hidden(), 1}),
        tt(weight_addr("L0.ahc.norm"), bf, {c.hc_hidden()}),
        tt(s_.hn, bf, {c.hc_hidden(), 1}),
    };
    const uint32_t c_hn = add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tn, srf(c.eps), {4, 1, 1, 1, 1}, 0, 4, s_emb, c_emb, s_hn);
    const DirectTpcTensor tq[] = {
        tt(s_.hn, bf, {c.hc_hidden(), 1}),
        tt(s_.xq_f8, f8, {c.hc_hidden(), 1}),
        tt(s_.xq_sc, f32, {64, 1}),
    };
    add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {1, 1, 1, 1, 1}, 0, 1, s_hn, c_hn, -1);
    prepare_plan(*P, 0);
    embed_plan_ = std::move(P);
    return *embed_plan_;
}

DirectPlan& Qwen4MoeDirect::get_ple_plan(uint32_t /*slot*/, int side) {
    if (!ple_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        auto W = [&](const char* part) { return weight_addr(Lw(L, part)); };
        const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
        const auto seps = srf(c.eps);
        const uint64_t ple_addr = ctrl_dev_.address() + kOffPle;
        int nsob = 0;

        // Quantize PLE embedding [2048, 1] -> s_.xq_f8/sc, while norm_query runs in parallel!
        const int s_pq = nsob++;
        {
            const DirectTpcTensor t[] = {tt(ple_addr, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1})};
            add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, s_pq);
        }
        const int s_nq = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.h0, bf, {HC_H, 1}), tt(W("ple.norm_query"), bf, {HC_H}), tt(s_.ple_qn, bf, {HC_H, 1})};
            add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, -1, 0, s_nq);
        }

        // FP8 MME key_proj + value_proj
        const int s_km = nsob++, s_vm = nsob++;
        const auto& tk = mme_.at("d_ple_key_f8");
        const auto& tv = mme_.at("d_ple_val_f8");
        P->add_mme(tk, s_.xq_f8, fp8_q_addr(Lw(L, "ple.key_proj")), s_.ple_k, 0, s_pq, 1, s_km);
        P->add_mme(tv, s_.xq_f8, fp8_q_addr(Lw(L, "ple.value_proj")), s_.ple_v, 0, -1, 0, s_vm);

        const int s_ksc = nsob++;
        uint32_t c_ksc = 0;
        {
            const DirectTpcTensor t[] = {
                tt(s_.ple_k, bf, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr(Lw(L, "ple.key_proj")), f32, {HC_H}), tt(s_.ple_k, bf, {HC_H, 1}),
            };
            c_ksc = add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_km, tk.signal_count, s_ksc);
        }
        uint32_t c_vsc = 0;
        {
            const DirectTpcTensor t[] = {
                tt(s_.ple_v, bf, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr(Lw(L, "ple.value_proj")), f32, {H}), tt(s_.ple_v, bf, {H, 1}),
            };
            c_vsc = add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 16, s_vm, tv.signal_count, s_nq);
        }
        {
            const DirectTpcTensor t[] = {tt(s_.ple_k, bf, {HC_H, 1}), tt(W("ple.norm_key"), bf, {HC_H}), tt(s_.ple_kn, bf, {HC_H, 1})};
            add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, s_ksc, c_ksc, s_nq);
        }

        const int s_gv = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.ple_kn, bf, {HC_H, 1}), tt(s_.ple_qn, bf, {HC_H, 1}),
                                         tt(s_.ple_v, bf, {H, 1}), tt(s_.ple_gv, bf, {HC_H, 1})};
            add_tpc(*P, isa_.at("q4e_ple_gate_bf16_gaudi2"), t, {}, {4, 1, 1, 1, 1}, 0, 4, s_nq, 4 + c_vsc + 4, s_gv);
        }
        const int s_gvn = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.ple_gv, bf, {HC_H, 1}), tt(W("ple.norm_conv"), bf, {HC_H}), tt(s_.ple_gvn, bf, {HC_H, 1})};
            add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, s_gv, 4, s_gvn);
        }
        const int s_pc = nsob++;
        uint32_t c_pc = 0;
        {
            const DirectTpcTensor t[] = {
                tt(s_.ple_gvn, bf, {HC_H, 1}), tt(s_.ple_gv, bf, {HC_H, 1}), tt(s_.h0, bf, {HC_H, 1}),
                tt(m_.ple_conv_[side].address(), bf, {HC_H, SL}), tt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                tt(s_.h0, bf, {HC_H, 1}), tt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
            c_pc = add_tpc(*P, isa_.at("q4e_ple_conv_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, 4, s_pc, 0xa, tags);
        }
        // Re-norm + quantize post-PLE h0 for L1.ahc!
        const int s_hn = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.h0, bf, {HC_H, 1}), tt(W("ahc.norm"), bf, {HC_H}), tt(s_.hn, bf, {HC_H, 1})};
            add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, s_pc, c_pc, s_hn);
        }
        {
            const DirectTpcTensor t[] = {tt(s_.hn, bf, {HC_H, 1}), tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1})};
            add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_hn, 4, -1);
        }
        prepare_plan(*P, 0);
        ple_plan_ = std::move(P);
    }
    ple_plan_->patch_addr(0, m_.ple_conv_[side].address());
    ple_plan_->patch_addr(1, m_.ple_conv_[1 - side].address());
    return *ple_plan_;
}

DirectPlan& Qwen4MoeDirect::get_gdn_plan(uint32_t /*slot*/, uint32_t L, int side, int ssm_side) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    auto it = gdn_plans_.find(L);
    if (it == gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        auto W = [&](const char* part) { return weight_addr(Lw(L, part)); };
        const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
        const auto seps = srf(c.eps);
        int nsob = 0;

        // 1. Attention HC read (hn + xq_f8/sc already ready!; hc_inj fused or decoupled onto s_om!)
        const int s_om = nsob++;
        const int s_xa = nsob++;
        uint32_t c_ainj = 0;
        const uint32_t c_xa = append_hc_read_t1(*P, nsob, s_.h0, Lw(L, "ahc."), -1, 0, s_xa, true, true, true, s_om, &c_ainj);

        // 2+3. FP8 MME gdn_qkvz OVERLAPPED with TPC q4m_gdn_ba_v16_bf16 -> Fused rescale + conv1d + SiLU + state shift!
        const int s_qm = nsob++;
        const auto& t_qkvz = mme_.at("d_gdn_qkvz_f8");
        P->add_mme(t_qkvz, s_.xq_f8, fp8_q_addr(Lw(L, "gdn.qkvz")), s_.gdn_qkvz, 0, s_xa, c_xa, s_qm);
        const int s_conv = nsob++;
        uint32_t c_conv = 0;
        if (gdn_conv_f8s_) {
            const DirectTpcTensor tba[] = {tt(s_.x_in, bf, {H, 1}), tt(W("gdn.ba"), bf, {H, 2 * HV}), tt(s_.gdn_ba, bf, {2 * HV})};
            const uint32_t c_ba = add_tpc(*P, isa_.at("q4m_gdn_ba_v16_bf16_gaudi2"), tba, {},
                                          {1, 1, 1, 1, 1}, 0, 1, s_xa, c_xa, s_conv, 0xa, {}, 0, 23);
            const uint32_t Nq = Cg + HV * DV;
            const DirectTpcTensor tcf[] = {
                tt(s_.gdn_qkvz, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr(Lw(L, "gdn.qkvz")), f32, {Nq}),
                tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                tt(W("gdn.conv"), bf, {Cg, KC}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
            c_conv = c_ba + add_tpc(*P, isa_.at("q4m_gdn_conv_f8s_bf16_gaudi2"), tcf, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24,
                                    s_qm, t_qkvz.signal_count, s_conv, 0xa, tags);
        } else {
            const int s_qkvz = nsob++;
            uint32_t c_ba = 0;
            {
                const DirectTpcTensor t[] = {tt(s_.x_in, bf, {H, 1}), tt(W("gdn.ba"), bf, {H, 2 * HV}), tt(s_.gdn_ba, bf, {2 * HV})};
                c_ba = add_tpc(*P, isa_.at("q4m_gdn_ba_v16_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xa, c_xa, s_qkvz);
            }
            uint32_t c_qsc = 0;
            {
                const uint32_t Nq = Cg + HV * DV;
                const DirectTpcTensor t[] = {
                    tt(s_.gdn_qkvz, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
                    tt(fp8_sint_addr(Lw(L, "gdn.qkvz")), f32, {Nq}), tt(s_.gdn_qkvz, bf, {Nq, 1}),
                };
                c_qsc = add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24,
                                s_qm, t_qkvz.signal_count, s_qkvz);
            }
            {
                const DirectTpcTensor t[] = {
                    tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}),
                    tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                    tt(W("gdn.conv"), bf, {Cg, KC}),
                    tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                    tt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                };
                const int tags[] = {-1, 0, -1, -1, 1};
                c_conv = add_tpc(*P, isa_.at("q4e_gdn_conv_step_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1}, 0, 24,
                                 s_qkvz, c_ba + c_qsc, s_conv, 0xa, tags);
            }
        }

        // 4+5. Balanced 24-TPC GDN SSM step (max 172 rows/TPC vs 256!) -> Fused RMSNorm + Sigmoid(z) + FP8 Quant!
        const int s_ssm = nsob++;
        uint32_t c_ssm = 0;
        const int s_oq = nsob++;
        if (gdn_bal_t1_) {
            const DirectTpcTensor ts[] = {
                tt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(s_.gdn_ba, bf, {2 * HV, 1}),
                tt(W("gdn.neg_a"), f32, {HV}),
                tt(W("gdn.dt_bias"), f32, {HV}),
                tt(s_.attn_gated, bf, {HV * DV, 1}),
                tt(s_.gdn_part, bf, {DV, 3, 8}),
            };
            const int tags[] = {2, -1, -1, -1, -1, -1, -1};
            c_ssm = add_tpc(*P, isa_.at("q4m_gdn_ssm_raw_t1_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24,
                            s_conv, c_conv, s_ssm, 0xa, tags);
            struct { float eps; int32_t mode; } gp{c.eps, 0};
            const DirectTpcTensor tq[] = {
                tt(s_.attn_gated, bf, {HV * DV, 1}),
                tt(s_.gdn_part, bf, {DV, 3, 8}),
                tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}),
                tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr(Lw(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                tt(W("gdn.norm"), bf, {DV}),
                tt(s_.xq_f8, f8, {HV * DV, 1}),
                tt(s_.xq_sc, f32, {64, 1}),
            };
            add_tpc(*P, isa_.at("q4m_gdn_norm_sig_q8_f8s_gaudi2"), tq, srf(gp), {1, 1, 1, 1, 1}, 0, 1, s_ssm, c_ssm, s_oq);
        } else {
            const DirectTpcTensor t[] = {
                tt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}),
                tt(s_.gdn_ba, bf, {2 * HV, 1}),
                tt(W("gdn.neg_a"), f32, {HV}),
                tt(W("gdn.dt_bias"), f32, {HV}),
                tt(W("gdn.norm"), bf, {DV}),
                tt(s_.attn_gated, bf, {HV * DV, 1}),
            };
            const int tags[] = {2, -1, -1, -1, -1, -1, -1, -1};
            c_ssm = add_tpc(*P, isa_.at("q4e_gdn_ssm_sig_bf16_gaudi2"), t, seps, {HV, 1, 1, 1, 1}, 0, 24,
                            s_conv, c_conv, s_ssm, 0xa, tags);
            const DirectTpcTensor tq[] = {tt(s_.attn_gated, bf, {HV * DV, 1}), tt(s_.xq_f8, f8, {HV * DV, 1}), tt(s_.xq_sc, f32, {64, 1})};
            add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {1, 1, 1, 1, 1}, 0, 1, s_ssm, c_ssm, s_oq);
        }
        const auto& t_out = mme_.at("d_out_4096_f8");
        P->add_mme(t_out, s_.xq_f8, fp8_q_addr(Lw(L, "gdn.out")), s_.y_out, 0, s_oq, 1, s_om);

        const int s_hmid = nsob++;
        uint32_t c_hmid = 0;
        {
            const DirectTpcTensor t[] = {
                tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}),
                tt(s_.xq_sc, f32, {64, 1}), tt(fp8_sint_addr(Lw(L, "gdn.out")), f32, {H}),
                tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(W("mhc.norm"), bf, {HC_H}),
                tt(s_.h1, bf, {HC_H, 1}), tt(s_.hn, bf, {HC_H, 1}),
                tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            };
            c_hmid = add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps,
                             {1, 1, 1, 1, 1}, 0, 1, s_om, t_out.signal_count + c_ainj, s_hmid);
        }

        // 6. MoE + fused next-layer ahc.norm (or final_hc.norm) + optional DFlash2 tap
        const std::string next_nw = (L + 1 < c.layers) ? Lw(L + 1, "ahc.norm") : std::string("final_hc.norm");
        uint64_t tap_dst = 0;
        int32_t tap_idx = -1;
        if (L < m_.tap_idx_.size() && m_.tap_idx_[L] >= 0 && m_.taps_buf_.address() != 0) {
            tap_dst = m_.taps_buf_.address();
            tap_idx = m_.tap_idx_[L];
        }
        append_moe_t1(*P, nsob, Lw(L, ""), s_.h1, s_.h0, s_hmid, c_hmid, -1, next_nw, tap_dst, tap_idx);

        prepare_plan(*P, 0);
        it = gdn_plans_.emplace(L, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, m_.gdn_conv_[side][gi].address());
    ref.patch_addr(1, m_.gdn_conv_[1 - side][gi].address());
    ref.patch_addr(2, m_.gdn_ssm_[ssm_side][gi].address());
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_qsa_attn_plan(uint32_t slot, uint32_t L, int side, uint32_t dense_S, uint32_t sparse_NB) {
    const auto key = std::make_tuple(slot, L, side, dense_S, sparse_NB);
    if (auto it = qsa_attn_plans_.find(key); it != qsa_attn_plans_.end()) return *it->second;
    if (qsa_attn_plans_.size() >= 60) {
        for (auto it = qsa_attn_plans_.begin(); it != qsa_attn_plans_.end(); ) {
            if (std::get<0>(it->first) != slot || std::get<3>(it->first) != dense_S || std::get<4>(it->first) != sparse_NB)
                it = qsa_attn_plans_.erase(it);
            else ++it;
        }
    }
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t G = NH / KV;  // 8
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_;
    const uint32_t cap_blk = m_.blk_cap(cap);
    auto W = [&](const char* part) { return weight_addr(Lw(L, part)); };
    const uint64_t c_rows = ctrl_dev_.address() + kOffRows;
    const uint64_t c_pos0 = ctrl_dev_.address() + kOffPos0;
    const uint64_t c_cos  = ctrl_dev_.address() + kOffCos;
    const uint64_t c_sin  = ctrl_dev_.address() + kOffSin;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = srf(c.eps);
    int nsob = 0;

    // 1. Attention HC read (hn + xq_f8/sc already ready!; hc_inj fused or decoupled onto s_om!)
    const int s_om = nsob++;
    const int s_xa = nsob++;
    uint32_t c_ainj = 0;
    const uint32_t c_xa = append_hc_read_t1(*P, nsob, s_.h0, Lw(L, "ahc."), -1, 0, s_xa, true, true, true, s_om, &c_ainj);

    // 2. FP8 MME d_qsa_qkv_idx_f8 + Fused FP8-rescale + QKV-prep + KV-commit (or split fallback)
    const int s_qm = nsob++;
    const auto& t_qkv = mme_.at("d_qsa_qkv_idx_f8");
    P->add_mme(t_qkv, s_.xq_f8, fp8_q_addr(Lw(L, "attn.qkv_idx")), s_.qsa_qkv_idx, 0, s_xa, c_xa, s_qm);
    const uint64_t kc_addr = m_.k_cache_[qi].address();
    const uint64_t vc_addr = m_.v_cache_[qi].address();
    const int s_kv = nsob++;
    int s_qk_wait = s_kv;
    uint32_t c_qk_wait = 3;
    uint32_t c_gath_wait = 3;
    uint32_t c_iprep_om = 0;
    const int s_iprep = (sparse_NB > 0) ? nsob++ : (qsa_prep_f8s_ ? s_om : s_kv);

    if (qsa_prep_f8s_) {
        const uint32_t Nq = QKV_W + IDX_W;
        const int s_prep = nsob++;
        struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
        const DirectTpcTensor tp[] = {
            tt(s_.qsa_qkv_idx, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_sint_addr(Lw(L, "attn.qkv_idx")), f32, {Nq}),
            tt(W("attn.q_norm"), bf, {D}), tt(W("attn.k_norm"), bf, {D}),
            tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}), tt(c_rows, i32, {1}),
            tt(s_.qsa_q, bf, {D, G, KV}), tt(s_.qsa_gate, bf, {NH * D, 1}),
            tt(kc_addr, bf, {D, cap, KV}), tt(vc_addr, bf, {D, cap, KV}),
            tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
        };
        const uint32_t c_prep = add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, srf(qp_prm),
                                        {(NH / 2) + 1, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_prep);
        // Dense: hide q4e_qsa_idx_prep on TPC 23 behind d_qk1/sm/pv1 (signaling s_om)!
        // Sparse: q4e_qsa_idx_prep runs immediately after s_prep and feeds d_idx_{NB}!
        const DirectTpcTensor ti[] = {
            tt(s_.qsa_qkv_idx, bf, {QKV_W + IDX_W, 1}),
            tt(W("attn.idx_qn"), bf, {ID}), tt(W("attn.idx_kn"), bf, {ID}),
            tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}),
            tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
            tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
            tt(c_pos0, i32, {1}),
            tt(s_.qsa_idx_q, bf, {ID, INH, 1}),
            tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
            tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
            tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
        };
        const uint32_t ip_tpc0 = (sparse_NB == 0) ? 23u : 0u;
        const uint32_t c_ip = add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), ti, seps,
                                      {1, 1, 1, 1, 1}, 0, 1, s_prep, c_prep, s_iprep, 0xa, {}, 0, ip_tpc0);
        if (sparse_NB == 0) c_iprep_om = c_ip;
        s_qk_wait = s_prep;
        c_qk_wait = c_prep;
        c_gath_wait = 1;
    } else {
        const int s_qkv = nsob++;
        uint32_t c_qkv = 0;
        {
            const uint32_t Nq = QKV_W + IDX_W;
            const DirectTpcTensor t[] = {
                tt(s_.qsa_qkv_idx, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr(Lw(L, "attn.qkv_idx")), f32, {Nq}), tt(s_.qsa_qkv_idx, bf, {Nq, 1}),
            };
            c_qkv = add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24,
                            s_qm, t_qkv.signal_count, s_qkv);
        }

        const int s_prep = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_qkv_idx, bf, {QKV_W, 1}),
                tt(W("attn.q_norm"), bf, {D}), tt(W("attn.k_norm"), bf, {D}),
                tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}),
                tt(s_.qsa_q, bf, {D, NH, 1}), tt(s_.qsa_gate, bf, {NH * D, 1}),
                tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
            };
            add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qkv, s_prep);
        }
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_qkv_idx, bf, {QKV_W + IDX_W, 1}),
                tt(W("attn.idx_qn"), bf, {ID}), tt(W("attn.idx_kn"), bf, {ID}),
                tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}),
                tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                tt(c_pos0, i32, {1}),
                tt(s_.qsa_idx_q, bf, {ID, INH, 1}),
                tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
            };
            add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qkv, s_iprep);
        }
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
                tt(c_rows, i32, {1}),
                tt(kc_addr, bf, {D, cap, KV}), tt(vc_addr, bf, {D, cap, KV}),
            };
            add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, 2, s_prep, 1, s_kv);
        }
    }

    int s_pv = -1;
    uint32_t pv_cnt = 0;
    const uint64_t q_stride = uint64_t(G) * D * 2;
    if (sparse_NB == 0) {
        const uint32_t S = dense_S;
        const auto& t_qk = mme_.at("d_qk1_" + std::to_string(S));
        const auto& t_pv = mme_.at("d_pv1_" + std::to_string(S));
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t sc_stride = uint64_t(G) * S * 2;

        const int s_qk = nsob++;
        P->add_mme(t_qk, s_.qsa_q, kc_addr, s_.qsa_sc, 0, s_qk_wait, c_qk_wait, s_qk);
        P->add_mme(t_qk, s_.qsa_q + q_stride, kc_addr + kv_stride, s_.qsa_sc + sc_stride, 0, -1, 0, s_qk);

        const int s_sm = nsob++;
        const int32_t use_mask = 0;
        const DirectTpcTensor tsm[] = {
            tt(s_.qsa_sc, bf, {S, G, KV}), tt(c_pos0, i32, {1}), tt(s_.qsa_probs, bf, {S, G, KV}),
        };
        const uint32_t c_sm = add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, srf(use_mask), {NH, 1, 1, 1, 1}, 0, 24,
                                      s_qk, 2 * t_qk.signal_count, s_sm);

        s_pv = nsob++;
        P->add_mme(t_pv, s_.qsa_probs, vc_addr, s_.qsa_pv, 0, s_sm, c_sm, s_pv);
        P->add_mme(t_pv, s_.qsa_probs + sc_stride, vc_addr + kv_stride, s_.qsa_pv + q_stride, 0, -1, 0, s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    } else {
        const uint32_t NB = sparse_NB;
        const uint32_t S = 2176;
        int last_bsc_sob = -1;
        uint32_t last_bsc_cnt = 0;
        if (NB <= 65536u) {
            const auto& t_idx = mme_.at("d_idx_" + std::to_string(NB));
            const int s_isc = nsob++;
            P->add_mme(t_idx, s_.qsa_idx_q, m_.idx_blk_k_[qi].address(), s_.qsa_idx_sc, 0, s_iprep, 1, s_isc);

            const int s_bsc = nsob++;
            const uint32_t nbg = NB / 64;
            const DirectTpcTensor t[] = {
                tt(s_.qsa_idx_sc, f32, {NB, INH, 1}), tt(c_pos0, i32, {1}), tt(s_.qsa_bsc, f32, {NB, 1}),
            };
            last_bsc_cnt = add_tpc(*P, isa_.at("q4e_qsa_score_gaudi2"), t, {}, {nbg, 1, 1, 1, 1}, 0, 24, s_isc, t_idx.signal_count, s_bsc);
            last_bsc_sob = s_bsc;
        } else {
            // Double-buffered tiled 65536-block indexer for 512K..1M context (0 new MME templates, strictly monotonic fences!)
            const auto& t_idx = mme_.at("d_idx_65536");
            const uint32_t n_chunks = NB / 65536u;
            const uint64_t sc_stride_chk = 65536ull * INH * 4ull;
            std::vector<int> s_bsc_c(n_chunks);
            std::vector<uint32_t> c_bsc_c(n_chunks);
            for (uint32_t k = 0; k < n_chunks; ++k) {
                const int s_isc = nsob++;
                s_bsc_c[k] = nsob++;
                const uint64_t dst_sc = s_.qsa_idx_sc + uint64_t(k & 1u) * sc_stride_chk;
                const uint64_t src_bk = m_.idx_blk_k_[qi].address() + uint64_t(k) * 65536ull * ID * 2ull;
                const int mme_ws = (k == 0) ? s_iprep : ((k == 1) ? -1 : s_bsc_c[k - 2]);
                const uint32_t mme_wt = (k == 0) ? 1u : ((k == 1) ? 0u : c_bsc_c[k - 2]);
                P->add_mme(t_idx, s_.qsa_idx_q, src_bk, dst_sc, 0, mme_ws, mme_wt, s_isc);

                struct { int32_t bo; int32_t iu; } prm{int32_t(k * 65536u), 0};
                const DirectTpcTensor t[] = {
                    tt(dst_sc, f32, {65536, INH, 1}), tt(c_pos0, i32, {1}),
                    tt(s_.qsa_bsc + uint64_t(k) * 65536ull * 4ull, f32, {65536, 1}),
                };
                c_bsc_c[k] = add_tpc(*P, isa_.at("q4m_qsa_score_off_gaudi2"), t, srf(prm), {65536u / 64u, 1, 1, 1, 1},
                                     0, 24, s_isc, t_idx.signal_count, s_bsc_c[k]);
            }
            last_bsc_sob = s_bsc_c.back();
            last_bsc_cnt = c_bsc_c.back();
        }
        if (t1_tk_par_ready_ && NB >= 4096u && v_utk_scr_.address() != 0) {
            const uint64_t ub = v_utk_scr_.address();
            const int s_th = nsob++, s_tr = nsob++, s_ts = nsob++;
            {
                const DirectTpcTensor t[] = {
                    tt(s_.qsa_bsc, f32, {NB, 1}),
                    tt(c_pos0, i32, {1}),
                    tt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                };
                add_tpc(*P, isa_.at("q4m_qsa_tk512_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                        last_bsc_sob, last_bsc_cnt, s_th);
            }
            {
                const int32_t nb_i32 = int32_t(NB);
                const DirectTpcTensor t[] = {
                    tt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                    tt(c_pos0, i32, {1}),
                    tt(ub + kUtkOffMeta, i32, {128}),
                };
                add_tpc(*P, isa_.at("q4m_qsa_tk512_reduce_gaudi2"), t, srf(nb_i32), {1, 1, 1, 1, 1}, 0, 1,
                        s_th, 24, s_tr);
            }
            {
                const DirectTpcTensor t[] = {
                    tt(s_.qsa_bsc, f32, {NB, 1}),
                    tt(ub + kUtkOffMeta, i32, {128}),
                    tt(ub + kUtkOffCandGt, i32, {2048}),
                    tt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    tt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                };
                add_tpc(*P, isa_.at("q4m_qsa_tk512_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                        s_tr, 1, s_ts);
            }
            {
                const DirectTpcTensor t[] = {
                    tt(ub + kUtkOffMeta, i32, {128}),
                    tt(ub + kUtkOffCandGt, i32, {2048}),
                    tt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    tt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                    tt(s_.qsa_topb, i32, {c.block_topk()}),
                };
                add_tpc(*P, isa_.at("q4m_qsa_tk512_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                        s_ts, 24, s_kv);
            }
        } else {
            const DirectTpcTensor t[] = {tt(s_.qsa_bsc, f32, {NB, 1}), tt(s_.qsa_topb, i32, {c.block_topk()})};
            add_tpc(*P, isa_.at("q4e_qsa_topk512_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, last_bsc_sob, last_bsc_cnt, s_kv);
        }

        const int s_gath = nsob++;
        uint32_t c_gath = 0;
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_topb, i32, {c.block_topk()}),
                tt(kc_addr, bf, {D, cap, KV}), tt(vc_addr, bf, {D, cap, KV}),
                tt(c_pos0, i32, {1}),
                tt(s_.qsa_sel_k, bf, {D, S, KV}), tt(s_.qsa_sel_v, bf, {D, S, KV}),
                tt(s_.qsa_mask_tmp, bf, {S, 1}),
            };
            c_gath = add_tpc(*P, isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), t, {}, {513, KV, 1, 1, 1}, 0, 24, s_kv, c_gath_wait, s_gath);
        }

        const auto& t_qk = mme_.at("d_qk1_2176");
        const auto& t_pv = mme_.at("d_pv1_2176");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t sc_stride = uint64_t(G) * S * 2;
        const int s_qk = nsob++;
        P->add_mme(t_qk, s_.qsa_q, s_.qsa_sel_k, s_.qsa_sc, 0, s_gath, c_gath, s_qk);
        P->add_mme(t_qk, s_.qsa_q + q_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc_stride, 0, -1, 0, s_qk);

        const int s_sm = nsob++;
        const int32_t use_mask = 1;
        const DirectTpcTensor tsm[] = {
            tt(s_.qsa_sc, bf, {S, G, KV}), tt(c_pos0, i32, {1}), tt(s_.qsa_probs, bf, {S, G, KV}),
        };
        const uint32_t c_sm = add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, srf(use_mask), {NH, 1, 1, 1, 1}, 0, 24,
                                      s_qk, 2 * t_qk.signal_count, s_sm);

        s_pv = nsob++;
        P->add_mme(t_pv, s_.qsa_probs, s_.qsa_sel_v, s_.qsa_pv, 0, s_sm, c_sm, s_pv);
        P->add_mme(t_pv, s_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q_stride, 0, -1, 0, s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    }

    // 4. Fused QSA Gate + FP8 Quant (exact F32 ink_sigmoid matching Verify 100%!) -> MME d_out_4096_f8 -> Fused HC inject + mhc.norm + q8!
    const int s_gq = nsob++;
    {
        const DirectTpcTensor t[] = {
            tt(s_.qsa_pv, bf, {D, G, KV}),
            tt(s_.qsa_gate, bf, {NH * D, 1}),
            tt(s_.xq_f8, f8, {NH * D, 1}),
            tt(s_.xq_sc, f32, {64, 1}),
        };
        add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_pv, pv_cnt, s_gq);
    }
    const auto& t_out = mme_.at("d_out_4096_f8");
    P->add_mme(t_out, s_.xq_f8, fp8_q_addr(Lw(L, "attn.o")), s_.y_out, 0, s_gq, 1, s_om);
    {
        const DirectTpcTensor t[] = {
            tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}),
            tt(s_.xq_sc, f32, {64, 1}), tt(fp8_sint_addr(Lw(L, "attn.o")), f32, {H}),
            tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(W("mhc.norm"), bf, {HC_H}),
            tt(s_.h1, bf, {HC_H, 1}), tt(s_.hn, bf, {HC_H, 1}),
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps,
                {1, 1, 1, 1, 1}, 0, 1, s_om, t_out.signal_count + c_ainj + c_iprep_om, -1);
    }

    prepare_plan(*P, 0);
    auto& ref = *P;
    qsa_attn_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_qsa_moe_plan(uint32_t L) {
    if (auto it = qsa_moe_plans_.find(L); it != qsa_moe_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const std::string next_nw = (L + 1 < c.layers) ? Lw(L + 1, "ahc.norm") : std::string("final_hc.norm");
    uint64_t tap_dst = 0;
    int32_t tap_idx = -1;
    if (L < m_.tap_idx_.size() && m_.tap_idx_[L] >= 0 && m_.taps_buf_.address() != 0) {
        tap_dst = m_.taps_buf_.address();
        tap_idx = m_.tap_idx_[L];
    }
    int nsob = 0;
    append_moe_t1(*P, nsob, Lw(L, ""), s_.h1, s_.h0, -1, 0, -1, next_nw, tap_dst, tap_idx);
    prepare_plan(*P, 0);
    auto& ref = *P;
    qsa_moe_plans_.emplace(L, std::move(P));
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_head_plan(int mode) {
    const int idx = (mode >= 0 && mode <= 2) ? mode : 0;
    if (head_plan_[idx]) return *head_plan_[idx];
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const auto f32 = DType::F32, i32 = DType::I32;
    int nsob = 0;

    // final_hc.norm + q8 was ALREADY computed by L39's q4e_moe_combine_hc_norm_q8!
    const int s_fx = nsob++;
    const uint32_t c_fx = append_hc_read_t1(*P, nsob, s_.h0, "final_hc.", -1, 0, s_fx, false, true, true);

    const int s_lm = nsob++;
    const auto& t_lm = mme_.at("d_lmhead_f8");
    P->add_mme(t_lm, s_.xq_f8, fp8_q_addr("lm_head"), logits_dev_.address(), 0, s_fx, c_fx, s_lm);

    if (idx == 1) {
        const DirectTpcTensor t[] = {
            tt(logits_dev_.address(), f32, {c.vocab, 1}),
            tt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
            tt(am_dev_.address(), f32, {3, 1}),
            tt(am_dev_.address() + 256, i32, {3, 1}),
        };
        add_tpc(*P, isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
    } else if (idx == 2) {
        const uint64_t pv_off = 0, pi_off = 256ull * 3ull * 4ull, pm_off = pi_off + 256ull * 3ull * 4ull;
        const DirectTpcTensor t[] = {
            tt(logits_dev_.address(), f32, {c.vocab, 1}),
            tt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
            tt(s_.xq_sc, f32, {64, 1}),
            tt(topk_t1_dev_.address() + pv_off, f32, {256, 3, 1}),
            tt(topk_t1_dev_.address() + pi_off, i32, {256, 3, 1}),
            tt(topk_t1_dev_.address() + pm_off, f32, {64, 3, 1}),
        };
        add_tpc(*P, isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
    } else {
        const DirectTpcTensor t[] = {
            tt(logits_dev_.address(), f32, {c.vocab, 1}),
            tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
        };
        add_tpc(*P, isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
    }
    prepare_plan(*P, 0);
    head_plan_[idx] = std::move(P);
    return *head_plan_[idx];
}

void Qwen4MoeDirect::download_t1_raw_logits_rescaled(float row_xsc, float* dst) {
    const uint64_t V = m_.cfg_.vocab;
    rt_->pdma_d2h_sync(logits_dev_.address(), dst, V * sizeof(float));
    for (uint64_t i = 0; i < V; ++i) dst[i] *= lm_w_scale_host_[i] * row_xsc;
}

void Qwen4MoeDirect::step(int32_t tok, std::array<int32_t, 3> pos3d, bool want_logits,
                          std::vector<float>* logits, int32_t* argmax_out, TopK64Part* topk64_out) {
    if (sram_w_dirty_) restore_sram_weights();
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t pos0 = m_.pos_;
    if (pos0 + 1 > m_.cap_) m_.set_capacity(m_.round_capacity(pos0 + 1));

    // Populate 5.4 KiB control block (ids, rows, pos0, cos, sin, PLE n-gram lookup)
    std::memcpy(ctrl_host_.data() + kOffIds,  &tok,  4);
    std::memcpy(ctrl_host_.data() + kOffRows, &pos0, 4);
    std::memcpy(ctrl_host_.data() + kOffPos0, &pos0, 4);
    const std::array<int32_t, 3> p1[1] = {pos3d};
    m_.build_rope_tables(p1, reinterpret_cast<float*>(ctrl_host_.data() + kOffCos),
                         reinterpret_cast<float*>(ctrl_host_.data() + kOffSin));
    if (c.ple.enabled && m_.ple_.loaded()) {
        const int32_t t1[1] = {tok};
        m_.ple_.lookup(t1, m_.ple_ctx_, reinterpret_cast<uint16_t*>(ctrl_host_.data() + kOffPle));
    }

    const uint32_t cur_len = pos0 + 1;
    const bool use_sparse = (cur_len > c.indexer_budget);
    const uint32_t dense_S = use_sparse ? 0u : dense_bucket(cur_len);
    const uint32_t sparse_NB = use_sparse ? block_bucket(cur_len / c.indexer_compress) : 0u;
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;

    if (qsa_attn_plans_.size() >= 40) qsa_attn_plans_.clear();

    t1_chain_buf_.clear();
    t1_chain_buf_.reserve(56);
    t1_chain_buf_.push_back(&get_embed_plan());
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (c.ple.enabled && L == c.ple.layer_idx) t1_chain_buf_.push_back(&get_ple_plan(slot, side));
        if (!c.is_qsa[L]) {
            t1_chain_buf_.push_back(&get_gdn_plan(slot, L, side, ssm_side));
        } else {
            t1_chain_buf_.push_back(&get_qsa_attn_plan(slot, L, side, dense_S, sparse_NB));
            t1_chain_buf_.push_back(&get_qsa_moe_plan(L));
        }
    }
    const bool need_head = want_logits || argmax_out != nullptr || topk64_out != nullptr;
    const int head_mode = want_logits ? 0 : (topk64_out != nullptr ? 2 : 1);
    if (need_head) t1_chain_buf_.push_back(&get_head_plan(head_mode));

    const bool use_chain_io = !(std::getenv("G2E_Q4M_CHAIN_IO") && std::string(std::getenv("G2E_Q4M_CHAIN_IO")) == "0");
    if (want_logits && logits) {
        logits->resize(c.vocab);
        if (use_chain_io) {
            rt_->run_chain_io(t1_chain_buf_, ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes,
                              logits_dev_.address(), logits->data(), uint64_t(c.vocab) * 4);
        } else {
            rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes);
            rt_->run_chain(t1_chain_buf_);
            rt_->pdma_d2h_sync(logits_dev_.address(), logits->data(), uint64_t(c.vocab) * 4);
        }
        if (argmax_out) {
            *argmax_out = int32_t(std::max_element(logits->begin(), logits->end()) - logits->begin());
        }
    } else if (head_mode == 2 && topk64_out) {
        const uint64_t pv_off = 0, pi_off = 256ull * 3ull * 4ull, pm_off = pi_off + 256ull * 3ull * 4ull;
        const uint64_t tk_bytes = pm_off + 64ull * 3ull * 4ull;  // 6,912 bytes (144x smaller than 1 MB logits!)
        alignas(64) uint8_t tk_buf[7168];
        if (use_chain_io) {
            rt_->run_chain_io(t1_chain_buf_, ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes,
                              topk_t1_dev_.address(), tk_buf, tk_bytes);
        } else {
            rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes);
            rt_->run_chain(t1_chain_buf_);
            rt_->pdma_d2h_sync(topk_t1_dev_.address(), tk_buf, tk_bytes);
        }
        std::memcpy(topk64_out->val.data(), tk_buf + pv_off, 768 * sizeof(float));
        std::memcpy(topk64_out->idx.data(), tk_buf + pi_off, 768 * sizeof(int32_t));
        const auto* pm = reinterpret_cast<const float*>(tk_buf + pm_off);
        topk64_out->max_bound = std::max(pm[0], std::max(pm[64], pm[128]));
        topk64_out->row_xsc   = pm[1];
        if (argmax_out) {
            int best = 0;
            for (int i = 1; i < 768; ++i)
                if (topk64_out->val[i] > topk64_out->val[best]) best = i;
            *argmax_out = topk64_out->idx[best];
        }
    } else if (head_mode == 1 && argmax_out) {
        uint8_t am[512];
        if (use_chain_io) {
            rt_->run_chain_io(t1_chain_buf_, ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes,
                              am_dev_.address(), am, 512);
        } else {
            rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes);
            rt_->run_chain(t1_chain_buf_);
            rt_->pdma_d2h_sync(am_dev_.address(), am, 512);
        }
        const auto* vals = reinterpret_cast<const float*>(am);
        const auto* idxs = reinterpret_cast<const int32_t*>(am + 256);
        int best = 0;
        for (int i = 1; i < 3; ++i) if (vals[i] > vals[best]) best = i;
        *argmax_out = idxs[best];
    } else {
        if (use_chain_io) {
            rt_->run_chain_io(t1_chain_buf_, ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes, 0, nullptr, 0);
        } else {
            rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes);
            rt_->run_chain(t1_chain_buf_);
        }
    }

    // Keep Native 1L MTP KV in exact lockstep (if MTP active) and save last pre-mixer HC [8192]
    if (m_.mtp_active() && m_.mtp_last_hc_.address() != 0) {
        if (mtp_ready_ && pos0 > 0 && m_.mtp_pos_ == pos0 - 1) {
            const int32_t t1[1] = {tok};
            const int32_t mp = int32_t(pos0 - 1) + int32_t(m_.mrope_delta_);
            const std::array<int32_t, 3> mp3[1] = {{mp, mp, mp}};
            mtp_ingest_kv_only(t1, m_.mtp_last_hc_.address(), pos0 - 1, mp3);
        }
        std::vector<uint8_t> tmp(c.hc_hidden() * 2);
        rt_->pdma_d2h_sync(s_.h0, tmp.data(), tmp.size());
        rt_->pdma_h2d_sync(tmp.data(), m_.mtp_last_hc_.address(), tmp.size());
    }
    if (m_.dflash2_active() && m_.taps_buf_.address() != 0) {
        m_.dflash2_->ingest_context(m_.taps_buf_.address(), 1, pos0);
    }

    m_.pos_ += 1;
    m_.state_side_ = 1 - side;
    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4MoeDirect::profile_stages() {
    if (!ready_) return;
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;
    auto bench = [&](const char* name, DirectPlan& p, int mult) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::fprintf(stderr, "[q4m_prof] %-24s %7.1f us (x%2d = %5.2f ms)\n", name, us, mult, us * mult * 1e-3);
    };
    bench("embed", get_embed_plan(), 1);
    if (c.ple.enabled) bench("ple", get_ple_plan(slot, side), 1);
    bench("gdn_layer", get_gdn_plan(slot, 0, side, ssm_side), int(m_.n_gdn_));
    bench("qsa_attn_S256", get_qsa_attn_plan(slot, 3, side, 256, 0), int(m_.n_qsa_));
    bench("qsa_moe", get_qsa_moe_plan(3), int(m_.n_qsa_));
    bench("head_argmax", get_head_plan(1), 1);
    bench("head_topk64", get_head_plan(2), 1);
    bench("head_logits", get_head_plan(0), 1);

    // Chained 40-layer end-to-end timing (eliminates per-plan host sync overhead!)
    {
        std::vector<DirectPlan*> chain;
        chain.reserve(56);
        chain.push_back(&get_embed_plan());
        for (uint32_t L = 0; L < c.layers; ++L) {
            if (c.ple.enabled && L == c.ple.layer_idx) chain.push_back(&get_ple_plan(slot, side));
            if (!c.is_qsa[L]) {
                chain.push_back(&get_gdn_plan(slot, L, side, ssm_side));
            } else {
                chain.push_back(&get_qsa_attn_plan(slot, L, side, 256, 0));
                chain.push_back(&get_qsa_moe_plan(L));
            }
        }
        chain.push_back(&get_head_plan(1));
        rt_->run_chain(chain);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) rt_->run_chain(chain);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        std::fprintf(stderr, "[q4m_prof] FULL 40L run_chain()     %6.2f ms  (%6.1f tok/s)\n", ms, 1000.0 / ms);
    }

    // Fine-grained sub-op micro-profiler (each op repeated 10x INSIDE ONE DirectPlan to exclude host/QMAN sync overhead!)
    auto W = [&](uint32_t L, const char* part) { return weight_addr(Lw(L, part)); };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t F = c.moe_inter, E = c.experts, J = c.topk;
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = srf(c.eps);
    auto sub = [&](const char* name, auto&& add_one, int mult) {
        DirectPlan P(*rt_);
        constexpr int kInner = 8;
        int prev_sob = -1;
        uint32_t prev_cnt = 0;
        for (int k = 0; k < kInner; ++k) {
            const int sig = (k + 1 < kInner) ? k : -1;
            prev_cnt = add_one(P, prev_sob, prev_cnt, sig);
            prev_sob = sig;
        }
        P.prepare();
        P.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) P.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (10.0 * kInner);
        std::fprintf(stderr, "[q4m_sub ] %-26s %6.2f us (x%2d = %5.2f ms)\n", name, us, mult, us * mult * 1e-3);
    };

    // Make sure s_.mlp_idx holds valid routed experts from L3 before profiling MoE kernels
    get_qsa_moe_plan(3).run();

    sub("tpc:hc_down_inj_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t wi = 1;
        const DirectTpcTensor td[] = {
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_q_addr("L0.ahc.down"), f8, {HC_H, R}), tt(fp8_snat_addr("L0.ahc.down"), f32, {R}),
            tt(s_.hn, bf, {HC_H, 1}), tt(W(0, "ahc.inj"), bf, {HC_H, c.hc_count}),
            tt(s_.hc_d1, bf, {R, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
        };
        return add_tpc(P, isa_.at("q4m_hc_down_inj_f8_gaudi2"), td, srf(wi), {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 81);
    if (isa_.count("q4m_hc_fused_t1_gaudi2") && hc_sync_t1_ != 0 && has_hc_up_f8_t("L0.ahc.up")) {
        sub("tpc:hc_fused_t1(1-stage)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            struct { int32_t wi; int32_t wbf; } prm{1, 1};
            const DirectTpcTensor t[] = {
                tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_q_addr("L0.ahc.down"), f8, {HC_H, R}), tt(fp8_snat_addr("L0.ahc.down"), f32, {R}),
                tt(s_.hn, bf, {HC_H, 1}), tt(W(0, "ahc.inj"), bf, {HC_H, c.hc_count}),
                tt(hc_up_f8_t_addr("L0.ahc.up"), f8, {256u, 2u, H / 128u, R}),
                tt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
                tt(hc_sync_t1_, i32, {64u, 4u}),
                tt(s_.inj_raw, bf, {c.hc_count, 1}),
                tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            };
            return add_tpc(P, isa_.at("q4m_hc_fused_t1_gaudi2"), t, srf(prm), {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 81);
    }
    if (isa_.count("q4m_hc_up_mix_q8_t1_gaudi2") && hc_sync_t1_ != 0 && has_hc_up_f8_t("L0.ahc.up")) {
        sub("tpc:hc_up_mix_q8_t1(2st)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const int32_t wbf = 1;
            const DirectTpcTensor tu[] = {
                tt(s_.hc_d1, bf, {R, 1}),
                tt(hc_up_f8_t_addr("L0.ahc.up"), f8, {256u, 2u, H / 128u, R}),
                tt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
                tt(s_.hn, bf, {HC_H, 1}),
                tt(hc_sync_t1_, i32, {64u, 4u}),
                tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            };
            return add_tpc(P, isa_.at("q4m_hc_up_mix_q8_t1_gaudi2"), tu, srf(wbf), {16, 1, 1, 1, 1}, 0, 16, ws, wt, sig);
        }, 81);
    }
    sub("tpc:hc_up_mix_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor tu[] = {
            tt(s_.hc_d1, bf, {R, 1}), tt(fp8_q_addr("L0.ahc.up"), f8, {R, HC_H}),
            tt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}), tt(s_.hn, bf, {HC_H, 1}), tt(s_.x_in, bf, {H, 1}),
        };
        return add_tpc(P, isa_.at("q4m_hc_up_mix_f8_gaudi2"), tu, {}, {H / 16, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 81);
    if (std::filesystem::exists(mme_dir_ + "/d_hc_down_f8") && std::filesystem::exists(mme_dir_ + "/d_hc_up_f8")) {
        const auto m_dn = MmeTemplate::load_dir(mme_dir_ + "/d_hc_down_f8");
        const auto m_up = MmeTemplate::load_dir(mme_dir_ + "/d_hc_up_f8");
        sub("mme:d_hc_down_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            P.add_mme(m_dn, s_.xq_f8, fp8_q_addr("L0.ahc.down"), s_.hc_d0, 0, ws, wt, sig);
            return m_dn.signal_count;
        }, 81);
        sub("mme:d_hc_up_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            P.add_mme(m_up, s_.hc_d1, fp8_q_addr("L0.ahc.up"), s_.hc_u, 0, ws, wt, sig);
            return m_up.signal_count;
        }, 81);
    }
    if (mme_.count("d_hc_up")) {
        sub("mme:d_hc_up(bf16)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const auto& m = mme_.at("d_hc_up");
            P.add_mme(m, s_.hc_d1, W(0, "ahc.up"), s_.hc_u, 0, ws, wt, sig);
            return m.signal_count;
        }, 81);
    }
    if (isa_.count("q4e_hc_mix_q8_bf16_gaudi2")) {
        sub("tpc:hc_mix_q8_bf16", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const int32_t wbf = 1;
            const DirectTpcTensor t[] = {
                tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}),
                tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            };
            return add_tpc(P, isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), t, srf(wbf), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
        }, 81);
    }
    sub("tpc:hc_silu_qtr_f8s_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.hc_d0, bf, {R, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_sint_addr("L0.ahc.down"), f32, {R}),
            tt(s_.hc_d1, f8, {R, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 81);
    sub("tpc:hc_mix_q8_f8s", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t wbf = 1;
        const DirectTpcTensor t[] = {
            tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}),
            tt(s_.xq_sc, f32, {64, 1}), tt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
            tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, srf(wbf), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 81);
    sub("tpc:row_quant_f8(2048)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1})};
        return add_tpc(P, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 81);
    sub("mme:d_gdn_qkvz_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("d_gdn_qkvz_f8");
        P.add_mme(m, s_.xq_f8, fp8_q_addr("L0.gdn.qkvz"), s_.gdn_qkvz, 0, ws, wt, sig);
        return m.signal_count;
    }, 30);
    sub("tpc:gdn_ba_v16", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {tt(s_.x_in, bf, {H, 1}), tt(W(0, "gdn.ba"), bf, {H, 2 * HV}), tt(s_.gdn_ba, bf, {2 * HV})};
        return add_tpc(P, isa_.at("q4m_gdn_ba_v16_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 30);
    sub("tpc:fp8_rescale(12288)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const uint32_t Nq = Cg + HV * DV;
        const DirectTpcTensor t[] = {
            tt(s_.gdn_qkvz, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Nq}), tt(s_.gdn_qkvz, bf, {Nq, 1}),
        };
        return add_tpc(P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 30);
    if (isa_.count("q4m_gdn_conv_f8s_bf16_gaudi2")) {
        sub("tpc:gdn_conv_f8s(fused)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const uint32_t Nq = Cg + HV * DV;
            const DirectTpcTensor t[] = {
                tt(s_.gdn_qkvz, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Nq}),
                tt(m_.gdn_conv_[side][0].address(), bf, {Cg, KC - 1}),
                tt(W(0, "gdn.conv"), bf, {Cg, KC}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(m_.gdn_conv_[1 - side][0].address(), bf, {Cg, KC - 1}),
            };
            return add_tpc(P, isa_.at("q4m_gdn_conv_f8s_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 30);
    }
    sub("tpc:gdn_conv_step", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(m_.gdn_conv_[side][0].address(), bf, {Cg, KC - 1}),
            tt(W(0, "gdn.conv"), bf, {Cg, KC}), tt(s_.gdn_qkv_c, bf, {Cg, 1}),
            tt(m_.gdn_conv_[1 - side][0].address(), bf, {Cg, KC - 1}),
        };
        return add_tpc(P, isa_.at("q4e_gdn_conv_step_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 30);
    sub("tpc:gdn_ssm_sig", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(m_.gdn_ssm_[ssm_side][0].address(), f32, {DK, DV, HV}), tt(s_.gdn_qkv_c, bf, {Cg, 1}),
            tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(s_.gdn_ba, bf, {2 * HV, 1}),
            tt(W(0, "gdn.neg_a"), f32, {HV}), tt(W(0, "gdn.dt_bias"), f32, {HV}),
            tt(W(0, "gdn.norm"), bf, {DV}), tt(s_.attn_gated, bf, {HV * DV, 1}),
        };
        return add_tpc(P, isa_.at("q4e_gdn_ssm_sig_bf16_gaudi2"), t, seps, {HV, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 30);
    if (gdn_bal_t1_) {
        sub("tpc:gdn_ssm_raw_t1(24)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                tt(m_.gdn_ssm_[ssm_side][0].address(), f32, {DK, DV, HV}), tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(s_.gdn_ba, bf, {2 * HV, 1}), tt(W(0, "gdn.neg_a"), f32, {HV}), tt(W(0, "gdn.dt_bias"), f32, {HV}),
                tt(s_.attn_gated, bf, {HV * DV, 1}), tt(s_.gdn_part, bf, {DV, 3, 8}),
            };
            return add_tpc(P, isa_.at("q4m_gdn_ssm_raw_t1_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 30);
        sub("tpc:gdn_norm_sig_q8(T1)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            struct { float eps; int32_t mode; } gp{c.eps, 0};
            const DirectTpcTensor t[] = {
                tt(s_.attn_gated, bf, {HV * DV, 1}), tt(s_.gdn_part, bf, {DV, 3, 8}),
                tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Cg + HV * DV}), tt(W(0, "gdn.norm"), bf, {DV}),
                tt(s_.xq_f8, f8, {HV * DV, 1}), tt(s_.xq_sc, f32, {64, 1}),
            };
            return add_tpc(P, isa_.at("q4m_gdn_norm_sig_q8_f8s_gaudi2"), t, srf(gp), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
        }, 30);
    }
    sub("tpc:row_quant_f8(4096)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {tt(s_.attn_gated, bf, {HV * DV, 1}), tt(s_.xq_f8, f8, {HV * DV, 1}), tt(s_.xq_sc, f32, {64, 1})};
        return add_tpc(P, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 30);
    sub("mme:d_out_4096_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("d_out_4096_f8");
        P.add_mme(m, s_.xq_f8, fp8_q_addr("L0.gdn.out"), s_.y_out, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    sub("tpc:hc_inj_norm_f8s_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}),
            tt(s_.xq_sc, f32, {64, 1}), tt(fp8_sint_addr("L0.gdn.out"), f32, {H}),
            tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(W(0, "mhc.norm"), bf, {HC_H}),
            tt(s_.h1, bf, {HC_H, 1}), tt(s_.hn, bf, {HC_H, 1}),
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 40);
    sub("mme:d_mlp_gsh_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("d_mlp_gsh_f8");
        P.add_mme(m, s_.xq_f8, fp8_q_addr("L3.mlp.gate_sh"), s_.mlp_gsh, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    sub("tpc:route256", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t u8 = 1;
        const DirectTpcTensor t[] = {
            tt(s_.mlp_gsh, bf, {E + 2 * c.shared_inter, 1}), tt(fp8_sint_addr("L3.mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
            tt(s_.xq_sc, f32, {64, 1}), tt(s_.mlp_idx, i32, {J, 1}), tt(s_.mlp_rw, f32, {J, 1}),
        };
        return add_tpc(P, isa_.at("q4m_route256_gaudi2"), t, srf(u8), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 40);
    sub("mme:d_mlp_shdn(bf16)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("d_mlp_shdn");
        P.add_mme(m, s_.mlp_sh_act, W(3, "mlp.sh_dn"), s_.mlp_sh_dn, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    sub("tpc:moe_up_f8b128_m12", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
            tt(s_.mlp_idx, i32, {J + 1}),
            tt(W(3, "w13.q"), f8, {2 * F, H, E}), tt(W(3, "w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
            tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
        };
        return add_tpc(P, isa_.at("q4m_moe_up_t1_gaudi2"), t, {}, {16, 1, 1, 1, 1}, 0, 16, ws, wt, sig);
    }, 40);
    if (isa_.count("q4m_route_moe_up_t1_gaudi2")) {
        sub("tpc:route_moe_up_t1", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                tt(s_.xq_f8, f8, {H, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(s_.mlp_gsh, bf, {E + 2 * c.shared_inter, 1}),
                tt(fp8_sint_addr("L3.mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                tt(s_.mlp_idx, i32, {64, 16}), tt(s_.mlp_rw, f32, {J, 1}),
                tt(W(3, "w13.q"), f8, {2 * F, H, E}), tt(W(3, "w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
            };
            return add_tpc(P, isa_.at("q4m_route_moe_up_t1_gaudi2"), t, {}, {16, 1, 1, 1, 1}, 0, 16, ws, wt, sig);
        }, 40);
    }
    sub("tpc:moe_dn_f8b128_m12", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_act_f8, f8, {256, F / 128, J, 1}), tt(s_.mlp_act_sc, f32, {F / 128, J, 1}),
            tt(s_.mlp_idx, i32, {J + 1}),
            tt(W(3, "w2.q"), f8, {H, F, E}), tt(W(3, "w2.s"), f32, {(H / 128) * (F / 128), E}),
            tt(s_.mlp_ys, bf, {H, J, 1}),
        };
        return add_tpc(P, isa_.at("q4m_moe_dn_t1_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 40);
    sub("tpc:moe_comb_hc_norm_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_ys, bf, {H, J, 1}), tt(s_.mlp_rw, f32, {J, 1}),
            tt(s_.mlp_sh_dn, bf, {H, 1}), tt(s_.mlp_sh_gate, bf, {1, 1}),
            tt(s_.h1, bf, {HC_H, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
            tt(W(4, "ahc.norm"), bf, {HC_H}),
            tt(s_.h0, bf, {HC_H, 1}), tt(s_.hn, bf, {HC_H, 1}),
            tt(s_.xq_f8, f8, {HC_H, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 40);
    sub("mme:d_qsa_qkv_idx_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("d_qsa_qkv_idx_f8");
        P.add_mme(m, s_.xq_f8, fp8_q_addr("L3.attn.qkv_idx"), s_.qsa_qkv_idx, 0, ws, wt, sig);
        return m.signal_count;
    }, 10);
    sub("tpc:qsa_qkv_prep", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
        const DirectTpcTensor t[] = {
            tt(s_.qsa_qkv_idx, bf, {QKV_W, 1}), tt(W(3, "attn.q_norm"), bf, {D}), tt(W(3, "attn.k_norm"), bf, {D}),
            tt(ctrl_dev_.address() + kOffCos, f32, {32, 1}), tt(ctrl_dev_.address() + kOffSin, f32, {32, 1}),
            tt(s_.qsa_q, bf, {D, NH, 1}), tt(s_.qsa_gate, bf, {NH * D, 1}),
            tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
        };
        return add_tpc(P, isa_.at("attn_qkv_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 10);
    if (isa_.count("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2")) {
        sub("tpc:qsa_prep_f8s(fused)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const uint32_t Nq = NH * 2 * D + 2 * KV * D + (c.indexer_heads + 1) * c.indexer_dim;
            struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
            const DirectTpcTensor t[] = {
                tt(s_.qsa_qkv_idx, bf, {Nq, 1}), tt(s_.xq_sc, f32, {64, 1}),
                tt(fp8_sint_addr("L3.attn.qkv_idx"), f32, {Nq}),
                tt(W(3, "attn.q_norm"), bf, {D}), tt(W(3, "attn.k_norm"), bf, {D}),
                tt(ctrl_dev_.address() + kOffCos, f32, {32, 1}), tt(ctrl_dev_.address() + kOffSin, f32, {32, 1}),
                tt(ctrl_dev_.address() + kOffRows, DType::I32, {1}),
                tt(s_.qsa_q, bf, {D, NH / KV, KV}), tt(s_.qsa_gate, bf, {NH * D, 1}),
                tt(m_.k_cache_[0].address(), bf, {D, m_.cap_, KV}), tt(m_.v_cache_[0].address(), bf, {D, m_.cap_, KV}),
                tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
            };
            return add_tpc(P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), t, srf(qp_prm),
                           {(NH / 2) + 1, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 10);
    }
    sub("tpc:qsa_gate_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const uint32_t G = NH / KV;
        const DirectTpcTensor t[] = {
            tt(s_.qsa_pv, bf, {D, G, KV}),
            tt(s_.qsa_gate, bf, {NH * D, 1}), tt(s_.xq_f8, f8, {NH * D, 1}), tt(s_.xq_sc, f32, {64, 1}),
        };
        return add_tpc(P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 10);
}

}  // namespace g2e
