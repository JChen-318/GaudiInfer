// Unified Direct MME + TPC + SRAM Batched Verify (V in {4, 8, 16}, T_valid <= V, linear OR tree par[V],
// dense OR O(1) sparse QSA) + exact lazy path commit + overlapped Lane-2 DFlash2 ingest/draft16 for Qwen4-35B-A3B-FP8!
// Supports BOTH Official Native 1L MTP (K=1..3 -> V=4, K=4..7 -> V=8, ZERO dummy expert reads!) AND
// RadixArk/Qwen4-35B-A3B-Dflash2 (B=8 linear -> V=8, Tree-16 0Tr-FGCB-Tree -> V=16)!
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/qwen4_moe.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

#include <set>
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

std::string LwV(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t al256v(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor vtt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> vsrf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

uint32_t v_add_tpc(DirectPlan& P, uint64_t isa, std::span<const DirectTpcTensor> tensors,
                   std::span<const uint32_t> srfs, std::array<uint32_t, 5> grid, uint32_t sdim,
                   uint32_t tpcs, int wait_sob, uint32_t wait_tgt, int sig_sob,
                   uint32_t cmd = 0xa, std::span<const int> tags = {},
                   uint32_t split_base = 0, uint32_t tpc_start = 0) {
    const uint32_t act = std::min(tpcs, grid[sdim]);
    P.add_tpc_grid(isa, tensors, srfs, grid, sdim, act, wait_sob, wait_tgt, sig_sob, cmd, tags, split_base, {}, tpc_start);
    return act;
}

// hc_inject_norm (10 tensors, see q4e_hc_inject_norm_f8s_q8_bf16_gaudi2.c). S > 1: the split kernel on exactly S * V
// TPCs (one index each, all co-resident) with the split sync buffer; S = 1: the same kernel, one TPC per token,
// no barrier; S = 0: the original kernel. Bit-identical output in every case.
template <typename IsaMap>
uint32_t v_add_hcinj(DirectPlan& P, const IsaMap& isa, uint32_t S, uint64_t sync, std::span<const DirectTpcTensor> thm,
                     float eps, uint32_t V, int wait_sob, uint32_t wait_tgt, int sig_sob) {
    if (S == 0 || sync == 0) {
        return v_add_tpc(P, isa.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), thm, vsrf(eps), {V, 1, 1, 1, 1}, 0, V,
                         wait_sob, wait_tgt, sig_sob);
    }
    if (S * V > 24) throw std::runtime_error("v_add_hcinj: S * V > 24");
    std::vector<DirectTpcTensor> t(thm.begin(), thm.end());
    t.push_back(vtt(sync, DType::I32, {64, 128}));
    uint32_t srf[2];
    std::memcpy(&srf[0], &eps, 4);
    srf[1] = S;
    return v_add_tpc(P, isa.at("q4m_hc_inject_norm_split_gaudi2"), t, srf, {S * V, 1, 1, 1, 1}, 0, S * V,
                     wait_sob, wait_tgt, sig_sob);
}

constexpr uint32_t kMaxU = 128;  // max unique experts for T <= 16 (8 * 16 = 128)
constexpr uint32_t kMaxM = 16;   // max tokens hitting same expert (u_sh = 6 for MAX_M=16)

}  // namespace

void Qwen4MoeDirect::init_verify() {
    if (!ready_ || !rt_ || !fp8_dense_ready_) return;
    if (std::getenv("G2E_Q4M_DISABLE_VERIFY") && std::string(std::getenv("G2E_Q4M_DISABLE_VERIFY")) == "1") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    static const char* kKernels[] = {
        "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
        "q4e_hc_mix_q8_f8s_bf16_gaudi2",
        "q4e_hc_inj_v8_bf16_gaudi2",
        "q4m_hc_inj_mt_bf16_gaudi2",
        "q4e_ple_conv_v16_tree_bf16_gaudi2",
        "q4e_conv_path_commit_bf16_gaudi2",
        "q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2",
        "q4m_gdn_conv_prep_v16_f8s_gaudi2",
        "q4e_gdn_chunk16_prep_f32_gaudi2",
        "q4e_gdn_chunk16_solve_f8s_bf16_gaudi2",
        "q4e_gdn_conv_rank16_commit_f32_gaudi2",
        "q4e_qsa_qpack_v8_bf16_gaudi2",
        "q4e_qsa_sm_v16_tree_bf16_gaudi2",
        "q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2",
        "q4e_qsa_gate_v8_q8_bf16_gaudi2",
        "q4e_qsa_idx_qonly_bf16_gaudi2",
        "q4e_qsa_idx_commit_bf16_gaudi2",
        "q4e_qsa_score_v16_max_gaudi2",
        "q4m_qsa_score_off_gaudi2",
        "q4e_qsa_union_topk_v16_gaudi2",
        "q4e_qsa_gather_kv_v16_tree_bf16_gaudi2",
        "q4e_kv_compact_bf16_gaudi2",
        "q4e_taps_compact_bf16_gaudi2",
        "q4m_moe_plan256_gaudi2",
        "q4m_moe_up_f8b128_m4_gaudi2",
        "q4m_moe_dn_f8b128_m4_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4m_verify] disabled (missing %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    for (const char* k : kKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const char* k : {"q4m_hc_down_v16_f8_gaudi2",
                          "q4m_route_plan256_v16_gaudi2", "q4e_hc_mix_q8_bf16_gaudi2",
                          "q4m_gdn_chunk16_solve_raw_gaudi2", "q4m_gdn_norm_sig_q8_f8s_gaudi2"}) {
        if (!isa_.count(k) && std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
        }
    }
    // Optional 24-TPC parallel radix union-topk (cuts 1M Verify top-507 selection by >10x!)
    const bool want_utk_par = !(std::getenv("G2E_Q4M_UTK_PAR") && std::string(std::getenv("G2E_Q4M_UTK_PAR")) == "0");
    if (want_utk_par) {
        static const char* kUtkKernels[] = {
            "q4e_qsa_utk_hist_gaudi2",
            "q4e_qsa_utk_reduce_gaudi2",
            "q4e_qsa_utk_scatter_gaudi2",
            "q4e_qsa_utk_merge_gaudi2",
        };
        bool ok = true;
        for (const char* k : kUtkKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok = false; break; }
        }
        if (ok) {
            for (const char* k : kUtkKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            v_utk_par_ready_ = true;
        }
    }

    // Load MME templates for V in {4, 6, 8, 16}
    for (uint32_t V : {4u, 6u, 8u, 16u}) {
        const std::string p = "v" + std::to_string(V) + "_";
        const std::vector<std::string> req = {
            p + "hc_down_f8", p + "hc_up_f8", p + "hc_up",
            p + "ple_key_f8", p + "ple_val_f8",
            p + "gdn_qkvz_f8", p + "gdn_skq", p + "out_4096_f8",
            p + "qsa_qkv_idx_f8",
            p + "mlp_gsh_f8", p + "mlp_shdn", p + "mlp_shdn_f8",
            p + "lmhead_f8",
            p + "qk_256", p + "pv_256", p + "qk_512", p + "pv_512",
            p + "qk_1024", p + "pv_1024", p + "qk_2048", p + "pv_2048",
            p + "idx_1024", p + "idx_2048", p + "idx_4096", p + "idx_8192",
            p + "idx_16384", p + "idx_32768", p + "idx_65536",
        };
        for (const auto& n : req) {
            if (!mme_.count(n) && std::filesystem::exists(mme_dir_ + "/" + n)) {
                mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
            }
        }
    }
    auto env_flag = [](const char* k, bool def) {
        const char* v = std::getenv(k);
        return (v && *v) ? (std::string(v) != "0") : def;
    };
    const bool want_hc3 = env_flag("G2E_Q4M_HC3", false);
    hc3_v_ = env_flag("G2E_Q4M_HC3_V", want_hc3) &&
             mme_.count("v8_hc_up") != 0 &&
             isa_.count("q4m_hc_down_v16_f8_gaudi2") != 0 &&
             isa_.count("q4e_hc_mix_q8_bf16_gaudi2") != 0;
    fused_rp_ = env_flag("G2E_Q4M_FUSED_RP", false) &&
                isa_.count("q4m_route_plan256_v16_gaudi2") != 0;
    gdn_bal_v_ = env_flag("G2E_Q4M_GDN_BAL", true) &&
                 m_.cfg_.lin_v_heads == 32 && m_.cfg_.lin_v_dim == 128 &&
                 m_.cfg_.gdn_conv_channels() == 8192 &&
                 isa_.count("q4m_gdn_chunk16_solve_raw_gaudi2") != 0 &&
                 isa_.count("q4m_gdn_norm_sig_q8_f8s_gaudi2") != 0;
    gdn_mk_v_  = env_flag("G2E_Q4M_GDN_MK", true) && gdn_bal_v_ &&
                 isa_.count("q4m_gdn_solve_norm_mk_gaudi2") != 0;
    moe_mk_v_  = env_flag("G2E_Q4M_MOE_MK", true) &&
                 isa_.count("q4m_moe_plan_up_dn_mk_gaudi2") != 0;
    gdn_commit_batch_ = env_flag("G2E_Q4M_GDN_CBATCH", true) &&
                        m_.cfg_.lin_v_heads == 32u && m_.cfg_.lin_k_dim == 128u && m_.cfg_.lin_v_dim == 128u &&
                        m_.cfg_.gdn_conv_channels() == 8192u &&
                        isa_.count("q4m_gdn_commit_batch_f32_gaudi2") != 0;
    if (const char* pm = std::getenv("G2E_Q4M_PLAN_MODE"); pm && *pm) {
        plan_mode_ = std::atoi(pm);
    }
    if (!mme_.count("v8_gdn_qkvz_f8") || !mme_.count("v8_lmhead_f8")) {
        std::fprintf(stderr, "[q4m_verify] disabled (missing v8 MME templates in %s)\n", mme_dir_.c_str());
        return;
    }

    // Allocate unified Verify scratch in SRAM at offset 5.0 MiB (fits easily inside [5.0 .. 15.5 MiB),
    // 100% NON-OVERLAPPING with T=1 [0..4.5 MiB) AND DFlash2 [16..24 MiB)!)
    const auto& c = m_.cfg_;
    const uint64_t Vmax = 16;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t F = c.moe_inter, J = c.topk, E = c.experts;
    const uint64_t Cg = c.gdn_conv_channels(), HV = c.lin_v_heads;

    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256v(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    v_.h0           = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.h1           = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.hn           = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.hc_d0        = take(Vmax * R * 2);                             // 8 KiB
    v_.hc_d1        = take(Vmax * R * 2);                             // 8 KiB
    v_.hc_d1_sc     = take(Vmax * 64 * 4);                            // 4 KiB (non-aliasing d1_sc!)
    v_.hc_u         = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.x_in         = take(Vmax * H * 2);                             // 64 KiB
    v_.inj_raw      = take(Vmax * 128 * 2);                           // 4 KiB (256B-aligned/tok for multi-TPC hc_inj)
    v_.ple_k        = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.ple_v        = take(Vmax * H * 2);                             // 64 KiB
    v_.ple_kn       = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.ple_qn       = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.ple_gv       = take(Vmax * HC_H * 2);                          // 256 KiB
    v_.gdn_qkvz     = take(Vmax * (Cg + HV * c.lin_v_dim) * 2);       // 384 KiB
    v_.gdn_qkv_c    = take(Vmax * Cg * 2);                            // 256 KiB (SRAM!)
    v_.gdn_ba       = take(Vmax * 2 * HV * 2);                        // 2 KiB (SRAM!)
    v_.gdn_pr       = take(HV * 2 * Vmax * c.lin_v_dim * 4);          // 512 KiB
    v_.attn_gated   = take(Vmax * NH * D * 4);                        // 256 KiB (F32 [4096,16] for GDN raw; BF16 for QSA!)
    v_.y_out        = take(Vmax * H * 2);                             // 64 KiB
    v_.qsa_q        = take(Vmax * NH * D * 2);                        // 128 KiB
    v_.qsa_gate     = take(Vmax * NH * D * 2);                        // 128 KiB
    v_.qsa_k_new    = take(KV * Vmax * D * 2);                        // 16 KiB
    v_.qsa_v_new    = take(KV * Vmax * D * 2);                        // 16 KiB
    v_.qsa_idx_q    = take(Vmax * c.indexer_heads * c.indexer_dim * 2); // 16 KiB
    v_.qsa_sc       = take(KV * (NH / KV) * Vmax * 2048 * 2);         // 1024 KiB
    v_.qsa_probs    = take(KV * (NH / KV) * Vmax * 2048 * 2);         // 1024 KiB
    v_.qsa_pv       = take(KV * (NH / KV) * Vmax * D * 2);            // 128 KiB
    v_.qsa_sel_k    = take(KV * 2048 * D * 2);                        // 2048 KiB
    v_.qsa_sel_v    = take(KV * 2048 * D * 2);                        // 2048 KiB
    v_.qsa_sel_blks = take(512 * 4);                                  // 2 KiB
    v_.mlp_gsh      = take(Vmax * (E + 2 * c.shared_inter) * 2);      // 40 KiB
    v_.mlp_sh_gate  = take(Vmax * 256);                               // 4 KiB
    v_.mlp_sh_act   = take(Vmax * c.shared_inter * 2);                // 16 KiB
    v_.mlp_sh_sc    = take(Vmax * 64 * 4);                            // 4 KiB
    v_.mlp_sh_dn    = take(Vmax * H * 2);                             // 64 KiB
    v_.mlp_idx      = take(std::max<uint64_t>(Vmax * J * 4, 64ull * 3ull * 4ull)); // 768 B (fits idx_scr [64, 3])
    v_.mlp_rw       = take(Vmax * J * 4);                             // 512 B
    v_.u_exp        = take((kMaxU + 1) * 4);                          // 1 KiB
    v_.u_tok        = take(kMaxM * kMaxU * 4);                        // 8 KiB
    v_.u_slot       = take(kMaxM * kMaxU * 4);                        // 8 KiB
    v_.u_m1         = take((kMaxU + 1) * 4);                          // 1 KiB
    v_.u_m2         = take((kMaxU + 1) * 4);                          // 1 KiB
    v_.u_m4         = take(33ull * 24ull * 4ull);                     // 3.2 KiB (V8 24-TPC LPT queue [33, 24])
    v_.mlp_act_f8   = take(256ull * (F / 128) * J * Vmax);            // 128 KiB
    v_.mlp_act_sc   = take(uint64_t(F / 128) * J * Vmax * 4);         // 2 KiB contiguous (16B/token = 1 L0D line!)
    v_.mlp_ys       = take(Vmax * J * H * 2);                         // 512 KiB
    v_.xq_f8        = take(Vmax * HC_H);                              // 128 KiB
    v_.xq_sc        = take(Vmax * 64 * 4);                            // 4 KiB

    const uint64_t sram_off = 5ull << 20;
    uint64_t base = 0;
    bool v_in_sram = false;
    if (sram_scratch_ && sram_off + at <= (16ull << 20) && (16ull << 20) <= rt_->sram_usable()) {
        base = al256v(rt_->sram_base() + sram_off);
        v_in_sram = true;
    } else {
        v_scratch_hbm_ = DeviceBuffer(m_.dev_, at);
        base = v_scratch_hbm_.address();
    }
    std::fprintf(stderr, "[q4m_verify] scratch=%.2f MiB (%s)\n", double(at) / double(1u << 20), v_in_sram ? "SRAM" : "HBM");
    for (uint64_t* f : {
             &v_.h0, &v_.h1, &v_.hn, &v_.hc_d0, &v_.hc_d1, &v_.hc_d1_sc, &v_.hc_u, &v_.x_in, &v_.inj_raw,
             &v_.ple_k, &v_.ple_v, &v_.ple_kn, &v_.ple_qn, &v_.ple_gv,
             &v_.gdn_qkvz, &v_.gdn_qkv_c, &v_.gdn_ba, &v_.gdn_pr, &v_.attn_gated, &v_.y_out,
             &v_.qsa_q, &v_.qsa_gate, &v_.qsa_k_new, &v_.qsa_v_new, &v_.qsa_idx_q,
             &v_.qsa_sc, &v_.qsa_probs, &v_.qsa_pv, &v_.qsa_sel_k, &v_.qsa_sel_v, &v_.qsa_sel_blks,
             &v_.mlp_gsh, &v_.mlp_sh_gate, &v_.mlp_sh_act, &v_.mlp_sh_sc, &v_.mlp_sh_dn,
             &v_.mlp_idx, &v_.mlp_rw, &v_.u_exp, &v_.u_tok, &v_.u_slot, &v_.u_m1, &v_.u_m2, &v_.u_m4,
             &v_.mlp_act_f8, &v_.mlp_act_sc, &v_.mlp_ys, &v_.xq_f8, &v_.xq_sc}) {
        *f += base;
    }
    // Allocate 4-way quarter-split FP32 partial-sum buffer ys_part [H, 4, J, Vmax] (4.0 MiB) in FREE SRAM [21..25 MiB)!
    // 100% disjoint from T=1 [0..5), Verify [5..16), DFlash2 [16..20.5), and sram_w [34.75..48)!
    {
        const uint64_t ys_part_bytes = al256v(Vmax * J * 4ull * H * 4ull);
        const uint64_t ys_part_off   = 21ull << 20;
        const uint64_t sram_w_off    = (34ull << 20) + (768ull << 10);
        if (sram_scratch_ && ys_part_off + ys_part_bytes <= sram_w_off && ys_part_off + ys_part_bytes <= rt_->sram_usable()) {
            v_.mlp_ys_part = al256v(rt_->sram_base() + ys_part_off);
        } else {
            v_ys_part_hbm_ = DeviceBuffer(m_.dev_, ys_part_bytes);
            v_.mlp_ys_part = v_ys_part_hbm_.address();
        }
    }

    // Persistent HBM buffers for Verify lazy commit + logits + DFlash2 taps + MTP hc_last
    const uint64_t max_nb = std::max<uint64_t>(1024, m_.blk_cap(m_.max_ctx_));
    const uint64_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint64_t IDX_W = (c.indexer_heads + 1) * c.indexer_dim;
    v_ctrl_dev_    = DeviceBuffer(m_.dev_, al256v(kVCtrlBytes));
    v_ple_gvn_     = DeviceBuffer(m_.dev_, al256v(Vmax * HC_H * 2));
    v_gdn_qkv_c_   = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * Vmax * Cg * 2));
    v_gdn_raw_     = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * Vmax * Cg * 2));
    v_gdn_ba_      = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * Vmax * 2 * HV * 2));
    v_gdn_kq_      = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * HV * 2 * Vmax * c.lin_k_dim * 4));
    v_gdn_u_       = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * HV * Vmax * c.lin_v_dim * 4));
    v_gdn_meta_    = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_gdn_) * HV * 576 * 4));
    v_qsa_qkv_idx_ = DeviceBuffer(m_.dev_, al256v(uint64_t(m_.n_qsa_) * Vmax * (QKV_W + IDX_W) * 2));
    v_idx_sc_      = DeviceBuffer(m_.dev_, al256v(2ull * Vmax * c.indexer_heads * std::min<uint64_t>(max_nb, 65536ull) * 4ull));
    v_bsc_         = DeviceBuffer(m_.dev_, al256v(max_nb * 4));
    if (std::getenv("G2E_Q4E_DF2_VC") && std::atoi(std::getenv("G2E_Q4E_DF2_VC")) != 0 &&
        std::filesystem::exists(tpc_dir + "/q4e_df2_vc_bsc_pool_gaudi2.o")) {
        if (!isa_.count("q4e_df2_vc_bsc_pool_gaudi2"))
            isa_["q4e_df2_vc_bsc_pool_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_df2_vc_bsc_pool_gaudi2.o");
        vc_max_b32_ = uint32_t(((max_nb / 8ull) + 63ull) & ~63ull);
        if (vc_max_b32_ > 8192u) vc_max_b32_ = 8192u;
        vc_pool_mode_ = (std::getenv("G2E_Q4E_DF2_VC_POOL") && std::atoi(std::getenv("G2E_Q4E_DF2_VC_POOL")) != 0) ? 1 : 0;
        vc_sc32_buf_ = DeviceBuffer(m_.dev_, al256v(uint64_t(vc_max_b32_) * 3ull * 4ull));
    }
    if (v_utk_par_ready_ && v_utk_scr_.address() == 0) v_utk_scr_ = DeviceBuffer(m_.dev_, al256v(kUtkScrBytes));
    v_logits_dev_  = DeviceBuffer(m_.dev_, al256v(Vmax * c.vocab * 4));
    v_am_dev_      = DeviceBuffer(m_.dev_, 512);
    v_topk_dev_    = DeviceBuffer(m_.dev_, al256v((256ull + 256ull + 64ull) * 3ull * Vmax * 4ull));
    v_taps_dev_    = DeviceBuffer(m_.dev_, al256v(Vmax * 5ull * H * 2));
    v_hc_last_     = DeviceBuffer(m_.dev_, al256v(Vmax * HC_H * 2));
    v_ctrl_host_.assign(kVCtrlBytes, 0);
    v_ready_ = true;
}

uint32_t Qwen4MoeDirect::v_append_hc_read(DirectPlan& P, int& nsob, uint32_t V, uint64_t h_in,
                                          const std::string& w_pref, int wait_sob, uint32_t wait_tgt,
                                          int sig_x, bool with_inj, bool hn_ready, bool quant_f8, bool write_bf16,
                                          int sig_inj, uint32_t* inj_sig_out) {
    const auto& c = m_.cfg_;
    auto W = [&](const char* part) { return weight_addr(w_pref + part); };
    const uint32_t HC_H = c.hc_hidden(), R = c.hc_lowrank, H = c.hidden;
    const std::string p = "v" + std::to_string(V) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const auto seps = vsrf(c.eps);
    if (inj_sig_out) *inj_sig_out = 0u;

    int prev_sob = wait_sob;
    uint32_t prev_cnt = wait_tgt;
    if (!hn_ready) {
        const int s_hn = nsob++;
        const DirectTpcTensor tn[] = {vtt(h_in, bf, {HC_H, V}), vtt(W("norm"), bf, {HC_H}), vtt(v_.hn, bf, {HC_H, V})};
        const uint32_t c_hn = v_add_tpc(P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tn, seps, {4, V, 1, 1, 1}, 0, 24,
                                        prev_sob, prev_cnt, s_hn);
        const int s_q = nsob++;
        const DirectTpcTensor tq[] = {vtt(v_.hn, bf, {HC_H, V}), vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V})};
        prev_cnt = v_add_tpc(P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {V, 1, 1, 1, 1}, 0, V, s_hn, c_hn, s_q);
        prev_sob = s_q;
    }

    if (hc1_v_ && quant_f8 && V <= hc1_v_max_ && mk_sync_ != 0 && has_hc_up_f8_t(w_pref + "up")) {
        // 1-Stage 24-TPC Fully-Fused HC Read (W_down + silu + overlapped w_inj -> RMW -> W_up_f8_T + LUT mix -> RMW -> FP8 q8)!
        // Eliminates ALL 3 inter-stage SOB handoffs per HC read (243 SOB handoffs across 81 calls)!
        const uint64_t inj_w_addr = with_inj ? W("inj") : v_.hn;
        struct { int32_t with_inj; int32_t write_bf16; } hcp{with_inj ? 1 : 0, write_bf16 ? 1 : 0};
        const DirectTpcTensor thf[] = {
            vtt(v_.xq_f8, f8, {HC_H, V}),
            vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_q_addr(w_pref + "down"), f8, {HC_H, R}),
            vtt(fp8_snat_addr(w_pref + "down"), f32, {R}),
            vtt(v_.hn, bf, {HC_H, V}),
            vtt(inj_w_addr, bf, {HC_H, c.hc_count}),
            vtt(hc_up_f8_t_addr(w_pref + "up"), f8, {256, 2, H / 128, R}),
            vtt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
            vtt(v_.hc_d1, bf, {R, V}),
            vtt(mk_sync_, DType::I32, {64, 128}),
            vtt(v_.inj_raw, bf, {128, V}),
            vtt(v_.x_in, bf, {H, V}),
            vtt(v_.xq_f8, f8, {H, V}),
            vtt(v_.xq_sc, f32, {64, V}),
        };
        return v_add_tpc(P, isa_.at("q4m_hc_fused_v_gaudi2"), thf, vsrf(hcp),
                         {24u, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cnt, sig_x);
    }

    if (hc3_v_ && mme_.count(p + "hc_up") != 0) {
        // 3-Stage Fused HC:
        //   1. 24-TPC FP8 q4m_hc_down_v16_f8 (fused down + silu(0.25x) -> BF16 hc_d1 [R, V])
        //   2. BF16 MME v{V}_hc_up (hc_d1 * W_up -> hc_u) OVERLAPPED with q4m_hc_inj_mt on upper TPCs (100% hidden!)
        //   3. V-TPC q4e_hc_mix_q8_bf16 (hn + hc_u -> x_in + xq_f8/sc)
        const int s_d1 = nsob++;
        const DirectTpcTensor td[] = {
            vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_q_addr(w_pref + "down"), f8, {HC_H, R}), vtt(fp8_snat_addr(w_pref + "down"), f32, {R}),
            vtt(v_.hc_d1, bf, {R, V}),
        };
        const uint32_t c_d1 = v_add_tpc(P, isa_.at("q4m_hc_down_v16_f8_gaudi2"), td, {},
                                        {24u, 1, 1, 1, 1}, 0, 24, prev_sob, prev_cnt, s_d1);

        const int s_u = nsob++;
        const auto& t_up = mme_.at(p + "hc_up");
        P.add_mme(t_up, v_.hc_d1, W("up"), v_.hc_u, 0, s_d1, c_d1, s_u);
        uint32_t c_inj = 0;
        if (with_inj) {
            const int inj_sob = (sig_inj >= 0) ? sig_inj : s_u;
            const uint32_t inj_tpcs = (sig_inj >= 0 && V < 24u) ? std::min<uint32_t>(V, 24u - V) : V;
            const uint32_t inj_tpc0 = (sig_inj >= 0 && inj_tpcs <= 24u) ? (24u - inj_tpcs) : 0u;
            const DirectTpcTensor ti[] = {vtt(v_.hn, bf, {HC_H, V}), vtt(W("inj"), bf, {HC_H, c.hc_count}), vtt(v_.inj_raw, bf, {128, V})};
            c_inj = v_add_tpc(P, isa_.at("q4m_hc_inj_mt_bf16_gaudi2"), ti, {}, {V, 1, 1, 1, 1}, 0, inj_tpcs,
                              s_d1, c_d1, inj_sob, 0xa, {}, 0, inj_tpc0);
            if (inj_sig_out && sig_inj >= 0) *inj_sig_out = c_inj;
        }

        const int32_t wbf = (write_bf16 || !quant_f8) ? 1 : 0;
        const uint32_t u_wait = t_up.signal_count + ((sig_inj >= 0) ? 0u : c_inj);
        const DirectTpcTensor tm[] = {
            vtt(v_.hn, bf, {HC_H, V}), vtt(v_.hc_u, bf, {HC_H, V}),
            vtt(v_.x_in, bf, {H, V}), vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
        };
        return v_add_tpc(P, isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), tm, vsrf(wbf),
                         {V, 1, 1, 1, 1}, 0, V, s_u, u_wait, sig_x);
    }

    // 1. MME hc_down_f8 OVERLAPPED with multi-TPC q4m_hc_inj_mt (decoupled onto sig_inj on upper TPCs -> zero stall!)
    const int s_d0 = nsob++;
    const auto& t_dn = mme_.at(p + "hc_down_f8");
    P.add_mme(t_dn, v_.xq_f8, fp8_q_addr(w_pref + "down"), v_.hc_d0, 0, prev_sob, prev_cnt, s_d0);
    uint32_t c_inj = 0;
    if (with_inj) {
        const int inj_sob = (sig_inj >= 0) ? sig_inj : s_d0;
        const uint32_t inj_tpc0 = (sig_inj >= 0 && V <= 24u) ? (24u - V) : 0u;
        const DirectTpcTensor ti[] = {vtt(v_.hn, bf, {HC_H, V}), vtt(W("inj"), bf, {HC_H, c.hc_count}), vtt(v_.inj_raw, bf, {128, V})};
        c_inj = v_add_tpc(P, isa_.at("q4m_hc_inj_mt_bf16_gaudi2"), ti, {}, {V, 1, 1, 1, 1}, 0, V, prev_sob, prev_cnt, inj_sob, 0xa, {}, 0, inj_tpc0);
        if (inj_sig_out && sig_inj >= 0) *inj_sig_out = c_inj;
    }

    // 2. Fused V=4 Stage 2+3+4 (silu_qtr + FP8 W_up_f8_T + LUT mix + row_quant_f8 -> 16 TPCs 0..15, 2 SOBs eliminated!)
    const uint32_t d0_wait = t_dn.signal_count + ((sig_inj >= 0) ? 0u : c_inj);
    if (hc2_v_ && quant_f8 && V == 4u && R == 256u && mk_sync_ != 0 && has_hc_up_f8_t(w_pref + "up")) {
        const int32_t wbf = write_bf16 ? 1 : 0;
        const DirectTpcTensor tu[] = {
            vtt(v_.hc_d0, bf, {R, 4}),
            vtt(v_.xq_sc, f32, {64, 4}),
            vtt(fp8_sint_addr(w_pref + "down"), f32, {R}),
            vtt(v_.hc_d1, f8, {R, 4}),
            vtt(v_.hc_d1_sc, f32, {64, 4}),
            vtt(hc_up_f8_t_addr(w_pref + "up"), f8, {256, 2, H / 128, R}),
            vtt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
            vtt(v_.hn, bf, {HC_H, 4}),
            vtt(mk_sync_, DType::I32, {64, 128}),
            vtt(v_.x_in, bf, {H, 4}),
            vtt(v_.xq_f8, f8, {H, 4}),
            vtt(v_.xq_sc, f32, {64, 4}),
        };
        return v_add_tpc(P, isa_.at("q4m_hc_silu_up_mix_q8_v4_gaudi2"), tu, vsrf(wbf),
                         {16u, 1, 1, 1, 1}, 0, 16, s_d0, d0_wait, sig_x, 0xa, {}, 0, 0);
    }

    // 2. Fused FP8-rescale + silu(0.25*x) + per-row FP8 quant -> v_.hc_d1 (F8 [R, V]), v_.xq_sc (F32 [64, V])
    const int s_d1 = nsob++;
    const uint64_t d1_sc_addr = v_.xq_sc;
    const DirectTpcTensor td1[] = {
        vtt(v_.hc_d0, bf, {R, V}), vtt(v_.xq_sc, f32, {64, V}),
        vtt(fp8_sint_addr(w_pref + "down"), f32, {R}),
        vtt(v_.hc_d1, f8, {R, V}), vtt(v_.xq_sc, f32, {64, V}),
    };
    const uint32_t silu_g = (R == 256u) ? V : (V + 3u) / 4u;
    const uint32_t c_d1 = v_add_tpc(P, isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), td1, {},
                                    {silu_g, 1, 1, 1, 1}, 0, 24, s_d0, d0_wait, s_d1);

    // 3. MME hc_up_f8 -> Fused FP8-rescale (BF16 scales) + 4-stream HC mix + optional row_quant_f8 -> x_in & xq_f8/sc!
    const int s_u = nsob++;
    const auto& t_up = mme_.at(p + "hc_up_f8");
    P.add_mme(t_up, v_.hc_d1, fp8_q_addr(w_pref + "up"), v_.hc_u, 0, s_d1, c_d1, s_u);

    const int32_t wbf = (write_bf16 || !quant_f8) ? 1 : 0;
    const DirectTpcTensor tm[] = {
        vtt(v_.hn, bf, {HC_H, V}), vtt(v_.hc_u, bf, {HC_H, V}),
        vtt(d1_sc_addr, f32, {64, V}), vtt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
        vtt(v_.x_in, bf, {H, V}), vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
    };
    return v_add_tpc(P, isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), tm, vsrf(wbf),
                     {V, 1, 1, 1, 1}, 0, V, s_u, t_up.signal_count, sig_x);
}

uint32_t Qwen4MoeDirect::v_append_moe(DirectPlan& P, int& nsob, uint32_t V, uint32_t t_valid,
                                      const std::string& lp, uint64_t h_mid, uint64_t h_out,
                                      int wait_sob, uint32_t wait_tgt, int final_sig,
                                      const std::string& next_ahc_norm, uint64_t tap_dst, int32_t tap_idx,
                                      bool save_hc_last, int h_out_tag) {
    const auto& c = m_.cfg_;
    auto W = [&](const char* part) { return weight_addr(lp + part); };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const std::string p = "v" + std::to_string(V) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;

    // 1. MLP HC read (mhc.norm + q8 already fused in attention epilogue!; hc_inj fused or decoupled onto s_moe!)
    const int s_moe = nsob++;
    const int s_xm = nsob++;
    uint32_t c_minj = 0;
    const uint32_t c_xm = v_append_hc_read(P, nsob, V, h_mid, lp + "mhc.", wait_sob, wait_tgt, s_xm, true, true, true, true, s_moe, &c_minj);

    // 2. MME v{V}_mlp_gsh_f8 OVERLAPPED with TPC q4e_mlp_shg (decoupled onto s_moe on TPC 23 -> zero stall on route256!)
    const int s_gsh = nsob++;
    const auto& t_gsh = mme_.at(p + "mlp_gsh_f8");
    P.add_mme(t_gsh, v_.xq_f8, fp8_q_addr(lp + "mlp.gate_sh"), v_.mlp_gsh, 0, s_xm, c_xm, s_gsh);
    const DirectTpcTensor tshg[] = {vtt(v_.x_in, bf, {H, V}), vtt(W("mlp.sh_gate"), bf, {H, 1}), vtt(v_.mlp_sh_gate, bf, {V})};
    const uint32_t c_shg = v_add_tpc(P, isa_.at("q4e_mlp_shg_bf16_gaudi2"), tshg, {}, {1, 1, 1, 1, 1}, 0, 1, s_xm, c_xm, s_moe, 0xa, {}, 0, 23);
    const uint32_t gsh_cnt = t_gsh.signal_count;

    // 3+4. Fused 1-TPC route_plan256 (OR split route256 -> moe_plan256, OR RMW-barrier plan+up+dn megakernel)
    //      OVERLAPPED with q4e_sh_act_f8s on upper TPCs!
    const bool use_moe_mk = !fused_rp_ && moe_mk_v_ && moe_fused_mode_ == 0 && mk_sync_ != 0 &&
                            isa_.count("q4m_moe_plan_up_dn_mk_gaudi2") != 0;
    const int s_sha = nsob++;
    const int s_pl = nsob++;
    uint32_t c_sha = 0;
    uint32_t c_pl_wait = 1;
    if (fused_rp_) {
        {
            const int32_t pm = plan_mode_;
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, t_valid}),
                vtt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                vtt(v_.xq_sc, f32, {64, t_valid}),
                vtt(v_.mlp_idx, i32, {64, 3}),
                vtt(v_.mlp_rw, f32, {J, t_valid}),
                vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
                vtt(v_.u_m1, i32, {kMaxU + 1}),
                vtt(v_.u_m2, i32, {kMaxU + 1}),
                vtt(v_.u_m4, i32, {33, 24}),
            };
            v_add_tpc(P, isa_.at("q4m_route_plan256_v16_gaudi2"), t, vsrf(pm), {1, 1, 1, 1, 1}, 0, 1, s_gsh, gsh_cnt, s_pl, 0xa, {}, 0, 0);
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, V}),
                vtt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(v_.mlp_sh_act, bf, {c.shared_inter, V}),
            };
            const uint32_t sh_tpcs = std::min<uint32_t>(V, 23u);
            const uint32_t sh_tpc0 = 24u - sh_tpcs;
            c_sha = v_add_tpc(P, isa_.at("q4e_sh_act_f8s_bf16_gaudi2"), t, {}, {V, 1, 1, 1, 1}, 0, sh_tpcs, s_gsh, gsh_cnt, s_sha, 0xa, {}, 0, sh_tpc0);
        }
    } else {
        const int s_rt = use_moe_mk ? s_pl : nsob++;
        uint32_t c_rt = 0;
        {
            const int32_t use_f8s = 1;
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, t_valid}),
                vtt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                vtt(v_.xq_sc, f32, {64, t_valid}),
                vtt(v_.mlp_idx, i32, {J, t_valid}),
                vtt(v_.mlp_rw, f32, {J, t_valid}),
            };
            c_rt = v_add_tpc(P, isa_.at("q4m_route256_gaudi2"), t, vsrf(use_f8s), {t_valid, 1, 1, 1, 1}, 0, t_valid, s_gsh, gsh_cnt, s_rt);
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, V}),
                vtt(fp8_sint_addr(lp + "mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(v_.mlp_sh_act, bf, {c.shared_inter, V}),
            };
            const uint32_t sh_tpcs = (t_valid < 24u) ? std::min<uint32_t>(V, 24u - t_valid) : V;
            const uint32_t sh_tpc0 = (t_valid + sh_tpcs <= 24u) ? (24u - sh_tpcs) : 0u;
            c_sha = v_add_tpc(P, isa_.at("q4e_sh_act_f8s_bf16_gaudi2"), t, {}, {V, 1, 1, 1, 1}, 0, sh_tpcs, s_gsh, gsh_cnt, s_sha, 0xa, {}, 0, sh_tpc0);
        }
        if (use_moe_mk) {
            c_pl_wait = c_rt;
        } else {
            const bool use_fused4 = (moe_fused_mode_ == 5) &&
                                    isa_.count("q4m_moe_fused4_f8b128_gaudi2") &&
                                    isa_.count("q4m_moe_combine_p4_hc_norm_q8_gaudi2") &&
                                    mk_sync_ != 0 && v_.mlp_ys_part != 0;
            const bool use_fused_moe = !use_fused4 && ((moe_fused_mode_ >= 2) || (moe_fused_mode_ == 1 && V >= 6u));
            const int32_t pm = use_fused4 ? 5 : (use_fused_moe ? 4 : plan_mode_);
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_idx, i32, {J, t_valid}),
                vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
                vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(v_.u_m1, i32, {kMaxU + 1}),
                vtt(v_.u_m2, i32, {kMaxU + 1}),
                vtt(v_.u_m4, i32, {33, 24}),
            };
            v_add_tpc(P, isa_.at("q4m_moe_plan256_gaudi2"), t, vsrf(pm), {1, 1, 1, 1, 1}, 0, 1, s_rt, c_rt, s_pl);
        }
    }

    // 5. Shared expert BF16 MME (overlapped with routed MoE TPC!; s_moe created before hc_read for decoupled inj+shg!)
    const auto& t_shdn = mme_.at(p + "mlp_shdn");
    P.add_mme(t_shdn, v_.mlp_sh_act, W("mlp.sh_dn"), v_.mlp_sh_dn, 0, s_sha, c_sha, s_moe);

    // 6. V8 Single-Launch Hybrid 24-TPC LPT Native [128,128]-Block FP8 Routed MoE
    //    (RMW-Barrier plan+up+dn Megakernel OR 4-Way Quarter-Split Fused OR Whole-Expert Fused OR Split Up->Down!)
    const bool use_fused4 = !fused_rp_ && !use_moe_mk && (moe_fused_mode_ == 5) &&
                            isa_.count("q4m_moe_fused4_f8b128_gaudi2") &&
                            isa_.count("q4m_moe_combine_p4_hc_norm_q8_gaudi2") &&
                            mk_sync_ != 0 && v_.mlp_ys_part != 0;
    const bool use_fused_moe = !fused_rp_ && !use_moe_mk && !use_fused4 && ((moe_fused_mode_ >= 2) || (moe_fused_mode_ == 1 && V >= 6u));
    if (use_moe_mk) {
        const int32_t pm = plan_mode_;
        const DirectTpcTensor tmk[] = {
            vtt(v_.mlp_idx, i32, {J, t_valid}),
            vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
            vtt(W("w13.q"), f8, {2 * F, H, E}), vtt(W("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
            vtt(W("w2.q"), f8, {H, F, E}), vtt(W("w2.s"), f32, {(H / 128) * (F / 128), E}),
            vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
            vtt(v_.mlp_ys, bf, {H, J, V}),
            vtt(mk_sync_, i32, {64, 128}),
        };
        v_add_tpc(P, isa_.at("q4m_moe_plan_up_dn_mk_gaudi2"), tmk, vsrf(pm), {24, 1, 1, 1, 1}, 0, 24, s_pl, c_pl_wait, s_moe);
    } else if (use_fused4) {
        const DirectTpcTensor tf4[] = {
            vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
            vtt(W("w13.q"), f8, {2 * F, H, E}), vtt(W("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
            vtt(W("w2.q"), f8, {H, F, E}), vtt(W("w2.s"), f32, {(H / 128) * (F / 128), E}),
            vtt(v_.mlp_act_f8, f8, {256, 4, 24}),
            vtt(v_.mlp_act_f8 + 32768ull, f32, {64, 4, 24}),
            vtt(mk_sync_, i32, {64, 24}),
            vtt(v_.mlp_ys_part, f32, {H, 4, J, V}),
        };
        v_add_tpc(P, isa_.at("q4m_moe_fused4_f8b128_gaudi2"), tf4, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_moe);
    } else if (use_fused_moe) {
        const DirectTpcTensor tf[] = {
            vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
            vtt(W("w13.q"), f8, {2 * F, H, E}), vtt(W("w13.s"), f32, {(2 * F) / 128, H / 128, E}),
            vtt(W("w2.q"), f8, {H, F, E}), vtt(W("w2.s"), f32, {H / 128, F / 128, E}),
            vtt(v_.mlp_act_f8, i32, {64, F / 128, 4, 24}),
            vtt(v_.mlp_ys, bf, {H, J, V}),
        };
        v_add_tpc(P, isa_.at("q4m_moe_fused_f8b128_gaudi2"), tf, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_moe);
    } else {
        const int s_up = nsob++;
        {
            const DirectTpcTensor t12[] = {
                vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(W("w13.q"), f8, {2 * F, H, E}), vtt(W("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
            };
            v_add_tpc(P, isa_.at("q4m_moe_up_f8b128_m12_gaudi2"), t12, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_up);
        }
        {
            const DirectTpcTensor t12[] = {
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(W("w2.q"), f8, {H, F, E}), vtt(W("w2.s"), f32, {(H / 128) * (F / 128), E}),
                vtt(v_.mlp_ys, bf, {H, J, V}),
            };
            v_add_tpc(P, isa_.at("q4m_moe_dn_f8b128_m12_gaudi2"), t12, {}, {24, 1, 1, 1, 1}, 0, 24, s_up, 24, s_moe);
        }
    }

    // 7. Fused MoE Combine + Shared Expert + MLP HC Inject + Next-Layer HC Norm + Per-Row FP8 Quant (+ Fused Tap Mean for fused4)!
    // When save_hc_last (L==39 & has_mtp), write h_out directly into v_hc_last_ in HBM (also read by head_plan)!
    const uint64_t final_h_out = save_hc_last ? v_hc_last_.address() : h_out;
    const bool has_tap = (tap_dst != 0 && tap_idx >= 0);
    const uint64_t next_nw = weight_addr(next_ahc_norm);
    if (use_fused4) {
        struct { float eps; int32_t tap_idx; } cb_prm{c.eps, has_tap ? tap_idx : -1};
        const DirectTpcTensor tcb[] = {
            vtt(v_.mlp_ys_part, f32, {H, 4, J, V}), vtt(v_.mlp_rw, f32, {J, V}),
            vtt(v_.mlp_sh_dn, bf, {H, V}), vtt(v_.mlp_sh_gate, bf, {1, V}),
            vtt(h_mid, bf, {HC_H, V}), vtt(v_.inj_raw, bf, {128, V}),
            vtt(next_nw, bf, {HC_H}),
            vtt(final_h_out, bf, {HC_H, V}), vtt(v_.hn, bf, {HC_H, V}),
            vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(has_tap ? tap_dst : final_h_out, bf, {5 * H, V}),
        };
        const int cb_tags[] = {-1, -1, -1, -1, -1, -1, -1, h_out_tag, -1, -1, -1, -1};
        return v_add_tpc(P, isa_.at("q4m_moe_combine_p4_hc_norm_q8_gaudi2"), tcb, vsrf(cb_prm),
                         {t_valid, 1, 1, 1, 1}, 0, t_valid, s_moe, t_shdn.signal_count + 24u + c_minj + c_shg, final_sig,
                         0xa, h_out_tag >= 0 ? std::span<const int>(cb_tags) : std::span<const int>{});
    }
    if (has_tap && isa_.count("q4m_moe_combine_tap_hc_norm_q8_gaudi2") != 0) {
        struct { float eps; int32_t tap_idx; } cb_prm{c.eps, tap_idx};
        const DirectTpcTensor tcb[] = {
            vtt(v_.mlp_ys, bf, {H, J, V}), vtt(v_.mlp_rw, f32, {J, V}),
            vtt(v_.mlp_sh_dn, bf, {H, V}), vtt(v_.mlp_sh_gate, bf, {1, V}),
            vtt(h_mid, bf, {HC_H, V}), vtt(v_.inj_raw, bf, {128, V}),
            vtt(next_nw, bf, {HC_H}),
            vtt(final_h_out, bf, {HC_H, V}), vtt(v_.hn, bf, {HC_H, V}),
            vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(tap_dst, bf, {5 * H, V}),
        };
        const int cb_tags[] = {-1, -1, -1, -1, -1, -1, -1, h_out_tag, -1, -1, -1, -1};
        return v_add_tpc(P, isa_.at("q4m_moe_combine_tap_hc_norm_q8_gaudi2"), tcb, vsrf(cb_prm),
                         {t_valid, 1, 1, 1, 1}, 0, t_valid, s_moe, t_shdn.signal_count + 24u + c_minj + c_shg, final_sig,
                         0xa, h_out_tag >= 0 ? std::span<const int>(cb_tags) : std::span<const int>{});
    }
    const int s_cb = has_tap ? nsob++ : final_sig;
    const DirectTpcTensor tcb[] = {
        vtt(v_.mlp_ys, bf, {H, J, V}), vtt(v_.mlp_rw, f32, {J, V}),
        vtt(v_.mlp_sh_dn, bf, {H, V}), vtt(v_.mlp_sh_gate, bf, {1, V}),
        vtt(h_mid, bf, {HC_H, V}), vtt(v_.inj_raw, bf, {128, V}),
        vtt(next_nw, bf, {HC_H}),
        vtt(final_h_out, bf, {HC_H, V}), vtt(v_.hn, bf, {HC_H, V}),
        vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
    };
    const int cb_tags[] = {-1, -1, -1, -1, -1, -1, -1, h_out_tag, -1, -1, -1};
    const uint32_t c_cb = v_add_tpc(P, isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), tcb, vsrf(c.eps),
                                    {t_valid, 1, 1, 1, 1}, 0, t_valid, s_moe, t_shdn.signal_count + 24u + c_minj + c_shg, s_cb,
                                    0xa, h_out_tag >= 0 ? std::span<const int>(cb_tags) : std::span<const int>{});

    if (has_tap) {
        const DirectTpcTensor tt_tap[] = {vtt(final_h_out, bf, {HC_H, V}), vtt(tap_dst, bf, {5 * H, V})};
        return v_add_tpc(P, isa_.at("q4e_hc_mean_bf16_gaudi2"), tt_tap, vsrf(tap_idx),
                         {H / 128, V, 1, 1, 1}, 0, 16, s_cb, c_cb, final_sig);
    }
    return c_cb;
}

DirectPlan& Qwen4MoeDirect::get_v_embed_plan(uint32_t V) {
    if (auto it = v_embed_plans_.find(V); it != v_embed_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    int nsob = 0;
    const int s_emb = nsob++;
    const DirectTpcTensor te[] = {
        vtt(arena + m_.w_.at("embed").offset, bf, {c.hidden, c.vocab}),
        vtt(v_ctrl_dev_.address() + kVOffIds, DType::I32, {V}),
        vtt(v_.h0, bf, {c.hc_hidden(), V}),
    };
    const uint32_t c_emb = v_add_tpc(*P, isa_.at("q4e_embed_hc_bf16_gaudi2"), te, {}, {c.hidden / 128, V, 1, 1, 1}, 0, 16, -1, 0, s_emb);
    const int s_hn = nsob++;
    const DirectTpcTensor tn[] = {
        vtt(v_.h0, bf, {c.hc_hidden(), V}),
        vtt(weight_addr("L0.ahc.norm"), bf, {c.hc_hidden()}),
        vtt(v_.hn, bf, {c.hc_hidden(), V}),
    };
    const uint32_t c_hn = v_add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tn, vsrf(c.eps), {4, V, 1, 1, 1}, 0, 24, s_emb, c_emb, s_hn);
    const DirectTpcTensor tq[] = {
        vtt(v_.hn, bf, {c.hc_hidden(), V}),
        vtt(v_.xq_f8, f8, {c.hc_hidden(), V}),
        vtt(v_.xq_sc, f32, {64, V}),
    };
    v_add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {V, 1, 1, 1, 1}, 0, V, s_hn, c_hn, -1);
    prepare_plan(*P, 1, V);
    auto& ref = *P;
    v_embed_plans_.emplace(V, std::move(P));
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_v_ple_plan(uint32_t V, uint32_t /*slot*/, int side) {
    const auto key = std::make_pair(V, side);
    const uint64_t cur_addr = m_.ple_conv_[side].address();
    auto it = v_ple_plans_.find(key);
    if (it == v_ple_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        auto W = [&](const char* part) { return weight_addr(LwV(L, part)); };
        const std::string p = "v" + std::to_string(V) + "_";
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
        const auto seps = vsrf(c.eps);
        const uint64_t ple_addr = v_ctrl_dev_.address() + kVOffPle;
        int nsob = 0;

        const int s_pq = nsob++;
        const DirectTpcTensor tpq[] = {vtt(ple_addr, bf, {H, V}), vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V})};
        const uint32_t c_pq = v_add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tpq, {}, {V, 1, 1, 1, 1}, 0, V, -1, 0, s_pq);

        const int s_nq = nsob++;
        const DirectTpcTensor tnq[] = {vtt(v_.h0, bf, {HC_H, V}), vtt(W("ple.norm_query"), bf, {HC_H}), vtt(v_.ple_qn, bf, {HC_H, V})};
        const uint32_t c_nq = v_add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tnq, seps, {4, V, 1, 1, 1}, 0, 24, -1, 0, s_nq);

        const int s_km = nsob++, s_vm = nsob++;
        const auto& tk = mme_.at(p + "ple_key_f8");
        const auto& tv = mme_.at(p + "ple_val_f8");
        P->add_mme(tk, v_.xq_f8, fp8_q_addr(LwV(L, "ple.key_proj")), v_.ple_k, 0, s_pq, c_pq, s_km);
        P->add_mme(tv, v_.xq_f8, fp8_q_addr(LwV(L, "ple.value_proj")), v_.ple_v, 0, -1, 0, s_vm);

        const int s_ksc = nsob++;
        const DirectTpcTensor tksc[] = {
            vtt(v_.ple_k, bf, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_sint_addr(LwV(L, "ple.key_proj")), f32, {HC_H}), vtt(v_.ple_k, bf, {HC_H, V}),
        };
        const uint32_t c_ksc = v_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), tksc, {}, {(HC_H / 128) * V, 1, 1, 1, 1}, 0, 24, s_km, tk.signal_count, s_ksc);
        const DirectTpcTensor tvsc[] = {
            vtt(v_.ple_v, bf, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_sint_addr(LwV(L, "ple.value_proj")), f32, {H}), vtt(v_.ple_v, bf, {H, V}),
        };
        const uint32_t c_vsc = v_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), tvsc, {}, {(H / 128) * V, 1, 1, 1, 1}, 0, 24, s_vm, tv.signal_count, s_nq);
        const DirectTpcTensor tnk[] = {vtt(v_.ple_k, bf, {HC_H, V}), vtt(W("ple.norm_key"), bf, {HC_H}), vtt(v_.ple_kn, bf, {HC_H, V})};
        const uint32_t c_nk = v_add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tnk, seps, {4, V, 1, 1, 1}, 0, 24, s_ksc, c_ksc, s_nq);

        const int s_gv = nsob++;
        const DirectTpcTensor tgv[] = {vtt(v_.ple_kn, bf, {HC_H, V}), vtt(v_.ple_qn, bf, {HC_H, V}),
                                       vtt(v_.ple_v, bf, {H, V}), vtt(v_.ple_gv, bf, {HC_H, V})};
        const uint32_t c_gv = v_add_tpc(*P, isa_.at("q4e_ple_gate_bf16_gaudi2"), tgv, {}, {4, V, 1, 1, 1}, 0, 24, s_nq, c_nq + c_vsc + c_nk, s_gv);

        const int s_gvn = nsob++;
        const DirectTpcTensor tgvn[] = {vtt(v_.ple_gv, bf, {HC_H, V}), vtt(W("ple.norm_conv"), bf, {HC_H}), vtt(v_ple_gvn_.address(), bf, {HC_H, V})};
        const uint32_t c_gvn = v_add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), tgvn, seps, {4, V, 1, 1, 1}, 0, 24, s_gv, c_gv, s_gvn);

        const int s_pc = nsob++;
        const DirectTpcTensor tpc[] = {
            vtt(v_ple_gvn_.address(), bf, {HC_H, V}), vtt(v_.ple_gv, bf, {HC_H, V}), vtt(v_.h0, bf, {HC_H, V}),
            vtt(cur_addr, bf, {HC_H, SL}), vtt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
            vtt(v_ctrl_dev_.address() + kVOffPar, i32, {V}),
            vtt(v_.h0, bf, {HC_H, V}),
        };
        const int tags[] = {-1, -1, -1, 0, -1, -1, -1};
        const uint32_t c_pc = v_add_tpc(*P, isa_.at("q4e_ple_conv_v16_tree_bf16_gaudi2"), tpc, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, c_gvn, s_pc, 0xa, tags);

        const int s_hn = nsob++;
        const DirectTpcTensor thn[] = {vtt(v_.h0, bf, {HC_H, V}), vtt(W("ahc.norm"), bf, {HC_H}), vtt(v_.hn, bf, {HC_H, V})};
        const uint32_t c_hn = v_add_tpc(*P, isa_.at("q4e_hc_norm_bf16_gaudi2"), thn, seps, {4, V, 1, 1, 1}, 0, 24, s_pc, c_pc, s_hn);
        const DirectTpcTensor tq[] = {vtt(v_.hn, bf, {HC_H, V}), vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V})};
        v_add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {V, 1, 1, 1, 1}, 0, V, s_hn, c_hn, -1);

        prepare_plan(*P, 1, V);
        it = v_ple_plans_.emplace(key, VPlanCached{std::move(P), cur_addr}).first;
    }
    if (it->second.last_addr0 != cur_addr) {
        it->second.plan->patch_addr(0, cur_addr);
        it->second.last_addr0 = cur_addr;
    }
    return *it->second.plan;
}

DirectPlan& Qwen4MoeDirect::get_v_gdn_plan(uint32_t V, uint32_t t_valid, uint32_t /*slot*/, uint32_t L, int side, int ssm_side) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    const auto key = std::make_tuple(V, t_valid, L, side, ssm_side);
    const uint64_t conv_addr = m_.gdn_conv_[side][gi].address();
    const uint64_t ssm_addr  = m_.gdn_ssm_[ssm_side][gi].address();
    auto it = v_gdn_plans_.find(key);
    if (it == v_gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        auto W = [&](const char* part) { return weight_addr(LwV(L, part)); };
        const std::string p = "v" + std::to_string(V) + "_";
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
        const auto seps = vsrf(c.eps);
        const uint64_t c_par = v_ctrl_dev_.address() + kVOffPar;

        const uint64_t qkv_c_l = v_.gdn_qkv_c;
        const uint64_t raw_l   = v_gdn_raw_.address()   + uint64_t(gi) * 16ull * Cg * 2;
        const uint64_t ba_l    = v_.gdn_ba;
        const uint64_t kq_l    = v_gdn_kq_.address()    + uint64_t(gi) * HV * 32ull * DK * 4;
        const uint64_t u_l     = v_gdn_u_.address()     + uint64_t(gi) * HV * 16ull * DV * 4;
        const uint64_t meta_l  = v_gdn_meta_.address()  + uint64_t(gi) * HV * 576ull * 4;
        int nsob = 0;

        // 1. Attention HC read (hn + xq_f8/sc ready!; hc_inj fused or decoupled onto s_om!)
        const int s_om = nsob++;
        const int s_xa = nsob++;
        uint32_t c_ainj = 0;
        const uint32_t c_xa = v_append_hc_read(*P, nsob, V, v_.h0, LwV(L, "ahc."), -1, 0, s_xa, true, true, true, true, s_om, &c_ainj);

        // 2. FP8 MME gdn_qkvz OVERLAPPED with TPC q4m_gdn_ba_v16_bf16 (both signal s_qm!)
        const int s_qm = nsob++;
        const auto& t_qkvz = mme_.at(p + "gdn_qkvz_f8");
        P->add_mme(t_qkvz, v_.xq_f8, fp8_q_addr(LwV(L, "gdn.qkvz")), v_.gdn_qkvz, 0, s_xa, c_xa, s_qm);
        uint32_t c_ba = 0;
        {
            const DirectTpcTensor t[] = {vtt(v_.x_in, bf, {H, V}), vtt(W("gdn.ba"), bf, {H, 2 * HV}), vtt(ba_l, bf, {2 * HV * V})};
            c_ba = v_add_tpc(*P, isa_.at("q4m_gdn_ba_v16_bf16_gaudi2"), t, {}, {(V + 1u) / 2u, 1, 1, 1, 1}, 0, 24, s_xa, c_xa, s_qm);
        }

        // 3+4. V9 24-TPC CONCURRENT Fused Q/K Conv+Prep (TPCs 0..15) || V-only Conv (TPCs 16..23, split_base=32)!
        // mme:gdn_skq starts immediately when conv_prep finishes; V-conv signals s_skq directly (100% hidden!)
        const int s_prp = nsob++, s_skq = nsob++;
        uint32_t c_prp = 0, c_vconv = 0;
        {
            const DirectTpcTensor t[] = {
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(fp8_sint_addr(LwV(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                vtt(W("gdn.conv"), bf, {Cg, KC}),
                vtt(ba_l, bf, {2 * HV, V}),
                vtt(W("gdn.neg_a"), f32, {HV}),
                vtt(W("gdn.dt_bias"), f32, {HV}),
                vtt(c_par, i32, {V}),
                vtt(raw_l, bf, {Cg, V}),
                vtt(kq_l, f32, {DK, 2 * V, HV}),
                vtt(meta_l, f32, {576, HV}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, -1, -1, -1, -1, -1, -1};
            c_prp = v_add_tpc(*P, isa_.at("q4m_gdn_conv_prep_v16_f8s_gaudi2"), t, {}, {16, 1, 1, 1, 1}, 0, 16,
                              s_qm, t_qkvz.signal_count + c_ba, s_prp, 0xa, tags, 0, 0);
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(fp8_sint_addr(LwV(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                vtt(W("gdn.conv"), bf, {Cg, KC}),
                vtt(c_par, i32, {V}),
                vtt(qkv_c_l, bf, {Cg, V}),
                vtt(raw_l, bf, {Cg, V}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, -1, -1};
            c_vconv = v_add_tpc(*P, isa_.at("q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2"), t, {},
                                {32, 1, 1, 1, 1}, 0, 8, s_qm, t_qkvz.signal_count + c_ba, s_skq, 0xa, tags, 32, 16);
        }
        const auto& t_skq = mme_.at(p + "gdn_skq");
        P->add_mme(t_skq, kq_l, m_.gdn_ssm_[ssm_side][gi].address(), v_.gdn_pr, 0, s_prp, c_prp, s_skq, {-1, 1, -1, -1});

        const int s_slv = nsob++;
        uint32_t c_slv = 0;
        const int s_oq = nsob++;
        uint32_t c_oq = 0;
        if (gdn_bal_v_ && gdn_mk_v_ && mk_sync_ != 0 && isa_.count("q4m_gdn_solve_norm_mk_gaudi2")) {
            const DirectTpcTensor tmk[] = {
                vtt(v_.gdn_pr, f32, {DV, 2 * V, HV}),
                vtt(qkv_c_l, bf, {Cg, V}),
                vtt(meta_l, f32, {576, HV}),
                vtt(c_par, i32, {V}),
                vtt(u_l, f32, {DV, V, HV}),
                vtt(v_.attn_gated, f32, {HV * DV, V}),
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(fp8_sint_addr(LwV(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                vtt(W("gdn.norm"), bf, {DV}),
                vtt(v_.xq_f8, f8, {HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(mk_sync_, i32, {64, 128}),
            };
            c_oq = v_add_tpc(*P, isa_.at("q4m_gdn_solve_norm_mk_gaudi2"), tmk, seps,
                             {24u, 1, 1, 1, 1}, 0, 24, s_skq, t_skq.signal_count + c_vconv, s_oq);
        } else if (gdn_bal_v_) {
            const DirectTpcTensor ts[] = {
                vtt(v_.gdn_pr, f32, {DV, 2 * V, HV}),
                vtt(qkv_c_l, bf, {Cg, V}),
                vtt(meta_l, f32, {576, HV}),
                vtt(c_par, i32, {V}),
                vtt(u_l, f32, {DV, V, HV}),
                vtt(v_.attn_gated, f32, {HV * DV, V}),
            };
            c_slv = v_add_tpc(*P, isa_.at("q4m_gdn_chunk16_solve_raw_gaudi2"), ts, {},
                              {2 * HV, 1, 1, 1, 1}, 0, 24, s_skq, t_skq.signal_count + c_vconv, s_slv);
            struct { float eps; int32_t mode; } gp{c.eps, 1};
            const DirectTpcTensor tq[] = {
                vtt(v_.attn_gated, f32, {HV * DV, V}),
                vtt(v_.attn_gated, bf, {DV, 3, 8}),  // unused in mode 1
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(fp8_sint_addr(LwV(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                vtt(W("gdn.norm"), bf, {DV}),
                vtt(v_.xq_f8, f8, {HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
            };
            c_oq = v_add_tpc(*P, isa_.at("q4m_gdn_norm_sig_q8_f8s_gaudi2"), tq, vsrf(gp),
                             {V, 1, 1, 1, 1}, 0, V, s_slv, c_slv, s_oq);
        } else {
            const DirectTpcTensor t[] = {
                vtt(v_.gdn_pr, f32, {DV, 2 * V, HV}),
                vtt(qkv_c_l, bf, {Cg, V}),
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, V}),
                vtt(v_.xq_sc, f32, {64, V}),
                vtt(fp8_sint_addr(LwV(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                vtt(meta_l, f32, {576, HV}),
                vtt(W("gdn.norm"), bf, {DV}),
                vtt(c_par, i32, {V}),
                vtt(u_l, f32, {DV, V, HV}),
                vtt(v_.attn_gated, bf, {HV * DV, V}),
            };
            c_slv = v_add_tpc(*P, isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, seps,
                              {HV, 1, 1, 1, 1}, 0, 24, s_skq, t_skq.signal_count + c_vconv, s_slv);
            const DirectTpcTensor toq[] = {vtt(v_.attn_gated, bf, {HV * DV, V}), vtt(v_.xq_f8, f8, {HV * DV, V}), vtt(v_.xq_sc, f32, {64, V})};
            c_oq = v_add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), toq, {}, {V, 1, 1, 1, 1}, 0, V, s_slv, c_slv, s_oq);
        }

        const auto& t_out = mme_.at(p + "out_4096_f8");
        P->add_mme(t_out, v_.xq_f8, fp8_q_addr(LwV(L, "gdn.out")), v_.y_out, 0, s_oq, c_oq, s_om);

        const int s_hmid = nsob++;
        const DirectTpcTensor thm[] = {
            vtt(v_.h0, bf, {HC_H, V}), vtt(v_.y_out, bf, {H, V}),
            vtt(v_.xq_sc, f32, {64, V}), vtt(fp8_sint_addr(LwV(L, "gdn.out")), f32, {H}),
            vtt(v_.inj_raw, bf, {128, V}), vtt(W("mhc.norm"), bf, {HC_H}),
            vtt(v_.h1, bf, {HC_H, V}), vtt(v_.hn, bf, {HC_H, V}),
            vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
        };
        const uint32_t c_hmid = v_add_hcinj(*P, isa_, hcinj_s(V), split_sync_, thm, c.eps, V,
                                            s_om, t_out.signal_count + c_ainj, s_hmid);

        // 6. MoE + fused next-layer ahc.norm + optional DFlash2 tap + optional L39 hc_last save for MTP!
        const std::string next_nw = (L + 1 < c.layers) ? LwV(L + 1, "ahc.norm") : std::string("final_hc.norm");
        uint64_t tap_dst = 0;
        int32_t tap_idx = -1;
        if (L < m_.tap_idx_.size() && m_.tap_idx_[L] >= 0) {
            tap_dst = v_taps_dev_.address();
            tap_idx = m_.tap_idx_[L];
        }
        const bool save_hc = (L + 1 == c.layers) && c.has_mtp;
        v_append_moe(*P, nsob, V, t_valid, LwV(L, ""), v_.h1, v_.h0, s_hmid, c_hmid, -1, next_nw, tap_dst, tap_idx, save_hc);

        prepare_plan(*P, 1, V);
        it = v_gdn_plans_.emplace(key, VPlanCached{std::move(P), conv_addr, ssm_addr, 0}).first;
    }
    DirectPlan& ref = *it->second.plan;
    if (it->second.last_addr0 != conv_addr || it->second.last_addr1 != ssm_addr) {
        ref.patch_addr(0, conv_addr);
        ref.patch_addr(1, ssm_addr);
        it->second.last_addr0 = conv_addr;
        it->second.last_addr1 = ssm_addr;
    }
    return ref;
}

void Qwen4MoeDirect::append_v_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t V, uint32_t /*slot*/, uint32_t L,
                                             int /*side*/, uint32_t dense_S, uint32_t sparse_NB) {
    const auto& c = m_.cfg_;
    const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
    const uint32_t D = c.head_dim, ID = c.indexer_dim;
    const uint32_t cap = m_.cap_;
    const uint64_t kc_addr = m_.k_cache_[qi].address();
    const uint64_t vc_addr = m_.v_cache_[qi].address();
    const uint64_t ib_addr = sparse_NB ? m_.idx_blk_k_[qi].address() : 0ull;
    const auto key = std::make_tuple(V, L, cap, dense_S, sparse_NB);
    auto patch_slot_addrs = [&](DirectPlan& P) {
        P.patch_addr(0, kc_addr);
        P.patch_addr(1, vc_addr);
        if (sparse_NB == 0) {
            const uint64_t kv_stride = uint64_t(cap) * D * 2;
            P.patch_addr(2, kc_addr + kv_stride);
            P.patch_addr(3, vc_addr + kv_stride);
        } else if (sparse_NB <= 65536u) {
            P.patch_addr(10, ib_addr);
        } else {
            const uint32_t n_chunks = sparse_NB / 65536u;
            for (uint32_t k = 0; k < n_chunks; ++k) {
                P.patch_addr(int(10 + k), ib_addr + uint64_t(k) * 65536ull * ID * 2ull);
            }
        }
    };
    if (auto it = v_qsa_attn_plans_.find(key); it != v_qsa_attn_plans_.end()) {
        const bool dirty = (it->second.last_addr0 != kc_addr || it->second.last_addr1 != vc_addr ||
                            it->second.last_addr2 != ib_addr);
        for (auto& p : it->second.plans) {
            if (dirty) patch_slot_addrs(*p);
            chain.push_back(p.get());
        }
        it->second.last_addr0 = kc_addr;
        it->second.last_addr1 = vc_addr;
        it->second.last_addr2 = ib_addr;
        return;
    }

    auto P = std::make_unique<DirectPlan>(*rt_);
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), NH = c.heads, KV = c.kv_heads;
    const uint32_t G = NH / KV;  // 8
    const uint32_t INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    auto W = [&](const char* part) { return weight_addr(LwV(L, part)); };
    const std::string p = "v" + std::to_string(V) + "_";
    const uint64_t c_rows = v_ctrl_dev_.address() + kVOffRows;
    const uint64_t c_pos0 = v_ctrl_dev_.address() + kVOffPos0;
    const uint64_t c_anc  = v_ctrl_dev_.address() + kVOffAncMask;
    const uint64_t c_cos  = v_ctrl_dev_.address() + kVOffCos;
    const uint64_t c_sin  = v_ctrl_dev_.address() + kVOffSin;
    const uint64_t qkv_l  = v_qsa_qkv_idx_.address() + uint64_t(qi) * 16ull * (QKV_W + IDX_W) * 2;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = vsrf(c.eps);
    int nsob = 0;

    // 1. Attention HC read (hc_inj fused or decoupled onto s_om!)
    const int s_om = nsob++;
    const int s_xa = nsob++;
    uint32_t c_ainj = 0;
    const uint32_t c_xa = v_append_hc_read(*P, nsob, V, v_.h0, LwV(L, "ahc."), -1, 0, s_xa, true, true, true, false, s_om, &c_ainj);

    // 2. FP8 MME v{V}_qsa_qkv_idx_f8 + Fused FP8-rescale+QKV-prep+Q-pack+KV-commit (or split fallback)
    const int s_qm = nsob++;
    const auto& t_qkv = mme_.at(p + "qsa_qkv_idx_f8");
    P->add_mme(t_qkv, v_.xq_f8, fp8_q_addr(LwV(L, "attn.qkv_idx")), qkv_l, 0, s_xa, c_xa, s_qm);
    const uint32_t Nq = QKV_W + IDX_W;

    const int s_prep = nsob++;
    uint32_t c_prep = 0;
    int s_iq_wait = s_prep;
    uint32_t c_iq_wait = 0;
    if (qsa_prep_f8s_) {
        struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, sparse_NB ? 1 : 0};
        const DirectTpcTensor tp[] = {
            vtt(qkv_l, bf, {Nq, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_sint_addr(LwV(L, "attn.qkv_idx")), f32, {Nq}),
            vtt(W("attn.q_norm"), bf, {D}), vtt(W("attn.k_norm"), bf, {D}),
            vtt(c_cos, f32, {32, V}), vtt(c_sin, f32, {32, V}), vtt(c_rows, i32, {V}),
            vtt(v_.attn_gated, bf, {D, G * V, KV}), vtt(v_.qsa_gate, bf, {NH * D, V}),
            vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            vtt(v_.qsa_k_new, bf, {D, V, KV}), vtt(v_.qsa_v_new, bf, {D, V, KV}),
        };
        const int qp_tags[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 1, -1, -1};
        c_prep = v_add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, vsrf(qp_prm),
                           {((NH / 2) + 1) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_prep, 0xa, qp_tags);
        s_iq_wait = s_prep;
        c_iq_wait = c_prep;
    } else {
        const int s_qkv = nsob++;
        const DirectTpcTensor tqsc[] = {
            vtt(qkv_l, bf, {Nq, V}), vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_sint_addr(LwV(L, "attn.qkv_idx")), f32, {Nq}), vtt(qkv_l, bf, {Nq, V}),
        };
        const uint32_t c_qkv = v_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), tqsc, {},
                                         {(Nq / 128) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
        const DirectTpcTensor tp[] = {
            vtt(qkv_l, bf, {Nq, V}),
            vtt(W("attn.q_norm"), bf, {D}), vtt(W("attn.k_norm"), bf, {D}),
            vtt(c_cos, f32, {32, V}), vtt(c_sin, f32, {32, V}),
            vtt(v_.qsa_q, bf, {D, NH, V}), vtt(v_.qsa_gate, bf, {NH * D, V}),
            vtt(v_.qsa_k_new, bf, {D, V, KV}), vtt(v_.qsa_v_new, bf, {D, V, KV}),
        };
        c_prep = v_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {V, 1, 1, 1, 1}, 0, V, s_qkv, c_qkv, s_prep);
        s_iq_wait = s_qkv;
        c_iq_wait = c_qkv;
    }

    const uint64_t q_stride = uint64_t(G * V) * D * 2;
    int s_pv = -1;
    uint32_t pv_cnt = 0;

    if (sparse_NB == 0) {
        // Dense Tree/Linear Attention over S in {256, 512, 1024, 2048}
        const uint32_t S = dense_S;
        int s_qk_wait = s_prep;
        uint32_t c_qk_wait = c_prep;
        if (!qsa_prep_f8s_) {
            const int s_kv = nsob++;
            const DirectTpcTensor tkv[] = {
                vtt(v_.qsa_k_new, bf, {D, V, KV}), vtt(v_.qsa_v_new, bf, {D, V, KV}),
                vtt(c_rows, i32, {V}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            };
            const int kv_tags[] = {-1, -1, -1, 0, 1};
            const uint32_t c_kv = v_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, V, 1, 1, 1}, 1, V, s_prep, c_prep, s_kv, 0xa, kv_tags);
            const DirectTpcTensor tqp[] = {vtt(v_.qsa_q, bf, {D, NH, V}), vtt(v_.attn_gated, bf, {D, G * V, KV})};
            const uint32_t c_qp = v_add_tpc(*P, isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), tqp, {}, {NH * V, 1, 1, 1, 1}, 0, 24, s_prep, c_prep, s_kv);
            s_qk_wait = s_kv;
            c_qk_wait = c_kv + c_qp;
        }

        const auto& t_qk = mme_.at(p + "qk_" + std::to_string(S));
        const auto& t_pv = mme_.at(p + "pv_" + std::to_string(S));
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t sc_stride = uint64_t(G * V) * S * 2;
        const int s_qk = nsob++;
        P->add_mme(t_qk, v_.attn_gated,            kc_addr,             v_.qsa_sc,             0, s_qk_wait, c_qk_wait, s_qk, {-1, 0, -1, -1});
        P->add_mme(t_qk, v_.attn_gated + q_stride, kc_addr + kv_stride, v_.qsa_sc + sc_stride, 0, -1,        0,         s_qk, {-1, 2, -1, -1});

        const int s_sm = nsob++;
        const DirectTpcTensor tsm[] = {
            vtt(v_.qsa_sc, bf, {S, G * V, KV}), vtt(c_pos0, i32, {1}),
            vtt(c_anc, i32, {V}), vtt(v_.qsa_probs, bf, {S, G * V, KV}),
        };
        const uint32_t c_sm = v_add_tpc(*P, isa_.at("q4e_qsa_sm_v16_tree_bf16_gaudi2"), tsm, {},
                                        {NH * V, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);

        s_pv = nsob++;
        P->add_mme(t_pv, v_.qsa_probs,             vc_addr,             v_.qsa_pv,            0, s_sm, c_sm, s_pv, {-1, 1, -1, -1});
        P->add_mme(t_pv, v_.qsa_probs + sc_stride, vc_addr + kv_stride, v_.qsa_pv + q_stride, 0, -1,   0,    s_pv, {-1, 3, -1, -1});
        pv_cnt = 2 * t_pv.signal_count;
    } else {
        // O(1) Sparse Tree/Linear Attention (pos > 2048 up to 256K+!)
        const uint32_t NB = sparse_NB;
        const uint32_t S = 2048u;
        const int s_iq = nsob++;
        const DirectTpcTensor tiq[] = {
            vtt(qkv_l, bf, {Nq, V}), vtt(W("attn.idx_qn"), bf, {ID}),
            vtt(c_cos, f32, {32, V}), vtt(c_sin, f32, {32, V}),
            vtt(v_.qsa_idx_q, bf, {ID, INH, V}),
        };
        const uint32_t c_iq = v_add_tpc(*P, isa_.at("q4e_qsa_idx_qonly_bf16_gaudi2"), tiq, seps, {V, 1, 1, 1, 1}, 0, V, s_iq_wait, c_iq_wait, s_iq);

        const int s_kv = nsob++;
        uint32_t c_kv = 0, c_qp = 0;
        if (!qsa_prep_f8s_) {
            const DirectTpcTensor tkv[] = {
                vtt(v_.qsa_k_new, bf, {D, V, KV}), vtt(v_.qsa_v_new, bf, {D, V, KV}),
                vtt(c_rows, i32, {V}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            };
            const int kv_tags[] = {-1, -1, -1, 0, 1};
            c_kv = v_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, V, 1, 1, 1}, 1, V, s_prep, c_prep, s_kv, 0xa, kv_tags);
            const DirectTpcTensor tqp[] = {vtt(v_.qsa_q, bf, {D, NH, V}), vtt(v_.attn_gated, bf, {D, G * V, KV})};
            c_qp = v_add_tpc(*P, isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), tqp, {}, {NH * V, 1, 1, 1, 1}, 0, 24, s_prep, c_prep, s_kv);
        }

        int last_bmax_sob = -1;
        uint32_t last_bmax_cnt = 0;
        if (NB <= 65536u) {
            const int s_isc = nsob++;
            const auto& t_idx = mme_.at(p + "idx_" + std::to_string(NB));
            P->add_mme(t_idx, v_.qsa_idx_q, m_.idx_blk_k_[qi].address(), v_idx_sc_.address(), 0, s_iq, c_iq, s_isc, {-1, 10, -1, -1});

            const int s_bmax = nsob++;
            const DirectTpcTensor tbm[] = {
                vtt(v_idx_sc_.address(), f32, {NB, INH, V}), vtt(c_pos0, i32, {1}), vtt(v_bsc_.address(), f32, {NB, 1}),
            };
            last_bmax_cnt = v_add_tpc(*P, isa_.at("q4e_qsa_score_v16_max_gaudi2"), tbm, {}, {NB / 64, 1, 1, 1, 1}, 0, 24,
                                      s_isc, t_idx.signal_count, s_bmax);
            last_bmax_sob = s_bmax;
        } else {
            // Double-buffered tiled v{V}_idx_65536 for 512K..1M context (0 new MME captures, strictly monotonic fences!)
            const auto& t_idx = mme_.at(p + "idx_65536");
            const uint32_t n_chunks = NB / 65536u;
            const uint64_t sc_stride_chk = 16ull * INH * 65536ull * 4ull;
            std::vector<int> s_bmax_c(n_chunks);
            std::vector<uint32_t> c_bmax_c(n_chunks);
            for (uint32_t k = 0; k < n_chunks; ++k) {
                const int s_isc = nsob++;
                s_bmax_c[k] = nsob++;
                const uint64_t dst_sc = v_idx_sc_.address() + uint64_t(k & 1u) * sc_stride_chk;
                const uint64_t src_bk = m_.idx_blk_k_[qi].address() + uint64_t(k) * 65536ull * ID * 2ull;
                const int mme_ws = (k == 0) ? s_iq : ((k == 1) ? -1 : s_bmax_c[k - 2]);
                const uint32_t mme_wt = (k == 0) ? c_iq : ((k == 1) ? 0u : c_bmax_c[k - 2]);
                P->add_mme(t_idx, v_.qsa_idx_q, src_bk, dst_sc, 0, mme_ws, mme_wt, s_isc, {-1, int(10 + k), -1, -1});

                struct { int32_t bo; int32_t iu; } prm{int32_t(k * 65536u), 1};
                const DirectTpcTensor tbm[] = {
                    vtt(dst_sc, f32, {65536, INH, V}), vtt(c_pos0, i32, {1}),
                    vtt(v_bsc_.address() + uint64_t(k) * 65536ull * 4ull, f32, {65536, 1}),
                };
                c_bmax_c[k] = v_add_tpc(*P, isa_.at("q4m_qsa_score_off_gaudi2"), tbm, vsrf(prm), {65536u / 64u, 1, 1, 1, 1},
                                        0, 24, s_isc, t_idx.signal_count, s_bmax_c[k]);
            }
            last_bmax_sob = s_bmax_c.back();
            last_bmax_cnt = c_bmax_c.back();
        }
        if (vc_sc32_buf_.size() && isa_.count("q4e_df2_vc_bsc_pool_gaudi2") && NB >= 512u && (NB % 512u == 0u)) {
            const int vc_slot = (qi == 4u) ? 0 : ((qi == 6u) ? 1 : ((qi == 8u) ? 2 : -1));
            if (vc_slot >= 0) {
                struct { int32_t slot; int32_t pmode; } vc_prm{vc_slot, vc_pool_mode_};
                const DirectTpcTensor tvp[] = {
                    vtt(v_bsc_.address(), f32, {NB, 1}),
                    vtt(vc_sc32_buf_.address(), f32, {vc_max_b32_, 3}),
                };
                v_add_tpc(*P, isa_.at("q4e_df2_vc_bsc_pool_gaudi2"), tvp, vsrf(vc_prm),
                          {NB / 512u, 1, 1, 1, 1}, 0, std::min<uint32_t>(24u, NB / 512u),
                          last_bmax_sob, last_bmax_cnt, -1);
            }
        }
        const int s_utk = nsob++;
        if (v_utk_par_ready_ && NB >= 4096u) {
            const uint64_t ub = v_utk_scr_.address();
            const int s_uh = nsob++, s_ur = nsob++, s_us = nsob++;
            {
                const DirectTpcTensor t[] = {
                    vtt(v_bsc_.address(), f32, {NB, 1}),
                    vtt(c_pos0, i32, {1}),
                    vtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                };
                v_add_tpc(*P, isa_.at("q4e_qsa_utk_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                          last_bmax_sob, last_bmax_cnt, s_uh);
            }
            {
                const int32_t nb_i32 = int32_t(NB);
                const DirectTpcTensor t[] = {
                    vtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                    vtt(c_pos0, i32, {1}),
                    vtt(ub + kUtkOffMeta, i32, {128}),
                };
                v_add_tpc(*P, isa_.at("q4e_qsa_utk_reduce_gaudi2"), t, vsrf(nb_i32), {1, 1, 1, 1, 1}, 0, 1,
                          s_uh, 24, s_ur);
            }
            {
                const DirectTpcTensor t[] = {
                    vtt(v_bsc_.address(), f32, {NB, 1}),
                    vtt(ub + kUtkOffMeta, i32, {128}),
                    vtt(ub + kUtkOffCandGt, i32, {2048}),
                    vtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    vtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                };
                v_add_tpc(*P, isa_.at("q4e_qsa_utk_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                          s_ur, 1, s_us);
            }
            {
                const DirectTpcTensor t[] = {
                    vtt(ub + kUtkOffMeta, i32, {128}),
                    vtt(ub + kUtkOffCandGt, i32, {2048}),
                    vtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    vtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                    vtt(v_.qsa_sel_blks, i32, {512}),
                };
                v_add_tpc(*P, isa_.at("q4e_qsa_utk_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                          s_us, 24, s_utk);
            }
        } else {
            const DirectTpcTensor tut[] = {
                vtt(v_bsc_.address(), f32, {NB, 1}), vtt(c_pos0, i32, {1}), vtt(v_.qsa_sel_blks, i32, {512}),
            };
            v_add_tpc(*P, isa_.at("q4e_qsa_union_topk_v16_gaudi2"), tut, {}, {1, 1, 1, 1, 1}, 0, 1, last_bmax_sob, last_bmax_cnt, s_utk);
        }

        const DirectTpcTensor tga[] = {
            vtt(v_.qsa_sel_blks, i32, {512}),
            vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            vtt(v_.qsa_k_new, bf, {D, V, KV}), vtt(v_.qsa_v_new, bf, {D, V, KV}),
            vtt(c_pos0, i32, {1}),
            vtt(v_.qsa_sel_k, bf, {D, S, KV}), vtt(v_.qsa_sel_v, bf, {D, S, KV}),
        };
        const int ga_tags[] = {-1, 0, 1, -1, -1, -1, -1, -1};
        const uint32_t c_ga = v_add_tpc(*P, isa_.at("q4e_qsa_gather_kv_v16_tree_bf16_gaudi2"), tga, {},
                                        {512, KV, 1, 1, 1}, 0, 24, s_utk, 1, s_kv, 0xa, ga_tags);

        const auto& t_qk = mme_.at(p + "qk_2048");
        const auto& t_pv = mme_.at(p + "pv_2048");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t sc_stride  = uint64_t(G * V) * S * 2;
        const int s_qk = nsob++;
        P->add_mme(t_qk, v_.attn_gated,            v_.qsa_sel_k,              v_.qsa_sc,             0, s_kv, c_kv + c_qp + c_ga, s_qk);
        P->add_mme(t_qk, v_.attn_gated + q_stride, v_.qsa_sel_k + sel_stride, v_.qsa_sc + sc_stride, 0, -1,   0,                  s_qk);

        const int s_sm = nsob++;
        const DirectTpcTensor tsm[] = {
            vtt(v_.qsa_sc, bf, {S, G * V, KV}), vtt(c_pos0, i32, {1}),
            vtt(c_anc, i32, {V}), vtt(v_.qsa_probs, bf, {S, G * V, KV}),
        };
        const uint32_t c_sm = v_add_tpc(*P, isa_.at("q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2"), tsm, {},
                                        {NH * V, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);

        s_pv = nsob++;
        P->add_mme(t_pv, v_.qsa_probs,             v_.qsa_sel_v,              v_.qsa_pv,            0, s_sm, c_sm, s_pv);
        P->add_mme(t_pv, v_.qsa_probs + sc_stride, v_.qsa_sel_v + sel_stride, v_.qsa_pv + q_stride, 0, -1,   0,    s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    }

    // 4. Fused QSA Gate + FP8 Quant -> MME v{V}_out_4096_f8 -> Fused FP8-rescale + HC inject + mhc.norm + q8!
    const int s_gq = nsob++;
    const DirectTpcTensor tgq[] = {
        vtt(v_.qsa_pv, bf, {D, G * V, KV}), vtt(v_.qsa_gate, bf, {NH * D, V}),
        vtt(v_.xq_f8, f8, {NH * D, V}), vtt(v_.xq_sc, f32, {64, V}),
    };
    const uint32_t c_gq = v_add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), tgq, {}, {V, 1, 1, 1, 1}, 0, V, s_pv, pv_cnt, s_gq);

    const auto& t_out = mme_.at(p + "out_4096_f8");
    P->add_mme(t_out, v_.xq_f8, fp8_q_addr(LwV(L, "attn.o")), v_.y_out, 0, s_gq, c_gq, s_om);

    const DirectTpcTensor thm[] = {
        vtt(v_.h0, bf, {HC_H, V}), vtt(v_.y_out, bf, {H, V}),
        vtt(v_.xq_sc, f32, {64, V}), vtt(fp8_sint_addr(LwV(L, "attn.o")), f32, {H}),
        vtt(v_.inj_raw, bf, {128, V}), vtt(W("mhc.norm"), bf, {HC_H}),
        vtt(v_.h1, bf, {HC_H, V}), vtt(v_.hn, bf, {HC_H, V}),
        vtt(v_.xq_f8, f8, {HC_H, V}), vtt(v_.xq_sc, f32, {64, V}),
    };
    v_add_hcinj(*P, isa_, hcinj_s(V), split_sync_, thm, c.eps, V, s_om, t_out.signal_count + c_ainj, -1);

    prepare_plan(*P, 1, V);
    auto& ent = v_qsa_attn_plans_[key];
    ent.plans.push_back(std::move(P));
    ent.last_addr0 = kc_addr;
    ent.last_addr1 = vc_addr;
    ent.last_addr2 = ib_addr;
    chain.push_back(ent.plans.back().get());
}

DirectPlan& Qwen4MoeDirect::get_v_qsa_moe_plan(uint32_t V, uint32_t t_valid, uint32_t L) {
    const auto key = std::make_tuple(V, t_valid, L);
    if (auto it = v_qsa_moe_plans_.find(key); it != v_qsa_moe_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const std::string next_nw = (L + 1 < c.layers) ? LwV(L + 1, "ahc.norm") : std::string("final_hc.norm");
    uint64_t tap_dst = 0;
    int32_t tap_idx = -1;
    if (L < m_.tap_idx_.size() && m_.tap_idx_[L] >= 0) {
        tap_dst = v_taps_dev_.address();
        tap_idx = m_.tap_idx_[L];
    }
    const bool save_hc = (L + 1 == c.layers) && c.has_mtp;
    int nsob = 0;
    v_append_moe(*P, nsob, V, t_valid, LwV(L, ""), v_.h1, v_.h0, -1, 0, -1, next_nw, tap_dst, tap_idx, save_hc);
    prepare_plan(*P, 1, V);
    auto& ref = *P;
    v_qsa_moe_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_v_head_plan(uint32_t V, int mode) {
    const auto key = std::make_pair(V, mode);
    if (auto it = v_head_plans_.find(key); it != v_head_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const std::string p = "v" + std::to_string(V) + "_";
    const auto f32 = DType::F32, i32 = DType::I32;
    int nsob = 0;

    // final_hc.norm + q8 already computed by L39's q4e_moe_combine_hc_norm_q8!
    const uint64_t h_src = c.has_mtp ? v_hc_last_.address() : v_.h0;
    const int s_fx = nsob++;
    const uint32_t c_fx = v_append_hc_read(*P, nsob, V, h_src, "final_hc.", -1, 0, s_fx, false, true, true, false);

    const int s_lm = nsob++;
    const auto& t_lm = mme_.at(p + "lmhead_f8");
    P->add_mme(t_lm, v_.xq_f8, fp8_q_addr("lm_head"), v_logits_dev_.address(), 0, s_fx, c_fx, s_lm);

    if (mode == 1) {
        // Argmax only (fused w_scale!)
        const DirectTpcTensor t[] = {
            vtt(v_logits_dev_.address(), f32, {c.vocab, V}),
            vtt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
            vtt(v_am_dev_.address(), f32, {3, V}),
            vtt(v_am_dev_.address() + 256, i32, {3, V}),
        };
        v_add_tpc(*P, isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3 * V, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
    } else if (mode == 2) {
        // Exact 1-pass Top-64 Certificate packed tightly for V rows (6912 * V bytes, hardware-chained D2H in verify_block!)
        const uint64_t pv_off = 0;
        const uint64_t pi_off = 256ull * 3ull * uint64_t(V) * 4ull;
        const uint64_t pm_off = pi_off + 256ull * 3ull * uint64_t(V) * 4ull;
        const DirectTpcTensor t[] = {
            vtt(v_logits_dev_.address(), f32, {c.vocab, V}),
            vtt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
            vtt(v_.xq_sc, f32, {64, V}),
            vtt(v_topk_dev_.address() + pv_off, f32, {256, 3, V}),
            vtt(v_topk_dev_.address() + pi_off, i32, {256, 3, V}),
            vtt(v_topk_dev_.address() + pm_off, f32, {64, 3, V}),
        };
        v_add_tpc(*P, isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3 * V, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
    } else {
        // Full rescaled F32 logits
        const DirectTpcTensor t[] = {
            vtt(v_logits_dev_.address(), f32, {c.vocab, V}),
            vtt(v_.xq_sc, f32, {64, V}),
            vtt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
        };
        v_add_tpc(*P, isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, V, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
    }

    prepare_plan(*P, 1, V);
    auto& ref = *P;
    v_head_plans_.emplace(key, std::move(P));
    return ref;
}

void Qwen4MoeDirect::verify_block(uint32_t V, std::span<const int32_t> tokens,
                                  std::span<const std::array<int32_t, 3>> pos3d,
                                  std::span<const int32_t> par, bool want_logits,
                                  std::vector<float>* logits_flat, std::vector<int32_t>* argmax_out,
                                  bool topk64, uint32_t t_valid) {
    if (!verify_ready(V)) throw std::logic_error("q4m_verify: V=" + std::to_string(V) + " not ready");
    if (sram_w_dirty_) restore_sram_weights();
    if (tokens.size() != V || pos3d.size() != V) throw std::invalid_argument("q4m_verify: bad input length");
    if (t_valid == 0 || t_valid > V) t_valid = V;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t pos0 = m_.pos_;
    if (pos0 + V > m_.cap_) m_.set_capacity(m_.round_capacity(pos0 + V));

    v_orig_pos_ = pos0;
    v_orig_ple_ctx_ = m_.ple_ctx_;
    v_pending_V_ = V;
    v_topk_cached_V_ = 0;
    v_pending_ = true;

    // Build parent array & ancestor bitmask (default linear chain if par empty)
    std::array<int32_t, 16> par_arr{};
    std::array<int32_t, 16> anc_arr{};
    for (uint32_t i = 0; i < V; ++i) {
        par_arr[i] = par.empty() ? int32_t(i) - 1 : par[i];
        int32_t mask = (1 << i);
        for (int32_t p = par_arr[i]; p >= 0; p = par_arr[size_t(p)]) mask |= (1 << p);
        anc_arr[i] = mask;
    }
    v_last_par_ = par_arr;

    // Populate control block
    int32_t rows[16];
    for (uint32_t i = 0; i < V; ++i) rows[i] = int32_t(pos0 + i);
    std::memcpy(v_ctrl_host_.data() + kVOffIds,     tokens.data(), V * 4);
    std::memcpy(v_ctrl_host_.data() + kVOffRows,    rows,          V * 4);
    std::memcpy(v_ctrl_host_.data() + kVOffPos0,    &pos0,         4);
    std::memcpy(v_ctrl_host_.data() + kVOffPar,     par_arr.data(), V * 4);
    std::memcpy(v_ctrl_host_.data() + kVOffAncMask, anc_arr.data(), V * 4);
    m_.build_rope_tables(pos3d, reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffCos),
                         reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffSin));
    if (c.ple.enabled && m_.ple_.loaded()) {
        m_.ple_.lookup_tree(tokens, std::span<const int32_t>(par_arr.data(), V), v_orig_ple_ctx_,
                            reinterpret_cast<uint16_t*>(v_ctrl_host_.data() + kVOffPle));
    }

    const uint32_t cur_end = pos0 + V;
    const bool use_sparse = (cur_end > c.indexer_budget);
    v_was_dense_qsa_ = !use_sparse;
    const uint32_t dense_S   = use_sparse ? 0u : dense_bucket(cur_end);
    const uint32_t sparse_NB = use_sparse ? block_bucket(pos0 / c.indexer_compress + 1) : 0u;
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;

    // Prune ONLY stale (cap, dense_S, sparse_NB) QSA verify plans when cache grows — NEVER evict active V=4/6/8/16 peers!
    if (v_qsa_attn_plans_.size() >= 50) {
        for (auto it = v_qsa_attn_plans_.begin(); it != v_qsa_attn_plans_.end(); ) {
            if (std::get<2>(it->first) != m_.cap_ ||
                std::get<3>(it->first) != dense_S || std::get<4>(it->first) != sparse_NB) {
                it = v_qsa_attn_plans_.erase(it);
            } else {
                ++it;
            }
        }
    }

    v_chain_buf_.clear();
    v_chain_buf_.reserve(60);
    v_chain_buf_.push_back(&get_v_embed_plan(V));
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (c.ple.enabled && L == c.ple.layer_idx) v_chain_buf_.push_back(&get_v_ple_plan(V, slot, side));
        if (!c.is_qsa[L]) {
            v_chain_buf_.push_back(&get_v_gdn_plan(V, t_valid, slot, L, side, ssm_side));
        } else {
            append_v_qsa_attn_plans(v_chain_buf_, V, slot, L, side, dense_S, sparse_NB);
            v_chain_buf_.push_back(&get_v_qsa_moe_plan(V, t_valid, L));
        }
    }
    const int head_mode = topk64 ? 2 : (want_logits ? 0 : 1);
    v_chain_buf_.push_back(&get_v_head_plan(V, head_mode));

    const uint64_t ctrl_bytes = kVOffPle + uint64_t(V) * uint64_t(c.hidden) * 2ull;
    const bool use_chain_io = !(std::getenv("G2E_Q4M_CHAIN_IO") && std::string(std::getenv("G2E_Q4M_CHAIN_IO")) == "0");

    if (head_mode == 0 && logits_flat) {
        logits_flat->resize(uint64_t(V) * c.vocab);
        if (use_chain_io) {
            rt_->run_chain_io(v_chain_buf_, v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes,
                              v_logits_dev_.address(), logits_flat->data(), uint64_t(V) * c.vocab * 4);
        } else {
            rt_->pdma_h2d_sync(v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes);
            rt_->run_chain(v_chain_buf_);
            rt_->pdma_d2h_sync(v_logits_dev_.address(), logits_flat->data(), uint64_t(V) * c.vocab * 4);
        }
        if (argmax_out) {
            argmax_out->resize(V);
            for (uint32_t r = 0; r < V; ++r) {
                const float* row = logits_flat->data() + uint64_t(r) * c.vocab;
                (*argmax_out)[r] = int32_t(std::max_element(row, row + c.vocab) - row);
            }
        }
    } else if (head_mode == 1 && argmax_out) {
        uint8_t am[512];
        if (use_chain_io) {
            rt_->run_chain_io(v_chain_buf_, v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes,
                              v_am_dev_.address(), am, 512);
        } else {
            rt_->pdma_h2d_sync(v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes);
            rt_->run_chain(v_chain_buf_);
            rt_->pdma_d2h_sync(v_am_dev_.address(), am, 512);
        }
        const auto* vals = reinterpret_cast<const float*>(am);
        const auto* idxs = reinterpret_cast<const int32_t*>(am + 256);
        argmax_out->resize(V);
        for (uint32_t r = 0; r < V; ++r) {
            int best = 0;
            for (int p = 1; p < 3; ++p)
                if (vals[r * 3 + p] > vals[r * 3 + best]) best = p;
            (*argmax_out)[r] = idxs[r * 3 + best];
        }
    } else {
        if (head_mode == 2) {
            const uint64_t tk_bytes = uint64_t(V) * (256ull + 256ull + 64ull) * 3ull * 4ull;
            if (v_topk_host_.size() < tk_bytes) v_topk_host_.resize(v_topk_dev_.size());
            if (use_chain_io) {
                rt_->run_chain_io(v_chain_buf_, v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes,
                                  v_topk_dev_.address(), v_topk_host_.data(), tk_bytes);
                v_topk_cached_V_ = V;
            } else {
                rt_->pdma_h2d_sync(v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes);
                rt_->run_chain(v_chain_buf_);
            }
        } else if (use_chain_io) {
            rt_->run_chain_io(v_chain_buf_, v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes, 0, nullptr, 0);
        } else {
            rt_->pdma_h2d_sync(v_ctrl_host_.data(), v_ctrl_dev_.address(), ctrl_bytes);
            rt_->run_chain(v_chain_buf_);
        }
    }
    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4MoeDirect::verify_block8(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                                   bool want_logits, std::vector<float>* logits_flat, std::array<int32_t, 8>* argmax_out,
                                   std::span<const int32_t> par, bool topk64, uint32_t t_valid) {
    std::vector<int32_t> am;
    verify_block(8, tokens, pos3d, par, want_logits, logits_flat, argmax_out ? &am : nullptr, topk64, t_valid);
    if (argmax_out && am.size() == 8) std::copy(am.begin(), am.end(), argmax_out->begin());
}

void Qwen4MoeDirect::verify_block16(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                                    std::span<const int32_t> par, bool want_logits,
                                    std::vector<float>* logits_flat, std::array<int32_t, 16>* argmax_out,
                                    bool topk64) {
    std::vector<int32_t> am;
    verify_block(16, tokens, pos3d, par, want_logits, logits_flat, argmax_out ? &am : nullptr, topk64, 16);
    if (argmax_out && am.size() == 16) std::copy(am.begin(), am.end(), argmax_out->begin());
}

void Qwen4MoeDirect::download_v_logits_row(uint32_t row, float* dst) {
    const uint64_t V = m_.cfg_.vocab;
    rt_->pdma_d2h_sync(v_logits_dev_.address() + uint64_t(row) * V * 4, dst, V * 4);
}

void Qwen4MoeDirect::download_v_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst) {
    const uint64_t V = m_.cfg_.vocab;
    rt_->pdma_d2h_sync(v_logits_dev_.address() + uint64_t(row) * V * 4, dst, V * 4);
    for (uint64_t i = 0; i < V; ++i) dst[i] *= lm_w_scale_host_[i] * row_xsc;
}

void Qwen4MoeDirect::download_v_topk64_all(uint32_t count, TopK64Part* out) {
    const uint32_t S = (v_topk_cached_V_ > 0) ? v_topk_cached_V_ : ((v_pending_V_ > 0) ? v_pending_V_ : 16u);
    const uint64_t pv_off = 0;
    const uint64_t pi_off = 256ull * 3ull * uint64_t(S) * 4ull;
    const uint64_t pm_off = pi_off + 256ull * 3ull * uint64_t(S) * 4ull;
    const uint64_t need_bytes = uint64_t(S) * (256ull + 256ull + 64ull) * 3ull * 4ull;
    if (v_topk_host_.size() < need_bytes) v_topk_host_.resize(v_topk_dev_.size());
    if (v_topk_cached_V_ == 0) {
        rt_->pdma_d2h_sync(v_topk_dev_.address(), v_topk_host_.data(), need_bytes);
    }
    const auto* pv = reinterpret_cast<const float*>(v_topk_host_.data() + pv_off);
    const auto* pi = reinterpret_cast<const int32_t*>(v_topk_host_.data() + pi_off);
    const auto* pm = reinterpret_cast<const float*>(v_topk_host_.data() + pm_off);
    for (uint32_t r = 0; r < count; ++r) {
        std::memcpy(out[r].val.data(), pv + size_t(r) * 768, 768 * sizeof(float));
        std::memcpy(out[r].idx.data(), pi + size_t(r) * 768, 768 * sizeof(int32_t));
        const float m0 = pm[(size_t(r) * 3 + 0) * 64 + 0];
        const float m1 = pm[(size_t(r) * 3 + 1) * 64 + 0];
        const float m2 = pm[(size_t(r) * 3 + 2) * 64 + 0];
        out[r].max_bound = std::max(m0, std::max(m1, m2));
        out[r].row_xsc   = pm[(size_t(r) * 3 + 0) * 64 + 1];
    }
}

void Qwen4MoeDirect::append_v_commit_plans(std::vector<DirectPlan*>& chain, uint32_t V, uint32_t /*slot*/,
                                           int side, int ssm_side, uint32_t /*acc*/,
                                           bool need_qsa_idx, bool need_compact) {
    const auto& c = m_.cfg_;
    const uint32_t HC_H = c.hc_hidden(), HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_, cap_blk = m_.blk_cap(cap);
    const uint64_t c_acc  = v_ctrl_dev_.address() + kVOffAcc;
    const uint64_t c_path = v_ctrl_dev_.address() + kVOffPath;
    const uint64_t c_pos0 = v_ctrl_dev_.address() + kVOffPos0;
    const uint64_t c_cos  = v_ctrl_dev_.address() + kVOffCos;
    const uint64_t c_sin  = v_ctrl_dev_.address() + kVOffSin;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

    // 1+2. Balanced 4-chunk PLE + 30-layer GDN fused conv + rank-acc SSM commit on Lane 1!
    // Chunk 0 (+PLE) pairs with DFlash2 ingest; chunks 1..3 pair with DFlash2 draft_layer[0..2],
    // freeing draft_layer[3..4] + head_p for zero-cost Lane-1 MTP KV-sync + Step-0 (m01 + m23)!
    const uint32_t n_gdn = m_.n_gdn_;
    const bool use_batch = gdn_commit_batch_ && (n_gdn == 30u);
    static constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kGdnChunks = {{
        {0u, 7u}, {7u, 15u}, {15u, 22u}, {22u, 30u},
    }};
    static constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kGdnBatchChunks = {{
        {0u, 6u}, {6u, 15u}, {15u, 21u}, {21u, 30u},
    }};
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    if (use_batch) {
        ranges.assign(kGdnBatchChunks.begin(), kGdnBatchChunks.end());
    } else if (n_gdn == 30u) {
        ranges.assign(kGdnChunks.begin(), kGdnChunks.end());
    } else {
        const uint32_t ch = std::max<uint32_t>(1u, (n_gdn + 3u) / 4u);
        for (uint32_t b = 0; b < n_gdn; b += ch) ranges.push_back({b, std::min(n_gdn, b + ch)});
    }
    const auto gdn_key = std::make_tuple(V, side, ssm_side);
    auto& gdn_ent = v_gdn_commit_plans_[gdn_key];
    auto& gdn_c = gdn_ent.plans;
    const uint64_t gdn_a0 = m_.gdn_ssm_[ssm_side][0].address();
    const uint64_t gdn_a1 = m_.gdn_conv_[side][0].address();
    const uint64_t gdn_a2 = (c.ple.enabled && m_.ple_.loaded()) ? m_.ple_conv_[side].address() : 0ull;
    if (gdn_c.size() != ranges.size()) {
        gdn_c.clear();
        gdn_c.reserve(ranges.size());
        for (size_t pi = 0; pi < ranges.size(); ++pi) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);  // Lane 1: concurrent TPC/MME overlap with Lane-2 DFlash2 ingest + draft!
            if (pi == 0 && c.ple.enabled && m_.ple_.loaded()) {
                const uint32_t SL = c.ple_conv_state_len();
                const DirectTpcTensor tp[] = {
                    vtt(m_.ple_conv_[side].address(), bf, {HC_H, SL}),
                    vtt(v_ple_gvn_.address(), bf, {HC_H, 16}),
                    vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                    vtt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
                };
                const int ptags[] = {0, -1, -1, -1, 1};
                v_add_tpc(*P, isa_.at("q4e_conv_path_commit_bf16_gaudi2"), tp, {}, {HC_H / 128, 1, 1, 1, 1},
                          0, 24, -1, 0, -1, 0xa, ptags);
            }
            const auto [b, e] = ranges[pi];
            if (use_batch) {
                constexpr uint32_t NL = 3u;
                const int32_t v_i32 = int32_t(V);
                for (uint32_t g0 = b; g0 < e; g0 += NL) {
                    const uint64_t kq_l   = v_gdn_kq_.address()   + uint64_t(g0) * HV * 32ull * DK * 4;
                    const uint64_t u_l    = v_gdn_u_.address()    + uint64_t(g0) * HV * 16ull * DV * 4;
                    const uint64_t meta_l = v_gdn_meta_.address() + uint64_t(g0) * HV * 576ull * 4;
                    const uint64_t raw_l  = v_gdn_raw_.address()  + uint64_t(g0) * 16ull * Cg * 2;
                    const int tb = 10 + int(g0) * 4;
                    const DirectTpcTensor t[] = {
                        vtt(m_.gdn_ssm_[ssm_side][g0].address(), f32, {DK, DV, HV, NL}),
                        vtt(kq_l, f32, {DK, 32u * HV * NL}),
                        vtt(u_l, f32, {DV, 16u * HV * NL}),
                        vtt(meta_l, f32, {576, HV, NL}),
                        vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                        vtt(m_.gdn_ssm_[1 - ssm_side][g0].address(), f32, {DK, DV, HV, NL}),
                        vtt(m_.gdn_conv_[side][g0].address(), bf, {Cg, KC - 1, NL}),
                        vtt(raw_l, bf, {Cg, 16, NL}),
                        vtt(m_.gdn_conv_[1 - side][g0].address(), bf, {Cg, KC - 1, NL}),
                    };
                    const int tags[] = {tb + 0, -1, -1, -1, -1, -1, tb + 1, tb + 2, -1, tb + 3};
                    // 3 layers x 32 heads = 96 heads across ALL 24 TPCs (exact 4 heads/TPC, 100% utilization!)
                    v_add_tpc(*P, isa_.at("q4m_gdn_commit_batch_f32_gaudi2"), t, vsrf(v_i32), {HV * NL, 1, 1, 1, 1},
                              0, 24, -1, 0, -1, 0xa, tags);
                }
            } else {
                for (uint32_t gi = b; gi < e; ++gi) {
                    const uint64_t kq_l   = v_gdn_kq_.address()   + uint64_t(gi) * HV * 32ull * DK * 4;
                    const uint64_t u_l    = v_gdn_u_.address()    + uint64_t(gi) * HV * 16ull * DV * 4;
                    const uint64_t meta_l = v_gdn_meta_.address() + uint64_t(gi) * HV * 576ull * 4;
                    const uint64_t raw_l  = v_gdn_raw_.address()  + uint64_t(gi) * 16ull * Cg * 2;
                    const int tb = 10 + int(gi) * 4;
                    const DirectTpcTensor t[] = {
                        vtt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                        vtt(kq_l, f32, {DK, 2 * V, HV}),
                        vtt(u_l, f32, {DV, V, HV}),
                        vtt(meta_l, f32, {576, HV}),
                        vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                        vtt(m_.gdn_ssm_[1 - ssm_side][gi].address(), f32, {DK, DV, HV}),
                        vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                        vtt(raw_l, bf, {Cg, 16}),
                        vtt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                    };
                    const int tags[] = {tb + 0, -1, -1, -1, -1, -1, tb + 1, tb + 2, -1, tb + 3};
                    v_add_tpc(*P, isa_.at("q4e_gdn_conv_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1}, 0, HV / 2,
                              -1, 0, -1, 0xa, tags);
                }
            }
            prepare_plan(*P, 1, V);
            gdn_c.push_back(std::move(P));
        }
        gdn_ent.last_addr0 = gdn_a0;
        gdn_ent.last_addr1 = gdn_a1;
        gdn_ent.last_addr2 = gdn_a2;
    }
    const bool gdn_dirty = (gdn_ent.last_addr0 != gdn_a0 || gdn_ent.last_addr1 != gdn_a1 || gdn_ent.last_addr2 != gdn_a2);
    for (size_t pi = 0; pi < ranges.size(); ++pi) {
        auto& P = *gdn_c[pi];
        if (gdn_dirty) {
            if (pi == 0 && c.ple.enabled && m_.ple_.loaded()) {
                P.patch_addr(0, m_.ple_conv_[side].address());
                P.patch_addr(1, m_.ple_conv_[1 - side].address());
            }
            const auto [b, e] = ranges[pi];
            const uint32_t step = use_batch ? 3u : 1u;
            for (uint32_t gi = b; gi < e; gi += step) {
                const int tb = 10 + int(gi) * 4;
                P.patch_addr(tb + 0, m_.gdn_ssm_[ssm_side][gi].address());
                P.patch_addr(tb + 1, m_.gdn_ssm_[1 - ssm_side][gi].address());
                P.patch_addr(tb + 2, m_.gdn_conv_[side][gi].address());
                P.patch_addr(tb + 3, m_.gdn_conv_[1 - side][gi].address());
            }
        }
        chain.push_back(&P);
    }
    gdn_ent.last_addr0 = gdn_a0;
    gdn_ent.last_addr1 = gdn_a1;
    gdn_ent.last_addr2 = gdn_a2;

    // 3+4. Tree KV + qkv_idx + taps + hc_last compaction + QSA indexer commit (fused Lane-1 plans!)
    if (need_compact) {
        if (m_.dflash2_active() && m_.mtp_active()) {
            if (!v_taps_hc_compact_plan_) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                P->set_lane(1);
                const DirectTpcTensor tt[] = {vtt(v_taps_dev_.address(), bf, {5 * c.hidden, 16}), vtt(c_acc, i32, {1}), vtt(c_path, i32, {16})};
                const DirectTpcTensor th[] = {vtt(v_hc_last_.address(),  bf, {HC_H, 16}),         vtt(c_acc, i32, {1}), vtt(c_path, i32, {16})};
                v_add_tpc(*P, isa_.at("q4e_taps_compact_bf16_gaudi2"), tt, {}, {(5 * c.hidden) / 128, 1, 1, 1, 1}, 0, 13, -1, 0, -1, 0xa, {}, 0, 0);
                v_add_tpc(*P, isa_.at("q4e_taps_compact_bf16_gaudi2"), th, {}, {HC_H / 128,           1, 1, 1, 1}, 0, 11, -1, 0, -1, 0xa, {}, 0, 13);
                prepare_plan(*P, 1, V);
                v_taps_hc_compact_plan_ = std::move(P);
            }
            chain.push_back(v_taps_hc_compact_plan_.get());
        } else {
            if (m_.dflash2_active()) {
                if (!v_taps_compact_plan_) {
                    auto P = std::make_unique<DirectPlan>(*rt_);
                    P->set_lane(1);
                    const DirectTpcTensor t[] = {vtt(v_taps_dev_.address(), bf, {5 * c.hidden, 16}), vtt(c_acc, i32, {1}), vtt(c_path, i32, {16})};
                    v_add_tpc(*P, isa_.at("q4e_taps_compact_bf16_gaudi2"), t, {}, {(5 * c.hidden) / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    prepare_plan(*P, 1, V);
                    v_taps_compact_plan_ = std::move(P);
                }
                chain.push_back(v_taps_compact_plan_.get());
            }
            if (m_.mtp_active()) {
                if (!v_hc_compact_plan_) {
                    auto P = std::make_unique<DirectPlan>(*rt_);
                    P->set_lane(1);
                    const DirectTpcTensor t[] = {vtt(v_hc_last_.address(), bf, {HC_H, 16}), vtt(c_acc, i32, {1}), vtt(c_path, i32, {16})};
                    v_add_tpc(*P, isa_.at("q4e_taps_compact_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    prepare_plan(*P, 1, V);
                    v_hc_compact_plan_ = std::move(P);
                }
                chain.push_back(v_hc_compact_plan_.get());
            }
        }
    }

    if (need_compact && need_qsa_idx) {
        const auto kq_key = std::make_pair(cap, side);
        const uint64_t kv0_k = m_.k_cache_[0].address();
        const uint64_t kv0_v = m_.v_cache_[0].address();
        const uint64_t ic_a0 = m_.idx_tail_k_[side][0].address();
        const uint64_t ic_a1 = m_.idx_blk_k_[0].address();
        auto it_kq = v_kv_qsa_commit_plans_.find(kq_key);
        if (it_kq == v_kv_qsa_commit_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
                const uint64_t qkv_l = v_qsa_qkv_idx_.address() + uint64_t(qi) * 16ull * (QKV_W + IDX_W) * 2;
                const DirectTpcTensor t[] = {
                    vtt(m_.k_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(m_.v_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(qkv_l, bf, {QKV_W + IDX_W, 16}),
                    vtt(c_pos0, i32, {1}), vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                };
                const int tags[] = {int(qi * 2), int(qi * 2 + 1), -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_kv_compact_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, KV,
                                -1, 0, 0, 0xa, tags, 0, {}, qi * KV);
            }
            const uint32_t kv_sigs = m_.n_qsa_ * KV;
            const int ic_tag_base = int(m_.n_qsa_ * 2);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_l = v_qsa_qkv_idx_.address() + uint64_t(qi) * 16ull * (QKV_W + IDX_W) * 2;
                const int tb = ic_tag_base + int(qi * 5);
                const DirectTpcTensor t[] = {
                    vtt(qkv_l, bf, {QKV_W + IDX_W, 16}),
                    vtt(weight_addr(LwV(L, "attn.idx_kn")), bf, {ID}),
                    vtt(c_cos, f32, {32, 16}), vtt(c_sin, f32, {32, 16}),
                    vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                    vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                    vtt(c_pos0, i32, {1}), vtt(c_acc, i32, {1}),
                    vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                    vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                    vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                };
                const int tags[] = {-1, -1, -1, -1, tb + 0, tb + 1, -1, -1, tb + 2, tb + 3, tb + 4};
                P->add_tpc_grid(isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), t, vsrf(c.eps), {1, 1, 1, 1, 1},
                                0, 1, 0, kv_sigs, -1, 0xa, tags, 0, {}, qi);
            }
            prepare_plan(*P, 1, V);
            it_kq = v_kv_qsa_commit_plans_.emplace(kq_key, VPlanCached{std::move(P), kv0_k, kv0_v, ic_a0, ic_a1}).first;
        }
        {
            auto& P = *it_kq->second.plan;
            if (it_kq->second.last_addr0 != kv0_k || it_kq->second.last_addr1 != kv0_v ||
                it_kq->second.last_addr2 != ic_a0 || it_kq->second.last_addr3 != ic_a1) {
                const int ic_tag_base = int(m_.n_qsa_ * 2);
                for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
                    P.patch_addr(int(qi * 2),     m_.k_cache_[qi].address());
                    P.patch_addr(int(qi * 2 + 1), m_.v_cache_[qi].address());
                    const int tb = ic_tag_base + int(qi * 5);
                    P.patch_addr(tb + 0, m_.idx_tail_k_[side][qi].address());
                    P.patch_addr(tb + 1, m_.idx_tail_cs_[side][qi].address());
                    P.patch_addr(tb + 2, m_.idx_blk_k_[qi].address());
                    P.patch_addr(tb + 3, m_.idx_tail_k_[1 - side][qi].address());
                    P.patch_addr(tb + 4, m_.idx_tail_cs_[1 - side][qi].address());
                }
                it_kq->second.last_addr0 = kv0_k;
                it_kq->second.last_addr1 = kv0_v;
                it_kq->second.last_addr2 = ic_a0;
                it_kq->second.last_addr3 = ic_a1;
            }
            chain.push_back(&P);
        }
    } else if (need_compact) {
        const uint64_t kv0_k = m_.k_cache_[0].address();
        const uint64_t kv0_v = m_.v_cache_[0].address();
        auto it_cp = v_qsa_compact_plans_.find(cap);
        if (it_cp == v_qsa_compact_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
                const uint64_t qkv_l = v_qsa_qkv_idx_.address() + uint64_t(qi) * 16ull * (QKV_W + IDX_W) * 2;
                const DirectTpcTensor t[] = {
                    vtt(m_.k_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(m_.v_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(qkv_l, bf, {QKV_W + IDX_W, 16}),
                    vtt(c_pos0, i32, {1}), vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                };
                const int tags[] = {int(qi * 2), int(qi * 2 + 1), -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_kv_compact_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, KV,
                                -1, 0, -1, 0xa, tags, 0, {}, qi * KV);
            }
            prepare_plan(*P, 1, V);
            it_cp = v_qsa_compact_plans_.emplace(cap, VPlanCached{std::move(P), kv0_k, kv0_v, 0, 0}).first;
        }
        {
            auto& P = *it_cp->second.plan;
            if (it_cp->second.last_addr0 != kv0_k || it_cp->second.last_addr1 != kv0_v) {
                for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
                    P.patch_addr(int(qi * 2),     m_.k_cache_[qi].address());
                    P.patch_addr(int(qi * 2 + 1), m_.v_cache_[qi].address());
                }
                it_cp->second.last_addr0 = kv0_k;
                it_cp->second.last_addr1 = kv0_v;
            }
            chain.push_back(&P);
        }
    } else if (need_qsa_idx) {
        const auto ic_key = std::make_pair(cap, side);
        const uint64_t ic_a0 = m_.idx_tail_k_[side][0].address();
        const uint64_t ic_a1 = m_.idx_blk_k_[0].address();
        const uint64_t ic_a2 = m_.idx_tail_cs_[side][0].address();
        auto it_ic = v_qsa_idx_commit_plans_.find(ic_key);
        if (it_ic == v_qsa_idx_commit_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_l = v_qsa_qkv_idx_.address() + uint64_t(qi) * 16ull * (QKV_W + IDX_W) * 2;
                const int tb = int(qi * 5);
                const DirectTpcTensor t[] = {
                    vtt(qkv_l, bf, {QKV_W + IDX_W, 16}),
                    vtt(weight_addr(LwV(L, "attn.idx_kn")), bf, {ID}),
                    vtt(c_cos, f32, {32, 16}), vtt(c_sin, f32, {32, 16}),
                    vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                    vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                    vtt(c_pos0, i32, {1}), vtt(c_acc, i32, {1}),
                    vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                    vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                    vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                };
                const int tags[] = {-1, -1, -1, -1, tb + 0, tb + 1, -1, -1, tb + 2, tb + 3, tb + 4};
                P->add_tpc_grid(isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), t, vsrf(c.eps), {1, 1, 1, 1, 1},
                                0, 1, -1, 0, -1, 0xa, tags, 0, {}, qi);
            }
            prepare_plan(*P, 1, V);
            it_ic = v_qsa_idx_commit_plans_.emplace(ic_key, VPlanCached{std::move(P), ic_a0, ic_a1, ic_a2, 0}).first;
        }
        {
            auto& P = *it_ic->second.plan;
            if (it_ic->second.last_addr0 != ic_a0 || it_ic->second.last_addr1 != ic_a1 || it_ic->second.last_addr2 != ic_a2) {
                for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
                    const int tb = int(qi * 5);
                    P.patch_addr(tb + 0, m_.idx_tail_k_[side][qi].address());
                    P.patch_addr(tb + 1, m_.idx_tail_cs_[side][qi].address());
                    P.patch_addr(tb + 2, m_.idx_blk_k_[qi].address());
                    P.patch_addr(tb + 3, m_.idx_tail_k_[1 - side][qi].address());
                    P.patch_addr(tb + 4, m_.idx_tail_cs_[1 - side][qi].address());
                }
                it_ic->second.last_addr0 = ic_a0;
                it_ic->second.last_addr1 = ic_a1;
                it_ic->second.last_addr2 = ic_a2;
            }
            chain.push_back(&P);
        }
    }
}

void Qwen4MoeDirect::commit_verify(uint32_t acc, std::span<const int32_t> path,
                                   std::span<const int32_t> accepted_tokens, CommitNextDraft* next_draft) {
    if (!v_pending_) throw std::logic_error("q4m_verify: commit_verify without pending verify");
    const uint32_t V = v_pending_V_;
    if (acc == 0 || acc > V) throw std::invalid_argument("q4m_verify: bad acc");

    std::array<int32_t, 16> p_arr{};
    bool need_compact = false;
    for (uint32_t k = 0; k < acc; ++k) {
        p_arr[k] = path.empty() ? int32_t(k) : path[k];
        if (p_arr[k] != int32_t(k)) need_compact = true;
    }
    const int32_t acc_i32 = int32_t(acc);
    std::memcpy(v_ctrl_host_.data() + kVOffAcc,  &acc_i32,     4);
    std::memcpy(v_ctrl_host_.data() + kVOffPath, p_arr.data(), 16 * 4);
    if (need_compact) {
        // Compact cos/sin [32, 16] rows along path[0..acc-1] so q4e_qsa_idx_commit gets exact tree positions!
        auto* cos_p = reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffCos);
        auto* sin_p = reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffSin);
        for (uint32_t k = 0; k < acc; ++k) {
            const uint32_t src = uint32_t(p_arr[k]);
            if (src != k) {
                std::memcpy(cos_p + k * 32, cos_p + src * 32, 32 * sizeof(float));
                std::memcpy(sin_p + k * 32, sin_p + src * 32, 32 * sizeof(float));
            }
        }
    }
    const DirectRuntime::PdmaH2D v_ctrl_h2d{
        v_ctrl_host_.data() + kVOffAcc,
        v_ctrl_dev_.address() + kVOffAcc,
        uint32_t((need_compact ? kVOffPle : kVOffCos) - kVOffAcc),
    };

    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;
    std::vector<DirectPlan*> chain;
    chain.reserve(16);
    append_v_commit_plans(chain, V, slot, side, ssm_side, acc, true, need_compact);

    auto make_ing_ord = [](DirectPlan* a_tpc, bool ing_f8) {
        const size_t n_a = a_tpc->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + 6);
        if (ing_f8) {
            ord.push_back(0x8000u | 0u);
            ord.push_back(0x8000u | 1u);
            const size_t mid = std::min<size_t>(std::max<size_t>(1u, n_a / 2u), n_a);
            for (size_t k = 0; k < mid; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 2u);
            ord.push_back(0x8000u | 3u);
            for (size_t k = mid; k < n_a; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 4u);
        } else {
            ord.push_back(0x8000u | 0u);
            const size_t mid = std::min<size_t>(std::max<size_t>(1u, n_a / 2u), n_a);
            for (size_t k = 0; k < mid; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 1u);
            ord.push_back(0x8000u | 2u);
            for (size_t k = mid; k < n_a; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 3u);
        }
        return ord;
    };
    auto interleave_tpc_mme = [](DirectPlan* a_tpc, DirectPlan* b_mme, size_t b_lead) {
        const size_t n_a = a_tpc->stage_count();
        const size_t n_b = b_mme->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + n_b);
        const size_t lead = std::min(b_lead, n_b);
        for (size_t k = 0; k < lead; ++k) ord.push_back(uint16_t(0x8000u | k));
        const size_t rem_b = n_b - lead;
        if (rem_b == 0) {
            for (size_t k = 0; k < n_a; ++k) ord.push_back(uint16_t(k));
            return ord;
        }
        size_t ai = 0;
        for (size_t bi = 0; bi < rem_b; ++bi) {
            const size_t target_a = std::min(n_a, ((bi + 1u) * n_a + rem_b - 1u) / rem_b);
            while (ai < target_a) ord.push_back(uint16_t(ai++));
            ord.push_back(uint16_t(0x8000u | (lead + bi)));
        }
        while (ai < n_a) ord.push_back(uint16_t(ai++));
        return ord;
    };

    // Optional Lane-1 + Lane-2 overlapped DFlash2 OR MTP Step-0 drafting inside commit_verify!
    bool ingested = false;
    bool commit_ran = false;
    if (next_draft) {
        next_draft->done = false;
        next_draft->mtp_done = false;
        next_draft->mtp_kv_done = false;
        next_draft->mtp_kv_prefix_done = false;
    }

    // Fast path A: Lane-2 overlapped MTP kv_only(0..acc-2) + Step 0(acc-1) with Lane-1 commit_verify (-0.54 ms/rd FREE!)
    if (next_draft && next_draft->want_mtp_step0 && !next_draft->out &&
        rt_->chain_enabled() && !chain.empty() && mtp_ready_ && acc <= 9u && accepted_tokens.size() >= acc) {
        std::array<int32_t, 16> mtp_next{};
        for (uint32_t i = 0; i + 1u < acc; ++i) mtp_next[i] = accepted_tokens[i + 1u];
        mtp_next[acc - 1u] = next_draft->next_anchor;
        DirectPlan* mtp_kv_p = nullptr;
        std::vector<DirectPlan*> mtp_t1_ps;
        int side_after = m_.mtp_side_;
        std::vector<DirectRuntime::PdmaH2D> h2d_xfers;
        h2d_xfers.reserve(8);
        h2d_xfers.push_back(v_ctrl_h2d);
        if (prepare_mtp_wave_plans(acc, std::span<const int32_t>(mtp_next.data(), acc), v_orig_pos_,
                                   next_draft->mtp_topk64, mtp_kv_p, mtp_t1_ps, side_after, 2u, 2u, &h2d_xfers) &&
            !mtp_t1_ps.empty()) {
            const size_t n_gdn = v_gdn_commit_plans_.at(std::make_tuple(V, side, ssm_side)).plans.size();
            const uint32_t cap = m_.cap_;
            DirectPlan* th_p   = (need_compact && m_.dflash2_active() && m_.mtp_active() && v_taps_hc_compact_plan_)
                                     ? v_taps_hc_compact_plan_.get()
                                     : nullptr;
            DirectPlan* taps_p = (!th_p && need_compact && v_taps_compact_plan_) ? v_taps_compact_plan_.get() : nullptr;
            DirectPlan* hc_p   = (!th_p && need_compact && v_hc_compact_plan_)   ? v_hc_compact_plan_.get()   : nullptr;
            DirectPlan* kq_p   = nullptr;
            if (need_compact) {
                auto it_kq = v_kv_qsa_commit_plans_.find(std::make_pair(cap, side));
                if (it_kq != v_kv_qsa_commit_plans_.end()) kq_p = it_kq->second.plan.get();
            } else {
                auto it_qs = v_qsa_idx_commit_plans_.find(std::make_pair(cap, side));
                if (it_qs != v_qsa_idx_commit_plans_.end()) kq_p = it_qs->second.plan.get();
            }

            // Optional DFlash2 context ingest overlapped on a trailing Lane-2 wave after MTP finishes!
            bool df2_ing_f8 = false;
            DirectPlan* df2_ing_p = nullptr;
            if (m_.dflash2_active()) {
                df2_ing_p = m_.dflash2_->prepare_ingest_wave_plan(v_taps_dev_.address(), acc, v_orig_pos_, df2_ing_f8, &h2d_xfers);
            }

            std::vector<DirectPlan*> l1_plans;
            l1_plans.reserve(n_gdn + 1u);
            for (size_t gi = 0; gi < n_gdn; ++gi) l1_plans.push_back(chain[gi]);
            if (kq_p) l1_plans.push_back(kq_p);

            std::vector<DirectPlan*> l2_plans;
            l2_plans.reserve(1u + mtp_t1_ps.size() + (df2_ing_p ? 1u : 0u));
            if (mtp_kv_p) l2_plans.push_back(mtp_kv_p);
            for (DirectPlan* p : mtp_t1_ps) l2_plans.push_back(p);
            const size_t df2_wave_idx = l2_plans.size();
            if (df2_ing_p) l2_plans.push_back(df2_ing_p);

            std::vector<DirectWave> waves;
            waves.reserve(std::max(l1_plans.size(), l2_plans.size()) + 2u);
            if (th_p) {
                waves.push_back({th_p, nullptr, {}});
            } else {
                if (hc_p)   waves.push_back({hc_p,   nullptr, {}});
                if (taps_p) waves.push_back({taps_p, nullptr, {}});
            }
            const size_t nw = std::max(l1_plans.size(), l2_plans.size());
            for (size_t wi = 0; wi < nw; ++wi) {
                DirectPlan* l1 = (wi < l1_plans.size()) ? l1_plans[wi] : nullptr;
                DirectPlan* l2 = (wi < l2_plans.size()) ? l2_plans[wi] : nullptr;
                if (l1 && l2) {
                    auto ord = (df2_ing_p && wi == df2_wave_idx)
                                   ? make_ing_ord(l1, df2_ing_f8)
                                   : interleave_tpc_mme(l1, l2, 2u);
                    waves.push_back({l1, l2, std::move(ord)});
                } else if (l1) {
                    waves.push_back({l1, nullptr, {}});
                } else if (l2) {
                    waves.push_back({l2, nullptr, {}});
                }
            }

            std::vector<DirectRuntime::PdmaD2H> d2h_xfers;
            d2h_xfers.reserve(2);
            append_mtp_step0_d2h(next_draft->mtp_topk64, d2h_xfers);
            rt_->run_waves_io(waves, h2d_xfers, d2h_xfers);
            m_.mtp_side_ = side_after;
            m_.mtp_pos_  = v_orig_pos_ + acc;
            next_draft->mtp_pred = read_mtp_step0_result(next_draft->mtp_topk64, next_draft->mtp_tk_out, true);
            next_draft->mtp_done = true;
            commit_ran = true;
            if (df2_ing_p) {
                m_.dflash2_->advance_ctx_pos(v_orig_pos_ + acc);
            } else if (m_.dflash2_active()) {
                m_.dflash2_->ingest_context(v_taps_dev_.address(), acc, v_orig_pos_);
            }
            ingested = true;
        }
    }

    if (!commit_ran && rt_->chain_enabled() && !chain.empty() && m_.dflash2_active()) {
        const size_t n_gdn = v_gdn_commit_plans_.at(std::make_tuple(V, side, ssm_side)).plans.size();
        DirectPlan* th_p   = (need_compact && m_.dflash2_active() && m_.mtp_active() && v_taps_hc_compact_plan_)
                                 ? v_taps_hc_compact_plan_.get()
                                 : nullptr;
        DirectPlan* taps_p = (!th_p && need_compact && v_taps_compact_plan_) ? v_taps_compact_plan_.get() : nullptr;
        DirectPlan* hc_p   = (!th_p && need_compact && v_hc_compact_plan_)   ? v_hc_compact_plan_.get()   : nullptr;
        const uint32_t cap = m_.cap_;
        DirectPlan* kq_p   = nullptr;
        if (need_compact) {
            auto it_kq = v_kv_qsa_commit_plans_.find(std::make_pair(cap, side));
            if (it_kq != v_kv_qsa_commit_plans_.end()) kq_p = it_kq->second.plan.get();
        } else {
            auto it_qs = v_qsa_idx_commit_plans_.find(std::make_pair(cap, side));
            if (it_qs != v_qsa_idx_commit_plans_.end()) kq_p = it_qs->second.plan.get();
        }

        if (next_draft && next_draft->out) {
            bool df2_ing_f8 = false;
            uint32_t df2_p1_nodes = 16;
            std::vector<DirectPlan*> d_plans;
            std::vector<DirectRuntime::PdmaH2D> h2d_xfers;
            std::vector<DirectRuntime::PdmaD2H> d2h_xfers;
            h2d_xfers.reserve(10);
            d2h_xfers.reserve(2);
            h2d_xfers.push_back(v_ctrl_h2d);
            if (m_.dflash2_->prepare_ingest_and_draft16_waves(
                    v_taps_dev_.address(), acc, v_orig_pos_, next_draft->next_anchor,
                    next_draft->temp, next_draft->rand_u_64, df2_ing_f8, df2_p1_nodes, d_plans, &h2d_xfers, &d2h_xfers) &&
                d_plans.size() >= 3u) {
                const size_t n_dl = d_plans.size() - 3u;
                // Optional zero-cost Lane-1 MTP KV-only sync (full acc, prefix acc-1, OR full Step-0!) overlapped with DFlash2!
                const bool ovl_mtp_t1 = !(std::getenv("G2E_Q4M_COMMIT_OVL") && std::string(std::getenv("G2E_Q4M_COMMIT_OVL")) == "0");
                DirectPlan* mtp_kv_p = nullptr;
                std::vector<DirectPlan*> mtp_t1_ps;
                int mtp_side_after = m_.mtp_side_;
                bool mtp_did_prefix_only = false;
                if (mtp_ready_ && acc <= 9u && accepted_tokens.size() >= acc) {
                    if (next_draft->also_mtp_step0) {
                        std::array<int32_t, 16> mtp_next{};
                        for (uint32_t i = 0; i + 1u < acc; ++i) mtp_next[i] = accepted_tokens[i + 1u];
                        mtp_next[acc - 1u] = next_draft->next_anchor;
                        const uint32_t t1_lane = ovl_mtp_t1 ? 1u : 2u;
                        if (!prepare_mtp_wave_plans(acc, std::span<const int32_t>(mtp_next.data(), acc), v_orig_pos_,
                                                    next_draft->mtp_topk64, mtp_kv_p, mtp_t1_ps, mtp_side_after, 1u, t1_lane, &h2d_xfers)) {
                            mtp_kv_p = nullptr;
                            mtp_t1_ps.clear();
                        }
                    } else if (next_draft->also_mtp_kv_prefix) {
                        if (acc > 1u && acc - 1u <= 8u) {
                            std::array<int32_t, 8> mtp_next{};
                            for (uint32_t i = 0; i + 1u < acc; ++i) mtp_next[i] = accepted_tokens[i + 1u];
                            mtp_kv_p = prepare_mtp_kv_only_wave_plan(acc - 1u, std::span<const int32_t>(mtp_next.data(), acc - 1u),
                                                                     v_orig_pos_, 1u, mtp_side_after, &h2d_xfers);
                            mtp_did_prefix_only = (mtp_kv_p != nullptr);
                        } else if (acc == 1u) {
                            mtp_did_prefix_only = true;
                        }
                    } else if (next_draft->also_mtp_kv && acc <= 8u) {
                        std::array<int32_t, 8> mtp_next{};
                        for (uint32_t i = 0; i + 1u < acc; ++i) mtp_next[i] = accepted_tokens[i + 1u];
                        mtp_next[acc - 1u] = next_draft->next_anchor;
                        mtp_kv_p = prepare_mtp_kv_only_wave_plan(acc, std::span<const int32_t>(mtp_next.data(), acc),
                                                                 v_orig_pos_, 1u, mtp_side_after, &h2d_xfers);
                    }
                }
                const bool need_hc_early = (hc_p != nullptr) && (mtp_kv_p != nullptr || !mtp_t1_ps.empty());
                const bool can_ovl_t1 = ovl_mtp_t1 && !mtp_t1_ps.empty();

                auto make_head_m23_ord = [](DirectPlan* a_m23, DirectPlan* b_head) {
                    const size_t na = a_m23->stage_count();
                    const size_t nb = b_head->stage_count();
                    std::vector<uint16_t> ord;
                    ord.reserve(na + nb);
                    const size_t b_pre = std::min<size_t>(3u, nb);
                    for (size_t k = 0; k < b_pre; ++k) ord.push_back(uint16_t(0x8000u | k));
                    const size_t a_pre = (na >= 2u) ? (na - 2u) : na;
                    for (size_t k = 0; k < a_pre; ++k) ord.push_back(uint16_t(k));
                    if (b_pre < nb) ord.push_back(uint16_t(0x8000u | b_pre));
                    if (a_pre < na) ord.push_back(uint16_t(a_pre));
                    for (size_t k = b_pre + 1u; k < nb; ++k) ord.push_back(uint16_t(0x8000u | k));
                    for (size_t k = a_pre + 1u; k < na; ++k) ord.push_back(uint16_t(k));
                    return ord;
                };

                std::vector<DirectWave> waves;
                waves.reserve(d_plans.size() + mtp_t1_ps.size() + 5u);
                if (th_p) {
                    waves.push_back({th_p, nullptr, {}});
                } else {
                    if (taps_p) waves.push_back({taps_p, nullptr, {}});
                    if (need_hc_early) waves.push_back({hc_p, nullptr, {}});
                }
                waves.push_back({chain[0], d_plans[0], make_ing_ord(chain[0], df2_ing_f8)});

                if (kq_p) {
                    waves.push_back({kq_p, d_plans[1], interleave_tpc_mme(kq_p, d_plans[1], 1u)});
                } else {
                    waves.push_back({d_plans[1], nullptr, {}});
                }

                size_t gdn_i = 1u;
                bool mtp_kv_sched = (mtp_kv_p == nullptr);
                size_t mtp_t1_i = 0u;
                const size_t mtp_t1_pre = can_ovl_t1 ? (mtp_t1_ps.size() - 1u) : 0u;
                for (size_t L = 0; L < n_dl; ++L) {
                    DirectPlan* dl_p = d_plans[2u + L];
                    if (gdn_i < n_gdn) {
                        DirectPlan* gp = chain[gdn_i++];
                        waves.push_back({gp, dl_p, interleave_tpc_mme(gp, dl_p, 2u)});
                    } else if (!mtp_kv_sched) {
                        waves.push_back({mtp_kv_p, dl_p, interleave_tpc_mme(mtp_kv_p, dl_p, 2u)});
                        mtp_kv_sched = true;
                    } else if (mtp_t1_i < mtp_t1_pre) {
                        DirectPlan* mp = mtp_t1_ps[mtp_t1_i++];
                        waves.push_back({mp, dl_p, interleave_tpc_mme(mp, dl_p, 2u)});
                    } else {
                        waves.push_back({dl_p, nullptr, {}});
                    }
                }

                DirectPlan* head_p = d_plans.back();
                if (can_ovl_t1 && mtp_kv_sched && mtp_t1_i == mtp_t1_pre && mtp_t1_i < mtp_t1_ps.size()) {
                    DirectPlan* m23_p = mtp_t1_ps[mtp_t1_i++];
                    waves.push_back({m23_p, head_p, make_head_m23_ord(m23_p, head_p)});
                } else if (can_ovl_t1 && mtp_kv_sched && mtp_t1_i < mtp_t1_pre) {
                    DirectPlan* mp = mtp_t1_ps[mtp_t1_i++];
                    waves.push_back({mp, head_p, interleave_tpc_mme(mp, head_p, 2u)});
                } else if (!mtp_kv_sched) {
                    waves.push_back({mtp_kv_p, head_p, interleave_tpc_mme(mtp_kv_p, head_p, 2u)});
                    mtp_kv_sched = true;
                } else {
                    waves.push_back({head_p, nullptr, {}});
                }
                while (gdn_i < n_gdn) waves.push_back({chain[gdn_i++], nullptr, {}});
                if (hc_p && !need_hc_early) waves.push_back({hc_p, nullptr, {}});
                if (!mtp_kv_sched) waves.push_back({mtp_kv_p, nullptr, {}});
                while (mtp_t1_i < mtp_t1_ps.size()) waves.push_back({mtp_t1_ps[mtp_t1_i++], nullptr, {}});

                if (!mtp_t1_ps.empty()) append_mtp_step0_d2h(next_draft->mtp_topk64, d2h_xfers);
                rt_->run_waves_io(waves, h2d_xfers, d2h_xfers);
                if (!mtp_t1_ps.empty()) {
                    m_.mtp_side_ = mtp_side_after;
                    m_.mtp_pos_  = v_orig_pos_ + acc;
                    next_draft->mtp_pred = read_mtp_step0_result(next_draft->mtp_topk64, next_draft->mtp_tk_out, true);
                    next_draft->mtp_done = true;
                } else if (mtp_did_prefix_only) {
                    if (mtp_kv_p) {
                        m_.mtp_side_ = mtp_side_after;
                        m_.mtp_pos_  = v_orig_pos_ + acc - 1u;
                    }
                    next_draft->mtp_kv_prefix_done = true;
                } else if (mtp_kv_p) {
                    m_.mtp_side_ = mtp_side_after;
                    m_.mtp_pos_  = v_orig_pos_ + acc;
                    next_draft->mtp_kv_done = true;
                }
                m_.dflash2_->finalize_overlapped_draft16(v_orig_pos_ + acc, next_draft->next_anchor,
                                                         next_draft->temp, next_draft->rand_u_64,
                                                         df2_p1_nodes, *next_draft->out, true);
                next_draft->done = true;
                ingested = true;
            }
        }
        if (!ingested) {
            bool ing_f8 = false;
            std::vector<DirectRuntime::PdmaH2D> h2d_xfers{v_ctrl_h2d};
            DirectPlan* ing_p = m_.dflash2_->prepare_ingest_wave_plan(v_taps_dev_.address(), acc, v_orig_pos_, ing_f8, &h2d_xfers);
            if (ing_p) {
                std::vector<DirectWave> waves;
                waves.reserve(chain.size() + 2u);
                DirectPlan* pre_taps = th_p ? th_p : taps_p;
                if (pre_taps) waves.push_back({pre_taps, nullptr, {}});
                waves.push_back({chain[0], ing_p, make_ing_ord(chain[0], ing_f8)});
                for (size_t ci = 1; ci < chain.size(); ++ci) {
                    if (chain[ci] != pre_taps) waves.push_back({chain[ci], nullptr, {}});
                }
                rt_->run_waves_io(waves, h2d_xfers, {});
                m_.dflash2_->advance_ctx_pos(v_orig_pos_ + acc);
                ingested = true;
            }
        }
    }
    if (!ingested) {
        rt_->run_chain_io(chain, v_ctrl_h2d.src, v_ctrl_h2d.dst, v_ctrl_h2d.bytes, 0, nullptr, 0);
        if (m_.dflash2_active()) {
            m_.dflash2_->ingest_context(v_taps_dev_.address(), acc, v_orig_pos_);
        }
    }

    // Advance CPU-side PLE context in O(1) (0 RAM touch vs old dummy lookup touching 19 GiB Host RAM!)
    m_.ple_ctx_ = v_orig_ple_ctx_;
    if (accepted_tokens.size() >= 2) {
        m_.ple_ctx_[0] = int64_t(accepted_tokens[accepted_tokens.size() - 2]);
        m_.ple_ctx_[1] = int64_t(accepted_tokens[accepted_tokens.size() - 1]);
    } else if (accepted_tokens.size() == 1) {
        m_.ple_ctx_[0] = m_.ple_ctx_[1];
        m_.ple_ctx_[1] = int64_t(accepted_tokens[0]);
    }
    m_.pos_ = v_orig_pos_ + acc;
    m_.state_side_ = 1 - side;
    m_.ssm_side_   = 1 - ssm_side;
    v_pending_ = false;
}

void Qwen4MoeDirect::profile_verify(uint32_t V) {
    if (!verify_ready(V)) return;
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;

    // Seed real distinct tokens so routing/expert deduplication reflects actual multi-token decode!
    {
        static const int32_t kSeed[16] = {
            151644, 872, 198, 3838, 374, 279, 2268, 315,
            220, 16, 17, 18, 489, 220, 19, 30
        };
        std::vector<int32_t> toks(kSeed, kSeed + V);
        std::vector<std::array<int32_t, 3>> p3(V);
        const int32_t p0 = int32_t(m_.pos_);
        for (uint32_t i = 0; i < V; ++i) p3[i] = {p0 + int32_t(i), p0 + int32_t(i), p0 + int32_t(i)};
        std::vector<int32_t> dummy_am;
        verify_block(V, toks, p3, {}, false, nullptr, &dummy_am, false, V);
        v_pending_ = false;
    }

    auto bench = [&](const char* name, DirectPlan& p, int mult) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::fprintf(stderr, "[q4m_v%u_prof] %-18s %7.1f us (x%2d = %5.2f ms)\n", V, name, us, mult, us * mult * 1e-3);
    };
    bench("embed", get_v_embed_plan(V), 1);
    if (c.ple.enabled) bench("ple", get_v_ple_plan(V, slot, side), 1);
    bench("gdn_layer", get_v_gdn_plan(V, V, slot, 0, side, ssm_side), int(m_.n_gdn_));
    std::vector<DirectPlan*> qa;
    append_v_qsa_attn_plans(qa, V, slot, 3, side, 256, 0);
    if (!qa.empty()) bench("qsa_attn_S256", *qa[0], int(m_.n_qsa_));
    bench("qsa_moe", get_v_qsa_moe_plan(V, V, 3), int(m_.n_qsa_));
    bench("head_argmax", get_v_head_plan(V, 1), 1);
    bench("head_topk64", get_v_head_plan(V, 2), 1);

    // Chained 40L Verify end-to-end timing (real host+hardware chain!)
    {
        std::vector<DirectPlan*> chain;
        chain.reserve(60);
        chain.push_back(&get_v_embed_plan(V));
        for (uint32_t L = 0; L < c.layers; ++L) {
            if (c.ple.enabled && L == c.ple.layer_idx) chain.push_back(&get_v_ple_plan(V, slot, side));
            if (!c.is_qsa[L]) {
                chain.push_back(&get_v_gdn_plan(V, V, slot, L, side, ssm_side));
            } else {
                append_v_qsa_attn_plans(chain, V, slot, L, side, 256, 0);
                chain.push_back(&get_v_qsa_moe_plan(V, V, L));
            }
        }
        chain.push_back(&get_v_head_plan(V, 1));
        rt_->run_chain(chain);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) rt_->run_chain(chain);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        std::fprintf(stderr, "[q4m_v%u_prof] FULL 40L run_chain %6.2f ms\n", V, ms);
        if (V == 4u) {
            for (uint32_t tv : {2u, 3u}) {
                std::vector<DirectPlan*> tc;
                tc.reserve(60);
                tc.push_back(&get_v_embed_plan(V));
                for (uint32_t L = 0; L < c.layers; ++L) {
                    if (c.ple.enabled && L == c.ple.layer_idx) tc.push_back(&get_v_ple_plan(V, slot, side));
                    if (!c.is_qsa[L]) tc.push_back(&get_v_gdn_plan(V, tv, slot, L, side, ssm_side));
                    else { append_v_qsa_attn_plans(tc, V, slot, L, side, 256, 0); tc.push_back(&get_v_qsa_moe_plan(V, tv, L)); }
                }
                tc.push_back(&get_v_head_plan(V, 1));
                rt_->run_chain(tc);
                const auto tt0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) rt_->run_chain(tc);
                const double tms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count() / 5.0;
                std::fprintf(stderr, "[q4m_v4_prof] FULL 40L tv=%u       %6.2f ms\n", tv, tms);
            }
        }
    }

    if (std::getenv("G2E_Q4M_PROF_MOE")) {
        // Routed-MoE schedule sweep at this V: for the real routing of a few layers, rebuild the per-TPC task
        // queues (u_m4) on the host with different LPT policies and time up/dn alone (8 chained launches each).
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts, J = c.topk;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
        auto time8 = [&](uint64_t isa, std::span<const DirectTpcTensor> t) {
            DirectPlan P(*rt_);
            int prev = -1;
            uint32_t cnt = 0;
            for (int k = 0; k < 8; ++k) {
                const int sig = (k + 1 < 8) ? k : -1;
                cnt = v_add_tpc(P, isa, t, {}, {24, 1, 1, 1, 1}, 0, 24, prev, cnt, sig);
                prev = sig;
            }
            P.prepare();
            P.run();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 10; ++r) P.run();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 80.0;
        };
        struct Item { int u, k0, cnt; };
        // cost units (old calibration): whole expert by token count, and per half (gs=2)
        auto wcost = [](int n) { return n == 1 ? 30 : n == 2 ? 36 : n == 3 ? 48 : 62; };
        if (std::string(std::getenv("G2E_Q4M_PROF_MOE")) == "2") {
            // Synthetic: every TPC gets k identical tasks (cnt tokens, gs groups), all experts distinct.
            const uint32_t L = 3;
            auto WL = [&](const char* part) { return weight_addr(LwV(L, part)); };
            std::vector<int32_t> ue(kMaxU + 1, -1), ut(kMaxM * kMaxU, 0);
            for (int u = 0; u < int(kMaxU); ++u) {
                ue[u] = (u * 37) % 256;
                for (int m = 0; m < int(kMaxM); ++m) ut[u * kMaxM + m] = (m % int(V)) | ((u % 8) << 8);
            }
            ue[kMaxU] = int(kMaxU);
            rt_->pdma_h2d_sync(ue.data(), v_.u_exp, ue.size() * 4);
            rt_->pdma_h2d_sync(ut.data(), v_.u_tok, ut.size() * 4);
            const DirectTpcTensor tup[] = {
                vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL("w13.q"), f8, {2 * F, H, E}), vtt(WL("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
            };
            const DirectTpcTensor tdn[] = {
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL("w2.q"), f8, {H, F, E}), vtt(WL("w2.s"), f32, {(H / 128) * (F / 128), E}),
                vtt(v_.mlp_ys, bf, {H, J, V}),
            };
            struct Cfg { int cnt, gs; std::vector<int> ks; };
            const Cfg cfgs[] = {{1, 4, {0, 1, 2, 3, 4, 5}}, {1, 2, {1, 2, 3, 4, 6, 8}}, {2, 4, {1, 2, 3}}, {2, 2, {1, 2, 4}}, {4, 4, {1, 2, 3}}};
            for (const auto& cf : cfgs) {
                for (int k : cf.ks) {
                    std::vector<int32_t> m4(33 * 24, 0);
                    int u = 0;
                    for (int q = 0; q < k; ++q)
                        for (int t = 0; t < 24; ++t) {
                            const int g0 = (cf.gs == 2) ? ((u & 1) << 1) : 0;
                            m4[t * 33 + q] = ((u % int(kMaxU)) << 6) | (0 << 2) | (cf.cnt - 1) | (g0 << 13) | ((cf.gs - 1) << 16);
                            ++u;
                        }
                    for (int t = 0; t < 24; ++t) m4[t * 33 + 32] = k;
                    rt_->pdma_h2d_sync(m4.data(), v_.u_m4, m4.size() * 4);
                    const double us_up = time8(isa_.at("q4m_moe_up_f8b128_m12_gaudi2"), tup);
                    const double us_dn = time8(isa_.at("q4m_moe_dn_f8b128_m12_gaudi2"), tdn);
                    const double qpt = k * cf.gs;  // quarters per TPC
                    std::fprintf(stderr, "[q4m_syn] cnt %d gs %d k %d (q/TPC %4.1f) | up %6.2f us (%5.1f GB/s/TPC) | dn %6.2f us (%5.1f GB/s/TPC)\n",
                                 cf.cnt, cf.gs, k, qpt, us_up, qpt * 0.5 * 1048.576 / us_up, us_dn, qpt * 0.25 * 1048.576 / us_dn);
                }
            }
            return;
        }
        auto hcost = [](int n) { return n == 1 ? 16 : n == 2 ? 22 : n == 3 ? 30 : 48; };
        for (uint32_t L : {3u, 15u, 27u, 39u}) {
            get_v_qsa_moe_plan(V, V, L).run();
            std::vector<int32_t> ue(kMaxU + 1, 0), um4(33 * 24, 0);
            rt_->pdma_d2h_sync(v_.u_exp, ue.data(), (kMaxU + 1) * 4);
            rt_->pdma_d2h_sync(v_.u_m4, um4.data(), 33 * 24 * 4);
            const std::vector<int32_t> dev_m4 = um4;
            std::vector<Item> items;
            std::set<int> seen;
            for (int tpc = 0; tpc < 24; ++tpc)
                for (int q = 0; q < um4[tpc * 33 + 32]; ++q) {
                    const int code = um4[tpc * 33 + q];
                    const int key = code & 0x1fff;
                    if (seen.insert(key).second) items.push_back({(code >> 6) & 127, (code >> 2) & 15, (code & 3) + 1});
                }
            std::sort(items.begin(), items.end(), [&](const Item& x, const Item& y) { return wcost(x.cnt) > wcost(y.cnt); });
            int tot = 0;
            for (const auto& it : items) tot += wcost(it.cnt);
            auto WL = [&](const char* part) { return weight_addr(LwV(L, part)); };
            const DirectTpcTensor tup[] = {
                vtt(v_.xq_f8, f8, {H, V}), vtt(v_.xq_sc, f32, {64, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL("w13.q"), f8, {2 * F, H, E}), vtt(WL("w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
            };
            const DirectTpcTensor tdn[] = {
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, V}), vtt(v_.mlp_act_sc, f32, {F / 128, J, V}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL("w2.q"), f8, {H, F, E}), vtt(WL("w2.s"), f32, {(H / 128) * (F / 128), E}),
                vtt(v_.mlp_ys, bf, {H, J, V}),
            };
            const uint64_t isa_up = isa_.at("q4m_moe_up_f8b128_m12_gaudi2"), isa_dn = isa_.at("q4m_moe_dn_f8b128_m12_gaudi2");
            std::fprintf(stderr, "[q4m_v%u_moe] L%u U=%d items=%zu sumcost=%d avg=%.1f\n", V, L, ue[kMaxU], items.size(), tot, tot / 24.0);
            // policy: slack < 0 -> device plan; slack >= 1000 -> never split; else split an item into halves when
            // placing it whole would exceed avg + slack; "all halves" = slack -1000 (always split).
            for (int slack : {-1, 100000, 8, 4, 0, -1000}) {
                std::vector<int32_t> m4(33 * 24, 0);
                int qmax = 0, cmax = 0;
                if (slack == -1) {
                    m4 = dev_m4;
                } else {
                    std::vector<int> load(24, 0), qc(24, 0);
                    const int target = (tot + 23) / 24 + slack;
                    auto argmin = [&](int skip) { int b = -1; for (int t = 0; t < 24; ++t) if (t != skip && (b < 0 || load[t] < load[b])) b = t; return b; };
                    auto push = [&](int t, const Item& it, int g0, int gs, int cost) {
                        m4[t * 33 + qc[t]++] = (it.u << 6) | (it.k0 << 2) | (it.cnt - 1) | (g0 << 13) | ((gs - 1) << 16);
                        load[t] += cost;
                    };
                    for (const auto& it : items) {
                        const int b = argmin(-1);
                        if (slack == -1000 || (slack < 1000 && load[b] + wcost(it.cnt) > target)) {
                            push(b, it, 0, 2, hcost(it.cnt));
                            push(argmin(b), it, 2, 2, hcost(it.cnt));
                        } else {
                            push(b, it, 0, 4, wcost(it.cnt));
                        }
                    }
                    for (int t = 0; t < 24; ++t) { m4[t * 33 + 32] = qc[t]; cmax = std::max(cmax, load[t]); }
                }
                for (int t = 0; t < 24; ++t) {
                    int qs = 0;
                    for (int q = 0; q < m4[t * 33 + 32]; ++q) qs += ((m4[t * 33 + q] >> 16) & 7) + 1;
                    qmax = std::max(qmax, qs);
                }
                rt_->pdma_h2d_sync(m4.data(), v_.u_m4, m4.size() * 4);
                const double us_up = time8(isa_up, tup), us_dn = time8(isa_dn, tdn);
                std::fprintf(stderr, "[q4m_v%u_moe]   %-9s qmax %2d cmax %3d | up %6.2f dn %6.2f sum %6.2f us\n", V,
                             slack == -1 ? "device" : slack >= 1000 ? "whole" : slack == -1000 ? "halves" : ("wf+" + std::to_string(slack)).c_str(),
                             qmax, cmax, us_up, us_dn, us_up + us_dn);
            }
        }
    }
    if (V != 8) return;

    // Fine-grained chained V=8 sub-op profiler (8x inner ops inside ONE DirectPlan -> zero QMAN/host sync noise!)
    get_v_qsa_moe_plan(8, 8, 3).run();
    std::vector<int32_t> u_exp_h(kMaxU + 1, 0), u_m1_h(kMaxU + 1, 0), u_m4_h(33 * 24, 0);
    rt_->pdma_d2h_sync(v_.u_exp, u_exp_h.data(), (kMaxU + 1) * 4);
    rt_->pdma_d2h_sync(v_.u_m1,  u_m1_h.data(),  (kMaxU + 1) * 4);
    rt_->pdma_d2h_sync(v_.u_m4,  u_m4_h.data(),  33 * 24 * 4);
    const int32_t U_cnt = u_exp_h[kMaxU];
    const int32_t UC_cnt = u_m1_h[kMaxU];
    int n_m1 = 0, n_m2 = 0, n_m4 = 0, max_nt = 0;
    for (int c = 0; c < 24; ++c) {
        const int nt = u_m4_h[c * 33 + 32];
        max_nt = std::max(max_nt, nt);
        for (int q = 0; q < nt; ++q) {
            const int cnt = (u_m4_h[c * 33 + q] & 3) + 1;
            if (cnt >= 3) ++n_m4;
            else if (cnt == 2) ++n_m2;
            else ++n_m1;
        }
    }
    std::fprintf(stderr, "[q4m_v8_sub] L3 MoE queue: U=%d unique experts, UC=%d chunks (tasks: m4=%d m2=%d m1=%d, max_tpc_q=%d)\n",
                 U_cnt, UC_cnt, n_m4, n_m2, n_m1, max_nt);

    auto WL = [&](uint32_t L, const char* part) { return weight_addr(LwV(L, part)); };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t F = c.moe_inter, E = c.experts, J = c.topk;
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (c.indexer_heads + 1) * c.indexer_dim;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = vsrf(c.eps);
    const uint64_t c_par = v_ctrl_dev_.address() + kVOffPar;
    const uint64_t qkv_c_0 = v_.gdn_qkv_c;
    const uint64_t raw_0   = v_gdn_raw_.address();
    const uint64_t ba_0    = v_.gdn_ba;
    const uint64_t kq_0    = v_gdn_kq_.address();
    const uint64_t u_0     = v_gdn_u_.address();
    const uint64_t meta_0  = v_gdn_meta_.address();
    const uint64_t qkv_q0  = v_qsa_qkv_idx_.address();

    auto sub8 = [&](const char* name, auto&& add_one, int mult, double bytes_mb = 0.0) {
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
        if (bytes_mb > 0.0) {
            std::fprintf(stderr, "[q4m_v8_sub] %-24s %6.2f us (x%2d = %5.2f ms) | %6.1f GB/s\n",
                         name, us, mult, us * mult * 1e-3, (bytes_mb * 1e6) / (us * 1e3));
        } else {
            std::fprintf(stderr, "[q4m_v8_sub] %-24s %6.2f us (x%2d = %5.2f ms)\n",
                         name, us, mult, us * mult * 1e-3);
        }
    };

    sub8("mme:v8_hc_down_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_hc_down_f8");
        P.add_mme(m, v_.xq_f8, fp8_q_addr("L0.ahc.down"), v_.hc_d0, 0, ws, wt, sig);
        return m.signal_count;
    }, 81);
    if (!hc2_v_ && isa_.count("q4m_hc_fused_v_gaudi2") && mk_sync_ != 0 && has_hc_up_f8_t("L0.ahc.up")) {
        for (uint32_t Vt : {4u, 8u}) {
            const std::string tag = "tpc:v" + std::to_string(Vt) + "_hc_fused_1stg";
            sub8(tag.c_str(), [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
                struct { int32_t with_inj; int32_t write_bf16; } hcp{1, 1};
                const DirectTpcTensor thf[] = {
                    vtt(v_.xq_f8, f8, {HC_H, Vt}), vtt(v_.xq_sc, f32, {64, Vt}),
                    vtt(fp8_q_addr("L0.ahc.down"), f8, {HC_H, R}), vtt(fp8_snat_addr("L0.ahc.down"), f32, {R}),
                    vtt(v_.hn, bf, {HC_H, Vt}), vtt(WL(0, "ahc.inj"), bf, {HC_H, c.hc_count}),
                    vtt(hc_up_f8_t_addr("L0.ahc.up"), f8, {256, 2, H / 128, R}),
                    vtt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
                    vtt(v_.hc_d1, bf, {R, Vt}), vtt(mk_sync_, i32, {64, 128}),
                    vtt(v_.inj_raw, bf, {128, Vt}), vtt(v_.x_in, bf, {H, Vt}),
                    vtt(v_.xq_f8, f8, {H, Vt}), vtt(v_.xq_sc, f32, {64, Vt}),
                };
                return v_add_tpc(P, isa_.at("q4m_hc_fused_v_gaudi2"), thf, vsrf(hcp),
                                 {24u, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
            }, 81);
        }
    }
    if (isa_.count("q4m_hc_down_v16_f8_gaudi2")) {
        sub8("tpc:v8_hc_down_v16_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor td[] = {
                vtt(v_.xq_f8, f8, {HC_H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(fp8_q_addr("L0.ahc.down"), f8, {HC_H, R}), vtt(fp8_snat_addr("L0.ahc.down"), f32, {R}),
                vtt(v_.hc_d1, bf, {R, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_hc_down_v16_f8_gaudi2"), td, {}, {24u, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 81);
    }
    if (mme_.count("v8_hc_up")) {
        sub8("mme:v8_hc_up(bf16)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const auto& m = mme_.at("v8_hc_up");
            P.add_mme(m, v_.hc_d1, WL(0, "ahc.up"), v_.hc_u, 0, ws, wt, sig);
            return m.signal_count;
        }, 81);
    }
    if (isa_.count("q4e_hc_mix_q8_bf16_gaudi2")) {
        sub8("tpc:v8_hc_mix_q8_bf16", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const int32_t wbf = 1;
            const DirectTpcTensor tm[] = {
                vtt(v_.hn, bf, {HC_H, 8}), vtt(v_.hc_u, bf, {HC_H, 8}),
                vtt(v_.x_in, bf, {H, 8}), vtt(v_.xq_f8, f8, {H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            };
            return v_add_tpc(P, isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), tm, vsrf(wbf), {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
        }, 81);
    }
    sub8("tpc:v8_hc_inj_mt", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor ti[] = {vtt(v_.hn, bf, {HC_H, 8}), vtt(WL(0, "ahc.inj"), bf, {HC_H, c.hc_count}), vtt(v_.inj_raw, bf, {128, 8})};
        return v_add_tpc(P, isa_.at("q4m_hc_inj_mt_bf16_gaudi2"), ti, {}, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 80);
    if (isa_.count("q4m_hc_silu_up_mix_q8_v4_gaudi2") && mk_sync_ != 0 && has_hc_up_f8_t("L0.ahc.up")) {
        sub8("tpc:v4_hc_silu_up_mix", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const int32_t wbf = 1;
            const DirectTpcTensor tu[] = {
                vtt(v_.hc_d0, bf, {R, 4}), vtt(v_.xq_sc, f32, {64, 4}),
                vtt(fp8_sint_addr("L0.ahc.down"), f32, {R}),
                vtt(v_.hc_d1, f8, {R, 4}), vtt(v_.hc_d1_sc, f32, {64, 4}),
                vtt(hc_up_f8_t_addr("L0.ahc.up"), f8, {256, 2, H / 128, R}),
                vtt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
                vtt(v_.hn, bf, {HC_H, 4}), vtt(mk_sync_, i32, {64, 128}),
                vtt(v_.x_in, bf, {H, 4}), vtt(v_.xq_f8, f8, {H, 4}), vtt(v_.xq_sc, f32, {64, 4}),
            };
            return v_add_tpc(P, isa_.at("q4m_hc_silu_up_mix_q8_v4_gaudi2"), tu, vsrf(wbf),
                             {16u, 1, 1, 1, 1}, 0, 16, ws, wt, sig, 0xa, {}, 0, 0);
        }, 80);
    }
    sub8("tpc:v8_hc_silu_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor td[] = {
            vtt(v_.hc_d0, bf, {R, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            vtt(fp8_sint_addr("L0.ahc.down"), f32, {R}),
            vtt(v_.hc_d1, f8, {R, 8}), vtt(v_.xq_sc, f32, {64, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), td, {}, {(R == 256u) ? 8u : 2u, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 81);
    sub8("mme:v8_hc_up_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_hc_up_f8");
        P.add_mme(m, v_.hc_d1, fp8_q_addr("L0.ahc.up"), v_.hc_u, 0, ws, wt, sig);
        return m.signal_count;
    }, 81);
    sub8("tpc:v8_hc_mix_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t wbf = 1;
        const DirectTpcTensor tm[] = {
            vtt(v_.hn, bf, {HC_H, 8}), vtt(v_.hc_u, bf, {HC_H, 8}),
            vtt(v_.xq_sc, f32, {64, 8}), vtt(fp8_snat_bf16_addr("L0.ahc.up"), bf, {HC_H}),
            vtt(v_.x_in, bf, {H, 8}), vtt(v_.xq_f8, f8, {H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), tm, vsrf(wbf), {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 81);
    sub8("mme:v8_gdn_qkvz_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_gdn_qkvz_f8");
        P.add_mme(m, v_.xq_f8, fp8_q_addr("L0.gdn.qkvz"), v_.gdn_qkvz, 0, ws, wt, sig);
        return m.signal_count;
    }, 30);
    sub8("tpc:v8_gdn_ba", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {vtt(v_.x_in, bf, {H, 8}), vtt(WL(0, "gdn.ba"), bf, {H, 2 * HV}), vtt(ba_0, bf, {2 * HV * 8})};
        return v_add_tpc(P, isa_.at("q4m_gdn_ba_v16_bf16_gaudi2"), t, {}, {4, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 30);
    sub8("tpc:v8_gdn_conv+prep_24", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor tcp[] = {
            vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            vtt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Cg + HV * DV}),
            vtt(m_.gdn_conv_[side][0].address(), bf, {Cg, KC - 1}), vtt(WL(0, "gdn.conv"), bf, {Cg, KC}),
            vtt(ba_0, bf, {2 * HV, 8}), vtt(WL(0, "gdn.neg_a"), f32, {HV}), vtt(WL(0, "gdn.dt_bias"), f32, {HV}),
            vtt(c_par, i32, {8}), vtt(raw_0, bf, {Cg, 8}), vtt(kq_0, f32, {DK, 16, HV}), vtt(meta_0, f32, {576, HV}),
        };
        const DirectTpcTensor tcv[] = {
            vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            vtt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Cg + HV * DV}),
            vtt(m_.gdn_conv_[side][0].address(), bf, {Cg, KC - 1}), vtt(WL(0, "gdn.conv"), bf, {Cg, KC}),
            vtt(c_par, i32, {8}), vtt(qkv_c_0, bf, {Cg, 8}), vtt(raw_0, bf, {Cg, 8}),
        };
        const uint32_t c1 = v_add_tpc(P, isa_.at("q4m_gdn_conv_prep_v16_f8s_gaudi2"), tcp, {}, {16, 1, 1, 1, 1}, 0, 16, ws, wt, sig, 0xa, {}, 0, 0);
        const uint32_t c2 = v_add_tpc(P, isa_.at("q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2"), tcv, {}, {32, 1, 1, 1, 1}, 0, 8, ws, wt, sig, 0xa, {}, 32, 16);
        return c1 + c2;
    }, 30);
    sub8("mme:v8_gdn_skq", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_gdn_skq");
        P.add_mme(m, kq_0, m_.gdn_ssm_[ssm_side][0].address(), v_.gdn_pr, 0, ws, wt, sig);
        return m.signal_count;
    }, 30);
    sub8("tpc:v8_gdn_solve_f8s", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            vtt(v_.gdn_pr, f32, {DV, 16, HV}), vtt(qkv_c_0, bf, {Cg, 8}),
            vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            vtt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Cg + HV * DV}), vtt(meta_0, f32, {576, HV}),
            vtt(WL(0, "gdn.norm"), bf, {DV}), vtt(c_par, i32, {8}),
            vtt(u_0, f32, {DV, 8, HV}), vtt(v_.attn_gated, bf, {HV * DV, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, seps, {HV, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
    }, 30);
    if (gdn_bal_v_) {
        sub8("tpc:v8_gdn_solve_raw(64)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(v_.gdn_pr, f32, {DV, 16, HV}), vtt(qkv_c_0, bf, {Cg, 8}),
                vtt(meta_0, f32, {576, HV}), vtt(c_par, i32, {8}),
                vtt(u_0, f32, {DV, 8, HV}), vtt(v_.attn_gated, f32, {HV * DV, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_gdn_chunk16_solve_raw_gaudi2"), t, {}, {2 * HV, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 30);
        sub8("tpc:v8_gdn_norm_sig_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            struct { float eps; int32_t mode; } gp{c.eps, 1};
            const DirectTpcTensor t[] = {
                vtt(v_.attn_gated, f32, {HV * DV, 8}), vtt(v_.attn_gated, bf, {DV, 3, 8}),
                vtt(v_.gdn_qkvz, bf, {Cg + HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(fp8_sint_addr("L0.gdn.qkvz"), f32, {Cg + HV * DV}), vtt(WL(0, "gdn.norm"), bf, {DV}),
                vtt(v_.xq_f8, f8, {HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_gdn_norm_sig_q8_f8s_gaudi2"), t, vsrf(gp), {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
        }, 30);
    }
    sub8("tpc:v8_row_quant(4096)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {vtt(v_.attn_gated, bf, {HV * DV, 8}), vtt(v_.xq_f8, f8, {HV * DV, 8}), vtt(v_.xq_sc, f32, {64, 8})};
        return v_add_tpc(P, isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 30);
    {
        const int32_t acc4 = 4;
        const int32_t path4[16] = {0, 1, 2, 3};
        std::memcpy(v_ctrl_host_.data() + kVOffAcc, &acc4, 4);
        std::memcpy(v_ctrl_host_.data() + kVOffPath, path4, 16 * 4);
        rt_->pdma_h2d_sync(v_ctrl_host_.data() + kVOffAcc, v_ctrl_dev_.address() + kVOffAcc, kVOffCos - kVOffAcc);
        const uint64_t c_acc  = v_ctrl_dev_.address() + kVOffAcc;
        const uint64_t c_path = v_ctrl_dev_.address() + kVOffPath;
        sub8("tpc:v8_gdn_commit16(16T)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(m_.gdn_ssm_[ssm_side][0].address(), f32, {DK, DV, HV}),
                vtt(kq_0, f32, {DK, 16, HV}),
                vtt(u_0, f32, {DV, 8, HV}),
                vtt(meta_0, f32, {576, HV}),
                vtt(c_acc, i32, {1}), vtt(c_path, i32, {16}),
                vtt(m_.gdn_ssm_[1 - ssm_side][0].address(), f32, {DK, DV, HV}),
                vtt(m_.gdn_conv_[side][0].address(), bf, {Cg, KC - 1}),
                vtt(raw_0, bf, {Cg, 16}),
                vtt(m_.gdn_conv_[1 - side][0].address(), bf, {Cg, KC - 1}),
            };
            return v_add_tpc(P, isa_.at("q4e_gdn_conv_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                             0, HV / 2, ws, wt, sig);
        }, 30);
    }
    sub8("mme:v8_out_4096_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_out_4096_f8");
        P.add_mme(m, v_.xq_f8, fp8_q_addr("L0.gdn.out"), v_.y_out, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    sub8("tpc:v8_hc_inj_norm_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            vtt(v_.h0, bf, {HC_H, 8}), vtt(v_.y_out, bf, {H, 8}),
            vtt(v_.xq_sc, f32, {64, 8}), vtt(fp8_sint_addr("L0.gdn.out"), f32, {H}),
            vtt(v_.inj_raw, bf, {128, 8}), vtt(WL(0, "mhc.norm"), bf, {HC_H}),
            vtt(v_.h1, bf, {HC_H, 8}), vtt(v_.hn, bf, {HC_H, 8}),
            vtt(v_.xq_f8, f8, {HC_H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 40);
    sub8("mme:v8_mlp_gsh_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_mlp_gsh_f8");
        P.add_mme(m, v_.xq_f8, fp8_q_addr("L3.mlp.gate_sh"), v_.mlp_gsh, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    sub8("tpc:v8_route256", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t u8 = 1;
        const DirectTpcTensor t[] = {
            vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, 8}), vtt(fp8_sint_addr("L3.mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
            vtt(v_.xq_sc, f32, {64, 8}), vtt(v_.mlp_idx, i32, {J, 8}), vtt(v_.mlp_rw, f32, {J, 8}),
        };
        return v_add_tpc(P, isa_.at("q4m_route256_gaudi2"), t, vsrf(u8), {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 40);
    sub8("tpc:v8_moe_plan256", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const int32_t pm = (moe_fused_mode_ == 5) ? 5 : ((moe_fused_mode_ > 0) ? 4 : plan_mode_);
        const DirectTpcTensor t[] = {
            vtt(v_.mlp_idx, i32, {J, 8}), vtt(v_.u_exp, i32, {kMaxU + 1}),
            vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
            vtt(v_.u_m1, i32, {kMaxU + 1}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_m4, i32, {33, 24}),
        };
        return v_add_tpc(P, isa_.at("q4m_moe_plan256_gaudi2"), t, vsrf(pm), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
    }, 40);
    if (isa_.count("q4m_route_plan256_v16_gaudi2")) {
        sub8("tpc:v8_route_plan256", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const int32_t pm = plan_mode_;
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_gsh, bf, {E + 2 * c.shared_inter, 8}), vtt(fp8_sint_addr("L3.mlp.gate_sh"), f32, {E + 2 * c.shared_inter}),
                vtt(v_.xq_sc, f32, {64, 8}), vtt(v_.mlp_idx, i32, {64, 3}), vtt(v_.mlp_rw, f32, {J, 8}),
                vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
                vtt(v_.u_m1, i32, {kMaxU + 1}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_m4, i32, {33, 24}),
            };
            return v_add_tpc(P, isa_.at("q4m_route_plan256_v16_gaudi2"), t, vsrf(pm), {1, 1, 1, 1, 1}, 0, 1, ws, wt, sig);
        }, 40);
    }
    if (!fused_rp_) {
        // Restore legacy moe_plan256 queue before benchmarking moe_up/dn when fused_rp is disabled
        get_v_qsa_moe_plan(8, 8, 3).run();
    }
    sub8("mme:v8_mlp_shdn(bf16)", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_mlp_shdn");
        P.add_mme(m, v_.mlp_sh_act, WL(3, "mlp.sh_dn"), v_.mlp_sh_dn, 0, ws, wt, sig);
        return m.signal_count;
    }, 40);
    const double up_mb = double(UC_cnt) * double(2 * F) * double(H) * 1e-6;
    const double dn_mb = double(UC_cnt) * double(H) * double(F) * 1e-6;
    if (moe_fused_mode_ != 5) {
        sub8("tpc:v8_moe_up_v8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(v_.xq_f8, f8, {H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL(3, "w13.q"), f8, {2 * F, H, E}), vtt(WL(3, "w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, 8}), vtt(v_.mlp_act_sc, f32, {F / 128, J, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_moe_up_f8b128_m12_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 40, up_mb);
        sub8("tpc:v8_moe_dn_v8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_act_f8, f8, {256, F / 128, J, 8}), vtt(v_.mlp_act_sc, f32, {F / 128, J, 8}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_m2, i32, {kMaxU + 1}), vtt(v_.u_exp, i32, {kMaxU + 1}),
                vtt(v_.u_tok, i32, {kMaxM, kMaxU}), vtt(v_.u_slot, i32, {kMaxM, kMaxU}),
                vtt(WL(3, "w2.q"), f8, {H, F, E}), vtt(WL(3, "w2.s"), f32, {(H / 128) * (F / 128), E}),
                vtt(v_.mlp_ys, bf, {H, J, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_moe_dn_f8b128_m12_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 40, dn_mb);
    }
    if (isa_.count("q4m_moe_fused4_f8b128_gaudi2") && moe_fused_mode_ == 5) {
        sub8("tpc:v8_moe_fused4_v8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(v_.xq_f8, f8, {H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
                vtt(WL(3, "w13.q"), f8, {2 * F, H, E}), vtt(WL(3, "w13.s"), f32, {((2 * F) / 128) * (H / 128), E}),
                vtt(WL(3, "w2.q"), f8, {H, F, E}), vtt(WL(3, "w2.s"), f32, {(H / 128) * (F / 128), E}),
                vtt(v_.mlp_act_f8, f8, {256, 4, 24}),
                vtt(v_.mlp_act_f8 + 32768ull, f32, {64, 4, 24}),
                vtt(mk_sync_, i32, {64, 24}),
                vtt(v_.mlp_ys_part, f32, {H, 4, J, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_moe_fused4_f8b128_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 40, up_mb + dn_mb);
        sub8("tpc:v8_moe_comb_p4_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            struct { float eps; int32_t tap_idx; } cp{c.eps, -1};
            const DirectTpcTensor t[] = {
                vtt(v_.mlp_ys_part, f32, {H, 4, J, 8}), vtt(v_.mlp_rw, f32, {J, 8}),
                vtt(v_.mlp_sh_dn, bf, {H, 8}), vtt(v_.mlp_sh_gate, bf, {1, 8}),
                vtt(v_.h1, bf, {HC_H, 8}), vtt(v_.inj_raw, bf, {128, 8}),
                vtt(WL(4, "ahc.norm"), bf, {HC_H}),
                vtt(v_.h0, bf, {HC_H, 8}), vtt(v_.hn, bf, {HC_H, 8}),
                vtt(v_.xq_f8, f8, {HC_H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(v_.h0, bf, {5 * H, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_moe_combine_p4_hc_norm_q8_gaudi2"), t, vsrf(cp), {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
        }, 40);
    } else if (isa_.count("q4m_moe_fused_f8b128_gaudi2") && moe_fused_mode_ > 0) {
        sub8("tpc:v8_moe_fused_v8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            const DirectTpcTensor t[] = {
                vtt(v_.xq_f8, f8, {H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(v_.u_m4, i32, {33, 24}), vtt(v_.u_exp, i32, {kMaxU + 1}), vtt(v_.u_tok, i32, {kMaxM, kMaxU}),
                vtt(WL(3, "w13.q"), f8, {2 * F, H, E}), vtt(WL(3, "w13.s"), f32, {(2 * F) / 128, H / 128, E}),
                vtt(WL(3, "w2.q"), f8, {H, F, E}), vtt(WL(3, "w2.s"), f32, {H / 128, F / 128, E}),
                vtt(v_.mlp_act_f8, i32, {64, F / 128, 4, 24}),
                vtt(v_.mlp_ys, bf, {H, J, 8}),
            };
            return v_add_tpc(P, isa_.at("q4m_moe_fused_f8b128_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 40, up_mb + dn_mb);
    }
    sub8("tpc:v8_moe_comb_hc_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            vtt(v_.mlp_ys, bf, {H, J, 8}), vtt(v_.mlp_rw, f32, {J, 8}),
            vtt(v_.mlp_sh_dn, bf, {H, 8}), vtt(v_.mlp_sh_gate, bf, {1, 8}),
            vtt(v_.h1, bf, {HC_H, 8}), vtt(v_.inj_raw, bf, {128, 8}),
            vtt(WL(4, "ahc.norm"), bf, {HC_H}),
            vtt(v_.h0, bf, {HC_H, 8}), vtt(v_.hn, bf, {HC_H, 8}),
            vtt(v_.xq_f8, f8, {HC_H, 8}), vtt(v_.xq_sc, f32, {64, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), t, seps, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 40);
    sub8("mme:v8_qsa_qkv_idx_f8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const auto& m = mme_.at("v8_qsa_qkv_idx_f8");
        P.add_mme(m, v_.xq_f8, fp8_q_addr("L3.attn.qkv_idx"), qkv_q0, 0, ws, wt, sig);
        return m.signal_count;
    }, 10);
    sub8("tpc:v8_qsa_qkv_prep", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            vtt(qkv_q0, bf, {QKV_W + IDX_W, 8}), vtt(WL(3, "attn.q_norm"), bf, {D}), vtt(WL(3, "attn.k_norm"), bf, {D}),
            vtt(v_ctrl_dev_.address() + kVOffCos, f32, {32, 8}), vtt(v_ctrl_dev_.address() + kVOffSin, f32, {32, 8}),
            vtt(v_.qsa_q, bf, {D, NH, 8}), vtt(v_.qsa_gate, bf, {NH * D, 8}),
            vtt(v_.qsa_k_new, bf, {D, 8, KV}), vtt(v_.qsa_v_new, bf, {D, 8, KV}),
        };
        return v_add_tpc(P, isa_.at("attn_qkv_prep_bf16_gaudi2"), t, seps, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 10);
    if (isa_.count("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2")) {
        sub8("tpc:v8_qsa_prep_f8s", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
            struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
            const DirectTpcTensor t[] = {
                vtt(qkv_q0, bf, {QKV_W + IDX_W, 8}), vtt(v_.xq_sc, f32, {64, 8}),
                vtt(fp8_sint_addr("L3.attn.qkv_idx"), f32, {QKV_W + IDX_W}),
                vtt(WL(3, "attn.q_norm"), bf, {D}), vtt(WL(3, "attn.k_norm"), bf, {D}),
                vtt(v_ctrl_dev_.address() + kVOffCos, f32, {32, 8}), vtt(v_ctrl_dev_.address() + kVOffSin, f32, {32, 8}),
                vtt(v_ctrl_dev_.address() + kVOffRows, i32, {8}),
                vtt(v_.attn_gated, bf, {D, (NH / KV) * 8, KV}), vtt(v_.qsa_gate, bf, {NH * D, 8}),
                vtt(m_.k_cache_[0].address(), bf, {D, m_.cap_, KV}), vtt(m_.v_cache_[0].address(), bf, {D, m_.cap_, KV}),
                vtt(v_.qsa_k_new, bf, {D, 8, KV}), vtt(v_.qsa_v_new, bf, {D, 8, KV}),
            };
            return v_add_tpc(P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), t, vsrf(qp_prm),
                             {((NH / 2) + 1) * 8, 1, 1, 1, 1}, 0, 24, ws, wt, sig);
        }, 10);
    }
    sub8("tpc:v8_qsa_gate_q8", [&](DirectPlan& P, int ws, uint32_t wt, int sig) {
        const DirectTpcTensor t[] = {
            vtt(v_.qsa_pv, bf, {D, (NH / KV) * 8, KV}), vtt(v_.qsa_gate, bf, {NH * D, 8}),
            vtt(v_.xq_f8, f8, {NH * D, 8}), vtt(v_.xq_sc, f32, {64, 8}),
        };
        return v_add_tpc(P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {8, 1, 1, 1, 1}, 0, 8, ws, wt, sig);
    }, 10);
}

void Qwen4MoeDirect::diag_verify_drift(std::span<const int32_t> tokens) {
    if (!verify_ready(4) || !verify_ready(8)) return;
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    const uint32_t HC_H = c.hc_hidden();
    auto bf16_to_f32 = [](const std::vector<uint16_t>& b, size_t off, size_t n) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = uint32_t(b[off + i]) << 16;
            std::memcpy(&out[i], &u, 4);
        }
        return out;
    };
    auto cos_v = [](const std::vector<float>& a, const std::vector<float>& b) {
        double d = 0, na = 0, nb = 0;
        for (size_t i = 0; i < a.size(); ++i) { d += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    const uint32_t NT = 4;
    const uint32_t n_pts = 2 + c.layers;  // 0=embed, 1=ple, 2+L=after layer L
    std::vector<std::vector<std::vector<float>>> t1_h(NT, std::vector<std::vector<float>>(n_pts));
    m_.reset();
    std::vector<uint16_t> buf1(HC_H);
    for (uint32_t t = 0; t < NT; ++t) {
        const uint32_t pos0 = m_.pos_;
        const int32_t tok = tokens[t];
        std::memcpy(ctrl_host_.data() + kOffIds, &tok, 4);
        std::memcpy(ctrl_host_.data() + kOffRows, &pos0, 4);
        std::memcpy(ctrl_host_.data() + kOffPos0, &pos0, 4);
        const std::array<int32_t, 3> p1[1] = {{{int32_t(pos0), int32_t(pos0), int32_t(pos0)}}};
        m_.build_rope_tables(p1, reinterpret_cast<float*>(ctrl_host_.data() + kOffCos),
                             reinterpret_cast<float*>(ctrl_host_.data() + kOffSin));
        if (c.ple.enabled && m_.ple_.loaded()) {
            const int32_t tt_arr[1] = {tok};
            m_.ple_.lookup(tt_arr, m_.ple_ctx_, reinterpret_cast<uint16_t*>(ctrl_host_.data() + kOffPle));
        }
        rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), kCtrlBytes);
        const uint32_t slot = m_.active_slot_;
        const int side = m_.state_side_, ssm_side = m_.ssm_side_;
        const uint32_t dense_S = dense_bucket(pos0 + 1);
        get_embed_plan().run();
        rt_->pdma_d2h_sync(s_.h0, buf1.data(), HC_H * 2);
        t1_h[t][0] = bf16_to_f32(buf1, 0, HC_H);
        for (uint32_t L = 0; L < c.layers; ++L) {
            if (c.ple.enabled && L == c.ple.layer_idx) {
                get_ple_plan(slot, side).run();
                rt_->pdma_d2h_sync(s_.h0, buf1.data(), HC_H * 2);
                t1_h[t][1] = bf16_to_f32(buf1, 0, HC_H);
            }
            if (!c.is_qsa[L]) {
                get_gdn_plan(slot, L, side, ssm_side).run();
            } else {
                get_qsa_attn_plan(slot, L, side, dense_S, 0).run();
                get_qsa_moe_plan(L).run();
            }
            rt_->pdma_d2h_sync(s_.h0, buf1.data(), HC_H * 2);
            t1_h[t][2 + L] = bf16_to_f32(buf1, 0, HC_H);
        }
        m_.pos_++;
        m_.state_side_ = 1 - side;
    }

    auto run_v = [&](uint32_t V) {
        std::vector<std::vector<std::vector<float>>> vh(NT, std::vector<std::vector<float>>(n_pts));
        m_.reset();
        const uint32_t pos0 = 0;
        std::array<int32_t, 16> par_arr{}, anc_arr{};
        std::vector<int32_t> rows(V);
        std::vector<std::array<int32_t, 3>> p3(V);
        for (uint32_t i = 0; i < V; ++i) {
            par_arr[i] = int32_t(i) - 1;
            anc_arr[i] = (1 << (i + 1)) - 1;
            rows[i] = int32_t(i);
            p3[i] = {int32_t(i), int32_t(i), int32_t(i)};
        }
        std::memcpy(v_ctrl_host_.data() + kVOffIds, tokens.data(), V * 4);
        std::memcpy(v_ctrl_host_.data() + kVOffRows, rows.data(), V * 4);
        std::memcpy(v_ctrl_host_.data() + kVOffPos0, &pos0, 4);
        std::memcpy(v_ctrl_host_.data() + kVOffPar, par_arr.data(), V * 4);
        std::memcpy(v_ctrl_host_.data() + kVOffAncMask, anc_arr.data(), V * 4);
        m_.build_rope_tables(p3, reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffCos),
                             reinterpret_cast<float*>(v_ctrl_host_.data() + kVOffSin));
        if (c.ple.enabled && m_.ple_.loaded()) {
            m_.ple_.lookup_tree(tokens.subspan(0, V), std::span<const int32_t>(par_arr.data(), V), m_.ple_ctx_,
                                reinterpret_cast<uint16_t*>(v_ctrl_host_.data() + kVOffPle));
        }
        rt_->pdma_h2d_sync(v_ctrl_host_.data(), v_ctrl_dev_.address(), kVCtrlBytes);
        const uint32_t slot = m_.active_slot_;
        const int side = m_.state_side_, ssm_side = m_.ssm_side_;
        const uint32_t dense_S = dense_bucket(V);
        std::vector<uint16_t> bv(V * HC_H);
        auto snap = [&](uint32_t pt, uint64_t addr) {
            rt_->pdma_d2h_sync(addr, bv.data(), V * HC_H * 2);
            for (uint32_t t = 0; t < NT; ++t) vh[t][pt] = bf16_to_f32(bv, size_t(t) * HC_H, HC_H);
        };
        get_v_embed_plan(V).run();
        snap(0, v_.h0);
        for (uint32_t L = 0; L < c.layers; ++L) {
            if (c.ple.enabled && L == c.ple.layer_idx) {
                get_v_ple_plan(V, slot, side).run();
                snap(1, v_.h0);
            }
            if (!c.is_qsa[L]) {
                get_v_gdn_plan(V, V, slot, L, side, ssm_side).run();
            } else {
                std::vector<DirectPlan*> qa;
                append_v_qsa_attn_plans(qa, V, slot, L, side, dense_S, 0);
                for (auto* p : qa) p->run();
                get_v_qsa_moe_plan(V, V, L).run();
            }
            const bool save_hc = (L + 1 == c.layers) && c.has_mtp;
            snap(2 + L, save_hc ? v_hc_last_.address() : v_.h0);
        }
        return vh;
    };
    const auto v4_h = run_v(4);
    const auto v8_h = run_v(8);
    const auto v16_h = verify_ready(16) ? run_v(16) : v8_h;

    std::printf("\n=== LAYER-BY-LAYER VERIFY DRIFT DIAGNOSTIC (r0, r1, r2, r3) ===\n");
    for (uint32_t pt = 0; pt < n_pts; ++pt) {
        const double c0_14 = cos_v(t1_h[0][pt], v4_h[0][pt]);
        const double c1_14 = cos_v(t1_h[1][pt], v4_h[1][pt]);
        const double c2_14 = cos_v(t1_h[2][pt], v4_h[2][pt]);
        const double c3_14 = cos_v(t1_h[3][pt], v4_h[3][pt]);
        const double c0_48 = cos_v(v4_h[0][pt], v8_h[0][pt]);
        const double c3_48 = cos_v(v4_h[3][pt], v8_h[3][pt]);
        const double c0_816 = cos_v(v8_h[0][pt], v16_h[0][pt]);
        const double c1_816 = cos_v(v8_h[1][pt], v16_h[1][pt]);
        const double c2_816 = cos_v(v8_h[2][pt], v16_h[2][pt]);
        const double c3_816 = cos_v(v8_h[3][pt], v16_h[3][pt]);
        if (pt <= 8 || pt == n_pts - 1 || c0_14 < 0.999 || c3_14 < 0.999 || c3_48 < 0.9999 || c0_816 < 0.9999 || c3_816 < 0.9999) {
            const char* tag = (pt == 0) ? "embed" : (pt == 1) ? "ple  " : (c.is_qsa[pt - 2] ? "QSA  " : "GDN  ");
            int L = int(pt) - 2;
            std::printf("  pt=%2d (%s L%2d) | T1vV4: %.5f %.5f %.5f %.5f | V4vV8: %.6f %.6f | V8vV16: %.6f %.6f %.6f %.6f\n",
                        pt, tag, L, c0_14, c1_14, c2_14, c3_14, c0_48, c3_48, c0_816, c1_816, c2_816, c3_816);
        }
    }
    std::fflush(stdout);
}

}  // namespace g2e
