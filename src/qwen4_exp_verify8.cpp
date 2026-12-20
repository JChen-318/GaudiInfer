// Direct MME + TPC + SRAM batched T = 8 verify (linear chain OR arbitrary 8-node 0Tr-FGCB-Tree!)
// + exact path commit for Qwen3.8-Flash-Next + DFlash2.
// Full feature parity with Verify16:
//   - Unified LPT Hybrid Heavy-MME (p_bgt8_f8b / p_bdt8_f8b, B13=6 ping-pong, single-shot w2) + 1-launch m12 Light-TPC MoE
//   - Fused HC mix+quant (q4e_hc_mix_q8), fused MoE combine+next-HC-norm (q4e_moe_combine_hc_norm), fused FP8 rescales (f8s)
//   - Deduplicated HK=16 single-vector Chunkwise-8 Tree GDN (q4e_gdn_chunk16_prep V2 + v8_gdn_skq + solve_f8s)
//   - 1-Plan O(1) Long-Context Batched Sparse Tree QSA (v8_qk_2048/v8_pv_2048 + overlapped v8_idx_NB)
//   - Deferred K-only QSA indexer commit + exact tree path compaction (KV + taps + conv + rank-acc GDN SSM)
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace g2e {

namespace {

constexpr uint32_t kV8 = 8;
std::string Lw8(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }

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

}  // namespace

void Qwen4ExpDirect::init_v8() {
    if (!ready_ || !rt_) return;
    init_hyb_moe_sram();
    const char* dd = std::getenv("G2E_Q4E_MME_DIR");
    const std::string mme_dir = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4e";
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);

    static const char* kKernels[] = {
        "q4e_gdn_conv_v8_bf16_gaudi2",
        "q4e_gdn_ssm_v8_bf16_gaudi2",
        "q4e_gdn_chunk8_prep_f32_gaudi2",
        "q4e_gdn_chunk8_solve_bf16_gaudi2",
        "q4e_gdn_rank8_commit_f32_gaudi2",
        "q4e_hc_inj_v8_bf16_gaudi2",
        "q4e_hc_inject_norm_bf16_gaudi2",
        "q4e_mlp_shg_bf16_gaudi2",
        "q4e_qsa_qpack_v8_bf16_gaudi2",
        "q4e_qsa_sm_v8_bf16_gaudi2",
        "q4e_qsa_gate_v8_bf16_gaudi2",
        "q4e_argmax_v8_f32_gaudi2",
        "q4e_moe_plan3_gaudi2",
        "q4e_moe_up_u4_m1_gaudi2",
        "q4e_moe_up_u4_m2_gaudi2",
        "q4e_moe_up_u4_m4_gaudi2",
        "q4e_moe_dn_u4_m1_gaudi2",
        "q4e_moe_dn_u4_m2_gaudi2",
        "q4e_moe_dn_u4_m4_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) return;
    }
    static const char* kMmeReq[] = {
        "v8_hc_down", "v8_hc_up", "v8_hc_inj",
        "v8_ple_key", "v8_ple_val",
        "v8_gdn_qkvz", "v8_gdn_ba", "v8_gdn_skq", "v8_out_6144",
        "v8_qsa_qkv_idx",
        "v8_mlp_gsh", "v8_mlp_shg", "v8_mlp_shdn",
        "v8_lmhead",
        "v8_qk_256", "v8_pv_256", "v8_qk_512", "v8_pv_512",
        "v8_qk_1024", "v8_pv_1024", "v8_qk_2048", "v8_pv_2048",
        "v8_idx_1024", "v8_idx_2048", "v8_idx_4096", "v8_idx_8192",
        "v8_idx_16384", "v8_idx_32768", "v8_idx_65536",
    };
    for (const char* n : kMmeReq) {
        if (!mme_.count(n) && !std::filesystem::exists(mme_dir + "/" + n)) return;
    }
    for (const char* k : kKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const char* n : kMmeReq) {
        if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    }

    auto load_if_all = [&](std::initializer_list<const char*> ks) -> bool {
        for (const char* k : ks) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) return false;
        }
        for (const char* k : ks) {
            if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
        }
        return true;
    };

    const bool want_moe_f8 = !(std::getenv("G2E_Q4E_V8_MOE_F8") && std::string(std::getenv("G2E_Q4E_V8_MOE_F8")) == "0");
    if (want_moe_f8 && load_if_all({
            "q4e_moe_up_f8_m1_gaudi2", "q4e_moe_up_f8_m2_gaudi2", "q4e_moe_up_f8_m4_gaudi2",
            "q4e_moe_dn_f8_m1_gaudi2", "q4e_moe_dn_f8_m2_gaudi2", "q4e_moe_dn_f8_m4_gaudi2",
            "q4e_blk16_quant_f8_gaudi2"})) {
        v8_moe_f8_ = true;
    }

    // Fused MoE combine + next-layer HC Group RMSNorm (-47 launches!)
    const bool want_cb_norm = !(std::getenv("G2E_Q4E_V8_CB_NORM") && std::string(std::getenv("G2E_Q4E_V8_CB_NORM")) == "0");
    if (want_cb_norm && load_if_all({"q4e_moe_combine_hc_norm_bf16_gaudi2"})) {
        v8_fuse_cb_norm_ = true;
    }

    // Fused HC mix + FP8 E4M3 row-quant (-97 launches!)
    const bool want_hc_q8 = !(std::getenv("G2E_Q4E_V8_HC_Q8") && std::string(std::getenv("G2E_Q4E_V8_HC_Q8")) == "0");
    if (want_hc_q8 && load_if_all({"q4e_hc_mix_q8_bf16_gaudi2"})) {
        v8_fuse_hc_q8_ = true;
    }

    // Arbitrary 8-node tree support (reuses dynamic-T v16 tree kernels!)
    if (load_if_all({
            "q4e_gdn_conv_v16_tree_bf16_gaudi2",
            "q4e_ple_conv_v16_tree_bf16_gaudi2",
            "q4e_conv_path_commit_bf16_gaudi2",
            "q4e_gdn_chunk16_prep_f32_gaudi2",
            "q4e_gdn_chunk16_solve_bf16_gaudi2",
            "q4e_gdn_rank16_commit_f32_gaudi2",
            "q4e_qsa_sm_v16_tree_bf16_gaudi2",
            "q4e_kv_compact_bf16_gaudi2",
            "q4e_taps_compact_bf16_gaudi2"})) {
        v8_tree_ready_ = true;
    }

    // Fused FP8 rescales + HC inject/norm + QSA gate_q8 + GDN tree_f8s (-96 launches!)
    const bool want_f8s = v8_tree_ready_ &&
                          !(std::getenv("G2E_Q4E_V8_F8S") && std::string(std::getenv("G2E_Q4E_V8_F8S")) == "0");
    if (want_f8s && load_if_all({
            "q4e_hc_inject_norm_f8s_bf16_gaudi2",
            "q4e_qsa_gate_v8_q8_bf16_gaudi2",
            "q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2",
            "q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"})) {
        v8_fuse_f8s_ = true;
    }

    // Fast K-only QSA indexer commit (defers idx_k update out of verify critical path!)
    if (load_if_all({"q4e_qsa_idx_commit_bf16_gaudi2"})) {
        v8_fast_qsa_commit_ = true;
    }
    load_if_all({"q4e_gdn_ba_v8_bf16_gaudi2"});
    load_if_all({"q4e_gdn_conv_rank16_commit_f32_gaudi2"});

    // 1-Plan O(1) Long-Context Batched Sparse Tree QSA (-11.8 ms at Long-4K!)
    const bool want_stree = v8_tree_ready_ &&
                            !(std::getenv("G2E_Q4E_V8_SPARSE_TREE") && std::string(std::getenv("G2E_Q4E_V8_SPARSE_TREE")) == "0");
    if (want_stree && load_if_all({
            "q4e_qsa_idx_qonly_bf16_gaudi2",
            "q4e_qsa_score_v16_max_gaudi2",
            "q4e_qsa_union_topk_v16_gaudi2",
            "q4e_qsa_gather_kv_v16_tree_bf16_gaudi2",
            "q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2"})) {
        v8_sparse_tree_ = true;
        const bool want_utk_par = !(std::getenv("G2E_Q4E_UTK_PAR") && std::string(std::getenv("G2E_Q4E_UTK_PAR")) == "0");
        if (want_utk_par && load_if_all({
                "q4e_qsa_utk_hist_gaudi2",
                "q4e_qsa_utk_reduce_gaudi2",
                "q4e_qsa_utk_scatter_gaudi2",
                "q4e_qsa_utk_merge_gaudi2"})) {
            if (!utk_scr_addr_) {
                if (sram_scratch_ && (15ull << 20) + kUtkScrBytes <= (16ull << 20) &&
                    (15ull << 20) + kUtkScrBytes <= rt_->sram_usable()) {
                    utk_scr_addr_ = al256(rt_->sram_base() + (15ull << 20));
                } else {
                    if (!utk_scr_.address()) utk_scr_ = DeviceBuffer(m_.dev_, kUtkScrBytes);
                    utk_scr_addr_ = utk_scr_.address();
                }
            }
            utk_par_ready_ = true;
        }
    }

    // Unified LPT Hybrid Heavy-MME (p_bgt8_f8b / p_bdt8_f8b, B13=6 ping-pong) + 1-launch m12 Light-TPC MoE (-2.06 ms!)
    const bool want_hyb = v8_moe_f8_ && hyb_sram_ready_ &&
                          !(std::getenv("G2E_Q4E_V8_HYB_MOE") && std::string(std::getenv("G2E_Q4E_V8_HYB_MOE")) == "0");
    if (want_hyb &&
        (mme_.count("p_bgt8_f8b") || std::filesystem::exists(mme_dir + "/p_bgt8_f8b")) &&
        (mme_.count("p_bdt8_f8b") || std::filesystem::exists(mme_dir + "/p_bdt8_f8b")) &&
        load_if_all({
            "q4e_pf_deq_sram_f8_gaudi2",
            "q4e_v16_hmoe_gather_f8_gaudi2",
            "q4e_v16_hmoe_swiglu_f8_gaudi2",
            "q4e_v16_hmoe_scatter_gaudi2",
            "q4e_moe_plan_m12_gaudi2",
            "q4e_moe_up_f8_m12_row_gaudi2",
            "q4e_moe_dn_f8_m12_gaudi2",
            "q4e_row_quant_f8_gaudi2"})) {
        if (!mme_.count("p_bgt8_f8b")) mme_["p_bgt8_f8b"] = MmeTemplate::load_dir(mme_dir + "/p_bgt8_f8b");
        if (!mme_.count("p_bdt8_f8b")) mme_["p_bdt8_f8b"] = MmeTemplate::load_dir(mme_dir + "/p_bdt8_f8b");
        v8_hyb_moe_ = true;
        v8_hyb_m12_ = true;
    }

    // Optional zero-extra-launch fused HC FP8 (opt-in via G2E_Q4E_HC_FP8=1; BF16 HC is faster & 100% lossless!)
    const bool dec_f8_on = !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
    const bool want_hc_f8 = dec_f8_on && fp8_dense_ready_ && v8_fuse_cb_norm_ && v8_fuse_hc_q8_ && v8_fuse_f8s_ &&
                            mme_.count("v8_hc_down_f8") && mme_.count("v8_hc_up_f8") &&
                            (std::getenv("G2E_Q4E_HC_FP8") && std::string(std::getenv("G2E_Q4E_HC_FP8")) == "1");
    if (want_hc_f8 && load_if_all({
            "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
            "q4e_hc_mix_q8_f8s_bf16_gaudi2",
            "q4e_moe_combine_hc_norm_q8_bf16_gaudi2",
            "q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"})) {
        v8_fuse_hc_f8_ = true;
    }

    const auto& c = m_.cfg_;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t F = c.moe_inter, J = c.topk, E = c.experts;
    const uint64_t Cg = c.gdn_conv_channels();
    const uint64_t QKV_IDX_W = NH * 2 * D + 2 * KV * D + (c.indexer_heads + 1) * c.indexer_dim;
    const uint64_t MAX_NB = std::max<uint64_t>(1024, m_.max_ctx_ / c.indexer_compress);

    // Allocate ~4.60 MiB T=8 scratch at SRAM offset 5.00 MiB (disjoint from T=1 s_ & v16_hyb_.a..h_slot [0..4.52 MiB)!):
    //   Block A [5.00 .. ~6.55 MiB): ALL tensors live across MoE (< 8.50 MiB where v16_hyb_.w0 starts -> ZERO overlap!)
    //   Block B [6.55 .. ~9.60 MiB): PLE / GDN / QSA Attention ONLY (dead during MoE; < 16 MiB DFlash2!)
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    // Block A: live across MoE
    v8_.h0          = take(kV8 * HC_H * 2);
    v8_.h1          = take(kV8 * HC_H * 2);
    v8_.hn          = take(kV8 * HC_H * 2);
    v8_.hc_d0       = take(kV8 * R * 2);
    v8_.hc_d1       = take(kV8 * R * 2);
    v8_.hc_u        = take(kV8 * HC_H * 2);
    v8_.x_in        = take(kV8 * H * 2);
    v8_.inj_raw     = take(kV8 * c.hc_count * 2);
    v8_.mlp_gsh     = take(kV8 * (E + 2 * F) * 2);
    v8_.mlp_sh_gate = take(kV8 * 2);
    v8_.mlp_sh_act  = take(kV8 * F * 2);
    v8_.mlp_sh_dn   = take(kV8 * H * 2);
    v8_.mlp_idx     = take(kV8 * J * 4);
    v8_.mlp_rw      = take(kV8 * J * 4);
    v8_.u_exp       = take(81 * 4);
    v8_.u_cnt       = take(80 * 4);
    v8_.u_tok       = take(8 * 80 * 4);
    v8_.u_slot      = take(8 * 80 * 4);
    v8_.u_m1        = take(81 * 4);
    v8_.u_m2        = take(81 * 4);
    v8_.u_mN        = take(81 * 4);
    v8_.mlp_act     = take(kV8 * J * F * 2);
    v8_.mlp_act_f8  = take(kV8 * J * (F / 128) * 256);      // 256B-aligned per (grp, slot, tok) -> ZERO SRAM RMW races!
    v8_.mlp_act_sc  = take(kV8 * J * (F / 128) * 64 * 4);   // 256B-aligned per (grp, slot, tok) -> ZERO SRAM RMW races!
    v8_.mlp_ys      = take(kV8 * J * H * 2);
    v8_.xq_f8       = take(kV8 * HC_H);                     // 80 KiB SRAM F8 activation scratch
    v8_.xq_sc       = take(kV8 * 192 * 4);                  // 6 KiB SRAM F32 [192, 8]
    const uint64_t live_moe_bytes = at;
    // Block B: dead during MoE
    v8_.ple_k       = take(kV8 * HC_H * 2);
    v8_.ple_v       = take(kV8 * H * 2);
    v8_.ple_kn      = take(kV8 * HC_H * 2);
    v8_.ple_qn      = take(kV8 * HC_H * 2);
    v8_.ple_gv      = take(kV8 * HC_H * 2);
    v8_.gdn_qkvz    = take(kV8 * (Cg + c.lin_v_heads * c.lin_v_dim) * 2);
    v8_.gdn_pr      = take(c.lin_v_heads * 16 * c.lin_v_dim * 4);
    v8_.attn_gated  = take(kV8 * NH * D * 2);
    v8_.y_out       = take(kV8 * H * 2);
    v8_.qsa_q       = take(kV8 * NH * D * 2);
    v8_.qsa_qkv     = take(kV8 * NH * D * 2);
    v8_.qsa_gate    = take(kV8 * NH * D * 2);
    v8_.qsa_k_new   = take(kV8 * KV * D * 2);
    v8_.qsa_v_new   = take(kV8 * KV * D * 2);
    v8_.qsa_idx_q   = take(kV8 * c.indexer_heads * c.indexer_dim * 2);
    v8_.qsa_sc      = take(KV * kV8 * (NH / KV) * 2048 * 2);
    v8_.qsa_probs   = take(KV * kV8 * (NH / KV) * 2048 * 2);
    v8_.qsa_pv      = take(kV8 * NH * D * 2);

    const uint64_t sram_off = 5ull << 20;  // 5.00 MiB
    if (sram_off + live_moe_bytes > (8704ull << 10)) {
        v8_hyb_moe_ = false;
        v8_hyb_m12_ = false;
    }
    uint64_t base = 0;
    bool on_sram = false;
    if (sram_scratch_ && sram_off + at <= (16ull << 20) && sram_off + at <= rt_->sram_usable()) {
        base = al256(rt_->sram_base() + sram_off);
        on_sram = true;
    } else {
        v8_scratch_hbm_ = DeviceBuffer(m_.dev_, at);
        base = v8_scratch_hbm_.address();
        v8_hyb_moe_ = false;
        v8_hyb_m12_ = false;
    }
    for (uint64_t* f : {
             &v8_.h0, &v8_.h1, &v8_.hn, &v8_.hc_d0, &v8_.hc_d1, &v8_.hc_u, &v8_.x_in, &v8_.inj_raw,
             &v8_.ple_k, &v8_.ple_v, &v8_.ple_kn, &v8_.ple_qn, &v8_.ple_gv,
             &v8_.gdn_qkvz, &v8_.gdn_pr, &v8_.attn_gated, &v8_.y_out,
             &v8_.qsa_q, &v8_.qsa_qkv, &v8_.qsa_gate, &v8_.qsa_k_new, &v8_.qsa_v_new,
             &v8_.qsa_idx_q, &v8_.qsa_sc, &v8_.qsa_probs, &v8_.qsa_pv,
             &v8_.mlp_gsh, &v8_.mlp_sh_gate, &v8_.mlp_sh_act, &v8_.mlp_sh_dn,
             &v8_.mlp_idx, &v8_.mlp_rw, &v8_.u_exp, &v8_.u_cnt, &v8_.u_tok, &v8_.u_slot, &v8_.u_m1, &v8_.u_m2, &v8_.u_mN,
             &v8_.mlp_act, &v8_.mlp_act_f8, &v8_.mlp_act_sc, &v8_.mlp_ys, &v8_.xq_f8, &v8_.xq_sc}) {
        *f += base;
    }

    // Persistent HBM commit & output buffers (~26 MiB total)
    v8_ctrl_dev_    = DeviceBuffer(m_.dev_, al256(kV8CtrlBytes));
    v8_ple_gvn_     = DeviceBuffer(m_.dev_, kV8 * HC_H * 2);
    v8_gdn_qkv_c_   = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV8 * Cg * 2);
    v8_gdn_raw_     = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV8 * Cg * 2);
    v8_gdn_ba_      = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV8 * 2 * c.lin_v_heads * 2);
    v8_gdn_kq_      = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 16 * c.lin_k_dim * 4);
    v8_gdn_u_       = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 8 * c.lin_v_dim * 4);
    v8_gdn_meta_    = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 576 * 4);
    v8_qsa_qkv_idx_ = DeviceBuffer(m_.dev_, uint64_t(m_.n_qsa_) * kV8 * QKV_IDX_W * 2);
    v8_idx_sc_      = DeviceBuffer(m_.dev_, kV8 * c.indexer_heads * MAX_NB * 4);
    v8_bsc_         = DeviceBuffer(m_.dev_, kV8 * MAX_NB * 4);
    if (std::getenv("G2E_Q4E_DF2_VC") && std::atoi(std::getenv("G2E_Q4E_DF2_VC")) != 0 &&
        std::filesystem::exists(tpc_dir + "/q4e_df2_vc_bsc_pool_gaudi2.o")) {
        if (!isa_.count("q4e_df2_vc_bsc_pool_gaudi2"))
            isa_["q4e_df2_vc_bsc_pool_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_df2_vc_bsc_pool_gaudi2.o");
        vc_max_b32_ = uint32_t(((MAX_NB / 8ull) + 63ull) & ~63ull);
        if (vc_max_b32_ > 8192u) vc_max_b32_ = 8192u;
        vc_pool_mode_ = (std::getenv("G2E_Q4E_DF2_VC_POOL") && std::atoi(std::getenv("G2E_Q4E_DF2_VC_POOL")) != 0) ? 1 : 0;
        vc_sc32_buf_ = DeviceBuffer(m_.dev_, uint64_t(vc_max_b32_) * 3ull * 4ull + 256ull);
    }
    v8_logits_dev_  = DeviceBuffer(m_.dev_, kV8 * c.vocab * 4);
    v8_am_dev_      = DeviceBuffer(m_.dev_, 512);
    static const bool want_tk64 = !(std::getenv("G2E_Q4E_TOPK64") && std::string(std::getenv("G2E_Q4E_TOPK64")) == "0");
    static const bool lm_f8_en  = !(std::getenv("G2E_Q4E_LMHEAD_FP8") && std::string(std::getenv("G2E_Q4E_LMHEAD_FP8")) == "0");
    if (want_tk64 && lm_f8_en && fp8_dense_ready_ && mme_.count("v8_lmhead_f8") &&
        lm_w_scale_host_.size() == c.vocab && load_if_all({"q4e_topk64_part_f8s_gaudi2"})) {
        v8_topk_dev_ = DeviceBuffer(m_.dev_, (256ull + 256ull + 64ull) * 3ull * kV8 * 4ull);
        v8_topk64_ready_ = true;
    }
    v8_ctrl_host_.assign(kV8CtrlBytes, 0);

    v8_ready_ = true;
    std::fprintf(stderr, "[q4e_v8]  ready (%s %.2f MiB, moe=%s, tree=%d, cb_norm=%d, hc_q8=%d, hc_f8=%d, f8s=%d, qcom=%d, stree=%d, tk64=%d)\n",
                 on_sram ? "SRAM" : "HBM", double(at) / double(1ull << 20),
                 v8_hyb_moe_ ? "hybrid-m12-b6" : (v8_moe_f8_ ? "mxfp8-3q" : "u4-3q"),
                 v8_tree_ready_ ? 1 : 0, v8_fuse_cb_norm_ ? 1 : 0, v8_fuse_hc_q8_ ? 1 : 0, v8_fuse_hc_f8_ ? 1 : 0,
                 v8_fuse_f8s_ ? 1 : 0, v8_fast_qsa_commit_ ? 1 : 0, v8_sparse_tree_ ? 1 : 0, v8_topk64_ready_ ? 1 : 0);
}

uint32_t Qwen4ExpDirect::v8_append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                                           int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                                           bool skip_norm, bool quant_f8, bool write_bf16) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(w_pref + part).offset; };
    const uint32_t HC_H = c.hc_hidden(), R = c.hc_lowrank, H = c.hidden;
    const auto bf = DType::BF16, f32 = DType::F32;
    const auto seps = vsrf(c.eps);

    if (v8_fuse_hc_f8_) {
        int dn_wait = wait_sob;
        uint32_t dn_tgt = wait_tgt;
        if (!skip_norm) {
            const int s_hn = nsob++;
            {
                const DirectTpcTensor t[] = {vtt(h_in, bf, {HC_H, kV8}), vtt(W("norm"), bf, {HC_H}), vtt(v8_.hn, bf, {HC_H, kV8})};
                P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24, wait_sob, wait_tgt, s_hn);
            }
            const int s_hq = nsob++;
            {
                const DirectTpcTensor t[] = {vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.xq_f8, DType::F8, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
                P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_hn, 24, s_hq);
            }
            dn_wait = s_hq;
            dn_tgt  = kV8;
        }
        const int s_d0 = nsob++;
        const auto& t_dn = mme_.at("v8_hc_down_f8");
        P.add_mme(t_dn, v8_.xq_f8, fp8_q_addr(w_pref + "down"), v8_.hc_d0, 0, dn_wait, dn_tgt, s_d0);
        uint32_t d0_cnt = t_dn.signal_count;
        if (with_inj) {
            const DirectTpcTensor t[] = {
                vtt(v8_.hn, bf, {HC_H, kV8}), vtt(W("inj"), bf, {HC_H, c.hc_count}), vtt(v8_.inj_raw, bf, {c.hc_count * kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_inj_v8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, dn_wait, dn_tgt, s_d0);
            d0_cnt += 1;
        }
        const int s_d1 = nsob++;
        constexpr uint32_t kSiluTpcs = (kV8 + 3u) / 4u;
        {
            const uint32_t R_pad = (R + 127u) & ~127u;
            const DirectTpcTensor t[] = {
                vtt(v8_.hc_d0, bf, {R, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                vtt(fp8_sint_addr(w_pref + "down"), f32, {R_pad}),
                vtt(v8_.xq_f8, DType::F8, {R, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {kSiluTpcs, 1, 1, 1, 1}, 0, kSiluTpcs, s_d0, d0_cnt, s_d1);
        }
        const int s_u = nsob++;
        const auto& t_up = mme_.at("v8_hc_up_f8");
        P.add_mme(t_up, v8_.xq_f8, fp8_q_addr(w_pref + "up"), v8_.hc_u, 0, s_d1, kSiluTpcs, s_u);
        {
            const int32_t wb = (write_bf16 || !quant_f8) ? 1 : 0;
            const DirectTpcTensor t[] = {
                vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.hc_u, bf, {HC_H, kV8}),
                vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
                vtt(v8_.x_in, bf, {H, kV8}),
                vtt(v8_.xq_f8, DType::F8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, vsrf(wb), {kV8, 1, 1, 1, 1}, 0, kV8,
                           s_u, t_up.signal_count, sig_x);
        }
        return kV8;
    }
    static const bool hc_f8 = false;

    int dn_wait = wait_sob;
    uint32_t dn_tgt = wait_tgt;
    if (!skip_norm) {
        const int s_hn = nsob++;
        const DirectTpcTensor t[] = {vtt(h_in, bf, {HC_H, kV8}), vtt(W("norm"), bf, {HC_H}), vtt(v8_.hn, bf, {HC_H, kV8})};
        P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24, wait_sob, wait_tgt, s_hn);
        dn_wait = s_hn;
        dn_tgt = 24;
    }

    const int s_d0 = nsob++;
    uint32_t d0_cnt = 0;
    if (hc_f8 && fp8_dense_ready_ && mme_.count("v8_hc_down_f8")) {
        const int s_q = nsob++;
        {
            const DirectTpcTensor t[] = {vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.xq_f8, DType::F8, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, dn_wait, dn_tgt, s_q);
        }
        const int s_m = nsob++;
        const auto& t_dn = mme_.at("v8_hc_down_f8");
        P.add_mme(t_dn, v8_.xq_f8, fp8_q_addr(w_pref + "down"), v8_.hc_d0, 0, s_q, kV8, s_m);
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.hc_d0, bf, {R, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                vtt(fp8_sint_addr(w_pref + "down"), f32, {R}), vtt(v8_.hc_d0, bf, {R, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {((R + 127) / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                           s_m, t_dn.signal_count, s_d0);
        }
        d0_cnt = 24;
    } else {
        const auto& t_dn = mme_.at("v8_hc_down");
        P.add_mme(t_dn, v8_.hn, W("down"), v8_.hc_d0, 0, dn_wait, dn_tgt, s_d0);
        d0_cnt = t_dn.signal_count;
    }
    if (with_inj) {
        const DirectTpcTensor t[] = {
            vtt(v8_.hn, bf, {HC_H, kV8}), vtt(W("inj"), bf, {HC_H, c.hc_count}), vtt(v8_.inj_raw, bf, {c.hc_count * kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_inj_v8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, dn_wait, dn_tgt, s_d0);
        d0_cnt += 1;
    }

    const int s_d1 = nsob++;
    {
        const DirectTpcTensor t[] = {vtt(v8_.hc_d0, bf, {R, kV8}), vtt(v8_.hc_d1, bf, {R, kV8})};
        P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_bf16_gaudi2"), t, {}, {3 * kV8, 1, 1, 1, 1}, 0, 24, s_d0, d0_cnt, s_d1);
    }

    const int s_u = nsob++;
    uint32_t u_cnt = 0;
    if (hc_f8 && fp8_dense_ready_ && mme_.count("v8_hc_up_f8")) {
        const int s_q = nsob++;
        {
            const DirectTpcTensor t[] = {vtt(v8_.hc_d1, bf, {R, kV8}), vtt(v8_.xq_f8, DType::F8, {R, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_d1, 24, s_q);
        }
        const int s_m = nsob++;
        const auto& t_up = mme_.at("v8_hc_up_f8");
        P.add_mme(t_up, v8_.xq_f8, fp8_q_addr(w_pref + "up"), v8_.hc_u, 0, s_q, kV8, s_m);
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.hc_u, bf, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                vtt(fp8_sint_addr(w_pref + "up"), f32, {HC_H}), vtt(v8_.hc_u, bf, {HC_H, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(HC_H / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                           s_m, t_up.signal_count, s_u);
        }
        u_cnt = 24;
    } else {
        const auto& t_up = mme_.at("v8_hc_up");
        P.add_mme(t_up, v8_.hc_d1, W("up"), v8_.hc_u, 0, s_d1, 24, s_u);
        u_cnt = t_up.signal_count;
    }

    if (quant_f8 && v8_fuse_hc_q8_) {
        const int32_t wb = write_bf16 ? 1 : 0;
        const DirectTpcTensor t[] = {
            vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.hc_u, bf, {HC_H, kV8}),
            vtt(v8_.x_in, bf, {H, kV8}),
            vtt(v8_.xq_f8, DType::F8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), t, vsrf(wb), {kV8, 1, 1, 1, 1}, 0, kV8,
                       s_u, u_cnt, sig_x);
        return kV8;
    }
    {
        const DirectTpcTensor t[] = {vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.hc_u, bf, {HC_H, kV8}), vtt(v8_.x_in, bf, {H, kV8})};
        P.add_tpc_grid(isa_.at("q4e_hc_mix_bf16_gaudi2"), t, {}, {(H / 128) * kV8, 1, 1, 1, 1}, 0, 24, s_u, u_cnt, sig_x);
    }
    return 24u;
}

uint32_t Qwen4ExpDirect::v8_append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                                       int wait_sob, uint32_t wait_tgt, int final_sig, bool norm_ready) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;

    const int s_xm = nsob++;
    const bool fused_m_q8 = v8_hyb_moe_ && v8_fuse_hc_q8_;
    const uint32_t xm_cnt = v8_append_hc_read(P, nsob, h_mid, Lw8(L, "mhc."), wait_sob, wait_tgt, s_xm, true,
                                              norm_ready, fused_m_q8, true);

    // Keep mlp.gate_sh in exact BF16 for 100% lossless top-10 expert routing; overlap sh_gate (+ quant if unfused)!
    const int s_gsh = nsob++;
    const auto& t_gsh = mme_.at("v8_mlp_gsh");
    P.add_mme(t_gsh, v8_.x_in, W("mlp.gate_sh"), v8_.mlp_gsh, 0, s_xm, xm_cnt, s_gsh);
    {
        const DirectTpcTensor t[] = {
            vtt(v8_.x_in, bf, {H, kV8}), vtt(W("mlp.sh_gate"), bf, {H, 1}), vtt(v8_.mlp_sh_gate, bf, {kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_mlp_shg_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xm, xm_cnt, s_gsh);
    }
    uint32_t gsh_cnt = t_gsh.signal_count + 1;
    if (v8_hyb_moe_) {
        if (!fused_m_q8) {
            const DirectTpcTensor tq[] = {
                vtt(v8_.x_in, bf, {H, kV8}), vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, s_gsh);
            gsh_cnt += kV8;
        }
    } else if (v8_moe_f8_) {
        const DirectTpcTensor tq[] = {
            vtt(v8_.x_in, bf, {H, kV8}), vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {192, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_blk16_quant_f8_gaudi2"), tq, {}, {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, s_gsh);
        gsh_cnt += kV8;
    }

    // Shared expert branch (overlapped with deduplicated NVFP4 routed branch!)
    const int s_sha = nsob++;
    const int s_moe = nsob++;
    {
        const DirectTpcTensor t[] = {vtt(v8_.mlp_gsh, bf, {E + 2 * F, kV8}), vtt(v8_.mlp_sh_act, bf, {F, kV8})};
        P.add_tpc_grid(isa_.at("q4e_sh_act_bf16_gaudi2"), t, {}, {F / 128, kV8, 1, 1, 1}, 1, kV8, s_gsh, gsh_cnt, s_sha);
    }
    const auto& t_shdn = mme_.at("v8_mlp_shdn");
    P.add_mme(t_shdn, v8_.mlp_sh_act, W("mlp.sh_dn"), v8_.mlp_sh_dn, 0, s_sha, kV8, s_moe);

    const int s_rt = nsob++;
    {
        const DirectTpcTensor t[] = {
            vtt(v8_.mlp_gsh, bf, {E + 2 * F, kV8}), vtt(v8_.mlp_idx, i32, {J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
        };
        // Disjoint TPCs 8..15: runs concurrently with q4e_sh_act on TPCs 0..7 after s_gsh fence!
        P.add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, s_rt,
                       0xf, {}, 0, {}, kV8);
    }

    uint32_t moe_wait_cnt = t_shdn.signal_count + 72u;
    if (v8_hyb_moe_ && v8_hyb_m12_) {
        // Unified LPT PureTPC-m12 V2 (h_max == 0, default!) or Hybrid Heavy-MME (B13=6) + m12 V2 Light-TPC!
        static const uint32_t h_max = []() {
            const char* e = std::getenv("G2E_Q4E_V8_HYB_HMAX");
            int v = (e && *e) ? std::atoi(e) : 0;
            if (v <= 0) return 0u;
            v = std::clamp(v, 6, 24);
            return uint32_t(((v + 5) / 6) * 6);
        }();
        static const uint32_t h_min = []() {
            const char* e = std::getenv("G2E_Q4E_V8_HYB_HMIN");
            return uint32_t(std::clamp((e && *e) ? std::atoi(e) : 2, 1, 8));
        }();

        const int s_pl = nsob++;
        {
            const DirectTpcTensor tp[] = {
                vtt(v8_.mlp_idx, i32, {J * kV8}),
                vtt(v16_hyb_.h_exp, i32, {36}), vtt(v16_hyb_.h_cnt, i32, {36}),
                vtt(v16_hyb_.h_tok, i32, {8, 36}), vtt(v16_hyb_.h_slot, i32, {8, 36}),
                vtt(v8_.u_exp, i32, {81}), vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_m2, i32, {81}),
            };
            const std::vector<uint32_t> sp = {h_max, h_min};
            P.add_tpc_grid(isa_.at("q4e_moe_plan_m12_gaudi2"), tp, sp, {1, 1, 1, 1, 1}, 0, 1, s_rt, kV8, s_pl);
        }
        if (h_max == 0u) {
            const int s_up = nsob++;
            {
                const DirectTpcTensor tu[] = {
                    vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                    vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w13.wq"), u8, {2 * F, H / 2, E}), vtt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    vtt(W("w13.g"), f32, {2, E}),
                    vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_up);
            }
            {
                const DirectTpcTensor td[] = {
                    vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                    vtt(v8_.u_m2, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w2.wq"), u8, {H, F / 2, E}), vtt(W("w2.bs"), f8, {H, F / 16, E}),
                    vtt(W("w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, s_up, 24, s_moe);
            }
            moe_wait_cnt = t_shdn.signal_count + 24u;
        } else {
            constexpr uint32_t kB13 = 6u;
            const uint32_t nb_h = h_max / kB13;
            const auto& m_bgt8 = mme_.at("p_bgt8_f8b");
            const auto& m_bdt8 = mme_.at("p_bdt8_f8b");
            const uint64_t deq_isa = isa_.at("q4e_pf_deq_sram_f8_gaudi2");

            const int s_gat = nsob++;
            {
                const DirectTpcTensor tg[] = {
                    vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                    vtt(v16_hyb_.h_exp, i32, {h_max}), vtt(v16_hyb_.h_cnt, i32, {h_max}), vtt(v16_hyb_.h_tok, i32, {8, 36}),
                    vtt(v16_hyb_.a, f8, {H, 8, 36}), vtt(v16_hyb_.xsc, f32, {64, 8, 36}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_gather_f8_gaudi2"), tg, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_gat);
            }
            const std::vector<uint32_t> ks0 = {0u};
            const uint64_t wbuf[2] = {v16_hyb_.w0, v16_hyb_.w1};
            int d_sob[4] = {-1, -1, -1, -1}, m_sob[4] = {-1, -1, -1, -1};
            for (uint32_t b = 0; b < nb_h; ++b) { d_sob[b] = nsob++; m_sob[b] = nsob++; }
            const int last_w13_msob = m_sob[nb_h - 1];
            const uint32_t last_w13_mcnt = kB13 * m_bgt8.signal_count;
            const uint32_t up_after_b = std::min<uint32_t>(1u, nb_h - 1u);
            for (uint32_t b = 0; b < nb_h; ++b) {
                const int ws = (b == 0) ? s_gat : (b >= 2 ? m_sob[b - 2] : -1);
                const uint32_t wt = (b == 0) ? 24u : (b >= 2 ? (kB13 * m_bgt8.signal_count) : 0u);
                const DirectTpcTensor td[] = {
                    vtt(W("w13.wq"), u8, {2 * F, H / 2, E}), vtt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    vtt(v16_hyb_.h_exp + uint64_t(b) * kB13 * 4, i32, {kB13}), vtt(wbuf[b & 1], f8, {2 * F, H, kB13}),
                };
                P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, ws, wt, d_sob[b]);
                for (uint32_t i = 0; i < kB13; ++i) {
                    const uint32_t hi = b * kB13 + i;
                    P.add_mme(m_bgt8, v16_hyb_.a + uint64_t(hi) * 8 * H,
                              wbuf[b & 1] + uint64_t(i) * (2 * F) * H,
                              v16_hyb_.c + uint64_t(hi) * 8 * (2 * F) * 2, 0,
                              (i == 0) ? d_sob[b] : -1, (i == 0) ? 24 : 0, m_sob[b]);
                }
                if (b == up_after_b) {
                    const DirectTpcTensor tu[] = {
                        vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                        vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                        vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                        vtt(W("w13.wq"), u8, {2 * F, H / 2, E}), vtt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                        vtt(W("w13.g"), f32, {2, E}),
                        vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                    };
                    P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, last_w13_msob);
                }
            }
            const int s_hsw = nsob++;
            {
                const DirectTpcTensor ts[] = {
                    vtt(v16_hyb_.c, bf, {2 * F, 8, 36}), vtt(v16_hyb_.xsc, f32, {64, 8, 36}),
                    vtt(v16_hyb_.h_exp, i32, {h_max}), vtt(v16_hyb_.h_cnt, i32, {h_max}),
                    vtt(W("w13.g"), f32, {2, E}),
                    vtt(v16_hyb_.a, f8, {F, 8, 36}), vtt(v16_hyb_.asc, f32, {64, 8, 36}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_swiglu_f8_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24,
                               last_w13_msob, last_w13_mcnt + 24u, s_hsw);
            }
            // Single-shot w2 deq (h_max <= 24 fits in 37.5 MiB contiguous w0+w1!)
            const int s_dw2 = nsob++;
            {
                const DirectTpcTensor td[] = {
                    vtt(W("w2.wq"), u8, {H, F / 2, E}), vtt(W("w2.bs"), f8, {H, F / 16, E}),
                    vtt(v16_hyb_.h_exp, i32, {h_max}), vtt(v16_hyb_.w0, f8, {H, F, h_max}),
                };
                P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, s_hsw, 24, s_dw2);
            }
            const int s_mw2 = nsob++;
            for (uint32_t i = 0; i < h_max; ++i) {
                P.add_mme(m_bdt8, v16_hyb_.a + uint64_t(i) * 8 * F,
                          v16_hyb_.w0 + uint64_t(i) * H * F,
                          v16_hyb_.c + uint64_t(i) * 8 * H * 2, 0,
                          (i == 0) ? s_dw2 : -1, (i == 0) ? 24 : 0, s_mw2);
            }
            {
                const DirectTpcTensor td[] = {
                    vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                    vtt(v8_.u_m2, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w2.wq"), u8, {H, F / 2, E}), vtt(W("w2.bs"), f8, {H, F / 16, E}),
                    vtt(W("w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, s_moe);
            }
            {
                const DirectTpcTensor tsc[] = {
                    vtt(v16_hyb_.c, bf, {H, 8, 36}), vtt(v16_hyb_.asc, f32, {64, 8, 36}),
                    vtt(v16_hyb_.h_exp, i32, {h_max}), vtt(v16_hyb_.h_cnt, i32, {h_max}),
                    vtt(v16_hyb_.h_tok, i32, {8, 36}), vtt(v16_hyb_.h_slot, i32, {8, 36}),
                    vtt(W("w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_scatter_gaudi2"), tsc, {}, {24, 1, 1, 1, 1}, 0, 24,
                               s_mw2, h_max * m_bdt8.signal_count, s_moe);
            }
            moe_wait_cnt = t_shdn.signal_count + 48u;
        }
    } else {
        const int s_pl = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.mlp_idx, i32, {J * kV8}),
                vtt(v8_.u_exp, i32, {81}),
                vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_m2, i32, {81}), vtt(v8_.u_mN, i32, {81}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_plan3_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_rt, kV8, s_pl);
        }
        const int s_up = nsob++;
        if (v8_moe_f8_) {
            auto add_up = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor tu[] = {
                    vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {192, kV8}),
                    vtt(q_addr, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w13.wq"), u8, {2 * F, H / 2, E}), vtt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    vtt(W("w13.g"), f32, {2, E}),
                    vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                };
                P.add_tpc_grid(isa_.at(kname), tu, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_up);
            };
            add_up(v8_.u_mN, "q4e_moe_up_f8_m4_gaudi2", s_pl, 1);
            add_up(v8_.u_m2, "q4e_moe_up_f8_m2_gaudi2", -1,   0);
            add_up(v8_.u_m1, "q4e_moe_up_f8_m1_gaudi2", -1,   0);

            auto add_dn = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor td[] = {
                    vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                    vtt(q_addr, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w2.wq"), u8, {H, F / 2, E}), vtt(W("w2.bs"), f8, {H, F / 16, E}),
                    vtt(W("w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
                };
                P.add_tpc_grid(isa_.at(kname), td, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_moe);
            };
            add_dn(v8_.u_mN, "q4e_moe_dn_f8_m4_gaudi2", s_up, 72);
            add_dn(v8_.u_m2, "q4e_moe_dn_f8_m2_gaudi2", -1,   0);
            add_dn(v8_.u_m1, "q4e_moe_dn_f8_m1_gaudi2", -1,   0);
        } else {
            auto add_up = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor tu[] = {
                    vtt(v8_.x_in, bf, {H, kV8}),
                    vtt(q_addr, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w13.wq"), u8, {2 * F, H / 2, E}), vtt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    vtt(W("w13.g"), f32, {2, E}), vtt(v8_.mlp_act, bf, {F, J, kV8}),
                };
                P.add_tpc_grid(isa_.at(kname), tu, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_up);
            };
            add_up(v8_.u_mN, "q4e_moe_up_u4_m4_gaudi2", s_pl, 1);
            add_up(v8_.u_m2, "q4e_moe_up_u4_m2_gaudi2", -1,   0);
            add_up(v8_.u_m1, "q4e_moe_up_u4_m1_gaudi2", -1,   0);

            auto add_dn = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor td[] = {
                    vtt(v8_.mlp_act, bf, {F, J, kV8}),
                    vtt(q_addr, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                    vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                    vtt(W("w2.wq"), u8, {H, F / 2, E}), vtt(W("w2.bs"), f8, {H, F / 16, E}),
                    vtt(W("w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
                };
                P.add_tpc_grid(isa_.at(kname), td, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_moe);
            };
            add_dn(v8_.u_mN, "q4e_moe_dn_u4_m4_gaudi2", s_up, 72);
            add_dn(v8_.u_m2, "q4e_moe_dn_u4_m2_gaudi2", -1,   0);
            add_dn(v8_.u_m1, "q4e_moe_dn_u4_m1_gaudi2", -1,   0);
        }
    }

    // Fused combine + shared gate + MLP HC inject (+ next-layer ahc.norm / final_hc.norm when not followed by PLE!)
    const bool next_is_ple = (c.ple.enabled && m_.ple_.loaded() && (L + 1 == c.ple.layer_idx));
    if (v8_fuse_cb_norm_ && !next_is_ple) {
        const std::string nw_name = (L + 1 < c.layers) ? Lw8(L + 1, "ahc.norm") : std::string("final_hc.norm");
        const uint64_t nw_addr = arena + m_.w_.at(nw_name).offset;
        if (v8_fuse_hc_f8_) {
            const DirectTpcTensor t[] = {
                vtt(v8_.mlp_ys, bf, {H, J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
                vtt(v8_.mlp_sh_dn, bf, {H, kV8}), vtt(v8_.mlp_sh_gate, bf, {1, kV8}),
                vtt(h_mid, bf, {HC_H, kV8}), vtt(v8_.inj_raw, bf, {c.hc_count, kV8}),
                vtt(nw_addr, bf, {HC_H}),
                vtt(h_out, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
                vtt(v8_.xq_f8, f8, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), t, vsrf(c.eps), {kV8, 1, 1, 1, 1}, 0, kV8,
                           s_moe, moe_wait_cnt, final_sig);
            return kV8;
        } else {
            struct { float eps; int32_t split2; } cbp{c.eps, 1};
            const DirectTpcTensor t[] = {
                vtt(v8_.mlp_ys, bf, {H, J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
                vtt(v8_.mlp_sh_dn, bf, {H, kV8}), vtt(v8_.mlp_sh_gate, bf, {1, kV8}),
                vtt(h_mid, bf, {HC_H, kV8}), vtt(v8_.inj_raw, bf, {c.hc_count, kV8}),
                vtt(nw_addr, bf, {HC_H}),
                vtt(h_out, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_bf16_gaudi2"), t, vsrf(cbp), {2 * kV8, 1, 1, 1, 1}, 0, 2 * kV8,
                           s_moe, moe_wait_cnt, final_sig);
            return 2 * kV8;
        }
    }
    const DirectTpcTensor t[] = {
        vtt(v8_.mlp_ys, bf, {H, J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
        vtt(v8_.mlp_sh_dn, bf, {H, kV8}), vtt(v8_.mlp_sh_gate, bf, {1, kV8}),
        vtt(h_mid, bf, {HC_H, kV8}), vtt(v8_.inj_raw, bf, {c.hc_count, kV8}),
        vtt(h_out, bf, {HC_H, kV8}),
    };
    P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_bf16_gaudi2"), t, {}, {H / 128, kV8, 1, 1, 1}, 0, 20,
                   s_moe, moe_wait_cnt, final_sig);
    return 20u;
}

DirectPlan& Qwen4ExpDirect::get_v8_embed_plan() {
    if (v8_embed_plan_) return *v8_embed_plan_;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t emb_addr = m_.w_.arena().address() + m_.w_.at("embed").offset;
    const DirectTpcTensor t[] = {
        vtt(emb_addr, DType::BF16, {c.hidden, c.vocab}),
        vtt(v8_ctrl_dev_.address() + kV8OffIds, DType::I32, {kV8}),
        vtt(v8_.h0, DType::BF16, {c.hc_hidden(), kV8}),
    };
    P->add_tpc_grid(isa_.at("q4e_embed_hc_bf16_gaudi2"), t, {}, {c.hidden / 128, kV8, 1, 1, 1}, 0, 20, -1, 0, -1);
    P->prepare();
    v8_embed_plan_ = std::move(P);
    return *v8_embed_plan_;
}

DirectPlan& Qwen4ExpDirect::get_v8_ple_plan(uint32_t /*slot*/, int side) {
    if (!v8_ple_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
        const auto bf = DType::BF16, i32 = DType::I32;
        const auto seps = vsrf(c.eps);
        int nsob = 0;

        const int s_kv = nsob++;
        const auto& tk = mme_.at("v8_ple_key");
        const auto& tv = mme_.at("v8_ple_val");
        const uint64_t ple_addr = v8_ctrl_dev_.address() + kV8OffPle;
        P->add_mme(tk, ple_addr, W("ple.key_proj"), v8_.ple_k, 0, -1, 0, s_kv);
        P->add_mme(tv, ple_addr, W("ple.value_proj"), v8_.ple_v, 0, -1, 0, s_kv);
        const uint32_t kv_cnt = tk.signal_count + tv.signal_count;

        const int s_nq = nsob++;
        {
            const DirectTpcTensor t[] = {vtt(v8_.h0, bf, {HC_H, kV8}), vtt(W("ple.norm_query"), bf, {HC_H}), vtt(v8_.ple_qn, bf, {HC_H, kV8})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24, -1, 0, s_nq);
        }
        {
            const DirectTpcTensor t[] = {vtt(v8_.ple_k, bf, {HC_H, kV8}), vtt(W("ple.norm_key"), bf, {HC_H}), vtt(v8_.ple_kn, bf, {HC_H, kV8})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24, s_kv, kv_cnt, s_nq);
        }
        const int s_gv = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.ple_kn, bf, {HC_H, kV8}), vtt(v8_.ple_qn, bf, {HC_H, kV8}),
                vtt(v8_.ple_v, bf, {H, kV8}), vtt(v8_.ple_gv, bf, {HC_H, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_ple_gate_bf16_gaudi2"), t, {}, {4, kV8, 1, 1, 1}, 1, kV8, s_nq, 48, s_gv);
        }
        const int s_gvn = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.ple_gv, bf, {HC_H, kV8}), vtt(W("ple.norm_conv"), bf, {HC_H}), vtt(v8_ple_gvn_.address(), bf, {HC_H, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24, s_gv, kV8, s_gvn);
        }
        if (v8_tree_ready_) {
            const DirectTpcTensor t[] = {
                vtt(v8_ple_gvn_.address(), bf, {HC_H, kV8}), vtt(v8_.ple_gv, bf, {HC_H, kV8}), vtt(v8_.h0, bf, {HC_H, kV8}),
                vtt(m_.ple_conv_[side].address(), bf, {HC_H, SL}), vtt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                vtt(v8_ctrl_dev_.address() + kV8OffPar, i32, {kV8}),
                vtt(v8_.h0, bf, {HC_H, kV8}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_ple_conv_v16_tree_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, 24, -1, 0xf, tags);
        } else {
            const DirectTpcTensor t[] = {
                vtt(v8_ple_gvn_.address(), bf, {HC_H, kV8}), vtt(v8_.ple_gv, bf, {HC_H, kV8}), vtt(v8_.h0, bf, {HC_H, kV8}),
                vtt(m_.ple_conv_[side].address(), bf, {HC_H, SL}), vtt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                vtt(v8_.h0, bf, {HC_H, kV8}), vtt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
            P->add_tpc_grid(isa_.at("q4e_ple_conv_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, 24, -1, 0xf, tags);
        }
        P->prepare();
        v8_ple_plan_ = std::move(P);
    }
    v8_ple_plan_->patch_addr(0, m_.ple_conv_[side].address());
    if (!v8_tree_ready_) v8_ple_plan_->patch_addr(1, m_.ple_conv_[1 - side].address());
    return *v8_ple_plan_;
}

DirectPlan& Qwen4ExpDirect::get_v8_gdn_plan(uint32_t /*slot*/, uint32_t L, int side, int ssm_side) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    auto it = v8_gdn_plans_.find(L);
    if (it == v8_gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const uint64_t qkv_c_addr = v8_gdn_qkv_c_.address() + uint64_t(gi) * kV8 * Cg * 2;
        const uint64_t raw_addr   = v8_gdn_raw_.address()   + uint64_t(gi) * kV8 * Cg * 2;
        const uint64_t ba_addr    = v8_gdn_ba_.address()    + uint64_t(gi) * kV8 * 2 * HV * 2;
        const uint64_t c_par      = v8_ctrl_dev_.address()  + kV8OffPar;
        int nsob = 0;

        // 1. Attention HC read (skip ahc.norm when fused into prev MoE combine; fuse row_quant_f8!)
        const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
        const bool gdn_qkvz_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v8_gdn_qkvz_f8");
        const bool gdn_qkvz_f8s = gdn_qkvz_f8 && v8_fuse_f8s_;
        const bool skip_ahc_norm = v8_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
        const int s_xa = nsob++;
        const uint32_t xa_cnt = v8_append_hc_read(*P, nsob, v8_.h0, Lw8(L, "ahc."), -1, 0, s_xa, true,
                                                  skip_ahc_norm, gdn_qkvz_f8, true);

        // 2. GDN projections (FP8 dense + fused f8s eliminates 36 rescale launches!)
        const int s_qkvz = nsob++;
        uint32_t qkvz_cnt = 0;
        const auto& t_ba = mme_.at("v8_gdn_ba");
        if (gdn_qkvz_f8) {
            int q_sob = s_xa;
            uint32_t q_cnt = xa_cnt;
            if (!v8_fuse_hc_q8_) {
                const int s_xq = nsob++;
                const DirectTpcTensor t[] = {vtt(v8_.x_in, bf, {H, kV8}), vtt(v8_.xq_f8, DType::F8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_xa, xa_cnt, s_xq);
                q_sob = s_xq; q_cnt = kV8;
            }
            const auto& t_qkvz = mme_.at("v8_gdn_qkvz_f8");
            static const bool want_ba_tpc = (std::getenv("G2E_Q4E_GDN_BA_TPC") &&
                                             std::string(std::getenv("G2E_Q4E_GDN_BA_TPC")) == "1");
            const bool use_ba_tpc = want_ba_tpc && isa_.count("q4e_gdn_ba_v8_bf16_gaudi2") != 0;
            if (gdn_qkvz_f8s) {
                P->add_mme(t_qkvz, v8_.xq_f8, fp8_q_addr(Lw8(L, "gdn.qkvz")), v8_.gdn_qkvz, 0, q_sob, q_cnt, s_qkvz);
                if (use_ba_tpc) {
                    const DirectTpcTensor tb[] = {
                        vtt(v8_.x_in, bf, {H, kV8}), vtt(W("gdn.ba"), bf, {H, 2 * HV}), vtt(ba_addr, bf, {2 * HV * kV8}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_gdn_ba_v8_bf16_gaudi2"), tb, {}, {kV8 / 4, 1, 1, 1, 1}, 0, kV8 / 4,
                                    q_sob, q_cnt, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + (kV8 / 4);
                } else {
                    P->add_mme(t_ba, v8_.x_in, W("gdn.ba"), ba_addr, 0, -1, 0, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
                }
            } else {
                const int s_qm = nsob++;
                P->add_mme(t_qkvz, v8_.xq_f8, fp8_q_addr(Lw8(L, "gdn.qkvz")), v8_.gdn_qkvz, 0, q_sob, q_cnt, s_qm);
                P->add_mme(t_ba,   v8_.x_in,  W("gdn.ba"),                   ba_addr,      0, -1,    0,     s_qkvz);
                {
                    const uint32_t Nq = Cg + HV * DV;
                    const DirectTpcTensor t[] = {
                        vtt(v8_.gdn_qkvz, bf, {Nq, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                        vtt(fp8_sint_addr(Lw8(L, "gdn.qkvz")), f32, {Nq}), vtt(v8_.gdn_qkvz, bf, {Nq, kV8}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                                    s_qm, t_qkvz.signal_count, s_qkvz);
                }
                qkvz_cnt = t_ba.signal_count + 24u;
            }
        } else {
            const auto& t_qkvz = mme_.at("v8_gdn_qkvz");
            P->add_mme(t_qkvz, v8_.x_in, W("gdn.qkvz"), v8_.gdn_qkvz, 0, s_xa, xa_cnt, s_qkvz);
            P->add_mme(t_ba,   v8_.x_in, W("gdn.ba"),   ba_addr,      0, -1,   0,      s_qkvz);
            qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
        }

        // 3. Tree/Linear Causal conv1d (T=8) + SiLU + save raw qkv for path commit (tag 0 = conv_in)
        const int s_conv = nsob++;
        if (v8_tree_ready_) {
            if (gdn_qkvz_f8s) {
                const DirectTpcTensor t[] = {
                    vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                    vtt(v8_.xq_sc, f32, {64, kV8}),
                    vtt(fp8_sint_addr(Lw8(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                    vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                    vtt(W("gdn.conv"), bf, {Cg, KC}),
                    vtt(c_par, i32, {kV8}),
                    vtt(qkv_c_addr, bf, {Cg, kV8}),
                    vtt(raw_addr, bf, {Cg, kV8}),
                };
                const int tags[] = {-1, -1, -1, 0, -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
            } else {
                const DirectTpcTensor t[] = {
                    vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                    vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                    vtt(W("gdn.conv"), bf, {Cg, KC}),
                    vtt(c_par, i32, {kV8}),
                    vtt(qkv_c_addr, bf, {Cg, kV8}),
                    vtt(raw_addr, bf, {Cg, kV8}),
                };
                const int tags[] = {-1, 0, -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
            }
        } else {
            const int32_t mode0 = 0;
            const DirectTpcTensor t[] = {
                vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                vtt(W("gdn.conv"), bf, {Cg, KC}),
                vtt(qkv_c_addr, bf, {Cg, kV8}),
                vtt(raw_addr, bf, {Cg, kV8}),
                vtt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                vtt(v8_ctrl_dev_.address() + kV8OffAcc, i32, {1}),
            };
            const int tags[] = {-1, 0, -1, -1, -1, 1, -1};
            P->add_tpc_grid(isa_.at("q4e_gdn_conv_v8_bf16_gaudi2"), t, vsrf(mode0), {Cg / 128, 1, 1, 1, 1},
                            0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
        }

        // 4. MME FP32 Chunkwise-8 Tree/Linear GDN (tag 2 = gdn_ssm on operand B of v8_gdn_skq!)
        const uint64_t kq_addr   = v8_gdn_kq_.address()   + uint64_t(gi) * HV * 16 * DK * 4;
        const uint64_t u_addr    = v8_gdn_u_.address()    + uint64_t(gi) * HV * 8  * DV * 4;
        const uint64_t meta_addr = v8_gdn_meta_.address() + uint64_t(gi) * HV * 576 * 4;

        const int s_c8p = nsob++;
        const uint32_t prep_tpcs = v8_tree_ready_ ? c.lin_k_heads : 24u;
        if (v8_tree_ready_) {
            const DirectTpcTensor t[] = {
                vtt(qkv_c_addr, bf, {Cg, kV8}),
                vtt(ba_addr, bf, {2 * HV, kV8}),
                vtt(W("gdn.neg_a"), f32, {HV}),
                vtt(W("gdn.dt_bias"), f32, {HV}),
                vtt(c_par, i32, {kV8}),
                vtt(kq_addr, f32, {DK, 16, HV}),
                vtt(meta_addr, f32, {576, HV}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_prep_f32_gaudi2"), t, {}, {c.lin_k_heads, 1, 1, 1, 1},
                            0, c.lin_k_heads, s_conv, 24, s_c8p);
        } else {
            const DirectTpcTensor t[] = {
                vtt(qkv_c_addr, bf, {Cg, kV8}),
                vtt(ba_addr, bf, {2 * HV, kV8}),
                vtt(W("gdn.neg_a"), f32, {HV}),
                vtt(W("gdn.dt_bias"), f32, {HV}),
                vtt(kq_addr, f32, {DK, 16, HV}),
                vtt(meta_addr, f32, {192, HV}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk8_prep_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                            0, 24, s_conv, 24, s_c8p);
        }
        const int s_skq = nsob++;
        const auto& t_skq = mme_.at("v8_gdn_skq");
        P->add_mme(t_skq, kq_addr, m_.gdn_ssm_[ssm_side][gi].address(), v8_.gdn_pr, 0, s_c8p, prep_tpcs, s_skq, {-1, 2, -1, -1});

        const int s_ssm = nsob++;
        if (v8_tree_ready_) {
            if (gdn_qkvz_f8s) {
                const DirectTpcTensor t[] = {
                    vtt(v8_.gdn_pr, f32, {DV, 16, HV}),
                    vtt(qkv_c_addr, bf, {Cg, kV8}),
                    vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                    vtt(v8_.xq_sc, f32, {64, kV8}),
                    vtt(fp8_sint_addr(Lw8(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                    vtt(meta_addr, f32, {576, HV}),
                    vtt(W("gdn.norm"), bf, {DV}),
                    vtt(c_par, i32, {kV8}),
                    vtt(u_addr, f32, {DV, 8, HV}),
                    vtt(v8_.attn_gated, bf, {HV * DV, kV8}),
                };
                P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, vsrf(c.eps), {HV, 1, 1, 1, 1},
                                0, 24, s_skq, t_skq.signal_count, s_ssm);
            } else {
                const DirectTpcTensor t[] = {
                    vtt(v8_.gdn_pr, f32, {DV, 16, HV}),
                    vtt(qkv_c_addr, bf, {Cg, kV8}),
                    vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                    vtt(meta_addr, f32, {576, HV}),
                    vtt(W("gdn.norm"), bf, {DV}),
                    vtt(c_par, i32, {kV8}),
                    vtt(u_addr, f32, {DV, 8, HV}),
                    vtt(v8_.attn_gated, bf, {HV * DV, kV8}),
                };
                P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_bf16_gaudi2"), t, vsrf(c.eps), {HV, 1, 1, 1, 1},
                                0, 24, s_skq, t_skq.signal_count, s_ssm);
            }
        } else {
            const DirectTpcTensor t[] = {
                vtt(v8_.gdn_pr, f32, {DV, 16, HV}),
                vtt(qkv_c_addr, bf, {Cg, kV8}),
                vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}),
                vtt(meta_addr, f32, {192, HV}),
                vtt(W("gdn.norm"), bf, {DV}),
                vtt(u_addr, f32, {DV, 8, HV}),
                vtt(v8_.attn_gated, bf, {HV * DV, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk8_solve_bf16_gaudi2"), t, vsrf(c.eps), {HV, 1, 1, 1, 1},
                            0, 24, s_skq, t_skq.signal_count, s_ssm);
        }

        // 5. GDN out_proj -> fused FP8 rescale + HC inject + next mhc.norm into v8_.h1 & v8_.hn
        const int s_ya = nsob++;
        uint32_t ya_cnt = 0;
        const bool gdn_out_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v8_out_6144_f8");
        const bool gdn_out_f8s = gdn_out_f8 && v8_fuse_f8s_;
        if (gdn_out_f8) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {vtt(v8_.attn_gated, bf, {HV * DV, kV8}), vtt(v8_.xq_f8, DType::F8, {HV * DV, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_ssm, 24, s_oq);
            }
            const auto& t_out = mme_.at("v8_out_6144_f8");
            if (gdn_out_f8s) {
                P->add_mme(t_out, v8_.xq_f8, fp8_q_addr(Lw8(L, "gdn.out")), v8_.y_out, 0, s_oq, kV8, s_ya);
                ya_cnt = t_out.signal_count;
            } else {
                const int s_om = nsob++;
                P->add_mme(t_out, v8_.xq_f8, fp8_q_addr(Lw8(L, "gdn.out")), v8_.y_out, 0, s_oq, kV8, s_om);
                {
                    const DirectTpcTensor t[] = {
                        vtt(v8_.y_out, bf, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                        vtt(fp8_sint_addr(Lw8(L, "gdn.out")), f32, {H}), vtt(v8_.y_out, bf, {H, kV8}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                                    s_om, t_out.signal_count, s_ya);
                }
                ya_cnt = 24u;
            }
        } else {
            const auto& t_out = mme_.at("v8_out_6144");
            P->add_mme(t_out, v8_.attn_gated, W("gdn.out"), v8_.y_out, 0, s_ssm, 24, s_ya);
            ya_cnt = t_out.signal_count;
        }

        const int s_hmid = nsob++;
        uint32_t hmid_cnt = 24u;
        if (gdn_out_f8s && v8_fuse_hc_f8_) {
            const DirectTpcTensor t[] = {
                vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_sint_addr(Lw8(L, "gdn.out")), f32, {H}),
                vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
                vtt(v8_.xq_f8, DType::F8, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, vsrf(c.eps), {kV8, 1, 1, 1, 1}, 0, kV8,
                            s_ya, ya_cnt, s_hmid);
            hmid_cnt = kV8;
        } else if (gdn_out_f8s) {
            const DirectTpcTensor t[] = {
                vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_sint_addr(Lw8(L, "gdn.out")), f32, {H}),
                vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, vsrf(c.eps), {4 * kV8, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        } else {
            const DirectTpcTensor t[] = {
                vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, vsrf(c.eps), {4 * kV8, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        }

        // 6. MLP HC (norm already computed!) + Hybrid/3q MoE + optional DFlash2 tap capture
        const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
        if (tap_idx >= 0) {
            const int s_done = nsob++;
            const uint32_t done_cnt = v8_append_moe(*P, nsob, L, v8_.h1, v8_.h0, s_hmid, hmid_cnt, s_done, true);
            const int32_t ti = int32_t(tap_idx);
            const DirectTpcTensor t[] = {
                vtt(v8_.h0, bf, {HC_H, kV8}),
                vtt(m_.taps_dev_.address(), bf, {5 * H, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, vsrf(ti), {H / 128, kV8, 1, 1, 1}, 0, 20, s_done, done_cnt, -1);
        } else {
            v8_append_moe(*P, nsob, L, v8_.h1, v8_.h0, s_hmid, hmid_cnt, -1, true);
        }

        P->prepare();
        it = v8_gdn_plans_.emplace(L, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, m_.gdn_conv_[side][gi].address());
    if (!v8_tree_ready_) ref.patch_addr(1, m_.gdn_conv_[1 - side][gi].address());
    ref.patch_addr(2, m_.gdn_ssm_[ssm_side][gi].address());
    return ref;
}

void Qwen4ExpDirect::append_v8_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t slot, uint32_t L, int side,
                                              uint32_t dense_S, uint32_t sparse_NB) {
    const auto key = std::make_tuple(slot, L, side, dense_S, sparse_NB);
    if (auto it = v8_qsa_attn_plans_.find(key); it != v8_qsa_attn_plans_.end()) {
        for (auto& p : it->second) chain.push_back(p.get());
        return;
    }
    if (v8_qsa_attn_plans_.size() >= 72) {
        for (auto it = v8_qsa_attn_plans_.begin(); it != v8_qsa_attn_plans_.end(); ) {
            if (std::get<0>(it->first) != slot || std::get<3>(it->first) != dense_S || std::get<4>(it->first) != sparse_NB)
                it = v8_qsa_attn_plans_.erase(it);
            else ++it;
        }
    }
    std::vector<std::unique_ptr<DirectPlan>> plans;
    const auto& c = m_.cfg_;
    const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t G = NH / KV;  // 12
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_;
    const uint32_t cap_blk = cap / c.indexer_compress;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
    const uint64_t qkv_idx_addr = v8_qsa_qkv_idx_.address() + uint64_t(qi) * kV8 * (QKV_W + IDX_W) * 2;
    const uint64_t c_rows     = v8_ctrl_dev_.address() + kV8OffRows;
    const uint64_t c_pos0     = v8_ctrl_dev_.address() + kV8OffPos0;
    const uint64_t c_anc_mask = v8_ctrl_dev_.address() + kV8OffAncMask;
    const uint64_t c_cos      = v8_ctrl_dev_.address() + kV8OffCos;
    const uint64_t c_sin      = v8_ctrl_dev_.address() + kV8OffSin;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = vsrf(c.eps);
    const auto& t_qkv = mme_.at("v8_qsa_qkv_idx");
    const auto& t_out = mme_.at("v8_out_6144");
    const uint64_t kc_addr = m_.k_cache_[qi].address();
    const uint64_t vc_addr = m_.v_cache_[qi].address();

    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
    const bool qsa_qkv_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v8_qsa_qkv_idx_f8");
    const bool skip_ahc_norm = v8_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
    const int x_xa = nsob++;
    const uint32_t xa_cnt = v8_append_hc_read(*P, nsob, v8_.h0, Lw8(L, "ahc."), -1, 0, x_xa, true,
                                              skip_ahc_norm, qsa_qkv_f8, !qsa_qkv_f8);

    const int x_qkv = nsob++;
    uint32_t qkv_cnt = 0;
    if (qsa_qkv_f8) {
        int q_sob = x_xa;
        uint32_t q_cnt = xa_cnt;
        if (!v8_fuse_hc_q8_) {
            const int x_xq = nsob++;
            const DirectTpcTensor t[] = {vtt(v8_.x_in, bf, {H, kV8}), vtt(v8_.xq_f8, DType::F8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, x_xa, xa_cnt, x_xq);
            q_sob = x_xq; q_cnt = kV8;
        }
        const int x_qm = nsob++;
        const auto& t_qkv_f8 = mme_.at("v8_qsa_qkv_idx_f8");
        P->add_mme(t_qkv_f8, v8_.xq_f8, fp8_q_addr(Lw8(L, "attn.qkv_idx")), qkv_idx_addr, 0, q_sob, q_cnt, x_qm);
        {
            const uint32_t Nq = QKV_W + IDX_W;
            const DirectTpcTensor t[] = {
                vtt(qkv_idx_addr, bf, {Nq, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                vtt(fp8_sint_addr(Lw8(L, "attn.qkv_idx")), f32, {Nq}), vtt(qkv_idx_addr, bf, {Nq, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                            x_qm, t_qkv_f8.signal_count, x_qkv);
        }
        qkv_cnt = 24u;
    } else {
        P->add_mme(t_qkv, v8_.x_in, W("attn.qkv_idx"), qkv_idx_addr, 0, x_xa, xa_cnt, x_qkv);
        qkv_cnt = t_qkv.signal_count;
    }

    int x_isc_st = -1;
    uint32_t isc_st_cnt = 0;
    const bool use_stree_overlap = (sparse_NB != 0 && v8_sparse_tree_);
    if (use_stree_overlap) {
        // Overlap MME v8_idx_NB with TPC attn_qkv_prep + kv_commit + qpack!
        const int x_iq = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV8}),
                vtt(W("attn.idx_qn"), bf, {ID}),
                vtt(c_cos, f32, {32, kV8}), vtt(c_sin, f32, {32, kV8}),
                vtt(v8_.qsa_idx_q, bf, {ID, INH, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_qonly_bf16_gaudi2"), t, seps, {kV8, 1, 1, 1, 1}, 0, kV8,
                            x_qkv, qkv_cnt, x_iq);
        }
        const auto& t_idx = mme_.at("v8_idx_" + std::to_string(sparse_NB));
        x_isc_st = nsob++;
        P->add_mme(t_idx, v8_.qsa_idx_q, m_.idx_blk_k_[qi].address(), v8_idx_sc_.address(), 0, x_iq, kV8, x_isc_st);
        isc_st_cnt = t_idx.signal_count;
    }

    const int x_prep = nsob++;
    {
        DirectTpcTensor t_str[9] = {
            vtt(qkv_idx_addr, bf, {QKV_W, kV8}),
            vtt(W("attn.q_norm"), bf, {D}), vtt(W("attn.k_norm"), bf, {D}),
            vtt(c_cos, f32, {32, kV8}), vtt(c_sin, f32, {32, kV8}),
            vtt(v8_.qsa_q, bf, {D, NH, kV8}), vtt(v8_.qsa_gate, bf, {NH * D, kV8}),
            vtt(v8_.qsa_k_new, bf, {D, kV8, KV}), vtt(v8_.qsa_v_new, bf, {D, kV8, KV}),
        };
        t_str[0].strides[0] = 1;
        t_str[0].strides[1] = QKV_W + IDX_W;
        P->add_tpc_grid(isa_.at("attn_qkv_prep_bf16_gaudi2"), t_str, seps, {kV8, 1, 1, 1, 1}, 0, kV8,
                        use_stree_overlap ? -1 : x_qkv, use_stree_overlap ? 0u : qkv_cnt, x_prep,
                        0xf, {}, 0, {}, use_stree_overlap ? kV8 : 0u);
    }

    auto append_qsa_out = [&](DirectPlan& Po, int& sob, int wait_pv, uint32_t wait_pv_cnt) {
        const bool qsa_out_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v8_out_6144_f8");
        const bool qsa_out_f8s = qsa_out_f8 && v8_fuse_f8s_;
        if (qsa_out_f8s) {
            const int s_oq = sob++;
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_.qsa_pv, bf, {D, G * kV8, KV}), vtt(v8_.qsa_gate, bf, {NH * D, kV8}),
                    vtt(v8_.xq_f8, DType::F8, {NH * D, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                };
                Po.add_tpc_grid(isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8,
                                wait_pv, wait_pv_cnt, s_oq);
            }
            const int x_ya = sob++;
            const auto& t_out_f8 = mme_.at("v8_out_6144_f8");
            Po.add_mme(t_out_f8, v8_.xq_f8, fp8_q_addr(Lw8(L, "attn.o")), v8_.y_out, 0, s_oq, kV8, x_ya);
            if (v8_fuse_hc_f8_) {
                const DirectTpcTensor t[] = {
                    vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                    vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_sint_addr(Lw8(L, "attn.o")), f32, {H}),
                    vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                    vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
                    vtt(v8_.xq_f8, DType::F8, {HC_H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                };
                Po.add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {kV8, 1, 1, 1, 1}, 0, kV8,
                                x_ya, t_out_f8.signal_count, -1);
            } else {
                const DirectTpcTensor t[] = {
                    vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                    vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_sint_addr(Lw8(L, "attn.o")), f32, {H}),
                    vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                    vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
                };
                Po.add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24,
                                x_ya, t_out_f8.signal_count, -1);
            }
        } else {
            const int s_gt = sob++;
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_.qsa_pv, bf, {D, G * kV8, KV}), vtt(v8_.qsa_gate, bf, {NH * D, kV8}), vtt(v8_.attn_gated, bf, {NH * D, kV8}),
                };
                Po.add_tpc_grid(isa_.at("q4e_qsa_gate_v8_bf16_gaudi2"), t, {}, {NH * 2 * kV8, 1, 1, 1, 1}, 0, 24,
                                wait_pv, wait_pv_cnt, s_gt);
            }
            const int x_ya = sob++;
            uint32_t ya_cnt = 0;
            if (qsa_out_f8) {
                const int x_oq = sob++;
                {
                    const DirectTpcTensor t[] = {vtt(v8_.attn_gated, bf, {NH * D, kV8}), vtt(v8_.xq_f8, DType::F8, {NH * D, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
                    Po.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_gt, 24, x_oq);
                }
                const int x_om = sob++;
                const auto& t_out_f8 = mme_.at("v8_out_6144_f8");
                Po.add_mme(t_out_f8, v8_.xq_f8, fp8_q_addr(Lw8(L, "attn.o")), v8_.y_out, 0, x_oq, kV8, x_om);
                {
                    const DirectTpcTensor t[] = {
                        vtt(v8_.y_out, bf, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                        vtt(fp8_sint_addr(Lw8(L, "attn.o")), f32, {H}), vtt(v8_.y_out, bf, {H, kV8}),
                    };
                    Po.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                                    x_om, t_out_f8.signal_count, x_ya);
                }
                ya_cnt = 24u;
            } else {
                Po.add_mme(t_out, v8_.attn_gated, W("attn.o"), v8_.y_out, 0, s_gt, 24, x_ya);
                ya_cnt = t_out.signal_count;
            }
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                    vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                    vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
                };
                Po.add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24,
                                x_ya, ya_cnt, -1);
            }
        }
    };

    if (sparse_NB == 0) {
        // Dense QSA (Tree & Linear): defer q4e_qsa_idx_commit to commit_verify so rejected tree branches
        // NEVER pollute idx_blk_k_ AND we save ~0.25 ms during verify!
        const int x_kv = nsob++;
        uint32_t kv_sig_cnt = kV8 + 24u;
        if (!v8_tree_ready_) {
            const DirectTpcTensor t[] = {
                vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV8}),
                vtt(W("attn.idx_qn"), bf, {ID}), vtt(W("attn.idx_kn"), bf, {ID}),
                vtt(c_cos, f32, {32, kV8}), vtt(c_sin, f32, {32, kV8}),
                vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                vtt(c_pos0, i32, {1}),
                vtt(v8_.qsa_idx_q, bf, {ID, INH, kV8}),
                vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1,
                            x_qkv, qkv_cnt, x_kv);
            kv_sig_cnt += 1u;
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_k_new, bf, {D, kV8, KV}), vtt(v8_.qsa_v_new, bf, {D, kV8, KV}),
                vtt(c_rows, i32, {kV8}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV8, 1, 1, 1}, 1, kV8, x_prep, kV8, x_kv);
        }
        const uint32_t S = dense_S;
        {
            const DirectTpcTensor t[] = {vtt(v8_.qsa_q, bf, {D, NH, kV8}), vtt(v8_.qsa_qkv, bf, {D, G * kV8, KV})};
            P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * kV8, 1, 1, 1, 1}, 0, 24,
                            -1, 0, x_kv);
        }
        const auto& t_qk = mme_.at("v8_qk_" + std::to_string(S));
        const auto& t_pv = mme_.at("v8_pv_" + std::to_string(S));
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t q_stride  = uint64_t(G * kV8) * D * 2;
        const uint64_t sc_stride = uint64_t(G * kV8) * S * 2;

        const int x_qk = nsob++;
        P->add_mme(t_qk, v8_.qsa_qkv, kc_addr, v8_.qsa_sc, 0, x_kv, kv_sig_cnt, x_qk);
        P->add_mme(t_qk, v8_.qsa_qkv + q_stride, kc_addr + kv_stride, v8_.qsa_sc + sc_stride, 0, -1, 0, x_qk);

        const int x_sm = nsob++;
        if (v8_tree_ready_) {
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_sc, bf, {S, G * kV8, KV}), vtt(c_pos0, i32, {1}),
                vtt(c_anc_mask, i32, {kV8}), vtt(v8_.qsa_probs, bf, {S, G * kV8, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_v16_tree_bf16_gaudi2"), t, {}, {NH * kV8, 1, 1, 1, 1}, 0, 24,
                            x_qk, 2 * t_qk.signal_count, x_sm);
        } else {
            const int32_t use_mask = 0;
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_sc, bf, {S, G * kV8, KV}), vtt(c_pos0, i32, {1}), vtt(v8_.qsa_probs, bf, {S, G * kV8, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_v8_bf16_gaudi2"), t, vsrf(use_mask), {NH * kV8, 1, 1, 1, 1}, 0, 24,
                            x_qk, 2 * t_qk.signal_count, x_sm);
        }
        const int x_pv = nsob++;
        P->add_mme(t_pv, v8_.qsa_probs, vc_addr, v8_.qsa_pv, 0, x_sm, 24, x_pv);
        P->add_mme(t_pv, v8_.qsa_probs + sc_stride, vc_addr + kv_stride, v8_.qsa_pv + q_stride, 0, -1, 0, x_pv);

        append_qsa_out(*P, nsob, x_pv, 2 * t_pv.signal_count);
        P->prepare();
        plans.push_back(std::move(P));
    } else if (v8_sparse_tree_) {
        // 1-Plan O(1) Long-Context Batched Sparse Tree QSA (pos > 2048 up to 64K+, full 8-node 0Tr-FGCB-Tree!):
        // Reuses ON-CHIP SRAM s_.qsa_sel_k/v & existing v8_qk_2048/v8_pv_2048 MMEs, with overlapped v8_idx_NB!
        const uint32_t NB = sparse_NB;
        const uint32_t S  = 2048u;
        const int x_kv_ready = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_k_new, bf, {D, kV8, KV}), vtt(v8_.qsa_v_new, bf, {D, kV8, KV}),
                vtt(c_rows, i32, {kV8}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV8, 1, 1, 1}, 1, kV8,
                            x_prep, kV8, x_kv_ready);
        }
        {
            const DirectTpcTensor t[] = {vtt(v8_.qsa_q, bf, {D, NH, kV8}), vtt(v8_.qsa_qkv, bf, {D, G * kV8, KV})};
            P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * kV8, 1, 1, 1, 1}, 0, 24,
                            -1, 0, x_kv_ready);
        }

        const uint32_t nbg = NB / 64u;
        const uint32_t smax_tpcs = std::min<uint32_t>(24u, nbg);
        const int x_bmax = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_idx_sc_.address(), f32, {NB, INH, kV8}),
                vtt(c_pos0, i32, {1}),
                vtt(v8_bsc_.address(), f32, {NB, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_score_v16_max_gaudi2"), t, {}, {nbg, 1, 1, 1, 1}, 0, smax_tpcs,
                            x_isc_st, isc_st_cnt, x_bmax);
        }
        if (vc_sc32_buf_.size() && isa_.count("q4e_df2_vc_bsc_pool_gaudi2") && NB >= 512u && (NB % 512u == 0u)) {
            const int vc_slot = (qi == 5u) ? 0 : ((qi == 7u) ? 1 : ((qi == 9u) ? 2 : -1));
            if (vc_slot >= 0) {
                struct { int32_t slot; int32_t pmode; } vc_prm{vc_slot, vc_pool_mode_};
                const DirectTpcTensor tvp[] = {
                    vtt(v8_bsc_.address(), f32, {NB, 1}),
                    vtt(vc_sc32_buf_.address(), f32, {vc_max_b32_, 3}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_vc_bsc_pool_gaudi2"), tvp, vsrf(vc_prm),
                                {NB / 512u, 1, 1, 1, 1}, 0, std::min<uint32_t>(24u, NB / 512u),
                                x_bmax, smax_tpcs, -1);
            }
        }
        const int x_utk = nsob++;
        static const uint32_t utk_par_min_nb = []() {
            const char* e = std::getenv("G2E_Q4E_UTK_PAR_MIN_NB");
            return (e && *e) ? uint32_t(std::max(1024, std::atoi(e))) : 4096u;
        }();
        if (utk_par_ready_ && NB >= utk_par_min_nb) {
            const uint64_t ub = utk_scr_addr_;
            const int x_uh = nsob++, x_ur = nsob++, x_us = nsob++;
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_bsc_.address(), f32, {NB, 1}),
                    vtt(c_pos0, i32, {1}),
                    vtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                                x_bmax, smax_tpcs, x_uh);
            }
            {
                const int32_t nb_i32 = int32_t(NB);
                const DirectTpcTensor t[] = {
                    vtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                    vtt(c_pos0, i32, {1}),
                    vtt(ub + kUtkOffMeta, i32, {128}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_reduce_gaudi2"), t, vsrf(nb_i32), {1, 1, 1, 1, 1}, 0, 1,
                                x_uh, 24, x_ur);
            }
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_bsc_.address(), f32, {NB, 1}),
                    vtt(ub + kUtkOffMeta, i32, {128}),
                    vtt(ub + kUtkOffCandGt, i32, {2048}),
                    vtt(ub + kUtkOffEqIdx, i32, {67584}),
                    vtt(ub + kUtkOffEqOrd, i32, {67584}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                                x_ur, 1, x_us);
            }
            {
                const DirectTpcTensor t[] = {
                    vtt(ub + kUtkOffMeta, i32, {128}),
                    vtt(ub + kUtkOffCandGt, i32, {2048}),
                    vtt(ub + kUtkOffEqIdx, i32, {67584}),
                    vtt(ub + kUtkOffEqOrd, i32, {67584}),
                    vtt(s_.qsa_topb, i32, {512}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                                x_us, 24, x_utk);
            }
        } else {
            const DirectTpcTensor t[] = {
                vtt(v8_bsc_.address(), f32, {NB, 1}),
                vtt(c_pos0, i32, {1}),
                vtt(s_.qsa_topb, i32, {512}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_union_topk_v16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                            x_bmax, smax_tpcs, x_utk);
        }
        {
            const DirectTpcTensor t[] = {
                vtt(s_.qsa_topb, i32, {512}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
                vtt(v8_.qsa_k_new, bf, {D, kV8, KV}), vtt(v8_.qsa_v_new, bf, {D, kV8, KV}),
                vtt(c_pos0, i32, {1}),
                vtt(s_.qsa_sel_k, bf, {D, S, KV}), vtt(s_.qsa_sel_v, bf, {D, S, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_v16_tree_bf16_gaudi2"), t, {}, {512, KV, 1, 1, 1}, 0, 24,
                            x_utk, 1, x_kv_ready);
        }

        const auto& t_qk = mme_.at("v8_qk_2048");
        const auto& t_pv = mme_.at("v8_pv_2048");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t q_stride   = uint64_t(G * kV8) * D * 2;
        const uint64_t sc_stride  = uint64_t(G * kV8) * S * 2;

        const int x_qk = nsob++;
        P->add_mme(t_qk, v8_.qsa_qkv, s_.qsa_sel_k, v8_.qsa_sc, 0, x_kv_ready, kV8 + 24 + 24, x_qk);
        P->add_mme(t_qk, v8_.qsa_qkv + q_stride, s_.qsa_sel_k + sel_stride, v8_.qsa_sc + sc_stride, 0, -1, 0, x_qk);

        const int x_sm = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_sc, bf, {S, G * kV8, KV}), vtt(c_pos0, i32, {1}),
                vtt(c_anc_mask, i32, {kV8}), vtt(v8_.qsa_probs, bf, {S, G * kV8, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2"), t, {}, {NH * kV8, 1, 1, 1, 1}, 0, 24,
                            x_qk, 2 * t_qk.signal_count, x_sm);
        }
        const int x_pv = nsob++;
        P->add_mme(t_pv, v8_.qsa_probs, s_.qsa_sel_v, v8_.qsa_pv, 0, x_sm, 24, x_pv);
        P->add_mme(t_pv, v8_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, v8_.qsa_pv + q_stride, 0, -1, 0, x_pv);

        append_qsa_out(*P, nsob, x_pv, 2 * t_pv.signal_count);
        P->prepare();
        plans.push_back(std::move(P));
    } else {
        // Legacy fallback: 4-plan serial sparse QSA (only when v8_sparse_tree_ disabled)
        const uint32_t NB = sparse_NB;
        const uint32_t S = 2176;
        const int x_iprep = nsob++;
        {
            const DirectTpcTensor t[] = {
                vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV8}),
                vtt(W("attn.idx_qn"), bf, {ID}), vtt(W("attn.idx_kn"), bf, {ID}),
                vtt(c_cos, f32, {32, kV8}), vtt(c_sin, f32, {32, kV8}),
                vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                vtt(c_pos0, i32, {1}),
                vtt(v8_.qsa_idx_q, bf, {ID, INH, kV8}),
                vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1,
                            x_qkv, qkv_cnt, x_iprep);
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.qsa_k_new, bf, {D, kV8, KV}), vtt(v8_.qsa_v_new, bf, {D, kV8, KV}),
                vtt(c_rows, i32, {kV8}),
                vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV8, 1, 1, 1}, 1, kV8, x_prep, kV8, -1);
        }
        const auto& t_idx = mme_.at("v8_idx_" + std::to_string(NB));
        const int x_isc = nsob++;
        P->add_mme(t_idx, v8_.qsa_idx_q, m_.idx_blk_k_[qi].address(), v8_idx_sc_.address(), 0, x_iprep, 1, x_isc);
        {
            const uint32_t nbg = NB / 64;
            const DirectTpcTensor t[] = {
                vtt(v8_idx_sc_.address(), f32, {NB, INH, kV8}), vtt(c_pos0, i32, {1}), vtt(v8_bsc_.address(), f32, {NB, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_score_gaudi2"), t, {}, {nbg, kV8, 1, 1, 1}, 0, 24,
                            x_isc, t_idx.signal_count, -1);
        }
        P->prepare();
        plans.push_back(std::move(P));

        const auto& t_qk1 = mme_.at("d_qk1_2176");
        const auto& t_pv1 = mme_.at("d_pv1_2176");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t q1_stride  = uint64_t(G) * D * 2;
        const uint64_t sc1_stride = uint64_t(G) * S * 2;

        for (uint32_t half = 0; half < 2; ++half) {
            auto Ph = std::make_unique<DirectPlan>(*rt_);
            int hsob = 0;
            int prev_sig = -1;
            uint32_t prev_cnt = 0;
            for (uint32_t t = half * 4; t < (half + 1) * 4; ++t) {
                const uint64_t bsc_t  = v8_bsc_.address() + uint64_t(t) * NB * 4;
                const uint64_t pos_t  = c_rows + uint64_t(t) * 4;
                const uint64_t q_t    = v8_.qsa_q + uint64_t(t) * NH * D * 2;
                const uint64_t gate_t = v8_.qsa_gate + uint64_t(t) * NH * D * 2;
                const uint64_t ag_t   = v8_.attn_gated + uint64_t(t) * NH * D * 2;

                const int s_tk = hsob++;
                {
                    const DirectTpcTensor ts[] = {vtt(bsc_t, f32, {NB, 1}), vtt(s_.qsa_topb, i32, {c.block_topk()})};
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_topk512_gaudi2"), ts, {}, {1, 1, 1, 1, 1}, 0, 1,
                                     prev_sig, prev_cnt, s_tk);
                }
                const int s_ga = hsob++;
                {
                    const DirectTpcTensor ts[] = {
                        vtt(s_.qsa_topb, i32, {c.block_topk()}),
                        vtt(kc_addr, bf, {D, cap, KV}), vtt(vc_addr, bf, {D, cap, KV}),
                        vtt(pos_t, i32, {1}),
                        vtt(s_.qsa_sel_k, bf, {D, S, KV}), vtt(s_.qsa_sel_v, bf, {D, S, KV}),
                        vtt(s_.qsa_mask_tmp, bf, {S}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), ts, {}, {513, KV, 1, 1, 1}, 0, 24,
                                     s_tk, 1, s_ga);
                }
                const int s_qk = hsob++;
                Ph->add_mme(t_qk1, q_t, s_.qsa_sel_k, s_.qsa_sc, 0, s_ga, 24, s_qk);
                Ph->add_mme(t_qk1, q_t + q1_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc1_stride, 0, -1, 0, s_qk);

                const int s_sm = hsob++;
                {
                    const int32_t use_mask = 1;
                    const DirectTpcTensor ts[] = {
                        vtt(s_.qsa_sc, bf, {S, G, KV}), vtt(pos_t, i32, {1}), vtt(s_.qsa_probs, bf, {S, G, KV}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_sm_bf16_gaudi2"), ts, vsrf(use_mask), {NH, 1, 1, 1, 1}, 0, 24,
                                     s_qk, 2 * t_qk1.signal_count, s_sm);
                }
                const int s_pv = hsob++;
                Ph->add_mme(t_pv1, s_.qsa_probs, s_.qsa_sel_v, s_.qsa_pv, 0, s_sm, 24, s_pv);
                Ph->add_mme(t_pv1, s_.qsa_probs + sc1_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q1_stride, 0, -1, 0, s_pv);

                const bool is_last = (t + 1 == (half + 1) * 4);
                const int s_g1 = is_last ? -1 : hsob++;
                {
                    const DirectTpcTensor ts[] = {
                        vtt(s_.qsa_pv, bf, {D, G, KV}), vtt(gate_t, bf, {NH * D, 1}), vtt(ag_t, bf, {NH * D, 1}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_gate_bf16_gaudi2"), ts, {}, {NH * 2, 1, 1, 1, 1}, 0, 24,
                                     s_pv, 2 * t_pv1.signal_count, s_g1);
                }
                prev_sig = s_g1;
                prev_cnt = 24;
            }
            Ph->prepare();
            plans.push_back(std::move(Ph));
        }

        auto Po = std::make_unique<DirectPlan>(*rt_);
        int osob = 0;
        const int x_ya = osob++;
        uint32_t ya_cnt = 0;
        if (dec_f8 && fp8_dense_ready_ && mme_.count("v8_out_6144_f8")) {
            const int x_oq = osob++;
            {
                const DirectTpcTensor t[] = {vtt(v8_.attn_gated, bf, {NH * D, kV8}), vtt(v8_.xq_f8, DType::F8, {NH * D, kV8}), vtt(v8_.xq_sc, f32, {64, kV8})};
                Po->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, x_oq);
            }
            const int x_om = osob++;
            const auto& t_out_f8 = mme_.at("v8_out_6144_f8");
            Po->add_mme(t_out_f8, v8_.xq_f8, fp8_q_addr(Lw8(L, "attn.o")), v8_.y_out, 0, x_oq, kV8, x_om);
            {
                const DirectTpcTensor t[] = {
                    vtt(v8_.y_out, bf, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                    vtt(fp8_sint_addr(Lw8(L, "attn.o")), f32, {H}), vtt(v8_.y_out, bf, {H, kV8}),
                };
                Po->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV8, 1, 1, 1, 1}, 0, 24,
                                 x_om, t_out_f8.signal_count, x_ya);
            }
            ya_cnt = 24u;
        } else {
            Po->add_mme(t_out, v8_.attn_gated, W("attn.o"), v8_.y_out, 0, -1, 0, x_ya);
            ya_cnt = t_out.signal_count;
        }
        {
            const DirectTpcTensor t[] = {
                vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
                vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W("mhc.norm"), bf, {HC_H}),
                vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
            };
            Po->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV8, 1, 1, 1, 1}, 0, 24,
                             x_ya, ya_cnt, -1);
        }
        Po->prepare();
        plans.push_back(std::move(Po));
    }

    auto& vec = v8_qsa_attn_plans_[key];
    vec = std::move(plans);
    for (auto& p : vec) chain.push_back(p.get());
}

DirectPlan& Qwen4ExpDirect::get_v8_qsa_moe_plan(uint32_t L) {
    if (auto it = v8_qsa_moe_plans_.find(L); it != v8_qsa_moe_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
    if (tap_idx >= 0) {
        const int s_done = nsob++;
        const uint32_t done_cnt = v8_append_moe(*P, nsob, L, v8_.h1, v8_.h0, -1, 0, s_done, true);
        const int32_t ti = int32_t(tap_idx);
        const auto& c = m_.cfg_;
        const DirectTpcTensor t[] = {
            vtt(v8_.h0, DType::BF16, {c.hc_hidden(), kV8}),
            vtt(m_.taps_dev_.address(), DType::BF16, {5 * c.hidden, kV8}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, vsrf(ti), {c.hidden / 128, kV8, 1, 1, 1}, 0, 20, s_done, done_cnt, -1);
    } else {
        v8_append_moe(*P, nsob, L, v8_.h1, v8_.h0, -1, 0, -1, true);
    }
    P->prepare();
    auto& ref = *P;
    v8_qsa_moe_plans_[L] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_v8_head_plan(int mode) {
    const int idx = (mode == 2 && v8_topk64_ready_) ? 2 : (mode == 1 ? 1 : 0);
    if (v8_head_plan_[idx]) return *v8_head_plan_[idx];
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t lm_addr = m_.w_.arena().address() + m_.w_.at("lm_head").offset;
    int nsob = 0;

    static const bool lm_f8 = !(std::getenv("G2E_Q4E_LMHEAD_FP8") && std::string(std::getenv("G2E_Q4E_LMHEAD_FP8")) == "0");
    const bool use_lm_f8 = lm_f8 && fp8_dense_ready_ && mme_.count("v8_lmhead_f8");
    const int s_xf = nsob++;
    const uint32_t xf_cnt = v8_append_hc_read(*P, nsob, v8_.h0, "final_hc.", -1, 0, s_xf, false,
                                              v8_fuse_cb_norm_, use_lm_f8, !use_lm_f8);

    if (use_lm_f8) {
        int q_sob = s_xf;
        uint32_t q_cnt = xf_cnt;
        if (!v8_fuse_hc_q8_) {
            const int s_xq = nsob++;
            const DirectTpcTensor t[] = {
                vtt(v8_.x_in, DType::BF16, {c.hidden, kV8}),
                vtt(v8_.xq_f8, DType::F8, {c.hidden, kV8}),
                vtt(v8_.xq_sc, DType::F32, {64, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, s_xf, xf_cnt, s_xq);
            q_sob = s_xq; q_cnt = kV8;
        }
        const int s_lg = nsob++;
        const auto& t_lm = mme_.at("v8_lmhead_f8");
        P->add_mme(t_lm, v8_.xq_f8, fp8_q_addr("lm_head"), v8_logits_dev_.address(), 0, q_sob, q_cnt, s_lg);
        if (idx == 0) {
            const DirectTpcTensor t[] = {
                vtt(v8_logits_dev_.address(), DType::F32, {c.vocab, kV8}),
                vtt(v8_.xq_sc, DType::F32, {64, kV8}),
                vtt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, kV8, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        } else if (idx == 2) {
            constexpr uint64_t kValBytes = 256ull * 3ull * kV8 * 4ull;
            const uint64_t base_tk = v8_topk_dev_.address();
            const DirectTpcTensor t[] = {
                vtt(v8_logits_dev_.address(), DType::F32, {c.vocab, kV8}),
                vtt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
                vtt(v8_.xq_sc, DType::F32, {64, kV8}),
                vtt(base_tk, DType::F32, {256, 3, kV8}),
                vtt(base_tk + kValBytes, DType::I32, {256, 3, kV8}),
                vtt(base_tk + 2 * kValBytes, DType::F32, {64, 3, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3 * kV8, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        } else {
            const DirectTpcTensor t[] = {
                vtt(v8_logits_dev_.address(), DType::F32, {c.vocab, kV8}),
                vtt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
                vtt(v8_am_dev_.address(), DType::F32, {3, kV8}),
                vtt(v8_am_dev_.address() + 256, DType::I32, {3, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3 * kV8, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        }
    } else {
        const auto& t_lm = mme_.at("v8_lmhead");
        if (idx != 1) {
            P->add_mme(t_lm, v8_.x_in, lm_addr, v8_logits_dev_.address(), 0, s_xf, xf_cnt, -1);
        } else {
            const int s_lg = nsob++;
            P->add_mme(t_lm, v8_.x_in, lm_addr, v8_logits_dev_.address(), 0, s_xf, xf_cnt, s_lg);
            const DirectTpcTensor t[] = {
                vtt(v8_logits_dev_.address(), DType::F32, {c.vocab, kV8}),
                vtt(v8_am_dev_.address(), DType::F32, {3, kV8}),
                vtt(v8_am_dev_.address() + 256, DType::I32, {3, kV8}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_v8_f32_gaudi2"), t, {}, {3 * kV8, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        }
    }
    P->prepare();
    v8_head_plan_[idx] = std::move(P);
    return *v8_head_plan_[idx];
}

void Qwen4ExpDirect::append_v8_commit_plans(std::vector<DirectPlan*>& chain, uint32_t slot, int side, int ssm_side,
                                            uint32_t acc, bool need_qsa_idx, bool need_compact) {
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t KV = c.kv_heads, D = c.head_dim;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = c.heads * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_;
    const uint32_t cap_blk = cap / c.indexer_compress;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = vsrf(c.eps);
    const uint64_t c_pos0 = v8_ctrl_dev_.address() + kV8OffPos0;
    const uint64_t c_acc  = v8_ctrl_dev_.address() + kV8OffAcc;
    const uint64_t c_path = v8_ctrl_dev_.address() + kV8OffPath;
    const uint64_t c_cos  = v8_ctrl_dev_.address() + kV8OffCos;
    const uint64_t c_sin  = v8_ctrl_dev_.address() + kV8OffSin;

    // Part 1: Slot/side/ssm_side-independent PLE + 36-layer fused GDN conv+rank16 commit (1 plan total!)
    std::vector<uint32_t> gdn_layers;
    gdn_layers.reserve(m_.n_gdn_);
    for (uint32_t L = 0; L < c.layers; ++L)
        if (!c.is_qsa[L]) gdn_layers.push_back(L);
    const bool use_fused_cr16 = isa_.count("q4e_gdn_conv_rank16_commit_f32_gaudi2") != 0;
    std::vector<std::pair<size_t, size_t>> gdn_ranges;
    if (use_fused_cr16 && gdn_layers.size() >= 10u) {
        // 5 balanced chunks: chunk 0 (+PLE) pairs with ingest (~120 us); chunks 1..4 pair with draft_layer[0..3] (~210 us each)
        const size_t n = gdn_layers.size();
        const size_t c0 = std::max<size_t>(1u, n / 6u);  // 6 for 36 GDN layers
        gdn_ranges.push_back({0u, c0});
        const size_t rem = n - c0;
        size_t cur = c0;
        for (size_t k = 0; k < 4u; ++k) {
            const size_t sz = (rem + (3u - k)) / 4u;  // 8, 8, 7, 7 for rem=30
            if (cur < n && sz > 0) {
                gdn_ranges.push_back({cur, std::min(n, cur + sz)});
                cur += sz;
            }
        }
    } else {
        const size_t kChunk = use_fused_cr16 ? gdn_layers.size() : 18u;
        for (size_t b = 0; b < gdn_layers.size(); b += kChunk)
            gdn_ranges.push_back({b, std::min(b + kChunk, gdn_layers.size())});
    }

    if (v8_commit_gdn_plans_.empty()) {
        for (size_t pi = 0; pi < gdn_ranges.size(); ++pi) {
            const auto [b, e] = gdn_ranges[pi];
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);  // Lane 1: enables concurrent TPC/MME overlap with lane-2 DFlash2 ingest + draft!
            if (b == 0 && c.ple.enabled && m_.ple_.loaded()) {
                const DirectTpcTensor t[] = {
                    vtt(m_.ple_conv_[side].address(), bf, {HC_H, SL}),
                    vtt(v8_ple_gvn_.address(), bf, {HC_H, kV8}),
                    vtt(c_acc, i32, {1}),
                    vtt(c_path, i32, {kV8}),
                    vtt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
                };
                const int ptags[] = {0, -1, -1, -1, 1};
                P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1},
                                0, 24, -1, 0, -1, 0xf, ptags);
            }
            for (size_t idx = b; idx < e; ++idx) {
                const uint32_t L = gdn_layers[idx];
                const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
                const uint64_t raw_addr  = v8_gdn_raw_.address()  + uint64_t(gi) * kV8 * Cg * 2;
                const uint64_t kq_addr   = v8_gdn_kq_.address()   + uint64_t(gi) * HV * 16 * DK * 4;
                const uint64_t u_addr    = v8_gdn_u_.address()    + uint64_t(gi) * HV * 8  * DV * 4;
                const uint64_t meta_addr = v8_gdn_meta_.address() + uint64_t(gi) * HV * 576 * 4;
                const int tb = 10 + int(gi) * 4;
                if (use_fused_cr16) {
                    const DirectTpcTensor t[] = {
                        vtt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                        vtt(kq_addr, f32, {DK, 16, HV}),
                        vtt(u_addr, f32, {DV, 8, HV}),
                        vtt(meta_addr, f32, {576, HV}),
                        vtt(c_acc, i32, {1}),
                        vtt(c_path, i32, {kV8}),
                        vtt(m_.gdn_ssm_[1 - ssm_side][gi].address(), f32, {DK, DV, HV}),
                        vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                        vtt(raw_addr, bf, {Cg, kV8}),
                        vtt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                    };
                    const int ftags[] = {tb + 2, -1, -1, -1, -1, -1, tb + 3, tb + 0, -1, tb + 1};
                    P->add_tpc_grid(isa_.at("q4e_gdn_conv_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1, 0xf, ftags);
                } else {
                    {
                        const DirectTpcTensor t[] = {
                            vtt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                            vtt(raw_addr, bf, {Cg, kV8}),
                            vtt(c_acc, i32, {1}),
                            vtt(c_path, i32, {kV8}),
                            vtt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                        };
                        const int ctags[] = {tb + 0, -1, -1, -1, tb + 1};
                        P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                        0, 24, -1, 0, -1, 0xf, ctags);
                    }
                    {
                        const DirectTpcTensor t[] = {
                            vtt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                            vtt(kq_addr, f32, {DK, 16, HV}),
                            vtt(u_addr, f32, {DV, 8, HV}),
                            vtt(meta_addr, f32, {576, HV}),
                            vtt(c_acc, i32, {1}),
                            vtt(c_path, i32, {kV8}),
                            vtt(m_.gdn_ssm_[1 - ssm_side][gi].address(), f32, {DK, DV, HV}),
                        };
                        const int stags[] = {tb + 2, -1, -1, -1, -1, -1, tb + 3};
                        P->add_tpc_grid(isa_.at("q4e_gdn_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                                        0, 24, -1, 0, -1, 0xf, stags);
                    }
                }
            }
            P->prepare();
            v8_commit_gdn_plans_.push_back(std::move(P));
        }
    }
    for (size_t pi = 0; pi < v8_commit_gdn_plans_.size(); ++pi) {
        auto& P = *v8_commit_gdn_plans_[pi];
        if (pi == 0 && c.ple.enabled && m_.ple_.loaded()) {
            P.patch_addr(0, m_.ple_conv_[side].address());
            P.patch_addr(1, m_.ple_conv_[1 - side].address());
        }
        const auto [b, e] = gdn_ranges[pi];
        for (size_t idx = b; idx < e; ++idx) {
            const uint32_t gi = uint32_t(m_.gdn_idx_[gdn_layers[idx]]);
            const int tb = 10 + int(gi) * 4;
            P.patch_addr(tb + 0, m_.gdn_conv_[side][gi].address());
            P.patch_addr(tb + 1, m_.gdn_conv_[1 - side][gi].address());
            P.patch_addr(tb + 2, m_.gdn_ssm_[ssm_side][gi].address());
            P.patch_addr(tb + 3, m_.gdn_ssm_[1 - ssm_side][gi].address());
        }
        chain.push_back(&P);
    }

    // Part 2: Tree path compaction for QSA KV cache + indexer k + DFlash2 taps (only when path[k] != k!)
    if (need_compact) {
        auto kit = v8_commit_kv_plans_.find(slot);
        if (kit == v8_commit_kv_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_idx_addr = v8_qsa_qkv_idx_.address() + uint64_t(qi) * kV8 * (QKV_W + IDX_W) * 2;
                const DirectTpcTensor t[] = {
                    vtt(m_.k_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(m_.v_cache_[qi].address(), bf, {D, cap, KV}),
                    vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV8}),
                    vtt(c_pos0, i32, {1}),
                    vtt(c_acc, i32, {1}),
                    vtt(c_path, i32, {kV8}),
                };
                P->add_tpc_grid(isa_.at("q4e_kv_compact_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, KV, -1, 0, -1,
                                0xf, {}, 0, {}, qi * KV);
            }
            P->prepare();
            kit = v8_commit_kv_plans_.emplace(slot, std::move(P)).first;
        }
        chain.push_back(kit->second.get());

        if (m_.taps_dev_.address() != 0) {
            if (!v8_commit_taps_plan_) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                const DirectTpcTensor t[] = {
                    vtt(m_.taps_dev_.address(), bf, {5 * H, kV8}),
                    vtt(c_acc, i32, {1}),
                    vtt(c_path, i32, {kV8}),
                };
                P->add_tpc_grid(isa_.at("q4e_taps_compact_bf16_gaudi2"), t, {}, {(5 * H) / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                P->prepare();
                v8_commit_taps_plan_ = std::move(P);
            }
            chain.push_back(v8_commit_taps_plan_.get());
        }
    }

    // Part 3: Fast dynamic-acc QSA indexer K commit (1 plan per (slot, side)!)
    if (need_qsa_idx) {
        const auto qkey = std::make_tuple(slot, side, v8_fast_qsa_commit_ ? 0u : acc);
        auto qit = v8_commit_qsa_plans_.find(qkey);
        if (qit == v8_commit_qsa_plans_.end()) {
            if (v8_commit_qsa_plans_.size() >= 32) {
                for (auto it = v8_commit_qsa_plans_.begin(); it != v8_commit_qsa_plans_.end(); ) {
                    if (std::get<0>(it->first) != slot) it = v8_commit_qsa_plans_.erase(it);
                    else ++it;
                }
            }
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_idx_addr = v8_qsa_qkv_idx_.address() + uint64_t(qi) * kV8 * (QKV_W + IDX_W) * 2;
                if (v8_fast_qsa_commit_) {
                    const DirectTpcTensor t[] = {
                        vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV8}),
                        vtt(W(L, "attn.idx_kn"), bf, {ID}),
                        vtt(c_cos, f32, {32, kV8}), vtt(c_sin, f32, {32, kV8}),
                        vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                        vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                        vtt(c_pos0, i32, {1}), vtt(c_acc, i32, {1}),
                        vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                        vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                        vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1,
                                    0xf, {}, 0, {}, qi);
                } else {
                    const DirectTpcTensor t[] = {
                        vtt(qkv_idx_addr, bf, {QKV_W + IDX_W, acc}),
                        vtt(W(L, "attn.idx_qn"), bf, {ID}), vtt(W(L, "attn.idx_kn"), bf, {ID}),
                        vtt(c_cos, f32, {32, acc}), vtt(c_sin, f32, {32, acc}),
                        vtt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                        vtt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                        vtt(c_pos0, i32, {1}),
                        vtt(v8_.qsa_idx_q, bf, {ID, INH, acc}),
                        vtt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                        vtt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                        vtt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1);
                }
            }
            P->prepare();
            qit = v8_commit_qsa_plans_.emplace(qkey, std::move(P)).first;
        }
        chain.push_back(qit->second.get());
    }
}

void Qwen4ExpDirect::download_v8_logits_row(uint32_t row, float* dst) {
    if (row >= kV8) throw std::out_of_range("q4e_direct::download_v8_logits_row");
    const uint64_t rb = uint64_t(m_.cfg_.vocab) * 4ull;
    rt_->pdma_d2h_sync(v8_logits_dev_.address() + uint64_t(row) * rb, dst, rb);
}

void Qwen4ExpDirect::download_v8_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst) {
    download_v8_logits_row(row, dst);
    const size_t V = m_.cfg_.vocab;
    const float* ws = lm_w_scale_host_.data();
    for (size_t i = 0; i < V; ++i) dst[i] *= (ws[i] * row_xsc);
}

void Qwen4ExpDirect::download_v8_topk64_all(TopK64Part out[8]) {
    constexpr uint64_t kValBytes  = 256ull * 3ull * kV8 * 4ull;
    constexpr uint64_t kMetaBytes = 64ull  * 3ull * kV8 * 4ull;
    alignas(64) uint8_t buf[2 * kValBytes + kMetaBytes];
    rt_->pdma_d2h_sync(v8_topk_dev_.address(), buf, sizeof(buf));
    const auto* meta = reinterpret_cast<const float*>(buf + 2 * kValBytes);
    for (uint32_t t = 0; t < kV8; ++t) {
        std::memcpy(out[t].val.data(), buf + uint64_t(t) * 768ull * 4ull, 768ull * 4ull);
        std::memcpy(out[t].idx.data(), buf + kValBytes + uint64_t(t) * 768ull * 4ull, 768ull * 4ull);
        const float* mt = meta + uint64_t(t) * 192ull;
        float mb = mt[0];
        for (uint32_t p = 1; p < 3; ++p) {
            const float mp = mt[p * 64u];
            if (std::isnan(mp) || mp > mb) mb = mp;
        }
        out[t].max_bound = mb;
        out[t].row_xsc = mt[1];
    }
}

void Qwen4ExpDirect::verify_block(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                                  bool want_logits, std::vector<float>* logits_flat,
                                  std::array<int32_t, 8>* argmax_out, std::span<const int32_t> par, bool topk64) {
    if (!v8_ready_ || tokens.size() != kV8 || pos3d.size() != kV8)
        throw std::invalid_argument("q4e_direct::verify_block: requires v8_ready and T==8");
    std::array<int32_t, 8> par_arr{-1, 0, 1, 2, 3, 4, 5, 6};
    bool is_linear = true;
    if (!par.empty()) {
        if (par.size() != kV8 || par[0] != -1)
            throw std::invalid_argument("q4e_direct::verify_block: par must have size 8 and par[0]==-1");
        for (uint32_t t = 1; t < kV8; ++t) {
            if (par[t] < 0 || par[t] >= int32_t(t))
                throw std::invalid_argument("q4e_direct::verify_block: par must be topologically ordered");
            par_arr[t] = par[t];
            if (par[t] != int32_t(t) - 1) is_linear = false;
        }
    }
    if (!is_linear && !v8_tree_ready_)
        throw std::invalid_argument("q4e_direct::verify_block: non-linear tree requires v8_tree_ready");
    if (m_.synapse_dirty_) {
        m_.stream_.synchronize();
        m_.synapse_dirty_ = false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t pos = m_.pos_;
    if (pos + kV8 > m_.max_ctx_) throw std::runtime_error("q4e_direct::verify_block: context length exceeded max_context");
    if (pos + kV8 > m_.cap_) m_.set_capacity(m_.round_capacity(pos + kV8));

    const uint32_t total_rows = pos + kV8;
    const bool dense_qsa = (total_rows <= c.indexer_budget);
    if (!dense_qsa && !is_linear && !v8_sparse_tree_)
        throw std::invalid_argument("q4e_direct::verify_block: sparse QSA (>2048 ctx) tree requires v8_sparse_tree");

    v8_orig_pos_ = pos;
    v8_orig_ple_ctx_ = m_.ple_ctx_;
    v8_was_dense_qsa_ = dense_qsa;
    v8_pending_ = true;

    std::memset(v8_ctrl_host_.data(), 0, kV8OffPle);
    std::memcpy(v8_ctrl_host_.data() + kV8OffIds, tokens.data(), kV8 * 4);
    auto* rp = reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffRows);
    for (uint32_t t = 0; t < kV8; ++t) rp[t] = int32_t(pos + t);
    *reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffPos0) = int32_t(pos);
    std::memcpy(v8_ctrl_host_.data() + kV8OffPar, par_arr.data(), kV8 * 4);

    auto* am = reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffAncMask);
    for (uint32_t t = 0; t < kV8; ++t) {
        int32_t mask = 0;
        for (int32_t j = int32_t(t); j >= 0; j = par_arr[size_t(j)]) mask |= (1 << j);
        am[t] = mask;
    }

    m_.build_rope_tables(pos3d, reinterpret_cast<float*>(v8_ctrl_host_.data() + kV8OffCos),
                         reinterpret_cast<float*>(v8_ctrl_host_.data() + kV8OffSin));
    const bool do_ple = (c.ple.enabled && m_.ple_.loaded());
    if (do_ple) {
        m_.ple_.lookup_tree(tokens, par_arr, m_.ple_ctx_, reinterpret_cast<uint16_t*>(v8_ctrl_host_.data() + kV8OffPle));
    }
    rt_->pdma_h2d_sync(v8_ctrl_host_.data(), v8_ctrl_dev_.address(), do_ple ? kV8CtrlBytes : kV8OffPle);

    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;
    const uint32_t d_S = dense_qsa ? dense_bucket(total_rows) : 0;
    const uint32_t s_NB = dense_qsa ? 0 : block_bucket(total_rows / c.indexer_compress);

    std::vector<DirectPlan*> chain;
    chain.reserve(c.layers + 64);
    chain.push_back(&get_v8_embed_plan());
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (do_ple && L == c.ple.layer_idx) chain.push_back(&get_v8_ple_plan(slot, side));
        if (!c.is_qsa[L]) {
            chain.push_back(&get_v8_gdn_plan(slot, L, side, ssm_side));
        } else {
            append_v8_qsa_attn_plans(chain, slot, L, side, d_S, s_NB);
            chain.push_back(&get_v8_qsa_moe_plan(L));
        }
    }
    const int hmode = (topk64 && v8_topk64_ready_ && !logits_flat) ? 2 : ((!want_logits && argmax_out != nullptr) ? 1 : 0);
    chain.push_back(&get_v8_head_plan(hmode));

    rt_->flush_patches(chain);
    rt_->run_chain(chain);

    if (want_logits && logits_flat) {
        logits_flat->resize(uint64_t(kV8) * c.vocab);
        rt_->pdma_d2h_sync(v8_logits_dev_.address(), logits_flat->data(), uint64_t(kV8) * c.vocab * 4);
    }
    if (argmax_out) {
        if (!want_logits) {
            alignas(64) uint8_t buf[512];
            rt_->pdma_d2h_sync(v8_am_dev_.address(), buf, 512);
            const auto* vals = reinterpret_cast<const float*>(buf);
            const auto* idxs = reinterpret_cast<const int32_t*>(buf + 256);
            for (uint32_t t = 0; t < kV8; ++t) {
                float best_v = -3.402823466e+38f;
                int32_t best_i = 0;
                for (uint32_t p = 0; p < 3; ++p) {
                    const float v = vals[t * 3 + p];
                    const int32_t idx = idxs[t * 3 + p];
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
                (*argmax_out)[t] = best_i;
            }
        } else if (logits_flat) {
            for (uint32_t t = 0; t < kV8; ++t) {
                const float* row = logits_flat->data() + uint64_t(t) * c.vocab;
                (*argmax_out)[t] = int32_t(std::max_element(row, row + c.vocab) - row);
            }
        }
    }

    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4ExpDirect::commit_verify(uint32_t acc, std::span<const int32_t> accepted_tokens,
                                   std::span<const int32_t> path, CommitNextDraft* next_draft) {
    if (!v8_pending_ || acc == 0 || acc > kV8 || accepted_tokens.size() < acc)
        throw std::invalid_argument("q4e_direct::commit_verify: invalid acc");
    std::array<int32_t, 8> p_arr{};
    bool is_linear = true;
    for (uint32_t k = 0; k < acc; ++k) {
        p_arr[k] = (path.size() >= acc) ? path[k] : int32_t(k);
        if (p_arr[k] < int32_t(k) || p_arr[k] >= int32_t(kV8))
            throw std::invalid_argument("q4e_direct::commit_verify: path must satisfy k <= path[k] < 8");
        if (k > 0 && p_arr[k] <= p_arr[k - 1])
            throw std::invalid_argument("q4e_direct::commit_verify: path must be strictly increasing");
        if (p_arr[k] != int32_t(k)) is_linear = false;
    }

    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;
    const bool need_compact = !is_linear;
    const bool need_qsa_idx = v8_tree_ready_ || v8_was_dense_qsa_ || v8_sparse_tree_ || acc < kV8 || need_compact;

    *reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffAcc) = int32_t(acc);
    auto* pp = reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffPath);
    for (uint32_t k = 0; k < acc; ++k) pp[k] = p_arr[k];
    for (uint32_t k = acc; k < kV8; ++k) pp[k] = 0;

    if (need_compact) {
        auto* cos_p = reinterpret_cast<float*>(v8_ctrl_host_.data() + kV8OffCos);
        auto* sin_p = reinterpret_cast<float*>(v8_ctrl_host_.data() + kV8OffSin);
        for (uint32_t k = 0; k < acc; ++k) {
            const uint32_t src = uint32_t(p_arr[k]);
            if (src != k) {
                std::memcpy(cos_p + size_t(k) * 32, cos_p + size_t(src) * 32, 32 * sizeof(float));
                std::memcpy(sin_p + size_t(k) * 32, sin_p + size_t(src) * 32, 32 * sizeof(float));
            }
        }
        rt_->pdma_h2d_sync(v8_ctrl_host_.data() + kV8OffAcc, v8_ctrl_dev_.address() + kV8OffAcc,
                           (kV8OffSin + uint64_t(acc) * 32 * 4) - kV8OffAcc);
    } else {
        rt_->pdma_h2d_sync(v8_ctrl_host_.data() + kV8OffAcc, v8_ctrl_dev_.address() + kV8OffAcc,
                           (kV8OffPath + kV8 * 4) - kV8OffAcc);
    }

    std::vector<DirectPlan*> chain;
    chain.reserve(10);
    append_v8_commit_plans(chain, m_.active_slot_, side, ssm_side, acc, need_qsa_idx, need_compact);

    static const bool want_overlap = !(std::getenv("G2E_Q4E_COMMIT_OVERLAP") &&
                                       std::string(std::getenv("G2E_Q4E_COMMIT_OVERLAP")) == "0");
    static const bool want_draft_overlap = !(std::getenv("G2E_Q4E_COMMIT_DRAFT_OVERLAP") &&
                                             std::string(std::getenv("G2E_Q4E_COMMIT_DRAFT_OVERLAP")) == "0");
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
    auto burst_after_lead = [](DirectPlan* a_tpc, DirectPlan* b_mme, size_t b_lead) {
        const size_t n_a = a_tpc->stage_count();
        const size_t n_b = b_mme->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + n_b);
        const size_t lead = std::min(b_lead, n_b);
        for (size_t k = 0; k < lead; ++k) ord.push_back(uint16_t(0x8000u | k));
        for (size_t k = 0; k < n_a; ++k) ord.push_back(uint16_t(k));
        for (size_t k = lead; k < n_b; ++k) ord.push_back(uint16_t(0x8000u | k));
        return ord;
    };

    bool ingested = false;
    if (next_draft) next_draft->done = false;
    if (want_overlap && rt_->chain_enabled() && !chain.empty() &&
        m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
        DirectPlan* taps_p = (need_compact && v8_commit_taps_plan_) ? v8_commit_taps_plan_.get() : nullptr;
        DirectPlan* kv_p   = need_compact ? v8_commit_kv_plans_.at(m_.active_slot_).get() : nullptr;
        DirectPlan* qsa_p  = need_qsa_idx ? chain.back() : nullptr;
        const size_t n_gdn = v8_commit_gdn_plans_.size();

        if (want_draft_overlap && next_draft && next_draft->out) {
            bool ing_f8 = false;
            uint32_t pass1_nodes = 0;
            std::vector<DirectPlan*> d_plans;
            if (m_.dflash2_->prepare_ingest_and_draft16_waves(
                    m_.taps_dev_.address(), acc, v8_orig_pos_,
                    next_draft->next_anchor, next_draft->temp, next_draft->rand_u_64,
                    ing_f8, pass1_nodes, d_plans) &&
                d_plans.size() >= 3u) {
                const size_t n_dl = d_plans.size() - 3u;
                std::vector<DirectWave> waves;
                waves.reserve(d_plans.size() + 3u);
                if (taps_p) waves.push_back({taps_p, nullptr, {}});
                waves.push_back({chain[0], d_plans[0], make_ing_ord(chain[0], ing_f8)});
                waves.push_back({d_plans[1], nullptr, {}});
                size_t gdn_i = 1u;
                bool kv_done = (kv_p == nullptr);
                for (size_t L = 0; L < n_dl; ++L) {
                    DirectPlan* dl_p = d_plans[2u + L];
                    if (gdn_i < n_gdn && !(L + 1u == n_dl && !kv_done)) {
                        DirectPlan* gp = chain[gdn_i++];
                        waves.push_back({gp, dl_p, interleave_tpc_mme(gp, dl_p, 2u)});
                    } else if (!kv_done) {
                        waves.push_back({kv_p, dl_p, burst_after_lead(kv_p, dl_p, 4u)});
                        kv_done = true;
                    } else {
                        waves.push_back({dl_p, nullptr, {}});
                    }
                }
                if (!kv_done) waves.push_back({kv_p, nullptr, {}});
                DirectPlan* head_p = d_plans.back();
                bool qsa_done = (qsa_p == nullptr);
                if (!qsa_done && v8_fast_qsa_commit_) {
                    const size_t h_lead = (head_p->stage_count() >= 7u) ? 4u : 3u;
                    waves.push_back({qsa_p, head_p, burst_after_lead(qsa_p, head_p, h_lead)});
                    qsa_done = true;
                } else {
                    waves.push_back({head_p, nullptr, {}});
                }
                while (gdn_i < n_gdn) waves.push_back({chain[gdn_i++], nullptr, {}});
                if (!qsa_done) waves.push_back({qsa_p, nullptr, {}});

                rt_->run_waves(waves);
                m_.dflash2_->finalize_overlapped_draft16(
                    v8_orig_pos_ + acc, next_draft->next_anchor, next_draft->temp,
                    next_draft->rand_u_64, pass1_nodes, *next_draft->out);
                next_draft->done = true;
                ingested = true;
            }
        }
        if (!ingested) {
            bool ing_f8 = false;
            DirectPlan* ing_p = m_.dflash2_->prepare_ingest_wave_plan(m_.taps_dev_.address(), acc, v8_orig_pos_, ing_f8);
            if (ing_p) {
                std::vector<DirectWave> waves;
                waves.reserve(chain.size() + 1);
                if (taps_p) waves.push_back({taps_p, nullptr, {}});
                waves.push_back({chain[0], ing_p, make_ing_ord(chain[0], ing_f8)});
                for (size_t ci = 1; ci < chain.size(); ++ci) {
                    if (chain[ci] != taps_p) waves.push_back({chain[ci], nullptr, {}});
                }
                rt_->run_waves(waves);
                m_.dflash2_->advance_ctx_pos(v8_orig_pos_ + acc);
                ingested = true;
            }
        }
    }
    if (!ingested) {
        rt_->flush_patches(chain);
        rt_->run_chain(chain);
    }

    auto ctx = v8_orig_ple_ctx_;
    for (uint32_t i = 0; i < acc; ++i) {
        ctx[0] = ctx[1];
        ctx[1] = accepted_tokens[i];
    }
    m_.ple_ctx_ = ctx;
    m_.state_side_ = 1 - side;
    m_.ssm_side_ = 1 - ssm_side;
    m_.pos_ = v8_orig_pos_ + acc;
    v8_pending_ = false;

    if (!ingested && m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
        m_.dflash2_->ingest_context(m_.taps_dev_.address(), acc, v8_orig_pos_);
    }
}

void Qwen4ExpDirect::profile_v8() {
    if (!v8_ready_) return;
    auto bench = [&](const char* name, DirectPlan& p, int mult, int reps = 5) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(reps);
        std::fprintf(stderr, "[v8_prof] %-24s %7.1f us  (x%-2d = %6.2f ms)\n", name, us, mult, us * mult / 1000.0);
        return us;
    };
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;
    bench("v8_embed", get_v8_embed_plan(), 1);
    if (m_.cfg_.ple.enabled && m_.ple_.loaded()) bench("v8_ple", get_v8_ple_plan(slot, side), 1);
    bench("v8_gdn_L0 (full)", get_v8_gdn_plan(slot, 0, side, ssm_side), 36);
    std::vector<DirectPlan*> qa;
    append_v8_qsa_attn_plans(qa, slot, 3, side, 256, 0);
    bench("v8_qsa_attn_L3 (S=256)", *qa[0], 12);
    if (v8_sparse_tree_) {
        std::vector<DirectPlan*> qas;
        append_v8_qsa_attn_plans(qas, slot, 3, side, 0, 2048);
        bench("v8_qsa_attn_L3 (Sp2048)", *qas[0], 12);
    }
    bench("v8_qsa_moe_L3 (full)", get_v8_qsa_moe_plan(3), 12);
    bench("v8_head_argmax", get_v8_head_plan(1), 1);
    if (v8_topk64_ready_) bench("v8_head_topk64", get_v8_head_plan(2), 1);
    {
        *reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffAcc) = 5;
        auto* pp = reinterpret_cast<int32_t*>(v8_ctrl_host_.data() + kV8OffPath);
        for (uint32_t k = 0; k < 8; ++k) pp[k] = int32_t(k);
        rt_->pdma_h2d_sync(v8_ctrl_host_.data() + kV8OffAcc, v8_ctrl_dev_.address() + kV8OffAcc,
                           (kV8OffPath + kV8 * 4) - kV8OffAcc);
        std::vector<DirectPlan*> cc;
        append_v8_commit_plans(cc, slot, side, ssm_side, 5, true, false);
        rt_->flush_patches(cc);
        rt_->run_chain(cc);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) rt_->run_chain(cc);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        std::fprintf(stderr, "[v8_prof] %-24s %7.1f us  (x1  = %6.2f ms)\n", "v8_commit (acc=5)", us, us / 1000.0);
    }

    // Fine-grained V8 sub-stage breakdown (exact us x count across 48L!)
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw8(L, part)).offset; };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const uint32_t Cg = c.gdn_conv_channels(), HV = c.lin_v_heads, DV = c.lin_v_dim;
    const uint32_t QKV_W = c.heads * 2 * c.head_dim + 2 * c.kv_heads * c.head_dim;
    const uint32_t IDX_W = (c.indexer_heads + 1) * c.indexer_dim;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;

    {
        DirectPlan P(*rt_); int nsob = 0;
        v8_append_hc_read(P, nsob, v8_.h0, Lw8(0, "ahc."), -1, 0, -1, true, true, true, true);
        P.prepare(); bench("  v8_hc_read (skip_norm)", P, 97);
    }
    {
        DirectPlan P(*rt_);
        const int32_t wb = 1;
        const DirectTpcTensor t[] = {
            vtt(v8_.hn, bf, {HC_H, kV8}), vtt(v8_.hc_u, bf, {HC_H, kV8}),
            vtt(v8_.x_in, bf, {H, kV8}), vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), t, vsrf(wb), {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, -1);
        P.prepare(); bench("  v8_hc_mix_q8 (8-TPC)", P, 97);
    }
    {
        DirectPlan P(*rt_);
        const auto& t_qkvz = mme_.at("v8_gdn_qkvz_f8");
        const auto& t_ba   = mme_.at("v8_gdn_ba");
        P.add_mme(t_qkvz, v8_.xq_f8, fp8_q_addr(Lw8(0, "gdn.qkvz")), v8_.gdn_qkvz, 0, -1, 0, -1);
        P.add_mme(t_ba,   v8_.x_in,  W(0, "gdn.ba"),                 v8_gdn_ba_.address(), 0, -1, 0, -1);
        P.prepare(); bench("  v8_gdn_qkvz+ba (MME)", P, 36);
    }
    if (isa_.count("q4e_gdn_ba_v8_bf16_gaudi2")) {
        DirectPlan P(*rt_);
        const auto& t_qkvz = mme_.at("v8_gdn_qkvz_f8");
        P.add_mme(t_qkvz, v8_.xq_f8, fp8_q_addr(Lw8(0, "gdn.qkvz")), v8_.gdn_qkvz, 0, -1, 0, -1);
        const DirectTpcTensor tb[] = {
            vtt(v8_.x_in, bf, {H, kV8}), vtt(W(0, "gdn.ba"), bf, {H, 2 * HV}), vtt(v8_gdn_ba_.address(), bf, {2 * HV * kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_ba_v8_bf16_gaudi2"), tb, {}, {kV8 / 4, 1, 1, 1, 1}, 0, kV8 / 4, -1, 0, -1);
        P.prepare(); bench("  v8_gdn_qkvz+ba (TPC)", P, 36);
    }
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {
            vtt(v8_.attn_gated, bf, {HV * DV, kV8}), vtt(v8_.xq_f8, f8, {HV * DV, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, -1);
        P.prepare(); bench("  v8_gdn_row_q8 (8-TPC)", P, 36);
    }
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {
            vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.y_out, bf, {H, kV8}),
            vtt(v8_.xq_sc, f32, {64, kV8}), vtt(fp8_sint_addr(Lw8(0, "gdn.out")), f32, {H}),
            vtt(v8_.inj_raw, bf, {c.hc_count, kV8}), vtt(W(0, "mhc.norm"), bf, {HC_H}),
            vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, vsrf(c.eps), {4 * kV8, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        P.prepare(); bench("  v8_hc_inj_norm_f8s", P, 48);
    }
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor tp[] = {
            vtt(v8_.mlp_idx, i32, {J * kV8}),
            vtt(v16_hyb_.h_exp, i32, {36}), vtt(v16_hyb_.h_cnt, i32, {36}),
            vtt(v16_hyb_.h_tok, i32, {8, 36}), vtt(v16_hyb_.h_slot, i32, {8, 36}),
            vtt(v8_.u_exp, i32, {81}), vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
            vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_m2, i32, {81}),
        };
        const std::vector<uint32_t> sp = {0u, 2u};
        P.add_tpc_grid(isa_.at("q4e_moe_plan_m12_gaudi2"), tp, sp, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1);
        P.prepare(); bench("  v8_moe_plan_m12 (1TPC)", P, 48);
    }
    if (v8_hyb_moe_ && v8_hyb_m12_) {
        {
            DirectPlan P(*rt_);
            const DirectTpcTensor tu[] = {
                vtt(v8_.xq_f8, f8, {H, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
                vtt(v8_.u_m1, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                vtt(W(3, "w13.wq"), u8, {2 * F, H / 2, E}), vtt(W(3, "w13.bs"), f8, {2 * F, H / 16, E}),
                vtt(W(3, "w13.g"), f32, {2, E}),
                vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            P.prepare(); bench("  v8_moe_up_m12", P, 48);
        }
        {
            DirectPlan P(*rt_);
            const DirectTpcTensor td[] = {
                vtt(v8_.mlp_act_f8, f8, {256, F / 128, J, kV8}), vtt(v8_.mlp_act_sc, f32, {64, F / 128, J, kV8}),
                vtt(v8_.u_m2, i32, {81}), vtt(v8_.u_exp, i32, {81}),
                vtt(v8_.u_tok, i32, {8, 80}), vtt(v8_.u_slot, i32, {8, 80}),
                vtt(W(3, "w2.wq"), u8, {H, F / 2, E}), vtt(W(3, "w2.bs"), f8, {H, F / 16, E}),
                vtt(W(3, "w2.g"), f32, {E}), vtt(v8_.mlp_ys, bf, {H, J, kV8}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            P.prepare(); bench("  v8_moe_dn_m12", P, 48);
        }
    }
    {
        DirectPlan P(*rt_);
        struct { float eps; int32_t split2; } cbp{c.eps, 0};
        const DirectTpcTensor t[] = {
            vtt(v8_.mlp_ys, bf, {H, J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
            vtt(v8_.mlp_sh_dn, bf, {H, kV8}), vtt(v8_.mlp_sh_gate, bf, {1, kV8}),
            vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.inj_raw, bf, {c.hc_count, kV8}),
            vtt(W(4, "ahc.norm"), bf, {HC_H}),
            vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_bf16_gaudi2"), t, vsrf(cbp), {kV8, 1, 1, 1, 1}, 0, kV8, -1, 0, -1);
        P.prepare(); bench("  v8_moe_cb_norm (8TPC)", P, 47);
    }
    {
        DirectPlan P(*rt_);
        struct { float eps; int32_t split2; } cbp{c.eps, 1};
        const DirectTpcTensor t[] = {
            vtt(v8_.mlp_ys, bf, {H, J, kV8}), vtt(v8_.mlp_rw, f32, {J, kV8}),
            vtt(v8_.mlp_sh_dn, bf, {H, kV8}), vtt(v8_.mlp_sh_gate, bf, {1, kV8}),
            vtt(v8_.h1, bf, {HC_H, kV8}), vtt(v8_.inj_raw, bf, {c.hc_count, kV8}),
            vtt(W(4, "ahc.norm"), bf, {HC_H}),
            vtt(v8_.h0, bf, {HC_H, kV8}), vtt(v8_.hn, bf, {HC_H, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_bf16_gaudi2"), t, vsrf(cbp), {2 * kV8, 1, 1, 1, 1}, 0, 2 * kV8, -1, 0, -1);
        P.prepare(); bench("  v8_moe_cb_norm (16TPC)", P, 47);
    }
    {
        DirectPlan P(*rt_);
        const uint32_t Nq = QKV_W + IDX_W;
        const DirectTpcTensor t[] = {
            vtt(v8_qsa_qkv_idx_.address(), bf, {Nq, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            vtt(fp8_sint_addr(Lw8(3, "attn.qkv_idx")), f32, {Nq}), vtt(v8_qsa_qkv_idx_.address(), bf, {Nq, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV8, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        P.prepare(); bench("  v8_qsa_qkv_rescale", P, 12);
    }
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {
            vtt(v8_.gdn_pr, f32, {DV, 16, HV}), vtt(v8_gdn_qkv_c_.address(), bf, {Cg, kV8}),
            vtt(v8_.gdn_qkvz, bf, {Cg + HV * DV, kV8}), vtt(v8_.xq_sc, f32, {64, kV8}),
            vtt(fp8_sint_addr(Lw8(0, "gdn.qkvz")), f32, {Cg + HV * DV}),
            vtt(v8_gdn_meta_.address(), f32, {576, HV}), vtt(W(0, "gdn.norm"), bf, {DV}),
            vtt(v8_ctrl_dev_.address() + kV8OffPar, i32, {kV8}),
            vtt(v8_gdn_u_.address(), f32, {DV, 8, HV}), vtt(v8_.attn_gated, bf, {HV * DV, kV8}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, vsrf(c.eps), {HV, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        P.prepare(); bench("  v8_gdn_c16_solve_f8s", P, 36);
    }
}

}  // namespace g2e
