// Direct MME + TPC + SRAM engine for Qwen4-35B-A3B-FP8 (Qwen4Moe):
//   1. T=1 Direct Decode (all 40L + Layer-1 PLE + FP8 dense/HC + native [128,128]-block FP8 MoE + FP8 lm_head)
//   2. Unified Direct Verify (V in {4, 8, 16}, T_valid <= V, linear chain OR arbitrary tree par[V], dense OR O(1) sparse QSA,
//      lazy path commit + optional overlapped Lane-2 DFlash2 ingest+draft16) + 2x8 Concurrent Batch Verify
//   3. Native 1-Layer QSA+MoE MTP Direct Drafter (100% lossless T=0 and T>0 rejection sampling, prefill + K-step draft)
//   4. Rolling-SRAM Exact Lossless BF16 Grouped Prefill MoE (T in {128, 512, 1024, 2048, 4096, 8192})
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/runtime.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace g2e {

class Qwen4Moe;

class Qwen4MoeDirect {
public:
    explicit Qwen4MoeDirect(Qwen4Moe& m);
    ~Qwen4MoeDirect();
    Qwen4MoeDirect(const Qwen4MoeDirect&) = delete;
    Qwen4MoeDirect& operator=(const Qwen4MoeDirect&) = delete;

    // Call once after initial Synapse warmup so on-device FP8 dense bank, Verify, MTP, and Direct Prefill initialize cleanly.
    void finish_init();

    struct Fp8Weight {
        uint64_t q_off = 0;         // F8   [N, K]
        uint64_t snat_off = 0;      // F32  [N] natural
        uint64_t snat_bf16_off = 0; // BF16 [N] natural
        uint64_t sint_off = 0;      // F32  [N_pad] 128-interleaved
        uint32_t N = 0, K = 0, N_pad = 0;
    };

    // On-device 1-pass Top-4-per-lane x 192 buckets (768 candidates) + exact max_m5 certificate per row!
    struct TopK64Part {
        std::array<float, 768> val{};
        std::array<int32_t, 768> idx{};
        float max_bound = 0.0f;
        float row_xsc = 1.0f;
    };

    struct CommitNextDraft {
        int32_t next_anchor = 0;
        float temp = 0.0f;
        const float* rand_u_64 = nullptr;
        Qwen4ExpDFlash2::Draft16Output* out = nullptr;
        bool done = false;
        // Optional Lane-2 overlapped MTP kv_only(0..acc-2) + Step 0(acc-1) inside commit_verify (-0.54 ms/rd FREE!)
        bool want_mtp_step0 = false;
        bool mtp_topk64 = false;
        bool mtp_done = false;
        int32_t mtp_pred = 0;
        TopK64Part* mtp_tk_out = nullptr;
        // Optional Lane-1 overlapped MTP kv_only(0..acc-1) during Lane-2 DFlash2 draft16 (0.00 ms MTP KV sync!)
        bool also_mtp_kv = false;
        bool mtp_kv_done = false;
        // Optional Lane-1 overlapped MTP kv_only(0..acc-2) prefix during DFlash2 (leaves last token acc-1 for cheap 0.04ms kv_only OR 0.46ms Hybrid Step-0!)
        bool also_mtp_kv_prefix = false;
        bool mtp_kv_prefix_done = false;
        // Optional fused DFlash2 + MTP Step-0 in ONE run_waves() call (0 host-sync gap!)
        bool also_mtp_step0 = false;
    };

    bool ready() const { return ready_; }
    bool fp8_dense_ready() const { return fp8_dense_ready_; }
    bool verify_ready(uint32_t V = 8) const;
    bool verify_plan_cached(uint32_t V) const {
        for (const auto& [k, _] : v_gdn_plans_) if (std::get<0>(k) == V) return true;
        return false;
    }
    bool mtp_ready() const { return mtp_ready_; }
    bool mtp_tree_ready() const { return mtp_ready_ && v_ready_ && mme_.count("v4_mtp_fc_emb_f8") != 0; }
    bool prefill_ready() const { return pf_ready_; }
    bool img_scatter_ready() const { return ready_ && isa_.count("q4e_img_scatter_bf16_gaudi2") != 0; }
    void scatter_image_features(uint64_t src_addr, uint64_t dst_addr, uint32_t n_tok);

    const Fp8Weight* find_fp8_weight(const std::string& name) const;
    const DeviceBuffer& fp8_w_q_buf() const { return fp8_w_q_; }
    const DeviceBuffer& fp8_w_snat_buf() const { return fp8_w_snat_; }
    const DeviceBuffer& fp8_w_snat_bf16_buf() const { return fp8_w_snat_bf16_; }
    const DeviceBuffer& fp8_w_sint_buf() const { return fp8_w_sint_; }
    uint64_t fp8_q_addr(const std::string& name) const;
    uint32_t dv_vocab() const { return dv_n_; }
    uint64_t dv_head_q() const;   // FP8 head rows used by draft heads (pruned or full)
    uint64_t dv_head_s() const;   // matching per-row F32 natural scales
    uint64_t dv_ids_dev() const { return dv_n_ ? dv_ids_dev_.address() : 0; }
    uint64_t hc_up_f8_t_addr(const std::string& name) const;
    bool has_hc_up_f8_t(const std::string& name) const { return hc_up_f8_t_off_.count(name) != 0; }
    uint64_t fp8_snat_addr(const std::string& name, bool use_sram = true) const;
    uint64_t fp8_snat_bf16_addr(const std::string& name, bool use_sram = true) const;
    uint64_t fp8_sint_addr(const std::string& name, bool use_sram = true) const;
    uint64_t weight_addr(const std::string& name) const;
    void mark_sram_weights_dirty() { sram_w_dirty_ = true; }
    void restore_sram_weights();
    uint64_t tpc_isa(const std::string& name) const { return isa_.at(name); }
    bool has_tpc_isa(const std::string& name) const { return isa_.count(name) != 0; }
    DirectRuntime* runtime() { return rt_.get(); }
    std::string mme_dir() const { return mme_dir_; }
    std::string summary() const;

    void clear_layer_plans();
    void on_slot_resized(uint32_t slot);

    // ---- 1. T = 1 Direct Decode ----
    void step(int32_t tok, std::array<int32_t, 3> pos3d, bool want_logits,
              std::vector<float>* logits, int32_t* argmax_out, TopK64Part* topk64_out = nullptr);
    void download_t1_raw_logits_rescaled(float row_xsc, float* dst);
    uint64_t last_t1_hc_addr() const { return s_.h0; }  // BF16 [8192] pre-mixer HC after last T=1 step

    // ---- 2. Unified Direct Verify (V in {4, 8, 16}, T_valid <= V, linear or tree par[]) ----
    void verify_block(uint32_t V, std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                      std::span<const int32_t> par, bool want_logits,
                      std::vector<float>* logits_flat, std::vector<int32_t>* argmax_out,
                      bool topk64 = false, uint32_t t_valid = 0);
    void download_v_logits_row(uint32_t row, float* dst);
    void download_v_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst);
    void download_v_topk64_all(uint32_t count, TopK64Part* out);
    void commit_verify(uint32_t acc, std::span<const int32_t> path, std::span<const int32_t> accepted_tokens,
                       CommitNextDraft* next_draft = nullptr);
    uint64_t verify_hc_last_addr() const { return v_hc_last_.address(); }  // BF16 [16, 8192] pre-mixer HC!
    uint64_t vc_topb_addr() const { return v_.qsa_sel_blks; }              // I32 [512] last QSA layer's union top-K blocks
    uint64_t vc_sc32_addr() const { return vc_sc32_buf_.address(); }       // F32 [vc_max_b32_, 3] 3-layer pooled b=32 QSA scores
    uint32_t vc_max_b32() const { return vc_max_b32_; }

    // Convenience wrappers matching Qwen4ExpDirect signatures for server drop-in
    void verify_block8(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                       bool want_logits, std::vector<float>* logits_flat, std::array<int32_t, 8>* argmax_out,
                       std::span<const int32_t> par = {}, bool topk64 = false, uint32_t t_valid = 8);
    void verify_block16(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                        std::span<const int32_t> par, bool want_logits,
                        std::vector<float>* logits_flat, std::array<int32_t, 16>* argmax_out,
                        bool topk64 = false);

    // ---- 3. Native 1-Layer QSA+MoE MTP Direct Drafter ----
    // Ingests prefill chunk (next_tokens[0..T-1] paired with target hc_last[0..T-1] at positions pos0..pos0+T-1).
    // Populates active slot's MTP KV cache and leaves MTP ready at pos0 + T.
    void mtp_prefill(std::span<const int32_t> next_tokens, uint64_t hc_last_dev, uint32_t pos0,
                     bool want_logits, std::vector<float>* last_logits_out, int32_t* first_draft_out);
    void mtp_ingest_kv_only(std::span<const int32_t> next_tokens, uint64_t hc_dev, uint32_t pos0,
                            std::span<const std::array<int32_t, 3>> pos3d = {});
    // Single T=1 MTP step (either committing real target hc at mtp_pos, or speculative recursion).
    // Returns argmax (or TopK64Part when topk64=true) and updates mtp_h_cur_ [8192] in place!
    int32_t mtp_step(int32_t next_tok, uint64_t hc_in_addr, uint32_t pos, bool commit_kv,
                     bool want_logits, std::vector<float>* logits_out, TopK64Part* topk64_out = nullptr);
    // Ingest `acc` real committed target rows (from v_hc_last_ compacted along `path[0..acc-1]`) + `next_tokens[0..acc-1]`
    // into MTP KV cache (pos0..pos0+acc-1), then run K-1 speculative MTP steps to propose K draft tokens total!
    // Supports BOTH greedy (temp <= 1e-6) AND exact 100% lossless temperature/top-k/top-p sampling!
    struct MtpDraftOutput {
        std::vector<int32_t> draft_tokens;              // length K
        std::vector<TopK64Part> topk_parts;             // length K (when topk64=true for lossless T>0 rejection!)
        double ingest_ms = 0.0;
        double draft_ms = 0.0;
    };
    void mtp_commit_and_draft(uint32_t acc, std::span<const int32_t> path,
                              std::span<const int32_t> next_tokens, uint32_t pos0,
                              uint32_t K, bool topk64, MtpDraftOutput& out,
                              const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler = {});
    // Finish Steps 1..K-1 after Step 0 was overlapped on Lane 2 inside commit_verify!
    void mtp_finish_after_step0(uint32_t K, bool topk64, int32_t pred0, const TopK64Part* tk0, uint32_t pos_after_step0,
                                MtpDraftOutput& out,
                                const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler = {});
    // Build MTP tree (mode -2=Smart-4, -1=Tree-4, 0=Tree-8, 1..3=Tree-16) directly after overlapped Step 0!
    void mtp_build_tree_after_step0(int32_t anchor_tok, uint32_t p0, const TopK64Part& step0_tk,
                                    float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode = -2,
                                    const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    // Draft K tokens starting from already-committed `mtp_last_hc_` + `anchor_tok` (after prefill or T=1).
    void mtp_draft_from_last(int32_t anchor_tok, uint32_t pos0, uint32_t K, bool topk64, MtpDraftOutput& out,
                             const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler = {});
    void mtp_compact_hc_from_verify(uint32_t acc, std::span<const int32_t> path);
    void mtp_sync_after_commit(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0);
    void download_mtp_raw_logits_rescaled(float row_xsc, float* dst);
    // Batched V=4 Autoregressive 1L MTP Tree Drafter (short-ctx dense AND 1M O(1) sparse!).
    // mode: -1 = V=4 (1xV4), 0 = fixed V=8 (2xV4), 1 = adapt V=8/16 (2xV4 D3), 2 = adapt V=8/16 (3xV4 D4), 3 = adapt D5.
    // Supports BOTH Exact Greedy (temp<=1e-6) AND 100% Lossless Eq.11 Stochastic Multi-Branch Sampling (temp>0, rand_u_64!=null)!
    void mtp_commit_and_draft_tree(uint32_t acc, std::span<const int32_t> path,
                                   std::span<const int32_t> next_tokens, uint32_t pos0,
                                   float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode = 2,
                                   const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    void mtp_draft_tree_from_last(int32_t anchor_tok, uint32_t pos0,
                                  float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode = 2,
                                  const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    // Joint DFlash2 + Official MTP Adaptive Ensemble (100% Lossless Eq.11 at T>0 & Exact Greedy at T=0!):
    // Keeps DFlash2's deep parallel tree on high-confidence rounds (0 ms MTP overhead!), and grafts Official MTP
    // depth-1..2 branches alongside DFlash2's subtree when DFlash2 is uncertain or pos > 2048 (1M sparse QSA!).
    void mtp_commit_and_refine_df2(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0,
                                   float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode = 1,
                                   const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    void mtp_refine_df2_from_last(int32_t anchor_tok, uint32_t pos0,
                                  float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode = 1,
                                  const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    void mtp_refine_df2_after_step0(int32_t anchor_tok, uint32_t p0, const TopK64Part& step0_tk,
                                    float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode = 3,
                                    const float* rand_u_64 = nullptr, int top_k = 20, float top_p = 0.95f);
    static float mtp_step0_top1_prob(const TopK64Part& step0_tk, float temp, int top_k = 20, float top_p = 0.95f);

    // ---- 4. Rolling-SRAM Exact Lossless BF16 / Native FP8 Direct Prefill MoE + SRAM GDN State Loop ----
    uint32_t prefill_max_t() const { return pf_max_t_; }
    bool pf_gdn_ready() const { return pf_gdn_ready_; }
    bool pf_qsa_ready() const { return pf_qsa_ready_; }
    bool pf_qsa_gather_fits(uint32_t T, uint32_t qt, uint32_t M_sel) const {
        if (!pf_qsa_gather_ready_ || qt == 0) return false;
        const uint64_t one = ((uint64_t(T / qt) * uint64_t(M_sel) * 4ull * 256ull * 2ull) + 255ull) & ~255ull;
        return 4ull * one <= pf_gu_y_.size();
    }
    uint64_t pf_qsa_kv_stride(uint32_t T, uint32_t qt, uint32_t M_sel) const {
        return ((uint64_t(T / qt) * uint64_t(M_sel) * 4ull * 256ull * 2ull) + 255ull) & ~255ull;
    }
    const DeviceBuffer& prefill_qsa_sel_buf() const { return pfq_sel_blks_; }
    const DeviceBuffer& prefill_qsa_kv_buf() const { return pf_gu_y_; }
    void prefill_qsa_tile_select(uint32_t T, uint32_t qt, uint32_t NB, uint32_t M_sel,
                                 uint64_t idx_q_addr, uint64_t blk_k_addr, uint64_t pos0_addr,
                                 bool full_res = false,
                                 uint32_t gather_cap = 0, uint64_t k_cache_addr = 0, uint64_t v_cache_addr = 0);
    double pf_last_qsa_idx_ms() const { return pf_last_qsa_idx_ms_; }
    double pf_last_qsa_sel_ms() const { return pf_last_qsa_sel_ms_; }
    const DeviceBuffer& prefill_hn_buf() const { return pf_small_hbm_; }
    const DeviceBuffer& prefill_small_buf() const { return pf_small_hbm_; }
    uint64_t prefill_x_in_off() const { return pf_.x_in - pf_small_hbm_.address(); }
    uint64_t prefill_x_f8_off() const { return pf_.x_f8 - pf_small_hbm_.address(); }
    uint64_t prefill_x_sc_off() const { return pf_.x_sc - pf_small_hbm_.address(); }
    const DeviceBuffer& prefill_ahc_hn_buf() const { return pf_ahc_hn_; }
    const DeviceBuffer& prefill_ahc_f8_buf() const { return pf_ahc_f8_; }
    const DeviceBuffer& prefill_ahc_sc_buf() const { return pf_ahc_sc_; }
    const DeviceBuffer& prefill_gdn_uwqk_buf() const { return pf_gu_y_; }
    const DeviceBuffer& prefill_gdn_oz_buf() const { return pf_xq_; }
    const DeviceBuffer& prefill_gdn_pg_buf() const { return pf_aq_; }
    static constexpr uint64_t kPfgOffU = 0ull << 20;
    static constexpr uint64_t kPfgOffW = 64ull << 20;
    static constexpr uint64_t kPfgOffQd = 128ull << 20;
    static constexpr uint64_t kPfgOffKd = 192ull << 20;
    static constexpr uint64_t kPfgOffOutC = 0ull << 20;
    static constexpr uint64_t kPfgOffZ = 64ull << 20;
    static constexpr uint64_t kPfgOffXSc = 128ull << 20;
    static constexpr uint64_t kPfgOffPIntra = 0ull << 20;
    static constexpr uint64_t kPfgOffGl = 32ull << 20;
    void prefill_ahc(uint32_t L, uint32_t T, uint64_t h_in, uint64_t inj_out, bool hn_ready, bool write_bf16);
    double pf_last_ahc_ms() const { return pf_last_ahc_ms_; }
    void prefill_gdn_state_loop(uint32_t n_chunks, uint64_t ssm_in_addr, uint64_t ssm_out_addr);
    double pf_last_gdn_loop_ms() const { return pf_last_gdn_loop_ms_; }
    void prefill_moe_layer(uint32_t L, uint32_t T, uint32_t valid_t, uint64_t h_mid, uint64_t h_out,
                           bool hn_ready = false, bool emit_next_ahc_hn = false, bool hn_q8_ready = false);
    double pf_last_a1_ms() const { return pf_last_a1_ms_; }
    double pf_last_host_ms() const { return pf_last_host_ms_; }
    double pf_last_chain_ms() const { return pf_last_chain_ms_; }

    // Profiling
    void profile_stages();
    void profile_verify(uint32_t V);
    void diag_verify_drift(std::span<const int32_t> tokens);
    void profile_mtp();

private:
    struct Scratch {
        uint64_t h0 = 0, h1 = 0;
        uint64_t hn = 0, hc_d0 = 0, hc_d1 = 0, hc_d1_sc = 0, hc_u = 0, x_in = 0, inj_raw = 0;
        uint64_t ple_k = 0, ple_v = 0, ple_kn = 0, ple_qn = 0, ple_gv = 0, ple_gvn = 0;
        uint64_t gdn_qkvz = 0, gdn_ba = 0, gdn_qkv_c = 0, gdn_part = 0;
        uint64_t attn_gated = 0, y_out = 0;
        uint64_t qsa_qkv_idx = 0, qsa_q = 0, qsa_gate = 0, qsa_k_new = 0, qsa_v_new = 0;
        uint64_t qsa_idx_q = 0, qsa_idx_sc = 0, qsa_bsc = 0, qsa_topb = 0;
        uint64_t qsa_sel_k = 0, qsa_sel_v = 0, qsa_mask_tmp = 0;
        uint64_t qsa_sc = 0, qsa_probs = 0, qsa_pv = 0;
        uint64_t mlp_gsh = 0, mlp_sh_gate = 0, mlp_sh_act = 0, mlp_sh_sc = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0, mlp_act_f8 = 0, mlp_act_sc = 0, mlp_ys = 0;
        uint64_t xq_f8 = 0, xq_sc = 0;
        // MTP T=1 pre-fc scratch (reuses SRAM safely)
        uint64_t mtp_ef8 = 0, mtp_esc = 0, mtp_hf8 = 0, mtp_hsc = 0;
        uint64_t mtp_eraw = 0, mtp_hraw = 0, mtp_h0 = 0, mtp_h1 = 0;
    };

    static constexpr uint64_t kOffIds   = 0;
    static constexpr uint64_t kOffRows  = 256;
    static constexpr uint64_t kOffPos0  = 512;
    static constexpr uint64_t kOffCos   = 768;
    static constexpr uint64_t kOffSin   = 1024;
    static constexpr uint64_t kOffPle   = 1280;
    static constexpr uint64_t kCtrlBytes = 1280 + 2048 * 2;  // 5376 B

    void init_fp8_dense();
    void init_sram_weights();
    void init_verify();
    void init_mtp();
    void init_draft_vocab();
    void init_pf();
    // Pruned draft vocab: MTP and DFlash2 draft heads score only dv_ids_ (frequent multilingual tokens).
    // Target Verify always scores the full vocab, so output quality is 100% lossless (T=0 and T>0).
    bool dv_on() const { return dv_n_ != 0; }
    int32_t dv_map(int32_t i) const { return (dv_n_ && i >= 0 && uint32_t(i) < dv_n_) ? dv_ids_[size_t(i)] : i; }
    void dv_map_topk(TopK64Part& tk) const;
    uint32_t dv_head_n() const;   // rows scored by the MTP heads
    const MmeTemplate& dv_head_mme(uint32_t M) const;

    uint32_t dense_bucket(uint32_t rows) const;
    uint32_t block_bucket(uint32_t nb) const;
    // Prepare DirectPlan with automatic idle-plan SCAL ECB pool eviction on OOM (never touches active mode's live plans!).
    // protect_mode: 0=T1, 1=Verify(keep_V), 2=PrefillMoE, 3=MTP, 4=PrefillGDN
    void prepare_plan(DirectPlan& P, int protect_mode, uint32_t keep_V = 0);

    // T=1 helpers (src/qwen4_moe_direct.cpp)
    uint32_t append_hc_read_t1(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                               int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                               bool hn_ready = false, bool quant_x = true, int sig_inj = -1,
                               uint32_t* inj_sig_out = nullptr);
    void append_moe_t1(DirectPlan& P, int& nsob, const std::string& lp, uint64_t h_mid, uint64_t h_out,
                       int wait_sob, uint32_t wait_tgt, int final_sig,
                       const std::string& next_ahc_norm = "", uint64_t tap_dst = 0, int32_t tap_idx = -1);
    DirectPlan& get_embed_plan();
    DirectPlan& get_ple_plan(uint32_t slot, int side);
    DirectPlan& get_gdn_plan(uint32_t slot, uint32_t L, int side, int ssm_side);
    DirectPlan& get_qsa_attn_plan(uint32_t slot, uint32_t L, int side, uint32_t dense_S, uint32_t sparse_NB);
    DirectPlan& get_qsa_moe_plan(uint32_t L);
    DirectPlan& get_head_plan(int mode);  // 0=full logits, 1=argmax, 2=topk64

    // Unified Verify helpers (V in {4, 8, 16}, src/qwen4_moe_verify.cpp)
    struct VScratch {
        uint64_t h0 = 0, h1 = 0, hn = 0, hc_d0 = 0, hc_d1 = 0, hc_d1_sc = 0, hc_u = 0, x_in = 0, inj_raw = 0;
        uint64_t ple_k = 0, ple_v = 0, ple_kn = 0, ple_qn = 0, ple_gv = 0;
        uint64_t gdn_qkvz = 0, gdn_qkv_c = 0, gdn_ba = 0, gdn_pr = 0, attn_gated = 0, y_out = 0;
        uint64_t qsa_q = 0, qsa_gate = 0, qsa_k_new = 0, qsa_v_new = 0;
        uint64_t qsa_idx_q = 0, qsa_sc = 0, qsa_probs = 0, qsa_pv = 0;
        uint64_t qsa_sel_k = 0, qsa_sel_v = 0, qsa_sel_blks = 0;
        uint64_t mlp_gsh = 0, mlp_sh_gate = 0, mlp_sh_act = 0, mlp_sh_sc = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0, u_exp = 0, u_tok = 0, u_slot = 0, u_m1 = 0, u_m2 = 0, u_m4 = 0;
        uint64_t mlp_act_f8 = 0, mlp_act_sc = 0, mlp_ys = 0, mlp_ys_part = 0;
        uint64_t xq_f8 = 0, xq_sc = 0;
    };
    static constexpr uint64_t kVOffIds     = 0;
    static constexpr uint64_t kVOffRows    = 256;
    static constexpr uint64_t kVOffPos0    = 512;
    static constexpr uint64_t kVOffAcc     = 768;
    static constexpr uint64_t kVOffPar     = 1024;
    static constexpr uint64_t kVOffAncMask = 1280;
    static constexpr uint64_t kVOffPath    = 1536;
    static constexpr uint64_t kVOffCos     = 1792;                    // 16 * 64 * 4 = 4096 B
    static constexpr uint64_t kVOffSin     = 5888;                    // 16 * 64 * 4 = 4096 B
    static constexpr uint64_t kVOffPle     = 9984;                    // 16 * 2048 * 2 = 65536 B
    static constexpr uint64_t kVCtrlBytes  = 9984 + 16 * 2048 * 2;    // 75520 B

    uint32_t v_append_hc_read(DirectPlan& P, int& nsob, uint32_t V, uint64_t h_in, const std::string& w_pref,
                              int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                              bool hn_ready, bool quant_f8, bool write_bf16, int sig_inj = -1,
                              uint32_t* inj_sig_out = nullptr);
    uint32_t v_append_moe(DirectPlan& P, int& nsob, uint32_t V, uint32_t t_valid, const std::string& lp,
                          uint64_t h_mid, uint64_t h_out, int wait_sob, uint32_t wait_tgt, int final_sig,
                          const std::string& next_ahc_norm, uint64_t tap_dst, int32_t tap_idx, bool save_hc_last,
                          int h_out_tag = -1);
    DirectPlan& get_v_embed_plan(uint32_t V);
    DirectPlan& get_v_ple_plan(uint32_t V, uint32_t slot, int side);
    DirectPlan& get_v_gdn_plan(uint32_t V, uint32_t t_valid, uint32_t slot, uint32_t L, int side, int ssm_side);
    void append_v_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t V, uint32_t slot, uint32_t L, int side,
                                 uint32_t dense_S, uint32_t sparse_NB);
    DirectPlan& get_v_qsa_moe_plan(uint32_t V, uint32_t t_valid, uint32_t L);
    DirectPlan& get_v_head_plan(uint32_t V, int mode);  // 0=full logits, 1=argmax, 2=topk64
    void append_v_commit_plans(std::vector<DirectPlan*>& chain, uint32_t V, uint32_t slot, int side, int ssm_side,
                               uint32_t acc, bool need_qsa_idx, bool need_compact);

    // (MTP and Direct Prefill helpers declared below with their state)

    Qwen4Moe& m_;
    bool ready_ = false;
    bool sram_scratch_ = false;
    bool fp8_dense_ready_ = false;
    bool v_ready_ = false;
    bool mtp_ready_ = false;
    bool pf_ready_ = false;
    std::string mme_dir_;
    std::unique_ptr<DirectRuntime> rt_;
    std::map<std::string, uint64_t> isa_;
    std::map<std::string, MmeTemplate> mme_;

    // On-device FP8 dense weight bank (~2.2 GiB weights + ~16 MiB scales) + Permanent SRAM Pinning ([33..48 MiB))
    std::map<std::string, Fp8Weight> fp8_w_;
    DeviceBuffer fp8_w_q_, fp8_w_snat_, fp8_w_snat_bf16_, fp8_w_sint_;
    DeviceBuffer hc_up_f8_t_;
    std::map<std::string, uint64_t> hc_up_f8_t_off_;
    DeviceBuffer hc_sync_hbm_;
    uint64_t hc_sync_t1_ = 0;
    // q4m_hc_inject_norm_split: sync i32 [64, 128] (partial maxima, epoch flags, per-token RMW counters; one half per
    // split factor), zeroed at init and re-zeroed together with the T=1 sync slot by restore_sram_weights().
    static constexpr uint64_t kSplitSyncBytes = 64ull * 128ull * 4ull;
    DeviceBuffer split_sync_hbm_;
    uint64_t split_sync_ = 0;
    // Megakernel & self-fence sync i32 [64, 128] (32 KiB SRAM, rows 0..23 self_sync, rows 24..127 RMW barriers),
    // zeroed at init and re-zeroed together with hc_sync_t1_ and split_sync_ by restore_sram_weights().
    static constexpr uint64_t kMkSyncBytes = 64ull * 128ull * 4ull;
    DeviceBuffer mk_sync_hbm_;
    uint64_t mk_sync_ = 0;
    bool hcinj_split_ = false;
    uint32_t hcinj_force_s_ = 0;  // G2E_Q4M_HCINJ_SPLIT=s1|s2|s4 forces S (falls back to split_factor if S * V > 24)
    uint32_t hcinj_s(uint32_t V) const {
        if (!hcinj_split_) return 0;  // 0 = the original q4e kernel
        return (hcinj_force_s_ && hcinj_force_s_ * V <= 24) ? hcinj_force_s_ : split_factor(V);
    }
    // TPCs per token for the split kernels: all S * V TPCs must be co-resident (<= 24). 1 = keep the unsplit kernel.
    static uint32_t split_factor(uint32_t V) { return V <= 6 ? 4u : (V <= 12 ? 2u : 1u); }
    std::map<std::string, uint64_t> sram_w_, sram_snat_, sram_sint_, sram_sbf16_;
    bool hc1_t1_ = false;
    bool hc1_v_ = false;
    uint32_t hc1_v_max_ = 16;
    bool hc2_v_ = false;
    bool hc2_t1_ = false;
    bool hc3_t1_ = false;
    bool hc3_v_ = false;
    bool fused_rp_ = false;
    bool gdn_conv_f8s_ = false;
    bool gdn_bal_t1_ = false;
    bool gdn_bal_v_ = false;
    bool gdn_mk_v_ = false;
    bool moe_mk_v_ = false;
    bool gdn_commit_batch_ = false;
    bool qsa_prep_f8s_ = false;
    int plan_mode_ = 0;
    int moe_fused_mode_ = 0;  // 0=off, 1=fused w13+w2 for V>=6, 2=fused for V>=4, 5=4-way quarter-split fused+FP32 combine
    DeviceBuffer sram_w_stage_;
    uint64_t sram_w_start_ = 0, sram_w_bytes_ = 0;
    bool sram_w_dirty_ = false;
    std::vector<float> lm_w_scale_host_;

    // Static T=1 MoE constant queue buffers (ZERO planner launch for T=1!)
    DeviceBuffer t1_moe_const_;  // u_m1[9], u_m2[9], u_tok[8,8], u_slot[8,8]
    uint64_t t1_u_m1_ = 0, t1_u_m2_ = 0, t1_u_tok_ = 0, t1_u_slot_ = 0;

    // T=1 state & plans
    Scratch s_{};
    DeviceBuffer scratch_hbm_, t1_idx_sc_, t1_bsc_, ctrl_dev_, logits_dev_, am_dev_, topk_t1_dev_;
    std::vector<uint8_t> ctrl_host_;
    std::unique_ptr<DirectPlan> embed_plan_;
    std::vector<DirectPlan*> t1_chain_buf_;
    std::vector<DirectPlan*> v_chain_buf_;
    std::unique_ptr<DirectPlan> head_plan_[3];
    std::unique_ptr<DirectPlan> ple_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> gdn_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> qsa_attn_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> qsa_moe_plans_;

    // Unified Verify state & plans (V in {4, 8, 16})
    VScratch v_{};
    DeviceBuffer v_scratch_hbm_, v_ys_part_hbm_, v_ctrl_dev_;
    DeviceBuffer v_ple_gvn_;      // BF16 [16, 8192]
    DeviceBuffer v_gdn_qkv_c_;    // BF16 [30, 16, 8192]
    DeviceBuffer v_gdn_raw_;      // BF16 [30, 16, 8192]
    DeviceBuffer v_gdn_ba_;       // BF16 [30, 16, 64]
    DeviceBuffer v_gdn_kq_;       // F32  [30, 32, 32, 128]
    DeviceBuffer v_gdn_u_;        // F32  [30, 32, 16, 128]
    DeviceBuffer v_gdn_meta_;     // F32  [30, 32, 576]
    DeviceBuffer v_qsa_qkv_idx_;  // BF16 [10, 16, 9856]
    DeviceBuffer v_idx_sc_;       // F32  [16, 4, max_nb]
    DeviceBuffer v_bsc_;          // F32  [16, max_nb]
    static constexpr uint32_t kUtkHistW      = 2240;
    static constexpr uint32_t kUtkEqCap      = 264192;  // 262144 + 2048 alignment headroom across 24 TPCs
    static constexpr uint64_t kUtkOffHist    = 0;
    static constexpr uint64_t kUtkOffMeta    = kUtkOffHist + uint64_t(kUtkHistW) * 24ull * 4ull;
    static constexpr uint64_t kUtkOffCandGt  = kUtkOffMeta + 128ull * 4ull;
    static constexpr uint64_t kUtkOffEqIdx   = kUtkOffCandGt + 2048ull * 4ull;
    static constexpr uint64_t kUtkOffEqOrd   = kUtkOffEqIdx + uint64_t(kUtkEqCap) * 4ull;
    static constexpr uint64_t kUtkScrBytes   = kUtkOffEqOrd + uint64_t(kUtkEqCap) * 4ull;

    DeviceBuffer v_utk_scr_;      // Shared 24-TPC parallel radix top-k scratch (~2.23 MiB HBM for up to 1M ctx: T=1/MTP/Verify!)
    bool t1_tk_par_ready_ = false;
    bool v_utk_par_ready_ = false;
    DeviceBuffer vc_sc32_buf_;    // Optional VeriCompact 3-layer pooled b=32 QSA scores F32 [vc_max_b32_, 3]
    uint32_t vc_max_b32_ = 0;
    int32_t vc_pool_mode_ = 0;
    DeviceBuffer v_logits_dev_;   // F32  [16, vocab]
    DeviceBuffer v_am_dev_;       // 512 B
    DeviceBuffer v_topk_dev_;     // 108 KiB: val[256,3,16], idx[256,3,16], meta[64,3,16]
    DeviceBuffer v_taps_dev_;     // BF16 [16, 10240] (DFlash2 taps!)
    DeviceBuffer v_taps_comp_;    // BF16 [16, 10240]
    DeviceBuffer v_hc_last_;      // BF16 [16, 8192]  (Native 1L MTP pre-mixer HC!)
    DeviceBuffer v_hc_comp_;      // BF16 [16, 8192]  (Compacted accepted HC for MTP!)
    std::vector<uint8_t> v_ctrl_host_;
    std::vector<uint8_t> v_topk_host_;
    bool v_pending_ = false;
    bool v_was_dense_qsa_ = true;
    uint32_t v_pending_V_ = 0;
    uint32_t v_topk_cached_V_ = 0;
    uint32_t v_orig_pos_ = 0;
    std::array<int64_t, 2> v_orig_ple_ctx_{};
    std::array<int32_t, 16> v_last_par_{};

    struct VPlanCached {
        std::unique_ptr<DirectPlan> plan;
        uint64_t last_addr0 = 0;
        uint64_t last_addr1 = 0;
        uint64_t last_addr2 = 0;
        uint64_t last_addr3 = 0;
    };
    struct VPlanVecCached {
        std::vector<std::unique_ptr<DirectPlan>> plans;
        uint64_t last_addr0 = 0;
        uint64_t last_addr1 = 0;
        uint64_t last_addr2 = 0;
    };
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v_embed_plans_;
    std::map<std::pair<uint32_t, int>, VPlanCached> v_ple_plans_;  // (V, side) -> 0 patch on steady decode!
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, int, int>, VPlanCached> v_gdn_plans_;  // (V, t_valid, L, side, ssm_side)
    // Keyed by (V, L, cap, dense_S, sparse_NB); kc/vc/idx_blk_k patched only when slot changes -> 0 patch on steady decode!
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>, VPlanVecCached> v_qsa_attn_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> v_qsa_moe_plans_;  // (V, t_valid, L)
    std::map<std::pair<uint32_t, int>, std::unique_ptr<DirectPlan>> v_head_plans_;  // (V, mode)
    std::unique_ptr<DirectPlan> v_ple_commit_plan_;
    std::map<std::tuple<uint32_t, int, int>, VPlanVecCached> v_gdn_commit_plans_;  // (V, side, ssm_side)
    std::map<std::pair<uint32_t, int>, VPlanCached> v_qsa_idx_commit_plans_;       // (cap, side)
    std::map<std::pair<uint32_t, int>, VPlanCached> v_kv_qsa_commit_plans_;        // (cap, side): fused kv_compact + qsa_idx_commit
    std::map<uint32_t, VPlanCached> v_qsa_compact_plans_;
    std::unique_ptr<DirectPlan> v_taps_compact_plan_;
    std::unique_ptr<DirectPlan> v_hc_compact_plan_;
    std::unique_ptr<DirectPlan> v_taps_hc_compact_plan_;

    // Native 1L MTP state & plans
    static constexpr uint64_t kMT1OffIds    = 0;
    static constexpr uint64_t kMT1OffRows   = 256;
    static constexpr uint64_t kMT1OffPos0   = 512;
    static constexpr uint64_t kMT1OffCos    = 768;
    static constexpr uint64_t kMT1OffSin    = 1024;
    static constexpr uint64_t kMT1CtrlBytes = 1280;
    DeviceBuffer mtp_ctrl_dev_;
    DeviceBuffer mtp_t1_ctrl_dev_;     // Dedicated 1.25 KiB ctrl for Lane-2 overlapped mtp_t1 (never aliases mtp_kv_only!)
    DeviceBuffer mtp_h_cur_;           // BF16 [8192] current MTP pre-mixer HC (for multi-step K>1)
    DeviceBuffer mtp_spec_tail_k_[2];  // BF16 [4, 128] speculative indexer tail ping-pong (never corrupts real tail!)
    DeviceBuffer mtp_spec_tail_cs_[2]; // F32  [2, 64]
    DeviceBuffer mtp_pf_hbm_;          // HBM scratch for MTP KV-only prefill (up to T=512: ef8/hf8/eraw/hraw/h0/hn/hc/x/qkv)
    DeviceBuffer mtp_logits_dev_, mtp_am_dev_, mtp_topk_dev_;
    uint32_t dv_n_ = 0;                // 0 = draft heads use the full vocab
    std::vector<int32_t> dv_ids_;      // [dv_n_] token id of each pruned head row
    DeviceBuffer dv_lm_q_, dv_lm_s_, dv_ids_dev_;  // FP8 [dv_n_, H], F32 [dv_n_], I32 [dv_n_]
    std::vector<uint8_t> mtp_ctrl_host_;
    std::vector<uint8_t> mtp_t1_ctrl_host_;
    std::vector<uint8_t> mtp_topk_host_;
    uint8_t mtp_am_host_[512]{};
    std::map<std::tuple<uint32_t, int, uint32_t, uint32_t, int, int, uint32_t>, std::vector<std::unique_ptr<DirectPlan>>> mtp_t1_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> mtp_kv_only_plans_;  // keyed by (T, cap, lane)
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> mtp_v4_plans_;       // keyed by (dense_S, cap); dense_S=0 -> sparse
    std::map<uint32_t, std::unique_ptr<DirectPlan>> mtp_v4_gather_plans_;                     // keyed by cap

    // Rolling-SRAM Exact Lossless BF16 Direct Prefill MoE state (T in {128, 512, 1024, 2048, 4096, 8192})
    static constexpr uint32_t kPfNumBuckets = 6;
    static constexpr uint32_t kPfMaxT = 8192;
    static constexpr uint32_t kPfFlatRows = 69632;  // >= 8192 * 8 + 256 * 16 = 69632 (exact upper bound!)
    static constexpr uint32_t kPfB13 = 4;           // 4 BF16 w13 experts/half = 16 MiB (32 MiB ping-pong!)
    static constexpr uint32_t kPfB2  = 8;           // 8 BF16 w2  experts/half = 16 MiB (32 MiB ping-pong!)
    static constexpr uint32_t kPfB13Fp8 = 8;        // baseline 8 FP8 w13 experts/half = 16 MiB (dynamically up to 11 = 22 MiB!)
    static constexpr uint32_t kPfB2Fp8  = 16;       // baseline 16 FP8 w2 experts/half = 16 MiB (dynamically up to 22 = 22 MiB!)
    static constexpr uint32_t kPfStepsPerChunk = 32;// 256/4 = 64 -> 2 chunks w13 (BF16); 256/11 = 24 -> 1 chunk (FP8)!
    static constexpr uint32_t kPfE13Count = 320;    // 320 * 4 = 1280 B (exact 256B multiple -> pf_.e2 contiguous after pf_.e13!)
    static constexpr uint32_t kPfE2Count  = 320;    // covers B13=4..11, B2=8..22 cleanly!
    static constexpr uint32_t kPfDynBaseW2 = 64;
    static constexpr uint32_t kPfDynStages = 96;          // 64 w13 + 32 w2

    struct PfScratch {
        uint64_t hn = 0, hc_d0 = 0, hc_d1 = 0, hc_u = 0, x_in = 0, x_f8 = 0, x_sc = 0, inj_raw = 0;
        uint64_t mlp_gsh = 0, mlp_shg = 0, mlp_sh_act = 0, mlp_sh_sc = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0;
        uint64_t hist = 0, cnt = 0, exp_base = 0, off = 0, slot_row = 0;
        uint64_t e13 = 0, e2 = 0, ctrl = 0;
    };
    struct PfCachedPlan {
        std::unique_ptr<DirectPlan> plan;
        uint64_t h_mid = 0, h_out = 0;
        uint32_t valid_t = 0;
    };
    PfScratch pf_{};
    bool pf_sram_ = false;
    bool pf_fp8_moe_ = false;
    bool pf_fp8_shdn_ = false;
    bool pf_fused_shg_ = false;
    uint32_t pf_b13_fp8_ = kPfB13Fp8;
    uint32_t pf_b2_fp8_ = kPfB2Fp8;
    uint32_t pf_max_t_ = 0;
    uint32_t pf_last_vt_ = 0;
    uint32_t pf_cached_bi_ = UINT32_MAX;
    uint64_t pf_sram_half_[2] = {0, 0};
    DeviceBuffer pf_sram_fb_, pf_small_hbm_, pf_xq_, pf_gu_y_, pf_aq_, pf_row_sc_, pf_smax_buf_;
    DeviceBuffer pf_ahc_hn_, pf_ahc_f8_, pf_ahc_sc_;
    const MmeTemplate* pf_bgt_[7] = {};     // BF16: 16, 32, 64, 96, 128, 192, 256
    const MmeTemplate* pf_bdt_[7] = {};
    const MmeTemplate* pf_bgt_f8_[7] = {};  // Native FP8: 16, 32, 64, 96, 128, 192, 256
    const MmeTemplate* pf_bdt_f8_[7] = {};
    std::unique_ptr<DirectDynMmeSet> pf_dyn_;
    std::array<int32_t, 256> pf_host_cnt_{};
    std::array<int32_t, kPfE13Count + kPfE2Count> pf_host_e_lists_{};
    std::map<std::tuple<uint32_t, uint32_t, bool, bool>, PfCachedPlan> pf_plan_a1_;
    std::map<std::tuple<uint32_t, uint32_t, bool, bool>, PfCachedPlan> pf_plan_ahc_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_plan_a2_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_w13_chunks_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_w2_chunks_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_swiglu_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint64_t>, PfCachedPlan> pf_combine_plan_;
    double pf_last_a1_ms_ = 0.0, pf_last_host_ms_ = 0.0, pf_last_chain_ms_ = 0.0, pf_last_gdn_loop_ms_ = 0.0, pf_last_ahc_ms_ = 0.0, pf_last_qsa_idx_ms_ = 0.0, pf_last_qsa_sel_ms_ = 0.0;

    // DirectPlan Rolling-SRAM Sparse QSA Indexer + BF16 5-Iter Tile Selector + Direct KV Gather (cap-independent Synapse!)
    bool pf_qsa_ready_ = false;
    bool pf_qsa_gather_ready_ = false;
    uint64_t pfq_sc_[2] = {0, 0}, pfq_iq_s2_ = 0, pfq_tile_bsc_ = 0;
    DeviceBuffer pfq_sel_blks_, pfq_bo_dev_;
    std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t> pfq_cached_key_{};
    std::unique_ptr<DirectPlan> pfq_pack_plan_;
    std::vector<std::unique_ptr<DirectPlan>> pfq_chunk_plans_;
    std::unique_ptr<DirectPlan> pfq_sel_plan_;
    std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> pfq_gather_key_{};
    std::unique_ptr<DirectPlan> pfq_gather_plan_;

    // DirectPlan 100% SRAM-Resident GDN State Loop + Pipelined Double-Buffered In-SRAM C=128 Schur Merge (34 MiB SRAM!)
    bool pf_gdn_ready_ = false;
    bool pf_gdn_c128_ = false;
    bool pf_gdn_c128_pp_ = false;
    bool pf_gdn_plans_built_ = false;
    uint64_t pfg_s_eo_ = 0, pfg_sb_[2] = {0, 0}, pfg_ws_ = 0, pfg_delta_ = 0, pfg_ds_ = 0;
    uint64_t pfg_o1_[2] = {0, 0}, pfg_o2_[2] = {0, 0};
    uint64_t pfg_m_cba_ = 0, pfg_m_dq_ = 0, pfg_m_cu_ = 0, pfg_m_cw_ = 0, pfg_pairs_ = 0, pfg_gl_m_ = 0;
    uint64_t pfg_pairs_pp_[2] = {0, 0}, pfg_gl_m_pp_[2] = {0, 0};
    uint64_t pfg_u_ = 0, pfg_w_ = 0, pfg_qd_ = 0, pfg_kd_ = 0, pfg_out_c_ = 0, pfg_p_intra_ = 0, pfg_gl_ = 0;
    std::unique_ptr<DirectPlan> pfg_init_plan_;
    std::unique_ptr<DirectPlan> pfg_fini_plan_;
    std::array<std::unique_ptr<DirectPlan>, 8> pfg_body_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<DirectPlan>> pfg_pp_plans_;
    void build_pf_gdn_plans();
    DirectPlan& get_pfg_init_plan(uint64_t ssm_in_addr);
    DirectPlan& get_pfg_fini_plan(uint64_t ssm_out_addr, uint64_t out_c_tail_addr);
    DirectPlan& get_pfg_pp_plan(uint32_t c, bool is_last);

    uint64_t pf_smax_w13_addr(uint32_t L) const     { return pf_smax_buf_.address() + uint64_t(L) * 4096ull; }
    uint64_t pf_inv_smax_w13_addr(uint32_t L) const { return pf_smax_buf_.address() + uint64_t(L) * 4096ull + 1024ull; }
    uint64_t pf_smax_w2_addr(uint32_t L) const      { return pf_smax_buf_.address() + uint64_t(L) * 4096ull + 2048ull; }
    uint64_t pf_inv_smax_w2_addr(uint32_t L) const  { return pf_smax_buf_.address() + uint64_t(L) * 4096ull + 3072ull; }

    DirectPlan& get_pf_plan_a1(uint32_t L, uint32_t bi, uint64_t h_mid, bool hn_ready, bool hn_q8_ready);
    DirectPlan& get_pf_plan_ahc(uint32_t L, uint32_t bi, uint64_t h_in, uint64_t inj_out, bool hn_ready, bool write_bf16);
    DirectPlan& get_pf_plan_a2(uint32_t L, uint32_t bi);
    DirectPlan& get_pf_w13_chunk(uint32_t L, uint32_t ci);
    DirectPlan& get_pf_w2_chunk(uint32_t L, uint32_t ci);
    DirectPlan& get_pf_swiglu_plan(uint32_t L, uint32_t bi);
    DirectPlan& get_pf_combine_plan(uint32_t L, uint32_t bi, uint64_t h_mid, uint64_t h_out, uint32_t valid_t,
                                    bool emit_next_ahc_hn);
    const std::vector<std::unique_ptr<DirectPlan>>& get_mtp_t1_plans(uint32_t slot, int side, uint32_t dense_S, uint32_t sparse_NB,
                                                                     int head_mode, int tail_mode, uint32_t lane = 2);
    DirectPlan& get_mtp_kv_only_plan(uint32_t T, uint32_t lane = 2);
    DirectPlan& get_mtp_v4_plan(uint32_t dense_S);
    DirectPlan& get_mtp_v4_gather_plan();
    bool prepare_mtp_wave_plans(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0, bool topk64,
                                DirectPlan*& kv_plan_out, std::vector<DirectPlan*>& t1_plans_out, int& side_after_out,
                                uint32_t kv_lane = 2, uint32_t t1_lane = 2,
                                std::vector<DirectRuntime::PdmaH2D>* h2d_out = nullptr);
    DirectPlan* prepare_mtp_kv_only_wave_plan(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0,
                                              uint32_t lane, int& side_after_out,
                                              std::vector<DirectRuntime::PdmaH2D>* h2d_out = nullptr);
    void append_mtp_step0_d2h(bool topk64, std::vector<DirectRuntime::PdmaD2H>& d2h_out);
    int32_t read_mtp_step0_result(bool topk64, TopK64Part* tk_out, bool d2h_already_done = false);
    void mtp_step_v4(const int32_t ids[4], const int32_t hidx[4], const int32_t anc_mask[4],
                     uint32_t p0, uint32_t slot_base, uint32_t depth_pos, uint32_t out_h_row,
                     bool is_sparse, uint32_t dense_S, TopK64Part out_tk[4]);
};

}  // namespace g2e
