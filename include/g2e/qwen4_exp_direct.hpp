// Direct MME + TPC + SRAM fast decode path (T = 1) for Qwen3.8-Flash-Next NVFP4 (Qwen4Exp).
// Runs all 48 layers (36 GDN-sigmoid + 12 QSA dense/O(1)-sparse) + Layer-1 PLE + LM head in ONE
// hardware-chained DirectRuntime::run_chain() submission with all activations in Gaudi2's 48 MiB SRAM.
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

class Qwen4Exp;

class Qwen4ExpDirect {
public:
    explicit Qwen4ExpDirect(Qwen4Exp& m);
    ~Qwen4ExpDirect();
    Qwen4ExpDirect(const Qwen4ExpDirect&) = delete;
    Qwen4ExpDirect& operator=(const Qwen4ExpDirect&) = delete;

    // Must be called once after the initial Synapse TPC+MME warmup so on-device FP8 dense weight quantization
    // (~25 ms) and Verify8 / Direct-Prefill init execute on initialized hardware contexts.
    void finish_init();

    struct Fp8Weight {
        uint64_t q_off = 0;         // byte offset inside fp8_w_q_ (F8 [N, K])
        uint64_t snat_off = 0;      // byte offset inside fp8_w_snat_ (F32 [N], natural order)
        uint64_t snat_bf16_off = 0; // byte offset inside fp8_w_snat_bf16_ (BF16 [N], natural order)
        uint64_t sint_off = 0;      // byte offset inside fp8_w_sint_ (F32 [N_pad], 128-interleaved)
        uint32_t N = 0, K = 0, N_pad = 0;
    };

    bool ready() const { return ready_; }
    bool img_scatter_ready() const { return ready_ && isa_.count("q4e_img_scatter_bf16_gaudi2") != 0; }
    void scatter_image_features(uint64_t src_addr, uint64_t dst_addr, uint32_t n_tok);
    bool fp8_dense_ready() const { return fp8_dense_ready_; }
    bool fp8_only_dense() const { return fp8_only_dense_; }
    const Fp8Weight* find_fp8_weight(const std::string& name) const;
    const DeviceBuffer& fp8_w_q_buf() const { return fp8_w_q_; }
    const DeviceBuffer& fp8_w_snat_buf() const { return fp8_w_snat_; }
    const DeviceBuffer& fp8_w_sint_buf() const { return fp8_w_sint_; }
    uint64_t fp8_q_addr(const std::string& name) const;
    uint64_t fp8_snat_addr(const std::string& name) const;
    uint64_t fp8_snat_bf16_addr(const std::string& name) const;
    uint64_t fp8_sint_addr(const std::string& name) const;
    uint64_t tpc_isa(const std::string& name) const { return isa_.at(name); }
    bool has_tpc_isa(const std::string& name) const { return isa_.count(name) != 0; }
    std::string summary() const;
    DirectRuntime* runtime() { return rt_.get(); }

    // Drop cached GDN/QSA-MoE plans when DFlash2 tap capture is attached/detached.
    void clear_layer_plans();

    // Execute a single T = 1 decode step directly on MME + TPC + SRAM.
    // Caller must have synchronized m_.stream_ if prior work ran on Synapse.
    // Updates m_.pos_, m_.state_side_, m_.ple_ctx_, m_.last_ms_ in place.
    void step(int32_t tok, std::array<int32_t, 3> pos3d, bool want_logits,
              std::vector<float>* logits, int32_t* argmax_out);

    // Drop cached QSA plans tied to `slot`'s KV cache addresses / capacity.
    void on_slot_resized(uint32_t slot);

    // Optional request to fuse next-round DFlash2 Pass-1 draft inside commit_verify / commit_verify16 run_waves().
    struct CommitNextDraft {
        int32_t next_anchor = 0;
        float temp = 0.0f;
        const float* rand_u_64 = nullptr;
        Qwen4ExpDFlash2::Draft16Output* out = nullptr;
        bool done = false;
    };

    // On-device 1-pass Top-4-per-lane x 192 buckets (768 candidates) + exact max_m5 certificate per row!
    struct TopK64Part {
        std::array<float, 768> val{};
        std::array<int32_t, 768> idx{};
        float max_bound = 0.0f;
        float row_xsc = 1.0f;
    };

    // Batched T = 8 Direct Verify (linear chain OR arbitrary 8-node speculative tree via par[8]!) + exact path commit!
    bool verify_ready() const { return v8_ready_; }
    uint64_t vc_topb_addr() const { return s_.qsa_topb; }  // I32 [512] last QSA layer's top-K blocks
    uint64_t vc_sc32_addr() const { return vc_sc32_buf_.address(); }  // F32 [vc_max_b32_, 3]
    uint32_t vc_max_b32() const { return vc_max_b32_; }
    bool v8_topk64_ready() const { return v8_topk64_ready_; }
    void verify_block(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                      bool want_logits, std::vector<float>* logits_flat, std::array<int32_t, 8>* argmax_out,
                      std::span<const int32_t> par = {}, bool topk64 = false);
    void download_v8_logits_row(uint32_t row, float* dst);
    void download_v8_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst);
    void download_v8_topk64_all(TopK64Part out[8]);
    void commit_verify(uint32_t acc, std::span<const int32_t> accepted_tokens,
                       std::span<const int32_t> path = {}, CommitNextDraft* next_draft = nullptr);

    // Batched T = 16 Direct Verify (linear chain OR arbitrary 16-node speculative tree via par[16]!) + exact path commit!
    bool verify16_ready() const { return v16_ready_; }
    bool v16_topk64_ready() const { return v16_topk64_ready_; }
    void verify_block16(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                        std::span<const int32_t> par, bool want_logits,
                        std::vector<float>* logits_flat, std::array<int32_t, 16>* argmax_out,
                        bool topk64 = false);
    void download_v16_logits_row(uint32_t row, float* dst);
    void download_v16_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst);
    void download_v16_topk64_all(TopK64Part out[16]);
    void commit_verify16(uint32_t acc, std::span<const int32_t> path, std::span<const int32_t> accepted_tokens,
                         CommitNextDraft* next_draft = nullptr);

    // 2-Slot Batched Speculative Verify (2 x T=8 = 16 rows sharing ONE FP8 dense + Hybrid MoE + LM Head pass!)
    // Supports BOTH linear chains (default par empty) AND arbitrary 8-node 0Tr-FGCB-Tree per slot + O(1) sparse QSA!
    bool verify_batch_2x8_ready() const { return v16_ready_ && v8_ready_; }
    void verify_batch_2x8(uint32_t slotA, std::span<const int32_t> tokensA, std::span<const std::array<int32_t, 3>> pos3dA,
                          uint32_t slotB, std::span<const int32_t> tokensB, std::span<const std::array<int32_t, 3>> pos3dB,
                          bool want_logits,
                          std::vector<float>* logitsA, std::array<int32_t, 8>* argmaxA,
                          std::vector<float>* logitsB, std::array<int32_t, 8>* argmaxB,
                          std::span<const int32_t> parA = {}, std::span<const int32_t> parB = {},
                          bool topk64 = false);
    void commit_batch_2x8(uint32_t accA, std::span<const int32_t> acceptedA,
                          uint32_t accB, std::span<const int32_t> acceptedB,
                          std::span<const int32_t> pathA = {}, std::span<const int32_t> pathB = {});

    // Rolling-SRAM MME Grouped-NVFP4 Direct Prefill MoE (T in {128, 512, 1024, 2048, 4096, 8192}, src/qwen4_exp_dprefill.cpp)
    bool prefill_ready() const { return pf_ready_; }
    bool prefill_fuse_cb_norm() const { return pf_fuse_cb_norm_; }
    uint32_t prefill_max_t() const { return pf_max_t_; }
    const DeviceBuffer& prefill_hn_buf() const { return pf_small_hbm_; }
    const DeviceBuffer& prefill_ahc_hn_buf() const { return pf_ahc_hn_; }
    void prefill_moe_layer(uint32_t L, uint32_t T, uint32_t valid_t, uint64_t h_mid, uint64_t h_out,
                           bool hn_ready = false, bool emit_next_ahc_hn = false);
    void profile_prefill_moe(uint32_t T);

    // Micro-profile every stage of T=1 Direct decode (invoked once when G2E_Q4E_PROFILE=1).
    void profile_stages();
    void profile_v8();
    void profile_v16();
    void set_fast_t1_mask(uint32_t mask);

private:
    struct Scratch {
        uint64_t h0 = 0, h1 = 0;
        uint64_t hn = 0, hc_d0 = 0, hc_d1 = 0, hc_u = 0, x_in = 0, inj_raw = 0;
        uint64_t ple_k = 0, ple_v = 0, ple_kn = 0, ple_qn = 0, ple_gv = 0, ple_gvn = 0;
        uint64_t gdn_qkvz = 0, gdn_ba = 0, gdn_qkv_c = 0;
        uint64_t attn_gated = 0, y_out = 0;
        uint64_t qsa_qkv_idx = 0, qsa_q = 0, qsa_gate = 0, qsa_k_new = 0, qsa_v_new = 0;
        uint64_t qsa_idx_q = 0, qsa_idx_sc = 0, qsa_bsc = 0, qsa_topb = 0;
        uint64_t qsa_sel_k = 0, qsa_sel_v = 0, qsa_mask_tmp = 0;
        uint64_t qsa_sc = 0, qsa_probs = 0, qsa_pv = 0;
        uint64_t mlp_gsh = 0, mlp_sh_gate = 0, mlp_sh_act = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0, mlp_act = 0, mlp_ys = 0;
        uint64_t xq_f8 = 0, xq_sc = 0;
    };

    // Control block in HBM uploaded in ONE PDMA per token (~6.4 KiB)
    static constexpr uint64_t kOffIds = 0;
    static constexpr uint64_t kOffRows = 256;
    static constexpr uint64_t kOffPos0 = 512;
    static constexpr uint64_t kOffCos = 768;
    static constexpr uint64_t kOffSin = 1024;
    static constexpr uint64_t kOffPle = 1280;
    static constexpr uint64_t kCtrlBytes = 1280 + 2560 * 2;  // 6400 B

    uint32_t dense_bucket(uint32_t rows) const;
    uint32_t block_bucket(uint32_t nb) const;

    void append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                        int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj);
    void append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                    int wait_sob, uint32_t wait_tgt, int final_sig);

    DirectPlan& get_embed_plan();
    DirectPlan& get_ple_plan(uint32_t slot, int side);
    DirectPlan& get_gdn_plan(uint32_t slot, uint32_t L, int side, int ssm_side);
    DirectPlan& get_qsa_attn_plan(uint32_t slot, uint32_t L, int side, uint32_t dense_S, uint32_t sparse_NB);
    DirectPlan& get_qsa_moe_plan(uint32_t L);
    DirectPlan& get_head_plan(bool argmax_only);

    Qwen4Exp& m_;
    bool ready_ = false;
    bool sram_scratch_ = false;
    bool fp8_dense_ready_ = false;
    bool fp8_only_dense_ = false;
    uint32_t fast_t1_mask_ = 0;
    std::unique_ptr<DirectRuntime> rt_;
    std::map<std::string, uint64_t> isa_;
    std::map<std::string, MmeTemplate> mme_;

    // On-device quantized FP8 E4M3 dense weight bank (~4.30 GiB weights + ~19 MiB scales, built in ~25 ms at startup)
    void init_fp8_dense();
    std::map<std::string, Fp8Weight> fp8_w_;
    DeviceBuffer fp8_w_q_;
    DeviceBuffer fp8_w_snat_;
    DeviceBuffer fp8_w_snat_bf16_;
    DeviceBuffer fp8_w_sint_;
    std::vector<float> lm_w_scale_host_;

    Scratch s_{};
    DeviceBuffer scratch_hbm_;  // fallback if SRAM unavailable
    DeviceBuffer ctrl_dev_;     // HBM control block (6400 B)
    DeviceBuffer logits_dev_;   // HBM F32 [vocab]
    DeviceBuffer am_dev_;       // HBM 2 * 24 * 4 B (am_val[24] + am_idx[24])
    std::vector<uint8_t> ctrl_host_;

    std::unique_ptr<DirectPlan> embed_plan_;
    std::unique_ptr<DirectPlan> head_plan_[2];  // 0: logits, 1: argmax
    // Slot/side/ssm_side-independent via patch_addr (saves ~15 MiB per slot in hbm_shared!)
    std::unique_ptr<DirectPlan> ple_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> gdn_plans_;
    // key: (slot, L, side, dense_S, sparse_NB) — bounded LRU cap for multi-slot hbm_shared safety
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> qsa_attn_plans_;
    // key: L (independent of slot/side/bucket!)
    std::map<uint32_t, std::unique_ptr<DirectPlan>> qsa_moe_plans_;

    // ---- T = 8 Direct Verify state & plans (implemented in src/qwen4_exp_verify8.cpp) ----
    struct V8Scratch {
        uint64_t h0 = 0, h1 = 0, hn = 0, hc_d0 = 0, hc_d1 = 0, hc_u = 0, x_in = 0, inj_raw = 0;
        uint64_t ple_k = 0, ple_v = 0, ple_kn = 0, ple_qn = 0, ple_gv = 0;
        uint64_t gdn_qkvz = 0, gdn_pr = 0, attn_gated = 0, y_out = 0;
        uint64_t qsa_q = 0, qsa_qkv = 0, qsa_gate = 0, qsa_k_new = 0, qsa_v_new = 0;
        uint64_t qsa_idx_q = 0, qsa_sc = 0, qsa_probs = 0, qsa_pv = 0;
        uint64_t mlp_gsh = 0, mlp_sh_gate = 0, mlp_sh_act = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0, u_exp = 0, u_cnt = 0, u_tok = 0, u_slot = 0, u_m1 = 0, u_m2 = 0, u_mN = 0;
        uint64_t mlp_act = 0, mlp_act_f8 = 0, mlp_act_sc = 0, mlp_ys = 0;
        uint64_t xq_f8 = 0, xq_sc = 0;
    };
    static constexpr uint64_t kV8OffIds     = 0;
    static constexpr uint64_t kV8OffRows    = 256;
    static constexpr uint64_t kV8OffPos0    = 512;
    static constexpr uint64_t kV8OffAcc     = 768;
    static constexpr uint64_t kV8OffPar     = 1024;
    static constexpr uint64_t kV8OffAncMask = 1280;
    static constexpr uint64_t kV8OffPath    = 1536;
    static constexpr uint64_t kV8OffCos     = 1792;                    // 8 * 64 * 4 = 2048 B
    static constexpr uint64_t kV8OffSin     = 3840;                    // 8 * 64 * 4 = 2048 B
    static constexpr uint64_t kV8OffPle     = 5888;                    // 8 * 2560 * 2 = 40960 B
    static constexpr uint64_t kV8CtrlBytes  = 5888 + 8 * 2560 * 2;     // 46848 B

    void init_hyb_moe_sram();
    void init_v8();
    uint32_t v8_append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                               int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                               bool skip_norm = false, bool quant_f8 = false, bool write_bf16 = true);
    uint32_t v8_append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                           int wait_sob, uint32_t wait_tgt, int final_sig, bool norm_ready = false);
    DirectPlan& get_v8_embed_plan();
    DirectPlan& get_v8_ple_plan(uint32_t slot, int side);
    DirectPlan& get_v8_gdn_plan(uint32_t slot, uint32_t L, int side, int ssm_side);
    void append_v8_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t slot, uint32_t L, int side,
                                  uint32_t dense_S, uint32_t sparse_NB);
    DirectPlan& get_v8_qsa_moe_plan(uint32_t L);
    DirectPlan& get_v8_head_plan(int mode);  // 0=full logits, 1=argmax, 2=topk64
    void append_v8_commit_plans(std::vector<DirectPlan*>& chain, uint32_t slot, int side, int ssm_side,
                                uint32_t acc, bool need_qsa_idx, bool need_compact);

    bool v8_ready_ = false;
    bool v8_topk64_ready_ = false;
    bool v8_moe_f8_ = false;
    bool v8_hyb_moe_ = false;
    bool v8_hyb_m12_ = false;
    bool v8_fuse_cb_norm_ = false;
    bool v8_fuse_hc_q8_ = false;
    bool v8_fuse_f8s_ = false;
    bool v8_fuse_hc_f8_ = false;
    bool v8_fast_qsa_commit_ = false;
    bool v8_sparse_tree_ = false;
    bool v8_tree_ready_ = false;
    bool v8_was_dense_qsa_ = true;
    bool v8_pending_ = false;
    uint32_t v8_orig_pos_ = 0;
    std::array<int64_t, 2> v8_orig_ple_ctx_{};
    V8Scratch v8_{};
    DeviceBuffer v8_scratch_hbm_;
    DeviceBuffer v8_ctrl_dev_;
    DeviceBuffer v8_ple_gvn_;      // BF16 [8, 10240]
    DeviceBuffer v8_gdn_qkv_c_;    // BF16 [36, 8, 10240]
    DeviceBuffer v8_gdn_raw_;      // BF16 [36, 8, 10240]
    DeviceBuffer v8_gdn_ba_;       // BF16 [36, 8, 96]
    DeviceBuffer v8_gdn_kq_;       // F32  [36, 48, 16, 128] (rows 0..7=K, 8..15=Q)
    DeviceBuffer v8_gdn_u_;        // F32  [36, 48, 8, 128]  (solved u_0..u_7 for lazy rank-acc commit)
    DeviceBuffer v8_gdn_meta_;     // F32  [36, 48, 576]     (dec, beta, D, G, A matching chunk16_prep/solve/commit)
    DeviceBuffer v8_qsa_qkv_idx_;  // BF16 [12, 8, 13952]
    DeviceBuffer v8_idx_sc_;       // F32 [8, 4, max_nb]
    DeviceBuffer v8_bsc_;          // F32 [8, max_nb]
    DeviceBuffer vc_sc32_buf_;     // Optional VeriCompact 3-layer pooled b=32 QSA scores F32 [vc_max_b32_, 3]
    uint32_t vc_max_b32_ = 0;
    int32_t vc_pool_mode_ = 0;
    DeviceBuffer v8_logits_dev_;   // F32 [8, vocab]
    DeviceBuffer v8_am_dev_;       // 512 B: [0..95] am_val[3,8], [256..351] am_idx[3,8]
    DeviceBuffer v8_topk_dev_;     // 54 KiB HBM: val[256,3,8], idx[256,3,8], meta[64,3,8]
    std::vector<uint8_t> v8_ctrl_host_;

    std::unique_ptr<DirectPlan> v8_embed_plan_;
    std::unique_ptr<DirectPlan> v8_head_plan_[3];
    // Slot/side/ssm_side-independent via patch_addr (saves ~35 MiB per slot in hbm_shared — supports 8 slots forever!)
    std::unique_ptr<DirectPlan> v8_ple_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v8_gdn_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t, uint32_t>, std::vector<std::unique_ptr<DirectPlan>>> v8_qsa_attn_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v8_qsa_moe_plans_;
    std::vector<std::unique_ptr<DirectPlan>> v8_commit_gdn_plans_;
    std::unique_ptr<DirectPlan> v8_commit_taps_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v8_commit_kv_plans_;
    std::map<std::tuple<uint32_t, int, uint32_t>, std::unique_ptr<DirectPlan>> v8_commit_qsa_plans_;

    // ---- T = 16 Direct Verify (Linear + 16-Node Speculative Tree, src/qwen4_exp_verify16.cpp) ----
    static constexpr uint64_t kV16OffIds     = 0;
    static constexpr uint64_t kV16OffRows    = 256;
    static constexpr uint64_t kV16OffPos0    = 512;
    static constexpr uint64_t kV16OffAcc     = 768;
    static constexpr uint64_t kV16OffPar     = 1024;
    static constexpr uint64_t kV16OffAncMask = 1280;
    static constexpr uint64_t kV16OffPath    = 1536;
    static constexpr uint64_t kV16OffCos     = 1792;                    // 16 * 64 * 4 = 4096 B
    static constexpr uint64_t kV16OffSin     = 5888;                    // 16 * 64 * 4 = 4096 B
    static constexpr uint64_t kV16OffPle     = 9984;                    // 16 * 2560 * 2 = 81920 B
    static constexpr uint64_t kV16CtrlBytes  = 9984 + 16 * 2560 * 2;    // 91904 B

    void init_v16();
    uint32_t v16_append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                                int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                                bool skip_norm = false, bool quant_f8 = false, bool write_bf16 = true);
    uint32_t v16_append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                            int wait_sob, uint32_t wait_tgt, int final_sig, bool norm_ready = false);
    DirectPlan& get_v16_embed_plan();
    DirectPlan& get_v16_ple_plan(uint32_t slot, int side);
    DirectPlan& get_v16_gdn_plan(uint32_t slot, uint32_t L, int side, int ssm_side);
    void append_v16_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t slot, uint32_t L, int side,
                                   uint32_t dense_S, uint32_t sparse_NB);
    DirectPlan& get_v16_qsa_moe_plan(uint32_t L);
    DirectPlan& get_v16_head_plan(int mode);  // 0=full logits, 1=argmax, 2=topk64
    void append_v16_commit_plans(std::vector<DirectPlan*>& chain, uint32_t slot, int side, int ssm_side,
                                 uint32_t acc, bool need_qsa_idx, bool need_compact);

    bool hyb_sram_ready_ = false;
    bool v16_ready_ = false;
    bool v16_topk64_ready_ = false;
    bool v16_moe_f8_ = false;
    bool v16_hyb_moe_ = false;
    bool v16_hyb_m12_ = false;
    bool v16_fuse_cb_norm_ = false;
    bool v16_fuse_hc_q8_ = false;
    bool v16_fuse_f8s_ = false;
    bool v16_fuse_hc_f8_ = false;
    bool v16_fast_qsa_commit_ = false;
    bool v16_sparse_tree_ = false;
    bool utk_par_ready_ = false;
    DeviceBuffer utk_scr_;          // 768 KiB HBM fallback scratch for 24-TPC parallel radix QSA union top-507 (prefers SRAM [15.0..15.75 MiB))
    uint64_t utk_scr_addr_ = 0;
    static constexpr uint32_t kUtkHistW     = 2240u;      // 2048 bins + 128 super16 + 64 meta (256B-aligned row!)
    static constexpr uint64_t kUtkOffHist   = 0ull;       // i32 [2240, 24]  = 215,040 B
    static constexpr uint64_t kUtkOffMeta   = 215040ull;  // i32 [128]       =     512 B
    static constexpr uint64_t kUtkOffCandGt = 215552ull;  // i32 [2048]      =   8,192 B
    static constexpr uint64_t kUtkOffEqIdx  = 223744ull;  // i32 [67584]     = 270,336 B
    static constexpr uint64_t kUtkOffEqOrd  = 494080ull;  // i32 [67584]     = 270,336 B
    static constexpr uint64_t kUtkScrBytes  = 786432ull;  // 768 KiB (764,416 B used)
    bool v16_pending_ = false;
    bool v16_was_dense_qsa_ = true;
    uint32_t v16_orig_pos_ = 0;
    std::array<int64_t, 2> v16_orig_ple_ctx_{};
    V8Scratch v16_{};
    struct V16HybScratch {
        uint64_t h_exp = 0, h_cnt = 0, h_tok = 0, h_slot = 0;
        uint64_t w0 = 0, w1 = 0, a = 0, c = 0, xsc = 0, asc = 0;
    } v16_hyb_{};
    DeviceBuffer v16_scratch_hbm_;
    DeviceBuffer v16_ctrl_dev_;
    DeviceBuffer v16_ple_gvn_;      // BF16 [16, 10240]
    DeviceBuffer v16_gdn_qkv_c_;    // BF16 [36, 16, 10240]
    DeviceBuffer v16_gdn_raw_;      // BF16 [36, 16, 10240]
    DeviceBuffer v16_gdn_ba_;       // BF16 [36, 16, 96]
    DeviceBuffer v16_gdn_kq_;       // F32  [36, 48, 32, 128]
    DeviceBuffer v16_gdn_u_;        // F32  [36, 48, 16, 128]
    DeviceBuffer v16_gdn_meta_;     // F32  [36, 48, 576]
    DeviceBuffer v16_qsa_qkv_idx_;  // BF16 [12, 16, 13952]
    DeviceBuffer v16_idx_sc_;       // F32  [16, 4, max_nb]
    DeviceBuffer v16_bsc_;          // F32  [16, max_nb]
    DeviceBuffer v16_logits_dev_;   // F32  [16, vocab]
    DeviceBuffer v16_am_dev_;       // 1024 B: [0..191] am_val[3,16], [512..703] am_idx[3,16]
    DeviceBuffer v16_topk_dev_;     // 108 KiB HBM: val[256,3,16], idx[256,3,16], meta[64,3,16]
    std::vector<uint8_t> v16_ctrl_host_;

    std::unique_ptr<DirectPlan> v16_embed_plan_;
    std::unique_ptr<DirectPlan> v16_head_plan_[3];
    std::unique_ptr<DirectPlan> v16_ple_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v16_gdn_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t, uint32_t>, std::vector<std::unique_ptr<DirectPlan>>> v16_qsa_attn_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v16_qsa_moe_plans_;
    std::vector<std::unique_ptr<DirectPlan>> v16_commit_gdn_plans_;
    std::unique_ptr<DirectPlan> v16_commit_taps_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> v16_commit_kv_plans_;
    std::map<std::tuple<uint32_t, int, uint32_t>, std::unique_ptr<DirectPlan>> v16_commit_qsa_plans_;

    // ---- 2-Slot Batched 2x8 Verify Plans & State (reuses v16_ & v8_ buffers, supports 8-node trees + O(1) sparse!) ----
    DirectPlan& get_b2x8_ple_plan(uint32_t slotA, int sideA, uint32_t slotB, int sideB);
    DirectPlan& get_b2x8_gdn_plan(uint32_t L, uint32_t slotA, int sideA, int ssmA, uint32_t slotB, int sideB, int ssmB);
    DirectPlan& get_b2x8_qsa_plan(uint32_t L, uint32_t slotA, uint32_t dense_S0, uint32_t sparse_NB0,
                                  uint32_t slotB, uint32_t dense_S1, uint32_t sparse_NB1);
    void append_b2x8_commit_half_plans(std::vector<DirectPlan*>& chain, uint32_t half, uint32_t slot,
                                       int side, int ssm_side, uint32_t acc, bool need_compact);

    bool b2x8_pending_ = false;
    uint32_t b2x8_slot_[2] = {0, 0};
    uint32_t b2x8_orig_pos_[2] = {0, 0};
    std::array<int64_t, 2> b2x8_orig_ple_ctx_[2]{};
    int b2x8_side_[2] = {0, 0};
    int b2x8_ssm_side_[2] = {0, 0};
    DeviceBuffer b2x8_sel_kv_;   // HBM fallback for half-1 sparse sel_k/sel_v/topb when !v16_hyb_moe_
    std::unique_ptr<DirectPlan> b2x8_ple_plan_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> b2x8_gdn_plans_;
    // Fused 1-plan/layer QSA (pre + overlapped half0/half1 + gate_q8 + out + hc_inject_norm), bounded to 12 plans!
    // key: (L, capA, d_S0, s_NB0, capB, d_S1, s_NB1)
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>,
             std::unique_ptr<DirectPlan>> b2x8_qsa_plans_;
    // key: half (0 or 1) — slot/side/ssm_side/acc-independent via patch_addr!
    std::map<uint32_t, std::vector<std::unique_ptr<DirectPlan>>> b2x8_commit_gdn_plans_;
    // key: (cap, half) — slot/side-independent via patch_addr!
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> b2x8_commit_kv_plans_;
    std::map<std::pair<uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> b2x8_commit_qsa_plans_;
    std::unique_ptr<DirectPlan> b2x8_commit_taps_plan_[2];

    // ---- Rolling-SRAM MME Grouped-NVFP4 Direct Prefill MoE (src/qwen4_exp_dprefill.cpp) ----
    static constexpr uint32_t kPfBuckets[6] = {128u, 512u, 1024u, 2048u, 4096u, 8192u};
    static constexpr uint32_t kPfMaxT = 8192u;
    static constexpr uint32_t kPfFlatRows = 114688u;
    static constexpr uint32_t kPfB13 = 3u;
    static constexpr uint32_t kPfB2  = 6u;
    static constexpr uint32_t kPfStepsPerChunk = 38u;  // 96 + 38*24 = 1008 <= 1020 TPC mons, 76 <= 96 MME mons
    static constexpr uint32_t kPfMaxChunks13 = 5u;     // 5 * 38 = 190 >= ceil(512/3)=171
    static constexpr uint32_t kPfMaxChunks2  = 3u;     // 3 * 38 = 114 >= ceil(512/6)=86
    static constexpr uint32_t kPfDynBaseW2   = kPfMaxChunks13 * kPfStepsPerChunk;  // 190
    static constexpr uint32_t kPfDynStages   = kPfDynBaseW2 + kPfMaxChunks2 * kPfStepsPerChunk;  // 304

    struct PfScratch {
        uint64_t hn = 0, hc_d0 = 0, hc_d1 = 0, hc_u = 0, x_in = 0, x_f8 = 0, x_sc = 0, inj_raw = 0;
        uint64_t mlp_gsh = 0, mlp_shg = 0, mlp_sh_act = 0, mlp_sh_dn = 0;
        uint64_t mlp_idx = 0, mlp_rw = 0;
        uint64_t hist = 0, cnt = 0, exp_base = 0, off = 0, slot_row = 0, row_exp = 0;
        uint64_t xq_scale = 0, aq_scale = 0;
        uint64_t e13 = 0, e2 = 0, ctrl = 0;
    };

    struct PfCachedPlan {
        std::unique_ptr<DirectPlan> plan;
        uint64_t h_mid = 0, h_out = 0;
        uint32_t valid_t = 0;
    };

    void init_pf();
    DirectPlan& get_pf_plan_a1(uint32_t L, uint32_t bi, uint64_t h_mid, bool hn_ready = false);
    DirectPlan& get_pf_plan_a2(uint32_t L, uint32_t bi);
    DirectPlan& get_pf_w13_chunk(uint32_t L, uint32_t ci);
    DirectPlan& get_pf_w2_chunk(uint32_t L, uint32_t ci);
    DirectPlan& get_pf_swiglu_plan(uint32_t L);
    DirectPlan& get_pf_combine_plan(uint32_t L, uint32_t bi, uint64_t h_mid, uint64_t h_out, uint32_t valid_t,
                                    bool emit_next_ahc_hn = false);

    bool pf_ready_ = false;
    bool pf_sram_ = false;
    bool pf_fp8_ = false;
    bool pf_f8b_ = false;
    bool pf_fuse_cb_norm_ = false;
    bool pf_use_q8_ = false;
    bool pf_use_rth_ = false;
    bool pf_use_gsh_f8_ = false;
    uint32_t pf_b13_ = kPfB13;
    uint32_t pf_b2_  = kPfB2;
    uint32_t pf_max_t_ = 1024u;
    uint32_t pf_last_vt_ = 0;
    uint32_t pf_cached_bi_ = ~0u;
    PfScratch pf_{};
    uint64_t pf_sram_half_[2] = {0, 0};
    DeviceBuffer pf_sram_fb_;   // fallback HBM if SRAM too small
    DeviceBuffer pf_small_hbm_; // all small/medium buffers (~240 MiB for T<=4096)
    DeviceBuffer pf_ahc_hn_;    // BF16 [kPfMaxT, HC_H] (160 MiB) pre-normed next-layer ahc.hn (zero alias w/ pf_.hn!)
    DeviceBuffer pf_xq_;        // F8 [2560, 65536] (160 MiB) or BF16 (320 MiB)
    DeviceBuffer pf_gu_y_;      // BF16 [2560, 65536] (320 MiB) or F32 (640 MiB)
    DeviceBuffer pf_aq_;        // F8 [640, 65536] (40 MiB) or BF16 (80 MiB)
    std::unique_ptr<DirectDynMmeSet> pf_dyn_;
    std::map<std::tuple<uint32_t, uint32_t, bool>, PfCachedPlan> pf_plan_a1_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_plan_a2_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_w13_chunks_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_w2_chunks_;
    std::unique_ptr<DirectPlan> pf_swiglu_plan_;
    std::map<std::pair<uint32_t, bool>, PfCachedPlan> pf_combine_plan_;
    std::array<int32_t, 512> pf_host_cnt_{};
    static constexpr size_t kPfE13Count = 640u;  // 2560 B (256B aligned; >= 516 for FP8 & 513 for BF16)
    static constexpr size_t kPfE2Count  = 640u;  // 2560 B (256B aligned; >= 516 for FP8 & 516 for BF16)
    std::array<int32_t, kPfE13Count + kPfE2Count> pf_host_e_lists_{};
    const MmeTemplate* pf_bgt_[7] = {};
    const MmeTemplate* pf_bdt_[7] = {};
    double pf_last_host_ms_ = 0.0, pf_last_chain_ms_ = 0.0;
    double pf_last_d2h_ms_ = 0.0, pf_last_pack_ms_ = 0.0, pf_last_h2d_ms_ = 0.0;
};

}  // namespace g2e
