// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B) Direct-SCAL Engine:
//   1. Rolling-SRAM Exact BF16 MXFP4 Prefill MoE (48 MiB SRAM 2-half ping-pong, 432 TFLOPS Dual-MME)
//   2. Direct-SCAL T=1 Decode & T=4 MTP Verify (all activations in 2 MiB SRAM, zero Synapse overhead!)
// 100% isolated to Mistral 5.
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/runtime.hpp"

#include <array>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace g2e {

struct M5DirectFp8Lin {
    uint64_t q = 0;      // F8  [N, K]
    uint64_t s_lin = 0;  // F32 [N] linear
    uint64_t s_int = 0;  // F32 [N] interleaved ([even 64, odd 64] per 128)
};

struct M5DirectBlockView {
    bool is_gdp = true;
    int ffn_kind = 0;   // 0=None, 1=Dense, 2=MoE
    int mixer_idx = 0;  // gi (0..31) or mi (0..7)
    uint64_t attn_rl = 0, attn_wl = 0, attn_rt = 0, attn_nw = 0;
    // GDP
    M5DirectFp8Lin gdp_wqkvg{}, gdp_wo{};
    uint64_t gdp_wdb = 0, gdp_conv = 0, gdp_alog = 0, gdp_dtb = 0, gdp_onorm = 0;
    // MQA
    M5DirectFp8Lin mqa_wqkv{}, mqa_wo{};
    uint64_t idx_wkw = 0, idx_knw = 0, idx_knb = 0;
    uint64_t idx_qnw = 0, idx_qnb = 0, idx_wq = 0;
    // FFN common
    uint64_t ffn_rl = 0, ffn_wl = 0, ffn_rt = 0, ffn_nw = 0;
    // Dense FFN
    M5DirectFp8Lin ffn_w1{}, ffn_w2{};
    // Shortcut MoE
    uint64_t sc_rl = 0, sc_nw = 0;
    uint64_t moe_gate = 0, moe_bias = 0, moe_norm = 0;
    M5DirectFp8Lin moe_dn{}, moe_up{}, sh_w1{}, sh_w2{};
    uint64_t w1_wq = 0, w1_bs = 0, w2_wq = 0, w2_bs = 0;
};

struct M5DirectMtpView {
    bool enabled = false;
    uint64_t norm_e = 0, norm_h = 0, norm = 0;
    M5DirectFp8Lin linear{};
    uint64_t attn_nw = 0, sc_nw = 0, ffn_nw = 0;
    M5DirectFp8Lin mqa_wqkv{}, mqa_wo{};
    uint64_t idx_wkw = 0, idx_knw = 0, idx_knb = 0;
    uint64_t idx_qnw = 0, idx_qnb = 0, idx_wq = 0;
    uint64_t moe_gate = 0, moe_bias = 0, moe_norm = 0;
    M5DirectFp8Lin moe_dn{}, moe_up{}, sh_w1{}, sh_w2{};
    uint64_t w1_wq = 0, w1_bs = 0, w2_wq = 0, w2_bs = 0;
};

struct M5DirectModelView {
    uint64_t embed = 0;
    uint64_t ro_rl = 0, final_nw = 0;
    uint64_t lm_head_bf16 = 0;
    M5DirectFp8Lin lm_head_f8{};
    bool use_fp8_lm = false;
    float rms_eps = 1e-5f, idx_eps = 1e-6f, max_forget = 0.1f, clamp_scale = 16.0f, routed_scale = 3.16f;
    std::vector<M5DirectBlockView> blocks;
    M5DirectMtpView mtp{};
};

struct M5TopKPart {
    static constexpr uint32_t kMaxP = 6;
    static constexpr uint32_t kMaxCands = kMaxP * 256;
    uint32_t n_cands = 0;  // P * 256 (1536 for T<=4, 768 for T<=32)
    float max_bound = -3.402823466e+38f;
    float max_logit = -3.402823466e+38f;
    float row_xsc = 1.0f;
    std::array<float, kMaxCands> val{};
    std::array<int32_t, kMaxCands> idx{};
};

struct M5DirectStateView {
    uint32_t pos = 0;
    uint32_t cap = 0;
    int state_side = 0;
    bool save_snaps = false;
    bool export_h_final = false;
    const std::vector<uint64_t>* k_cache = nullptr;
    const std::vector<uint64_t>* v_cache = nullptr;
    const std::vector<uint64_t>* ik_cache = nullptr;
    const std::vector<uint64_t>* ik_scale = nullptr;  // non-null => FP8 Sparse Indexer (ik_cache is F8[cap,128], ik_scale is F32[cap])!
    const std::vector<uint64_t>* gdp_ssm_in = nullptr;
    const std::vector<uint64_t>* gdp_ssm_out = nullptr;
    const std::vector<uint64_t>* gdp_conv_in = nullptr;
    const std::vector<uint64_t>* gdp_conv_out = nullptr;
    uint64_t h_final_dst = 0;  // HBM destination [T, 3072] BF16 when export_h_final
    uint64_t logits_dst = 0;   // HBM destination [T, 262144] F32
};

struct M5DirectImgInject {
    uint64_t feats_addr = 0;
    std::vector<int32_t> src_rows;
    std::vector<int32_t> dst_rows;
};

struct M5BatchSlotSpec {
    int32_t slot_id = -1;      // physical slot index in [0..max_slots-1]
    int32_t in_side = 0;       // current GDP ping-pong side (0 or 1)
    int32_t out_side = 1;      // next GDP ping-pong side
    uint32_t pos = 0;          // starting KV position for this slot
    uint32_t cap = 0;          // KV capacity of this slot
    const uint64_t* kc = nullptr;   // [n_mqa] K cache addresses
    const uint64_t* vc = nullptr;   // [n_mqa] V cache addresses
    const uint64_t* ikc = nullptr;  // [n_mqa] IK cache addresses
    const uint64_t* iks = nullptr;  // [n_mqa] IK scale addresses (nullable -> BF16 IK)
};

struct M5DirectBatchView {
    uint32_t B = 0;             // 1..8 active batch slots
    uint32_t K_slot = 1;        // 1 (normal decode) or 4 (MTP-3 verify)
    uint32_t max_slots = 1;     // outermost dim of gdp_ssm_pool / gdp_conv_pool
    bool save_snaps = false;
    bool export_h_final = false;
    uint64_t gdp_ssm_pool = 0;  // F32  [max_slots, 2, n_gdp, 24, 64, 128]
    uint64_t gdp_conv_pool = 0; // BF16 [max_slots, 2, n_gdp, 3, 16896]
    uint64_t gdp_ssm_snap = 0;  // F32  [max_slots, n_gdp, 4, 24, 64, 128] (when save_snaps)
    uint64_t gdp_conv_snap = 0; // BF16 [max_slots, n_gdp, 4, 3, 16896] (when save_snaps)
    uint64_t h_final_dst = 0;   // BF16 [T_pad, 3072]
    uint64_t logits_dst = 0;    // F32  [T_pad, 262144]
    std::array<M5BatchSlotSpec, 8> slots{};
};

struct M5BatchMtpSlot {
    int32_t slot_id = -1;
    uint32_t mtp_pos = 0;
    uint32_t cap = 0;
    uint64_t kc = 0, vc = 0, ikc = 0, iks = 0;
};

class Mistral5Direct {
public:
    static constexpr uint32_t kExperts       = 512;
    static constexpr uint32_t kTopK          = 10;
    static constexpr uint32_t kLatent        = 768;
    static constexpr uint32_t kInter         = 4096;
    static constexpr uint32_t kBatch         = 3;       // 3 experts/step -> 18 MiB BF16/half -> 36 MiB SRAM total!
    static constexpr uint32_t kMaxSteps      = 171;     // ceil(512 / 3)
    static constexpr uint32_t kStepsPerChunk = 32;      // 6 chunks max per pass (fits 64-bit opt_mask + 48 dyn_wait)
    static constexpr uint32_t kDynBaseW2     = 172;     // dynamic MME stage base for w2 pass
    static constexpr uint32_t kDynStages     = 344;     // 172 w1 + 172 w2
    static constexpr uint32_t kMaxPfT        = 4096;
    static constexpr uint32_t kFlatRows      = 61440;   // >= 4096*10 + 512*31

    Mistral5Direct(const Device& dev, const Stream& stream, float clamp_scale = 16.0f, float rms_eps = 1e-5f);
    ~Mistral5Direct() = default;
    Mistral5Direct(const Mistral5Direct&) = delete;
    Mistral5Direct& operator=(const Mistral5Direct&) = delete;

    bool ready() const { return ready_; }
    bool decode_ready() const { return decode_ready_; }
    bool batch_decode_ready() const { return batch_decode_ready_; }
    bool prefill_ready() const { return prefill_ready_; }
    bool prefill_supports_partial() const { return prefill_ready_ && !pf_force_gdp_wy_; }
    bool mtp_direct_ready() const { return decode_ready_ && mv_.mtp.enabled; }
    bool mtp_batch_ready() const { return batch_decode_ready_ && mv_.mtp.enabled && mtp_batch_ready_; }
    bool fp8_ik_ready() const { return fp8_ik_ready_; }
    bool topk_ready() const { return topk_ready_; }
    bool use_fp8_lm() const { return mv_.use_fp8_lm && (mv_.lm_head_f8.q != 0); }

    // Initialize Direct-SCAL T=1 Decode + T=4 Verify plans (requires FP8 dense weights!).
    void init_decode(const M5DirectModelView& mv);

    // Initialize Direct-SCAL Multi-Slot Batched Decode (B=1..8, K_slot in {1,4}, T_pad in {4,8,16,32} + Batched MTP Draft!).
    void init_batch_decode();

    // Initialize 100% Zero-Synapse Direct-SCAL Prefill (T in {16,32,64,128,256,512,1024,2048}, 0..1M context!).
    void init_prefill();

    // Exact lossless BF16 Rolling-SRAM MXFP4 routed MoE:
    void run_prefill_moe(uint32_t T,
                         uint64_t lat_addr,      // BF16 [T, 768]
                         uint64_t top_idx_addr,  // I32  [T, 10]
                         uint64_t top_rw_addr,   // F32  [T, 10]
                         uint64_t w1_wq_addr,    // U8   [512, 384, 4096]
                         uint64_t w1_bs_addr,    // U8   [512, 24,  4096]
                         uint64_t w2_wq_addr,    // U8   [512, 2048, 768]
                         uint64_t w2_bs_addr,    // U8   [512, 128,  768]
                         uint64_t norm_w_addr,   // BF16 [768]
                         uint64_t comb_out_addr);// BF16 [T, 768]

    // Direct-SCAL T=1 Decode or T=4 MTP Verify (all 40 blocks + embed + head in ONE hardware chain!).
    // Supports dense (avail <= 2048) and O(1) Sparse-MQA (2048 < avail <= 1048576) with 0 Synapse!
    static uint32_t decode_kv_required_cap(uint32_t avail);
    void run_decode(std::span<const int32_t> tokens,
                    const M5DirectStateView& st,
                    bool want_logits,
                    std::vector<float>* logits_out,
                    int32_t* argmax_out,
                    M5TopKPart* topk_out = nullptr,
                    std::span<const M5DirectImgInject> img_inj = {});

    // Multi-slot batched Decode / MTP-3 Verify (B=1..8 slots, K_slot in {1,4}, T_pad in {4,8,16,32}, all activations in ~20.6 MiB SRAM!).
    void run_decode_batch(std::span<const int32_t> tokens,
                          const M5DirectBatchView& bv,
                          bool want_logits,
                          std::vector<float>* logits_out,
                          int32_t* argmax_out,
                          M5TopKPart* topk_out = nullptr);

    // Multi-slot batched MTP.L0 draft (B=1..8 slots in ONE pass per depth, reusing MQA slot-attn plans!).
    void run_mtp_draft_batch(uint32_t B,
                             std::span<const int32_t> tokens,
                             std::span<const M5BatchMtpSlot> slots,
                             uint64_t h_in_addr,
                             bool h_in_indexed_by_slot,
                             uint64_t h_out_addr,
                             uint64_t lg_dst,
                             int32_t* argmax_out);

    void download_logits_row(uint64_t lg_dst, uint32_t row, std::vector<float>& out);

    // Direct-SCAL single-token MTP.L0 step (~0.52 ms draft with FP8 lm_head, ~0.049 ms KV sync!).
    // Supports dense (mtp_pos + 1 <= 2048) and O(1) Sparse-MQA (2048 < mtp_pos + 1 <= 1048576)!
    void run_mtp_step(int32_t token, uint32_t mtp_pos, uint32_t cap,
                      uint64_t kc, uint64_t vc, uint64_t ikc,
                      uint64_t h_in_addr, uint64_t h_out_addr, uint64_t lg_dst,
                      int32_t* argmax_out, uint64_t iks = 0);

    // Direct-SCAL 24-TPC fast speculative snapshot commit (32x GDP SSM + 32x GDP Conv + last_h_final in ~35 us!).
    void commit_snap(uint32_t k_idx, uint32_t n_gdp,
                     uint64_t ssm_snap_addr, uint64_t ssm_dst_addr,
                     uint64_t conv_snap_addr, uint64_t conv_dst_addr,
                     uint64_t h_final_all_addr, uint64_t last_h_final_addr);

    // 100% Zero-Synapse Direct-SCAL Prefill (T_valid in 1..4096, padded internally to bucket {16..4096}, 0..1M!).
    static uint32_t prefill_kv_required_cap(uint32_t avail);
    static uint32_t prefill_pad_bucket(uint32_t T_valid);
    void run_prefill(std::span<const int32_t> tokens,
                     const M5DirectStateView& st,
                     bool want_logits,
                     std::vector<float>* logits_out,
                     int32_t* argmax_out,
                     std::span<const M5DirectImgInject> img_inj = {});

    // 100% Zero-Synapse Direct-SCAL Prefill MTP KV cache sync (T in {16..4096}, rows[T-1]=-1).
    void run_mtp_kv_sync(std::span<const int32_t> tokens,
                         std::span<const int32_t> rows,
                         uint64_t h_in_addr,
                         uint32_t cap,
                         uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks = 0);

    // BF16 image feature injection across all 3 wide-residual streams (lazy plan, zero text-only overhead).
    void run_img_inject(std::span<const M5DirectImgInject> groups, uint64_t streams_addr);
    // Synapse graphs can overwrite on-chip SRAM including s_nop_neg1_; re-upload when needed.
    void invalidate_sram();
    void restore_sram_constants();

    double last_ms() const { return last_ms_; }

private:
    struct PatchedPlan {
        std::unique_ptr<DirectPlan> plan;
        std::array<uint64_t, 5> addrs{};
    };

    DirectPlan& get_hist_plan(uint32_t T, uint64_t idx_addr);
    DirectPlan& get_gather_plan(uint32_t T, uint64_t lat_addr, uint64_t idx_addr);
    DirectPlan& get_act_plan();
    DirectPlan& get_combine_plan(uint32_t T, uint64_t rw_addr, uint64_t norm_w_addr, uint64_t comb_out_addr);
    DirectPlan& get_deq_chunk(bool is_w1, uint32_t ci);
    bool has_deq_chunk(bool is_w1, uint32_t ci) const { return chunk_plans_.count({is_w1, ci}) != 0; }
    // Overlapped MoE helper: given host_cnt_ already populated via run_chain_io D2H during p_pre+ph+pg,
    // runs CPU LPT + dynamic MME ECB gen overlapped with `prev_inflight` (GDP WY/post or MQA post_o),
    // uploads dyn + e_list + dirty_deq + pc + p_mp in ONE PDMA batch, and runs [w1..act..w2..pc..p_mp] in ONE chain!
    void finish_prefill_moe_overlapped(uint32_t T,
                                       const M5DirectBlockView& bv,
                                       uint64_t s_out,
                                       uint32_t prev_inflight);

    // Direct-SCAL decode plan builders (in src/mistral5_direct_decode.cpp — slot/cap-independent via patch_addr!)
    DirectPlan& get_dec_embed(uint32_t T);
    DirectPlan& get_dec_gdp_block(uint32_t T, uint32_t b, int in_side, bool save_snaps,
                                  uint64_t ssm_in, uint64_t ssm_out, uint64_t conv_in, uint64_t conv_out);
    DirectPlan& get_dec_mqa_block(uint32_t T, uint32_t b, int in_side, uint32_t S_bucket, bool use_f8_ik,
                                  uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks);
    DirectPlan& get_dec_head(uint32_t T, int in_side, int head_mode, bool export_hf,
                             uint64_t hf_dst, uint64_t lg_dst);
    DirectPlan& get_dec_mtp_step(uint32_t S_bucket, bool use_f8_ik,
                                 uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks,
                                 uint64_t h_in_addr, uint64_t h_out_addr, uint64_t lg_dst,
                                 bool want_argmax);
    void download_topk_parts(uint32_t T, uint32_t count, M5TopKPart* out);

    // Direct-SCAL Multi-Slot Batched Decode plan builders (in src/mistral5_direct_batch.cpp — layer-shared, <15 MiB SCAL!)
    const MmeTemplate& batch_mme(uint32_t T_pad, const char* suffix) const;
    DirectPlan& get_dec_batch_embed(uint32_t T_pad);
    DirectPlan& get_dec_gdp_batch_block(uint32_t T_pad, uint32_t seg_slot, int ffn_kind, uint32_t max_slots);
    DirectPlan& get_dec_mqa_batch_pre_moe(uint32_t T_pad, bool any_sparse, bool use_f8_ik);
    DirectPlan& get_dec_mqa_slot_attn(uint32_t slot_pos, uint32_t K_slot, uint32_t S_bucket, bool use_f8_ik);
    DirectPlan& get_dec_mqa_batch_post(uint32_t T_pad);
    DirectPlan& get_dec_batch_head(uint32_t T_pad, int head_mode, bool export_hf);
    DirectPlan& get_dec_mtp_batch_pre(uint32_t T_pad, bool any_sparse, bool use_f8_ik, bool use_slot_idx, bool want_argmax);
    DirectPlan& get_dec_mtp_batch_post(uint32_t T_pad);

    // Direct-SCAL Zero-Synapse Prefill builders (layer-shared via patch_addr -> <18 MiB SCAL code pool total!)
    DirectPlan& get_pf_embed(uint32_t T);
    DirectPlan& get_pf_gdp_pre(uint32_t T, bool is_moe);
    DirectPlan& get_pf_gdp_wy_tile(uint32_t nc_blk, bool is_first, bool is_last, uint32_t slot_idx);
    DirectPlan& get_pf_gdp_seq1(uint32_t T);
    DirectPlan& get_pf_gdp_post(uint32_t T, int ffn_kind);
    DirectPlan& get_pf_moe_post(uint32_t T);
    DirectPlan& get_pf_mqa_pre(uint32_t T, bool is_moe, bool need_iq, bool use_f8_ik);
    DirectPlan& get_pf_mqa_post_o(uint32_t T);
    DirectPlan& get_pf_head(uint32_t T, bool want_logits, bool want_argmax, bool export_hf);
    DirectPlan& get_pf_mtp_kvsync(uint32_t T, bool use_f8_ik);
    void run_pf_mqa_attn(uint32_t T, uint32_t T_valid, uint32_t pos0, uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks);

    const Device& dev_;
    bool ready_ = false;
    bool decode_ready_ = false;
    bool batch_decode_ready_ = false;
    bool mtp_batch_ready_ = false;
    bool prefill_ready_ = false;
    bool pf_force_gdp_wy_ = false;
    bool fp8_ik_ready_ = false;
    bool topk_ready_ = false;
    uint32_t n_gdp_blocks_ = 32;
    uint32_t pf_mqa_qt_ = 32;
    float clamp_scale_ = 16.0f;
    float rms_eps_ = 1e-5f;
    double last_ms_ = 0.0;
    bool sram_const_dirty_ = false;
    DeviceBuffer img_idx_buf_;  // lazily allocated I32 [8192] (src_rows [4096], dst_rows [4096])
    std::unique_ptr<DirectPlan> img_inject_plan_;

    std::unique_ptr<DirectRuntime> rt_;
    std::unique_ptr<DirectDynMmeSet> dyn_;
    std::unordered_map<std::string, uint64_t> isa_;
    std::array<MmeTemplate, 7> mme_w1_{};
    std::array<MmeTemplate, 7> mme_w2_{};
    std::unordered_map<std::string, MmeTemplate> dec_mme_;
    std::unordered_map<std::string, MmeTemplate> pf_mme_;

    // On-chip 48 MiB SRAM addresses (Prefill Rolling-SRAM)
    uint64_t sram_half_[2] = {0, 0};  // 2 x 18 MiB = 36 MiB BF16 rolling weight buffers
    uint64_t s_hist_       = 0;       // I32 [512, 24]
    uint64_t s_cnt_        = 0;       // I32 [512]
    uint64_t s_off_        = 0;       // I32 [512, 24]
    uint64_t s_exp_base_   = 0;       // I32 [513]
    uint64_t s_e_list_     = 0;       // I32 [kMaxSteps * kBatch = 513]
    uint64_t s_slot_row_   = 0;       // I32 [10, kMaxPfT]
    uint64_t s_nop_neg1_   = 0;       // I32 [1] = -1

    // On-chip SRAM addresses for Direct-SCAL T=1/T=4 Decode (~2 MiB total at sram_base, disjoint in time from prefill!)
    struct DecSram {
        uint64_t toks = 0, rows = 0, pos0 = 0;
        uint64_t slot_meta = 0, slot_pos0 = 0;
        uint64_t streams[3] = {0, 0, 0};
        uint64_t x_bf = 0, x_f8 = 0, x_sc = 0;
        uint64_t xsc_bf = 0, xsc_f8 = 0, xsc_sc = 0, xsc_f32 = 0;
        uint64_t qkvg = 0, db = 0, qkv_c = 0, gdp_y = 0, gdp_og = 0, gdp_og_f8 = 0, gdp_og_sc = 0;
        uint64_t wo_raw = 0;
        uint64_t rlogits = 0, top_idx = 0, top_rw = 0, lat = 0, lat_f8 = 0, lat_sc = 0;
        uint64_t act = 0, act_f8 = 0, act_sc = 0, ys = 0, comb = 0, comb_f8 = 0, comb_sc = 0, routed_raw = 0;
        uint64_t u_exp = 0, u_cnt = 0, u_tok = 0, u_slot = 0;
        uint64_t sh1 = 0, sh1_f8 = 0, sh1_sc = 0, sh2_raw = 0;
        uint64_t mqa_qkv = 0, mqa_q = 0, mqa_ikw = 0, mqa_ik = 0, mqa_scores = 0, mqa_o = 0, mqa_o_f8 = 0, mqa_o_sc = 0;
        uint64_t mqa_iq_in = 0, mqa_iq = 0, mqa_iq_f8 = 0, mqa_iq_sc = 0;
        uint64_t mqa_tk_hist = 0, mqa_tk_meta = 0, mqa_tk_cand = 0, mqa_top_idx = 0;
        uint64_t mqa_k_sel = 0, mqa_v_sel = 0;
        uint64_t idx_sc4 = 0, idx_isc = 0;
        uint64_t h_final = 0, h_final_f8 = 0, h_final_sc = 0;
        uint64_t mtp_eh_f8 = 0, mtp_eh_sc = 0, mtp_res0 = 0, mtp_res1 = 0;
        uint64_t part_val = 0, part_idx = 0, argmax = 0;
    } ds_{}, dbs_{};

    M5DirectModelView mv_{};
    DeviceBuffer dec_logits_buf_;  // F32 [4, 262144] (4 MiB HBM for Direct head logits)
    DeviceBuffer dec_idx_sc4_;     // F32 [2, 4, 4, 65536] (8 MiB ping-pong HBM for tiled DSA indexer GEMM)
    DeviceBuffer dec_idx_isc_;     // F32 [4, 1048576] (16 MiB HBM for causal DSA indexer scores up to 1M)
    DeviceBuffer dec_topk_val_;    // F32 [256, 6, 32] (192 KiB HBM for on-device TopK/MinP certificate)
    DeviceBuffer dec_topk_idx_;    // I32 [256, 6, 32] (192 KiB HBM)
    DeviceBuffer dec_topk_meta_;   // F32 [64,  6, 32] (48 KiB HBM)

    // HBM flat workspaces for prefill (396 MiB total)
    DeviceBuffer x_flat_;    // BF16 [kFlatRows, 768]
    DeviceBuffer act_flat_;  // BF16 [kFlatRows, 4096]
    DeviceBuffer y_flat_;    // BF16 [kFlatRows, 768]

    // Host staging
    std::array<int32_t, kExperts> host_cnt_{};
    std::array<int32_t, kMaxSteps * kBatch> host_e_list_{};

    // Cached plans (Prefill)
    std::map<uint32_t, PatchedPlan> hist_plans_;
    std::map<uint32_t, PatchedPlan> gather_plans_;
    std::unique_ptr<DirectPlan> act_plan_;
    std::map<uint32_t, PatchedPlan> combine_plans_;
    std::map<std::pair<bool, uint32_t>, std::unique_ptr<DirectPlan>> chunk_plans_;

    // Cached plans (Decode/Verify — strictly bounded, slot/cap-independent via patch_addr!)
    std::map<uint32_t, std::unique_ptr<DirectPlan>> dec_embed_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, bool>, std::unique_ptr<DirectPlan>> dec_gdp_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t, bool>, std::unique_ptr<DirectPlan>> dec_mqa_plans_;
    std::list<std::tuple<uint32_t, uint32_t, bool>> dec_mqa_lru_;
    std::map<std::tuple<uint32_t, int, int, bool>, std::unique_ptr<DirectPlan>> dec_head_plans_;
    std::map<std::tuple<uint32_t, bool, bool>, std::unique_ptr<DirectPlan>> dec_mtp_plans_;
    std::list<std::tuple<uint32_t, bool, bool>> dec_mtp_lru_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> dec_snap_plans_;

    // Cached plans (Multi-Slot Batched Decode — layer-shared, strictly bounded < 15 MiB SCAL!)
    std::map<uint32_t, std::unique_ptr<DirectPlan>> dec_b_embed_plans_;
    std::map<std::tuple<uint32_t, uint32_t, int, uint32_t>, std::unique_ptr<DirectPlan>> dec_b_gdp_plans_;
    std::map<std::tuple<uint32_t, bool, bool>, std::unique_ptr<DirectPlan>> dec_b_mqa_pre_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool>, std::unique_ptr<DirectPlan>> dec_b_mqa_slot_plans_;
    std::list<std::tuple<uint32_t, uint32_t, uint32_t, bool>> dec_b_mqa_slot_lru_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> dec_b_mqa_post_plans_;
    std::map<std::tuple<uint32_t, int, bool>, std::unique_ptr<DirectPlan>> dec_b_head_plans_;
    std::map<std::tuple<uint32_t, bool, bool, bool, bool>, std::unique_ptr<DirectPlan>> dec_b_mtp_pre_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> dec_b_mtp_post_plans_;

    // On-chip SRAM layout for Zero-Synapse Prefill (all strictly < 35.5 MiB so s_nop_neg1_ at 36.2 MiB is untouched!)
    struct PfSram {
        // WY-GDP SRAM layout (< 25.1 MiB)
        uint64_t wy_s_f32 = 0, wy_sb[2] = {0, 0}, wy_ws = 0, wy_delta = 0, wy_ds = 0;
        uint64_t wy_oi[2] = {0, 0}, wy_oin[2] = {0, 0};
        uint64_t wy_qn = 0, wy_qd = 0, wy_kn = 0, wy_kd = 0, wy_kbw = 0, wy_vb = 0;
        uint64_t wy_gst = 0, wy_bo = 0, wy_gl = 0;
        uint64_t wy_gkk = 0, wy_gqk = 0, wy_minv = 0, wy_pi = 0, wy_w0 = 0, wy_u0 = 0;
        // Rolling-SRAM Sparse MQA Indexer (32.0 MiB: 2 x 16 MiB F32 [8192, 512])
        uint64_t idx_sc4[2] = {0, 0};
        // MQA Attention SRAM (8.25 MiB, runs after Indexer)
        uint64_t mqa_scores[2] = {0, 0};
        uint64_t mqa_k_sel[2]  = {0, 0};
        uint64_t mqa_v_sel[2]  = {0, 0};
        uint64_t mqa_top_idx   = 0;
    } pfs_{};

    // Contiguous HBM workspace arena for Zero-Synapse Prefill (~582 MiB, supports T<=2048 & 1M context!)
    DeviceBuffer pf_arena_;
    struct PfHbm {
        uint64_t toks = 0, rows = 0, pos0 = 0;
        uint64_t streams[3] = {0, 0, 0};
        uint64_t x_bf = 0, x_f8 = 0, x_sc = 0;
        uint64_t xsc_bf = 0, xsc_f8 = 0, xsc_sc = 0, xsc_f32 = 0;
        uint64_t qkvg = 0, qkv_c = 0, db = 0, gdp_y = 0, gdp_og_f8 = 0, gdp_og_sc = 0;
        uint64_t wo_raw = 0;
        uint64_t rlogits = 0, top_idx = 0, top_rw = 0, lat = 0;
        uint64_t comb = 0, comb_f8 = 0, comb_sc = 0, routed_raw = 0, sh1_sc = 0, sh2_raw = 0;
        uint64_t mqa_qkv = 0, mqa_q = 0, mqa_o = 0, mqa_o_f8 = 0, mqa_o_sc = 0;
        uint64_t mqa_ikw = 0, mqa_iq_in = 0, mqa_iq = 0, mqa_iq_f8 = 0, mqa_iq_sc = 0;
        uint64_t mtp_eh_f8 = 0, mtp_eh_sc = 0, mtp_res = 0;
        uint64_t tile_isc = 0;  // F32 [1048576, 32] (128 MiB -> full 1M context!)
    } pfh_{};

    // Cached plans (Zero-Synapse Prefill — layer-shared via patch_addr/patch_srf!)
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_embed_plans_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<DirectPlan>> pf_gdp_pre_plans_;
    std::map<std::tuple<uint32_t, bool, bool, uint32_t>, std::unique_ptr<DirectPlan>> pf_gdp_wy_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_gdp_seq1_plans_;
    std::map<std::pair<uint32_t, int>, std::unique_ptr<DirectPlan>> pf_gdp_post_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_moe_post_plans_;
    std::map<std::tuple<uint32_t, bool, bool, bool>, std::unique_ptr<DirectPlan>> pf_mqa_pre_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> pf_mqa_posto_plans_;
    std::map<std::tuple<uint32_t, bool, bool, bool>, std::unique_ptr<DirectPlan>> pf_head_plans_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<DirectPlan>> pf_mtp_sync_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_mqa_dense_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_mqa_sparse_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool>, std::vector<std::unique_ptr<DirectPlan>>> pf_idx_chunk_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> pf_idx_sel_plans_;
};

}  // namespace g2e
