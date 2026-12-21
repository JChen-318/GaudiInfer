// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B-assistant (DFlash2-b16) Direct-SCAL Speculative Drafter.
// 100% isolated module: uses only m15_* / m15_df2_* TPC kernels and the embedded LZSS MME bundle.
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/runtime.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2e {

struct Muse15DF2Config {
    uint32_t layers = 5;
    uint32_t hidden = 6656;
    uint32_t intermediate = 19968;
    uint32_t heads = 32;
    uint32_t kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t vocab = 202048;
    uint32_t sliding_window = 2048;
    uint32_t block_size = 16;
    uint32_t conv_group_size = 16;
    uint32_t conv_kernel_size = 2;
    int32_t mask_token_id = 201818;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    float eps = 1e-5f;
    float rope_theta = 500000.0f;
    bool fp8 = true;
    std::array<int, 5> target_layer_ids = {1, 13, 25, 37, 49};  // official Meta muse-inference post-layer outputs

    static Muse15DF2Config from_pack(const WeightPack& pack, bool one_based_taps = false);
};

class Muse15DFlash2 {
public:
    struct DraftOutput {
        std::array<int32_t, 15> draft_tokens{};      // CandidateSelector path (greedy or sampled when temp_eff > 0)
        std::array<int32_t, 15 * 16> cand_ids{};     // [step][16] sorted top-16 candidate IDs
        std::array<float, 15 * 16> edge_scores{};    // [step][16] combined unary + edge scores (or node_q if sampled)
        std::array<float, 15 * 16> node_q{};         // [step][16] normalized proposal q(x | prev) when has_proposal_q
        bool has_proposal_q = false;
        double ms = 0.0;
    };

    // `embed_addr` = target RAW un-normed embed_tokens BF16 [V, H].
    // `lm_head_addr` = target lm_head BF16 [V, H].
    Muse15DFlash2(const Device& dev, const Stream& stream, DirectRuntime& rt,
                  const WeightPack& draft_pack, uint64_t embed_addr, uint64_t lm_head_addr,
                  bool one_based_taps = false, uint32_t max_slots = 1);
    ~Muse15DFlash2();
    Muse15DFlash2(const Muse15DFlash2&) = delete;
    Muse15DFlash2& operator=(const Muse15DFlash2&) = delete;

    bool ready() const { return ready_; }
    bool has_fp8_lm_head() const { return use_f8_lm_; }
    uint64_t lm_f8_q_addr() const { return lm_f8_q_.address(); }
    uint64_t lm_f8_s_addr() const { return lm_f8_s_.address(); }
    const Muse15DF2Config& config() const { return cfg_; }
    std::array<int, 5> tap_layers() const { return cfg_.target_layer_ids; }

    uint32_t add_slot();
    void select_slot(uint32_t slot);
    void reset_slot(uint32_t slot);
    void rollback_slot(uint32_t slot, uint32_t pos);
    uint32_t ctx_pos(uint32_t slot = 0) const { return slots_[slot].ctx_pos; }
    uint32_t swa_valid_lo(uint32_t slot = 0) const { return slots_[slot].swa_valid_lo; }
    uint32_t swa_valid_hi(uint32_t slot = 0) const { return slots_[slot].swa_valid_hi; }
    uint32_t vc_cap() const { return vc_cap_; }

    // Fast batched-staging Host RAM save/load for PrefixCache (VeriCompact raw KV chunks & SWA-2048 ring).
    uint64_t vc_raw_row_bytes() const;
    uint64_t ring_row_bytes() const;
    void save_vc_raw_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                          uint8_t* dst, HostBuffer& stage) const;
    void load_vc_raw_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                          const uint8_t* src, HostBuffer& stage, uint32_t src_stride_rows = 0);
    void save_ring_host(uint32_t slot, uint32_t rows, uint8_t* dst, HostBuffer& stage) const;
    void load_ring_host(uint32_t slot, uint32_t rows, const uint8_t* src, HostBuffer& stage);
    void set_restored_state(uint32_t slot, uint32_t ctx_pos, uint32_t swa_lo, uint32_t swa_hi, bool vc_fallback);

    // Project target hidden taps [T, 5*H] BF16 at `taps_dev_addr` (positions pos0 .. pos0+T-1)
    // into the active slot's sliding-window-2048 ring KV cache across all 5 draft layers.
    void ingest_context(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0);

    // Propose 15 draft tokens starting from `anchor_id` at position `pos` (= current context length).
    // When VeriCompact is enabled, `vc_last_acc` selects the last accepted target token's captured query row (0..15).
    // When `temp_eff > 0` and `rand_u_15 != nullptr`, samples an autoregressive Eq.11 proposal path using
    // softmax(edge_scores / temp_eff) and populates `out.node_q` (`out.has_proposal_q = true`).
    void draft(int32_t anchor_id, uint32_t pos, DraftOutput& out, int32_t vc_last_acc = 0,
               float temp_eff = 0.0f, const float* rand_u_15 = nullptr);

    // Optional VeriCompact (training-free verifier-guided sparse KV retrieval over full unrotated history).
    void enable_vericompact(uint32_t max_ctx_cap, std::span<const uint64_t> global_k_addrs, uint32_t global_cap,
                            uint64_t vc_q_addr, std::array<int, 3> vc_layers);
    void set_vc_kv_ptrs(std::span<const uint64_t> global_k_addrs, uint32_t global_cap);
    void set_slot_vc_kv_ptrs(uint32_t slot, std::span<const uint64_t> global_k_addrs, uint32_t global_cap);
    uint64_t slot_vc_q_addr(uint32_t slot) const;
    bool vc_enabled() const { return vc_enabled_; }
    bool vc_fallback_active() const {
        return !slots_.empty() && slots_[active_slot_].vc_fallback_active;
    }
    uint64_t vc_gather_calls() const { return vc_gather_calls_; }
    uint64_t vc_bypass_calls() const { return vc_bypass_calls_; }

private:
    struct LinView { uint64_t w = 0, s_int = 0; };
    struct LayerView {
        uint64_t in_norm = 0, post_norm = 0;
        uint64_t aconv_bk = 0, aconv_kp = 0;
        uint64_t mconv_bk = 0, mconv_kp = 0;
        uint64_t q_norm = 0, k_norm = 0;
        LinView qkv{}, o{}, gu{}, dn{};
    };
    struct SlotState {
        DeviceBuffer ctx_k_ring;  // BF16 [5, 8, 2048, 128] = 20 MiB (SWA-2048 ring, real-position RoPE)
        DeviceBuffer ctx_v_ring;  // BF16 [5, 8, 2048, 128] = 20 MiB
        DeviceBuffer ctx_k_vc;    // Optional VeriCompact compacted K [5, 8, 2048, 128] = 20 MiB
        DeviceBuffer ctx_v_vc;    // Optional VeriCompact compacted V [5, 8, 2048, 128] = 20 MiB
        DeviceBuffer ctx_k_raw;   // Optional VeriCompact full-history unrotated K_raw BF16 [5, 8, vc_cap, 128]
        DeviceBuffer ctx_v_raw;   // Optional VeriCompact full-history V BF16 [5, 8, vc_cap, 128]
        DeviceBuffer vc_km_buf;   // Optional VeriCompact block-mean K BF16 [3, 2, vc_max_blks, 128]
        DeviceBuffer vc_q_buf;    // Per-slot VeriCompact captured target FP8 query [3, 2, 256, 128] = 192 KiB
        std::array<uint64_t, 3> vc_k_addrs = {0, 0, 0};
        uint32_t vc_global_cap = 0;
        uint32_t vc_km_done_blks = 0;
        uint32_t ctx_pos = 0;
        uint32_t swa_valid_lo = 0;  // exact contiguous token range [lo, hi) valid in ctx_k_ring/ctx_v_ring
        uint32_t swa_valid_hi = 0;  // with real-position RoPE (hi - lo <= 2048)
        bool vc_fallback_active = false;
    };

    const Device& dev_;
    const Stream& stream_;
    DirectRuntime& rt_;
    const WeightPack& w_;
    Muse15DF2Config cfg_;
    uint64_t embed_addr_ = 0;
    uint64_t lm_head_addr_ = 0;
    bool use_f8_lm_ = false;
    DeviceBuffer lm_f8_q_, lm_f8_s_;
    bool ready_ = false;
    uint32_t active_slot_ = 0;

    std::string mme_dir_;
    std::unordered_map<std::string, uint64_t> isa_;
    std::unordered_map<std::string, MmeTemplate> mme_;
    std::vector<DeviceBuffer> s_int_bufs_;
    DeviceBuffer k_norms_cat_;  // BF16 [5, 128] concatenated for ctx_kv_prep

    uint64_t hidden_norm_ = 0, final_norm_ = 0;
    uint64_t sel_hproj_ = 0, sel_pred_ = 0, sel_succ_ = 0;
    LinView fc_{}, ctx_kv_{};
    std::vector<LayerView> layers_;
    std::vector<SlotState> slots_;

    // Reusable scratch (sized for B=16 draft and up to T=2048 context ingest)
    DeviceBuffer ctrl_pack_, out_pack_, ing_ctrl_pack_;
    std::vector<uint8_t> h2d_pack_, d2h_pack_, ing_h2d_pack_;
    uint64_t blk_ids_off_ = 0, anchor_off_ = 0, ctx_len_off_ = 0, cs_blk_off_ = 0;
    uint64_t out_cands_off_ = 0, out_edge_off_ = 0, out_toks_off_ = 0;
    uint64_t ing_pos_off_ = 0, ing_cs_off_ = 0;
    DeviceBuffer ctx_raw_, ctx_kv_raw_, ctx_f8_, ctx_sc_;
    DeviceBuffer h_buf_, xn_bf16_, xn_f8_, xn_sc_, raw_buf_, coeff_buf_;
    DeviceBuffer q_buf_, k_blk_, v_blk_, sc_ctx_, pr_ctx_, o_ctx_, o_blk_, ao_f8_, ao_sc_;
    DeviceBuffer y_bf16_, cmax_buf_, y_f8_, y_sc_;
    DeviceBuffer h_proj_, logits_, part_val_, part_idx_, t16_scr_;
    uint32_t max_ing_T_ = 0;

    struct DraftPlanSet {
        std::vector<std::unique_ptr<DirectPlan>> plans;
        std::vector<DirectPlan*> chain;
    };
    std::unordered_map<uint64_t, DraftPlanSet> draft_cache_;
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>> ingest_cache_;  // key = (ingest_mode << 32) | Tb

    // VeriCompact state
    bool vc_enabled_ = false;
    uint32_t vc_cap_ = 0;
    uint32_t vc_max_blks_ = 0;
    uint32_t vc_blk_sz_ = 32;
    uint32_t vc_sink_ = 64;
    uint32_t vc_dist_ = 1024;
    uint32_t vc_local_ = 960;
    uint64_t vc_q_addr_ = 0;
    uint32_t vc_global_cap_ = 0;
    std::array<int, 3> vc_layers_ = {23, 31, 39};
    std::array<uint64_t, 3> vc_k_addrs_ = {0, 0, 0};
    DeviceBuffer vc_cs_compact_, vc_cs_repair_, vc_sel_id_, vc_sel_pos_, vc_sc_buf_, vc_pr_buf_, vc_scr_;
    std::vector<int32_t> vc_sel_host_;
    std::vector<float> vc_cs_repair_host_;
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>> vc_sel_cache_;
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>> vc_id_gather_cache_;
    std::unordered_map<uint64_t, std::unique_ptr<DirectPlan>> vc_repair_cache_;
    uint64_t vc_gather_calls_ = 0;
    uint64_t vc_bypass_calls_ = 0;
    bool vc_ceiling_notice_logged_ = false;

    void vc_update_blkmeans(SlotState& slot, uint32_t end_blk);
    DirectPlan& vc_get_select_plan(uint32_t slot_id, uint32_t nc_bkt);
    DirectPlan& vc_get_gather_plan(uint32_t slot_id, uint64_t sel_addr, uint32_t n_valid);
    DirectPlan& vc_get_repair_plan(uint32_t slot_id, bool use_cs_repair, uint32_t n_valid);
    void vc_repair_swa_ring(uint32_t slot_id, uint32_t raw_hi);

    uint64_t interleave_scale(const std::string& name);
    const MmeTemplate& tmpl(const std::string& name);
    void ensure_ingest_scratch(uint32_t T);
    void fill_rope_128(uint32_t pos0, uint32_t count, float* dst) const;
    uint32_t ctx_bucket(uint32_t valid_ctx) const;
    DraftPlanSet& get_draft_plans(uint32_t slot_id, uint32_t S_ctx, bool use_vc_buf);
    DirectPlan& get_ingest_plan(uint32_t Tb, uint32_t ingest_mode, uint64_t taps_dev_addr,
                                uint64_t k_ring, uint64_t v_ring, uint64_t k_raw, uint64_t v_raw);
};

}  // namespace g2e
