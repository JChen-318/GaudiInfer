// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B (52L Dense Gated-Attention + 39L SWA-2048 RoPE / 13L Global NoPE + DFlash2-b16)
// 100% isolated module: zero coupling to Qwen3.5 / Qwen4 / Inkling-2 / Mistral5 / H3.
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/graph.hpp"
#include "g2e/runtime.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e {

struct Muse15Config {
    uint32_t layers = 52;
    uint32_t hidden = 6656;
    uint32_t intermediate = 19968;
    uint32_t heads = 32;
    uint32_t kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t vocab = 202048;
    uint32_t sliding_window = 2048;
    uint32_t max_position_embeddings = 1048576;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float qk_scale_factor = 3.87f;
    float output_multiplier = 0.19611613513818404f;
    float final_logit_softcapping = 20.0f;
    float rope_theta = 500000.0f;
    bool kv_bf16 = false;
    bool bf16_all = false;
    int32_t bos_token_id = 200000;
    std::vector<int32_t> eos_token_ids = {200001, 200008};
    int32_t pad_token_id = 200018;
    int32_t image_token_id = 200092;
    int32_t video_token_id = 200091;
    std::vector<bool> is_sliding;  // length == layers
    std::vector<bool> use_rope;    // length == layers

    static Muse15Config from_pack(const WeightPack& pack);
    uint32_t q_dim() const { return heads * head_dim; }       // 4096
    uint32_t kv_dim() const { return kv_heads * head_dim; }   // 256
    uint32_t qkvg_dim() const { return 2 * q_dim() + 2 * kv_dim(); }  // 8704
    uint32_t g_ratio() const { return heads / kv_heads; }     // 16
    float q_attn_scale() const { return qk_scale_factor / std::sqrt(float(head_dim)); }
    float mult_div_cap() const {
        return final_logit_softcapping > 0.0f ? (output_multiplier / final_logit_softcapping) : output_multiplier;
    }
};

// Already-normed BF16 vision/video embedding rows that overwrite embed_norm output rows
// directly inside m15_embed_norm_q8_mm_gaudi2 (zero extra D2D copies for single-buffer spans).
struct MuseEmbedSpan {
    const DeviceBuffer* feats = nullptr;  // BF16 [rows, hidden], base buffer
    uint64_t byte_offset = 0;             // byte offset of row 0 in *feats
    uint32_t tok_start = 0;               // absolute sequence position of row 0
    uint32_t tok_len = 0;                 // number of rows in this span
};

struct M15LinView {
    uint64_t w = 0;       // F8 or BF16 [N, K]
    uint64_t s_int = 0;   // F32 [N] interleaved ([even 64, odd 64] per 128)
    uint64_t s_bf16 = 0;  // Optional BF16 [N] interleaved (used by swiglu use_fp8==2)
};

struct M15LayerView {
    bool is_sliding = true;
    bool use_rope = true;
    bool kv_bf16 = false;
    uint64_t in_norm = 0, post_attn_norm = 0, pre_ffn_norm = 0, post_ffn_norm = 0;
    M15LinView qkvg{};   // [8704, 6656] FP8 (or [8192, 6656] qg when kv_bf16)
    uint64_t kv_bf16_w = 0;
    M15LinView o{};      // [6656, 4096]
    M15LinView gu{};     // [39936, 6656]
    M15LinView dn{};     // [6656, 19968]
};

struct M15ModelView {
    Muse15Config cfg;
    uint64_t embed = 0;
    uint64_t lm_head = 0;
    uint64_t final_norm = 0;
    std::vector<M15LayerView> layers;
    std::array<int, 5> tap_layers = {-1, -1, -1, -1, -1};  // 0-based layer indices capturing DFlash2 taps
};

class Muse15Direct {
public:
    static constexpr uint32_t kLocalRingCap = 4096u;  // power-of-2; holds 2048 window + up to 2048 chunk with zero overwrite!
    static constexpr uint32_t kTileK = 2048u;
    static constexpr uint32_t kTile4K = 4096u;

    Muse15Direct(const Device& dev, const Stream& stream, const M15ModelView& mv);
    ~Muse15Direct();
    Muse15Direct(const Muse15Direct&) = delete;
    Muse15Direct& operator=(const Muse15Direct&) = delete;

    bool ready() const { return ready_; }
    bool fp8_kv() const { return fp8_kv_; }
    bool sdpa_prefill() const { return use_sdpa_pf_; }
    bool supports_topk_cert() const { return ready_; }
    uint32_t kv_elem_bytes() const { return fp8_kv_ ? 1u : 2u; }
    uint64_t gu_sram_base() const { return gu_sram_base_; }
    uint64_t gu_sram_reserved() const { return gu_sram_reserved_; }
    // Re-upload cached 52L BF16 gu.s_int into SRAM after any external Synapse graph (e.g. MuseVision ViT)
    // that uses on-chip SRAM as scratchpad. Takes ~0.2 ms via PDMA; no-op if gu_sram_base_ == 0.
    void restore_sram_cache();
    uint64_t o_acc_addr() const { return o_acc_addr_; }
    uint64_t pv_addr(int idx) const { return (idx >= 0 && idx < 2) ? pv_addr_[size_t(idx)] : 0ull; }
    bool attn_in_sram() const { return attn_in_sram_; }
    void set_active_kv_bufs(const std::vector<DeviceBuffer>* k_bufs, const std::vector<DeviceBuffer>* v_bufs) {
        kv_k_bufs_ = k_bufs;
        kv_v_bufs_ = v_bufs;
    }
    DirectRuntime& runtime() { return *rt_; }
    const M15ModelView& model() const { return mv_; }

    struct Topk256Row {
        float val[768];
        int32_t idx[768];
        float max_bound = 0.0f;
        float row_xsc = 1.0f;
    };

    enum class BatchLmMode : uint8_t { Argmax = 0, Topk = 1, Logits = 2 };

    struct BatchDecodeReq {
        std::span<const int32_t> tokens;      // 16 tokens for run_forward_batch_v16, 1 token for run_forward_batch_1
        uint32_t pos0 = 0;
        std::span<const uint64_t> k_caches;   // [52]
        std::span<const uint64_t> v_caches;   // [52]
        uint32_t global_cap = 0;
        uint64_t vc_q_dst = 0;                // per-slot 192 KiB FP8 Q capture buffer (0 = default vc_q_buf_)
        BatchLmMode lm_mode = BatchLmMode::Argmax;
        int32_t* argmax_out = nullptr;        // [16] or [1]
        Topk256Row* topk_out = nullptr;       // [16] or [1]
        float* logits_out = nullptr;          // [16*V] or [V]
    };

    // Execute T tokens (T in {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048}) starting at `pos0`.
    // k_caches[L], v_caches[L] hold device pointers for all 52 layers; global_cap is global layer capacity.
    // Returns argmax token if want_argmax (for last row), and copies logits [rows_out, V] if logits_out != nullptr.
    int32_t run_forward(std::span<const int32_t> tokens, uint32_t pos0,
                        std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                        uint32_t global_cap, bool want_logits, bool want_argmax,
                        float* logits_out = nullptr, uint64_t taps_dst = 0, uint32_t taps_stride_rows = 0,
                        int32_t* argmax_all_out = nullptr, bool all_rows_logits = false,
                        uint64_t vc_q_dst = 0);

    // Exact 1-pass streaming Top-4/lane certificate (mode==3, P=3 -> 768 candidates/row) for Tb in {1, 4, 8, 16}.
    // Downloads ~108 KiB total instead of 12.93 MiB for T=16. Call download_logits_row_rescaled on fallback.
    void run_forward_topk(std::span<const int32_t> tokens, uint32_t pos0,
                          std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                          uint32_t global_cap, Topk256Row* out_rows, uint64_t taps_dst = 0,
                          uint64_t vc_q_dst = 0);
    void download_logits_row_rescaled(uint32_t row, float row_xsc, float* dst);

    // True batched multi-slot decode sharing ONE 52L dense pass across B in 2..8 concurrent slots:
    // - run_forward_batch_v16: B x 16 DFlash-2 verify (pf32_/pf64_/pf128_ + per-slot a16_ attn + v16_ lmhead)
    // - run_forward_batch_1:   B x 1 non-spec decode (b4_/b8_ + per-slot a1_ attn + d1_ lmhead)
    // Taps (if taps_dst != 0) are written contiguously: slot b at taps_dst + b * Ts * 5 * hidden * 2.
    void run_forward_batch_v16(std::span<const BatchDecodeReq> reqs, uint64_t taps_dst = 0);
    void run_forward_batch_1(std::span<const BatchDecodeReq> reqs, uint64_t taps_dst = 0);
    void download_batch_logits_row_rescaled(uint32_t batch_idx, uint32_t row, uint32_t Ts,
                                            float row_xsc, float* dst);

    // Optional BF16-to-FP8 head pointer for fast DFlash2 shortlist (0 = disabled).
    void set_fp8_lm_head(uint64_t q_addr, uint64_t s_lin_addr);
    bool has_fp8_lm_head() const { return lm_f8_q_ != 0 && lm_f8_s_ != 0; }

    // Multimodal vision/video embedding span hooks (zero-copy via m15_embed_norm_q8_mm_gaudi2).
    void set_embed_spans(std::vector<MuseEmbedSpan> spans);
    void clear_embed_spans() { embed_spans_.clear(); }
    int32_t run_forward_embeds(const DeviceBuffer& embeds_bf16, uint64_t byte_offset, uint32_t T,
                               uint32_t pos0, std::span<const uint64_t> k_caches,
                               std::span<const uint64_t> v_caches, uint32_t global_cap,
                               bool want_logits, bool want_argmax,
                               float* logits_out = nullptr, uint64_t taps_dst = 0,
                               uint32_t taps_stride_rows = 0);
    // Test/diagnostic helper: runs ONLY the embedding + multimodal overwrite step for [pos0, pos0+T)
    // and returns F32 [T * hidden] post-embed-norm rows (matching h_out entering layer 0).
    std::vector<float> debug_embed_normed(std::span<const int32_t> tokens, uint32_t pos0);

    void set_tap_layers(std::array<int, 5> layers) {
        if (mv_.tap_layers != layers) {
            mv_.tap_layers = layers;
            invalidate_buckets();
        }
    }
    void enable_vc_capture(bool on);
    bool vc_enabled() const { return vc_enabled_; }
    uint64_t vc_q_addr() const { return vc_q_buf_.address(); }
    std::array<int, 3> vc_layers() const { return vc_layers_; }
    void invalidate_buckets();
    void forget_kv_buf(uint64_t addr) { if (addr) zeroed_kv_map_.erase(addr); }
    void mark_kv_buf_zeroed(uint64_t addr, uint64_t bytes) { if (addr && bytes) zeroed_kv_map_[addr] = bytes; }

    double last_ms() const { return last_ms_; }

    // Persistent-plan and scratch diagnostics (warm-retention & step-path verification).
    size_t prefill_cache_size() const { return prefill_cache_.size(); }
    size_t bucket_cache_size() const { return buckets_.size(); }
    uint64_t invalidate_buckets_count() const { return invalidate_buckets_count_; }
    uint32_t scratch_max_T() const { return max_T_; }
    uint32_t scratch_max_Mq() const { return max_Mq_; }
    uint32_t scratch_max_St() const { return max_St_; }
    bool force_step_path() const { return force_step_path_; }
    uint64_t step_path_calls() const { return step_path_calls_; }
    void reset_step_path_calls() { step_path_calls_ = 0; }

private:
    const Device& dev_;
    const Stream& stream_;
    M15ModelView mv_;
    std::unique_ptr<DirectRuntime> rt_;
    bool ready_ = false;
    bool use_fp8_proj_ = true;
    bool fp8_kv_ = false;
    bool use_gu_bf16_sc_ = false;
    bool use_sdpa_pf_ = false;
    bool use_sm_1p_ = false;
    bool use_sm_fast_ = false;
    bool use_attn_overlap_ = false;
    bool use_attn_sram_ = false;
    bool use_loc3_merge_ = false;
    bool prefill_swiglu_exact_ = false;
    bool force_step_path_ = false;
    uint64_t step_path_calls_ = 0;
    std::unordered_map<uint64_t, uint64_t> zeroed_kv_map_;
    uint64_t gu_sram_base_ = 0;
    uint64_t gu_sram_reserved_ = 0;
    std::vector<uint8_t> gu_sram_mirror_;
    bool attn_in_sram_ = false;
    bool vc_enabled_ = false;
    std::array<int, 3> vc_layers_ = {23, 31, 39};  // NoPE global layers (~44%/60%/75% depth)
    DeviceBuffer vc_q_buf_;                        // FP8 [128, 256, 2, 3] = 192 KiB
    const std::vector<DeviceBuffer>* kv_k_bufs_ = nullptr;
    const std::vector<DeviceBuffer>* kv_v_bufs_ = nullptr;
    uint64_t lm_f8_q_ = 0, lm_f8_s_ = 0;
    std::vector<float> lm_f8_s_host_;
    std::vector<float> tk_pv_host_, tk_pm_host_;
    std::vector<int32_t> tk_pi_host_;
    double last_ms_ = 0.0;
    uint64_t invalidate_buckets_count_ = 0;

    std::string mme_dir_;
    std::unordered_map<std::string, uint64_t> isa_;
    std::unordered_map<std::string, MmeTemplate> mme_;
    std::unordered_map<uint64_t, std::unique_ptr<Recipe>> sdpa_recipes_;
    DeviceBuffer sdpa_sc_, sdpa_o_all_, sdpa_m_all_, sdpa_l_all_, sdpa_kv_lin_;
    uint32_t sdpa_max_splits_ = 0;
    uint32_t sdpa_max_T_ = 0;

    // Device scratch & control buffers
    DeviceBuffer ctrl_pack_, dummy_taps_, mm_ext_buf_;
    uint64_t ctrl_ids_off_ = 0, ctrl_pos_off_ = 0, ctrl_ext_map_off_ = 0, ctrl_cs_off_ = 0;
    std::vector<uint8_t> h2d_pack_;
    std::vector<MuseEmbedSpan> embed_spans_;
    DeviceBuffer h_buf_, raw_buf_, x_bf16_, x_f8_, x_sc_, q_buf_, g_sig_;
    DeviceBuffer scores_buf_[2], probs_buf_[2], pv_buf_[2], m_buf_[2], l_buf_[2], alpha_buf_[2], o_acc_;
    uint64_t pv_addr_[2] = {0, 0};
    uint64_t o_acc_addr_ = 0;
    DeviceBuffer o_f8_, o_sc_, y_bf16_, cmax_buf_, y_f8_, y_sc_;
    DeviceBuffer kv_bf16_buf_, logits_buf_, part_val_, part_idx_, part_meta_, out_val_, out_argmax_;
    std::unique_ptr<HostBuffer> argmax_host_, logits_host_;
    uint32_t max_T_ = 64;
    uint32_t max_Mq_ = 0;
    uint32_t max_St_ = 0;

    struct CachedBucket {
        uint32_t Tb = 0;
        uint32_t global_cap = 0;
        std::array<int, 5> tap_layers = {-1, -1, -1, -1, -1};
        bool sdpa_q = false;
        std::unique_ptr<DirectPlan> emb;
        std::unique_ptr<DirectPlan> emb_mm;
        std::vector<std::unique_ptr<DirectPlan>> qkv;
        std::vector<std::unique_ptr<DirectPlan>> ffn;
        std::vector<std::unique_ptr<DirectPlan>> loc_attn_s[5];  // S_tile in {128, 256, 512, 1024, 2048} for 1-tile
        std::vector<std::unique_ptr<DirectPlan>> loc_attn_4k;    // 1-tile non-wrapped (2048 < end_p <= 4096)
        std::vector<std::unique_ptr<DirectPlan>> loc_attn_4k_wrp; // 1-tile wrapped ring (end_p > 4096, sm_wrp)
        std::vector<std::unique_ptr<DirectPlan>> loc3_wrp;        // merged 3 consecutive sliding layers (L..L+2) for Tb=16 wrapped ring
        std::vector<std::unique_ptr<DirectPlan>> glob_unm_pool[2]; // O(1) patched kFullGrp-tile unmasked pools ([0]=ti==0, [1]=ti>0)
        std::vector<uint32_t> glob_tail_ng;
        std::vector<uint32_t> glob_tail_unm;
        std::vector<std::unique_ptr<DirectPlan>> glob_tail;
        std::vector<std::unique_ptr<DirectPlan>> glob_1t[5];     // S_tile in {128, 256, 512, 1024, 2048} when ng==1
        std::unique_ptr<DirectPlan> lm_argmax;
        std::unique_ptr<DirectPlan> lm_logits;
        std::unique_ptr<DirectPlan> lm_topk;
    };
    std::unordered_map<uint64_t, std::unique_ptr<CachedBucket>> buckets_;

    struct CachedBatchBucket {
        uint32_t Tb = 0;  // 4, 8, 32, 64, 128
        uint32_t Ts = 0;  // 1 or 16
        uint32_t Bb = 0;  // Tb / Ts (2, 4, 8)
        std::array<int, 5> tap_layers = {-1, -1, -1, -1, -1};
        std::unique_ptr<DirectPlan> emb;
        std::vector<std::unique_ptr<DirectPlan>> qkvg;
        std::vector<std::unique_ptr<DirectPlan>> ffn;
        std::vector<std::unique_ptr<DirectPlan>> lm_argmax;
        std::vector<std::unique_ptr<DirectPlan>> lm_topk;
        std::vector<std::unique_ptr<DirectPlan>> lm_logits;
        std::vector<std::unique_ptr<DirectPlan>> lm_raw;
    };
    struct BatchSlotFusedEntry {
        uint64_t key = 0;
        std::unique_ptr<DirectPlan> plan;
    };
    std::unordered_map<uint32_t, std::unique_ptr<CachedBatchBucket>> batch_buckets_;
    std::vector<std::array<BatchSlotFusedEntry, 8>> batch_slot_fused_[2];  // [0]=Ts1, [1]=Ts16; [L][b]
    std::unordered_map<uint64_t, std::vector<std::unique_ptr<DirectPlan>>> batch_attn_pool_;
    uint32_t last_batch_Tb_ = 0;

    struct GlobReusePlan {
        std::unique_ptr<DirectPlan> plan;
        uint32_t nt = 0;
    };
    struct CachedPrefill {
        uint32_t Tb = 0;
        uint32_t QT = 0;
        uint32_t global_cap = 0;
        std::array<int, 5> tap_layers = {-1, -1, -1, -1, -1};
        bool sdpa_q = false;
        std::unique_ptr<DirectPlan> emb;
        std::unique_ptr<DirectPlan> emb_mm;
        std::vector<std::unique_ptr<DirectPlan>> qkv;
        std::vector<std::unique_ptr<DirectPlan>> ffn;
        uint32_t loc_s_tile = 0;
        std::vector<std::unique_ptr<DirectPlan>> loc_attn;       // 1 ping-pong plan per sliding layer L (non-wrapped)
        std::vector<std::unique_ptr<DirectPlan>> loc_attn_wrp;   // 1 ping-pong plan per sliding layer L (wrapped ring)
        std::unordered_map<uint64_t, std::vector<GlobReusePlan>> glob_reuse;  // pool per rkey -> zero mid-chunk flushes!
        uint64_t sdpa_o_addr = 0, sdpa_m_addr = 0, sdpa_l_addr = 0, sdpa_kv_addr = 0;
        std::vector<std::unique_ptr<DirectPlan>> sdpa_gather;    // cached ring-gather plans per layer (patch_srf(2, ep_m))
        std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> sdpa_merge;  // cached merge plans keyed by ns
    };
    std::unordered_map<uint64_t, std::unique_ptr<CachedPrefill>> prefill_cache_;
    std::vector<uint64_t> prefill_lru_;
    size_t prefill_cache_max_ = 3;

    void ensure_scratch(uint32_t T);
    bool prepare_mm_embed(uint32_t pos0, uint32_t T, uint32_t Tb, uint64_t& out_ext_addr);
    DirectPlan* ensure_emb_mm(std::unique_ptr<DirectPlan>& slot, uint32_t Tb, bool tpc_lean, uint64_t ext_addr);
    void ensure_attn_scratch(uint32_t QT, uint32_t S_tile);
    void ensure_sdpa_scratch(uint32_t Tb, uint32_t n_splits);
    void maybe_evict_prefills(uint32_t keep_tb, uint64_t high_water_bytes);
    void zero_new_target_kv(uint32_t global_cap, uint32_t pos0,
                            std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches);
    Recipe& get_sdpa_recipe(uint32_t Q, uint32_t K, bool causal, bool swa, bool stats);
    void fill_rope_host(uint32_t pos0, uint32_t T, float* dst);
    const MmeTemplate& tmpl(const std::string& name);
    CachedBucket& get_bucket(uint32_t Tb, std::span<const uint64_t> k_caches,
                             std::span<const uint64_t> v_caches, uint32_t global_cap);
    CachedPrefill& get_prefill(uint32_t Tb, uint32_t QT, std::span<const uint64_t> k_caches,
                               std::span<const uint64_t> v_caches, uint32_t global_cap, bool sdpa_q = false);
    std::unique_ptr<DirectPlan> build_attn_group(uint32_t Tb, uint32_t L, uint32_t tb, uint32_t te,
                                                 uint32_t n_tiles_q, std::span<const uint64_t> k_caches,
                                                 std::span<const uint64_t> v_caches, uint32_t global_cap,
                                                 uint32_t single_S_tile = kTileK, uint32_t tile_step = kTileK,
                                                 bool use_wrp = false, uint32_t unm_end = 0,
                                                 bool patch_kv = false);
    std::unique_ptr<DirectPlan> build_loc3_wrp_plan(uint32_t Tb, uint32_t L0,
                                                    std::span<const uint64_t> k_caches,
                                                    std::span<const uint64_t> v_caches,
                                                    uint32_t global_cap);
    int32_t run_forward_impl(std::span<const int32_t> tokens, uint32_t pos0,
                             std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                             uint32_t global_cap, bool want_logits, bool want_argmax,
                             float* logits_out, uint64_t taps_dst, uint32_t taps_stride_rows,
                             int32_t* argmax_all_out, bool all_rows_logits, Topk256Row* topk_out,
                             uint64_t vc_q_dst);
    CachedBatchBucket& get_batch_bucket(uint32_t Tb, uint32_t Ts);
    std::unique_ptr<DirectPlan> build_batch_slot_fused_plan(uint32_t Ts, uint32_t L, uint32_t b, uint32_t cap,
                                                            uint32_t S_tile, uint32_t nt, bool is_end,
                                                            bool use_wrp, uint32_t unm_mask, uint32_t tile_step,
                                                            int vc_slot);
    std::unique_ptr<DirectPlan> build_batch_attn_plan(uint32_t Ts, uint32_t S_tile, uint32_t nt,
                                                      bool ti_gt_0, bool is_end, bool is_sliding,
                                                      bool use_wrp, uint32_t unm_mask, uint32_t tile_step);
    void run_forward_batch_impl(std::span<const BatchDecodeReq> reqs, uint32_t Ts, uint64_t taps_dst);
    std::unique_ptr<DirectPlan> build_loc_prefill_plan(uint32_t Tb, uint32_t QT, uint32_t S_tile, uint32_t L,
                                                       std::span<const uint64_t> k_caches,
                                                       std::span<const uint64_t> v_caches,
                                                       bool wrapped = false);
    std::unique_ptr<DirectPlan> build_glob_reuse_plan(uint32_t QT, uint32_t S_tile, uint32_t nt,
                                                      bool ti_gt_0, bool is_end, uint32_t cap, bool is_sliding,
                                                      uint32_t unm_mask = 0);
};

class Muse15 {
public:
    Muse15(const Device& dev, const Stream& stream, const WeightPack& weights,
           uint32_t max_context = 131072, uint32_t max_slots = 1, uint32_t init_cap = 4096);
    ~Muse15();
    Muse15(const Muse15&) = delete;
    Muse15& operator=(const Muse15&) = delete;

    const Muse15Config& config() const { return cfg_; }
    bool ready() const { return direct_ && direct_->ready(); }
    uint32_t position() const { return pos_; }
    void reset();

    void set_capacity(uint32_t cap);
    uint32_t add_slot(uint32_t cap = 0);
    void select_slot(uint32_t slot);
    uint32_t num_slots() const { return uint32_t(seqs_.size()); }
    uint32_t slot() const { return active_slot_; }
    uint32_t slot_position(uint32_t s) const { return seqs_.at(s).pos; }
    uint32_t slot_capacity(uint32_t s) const { return seqs_.at(s).global_cap; }
    std::span<const uint64_t> slot_k_addrs(uint32_t s) const { return seqs_.at(s).k_addr; }
    std::span<const uint64_t> slot_v_addrs(uint32_t s) const { return seqs_.at(s).v_addr; }
    uint64_t slot_kv(uint32_t s) const;
    uint64_t kv_bytes_for(uint32_t gcap) const;
    uint32_t round_capacity(uint32_t needed) const;
    void set_on_capacity_change(std::function<void(std::span<const uint64_t>, uint32_t)> cb) {
        on_capacity_change_ = std::move(cb);
    }
    void set_on_slot_capacity_change(std::function<void(uint32_t, std::span<const uint64_t>, uint32_t)> cb) {
        on_slot_capacity_change_ = std::move(cb);
    }
    uint64_t kv_total() const;

    // Multimodal embedding span hooks (delegated to Muse15Direct).
    void set_embed_spans(std::vector<MuseEmbedSpan> spans);
    void clear_embed_spans();

    // Prefill / decode tokens; returns logits [V] of last token (if want_logits) or empty.
    std::vector<float> forward(std::span<const int32_t> tokens, bool want_logits = true);
    std::vector<float> forward_embeds(const DeviceBuffer& embeds_bf16, uint64_t byte_offset, uint32_t T,
                                      bool want_logits = true);
    int32_t forward_argmax(std::span<const int32_t> tokens);

    // Host prefix-cache snapshot (13 global KV + 39 local ring KV)
    uint64_t state_bytes(uint32_t pos) const;
    void save_state_host(uint8_t* dst) const;
    void load_state_host(const uint8_t* src, uint32_t pos);

    // Fast batched-staging Host RAM chunked transfer for 13 Global Full-Attention KV layers
    // and 39 Local SWA-2048 ring layers (one stream synchronize per staging buffer fill).
    uint64_t global_kv_row_bytes() const;
    uint64_t local_rings_bytes_for(uint32_t rows) const;
    void save_global_kv_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                             uint8_t* dst, HostBuffer& stage) const;
    void load_global_kv_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                             const uint8_t* src, HostBuffer& stage, uint32_t src_stride_rows = 0);
    void save_local_rings_host(uint32_t slot, uint32_t rows, uint8_t* dst, HostBuffer& stage) const;
    void load_local_rings_host(uint32_t slot, uint32_t rows, const uint8_t* src, HostBuffer& stage);

    // Fast in-HBM D2D checkpoint of the 39 sliding-window local KV rings (78 MiB in FP8)
    // for lossless hybrid SWA + Full-Attention prefix reuse across >2048-token rollbacks.
    uint64_t local_rings_bytes() const;
    void save_local_rings_dev(DeviceBuffer& dst) const;
    void load_local_rings_dev(const DeviceBuffer& src);

    // Set 0-based DFlash2 tap layers (default none)
    void set_tap_layers(std::array<int, 5> layers);

    Muse15Direct& direct() { return *direct_; }
    uint64_t embed_addr() const { return direct_->model().embed; }
    uint64_t lm_head_addr() const { return direct_->model().lm_head; }
    std::span<const uint64_t> active_k_addrs() const { return seqs_[active_slot_].k_addr; }
    std::span<const uint64_t> active_v_addrs() const { return seqs_[active_slot_].v_addr; }
    uint32_t active_global_cap() const { return global_cap_; }
    void set_position(uint32_t p) { pos_ = p; seqs_[active_slot_].pos = p; }
    void set_slot_position(uint32_t s, uint32_t p) {
        seqs_.at(s).pos = p;
        if (s == active_slot_) pos_ = p;
    }
    void ensure_capacity(uint32_t needed) {
        if (needed > max_ctx_) needed = max_ctx_;
        if (needed > global_cap_) {
            uint32_t nc = global_cap_;
            while (nc < needed && nc < max_ctx_) {
                const uint32_t next = std::min(max_ctx_, nc ? nc * 2u : 2048u);
                if (next == nc) break;
                nc = next;
            }
            if (nc > global_cap_) set_capacity(nc);
        }
    }

private:
    struct Seq {
        std::vector<DeviceBuffer> k_cache, v_cache;
        std::vector<uint64_t> k_addr, v_addr;
        uint32_t pos = 0;
        uint32_t global_cap = 0;
    };

    const Device& dev_;
    const Stream& stream_;
    const WeightPack& w_;
    Muse15Config cfg_;
    uint32_t max_ctx_ = 131072;
    uint32_t max_slots_ = 1;
    uint32_t active_slot_ = 0;
    uint32_t pos_ = 0;
    uint32_t global_cap_ = 0;

    bool fp8_kv_ = false;
    std::vector<Seq> seqs_;
    std::vector<DeviceBuffer> s_int_bufs_;  // interleaved F32 scale buffers per projection
    std::unique_ptr<Muse15Direct> direct_;
    std::function<void(std::span<const uint64_t>, uint32_t)> on_capacity_change_;
    std::function<void(uint32_t, std::span<const uint64_t>, uint32_t)> on_slot_capacity_change_;

    void alloc_seq(Seq& s, uint32_t gcap);
    void sync_addrs(Seq& s);
    uint64_t interleave_scale(const std::string& name);
};

}  // namespace g2e
