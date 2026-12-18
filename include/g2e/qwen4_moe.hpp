// Qwen4-35B-A3B-FP8 (Qwen4MoeForConditionalGeneration) engine on Gaudi2.
//
// Architecture:
//   - 40 decoder layers: 30 linear_attention (GDN, HK=16, HV=32, D=128, sigmoid output gate) +
//     10 indexed_attention (QSA sparse, NH=16, KV=2, G=8, D=256, 4x128 indexer, 4-tok block compress, 2048 budget).
//   - 4-stream Hyper-Connections (hc_count=4, hc_lowrank=256, residual width 4*2048 = 8192).
//   - Layer 1 PLE (Per-Layer N-gram Embedding): 128 FP8 E4M3 shards mmap'd in Host RAM (zero HBM),
//     exact splitmix64 n-gram hashing + dilated depthwise conv1d (k=4, d=3, state_len=9).
//   - All 40 layers: 256 native [128,128]-block FP8 routed experts (top-8, F=512, H=2048) + gated shared expert (F=512).
//   - Dual speculative decoding backends (both 100% mathematically lossless at T=0 and T>0):
//       1) Native 1-Layer QSA+MoE MTP (built-in to Qwen4-35B-A3B-FP8 checkpoint)
//       2) RadixArk/Qwen4-35B-A3B-Dflash2 (5L Direct SRAM drafter, linear B=8 + Tree-16 0Tr-FGCB-Tree + 2x8 batch)
#pragma once

#include "g2e/ops.hpp"
#include "g2e/qwen4_exp.hpp"  // reuses generalized PleTable & Qwen4ExpConfig::PleConfig
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g2e {

struct Qwen4MoeConfig {
    uint32_t layers = 40, hidden = 2048, hc_count = 4, hc_lowrank = 256, vocab = 248320;
    uint32_t heads = 16, kv_heads = 2, head_dim = 256, rotary_dim = 64;
    double rope_theta = 1e7;
    std::vector<uint32_t> mrope_section = {11, 11, 10};
    uint32_t indexer_heads = 4, indexer_kv_heads = 1, indexer_dim = 128;
    uint32_t indexer_compress = 4, indexer_budget = 2048;
    uint32_t lin_k_heads = 16, lin_v_heads = 32, lin_k_dim = 128, lin_v_dim = 128, conv_kernel = 4;
    uint32_t experts = 256, topk = 8, moe_inter = 512, shared_inter = 512;
    float eps = 1e-6f;
    bool has_mtp = false;
    int32_t eos_token_id = 248044, image_token_id = 248056, vision_start_id = 248053, vision_end_id = 248054;
    std::vector<bool> is_qsa;  // true for indexed_attention / full_attention, false for linear_attention
    Qwen4ExpConfig::PleConfig ple;

    static Qwen4MoeConfig from_pack(const WeightPack& pack);
    uint32_t hc_hidden() const { return hc_count * hidden; }
    uint32_t gdn_conv_channels() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
    uint32_t ple_conv_state_len() const { return (ple.conv_kernel - 1) * ple.ngram_size; }
    uint32_t block_topk() const { return indexer_budget / indexer_compress; }
};

class Qwen4MoeDirect;
class Qwen4ExpDFlash2;

class Qwen4Moe {
    friend class Qwen4MoeDirect;
public:
    Qwen4Moe(const Device& device, const Stream& stream, const WeightPack& weights,
             const std::string& model_dir, uint32_t max_context, uint32_t max_slots = 1,
             uint32_t init_cap = UINT32_MAX);
    ~Qwen4Moe();

    const Qwen4MoeConfig& config() const { return cfg_; }
    const Device& device() const { return dev_; }
    const Stream& stream() const { return stream_; }
    const WeightPack& weights() const { return w_; }
    uint32_t position() const { return pos_; }
    uint32_t mtp_position() const { return mtp_pos_; }
    uint64_t mtp_last_hc_addr() const { return mtp_last_hc_.address(); }
    int64_t mrope_delta() const { return mrope_delta_; }
    uint32_t max_context() const { return max_ctx_; }
    void reset();

    // Multi-slot dynamic KV management
    uint32_t add_slot(uint32_t capacity = 0);
    void select_slot(uint32_t slot);
    uint32_t slot() const { return active_slot_; }
    uint32_t slots() const { return uint32_t(seqs_.size()); }
    uint32_t capacity() const { return cap_; }
    void set_capacity(uint32_t capacity);
    uint32_t round_capacity(uint32_t rows) const;
    // Indexer block capacity for a KV capacity of `cap` tokens (rounded up to 65536-block chunks past 65536).
    uint32_t blk_cap(uint32_t cap) const;
    uint64_t kv_bytes_for(uint32_t capacity) const;
    uint64_t slot_kv(uint32_t slot) const;
    uint64_t kv_total() const;
    uint32_t slot_position(uint32_t slot) const;
    uint32_t slot_capacity(uint32_t slot) const;

    // Vision image injection (same convention as Qwen4Exp::ImageSpan / Qwen35::ImageSpan)
    using ImageSpan = Qwen4Exp::ImageSpan;

    std::vector<float> forward(std::span<const int32_t> tokens, bool want_logits = true, bool capture_df2 = true);
    std::vector<float> prefill_images(std::span<const int32_t> tokens, std::span<const ImageSpan> images,
                                      bool want_logits = true);
    int32_t forward_argmax(std::span<const int32_t> tokens);

    // State snapshot save/load for Host-RAM Prefix Cache (includes KV, idx_blk_k, GDN ssm+conv, PLE conv+ctx, MTP KV)
    uint64_t state_bytes(uint32_t pos) const;
    void save_state(const HostBuffer& dst, uint64_t off, std::array<int64_t, 2>& ple_ctx_out, int64_t& mrope_delta_out) const;
    void load_state(const HostBuffer& src, uint64_t off, uint32_t pos, const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in);
    bool save_state_host(uint8_t* dst, std::array<int64_t, 2>& ple_ctx_out, int64_t& mrope_delta_out,
                         const std::function<bool()>& should_abort = {}) const;
    void load_state_host(const uint8_t* src, uint32_t pos, const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in);

    // Debug & Direct / Speculative accessors
    void set_dump(bool on) { dump_ = on; }
    void set_direct_enabled(bool on) { direct_enabled_ = on; }
    bool direct_ready() const;
    Qwen4MoeDirect* direct() { return direct_.get(); }
    const Qwen4MoeDirect* direct() const { return direct_.get(); }
    bool attach_dflash2(const WeightPack& draft_pack);
    Qwen4ExpDFlash2* dflash2() { return dflash2_.get(); }
    const Qwen4ExpDFlash2* dflash2() const { return dflash2_.get(); }
    bool dflash2_ready() const;
    bool mtp_ready() const;
    void set_dflash2_active(bool on) { dflash2_active_ = on; }
    bool dflash2_active() const { return dflash2_active_ && dflash2_ready(); }
    void set_mtp_active(bool on) { mtp_active_ = on; }
    bool mtp_active() const { return mtp_active_ && mtp_ready(); }
    const std::vector<std::vector<uint16_t>>& dumps() const { return dump_out_; }
    const std::vector<uint16_t>& post_ple_dump() const { return ple_dump_out_; }
    double last_ms() const { return last_ms_; }
    std::string engine_summary() const;

    static constexpr uint32_t kMaxT = 8192;

private:
    Recipe& embed_recipe(uint32_t T);
    Recipe& ple_recipe(uint32_t T, bool fp8 = false);
    Recipe& gdn_layer_recipe(uint32_t T, bool fp8 = false, bool hn_pre = false);
    Recipe& gdn_pre_recipe(uint32_t T, bool fp8 = false, bool hn_pre = false, bool ahc_pre = false);
    Recipe& gdn_post_recipe(uint32_t T, bool fp8 = false);
    Recipe& qsa_pre_recipe(uint32_t T, bool fp8 = false, bool hn_pre = false, bool skip_q = false, bool ahc_pre = false);
    Recipe& qsa_post_dense_recipe(uint32_t T, uint32_t Sb, bool fp8 = false, bool is_causal_zero = false);
    Recipe& qsa_post_sparse_prefill_recipe(uint32_t T, uint32_t NB, uint32_t Sb, bool fp8 = false, bool from_zero = false, bool ext_sel = false);
    Recipe& head_recipe(uint32_t T, bool argmax_only);
    Recipe& hc_mean_recipe(uint32_t T, int32_t tap_idx);

    struct HcReadQ8 { TensorId x, x_f8, x_sc, inj; };
    std::pair<TensorId, TensorId> build_hc_read(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool fp8 = false, bool hn_pre = false);
    HcReadQ8 build_hc_read_q8(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool write_bf16 = true, bool hn_pre = false, bool fp8 = false);

    void run_chunk(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                   bool want_logits, std::vector<float>* logits, int32_t* argmax_out,
                   std::span<const ImageSpan> imgs = {}, uint32_t chunk_tok_off = 0,
                   bool capture_df2 = true, bool feed_mtp = true);
    void run_tail_direct(std::span<const int32_t> tokens, bool want_logits,
                         std::vector<float>* logits, int32_t* argmax_out);
    void build_rope_tables(std::span<const std::array<int32_t, 3>> pos3d, float* cos_dst, float* sin_dst) const;
    uint32_t dense_bucket(uint32_t rows) const;
    uint32_t block_bucket(uint32_t nb) const;
    void enqueue(Recipe& r, const std::vector<Binding>& all);
    void spin_sync_stream() const;

    const Device& dev_;
    const Stream& stream_;
    Stream ple_stream_;
    mutable Event sync_ev_;
    const WeightPack& w_;
    Qwen4MoeConfig cfg_;
    PleTable ple_;
    uint32_t max_ctx_, max_slots_ = 1, pos_ = 0, cap_ = 0;
    uint32_t active_slot_ = 0;
    int64_t mrope_delta_ = 0;
    int state_side_ = 0;
    int ssm_side_ = 0;

    std::vector<int> gdn_idx_, qsa_idx_;
    uint32_t n_gdn_ = 0, n_qsa_ = 0;

    // Active slot caches (swapped on select_slot)
    std::vector<DeviceBuffer> k_cache_, v_cache_;      // [n_qsa], each [2, cap, 256] BF16
    std::vector<DeviceBuffer> idx_blk_k_;              // [n_qsa], each [cap / 4, 128] BF16
    std::vector<DeviceBuffer> idx_tail_k_[2];          // [2][n_qsa], each [4, 128] BF16
    std::vector<DeviceBuffer> idx_tail_cs_[2];         // [2][n_qsa], each [2, 64] F32
    DeviceBuffer gdn_ssm_slab_[2];                     // [2], contiguous [n_gdn, 32, 128, 128] F32
    DeviceBuffer gdn_conv_slab_[2];                    // [2], contiguous [n_gdn, 3, 8192] BF16
    std::vector<DeviceBuffer> gdn_ssm_[2];             // [2][n_gdn], non-owning views into gdn_ssm_slab_
    std::vector<DeviceBuffer> gdn_conv_[2];            // [2][n_gdn], non-owning views into gdn_conv_slab_
    DeviceBuffer ple_conv_[2];                         // [2], each [9, 8192] BF16
    std::array<int64_t, 2> ple_ctx_{};
    // Native 1L MTP slot KV cache (only allocated when cfg_.has_mtp)
    DeviceBuffer mtp_k_cache_, mtp_v_cache_;           // [2, cap, 256] BF16
    DeviceBuffer mtp_idx_blk_k_;                       // [cap / 4, 128] BF16
    DeviceBuffer mtp_idx_tail_k_[2];                   // [2], each [4, 128] BF16
    DeviceBuffer mtp_idx_tail_cs_[2];                  // [2], each [2, 64] F32
    DeviceBuffer mtp_last_hc_;                         // [8192] BF16 (last committed target pre-mixer HC)
    uint32_t mtp_pos_ = 0;
    int mtp_side_ = 0;

    struct Seq {
        std::vector<DeviceBuffer> k_cache, v_cache, idx_blk_k;
        std::vector<DeviceBuffer> idx_tail_k[2], idx_tail_cs[2];
        DeviceBuffer gdn_ssm_slab[2], gdn_conv_slab[2];
        std::vector<DeviceBuffer> gdn_ssm[2], gdn_conv[2];
        DeviceBuffer ple_conv[2];
        std::array<int64_t, 2> ple_ctx{};
        DeviceBuffer mtp_k_cache, mtp_v_cache, mtp_idx_blk_k;
        DeviceBuffer mtp_idx_tail_k[2], mtp_idx_tail_cs[2];
        DeviceBuffer mtp_last_hc;
        uint32_t pos = 0, cap = 0, mtp_pos = 0;
        int state_side = 0, ssm_side = 0, mtp_side = 0;
        int64_t mrope_delta = 0;
    };
    std::vector<Seq> seqs_;
    void swap_seq(Seq& s);
    void alloc_seq_states(Seq& s, uint32_t cap);

    // Scratch & control buffers
    DeviceBuffer tok_ids_, rows_, pos0_buf_, cos_buf_, sin_buf_, mask_buf_, ple_emb_;
    DeviceBuffer h_[2], q_buf_, gate_buf_, idx_q_buf_, inj_scr_, gdn_idx0_, gdn_acc1_;
    DeviceBuffer logits_buf_, argmax_buf_;
    DeviceBuffer taps_buf_;           // BF16 [kMaxT + 8, 5 * 2048] DFlash2 hidden taps
    std::map<std::string, DeviceBuffer> chunk_consts_;
    mutable HostBuffer staging_;
    static constexpr uint64_t kStagingBytes = 64ull << 20;

    std::vector<float> inv_freq_;
    std::vector<int> tap_idx_;  // [40] -> 0..4 for DFlash2 target_layer_ids, -1 otherwise
    mutable bool synapse_dirty_ = false;
    uint32_t mask_cached_pos_ = UINT32_MAX, mask_cached_T_ = 0, mask_cached_Sb_ = 0;

    bool dump_ = false;
    bool direct_enabled_ = true;
    bool dflash2_active_ = true;
    bool mtp_active_ = true;
    std::vector<std::vector<uint16_t>> dump_out_;
    std::vector<uint16_t> ple_dump_out_;
    double last_ms_ = 0.0;

    std::unique_ptr<Qwen4MoeDirect> direct_;
    std::unique_ptr<Qwen4ExpDFlash2> dflash2_;

    // Synapse recipe caches (prefill attention/GDN/PLE/head only; MoE runs 100% in Direct Rolling-SRAM BF16!)
    std::map<uint32_t, std::unique_ptr<Recipe>> embed_rc_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<Recipe>> ple_rc_;
    std::map<std::tuple<uint32_t, bool, bool>, std::unique_ptr<Recipe>> gdn_rc_;
    std::map<std::tuple<uint32_t, bool, bool, bool>, std::unique_ptr<Recipe>> gdn_pre_rc_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<Recipe>> gdn_post_rc_;
    std::map<std::tuple<uint32_t, uint32_t, bool, bool, bool, bool>, std::unique_ptr<Recipe>> qsa_pre_rc_;
    std::map<std::tuple<uint32_t, uint32_t, bool, bool>, std::unique_ptr<Recipe>> qsa_post_dense_rc_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, bool>, std::unique_ptr<Recipe>> qsa_post_sparse_pf_rc_;
    std::map<std::pair<uint32_t, bool>, std::unique_ptr<Recipe>> head_rc_;
    std::map<std::pair<uint32_t, int32_t>, std::unique_ptr<Recipe>> hc_mean_rc_;
};

}  // namespace g2e
