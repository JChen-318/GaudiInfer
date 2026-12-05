// Qwen3.8-Flash-Next NVFP4 (Qwen4ExpForConditionalGeneration) engine on Gaudi2.
//
// Architecture:
//   - 48 decoder layers: 36 linear_attention (GDN, sigmoid output gate) + 12 indexed_attention (QSA sparse,
//     4x128 indexer, 4-token block compression, 2048-token budget -> O(1) decode attention up to 256K).
//   - 4-stream Hyper-Connections (hc_count=4, hc_lowrank=320, residual width 4*2560 = 10240).
//   - Layer 1 PLE (Per-Layer N-gram Embedding): 47.68 GiB FP8 E4M3FN table mmap'd in Host RAM (zero HBM),
//     exact splitmix64 n-gram hashing + dilated depthwise conv1d (k=4, d=3, state_len=9).
//   - All 48 layers: 512 NVFP4 routed experts (top-10, F=640, H=2560, native ekn_gu2 layout in HBM) +
//     gated shared expert (F=640). Total HBM weights: ~72.5 GiB on a single 96 GiB HL-225.
#pragma once

#include "g2e/ops.hpp"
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

struct Qwen4ExpConfig {
    uint32_t layers = 48, hidden = 2560, hc_count = 4, hc_lowrank = 320, vocab = 248320;
    uint32_t heads = 24, kv_heads = 2, head_dim = 256, rotary_dim = 64;
    double rope_theta = 1e7;
    std::vector<uint32_t> mrope_section = {11, 11, 10};
    uint32_t indexer_heads = 4, indexer_kv_heads = 1, indexer_dim = 128;
    uint32_t indexer_compress = 4, indexer_budget = 2048;
    uint32_t lin_k_heads = 16, lin_v_heads = 48, lin_k_dim = 128, lin_v_dim = 128, conv_kernel = 4;
    uint32_t experts = 512, topk = 10, moe_inter = 640, shared_inter = 640;
    float eps = 1e-6f;
    int32_t eos_token_id = 248044, image_token_id = 248056, vision_start_id = 248053, vision_end_id = 248054;
    std::vector<bool> is_qsa;  // true for indexed_attention, false for linear_attention

    struct PleConfig {
        bool enabled = false;
        uint32_t layer_idx = 1;
        uint64_t shard_rows = 2500012;
        uint32_t num_shards = 128;
        uint32_t head_dim = 160;
        uint32_t ngram_size = 3;
        uint32_t heads_per_ngram = 8;
        uint32_t embed_dim = 2560;
        uint32_t conv_kernel = 4;
        float weight_scale = 0.0f;
        int64_t eos_token_id = 248044;
        std::vector<int64_t> multipliers;      // [ngram_size]
        std::vector<int64_t> head_offsets;     // [16]
        std::vector<int64_t> head_vocab_sizes; // [16]
        std::vector<std::string> shard_files;  // optional explicit shard filenames (Qwen4-35B: model-00001..00011)
    } ple;

    static Qwen4ExpConfig from_pack(const WeightPack& pack);
    uint32_t hc_hidden() const { return hc_count * hidden; }
    uint32_t gdn_conv_channels() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
    uint32_t ple_conv_state_len() const { return (ple.conv_kernel - 1) * ple.ngram_size; }
    uint32_t block_topk() const { return indexer_budget / indexer_compress; }
};

// Host-RAM mmap'd PLE FP8 n-gram table (zero HBM usage; opens model-plefp8-*.safetensors directly).
class PleTable {
public:
    PleTable() = default;
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    void open(const std::string& model_dir, const Qwen4ExpConfig::PleConfig& cfg);
    bool loaded() const { return !shards_.empty(); }
    // Exact _shift_right_ignore_eos + splitmix64 n-gram lookup -> BF16 [tokens.size(), 2560].
    // Updates `ctx` (last ngram_size-1 = 2 tokens) in place.
    void lookup(std::span<const int32_t> tokens, std::array<int64_t, 2>& ctx, uint16_t* dst_bf16) const;
    // Tree-topology n-gram lookup (par[0] = -1, par[t] in [0..t-1]); does not mutate `ctx`.
    void lookup_tree(std::span<const int32_t> tokens, std::span<const int32_t> par,
                     const std::array<int64_t, 2>& ctx, uint16_t* dst_bf16) const;

private:
    struct MappedFile {
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
    };
    Qwen4ExpConfig::PleConfig cfg_;
    std::vector<MappedFile> files_;
    std::vector<const uint8_t*> shards_;  // [128] pointers to each shard's [shard_rows, head_dim] F8_E4M3 data
    std::array<uint16_t, 256> lut_bf16_{};
};

class Qwen4ExpDirect;
class Qwen4ExpDFlash2;

class Qwen4Exp {
    friend class Qwen4ExpDirect;
    friend class Qwen4ExpDFlash2;
public:
    Qwen4Exp(const Device& device, const Stream& stream, const WeightPack& weights,
             const std::string& model_dir, uint32_t max_context, uint32_t max_slots = 1,
             uint32_t init_cap = UINT32_MAX);
    ~Qwen4Exp();

    const Qwen4ExpConfig& config() const { return cfg_; }
    const Device& device() const { return dev_; }
    const Stream& stream() const { return stream_; }
    const WeightPack& weights() const { return w_; }
    uint32_t position() const { return pos_; }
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
    uint64_t kv_bytes_for(uint32_t capacity) const;
    uint64_t slot_kv(uint32_t slot) const;
    uint64_t kv_total() const;
    uint32_t slot_position(uint32_t slot) const;
    uint32_t slot_capacity(uint32_t slot) const;

    // Vision image injection (exact same convention as Qwen35::ImageSpan)
    struct ImageSpan {
        uint32_t start = 0, grid_h = 0, grid_w = 0;
        const DeviceBuffer* feats = nullptr;
        uint64_t offset = 0;
        uint32_t tokens() const { return grid_h * grid_w; }
    };

    // Forward tokens (splits into supported chunk sizes); returns F32 [vocab] logits of last token when want_logits.
    std::vector<float> forward(std::span<const int32_t> tokens, bool want_logits = true);
    std::vector<float> prefill_images(std::span<const int32_t> tokens, std::span<const ImageSpan> images,
                                      bool want_logits = true);
    int32_t forward_argmax(std::span<const int32_t> tokens);
    // Batched multi-sequence prefill: runs B independent slots of length L_seq (B*L_seq <= kMaxT) sharing ONE
    // Direct Rolling-SRAM NVFP4 MoE pass per layer -> 20,000+ tok/s sustained prefill throughput!
    void prefill_batch(std::span<const uint32_t> slots, std::span<const std::span<const int32_t>> chunks,
                       bool want_logits, std::vector<std::vector<float>>* logits_out,
                       std::vector<int32_t>* argmax_out, bool capture_df2 = true);

    // State snapshot save/load for Host-RAM Prefix Cache (includes KV, idx_blk_k, GDN ssm+conv, PLE conv+ctx)
    uint64_t state_bytes(uint32_t pos) const;
    void save_state(const HostBuffer& dst, uint64_t off, std::array<int64_t, 2>& ple_ctx_out, int64_t& mrope_delta_out) const;
    void load_state(const HostBuffer& src, uint64_t off, uint32_t pos, const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in);
    // Staged plain Host-RAM snapshot using internal 64 MiB pinned staging_ (zero synHostMalloc/IOMMU pinning stall!)
    // Returns false if aborted early via `should_abort` (checked every 32 MiB chunk).
    bool save_state_host(uint8_t* dst, std::array<int64_t, 2>& ple_ctx_out, int64_t& mrope_delta_out,
                         const std::function<bool()>& should_abort = {}) const;
    void load_state_host(const uint8_t* src, uint32_t pos, const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in);

    // Debug dumps (BF16 [T, hc_hidden] after requested layers; plus post-PLE dump if enabled)
    void set_dump(bool on) { dump_ = on; }
    void set_direct_enabled(bool on) { direct_enabled_ = on; }
    bool direct_ready() const;
    Qwen4ExpDirect* direct() { return direct_.get(); }
    const Qwen4ExpDirect* direct() const { return direct_.get(); }
    bool attach_dflash2(const WeightPack& draft_pack);
    Qwen4ExpDFlash2* dflash2() { return dflash2_.get(); }
    const Qwen4ExpDFlash2* dflash2() const { return dflash2_.get(); }
    bool dflash2_ready() const;
    const std::vector<std::vector<uint16_t>>& dumps() const { return dump_out_; }
    const std::vector<uint16_t>& post_ple_dump() const { return ple_dump_out_; }
    double last_ms() const { return last_ms_; }
    std::string engine_summary() const;

    static constexpr uint32_t kMaxT = 8192;
    // Dense attention/GDN projections that run 100% in native FP8 MME across Prefill, T=1, Verify8/16, and Batch2x8.
    // Excluding them from WeightPack::upload_compact() eliminates ~5.02 GiB of redundant BF16 copies on HBM!
    static bool is_fp8_only_dense_weight(const std::string& name);

private:
    Recipe& embed_recipe(uint32_t T);
    Recipe& ple_recipe(uint32_t T, bool fp8 = false);
    Recipe& ple_batch_recipe(uint32_t B, uint32_t L_seq, bool fp8 = false);
    Recipe& gdn_layer_recipe(uint32_t T, bool with_moe = true, bool fp8 = false, bool hn_pre = false);
    Recipe& gdn_layer_batch_recipe(uint32_t B, uint32_t L_seq, bool fp8 = false, bool hn_pre = false);
    Recipe& qsa_pre_recipe(uint32_t T, bool fp8 = false, bool hn_pre = false, bool skip_q = false);
    Recipe& qsa_pre_batch_recipe(uint32_t B, uint32_t L_seq, std::span<const uint32_t> caps, bool fp8 = false, bool hn_pre = false);
    Recipe& qsa_post_dense_recipe(uint32_t T, uint32_t Sb, bool with_moe = true, bool fp8 = false, bool is_causal_zero = false);
    Recipe& qsa_post_dense_batch_recipe(uint32_t B, uint32_t L_seq, uint32_t Sb, bool fp8 = false, bool is_causal_zero = false);
    Recipe& qsa_post_sparse_decode_recipe(uint32_t NB, bool fp8 = false);
    Recipe& qsa_post_sparse_prefill_recipe(uint32_t T, uint32_t NB, uint32_t Sb, bool with_moe = true, bool fp8 = false, bool from_zero = false);
    Recipe& head_recipe(uint32_t T, bool argmax_only);
    Recipe& head_batch_recipe(uint32_t B, uint32_t L_seq, bool argmax_only);
    Recipe& hc_mean_recipe(uint32_t T, int32_t tap_idx);

    // Graph helpers
    struct HcReadQ8 { TensorId x, x_f8, x_sc, inj; };
    std::pair<TensorId, TensorId> build_hc_read(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool fp8 = false, bool hn_pre = false);
    HcReadQ8 build_hc_read_q8(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool write_bf16 = true, bool hn_pre = false);
    TensorId build_moe(Ops& o, const std::string& p, TensorId h, TensorId x, TensorId inj_raw, uint32_t T);

    void run_chunk(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                   bool want_logits, std::vector<float>* logits, int32_t* argmax_out,
                   std::span<const ImageSpan> imgs = {}, uint32_t chunk_tok_off = 0, bool capture_df2 = true);
    void run_tail_direct(std::span<const int32_t> tokens, bool want_logits,
                         std::vector<float>* logits, int32_t* argmax_out);
    void build_rope_tables(std::span<const std::array<int32_t, 3>> pos3d, float* cos_dst, float* sin_dst) const;
    uint32_t dense_bucket(uint32_t rows) const;
    uint32_t block_bucket(uint32_t nb) const;
    void enqueue(Recipe& r, const std::vector<Binding>& all);
    void spin_sync_stream() const;

    const Device& dev_;
    const Stream& stream_;
    mutable Event sync_ev_;
    const WeightPack& w_;
    Qwen4ExpConfig cfg_;
    PleTable ple_;
    uint32_t max_ctx_, max_slots_ = 1, pos_ = 0, cap_ = 0;
    uint32_t active_slot_ = 0;
    int64_t mrope_delta_ = 0;
    int state_side_ = 0;  // ping-pong side for conv/tail states
    int ssm_side_ = 0;    // ping-pong side for GDN ssm states (flipped on T > 1; T == 1 updates in-place)

    // Layer index maps (layer 0..47 -> gdn_idx 0..35 or qsa_idx 0..11)
    std::vector<int> gdn_idx_, qsa_idx_;
    uint32_t n_gdn_ = 0, n_qsa_ = 0;

    // Active slot caches (swapped on select_slot)
    std::vector<DeviceBuffer> k_cache_, v_cache_;      // [n_qsa], each [2, cap, 256] BF16
    std::vector<DeviceBuffer> idx_blk_k_;              // [n_qsa], each [cap / 4, 128] BF16
    std::vector<DeviceBuffer> idx_tail_k_[2];          // [2][n_qsa], each [4, 128] BF16
    std::vector<DeviceBuffer> idx_tail_cs_[2];         // [2][n_qsa], each [2, 64] F32
    std::vector<DeviceBuffer> gdn_ssm_[2];             // [2][n_gdn], each [48, 128, 128] F32
    std::vector<DeviceBuffer> gdn_conv_[2];            // [2][n_gdn], each [3, 10240] BF16
    DeviceBuffer ple_conv_[2];                         // [2], each [9, 10240] BF16
    std::array<int64_t, 2> ple_ctx_{};

    struct Seq {
        std::vector<DeviceBuffer> k_cache, v_cache, idx_blk_k;
        std::vector<DeviceBuffer> idx_tail_k[2], idx_tail_cs[2];
        std::vector<DeviceBuffer> gdn_ssm[2], gdn_conv[2];
        DeviceBuffer ple_conv[2];
        std::array<int64_t, 2> ple_ctx{};
        uint32_t pos = 0, cap = 0;
        int state_side = 0, ssm_side = 0;
        int64_t mrope_delta = 0;
    };
    std::vector<Seq> seqs_;
    void swap_seq(Seq& s);
    void alloc_seq_states(Seq& s, uint32_t cap);

    // Scratch & control buffers
    HostBuffer staging_;
    DeviceBuffer h_buf_[2];        // ping-pong [kMaxT, 10240] BF16
    DeviceBuffer ple_emb_;         // [kMaxT, 2560] BF16
    DeviceBuffer ids_;             // [kMaxT] I32
    DeviceBuffer rows_;            // [kMaxT] I32
    DeviceBuffer pos0_;            // [1] I32
    DeviceBuffer cos_buf_, sin_buf_; // [kMaxT, 64] F32
    DeviceBuffer mask_buf_;        // [kMaxT, 2048] BF16 (dense causal mask)
    uint32_t mask_cached_pos_ = ~0u, mask_cached_T_ = 0, mask_cached_Sb_ = 0;
    DeviceBuffer q_scr_, gate_scr_, idx_q_scr_, inj_scr_;  // QSA pre -> post scratch
    DeviceBuffer gdn_idx0_, gdn_acc1_;  // constant [1] I32 = 0, 1 for spec_conv / gdn_packed_decode
    DeviceBuffer logits_;          // [vocab] F32
    DeviceBuffer argmax_buf_;      // [1] I32
    std::map<std::string, DeviceBuffer> chunk_consts_;  // GDN chunk constants (C=8,16,32,64)
    std::vector<float> inv_freq_;  // [32] F32 RoPE inv_freq

    std::map<std::string, std::unique_ptr<Recipe>> recipes_;
    std::unique_ptr<Qwen4ExpDirect> direct_;
    std::unique_ptr<Qwen4ExpDFlash2> dflash2_;
    DeviceBuffer taps_dev_;          // [kMaxT, 12800] BF16 for DFlash2 target taps [5, 15, 25, 35, 45]
    std::vector<int> tap_idx_map_;   // [layers] -> 0..4 or -1
    bool direct_enabled_ = true;
    mutable bool synapse_dirty_ = true;
    bool dump_ = false;
    std::vector<std::vector<uint16_t>> dump_out_;
    std::vector<uint16_t> ple_dump_out_;
    double last_ms_ = 0.0;
};

}  // namespace g2e
