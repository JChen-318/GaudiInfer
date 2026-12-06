// DSpeed (MS32v1 + FGCB-Tree32) speculative drafter for Qwen3.8-27B on g2e graphs.
//
// 5-layer Qwen3 draft backbone with Horizon-32 Multi-Scale CodeBridge (MS32v1), union_vocab_98304 BF16
// shortlist head, algebraic PreFGCB projection on Gaudi2, and Best-First Adaptive FGCB-Tree32 builder
// + lightest-first DFS metadata builder on host CPU.
#pragma once

#include "g2e/ops.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace g2e {

class DSpeed {
public:
    static constexpr uint32_t kBlock = 32;
    static constexpr uint32_t kMaxTree = 64;
    static constexpr uint32_t kSMax = kBlock - 1;  // 31
    static constexpr uint32_t kTopK = 32;
    static constexpr uint32_t kMTop = 4;
    static constexpr uint32_t kMaxF = kMaxTree * kMTop;  // 256
    static constexpr uint32_t kTopkChunk = 128;
    static constexpr uint32_t kFeatures = 5;
    static constexpr uint32_t kMaxDfsSlots = 6;

    // Raw algebraic PreFGCB outputs from Gaudi2 (exposed for parity testing against PyTorch DSpeedPreFGCB).
    struct PreFGCBOut {
        std::vector<int32_t> cand_g;    // [31, 32] global vocab IDs
        std::vector<float> q_last;      // [31, 512]
        std::vector<float> rms_last;    // [31]
        std::vector<float> A;           // [31, 32]
        std::vector<float> B_f32;       // [31, 32, 512] FP32 (AVX2-friendly host FGCB)
        std::vector<float> bn2;         // [31]
        std::vector<float> bw4;         // [31, 512]
    };

    // Complete N-node adaptive tree draft + target-verify metadata (N in [1..kMaxTree], default 32).
    struct TreeDraft {
        uint32_t nodes = kBlock;
        std::vector<int32_t> tokens;     // [N]
        std::vector<int32_t> parents;    // [N]
        std::vector<int32_t> depths;     // [N]
        std::vector<int32_t> ranks;      // [N]
        std::vector<int32_t> cand_g;     // [31 * 32]
        std::vector<float> out_q;        // [N * 32] proposal dist at each expanded node
        // Tree topology metadata (lightest-first DFS, max active slots <= 6 for N<=64)
        std::vector<std::vector<int32_t>> children; // [N]
        std::vector<int32_t> meta_i32;   // [7 * N]: depths, w0, w1, w2, dfs_order, load_slot, save_slot
        std::vector<float> anc_mask;     // [N * N]: 0.0f visible, -1e30f masked
    };

    DSpeed(const Device& device, const Stream& stream, const WeightPack& draft, const WeightPack& target,
           uint32_t max_context);
    ~DSpeed();

    static bool is_dspeed_pack(const WeightPack& pack);

    const std::vector<uint32_t>& target_layers() const { return target_layers_; }
    uint32_t window() const { return window_; }
    uint32_t max_context() const { return max_ctx_; }
    double last_device_ms() const { return last_ms_; }
    double last_host_tree_ms() const { return last_tree_ms_; }

    void reset();
    void precompile(const std::function<void(size_t, size_t)>& progress = {});

    // Multi-slot sequence support (matches DSpine interface for Generator & PrefixCache compatibility)
    uint32_t add_slot();
    void select_slot(uint32_t slot);
    uint32_t slot() const { return active_; }

    // Prefix cache persistence
    uint64_t state_bytes() const;
    void save_state(const HostBuffer& dst, uint64_t off) const;
    void load_state(const HostBuffer& src, uint64_t off, std::vector<int64_t> slot_pos);
    const std::vector<int64_t>& slot_positions() const { return slot_pos_; }

    // Contiguous context append (used during prompt prefill)
    void append_context(const DeviceBuffer& feats, uint64_t slot_stride, uint32_t n, uint32_t pos,
                        uint32_t marked = UINT32_MAX, uint32_t feat_row = 0);

    // Non-contiguous tree-path context append (used after verify_tree accepts `acc_nodes` at `pos`)
    void append_context_indexed(const DeviceBuffer& feats, uint64_t slot_stride,
                                std::span<const int32_t> acc_nodes, uint32_t pos);

    // Run Gaudi2 MS32v1 5L backbone + PreFGCB only (for unit parity checks)
    PreFGCBOut run_pre_fgcb(int32_t anchor, uint32_t pos);

    // Run Host FGCB-Tree builder + metadata builder from PreFGCB outputs (tree_nodes in [1..kMaxTree])
    TreeDraft build_tree_from_pre(int32_t anchor, const PreFGCBOut& pre, bool sample_mode,
                                  float temperature, std::mt19937_64* rng = nullptr,
                                  const float* explicit_rand_u = nullptr,
                                  int top_k = 0, float top_p = 1.0f, float min_p = 0.0f,
                                  uint32_t tree_nodes = kBlock) const;

    // Build tree metadata (lightest-first DFS, max active slots <= 6 for N <= 64) from parents/depths/ranks
    static void build_tree_metadata(std::span<const int32_t> parents,
                                    std::span<const int32_t> depths,
                                    std::span<const int32_t> ranks,
                                    std::vector<std::vector<int32_t>>& children,
                                    std::vector<int32_t>& meta_i32,
                                    std::vector<float>& anc_mask);
    static void build_tree_metadata(const std::array<int32_t, kBlock>& parents,
                                    const std::array<int32_t, kBlock>& depths,
                                    const std::array<int32_t, kBlock>& ranks,
                                    std::array<std::vector<int32_t>, kBlock>& children,
                                    std::array<int32_t, 7 * kBlock>& meta_i32,
                                    std::array<float, kBlock * kBlock>& anc_mask);

    // Non-blocking pre-draft launch (queues next round's PreFGCB back-to-back behind append on stream_)
    void enqueue_pre_fgcb(int32_t anchor, uint32_t pos);
    void flush_pending();

    // Full 1-call draft: Gaudi2 MS32v1 PreFGCB (or consumes matching in-flight pre-draft) + Host FGCB-Tree + Metadata
    TreeDraft draft_tree(int32_t anchor, uint32_t pos, bool sample_mode, float temperature,
                         std::mt19937_64* rng = nullptr,
                         int top_k = 0, float top_p = 1.0f, float min_p = 0.0f,
                         uint32_t tree_nodes = kBlock);

private:
    void build_tables();
    uint32_t active_sb() const;
    uint64_t pre_out_stage_off(uint32_t slot) const;
    void run_pre_fgcb_to_staging(int32_t anchor, uint32_t pos);
    template <typename BT>
    TreeDraft build_tree_from_raw(int32_t anchor, const int32_t* cand_g, const float* q_last,
                                  const float* rms_last, const float* A, const BT* B_ptr,
                                  const float* bn2, const float* bw4,
                                  bool sample_mode, float temperature,
                                  std::mt19937_64* rng = nullptr,
                                  const float* explicit_rand_u = nullptr,
                                  int top_k = 0, float top_p = 1.0f, float min_p = 0.0f,
                                  uint32_t tree_nodes = kBlock) const;
    Recipe& append_recipe(uint32_t n);
    Recipe& append_indexed_recipe(uint32_t n);
    Recipe& block_recipe(uint32_t sb);

    const Device& dev_;
    const Stream& stream_;
    const WeightPack& w_;
    const WeightPack& tw_;
    uint32_t max_ctx_, ring_ = 0;
    uint32_t layers_ = 0, hidden_ = 0, heads_ = 0, kv_heads_ = 0, head_dim_ = 0, inter_ = 0, vocab_ = 0;
    uint32_t window_ = 0, code_ = 0, rank_ = 0, ms_heads_ = 4, ms_head_dim_ = 64, short_v_ = 0;
    int32_t mask_token_ = 0;
    float eps_ = 1e-6f, bridge_eps_ = 1e-6f, branch_decay_ = 0.85f;
    float trunk_floor_ = 0.20f, trunk_slope_ = 0.80f;
    double theta_ = 1e7;
    bool is_ms32_ = false, use_short_ = false, lm8_on_ = false, w8_on_ = false;
    std::vector<uint32_t> target_layers_;

    // Packed device weights & precomputed shortlist / FP8 weights
    DeviceBuffer qkv_w_, gu_w_, head_w_, head8_, head8s_;
    DeviceBuffer qkv8_, qkv8s_, all_kv8_, all_kv8s_, o8_, o8s_, gu8_, gu8s_, dn8_, dn8s_, fc8_, fc8s_;
    DeviceBuffer cos_tab_, sin_tab_, causal_, ctl_, pre_out_, topk_aux_;
    DeviceBuffer idx_buf_;  // [32] i32 indices for append_context_indexed

    // Per-slot ring KV caches & preserved pre-draft outputs
    std::vector<DeviceBuffer> k_cache_, v_cache_;
    std::vector<int64_t> slot_pos_;
    bool pre_ready_ = false;
    uint32_t pre_ready_pos_ = 0;
    int32_t pre_ready_anchor_ = -1;
    std::vector<uint8_t> pre_saved_;  // fallback host copy only when slot >= kMaxStagedSlots
    bool zeroed_ = false;
    struct Seq {
        std::vector<DeviceBuffer> k, v;
        std::vector<int64_t> slot_pos;
        bool pre_ready = false;
        uint32_t pre_ready_pos = 0;
        int32_t pre_ready_anchor = -1;
        std::vector<uint8_t> pre_saved;
    };
    std::vector<Seq> seqs_;
    uint32_t active_ = 0;

    // Host-side FGCB tables (0 HBM!)
    std::vector<float> cb_s_host_;       // [vocab, rank] FP32 (from exact BF16 tsv)
    std::vector<float> cb_v_host_;       // [vocab, rank] FP32 (from exact BF16 tsv)
    std::vector<float> gate_bias_host_;  // [rank] FP32
    std::vector<float> w4_diag_host_;    // [rank] FP32
    std::vector<int32_t> short_ids_host_;

    std::map<std::string, std::unique_ptr<Recipe>> recipes_;
    std::vector<Binding> block_bind_;
    uint32_t block_bind_sb_ = 0;
    HostBuffer staging_;
    std::unique_ptr<Event> stage_ev_, pre_ev_, ev0_, ev1_;
    bool pre_in_flight_ = false;
    uint32_t pre_slot_ = 0, pre_pos_ = 0;
    int32_t pre_anchor_ = -1;
    double last_ms_ = 0.0;
    double last_tree_ms_ = 0.0;
};

}  // namespace g2e
