// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, MXFP4 experts) engine on Gaudi2.
//
// Architecture:
//   - 40 decoder blocks (from 72-sublayer hybrid_layer_pattern):
//       * 32 Gated DeltaProduct (GDP) linear-attention blocks (24 heads = 1 head/TPC, dk=128, dv=64,
//         Householder-3, conv1d k=4 + SiLU, Mamba-2 gated output RMSNorm norm_before_gate=False).
//         Uses exact Chunk-16 WY MME (2-level Schur merge) for prefill (T >= 32) and VLM recurrence
//         with optional 4-slot state snapshots for MTP speculative verify.
//       * 8 Sparse MQA blocks (16 Q heads, 1 KV head, D=256, NoPE) + DSA Lightning Indexer
//         (4 heads, D=128, top-2048 -> O(1) decode attention up to 1M tokens, only 10 KiB/tok KV+IK).
//   - 3-stream Wide Residual (num_residuals=3, max_forget=0.1, Shortcut MoE reading pre-mixer streams).
//   - 4 dense FFNs (3072 -> 12288 -> 3072) + 28 latent MXFP4 MoE layers (512 experts, top-10,
//     latent 768, inter 4096, clamped squared-ReLU scale=16, routed_scale=3.16, 1 shared expert 4096).
//   - Built-in 3-step MTP drafter (`mtp_layers.0`: single-stream SparseMQA + Shortcut MXFP4 MoE).
//   - Optional startup per-row FP8 dense quantization (`G2E_M5_FP8=1`, `G2E_M5_FP8_LM=1`).
#pragma once

#include "g2e/mistral5_direct.hpp"
#include "g2e/ops.hpp"
#include "g2e/weights.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e {

struct M5ImageSpan {
    const DeviceBuffer* feats = nullptr;  // BF16 [n_feats, H=3072] (or packed buffer)
    uint64_t byte_offset = 0;             // byte offset of image row 0 inside *feats
    uint32_t tok_start = 0;               // prompt token start index of this image
    uint32_t tok_len = 0;                 // total expanded tokens (IMG + IMG_BREAK + IMG_END)
    uint32_t n_feats = 0;                 // number of IMG(10) feature rows (= rows_tok * cols_tok)
    uint32_t cols_tok = 0;                // IMG tokens per row before IMG_BREAK/IMG_END
};

enum class M5MixerKind : uint8_t { GDP, SparseMQA };
enum class M5FfnKind   : uint8_t { None, Dense, MoE };

struct Mistral5Config {
    uint32_t blocks = 40;
    uint32_t hidden = 3072;
    uint32_t vocab = 262144;
    uint32_t num_residuals = 3;
    float max_forget = 0.1f;
    float rms_norm_eps = 1e-5f;
    uint32_t max_position_embeddings = 1048576;

    // Sparse MQA + DSA Indexer
    uint32_t heads = 16;
    uint32_t kv_heads = 1;
    uint32_t head_dim = 256;
    uint32_t index_topk = 2048;
    uint32_t index_heads = 4;
    uint32_t index_head_dim = 128;
    float indexer_norm_eps = 1e-6f;

    // Gated DeltaProduct (GDP)
    uint32_t gdp_heads = 24;
    uint32_t gdp_k_dim = 128;
    uint32_t gdp_v_dim = 64;
    uint32_t gdp_conv_kernel = 4;
    uint32_t gdp_householder = 3;

    // Dense FFN & Latent MXFP4 MoE
    uint32_t dense_inter = 12288;
    float clamp_scale = 16.0f;
    uint32_t experts = 512;
    uint32_t topk = 10;
    uint32_t moe_inter = 4096;
    uint32_t moe_latent = 768;
    uint32_t shared_inter = 4096;
    float routed_scale = 3.16f;

    // Token IDs & MTP
    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    int32_t image_token_id = 10;
    int32_t think_start_id = 34;
    int32_t think_end_id = 35;
    bool has_mtp = false;
    uint32_t mtp_depth = 0;

    std::vector<M5MixerKind> mixer_types;
    std::vector<M5FfnKind>   ffn_types;

    static Mistral5Config from_pack(const WeightPack& pack);
    uint32_t streams_width() const { return num_residuals * hidden; }
    uint32_t gdp_q_dim() const { return gdp_heads * gdp_k_dim; }
    uint32_t gdp_k_dim_total() const { return gdp_heads * gdp_householder * gdp_k_dim; }
    uint32_t gdp_v_dim_total() const { return gdp_heads * gdp_householder * gdp_v_dim; }
    uint32_t gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim_total() + gdp_v_dim_total(); }
    uint32_t gdp_out_dim() const { return gdp_heads * gdp_v_dim; }
};

class Mistral5 {
public:
    Mistral5(const Device& device, const Stream& stream, const WeightPack& weights,
             uint32_t max_context, uint32_t max_slots = 1, uint32_t init_cap = 2048);
    ~Mistral5();
    Mistral5(const Mistral5&) = delete;
    Mistral5& operator=(const Mistral5&) = delete;

    const Mistral5Config& config() const { return cfg_; }
    const Device& device() const { return dev_; }
    const Stream& stream() const { return stream_; }
    const WeightPack& weights() const { return w_; }
    uint32_t position() const { return pos_; }
    uint32_t max_context() const { return max_ctx_; }
    bool fp8_dense_enabled() const { return fp8_dense_; }
    bool fp8_lm_enabled() const { return fp8_lm_; }
    bool fp8_ik_enabled() const { return fp8_ik_; }
    bool topk_enabled() const { return direct_ && direct_->decode_ready() && direct_->topk_ready() && !dump_; }
    bool batch_decode_enabled() const { return direct_ && direct_->batch_decode_ready() && !dump_; }
    bool mtp_batch_enabled() const { return mtp_active_ && direct_ && direct_->mtp_batch_ready() && !dump_; }
    bool mtp_enabled() const { return mtp_active_; }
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

    // BF16 image feature injection spans (IMPROMPT Pixtral expanded tokens) and SRAM constant safety
    void set_image_spans(std::vector<M5ImageSpan> spans) { img_spans_ = std::move(spans); }
    void clear_image_spans() { img_spans_.clear(); }
    void invalidate_sram();

    // Forward tokens (splits into supported chunk sizes); returns F32 [vocab] logits of last token when want_logits.
    std::vector<float> forward(std::span<const int32_t> tokens, bool want_logits = true);
    int32_t forward_argmax(std::span<const int32_t> tokens);
    M5TopKPart forward_topk(std::span<const int32_t> tokens);

    // Built-in 3-step MTP speculative decoding:
    //   1. `mtp_draft(cur_tok, depth)` runs `depth` (1..3) sequential MTP draft steps starting from `last_h_final_`.
    //   2. `mtp_verify_greedy(cur_tok, depth)` drafts `depth` tokens, verifies `[cur_tok, d1..d_depth]` in ONE
    //      batched target pass with GDP snapshot rollback, commits accepted prefix, syncs MTP KV, and returns all
    //      emitted tokens (1..depth+1 tokens, 100% greedy-exact with T=1 forward_argmax!).
    //   3. `mtp_verify_logits(tokens)` / `mtp_verify_topk(tokens)` runs a batched target pass (T = 1..4) with
    //      GDP snapshot rollback, returning F32 logits or exact on-device TopK/MinP certificates for lossless
    //      rejection sampling, followed by `mtp_commit_accepted(accepted_tokens)` (1 <= k <= T)!
    std::vector<int32_t>    mtp_draft(int32_t cur_tok, uint32_t depth = 3);
    std::vector<int32_t>    mtp_verify_greedy(int32_t cur_tok, uint32_t depth = 3);
    std::vector<float>      mtp_verify_logits(std::span<const int32_t> cand_tokens);
    std::vector<M5TopKPart> mtp_verify_topk(std::span<const int32_t> cand_tokens);
    void                    download_verify_logits_row(uint32_t row, float row_xsc, std::vector<float>& out);
    void                    mtp_commit_accepted(std::span<const int32_t> accepted_tokens);

    // Multi-slot True Batched Decode & Batched MTP (B = 1..8 concurrent sequences in ONE forward pass!):
    std::vector<int32_t>              decode_batch_argmax(std::span<const uint32_t> slots,
                                                          std::span<const int32_t> tokens);
    std::vector<M5TopKPart>           decode_batch_topk(std::span<const uint32_t> slots,
                                                        std::span<const int32_t> tokens);
    std::vector<float>                decode_batch_logits(std::span<const uint32_t> slots,
                                                          std::span<const int32_t> tokens);
    std::vector<std::vector<int32_t>> mtp_draft_batch(std::span<const uint32_t> slots,
                                                      std::span<const int32_t> cur_toks,
                                                      uint32_t depth = 3);
    std::vector<int32_t>              mtp_verify_batch_argmax(std::span<const uint32_t> slots,
                                                              std::span<const int32_t> cand_tokens_flat,
                                                              uint32_t K_slot = 4);
    std::vector<M5TopKPart>           mtp_verify_batch_topk(std::span<const uint32_t> slots,
                                                            std::span<const int32_t> cand_tokens_flat,
                                                            uint32_t K_slot = 4);
    std::vector<float>                mtp_verify_batch_logits(std::span<const uint32_t> slots,
                                                              std::span<const int32_t> cand_tokens_flat,
                                                              uint32_t K_slot = 4);
    void                              mtp_commit_batch(std::span<const uint32_t> slots,
                                                       std::span<const uint32_t> acc_counts,
                                                       std::span<const int32_t> cand_tokens_flat,
                                                       uint32_t K_slot = 4);

    // State snapshot save/load for Host-RAM Prefix Cache
    uint64_t state_bytes(uint32_t pos) const;
    void save_state_host(uint8_t* dst) const;
    void load_state_host(const uint8_t* src, uint32_t pos);

    // Debug dumps (BF16 [T, 3*H] after every block + BF16 [H] h_final)
    void set_dump(bool on) { dump_ = on; }
    const std::vector<std::vector<uint16_t>>& dumps() const { return dump_streams_; }
    const std::vector<uint16_t>& dump_h_final() const { return dump_h_final_; }
    double last_ms() const { return last_ms_; }
    uint64_t mtp_accepted_total() const { return mtp_acc_tot_; }
    uint64_t mtp_drafted_total() const { return mtp_dft_tot_; }
    double mtp_accept_rate() const { return mtp_dft_tot_ ? double(mtp_acc_tot_) / double(mtp_dft_tot_) : 0.0; }
    void mtp_record_stats(uint32_t drafted, uint32_t accepted) { mtp_dft_tot_ += drafted; mtp_acc_tot_ += accepted; }
    std::string engine_summary() const;

    static constexpr uint32_t kMaxT = 4096;
    static constexpr uint32_t kMaxSpecT = 4;   // 1 cur + up to 3 MTP drafts
    static constexpr uint32_t kMaxBatchT = 32; // up to 8 slots x MTP-3 (K_slot=4)

private:
    struct Fp8Weight {
        DeviceBuffer q;
        DeviceBuffer s;      // linear F32 [N]
        DeviceBuffer s_int;  // interleaved F32 [N] ([even 64, odd 64] per 128) for Direct-SCAL decode
    };
    void init_fp8_dense();
    bool has_fp8(const std::string& name) const { return fp8_w_.count(name) != 0; }
    void bind_lin(std::vector<Binding>& bs, const std::string& port, const std::string& wname) const;
    TensorId emit_fp8_gemm(Ops& o, TensorId xq, TensorId xs, const std::string& port,
                           uint64_t T, uint64_t N, uint64_t K, const std::string& nm) const;
    TensorId emit_lin_from_bf16(Ops& o, TensorId x, const std::string& port,
                                uint64_t T, uint64_t N, uint64_t K, const std::string& nm,
                                bool use_fp8, DType out_dt = DType::BF16) const;

    Recipe& embed_recipe(uint32_t T);
    Recipe& gdp_block_recipe(uint32_t T, M5FfnKind ffn, bool save_snaps = false, bool emit_moe_pre = false);
    Recipe& mqa_pre_recipe(uint32_t T, bool need_iq, bool emit_moe_pre = false);
    Recipe& mqa_post_dense_recipe(uint32_t T, uint32_t Sb, M5FfnKind ffn);
    Recipe& mqa_post_sparse_decode_recipe(uint32_t Sb, M5FfnKind ffn);
    Recipe& mqa_post_sparse_prefill_recipe(uint32_t T, uint32_t Sb, M5FfnKind ffn);
    Recipe& head_recipe(uint32_t T, bool argmax_only, bool export_h_final, bool all_rows = false);
    Recipe& moe_pre_recipe(uint32_t T);
    Recipe& moe_post_recipe(uint32_t T);

    // MTP recipes (single-stream SparseMQA + Shortcut MXFP4 MoE)
    Recipe& mtp_pre_recipe(uint32_t T, bool need_iq);
    Recipe& mtp_kv_sync_recipe(uint32_t T);
    Recipe& mtp_moe_pre_recipe(uint32_t T);
    Recipe& mtp_post_recipe(uint32_t T, uint32_t Sb, bool sparse, bool want_argmax, bool ext_moe = false);
    void run_mtp_step(std::span<const int32_t> tokens, const DeviceBuffer& h_in, uint64_t h_off,
                      uint32_t mtp_pos, DeviceBuffer& h_out, int32_t* argmax_out);
    void sync_mtp_after_prefill(std::span<const int32_t> chunk_tokens, uint32_t chunk_pos0);

    TensorId build_ffn(Ops& o, TensorId streams_mid, TensorId x_sc, TensorId x_sc_q, TensorId x_sc_s,
                       uint32_t T, M5FfnKind ffn, bool use_fp8);
    void run_chunk(std::span<const int32_t> tokens, bool want_logits,
                   std::vector<float>* logits, int32_t* argmax_out,
                   bool save_snaps = false, bool all_logits = false,
                   M5TopKPart* topk_out = nullptr);
    void run_decode_batch_impl(std::span<const uint32_t> slots,
                               std::span<const int32_t> tokens,
                               uint32_t K_slot, bool save_snaps,
                               bool want_logits, std::vector<float>* logits_out,
                               int32_t* argmax_out, M5TopKPart* topk_out);
    uint64_t ssm_layer_bytes() const {
        return uint64_t(cfg_.gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * sizeof(float);
    }
    uint64_t conv_layer_bytes() const {
        return uint64_t(cfg_.gdp_conv_kernel - 1) * cfg_.gdp_conv_dim() * 2ull;
    }
    uint64_t ssm_slot_side_off(uint32_t slot, int side) const {
        return uint64_t(slot * 2u + uint32_t(side)) * uint64_t(n_gdp_) * ssm_layer_bytes();
    }
    uint64_t conv_slot_side_off(uint32_t slot, int side) const {
        return uint64_t(slot * 2u + uint32_t(side)) * uint64_t(n_gdp_) * conv_layer_bytes();
    }
    uint64_t ssm_snap_batch_off(uint32_t b) const {
        return uint64_t(b) * uint64_t(n_gdp_) * kMaxSpecT * ssm_layer_bytes();
    }
    uint64_t conv_snap_batch_off(uint32_t b) const {
        return uint64_t(b) * uint64_t(n_gdp_) * kMaxSpecT * conv_layer_bytes();
    }
    uint64_t last_h_slot_off(uint32_t slot) const {
        return uint64_t(slot) * uint64_t(cfg_.hidden) * 2ull;
    }
    uint32_t kv_bucket(uint32_t avail) const;
    void enqueue(Recipe& r, const std::vector<Binding>& all);

    const Device& dev_;
    const Stream& stream_;
    mutable Event sync_ev_;
    const WeightPack& w_;
    Mistral5Config cfg_;
    uint32_t max_ctx_ = 0, max_slots_ = 1, pos_ = 0, cap_ = 0;
    uint32_t active_slot_ = 0;
    int state_side_ = 0;  // ping-pong side for GDP conv + ssm states

    bool fp8_dense_ = false;
    bool fp8_lm_ = false;
    bool fp8_ik_ = false;
    bool mtp_active_ = false;
    std::unordered_map<std::string, Fp8Weight> fp8_w_;
    std::vector<float> lm_head_wsc_host_;
    std::unique_ptr<Mistral5Direct> direct_;

    // Layer index maps (block 0..B-1 -> gdp_idx 0..31 or mqa_idx 0..7)
    std::vector<int> gdp_idx_, mqa_idx_;
    uint32_t n_gdp_ = 0, n_mqa_ = 0;

    // Active slot caches (swapped on select_slot); GDP & last_h_final live in contiguous multi-slot pools!
    std::vector<DeviceBuffer> k_cache_, v_cache_, ik_cache_;  // [n_mqa]: [cap,256], [cap,256], [cap,128] BF16 or F8
    std::vector<DeviceBuffer> ik_scale_;                      // [n_mqa]: [cap] F32 when fp8_ik_
    DeviceBuffer mtp_k_cache_, mtp_v_cache_, mtp_ik_cache_;   // 1 MTP SparseMQA layer
    DeviceBuffer mtp_ik_scale_;                               // [cap] F32 when fp8_ik_
    bool has_last_h_ = false;
    bool synapse_dirty_ = false;
    uint32_t mtp_pos_ = 0;
    std::vector<M5ImageSpan> img_spans_;

    // Contiguous multi-slot GDP & MTP hidden pools (compatible with B=1 contiguous AND B=2..8 strided!)
    DeviceBuffer gdp_ssm_pool_;       // F32  [max_slots_, 2, n_gdp_, 24, 64, 128]
    DeviceBuffer gdp_conv_pool_;      // BF16 [max_slots_, 2, n_gdp_, 3, 16896]
    DeviceBuffer last_h_final_pool_;  // BF16 [max_slots_, H] (when mtp_active_)

    struct Seq {
        std::vector<DeviceBuffer> k_cache, v_cache, ik_cache, ik_scale;
        DeviceBuffer mtp_k_cache, mtp_v_cache, mtp_ik_cache, mtp_ik_scale;
        uint32_t pos = 0, cap = 0, mtp_pos = 0;
        int state_side = 0;
        bool has_last_h = false;
    };
    std::vector<Seq> seqs_;
    void swap_seq(Seq& s);
    void alloc_seq_states(Seq& s, uint32_t slot_id, uint32_t cap);

    // Speculative T=4 GDP rollback snapshot pools (contiguous [snap_slots, n_gdp, 4, ...] for B=1 & B<=8!)
    DeviceBuffer gdp_ssm_snap_;   // contiguous [snap_slots, n_gdp, 4, 24, 64, 128] F32
    DeviceBuffer gdp_conv_snap_;  // contiguous [snap_slots, n_gdp, 4, 3, 16896] BF16
    uint32_t spec_old_pos_ = 0;
    uint32_t spec_pending_T_ = 0;
    mutable std::unique_ptr<HostBuffer> snap_stage_;  // reusable 64 MiB pinned staging for fast prefix-cache D2H/H2D

    // Scratch activation buffers (reused across layers)
    DeviceBuffer tok_dev_, rows_dev_, pos0_dev_, dummy_top_dev_;
    DeviceBuffer streams_[2];     // [2], each BF16 [kMaxT, 3*H]
    DeviceBuffer x_sc_buf_;       // BF16 [kMaxT, H] (shortcut MoE normed input for MQA blocks)
    DeviceBuffer x_sc_q_buf_;     // F8   [kMaxT, H]
    DeviceBuffer x_sc_s_buf_;     // F32  [kMaxT, 1]
    DeviceBuffer mqa_qkv_buf_;    // BF16 [kMaxT, 4608]
    DeviceBuffer mqa_ikw_buf_;    // BF16 [kMaxT, 132]
    DeviceBuffer mqa_iq_buf_;     // BF16 [kMaxT, 4, 128]
    DeviceBuffer mtp_res_buf_;    // BF16 [kMaxT, H] (MTP single-stream residual)
    DeviceBuffer mtp_h_buf_[2];   // BF16 [kMaxT, H] (MTP ping-pong hidden states)
    DeviceBuffer h_final_dev_;    // BF16 [kMaxT, H] (all T rows for MTP prefill/verify!)
    DeviceBuffer pf_lat_buf_;     // BF16 [kMaxT, 768] (Direct Rolling-SRAM MoE input)
    DeviceBuffer pf_comb_buf_;    // BF16 [kMaxT, 768] (Direct Rolling-SRAM MoE output)
    DeviceBuffer pf_idx_buf_;     // I32  [kMaxT, 10]
    DeviceBuffer pf_rw_buf_;      // F32  [kMaxT, 10]
    DeviceBuffer logits_dev_;     // F32  [kMaxSpecT, vocab]
    DeviceBuffer argmax_dev_;     // I32  [kMaxSpecT, 1]

    // Pinned host staging buffers
    HostBuffer tok_host_, rows_host_, pos0_host_;
    HostBuffer h_final_host_, logits_host_, argmax_host_, dump_host_;

    std::map<std::string, std::unique_ptr<Recipe>> recipes_;
    bool dump_ = false;
    std::vector<std::vector<uint16_t>> dump_streams_;
    std::vector<uint16_t> dump_h_final_;
    double last_ms_ = 0.0;
    uint64_t mtp_acc_tot_ = 0, mtp_dft_tot_ = 0;
};

}  // namespace g2e
