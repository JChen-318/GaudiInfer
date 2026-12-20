// Native Direct MME + TPC + SRAM DFlash2 speculative drafter for Qwen3.8-Flash-Next (Qwen4Exp).
// Runs all 5 DFlash2 layers (dynamic 2-tap grouped convs + non-causal sliding-window-2048 ring attention + SwiGLU)
// + target lm_head shortlist + top-16 + CandidateSelector edge scoring in ONE DirectPlan (~1.6 ms for 7 draft tokens!).
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/runtime.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace g2e {

class Qwen4Exp;

struct DFlash2TargetView {
    const Device* dev = nullptr;
    const Stream* stream = nullptr;
    const WeightPack* weights = nullptr;
    std::string mme_dir;
    bool fp8_ready = false;
    uint64_t lm_head_f8_q = 0;
    uint64_t lm_head_f8_snat = 0;
    uint64_t isa_row_quant_f8 = 0;
    uint64_t isa_fp8_rescale_bf16 = 0;
    uint64_t isa_fp8_rescale_f32 = 0;
    // Optional pruned draft vocab (0 = disabled / full vocab). Shared with MTP!
    uint32_t dv_vocab = 0;
    uint64_t dv_lm_head_f8_q = 0;
    uint64_t dv_lm_head_f8_snat = 0;
    uint64_t dv_ids_dev = 0;
};

struct Qwen4DFlash2Config {
    uint32_t layers = 5;
    uint32_t hidden = 2560;
    uint32_t intermediate = 7680;
    uint32_t heads = 32;
    uint32_t kv_heads = 8;
    uint32_t head_dim = 128;
    uint32_t vocab = 248320;
    uint32_t sliding_window = 2048;
    uint32_t block_size = 8;
    uint32_t conv_group_size = 16;
    uint32_t conv_kernel_size = 2;
    int32_t mask_token_id = 248077;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    float eps = 1e-6f;
    float rope_theta = 10000.0f;
    std::vector<uint32_t> target_layer_ids = {5, 15, 25, 35, 45};

    static Qwen4DFlash2Config from_pack(const WeightPack& pack);
};

class Qwen4ExpDFlash2 {
public:
    struct DraftOutput {
        std::array<int32_t, 7> draft_tokens{};       // greedy CandidateSelector path (length B-1 = 7)
        std::array<int32_t, 7 * 16> cand_ids{};      // [step][16] sorted top-16 candidate IDs
        std::array<float, 7 * 16> edge_scores{};     // [step][16] combined unary + edge scores
        double ms = 0.0;
    };

    struct Draft16Output {
        std::array<int32_t, 16> tokens{};            // tokens[0] = anchor, topologically ordered tree/chain
        std::array<int32_t, 16> par{};               // par[0] = -1, 0 <= par[t] < t
        std::array<uint32_t, 16> depth{};            // depth[0] = 0, depth[t] = depth[par[t]] + 1
        std::array<int32_t, 16> rank{};              // child coupling rank (0..3) for Eq.11 lossless sampling
        std::array<float, 16 * 16> node_q{};         // [node][16] exact proposal q(x|prev) at each expanded node
        std::array<int32_t, 15 * 16> cands{};        // [slot][16] global vocab candidate IDs (0..s_max-1 valid)
        std::array<int32_t, 16 * 16> node_cands{};   // [node][16] per-node vocab IDs (when per_node_cands==true)
        std::array<int32_t, 16> root_alt_cands{};    // optional independent proposal IDs for root_alt_child (Joint Ensemble)
        std::array<float, 16> root_alt_q{};          // optional independent proposal probs for root_alt_child
        int32_t root_alt_child = -1;                 // if >=0, child node index of root verified with (root_alt_cands, root_alt_q)
        bool per_node_cands = false;                 // true: use node_cands[cur][16]; false: use cands[depth[cur]][16]
        uint32_t s_max = 7;                          // 7 for 1-pass 0Tr-FGCB-Tree, 15 for 2-pass depth-15 tree
        bool has_eq11_q = false;                     // true when built by 0Tr-FGCB-Tree / Eq.11 MTP-Tree / Joint Ensemble
        uint32_t count = 16;                         // 16 for Verify16, or 8 for adaptive Verify8 fallback
        bool is_tree = false;                        // true iff any par[t] != t - 1
        double ms = 0.0;
    };

    Qwen4ExpDFlash2(Qwen4Exp& target, DirectRuntime& rt, const WeightPack& draft_pack, uint32_t max_slots = 1);
    Qwen4ExpDFlash2(const DFlash2TargetView& view, DirectRuntime& rt, const WeightPack& draft_pack, uint32_t max_slots = 1);
    ~Qwen4ExpDFlash2();
    Qwen4ExpDFlash2(const Qwen4ExpDFlash2&) = delete;
    Qwen4ExpDFlash2& operator=(const Qwen4ExpDFlash2&) = delete;

    bool ready() const { return ready_; }
    bool draft16_ready() const { return ready_ && (has_b16_ || has_tree16_); }
    bool tree16_ready() const { return ready_ && has_tree16_; }
    bool draft_2x8_ready() const { return ready_ && has_b16_ && has_tree16_ && fp8_ready_ && mme_.count("v16_lmhead_f8") != 0; }
    const Qwen4DFlash2Config& config() const { return cfg_; }
    std::string summary() const;

    // Multi-slot ring state management (20 MiB K + 20 MiB V = 40 MiB per slot)
    uint32_t add_slot();
    void select_slot(uint32_t slot);
    void reset_slot(uint32_t slot);
    uint32_t ctx_pos(uint32_t slot) const { return slots_[slot].ctx_pos; }
    void set_ctx_pos(uint32_t slot, uint32_t pos) { slots_[slot].ctx_pos = pos; }

    // Prefix cache snapshot support (40 MiB fixed ring per slot)
    uint64_t state_bytes() const;
    void save_state(uint32_t slot, const HostBuffer& dst, uint64_t offset) const;
    void load_state(uint32_t slot, const HostBuffer& src, uint64_t offset, uint32_t ctx_pos);
    void save_state_raw(uint32_t slot, uint8_t* dst) const;
    void load_state_raw(uint32_t slot, const uint8_t* src, uint32_t ctx_pos);

    // Project target hidden taps [T, 12800] BF16 at `taps_dev_addr` (for positions pos0 .. pos0+T-1)
    // into the active slot's sliding-window-2048 ring KV cache across all 5 draft layers.
    void ingest_context(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0);

    // Prepare a lane-2 DirectPlan for single-chunk context ingest (1 <= T <= 16) so callers (commit_verify /
    // commit_verify16) can overlap ingest MME with GDN commit TPC in ONE DirectRuntime::run_waves() submission.
    // Returns nullptr if T==0 || T>16 || !ready_. Caller must call advance_ctx_pos(pos0 + T) after wave runs.
    DirectPlan* prepare_ingest_wave_plan(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0, bool& is_fp8_out,
                                         std::vector<DirectRuntime::PdmaH2D>* h2d_out = nullptr);
    void advance_ctx_pos(uint32_t new_pos) { slots_[active_slot_].ctx_pos = new_pos; }

    // Prepare Lane-2 DirectPlans for ONE fused `ingest + Pass-1 0Tr-FGCB-Tree draft` wave sequence
    // (uploads both ingest and draft control blocks in ONE pdma_h2d_scatter_sync, or appends to h2d_out/d2h_out for run_waves_io).
    // d_plans_out receives {ing_p, embed_p, layer_p[0..4], head_p} (all Lane 2).
    // Caller runs them overlapped with Lane-1 Target commit plans via run_waves()/run_waves_io(), then calls finalize_overlapped_draft16().
    bool prepare_ingest_and_draft16_waves(uint64_t taps_dev_addr, uint32_t acc, uint32_t pos0,
                                          int32_t next_anchor, float temp, const float* rand_u_64,
                                          bool& ing_f8_out, uint32_t& pass1_nodes_out,
                                          std::vector<DirectPlan*>& d_plans_out,
                                          std::vector<DirectRuntime::PdmaH2D>* h2d_out = nullptr,
                                          std::vector<DirectRuntime::PdmaD2H>* d2h_out = nullptr);
    void finalize_overlapped_draft16(uint32_t new_pos, int32_t next_anchor, float temp,
                                     const float* rand_u_64, uint32_t pass1_nodes, Draft16Output& out,
                                     bool d2h_already_done = false);

    // Propose 7 draft tokens starting from `anchor_id` at position `pos` (= current context length).
    void draft(int32_t anchor_id, uint32_t pos, DraftOutput& out);
    // Propose up to 16-node speculative tree/chain starting from `anchor_id` at `pos` (modes: 0=chained 8+8,
    // 1=contextualized B=16 linear, 2=legacy host tree, 3=1-pass 0Tr-FGCB-Tree, 4=2-pass depth-15 0Tr-FGCB-Tree,
    // 5=adaptive 1-pass/2-pass 0Tr-FGCB-Tree). Supports both greedy (temp<=1e-6) and Eq.11 lossless sampling (temp>0).
    void draft16(int32_t anchor_id, uint32_t pos, bool allow_tree, Draft16Output& out,
                 float temp = 0.0f, const float* rand_u_64 = nullptr);
    // Batched 2-slot 1-pass 0Tr-FGCB-Tree draft (2 x 8 rows sharing ONE B=16 5L backbone + ONE v16_lmhead_f8 read!).
    void draft_2x8(uint32_t slotA, int32_t anchorA, uint32_t posA,
                   uint32_t slotB, int32_t anchorB, uint32_t posB,
                   Draft16Output& outA, Draft16Output& outB,
                   float tempA = 0.0f, const float* randA = nullptr,
                   float tempB = 0.0f, const float* randB = nullptr);
    void profile_draft(int32_t anchor_id, uint32_t pos);

    // Optional VeriCompact QSA-guided sparse context retrieval (env: G2E_Q4E_DF2_VC=1).
    void enable_vericompact(uint32_t max_ctx_cap, uint64_t topb_addr, uint64_t sc32_addr = 0, uint32_t max_b32 = 0);
    bool vc_enabled() const { return vc_enabled_; }
    void vc_set_topb_valid(uint32_t slot, bool valid) {
        if (slot < slots_.size()) slots_[slot].vc_topb_valid = valid;
    }

    // Debug helper: download final normalized block hidden [B, 2560] BF16 after draft() for parity checks.
    std::vector<uint16_t> debug_download_hout() const;

private:
    struct SlotState {
        DeviceBuffer ctx_k_ring;  // BF16 [5, KV, 2048, 128]
        DeviceBuffer ctx_v_ring;  // BF16 [5, KV, 2048, 128]
        DeviceBuffer ctx_k_raw;   // Optional VeriCompact unrotated linear K [5, KV, vc_cap, 128]
        DeviceBuffer ctx_v_raw;   // Optional VeriCompact linear V [5, KV, vc_cap, 128]
        uint32_t ctx_pos = 0;
        bool vc_topb_valid = false;
    };

    struct Scratch {
        uint64_t ctx_h = 0, ctx_kv = 0;
        uint64_t h0 = 0, h1 = 0, xn = 0, xc = 0, y = 0;
        uint64_t coeff = 0, qkv = 0, q_out = 0, k_blk = 0, v_blk = 0;
        uint64_t sc_ctx = 0, pr_ctx = 0, o_ctx = 0, o_blk = 0, ao = 0;
        uint64_t gu = 0, act = 0, h_proj = 0;
        uint64_t t16_scr = 0, t16_val = 0, t16_idx = 0;
        uint64_t xq_f8 = 0, xq_sc = 0;
        uint64_t tree_cands = 0, tree_unary = 0, fused_succ = 0, tree_scr = 0;
    };

    // Control block layout in HBM (sized for up to B=16, S_draft=8 + 0Tr-FGCB-Tree S_MAX<=15!)
    static constexpr uint64_t kOffPos0         = 0;
    static constexpr uint64_t kOffCtxLen       = 256;
    static constexpr uint64_t kOffBlkIds       = 512;
    static constexpr uint64_t kOffAnchor       = 768;
    static constexpr uint64_t kOffCsBlk        = 1024;                    // 16 * 4 * 64 * 4 = 16384 B
    static constexpr uint64_t kOffCsCtx        = kOffCsBlk + 16384;       // 64 * 4 * 64 * 4 = 65536 B
    static constexpr uint64_t kOffOutStart     = kOffCsCtx + 65536;
    static constexpr uint64_t kOffCandIds      = kOffOutStart;            // 8 * 16 * 4 = 512 B
    static constexpr uint64_t kOffEdgeSc       = kOffOutStart + 512;      // 8 * 16 * 4 = 512 B
    static constexpr uint64_t kOffDraftToks    = kOffOutStart + 1024;     // 8 * 4 = 32 B -> 256
    static constexpr uint64_t kOffTreeCfg       = kOffOutStart + 1280;      // float[4] x2 (+0=A, +64=B) -> 256 B
    static constexpr uint64_t kOffRandU         = kOffTreeCfg + 256;        // float[64] x2 (+0=A, +256=B) -> 512 B
    static constexpr uint64_t kOffTreeOutStart  = kOffRandU + 512;
    static constexpr uint64_t kOffTreeMeta      = kOffTreeOutStart;         // int32[64] = 256 B (tok,par,dep,rank)
    static constexpr uint64_t kOffTreeQ         = kOffTreeOutStart + 256;   // float[16*16] = 1024 B
    static constexpr uint64_t kOffTreeCands     = kOffTreeOutStart + 1280;  // int32[15*16] = 960 B -> 1024 B
    static constexpr uint64_t kOffTreeOutStartB = kOffTreeOutStart + 2304;  // Slot B tree outputs (2304 B)
    static constexpr uint64_t kOffTreeMetaB     = kOffTreeOutStartB;
    static constexpr uint64_t kOffTreeQB        = kOffTreeOutStartB + 256;
    static constexpr uint64_t kOffTreeCandsB    = kOffTreeOutStartB + 1280;
    static constexpr uint64_t kCtrlBytes        = kOffTreeOutStartB + 2304;

    void fill_rope_128(uint32_t pos0, uint32_t count, float* dst) const;
    uint32_t ctx_bucket(uint32_t valid_ctx) const;
    DirectPlan& get_ingest_plan(uint32_t slot, uint32_t T);
    const std::vector<std::unique_ptr<DirectPlan>>& get_ingest_2048_plans(uint32_t slot, uint64_t taps_addr);
    DirectPlan& get_draft_embed_plan(uint32_t B = 8);
    DirectPlan& get_draft_layer_plan(uint32_t slot, uint32_t L, uint32_t S_ctx, uint32_t B = 8);
    DirectPlan& get_draft_head_plan(uint32_t B = 8, uint32_t S_draft = 7, uint32_t row_off = 1);
    DirectPlan& get_draft_tree_head_plan(uint32_t B, uint32_t S_draft, uint32_t row_off,
                                         uint32_t depth_off, uint32_t s_tot,
                                         bool run_tree, bool also_select, uint32_t n_nodes = 16u);
    DirectPlan& get_draft_2x8_layer_plan(uint32_t L, uint32_t slotA, uint32_t S_ctxA, uint32_t slotB, uint32_t S_ctxB);
    DirectPlan& get_draft_2x8_head_plan();
    void run_draft_pass(uint32_t B, uint32_t S_draft, uint32_t row_off,
                        const int32_t* blk_ids, int32_t sel_anchor, uint32_t pos0,
                        int32_t* cand_ids_out, float* edge_sc_out, int32_t* draft_toks_out);
    void run_tree_pass(uint32_t B, uint32_t S_draft, uint32_t row_off,
                       uint32_t depth_off, uint32_t s_tot,
                       bool run_tree, bool also_select,
                       const int32_t* blk_ids, int32_t sel_anchor, uint32_t pos0,
                       const float tree_cfg[4], const float* rand_u_64,
                       int32_t* draft_toks_out, Draft16Output* tree_out, uint32_t n_nodes = 16u);

    DFlash2TargetView view_;
    DirectRuntime& rt_;
    const WeightPack& w_;
    Qwen4DFlash2Config cfg_;
    bool ready_ = false;
    bool has_b16_ = false;
    bool has_tree16_ = false;
    bool sram_scratch_ = false;
    uint32_t active_slot_ = 0;
    uint64_t rng_state_ = 0x9e3779b97f4a7c15ull;

    std::vector<float> inv_freq_;  // [64] for full head_dim=128 RoPE
    std::vector<double> cos_step_, sin_step_;  // [64] recurrence step cos/sin(inv_freq)
    std::map<std::string, uint64_t> isa_;
    std::map<std::string, MmeTemplate> mme_;

    Scratch s_{};
    DeviceBuffer scratch_hbm_;
    DeviceBuffer ctx512_hbm_;   // optional HBM scratch for fast T=512/2048 prefill ingest
    uint64_t ctx512_h_ = 0, ctx512_kv_ = 0, ctx512_cs_ = 0, ctx2048_pos_ = 0;
    uint64_t ctx512_xq_ = 0, ctx512_xsc_ = 0;
    std::vector<float> cs512_host_;
    bool has_ingest_512_ = false;

    // On-device FP8 dense weight bank for DFlash2 (~489 MiB weights + ~1.3 MiB scales, built in ~3 ms)
    struct Fp8Weight { uint64_t q_off = 0, snat_off = 0, sint_off = 0; uint32_t N = 0, K = 0, N_pad = 0; };
    void init_fp8();
    uint64_t fp8_q(const std::string& nm) const { return fp8_w_q_.address() + fp8_w_.at(nm).q_off; }
    uint64_t fp8_sint(const std::string& nm) const { return fp8_w_sint_.address() + fp8_w_.at(nm).sint_off; }
    bool fp8_ready_ = false;
    bool fp8_layer_fused_ = false;
    bool fp8_ingest_fused_ = false;
    std::map<std::string, Fp8Weight> fp8_w_;
    DeviceBuffer fp8_w_q_;
    DeviceBuffer fp8_w_snat_;
    DeviceBuffer fp8_w_sint_;
    DeviceBuffer k_norms_all_;  // BF16 [5, 128]
    DeviceBuffer logits_dev_;   // F32 [7, vocab]
    DeviceBuffer ctrl_dev_;     // HBM control + output block
    std::vector<uint8_t> ctrl_host_;
    std::vector<SlotState> slots_;

    // Cached plans (slot-independent via patch_addr -> zero per-slot hbm_shared multiplication!):
    //   ingest: T in {1, 8, 64, 512}; tags: 1=taps, 2=ctx_k_ring, 3=ctx_v_ring
    std::map<uint32_t, std::unique_ptr<DirectPlan>> ingest_plans_;
    //   fast 4x512 chained ingest for T=512/1024/2048; tags: 2=ctx_k_ring, 3=ctx_v_ring
    std::map<uint64_t, std::vector<std::unique_ptr<DirectPlan>>> ingest_2048_plans_;
    std::map<uint32_t, std::unique_ptr<DirectPlan>> draft_embed_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> draft_head_plans_;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, bool, bool, uint32_t>, std::unique_ptr<DirectPlan>> draft_tree_head_plans_;
    //   draft layer: (B, L, S_ctx, layer_fp8) with B in {8, 16}, S_ctx in {128..2048}; tags 0..7=k_ring, 8..15=v_ring
    std::map<std::tuple<uint32_t, uint32_t, uint32_t, bool>, std::unique_ptr<DirectPlan>> draft_layer_plans_;
    //   batched 2x8 draft layer: (L, S_ctxA, S_ctxB); tags 0..15=slotA k/v, 16..31=slotB k/v
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, std::unique_ptr<DirectPlan>> draft_2x8_layer_plans_;
    std::unique_ptr<DirectPlan> draft_2x8_head_plan_;

    // VeriCompact state (QSA-guided sparse block retrieval + compact Re-RoPE)
    bool vc_enabled_ = false;
    uint32_t vc_cap_ = 0;
    uint32_t vc_mode_ = 0;   // 0=pure QSA-2048, 1=hybrid QSA-topb, 2=3-layer softmax+exact Top-K (paper VeriCompact!)
    uint32_t vc_sink_ = 64;
    uint32_t vc_dist_ = 1024;
    uint32_t vc_local_ = 960;
    uint64_t vc_topb_addr_ = 0;
    uint64_t vc_sc32_addr_ = 0;
    uint32_t vc_max_b32_ = 0;
    float vc_sm_scale_ = 1.0f;
    DeviceBuffer vc_cs_compact_;  // F32 [64, 4, 2048]
    DeviceBuffer vc_sel_pos_;     // I32 [2048]
    DeviceBuffer vc_scr_;         // I32 [64] (256B line for dual-sentinel VRF->SRF handoff)
    std::unique_ptr<DirectPlan> vc_plan_;
    std::unique_ptr<DirectPlan> vc_plan3_;
    uint32_t vc_prepare_ring();
};

}  // namespace g2e
