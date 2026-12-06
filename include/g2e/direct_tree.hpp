// Direct Gaudi2 MME + 24-TPC + 48 MiB SRAM execution for DSpeed arbitrary-tree verification & commit (B=1, R in {16,24,32}).
#pragma once

#include "g2e/direct_gdn.hpp"
#include "g2e/direct_mme.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace g2e {

// Persistent SRAM slots for K_tree / V_tree inside the 1.5 MiB Q zone (Q uses 384 KiB at 0x2c0000..0x320000).
constexpr uint64_t kDirectSramKTreeOff = kDirectSramQOff + 0x80000ull;  // [256, 32, 4] BF16/F8 (<= 64 KiB)
constexpr uint64_t kDirectSramVTreeOff = kDirectSramQOff + 0xa0000ull;  // [256, 32, 4] BF16/F8 (<= 64 KiB)

// Loaded R-specific (R in {16, 24, 32}) MME templates + TPC ISAs shared across all DirectTree* plans in a process.
struct DirectTreeAssets {
    uint32_t R = 32;
    // GDN + MLP + Apre (R in {16, 24, 32}, 2T = 2*R)
    MmeTemplate qkv, z, ba, gram, bwr, out, guh, dn, attn_qkv;
    // Attention context FlashDecoding (RHead = 6 * R, D = 256)
    MmeTemplate qk_bf16_256, pv_bf16_256;
    MmeTemplate qk_bf16_512, pv_bf16_512;
    MmeTemplate qk_bf16_1024, pv_bf16_1024;
    MmeTemplate qk_bf16_2048, pv_bf16_2048;
    MmeTemplate qk_bf16_4096, pv_bf16_4096;
    MmeTemplate qk_f8_256, pv_f8_256;
    MmeTemplate qk_f8_512, pv_f8_512;
    MmeTemplate qk_f8_1024, pv_f8_1024;
    MmeTemplate qk_f8_2048, pv_f8_2048;
    MmeTemplate qk_f8_4096, pv_f8_4096;
    // Attention R-node tree self-attention BGEMMs (B=4 KV heads, M=6*R, D=256, N=R)
    MmeTemplate qk_bf16_tree, pv_bf16_tree;
    MmeTemplate qk_f8_tree, pv_f8_tree;
    // Optional Direct Chained Greedy LM Head (R, H=5120, V=248320)
    bool has_lm_head_f8 = false;
    MmeTemplate lm_head_f8;

    // TPC ELFs
    uint64_t isa_embed_nq = 0;
    uint64_t isa_anq_dual = 0;
    uint64_t isa_anq = 0;
    uint64_t isa_finalize = 0;
    uint64_t isa_tree_prep = 0;
    uint64_t isa_ba_siluz = 0;
    uint64_t isa_tree_wyod = 0;
    uint64_t isa_norm_mq = 0;
    uint64_t isa_dq_silu = 0;
    uint64_t isa_dq_mq = 0;
    uint64_t isa_sig_mq = 0;
    uint64_t isa_apre_prep_bf16 = 0;
    uint64_t isa_apre_prep_f8 = 0;
    uint64_t isa_tile_step_bf16 = 0;
    uint64_t isa_tile_step_f8 = 0;
    uint64_t isa_tree_state_commit = 0;
    uint64_t isa_conv_commit = 0;
    uint64_t isa_tree_kv_commit_bf16 = 0;
    uint64_t isa_tree_kv_commit_f8 = 0;
    uint64_t isa_topk8_part_f8s = 0;
    uint64_t isa_rerank8_bf16 = 0;

    static DirectTreeAssets load(DirectRuntime& rt, const std::string& desc_dir, const std::string& tpc_obj_dir,
                                 uint32_t R = 32);
};

// Dynamic per-call HBM pointers for a DirectTreeGdnBlock (optional apost + NL GDN layers + optional tree apre).
struct DirectTreeGdnRunArgs {
    uint64_t embed_ids = 0;    // Span-0 direct embed gather: I32 [32] (ids_ + 0)
    uint64_t embed_table = 0;  // Span-0 direct embed gather: BF16 [H, V]
    uint32_t embed_vocab = 0;
    uint64_t meta = 0;         // I32 [32, 7] HBM (tree_ctl_ + kTreeMetaOff)
    uint64_t res_in = 0;
    uint64_t delta_in = 0;
    uint64_t gate_in = 0;      // persistent SRAM gate_in (when apost != nullptr)
    uint64_t att_in = 0;       // persistent SRAM att_in (when apost != nullptr)
    uint64_t resid_in = 0;     // persistent SRAM resid_in (when apost != nullptr)
    uint64_t res_out = 0;      // final span HBM res_out
    uint64_t delta_out = 0;    // final span HBM delta_out
    // Per GDN layer j in [0..NL-1]:
    std::vector<uint64_t> conv_in;  // BF16 [10240, 3]
    std::vector<uint64_t> ssm_in;   // F32  [128, 384, 16]
    std::vector<uint64_t> st_x;     // F32  [128, 64, 16]
    std::vector<uint64_t> st_ds;    // F32  [128, 48, 32]
    std::vector<uint64_t> st_g;     // F32  [48, 32]
    std::vector<uint64_t> st_seq;   // BF16 [10240, 35]
    // Optional DirectTreeApre HBM stash destinations (read-only on k_cache_/v_cache_!):
    uint64_t apre_k_hbm = 0;        // [256, 32, 4] (BF16 or F8) in tree_kv_
    uint64_t apre_v_hbm = 0;        // [256, 32, 4] (BF16 or F8) in tree_kv_
};

// Prepared Direct MME+TPC+SRAM plan for optional apost + NL GDN layers (Tree-WY) + optional tree apre (B=1, T=32, R=32).
class DirectTreeGdnBlock {
public:
    DirectTreeGdnBlock(DirectRuntime& rt, const DirectTreeAssets& assets, uint64_t ones_f32_addr,
                       const std::vector<DirectGdnLayerWeights>& layers,
                       const DirectTreeGdnRunArgs& init_args,
                       uint32_t tpc_cmd = 0xa,
                       const DirectApostLayerWeights* apost = nullptr,
                       const DirectApreLayerWeights* apre = nullptr,
                       uint64_t sram_offset = kDirectSramWorkOff);
    ~DirectTreeGdnBlock();

    void update_args(const DirectTreeGdnRunArgs& args);
    double run();

    DirectPlan* plan() { return plan_.get(); }
    uint64_t sram_used_bytes() const { return sram_used_; }

private:
    uint32_t nl_ = 0;
    bool has_apost_ = false;
    bool has_apre_ = false;
    uint64_t sram_used_ = 0;
    std::unique_ptr<DirectPlan> plan_;
    DirectTreeGdnRunArgs cur_{};
};

// Dynamic per-call arguments for DirectTreeAttnCore (B=1, T=32, RHead=192, KV=4, D=256).
struct DirectTreeAttnRunArgs {
    uint64_t q_in = 0;       // persistent SRAM [256, 192, 4] (BF16 or F8)
    uint64_t k_tree = 0;     // persistent SRAM [256, 32, 4]  (BF16 or F8)
    uint64_t v_tree = 0;     // persistent SRAM [256, 32, 4]  (BF16 or F8)
    uint64_t att_out = 0;    // persistent SRAM [6144, 32]    BF16
    uint64_t last_ctx = 0;   // HBM I32 [1] = pos - 1 (tree_ctl_ + kTreeLastOff)
    uint64_t anc_mask = 0;   // HBM F32 [32, 32]      (tree_ctl_ + kTreeMaskOff)
    std::array<uint64_t, 4> k_cache{};  // [kv_head] base addr of [cap, 256] (BF16 or F8)
    std::array<uint64_t, 4> v_cache{};  // [kv_head] base addr of [cap, 256] (BF16 or F8)
};

// Prepared Direct MME+TPC+SRAM FlashDecoding plan for B=1 T=32 arbitrary-tree attention.
// Handles ctx_rows == 0 (tree self-attention only) AND any ctx_rows multiple of 256 up to 262144+.
class DirectTreeAttnCore {
public:
    DirectTreeAttnCore(DirectRuntime& rt, const DirectTreeAssets& assets, bool kv8, uint32_t ctx_rows,
                       const DirectTreeAttnRunArgs& init_args,
                       uint64_t sram_offset = kDirectSramWorkOff, uint32_t tpc_cmd = 0xa);
    ~DirectTreeAttnCore();

    void update_args(const DirectTreeAttnRunArgs& args);
    double run();
    void collect_plans(std::vector<DirectPlan*>& out) const;

    uint64_t sram_used_bytes() const { return sram_used_; }
    uint32_t ctx_rows() const { return ctx_rows_; }
    uint32_t total_tiles() const { return total_tiles_; }

private:
    struct TileDesc {
        uint32_t col_start = 0;
        uint32_t width = 0;  // 256, 512, 1024, 2048, 4096, or 32 (tree)
        bool is_tree = false;
        bool is_first = false;
        bool is_last = false;
        uint32_t plan_idx = 0;
    };

    uint32_t R_ = 32;
    bool kv8_ = false;
    uint32_t ctx_rows_ = 0;
    uint64_t sram_used_ = 0;
    uint32_t total_tiles_ = 0;
    std::vector<TileDesc> tiles_;
    std::vector<std::unique_ptr<DirectPlan>> plans_;
    DirectTreeAttnRunArgs cur_{};
};

// Dynamic HBM pointers for 1-launch in-place Direct SCAL arbitrary-tree commit (GDN + Conv + all NA Attention KV layers).
struct DirectTreeCommitArgs {
    uint64_t ssm = 0;       // IN-PLACE F32 [NG*48, 128, 128]
    uint64_t conv_out = 0;  // IN-PLACE BF16 [NG, 3, 10240]
    uint64_t x = 0;         // F32  [NG, 16, 64, 128]
    uint64_t ds = 0;        // F32  [NG, 32, 48, 128]
    uint64_t g = 0;         // F32  [NG, 32, 48]
    uint64_t seq = 0;       // BF16 [NG, 35, 10240]
    uint64_t acc_path = 0;  // I32  [34] (acc_path[0]=m, acc_path[1..m]=nodes, acc_path[33]=pos)
    uint64_t conv_rows = 0; // I32  [3]
    // Per attention layer s in [0..NA-1]:
    std::vector<uint64_t> k_tree;                  // [256, 32, 4] (BF16 or F8) in tree_kv_
    std::vector<uint64_t> v_tree;                  // [256, 32, 4] (BF16 or F8) in tree_kv_
    std::vector<std::array<uint64_t, 4>> k_cache;  // [s][h] base addr of [cap, 256]
    std::vector<std::array<uint64_t, 4>> v_cache;  // [s][h] base addr of [cap, 256]
};

class DirectTreeCommit {
public:
    DirectTreeCommit(DirectRuntime& rt, const DirectTreeAssets& assets, uint32_t ng, uint32_t na, bool kv8,
                     const DirectTreeCommitArgs& init_args, uint32_t tpc_cmd = 0xa);
    ~DirectTreeCommit();

    void update_args(const DirectTreeCommitArgs& args);
    DirectPlan* plan() { return plan_.get(); }
    double run();

private:
    uint32_t ng_ = 0;
    uint32_t na_ = 0;
    std::unique_ptr<DirectPlan> plan_;
    DirectTreeCommitArgs cur_{};
};

// Chained Direct LM Head for greedy tree verification (R=32):
// final_anq -> MME(lm_head_f8) -> 1-pass Top-2/lane (SRAM) -> exact Top-8 BF16 rerank -> argmax [64, 32] I32.
class DirectTreeHeadGreedy {
public:
    DirectTreeHeadGreedy(DirectRuntime& rt, const DirectTreeAssets& assets, uint64_t ones_f32_addr,
                         uint64_t res_in, uint64_t delta_in, uint64_t final_norm1p,
                         uint64_t lm8_addr, uint64_t lm8s_addr, uint64_t lm_bf16_addr,
                         uint64_t logits_hbm, uint64_t argmax_out_hbm, uint32_t vocab,
                         uint64_t sram_offset = kDirectSramWorkOff, uint32_t tpc_cmd = 0xa);
    ~DirectTreeHeadGreedy();

    DirectPlan* plan() { return plan_.get(); }
    double run();

private:
    std::unique_ptr<DirectPlan> plan_;
};

}  // namespace g2e
