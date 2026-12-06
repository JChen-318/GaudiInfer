#include "g2e/direct_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace g2e {

namespace {

constexpr uint32_t kH = 5120;
constexpr uint32_t kF = 17408;
constexpr uint32_t kHK = 16;
constexpr uint32_t kHV = 48;
constexpr uint32_t kDK = 128;
constexpr uint32_t kDV = 128;
constexpr uint32_t kC = 2 * kHK * kDK + kHV * kDV;  // 10240
constexpr uint32_t kZ = kHV * kDV;                  // 6144
constexpr uint32_t kKV = 4;
constexpr uint32_t kG = 6;
constexpr uint32_t kD = 256;
constexpr uint32_t kNHD = kKV * kG * kD;     // 6144
constexpr uint32_t kTpcs = 24;
constexpr uint32_t kMaxTilesPerPlan = 32;
constexpr float kEps = 1e-6f;

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }
uint32_t f32_bits(float v) { uint32_t u = 0; std::memcpy(&u, &v, 4); return u; }

enum GdnPatchTags : int {
    kTagResIn = 1,
    kTagDeltaIn = 2,
    kTagResOut = 3,
    kTagDeltaOut = 4,
    kTagGateIn = 5,
    kTagAttIn = 6,
    kTagResidIn = 7,
    kTagMeta = 8,
    kTagApreKHbm = 9,
    kTagApreVHbm = 10,
};
int tag_conv_in(uint32_t j) { return 100 + int(j) * 16 + 0; }
int tag_ssm_in(uint32_t j) { return 100 + int(j) * 16 + 1; }
int tag_st_x(uint32_t j) { return 100 + int(j) * 16 + 2; }
int tag_st_ds(uint32_t j) { return 100 + int(j) * 16 + 3; }
int tag_st_g(uint32_t j) { return 100 + int(j) * 16 + 4; }
int tag_st_seq(uint32_t j) { return 100 + int(j) * 16 + 5; }

int tag_attn_k(uint32_t tidx, uint32_t h) { return 1000 + int(tidx) * 16 + int(h); }
int tag_attn_v(uint32_t tidx, uint32_t h) { return 1000 + int(tidx) * 16 + 4 + int(h); }

enum CommitPatchTags : int {
    kCTagSsm = 1,
    kCTagConvOut = 2,
    kCTagX = 3,
    kCTagDs = 4,
    kCTagG = 5,
    kCTagSeq = 6,
    kCTagAccPath = 7,
    kCTagConvRows = 8,
};
int ctag_ktree(uint32_t s) { return 100 + int(s) * 16 + 0; }
int ctag_vtree(uint32_t s) { return 100 + int(s) * 16 + 1; }
int ctag_kc(uint32_t s, uint32_t h) { return 100 + int(s) * 16 + 2 + int(h); }
int ctag_vc(uint32_t s, uint32_t h) { return 100 + int(s) * 16 + 6 + int(h); }

}  // namespace

DirectTreeAssets DirectTreeAssets::load(DirectRuntime& rt, const std::string& desc_dir, const std::string& tpc_obj_dir,
                                        uint32_t R) {
    if (R != 16 && R != 24 && R != 32)
        throw std::invalid_argument("direct_tree: R must be 16, 24, or 32");
    namespace fs = std::filesystem;
    auto load_sub = [&](const std::string& sub) -> MmeTemplate {
        const std::string p = desc_dir + "/" + sub;
        const std::string dbg = p + "/mme_debug";
        return fs::is_directory(dbg) ? MmeTemplate::load_dir(dbg) : MmeTemplate::load_dir(p);
    };
    const std::string rtag = "_R" + std::to_string(R);
    const std::string ttag = "_tree" + std::to_string(R);

    DirectTreeAssets a;
    a.R = R;
    a.qkv = load_sub("qkv" + rtag);
    a.z = load_sub("z" + rtag);
    a.ba = load_sub("ba" + rtag);
    a.gram = load_sub("gram" + rtag);
    a.bwr = load_sub("bwr" + rtag);
    a.out = load_sub("out" + rtag);
    a.guh = load_sub("guh" + rtag);
    a.dn = load_sub("dn" + rtag);
    a.attn_qkv = load_sub("attn_qkv" + rtag);

    a.qk_bf16_256 = load_sub("attn_qk_bf16_256");
    a.pv_bf16_256 = load_sub("attn_pv_bf16_256");
    a.qk_bf16_512 = load_sub("attn_qk_bf16_512");
    a.pv_bf16_512 = load_sub("attn_pv_bf16_512");
    a.qk_bf16_1024 = load_sub("attn_qk_bf16_1024");
    a.pv_bf16_1024 = load_sub("attn_pv_bf16_1024");
    a.qk_bf16_2048 = load_sub("attn_qk_bf16_2048");
    a.pv_bf16_2048 = load_sub("attn_pv_bf16_2048");
    a.qk_bf16_4096 = load_sub("attn_qk_bf16_4096");
    a.pv_bf16_4096 = load_sub("attn_pv_bf16_4096");

    a.qk_f8_256 = load_sub("attn_qk_f8_256");
    a.pv_f8_256 = load_sub("attn_pv_f8_256");
    a.qk_f8_512 = load_sub("attn_qk_f8_512");
    a.pv_f8_512 = load_sub("attn_pv_f8_512");
    a.qk_f8_1024 = load_sub("attn_qk_f8_1024");
    a.pv_f8_1024 = load_sub("attn_pv_f8_1024");
    a.qk_f8_2048 = load_sub("attn_qk_f8_2048");
    a.pv_f8_2048 = load_sub("attn_pv_f8_2048");
    a.qk_f8_4096 = load_sub("attn_qk_f8_4096");
    a.pv_f8_4096 = load_sub("attn_pv_f8_4096");

    a.qk_bf16_tree = load_sub("attn_qk_bf16" + ttag);
    a.pv_bf16_tree = load_sub("attn_pv_bf16" + ttag);
    a.qk_f8_tree = load_sub("attn_qk_f8" + ttag);
    a.pv_f8_tree = load_sub("attn_pv_f8" + ttag);

    a.isa_embed_nq = rt.load_tpc_elf(tpc_obj_dir + "/direct_embed_norm_quant_bf16_gaudi2.o");
    a.isa_anq_dual = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_add_rmsnorm_quant_dual_bf16_gaudi2.o");
    a.isa_anq = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_add_rmsnorm_quant_bf16_gaudi2.o");
    a.isa_finalize = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_finalize_bf16_gaudi2.o");
    a.isa_tree_prep = rt.load_tpc_elf(tpc_obj_dir + "/direct_gdn_dq_tree_prep_bf16_gaudi2.o");
    a.isa_ba_siluz = rt.load_tpc_elf(tpc_obj_dir + "/direct_gdn_ba_siluz_bf16_gaudi2.o");
    a.isa_tree_wyod = rt.load_tpc_elf(tpc_obj_dir + "/gdn_tree_wyod_f32_gaudi2.o");
    a.isa_norm_mq = rt.load_tpc_elf(tpc_obj_dir + "/direct_gdn_norm_mul_quant_bf16_gaudi2.o");
    a.isa_dq_silu = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_silu_bf16_gaudi2.o");
    a.isa_dq_mq = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_mul_quant_bf16_gaudi2.o");
    a.isa_sig_mq = rt.load_tpc_elf(tpc_obj_dir + "/direct_sigmoid_mul_quant_bf16_gaudi2.o");
    a.isa_apre_prep_bf16 = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_tree_attn_qkv_prep_bf16_gaudi2.o");
    a.isa_apre_prep_f8 = rt.load_tpc_elf(tpc_obj_dir + "/direct_dq_tree_attn_qkv_prep_f8_gaudi2.o");
    a.isa_tile_step_bf16 = rt.load_tpc_elf(tpc_obj_dir + "/direct_tree_attn_tile_step_bf16_gaudi2.o");
    a.isa_tile_step_f8 = rt.load_tpc_elf(tpc_obj_dir + "/direct_tree_attn_tile_step_f8_gaudi2.o");
    a.isa_tree_state_commit = rt.load_tpc_elf(tpc_obj_dir + "/gdn_tree_commit_f32_gaudi2.o");
    a.isa_conv_commit = rt.load_tpc_elf(tpc_obj_dir + "/direct_conv_commit_bf16_gaudi2.o");
    a.isa_tree_kv_commit_bf16 = rt.load_tpc_elf(tpc_obj_dir + "/direct_tree_kv_commit_bf16_gaudi2.o");
    a.isa_tree_kv_commit_f8 = rt.load_tpc_elf(tpc_obj_dir + "/direct_tree_kv_commit_f8_gaudi2.o");

    if (fs::exists(desc_dir + "/lm_head_f8" + rtag) &&
        fs::exists(tpc_obj_dir + "/q35_topk8_part_f8s_gaudi2.o") &&
        fs::exists(tpc_obj_dir + "/q35_rerank8_bf16_gaudi2.o")) {
        a.lm_head_f8 = load_sub("lm_head_f8" + rtag);
        a.isa_topk8_part_f8s = rt.load_tpc_elf(tpc_obj_dir + "/q35_topk8_part_f8s_gaudi2.o");
        a.isa_rerank8_bf16 = rt.load_tpc_elf(tpc_obj_dir + "/q35_rerank8_bf16_gaudi2.o");
        a.has_lm_head_f8 = true;
    }
    return a;
}

DirectTreeGdnBlock::DirectTreeGdnBlock(DirectRuntime& rt, const DirectTreeAssets& assets, uint64_t ones_f32_addr,
                                       const std::vector<DirectGdnLayerWeights>& layers,
                                       const DirectTreeGdnRunArgs& init_args,
                                       uint32_t tpc_cmd,
                                       const DirectApostLayerWeights* apost,
                                       const DirectApreLayerWeights* apre,
                                       uint64_t sram_offset)
    : nl_(uint32_t(layers.size())), has_apost_(apost != nullptr), has_apre_(apre != nullptr),
      plan_(std::make_unique<DirectPlan>(rt, 0)), cur_(init_args) {
    if (nl_ == 0 && !has_apost_) throw std::invalid_argument("direct_tree: empty block");
    if (init_args.conv_in.size() != nl_ || init_args.ssm_in.size() != nl_ ||
        init_args.st_x.size() != nl_ || init_args.st_ds.size() != nl_ ||
        init_args.st_g.size() != nl_ || init_args.st_seq.size() != nl_)
        throw std::invalid_argument("direct_tree: init_args layer count mismatch");

    const uint32_t kT = assets.R;
    const uint32_t kR = assets.R;
    const uint32_t kRHead = kG * kT;
    const uint32_t sig_r = std::min(kTpcs, kR);

    // ---- Working SRAM arena (starts at sram_base + sram_offset = 6 MiB; peak ~12.5 MiB total) ----
    uint64_t sp = align256(rt.sram_base() + sram_offset);
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        const uint64_t addr = sp;
        sp = align256(sp + bytes);
        return addr;
    };

    const uint64_t s_res0 = alloc(uint64_t(kR) * kH * 2);
    const uint64_t s_res1 = alloc(uint64_t(kR) * kH * 2);
    const uint64_t s_xnorm = alloc(uint64_t(kR) * kH * 2);
    const uint64_t s_x8 = alloc(uint64_t(kR) * kH);
    const uint64_t s_xs = alloc(uint64_t(kR) * 4);
    const uint64_t scratch_base = sp;

    // Phase A (GDN Tree-WY mixer / apost o_proj)
    const uint64_t s_qkv = alloc(uint64_t(kR) * kC * 2);
    const uint64_t s_z = alloc(uint64_t(kR) * kZ * 2);
    const uint64_t s_ba = alloc(uint64_t(kR) * (2 * kHV) * 4);
    const uint64_t s_g = alloc(uint64_t(kR) * kHV * 4);
    const uint64_t s_beta = alloc(uint64_t(kR) * kHV * 4);
    const uint64_t s_X = alloc(uint64_t(kHK) * (2 * kT) * kDK * 4);
    const uint64_t s_V = alloc(uint64_t(kT) * kZ * 4);
    const uint64_t s_gram = alloc(uint64_t(kHK) * (2 * kT) * (2 * kT) * 4);
    const uint64_t s_rmat = alloc(uint64_t(kHK) * (2 * kT) * (3 * kDV) * 4);
    const uint64_t s_core = alloc(uint64_t(kR) * kHV * kDV * 4);
    const uint64_t s_o8 = alloc(uint64_t(kR) * kZ);
    const uint64_t s_os = alloc(uint64_t(kR) * 4);
    const uint64_t s_out = alloc(uint64_t(kR) * kH * 2);
    const uint64_t peak_a = sp;

    // Phase B (MLP)
    sp = scratch_base;
    const uint64_t s_gate = alloc(uint64_t(kR) * kF * 2);
    const uint64_t s_up = alloc(uint64_t(kR) * kF * 2);
    const uint64_t s_m8 = alloc(uint64_t(kR) * kF);
    const uint64_t s_ms = alloc(uint64_t(kR) * 4);
    const uint64_t s_dn = alloc(uint64_t(kR) * kH * 2);
    const uint64_t peak_b = sp;

    // Phase C (optional Tree DirectApre)
    sp = scratch_base;
    const uint64_t s_attn_qkv = alloc(uint64_t(kR) * 14336ull * 2ull);
    const uint64_t peak_c = sp;

    sram_used_ = std::max({peak_a, peak_b, peak_c}) - rt.sram_base();
    if (sram_used_ > rt.sram_usable())
        throw std::runtime_error("direct_tree: SRAM overflow");

    const uint32_t anq_srfs[4] = {f32_bits(kEps), f32_bits(1.0f / float(kH)), f32_bits(1.0f / 240.0f), 0};
    const uint32_t eps_srf[1] = {f32_bits(kEps)};

    // Private SOB counters: 0 = MME-A/join, 1 = MME-B/join, 2 = TPC
    uint32_t s0 = 0, s1 = 0, s2 = 0;

    auto emit_mlp_and_transition = [&](uint64_t gate_w, uint64_t up_w, uint64_t gate_s_int, uint64_t up_s_int,
                                       uint64_t dn_w, uint64_t dn_s_int, uint64_t feat_out,
                                       bool is_final, uint64_t next_in_norm1p, uint64_t next_res_dst) {
        plan_->add_mme(assets.guh, s_x8, gate_w, s_gate, 0, 2, s2, 0);
        s0 += assets.guh.signal_count;

        plan_->add_mme(assets.guh, s_x8, up_w, s_up, 0, -1, 0, 1);
        s1 += assets.guh.signal_count;

        {
            const DirectTpcTensor t[3] = {
                {s_gate, DType::BF16, 2, {kF, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {gate_s_int, DType::F32, 1, {kF, 1, 1, 1, 1}},
            };
            const uint32_t silu_items = 3u * kR;  // 96 = exact 4 items/TPC on 24 TPCs!
            plan_->add_tpc_grid(assets.isa_dq_silu, t, {}, {silu_items, 1, 1, 1, 1}, 0, kTpcs, 0, s0, 1, tpc_cmd);
            s1 += std::min(kTpcs, silu_items);
        }

        {
            const DirectTpcTensor t[6] = {
                {s_gate, DType::BF16, 2, {kF, kR, 1, 1, 1}},
                {s_up, DType::BF16, 2, {kF, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {up_s_int, DType::F32, 1, {kF, 1, 1, 1, 1}},
                {s_m8, DType::F8, 2, {kF, kR, 1, 1, 1}},
                {s_ms, DType::F32, 2, {1, kR, 1, 1, 1}},
            };
            plan_->add_tpc(assets.isa_dq_mq, t, {}, kR, kTpcs, 1, s1, 2, tpc_cmd);
            s2 += sig_r;
        }

        plan_->add_mme(assets.dn, s_m8, dn_w, s_dn, 0, 2, s2, 0);
        s0 += assets.dn.signal_count;

        if (!is_final) {
            const uint32_t srfs[4] = {anq_srfs[0], anq_srfs[1], anq_srfs[2], feat_out ? 1u : 0u};
            const DirectTpcTensor t[10] = {
                {s_dn, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {s_ms, DType::F32, 2, {1, kR, 1, 1, 1}},
                {dn_s_int, DType::F32, 1, {kH, 1, 1, 1, 1}},
                {s_res1, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {next_in_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
                {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {next_res_dst, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {s_xnorm, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {feat_out ? feat_out : next_res_dst, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            };
            plan_->add_tpc(assets.isa_anq_dual, t, srfs, kR, kTpcs, 0, s0, 2, tpc_cmd);
            s2 += sig_r;
        } else {
            const uint32_t srfs[1] = {feat_out ? 1u : 0u};
            const DirectTpcTensor t[7] = {
                {s_dn, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {s_ms, DType::F32, 2, {1, kR, 1, 1, 1}},
                {dn_s_int, DType::F32, 1, {kH, 1, 1, 1, 1}},
                {s_res1, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {init_args.res_out, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {init_args.delta_out, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {feat_out ? feat_out : init_args.res_out, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            };
            const int tags[7] = {-1, -1, -1, -1, kTagResOut, kTagDeltaOut, -1};
            plan_->add_tpc(assets.isa_finalize, t, srfs, kR, kTpcs, 0, s0, -1, tpc_cmd, tags);
        }
    };

    if (has_apost_) {
        {
            const DirectTpcTensor t[4] = {
                {init_args.gate_in, DType::BF16, 2, {kZ, kR, 1, 1, 1}},
                {init_args.att_in, DType::BF16, 2, {kZ, kR, 1, 1, 1}},
                {s_o8, DType::F8, 2, {kZ, kR, 1, 1, 1}},
                {s_os, DType::F32, 2, {1, kR, 1, 1, 1}},
            };
            const int tags[4] = {kTagGateIn, kTagAttIn, -1, -1};
            plan_->add_tpc(assets.isa_sig_mq, t, {}, kR, kTpcs, -1, 0, 2, tpc_cmd, tags);
            s2 += sig_r;
        }
        plan_->add_mme(assets.out, s_o8, apost->o_w, s_out, 0, 2, s2, 0);
        s0 += assets.out.signal_count;
        {
            const DirectTpcTensor t[8] = {
                {s_out, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {s_os, DType::F32, 2, {1, kR, 1, 1, 1}},
                {apost->o_s_int, DType::F32, 1, {kH, 1, 1, 1, 1}},
                {init_args.resid_in, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {apost->post_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
                {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {s_res1, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            };
            const int tags[8] = {-1, -1, -1, kTagResidIn, -1, -1, -1, -1};
            plan_->add_tpc(assets.isa_anq, t, std::span<const uint32_t>(anq_srfs, 3), kR, kTpcs, 0, s0, 2, tpc_cmd, tags);
            s2 += sig_r;
        }
        const bool apost_to_apre = (nl_ == 0 && has_apre_);
        emit_mlp_and_transition(apost->gate_w, apost->up_w, apost->gate_s_int, apost->up_s_int,
                                apost->dn_w, apost->dn_s_int, apost->feat_out,
                                nl_ == 0 && !has_apre_,
                                nl_ ? layers[0].in_norm1p : (apost_to_apre ? apre->in_norm1p : 0),
                                apost_to_apre ? (rt.sram_base() + kDirectSramResidOff) : s_res0);
    } else if (init_args.embed_table != 0 && init_args.embed_ids != 0 && init_args.embed_vocab > 0) {
        const DirectTpcTensor t[7] = {
            {init_args.embed_ids, DType::I32, 1, {kR, 1, 1, 1, 1}},
            {init_args.embed_table, DType::BF16, 2, {kH, init_args.embed_vocab, 1, 1, 1}},
            {layers[0].in_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
            {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
            {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
            {s_res0, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {s_xnorm, DType::BF16, 2, {kH, kR, 1, 1, 1}},
        };
        plan_->add_tpc(assets.isa_embed_nq, t, std::span<const uint32_t>(anq_srfs, 3), kR, kTpcs, -1, 0, 2, tpc_cmd);
        s2 += sig_r;
    } else {
        const DirectTpcTensor t[10] = {
            {init_args.delta_in, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {ones_f32_addr, DType::F32, 2, {1, kR, 1, 1, 1}},
            {ones_f32_addr, DType::F32, 1, {kH, 1, 1, 1, 1}},
            {init_args.res_in, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {layers[0].in_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
            {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
            {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
            {s_res0, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {s_xnorm, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {s_res0, DType::BF16, 2, {kH, kR, 1, 1, 1}},
        };
        const int tags[10] = {kTagDeltaIn, -1, -1, kTagResIn, -1, -1, -1, -1, -1, -1};
        plan_->add_tpc(assets.isa_anq_dual, t, anq_srfs, kR, kTpcs, -1, 0, 2, tpc_cmd, tags);
        s2 += sig_r;
    }

    for (uint32_t j = 0; j < nl_; ++j) {
        const auto& W = layers[j];
        const bool last = (j + 1 == nl_);

        // 1) Coalesced MME(qkv) + MME(z) + MME(ba)
        plan_->add_mme(assets.qkv, s_x8, W.qkv_w, s_qkv, 0, 2, s2, 0);
        s0 += assets.qkv.signal_count;

        plan_->add_mme(assets.z, s_x8, W.z_w, s_z, 0, -1, 0, 1);
        s1 += assets.z.signal_count;
        plan_->add_mme(assets.ba, s_xnorm, W.ba_w, s_ba, 0, -1, 0, 1);
        s1 += assets.ba.signal_count;

        // 2) Concurrent 24-TPC(direct_gdn_dq_tree_prep): QK tiles 0..31 wake gram+bwr early, V tiles 32..79 overlap!
        {
            const DirectTpcTensor t[10] = {
                {s_qkv, DType::BF16, 2, {kC, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {W.qkv_s_int, DType::F32, 1, {kC, 1, 1, 1, 1}},
                {W.conv_t, DType::BF16, 2, {kC, 4, 1, 1, 1}},
                {init_args.conv_in[j], DType::BF16, 2, {kC, 3, 1, 1, 1}},
                {init_args.meta, DType::I32, 2, {kT, 7, 1, 1, 1}},
                {s_X, DType::F32, 3, {kDK, 2 * kT, kHK, 1, 1}},
                {s_V, DType::F32, 3, {kDV, kHV, kT, 1, 1}},
                {init_args.st_x[j], DType::F32, 3, {kDK, 2 * kT, kHK, 1, 1}},
                {init_args.st_seq[j], DType::BF16, 2, {kC, kT + 3, 1, 1, 1}},
            };
            const int tags[10] = {-1, -1, -1, -1, tag_conv_in(j), kTagMeta, -1, -1, tag_st_x(j), tag_st_seq(j)};
            constexpr uint32_t kQkItems = 2 * kHK;           // 32
            constexpr uint32_t kVItems = (kC / 128) - 2 * kHK;  // 48
            plan_->add_tpc_grid(assets.isa_tree_prep, t, {}, {kQkItems, 1, 1, 1, 1}, 0, kTpcs,
                                0, s0, 2, tpc_cmd, tags, 0);
            s2 += std::min(kTpcs, kQkItems);
            plan_->add_tpc_grid(assets.isa_tree_prep, t, {}, {kVItems, 1, 1, 1, 1}, 0, kTpcs,
                                -1, 0, 0, tpc_cmd, tags, kQkItems);
            s0 += std::min(kTpcs, kVItems);
        }

        // 3a) Coalesced MME(gram_R32) + MME(bwr_R32)
        plan_->add_mme(assets.gram, s_X, s_X, s_gram, 0, 2, s2, 0);
        s0 += assets.gram.signal_count;
        plan_->add_mme(assets.bwr, s_X, init_args.ssm_in[j], s_rmat, 0, -1, 0, 0, {-1, tag_ssm_in(j), -1, -1});
        s0 += assets.bwr.signal_count;

        // 3b) Concurrent 24-TPC(direct_gdn_ba_siluz): overlaps gram + bwr!
        {
            const DirectTpcTensor t[9] = {
                {s_ba, DType::F32, 2, {2 * kHV, kR, 1, 1, 1}},
                {W.dt_bias, DType::BF16, 1, {kHV, 1, 1, 1, 1}},
                {W.negexpA, DType::F32, 1, {kHV, 1, 1, 1, 1}},
                {s_g, DType::F32, 3, {kHV, kT, 1, 1, 1}},
                {s_beta, DType::F32, 3, {kHV, kT, 1, 1, 1}},
                {init_args.st_g[j], DType::F32, 3, {kHV, kT, 1, 1, 1}},
                {s_z, DType::BF16, 2, {kZ, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {W.z_s_int, DType::F32, 1, {kZ, 1, 1, 1, 1}},
            };
            const int tags[9] = {-1, -1, -1, -1, -1, tag_st_g(j), -1, -1, -1};
            plan_->add_tpc(assets.isa_ba_siluz, t, {}, kR, kTpcs, 1, s1, 0, tpc_cmd, tags);
            s0 += sig_r;
        }

        // 4) 24-TPC(gdn_tree_wyod): waits s0 (gram + bwr + tree_prep_v + ba_siluz ALL done!), 48 heads = exact 2 waves!
        {
            const DirectTpcTensor t[8] = {
                {s_g, DType::F32, 2, {kHV, kT, 1, 1, 1}},
                {s_beta, DType::F32, 2, {kHV, kT, 1, 1, 1}},
                {s_rmat, DType::F32, 3, {3 * kDV, 2 * kT, kHK, 1, 1}},
                {s_gram, DType::F32, 3, {2 * kT, 2 * kT, kHK, 1, 1}},
                {s_V, DType::F32, 3, {kDV, kHV, kT, 1, 1}},
                {init_args.meta, DType::I32, 2, {kT, 7, 1, 1, 1}},
                {s_core, DType::F32, 3, {kDV, kHV, kT, 1, 1}},
                {init_args.st_ds[j], DType::F32, 3, {kDV, kHV, kT, 1, 1}},
            };
            const int tags[8] = {-1, -1, -1, -1, -1, kTagMeta, -1, tag_st_ds(j)};
            plan_->add_tpc_grid(assets.isa_tree_wyod, t, {}, {kHV, 1, 1, 1, 1}, 0, kTpcs,
                                0, s0, 2, tpc_cmd, tags);
            s2 += std::min(kTpcs, kHV);
        }

        // 5) 24-TPC(direct_gdn_norm_mul_quant)
        {
            const DirectTpcTensor t[5] = {
                {s_core, DType::F32, 3, {kDV, kHV, kR, 1, 1}},
                {s_z, DType::BF16, 2, {kZ, kR, 1, 1, 1}},
                {W.gdn_norm, DType::BF16, 1, {kDV, 1, 1, 1, 1}},
                {s_o8, DType::F8, 2, {kZ, kR, 1, 1, 1}},
                {s_os, DType::F32, 2, {1, kR, 1, 1, 1}},
            };
            plan_->add_tpc(assets.isa_norm_mq, t, eps_srf, kR, kTpcs, 2, s2, 2, tpc_cmd);
            s2 += sig_r;
        }

        // 6) MME(out_R32)
        plan_->add_mme(assets.out, s_o8, W.out_w, s_out, 0, 2, s2, 0);
        s0 += assets.out.signal_count;

        // 7) 24-TPC(post_norm anq)
        {
            const DirectTpcTensor t[8] = {
                {s_out, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {s_os, DType::F32, 2, {1, kR, 1, 1, 1}},
                {W.out_s_int, DType::F32, 1, {kH, 1, 1, 1, 1}},
                {s_res0, DType::BF16, 2, {kH, kR, 1, 1, 1}},
                {W.post_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
                {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {s_res1, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            };
            plan_->add_tpc(assets.isa_anq, t, std::span<const uint32_t>(anq_srfs, 3), kR, kTpcs, 0, s0, 2, tpc_cmd);
            s2 += sig_r;
        }

        // 8-9) Overlapped MLP & transition
        const bool to_apre = (last && has_apre_);
        emit_mlp_and_transition(W.gate_w, W.up_w, W.gate_s_int, W.up_s_int,
                                W.dn_w, W.dn_s_int, W.feat_out,
                                last && !has_apre_,
                                !last ? layers[j + 1].in_norm1p : (to_apre ? apre->in_norm1p : 0),
                                to_apre ? (rt.sram_base() + kDirectSramResidOff) : s_res0);
    }

    if (has_apre_) {
        // Appended Tree DirectApre: MME(attn_qkv_R32) -> 24-TPC(dq_tree_attn_qkv_prep) (writes Q/gate/K/V SRAM + K/V HBM!)
        const DType kv_dt = apre->kv8 ? DType::F8 : DType::BF16;
        const uint64_t s_persist_gate = rt.sram_base() + kDirectSramGateOff;
        const uint64_t s_persist_q = rt.sram_base() + kDirectSramQOff;
        const uint64_t s_persist_ktree = rt.sram_base() + kDirectSramKTreeOff;
        const uint64_t s_persist_vtree = rt.sram_base() + kDirectSramVTreeOff;

        plan_->add_mme(assets.attn_qkv, s_x8, apre->qkv_w, s_attn_qkv, 0, 2, s2, 0);
        s0 += assets.attn_qkv.signal_count;

        {
            const DirectTpcTensor t[14] = {
                {s_attn_qkv, DType::BF16, 2, {14336, kR, 1, 1, 1}},
                {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
                {apre->qkv_s_int, DType::F32, 1, {14336, 1, 1, 1, 1}},
                {apre->q_norm, DType::BF16, 1, {256, 1, 1, 1, 1}},
                {apre->k_norm, DType::BF16, 1, {256, 1, 1, 1, 1}},
                {apre->rope_pos, DType::I32, 1, {kR, 1, 1, 1, 1}},
                {apre->cos_tab, DType::F32, 2, {32, apre->rope_tab_rows, 1, 1, 1}},
                {apre->sin_tab, DType::F32, 2, {32, apre->rope_tab_rows, 1, 1, 1}},
                {s_persist_q, kv_dt, 3, {256, kRHead, kKV, 1, 1}},
                {s_persist_gate, DType::BF16, 2, {6144, kR, 1, 1, 1}},
                {s_persist_ktree, kv_dt, 3, {256, kT, kKV, 1, 1}},
                {s_persist_vtree, kv_dt, 3, {256, kT, kKV, 1, 1}},
                {init_args.apre_k_hbm, kv_dt, 3, {256, kT, kKV, 1, 1}},
                {init_args.apre_v_hbm, kv_dt, 3, {256, kT, kKV, 1, 1}},
            };
            const int tags[14] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, kTagApreKHbm, kTagApreVHbm};
            const uint64_t isa_prep = apre->kv8 ? assets.isa_apre_prep_f8 : assets.isa_apre_prep_bf16;
            const uint32_t prep_items = 3u * kR;  // 96 = exact 4 items/TPC on 24 TPCs!
            plan_->add_tpc(isa_prep, t, eps_srf, prep_items, kTpcs, 0, s0, -1, tpc_cmd, tags);
        }
    }

    plan_->prepare();
}

DirectTreeGdnBlock::~DirectTreeGdnBlock() = default;

void DirectTreeGdnBlock::update_args(const DirectTreeGdnRunArgs& args) {
    if (args.res_in != cur_.res_in) { plan_->patch_addr(kTagResIn, args.res_in); cur_.res_in = args.res_in; }
    if (args.delta_in != cur_.delta_in) { plan_->patch_addr(kTagDeltaIn, args.delta_in); cur_.delta_in = args.delta_in; }
    if (args.gate_in != cur_.gate_in) { plan_->patch_addr(kTagGateIn, args.gate_in); cur_.gate_in = args.gate_in; }
    if (args.att_in != cur_.att_in) { plan_->patch_addr(kTagAttIn, args.att_in); cur_.att_in = args.att_in; }
    if (args.resid_in != cur_.resid_in) { plan_->patch_addr(kTagResidIn, args.resid_in); cur_.resid_in = args.resid_in; }
    if (args.res_out != cur_.res_out) { plan_->patch_addr(kTagResOut, args.res_out); cur_.res_out = args.res_out; }
    if (args.delta_out != cur_.delta_out) { plan_->patch_addr(kTagDeltaOut, args.delta_out); cur_.delta_out = args.delta_out; }
    if (args.meta != cur_.meta) { plan_->patch_addr(kTagMeta, args.meta); cur_.meta = args.meta; }
    for (uint32_t j = 0; j < nl_; ++j) {
        if (args.conv_in[j] != cur_.conv_in[j]) { plan_->patch_addr(tag_conv_in(j), args.conv_in[j]); cur_.conv_in[j] = args.conv_in[j]; }
        if (args.ssm_in[j] != cur_.ssm_in[j]) { plan_->patch_addr(tag_ssm_in(j), args.ssm_in[j]); cur_.ssm_in[j] = args.ssm_in[j]; }
        if (args.st_x[j] != cur_.st_x[j]) { plan_->patch_addr(tag_st_x(j), args.st_x[j]); cur_.st_x[j] = args.st_x[j]; }
        if (args.st_ds[j] != cur_.st_ds[j]) { plan_->patch_addr(tag_st_ds(j), args.st_ds[j]); cur_.st_ds[j] = args.st_ds[j]; }
        if (args.st_g[j] != cur_.st_g[j]) { plan_->patch_addr(tag_st_g(j), args.st_g[j]); cur_.st_g[j] = args.st_g[j]; }
        if (args.st_seq[j] != cur_.st_seq[j]) { plan_->patch_addr(tag_st_seq(j), args.st_seq[j]); cur_.st_seq[j] = args.st_seq[j]; }
    }
    if (has_apre_) {
        if (args.apre_k_hbm != cur_.apre_k_hbm) { plan_->patch_addr(kTagApreKHbm, args.apre_k_hbm); cur_.apre_k_hbm = args.apre_k_hbm; }
        if (args.apre_v_hbm != cur_.apre_v_hbm) { plan_->patch_addr(kTagApreVHbm, args.apre_v_hbm); cur_.apre_v_hbm = args.apre_v_hbm; }
    }
}

double DirectTreeGdnBlock::run() { return plan_->run(); }

DirectTreeAttnCore::DirectTreeAttnCore(DirectRuntime& rt, const DirectTreeAssets& assets, bool kv8, uint32_t ctx_rows,
                                       const DirectTreeAttnRunArgs& init_args, uint64_t sram_offset, uint32_t tpc_cmd)
    : R_(assets.R), kv8_(kv8), ctx_rows_(ctx_rows), cur_(init_args) {
    const uint32_t kT = assets.R;
    const uint32_t kRHead = kG * kT;
    const uint32_t kRowsAll = kKV * kRHead;
    if ((ctx_rows % 256u) != 0)
        throw std::invalid_argument("direct_tree_attn: ctx_rows must be 0 or a multiple of 256");

    // 1. Decompose ctx_rows into greedy {4096, 2048, 1024, 512, 256} context tiles + 1 final 32-node tree tile.
    uint32_t col = 0;
    uint32_t max_w = 256u;
    while (col < ctx_rows) {
        const uint32_t rem = ctx_rows - col;
        const uint32_t w = rem >= 4096u ? 4096u
                         : rem >= 2048u ? 2048u
                         : rem >= 1024u ? 1024u
                         : rem >= 512u  ? 512u
                                        : 256u;
        TileDesc td{};
        td.col_start = col;
        td.width = w;
        td.is_tree = false;
        td.is_first = tiles_.empty();
        td.is_last = false;
        tiles_.push_back(td);
        if (w > max_w) max_w = w;
        col += w;
    }
    {
        TileDesc td{};
        td.col_start = 0;
        td.width = kT;
        td.is_tree = true;
        td.is_first = tiles_.empty();
        td.is_last = true;
        tiles_.push_back(td);
    }
    total_tiles_ = uint32_t(tiles_.size());

    // 2. Allocate SRAM arena starting at rt.sram_base() + sram_offset (<= 26.4 MiB even at max_w = 4096).
    const uint64_t kv_es = kv8 ? 1ull : 2ull;
    const DType kv_dt = kv8 ? DType::F8 : DType::BF16;
    uint64_t sp = align256(rt.sram_base() + sram_offset);
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        const uint64_t addr = sp;
        sp = align256(sp + bytes);
        return addr;
    };

    const uint64_t s_S[2] = {
        alloc(uint64_t(kRowsAll) * max_w * 2ull),
        alloc(uint64_t(kRowsAll) * max_w * 2ull),
    };
    const uint64_t s_S_tree = alloc(uint64_t(kRowsAll) * kT * 4ull);  // 96 KiB exact F32 tree scores
    const uint64_t s_P[2] = {
        alloc(uint64_t(kRowsAll) * max_w * kv_es),
        alloc(uint64_t(kRowsAll) * max_w * kv_es),
    };
    const uint64_t s_PV[2] = {
        alloc(uint64_t(kRowsAll) * kD * 4ull),
        alloc(uint64_t(kRowsAll) * kD * 4ull),
    };
    const uint64_t s_O = alloc(uint64_t(kRowsAll) * kD * 4ull);
    const uint64_t s_m = alloc(uint64_t(kRowsAll) * 4ull);
    const uint64_t s_l = alloc(uint64_t(kRowsAll) * 4ull);
    uint64_t s_res[4];
    for (uint32_t r = 0; r < 4; ++r) s_res[r] = alloc(uint64_t(kRowsAll) * 4ull);

    sram_used_ = sp - (rt.sram_base() + sram_offset);
    if (sp > rt.sram_base() + rt.sram_usable())
        throw std::runtime_error("direct_tree_attn: SRAM overflow");

    const uint64_t q_head_bytes = uint64_t(kRHead) * kD * kv_es;
    const uint64_t isa_step = kv8 ? assets.isa_tile_step_f8 : assets.isa_tile_step_bf16;
    const uint32_t kl_bits = f32_bits(float((1.0 / std::sqrt(double(kD))) * 1.4426950408889634));

    auto qk_tmpl = [&](uint32_t w) -> const MmeTemplate& {
        if (kv8) {
            if (w == 4096) return assets.qk_f8_4096;
            if (w == 2048) return assets.qk_f8_2048;
            if (w == 1024) return assets.qk_f8_1024;
            if (w == 512) return assets.qk_f8_512;
            return assets.qk_f8_256;
        }
        if (w == 4096) return assets.qk_bf16_4096;
        if (w == 2048) return assets.qk_bf16_2048;
        if (w == 1024) return assets.qk_bf16_1024;
        if (w == 512) return assets.qk_bf16_512;
        return assets.qk_bf16_256;
    };
    auto pv_tmpl = [&](uint32_t w) -> const MmeTemplate& {
        if (kv8) {
            if (w == 4096) return assets.pv_f8_4096;
            if (w == 2048) return assets.pv_f8_2048;
            if (w == 1024) return assets.pv_f8_1024;
            if (w == 512) return assets.pv_f8_512;
            return assets.pv_f8_256;
        }
        if (w == 4096) return assets.pv_bf16_4096;
        if (w == 2048) return assets.pv_bf16_2048;
        if (w == 1024) return assets.pv_bf16_1024;
        if (w == 512) return assets.pv_bf16_512;
        return assets.pv_bf16_256;
    };
    const MmeTemplate& qk_tree_tmpl = kv8 ? assets.qk_f8_tree : assets.qk_bf16_tree;
    const MmeTemplate& pv_tree_tmpl = kv8 ? assets.pv_f8_tree : assets.pv_bf16_tree;
    static const bool no_pv_pair = std::getenv("G2E_NO_TREE_PV_PAIR") != nullptr;

    // 3. Build double-buffered MME || 24-TPC sub-plans (<= 32 tiles per sub-plan).
    for (uint32_t base = 0; base < total_tiles_; base += kMaxTilesPerPlan) {
        const uint32_t count = std::min(kMaxTilesPerPlan, total_tiles_ - base);
        const uint32_t plan_idx = uint32_t(plans_.size());
        for (uint32_t k = 0; k < count; ++k) tiles_[base + k].plan_idx = plan_idx;

        auto plan = std::make_unique<DirectPlan>(rt, 0);
        uint32_t s_mme[2] = {0, 0};
        uint32_t s_tpc[2] = {0, 0};

        auto emit_qk = [&](uint32_t local_k, uint32_t parity, int wait_sob, uint32_t wait_val) {
            const uint32_t tidx = base + local_k;
            const auto& td = tiles_[tidx];
            const int sig_sob = int(parity);
            if (td.is_tree) {
                plan->add_mme(qk_tree_tmpl, init_args.q_in, init_args.k_tree, s_S_tree, 0,
                              wait_sob, wait_val, sig_sob);
                s_mme[parity] += qk_tree_tmpl.signal_count;
                return;
            }
            const auto& tmpl = qk_tmpl(td.width);
            const uint64_t s_head_bytes = uint64_t(kRHead) * td.width * 2ull;
            for (uint32_t h = 0; h < kKV; ++h) {
                const uint64_t q_addr = init_args.q_in + uint64_t(h) * q_head_bytes;
                const uint64_t k_addr = init_args.k_cache[h] + uint64_t(td.col_start) * kD * kv_es;
                const uint64_t s_addr = s_S[parity] + uint64_t(h) * s_head_bytes;
                plan->add_mme(tmpl, q_addr, k_addr, s_addr, 0,
                              h == 0 ? wait_sob : -1, h == 0 ? wait_val : 0, sig_sob,
                              {-1, tag_attn_k(tidx, h), -1, -1});
                s_mme[parity] += tmpl.signal_count;
            }
        };

        auto emit_pv = [&](uint32_t local_k, uint32_t parity, int wait_sob, uint32_t wait_val) {
            const uint32_t tidx = base + local_k;
            const auto& td = tiles_[tidx];
            const int sig_sob = int(parity);
            if (td.is_tree) {
                plan->add_mme(pv_tree_tmpl, s_P[parity], init_args.v_tree, s_PV[parity], 0,
                              wait_sob, wait_val, sig_sob);
                s_mme[parity] += pv_tree_tmpl.signal_count;
                return;
            }
            const auto& tmpl = pv_tmpl(td.width);
            const uint64_t p_head_bytes = uint64_t(kRHead) * td.width * kv_es;
            const uint64_t pv_head_bytes = uint64_t(kRHead) * kD * 4ull;
            // Dual-engine head-parallel PV when M = RHead <= 256 & N = D = 256 (engine 1 is OOB no-op in single-head tmpl):
            // MME0 runs heads 0,2 while MME1 runs heads 1,3 simultaneously (2x faster PV across all R in {16,24,32})!
            const bool use_pair = !no_pv_pair && kRHead <= 256u && tmpl.descs.size() == 2 &&
                                  tmpl.signal_count == 2 && tmpl.descs[0].engine == 0 && tmpl.descs[0].signals();
            if (use_pair) {
                for (uint32_t hp = 0; hp < kKV; hp += 2) {
                    const uint32_t h0 = hp, h1 = hp + 1;
                    const uint64_t p0 = s_P[parity] + uint64_t(h0) * p_head_bytes;
                    const uint64_t v0 = init_args.v_cache[h0] + uint64_t(td.col_start) * kD * kv_es;
                    const uint64_t o0 = s_PV[parity] + uint64_t(h0) * pv_head_bytes;
                    const uint64_t p1 = s_P[parity] + uint64_t(h1) * p_head_bytes;
                    const uint64_t v1 = init_args.v_cache[h1] + uint64_t(td.col_start) * kD * kv_es;
                    const uint64_t o1 = s_PV[parity] + uint64_t(h1) * pv_head_bytes;
                    plan->add_mme_pair(tmpl, p0, v0, o0, p1, v1, o1,
                                       hp == 0 ? wait_sob : -1, hp == 0 ? wait_val : 0, sig_sob,
                                       {-1, tag_attn_v(tidx, h0), -1, -1},
                                       {-1, tag_attn_v(tidx, h1), -1, -1});
                    s_mme[parity] += 2u;
                }
            } else {
                for (uint32_t h = 0; h < kKV; ++h) {
                    const uint64_t p_addr = s_P[parity] + uint64_t(h) * p_head_bytes;
                    const uint64_t v_addr = init_args.v_cache[h] + uint64_t(td.col_start) * kD * kv_es;
                    const uint64_t o_addr = s_PV[parity] + uint64_t(h) * pv_head_bytes;
                    plan->add_mme(tmpl, p_addr, v_addr, o_addr, 0,
                                  h == 0 ? wait_sob : -1, h == 0 ? wait_val : 0, sig_sob,
                                  {-1, tag_attn_v(tidx, h), -1, -1});
                    s_mme[parity] += tmpl.signal_count;
                }
            }
        };

        auto emit_tpc_step = [&](int sm_local_k, int acc_local_k, uint32_t parity,
                                 int wait_sob, uint32_t wait_val, int sig_sob) {
            const bool do_sm = sm_local_k >= 0;
            const bool do_acc = acc_local_k >= 0;
            const uint32_t sm_tidx = do_sm ? (base + uint32_t(sm_local_k)) : base;
            const uint32_t acc_tidx = do_acc ? (base + uint32_t(acc_local_k)) : base;
            const auto& sm_td = tiles_[sm_tidx];
            const auto& acc_td = tiles_[acc_tidx];

            const uint32_t s_in_w = (do_sm && !sm_td.is_tree) ? sm_td.width : 256u;
            const uint32_t p_out_w = do_sm ? (sm_td.is_tree ? kT : sm_td.width) : 256u;
            const uint32_t flags_sm = do_sm ? (1u | (sm_td.is_first ? 2u : 0u) | (sm_td.is_tree ? 4u : 0u)) : 0u;
            const uint32_t flags_acc = do_acc ? (1u | (acc_td.is_first ? 2u : 0u) | (acc_td.is_last ? 4u : 0u)) : 0u;

            const DirectTpcTensor t[13] = {
                {s_S[parity], DType::BF16, 2, {s_in_w, kRowsAll, 1, 1, 1}},
                {s_P[parity], kv_dt, 2, {p_out_w, kRowsAll, 1, 1, 1}},
                {s_m, DType::F32, 2, {1, kRowsAll, 1, 1, 1}},
                {s_l, DType::F32, 2, {1, kRowsAll, 1, 1, 1}},
                {s_res[sm_tidx & 3u], DType::F32, 2, {1, kRowsAll, 1, 1, 1}},
                {s_PV[parity], DType::F32, 2, {kD, kRowsAll, 1, 1, 1}},
                {s_O, DType::F32, 2, {kD, kRowsAll, 1, 1, 1}},
                {s_res[acc_tidx & 3u], DType::F32, 2, {1, kRowsAll, 1, 1, 1}},
                {s_l, DType::F32, 2, {1, kRowsAll, 1, 1, 1}},
                {init_args.att_out, DType::BF16, 2, {kNHD, kT, 1, 1, 1}},
                {init_args.last_ctx, DType::I32, 1, {1, 1, 1, 1, 1}},
                {s_S_tree, DType::F32, 2, {kT, kRowsAll, 1, 1, 1}},
                {init_args.anc_mask, DType::F32, 2, {kT, kT, 1, 1, 1}},
            };
            const uint32_t srfs[4] = {
                kl_bits,
                (do_sm && !sm_td.is_tree) ? sm_td.col_start : 0u,
                flags_sm,
                flags_acc,
            };
            plan->add_tpc(isa_step, t, srfs, kRowsAll, kTpcs, wait_sob, wait_val, sig_sob, tpc_cmd);
            if (sig_sob == 2) s_tpc[0] += kTpcs;
            else if (sig_sob == 3) s_tpc[1] += kTpcs;
        };

        if (count == 1) {
            emit_qk(0, 0, -1, 0);
            const uint32_t qk0_done = s_mme[0];
            emit_tpc_step(0, -1, 0, 0, qk0_done, 2);
            emit_pv(0, 0, 2, s_tpc[0]);
            const uint32_t pv0_done = s_mme[0];
            emit_tpc_step(-1, 0, 0, 0, pv0_done, -1);
        } else {
            std::vector<uint32_t> mme_ready(count + 2, 0);
            emit_qk(0, 0, -1, 0);
            mme_ready[0] = s_mme[0];
            emit_qk(1, 1, -1, 0);
            mme_ready[1] = s_mme[1];

            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t p = k & 1u;
                emit_tpc_step(int(k), k >= 2 ? int(k - 2) : -1, p, int(p), mme_ready[k], int(2u + p));
                emit_pv(k, p, int(2u + p), s_tpc[p]);
                if (k + 2 < count) emit_qk(k + 2, p, -1, 0);
                mme_ready[k + 2] = s_mme[p];
            }
            const uint32_t pe0 = (count - 2) & 1u;
            const uint32_t pe1 = (count - 1) & 1u;
            emit_tpc_step(-1, int(count - 2), pe0, int(pe0), mme_ready[count], int(2u + pe0));
            emit_tpc_step(-1, int(count - 1), pe1, int(pe1), mme_ready[count + 1], -1);
        }

        plan->prepare();
        plans_.push_back(std::move(plan));
    }
}

DirectTreeAttnCore::~DirectTreeAttnCore() = default;

void DirectTreeAttnCore::update_args(const DirectTreeAttnRunArgs& args) {
    const uint64_t kv_es = kv8_ ? 1ull : 2ull;
    bool any_kv_diff = false;
    for (uint32_t h = 0; h < kKV; ++h) {
        if (args.k_cache[h] != cur_.k_cache[h] || args.v_cache[h] != cur_.v_cache[h]) {
            any_kv_diff = true;
            break;
        }
    }
    if (!any_kv_diff) return;
    for (uint32_t tidx = 0; tidx < total_tiles_; ++tidx) {
        const auto& td = tiles_[tidx];
        if (td.is_tree) continue;
        auto& pl = *plans_[td.plan_idx];
        for (uint32_t h = 0; h < kKV; ++h) {
            if (args.k_cache[h] != cur_.k_cache[h])
                pl.patch_addr(tag_attn_k(tidx, h), args.k_cache[h] + uint64_t(td.col_start) * kD * kv_es);
            if (args.v_cache[h] != cur_.v_cache[h])
                pl.patch_addr(tag_attn_v(tidx, h), args.v_cache[h] + uint64_t(td.col_start) * kD * kv_es);
        }
    }
    cur_.k_cache = args.k_cache;
    cur_.v_cache = args.v_cache;
}

double DirectTreeAttnCore::run() {
    double total_us = 0.0;
    for (auto& pl : plans_) total_us += pl->run();
    return total_us;
}

void DirectTreeAttnCore::collect_plans(std::vector<DirectPlan*>& out) const {
    for (const auto& pl : plans_) out.push_back(pl.get());
}

DirectTreeCommit::DirectTreeCommit(DirectRuntime& rt, const DirectTreeAssets& assets, uint32_t ng, uint32_t na, bool kv8,
                                   const DirectTreeCommitArgs& init_args, uint32_t tpc_cmd)
    : ng_(ng), na_(na), plan_(std::make_unique<DirectPlan>(rt, 0)), cur_(init_args) {
    const uint32_t kT = assets.R;
    if (init_args.k_tree.size() != na || init_args.v_tree.size() != na ||
        init_args.k_cache.size() != na || init_args.v_cache.size() != na)
        throw std::invalid_argument("direct_tree_commit: attention layer count mismatch");

    // Emit in-place GDN state commit + conv commit + all NA attention KV commits with ZERO inter-stage barriers!
    if (ng > 0) {
        const DirectTpcTensor st_t[6] = {
            {init_args.ssm, DType::F32, 3, {kDK, kDV, ng * kHV, 1, 1}},
            {init_args.x, DType::F32, 4, {kDK, 2 * kT, kHK, ng, 1}},
            {init_args.ds, DType::F32, 4, {kDV, kHV, kT, ng, 1}},
            {init_args.g, DType::F32, 3, {kHV, kT, ng, 1, 1}},
            {init_args.acc_path, DType::I32, 1, {34, 1, 1, 1, 1}},
            {init_args.ssm, DType::F32, 3, {kDK, kDV, ng * kHV, 1, 1}},
        };
        const int st_tags[6] = {kCTagSsm, kCTagX, kCTagDs, kCTagG, kCTagAccPath, kCTagSsm};
        plan_->add_tpc_grid(assets.isa_tree_state_commit, st_t, {}, {ng * kHV, 1, 1, 1, 1}, 0, kTpcs,
                            -1, 0, -1, tpc_cmd, st_tags);

        const DirectTpcTensor cv_t[3] = {
            {init_args.seq, DType::BF16, 3, {kC, kT + 3, ng, 1, 1}},
            {init_args.conv_rows, DType::I32, 1, {3, 1, 1, 1, 1}},
            {init_args.conv_out, DType::BF16, 3, {kC, 3, ng, 1, 1}},
        };
        const int cv_tags[3] = {kCTagSeq, kCTagConvRows, kCTagConvOut};
        plan_->add_tpc_grid(assets.isa_conv_commit, cv_t, {}, {1, ng, 1, 1, 1}, 1, kTpcs,
                            -1, 0, -1, tpc_cmd, cv_tags);
    }

    const DType kv_dt = kv8 ? DType::F8 : DType::BF16;
    const uint64_t isa_kv = kv8 ? assets.isa_tree_kv_commit_f8 : assets.isa_tree_kv_commit_bf16;
    for (uint32_t s = 0; s < na; ++s) {
        DirectTpcTensor kt[11];
        int tags[11] = {ctag_ktree(s), ctag_vtree(s), -1, -1, -1, -1, -1, -1, -1, -1, kCTagAccPath};
        kt[0] = {init_args.k_tree[s], kv_dt, 3, {kD, kT, kKV, 1, 1}};
        kt[1] = {init_args.v_tree[s], kv_dt, 3, {kD, kT, kKV, 1, 1}};
        for (uint32_t h = 0; h < kKV; ++h) {
            kt[2 + h] = {init_args.k_cache[s][h], kv_dt, 2, {kD, 262144u, 1, 1, 1}};
            kt[6 + h] = {init_args.v_cache[s][h], kv_dt, 2, {kD, 262144u, 1, 1, 1}};
            tags[2 + h] = ctag_kc(s, h);
            tags[6 + h] = ctag_vc(s, h);
        }
        kt[10] = {init_args.acc_path, DType::I32, 1, {34, 1, 1, 1, 1}};
        plan_->add_tpc(isa_kv, kt, {}, kKV * kT, kTpcs, -1, 0, -1, tpc_cmd, tags);
    }

    plan_->prepare();
}

DirectTreeCommit::~DirectTreeCommit() = default;

void DirectTreeCommit::update_args(const DirectTreeCommitArgs& args) {
    if (ng_ > 0) {
        if (args.ssm != cur_.ssm) { plan_->patch_addr(kCTagSsm, args.ssm); cur_.ssm = args.ssm; }
        if (args.conv_out != cur_.conv_out) { plan_->patch_addr(kCTagConvOut, args.conv_out); cur_.conv_out = args.conv_out; }
        if (args.x != cur_.x) { plan_->patch_addr(kCTagX, args.x); cur_.x = args.x; }
        if (args.ds != cur_.ds) { plan_->patch_addr(kCTagDs, args.ds); cur_.ds = args.ds; }
        if (args.g != cur_.g) { plan_->patch_addr(kCTagG, args.g); cur_.g = args.g; }
        if (args.seq != cur_.seq) { plan_->patch_addr(kCTagSeq, args.seq); cur_.seq = args.seq; }
        if (args.acc_path != cur_.acc_path) { plan_->patch_addr(kCTagAccPath, args.acc_path); cur_.acc_path = args.acc_path; }
        if (args.conv_rows != cur_.conv_rows) { plan_->patch_addr(kCTagConvRows, args.conv_rows); cur_.conv_rows = args.conv_rows; }
    }
    for (uint32_t s = 0; s < na_; ++s) {
        if (args.k_tree[s] != cur_.k_tree[s]) { plan_->patch_addr(ctag_ktree(s), args.k_tree[s]); cur_.k_tree[s] = args.k_tree[s]; }
        if (args.v_tree[s] != cur_.v_tree[s]) { plan_->patch_addr(ctag_vtree(s), args.v_tree[s]); cur_.v_tree[s] = args.v_tree[s]; }
        for (uint32_t h = 0; h < kKV; ++h) {
            if (args.k_cache[s][h] != cur_.k_cache[s][h]) { plan_->patch_addr(ctag_kc(s, h), args.k_cache[s][h]); cur_.k_cache[s][h] = args.k_cache[s][h]; }
            if (args.v_cache[s][h] != cur_.v_cache[s][h]) { plan_->patch_addr(ctag_vc(s, h), args.v_cache[s][h]); cur_.v_cache[s][h] = args.v_cache[s][h]; }
        }
    }
}

double DirectTreeCommit::run() { return plan_->run(); }

DirectTreeHeadGreedy::DirectTreeHeadGreedy(DirectRuntime& rt, const DirectTreeAssets& assets, uint64_t ones_f32_addr,
                                           uint64_t res_in, uint64_t delta_in, uint64_t final_norm1p,
                                           uint64_t lm8_addr, uint64_t lm8s_addr, uint64_t lm_bf16_addr,
                                           uint64_t logits_hbm, uint64_t argmax_out_hbm, uint32_t vocab,
                                           uint64_t sram_offset, uint32_t tpc_cmd)
    : plan_(std::make_unique<DirectPlan>(rt, 0)) {
    const uint32_t kR = assets.R;
    uint64_t sp = align256(rt.sram_base() + sram_offset);
    auto alloc = [&](uint64_t bytes) -> uint64_t {
        const uint64_t addr = sp;
        sp = align256(sp + bytes);
        return addr;
    };
    const uint64_t s_res = alloc(uint64_t(kR) * kH * 2);
    const uint64_t s_xnorm = alloc(uint64_t(kR) * kH * 2);
    const uint64_t s_x8 = alloc(uint64_t(kR) * kH);
    const uint64_t s_xs = alloc(uint64_t(kR) * 4);
    const uint64_t s_pval = alloc(128ull * 3ull * kR * 4ull);
    const uint64_t s_pidx = alloc(128ull * 3ull * kR * 4ull);
    if (sp > rt.sram_base() + rt.sram_usable())
        throw std::runtime_error("direct_tree_head_greedy: SRAM overflow");

    const uint32_t anq_srfs[4] = {f32_bits(kEps), f32_bits(1.0f / float(kH)), f32_bits(1.0f / 240.0f), 0u};
    const uint32_t sig_r = std::min(kTpcs, kR);
    uint32_t s0 = 0, s2 = 0;

    // 1) Final add + RMSNorm + FP8 quant -> s_x8, s_xs, s_xnorm in SRAM
    {
        const DirectTpcTensor t[10] = {
            {delta_in, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {ones_f32_addr, DType::F32, 2, {1, kR, 1, 1, 1}},
            {ones_f32_addr, DType::F32, 1, {kH, 1, 1, 1, 1}},
            {res_in, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {final_norm1p, DType::BF16, 1, {kH, 1, 1, 1, 1}},
            {s_x8, DType::F8, 2, {kH, kR, 1, 1, 1}},
            {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
            {s_res, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {s_xnorm, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {s_res, DType::BF16, 2, {kH, kR, 1, 1, 1}},
        };
        plan_->add_tpc(assets.isa_anq_dual, t, anq_srfs, kR, kTpcs, -1, 0, 2, tpc_cmd);
        s2 += sig_r;
    }

    // 2) Direct MME FP8 lm_head [32, 5120] @ [V, 5120]^T -> raw F32 [V, 32]
    plan_->add_mme(assets.lm_head_f8, s_x8, lm8_addr, logits_hbm, 0, 2, s2, 0);
    s0 += assets.lm_head_f8.signal_count;

    // 3) 1-pass streaming fused-scale Top-2/lane -> 384 candidates/row in SRAM (0 HBM write!)
    {
        const DirectTpcTensor t[5] = {
            {logits_hbm, DType::F32, 2, {vocab, kR, 1, 1, 1}},
            {lm8s_addr, DType::F32, 1, {vocab, 1, 1, 1, 1}},
            {s_xs, DType::F32, 2, {1, kR, 1, 1, 1}},
            {s_pval, DType::F32, 3, {128, 3, kR, 1, 1}},
            {s_pidx, DType::I32, 3, {128, 3, kR, 1, 1}},
        };
        plan_->add_tpc_grid(assets.isa_topk8_part_f8s, t, {}, {3u * kR, 1, 1, 1, 1}, 0, kTpcs, 0, s0, 2, tpc_cmd);
        s2 += kTpcs;
    }

    // 4) Exact Top-8 BF16 rerank + pure-VPU argmax -> [64, 32] I32 in HBM (8 KiB PDMA D2H!)
    {
        const DirectTpcTensor t[5] = {
            {s_pval, DType::F32, 3, {128, 3, kR, 1, 1}},
            {s_pidx, DType::I32, 3, {128, 3, kR, 1, 1}},
            {s_xnorm, DType::BF16, 2, {kH, kR, 1, 1, 1}},
            {lm_bf16_addr, DType::BF16, 2, {kH, vocab, 1, 1, 1}},
            {argmax_out_hbm, DType::I32, 2, {64, kR, 1, 1, 1}},
        };
        plan_->add_tpc_grid(assets.isa_rerank8_bf16, t, {}, {kR, 1, 1, 1, 1}, 0, kTpcs, 2, s2, -1, tpc_cmd);
    }

    plan_->prepare();
}

DirectTreeHeadGreedy::~DirectTreeHeadGreedy() = default;
double DirectTreeHeadGreedy::run() { return plan_->run(); }

}  // namespace g2e
