// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B) Direct-SCAL Multi-Slot Batched Decode & Batched MTP Engine.
// Batches B in [1..8] concurrent sequences (K_slot in {1, 4} -> T_pad in {4, 8, 16, 32}) in ONE
// forward pass sharing dense weights, 512E MXFP4 MoE experts (m5_moe_planN + v32 FP8-MAC), and lm_head!
// All layer plans are layer-shared via patch_addr/patch_srf (< 15 MiB SCAL code pool total),
// all batched activations live in ~19.8 MiB of the 48 MiB SRAM, and execution runs in 8 MQA-bounded
// DirectRuntime::run_chain() segments (~0.12 ms total host sync!).
#include "g2e/mistral5_direct.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace g2e {
namespace {

uint64_t al256b(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor dtb(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (auto s : sizes) t.sizes[i++] = s;
    for (; i < 5; ++i) t.sizes[i] = 1;
    return t;
}

DirectTpcTensor dtbs(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes,
                     std::initializer_list<uint32_t> strides) {
    DirectTpcTensor t = dtb(addr, dt, sizes);
    uint32_t i = 0;
    for (auto st : strides) t.strides[i++] = st;
    return t;
}

template <typename P>
std::vector<uint32_t> dsrf_b(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

std::vector<uint32_t> b_idx_chunks_for(uint32_t avail) {
    std::vector<uint32_t> cs;
    uint32_t rem = avail;
    while (rem > 65536u) { cs.push_back(65536u); rem -= 65536u; }
    if (rem <= 4096u)       cs.push_back(4096u);
    else if (rem <= 8192u)  cs.push_back(8192u);
    else if (rem <= 16384u) cs.push_back(16384u);
    else if (rem <= 32768u) cs.push_back(32768u);
    else                    cs.push_back(65536u);
    return cs;
}

uint32_t b_kv_bucket(uint32_t avail) {
    if (avail <= 256u)  return 256u;
    if (avail <= 512u)  return 512u;
    if (avail <= 1024u) return 1024u;
    if (avail <= 2048u) return 2048u;
    uint32_t tot = 0;
    for (uint32_t c : b_idx_chunks_for(avail)) tot += c;
    return tot;
}

uint32_t pick_batch_T_pad(uint32_t T_valid) {
    if (T_valid <= 4u)  return 4u;
    if (T_valid <= 8u)  return 8u;
    if (T_valid <= 16u) return 16u;
    return 32u;
}

constexpr uint32_t kBatchCapVirt = 1048576u;
constexpr uint32_t kBatchKS      = 4u;

struct BatchPlanBuilder {
    DirectPlan& P;
    int next_sob = 0;
    std::array<uint32_t, 128> cr{};

    explicit BatchPlanBuilder(DirectPlan& p) : P(p) {}
    int alloc_sob() {
        if (next_sob >= 120) throw std::logic_error("m5_direct_batch: SOB overflow");
        cr[size_t(next_sob)] = 0;
        return next_sob++;
    }
    void tpc(uint64_t isa, std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
             std::array<uint32_t, 5> grid, uint32_t split_dim, uint32_t tpcs, int wait_sob, int sig_sob,
             uint32_t tpc_cmd = 0x2, std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_tpc_grid(isa, ts, srfs, grid, split_dim, tpcs, wait_sob, wt, sig_sob, tpc_cmd, t_tags, 0u, s_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += std::min(tpcs, grid[split_dim]);
    }
    void mme(const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0, int wait_sob, int sig_sob,
             std::array<int, 4> patch_tags = {-1, -1, -1, -1}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_mme(tmpl, a, b, c0, 0, wait_sob, wt, sig_sob, patch_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += tmpl.signal_count;
    }
};

}  // namespace

void Mistral5Direct::init_batch_decode() {
    if (!ready_ || !decode_ready_ || !rt_) return;
    if (const char* e = std::getenv("G2E_M5_DIRECT_BATCH"); e && std::string(e) == "0") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const std::string mme_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m5";

    static const char* kBatchKernels[] = {
        "m5_moe_planN_gaudi2",
        "m5_moe_up_mxfp4_f8_v32_gaudi2",
        "m5_moe_dn_mxfp4_f8_v32_gaudi2",
        "m5_gdp_conv_silu_batch_f8s_gaudi2",
        "m5_gdp_recur_batch_f32_gaudi2",
    };
    for (const char* k : kBatchKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[m5_direct_batch] disabled (missing TPC object %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    static const char* kBatchDenseOps[] = {
        "gdp_qkvg_f8", "gdp_db", "gdp_wo_f8", "dense_w1_f8", "dense_w2_f8",
        "moe_gate", "moe_dn_f8", "moe_up_f8", "sh_w1_f8", "sh_w2_f8",
        "mqa_qkv_f8", "idx_wkw", "idx_wq", "lmhead_bf16", "lmhead_f8",
    };
    std::vector<std::string> req_mme;
    for (const char* pref : {"b8_", "pf16_", "pf32_"}) {
        for (const char* op : kBatchDenseOps) {
            const std::string nm = std::string(pref) + op;
            if (!dec_mme_.count(nm) && !pf_mme_.count(nm)) {
                if (!std::filesystem::exists(mme_dir + "/" + nm)) {
                    std::fprintf(stderr, "[m5_direct_batch] disabled (missing MME template %s/%s)\n",
                                 mme_dir.c_str(), nm.c_str());
                    return;
                }
                req_mme.push_back(nm);
            }
        }
    }

    for (const char* k : kBatchKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const auto& nm : req_mme) {
        dec_mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
    }

    // Optional Batched MTP Draft (B=1..8, T_pad in {4, 8})
    mtp_batch_ready_ = false;
    if (mv_.mtp.enabled && mv_.lm_head_f8.q != 0) {
        bool ok_mb = (isa_.count("m5_mtp_in_batch_f8_gaudi2") ||
                      std::filesystem::exists(tpc_dir + "/m5_mtp_in_batch_f8_gaudi2.o")) &&
                     (dec_mme_.count("mtp_lin_4_f8") || std::filesystem::exists(mme_dir + "/mtp_lin_4_f8")) &&
                     (dec_mme_.count("mtp_lin_8_f8") || std::filesystem::exists(mme_dir + "/mtp_lin_8_f8"));
        if (ok_mb) {
            if (!isa_.count("m5_mtp_in_batch_f8_gaudi2"))
                isa_["m5_mtp_in_batch_f8_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/m5_mtp_in_batch_f8_gaudi2.o");
            if (!dec_mme_.count("mtp_lin_4_f8"))
                dec_mme_["mtp_lin_4_f8"] = MmeTemplate::load_dir(mme_dir + "/mtp_lin_4_f8");
            if (!dec_mme_.count("mtp_lin_8_f8"))
                dec_mme_["mtp_lin_8_f8"] = MmeTemplate::load_dir(mme_dir + "/mtp_lin_8_f8");
            mtp_batch_ready_ = true;
        }
    }

    // Count GDP layers for strided multi-slot GDP pool descriptors
    n_gdp_blocks_ = 0;
    for (const auto& bv : mv_.blocks) {
        if (bv.is_gdp) ++n_gdp_blocks_;
    }

    // Allocate ~19.8 MiB batched decode activation scratch at sram_base (strictly < 35.5 MiB so s_nop_neg1_ untouched!)
    uint64_t sp = al256b(rt_->sram_base());
    auto salloc = [&](uint64_t bytes) {
        const uint64_t p = sp;
        sp = al256b(sp + bytes);
        return p;
    };
    constexpr uint64_t T32 = 32, T4 = 4, H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
    constexpr uint64_t E = 512, J = 10, L = 768, F = 4096, DF = 12288, QKV_D = 4608, ID = 128, INH = 4;

    dbs_.toks       = salloc(T32 * 4);
    dbs_.rows       = salloc(T32 * 4);
    dbs_.pos0       = salloc(4);
    dbs_.slot_meta  = salloc(8 * 4 * 4);              // i32 [4, 8]
    dbs_.slot_pos0  = salloc(8 * 256);                // 8 x 256B-aligned per-slot pos0 scalars
    for (int i = 0; i < 3; ++i) dbs_.streams[i] = salloc(T32 * SW * 2);
    dbs_.x_bf       = salloc(T32 * H * 2);
    dbs_.x_f8       = salloc(T32 * H);
    dbs_.x_sc       = salloc(T32 * 4);
    dbs_.xsc_bf     = salloc(T32 * H * 2);
    dbs_.xsc_f8     = salloc(T32 * H);
    dbs_.xsc_sc     = salloc(T32 * 4);
    dbs_.xsc_f32    = salloc(T32 * H * 4);
    dbs_.qkvg       = salloc(T32 * QKVG * 2);
    dbs_.db         = salloc(T32 * DB * 2);
    dbs_.qkv_c      = salloc(T32 * CC * 2);
    dbs_.gdp_y      = salloc(T32 * 24 * 64 * 4);
    dbs_.gdp_og     = salloc(T32 * ODIM * 2);
    dbs_.gdp_og_f8  = salloc(T32 * ODIM);
    dbs_.gdp_og_sc  = salloc(T32 * 4);
    dbs_.wo_raw     = salloc(T32 * H * 2);
    dbs_.rlogits    = salloc(T32 * E * 4);
    dbs_.top_idx    = salloc(T32 * J * 4);
    dbs_.top_rw     = salloc(T32 * J * 4);
    dbs_.lat        = salloc(T32 * L * 2);
    dbs_.lat_f8     = salloc(T32 * L);
    dbs_.lat_sc     = salloc(T32 * 3 * 64 * 4);
    dbs_.act        = 0;                              // unused (FP8-MAC path)
    dbs_.act_f8     = salloc(T32 * J * F);
    dbs_.act_sc     = salloc(T32 * J * 16 * 64 * 4);
    dbs_.ys         = salloc(T32 * (J * kBatchKS) * L * 2);
    dbs_.u_exp      = salloc(321 * 4);
    dbs_.u_cnt      = salloc(320 * 4);
    dbs_.u_tok      = salloc(320 * 4);
    dbs_.u_slot     = salloc(320 * 4);
    dbs_.comb       = 0;
    dbs_.comb_f8    = salloc(T32 * L);
    dbs_.comb_sc    = salloc(T32 * 4);
    dbs_.routed_raw = salloc(T32 * H * 2);
    dbs_.sh1        = salloc(T32 * DF * 2);
    dbs_.sh1_f8     = salloc(T32 * DF);
    dbs_.sh1_sc     = salloc(T32 * 4);
    dbs_.sh2_raw    = salloc(T32 * H * 2);
    dbs_.mqa_qkv    = salloc(T32 * QKV_D * 2);
    dbs_.mqa_q      = salloc(T4  * 4096 * 2);         // per-slot (K_slot <= 4)
    dbs_.mqa_ikw    = salloc(T32 * (ID + INH) * 2);
    dbs_.mqa_ik     = 0;
    dbs_.mqa_scores = salloc(T4  * 16 * 2048 * 2);    // per-slot (K_slot <= 4)
    dbs_.mqa_o      = salloc(T32 * 4096 * 2);
    dbs_.mqa_o_f8   = salloc(T32 * 4096);
    dbs_.mqa_o_sc   = salloc(T32 * 4);
    dbs_.mqa_iq_in  = salloc(T32 * H * 2);
    dbs_.mqa_iq     = salloc(T32 * INH * ID * 2);
    dbs_.mqa_iq_f8  = salloc(T32 * INH * ID);
    dbs_.mqa_iq_sc  = salloc(T32 * INH * 4);
    dbs_.mqa_tk_hist= salloc(4096ull * 24ull * 4ull);
    dbs_.mqa_tk_meta= salloc(128ull * 4ull * 4ull);
    dbs_.mqa_tk_cand= salloc(2048ull * 24ull * 4ull);
    dbs_.mqa_top_idx= salloc(2048ull * T4 * 4ull);
    dbs_.mqa_k_sel  = salloc(T4 * 2048ull * 256ull * 2ull);
    dbs_.mqa_v_sel  = salloc(T4 * 2048ull * 256ull * 2ull);
    dbs_.h_final    = salloc(T32 * H * 2);
    dbs_.h_final_f8 = salloc(T32 * H);
    dbs_.h_final_sc = salloc(T32 * 4);
    dbs_.mtp_eh_f8  = salloc(8 * 2 * H);
    dbs_.mtp_eh_sc  = salloc(8 * 4);
    dbs_.mtp_res0   = salloc(8 * H * 2);
    dbs_.mtp_res1   = salloc(8 * H * 2);
    dbs_.part_val   = salloc(T32 * 24 * 4);
    dbs_.part_idx   = salloc(T32 * 24 * 4);
    dbs_.argmax     = salloc(T32 * 4);
    // On-chip 12 TB/s SRAM Sparse-MQA Indexer workspaces (12 MiB -> total dbs_ = 33.57 MiB < 35.5 MiB!)
    dbs_.idx_sc4    = salloc(2ull * T4 * INH * 65536ull * sizeof(float));  // 8.00 MiB ping-pong
    dbs_.idx_isc    = salloc(T4 * 262144ull * sizeof(float));              // 4.00 MiB (fits 256K K=4 & 1M K=1!)

    if (sp > s_nop_neg1_) {
        throw std::runtime_error("m5_direct_batch: SRAM layout overflowed into s_nop_neg1_");
    }

    dec_b_embed_plans_.clear();
    dec_b_gdp_plans_.clear();
    dec_b_mqa_pre_plans_.clear();
    dec_b_mqa_slot_plans_.clear();
    dec_b_mqa_slot_lru_.clear();
    dec_b_mqa_post_plans_.clear();
    dec_b_head_plans_.clear();
    dec_b_mtp_pre_plans_.clear();
    dec_b_mtp_post_plans_.clear();
    batch_decode_ready_ = true;

    std::fprintf(stderr, "[m5_direct_batch] Direct-SCAL Multi-Slot Batched Decode ready (SRAM %.2f MiB, T_pad<=32, KS=%u, mtp_batch=%d)\n",
                 double(sp - rt_->sram_base()) / double(1u << 20), kBatchKS, int(mtp_batch_ready_));
}

const MmeTemplate& Mistral5Direct::batch_mme(uint32_t T_pad, const char* suffix) const {
    const char* pref = (T_pad == 4u) ? "v4_" : (T_pad == 8u ? "b8_" : (T_pad == 16u ? "pf16_" : "pf32_"));
    const std::string nm = std::string(pref) + suffix;
    if (auto it = dec_mme_.find(nm); it != dec_mme_.end()) return it->second;
    if (auto it = pf_mme_.find(nm); it != pf_mme_.end()) return it->second;
    throw std::runtime_error("m5_direct_batch: missing MME template " + nm);
}

DirectPlan& Mistral5Direct::get_dec_batch_embed(uint32_t T_pad) {
    auto it = dec_b_embed_plans_.find(T_pad);
    if (it != dec_b_embed_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);
    const DirectTpcTensor ts[] = {
        dtb(mv_.embed,       DType::BF16, {3072, 262144}),
        dtb(dbs_.toks,       DType::I32,  {T_pad}),
        dtb(dbs_.streams[0], DType::BF16, {9216, T_pad}),
    };
    pb.tpc(isa_.at("m5_embed_wide_gaudi2"), ts, {}, {T_pad * 24u, 1, 1, 1, 1}, 0, 24u, -1, -1);
    P->prepare();
    auto& ref = *P;
    dec_b_embed_plans_.emplace(T_pad, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_gdp_batch_block(uint32_t T_pad, uint32_t seg_slot, int ffn_kind, uint32_t max_slots) {
    const auto key = std::make_tuple(T_pad, seg_slot, ffn_kind, max_slots);
    auto it = dec_b_gdp_plans_.find(key);
    if (it != dec_b_gdp_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
    const uint32_t E = 512, J = 10, L = 768, F = 4096, DF = 12288;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const uint32_t B_grid = (T_pad == 4u) ? 4u : 8u;
    const uint64_t dummy  = dbs_.streams[0];
    const uint64_t s_mid_addr = (ffn_kind == 0) ? dbs_.streams[1] : dbs_.streams[2];
    const int s_mid_tag       = (ffn_kind == 0) ? 1 : -1;

    // Strided multi-slot GDP pool views for one layer gi (base patched at runtime via tags 16..19!)
    const uint32_t conv_layer_e = 3u * CC;
    const uint32_t conv_side_st = n_gdp_blocks_ * conv_layer_e;
    const uint32_t conv_slot_st = 2u * conv_side_st;
    const uint32_t conv_snap_st = n_gdp_blocks_ * 4u * conv_layer_e;
    const uint32_t ssm_layer_e  = 24u * 64u * 128u;
    const uint32_t ssm_side_st  = n_gdp_blocks_ * ssm_layer_e;
    const uint32_t ssm_slot_st  = 2u * ssm_side_st;
    const uint32_t ssm_snap_st  = n_gdp_blocks_ * 4u * ssm_layer_e;

    const DirectTpcTensor t_conv_pool = dtbs(dummy, bf,  {CC, 3, 2, max_slots}, {1, CC, conv_side_st, conv_slot_st});
    const DirectTpcTensor t_conv_snap = dtbs(dummy, bf,  {CC, 3, 4, 8},         {1, CC, conv_layer_e, conv_snap_st});
    const DirectTpcTensor t_ssm_pool  = dtbs(dummy, f32, {128, 64, 24, 2, max_slots}, {1, 128, 8192, ssm_side_st, ssm_slot_st});
    const DirectTpcTensor t_ssm_snap  = dtbs(dummy, f32, {128, 64, 24, 4, 8},         {1, 128, 8192, ssm_layer_e, ssm_snap_st});

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    if (ffn_kind == 2) {
        // ---- Case A: Batched GDP + Shortcut MoE (4-Wave MME || TPC Overlap, 100% Strictly Monotonic SOBs!) ----
        const int s0 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.streams[0], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
                dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
                dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
                dtb(dbs_.xsc_bf, bf, {H, T_pad}), dtb(dbs_.xsc_f8, f8, {H, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
                dtb(dbs_.xsc_f32, f32, {H, T_pad}),
            };
            const int tags[] = {0, 2, 3, 24, 25, -1, -1, -1, -1, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
                   {2u * T_pad, 1, 1, 1, 1}, 0, std::min<uint32_t>(2u * T_pad, 24u), -1, s0, 0x2, tags);
        }
        const int s_sc = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "moe_gate"),  dbs_.xsc_f32, dummy, dbs_.rlogits, s0, s_sc, {-1, 26, -1, -1});
        pb.mme(batch_mme(T_pad, "moe_dn_f8"), dbs_.xsc_f8,  dummy, dbs_.lat,     -1, s_sc, {-1, 29, -1, -1});

        // OVERLAP WAVE 1: MME(gdp_qkvg_f8 + gdp_db) || TPC(route512 + rescale_q8 -> moe_planN -> moe_up_v32) -> s_up_qkvg
        const int s_up_qkvg = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "gdp_qkvg_f8"), dbs_.x_f8, dummy, dbs_.qkvg, -1, s_up_qkvg, {-1, 6, -1, -1});
        pb.mme(batch_mme(T_pad, "gdp_db"),      dbs_.x_bf, dummy, dbs_.db,   -1, s_up_qkvg, {-1, 9, -1, -1});

        const int s_rt = pb.alloc_sob();
        {
            const DirectTpcTensor tr[] = {
                dtb(dbs_.rlogits, f32, {E, T_pad}), dtb(dummy, f32, {E}),
                dtb(dbs_.top_idx, i32, {J, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
            };
            const int tags_r[] = {-1, 27, -1, -1};
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_b(mv_.routed_scale), {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s_sc, s_rt, 0x2, tags_r);

            const DirectTpcTensor tl[] = {
                dtb(dbs_.lat, bf, {L, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
                dtb(dummy, f32, {L}), dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
            };
            const int tags_l[] = {-1, -1, 30, -1, -1};
            pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {T_pad * 3u, 1, 1, 1, 1}, 0,
                   std::min<uint32_t>(T_pad * 3u, 24u), s_sc, s_rt, 0x2, tags_l);
        }
        const int s_pl = pb.alloc_sob();
        {
            const DirectTpcTensor tp[] = {
                dtb(dbs_.top_idx, i32, {J, T_pad}),
                dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
                dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
            };
            const int32_t tv_init = int32_t(T_pad);
            const int stags[] = {0};
            pb.tpc(isa_.at("m5_moe_planN_gaudi2"), tp, dsrf_b(tv_init), {1, 1, 1, 1, 1}, 0, 1, s_rt, s_pl, 0x2, {}, stags);
        }
        {
            const DirectTpcTensor tu[] = {
                dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
                dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
                dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
                dtb(dummy, u8, {F, L / 2, E}), dtb(dummy, u8, {F, L / 32, E}),
                dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
            };
            const int tags_u[] = {-1, -1, -1, -1, -1, -1, 37, 38, -1, -1};
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v32_gaudi2"), tu, dsrf_b(mv_.clamp_scale),
                   {24, 1, 1, 1, 1}, 0, 24u, s_pl, s_up_qkvg, 0x2, tags_u);
        }

        // Batched GDP Conv1d + SiLU -> Batched GDP Householder-3 Recurrence -> Gated Onorm + FP8 Quant
        const int s_cv = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.qkvg, bf, {QKVG, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {QKVG}),
                t_conv_pool, dtb(dummy, bf, {CC, 4}), dtb(dbs_.slot_meta, i32, {4, 8}),
                dtb(dbs_.qkv_c, bf, {CC, T_pad}), t_conv_snap,
            };
            const int tags[] = {-1, -1, 7, 16, 10, -1, -1, 17};
            struct { int32_t B, K, ss; } prm{int32_t(B_grid), 1, 0};
            const int stags[] = {1, 2, 3};
            pb.tpc(isa_.at("m5_gdp_conv_silu_batch_f8s_gaudi2"), ts, dsrf_b(prm),
                   {CC / 128u, 1, 1, 1, 1}, 0, 24u, s_up_qkvg, s_cv, 0x2, tags, stags);
        }
        const int s_rc = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                t_ssm_pool, dtb(dbs_.qkv_c, bf, {CC, T_pad}), dtb(dbs_.db, bf, {DB, T_pad}),
                dtb(dummy, f32, {24}), dtb(dummy, f32, {24}), dtb(dbs_.slot_meta, i32, {4, 8}),
                t_ssm_snap, dtb(dbs_.gdp_y, f32, {64, 24, T_pad}),
            };
            const int tags[] = {18, -1, -1, 11, 12, -1, 19, -1};
            struct { int32_t B, K, ss; } prm{int32_t(B_grid), 1, 0};
            const int stags[] = {1, 2, 3};
            pb.tpc(isa_.at("m5_gdp_recur_batch_f32_gaudi2"), ts, dsrf_b(prm),
                   {24u * B_grid, 1, 1, 1, 1}, 0, 24u, s_cv, s_rc, 0x2, tags, stags);
        }
        const int s_og = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.gdp_y, f32, {64, 24, T_pad}), dtb(dbs_.qkvg, bf, {QKVG, T_pad}),
                dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {QKVG}),
                dtb(dummy, bf, {ODIM}), dtb(dbs_.gdp_og_f8, f8, {ODIM, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, -1, -1, 8, 13, -1, -1};
            pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s_rc, s_og, 0x2, tags);
        }

        // OVERLAP WAVE 2: MME(gdp_wo_f8) || TPC(moe_dn_v32) -> s_md_wo
        const int s_md_wo = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "gdp_wo_f8"), dbs_.gdp_og_f8, dummy, dbs_.wo_raw, s_og, s_md_wo, {-1, 14, -1, -1});
        {
            const DirectTpcTensor td[] = {
                dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
                dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
                dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
                dtb(dummy, u8, {L, F / 2, E}), dtb(dummy, u8, {L, F / 32, E}),
                dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}),
            };
            const int tags_d[] = {-1, -1, -1, -1, -1, -1, 39, 40, -1};
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v32_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24u, s_og, s_md_wo, 0x2, tags_d);
        }

        // WideWrite(s_mid) -> WideReadNormF8(ffn)
        const int s_md = pb.alloc_sob();
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
            const DirectTpcTensor ts[] = {
                dtb(dbs_.streams[0], bf, {SW, T_pad}),
                dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(dbs_.streams[2], bf, {SW, T_pad}),
            };
            const int tags[] = {0, -1, -1, 15, -1, -1, 15, 4, 5, -1};
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_b(prm),
                   {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s_md_wo, s_md, 0x2, tags);
        }
        const int s_xf = pb.alloc_sob();
        {
            const DirectTpcTensor tf[] = {
                dtb(dbs_.streams[2], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
                dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, 20, 21, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tf, dsrf_b(mv_.rms_eps),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s_md, s_xf, 0x2, tags);
        }

        // OVERLAP WAVE 3: MME(sh_w1_f8) || TPC(moe_combine_norm_f8) -> s_mc_sh1
        const int s_mc_sh1 = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "sh_w1_f8"), dbs_.x_f8, dummy, dbs_.sh1, s_xf, s_mc_sh1, {-1, 33, -1, -1});
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
                dtb(dummy, bf, {L}), dtb(dbs_.comb_f8, f8, {L, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, -1, 28, -1, -1};
            pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s_xf, s_mc_sh1, 0x2, tags);
        }

        // OVERLAP WAVE 4: MME(moe_up_f8) || TPC(clamped_relu2_f8s_f8) -> s_mup_r2
        const int s_mup_r2 = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "moe_up_f8"), dbs_.comb_f8, dummy, dbs_.routed_raw, s_mc_sh1, s_mup_r2, {-1, 31, -1, -1});
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.sh1, bf, {F, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {F}),
                dtb(dbs_.sh1_f8, f8, {F, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, -1, 34, -1, -1};
            pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_b(mv_.clamp_scale),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s_mc_sh1, s_mup_r2, 0x2, tags);
        }

        const int s_sh2 = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "sh_w2_f8"), dbs_.sh1_f8, dummy, dbs_.sh2_raw, s_mup_r2, s_sh2, {-1, 35, -1, -1});
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 1};
            const DirectTpcTensor ts[] = {
                dtb(dbs_.streams[2], bf, {SW, T_pad}),
                dtb(dbs_.routed_raw, bf, {H, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dbs_.sh2_raw,    bf, {H, T_pad}), dtb(dbs_.sh1_sc,  f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(dbs_.streams[1], bf, {SW, T_pad}),
            };
            const int tags[] = {-1, -1, -1, 32, -1, -1, 36, 22, 23, 1};
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_b(prm),
                   {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s_sh2, -1, 0x2, tags);
        }

        P->prepare();
        auto& ref = *P;
        dec_b_gdp_plans_.emplace(key, std::move(P));
        return ref;
    }

    // ---- Case B: Batched GDP + None / Dense ----
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
        };
        const int tags[] = {0, 2, 3, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    }
    const int s1 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "gdp_qkvg_f8"), dbs_.x_f8, dummy, dbs_.qkvg, s0, s1, {-1, 6, -1, -1});
    pb.mme(batch_mme(T_pad, "gdp_db"),      dbs_.x_bf, dummy, dbs_.db,   -1, s1, {-1, 9, -1, -1});

    const int s3 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.qkvg, bf, {QKVG, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {QKVG}),
            t_conv_pool, dtb(dummy, bf, {CC, 4}), dtb(dbs_.slot_meta, i32, {4, 8}),
            dtb(dbs_.qkv_c, bf, {CC, T_pad}), t_conv_snap,
        };
        const int tags[] = {-1, -1, 7, 16, 10, -1, -1, 17};
        struct { int32_t B, K, ss; } prm{int32_t(B_grid), 1, 0};
        const int stags[] = {1, 2, 3};
        pb.tpc(isa_.at("m5_gdp_conv_silu_batch_f8s_gaudi2"), ts, dsrf_b(prm),
               {CC / 128u, 1, 1, 1, 1}, 0, 24u, s1, s3, 0x2, tags, stags);
    }
    const int s4 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            t_ssm_pool, dtb(dbs_.qkv_c, bf, {CC, T_pad}), dtb(dbs_.db, bf, {DB, T_pad}),
            dtb(dummy, f32, {24}), dtb(dummy, f32, {24}), dtb(dbs_.slot_meta, i32, {4, 8}),
            t_ssm_snap, dtb(dbs_.gdp_y, f32, {64, 24, T_pad}),
        };
        const int tags[] = {18, -1, -1, 11, 12, -1, 19, -1};
        struct { int32_t B, K, ss; } prm{int32_t(B_grid), 1, 0};
        const int stags[] = {1, 2, 3};
        pb.tpc(isa_.at("m5_gdp_recur_batch_f32_gaudi2"), ts, dsrf_b(prm),
               {24u * B_grid, 1, 1, 1, 1}, 0, 24u, s3, s4, 0x2, tags, stags);
    }
    const int s6 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.gdp_y, f32, {64, 24, T_pad}), dtb(dbs_.qkvg, bf, {QKVG, T_pad}),
            dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {QKVG}),
            dtb(dummy, bf, {ODIM}), dtb(dbs_.gdp_og_f8, f8, {ODIM, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}),
        };
        const int tags[] = {-1, -1, -1, 8, 13, -1, -1};
        pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s4, s6, 0x2, tags);
    }
    const int s7 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "gdp_wo_f8"), dbs_.gdp_og_f8, dummy, dbs_.wo_raw, s6, s7, {-1, 14, -1, -1});

    const int s8 = (ffn_kind == 0) ? -1 : pb.alloc_sob();
    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.gdp_og_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(s_mid_addr, bf, {SW, T_pad}),
        };
        const int tags[] = {0, -1, -1, 15, -1, -1, 15, 4, 5, s_mid_tag};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_b(prm),
               {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s7, s8, 0x2, tags);
    }

    if (ffn_kind == 1) {
        const int s9 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.streams[2], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
                dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, 20, 21, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s8, s9, 0x2, tags);
        }
        const int s10 = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "dense_w1_f8"), dbs_.x_f8, dummy, dbs_.sh1, s9, s10, {-1, 24, -1, -1});
        const int s12 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtb(dbs_.sh1, bf, {DF, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {DF}),
                dtb(dbs_.sh1_f8, f8, {DF, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}),
            };
            const int tags[] = {-1, -1, 25, -1, -1};
            pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_b(mv_.clamp_scale),
                   {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s10, s12, 0x2, tags);
        }
        const int s13 = pb.alloc_sob();
        pb.mme(batch_mme(T_pad, "dense_w2_f8"), dbs_.sh1_f8, dummy, dbs_.sh2_raw, s12, s13, {-1, 26, -1, -1});
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
            const DirectTpcTensor ts[] = {
                dtb(dbs_.streams[2], bf, {SW, T_pad}),
                dtb(dbs_.sh2_raw, bf, {H, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dbs_.sh2_raw, bf, {H, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
                dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(dbs_.streams[1], bf, {SW, T_pad}),
            };
            const int tags[] = {-1, -1, -1, 27, -1, -1, 27, 22, 23, 1};
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_b(prm),
                   {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s13, -1, 0x2, tags);
        }
    }

    P->prepare();
    auto& ref = *P;
    dec_b_gdp_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_mqa_batch_pre_moe(uint32_t T_pad, bool any_sparse, bool use_f8_ik) {
    const auto key = std::make_tuple(T_pad, any_sparse, use_f8_ik);
    auto it = dec_b_mqa_pre_plans_.find(key);
    if (it != dec_b_mqa_pre_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, E = 512, J = 10, L = 768, F = 4096, ID = 128, INH = 4;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const uint64_t dummy  = dbs_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tags:
    //  0: s_in, 1: attn_rl, 2: attn_nw, 3: sc_rl, 4: sc_nw
    //  5: idx_qnw, 6: idx_qnb, 7: idx_wq
    //  8: mqa_wqkv.q, 9: idx_wkw, 10: moe_dn.q, 11: moe_dn.s_int, 12: moe_gate, 13: moe_bias
    //  14: w1_wq, 15: w1_bs, 16: w2_wq, 17: w2_bs
    //  SRF tag 0: T_valid
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
            dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
            dtb(dbs_.xsc_bf, bf, {H, T_pad}), dtb(dbs_.xsc_f8, f8, {H, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
            dtb(dbs_.xsc_f32, f32, {H, T_pad}),
        };
        const int tags[] = {0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {2u * T_pad, 1, 1, 1, 1}, 0, std::min<uint32_t>(2u * T_pad, 24u), -1, s0, 0x2, tags);
    }

    int s_ln = -1;
    if (any_sparse) {
        s_ln = pb.alloc_sob();
        const DirectTpcTensor tln[] = {
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dummy, bf, {H}), dtb(dummy, bf, {H}),
            dtb(dbs_.mqa_iq_in, bf, {H, T_pad}),
        };
        const int tags[] = {-1, 5, 6, -1};
        pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_b(mv_.idx_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s0, s_ln, 0x2, tags);
    }

    const int s1 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "mqa_qkv_f8"), dbs_.x_f8,    dummy, dbs_.mqa_qkv, s0, s1, {-1, 8,  -1, -1});
    pb.mme(batch_mme(T_pad, "idx_wkw"),    dbs_.x_bf,    dummy, dbs_.mqa_ikw, -1, s1, {-1, 9,  -1, -1});
    pb.mme(batch_mme(T_pad, "moe_dn_f8"),  dbs_.xsc_f8,  dummy, dbs_.lat,     -1, s1, {-1, 10, -1, -1});
    pb.mme(batch_mme(T_pad, "moe_gate"),   dbs_.xsc_f32, dummy, dbs_.rlogits, -1, s1, {-1, 12, -1, -1});
    if (any_sparse) {
        pb.mme(batch_mme(T_pad, "idx_wq"), dbs_.mqa_iq_in, dummy, dbs_.mqa_iq, s_ln, s1, {-1, 7, -1, -1});
    }

    const int s_rt = pb.alloc_sob();
    {
        const DirectTpcTensor tr[] = {
            dtb(dbs_.rlogits, f32, {E, T_pad}), dtb(dummy, f32, {E}),
            dtb(dbs_.top_idx, i32, {J, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
        };
        const int tags_r[] = {-1, 13, -1, -1};
        pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_b(mv_.routed_scale),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s1, s_rt, 0x2, tags_r);

        const DirectTpcTensor tl[] = {
            dtb(dbs_.lat, bf, {L, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
            dtb(dummy, f32, {L}), dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
        };
        const int tags_l[] = {-1, -1, 11, -1, -1};
        pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {T_pad * 3u, 1, 1, 1, 1}, 0,
               std::min<uint32_t>(T_pad * 3u, 24u), s1, s_rt, 0x2, tags_l);

        if (any_sparse && use_f8_ik) {
            const DirectTpcTensor tiq[] = {
                dtb(dbs_.mqa_iq, bf, {INH * ID, T_pad}),
                dtb(dbs_.mqa_iq_f8, f8, {INH * ID, T_pad}),
                dtb(dbs_.mqa_iq_sc, f32, {INH, T_pad}),
            };
            pb.tpc(isa_.at("m5_iq_quant_f8_gaudi2"), tiq, {}, {2u * T_pad, 1, 1, 1, 1}, 0,
                   std::min<uint32_t>(2u * T_pad, 24u), s1, s_rt);
        }
    }

    const int s_pl = pb.alloc_sob();
    {
        const DirectTpcTensor tp[] = {
            dtb(dbs_.top_idx, i32, {J, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
        };
        const int32_t tv_init = int32_t(T_pad);
        const int stags[] = {0};
        pb.tpc(isa_.at("m5_moe_planN_gaudi2"), tp, dsrf_b(tv_init), {1, 1, 1, 1, 1}, 0, 1, s_rt, s_pl, 0x2, {}, stags);
    }

    const int s_up = pb.alloc_sob();
    {
        const DirectTpcTensor tu[] = {
            dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
            dtb(dummy, u8, {F, L / 2, E}), dtb(dummy, u8, {F, L / 32, E}),
            dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
        };
        const int tags_u[] = {-1, -1, -1, -1, -1, -1, 14, 15, -1, -1};
        pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v32_gaudi2"), tu, dsrf_b(mv_.clamp_scale),
               {24, 1, 1, 1, 1}, 0, 24u, s_pl, s_up, 0x2, tags_u);
    }
    {
        const DirectTpcTensor td[] = {
            dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
            dtb(dummy, u8, {L, F / 2, E}), dtb(dummy, u8, {L, F / 32, E}),
            dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}),
        };
        const int tags_d[] = {-1, -1, -1, -1, -1, -1, 16, 17, -1};
        pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v32_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24u, s_up, -1, 0x2, tags_d);
    }

    P->prepare();
    auto& ref = *P;
    dec_b_mqa_pre_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_mqa_slot_attn(uint32_t slot_pos, uint32_t K_slot, uint32_t S_bucket, bool use_f8_ik) {
    const auto key = std::make_tuple(slot_pos, K_slot, S_bucket, use_f8_ik);
    for (auto lit = dec_b_mqa_slot_lru_.begin(); lit != dec_b_mqa_slot_lru_.end(); ++lit) {
        if (*lit == key) {
            if (lit != dec_b_mqa_slot_lru_.begin())
                dec_b_mqa_slot_lru_.splice(dec_b_mqa_slot_lru_.begin(), dec_b_mqa_slot_lru_, lit);
            goto lru_ready;
        }
    }
    dec_b_mqa_slot_lru_.push_front(key);
lru_ready:
    if (auto it = dec_b_mqa_slot_plans_.find(key); it != dec_b_mqa_slot_plans_.end()) {
        return *it->second;
    }

    // Per-plan LRU capped at 24 plans (~6 MiB max): holds full B=8 Verify (K=4) + B=8 MTP Draft (K=1) + 8 spares,
    // and >= 3x max batch size B=8 so an active chain's plans can NEVER be evicted mid-batch!
    while (dec_b_mqa_slot_lru_.size() > 24u && dec_b_mqa_slot_lru_.back() != key) {
        const auto ev = dec_b_mqa_slot_lru_.back();
        dec_b_mqa_slot_lru_.pop_back();
        dec_b_mqa_slot_plans_.erase(ev);
    }

    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t QKV_D = 4608, ID = 128, INH = 4, D = 256, NH = 16;
    const std::string p = (K_slot == 1u) ? "d1_" : "v4_";
    const bool sparse   = (S_bucket > 2048u);
    const uint32_t t_off = slot_pos * K_slot;
    const uint64_t qkv_s  = dbs_.mqa_qkv    + uint64_t(t_off) * QKV_D * 2ull;
    const uint64_t xsc_s  = dbs_.x_sc       + uint64_t(t_off) * 4ull;
    const uint64_t ikw_s  = dbs_.mqa_ikw    + uint64_t(t_off) * (ID + INH) * 2ull;
    const uint64_t rows_s = dbs_.rows       + uint64_t(t_off) * 4ull;
    const uint64_t pos0_s = dbs_.slot_pos0  + uint64_t(slot_pos) * 256ull;
    const uint64_t iq_s   = dbs_.mqa_iq     + uint64_t(t_off) * INH * ID * 2ull;
    const uint64_t iqf8_s = dbs_.mqa_iq_f8  + uint64_t(t_off) * INH * ID;
    const uint64_t iqsc_s = dbs_.mqa_iq_sc  + uint64_t(t_off) * INH * 4ull;
    const uint64_t o_s    = dbs_.mqa_o      + uint64_t(t_off) * (NH * D) * 2ull;
    const uint64_t dummy  = dbs_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tags:
    //  0: mqa_wqkv.s_int, 1: idx_knw, 2: idx_knb
    //  3: kc, 4: vc, 5: ikc, 6: iks (if use_f8_ik)
    //  10 + k: ikc + offs[k] * ID * ik_elem_sz (if sparse)
    const int s1 = pb.alloc_sob();
    if (use_f8_ik) {
        const DirectTpcTensor tq[] = {
            dtb(qkv_s, bf, {QKV_D, K_slot}), dtb(xsc_s, f32, {1, K_slot}), dtb(dummy, f32, {QKV_D}),
            dtb(ikw_s, bf, {ID + INH, K_slot}), dtb(dummy, bf, {ID}), dtb(dummy, bf, {ID}),
            dtb(rows_s, i32, {K_slot}), dtb(dbs_.mqa_q, bf, {NH * D, K_slot}),
            dtb(dummy, bf, {D, kBatchCapVirt}), dtb(dummy, bf, {D, kBatchCapVirt}),
            dtb(dummy, f8, {ID, kBatchCapVirt}), dtb(dummy, f32, {kBatchCapVirt}),
        };
        const int tags[] = {-1, -1, 0, -1, 1, 2, -1, -1, 3, 4, 5, 6};
        pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_b(mv_.idx_eps),
               {K_slot * 37u, 1, 1, 1, 1}, 0, 24u, -1, s1, 0x2, tags);
    } else {
        const DirectTpcTensor tq[] = {
            dtb(qkv_s, bf, {QKV_D, K_slot}), dtb(xsc_s, f32, {1, K_slot}), dtb(dummy, f32, {QKV_D}),
            dtb(ikw_s, bf, {ID + INH, K_slot}), dtb(dummy, bf, {ID}), dtb(dummy, bf, {ID}),
            dtb(rows_s, i32, {K_slot}), dtb(dbs_.mqa_q, bf, {NH * D, K_slot}),
            dtb(dummy, bf, {D, kBatchCapVirt}), dtb(dummy, bf, {D, kBatchCapVirt}),
            dtb(dummy, bf, {ID, kBatchCapVirt}),
        };
        const int tags[] = {-1, -1, 0, -1, 1, 2, -1, -1, 3, 4, 5};
        pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_b(mv_.idx_eps),
               {K_slot * 37u, 1, 1, 1, 1}, 0, 24u, -1, s1, 0x2, tags);
    }

    if (!sparse) {
        const int s2 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "mqa_qk_" + std::to_string(S_bucket)), dbs_.mqa_q, dummy, dbs_.mqa_scores, s1, s2, {-1, 3, -1, -1});
        const int s3 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 1};
            const DirectTpcTensor ts[] = {
                dtb(dbs_.mqa_scores, bf, {S_bucket, NH * K_slot}), dtb(pos0_s, i32, {1}),
                dtb(dbs_.mqa_scores, bf, {S_bucket, NH * K_slot}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_b(prm),
                   {NH * K_slot, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * K_slot, 24u), s2, s3);
        }
        pb.mme(dec_mme_.at(p + "mqa_pv_" + std::to_string(S_bucket)), dbs_.mqa_scores, dummy, o_s, s3, -1, {-1, 4, -1, -1});
    } else {
        const auto chunks = b_idx_chunks_for(S_bucket);
        const size_t n_ch = chunks.size();
        const uint64_t sc4_base = dbs_.idx_sc4;
        const uint64_t sc4_stride = 4ull * INH * 65536ull * sizeof(float);
        const uint64_t isc_base = (uint64_t(K_slot) * S_bucket <= 4ull * 262144ull) ? dbs_.idx_isc : dec_idx_isc_.address();
        const float w_scale = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));

        std::vector<int> s_isc(n_ch), s_bsc(n_ch);
        std::vector<uint32_t> offs(n_ch);
        uint32_t cur_off = 0;
        for (size_t k = 0; k < n_ch; ++k) {
            offs[k] = cur_off;
            cur_off += chunks[k];
            s_isc[k] = pb.alloc_sob();
            s_bsc[k] = pb.alloc_sob();
        }
        auto emit_idx_mme = [&](size_t k, int wait_s) {
            const uint32_t sc = chunks[k];
            const uint64_t dst_sc = sc4_base + uint64_t(k & 1u) * sc4_stride;
            const std::string nm = p + (use_f8_ik ? "idx_sc_f8_" : "idx_sc_") + std::to_string(sc);
            pb.mme(dec_mme_.at(nm), use_f8_ik ? iqf8_s : iq_s, dummy, dst_sc, wait_s, s_isc[k],
                   {-1, int(10 + k), -1, -1});
        };
        auto emit_idx_tpc = [&](size_t k) {
            const uint32_t sc = chunks[k];
            const uint64_t src_sc = sc4_base + uint64_t(k & 1u) * sc4_stride;
            struct { float ws; int32_t off; } prm{w_scale, int32_t(offs[k])};
            if (use_f8_ik) {
                const DirectTpcTensor ts[] = {
                    dtb(src_sc, f32, {sc, INH, K_slot}), dtb(ikw_s, bf, {ID + INH, K_slot}),
                    dtb(iqsc_s, f32, {INH, K_slot}), dtb(dummy, f32, {kBatchCapVirt}),
                    dtb(pos0_s, i32, {1}), dtb(isc_base, f32, {S_bucket, K_slot}),
                };
                const int tags_s[] = {-1, -1, -1, 6, -1, -1};
                pb.tpc(isa_.at("m5_idx_score_off_f8_gaudi2"), ts, dsrf_b(prm),
                       {sc / 64u, K_slot, 1, 1, 1}, 0, 24u, s_isc[k], s_bsc[k], 0x2, tags_s);
            } else {
                const DirectTpcTensor ts[] = {
                    dtb(src_sc, f32, {sc, INH, K_slot}), dtb(ikw_s, bf, {ID + INH, K_slot}),
                    dtb(pos0_s, i32, {1}), dtb(isc_base, f32, {S_bucket, K_slot}),
                };
                pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_b(prm),
                       {sc / 64u, K_slot, 1, 1, 1}, 0, 24u, s_isc[k], s_bsc[k]);
            }
        };

        emit_idx_mme(0, s1);
        if (n_ch >= 2) emit_idx_mme(1, -1);
        emit_idx_tpc(0);
        if (n_ch >= 2) emit_idx_tpc(1);
        for (size_t k = 2; k < n_ch; ++k) {
            emit_idx_mme(k, s_bsc[k - 2]);
            emit_idx_tpc(k);
        }

        const DirectTpcTensor ttk[] = {
            dtb(isc_base, f32, {S_bucket, K_slot}), dtb(pos0_s, i32, {1}),
            dtb(dbs_.mqa_tk_hist, i32, {4096, 24}), dtb(dbs_.mqa_tk_meta, i32, {128, 4}),
            dtb(dbs_.mqa_tk_cand, i32, {2048, 24}), dtb(dbs_.mqa_top_idx, i32, {2048, K_slot}),
        };
        const int s_tk0 = pb.alloc_sob(), s_tk1 = pb.alloc_sob(), s_tk2 = pb.alloc_sob();
        const int s_tk3 = pb.alloc_sob(), s_tk4 = pb.alloc_sob(), s_tk5 = pb.alloc_sob();
        const int32_t m0 = 0, m1 = 1, m2 = 2, m3 = 3, m4 = 4, m5 = 5;
        const uint32_t k_tpcs = std::min<uint32_t>(K_slot, 24u);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m0), {24, 1, 1, 1, 1},     0, 24u,    s_bsc.back(), s_tk0);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m1), {K_slot, 1, 1, 1, 1}, 0, k_tpcs, s_tk0,        s_tk1);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m2), {24, 1, 1, 1, 1},     0, 24u,    s_tk1,        s_tk2);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m3), {K_slot, 1, 1, 1, 1}, 0, k_tpcs, s_tk2,        s_tk3);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m4), {24, 1, 1, 1, 1},     0, 24u,    s_tk3,        s_tk4);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_b(m5), {K_slot, 1, 1, 1, 1}, 0, k_tpcs, s_tk4,        s_tk5);

        const int s_gath = pb.alloc_sob();
        {
            const DirectTpcTensor tg[] = {
                dtb(dbs_.mqa_top_idx, i32, {2048, K_slot}),
                dtb(dummy, bf, {D, kBatchCapVirt}), dtb(dummy, bf, {D, kBatchCapVirt}),
                dtb(dbs_.mqa_k_sel, bf, {D, 2048, K_slot}), dtb(dbs_.mqa_v_sel, bf, {D, 2048, K_slot}),
            };
            const int tags_g[] = {-1, 3, 4, -1, -1};
            pb.tpc(isa_.at("m5_mqa_gather_kv_gaudi2"), tg, {}, {256, K_slot, 1, 1, 1}, 0, 24u, s_tk5, s_gath, 0x2, tags_g);
        }

        const int s_qk = pb.alloc_sob();
        const auto& t_qk2k = dec_mme_.at("d1_mqa_qk_2048");
        const auto& t_pv2k = dec_mme_.at("d1_mqa_pv_2048");
        for (uint32_t t = 0; t < K_slot; ++t) {
            pb.mme(t_qk2k,
                   dbs_.mqa_q + uint64_t(t) * 4096ull * 2ull,
                   dbs_.mqa_k_sel + uint64_t(t) * 2048ull * D * 2ull,
                   dbs_.mqa_scores + uint64_t(t) * NH * 2048ull * 2ull,
                   t == 0 ? s_gath : -1, s_qk);
        }
        const int s5 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 0};
            const DirectTpcTensor ts[] = {
                dtb(dbs_.mqa_scores, bf, {2048, NH * K_slot}), dtb(pos0_s, i32, {1}),
                dtb(dbs_.mqa_scores, bf, {2048, NH * K_slot}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_b(prm),
                   {NH * K_slot, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * K_slot, 24u), s_qk, s5);
        }
        for (uint32_t t = 0; t < K_slot; ++t) {
            pb.mme(t_pv2k,
                   dbs_.mqa_scores + uint64_t(t) * NH * 2048ull * 2ull,
                   dbs_.mqa_v_sel + uint64_t(t) * 2048ull * D * 2ull,
                   o_s + uint64_t(t) * 4096ull * 2ull,
                   t == 0 ? s5 : -1, -1);
        }
    }

    P->prepare();
    auto& ref = *P;
    dec_b_mqa_slot_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_mqa_batch_post(uint32_t T_pad) {
    auto it = dec_b_mqa_post_plans_.find(T_pad);
    if (it != dec_b_mqa_post_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const uint32_t H = 3072, SW = 9216, NH = 16, D = 256, J = 10, L = 768, F = 4096;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const uint64_t dummy  = dbs_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tags:
    //  0: s_in, 1: s_out
    //  2: mqa_wo.q, 3: mqa_wo.s_int, 4: attn_wl, 5: attn_rt
    //  6: moe_norm, 7: moe_up.q, 8: moe_up.s_int
    //  9: ffn_rl, 10: ffn_nw, 11: ffn_wl, 12: ffn_rt
    //  13: sh_w1.q, 14: sh_w1.s_int, 15: sh_w2.q, 16: sh_w2.s_int
    const int s1 = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtb(dbs_.mqa_o, bf, {NH * D, T_pad}), dtb(dbs_.mqa_o_f8, f8, {NH * D, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s1);

        const DirectTpcTensor tc[] = {
            dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
            dtb(dummy, bf, {L}), dtb(dbs_.comb_f8, f8, {L, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}),
        };
        const int tags_c[] = {-1, -1, 6, -1, -1};
        pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), tc, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s1, 0x2, tags_c);
    }

    const int s2 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w2_f8"),  dbs_.mqa_o_f8, dummy, dbs_.wo_raw,     s1, s2, {-1, 2, -1, -1});
    pb.mme(batch_mme(T_pad, "moe_up_f8"), dbs_.comb_f8,  dummy, dbs_.routed_raw, -1, s2, {-1, 7, -1, -1});

    const int s3 = pb.alloc_sob();
    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor tw[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(dbs_.streams[2], bf, {SW, T_pad}),
        };
        const int tags[] = {0, -1, -1, 3, -1, -1, 3, 4, 5, -1};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_b(prm),
               {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s2, s3, 0x2, tags);
    }

    const int s4 = pb.alloc_sob();
    {
        const DirectTpcTensor tf[] = {
            dtb(dbs_.streams[2], bf, {SW, T_pad}), dtb(dummy, f32, {3}), dtb(dummy, bf, {H}),
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
        };
        const int tags[] = {-1, 9, 10, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tf, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s3, s4, 0x2, tags);
    }

    const int s5 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w1_f8"), dbs_.x_f8, dummy, dbs_.sh1, s4, s5, {-1, 13, -1, -1});

    const int s6 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.sh1, bf, {F, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(dummy, f32, {F}),
            dtb(dbs_.sh1_f8, f8, {F, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}),
        };
        const int tags[] = {-1, -1, 14, -1, -1};
        pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_b(mv_.clamp_scale),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s5, s6, 0x2, tags);
    }

    const int s7 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w2_f8"), dbs_.sh1_f8, dummy, dbs_.sh2_raw, s6, s7, {-1, 15, -1, -1});

    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 1};
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[2], bf, {SW, T_pad}),
            dtb(dbs_.routed_raw, bf, {H, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dbs_.sh2_raw,    bf, {H, T_pad}), dtb(dbs_.sh1_sc,  f32, {1, T_pad}), dtb(dummy, f32, {H}),
            dtb(dummy, f32, {3}), dtb(dummy, f32, {3}), dtb(dbs_.streams[1], bf, {SW, T_pad}),
        };
        const int tags[] = {-1, -1, -1, 8, -1, -1, 16, 11, 12, 1};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_b(prm),
               {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s7, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    dec_b_mqa_post_plans_.emplace(T_pad, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_batch_head(uint32_t T_pad, int head_mode, bool export_hf) {
    const auto key = std::make_tuple(T_pad, head_mode, export_hf);
    auto it = dec_b_head_plans_.find(key);
    if (it != dec_b_head_plans_.end()) return *it->second;

    const bool use_f8 = mv_.use_fp8_lm && (head_mode != 0) && (mv_.lm_head_f8.q != 0);
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, V = 262144;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const uint64_t dummy  = dbs_.h_final;

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tags: 0: s_in, 1: hf_out, 2: lg_dst
    const int s0 = pb.alloc_sob();
    if (use_f8) {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}), dtb(mv_.ro_rl, f32, {3}), dtb(mv_.final_nw, bf, {H}),
            dtb(dummy, bf, {H, T_pad}), dtb(dbs_.h_final_f8, f8, {H, T_pad}), dtb(dbs_.h_final_sc, f32, {1, T_pad}),
        };
        const int tags[] = {0, -1, -1, 1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    } else {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.streams[0], bf, {SW, T_pad}), dtb(mv_.ro_rl, f32, {3}), dtb(mv_.final_nw, bf, {H}),
            dtb(dummy, bf, {H, T_pad}),
        };
        const int tags[] = {0, -1, -1, 1};
        pb.tpc(isa_.at("m5_wide_read_norm_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    }

    if (head_mode == 0) {
        pb.mme(batch_mme(T_pad, "lmhead_bf16"), dummy, mv_.lm_head_bf16, dummy, s0, -1, {1, -1, 2, -1});
    } else {
        const int s1 = pb.alloc_sob();
        if (use_f8) pb.mme(batch_mme(T_pad, "lmhead_f8"),   dbs_.h_final_f8, mv_.lm_head_f8.q, dummy, s0, s1, {-1, -1, 2, -1});
        else        pb.mme(batch_mme(T_pad, "lmhead_bf16"), dummy,           mv_.lm_head_bf16, dummy, s0, s1, {1,  -1, 2, -1});

        if (head_mode == 2) {
            const uint32_t P_part = (T_pad <= 4u) ? 6u : 3u;
            const uint64_t wsc_addr = use_f8 ? mv_.lm_head_f8.s_lin : dbs_.h_final_sc;
            const DirectTpcTensor tk[] = {
                dtb(dummy,                    f32, {V, T_pad}),
                dtb(wsc_addr,                 f32, {V}),
                dtb(dbs_.h_final_sc,          f32, {1, T_pad}),
                dtb(dec_topk_val_.address(),  f32, {256, P_part, T_pad}),
                dtb(dec_topk_idx_.address(),  i32, {256, P_part, T_pad}),
                dtb(dec_topk_meta_.address(), f32, {64,  P_part, T_pad}),
            };
            const int tags_k[] = {2, -1, -1, -1, -1, -1};
            struct { int32_t use_wsc, P; } pk{use_f8 ? 1 : 0, int32_t(P_part)};
            const uint32_t grid_k = P_part * T_pad;
            pb.tpc(isa_.at("m5_logits_topk_f32_gaudi2"), tk, dsrf_b(pk),
                   {grid_k, 1, 1, 1, 1}, 0, std::min<uint32_t>(grid_k, 24u), s1, -1, 0x2, tags_k);
        } else {
            const int s2 = pb.alloc_sob();
            const uint64_t wsc_addr = use_f8 ? mv_.lm_head_f8.s_lin : dbs_.h_final_sc;
            const DirectTpcTensor ta[] = {
                dtb(dummy, f32, {V, T_pad}), dtb(wsc_addr, f32, {V}),
                dtb(dbs_.part_val, f32, {24, T_pad}), dtb(dbs_.part_idx, i32, {24, T_pad}),
                dtb(dbs_.argmax, i32, {T_pad}),
            };
            const int tags_a[] = {2, -1, -1, -1, -1};
            struct { int32_t mode, use_wsc; } p0{0, use_f8 ? 1 : 0}, p1{1, 0};
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_b(p0), {24, 1, 1, 1, 1}, 0, 24u, s1, s2, 0x2, tags_a);
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_b(p1), {1,  1, 1, 1, 1}, 0, 1u,  s2, -1, 0x2, tags_a);
        }
    }

    P->prepare();
    auto& ref = *P;
    dec_b_head_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::run_decode_batch(std::span<const int32_t> tokens,
                                      const M5DirectBatchView& bv,
                                      bool want_logits,
                                      std::vector<float>* logits_out,
                                      int32_t* argmax_out,
                                      M5TopKPart* topk_out) {
    if (!batch_decode_ready_ || bv.B == 0 || bv.B > 8u || (bv.K_slot != 1u && bv.K_slot != 4u))
        throw std::logic_error("m5_direct_batch: invalid batch params or not ready");
    const uint32_t T_valid = bv.B * bv.K_slot;
    if (tokens.size() != T_valid)
        throw std::logic_error("m5_direct_batch: tokens.size() != B * K_slot");

    const uint32_t T_pad = pick_batch_T_pad(T_valid);
    bool use_f8_ik = fp8_ik_ready_ && (bv.slots[0].iks != nullptr);
    bool any_sparse = false;
    std::array<uint32_t, 8> slot_sb{};
    for (uint32_t s = 0; s < bv.B; ++s) {
        const auto& sl = bv.slots[s];
        const uint32_t avail = sl.pos + bv.K_slot;
        if (avail > 1048576u)
            throw std::logic_error("m5_direct_batch: avail > 1048576");
        slot_sb[s] = b_kv_bucket(avail);
        if (slot_sb[s] > 2048u) {
            any_sparse = true;
            if (sl.cap < slot_sb[s])
                throw std::logic_error("m5_direct_batch: slot KV cap < indexer bucket");
        }
        if ((sl.iks != nullptr) != use_f8_ik) use_f8_ik = false;
    }

    const bool want_tk   = (topk_out != nullptr) && topk_ready_;
    const bool need_lg   = !want_tk && want_logits && (logits_out != nullptr);
    const int head_mode  = want_tk ? 2 : (need_lg ? 0 : 1);

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Upload toks, rows, slot_meta, and 256B-aligned slot_pos0 in ONE scatter H2D!
    int32_t h_toks[32] = {};
    int32_t h_rows[32] = {};
    int32_t h_meta[8 * 4] = {};
    alignas(64) int32_t h_pos0[8 * 64] = {};
    for (uint32_t t = 0; t < T_pad; ++t) {
        h_toks[t] = (t < T_valid) ? tokens[t] : tokens[0];
        h_rows[t] = -1;
    }
    for (uint32_t b = 0; b < 8u; ++b) {
        if (b < bv.B) {
            const auto& sl = bv.slots[b];
            h_meta[b * 4 + 0] = sl.slot_id;
            h_meta[b * 4 + 1] = sl.in_side;
            h_meta[b * 4 + 2] = sl.out_side;
            h_meta[b * 4 + 3] = int32_t(bv.K_slot);
            h_pos0[b * 64]    = int32_t(sl.pos);
            for (uint32_t k = 0; k < bv.K_slot; ++k) {
                h_rows[b * bv.K_slot + k] = int32_t(sl.pos + k);
            }
        } else {
            h_meta[b * 4 + 0] = -1;
            h_meta[b * 4 + 1] = 0;
            h_meta[b * 4 + 2] = 0;
            h_meta[b * 4 + 3] = 0;
            h_pos0[b * 64]    = 0;
        }
    }
    const DirectRuntime::PdmaH2D h2d[] = {
        {h_toks, dbs_.toks,      uint32_t(T_pad * sizeof(int32_t))},
        {h_rows, dbs_.rows,      uint32_t(T_pad * sizeof(int32_t))},
        {h_meta, dbs_.slot_meta, uint32_t(sizeof(h_meta))},
        {h_pos0, dbs_.slot_pos0, uint32_t(bv.B * 256u)},
    };
    rt_->pdma_h2d_scatter_sync(h2d);

    // 2. Execute 40 blocks in 8 MQA-bounded hardware chains (layer-shared plans, zero alias within a chain!)
    constexpr uint64_t kConvLayerB = 3ull * 16896ull * 2ull;
    constexpr uint64_t kSsmLayerB  = 24ull * 64ull * 128ull * 4ull;
    const uint64_t ik_elem_sz = use_f8_ik ? 1ull : 2ull;

    std::vector<DirectPlan*> seg;
    seg.reserve(16);
    seg.push_back(&get_dec_batch_embed(T_pad));

    int cur_side = 0;
    uint32_t seg_gdp = 0;
    for (uint32_t b = 0; b < mv_.blocks.size(); ++b) {
        const auto& blk = mv_.blocks[b];
        const uint64_t s_in  = dbs_.streams[cur_side];
        const uint64_t s_out = dbs_.streams[cur_side ^ 1];
        const bool is_last_block = (b + 1 == mv_.blocks.size());

        if (blk.is_gdp) {
            const uint32_t gi = uint32_t(blk.mixer_idx);
            auto& pl = get_dec_gdp_batch_block(T_pad, seg_gdp++, blk.ffn_kind, bv.max_slots);
            pl.patch_addr(0,  s_in);
            pl.patch_addr(1,  s_out);
            pl.patch_addr(2,  blk.attn_rl);
            pl.patch_addr(3,  blk.attn_nw);
            pl.patch_addr(4,  blk.attn_wl);
            pl.patch_addr(5,  blk.attn_rt);
            pl.patch_addr(6,  blk.gdp_wqkvg.q);
            pl.patch_addr(7,  blk.gdp_wqkvg.s_int);
            pl.patch_addr(8,  blk.gdp_wqkvg.s_lin);
            pl.patch_addr(9,  blk.gdp_wdb);
            pl.patch_addr(10, blk.gdp_conv);
            pl.patch_addr(11, blk.gdp_alog);
            pl.patch_addr(12, blk.gdp_dtb);
            pl.patch_addr(13, blk.gdp_onorm);
            pl.patch_addr(14, blk.gdp_wo.q);
            pl.patch_addr(15, blk.gdp_wo.s_int);
            pl.patch_addr(16, bv.gdp_conv_pool + uint64_t(gi) * kConvLayerB);
            pl.patch_addr(17, bv.save_snaps ? (bv.gdp_conv_snap + uint64_t(gi) * 4ull * kConvLayerB) : bv.gdp_conv_pool);
            pl.patch_addr(18, bv.gdp_ssm_pool  + uint64_t(gi) * kSsmLayerB);
            pl.patch_addr(19, bv.save_snaps ? (bv.gdp_ssm_snap  + uint64_t(gi) * 4ull * kSsmLayerB)  : bv.gdp_ssm_pool);
            pl.patch_srf(1, bv.B);
            pl.patch_srf(2, bv.K_slot);
            pl.patch_srf(3, bv.save_snaps ? 1u : 0u);

            if (blk.ffn_kind != 0) {
                pl.patch_addr(20, blk.ffn_rl);
                pl.patch_addr(21, blk.ffn_nw);
                pl.patch_addr(22, blk.ffn_wl);
                pl.patch_addr(23, blk.ffn_rt);
            }
            if (blk.ffn_kind == 1) {
                pl.patch_addr(24, blk.ffn_w1.q);
                pl.patch_addr(25, blk.ffn_w1.s_int);
                pl.patch_addr(26, blk.ffn_w2.q);
                pl.patch_addr(27, blk.ffn_w2.s_int);
            } else if (blk.ffn_kind == 2) {
                pl.patch_addr(24, blk.sc_rl);
                pl.patch_addr(25, blk.sc_nw);
                pl.patch_addr(26, blk.moe_gate);
                pl.patch_addr(27, blk.moe_bias);
                pl.patch_addr(28, blk.moe_norm);
                pl.patch_addr(29, blk.moe_dn.q);
                pl.patch_addr(30, blk.moe_dn.s_int);
                pl.patch_addr(31, blk.moe_up.q);
                pl.patch_addr(32, blk.moe_up.s_int);
                pl.patch_addr(33, blk.sh_w1.q);
                pl.patch_addr(34, blk.sh_w1.s_int);
                pl.patch_addr(35, blk.sh_w2.q);
                pl.patch_addr(36, blk.sh_w2.s_int);
                pl.patch_addr(37, blk.w1_wq);
                pl.patch_addr(38, blk.w1_bs);
                pl.patch_addr(39, blk.w2_wq);
                pl.patch_addr(40, blk.w2_bs);
                pl.patch_srf(0, T_valid);
            }
            seg.push_back(&pl);
        } else {
            const uint32_t mi = uint32_t(blk.mixer_idx);
            auto& pre = get_dec_mqa_batch_pre_moe(T_pad, any_sparse, use_f8_ik);
            pre.patch_addr(0,  s_in);
            pre.patch_addr(1,  blk.attn_rl);
            pre.patch_addr(2,  blk.attn_nw);
            pre.patch_addr(3,  blk.sc_rl);
            pre.patch_addr(4,  blk.sc_nw);
            if (any_sparse) {
                pre.patch_addr(5, blk.idx_qnw);
                pre.patch_addr(6, blk.idx_qnb);
                pre.patch_addr(7, blk.idx_wq);
            }
            pre.patch_addr(8,  blk.mqa_wqkv.q);
            pre.patch_addr(9,  blk.idx_wkw);
            pre.patch_addr(10, blk.moe_dn.q);
            pre.patch_addr(11, blk.moe_dn.s_int);
            pre.patch_addr(12, blk.moe_gate);
            pre.patch_addr(13, blk.moe_bias);
            pre.patch_addr(14, blk.w1_wq);
            pre.patch_addr(15, blk.w1_bs);
            pre.patch_addr(16, blk.w2_wq);
            pre.patch_addr(17, blk.w2_bs);
            pre.patch_srf(0, T_valid);
            seg.push_back(&pre);

            for (uint32_t s = 0; s < bv.B; ++s) {
                const auto& sl = bv.slots[s];
                auto& sa = get_dec_mqa_slot_attn(s, bv.K_slot, slot_sb[s], use_f8_ik);
                sa.patch_addr(0, blk.mqa_wqkv.s_int);
                sa.patch_addr(1, blk.idx_knw);
                sa.patch_addr(2, blk.idx_knb);
                sa.patch_addr(3, sl.kc[mi]);
                sa.patch_addr(4, sl.vc[mi]);
                sa.patch_addr(5, sl.ikc[mi]);
                if (use_f8_ik) sa.patch_addr(6, sl.iks[mi]);
                if (slot_sb[s] > 2048u) {
                    const auto chunks = b_idx_chunks_for(slot_sb[s]);
                    uint32_t off = 0;
                    for (size_t k = 0; k < chunks.size(); ++k) {
                        sa.patch_addr(int(10 + k), sl.ikc[mi] + uint64_t(off) * 128ull * ik_elem_sz);
                        off += chunks[k];
                    }
                }
                seg.push_back(&sa);
            }

            auto& post = get_dec_mqa_batch_post(T_pad);
            post.patch_addr(0,  s_in);
            post.patch_addr(1,  s_out);
            post.patch_addr(2,  blk.mqa_wo.q);
            post.patch_addr(3,  blk.mqa_wo.s_int);
            post.patch_addr(4,  blk.attn_wl);
            post.patch_addr(5,  blk.attn_rt);
            post.patch_addr(6,  blk.moe_norm);
            post.patch_addr(7,  blk.moe_up.q);
            post.patch_addr(8,  blk.moe_up.s_int);
            post.patch_addr(9,  blk.ffn_rl);
            post.patch_addr(10, blk.ffn_nw);
            post.patch_addr(11, blk.ffn_wl);
            post.patch_addr(12, blk.ffn_rt);
            post.patch_addr(13, blk.sh_w1.q);
            post.patch_addr(14, blk.sh_w1.s_int);
            post.patch_addr(15, blk.sh_w2.q);
            post.patch_addr(16, blk.sh_w2.s_int);
            seg.push_back(&post);

            if (is_last_block) {
                const uint64_t hf_out = (bv.export_h_final && bv.h_final_dst != 0) ? bv.h_final_dst : dbs_.h_final;
                auto& hd = get_dec_batch_head(T_pad, head_mode, bv.export_h_final);
                hd.patch_addr(0, s_out);
                hd.patch_addr(1, hf_out);
                hd.patch_addr(2, bv.logits_dst);
                seg.push_back(&hd);
            }

            rt_->run_chain(seg);
            seg.clear();
            seg_gdp = 0;
        }
        cur_side ^= 1;
    }

    // Flush final trailing GDP segment (if model ended on GDP instead of MQA) + Head
    if (!seg.empty()) {
        const uint64_t hf_out = (bv.export_h_final && bv.h_final_dst != 0) ? bv.h_final_dst : dbs_.h_final;
        auto& hd = get_dec_batch_head(T_pad, head_mode, bv.export_h_final);
        hd.patch_addr(0, dbs_.streams[cur_side]);
        hd.patch_addr(1, hf_out);
        hd.patch_addr(2, bv.logits_dst);
        seg.push_back(&hd);
        rt_->run_chain(seg);
        seg.clear();
    }

    // 3. Download results for valid tokens 0..T_valid-1
    if (want_tk) {
        download_topk_parts(T_pad, T_valid, topk_out);
        if (argmax_out) {
            for (uint32_t i = 0; i < T_valid; ++i) {
                int32_t best_id = 0;
                float best_v = -3.402823466e+38f;
                for (uint32_t k = 0; k < topk_out[i].n_cands; ++k) {
                    const float v = topk_out[i].val[k];
                    const int32_t id = topk_out[i].idx[k];
                    if (v > best_v || (v == best_v && id < best_id)) { best_v = v; best_id = id; }
                }
                argmax_out[i] = best_id;
            }
        }
    } else if (need_lg) {
        const size_t n_elems = size_t(T_valid) * 262144ull;
        logits_out->resize(n_elems);
        rt_->download_sync(bv.logits_dst, logits_out->data(), n_elems * sizeof(float));
        if (argmax_out) {
            for (uint32_t i = 0; i < T_valid; ++i) {
                const float* lp = logits_out->data() + size_t(i) * 262144ull;
                argmax_out[i] = int32_t(std::max_element(lp, lp + 262144ull) - lp);
            }
        }
    } else if (argmax_out) {
        rt_->pdma_d2h_sync(dbs_.argmax, argmax_out, T_valid * sizeof(int32_t));
    }

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---- Multi-Slot Batched MTP.L0 Drafting (B = 1..8, T_pad in {4, 8}) ----

DirectPlan& Mistral5Direct::get_dec_mtp_batch_pre(uint32_t T_pad, bool any_sparse, bool use_f8_ik,
                                                  bool use_slot_idx, bool want_argmax) {
    const auto key = std::make_tuple(T_pad, any_sparse, use_f8_ik, use_slot_idx, want_argmax);
    auto it = dec_b_mtp_pre_plans_.find(key);
    if (it != dec_b_mtp_pre_plans_.end()) return *it->second;

    const auto& mtp = mv_.mtp;
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t H = 3072, V = 262144, E = 512, J = 10, L = 768, F = 4096, ID = 128, INH = 4;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const std::string lin_nm = (T_pad == 4u) ? "mtp_lin_4_f8" : "mtp_lin_8_f8";
    const uint64_t dummy = dbs_.h_final;

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tag 0: h_in_addr; SRF tag 0: B (valid count for moe_planN)
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(mv_.embed, bf, {H, V}), dtb(dbs_.toks, i32, {T_pad}), dtb(dummy, bf, {H, 32}),
            dtb(mtp.norm_e, bf, {H}), dtb(mtp.norm_h, bf, {H}), dtb(dbs_.slot_meta, i32, {4, 8}),
            dtb(dbs_.mtp_eh_f8, f8, {2 * H, T_pad}), dtb(dbs_.mtp_eh_sc, f32, {1, T_pad}),
        };
        const int tags0[] = {-1, -1, 0, -1, -1, -1, -1, -1};
        struct { float eps; int32_t use_si; } prm{mv_.rms_eps, use_slot_idx ? 1 : 0};
        pb.tpc(isa_.at("m5_mtp_in_batch_f8_gaudi2"), ts, dsrf_b(prm),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags0);
    }
    const int s1 = pb.alloc_sob();
    pb.mme(dec_mme_.at(lin_nm), dbs_.mtp_eh_f8, mtp.linear.q, dbs_.wo_raw, s0, s1);

    const int s2a = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.mtp_eh_sc, f32, {1, T_pad}), dtb(mtp.linear.s_int, f32, {H}),
            dtb(mtp.attn_nw, bf, {H}), dtb(mtp.sc_nw, bf, {H}),
            dtb(dbs_.mtp_res0, bf, {H, T_pad}),
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
            dtb(dbs_.xsc_bf, bf, {H, T_pad}), dtb(dbs_.xsc_f8, f8, {H, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_mtp_res_dual_norm_f8_gaudi2"), ts, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s1, s2a);
    }

    if (!want_argmax) {
        pb.mme(batch_mme(T_pad, "mqa_qkv_f8"), dbs_.x_f8, mtp.mqa_wqkv.q, dbs_.mqa_qkv, s2a, -1);
        pb.mme(batch_mme(T_pad, "idx_wkw"),    dbs_.x_bf, mtp.idx_wkw,    dbs_.mqa_ikw, -1,  -1);
        P->prepare();
        auto& ref = *P;
        dec_b_mtp_pre_plans_.emplace(key, std::move(P));
        return ref;
    }

    const int s2b = pb.alloc_sob();
    {
        const DirectTpcTensor tf[] = {dtb(dbs_.xsc_bf, bf, {H, T_pad}), dtb(dbs_.xsc_f32, f32, {H, T_pad})};
        pb.tpc(isa_.at("m5_bf16_to_f32_gaudi2"), tf, {}, {T_pad * (H / 128u), 1, 1, 1, 1}, 0, 24u, s2a, s2b);
    }
    int s_ln = -1;
    if (any_sparse) {
        s_ln = pb.alloc_sob();
        const DirectTpcTensor tln[] = {
            dtb(dbs_.x_bf, bf, {H, T_pad}), dtb(mtp.idx_qnw, bf, {H}), dtb(mtp.idx_qnb, bf, {H}),
            dtb(dbs_.mqa_iq_in, bf, {H, T_pad}),
        };
        pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_b(mv_.idx_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s2b, s_ln);
    }

    const int s3 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "mqa_qkv_f8"), dbs_.x_f8,    mtp.mqa_wqkv.q, dbs_.mqa_qkv, s2a, s3);
    pb.mme(batch_mme(T_pad, "idx_wkw"),    dbs_.x_bf,    mtp.idx_wkw,    dbs_.mqa_ikw, -1,  s3);
    pb.mme(batch_mme(T_pad, "moe_dn_f8"),  dbs_.xsc_f8,  mtp.moe_dn.q,   dbs_.lat,     -1,  s3);
    pb.mme(batch_mme(T_pad, "moe_gate"),   dbs_.xsc_f32, mtp.moe_gate,   dbs_.rlogits, s2b, s3);
    if (any_sparse) {
        pb.mme(batch_mme(T_pad, "idx_wq"), dbs_.mqa_iq_in, mtp.idx_wq, dbs_.mqa_iq, s_ln, s3);
    }

    const int s_rt = pb.alloc_sob();
    {
        const DirectTpcTensor tr[] = {
            dtb(dbs_.rlogits, f32, {E, T_pad}), dtb(mtp.moe_bias, f32, {E}),
            dtb(dbs_.top_idx, i32, {J, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
        };
        pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_b(mv_.routed_scale), {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s3, s_rt);

        const DirectTpcTensor tl[] = {
            dtb(dbs_.lat, bf, {L, T_pad}), dtb(dbs_.xsc_sc, f32, {1, T_pad}),
            dtb(mtp.moe_dn.s_int, f32, {L}), dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
        };
        pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {T_pad * 3u, 1, 1, 1, 1}, 0,
               std::min<uint32_t>(T_pad * 3u, 24u), s3, s_rt);

        if (any_sparse && use_f8_ik) {
            const DirectTpcTensor tiq[] = {
                dtb(dbs_.mqa_iq, bf, {INH * ID, T_pad}),
                dtb(dbs_.mqa_iq_f8, f8, {INH * ID, T_pad}),
                dtb(dbs_.mqa_iq_sc, f32, {INH, T_pad}),
            };
            pb.tpc(isa_.at("m5_iq_quant_f8_gaudi2"), tiq, {}, {2u * T_pad, 1, 1, 1, 1}, 0,
                   std::min<uint32_t>(2u * T_pad, 24u), s3, s_rt);
        }
    }

    const int s_pl = pb.alloc_sob();
    {
        const DirectTpcTensor tp[] = {
            dtb(dbs_.top_idx, i32, {J, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
        };
        const int32_t tv_init = int32_t(T_pad);
        const int stags[] = {0};
        pb.tpc(isa_.at("m5_moe_planN_gaudi2"), tp, dsrf_b(tv_init), {1, 1, 1, 1, 1}, 0, 1, s_rt, s_pl, 0x2, {}, stags);
    }

    const int s_up = pb.alloc_sob();
    {
        const DirectTpcTensor tu[] = {
            dtb(dbs_.lat_f8, f8, {L, T_pad}), dtb(dbs_.lat_sc, f32, {64, 3, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
            dtb(mtp.w1_wq, u8, {F, L / 2, E}), dtb(mtp.w1_bs, u8, {F, L / 32, E}),
            dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
        };
        pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v32_gaudi2"), tu, dsrf_b(mv_.clamp_scale),
               {24, 1, 1, 1, 1}, 0, 24u, s_pl, s_up);
    }
    {
        const DirectTpcTensor td[] = {
            dtb(dbs_.act_f8, f8, {F, J, T_pad}), dtb(dbs_.act_sc, f32, {64, 16, J, T_pad}),
            dtb(dbs_.u_exp, i32, {321}), dtb(dbs_.u_cnt, i32, {320}),
            dtb(dbs_.u_tok, i32, {320}), dtb(dbs_.u_slot, i32, {320}),
            dtb(mtp.w2_wq, u8, {L, F / 2, E}), dtb(mtp.w2_bs, u8, {L, F / 32, E}),
            dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}),
        };
        pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v32_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24u, s_up, -1);
    }

    P->prepare();
    auto& ref = *P;
    dec_b_mtp_pre_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_mtp_batch_post(uint32_t T_pad) {
    auto it = dec_b_mtp_post_plans_.find(T_pad);
    if (it != dec_b_mtp_post_plans_.end()) return *it->second;

    const auto& mtp = mv_.mtp;
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, V = 262144, NH = 16, D = 256, J = 10, L = 768, F = 4096;
    const uint32_t t_tpcs = std::min<uint32_t>(T_pad, 24u);
    const uint64_t dummy  = dbs_.h_final;

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    BatchPlanBuilder pb(*P);

    // Patch tags: 0: h_out_addr, 1: lg_dst
    const int s1 = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtb(dbs_.mqa_o, bf, {NH * D, T_pad}), dtb(dbs_.mqa_o_f8, f8, {NH * D, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s1);

        const DirectTpcTensor tc[] = {
            dtb(dbs_.ys, bf, {L, J * kBatchKS, T_pad}), dtb(dbs_.top_rw, f32, {J, T_pad}),
            dtb(mtp.moe_norm, bf, {L}), dtb(dbs_.comb_f8, f8, {L, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), tc, dsrf_b(mv_.rms_eps),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, -1, s1);
    }

    const int s2 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w2_f8"),  dbs_.mqa_o_f8, mtp.mqa_wo.q, dbs_.wo_raw,     s1, s2);
    pb.mme(batch_mme(T_pad, "moe_up_f8"), dbs_.comb_f8,  mtp.moe_up.q, dbs_.routed_raw, -1, s2);

    const int s3 = pb.alloc_sob();
    {
        struct { float eps; int32_t add2; } prm{mv_.rms_eps, 0};
        const DirectTpcTensor ts[] = {
            dtb(dbs_.mtp_res0, bf, {H, T_pad}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}), dtb(mtp.mqa_wo.s_int, f32, {H}),
            dtb(dbs_.wo_raw, bf, {H, T_pad}), dtb(dbs_.mqa_o_sc, f32, {1, T_pad}), dtb(mtp.mqa_wo.s_int, f32, {H}),
            dtb(mtp.ffn_nw, bf, {H}),
            dtb(dbs_.mtp_res1, bf, {H, T_pad}), dtb(dbs_.x_bf, bf, {H, T_pad}),
            dtb(dbs_.x_f8, f8, {H, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_mtp_add_norm_f8_gaudi2"), ts, dsrf_b(prm), {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s2, s3);
    }

    const int s4 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w1_f8"), dbs_.x_f8, mtp.sh_w1.q, dbs_.sh1, s3, s4);

    const int s5 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtb(dbs_.sh1, bf, {F, T_pad}), dtb(dbs_.x_sc, f32, {1, T_pad}), dtb(mtp.sh_w1.s_int, f32, {F}),
            dtb(dbs_.sh1_f8, f8, {F, T_pad}), dtb(dbs_.sh1_sc, f32, {1, T_pad}),
        };
        pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_b(mv_.clamp_scale),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s4, s5);
    }

    const int s6 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "sh_w2_f8"), dbs_.sh1_f8, mtp.sh_w2.q, dbs_.sh2_raw, s5, s6);

    const int s7 = pb.alloc_sob();
    {
        struct { float eps; int32_t add2; } prm{mv_.rms_eps, 1};
        const DirectTpcTensor ts[] = {
            dtb(dbs_.mtp_res1, bf, {H, T_pad}),
            dtb(dbs_.routed_raw, bf, {H, T_pad}), dtb(dbs_.comb_sc, f32, {1, T_pad}), dtb(mtp.moe_up.s_int, f32, {H}),
            dtb(dbs_.sh2_raw,    bf, {H, T_pad}), dtb(dbs_.sh1_sc,  f32, {1, T_pad}), dtb(mtp.sh_w2.s_int,  f32, {H}),
            dtb(mtp.norm, bf, {H}),
            dtb(dbs_.mtp_res0, bf, {H, T_pad}), dtb(dummy, bf, {H, T_pad}),
            dtb(dbs_.h_final_f8, f8, {H, T_pad}), dtb(dbs_.h_final_sc, f32, {1, T_pad}),
        };
        const int tags7[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1};
        pb.tpc(isa_.at("m5_mtp_add_norm_f8_gaudi2"), ts, dsrf_b(prm),
               {T_pad, 1, 1, 1, 1}, 0, t_tpcs, s6, s7, 0x2, tags7);
    }

    const int s8 = pb.alloc_sob();
    pb.mme(batch_mme(T_pad, "lmhead_f8"), dbs_.h_final_f8, mv_.lm_head_f8.q, dummy, s7, s8, {-1, -1, 1, -1});

    const int s9 = pb.alloc_sob();
    {
        const DirectTpcTensor ta[] = {
            dtb(dummy, f32, {V, T_pad}), dtb(mv_.lm_head_f8.s_lin, f32, {V}),
            dtb(dbs_.part_val, f32, {24, T_pad}), dtb(dbs_.part_idx, i32, {24, T_pad}),
            dtb(dbs_.argmax, i32, {T_pad}),
        };
        const int tags_a[] = {1, -1, -1, -1, -1};
        struct { int32_t mode, use_wsc; } p0{0, 1}, p1{1, 0};
        pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_b(p0), {24, 1, 1, 1, 1}, 0, 24u, s8, s9, 0x2, tags_a);
        pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_b(p1), {1,  1, 1, 1, 1}, 0, 1u,  s9, -1, 0x2, tags_a);
    }

    P->prepare();
    auto& ref = *P;
    dec_b_mtp_post_plans_.emplace(T_pad, std::move(P));
    return ref;
}

void Mistral5Direct::run_mtp_draft_batch(uint32_t B,
                                         std::span<const int32_t> tokens,
                                         std::span<const M5BatchMtpSlot> slots,
                                         uint64_t h_in_addr,
                                         bool h_in_indexed_by_slot,
                                         uint64_t h_out_addr,
                                         uint64_t lg_dst,
                                         int32_t* argmax_out) {
    if (!mtp_batch_ready() || B == 0 || B > 8u || tokens.size() != B || slots.size() != B || !argmax_out)
        throw std::logic_error("m5_direct_mtp_batch: invalid args or not ready");

    const uint32_t T_pad = (B <= 4u) ? 4u : 8u;
    bool use_f8_ik = fp8_ik_ready_ && (slots[0].iks != 0ull);
    bool any_sparse = false;
    std::array<uint32_t, 8> slot_sb{};
    for (uint32_t s = 0; s < B; ++s) {
        const uint32_t avail = slots[s].mtp_pos + 1u;
        if (avail > 1048576u || slots[s].mtp_pos >= slots[s].cap)
            throw std::logic_error("m5_direct_mtp_batch: mtp_pos out of range");
        slot_sb[s] = b_kv_bucket(avail);
        if (slot_sb[s] > 2048u) {
            any_sparse = true;
            if (slots[s].cap < slot_sb[s])
                throw std::logic_error("m5_direct_mtp_batch: slot KV cap < indexer bucket");
        }
        if ((slots[s].iks != 0ull) != use_f8_ik) use_f8_ik = false;
    }

    int32_t h_toks[8] = {};
    int32_t h_rows[8] = {};
    int32_t h_meta[8 * 4] = {};
    alignas(64) int32_t h_pos0[8 * 64] = {};
    for (uint32_t b = 0; b < 8u; ++b) {
        if (b < B) {
            h_toks[b] = tokens[b];
            h_rows[b] = int32_t(slots[b].mtp_pos);
            h_meta[b * 4 + 0] = slots[b].slot_id;
            h_pos0[b * 64]    = int32_t(slots[b].mtp_pos);
        } else {
            h_toks[b] = tokens[0];
            h_rows[b] = -1;
            h_meta[b * 4 + 0] = -1;
            h_pos0[b * 64]    = 0;
        }
    }
    const DirectRuntime::PdmaH2D h2d[] = {
        {h_toks, dbs_.toks,      uint32_t(T_pad * sizeof(int32_t))},
        {h_rows, dbs_.rows,      uint32_t(T_pad * sizeof(int32_t))},
        {h_meta, dbs_.slot_meta, uint32_t(sizeof(h_meta))},
        {h_pos0, dbs_.slot_pos0, uint32_t(B * 256u)},
    };
    rt_->pdma_h2d_scatter_sync(h2d);

    const uint64_t ik_elem_sz = use_f8_ik ? 1ull : 2ull;
    const auto& mtp = mv_.mtp;

    std::vector<DirectPlan*> chain;
    chain.reserve(B + 2u);

    auto& pre = get_dec_mtp_batch_pre(T_pad, any_sparse, use_f8_ik, h_in_indexed_by_slot, true);
    pre.patch_addr(0, h_in_addr);
    pre.patch_srf(0, B);
    chain.push_back(&pre);

    for (uint32_t s = 0; s < B; ++s) {
        auto& sa = get_dec_mqa_slot_attn(s, 1u, slot_sb[s], use_f8_ik);
        sa.patch_addr(0, mtp.mqa_wqkv.s_int);
        sa.patch_addr(1, mtp.idx_knw);
        sa.patch_addr(2, mtp.idx_knb);
        sa.patch_addr(3, slots[s].kc);
        sa.patch_addr(4, slots[s].vc);
        sa.patch_addr(5, slots[s].ikc);
        if (use_f8_ik) sa.patch_addr(6, slots[s].iks);
        if (slot_sb[s] > 2048u) {
            const auto chunks = b_idx_chunks_for(slot_sb[s]);
            uint32_t off = 0;
            for (size_t k = 0; k < chunks.size(); ++k) {
                sa.patch_addr(int(10 + k), slots[s].ikc + uint64_t(off) * 128ull * ik_elem_sz);
                off += chunks[k];
            }
        }
        chain.push_back(&sa);
    }

    auto& post = get_dec_mtp_batch_post(T_pad);
    post.patch_addr(0, h_out_addr);
    post.patch_addr(1, lg_dst);
    chain.push_back(&post);

    rt_->run_chain(chain);
    rt_->pdma_d2h_sync(dbs_.argmax, argmax_out, B * sizeof(int32_t));
}

}  // namespace g2e
