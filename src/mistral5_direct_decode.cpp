// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B) Direct-SCAL T=1 Decode & T=4 MTP Verify Engine.
// Executes Embed -> 40 Blocks (32 GDP + 8 MQA, Dense/MXFP4-MoE) -> WideReadout + LM Head + Argmax
// in ONE hardware-chained DirectRuntime::run_chain() with ALL activations resident in 2 MiB of 48 MiB SRAM!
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

uint64_t al256d(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor dtd(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (auto s : sizes) t.sizes[i++] = s;
    for (; i < 5; ++i) t.sizes[i] = 1;
    return t;
}

template <typename P>
std::vector<uint32_t> dsrf_d(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

std::vector<uint32_t> idx_chunks_for(uint32_t avail) {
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

uint32_t dec_kv_bucket(uint32_t avail) {
    if (avail <= 256) return 256;
    if (avail <= 512) return 512;
    if (avail <= 1024) return 1024;
    if (avail <= 2048) return 2048;
    uint32_t tot = 0;
    for (uint32_t c : idx_chunks_for(avail)) tot += c;
    return tot;
}

constexpr uint32_t kDecCapVirt = 1048576u;

// Small helper tracking exact SOB signal credits automatically so wait_target can never drift!
struct PlanBuilder {
    DirectPlan& P;
    int next_sob = 0;
    std::array<uint32_t, 128> cr{};

    explicit PlanBuilder(DirectPlan& p) : P(p) {}
    int alloc_sob() {
        if (next_sob >= 120) throw std::logic_error("m5_direct_decode: SOB overflow");
        cr[size_t(next_sob)] = 0;
        return next_sob++;
    }
    void tpc(uint64_t isa, std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
             std::array<uint32_t, 5> grid, uint32_t split_dim, uint32_t tpcs, int wait_sob, int sig_sob,
             uint32_t tpc_cmd = 0x2, std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_tpc_grid(isa, ts, srfs, grid, split_dim, tpcs, wait_sob, wt, sig_sob, tpc_cmd, t_tags, 0u, s_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += tpcs;
    }
    void mme(const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0, int wait_sob, int sig_sob,
             std::array<int, 4> mme_tags = {-1, -1, -1, -1}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_mme(tmpl, a, b, c0, 0, wait_sob, wt, sig_sob, mme_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += tmpl.signal_count;
    }
};

}  // namespace

void Mistral5Direct::init_decode(const M5DirectModelView& mv) {
    if (!ready_ || !rt_) return;
    if (const char* e = std::getenv("G2E_M5_DIRECT_DECODE"); e && std::string(e) == "0") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const std::string mme_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m5";

    static const char* kDecKernels[] = {
        "m5_embed_wide_gaudi2",
        "m5_wide_read_norm_gaudi2",
        "m5_wide_read_norm_f8_gaudi2",
        "m5_wide_read_dual_norm_f8_gaudi2",
        "m5_mqa_qkv_commit_f8s_gaudi2",
        "m5_fp8_rescale_bf16_gaudi2",
        "m5_fp8_wide_write_gaudi2",
        "m5_gdp_conv_silu_f8s_gaudi2",
        "m5_gdp_recur_f32_gaudi2",
        "m5_gdp_onorm_f8s_f8_gaudi2",
        "m5_row_quant_f8_gaudi2",
        "m5_clamped_relu2_f8s_f8_gaudi2",
        "m5_bf16_to_f32_gaudi2",
        "m5_route512_gaudi2",
        "m5_fp8_rescale_q8_gaudi2",
        "m5_moe_plan4_gaudi2",
        "m5_moe_up_mxfp4_gaudi2",
        "m5_moe_dn_mxfp4_gaudi2",
        "m5_moe_up_mxfp4_f8_gaudi2",
        "m5_moe_dn_mxfp4_f8_gaudi2",
        "m5_moe_up_mxfp4_f8_v4_gaudi2",
        "m5_moe_dn_mxfp4_f8_v4_gaudi2",
        "m5_moe_combine_norm_f8_gaudi2",
        "m5_layernorm_gaudi2",
        "m5_kv_commit_gaudi2",
        "m5_mqa_softmax_gaudi2",
        "m5_argmax_f32_gaudi2",
        "m5_snap_commit_gaudi2",
        "m5_idx_score_off_gaudi2",
        "m5_idx_topk2048_gaudi2",
        "m5_mqa_gather_kv_gaudi2",
    };
    for (const char* k : kDecKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[m5_direct_dec] disabled (missing TPC object %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    std::vector<std::string> req_mme;
    for (const char* p : {"d1_", "v4_"}) {
        for (const char* s : {"gdp_qkvg_f8", "gdp_db", "gdp_wo_f8", "dense_w1_f8", "dense_w2_f8",
                              "moe_gate", "moe_dn_f8", "moe_up_f8", "sh_w1_f8", "sh_w2_f8",
                              "mqa_qkv_f8", "idx_wkw", "idx_wq", "lmhead_bf16", "lmhead_f8"}) {
            req_mme.push_back(std::string(p) + s);
        }
        for (const char* S : {"256", "512", "1024", "2048"}) {
            req_mme.push_back(std::string(p) + "mqa_qk_" + S);
            req_mme.push_back(std::string(p) + "mqa_pv_" + S);
        }
        for (const char* S : {"4096", "8192", "16384", "32768", "65536"}) {
            req_mme.push_back(std::string(p) + "idx_sc_" + S);
        }
    }
    for (const auto& nm : req_mme) {
        if (!std::filesystem::exists(mme_dir + "/" + nm)) {
            std::fprintf(stderr, "[m5_direct_dec] disabled (missing MME template %s/%s)\n", mme_dir.c_str(), nm.c_str());
            return;
        }
    }

    for (const char* k : kDecKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const auto& nm : req_mme) {
        if (!dec_mme_.count(nm)) dec_mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
    }

    // Optional on-device exact TopK/MinP logits kernel
    topk_ready_ = false;
    if (std::filesystem::exists(tpc_dir + "/m5_logits_topk_f32_gaudi2.o")) {
        if (!isa_.count("m5_logits_topk_f32_gaudi2"))
            isa_["m5_logits_topk_f32_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/m5_logits_topk_f32_gaudi2.o");
        topk_ready_ = true;
    }

    // Optional FP8 Sparse Indexer decode kernels + MME templates
    fp8_ik_ready_ = false;
    {
        static const char* kF8IkKernels[] = {
            "m5_mqa_qkv_commit_f8ik_gaudi2",
            "m5_iq_quant_f8_gaudi2",
            "m5_idx_score_off_f8_gaudi2",
        };
        bool ok_f8ik = true;
        for (const char* k : kF8IkKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) ok_f8ik = false;
        }
        std::vector<std::string> f8_mme;
        for (const char* p : {"d1_", "v4_"}) {
            for (const char* S : {"4096", "8192", "16384", "32768", "65536"}) {
                const std::string nm = std::string(p) + "idx_sc_f8_" + S;
                if (!std::filesystem::exists(mme_dir + "/" + nm)) ok_f8ik = false;
                f8_mme.push_back(nm);
            }
        }
        if (ok_f8ik) {
            for (const char* k : kF8IkKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            for (const auto& nm : f8_mme) {
                if (!dec_mme_.count(nm)) dec_mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
            }
            fp8_ik_ready_ = true;
        }
    }

    // Allocate ~2.1 MiB decode activation scratch at sram_base (disjoint in time from prefill!)
    uint64_t sp = al256d(rt_->sram_base());
    auto salloc = [&](uint64_t bytes) {
        const uint64_t p = sp;
        sp = al256d(sp + bytes);
        return p;
    };
    constexpr uint64_t T4 = 4, H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
    constexpr uint64_t E = 512, J = 10, L = 768, F = 4096, DF = 12288, QKV_D = 4608, ID = 128, INH = 4;

    ds_.toks       = salloc(T4 * 4);
    ds_.rows       = salloc(T4 * 4);
    ds_.pos0       = salloc(4);
    for (int i = 0; i < 3; ++i) ds_.streams[i] = salloc(T4 * SW * 2);
    ds_.x_bf       = salloc(T4 * H * 2);
    ds_.x_f8       = salloc(T4 * H);
    ds_.x_sc       = salloc(T4 * 4);
    ds_.xsc_bf     = salloc(T4 * H * 2);
    ds_.xsc_f8     = salloc(T4 * H);
    ds_.xsc_sc     = salloc(T4 * 4);
    ds_.xsc_f32    = salloc(T4 * H * 4);
    ds_.qkvg       = salloc(T4 * QKVG * 2);
    ds_.db         = salloc(T4 * DB * 2);
    ds_.qkv_c      = salloc(T4 * CC * 2);
    ds_.gdp_y      = salloc(T4 * 24 * 64 * 4);
    ds_.gdp_og     = salloc(T4 * ODIM * 2);
    ds_.gdp_og_f8  = salloc(T4 * ODIM);
    ds_.gdp_og_sc  = salloc(T4 * 4);
    ds_.wo_raw     = salloc(T4 * H * 2);
    ds_.rlogits    = salloc(T4 * E * 4);
    ds_.top_idx    = salloc(T4 * J * 4);
    ds_.top_rw     = salloc(T4 * J * 4);
    ds_.lat        = salloc(T4 * L * 2);
    ds_.lat_f8     = salloc(T4 * L);
    ds_.lat_sc     = salloc(T4 * 3 * 64 * 4);       // 256B cache-line per group (zero false sharing!)
    ds_.act        = salloc(T4 * J * F * 2);
    ds_.act_f8     = salloc(T4 * J * F);
    ds_.act_sc     = salloc(T4 * J * 16 * 64 * 4);  // 256B cache-line per group (zero false sharing!)
    ds_.ys         = salloc(T4 * (J * 4) * L * 2);  // KS=4 (120+ balanced tiles across 24 TPCs)
    ds_.u_exp      = salloc(41 * 4);
    ds_.u_cnt      = salloc(40 * 4);
    ds_.u_tok      = salloc(4 * 40 * 4);
    ds_.u_slot     = salloc(4 * 40 * 4);
    ds_.comb       = salloc(T4 * L * 2);
    ds_.comb_f8    = salloc(T4 * L);
    ds_.comb_sc    = salloc(T4 * 4);
    ds_.routed_raw = salloc(T4 * H * 2);
    ds_.sh1        = salloc(T4 * DF * 2);           // shared by sh.w1 [4096] AND dense.w1 [12288]!
    ds_.sh1_f8     = salloc(T4 * DF);
    ds_.sh1_sc     = salloc(T4 * 4);
    ds_.sh2_raw    = salloc(T4 * H * 2);
    ds_.mqa_qkv    = salloc(T4 * QKV_D * 2);
    ds_.mqa_q      = salloc(T4 * 4096 * 2);
    ds_.mqa_ikw    = salloc(T4 * (ID + INH) * 2);
    ds_.mqa_ik     = salloc(T4 * ID * 2);
    ds_.mqa_scores = salloc(T4 * 16 * 2048 * 2);
    ds_.mqa_o      = salloc(T4 * 16 * 256 * 2);
    ds_.mqa_o_f8   = salloc(T4 * 4096);
    ds_.mqa_o_sc   = salloc(T4 * 4);
    ds_.mqa_iq_in  = salloc(T4 * H * 2);
    ds_.mqa_iq     = salloc(T4 * INH * ID * 2);
    ds_.mqa_iq_f8  = salloc(T4 * INH * ID);
    ds_.mqa_iq_sc  = salloc(T4 * INH * 4);
    ds_.mqa_tk_hist= salloc(4096ull * 24ull * 4ull);
    ds_.mqa_tk_meta= salloc(128ull * 4ull * 4ull);
    ds_.mqa_tk_cand= salloc(2048ull * 24ull * 4ull);
    ds_.mqa_top_idx= salloc(2048ull * T4 * 4ull);
    ds_.mqa_k_sel  = salloc(T4 * 2048ull * 256ull * 2ull);
    ds_.mqa_v_sel  = salloc(T4 * 2048ull * 256ull * 2ull);
    ds_.h_final    = salloc(T4 * H * 2);
    ds_.h_final_f8 = salloc(T4 * H);
    ds_.h_final_sc = salloc(T4 * 4);
    ds_.mtp_eh_f8  = salloc(T4 * 2 * H);
    ds_.mtp_eh_sc  = salloc(T4 * 4);
    ds_.mtp_res0   = salloc(T4 * H * 2);
    ds_.mtp_res1   = salloc(T4 * H * 2);
    ds_.part_val   = salloc(T4 * 24 * 4);
    ds_.part_idx   = salloc(T4 * 24 * 4);
    ds_.argmax     = salloc(T4 * 4);
    // On-chip 12 TB/s SRAM Sparse-MQA Indexer workspaces (16 MiB -> total ds_ = 26.84 MiB < 35.5 MiB!):
    // Eliminates ~840 MiB/round of HBM write+read traffic at 524K context (100% bit-exact!).
    ds_.idx_sc4    = salloc(2ull * T4 * INH * 65536ull * sizeof(float));  // 8.00 MiB ping-pong
    ds_.idx_isc    = salloc(T4 * 524288ull * sizeof(float));             // 8.00 MiB (fits 524K T=4 & 1M T=1!)

    mv_ = mv;
    if (mv_.mtp.enabled) {
        static const char* kMtpKernels[] = {
            "m5_mtp_in_f8_gaudi2",
            "m5_mtp_res_dual_norm_f8_gaudi2",
            "m5_mtp_add_norm_f8_gaudi2",
        };
        bool ok_mtp = (mv_.lm_head_f8.q != 0) && std::filesystem::exists(mme_dir + "/mtp_lin_1_f8");
        for (const char* k : kMtpKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) ok_mtp = false;
        }
        if (ok_mtp) {
            for (const char* k : kMtpKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            if (!dec_mme_.count("mtp_lin_1_f8"))
                dec_mme_["mtp_lin_1_f8"] = MmeTemplate::load_dir(mme_dir + "/mtp_lin_1_f8");
        } else {
            mv_.mtp.enabled = false;
        }
    }
    dec_idx_sc4_  = DeviceBuffer(dev_, 2ull * T4 * INH * 65536ull * sizeof(float));
    dec_idx_isc_  = DeviceBuffer(dev_, T4 * 1048576ull * sizeof(float));
    dec_topk_val_ = DeviceBuffer(dev_, 256ull * 6ull * 32ull * sizeof(float));
    dec_topk_idx_ = DeviceBuffer(dev_, 256ull * 6ull * 32ull * sizeof(int32_t));
    dec_topk_meta_= DeviceBuffer(dev_, 64ull  * 6ull * 32ull * sizeof(float));
    dec_mqa_plans_.clear();
    dec_mqa_lru_.clear();
    dec_head_plans_.clear();
    dec_mtp_plans_.clear();
    dec_mtp_lru_.clear();
    decode_ready_ = true;
    std::fprintf(stderr, "[m5_direct_dec] Direct-SCAL T=1/T=4 FP8+SparseMQA Decode ready (SRAM %.2f MiB, %zu blocks, fp8_lm=%d, mtp_direct=%d, topk=%d, fp8_ik=%d)\n",
                 double(sp - rt_->sram_base()) / double(1u << 20), mv_.blocks.size(), int(mv_.use_fp8_lm), int(mv_.mtp.enabled), int(topk_ready_), int(fp8_ik_ready_));
}

uint32_t Mistral5Direct::decode_kv_required_cap(uint32_t avail) {
    return dec_kv_bucket(avail);
}

DirectPlan& Mistral5Direct::get_dec_embed(uint32_t T) {
    auto it = dec_embed_plans_.find(T);
    if (it != dec_embed_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(true);
    P->set_tpc_lean(true);
    P->set_mme_merge(true);
    PlanBuilder pb(*P);
    const DirectTpcTensor ts[] = {
        dtd(mv_.embed,      DType::BF16, {3072, 262144}),
        dtd(ds_.toks,       DType::I32,  {T}),
        dtd(ds_.streams[0], DType::BF16, {9216, T}),
    };
    pb.tpc(isa_.at("m5_embed_wide_gaudi2"), ts, {}, {T * 24, 1, 1, 1, 1}, 0, 24, -1, -1);
    P->prepare();
    auto& ref = *P;
    dec_embed_plans_.emplace(T, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_gdp_block(uint32_t T, uint32_t b, int in_side, bool save_snaps,
                                              uint64_t ssm_in, uint64_t ssm_out, uint64_t conv_in, uint64_t conv_out) {
    const auto key = std::make_tuple(T, b, in_side, save_snaps);
    auto it = dec_gdp_plans_.find(key);
    if (it != dec_gdp_plans_.end()) {
        DirectPlan& ref = *it->second;
        ref.patch_addr(0, conv_in);
        ref.patch_addr(1, conv_out);
        ref.patch_addr(2, ssm_in);
        ref.patch_addr(3, ssm_out);
        return ref;
    }

    const auto& bv = mv_.blocks[b];
    const std::string p = (T == 1) ? "d1_" : "v4_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
    const uint32_t E = 512, J = 10, L = 768, F = 4096, DF = 12288, KS = 4u;
    const uint64_t s_in  = ds_.streams[in_side];
    const uint64_t s_out = ds_.streams[in_side ^ 1];
    const uint64_t s_mid = (bv.ffn_kind == 0) ? s_out : ds_.streams[2];
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24);

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(true);
    P->set_tpc_lean(true);
    P->set_mme_merge(true);
    PlanBuilder pb(*P);

    // ---- Case A: GDP + Shortcut MoE (4-Wave Strictly-FIFO MME || TPC Overlap + Fused Dual WideReadNorm!) ----
    if (bv.ffn_kind == 2) {
        const int s0 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtd(s_in, bf, {SW, T}), dtd(bv.attn_rl, f32, {3}), dtd(bv.attn_nw, bf, {H}),
                dtd(bv.sc_rl, f32, {3}), dtd(bv.sc_nw, bf, {H}),
                dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
                dtd(ds_.xsc_bf, bf, {H, T}), dtd(ds_.xsc_f8, f8, {H, T}), dtd(ds_.xsc_sc, f32, {1, T}),
                dtd(ds_.xsc_f32, f32, {H, T}),
            };
            pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {2 * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(2 * T, 24), -1, s0);
        }
        // MME #1 (tiny -> fires s_sc IMMEDIATELY so TPC starts route+rescale+moe_up while MME computes 56 MB wqkvg!)
        const int s_sc = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "moe_gate"),  ds_.xsc_f32, bv.moe_gate, ds_.rlogits, s0, s_sc);
        pb.mme(dec_mme_.at(p + "moe_dn_f8"), ds_.xsc_f8,  bv.moe_dn.q, ds_.lat,     -1, s_sc);

        // OVERLAP WAVE 1: MME (gdp_qkvg_f8 + gdp_db) || TPC (route512 + rescale lat -> moe_up_mxfp4) -> join on s_up_qkvg!
        const int s_up_qkvg = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "gdp_qkvg_f8"), ds_.x_f8, bv.gdp_wqkvg.q, ds_.qkvg, -1, s_up_qkvg);
        pb.mme(dec_mme_.at(p + "gdp_db"),      ds_.x_bf, bv.gdp_wdb,     ds_.db,   -1, s_up_qkvg);

        const int s_rt = pb.alloc_sob();
        {
            const DirectTpcTensor tr[] = {
                dtd(ds_.rlogits, f32, {E, T}), dtd(bv.moe_bias, f32, {E}),
                dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.top_rw, f32, {J, T}),
            };
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s_sc, s_rt);
            const DirectTpcTensor tl[] = {
                dtd(ds_.lat, bf, {L, T}), dtd(ds_.xsc_sc, f32, {1, T}),
                dtd(bv.moe_dn.s_int, f32, {L}), dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
            };
            pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {T * 3, 1, 1, 1, 1}, 0, std::min<uint32_t>(T * 3, 24), s_sc, s_rt);
        }
        if (T == 1) {
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(bv.w1_wq, u8, {F, L / 2, E}), dtd(bv.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J, 1, 1, 1, 1}, 0, 24, s_rt, s_up_qkvg);
        } else {
            const int s_pl = pb.alloc_sob();
            {
                const DirectTpcTensor tp[] = {
                    dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}),
                    dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                };
                pb.tpc(isa_.at("m5_moe_plan4_gaudi2"), tp, {}, {1, 1, 1, 1, 1}, 0, 1, s_rt, s_pl);
            }
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
                dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                dtd(bv.w1_wq, u8, {F, L / 2, E}), dtd(bv.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v4_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {24, 1, 1, 1, 1}, 0, 24, s_pl, s_up_qkvg);
        }

        // GDP Mixer on TPC (Conv1d+SiLU+Rescale -> 4-Row Interleaved Householder-3 -> GateRescale+Onorm+FP8Quant)
        const int s_cv = pb.alloc_sob();
        {
            const DirectTpcTensor cout_t = save_snaps ? dtd(conv_out, bf, {CC, 3, T}) : dtd(conv_out, bf, {CC, 3});
            const DirectTpcTensor ts[] = {
                dtd(ds_.qkvg, bf, {QKVG, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.gdp_wqkvg.s_int, f32, {QKVG}),
                dtd(conv_in, bf, {CC, 3}), dtd(bv.gdp_conv, bf, {CC, 4}), dtd(ds_.qkv_c, bf, {CC, T}), cout_t,
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
            const int32_t nv0 = 0;
            pb.tpc(isa_.at("m5_gdp_conv_silu_f8s_gaudi2"), ts, dsrf_d(nv0), {CC / 128, 1, 1, 1, 1}, 0, 24, s_up_qkvg, s_cv, 0x2, tags);
        }
        const int s_rc = pb.alloc_sob();
        {
            const DirectTpcTensor sout_t = save_snaps ? dtd(ssm_out, f32, {128, 64, 24, T}) : dtd(ssm_out, f32, {128, 64, 24});
            const DirectTpcTensor ts[] = {
                dtd(ssm_in, f32, {128, 64, 24}), dtd(ds_.qkv_c, bf, {CC, T}), dtd(ds_.db, bf, {DB, T}),
                dtd(bv.gdp_alog, f32, {24}), dtd(bv.gdp_dtb, f32, {24}), sout_t, dtd(ds_.gdp_y, f32, {64, 24, T}),
            };
            const int tags[] = {2, -1, -1, -1, -1, 3, -1};
            pb.tpc(isa_.at("m5_gdp_recur_f32_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, s_cv, s_rc, 0x2, tags);
        }
        const int s_og = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.gdp_y, f32, {64, 24, T}), dtd(ds_.qkvg, bf, {QKVG, T}),
                dtd(ds_.x_sc, f32, {1, T}), dtd(bv.gdp_wqkvg.s_lin, f32, {QKVG}),
                dtd(bv.gdp_onorm, bf, {ODIM}), dtd(ds_.gdp_og_f8, f8, {ODIM, T}), dtd(ds_.gdp_og_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s_rc, s_og);
        }

        // OVERLAP WAVE 2: MME (gdp_wo_f8) || TPC (moe_dn_mxfp4_f8) -> join on combined SOB s_md_wo (100% FIFO!)
        const int s_md_wo = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "gdp_wo_f8"), ds_.gdp_og_f8, bv.gdp_wo.q, ds_.wo_raw, s_og, s_md_wo);
        if (T == 1) {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(bv.w2_wq, u8, {L, F / 2, E}), dtd(bv.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_gaudi2"), ts, {}, {(L / 256) * J * KS, 1, 1, 1, 1}, 0, 24, s_og, s_md_wo);
        } else {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
                dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                dtd(bv.w2_wq, u8, {L, F / 2, E}), dtd(bv.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v4_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, s_og, s_md_wo);
        }

        // WideWrite -> s_mid, then WideReadNormF8(ffn)
        const int s_md = pb.alloc_sob();
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
            const DirectTpcTensor ts[] = {
                dtd(s_in, bf, {SW, T}),
                dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bv.gdp_wo.s_int, f32, {H}),
                dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bv.gdp_wo.s_int, f32, {H}),
                dtd(bv.attn_wl, f32, {3}), dtd(bv.attn_rt, f32, {3}), dtd(s_mid, bf, {SW, T}),
            };
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s_md_wo, s_md);
        }
        const int s_xf = pb.alloc_sob();
        {
            const DirectTpcTensor tf[] = {
                dtd(s_mid, bf, {SW, T}), dtd(bv.ffn_rl, f32, {3}), dtd(bv.ffn_nw, bf, {H}),
                dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tf, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s_md, s_xf);
        }

        // OVERLAP WAVE 3: MME (sh_w1_f8) || TPC (moe_combine_norm_f8) -> join on combined SOB s_mc_sh1 (100% FIFO!)
        const int s_mc_sh1 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "sh_w1_f8"), ds_.x_f8, bv.sh_w1.q, ds_.sh1, s_xf, s_mc_sh1);
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.ys, bf, {L, J * KS, T}), dtd(ds_.top_rw, f32, {J, T}),
                dtd(bv.moe_norm, bf, {L}), dtd(ds_.comb_f8, f8, {L, T}), dtd(ds_.comb_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s_xf, s_mc_sh1);
        }

        // OVERLAP WAVE 4: MME (moe_up_f8) || TPC (clamped_relu2_f8s_f8) -> join on combined SOB s_mup_r2 (100% FIFO!)
        const int s_mup_r2 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "moe_up_f8"), ds_.comb_f8, bv.moe_up.q, ds_.routed_raw, s_mc_sh1, s_mup_r2);
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.sh1, bf, {F, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.sh_w1.s_int, f32, {F}),
                dtd(ds_.sh1_f8, f8, {F, T}), dtd(ds_.sh1_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s_mc_sh1, s_mup_r2);
        }

        const int s_sh2 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "sh_w2_f8"), ds_.sh1_f8, bv.sh_w2.q, ds_.sh2_raw, s_mup_r2, s_sh2);
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 1};
            const DirectTpcTensor ts[] = {
                dtd(s_mid, bf, {SW, T}),
                dtd(ds_.routed_raw, bf, {H, T}), dtd(ds_.comb_sc, f32, {1, T}), dtd(bv.moe_up.s_int, f32, {H}),
                dtd(ds_.sh2_raw,    bf, {H, T}), dtd(ds_.sh1_sc,  f32, {1, T}), dtd(bv.sh_w2.s_int,  f32, {H}),
                dtd(bv.ffn_wl, f32, {3}), dtd(bv.ffn_rt, f32, {3}), dtd(s_out, bf, {SW, T}),
            };
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s_sh2, -1);
        }

        P->prepare();
        auto& ref = *P;
        dec_gdp_plans_.emplace(key, std::move(P));
        return ref;
    }

    // ---- Case B: GDP + None / Dense (Fused Conv1d+Rescale, Fused Onorm+FP8, Fused ClampedReLU2+FP8!) ----
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(s_in, bf, {SW, T}), dtd(bv.attn_rl, f32, {3}), dtd(bv.attn_nw, bf, {H}),
            dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0);
    }
    const int s1 = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "gdp_qkvg_f8"), ds_.x_f8, bv.gdp_wqkvg.q, ds_.qkvg, s0, s1);
    pb.mme(dec_mme_.at(p + "gdp_db"),      ds_.x_bf, bv.gdp_wdb,     ds_.db,   -1, s1);

    const int s3 = pb.alloc_sob();
    {
        const DirectTpcTensor cout_t = save_snaps ? dtd(conv_out, bf, {CC, 3, T}) : dtd(conv_out, bf, {CC, 3});
        const DirectTpcTensor ts[] = {
            dtd(ds_.qkvg, bf, {QKVG, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.gdp_wqkvg.s_int, f32, {QKVG}),
            dtd(conv_in, bf, {CC, 3}), dtd(bv.gdp_conv, bf, {CC, 4}), dtd(ds_.qkv_c, bf, {CC, T}), cout_t,
        };
        const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
        const int32_t nv0 = 0;
        pb.tpc(isa_.at("m5_gdp_conv_silu_f8s_gaudi2"), ts, dsrf_d(nv0), {CC / 128, 1, 1, 1, 1}, 0, 24, s1, s3, 0x2, tags);
    }
    const int s4 = pb.alloc_sob();
    {
        const DirectTpcTensor sout_t = save_snaps ? dtd(ssm_out, f32, {128, 64, 24, T}) : dtd(ssm_out, f32, {128, 64, 24});
        const DirectTpcTensor ts[] = {
            dtd(ssm_in, f32, {128, 64, 24}), dtd(ds_.qkv_c, bf, {CC, T}), dtd(ds_.db, bf, {DB, T}),
            dtd(bv.gdp_alog, f32, {24}), dtd(bv.gdp_dtb, f32, {24}), sout_t, dtd(ds_.gdp_y, f32, {64, 24, T}),
        };
        const int tags[] = {2, -1, -1, -1, -1, 3, -1};
        pb.tpc(isa_.at("m5_gdp_recur_f32_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, s3, s4, 0x2, tags);
    }
    const int s6 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.gdp_y, f32, {64, 24, T}), dtd(ds_.qkvg, bf, {QKVG, T}),
            dtd(ds_.x_sc, f32, {1, T}), dtd(bv.gdp_wqkvg.s_lin, f32, {QKVG}),
            dtd(bv.gdp_onorm, bf, {ODIM}), dtd(ds_.gdp_og_f8, f8, {ODIM, T}), dtd(ds_.gdp_og_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s4, s6);
    }
    const int s7 = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "gdp_wo_f8"), ds_.gdp_og_f8, bv.gdp_wo.q, ds_.wo_raw, s6, s7);

    const int s8 = (bv.ffn_kind == 0) ? -1 : pb.alloc_sob();
    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor ts[] = {
            dtd(s_in, bf, {SW, T}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bv.gdp_wo.s_int, f32, {H}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bv.gdp_wo.s_int, f32, {H}),
            dtd(bv.attn_wl, f32, {3}), dtd(bv.attn_rt, f32, {3}), dtd(s_mid, bf, {SW, T}),
        };
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s7, s8);
    }

    if (bv.ffn_kind == 1) {
        const int s9 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtd(s_mid, bf, {SW, T}), dtd(bv.ffn_rl, f32, {3}), dtd(bv.ffn_nw, bf, {H}),
                dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s8, s9);
        }
        const int s10 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "dense_w1_f8"), ds_.x_f8, bv.ffn_w1.q, ds_.sh1, s9, s10);
        const int s12 = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.sh1, bf, {DF, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.ffn_w1.s_int, f32, {DF}),
                dtd(ds_.sh1_f8, f8, {DF, T}), dtd(ds_.sh1_sc, f32, {1, T}),
            };
            pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s10, s12);
        }
        const int s13 = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "dense_w2_f8"), ds_.sh1_f8, bv.ffn_w2.q, ds_.sh2_raw, s12, s13);
        {
            struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
            const DirectTpcTensor ts[] = {
                dtd(s_mid, bf, {SW, T}),
                dtd(ds_.sh2_raw, bf, {H, T}), dtd(ds_.sh1_sc, f32, {1, T}), dtd(bv.ffn_w2.s_int, f32, {H}),
                dtd(ds_.sh2_raw, bf, {H, T}), dtd(ds_.sh1_sc, f32, {1, T}), dtd(bv.ffn_w2.s_int, f32, {H}),
                dtd(bv.ffn_wl, f32, {3}), dtd(bv.ffn_rt, f32, {3}), dtd(s_out, bf, {SW, T}),
            };
            pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s13, -1);
        }
    }

    P->prepare();
    auto& ref = *P;
    dec_gdp_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_dec_mqa_block(uint32_t T, uint32_t b, int in_side, uint32_t S_bucket, bool use_f8_ik,
                                              uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks) {
    const auto lru_k = std::make_tuple(T, S_bucket, use_f8_ik);
    for (auto lit = dec_mqa_lru_.begin(); lit != dec_mqa_lru_.end(); ++lit) {
        if (*lit == lru_k) {
            if (lit != dec_mqa_lru_.begin()) dec_mqa_lru_.splice(dec_mqa_lru_.begin(), dec_mqa_lru_, lit);
            goto lru_done;
        }
    }
    dec_mqa_lru_.push_front(lru_k);
lru_done:
    const bool sparse = (S_bucket > 2048u);
    auto patch_mqa = [&](DirectPlan& ref) {
        ref.patch_addr(0, kc);
        ref.patch_addr(1, vc);
        ref.patch_addr(2, ikc);
        if (use_f8_ik) ref.patch_addr(3, iks);
        if (sparse) {
            const auto chunks = idx_chunks_for(S_bucket);
            const uint64_t ik_elem_sz = use_f8_ik ? 1ull : 2ull;
            uint32_t cur_off = 0;
            for (size_t k = 0; k < chunks.size(); ++k) {
                ref.patch_addr(int(10 + k), ikc + uint64_t(cur_off) * 128ull * ik_elem_sz);
                cur_off += chunks[k];
            }
        }
    };

    const auto key = std::make_tuple(T, b, in_side, S_bucket, use_f8_ik);
    auto it = dec_mqa_plans_.find(key);
    if (it != dec_mqa_plans_.end()) {
        patch_mqa(*it->second);
        return *it->second;
    }

    // Strictly cap resident Decode MQA plans to <= 4 active (T, S_bucket, f8ik) groups (<= 32 plans = ~8 MiB max!)
    while (dec_mqa_lru_.size() > 4u && dec_mqa_lru_.back() != lru_k) {
        const auto ev = dec_mqa_lru_.back();
        dec_mqa_lru_.pop_back();
        for (auto mit = dec_mqa_plans_.begin(); mit != dec_mqa_plans_.end(); ) {
            if (std::get<0>(mit->first) == std::get<0>(ev) &&
                std::get<3>(mit->first) == std::get<1>(ev) &&
                std::get<4>(mit->first) == std::get<2>(ev))
                mit = dec_mqa_plans_.erase(mit);
            else
                ++mit;
        }
    }

    const auto& bv = mv_.blocks[b];
    const std::string p = (T == 1) ? "d1_" : "v4_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, QKV_D = 4608, ID = 128, INH = 4, D = 256, NH = 16;
    const uint32_t E = 512, J = 10, L = 768, F = 4096, KS = 4u;
    const uint64_t s_in  = ds_.streams[in_side];
    const uint64_t s_out = ds_.streams[in_side ^ 1];
    const uint64_t s_mid = ds_.streams[2];
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24);

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PlanBuilder pb(*P);

    // 0. Fused Dual WideReadNormF8 (attn + sc + xsc_f32 in 1 launch!)
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(s_in, bf, {SW, T}), dtd(bv.attn_rl, f32, {3}), dtd(bv.attn_nw, bf, {H}),
            dtd(bv.sc_rl, f32, {3}), dtd(bv.sc_nw, bf, {H}),
            dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
            dtd(ds_.xsc_bf, bf, {H, T}), dtd(ds_.xsc_f8, f8, {H, T}), dtd(ds_.xsc_sc, f32, {1, T}),
            dtd(ds_.xsc_f32, f32, {H, T}),
        };
        pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {2 * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(2 * T, 24), -1, s0);
    }
    // 1. MME: mqa_wqkv (FP8) + idx_wkw (BF16) + moe_dn (FP8) + moe_gate (F32)
    //    When sparse (S_bucket > 2048), overlap TPC LayerNorm(x_bf -> mqa_iq_in) + MME idx_wq -> join on s2!
    int s_ln = -1;
    if (sparse) {
        s_ln = pb.alloc_sob();
        const DirectTpcTensor tln[] = {
            dtd(ds_.x_bf, bf, {H, T}), dtd(bv.idx_qnw, bf, {H}), dtd(bv.idx_qnb, bf, {H}),
            dtd(ds_.mqa_iq_in, bf, {H, T}),
        };
        pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_d(mv_.idx_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s0, s_ln);
    }
    const int s1 = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "mqa_qkv_f8"), ds_.x_f8,    bv.mqa_wqkv.q, ds_.mqa_qkv, s0, s1);
    pb.mme(dec_mme_.at(p + "idx_wkw"),    ds_.x_bf,    bv.idx_wkw,    ds_.mqa_ikw, -1, s1);
    pb.mme(dec_mme_.at(p + "moe_dn_f8"),  ds_.xsc_f8,  bv.moe_dn.q,   ds_.lat,     -1, s1);
    pb.mme(dec_mme_.at(p + "moe_gate"),   ds_.xsc_f32, bv.moe_gate,   ds_.rlogits, -1, s1);

    // 2. Fused QKV Rescale+Contiguous Q Pack+KV Commit+IK LayerNorm(+FP8Quant) + Rescale lat + Route512 (+ idx_wq [+ iq_quant_f8] if sparse) -> ONE SOB s2!
    const int s_iq_rt = (sparse && use_f8_ik) ? pb.alloc_sob() : -1;
    const int s2 = pb.alloc_sob();
    if (sparse) {
        pb.mme(dec_mme_.at(p + "idx_wq"), ds_.mqa_iq_in, bv.idx_wq, ds_.mqa_iq, s_ln, use_f8_ik ? s_iq_rt : s2);
    }
    {
        if (use_f8_ik) {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(bv.idx_knw, bf, {ID}), dtd(bv.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}),
                dtd(ikc, f8, {ID, kDecCapVirt}), dtd(iks, f32, {kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_d(mv_.idx_eps), {T * 37, 1, 1, 1, 1}, 0, 24, s1, s2, 0x2, tags_q);
        } else {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(bv.idx_knw, bf, {ID}), dtd(bv.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}), dtd(ikc, bf, {ID, kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_d(mv_.idx_eps), {T * 37, 1, 1, 1, 1}, 0, 24, s1, s2, 0x2, tags_q);
        }
        const DirectTpcTensor tl[] = {
            dtd(ds_.lat, bf, {L, T}), dtd(ds_.xsc_sc, f32, {1, T}),
            dtd(bv.moe_dn.s_int, f32, {L}), dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
        };
        pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {T * 3, 1, 1, 1, 1}, 0, std::min<uint32_t>(T * 3, 24), s1, s2);
        const DirectTpcTensor tr[] = {
            dtd(ds_.rlogits, f32, {E, T}), dtd(bv.moe_bias, f32, {E}),
            dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.top_rw, f32, {J, T}),
        };
        if (sparse && use_f8_ik) {
            // Strictly monotonic single-fence join: idx_wq + route512 -> s_iq_rt -> (moe_plan4 + iq_quant_f8) -> s2!
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s1, s_iq_rt);
            if (T > 1) {
                const DirectTpcTensor tp[] = {
                    dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}),
                    dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                };
                pb.tpc(isa_.at("m5_moe_plan4_gaudi2"), tp, {}, {1, 1, 1, 1, 1}, 0, 1, s_iq_rt, s2);
            }
            const DirectTpcTensor tiq[] = {
                dtd(ds_.mqa_iq, bf, {INH * ID, T}),
                dtd(ds_.mqa_iq_f8, f8, {INH * ID, T}),
                dtd(ds_.mqa_iq_sc, f32, {INH, T}),
            };
            pb.tpc(isa_.at("m5_iq_quant_f8_gaudi2"), tiq, {}, {2u * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(2u * T, 24u), s_iq_rt, s2);
        } else if (T == 1) {
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s1, s2);
        } else {
            // Run moe_plan4 BEFORE s2 (strictly monotonic s1 -> s_rt -> s2) so downstream MME idx_sc (s2 -> s_isc[0])
            // can NEVER fire s_isc[0] ahead of s_pl on TPC 1..23's shared fence_id and race moe_up_v4 against plan4!
            const int s_rt = pb.alloc_sob();
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s1, s_rt);
            const DirectTpcTensor tp[] = {
                dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}),
                dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
            };
            pb.tpc(isa_.at("m5_moe_plan4_gaudi2"), tp, {}, {1, 1, 1, 1, 1}, 0, 1, s_rt, s2);
        }
    }

    auto emit_moe_up = [&](int wait_s, int sig_s) {
        if (T == 1) {
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(bv.w1_wq, u8, {F, L / 2, E}), dtd(bv.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J, 1, 1, 1, 1}, 0, 24, wait_s, sig_s);
        } else {
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
                dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                dtd(bv.w1_wq, u8, {F, L / 2, E}), dtd(bv.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v4_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {24, 1, 1, 1, 1}, 0, 24, wait_s, sig_s);
        }
    };
    auto emit_moe_dn = [&](int wait_s, int sig_s) {
        if (T == 1) {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(bv.w2_wq, u8, {L, F / 2, E}), dtd(bv.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_gaudi2"), ts, {}, {(L / 256) * J * KS, 1, 1, 1, 1}, 0, 24, wait_s, sig_s);
        } else {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
                dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                dtd(bv.w2_wq, u8, {L, F / 2, E}), dtd(bv.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v4_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, wait_s, sig_s);
        }
    };

    const int s6_md = pb.alloc_sob();
    if (!sparse) {
        // 4. OVERLAP WAVE A: MME runs ONE d1/v4 Q@K^T || TPC runs (plan4 ->) moe_up_mxfp4_f8 -> join on combined SOB s4_mu!
        const int s4_mu = pb.alloc_sob();
        pb.mme(dec_mme_.at(p + "mqa_qk_" + std::to_string(S_bucket)), ds_.mqa_q, kc, ds_.mqa_scores, s2, s4_mu, {-1, 0, -1, -1});
        emit_moe_up(s2, s4_mu);
        // 5. VLM-Cached Scaled Causal Softmax (s4_mu->s5, unlocks P @ V!)
        const int s5 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 1};
            const DirectTpcTensor ts[] = {
                dtd(ds_.mqa_scores, bf, {S_bucket, NH * T}), dtd(ds_.pos0, i32, {1}),
                dtd(ds_.mqa_scores, bf, {S_bucket, NH * T}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * T, 24), s4_mu, s5);
        }
        // 6. OVERLAP WAVE B: MME runs ONE d1/v4 P@V || TPC runs moe_dn_mxfp4_f8 -> join on combined SOB s6_md!
        pb.mme(dec_mme_.at(p + "mqa_pv_" + std::to_string(S_bucket)), ds_.mqa_scores, vc, ds_.mqa_o, s5, s6_md, {-1, 1, -1, -1});
        emit_moe_dn(s4_mu, s6_md);
    } else {
        // O(1) Direct-SCAL Sparse-MQA (S_bucket > 2048 up to 1M!):
        //   Tiled DSA Indexer (65536 ping-pong chunks in 12 TB/s SRAM!) || moe_up -> 24-TPC Exact Sorted Top-2048 ->
        //   SRAM KV Gather -> T x d1_mqa_qk_2048 -> Unmasked Softmax -> (T x d1_mqa_pv_2048 || moe_dn)!
        const auto chunks = idx_chunks_for(S_bucket);
        const size_t n_ch = chunks.size();
        const uint64_t sc4_base = ds_.idx_sc4;
        const uint64_t sc4_stride = 4ull * INH * 65536ull * sizeof(float);
        const uint64_t isc_base = (uint64_t(T) * S_bucket <= 4ull * 524288ull) ? ds_.idx_isc : dec_idx_isc_.address();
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
            const uint64_t src_ik = ikc + uint64_t(offs[k]) * ID * (use_f8_ik ? 1ull : 2ull);
            const std::string nm = p + (use_f8_ik ? "idx_sc_f8_" : "idx_sc_") + std::to_string(sc);
            pb.mme(dec_mme_.at(nm), use_f8_ik ? ds_.mqa_iq_f8 : ds_.mqa_iq, src_ik, dst_sc, wait_s, s_isc[k],
                   {-1, int(10 + k), -1, -1});
        };
        auto emit_idx_tpc = [&](size_t k) {
            const uint32_t sc = chunks[k];
            const uint64_t src_sc = sc4_base + uint64_t(k & 1u) * sc4_stride;
            struct { float ws; int32_t off; } prm{w_scale, int32_t(offs[k])};
            if (use_f8_ik) {
                const DirectTpcTensor ts[] = {
                    dtd(src_sc, f32, {sc, INH, T}), dtd(ds_.mqa_ikw, bf, {ID + INH, T}),
                    dtd(ds_.mqa_iq_sc, f32, {INH, T}), dtd(iks, f32, {kDecCapVirt}),
                    dtd(ds_.pos0, i32, {1}), dtd(isc_base, f32, {S_bucket, T}),
                };
                const int tags_s[] = {-1, -1, -1, 3, -1, -1};
                pb.tpc(isa_.at("m5_idx_score_off_f8_gaudi2"), ts, dsrf_d(prm), {sc / 64u, T, 1, 1, 1}, 0, 24, s_isc[k], s_bsc[k], 0x2, tags_s);
            } else {
                const DirectTpcTensor ts[] = {
                    dtd(src_sc, f32, {sc, INH, T}), dtd(ds_.mqa_ikw, bf, {ID + INH, T}),
                    dtd(ds_.pos0, i32, {1}), dtd(isc_base, f32, {S_bucket, T}),
                };
                pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_d(prm), {sc / 64u, T, 1, 1, 1}, 0, 24, s_isc[k], s_bsc[k]);
            }
        };

        // Kick off first 1..2 MME indexer chunks overlapped with TPC moe_up!
        emit_idx_mme(0, s2);
        if (n_ch >= 2) emit_idx_mme(1, -1);
        const int s_up = pb.alloc_sob();
        emit_moe_up(s2, s_up);
        emit_idx_tpc(0);
        if (n_ch >= 2) emit_idx_tpc(1);
        for (size_t k = 2; k < n_ch; ++k) {
            emit_idx_mme(k, s_bsc[k - 2]);
            emit_idx_tpc(k);
        }

        // 6-Stage Pigeonhole-Bracketed Pure-VPU Exact 32-bit Float Top-2048 -> sorted top_idx[2048, T]
        const DirectTpcTensor ttk[] = {
            dtd(isc_base, f32, {S_bucket, T}), dtd(ds_.pos0, i32, {1}),
            dtd(ds_.mqa_tk_hist, i32, {4096, 24}), dtd(ds_.mqa_tk_meta, i32, {128, 4}),
            dtd(ds_.mqa_tk_cand, i32, {2048, 24}), dtd(ds_.mqa_top_idx, i32, {2048, T}),
        };
        const int s_tk0 = pb.alloc_sob(), s_tk1 = pb.alloc_sob(), s_tk2 = pb.alloc_sob();
        const int s_tk3 = pb.alloc_sob(), s_tk4 = pb.alloc_sob(), s_tk5 = pb.alloc_sob();
        const int32_t m0 = 0, m1 = 1, m2 = 2, m3 = 3, m4 = 4, m5 = 5;
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m0), {24, 1, 1, 1, 1}, 0, 24,     s_bsc.back(), s_tk0);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m1), {T,  1, 1, 1, 1}, 0, t_tpcs, s_tk0,        s_tk1);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m2), {24, 1, 1, 1, 1}, 0, 24,     s_tk1,        s_tk2);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m3), {T,  1, 1, 1, 1}, 0, t_tpcs, s_tk2,        s_tk3);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m4), {24, 1, 1, 1, 1}, 0, 24,     s_tk3,        s_tk4);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m5), {T,  1, 1, 1, 1}, 0, t_tpcs, s_tk4,        s_tk5);

        // Gather top-2048 K, V into 8 MiB SRAM buffer (mqa_k_sel, mqa_v_sel)
        const int s_gath = pb.alloc_sob();
        {
            const DirectTpcTensor tg[] = {
                dtd(ds_.mqa_top_idx, i32, {2048, T}), dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}),
                dtd(ds_.mqa_k_sel, bf, {D, 2048, T}), dtd(ds_.mqa_v_sel, bf, {D, 2048, T}),
            };
            const int tags_g[] = {-1, 0, 1, -1, -1};
            pb.tpc(isa_.at("m5_mqa_gather_kv_gaudi2"), tg, {}, {256, T, 1, 1, 1}, 0, 24, s_tk5, s_gath, 0x2, tags_g);
        }

        // Per-token Q@K_sel^T (exact parity with T=1!) -> Unmasked Softmax -> (P@V_sel || moe_dn)
        const int s_qk = pb.alloc_sob();
        const auto& t_qk2k = dec_mme_.at("d1_mqa_qk_2048");
        const auto& t_pv2k = dec_mme_.at("d1_mqa_pv_2048");
        for (uint32_t t = 0; t < T; ++t) {
            pb.mme(t_qk2k,
                   ds_.mqa_q + uint64_t(t) * 4096ull * 2ull,
                   ds_.mqa_k_sel + uint64_t(t) * 2048ull * D * 2ull,
                   ds_.mqa_scores + uint64_t(t) * NH * 2048ull * 2ull,
                   t == 0 ? s_gath : -1, s_qk);
        }
        const int s5 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 0};
            const DirectTpcTensor ts[] = {
                dtd(ds_.mqa_scores, bf, {2048, NH * T}), dtd(ds_.pos0, i32, {1}),
                dtd(ds_.mqa_scores, bf, {2048, NH * T}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * T, 24), s_qk, s5);
        }
        for (uint32_t t = 0; t < T; ++t) {
            pb.mme(t_pv2k,
                   ds_.mqa_scores + uint64_t(t) * NH * 2048ull * 2ull,
                   ds_.mqa_v_sel + uint64_t(t) * 2048ull * D * 2ull,
                   ds_.mqa_o + uint64_t(t) * 4096ull * 2ull,
                   t == 0 ? s5 : -1, s6_md);
        }
        emit_moe_dn(s5, s6_md);
    }
    // 7. RowQuant(mqa_o) -> FP8 (s6_md->s7, unlocks mqa_wo!)
    const int s7 = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtd(ds_.mqa_o, bf, {NH * D, T}), dtd(ds_.mqa_o_f8, f8, {NH * D, T}), dtd(ds_.mqa_o_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, t_tpcs, s6_md, s7);
    }
    // 8. OVERLAP WAVE C: MME runs mqa_wo || TPC runs moe_combine_norm_f8 -> join on combined SOB s8_mc (strictly FIFO!)
    const int s8_mc = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "sh_w2_f8"), ds_.mqa_o_f8, bv.mqa_wo.q, ds_.wo_raw, s7, s8_mc);

    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.ys, bf, {L, J * KS, T}), dtd(ds_.top_rw, f32, {J, T}),
            dtd(bv.moe_norm, bf, {L}), dtd(ds_.comb_f8, f8, {L, T}), dtd(ds_.comb_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s6_md, s8_mc);
    }
    // 9. OVERLAP WAVE D: MME runs moe_up_f8 (s8_mc->s14) || TPC runs WideWrite(s_mid) + WideReadNormF8(ffn) (s8_mc->s9->s12)
    const int s14 = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "moe_up_f8"), ds_.comb_f8, bv.moe_up.q, ds_.routed_raw, s8_mc, s14);

    const int s9 = pb.alloc_sob();
    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor tw[] = {
            dtd(s_in, bf, {SW, T}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.mqa_o_sc, f32, {1, T}), dtd(bv.mqa_wo.s_int, f32, {H}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.mqa_o_sc, f32, {1, T}), dtd(bv.mqa_wo.s_int, f32, {H}),
            dtd(bv.attn_wl, f32, {3}), dtd(bv.attn_rt, f32, {3}), dtd(s_mid, bf, {SW, T}),
        };
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s8_mc, s9);
    }
    const int s12 = pb.alloc_sob();
    {
        const DirectTpcTensor tf[] = {
            dtd(s_mid, bf, {SW, T}), dtd(bv.ffn_rl, f32, {3}), dtd(bv.ffn_nw, bf, {H}),
            dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tf, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s9, s12);
    }
    pb.mme(dec_mme_.at(p + "sh_w1_f8"),  ds_.x_f8,    bv.sh_w1.q,  ds_.sh1,        s12,  s14);

    const int s16 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.sh1, bf, {F, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bv.sh_w1.s_int, f32, {F}),
            dtd(ds_.sh1_f8, f8, {F, T}), dtd(ds_.sh1_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s14, s16);
    }
    const int s17 = pb.alloc_sob();
    pb.mme(dec_mme_.at(p + "sh_w2_f8"), ds_.sh1_f8, bv.sh_w2.q, ds_.sh2_raw, s16, s17);

    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 1};
        const DirectTpcTensor ts[] = {
            dtd(s_mid, bf, {SW, T}),
            dtd(ds_.routed_raw, bf, {H, T}), dtd(ds_.comb_sc, f32, {1, T}), dtd(bv.moe_up.s_int, f32, {H}),
            dtd(ds_.sh2_raw,    bf, {H, T}), dtd(ds_.sh1_sc,  f32, {1, T}), dtd(bv.sh_w2.s_int,  f32, {H}),
            dtd(bv.ffn_wl, f32, {3}), dtd(bv.ffn_rt, f32, {3}), dtd(s_out, bf, {SW, T}),
        };
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, s17, -1);
    }

    P->prepare();
    auto& ref = *P;
    dec_mqa_plans_.emplace(key, std::move(P));
    return ref;
}

// head_mode: 0 = full BF16 logits, 1 = on-device argmax, 2 = on-device exact TopK/MinP certificate
DirectPlan& Mistral5Direct::get_dec_head(uint32_t T, int in_side, int head_mode, bool export_hf,
                                         uint64_t hf_dst, uint64_t lg_dst) {
    const bool use_f8 = mv_.use_fp8_lm && (head_mode != 0) && (mv_.lm_head_f8.q != 0);
    const uint64_t hf_out = (export_hf && hf_dst != 0) ? hf_dst : ds_.h_final;
    const auto key = std::make_tuple(T, in_side, head_mode, export_hf);
    auto it = dec_head_plans_.find(key);
    if (it != dec_head_plans_.end()) {
        DirectPlan& ref = *it->second;
        ref.patch_addr(0, hf_out);
        ref.patch_addr(1, lg_dst);
        return ref;
    }

    const std::string p = (T == 1) ? "d1_" : "v4_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, V = 262144;
    const uint64_t s_in = ds_.streams[in_side];
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24);

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PlanBuilder pb(*P);

    const int s0 = pb.alloc_sob();
    if (use_f8) {
        const DirectTpcTensor ts[] = {
            dtd(s_in, bf, {SW, T}), dtd(mv_.ro_rl, f32, {3}), dtd(mv_.final_nw, bf, {H}),
            dtd(hf_out, bf, {H, T}), dtd(ds_.h_final_f8, f8, {H, T}), dtd(ds_.h_final_sc, f32, {1, T}),
        };
        const int tags[] = {-1, -1, -1, 0, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    } else {
        const DirectTpcTensor ts[] = {
            dtd(s_in, bf, {SW, T}), dtd(mv_.ro_rl, f32, {3}), dtd(mv_.final_nw, bf, {H}),
            dtd(hf_out, bf, {H, T}),
        };
        const int tags[] = {-1, -1, -1, 0};
        pb.tpc(isa_.at("m5_wide_read_norm_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    }

    if (head_mode == 0) {
        pb.mme(dec_mme_.at(p + "lmhead_bf16"), hf_out, mv_.lm_head_bf16, lg_dst, s0, -1, {0, -1, 1, -1});
    } else {
        const int s1 = pb.alloc_sob();
        if (use_f8) pb.mme(dec_mme_.at(p + "lmhead_f8"),   ds_.h_final_f8, mv_.lm_head_f8.q, lg_dst, s0, s1, {-1, -1, 1, -1});
        else        pb.mme(dec_mme_.at(p + "lmhead_bf16"), hf_out,         mv_.lm_head_bf16, lg_dst, s0, s1, {0,  -1, 1, -1});

        if (head_mode == 2) {
            const uint32_t P_part = (T <= 4u) ? 6u : 3u;
            const uint64_t wsc_addr = use_f8 ? mv_.lm_head_f8.s_lin : lg_dst;
            const DirectTpcTensor tk[] = {
                dtd(lg_dst,                   f32, {V, T}),
                dtd(wsc_addr,                 f32, {V}),
                dtd(ds_.h_final_sc,           f32, {1, T}),
                dtd(dec_topk_val_.address(),  f32, {256, P_part, T}),
                dtd(dec_topk_idx_.address(),  i32, {256, P_part, T}),
                dtd(dec_topk_meta_.address(), f32, {64,  P_part, T}),
            };
            const int tags_k[] = {1, -1, -1, -1, -1, -1};
            struct { int32_t use_wsc, P; } pk{use_f8 ? 1 : 0, int32_t(P_part)};
            const uint32_t grid_k = P_part * T;
            pb.tpc(isa_.at("m5_logits_topk_f32_gaudi2"), tk, dsrf_d(pk), {grid_k, 1, 1, 1, 1}, 0,
                   std::min<uint32_t>(grid_k, 24u), s1, -1, 0x2, tags_k);
        } else {
            const int s2 = pb.alloc_sob();
            const uint64_t wsc_addr = use_f8 ? mv_.lm_head_f8.s_lin : ds_.h_final_sc;
            const DirectTpcTensor ta[] = {
                dtd(lg_dst, f32, {V, T}), dtd(wsc_addr, f32, {V}),
                dtd(ds_.part_val, f32, {24, T}), dtd(ds_.part_idx, i32, {24, T}), dtd(ds_.argmax, i32, {T}),
            };
            const int tags_a[] = {1, -1, -1, -1, -1};
            struct { int32_t mode, use_wsc; } p0{0, use_f8 ? 1 : 0}, p1{1, 0};
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_d(p0), {24, 1, 1, 1, 1}, 0, 24, s1, s2, 0x2, tags_a);
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_d(p1), {1, 1, 1, 1, 1},  0, 1,  s2, -1, 0x2, tags_a);
        }
    }

    P->prepare();
    auto& ref = *P;
    dec_head_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::download_topk_parts(uint32_t T, uint32_t count, M5TopKPart* out) {
    const uint32_t P_part  = (T <= 4u) ? 6u : 3u;
    const uint32_t n_cands = P_part * 256u;
    const uint32_t n_meta  = P_part * 64u;
    std::vector<float>   h_val(size_t(count) * n_cands);
    std::vector<int32_t> h_idx(size_t(count) * n_cands);
    std::vector<float>   h_meta(size_t(count) * n_meta);
    const DirectRuntime::PdmaD2H d2h[] = {
        {dec_topk_val_.address(),  h_val.data(),  uint32_t(h_val.size()  * sizeof(float))},
        {dec_topk_idx_.address(),  h_idx.data(),  uint32_t(h_idx.size()  * sizeof(int32_t))},
        {dec_topk_meta_.address(), h_meta.data(), uint32_t(h_meta.size() * sizeof(float))},
    };
    rt_->pdma_d2h_scatter_sync(d2h);
    for (uint32_t s = 0; s < count; ++s) {
        auto& dst = out[s];
        dst.n_cands = n_cands;
        std::memcpy(dst.val.data(), h_val.data() + size_t(s) * n_cands, n_cands * sizeof(float));
        std::memcpy(dst.idx.data(), h_idx.data() + size_t(s) * n_cands, n_cands * sizeof(int32_t));
        const float* mp = h_meta.data() + size_t(s) * n_meta;
        float mb = -3.402823466e+38f;
        float ml = -3.402823466e+38f;
        for (uint32_t p = 0; p < P_part; ++p) {
            mb = std::max(mb, mp[p * 64u + 0u]);
            ml = std::max(ml, mp[p * 64u + 1u]);
        }
        dst.max_bound = mb;
        dst.max_logit = ml;
        dst.row_xsc   = mp[2u];
    }
}

void Mistral5Direct::download_logits_row(uint64_t lg_dst, uint32_t row, std::vector<float>& out) {
    constexpr size_t V = 262144ull;
    out.resize(V);
    rt_->download_sync(lg_dst + uint64_t(row) * V * sizeof(float), out.data(), V * sizeof(float));
}

void Mistral5Direct::run_decode(std::span<const int32_t> tokens,
                                const M5DirectStateView& st,
                                bool want_logits,
                                std::vector<float>* logits_out,
                                int32_t* argmax_out,
                                M5TopKPart* topk_out,
                                std::span<const M5DirectImgInject> img_inj) {
    const uint32_t T = uint32_t(tokens.size());
    if (!decode_ready_ || (T != 1 && T != 4))
        throw std::logic_error("m5_direct_dec: unsupported T or not initialized");
    const uint32_t avail = st.pos + T;
    if (avail > 1048576u)
        throw std::logic_error("m5_direct_dec: avail > 1048576 not supported");
    const uint32_t S_bucket = dec_kv_bucket(avail);
    if (S_bucket > 2048u && st.cap < S_bucket)
        throw std::logic_error("m5_direct_dec: KV cap smaller than required indexer bucket");
    const bool use_f8_ik = fp8_ik_ready_ && (st.ik_scale != nullptr);
    const bool want_tk   = (topk_out != nullptr) && topk_ready_;
    const bool need_lg   = !want_tk && want_logits && (logits_out != nullptr);
    const int head_mode  = want_tk ? 2 : (need_lg ? 0 : 1);

    const auto t0 = std::chrono::steady_clock::now();

    // Prepare control inputs (toks, rows, pos0) in SRAM via ONE scatter H2D!
    int32_t h_toks[4] = {}, h_rows[4] = {}, h_pos0 = int32_t(st.pos);
    for (uint32_t t = 0; t < T; ++t) {
        h_toks[t] = tokens[t];
        h_rows[t] = int32_t(st.pos + t);
    }
    const DirectRuntime::PdmaH2D h2d[] = {
        {h_toks,  ds_.toks, uint32_t(T * sizeof(int32_t))},
        {h_rows,  ds_.rows, uint32_t(T * sizeof(int32_t))},
        {&h_pos0, ds_.pos0, sizeof(int32_t)},
    };
    rt_->pdma_h2d_scatter_sync(h2d);

    // Assemble the 42-plan chain: Embed -> 40 Blocks -> Head.
    // With img_inj: Embed -> BF16 image injection -> 40 Blocks + Head (two chained runs).
    std::vector<DirectPlan*> chain;
    chain.reserve(mv_.blocks.size() + 2);
    if (img_inj.empty()) {
        chain.push_back(&get_dec_embed(T));
    } else {
        DirectPlan* pe = &get_dec_embed(T);
        rt_->run_chain(std::span<DirectPlan* const>(&pe, 1));
        run_img_inject(img_inj, ds_.streams[0]);
    }

    int cur_side = 0;
    for (uint32_t b = 0; b < mv_.blocks.size(); ++b) {
        const auto& bv = mv_.blocks[b];
        if (bv.is_gdp) {
            const uint32_t gi = uint32_t(bv.mixer_idx);
            chain.push_back(&get_dec_gdp_block(
                T, b, cur_side, st.save_snaps,
                (*st.gdp_ssm_in)[gi], (*st.gdp_ssm_out)[gi],
                (*st.gdp_conv_in)[gi], (*st.gdp_conv_out)[gi]));
        } else {
            const uint32_t mi = uint32_t(bv.mixer_idx);
            const uint64_t iks = use_f8_ik ? (*st.ik_scale)[mi] : 0ull;
            chain.push_back(&get_dec_mqa_block(
                T, b, cur_side, S_bucket, use_f8_ik,
                (*st.k_cache)[mi], (*st.v_cache)[mi], (*st.ik_cache)[mi], iks));
        }
        cur_side ^= 1;
    }

    chain.push_back(&get_dec_head(T, cur_side, head_mode, st.export_h_final, st.h_final_dst, st.logits_dst));

    // Execute ALL 42 plans back-to-back in ONE hardware-chained run_chain!
    static const bool dec_prof = (std::getenv("G2E_M5_DEC_PROF") && std::string(std::getenv("G2E_M5_DEC_PROF")) == "1");
    static bool dec_probed_t[5] = {};
    if (dec_prof && img_inj.empty() && !dec_probed_t[T]) {
        dec_probed_t[T] = true;
        auto time1 = [&](DirectPlan* pl) {
            DirectPlan* a[1] = {pl};
            rt_->run_chain(a);
            double s = 0;
            for (int r = 0; r < 10; ++r) s += rt_->run_chain(a);
            return s * 1e-4;
        };
        double t_emb = time1(chain[0]);
        double t_gn = 0, t_gd = 0, t_gm = 0, t_mm = 0;
        int c_gn = 0, c_gd = 0, c_gm = 0, c_mm = 0;
        for (uint32_t b = 0; b < mv_.blocks.size(); ++b) {
            const auto& bv = mv_.blocks[b];
            if (bv.is_gdp && bv.ffn_kind == 0 && !c_gn) { t_gn = time1(chain[1 + b]); ++c_gn; }
            if (bv.is_gdp && bv.ffn_kind == 1 && !c_gd) { t_gd = time1(chain[1 + b]); ++c_gd; }
            if (bv.is_gdp && bv.ffn_kind == 2 && !c_gm) { t_gm = time1(chain[1 + b]); ++c_gm; }
            if (!bv.is_gdp && !c_mm)                    { t_mm = time1(chain[1 + b]); ++c_mm; }
        }
        double t_hd = time1(chain.back());
        std::fprintf(stderr, "  [m5_dec_prof T=%u] emb=%.3f | gdp_none=%.3f gdp_dense=%.3f gdp_moe=%.3f mqa_moe=%.3f | head=%.3f ms\n",
                     T, t_emb, t_gn, t_gd, t_gm, t_mm, t_hd);
    }
    static const bool stage_prof = (std::getenv("G2E_M5_STAGE_PROF") && std::string(std::getenv("G2E_M5_STAGE_PROF")) == "1");
    static bool stage_probed_t[5] = {};
    if (stage_prof && !stage_probed_t[T]) {
        stage_probed_t[T] = true;
        const std::string p = (T == 1) ? "d1_" : "v4_";
        const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
        const uint32_t H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
        const uint32_t E = 512, J = 10, L = 768, F = 4096, DF = 12288, QKV_D = 4608, NH = 16;
        const uint32_t t_tpcs = std::min<uint32_t>(T, 24);
        // Find a GDP+MoE block, a GDP+Dense block, and an MQA block
        const M5DirectBlockView* bgm = nullptr;
        const M5DirectBlockView* bgd = nullptr;
        const M5DirectBlockView* bmm = nullptr;
        for (const auto& bv : mv_.blocks) {
            if (bv.is_gdp && bv.ffn_kind == 2 && !bgm) bgm = &bv;
            if (bv.is_gdp && bv.ffn_kind == 1 && !bgd) bgd = &bv;
            if (!bv.is_gdp && !bmm) bmm = &bv;
        }
        auto bench_stage = [&](const char* name, auto&& build_fn) {
            DirectPlan pl(*rt_);
            pl.set_tpc_merge(true); pl.set_tpc_lean(true); pl.set_mme_merge(true);
            PlanBuilder pb(pl);
            build_fn(pb);
            pl.prepare();
            DirectPlan* a[1] = {&pl};
            for (int w = 0; w < 3; ++w) rt_->run_chain(a);
            double s = 0;
            for (int r = 0; r < 20; ++r) s += rt_->run_chain(a);
            std::fprintf(stderr, "    [stage T=%u] %-26s : %6.1f us\n", T, name, s / 20.0);
        };
        if (bgm && bgd && bmm) {
            const uint32_t gi = uint32_t(bgm->mixer_idx), mi = uint32_t(bmm->mixer_idx);
            std::fprintf(stderr, "  === [m5_stage_prof T=%u S_bucket=%u] ===\n", T, S_bucket);
            bench_stage("wide_read_norm_f8 (1x)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ta[] = {
                    dtd(ds_.streams[0], bf, {SW, T}), dtd(bgm->attn_rl, f32, {3}), dtd(bgm->attn_nw, bf, {H}),
                    dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ta, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("bf16_to_f32 (3072)", [&](PlanBuilder& pb) {
                const DirectTpcTensor tf[] = {dtd(ds_.xsc_bf, bf, {H, T}), dtd(ds_.xsc_f32, f32, {H, T})};
                pb.tpc(isa_.at("m5_bf16_to_f32_gaudi2"), tf, {}, {T * (H / 128), 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("mme_gdp_qkvg_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "gdp_qkvg_f8"), ds_.x_f8, bgm->gdp_wqkvg.q, ds_.qkvg, -1, -1);
            });
            bench_stage("mme_gdp_db", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "gdp_db"), ds_.x_bf, bgm->gdp_wdb, ds_.db, -1, -1);
            });
            bench_stage("conv_silu_f8s", [&](PlanBuilder& pb) {
                const DirectTpcTensor cout_t = st.save_snaps ? dtd((*st.gdp_conv_out)[gi], bf, {CC, 3, T}) : dtd((*st.gdp_conv_out)[gi], bf, {CC, 3});
                const DirectTpcTensor ts[] = {
                    dtd(ds_.qkvg, bf, {QKVG, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bgm->gdp_wqkvg.s_int, f32, {QKVG}),
                    dtd((*st.gdp_conv_in)[gi], bf, {CC, 3}), dtd(bgm->gdp_conv, bf, {CC, 4}), dtd(ds_.qkv_c, bf, {CC, T}), cout_t,
                };
                const int32_t nv0 = 0;
                pb.tpc(isa_.at("m5_gdp_conv_silu_f8s_gaudi2"), ts, dsrf_d(nv0), {CC / 128, 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("gdp_recur_f32", [&](PlanBuilder& pb) {
                const DirectTpcTensor sout_t = st.save_snaps ? dtd((*st.gdp_ssm_out)[gi], f32, {128, 64, 24, T}) : dtd((*st.gdp_ssm_out)[gi], f32, {128, 64, 24});
                const DirectTpcTensor ts[] = {
                    dtd((*st.gdp_ssm_in)[gi], f32, {128, 64, 24}), dtd(ds_.qkv_c, bf, {CC, T}), dtd(ds_.db, bf, {DB, T}),
                    dtd(bgm->gdp_alog, f32, {24}), dtd(bgm->gdp_dtb, f32, {24}), sout_t, dtd(ds_.gdp_y, f32, {64, 24, T}),
                };
                pb.tpc(isa_.at("m5_gdp_recur_f32_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("gdp_onorm_f8s_f8", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.gdp_y, f32, {64, 24, T}), dtd(ds_.qkvg, bf, {QKVG, T}),
                    dtd(ds_.x_sc, f32, {1, T}), dtd(bgm->gdp_wqkvg.s_lin, f32, {QKVG}),
                    dtd(bgm->gdp_onorm, bf, {ODIM}), dtd(ds_.gdp_og_f8, f8, {ODIM, T}), dtd(ds_.gdp_og_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("mme_gdp_wo_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "gdp_wo_f8"), ds_.gdp_og_f8, bgm->gdp_wo.q, ds_.wo_raw, -1, -1);
            });
            bench_stage("fp8_wide_write (add2=0)", [&](PlanBuilder& pb) {
                struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
                const DirectTpcTensor ts[] = {
                    dtd(ds_.streams[0], bf, {SW, T}),
                    dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bgm->gdp_wo.s_int, f32, {H}),
                    dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.gdp_og_sc, f32, {1, T}), dtd(bgm->gdp_wo.s_int, f32, {H}),
                    dtd(bgm->attn_wl, f32, {3}), dtd(bgm->attn_rt, f32, {3}), dtd(ds_.streams[2], bf, {SW, T}),
                };
                pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), ts, dsrf_d(prm), {T * (H / 128), 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("mme_dense_w1_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "dense_w1_f8"), ds_.x_f8, bgd->ffn_w1.q, ds_.sh1, -1, -1);
            });
            bench_stage("clamped_relu2_f8s (12288)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.sh1, bf, {DF, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bgd->ffn_w1.s_int, f32, {DF}),
                    dtd(ds_.sh1_f8, f8, {DF, T}), dtd(ds_.sh1_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("clamped_relu2_f8s (4096)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.sh1, bf, {F, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(bgm->sh_w1.s_int, f32, {F}),
                    dtd(ds_.sh1_f8, f8, {F, T}), dtd(ds_.sh1_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("mme_sh_w1_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "sh_w1_f8"), ds_.x_f8, bgm->sh_w1.q, ds_.sh1, -1, -1);
            });
            bench_stage("mme_sh_w2_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "sh_w2_f8"), ds_.sh1_f8, bgm->sh_w2.q, ds_.sh2_raw, -1, -1);
            });
            bench_stage("mme_moe_gate+dn", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "moe_gate"), ds_.xsc_f32, bgm->moe_gate, ds_.rlogits, -1, -1);
                pb.mme(dec_mme_.at(p + "moe_dn_f8"), ds_.xsc_f8, bgm->moe_dn.q, ds_.lat, -1, -1);
            });
            bench_stage("route512", [&](PlanBuilder& pb) {
                const DirectTpcTensor tr[] = {
                    dtd(ds_.rlogits, f32, {E, T}), dtd(bgm->moe_bias, f32, {E}),
                    dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.top_rw, f32, {J, T}),
                };
                pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("moe_up_mxfp4 (BF16)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.lat, bf, {L, T}), dtd(ds_.top_idx, i32, {J, T}),
                    dtd(bgm->w1_wq, u8, {F, L / 2, E}), dtd(bgm->w1_bs, u8, {F, L / 32, E}),
                    dtd(ds_.act, bf, {F, J, T}),
                };
                pb.tpc(isa_.at("m5_moe_up_mxfp4_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J * T, 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            if (T == 1) {
                bench_stage("moe_up_mxfp4_f8 (T1)", [&](PlanBuilder& pb) {
                    const DirectTpcTensor ts[] = {
                        dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}), dtd(ds_.top_idx, i32, {J, T}),
                        dtd(bgm->w1_wq, u8, {F, L / 2, E}), dtd(bgm->w1_bs, u8, {F, L / 32, E}),
                        dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
                    };
                    pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J, 1, 1, 1, 1}, 0, 24, -1, -1);
                });
                bench_stage("moe_dn_mxfp4_f8 (T1 KS4)", [&](PlanBuilder& pb) {
                    const DirectTpcTensor ts[] = {
                        dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                        dtd(bgm->w2_wq, u8, {L, F / 2, E}), dtd(bgm->w2_bs, u8, {L, F / 32, E}),
                        dtd(ds_.ys, bf, {L, J * 4, T}),
                    };
                    pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_gaudi2"), ts, {}, {(L / 256) * J * 4, 1, 1, 1, 1}, 0, 24, -1, -1);
                });
            } else {
                bench_stage("moe_up_mxfp4_f8_v4 (T4)", [&](PlanBuilder& pb) {
                    const DirectTpcTensor ts[] = {
                        dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
                        dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                        dtd(bgm->w1_wq, u8, {F, L / 2, E}), dtd(bgm->w1_bs, u8, {F, L / 32, E}),
                        dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
                    };
                    pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_v4_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {24, 1, 1, 1, 1}, 0, 24, -1, -1);
                });
                bench_stage("moe_dn_mxfp4_f8_v4 (KS4)", [&](PlanBuilder& pb) {
                    const DirectTpcTensor ts[] = {
                        dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
                        dtd(ds_.u_exp, i32, {41}), dtd(ds_.u_cnt, i32, {40}), dtd(ds_.u_tok, i32, {4, 40}), dtd(ds_.u_slot, i32, {4, 40}),
                        dtd(bgm->w2_wq, u8, {L, F / 2, E}), dtd(bgm->w2_bs, u8, {L, F / 32, E}),
                        dtd(ds_.ys, bf, {L, J * 4, T}),
                    };
                    pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_v4_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24, -1, -1);
                });
            }
            bench_stage("moe_dn_mxfp4 (KS=4)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.act, bf, {F, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                    dtd(bgm->w2_wq, u8, {L, F / 2, E}), dtd(bgm->w2_bs, u8, {L, F / 32, E}),
                    dtd(ds_.ys, bf, {L, J * 4, T}),
                };
                pb.tpc(isa_.at("m5_moe_dn_mxfp4_gaudi2"), ts, {}, {(L / 256) * J * 4 * T, 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("moe_dn_mxfp4 (KS=1)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.act, bf, {F, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                    dtd(bgm->w2_wq, u8, {L, F / 2, E}), dtd(bgm->w2_bs, u8, {L, F / 32, E}),
                    dtd(ds_.ys, bf, {L, J, T}),
                };
                pb.tpc(isa_.at("m5_moe_dn_mxfp4_gaudi2"), ts, {}, {(L / 256) * J * T, 1, 1, 1, 1}, 0, 24, -1, -1);
            });
            bench_stage("moe_combine_norm (KS=4)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.ys, bf, {L, J * 4, T}), dtd(ds_.top_rw, f32, {J, T}),
                    dtd(bgm->moe_norm, bf, {L}), dtd(ds_.comb_f8, f8, {L, T}), dtd(ds_.comb_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("moe_combine_norm (KS=1)", [&](PlanBuilder& pb) {
                const DirectTpcTensor ts[] = {
                    dtd(ds_.ys, bf, {L, J, T}), dtd(ds_.top_rw, f32, {J, T}),
                    dtd(bgm->moe_norm, bf, {L}), dtd(ds_.comb_f8, f8, {L, T}), dtd(ds_.comb_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
            bench_stage("mme_moe_up_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "moe_up_f8"), ds_.comb_f8, bgm->moe_up.q, ds_.routed_raw, -1, -1);
            });
            bench_stage("mme_mqa_qkv_f8", [&](PlanBuilder& pb) {
                pb.mme(dec_mme_.at(p + "mqa_qkv_f8"), ds_.x_f8, bmm->mqa_wqkv.q, ds_.mqa_qkv, -1, -1);
            });
            bench_stage("mme_mqa_qk (Tx d1)", [&](PlanBuilder& pb) {
                const auto& t_qk = dec_mme_.at("d1_mqa_qk_" + std::to_string(S_bucket));
                for (uint32_t t = 0; t < T; ++t)
                    pb.mme(t_qk, ds_.mqa_qkv + uint64_t(t) * QKV_D * 2ull, (*st.k_cache)[mi],
                           ds_.mqa_scores + uint64_t(t) * NH * S_bucket * 2ull, -1, -1);
            });
            if (T == 4) {
                bench_stage("mme_mqa_qk (1x v4)", [&](PlanBuilder& pb) {
                    pb.mme(dec_mme_.at("v4_mqa_qk_" + std::to_string(S_bucket)), ds_.mqa_qkv, (*st.k_cache)[mi], ds_.mqa_scores, -1, -1);
                });
            }
            bench_stage("mqa_softmax", [&](PlanBuilder& pb) {
                struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(256.0)), 1};
                const DirectTpcTensor ts[] = {
                    dtd(ds_.mqa_scores, bf, {S_bucket, NH * T}), dtd(ds_.pos0, i32, {1}),
                    dtd(ds_.mqa_scores, bf, {S_bucket, NH * T}),
                };
                pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * T, 24), -1, -1);
            });
            bench_stage("mme_mqa_pv (Tx d1)", [&](PlanBuilder& pb) {
                const auto& t_pv = dec_mme_.at("d1_mqa_pv_" + std::to_string(S_bucket));
                for (uint32_t t = 0; t < T; ++t)
                    pb.mme(t_pv, ds_.mqa_scores + uint64_t(t) * NH * S_bucket * 2ull, (*st.v_cache)[mi],
                           ds_.mqa_o + uint64_t(t) * 4096ull * 2ull, -1, -1);
            });
            if (T == 4) {
                bench_stage("mme_mqa_pv (1x v4)", [&](PlanBuilder& pb) {
                    pb.mme(dec_mme_.at("v4_mqa_pv_" + std::to_string(S_bucket)), ds_.mqa_scores, (*st.v_cache)[mi], ds_.mqa_o, -1, -1);
                });
            }
            bench_stage("row_quant_f8 (4096)", [&](PlanBuilder& pb) {
                const DirectTpcTensor tq[] = {
                    dtd(ds_.mqa_o, bf, {4096, T}), dtd(ds_.mqa_o_f8, f8, {4096, T}), dtd(ds_.mqa_o_sc, f32, {1, T}),
                };
                pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, t_tpcs, -1, -1);
            });
        }
    }
    static const bool sp_prof = (std::getenv("G2E_M5_SP_PROF") && std::string(std::getenv("G2E_M5_SP_PROF")) == "1");
    static bool sp_probed[5] = {};
    if (sp_prof && S_bucket >= 524288u && !sp_probed[T]) {
        sp_probed[T] = true;
        const std::string p = (T == 1) ? "d1_" : "v4_";
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const uint32_t INH = 4, ID = 128, D = 256, NH = 16;
        const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
        const uint64_t sc4_s = ds_.idx_sc4, isc_s = ds_.idx_isc;
        const uint64_t sc4_h = dec_idx_sc4_.address(), isc_h = dec_idx_isc_.address();
        const uint64_t kc0 = (*st.k_cache)[0], vc0 = (*st.v_cache)[0], ikc0 = (*st.ik_cache)[0];
        auto time_s = [&](const char* name, auto&& fn) {
            DirectPlan pl(*rt_);
            pl.set_tpc_merge(false); pl.set_tpc_lean(true); pl.set_mme_merge(false);
            PlanBuilder pb(pl);
            fn(pb);
            pl.prepare();
            DirectPlan* a[1] = {&pl};
            for (int w = 0; w < 2; ++w) rt_->run_chain(a);
            double s = 0;
            for (int r = 0; r < 10; ++r) s += rt_->run_chain(a);
            std::fprintf(stderr, "    [sp512k T=%u] %-28s : %7.1f us\n", T, name, s / 10.0);
        };
        std::fprintf(stderr, "  === [m5_sp512k_prof T=%u S=%u] ===\n", T, S_bucket);
        time_s("idx_mme 1x65536 -> SRAM", [&](PlanBuilder& pb) {
            pb.mme(dec_mme_.at(p + "idx_sc_65536"), ds_.mqa_iq, ikc0, sc4_s, -1, -1);
        });
        time_s("idx_mme 1x65536 -> HBM", [&](PlanBuilder& pb) {
            pb.mme(dec_mme_.at(p + "idx_sc_65536"), ds_.mqa_iq, ikc0, sc4_h, -1, -1);
        });
        time_s("idx_score_off 65536 SRAM->SRAM", [&](PlanBuilder& pb) {
            struct { float ws; int32_t off; } prm{0.044194f, 0};
            const DirectTpcTensor ts[] = {
                dtd(sc4_s, f32, {65536, INH, T}), dtd(ds_.mqa_ikw, bf, {ID + INH, T}),
                dtd(ds_.pos0, i32, {1}), dtd(isc_s, f32, {S_bucket, T}),
            };
            pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_d(prm), {65536u / 64u, T, 1, 1, 1}, 0, 24, -1, -1);
        });
        time_s("idx_score_off 65536 HBM->HBM", [&](PlanBuilder& pb) {
            struct { float ws; int32_t off; } prm{0.044194f, 0};
            const DirectTpcTensor ts[] = {
                dtd(sc4_h, f32, {65536, INH, T}), dtd(ds_.mqa_ikw, bf, {ID + INH, T}),
                dtd(ds_.pos0, i32, {1}), dtd(isc_h, f32, {S_bucket, T}),
            };
            pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_d(prm), {65536u / 64u, T, 1, 1, 1}, 0, 24, -1, -1);
        });
        // Run full 8-chunk score write into SRAM isc_s first so topk sees real scores
        {
            DirectPlan pl(*rt_); pl.set_tpc_lean(true); PlanBuilder pb(pl);
            for (uint32_t k = 0; k < 8u; ++k) {
                int s1 = pb.alloc_sob();
                pb.mme(dec_mme_.at(p + "idx_sc_65536"), ds_.mqa_iq, ikc0 + uint64_t(k) * 65536ull * ID * 2ull, sc4_s, -1, s1);
                struct { float ws; int32_t off; } prm{0.044194f, int32_t(k * 65536u)};
                const DirectTpcTensor ts[] = {
                    dtd(sc4_s, f32, {65536, INH, T}), dtd(ds_.mqa_ikw, bf, {ID + INH, T}),
                    dtd(ds_.pos0, i32, {1}), dtd(isc_s, f32, {S_bucket, T}),
                };
                pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_d(prm), {65536u / 64u, T, 1, 1, 1}, 0, 24, s1, -1);
            }
            pl.prepare(); DirectPlan* a[1] = {&pl}; rt_->run_chain(a);
        }
        const DirectTpcTensor ttk[] = {
            dtd(isc_s, f32, {S_bucket, T}), dtd(ds_.pos0, i32, {1}),
            dtd(ds_.mqa_tk_hist, i32, {4096, 24}), dtd(ds_.mqa_tk_meta, i32, {128, 4}),
            dtd(ds_.mqa_tk_cand, i32, {2048, 24}), dtd(ds_.mqa_top_idx, i32, {2048, T}),
        };
        for (int m = 0; m < 6; ++m) {
            char nm[48]; std::snprintf(nm, sizeof(nm), "topk2048 mode=%d (SRAM)", m);
            time_s(nm, [&](PlanBuilder& pb) {
                const uint32_t g = (m & 1) ? T : 24u;
                const uint32_t nt = (m & 1) ? t_tpcs : 24u;
                pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m), {g, 1, 1, 1, 1}, 0, nt, -1, -1);
            });
        }
        time_s("mqa_gather_kv (2048 x T)", [&](PlanBuilder& pb) {
            const DirectTpcTensor tg[] = {
                dtd(ds_.mqa_top_idx, i32, {2048, T}), dtd(kc0, bf, {D, kDecCapVirt}), dtd(vc0, bf, {D, kDecCapVirt}),
                dtd(ds_.mqa_k_sel, bf, {D, 2048, T}), dtd(ds_.mqa_v_sel, bf, {D, 2048, T}),
            };
            pb.tpc(isa_.at("m5_mqa_gather_kv_gaudi2"), tg, {}, {256, T, 1, 1, 1}, 0, 24, -1, -1);
        });
        time_s("mqa_qk+sm+pv (2048 x T)", [&](PlanBuilder& pb) {
            int sq = pb.alloc_sob(), ss = pb.alloc_sob();
            for (uint32_t t = 0; t < T; ++t)
                pb.mme(dec_mme_.at("d1_mqa_qk_2048"), ds_.mqa_q + t * 4096ull * 2, ds_.mqa_k_sel + t * 2048ull * D * 2,
                       ds_.mqa_scores + t * NH * 2048ull * 2, -1, sq);
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 0};
            const DirectTpcTensor ts[] = {dtd(ds_.mqa_scores, bf, {2048, NH * T}), dtd(ds_.pos0, i32, {1}), dtd(ds_.mqa_scores, bf, {2048, NH * T})};
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(NH * T, 24u), sq, ss);
            for (uint32_t t = 0; t < T; ++t)
                pb.mme(dec_mme_.at("d1_mqa_pv_2048"), ds_.mqa_scores + t * NH * 2048ull * 2, ds_.mqa_v_sel + t * 2048ull * D * 2,
                       ds_.mqa_o + t * 4096ull * 2, t == 0 ? ss : -1, -1);
        });
    }
    rt_->run_chain(chain);

    if (want_tk) {
        download_topk_parts(T, T, topk_out);
        if (argmax_out) {
            for (uint32_t i = 0; i < T; ++i) {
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
        const size_t n_elems = size_t(T) * 262144ull;
        if (logits_out) {
            logits_out->resize(n_elems);
            rt_->download_sync(st.logits_dst, logits_out->data(), n_elems * sizeof(float));
            if (argmax_out) {
                for (uint32_t i = 0; i < T; ++i) {
                    const float* lp = logits_out->data() + size_t(i) * 262144ull;
                    argmax_out[i] = int32_t(std::max_element(lp, lp + 262144ull) - lp);
                }
            }
        }
    } else if (argmax_out) {
        rt_->pdma_d2h_sync(ds_.argmax, argmax_out, T * sizeof(int32_t));
    }

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

DirectPlan& Mistral5Direct::get_dec_mtp_step(uint32_t S_bucket, bool use_f8_ik,
                                             uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks,
                                             uint64_t h_in_addr, uint64_t h_out_addr, uint64_t lg_dst,
                                             bool want_argmax) {
    const auto key = std::make_tuple(S_bucket, use_f8_ik, want_argmax);
    for (auto lit = dec_mtp_lru_.begin(); lit != dec_mtp_lru_.end(); ++lit) {
        if (*lit == key) {
            if (lit != dec_mtp_lru_.begin()) dec_mtp_lru_.splice(dec_mtp_lru_.begin(), dec_mtp_lru_, lit);
            goto mtp_lru_done;
        }
    }
    dec_mtp_lru_.push_front(key);
mtp_lru_done:
    const bool sparse = want_argmax && (S_bucket > 2048u);
    auto patch_mtp = [&](DirectPlan& ref) {
        ref.patch_addr(0, h_in_addr);
        ref.patch_addr(3, kc);
        ref.patch_addr(4, vc);
        ref.patch_addr(5, ikc);
        if (use_f8_ik) ref.patch_addr(6, iks);
        if (want_argmax) {
            ref.patch_addr(1, h_out_addr);
            ref.patch_addr(2, lg_dst);
            if (sparse) {
                const auto chunks = idx_chunks_for(S_bucket);
                const uint64_t ik_elem_sz = use_f8_ik ? 1ull : 2ull;
                uint32_t cur_off = 0;
                for (size_t k = 0; k < chunks.size(); ++k) {
                    ref.patch_addr(int(10 + k), ikc + uint64_t(cur_off) * 128ull * ik_elem_sz);
                    cur_off += chunks[k];
                }
            }
        }
    };

    auto it = dec_mtp_plans_.find(key);
    if (it != dec_mtp_plans_.end()) {
        patch_mtp(*it->second);
        return *it->second;
    }

    // Strictly cap resident MTP plans to <= 6 entries (~1.5 MiB max!)
    while (dec_mtp_lru_.size() > 6u && dec_mtp_lru_.back() != key) {
        const auto ev = dec_mtp_lru_.back();
        dec_mtp_lru_.pop_back();
        dec_mtp_plans_.erase(ev);
    }

    const auto& mtp = mv_.mtp;
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, u8 = DType::U8, i32 = DType::I32;
    const uint32_t T = 1, H = 3072, QKV_D = 4608, ID = 128, INH = 4, D = 256, NH = 16;
    const uint32_t E = 512, J = 10, L = 768, F = 4096, KS = 4, V = 262144;

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PlanBuilder pb(*P);

    // 0. MTP input norm + concat + FP8 quant: cat(RMSNorm(embed[tok], norm_e), RMSNorm(h_in, norm_h)) -> [6144, 1]
    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(mv_.embed, bf, {H, V}), dtd(ds_.toks, i32, {T}), dtd(h_in_addr, bf, {H, T}),
            dtd(mtp.norm_e, bf, {H}), dtd(mtp.norm_h, bf, {H}),
            dtd(ds_.mtp_eh_f8, f8, {2 * H, T}), dtd(ds_.mtp_eh_sc, f32, {1, T}),
        };
        const int tags0[] = {-1, -1, 0, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_mtp_in_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, 1, -1, s0, 0x2, tags0);
    }
    // 1. MME: mtp_linear [1, 6144] x [3072, 6144]^T -> ds_.wo_raw [3072, 1]
    const int s1 = pb.alloc_sob();
    pb.mme(dec_mme_.at("mtp_lin_1_f8"), ds_.mtp_eh_f8, mtp.linear.q, ds_.wo_raw, s0, s1);

    // 2a. Rescale mtp_linear -> ds_.mtp_res0 + Dual RMSNorm+FP8 (attn_norm & sc_norm)
    const int s2a = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.mtp_eh_sc, f32, {1, T}), dtd(mtp.linear.s_int, f32, {H}),
            dtd(mtp.attn_nw, bf, {H}), dtd(mtp.sc_nw, bf, {H}),
            dtd(ds_.mtp_res0, bf, {H, T}),
            dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
            dtd(ds_.xsc_bf, bf, {H, T}), dtd(ds_.xsc_f8, f8, {H, T}), dtd(ds_.xsc_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_mtp_res_dual_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, 1, s1, s2a);
    }
    // Fast KV-commit-only plan when !want_argmax (skips MoE, MQA attention, shared FFN, and lm_head -> ~0.04 ms!)
    if (!want_argmax) {
        const int s3 = pb.alloc_sob();
        pb.mme(dec_mme_.at("d1_mqa_qkv_f8"), ds_.x_f8, mtp.mqa_wqkv.q, ds_.mqa_qkv, s2a, s3);
        pb.mme(dec_mme_.at("d1_idx_wkw"),    ds_.x_bf, mtp.idx_wkw,    ds_.mqa_ikw, -1,  s3);
        if (use_f8_ik) {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(mtp.idx_knw, bf, {ID}), dtd(mtp.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}),
                dtd(ikc, f8, {ID, kDecCapVirt}), dtd(iks, f32, {kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 5, 6};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_d(mv_.idx_eps), {37, 1, 1, 1, 1}, 0, 24, s3, -1, 0x2, tags_q);
        } else {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(mtp.idx_knw, bf, {ID}), dtd(mtp.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}), dtd(ikc, bf, {ID, kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 5};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_d(mv_.idx_eps), {37, 1, 1, 1, 1}, 0, 24, s3, -1, 0x2, tags_q);
        }
        P->prepare();
        auto& ref = *P;
        dec_mtp_plans_.emplace(key, std::move(P));
        return ref;
    }

    // 2b. BF16->F32(xsc) (+ LayerNorm(x_bf->mqa_iq_in) when sparse) overlapped with MME(mqa_qkv + idx_wkw + moe_dn)
    const int s2b = pb.alloc_sob();
    {
        const DirectTpcTensor tf[] = {dtd(ds_.xsc_bf, bf, {H, T}), dtd(ds_.xsc_f32, f32, {H, T})};
        pb.tpc(isa_.at("m5_bf16_to_f32_gaudi2"), tf, {}, {H / 128, 1, 1, 1, 1}, 0, 24, s2a, s2b);
    }
    int s_ln = -1;
    if (sparse) {
        s_ln = pb.alloc_sob();
        const DirectTpcTensor tln[] = {
            dtd(ds_.x_bf, bf, {H, T}), dtd(mtp.idx_qnw, bf, {H}), dtd(mtp.idx_qnb, bf, {H}),
            dtd(ds_.mqa_iq_in, bf, {H, T}),
        };
        pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_d(mv_.idx_eps), {T, 1, 1, 1, 1}, 0, 1, s2b, s_ln);
    }
    // 3. MME: mqa_wqkv + idx_wkw + moe_dn + moe_gate
    const int s3 = pb.alloc_sob();
    pb.mme(dec_mme_.at("d1_mqa_qkv_f8"), ds_.x_f8,    mtp.mqa_wqkv.q, ds_.mqa_qkv, s2a, s3);
    pb.mme(dec_mme_.at("d1_idx_wkw"),    ds_.x_bf,    mtp.idx_wkw,    ds_.mqa_ikw, -1,  s3);
    pb.mme(dec_mme_.at("d1_moe_dn_f8"),  ds_.xsc_f8,  mtp.moe_dn.q,   ds_.lat,     -1,  s3);
    pb.mme(dec_mme_.at("d1_moe_gate"),   ds_.xsc_f32, mtp.moe_gate,   ds_.rlogits, s2b, s3);

    // 4. Fused QKV Rescale+Q Pack+KV Commit+IK LayerNorm(+FP8Quant) + Rescale lat + Route512 (+ idx_wq [+ iq_quant_f8] if sparse) -> ONE SOB s4!
    const int s_iq_rt = (sparse && use_f8_ik) ? pb.alloc_sob() : -1;
    const int s4 = pb.alloc_sob();
    if (sparse) {
        pb.mme(dec_mme_.at("d1_idx_wq"), ds_.mqa_iq_in, mtp.idx_wq, ds_.mqa_iq, s_ln, use_f8_ik ? s_iq_rt : s4);
    }
    {
        if (use_f8_ik) {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(mtp.idx_knw, bf, {ID}), dtd(mtp.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}),
                dtd(ikc, f8, {ID, kDecCapVirt}), dtd(iks, f32, {kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 5, 6};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_d(mv_.idx_eps), {37, 1, 1, 1, 1}, 0, 24, s3, s4, 0x2, tags_q);
        } else {
            const DirectTpcTensor tq[] = {
                dtd(ds_.mqa_qkv, bf, {QKV_D, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
                dtd(ds_.mqa_ikw, bf, {ID + INH, T}), dtd(mtp.idx_knw, bf, {ID}), dtd(mtp.idx_knb, bf, {ID}),
                dtd(ds_.rows, i32, {T}), dtd(ds_.mqa_q, bf, {NH * D, T}),
                dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}), dtd(ikc, bf, {ID, kDecCapVirt}),
            };
            const int tags_q[] = {-1, -1, -1, -1, -1, -1, -1, -1, 3, 4, 5};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_d(mv_.idx_eps), {37, 1, 1, 1, 1}, 0, 24, s3, s4, 0x2, tags_q);
        }
        const DirectTpcTensor tl[] = {
            dtd(ds_.lat, bf, {L, T}), dtd(ds_.xsc_sc, f32, {1, T}),
            dtd(mtp.moe_dn.s_int, f32, {L}), dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}),
        };
        pb.tpc(isa_.at("m5_fp8_rescale_q8_gaudi2"), tl, {}, {3, 1, 1, 1, 1}, 0, 3, s3, s4);
        const DirectTpcTensor tr[] = {
            dtd(ds_.rlogits, f32, {E, T}), dtd(mtp.moe_bias, f32, {E}),
            dtd(ds_.top_idx, i32, {J, T}), dtd(ds_.top_rw, f32, {J, T}),
        };
        if (sparse && use_f8_ik) {
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, 1, s3, s_iq_rt);
            const DirectTpcTensor tiq[] = {
                dtd(ds_.mqa_iq, bf, {INH * ID, T}),
                dtd(ds_.mqa_iq_f8, f8, {INH * ID, T}),
                dtd(ds_.mqa_iq_sc, f32, {INH, T}),
            };
            pb.tpc(isa_.at("m5_iq_quant_f8_gaudi2"), tiq, {}, {2, 1, 1, 1, 1}, 0, 2, s_iq_rt, s4);
        } else {
            pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_d(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, 1, s3, s4);
        }
    }

    const int s8_md = pb.alloc_sob();
    if (!sparse) {
        // 6. WAVE A: MME Q@K^T || TPC moe_up_mxfp4_f8 -> combined SOB s6_mu (strictly FIFO!)
        const int s6_mu = pb.alloc_sob();
        pb.mme(dec_mme_.at("d1_mqa_qk_" + std::to_string(S_bucket)), ds_.mqa_q, kc, ds_.mqa_scores, s4, s6_mu, {-1, 3, -1, -1});
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(mtp.w1_wq, u8, {F, L / 2, E}), dtd(mtp.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J, 1, 1, 1, 1}, 0, 24, s4, s6_mu);
        }
        // 7. Softmax (s6_mu -> s7)
        const int s7 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 1};
            const DirectTpcTensor ts[] = {
                dtd(ds_.mqa_scores, bf, {S_bucket, NH}), dtd(ds_.pos0, i32, {1}),
                dtd(ds_.mqa_scores, bf, {S_bucket, NH}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH, 1, 1, 1, 1}, 0, NH, s6_mu, s7);
        }
        // 8. WAVE B: MME P@V || TPC moe_dn_mxfp4_f8 -> combined SOB s8_md (strictly FIFO!)
        pb.mme(dec_mme_.at("d1_mqa_pv_" + std::to_string(S_bucket)), ds_.mqa_scores, vc, ds_.mqa_o, s7, s8_md, {-1, 4, -1, -1});
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(mtp.w2_wq, u8, {L, F / 2, E}), dtd(mtp.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_gaudi2"), ts, {}, {(L / 256) * J * KS, 1, 1, 1, 1}, 0, 24, s6_mu, s8_md);
        }
    } else {
        // O(1) Direct-SCAL Sparse-MQA for MTP.L0 Draft (S_bucket > 2048 up to 1M, 100% SRAM indexer buffers!)
        const auto chunks = idx_chunks_for(S_bucket);
        const size_t n_ch = chunks.size();
        const uint64_t sc4_base = ds_.idx_sc4;
        const uint64_t sc4_stride = 4ull * INH * 65536ull * sizeof(float);
        const uint64_t isc_base = ds_.idx_isc;  // T=1 up to 1M = 4 MiB <= 8 MiB SRAM!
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
            const uint64_t src_ik = ikc + uint64_t(offs[k]) * ID * (use_f8_ik ? 1ull : 2ull);
            const std::string nm = std::string(use_f8_ik ? "d1_idx_sc_f8_" : "d1_idx_sc_") + std::to_string(sc);
            pb.mme(dec_mme_.at(nm), use_f8_ik ? ds_.mqa_iq_f8 : ds_.mqa_iq, src_ik, dst_sc, wait_s, s_isc[k],
                   {-1, int(10 + k), -1, -1});
        };
        auto emit_idx_tpc = [&](size_t k) {
            const uint32_t sc = chunks[k];
            const uint64_t src_sc = sc4_base + uint64_t(k & 1u) * sc4_stride;
            struct { float ws; int32_t off; } prm{w_scale, int32_t(offs[k])};
            if (use_f8_ik) {
                const DirectTpcTensor ts[] = {
                    dtd(src_sc, f32, {sc, INH, 1}), dtd(ds_.mqa_ikw, bf, {ID + INH, 1}),
                    dtd(ds_.mqa_iq_sc, f32, {INH, 1}), dtd(iks, f32, {kDecCapVirt}),
                    dtd(ds_.pos0, i32, {1}), dtd(isc_base, f32, {S_bucket, 1}),
                };
                const int tags_s[] = {-1, -1, -1, 6, -1, -1};
                pb.tpc(isa_.at("m5_idx_score_off_f8_gaudi2"), ts, dsrf_d(prm), {sc / 64u, 1, 1, 1, 1}, 0, 24, s_isc[k], s_bsc[k], 0x2, tags_s);
            } else {
                const DirectTpcTensor ts[] = {
                    dtd(src_sc, f32, {sc, INH, 1}), dtd(ds_.mqa_ikw, bf, {ID + INH, 1}),
                    dtd(ds_.pos0, i32, {1}), dtd(isc_base, f32, {S_bucket, 1}),
                };
                pb.tpc(isa_.at("m5_idx_score_off_gaudi2"), ts, dsrf_d(prm), {sc / 64u, 1, 1, 1, 1}, 0, 24, s_isc[k], s_bsc[k]);
            }
        };

        emit_idx_mme(0, s4);
        if (n_ch >= 2) emit_idx_mme(1, -1);
        const int s_up = pb.alloc_sob();
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.lat_f8, f8, {L, T}), dtd(ds_.lat_sc, f32, {64, 3, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(mtp.w1_wq, u8, {F, L / 2, E}), dtd(mtp.w1_bs, u8, {F, L / 32, E}),
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}),
            };
            pb.tpc(isa_.at("m5_moe_up_mxfp4_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {(F / 256) * J, 1, 1, 1, 1}, 0, 24, s4, s_up);
        }
        emit_idx_tpc(0);
        if (n_ch >= 2) emit_idx_tpc(1);
        for (size_t k = 2; k < n_ch; ++k) {
            emit_idx_mme(k, s_bsc[k - 2]);
            emit_idx_tpc(k);
        }

        const DirectTpcTensor ttk[] = {
            dtd(isc_base, f32, {S_bucket, 1}), dtd(ds_.pos0, i32, {1}),
            dtd(ds_.mqa_tk_hist, i32, {4096, 24}), dtd(ds_.mqa_tk_meta, i32, {128, 4}),
            dtd(ds_.mqa_tk_cand, i32, {2048, 24}), dtd(ds_.mqa_top_idx, i32, {2048, 1}),
        };
        const int s_tk0 = pb.alloc_sob(), s_tk1 = pb.alloc_sob(), s_tk2 = pb.alloc_sob();
        const int s_tk3 = pb.alloc_sob(), s_tk4 = pb.alloc_sob(), s_tk5 = pb.alloc_sob();
        const int32_t m0 = 0, m1 = 1, m2 = 2, m3 = 3, m4 = 4, m5 = 5;
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m0), {24, 1, 1, 1, 1}, 0, 24, s_bsc.back(), s_tk0);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m1), {1,  1, 1, 1, 1}, 0, 1,  s_tk0,        s_tk1);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m2), {24, 1, 1, 1, 1}, 0, 24, s_tk1,        s_tk2);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m3), {1,  1, 1, 1, 1}, 0, 1,  s_tk2,        s_tk3);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m4), {24, 1, 1, 1, 1}, 0, 24, s_tk3,        s_tk4);
        pb.tpc(isa_.at("m5_idx_topk2048_gaudi2"), ttk, dsrf_d(m5), {1,  1, 1, 1, 1}, 0, 1,  s_tk4,        s_tk5);

        const int s_gath = pb.alloc_sob();
        {
            const DirectTpcTensor tg[] = {
                dtd(ds_.mqa_top_idx, i32, {2048, 1}), dtd(kc, bf, {D, kDecCapVirt}), dtd(vc, bf, {D, kDecCapVirt}),
                dtd(ds_.mqa_k_sel, bf, {D, 2048, 1}), dtd(ds_.mqa_v_sel, bf, {D, 2048, 1}),
            };
            const int tags_g[] = {-1, 3, 4, -1, -1};
            pb.tpc(isa_.at("m5_mqa_gather_kv_gaudi2"), tg, {}, {256, 1, 1, 1, 1}, 0, 24, s_tk5, s_gath, 0x2, tags_g);
        }
        const int s_qk = pb.alloc_sob();
        pb.mme(dec_mme_.at("d1_mqa_qk_2048"), ds_.mqa_q, ds_.mqa_k_sel, ds_.mqa_scores, s_gath, s_qk);
        const int s7 = pb.alloc_sob();
        {
            struct { float sc; int32_t caus; } prm{float(1.0 / std::sqrt(double(D))), 0};
            const DirectTpcTensor ts[] = {
                dtd(ds_.mqa_scores, bf, {2048, NH}), dtd(ds_.pos0, i32, {1}),
                dtd(ds_.mqa_scores, bf, {2048, NH}),
            };
            pb.tpc(isa_.at("m5_mqa_softmax_gaudi2"), ts, dsrf_d(prm), {NH, 1, 1, 1, 1}, 0, NH, s_qk, s7);
        }
        pb.mme(dec_mme_.at("d1_mqa_pv_2048"), ds_.mqa_scores, ds_.mqa_v_sel, ds_.mqa_o, s7, s8_md);
        {
            const DirectTpcTensor ts[] = {
                dtd(ds_.act_f8, f8, {F, J, T}), dtd(ds_.act_sc, f32, {64, 16, J, T}), dtd(ds_.top_idx, i32, {J, T}),
                dtd(mtp.w2_wq, u8, {L, F / 2, E}), dtd(mtp.w2_bs, u8, {L, F / 32, E}),
                dtd(ds_.ys, bf, {L, J * KS, T}),
            };
            pb.tpc(isa_.at("m5_moe_dn_mxfp4_f8_gaudi2"), ts, {}, {(L / 256) * J * KS, 1, 1, 1, 1}, 0, 24, s7, s8_md);
        }
    }
    // 9. RowQuant(mqa_o) (s8_md -> s9)
    const int s9 = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtd(ds_.mqa_o, bf, {NH * D, T}), dtd(ds_.mqa_o_f8, f8, {NH * D, T}), dtd(ds_.mqa_o_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, 1, s8_md, s9);
    }
    // 10. WAVE C: MME mqa_wo || TPC moe_combine_norm_f8 -> combined SOB s10_mc (strictly FIFO!)
    const int s10_mc = pb.alloc_sob();
    pb.mme(dec_mme_.at("d1_sh_w2_f8"), ds_.mqa_o_f8, mtp.mqa_wo.q, ds_.wo_raw, s9, s10_mc);
    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.ys, bf, {L, J * KS, T}), dtd(ds_.top_rw, f32, {J, T}),
            dtd(mtp.moe_norm, bf, {L}), dtd(ds_.comb_f8, f8, {L, T}), dtd(ds_.comb_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_moe_combine_norm_f8_gaudi2"), ts, dsrf_d(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, 1, s8_md, s10_mc);
    }
    // 11. WAVE D: MME moe_up_f8 (s10_mc -> s12) || TPC res_mid = res0 + wo + ffn_norm -> x_f8 (s10_mc -> s11)
    const int s12 = pb.alloc_sob();
    pb.mme(dec_mme_.at("d1_moe_up_f8"), ds_.comb_f8, mtp.moe_up.q, ds_.routed_raw, s10_mc, s12);
    const int s11 = pb.alloc_sob();
    {
        struct { float eps; int32_t add2; } prm{mv_.rms_eps, 0};
        const DirectTpcTensor ts[] = {
            dtd(ds_.mtp_res0, bf, {H, T}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.mqa_o_sc, f32, {1, T}), dtd(mtp.mqa_wo.s_int, f32, {H}),
            dtd(ds_.wo_raw, bf, {H, T}), dtd(ds_.mqa_o_sc, f32, {1, T}), dtd(mtp.mqa_wo.s_int, f32, {H}),
            dtd(mtp.ffn_nw, bf, {H}),
            dtd(ds_.mtp_res1, bf, {H, T}), dtd(ds_.x_bf, bf, {H, T}), dtd(ds_.x_f8, f8, {H, T}), dtd(ds_.x_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_mtp_add_norm_f8_gaudi2"), ts, dsrf_d(prm), {T, 1, 1, 1, 1}, 0, 1, s10_mc, s11);
    }
    pb.mme(dec_mme_.at("d1_sh_w1_f8"), ds_.x_f8, mtp.sh_w1.q, ds_.sh1, s11, s12);

    // 12. Shared expert Clamped-ReLU2 + FP8 -> sh_w2
    const int s13 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtd(ds_.sh1, bf, {F, T}), dtd(ds_.x_sc, f32, {1, T}), dtd(mtp.sh_w1.s_int, f32, {F}),
            dtd(ds_.sh1_f8, f8, {F, T}), dtd(ds_.sh1_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ts, dsrf_d(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, 1, s12, s13);
    }
    const int s14 = pb.alloc_sob();
    pb.mme(dec_mme_.at("d1_sh_w2_f8"), ds_.sh1_f8, mtp.sh_w2.q, ds_.sh2_raw, s13, s14);

    // 13. Final residual add (routed + shared) + MTP.norm -> h_out (BF16 in HBM) + h_final_f8 (SRAM for FP8 lm_head!)
    const int s15 = want_argmax ? pb.alloc_sob() : -1;
    {
        struct { float eps; int32_t add2; } prm{mv_.rms_eps, 1};
        const DirectTpcTensor ts[] = {
            dtd(ds_.mtp_res1, bf, {H, T}),
            dtd(ds_.routed_raw, bf, {H, T}), dtd(ds_.comb_sc, f32, {1, T}), dtd(mtp.moe_up.s_int, f32, {H}),
            dtd(ds_.sh2_raw,    bf, {H, T}), dtd(ds_.sh1_sc,  f32, {1, T}), dtd(mtp.sh_w2.s_int,  f32, {H}),
            dtd(mtp.norm, bf, {H}),
            dtd(ds_.mtp_res0, bf, {H, T}), dtd(h_out_addr, bf, {H, T}), dtd(ds_.h_final_f8, f8, {H, T}), dtd(ds_.h_final_sc, f32, {1, T}),
        };
        const int tags13[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 1, -1, -1};
        pb.tpc(isa_.at("m5_mtp_add_norm_f8_gaudi2"), ts, dsrf_d(prm), {T, 1, 1, 1, 1}, 0, 1, s14, s15, 0x2, tags13);
    }
    // 14. Optional FP8 lm_head + 24-TPC Argmax (lossless for MTP drafter since target verifies!)
    if (want_argmax) {
        const int s16 = pb.alloc_sob();
        pb.mme(dec_mme_.at("d1_lmhead_f8"), ds_.h_final_f8, mv_.lm_head_f8.q, lg_dst, s15, s16, {-1, -1, 2, -1});
        const int s17 = pb.alloc_sob();
        const DirectTpcTensor ta[] = {
            dtd(lg_dst, f32, {V, T}), dtd(mv_.lm_head_f8.s_lin, f32, {V}),
            dtd(ds_.part_val, f32, {24, T}), dtd(ds_.part_idx, i32, {24, T}), dtd(ds_.argmax, i32, {T}),
        };
        const int tags_a[] = {2, -1, -1, -1, -1};
        struct { int32_t mode, use_wsc; } p0{0, 1}, p1{1, 0};
        pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_d(p0), {24, 1, 1, 1, 1}, 0, 24, s16, s17, 0x2, tags_a);
        pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_d(p1), {1, 1, 1, 1, 1},  0, 1,  s17, -1, 0x2, tags_a);
    }

    P->prepare();
    auto& ref = *P;
    dec_mtp_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::run_mtp_step(int32_t token, uint32_t mtp_pos, uint32_t cap,
                                  uint64_t kc, uint64_t vc, uint64_t ikc,
                                  uint64_t h_in_addr, uint64_t h_out_addr, uint64_t lg_dst,
                                  int32_t* argmax_out, uint64_t iks) {
    const bool want_am = (argmax_out != nullptr);
    if (!mtp_direct_ready() || (want_am && mtp_pos + 1u > 1048576u) || mtp_pos >= cap)
        throw std::logic_error("m5_direct_mtp: not ready or mtp_pos out of range");
    const uint32_t S_bucket = want_am ? dec_kv_bucket(mtp_pos + 1u) : 0u;
    if (want_am && S_bucket > 2048u && cap < S_bucket)
        throw std::logic_error("m5_direct_mtp: KV cap smaller than required indexer bucket");
    const bool use_f8_ik = fp8_ik_ready_ && (iks != 0ull);
    int32_t h_tok = token, h_pos = int32_t(mtp_pos);
    const DirectRuntime::PdmaH2D h2d[] = {
        {&h_tok, ds_.toks, 4},
        {&h_pos, ds_.rows, 4},
        {&h_pos, ds_.pos0, 4},
    };
    rt_->pdma_h2d_scatter_sync(h2d);
    DirectPlan* a[1] = {&get_dec_mtp_step(S_bucket, use_f8_ik, kc, vc, ikc, iks, h_in_addr, h_out_addr, lg_dst, want_am)};
    rt_->run_chain(a);
    if (want_am) rt_->pdma_d2h_sync(ds_.argmax, argmax_out, sizeof(int32_t));
}

void Mistral5Direct::commit_snap(uint32_t k_idx, uint32_t n_gdp,
                                 uint64_t ssm_snap_addr, uint64_t ssm_dst_addr,
                                 uint64_t conv_snap_addr, uint64_t conv_dst_addr,
                                 uint64_t h_final_all_addr, uint64_t last_h_final_addr) {
    if (!decode_ready_ || k_idx >= 4u || n_gdp == 0)
        throw std::logic_error("m5_direct_snap: not ready or bad k_idx/n_gdp");
    auto it = dec_snap_plans_.find(n_gdp);
    DirectPlan* plan = nullptr;
    if (it != dec_snap_plans_.end()) {
        plan = it->second.get();
    } else {
        const auto bf = DType::BF16, f32 = DType::F32;
        auto P = std::make_unique<DirectPlan>(*rt_);
        P->set_tpc_merge(true);
        P->set_tpc_lean(true);
        PlanBuilder pb(*P);
        const DirectTpcTensor ts[] = {
            dtd(ssm_snap_addr,    f32, {128, 64, 24, 4, n_gdp}),
            dtd(ssm_dst_addr,     f32, {128, 64, 24, n_gdp}),
            dtd(conv_snap_addr,   bf,  {16896, 3, 4, n_gdp}),
            dtd(conv_dst_addr,    bf,  {16896, 3, n_gdp}),
            dtd(h_final_all_addr, bf,  {3072, 4}),
            dtd(last_h_final_addr, bf, {3072}),
        };
        const int ttags[] = {0, 1, 2, 3, 4, 5};
        const int stags[] = {0};
        const int32_t ki = int32_t(k_idx);
        pb.tpc(isa_.at("m5_snap_commit_gaudi2"), ts, dsrf_d(ki), {24, 1, 1, 1, 1}, 0, 24, -1, -1, 0x2, ttags, stags);
        P->prepare();
        plan = P.get();
        dec_snap_plans_.emplace(n_gdp, std::move(P));
    }
    plan->patch_addr(0, ssm_snap_addr);
    plan->patch_addr(1, ssm_dst_addr);
    plan->patch_addr(2, conv_snap_addr);
    plan->patch_addr(3, conv_dst_addr);
    plan->patch_addr(4, h_final_all_addr);
    plan->patch_addr(5, last_h_final_addr);
    plan->patch_srf(0, k_idx);
    DirectPlan* a[1] = {plan};
    rt_->run_chain(a);
}

}  // namespace g2e
