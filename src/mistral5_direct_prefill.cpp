// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B) 100% Zero-Synapse Direct-SCAL Prefill Engine (0..1M context!).
// All Prefill DirectPlans are layer-shared & slot-shared via patch_addr/patch_srf -> < 10 MiB total
// SCAL hbm_shared code pool across ALL T in {16..2048}, ALL 40 blocks, and ALL 0..1M contexts!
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

constexpr uint32_t kPfCapVirt = 1048576u;  // Virtual outermost dim for kc/vc/ikc -> zero rebuilds as cap grows 4K..1M!

uint64_t al256p(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor dtp(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> dsrf_p(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

bool valid_pf_T(uint32_t T) {
    switch (T) {
        case 16: case 32: case 64: case 128:
        case 256: case 512: case 1024: case 2048: case 4096:
            return true;
        default:
            return false;
    }
}

uint32_t pf_dense_bucket(uint32_t avail) {
    if (avail <= 256u)  return 256u;
    if (avail <= 512u)  return 512u;
    if (avail <= 1024u) return 1024u;
    return 2048u;
}

uint32_t pf_dense_bucket_code(uint32_t S) {
    switch (S) {
        case 256u:  return 0u;
        case 512u:  return 1u;
        case 1024u: return 2u;
        default:    return 3u;
    }
}

uint32_t pf_tile_isc_stride(uint32_t S_tot) {
    // Monotonic I16 tile_isc (2 bytes/key) fits 128 MiB at fixed 262,272 stride up to 256K (+128 non-pow2 bank stagger,
    // eliminating ALL mid-prefill plan rebuilds across 2K..256K!), 524,288 up to 512K (128 tiles), 1M at 64 tiles.
    if (S_tot <= 262144u) return 262272u;
    if (S_tot <= 524288u) return 524288u;
    return 1048576u;
}

struct PfPlanBuilder {
    DirectPlan& P;
    int next_sob = 0;
    std::array<uint32_t, 128> cr{};

    explicit PfPlanBuilder(DirectPlan& p) : P(p) {}
    int alloc_sob() {
        if (next_sob >= 120) throw std::logic_error("m5_direct_pf: SOB overflow");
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

uint32_t Mistral5Direct::prefill_pad_bucket(uint32_t T_valid) {
    for (uint32_t b : {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        if (T_valid <= b) return b;
    }
    return 4096u;
}

uint32_t Mistral5Direct::prefill_kv_required_cap(uint32_t avail) {
    if (avail <= 2048u) return pf_dense_bucket(avail);
    return ((avail + 4095u) / 4096u) * 4096u;
}

void Mistral5Direct::init_prefill() {
    if (!ready_ || !decode_ready_ || !rt_) return;
    if (const char* e = std::getenv("G2E_M5_DIRECT_PREFILL"); e && std::string(e) == "0") return;
    if (const char* e = std::getenv("G2E_M5_GDP_WY"); e && std::string(e) == "1") pf_force_gdp_wy_ = true;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const std::string mme_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m5";

    static const char* kPfKernels[] = {
        "m5_gdp_chunk16_prep_gaudi2",
        "m5_gdp_chunk16_wy_gaudi2",
        "m5_pf_gdp_seq1_gaudi2",
        "m5_pf_gdp_state_gaudi2",
        "m5_pf_idx_tilemax_gaudi2",
        "m5_pf_idx_topk2048_1tpc_gaudi2",
        "m5_pf_mqa_softmax_gaudi2",
    };
    for (const char* k : kPfKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[m5_direct_pf] disabled (missing TPC object %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    std::vector<std::string> req_mme;
    for (uint32_t T : {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        const std::string p = "pf" + std::to_string(T) + "_";
        for (const char* s : {"gdp_qkvg_f8", "gdp_db", "gdp_wo_f8", "dense_w1_f8", "dense_w2_f8",
                              "moe_gate", "moe_dn_f8", "moe_up_f8", "sh_w1_f8", "sh_w2_f8",
                              "mqa_qkv_f8", "idx_wkw", "idx_wq", "mtp_lin_f8"}) {
            req_mme.push_back(p + s);
        }
    }
    for (uint32_t B : {24u, 48u, 96u, 192u}) {
        const std::string sB = std::to_string(B);
        req_mme.push_back("p_gdp_gkk_" + sB);
        req_mme.push_back("p_gdp_gqk_" + sB);
        req_mme.push_back("p_gdp_w0_"  + sB);
        req_mme.push_back("p_gdp_u0_"  + sB);
    }
    for (const char* s : {"p_gdp_ws", "p_gdp_oi", "p_gdp_ds", "p_gdp_ointra"}) {
        req_mme.emplace_back(s);
    }
    for (uint32_t R : {256u, 512u}) {
        for (uint32_t S : {256u, 512u, 1024u, 2048u}) {
            req_mme.push_back("p_mqa_qk_" + std::to_string(R) + "_" + std::to_string(S));
            req_mme.push_back("p_mqa_pv_" + std::to_string(R) + "_" + std::to_string(S));
        }
    }
    for (uint32_t R : {64u, 128u, 256u, 512u}) {
        for (uint32_t S : {4096u, 8192u}) {
            req_mme.push_back("p_idx_sc_" + std::to_string(R) + "_" + std::to_string(S));
        }
    }

    for (const auto& nm : req_mme) {
        if (!std::filesystem::exists(mme_dir + "/" + nm)) {
            std::fprintf(stderr, "[m5_direct_pf] disabled (missing MME template %s/%s)\n", mme_dir.c_str(), nm.c_str());
            return;
        }
    }

    for (const char* k : kPfKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const auto& nm : req_mme) {
        if (!pf_mme_.count(nm)) pf_mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
    }

    // Optional FP8 Sparse Indexer prefill kernel + MME templates (require both decode + prefill ready!)
    if (fp8_ik_ready_) {
        bool ok_pf_f8ik = isa_.count("m5_pf_idx_tilemax_f8_gaudi2") ||
                          std::filesystem::exists(tpc_dir + "/m5_pf_idx_tilemax_f8_gaudi2.o");
        std::vector<std::string> pf_f8_mme;
        for (uint32_t R : {64u, 128u, 256u, 512u}) {
            for (uint32_t S : {4096u, 8192u}) {
                const std::string nm = "p_idx_sc_f8_" + std::to_string(R) + "_" + std::to_string(S);
                if (!std::filesystem::exists(mme_dir + "/" + nm)) ok_pf_f8ik = false;
                pf_f8_mme.push_back(nm);
            }
        }
        if (ok_pf_f8ik) {
            if (!isa_.count("m5_pf_idx_tilemax_f8_gaudi2"))
                isa_["m5_pf_idx_tilemax_f8_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/m5_pf_idx_tilemax_f8_gaudi2.o");
            for (const auto& nm : pf_f8_mme) {
                if (!pf_mme_.count(nm)) pf_mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
            }
        } else {
            fp8_ik_ready_ = false;
        }
    }

    pf_mqa_qt_ = 32u;
    if (const char* e = std::getenv("G2E_M5_PF_MQA_QT"); e && std::atoi(e) == 16) {
        pf_mqa_qt_ = 16u;
    }

    // ---- 1. On-chip SRAM layouts (ALL strictly < 35.5 MiB so s_nop_neg1_ at ~36.2 MiB is untouched!) ----
    const uint64_t sram0 = al256p(rt_->sram_base());
    const uint64_t sram_limit = sram0 + (35ull << 20) + (512ull << 10);

    // 1a. WY-GDP SRAM layout (< 25.1 MiB)
    {
        uint64_t sp = sram0;
        auto sa = [&](uint64_t bytes) { const uint64_t p = sp; sp = al256p(sp + bytes); return p; };
        constexpr uint64_t NH = 24, DK = 128, DV = 64, BMAX = 192;
        pfs_.wy_s_f32  = sa(NH * DV * DK * 4ull);
        pfs_.wy_sb[0]  = sa(NH * DV * DK * 2ull);
        pfs_.wy_sb[1]  = sa(NH * DV * DK * 2ull);
        pfs_.wy_ws     = sa(NH * 64ull * DV * 2ull);
        pfs_.wy_delta  = sa(NH * 64ull * DV * 2ull);
        pfs_.wy_ds     = sa(NH * DV * DK * 4ull);
        pfs_.wy_oi[0]  = sa(NH * 16ull * DV * 2ull);
        pfs_.wy_oi[1]  = sa(NH * 16ull * DV * 2ull);
        pfs_.wy_oin[0] = sa(NH * 16ull * DV * 2ull);
        pfs_.wy_oin[1] = sa(NH * 16ull * DV * 2ull);

        pfs_.wy_qn     = sa(BMAX * 16ull * DK * 2ull);
        pfs_.wy_qd     = sa(BMAX * 16ull * DK * 2ull);
        pfs_.wy_kn     = sa(BMAX * 64ull * DK * 2ull);
        pfs_.wy_kd     = sa(BMAX * 64ull * DK * 2ull);
        pfs_.wy_kbw    = sa(BMAX * 64ull * DK * 2ull);
        pfs_.wy_vb     = sa(BMAX * 64ull * DV * 2ull);
        pfs_.wy_gst    = sa(BMAX * 64ull * 4ull);
        pfs_.wy_bo     = sa(BMAX * 64ull * 4ull);
        pfs_.wy_gl     = sa(BMAX * 4ull);
        pfs_.wy_gkk    = sa(BMAX * 64ull * 64ull * 4ull);
        pfs_.wy_gqk    = sa(BMAX * 16ull * 64ull * 4ull);
        pfs_.wy_minv   = sa(BMAX * 64ull * 64ull * 2ull);
        pfs_.wy_pi     = sa(BMAX * 16ull * 64ull * 2ull);
        pfs_.wy_w0     = sa(BMAX * 64ull * DK * 2ull);
        pfs_.wy_u0     = sa(BMAX * 64ull * DV * 2ull);
        if (sp > sram_limit) {
            std::fprintf(stderr, "[m5_direct_pf] disabled (WY SRAM overflow %.2f MiB)\n", double(sp - sram0) / double(1u << 20));
            return;
        }
    }

    // 1b. Rolling-SRAM Sparse MQA Indexer (2 x 16 MiB F32 = 32.0 MiB < 35.5 MiB)
    {
        uint64_t sp = sram0;
        auto sa = [&](uint64_t bytes) { const uint64_t p = sp; sp = al256p(sp + bytes); return p; };
        pfs_.idx_sc4[0] = sa(512ull * 8192ull * 4ull);
        pfs_.idx_sc4[1] = sa(512ull * 8192ull * 4ull);
        if (sp > sram_limit) {
            std::fprintf(stderr, "[m5_direct_pf] disabled (IDX SRAM overflow %.2f MiB)\n", double(sp - sram0) / double(1u << 20));
            return;
        }
    }

    // 1c. MQA Attention SRAM (8.25 MiB, runs strictly after Indexer)
    {
        uint64_t sp = sram0;
        auto sa = [&](uint64_t bytes) { const uint64_t p = sp; sp = al256p(sp + bytes); return p; };
        pfs_.mqa_scores[0] = sa(512ull * 2048ull * 2ull);
        pfs_.mqa_scores[1] = sa(512ull * 2048ull * 2ull);
        pfs_.mqa_k_sel[0]  = sa(2048ull * 256ull * 2ull);
        pfs_.mqa_k_sel[1]  = sa(2048ull * 256ull * 2ull);
        pfs_.mqa_v_sel[0]  = sa(2048ull * 256ull * 2ull);
        pfs_.mqa_v_sel[1]  = sa(2048ull * 256ull * 2ull);
        pfs_.mqa_top_idx   = sa(128ull * 2048ull * 4ull);
    }

    // ---- 2. Contiguous HBM Arena for Direct-SCAL Prefill (~593 MiB, covers T<=2048 & 1M context!) ----
    constexpr uint64_t TM = kMaxPfT;
    constexpr uint64_t H = 3072, SW = 9216, QKVG = 18432, CC = 16896, DB = 96, ODIM = 1536;
    constexpr uint64_t E = 512, J = 10, L = 768, QKV_D = 4608, ID = 128, INH = 4;

    uint64_t off = 0;
    auto hsz = [&](uint64_t bytes) { const uint64_t o = off; off = al256p(off + bytes); return o; };
    const uint64_t o_toks      = hsz(TM * 4ull);
    const uint64_t o_rows      = hsz(TM * 4ull);
    const uint64_t o_pos0      = hsz(256ull);
    const uint64_t o_s0        = hsz(TM * SW * 2ull);
    const uint64_t o_s1        = hsz(TM * SW * 2ull);
    const uint64_t o_s2        = hsz(TM * SW * 2ull);
    const uint64_t o_x_bf      = hsz(TM * H * 2ull);
    const uint64_t o_x_f8      = hsz(TM * H);
    const uint64_t o_x_sc      = hsz(TM * 4ull);
    const uint64_t o_xsc_bf    = hsz(TM * H * 2ull);
    const uint64_t o_xsc_f8    = hsz(TM * H);
    const uint64_t o_xsc_sc    = hsz(TM * 4ull);
    const uint64_t o_xsc_f32   = hsz(TM * H * 4ull);
    const uint64_t o_qkvg      = hsz(TM * QKVG * 2ull);  // also reused post-mixer for dense_w1 [12288] / sh1 [4096]
    const uint64_t o_qkv_c     = hsz(TM * CC * 2ull);    // also reused post-mixer for dense_f8 [12288] / sh1_f8 [4096]
    const uint64_t o_db        = hsz(TM * DB * 2ull);
    const uint64_t o_gdp_y     = hsz(TM * 24ull * 64ull * 4ull);
    const uint64_t o_gdp_og_f8 = hsz(TM * ODIM);
    const uint64_t o_gdp_og_sc = hsz(TM * 4ull);
    const uint64_t o_wo_raw    = hsz(TM * H * 2ull);
    const uint64_t o_rlogits   = hsz(TM * E * 4ull);
    const uint64_t o_top_idx   = hsz(TM * J * 4ull);
    const uint64_t o_top_rw    = hsz(TM * J * 4ull);
    const uint64_t o_lat       = hsz(TM * L * 2ull);
    const uint64_t o_comb      = hsz(TM * L * 2ull);
    const uint64_t o_comb_f8   = hsz(TM * L);
    const uint64_t o_comb_sc   = hsz(TM * 4ull);
    const uint64_t o_routed    = hsz(TM * H * 2ull);
    const uint64_t o_sh1_sc    = hsz(TM * 4ull);
    const uint64_t o_sh2       = hsz(TM * H * 2ull);
    const uint64_t o_mqa_qkv   = hsz(TM * QKV_D * 2ull);
    const uint64_t o_mqa_q     = hsz(TM * 4096ull * 2ull);
    const uint64_t o_mqa_o     = hsz(TM * 4096ull * 2ull);
    const uint64_t o_mqa_o_f8  = hsz(TM * 4096ull);
    const uint64_t o_mqa_o_sc  = hsz(TM * 4ull);
    const uint64_t o_mqa_ikw   = hsz(TM * (ID + INH) * 2ull);
    const uint64_t o_mqa_iq_in = hsz(TM * H * 2ull);
    const uint64_t o_mqa_iq    = hsz(TM * INH * ID * 2ull);
    const uint64_t o_mqa_iq_f8 = hsz(TM * INH * ID);
    const uint64_t o_mqa_iq_sc = hsz(TM * INH * 4ull);
    const uint64_t o_mtp_eh_f8 = hsz(TM * 2ull * H);
    const uint64_t o_mtp_eh_sc = hsz(TM * 4ull);
    const uint64_t o_mtp_res   = hsz(TM * H * 2ull);
    const uint64_t o_tile_isc  = hsz(1048576ull * 32ull * 4ull);  // 128 MiB -> full 1M context!

    pf_arena_ = DeviceBuffer(dev_, off);
    const uint64_t base = pf_arena_.address();
    pfh_.toks       = base + o_toks;
    pfh_.rows       = base + o_rows;
    pfh_.pos0       = base + o_pos0;
    pfh_.streams[0] = base + o_s0;
    pfh_.streams[1] = base + o_s1;
    pfh_.streams[2] = base + o_s2;
    pfh_.x_bf       = base + o_x_bf;
    pfh_.x_f8       = base + o_x_f8;
    pfh_.x_sc       = base + o_x_sc;
    pfh_.xsc_bf     = base + o_xsc_bf;
    pfh_.xsc_f8     = base + o_xsc_f8;
    pfh_.xsc_sc     = base + o_xsc_sc;
    pfh_.xsc_f32    = base + o_xsc_f32;
    pfh_.qkvg       = base + o_qkvg;
    pfh_.qkv_c      = base + o_qkv_c;
    pfh_.db         = base + o_db;
    pfh_.gdp_y      = base + o_gdp_y;
    pfh_.gdp_og_f8  = base + o_gdp_og_f8;
    pfh_.gdp_og_sc  = base + o_gdp_og_sc;
    pfh_.wo_raw     = base + o_wo_raw;
    pfh_.rlogits    = base + o_rlogits;
    pfh_.top_idx    = base + o_top_idx;
    pfh_.top_rw     = base + o_top_rw;
    pfh_.lat        = base + o_lat;
    pfh_.comb       = base + o_comb;
    pfh_.comb_f8    = base + o_comb_f8;
    pfh_.comb_sc    = base + o_comb_sc;
    pfh_.routed_raw = base + o_routed;
    pfh_.sh1_sc     = base + o_sh1_sc;
    pfh_.sh2_raw    = base + o_sh2;
    pfh_.mqa_qkv    = base + o_mqa_qkv;
    pfh_.mqa_q      = base + o_mqa_q;
    pfh_.mqa_o      = base + o_mqa_o;
    pfh_.mqa_o_f8   = base + o_mqa_o_f8;
    pfh_.mqa_o_sc   = base + o_mqa_o_sc;
    pfh_.mqa_ikw    = base + o_mqa_ikw;
    pfh_.mqa_iq_in  = base + o_mqa_iq_in;
    pfh_.mqa_iq     = base + o_mqa_iq;
    pfh_.mqa_iq_f8  = base + o_mqa_iq_f8;
    pfh_.mqa_iq_sc  = base + o_mqa_iq_sc;
    pfh_.mtp_eh_f8  = base + o_mtp_eh_f8;
    pfh_.mtp_eh_sc  = base + o_mtp_eh_sc;
    pfh_.mtp_res    = base + o_mtp_res;
    pfh_.tile_isc   = base + o_tile_isc;

    pf_head_plans_.clear();
    prefill_ready_ = true;
    std::fprintf(stderr, "[m5_direct_pf] Zero-Synapse Direct-SCAL Prefill ready (HBM %.1f MiB, WY-SRAM 25.0 MiB, maxT=%u, MQA-QT=%u, fp8_ik=%d, 0..1M context!)\n",
                 double(off) / double(1u << 20), kMaxPfT, pf_mqa_qt_, int(fp8_ik_ready_));
}

DirectPlan& Mistral5Direct::get_pf_embed(uint32_t T) {
    auto it = pf_embed_plans_.find(T);
    if (it != pf_embed_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(true);
    P->set_tpc_lean(true);
    P->set_mme_merge(true);
    PfPlanBuilder pb(*P);
    const DirectTpcTensor ts[] = {
        dtp(mv_.embed,      DType::BF16, {3072, 262144}),
        dtp(pfh_.toks,      DType::I32,  {T}),
        dtp(pfh_.streams[0],DType::BF16, {9216, T}),
    };
    pb.tpc(isa_.at("m5_embed_wide_gaudi2"), ts, {}, {T * 24u, 1, 1, 1, 1}, 0, 24u, -1, -1);
    P->prepare();
    auto& ref = *P;
    pf_embed_plans_.emplace(T, std::move(P));
    return ref;
}

// Shared across all 32 GDP layers & both state sides!
// Patch tags: 0=streams_in, 1=attn_rl, 2=attn_nw, 3=sc_rl, 4=sc_nw, 5=moe_gate, 6=moe_dn.q,
//             7=gdp_wqkvg.q, 8=gdp_wdb, 9=moe_bias, 10=moe_dn.s_int, 11=gdp_wqkvg.s_int,
//             12=conv_in, 13=gdp_conv, 14=conv_out.
DirectPlan& Mistral5Direct::get_pf_gdp_pre(uint32_t T, bool is_moe) {
    const auto key = std::make_pair(T, is_moe);
    auto it = pf_gdp_pre_plans_.find(key);
    if (it != pf_gdp_pre_plans_.end()) return *it->second;

    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, QKVG = 18432, CC = 16896, E = 512, J = 10, L = 768;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    const int s0 = pb.alloc_sob();
    if (is_moe) {
        const DirectTpcTensor ts[] = {
            dtp(D0, bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
            dtp(pfh_.xsc_bf, bf, {H, T}), dtp(pfh_.xsc_f8, f8, {H, T}), dtp(pfh_.xsc_sc, f32, {1, T}),
            dtp(pfh_.xsc_f32, f32, {H, T}),
        };
        const int tags0[] = {0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {2u * T, 1, 1, 1, 1}, 0, 24u, -1, s0, 0x2, tags0);

        const int s_sc = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "moe_gate"),  pfh_.xsc_f32, D0, pfh_.rlogits, s0, s_sc, {-1, 5, -1, -1});
        pb.mme(pf_mme_.at(p + "moe_dn_f8"), pfh_.xsc_f8,  D0, pfh_.lat,     -1, s_sc, {-1, 6, -1, -1});

        const int s_qkvg = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "gdp_qkvg_f8"), pfh_.x_f8, D0, pfh_.qkvg, -1, s_qkvg, {-1, 7, -1, -1});
        pb.mme(pf_mme_.at(p + "gdp_db"),      pfh_.x_bf, D0, pfh_.db,   -1, s_qkvg, {-1, 8, -1, -1});

        const DirectTpcTensor tr[] = {
            dtp(pfh_.rlogits, f32, {E, T}), dtp(D0, f32, {E}),
            dtp(pfh_.top_idx, i32, {J, T}), dtp(pfh_.top_rw, f32, {J, T}),
        };
        const int tags_r[] = {-1, 9, -1, -1};
        pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_p(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s_sc, -1, 0x2, tags_r);

        const DirectTpcTensor tl[] = {
            dtp(pfh_.lat, bf, {L, T}), dtp(pfh_.xsc_sc, f32, {1, T}),
            dtp(D0, f32, {L}), dtp(pfh_.lat, bf, {L, T}),
        };
        const int tags_l[] = {-1, -1, 10, -1};
        pb.tpc(isa_.at("m5_fp8_rescale_bf16_gaudi2"), tl, {}, {T * (L / 128u), 1, 1, 1, 1}, 0, 24u, s_sc, -1, 0x2, tags_l);

        const DirectTpcTensor tc[] = {
            dtp(pfh_.qkvg, bf, {QKVG, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {QKVG}),
            dtp(D0, bf, {CC, 3}), dtp(D0, bf, {CC, 4}),
            dtp(pfh_.qkv_c, bf, {CC, T}), dtp(D0, bf, {CC, 3}),
        };
        const int tags_c[] = {-1, -1, 11, 12, 13, -1, 14};
        const int stags_c[] = {0};
        const int32_t nv_def = int32_t(T);
        pb.tpc(isa_.at("m5_gdp_conv_silu_f8s_gaudi2"), tc, dsrf_p(nv_def), {CC / 128u, 1, 1, 1, 1}, 0, 24u, s_qkvg, -1, 0x2, tags_c, stags_c);
    } else {
        const DirectTpcTensor ts[] = {
            dtp(D0, bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
        };
        const int tags0[] = {0, 1, 2, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags0);

        const int s_qkvg = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "gdp_qkvg_f8"), pfh_.x_f8, D0, pfh_.qkvg, s0, s_qkvg, {-1, 7, -1, -1});
        pb.mme(pf_mme_.at(p + "gdp_db"),      pfh_.x_bf, D0, pfh_.db,   -1, s_qkvg, {-1, 8, -1, -1});

        const DirectTpcTensor tc[] = {
            dtp(pfh_.qkvg, bf, {QKVG, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {QKVG}),
            dtp(D0, bf, {CC, 3}), dtp(D0, bf, {CC, 4}),
            dtp(pfh_.qkv_c, bf, {CC, T}), dtp(D0, bf, {CC, 3}),
        };
        const int tags_c[] = {-1, -1, 11, 12, 13, -1, 14};
        const int stags_c[] = {0};
        const int32_t nv_def = int32_t(T);
        pb.tpc(isa_.at("m5_gdp_conv_silu_f8s_gaudi2"), tc, dsrf_p(nv_def), {CC / 128u, 1, 1, 1, 1}, 0, 24u, s_qkvg, -1, 0x2, tags_c, stags_c);
    }

    P->prepare();
    auto& ref = *P;
    pf_gdp_pre_plans_.emplace(key, std::move(P));
    return ref;
}

DirectPlan& Mistral5Direct::get_pf_gdp_wy_tile(uint32_t nc_blk, bool is_first, bool is_last, uint32_t slot_idx) {
    const auto key = std::make_tuple(nc_blk, is_first, is_last, slot_idx);
    auto it = pf_gdp_wy_plans_.find(key);
    if (it != pf_gdp_wy_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32;
    const uint32_t NH = 24, DK = 128, DV = 64, CC = 16896, DB = 96;
    const uint32_t B = nc_blk * NH;
    const uint32_t T_blk = nc_blk * 16u;
    const std::string sB = std::to_string(B);

    // Patch tags: 0 = a_log, 1 = dt_bias, 2 = ssm_in (is_first), 3 = ssm_out (is_last),
    //             4 = qkv_c_tile, 5 = db_tile, 6 = gdp_y_tile.
    // Shared across ALL T=16..4096 (only 12 plans total instead of 66 -> saves ~27 MiB SCAL code pool!).
    // MMEs have ZERO patch tags so mme_merge=true stays enabled for max MME throughput!
    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(true);
    PfPlanBuilder pb(*P);

    const uint64_t dummy_addr = pfs_.wy_s_f32;

    const int s_prep = pb.alloc_sob();
    {
        const DirectTpcTensor tp[] = {
            dtp(dummy_addr, bf,  {CC, T_blk}),
            dtp(dummy_addr, bf,  {DB, T_blk}),
            dtp(dummy_addr, f32, {NH}),
            dtp(dummy_addr, f32, {NH}),
            dtp(pfs_.wy_qn,  bf,  {DK, 16, B}),
            dtp(pfs_.wy_qd,  bf,  {DK, 16, B}),
            dtp(pfs_.wy_kn,  bf,  {DK, 64, B}),
            dtp(pfs_.wy_kd,  bf,  {DK, 64, B}),
            dtp(pfs_.wy_kbw, bf,  {DK, 64, B}),
            dtp(pfs_.wy_vb,  bf,  {DV, 64, B}),
            dtp(pfs_.wy_gst, f32, {64, B}),
            dtp(pfs_.wy_bo,  f32, {64, B}),
            dtp(pfs_.wy_gl,  f32, {1, 1, B}),
        };
        const int tags[] = {4, 5, 0, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_gdp_chunk16_prep_gaudi2"), tp, {}, {NH, nc_blk, 1, 1, 1}, 0, 24u, -1, s_prep, 0x2, tags);
    }

    const int s_gram = pb.alloc_sob();
    pb.mme(pf_mme_.at("p_gdp_gkk_" + sB), pfs_.wy_kn, pfs_.wy_kn, pfs_.wy_gkk, s_prep, s_gram);
    pb.mme(pf_mme_.at("p_gdp_gqk_" + sB), pfs_.wy_qn, pfs_.wy_kn, pfs_.wy_gqk, -1,     s_gram);

    const int s_wu = pb.alloc_sob();
    if (is_first) {
        struct { int32_t mode, t_out, gl_off, flush; } prm{0, -1, 0, 0};
        const DirectTpcTensor ti_s[] = {
            dtp(dummy_addr,    f32, {DK, DV, NH}),
            dtp(pfs_.wy_s_f32, f32, {DK, DV, NH}),
            dtp(pfs_.wy_sb[0], bf,  {DK, DV, NH}),
            dtp(pfs_.wy_gl,    f32, {B}),
            dtp(pfs_.wy_ds,    f32, {DK, DV, NH}),
            dtp(pfs_.wy_u0,    bf,  {128, 32, NH}),
            dtp(pfs_.wy_ws,    bf,  {128, 32, NH}),
            dtp(pfs_.wy_delta, bf,  {128, 32, NH}),
            dtp(pfs_.wy_oi[0], bf,  {128, 8,  NH}),
            dtp(pfs_.wy_oin[0],bf,  {128, 8,  NH}),
            dtp(dummy_addr,    f32, {DV, NH, T_blk}),
        };
        const int tags[] = {2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_pf_gdp_state_gaudi2"), ti_s, dsrf_p(prm), {NH, 1, 1, 1, 1}, 0, 24u, -1, s_wu, 0x2, tags);
    }

    const int s_wy = pb.alloc_sob();
    {
        const DirectTpcTensor tw[] = {
            dtp(pfs_.wy_gkk,  f32, {64, 64, B}),
            dtp(pfs_.wy_gqk,  f32, {64, 16, B}),
            dtp(pfs_.wy_gst,  f32, {64, B}),
            dtp(pfs_.wy_bo,   f32, {64, B}),
            dtp(pfs_.wy_minv, bf,  {64, 64, B}),
            dtp(pfs_.wy_pi,   bf,  {64, 16, B}),
        };
        pb.tpc(isa_.at("m5_gdp_chunk16_wy_gaudi2"), tw, {}, {B, 1, 1, 1, 1}, 0, 24u, s_gram, s_wy);
    }

    pb.mme(pf_mme_.at("p_gdp_w0_" + sB), pfs_.wy_minv, pfs_.wy_kbw, pfs_.wy_w0, s_wy, s_wu);
    pb.mme(pf_mme_.at("p_gdp_u0_" + sB), pfs_.wy_minv, pfs_.wy_vb,  pfs_.wy_u0, -1,   s_wu);

    const auto& t_ws  = pf_mme_.at("p_gdp_ws");
    const auto& t_oi  = pf_mme_.at("p_gdp_oi");
    const auto& t_ds  = pf_mme_.at("p_gdp_ds");
    const auto& t_oin = pf_mme_.at("p_gdp_ointra");
    const uint64_t isa_st = isa_.at("m5_pf_gdp_state_gaudi2");

    const int s_sink = pb.alloc_sob();
    const int s_last = pb.alloc_sob();
    int prev_s_s = s_wu;

    for (uint32_t c = 0; c < nc_blk; ++c) {
        const uint32_t cur = c & 1u, nxt = cur ^ 1u;
        const bool last_c = (c + 1u == nc_blk);
        const uint64_t off_w  = uint64_t(c) * 24ull * 64ull * DK * 2ull;
        const uint64_t off_u  = uint64_t(c) * 24ull * 64ull * DV * 2ull;
        const uint64_t off_qd = uint64_t(c) * 24ull * 16ull * DK * 2ull;
        const uint64_t off_kd = uint64_t(c) * 24ull * 64ull * DK * 2ull;
        const uint64_t off_pi = uint64_t(c) * 24ull * 16ull * 64ull * 2ull;

        const int s_ws    = pb.alloc_sob();
        const int s_delta = pb.alloc_sob();
        const int s_ds    = pb.alloc_sob();
        const int s_s     = last_c ? s_last : pb.alloc_sob();

        pb.mme(t_ws, pfs_.wy_w0 + off_w,  pfs_.wy_sb[cur], pfs_.wy_ws,      prev_s_s, s_ws);
        pb.mme(t_oi, pfs_.wy_qd + off_qd, pfs_.wy_sb[cur], pfs_.wy_oi[cur], -1,       s_sink);

        {
            const int32_t t_prev = (c > 0u) ? int32_t((c - 1u) * 16u) : -1;
            struct { int32_t mode, t_out, gl_off, flush; } prm{1, t_prev, 0, 0};
            const DirectTpcTensor td[] = {
                dtp(dummy_addr,         f32, {DK, DV, NH}),
                dtp(pfs_.wy_s_f32,      f32, {DK, DV, NH}),
                dtp(pfs_.wy_sb[cur],    bf,  {DK, DV, NH}),
                dtp(pfs_.wy_gl,         f32, {B}),
                dtp(pfs_.wy_ds,         f32, {DK, DV, NH}),
                dtp(pfs_.wy_u0 + off_u, bf,  {128, 32, NH}),
                dtp(pfs_.wy_ws,         bf,  {128, 32, NH}),
                dtp(pfs_.wy_delta,      bf,  {128, 32, NH}),
                dtp(pfs_.wy_oi[nxt],    bf,  {128, 8,  NH}),
                dtp(pfs_.wy_oin[nxt],   bf,  {128, 8,  NH}),
                dtp(dummy_addr,         f32, {DV, NH, T_blk}),
            };
            const int tags_d[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, (c > 0u) ? 6 : -1};
            pb.tpc(isa_st, td, dsrf_p(prm), {NH, 1, 1, 1, 1}, 0, 24u, s_ws, s_delta, 0x2, tags_d);
        }

        pb.mme(t_ds,  pfs_.wy_delta,       pfs_.wy_kd + off_kd, pfs_.wy_ds,       s_delta, s_ds);
        pb.mme(t_oin, pfs_.wy_pi + off_pi, pfs_.wy_delta,       pfs_.wy_oin[cur], -1,      last_c ? s_last : s_sink);

        {
            struct { int32_t mode, t_out, gl_off, flush; } prm{2, -1, int32_t(c * NH), 0};
            const DirectTpcTensor tu[] = {
                dtp(dummy_addr,      f32, {DK, DV, NH}),
                dtp(pfs_.wy_s_f32,   f32, {DK, DV, NH}),
                dtp(pfs_.wy_sb[nxt], bf,  {DK, DV, NH}),
                dtp(pfs_.wy_gl,      f32, {B}),
                dtp(pfs_.wy_ds,      f32, {DK, DV, NH}),
                dtp(pfs_.wy_u0,      bf,  {128, 32, NH}),
                dtp(pfs_.wy_ws,      bf,  {128, 32, NH}),
                dtp(pfs_.wy_delta,   bf,  {128, 32, NH}),
                dtp(pfs_.wy_oi[cur], bf,  {128, 8,  NH}),
                dtp(pfs_.wy_oin[cur],bf,  {128, 8,  NH}),
                dtp(dummy_addr,      f32, {DV, NH, T_blk}),
            };
            pb.tpc(isa_st, tu, dsrf_p(prm), {NH, 1, 1, 1, 1}, 0, 24u, s_ds, s_s);
        }
        prev_s_s = s_s;
    }

    {
        const uint32_t last_slot = (nc_blk - 1u) & 1u;
        const int32_t t_last = int32_t((nc_blk - 1u) * 16u);
        struct { int32_t mode, t_out, gl_off, flush; } prm{3, t_last, 0, is_last ? 1 : 0};
        const DirectTpcTensor tf[] = {
            dtp(dummy_addr,            f32, {DK, DV, NH}),
            dtp(pfs_.wy_s_f32,         f32, {DK, DV, NH}),
            dtp(pfs_.wy_sb[0],         bf,  {DK, DV, NH}),
            dtp(pfs_.wy_gl,            f32, {B}),
            dtp(pfs_.wy_ds,            f32, {DK, DV, NH}),
            dtp(pfs_.wy_u0,            bf,  {128, 32, NH}),
            dtp(pfs_.wy_ws,            bf,  {128, 32, NH}),
            dtp(pfs_.wy_delta,         bf,  {128, 32, NH}),
            dtp(pfs_.wy_oi[last_slot], bf,  {128, 8,  NH}),
            dtp(pfs_.wy_oin[last_slot],bf,  {128, 8,  NH}),
            dtp(dummy_addr,            f32, {DV, NH, T_blk}),
        };
        const int tags[] = {is_last ? 3 : -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 6};
        pb.tpc(isa_st, tf, dsrf_p(prm), {NH, 1, 1, 1, 1}, 0, 24u, s_last, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    pf_gdp_wy_plans_.emplace(key, std::move(P));
    return ref;
}

// Exact F32 wave-pipelined 1-head-per-TPC GDP recurrence (zero MMEs, zero SRAM, single TPC launch, T_valid SRF!).
// Patch tags: 0=ssm_in, 1=a_log, 2=dt_bias, 3=ssm_out; SRF tag 0 = n_rows (T_valid).
DirectPlan& Mistral5Direct::get_pf_gdp_seq1(uint32_t T) {
    auto it = pf_gdp_seq1_plans_.find(T);
    if (it != pf_gdp_seq1_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32;
    const uint32_t NH = 24, DK = 128, DV = 64, CC = 16896, DB = 96;
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    PfPlanBuilder pb(*P);

    const int32_t n_rows = int32_t(T);
    const DirectTpcTensor ts[] = {
        dtp(D0,         f32, {DK, DV, NH}),
        dtp(pfh_.qkv_c, bf,  {CC, T}),
        dtp(pfh_.db,    bf,  {DB, T}),
        dtp(D0,         f32, {NH}),
        dtp(D0,         f32, {NH}),
        dtp(D0,         f32, {DK, DV, NH}),
        dtp(pfh_.gdp_y, f32, {DV, NH, T}),
    };
    const int ttags[] = {0, -1, -1, 1, 2, 3, -1};
    const int stags[] = {0};
    pb.tpc(isa_.at("m5_pf_gdp_seq1_gaudi2"), ts, dsrf_p(n_rows), {NH, 1, 1, 1, 1}, 0, NH, -1, -1, 0x2, ttags, stags);

    P->prepare();
    auto& ref = *P;
    pf_gdp_seq1_plans_.emplace(T, std::move(P));
    return ref;
}

// Shared across all 32 GDP layers!
// Patch tags: 0=wqkvg.s_lin, 1=gdp_onorm, 2=gdp_wo.q, 3=gdp_wo.s_int, 4=s_in, 5=attn_wl, 6=attn_rt, 7=s_mid
// (ffn_kind==1): 8=ffn_rl, 9=ffn_nw, 10=ffn_w1.q, 11=ffn_w1.s_int, 12=ffn_w2.q, 13=ffn_w2.s_int, 14=ffn_wl, 15=ffn_rt, 16=s_out
DirectPlan& Mistral5Direct::get_pf_gdp_post(uint32_t T, int ffn_kind) {
    const int k_mode = (ffn_kind == 1) ? 1 : 0;
    const auto key = std::make_pair(T, k_mode);
    auto it = pf_gdp_post_plans_.find(key);
    if (it != pf_gdp_post_plans_.end()) return *it->second;

    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const uint32_t H = 3072, SW = 9216, QKVG = 18432, ODIM = 1536, DF = 12288;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor to[] = {
            dtp(pfh_.gdp_y, f32, {64, 24, T}), dtp(pfh_.qkvg, bf, {QKVG, T}),
            dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {QKVG}),
            dtp(D0, bf, {ODIM}), dtp(pfh_.gdp_og_f8, f8, {ODIM, T}), dtp(pfh_.gdp_og_sc, f32, {1, T}),
        };
        const int tags[] = {-1, -1, -1, 0, 1, -1, -1};
        pb.tpc(isa_.at("m5_gdp_onorm_f8s_f8_gaudi2"), to, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    }

    const int s1 = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "gdp_wo_f8"), pfh_.gdp_og_f8, D0, pfh_.wo_raw, s0, s1, {-1, 2, -1, -1});

    const int s2 = (k_mode == 1) ? pb.alloc_sob() : -1;
    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor tw[] = {
            dtp(D0, bf, {SW, T}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.gdp_og_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.gdp_og_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(D0, f32, {3}), dtp(D0, f32, {3}),
            dtp(D0, bf, {SW, T}),
        };
        const int tags[] = {4, -1, -1, 3, -1, -1, 3, 5, 6, 7};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_p(prm), {T * 24u, 1, 1, 1, 1}, 0, 24u, s1, s2, 0x2, tags);
    }

    if (k_mode == 1) {
        const int s3 = pb.alloc_sob();
        {
            const DirectTpcTensor tr[] = {
                dtp(pfh_.streams[2], bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
                dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
            };
            const int tags[] = {-1, 8, 9, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tr, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s2, s3, 0x2, tags);
        }
        const int s4 = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "dense_w1_f8"), pfh_.x_f8, D0, pfh_.qkvg, s3, s4, {-1, 10, -1, -1});

        const int s5 = pb.alloc_sob();
        {
            const DirectTpcTensor ta[] = {
                dtp(pfh_.qkvg, bf, {DF, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {DF}),
                dtp(pfh_.qkv_c, f8, {DF, T}), dtp(pfh_.sh1_sc, f32, {1, T}),
            };
            const int tags[] = {-1, -1, 11, -1, -1};
            pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ta, dsrf_p(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s4, s5, 0x2, tags);
        }
        const int s6 = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "dense_w2_f8"), pfh_.qkv_c, D0, pfh_.wo_raw, s5, s6, {-1, 12, -1, -1});

        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor tw[] = {
            dtp(pfh_.streams[2], bf, {SW, T}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.sh1_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.sh1_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(D0, f32, {3}), dtp(D0, f32, {3}),
            dtp(D0, bf, {SW, T}),
        };
        const int tags[] = {-1, -1, -1, 13, -1, -1, 13, 14, 15, 16};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_p(prm), {T * 24u, 1, 1, 1, 1}, 0, 24u, s6, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    pf_gdp_post_plans_.emplace(key, std::move(P));
    return ref;
}

// Shared across all 28 MoE blocks!
// Patch tags: 0=ffn_rl, 1=ffn_nw, 2=moe_up.q, 3=sh_w1.q, 4=sh_w1.s_int, 5=sh_w2.q,
//             6=moe_up.s_int, 7=sh_w2.s_int, 8=ffn_wl, 9=ffn_rt, 10=s_out.
DirectPlan& Mistral5Direct::get_pf_moe_post(uint32_t T) {
    auto it = pf_moe_post_plans_.find(T);
    if (it != pf_moe_post_plans_.end()) return *it->second;

    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const uint32_t H = 3072, SW = 9216, L = 768, F = 4096;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    const int s_c = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtp(pfh_.comb, bf, {L, T}), dtp(pfh_.comb_f8, f8, {L, T}), dtp(pfh_.comb_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s_c);
    }

    const int s_f = pb.alloc_sob();
    {
        const DirectTpcTensor tr[] = {
            dtp(pfh_.streams[2], bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
        };
        const int tags[] = {-1, 0, 1, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tr, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s_f, 0x2, tags);
    }

    const int s_up  = pb.alloc_sob();
    const int s_sh1 = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "moe_up_f8"), pfh_.comb_f8, D0, pfh_.routed_raw, s_c, s_up,  {-1, 2, -1, -1});
    pb.mme(pf_mme_.at(p + "sh_w1_f8"),  pfh_.x_f8,    D0, pfh_.qkvg,       s_f, s_sh1, {-1, 3, -1, -1});

    const int s_sha = pb.alloc_sob();
    {
        const DirectTpcTensor ta[] = {
            dtp(pfh_.qkvg, bf, {F, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {F}),
            dtp(pfh_.qkv_c, f8, {F, T}), dtp(pfh_.sh1_sc, f32, {1, T}),
        };
        const int tags[] = {-1, -1, 4, -1, -1};
        pb.tpc(isa_.at("m5_clamped_relu2_f8s_f8_gaudi2"), ta, dsrf_p(mv_.clamp_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s_sh1, s_sha, 0x2, tags);
    }

    const int s_both = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "sh_w2_f8"), pfh_.qkv_c, D0, pfh_.sh2_raw, s_sha, s_both, {-1, 5, -1, -1});

    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 1};
        const DirectTpcTensor tw[] = {
            dtp(pfh_.streams[2], bf, {SW, T}),
            dtp(pfh_.routed_raw, bf, {H, T}), dtp(pfh_.comb_sc, f32, {1, T}), dtp(D0, f32, {H}),
            dtp(pfh_.sh2_raw,    bf, {H, T}), dtp(pfh_.sh1_sc,  f32, {1, T}), dtp(D0, f32, {H}),
            dtp(D0, f32, {3}), dtp(D0, f32, {3}),
            dtp(D0, bf, {SW, T}),
        };
        const int tags[] = {-1, -1, -1, 6, -1, -1, 7, 8, 9, 10};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_p(prm), {T * 24u, 1, 1, 1, 1}, 0, 24u, s_both, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    pf_moe_post_plans_.emplace(T, std::move(P));
    return ref;
}

// Shared across all 8 MQA layers & all KV capacities (up to 1M)!
// Patch tags: 0=s_in, 1=attn_rl, 2=attn_nw, 3=sc_rl, 4=sc_nw, 5=moe_gate, 6=moe_dn.q, 7=moe_bias, 8=moe_dn.s_int,
//             9=mqa_wqkv.q, 10=idx_wkw, 11=mqa_wqkv.s_int, 12=idx_knw, 13=idx_knb, 14=kc, 15=vc, 16=ikc,
//             17=idx_qnw, 18=idx_qnb, 19=idx_wq, 20=ik_scale (when use_f8_ik).
DirectPlan& Mistral5Direct::get_pf_mqa_pre(uint32_t T, bool is_moe, bool need_iq, bool use_f8_ik) {
    const auto key = std::make_tuple(T, is_moe, need_iq, use_f8_ik);
    auto it = pf_mqa_pre_plans_.find(key);
    if (it != pf_mqa_pre_plans_.end()) return *it->second;

    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, QKV_D = 4608, ID = 128, INH = 4, D = 256, E = 512, J = 10, L = 768;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    auto emit_qkv_commit = [&](int s_qkv) {
        if (use_f8_ik) {
            const DirectTpcTensor tq[] = {
                dtp(pfh_.mqa_qkv, bf, {QKV_D, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {QKV_D}),
                dtp(pfh_.mqa_ikw, bf, {ID + INH, T}), dtp(D0, bf, {ID}), dtp(D0, bf, {ID}),
                dtp(pfh_.rows, i32, {T}), dtp(pfh_.mqa_q, bf, {4096, T}),
                dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {D, kPfCapVirt}),
                dtp(D0, f8, {ID, kPfCapVirt}), dtp(D0, f32, {kPfCapVirt}),
            };
            const int tags_q[] = {-1, -1, 11, -1, 12, 13, -1, -1, 14, 15, 16, 20};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_p(mv_.idx_eps), {T * 37u, 1, 1, 1, 1}, 0, 24u, s_qkv, -1, 0x2, tags_q);
        } else {
            const DirectTpcTensor tq[] = {
                dtp(pfh_.mqa_qkv, bf, {QKV_D, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(D0, f32, {QKV_D}),
                dtp(pfh_.mqa_ikw, bf, {ID + INH, T}), dtp(D0, bf, {ID}), dtp(D0, bf, {ID}),
                dtp(pfh_.rows, i32, {T}), dtp(pfh_.mqa_q, bf, {4096, T}),
                dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {ID, kPfCapVirt}),
            };
            const int tags_q[] = {-1, -1, 11, -1, 12, 13, -1, -1, 14, 15, 16};
            pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_p(mv_.idx_eps), {T * 37u, 1, 1, 1, 1}, 0, 24u, s_qkv, -1, 0x2, tags_q);
        }
    };
    auto emit_iq_quant = [&](int s_iq) {
        const DirectTpcTensor tiq[] = {
            dtp(pfh_.mqa_iq, bf, {INH * ID, T}),
            dtp(pfh_.mqa_iq_f8, f8, {INH * ID, T}),
            dtp(pfh_.mqa_iq_sc, f32, {INH, T}),
        };
        pb.tpc(isa_.at("m5_iq_quant_f8_gaudi2"), tiq, {}, {2u * T, 1, 1, 1, 1}, 0, std::min<uint32_t>(2u * T, 24u), s_iq, -1);
    };

    const int s0 = pb.alloc_sob();
    if (is_moe) {
        const DirectTpcTensor ts[] = {
            dtp(D0, bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
            dtp(pfh_.xsc_bf, bf, {H, T}), dtp(pfh_.xsc_f8, f8, {H, T}), dtp(pfh_.xsc_sc, f32, {1, T}),
            dtp(pfh_.xsc_f32, f32, {H, T}),
        };
        const int tags0[] = {0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_dual_norm_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {2u * T, 1, 1, 1, 1}, 0, 24u, -1, s0, 0x2, tags0);

        const int s_sc = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "moe_gate"),  pfh_.xsc_f32, D0, pfh_.rlogits, s0, s_sc, {-1, 5, -1, -1});
        pb.mme(pf_mme_.at(p + "moe_dn_f8"), pfh_.xsc_f8,  D0, pfh_.lat,     -1, s_sc, {-1, 6, -1, -1});

        const int s_qkv = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "mqa_qkv_f8"), pfh_.x_f8, D0, pfh_.mqa_qkv, -1, s_qkv, {-1, 9,  -1, -1});
        pb.mme(pf_mme_.at(p + "idx_wkw"),    pfh_.x_bf, D0, pfh_.mqa_ikw, -1, s_qkv, {-1, 10, -1, -1});

        int s_iq = -1;
        if (need_iq) {
            const int s_iqin = pb.alloc_sob();
            if (use_f8_ik) s_iq = pb.alloc_sob();
            const DirectTpcTensor tln[] = {
                dtp(pfh_.x_bf, bf, {H, T}), dtp(D0, bf, {H}), dtp(D0, bf, {H}),
                dtp(pfh_.mqa_iq_in, bf, {H, T}),
            };
            const int tags_ln[] = {-1, 17, 18, -1};
            pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_p(mv_.idx_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s0, s_iqin, 0x2, tags_ln);
            pb.mme(pf_mme_.at(p + "idx_wq"), pfh_.mqa_iq_in, D0, pfh_.mqa_iq, s_iqin, s_iq, {-1, 19, -1, -1});
        }

        const DirectTpcTensor tr[] = {
            dtp(pfh_.rlogits, f32, {E, T}), dtp(D0, f32, {E}),
            dtp(pfh_.top_idx, i32, {J, T}), dtp(pfh_.top_rw, f32, {J, T}),
        };
        const int tags_r[] = {-1, 7, -1, -1};
        pb.tpc(isa_.at("m5_route512_gaudi2"), tr, dsrf_p(mv_.routed_scale), {T, 1, 1, 1, 1}, 0, t_tpcs, s_sc, -1, 0x2, tags_r);

        const DirectTpcTensor tl[] = {
            dtp(pfh_.lat, bf, {L, T}), dtp(pfh_.xsc_sc, f32, {1, T}),
            dtp(D0, f32, {L}), dtp(pfh_.lat, bf, {L, T}),
        };
        const int tags_l[] = {-1, -1, 8, -1};
        pb.tpc(isa_.at("m5_fp8_rescale_bf16_gaudi2"), tl, {}, {T * (L / 128u), 1, 1, 1, 1}, 0, 24u, s_sc, -1, 0x2, tags_l);

        emit_qkv_commit(s_qkv);
        if (need_iq && use_f8_ik) emit_iq_quant(s_iq);
    } else {
        const DirectTpcTensor ts[] = {
            dtp(D0, bf, {SW, T}), dtp(D0, f32, {3}), dtp(D0, bf, {H}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
        };
        const int tags0[] = {0, 1, 2, -1, -1, -1};
        pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags0);

        const int s_qkv = pb.alloc_sob();
        pb.mme(pf_mme_.at(p + "mqa_qkv_f8"), pfh_.x_f8, D0, pfh_.mqa_qkv, s0, s_qkv, {-1, 9,  -1, -1});
        pb.mme(pf_mme_.at(p + "idx_wkw"),    pfh_.x_bf, D0, pfh_.mqa_ikw, -1, s_qkv, {-1, 10, -1, -1});

        int s_iq = -1;
        if (need_iq) {
            const int s_iqin = pb.alloc_sob();
            if (use_f8_ik) s_iq = pb.alloc_sob();
            const DirectTpcTensor tln[] = {
                dtp(pfh_.x_bf, bf, {H, T}), dtp(D0, bf, {H}), dtp(D0, bf, {H}),
                dtp(pfh_.mqa_iq_in, bf, {H, T}),
            };
            const int tags_ln[] = {-1, 17, 18, -1};
            pb.tpc(isa_.at("m5_layernorm_gaudi2"), tln, dsrf_p(mv_.idx_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s0, s_iqin, 0x2, tags_ln);
            pb.mme(pf_mme_.at(p + "idx_wq"), pfh_.mqa_iq_in, D0, pfh_.mqa_iq, s_iqin, s_iq, {-1, 19, -1, -1});
        }

        emit_qkv_commit(s_qkv);
        if (need_iq && use_f8_ik) emit_iq_quant(s_iq);
    }

    P->prepare();
    auto& ref = *P;
    pf_mqa_pre_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::run_pf_mqa_attn(uint32_t T, uint32_t T_valid, uint32_t pos0, uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks) {
    const bool use_f8_ik = fp8_ik_ready_ && (iks != 0ull);
    const auto bf = DType::BF16, f32 = DType::F32, i16 = DType::I16, i32 = DType::I32;
    const uint32_t NH = 16, D = 256, ID = 128, INH = 4;
    const uint32_t QT = (T == 16u) ? 16u : pf_mqa_qt_;
    const uint32_t R_mqa = NH * QT;
    const std::string sR = std::to_string(R_mqa);
    // Dynamic sparse strip width: fits in existing 128 MiB pfh_.tile_isc (I16 keys, 2 B/key!) & 1 MiB pfs_.mqa_top_idx!
    // Keeps 128 tiles (full T=4096 in 1 strip!) up to 512K and 64 tiles up to 1M!
    uint32_t max_tiles_strip = 32u;
    if (pos0 >= 2048u) {
        const uint32_t S_max_est = pf_tile_isc_stride(prefill_kv_required_cap(pos0 + T_valid));
        const uint32_t cap_tiles = uint32_t((128ull << 20) / (uint64_t(S_max_est) * 2ull));
        if (cap_tiles >= 128u)     max_tiles_strip = 128u;
        else if (cap_tiles >= 64u) max_tiles_strip = 64u;
    }
    const uint32_t T_strip_max = max_tiles_strip * QT;
    const float sm_scale = float(1.0 / std::sqrt(256.0));
    const float w_scale  = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));
    const uint64_t D0 = pfh_.mqa_q;

    // Keep Prefill MQA/Indexer caches strictly bounded across arbitrary unaligned prompts 0..1M
    if (pf_mqa_dense_plans_.size()  > 12u) pf_mqa_dense_plans_.clear();
    if (pf_mqa_sparse_plans_.size() > 12u) pf_mqa_sparse_plans_.clear();
    if (pf_idx_chunk_plans_.size()  > 8u)  pf_idx_chunk_plans_.clear();
    if (pf_idx_sel_plans_.size()    > 8u)  pf_idx_sel_plans_.clear();

    std::vector<DirectPlan*> chain;
    chain.reserve(16);

    for (uint32_t t_strip = 0; t_strip < T; t_strip += T_strip_max) {
        if (t_strip >= T_valid) break;
        const uint32_t T_strip = std::min<uint32_t>(T_strip_max, T - t_strip);
        const uint32_t T_valid_strip = std::min<uint32_t>(T_strip, T_valid - t_strip);
        const uint32_t n_st = T_strip / QT;
        const uint32_t n_st_valid = (T_valid_strip + QT - 1u) / QT;
        const uint32_t avail_strip = pos0 + t_strip + T_valid_strip;

        if (avail_strip <= 2048u) {
            // ---- Dense Strip: layer/strip-shared sub-plans (<= 4 slots) ----
            chain.clear();
            for (uint32_t b0 = 0; b0 < n_st_valid; b0 += 8u) {
                const uint32_t sub_slot = b0 >> 3;
                const uint32_t nb = std::min<uint32_t>(8u, n_st_valid - b0);
                uint32_t s_mask = 0u;
                for (uint32_t j = 0; j < nb; ++j) {
                    const uint32_t t_off = t_strip + (b0 + j) * QT;
                    const uint32_t av_t  = std::min<uint32_t>(pos0 + t_off + QT, avail_strip);
                    s_mask |= (pf_dense_bucket_code(pf_dense_bucket(av_t)) << (2u * j));
                }
                const auto dkey = std::make_tuple(sub_slot, nb, QT, s_mask);
                auto it = pf_mqa_dense_plans_.find(dkey);
                if (it == pf_mqa_dense_plans_.end()) {
                    auto P = std::make_unique<DirectPlan>(*rt_);
                    P->set_tpc_merge(false);
                    P->set_tpc_lean(true);
                    P->set_mme_merge(false);
                    PfPlanBuilder pb(*P);

                    std::array<int, 8> s_qk{}, s_sm{};
                    for (uint32_t j = 0; j < nb; ++j) {
                        s_qk[j] = pb.alloc_sob();
                        s_sm[j] = pb.alloc_sob();
                    }
                    static constexpr uint32_t kSMap[4] = {256u, 512u, 1024u, 2048u};
                    auto emit_qk = [&](uint32_t j) {
                        const uint32_t slot = j & 1u;
                        const uint32_t S_tile = kSMap[(s_mask >> (2u * j)) & 3u];
                        pb.mme(pf_mme_.at("p_mqa_qk_" + sR + "_" + std::to_string(S_tile)),
                               D0, D0, pfs_.mqa_scores[slot], -1, s_qk[j], {int(10 + j), 0, -1, -1});
                    };
                    auto emit_sm = [&](uint32_t j) {
                        const uint32_t slot = j & 1u;
                        const uint32_t S_tile = kSMap[(s_mask >> (2u * j)) & 3u];
                        struct { float sc; int32_t t_off; int32_t sp; } prm{sm_scale, 0, 0};
                        const DirectTpcTensor ts[] = {
                            dtp(pfs_.mqa_scores[slot], bf,  {S_tile, R_mqa}),
                            dtp(pfh_.pos0,             i32, {16}),
                            dtp(pfs_.mqa_top_idx,      i32, {2048}),
                            dtp(pfs_.mqa_scores[slot], bf,  {S_tile, R_mqa}),
                        };
                        const int stags[] = {-1, int(j), -1};
                        pb.tpc(isa_.at("m5_pf_mqa_softmax_gaudi2"), ts, dsrf_p(prm), {R_mqa, 1, 1, 1, 1}, 0, 24u,
                               s_qk[j], s_sm[j], 0x2, {}, stags);
                    };
                    auto emit_pv = [&](uint32_t j) {
                        const uint32_t slot = j & 1u;
                        const uint32_t S_tile = kSMap[(s_mask >> (2u * j)) & 3u];
                        pb.mme(pf_mme_.at("p_mqa_pv_" + sR + "_" + std::to_string(S_tile)),
                               pfs_.mqa_scores[slot], D0, D0, s_sm[j], -1, {-1, 1, int(20 + j), -1});
                    };

                    emit_qk(0u);
                    emit_sm(0u);
                    for (uint32_t j = 1u; j < nb; ++j) {
                        emit_qk(j);
                        emit_pv(j - 1u);
                        emit_sm(j);
                    }
                    emit_pv(nb - 1u);

                    P->prepare();
                    it = pf_mqa_dense_plans_.emplace(dkey, std::move(P)).first;
                }
                DirectPlan& dp = *it->second;
                dp.patch_addr(0, kc);
                dp.patch_addr(1, vc);
                for (uint32_t j = 0; j < nb; ++j) {
                    const uint32_t t_off = t_strip + (b0 + j) * QT;
                    dp.patch_addr(int(10 + j), pfh_.mqa_q + uint64_t(t_off) * 4096ull * 2ull);
                    dp.patch_addr(int(20 + j), pfh_.mqa_o + uint64_t(t_off) * 4096ull * 2ull);
                    dp.patch_srf(int(j), t_off);
                }
                chain.push_back(&dp);
            }
            rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
            continue;
        }

        // ---- Sparse Strip (2048 < avail_strip <= 1M): Rolling-SRAM Indexer -> 1-TPC Top-2048 -> SRAM Gather+Attn ----
        const uint32_t S_tot = prefill_kv_required_cap(avail_strip);
        const uint32_t S_stride = pf_tile_isc_stride(S_tot);
        const uint32_t T_sub = std::min<uint32_t>(T_strip, 128u);
        const uint32_t n_qsteps = (T_valid_strip + T_sub - 1u) / T_sub;
        const uint32_t n_tiles_sub = T_sub / QT;

        struct IdxChunk { uint32_t s_off; uint32_t s_sub; };
        std::vector<IdxChunk> chunks;
        chunks.reserve(S_tot / 8192u + 1u);
        for (uint32_t so = 0; so < S_tot; ) {
            const uint32_t rem = S_tot - so;
            const uint32_t s_sub = (rem >= 8192u) ? 8192u : 4096u;
            chunks.push_back({so, s_sub});
            so += s_sub;
        }

        auto get_idx_pool = [&](uint32_t s_sub, uint32_t n_slots) -> std::vector<std::unique_ptr<DirectPlan>>& {
            const auto ikey = std::make_tuple(T_sub, n_qsteps, QT, s_sub, S_stride, use_f8_ik);
            auto it = pf_idx_chunk_plans_.find(ikey);
            if (it != pf_idx_chunk_plans_.end() && it->second.size() >= n_slots) return it->second;
            auto& vec = pf_idx_chunk_plans_[ikey];
            const std::string mme_nm = std::string(use_f8_ik ? "p_idx_sc_f8_" : "p_idx_sc_") +
                                       std::to_string(4u * T_sub) + "_" + std::to_string(s_sub);
            const auto& tmpl = pf_mme_.at(mme_nm);
            const uint32_t flat_grid = (s_sub >> 7) * n_tiles_sub;
            const uint32_t act_tpc = std::min<uint32_t>(24u, flat_grid);
            while (vec.size() < n_slots) {
                const int32_t slot_idx = int32_t(vec.size());
                auto P = std::make_unique<DirectPlan>(*rt_);
                P->set_tpc_merge(false);
                P->set_tpc_lean(true);
                P->set_mme_merge(false);
                PfPlanBuilder pb(*P);

                int s_tpc_prev[2] = {-1, -1};
                for (uint32_t qs = 0; qs < n_qsteps; ++qs) {
                    const uint32_t b = qs & 1u;
                    const int s_mme = pb.alloc_sob();
                    const bool has_next_same = (qs + 2u < n_qsteps);
                    const int s_tpc = has_next_same ? pb.alloc_sob() : -1;

                    pb.mme(tmpl, D0, D0, pfs_.idx_sc4[b], s_tpc_prev[b], s_mme, {int(10 + qs), 0, -1, -1});

                    // s_off is read from pos0[1 + slot_idx] (uploaded via run_chain_io), so ZERO TPC SRF patches per chunk!
                    struct { float ws; int32_t s_slot, t_off, tile_base, qt; } prm{
                        w_scale, slot_idx, 0, int32_t(qs * n_tiles_sub), int32_t(QT)
                    };
                    const int stags[] = {-1, -1, int(10 + qs), -1, -1};
                    if (use_f8_ik) {
                        const DirectTpcTensor tt[] = {
                            dtp(pfs_.idx_sc4[b], f32, {s_sub, INH, T_sub}),
                            dtp(pfh_.mqa_ikw,    bf,  {ID + INH, kMaxPfT}),
                            dtp(pfh_.mqa_iq_sc,  f32, {INH, kMaxPfT}),
                            dtp(D0,              f32, {kPfCapVirt}),
                            dtp(pfh_.pos0,       i32, {16}),
                            dtp(pfh_.tile_isc,   i16, {S_stride, n_st}),
                        };
                        const int ttags[] = {-1, -1, -1, 1, -1, -1};
                        pb.tpc(isa_.at("m5_pf_idx_tilemax_f8_gaudi2"), tt, dsrf_p(prm),
                               {flat_grid, 1, 1, 1, 1}, 0, act_tpc, s_mme, s_tpc, 0x2, ttags, stags);
                    } else {
                        const DirectTpcTensor tt[] = {
                            dtp(pfs_.idx_sc4[b], f32, {s_sub, INH, T_sub}),
                            dtp(pfh_.mqa_ikw,    bf,  {ID + INH, kMaxPfT}),
                            dtp(pfh_.pos0,       i32, {16}),
                            dtp(pfh_.tile_isc,   i16, {S_stride, n_st}),
                        };
                        pb.tpc(isa_.at("m5_pf_idx_tilemax_gaudi2"), tt, dsrf_p(prm),
                               {flat_grid, 1, 1, 1, 1}, 0, act_tpc, s_mme, s_tpc, 0x2, {}, stags);
                    }
                    s_tpc_prev[b] = s_tpc;
                }
                P->prepare();
                vec.push_back(std::move(P));
            }
            return vec;
        };

        auto patch_idx_plan = [&](DirectPlan& pl, uint32_t so) {
            const uint64_t elem_sz = use_f8_ik ? 1ull : 2ull;
            pl.patch_addr(0, ikc + uint64_t(so) * ID * elem_sz);
            if (use_f8_ik) pl.patch_addr(1, iks);
            const uint64_t iq_base = use_f8_ik ? pfh_.mqa_iq_f8 : pfh_.mqa_iq;
            for (uint32_t qs = 0; qs < n_qsteps; ++qs) {
                const uint32_t t_q = t_strip + qs * T_sub;
                pl.patch_addr(int(10 + qs), iq_base + uint64_t(t_q) * INH * ID * elem_sz);
                pl.patch_srf(int(10 + qs), t_q);
            }
        };

        const bool pf_prof = (std::getenv("G2E_M5_PF_STAGE_PROF") != nullptr);
        auto pf_tp0 = std::chrono::steady_clock::now();
        double ms_idx_fl = 0.0;
        const size_t n_chunks = chunks.size();
        const size_t n8 = (n_chunks > 0 && chunks.back().s_sub == 4096u) ? (n_chunks - 1u) : n_chunks;
        if (n8 > 0) {
            const uint32_t slot_cap = (n_qsteps >= 16u) ? 4u : 8u;
            const uint32_t n_slots = uint32_t(std::min<size_t>(n8, slot_cap));
            auto& pool8 = get_idx_pool(8192u, n_slots);
            int32_t s_offs[8]{};
            for (size_t base = 0; base < n8; base += n_slots) {
                const size_t take = std::min<size_t>(n_slots, n8 - base);
                chain.clear();
                auto tf0 = std::chrono::steady_clock::now();
                for (size_t j = 0; j < take; ++j) {
                    s_offs[j] = int32_t(chunks[base + j].s_off);
                    patch_idx_plan(*pool8[j], chunks[base + j].s_off);
                    chain.push_back(pool8[j].get());
                }
                if (pf_prof) {
                    rt_->flush_patches_and_upload(chain, pfh_.pos0 + 4ull, s_offs, take * sizeof(int32_t));
                    ms_idx_fl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                    rt_->run_chain(chain);
                } else {
                    rt_->run_chain_io(chain, s_offs, pfh_.pos0 + 4ull, take * sizeof(int32_t), 0, nullptr, 0);
                }
            }
        }
        if (n8 < n_chunks) {
            auto& pool4 = get_idx_pool(4096u, 1u);
            auto tf0 = std::chrono::steady_clock::now();
            const int32_t s_off4 = int32_t(chunks[n8].s_off);
            patch_idx_plan(*pool4[0], chunks[n8].s_off);
            DirectPlan* p4 = pool4[0].get();
            if (pf_prof) {
                rt_->flush_patches_and_upload(std::span<DirectPlan* const>(&p4, 1), pfh_.pos0 + 4ull, &s_off4, sizeof(s_off4));
                ms_idx_fl += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
                rt_->run_chain(std::span<DirectPlan* const>(&p4, 1));
            } else {
                rt_->run_chain_io(std::span<DirectPlan* const>(&p4, 1), &s_off4, pfh_.pos0 + 4ull, sizeof(s_off4), 0, nullptr, 0);
            }
        }
        auto pf_tp1 = std::chrono::steady_clock::now();

        // B2 + B3: 1-TPC-per-tile Top-2048 -> Double-Buffered SRAM Gather + QK -> Sparse Causal Softmax -> PV!
        chain.clear();
        {
            const auto skey = std::make_tuple(S_stride, n_st_valid, QT);
            auto it = pf_idx_sel_plans_.find(skey);
            if (it == pf_idx_sel_plans_.end()) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                P->set_tpc_merge(false);
                P->set_tpc_lean(true);
                PfPlanBuilder pb(*P);
                struct { int32_t t_strip_off, qt; } prm{0, int32_t(QT)};
                const DirectTpcTensor ts[] = {
                    dtp(pfh_.tile_isc,    i16, {S_stride, n_st_valid}),
                    dtp(pfh_.pos0,        i32, {16}),
                    dtp(pfs_.mqa_top_idx, i32, {2048, n_st_valid}),
                };
                const int stags[] = {0, -1};
                pb.tpc(isa_.at("m5_pf_idx_topk2048_1tpc_gaudi2"), ts, dsrf_p(prm),
                       {n_st_valid, 1, 1, 1, 1}, 0, std::min<uint32_t>(n_st_valid, 24u), -1, -1, 0x2, {}, stags);
                P->prepare();
                it = pf_idx_sel_plans_.emplace(skey, std::move(P)).first;
            }
            it->second->patch_srf(0, t_strip);
            if (pf_prof) {
                DirectPlan* psel = it->second.get();
                rt_->flush_patches(std::span<DirectPlan* const>(&psel, 1));
                rt_->run_chain(std::span<DirectPlan* const>(&psel, 1));
            } else {
                chain.push_back(it->second.get());
            }
        }
        auto pf_tp2 = std::chrono::steady_clock::now();

        for (uint32_t b0 = 0; b0 < n_st_valid; b0 += 8u) {
            const uint32_t sub_slot = (b0 >> 3) & 3u;
            if (b0 > 0u && sub_slot == 0u && !chain.empty()) {
                rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
                chain.clear();
            }
            const uint32_t nb = std::min<uint32_t>(8u, n_st_valid - b0);
            uint32_t sp_mask = 0u, dn_mask = 0u;
            for (uint32_t j = 0; j < nb; ++j) {
                const uint32_t t_off = t_strip + (b0 + j) * QT;
                const uint32_t av_t  = std::min<uint32_t>(pos0 + t_off + QT, avail_strip);
                if (av_t > 2048u) sp_mask |= (1u << j);
                else dn_mask |= (pf_dense_bucket_code(pf_dense_bucket(av_t)) << (2u * j));
            }
            const uint32_t comb_mask = (sp_mask << 16) | dn_mask;
            const auto akey = std::make_tuple(sub_slot, nb, QT, comb_mask);
            auto it = pf_mqa_sparse_plans_.find(akey);
            if (it == pf_mqa_sparse_plans_.end()) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                P->set_tpc_merge(false);
                P->set_tpc_lean(true);
                P->set_mme_merge(false);
                PfPlanBuilder pb(*P);

                std::array<int, 8> s_gath{}, s_qk{}, s_sm{}, s_pv{};
                for (uint32_t j = 0; j < nb; ++j) {
                    s_gath[j] = (((sp_mask >> j) & 1u) != 0u) ? pb.alloc_sob() : -1;
                    s_qk[j]   = pb.alloc_sob();
                    s_sm[j]   = pb.alloc_sob();
                    s_pv[j]   = (j + 2u < nb) ? pb.alloc_sob() : -1;
                }
                static constexpr uint32_t kSMap[4] = {256u, 512u, 1024u, 2048u};
                auto emit_gather = [&](uint32_t j) {
                    if (((sp_mask >> j) & 1u) == 0u) return;
                    const uint32_t slot = j & 1u;
                    const int wait_sob = (j >= 2u) ? s_pv[j - 2u] : -1;
                    const DirectTpcTensor tg[] = {
                        dtp(pfs_.mqa_top_idx,     i32, {2048, 1}),
                        dtp(D0,                   bf,  {D, kPfCapVirt}),
                        dtp(D0,                   bf,  {D, kPfCapVirt}),
                        dtp(pfs_.mqa_k_sel[slot], bf,  {D, 2048, 1}),
                        dtp(pfs_.mqa_v_sel[slot], bf,  {D, 2048, 1}),
                    };
                    const int tags[] = {int(30 + j), 0, 1, -1, -1};
                    pb.tpc(isa_.at("m5_mqa_gather_kv_gaudi2"), tg, {}, {256, 1, 1, 1, 1}, 0, 24u, wait_sob, s_gath[j], 0x2, tags);
                };
                auto emit_qk = [&](uint32_t j) {
                    const uint32_t slot = j & 1u;
                    const bool is_sp = ((sp_mask >> j) & 1u) != 0u;
                    if (!is_sp) {
                        const uint32_t S_tile = kSMap[(dn_mask >> (2u * j)) & 3u];
                        const int wait_sob = (j >= 2u) ? s_pv[j - 2u] : -1;
                        pb.mme(pf_mme_.at("p_mqa_qk_" + sR + "_" + std::to_string(S_tile)), D0, D0,
                               pfs_.mqa_scores[slot], wait_sob, s_qk[j], {int(10 + j), 0, -1, -1});
                    } else {
                        pb.mme(pf_mme_.at("p_mqa_qk_" + sR + "_2048"), D0, pfs_.mqa_k_sel[slot],
                               pfs_.mqa_scores[slot], s_gath[j], s_qk[j], {int(10 + j), -1, -1, -1});
                    }
                };
                auto emit_sm = [&](uint32_t j) {
                    const uint32_t slot = j & 1u;
                    const bool is_sp = ((sp_mask >> j) & 1u) != 0u;
                    const uint32_t S_tile = is_sp ? 2048u : kSMap[(dn_mask >> (2u * j)) & 3u];
                    struct { float sc; int32_t t_off; int32_t sp; } prm{sm_scale, 0, is_sp ? 1 : 0};
                    const DirectTpcTensor ts[] = {
                        dtp(pfs_.mqa_scores[slot], bf,  {S_tile, R_mqa}),
                        dtp(pfh_.pos0,             i32, {16}),
                        dtp(pfs_.mqa_top_idx,      i32, {2048}),
                        dtp(pfs_.mqa_scores[slot], bf,  {S_tile, R_mqa}),
                    };
                    const int ttags_sp[] = {-1, -1, int(30 + j), -1};
                    const int stags[] = {-1, int(j), -1};
                    if (is_sp) {
                        pb.tpc(isa_.at("m5_pf_mqa_softmax_gaudi2"), ts, dsrf_p(prm), {R_mqa, 1, 1, 1, 1}, 0, 24u,
                               s_qk[j], s_sm[j], 0x2, ttags_sp, stags);
                    } else {
                        pb.tpc(isa_.at("m5_pf_mqa_softmax_gaudi2"), ts, dsrf_p(prm), {R_mqa, 1, 1, 1, 1}, 0, 24u,
                               s_qk[j], s_sm[j], 0x2, {}, stags);
                    }
                };
                auto emit_pv = [&](uint32_t j) {
                    const uint32_t slot = j & 1u;
                    const bool is_sp = ((sp_mask >> j) & 1u) != 0u;
                    if (!is_sp) {
                        const uint32_t S_tile = kSMap[(dn_mask >> (2u * j)) & 3u];
                        pb.mme(pf_mme_.at("p_mqa_pv_" + sR + "_" + std::to_string(S_tile)),
                               pfs_.mqa_scores[slot], D0, D0, s_sm[j], s_pv[j], {-1, 1, int(20 + j), -1});
                    } else {
                        pb.mme(pf_mme_.at("p_mqa_pv_" + sR + "_2048"), pfs_.mqa_scores[slot], pfs_.mqa_v_sel[slot],
                               D0, s_sm[j], s_pv[j], {-1, -1, int(20 + j), -1});
                    }
                };

                // Pair-pipelined double-buffered schedule: hides QK+PV and SOB round-trips completely behind TPC
                // gather+softmax while keeping both MME and TPC wait SOBs in strict FIFO signal order!
                for (uint32_t j = 0; j < nb; j += 2u) {
                    if (j + 1u < nb) {
                        emit_gather(j);
                        emit_qk(j);
                        emit_gather(j + 1u);
                        emit_qk(j + 1u);
                        emit_sm(j);
                        emit_pv(j);
                        emit_sm(j + 1u);
                        emit_pv(j + 1u);
                    } else {
                        emit_gather(j);
                        emit_qk(j);
                        emit_sm(j);
                        emit_pv(j);
                    }
                }
                P->prepare();
                it = pf_mqa_sparse_plans_.emplace(akey, std::move(P)).first;
            }
            DirectPlan& sp = *it->second;
            sp.patch_addr(0, kc);
            sp.patch_addr(1, vc);
            for (uint32_t j = 0; j < nb; ++j) {
                const uint32_t ti = b0 + j;
                const uint32_t t_off = t_strip + ti * QT;
                sp.patch_addr(int(10 + j), pfh_.mqa_q + uint64_t(t_off) * 4096ull * 2ull);
                sp.patch_addr(int(20 + j), pfh_.mqa_o + uint64_t(t_off) * 4096ull * 2ull);
                if (((sp_mask >> j) & 1u) != 0u) {
                    sp.patch_addr(int(30 + j), pfs_.mqa_top_idx + uint64_t(ti) * 2048ull * 4ull);
                }
                sp.patch_srf(int(j), t_off);
            }
            chain.push_back(&sp);
        }
        rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
        if (pf_prof && t_strip == 0u) {
            auto pf_tp3 = std::chrono::steady_clock::now();
            const double m_idx = std::chrono::duration<double, std::milli>(pf_tp1 - pf_tp0).count();
            const double m_tk  = std::chrono::duration<double, std::milli>(pf_tp2 - pf_tp1).count();
            const double m_att = std::chrono::duration<double, std::milli>(pf_tp3 - pf_tp2).count();
            std::fprintf(stderr, "  [pf_sp_strip T=%u pos=%u S=%u n_st=%u] idx_mme+tpc=%.2fms(fl=%.2f) topk=%.2fms gath+attn=%.2fms\n",
                         T, pos0, S_tot, n_st, m_idx, ms_idx_fl, m_tk, m_att);
        }
    }
}

// Shared across all 8 MQA layers!
// Patch tags: 0=mqa_wo.q, 1=s_in, 2=mqa_wo.s_int, 3=attn_wl, 4=attn_rt, 5=s_mid.
DirectPlan& Mistral5Direct::get_pf_mqa_post_o(uint32_t T) {
    auto it = pf_mqa_posto_plans_.find(T);
    if (it != pf_mqa_posto_plans_.end()) return *it->second;

    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const uint32_t H = 3072, SW = 9216;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor tq[] = {
            dtp(pfh_.mqa_o, bf, {4096, T}), dtp(pfh_.mqa_o_f8, f8, {4096, T}), dtp(pfh_.mqa_o_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0);
    }
    const int s1 = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "sh_w2_f8"), pfh_.mqa_o_f8, D0, pfh_.wo_raw, s0, s1, {-1, 0, -1, -1});

    {
        struct { float mf; int32_t add2; } prm{mv_.max_forget, 0};
        const DirectTpcTensor tw[] = {
            dtp(D0, bf, {SW, T}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.mqa_o_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.mqa_o_sc, f32, {1, T}),
            dtp(D0, f32, {H}), dtp(D0, f32, {3}), dtp(D0, f32, {3}),
            dtp(D0, bf, {SW, T}),
        };
        const int tags[] = {1, -1, -1, 2, -1, -1, 2, 3, 4, 5};
        pb.tpc(isa_.at("m5_fp8_wide_write_gaudi2"), tw, dsrf_p(prm), {T * 24u, 1, 1, 1, 1}, 0, 24u, s1, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    pf_mqa_posto_plans_.emplace(T, std::move(P));
    return ref;
}

// Patch tags: 0=s_in, 1=hf_dst, 2=h_last_bf, 3=lg_dst, 4=s_last.
DirectPlan& Mistral5Direct::get_pf_head(uint32_t T, bool want_logits, bool want_argmax, bool export_hf) {
    const auto key = std::make_tuple(T, want_logits, want_argmax, export_hf);
    auto it = pf_head_plans_.find(key);
    if (it != pf_head_plans_.end()) return *it->second;

    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, SW = 9216, V = 262144;
    const bool need_lm = want_logits || want_argmax;
    const bool use_f8 = mv_.use_fp8_lm && !want_logits && (mv_.lm_head_f8.q != 0);
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(false);
    PfPlanBuilder pb(*P);

    int s_lm_in = -1;
    int h_last_tag = -1;
    uint64_t h_last_def = ds_.h_final;

    if (export_hf) {
        const int s_hf = need_lm ? pb.alloc_sob() : -1;
        const DirectTpcTensor tr[] = {
            dtp(D0, bf, {SW, T}), dtp(mv_.ro_rl, f32, {3}), dtp(mv_.final_nw, bf, {H}),
            dtp(D0, bf, {H, T}),
        };
        const int tags[] = {0, -1, -1, 1};
        pb.tpc(isa_.at("m5_wide_read_norm_gaudi2"), tr, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s_hf, 0x2, tags);
        h_last_tag = 2;
        if (need_lm && use_f8) {
            s_lm_in = pb.alloc_sob();
            const DirectTpcTensor tq[] = {
                dtp(D0, bf, {H, 1}), dtp(ds_.h_final_f8, f8, {H, 1}), dtp(ds_.h_final_sc, f32, {1, 1}),
            };
            const int qtags[] = {2, -1, -1};
            pb.tpc(isa_.at("m5_row_quant_f8_gaudi2"), tq, {}, {1, 1, 1, 1, 1}, 0, 1u, s_hf, s_lm_in, 0x2, qtags);
        } else {
            s_lm_in = s_hf;
        }
    } else if (need_lm) {
        s_lm_in = pb.alloc_sob();
        if (use_f8) {
            const DirectTpcTensor tr[] = {
                dtp(D0, bf, {SW, 1}), dtp(mv_.ro_rl, f32, {3}), dtp(mv_.final_nw, bf, {H}),
                dtp(ds_.h_final, bf, {H, 1}), dtp(ds_.h_final_f8, f8, {H, 1}), dtp(ds_.h_final_sc, f32, {1, 1}),
            };
            const int tags[] = {4, -1, -1, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_norm_f8_gaudi2"), tr, dsrf_p(mv_.rms_eps), {1, 1, 1, 1, 1}, 0, 1u, -1, s_lm_in, 0x2, tags);
        } else {
            const DirectTpcTensor tr[] = {
                dtp(D0, bf, {SW, 1}), dtp(mv_.ro_rl, f32, {3}), dtp(mv_.final_nw, bf, {H}),
                dtp(ds_.h_final, bf, {H, 1}),
            };
            const int tags[] = {4, -1, -1, -1};
            pb.tpc(isa_.at("m5_wide_read_norm_gaudi2"), tr, dsrf_p(mv_.rms_eps), {1, 1, 1, 1, 1}, 0, 1u, -1, s_lm_in, 0x2, tags);
        }
    }

    if (need_lm) {
        if (want_logits) {
            pb.mme(dec_mme_.at("d1_lmhead_bf16"), h_last_def, mv_.lm_head_bf16, D0, s_lm_in, -1, {h_last_tag, -1, 3, -1});
        } else {
            const int s1 = pb.alloc_sob();
            if (use_f8) pb.mme(dec_mme_.at("d1_lmhead_f8"),   ds_.h_final_f8, mv_.lm_head_f8.q, D0, s_lm_in, s1, {-1, -1, 3, -1});
            else        pb.mme(dec_mme_.at("d1_lmhead_bf16"), h_last_def,     mv_.lm_head_bf16, D0, s_lm_in, s1, {h_last_tag, -1, 3, -1});

            const int s2 = pb.alloc_sob();
            const uint64_t wsc = use_f8 ? mv_.lm_head_f8.s_lin : ds_.h_final_sc;
            const DirectTpcTensor ta[] = {
                dtp(D0, f32, {V, 1}), dtp(wsc, f32, {V}),
                dtp(ds_.part_val, f32, {24, 1}), dtp(ds_.part_idx, i32, {24, 1}), dtp(ds_.argmax, i32, {1}),
            };
            const int atags[] = {3, -1, -1, -1, -1};
            struct { int32_t mode, use_wsc; } p0{0, use_f8 ? 1 : 0}, p1{1, 0};
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_p(p0), {24, 1, 1, 1, 1}, 0, 24u, s1, s2, 0x2, atags);
            pb.tpc(isa_.at("m5_argmax_f32_gaudi2"), ta, dsrf_p(p1), {1,  1, 1, 1, 1}, 0, 1u,  s2, -1, 0x2, atags);
        }
    }

    P->prepare();
    auto& ref = *P;
    pf_head_plans_.emplace(key, std::move(P));
    return ref;
}

// Shared across all slots & all KV capacities (up to 1M)!
// Patch tags: 0=h_in, 1=kc, 2=vc, 3=ikc, 4=ik_scale (when use_f8_ik).
DirectPlan& Mistral5Direct::get_pf_mtp_kvsync(uint32_t T, bool use_f8_ik) {
    const auto key = std::make_pair(T, use_f8_ik);
    auto it = pf_mtp_sync_plans_.find(key);
    if (it != pf_mtp_sync_plans_.end()) return *it->second;

    const auto& mtp = mv_.mtp;
    const std::string p = "pf" + std::to_string(T) + "_";
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8, i32 = DType::I32;
    const uint32_t H = 3072, QKV_D = 4608, ID = 128, INH = 4, D = 256, V = 262144;
    const uint32_t t_tpcs = std::min<uint32_t>(T, 24u);
    const uint64_t D0 = pfh_.streams[0];

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_tpc_merge(false);
    P->set_tpc_lean(true);
    P->set_mme_merge(true);  // Zero MME patch tags!
    PfPlanBuilder pb(*P);

    const int s0 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtp(mv_.embed, bf, {H, V}), dtp(pfh_.toks, i32, {T}), dtp(D0, bf, {H, T}),
            dtp(mtp.norm_e, bf, {H}), dtp(mtp.norm_h, bf, {H}),
            dtp(pfh_.mtp_eh_f8, f8, {2u * H, T}), dtp(pfh_.mtp_eh_sc, f32, {1, T}),
        };
        const int tags[] = {-1, -1, 0, -1, -1, -1, -1};
        pb.tpc(isa_.at("m5_mtp_in_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, -1, s0, 0x2, tags);
    }

    const int s1 = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "mtp_lin_f8"), pfh_.mtp_eh_f8, mtp.linear.q, pfh_.wo_raw, s0, s1);

    const int s2 = pb.alloc_sob();
    {
        const DirectTpcTensor ts[] = {
            dtp(pfh_.wo_raw, bf, {H, T}), dtp(pfh_.mtp_eh_sc, f32, {1, T}), dtp(mtp.linear.s_int, f32, {H}),
            dtp(mtp.attn_nw, bf, {H}), dtp(mtp.sc_nw, bf, {H}),
            dtp(pfh_.mtp_res, bf, {H, T}),
            dtp(pfh_.x_bf, bf, {H, T}), dtp(pfh_.x_f8, f8, {H, T}), dtp(pfh_.x_sc, f32, {1, T}),
            dtp(pfh_.xsc_bf, bf, {H, T}), dtp(pfh_.xsc_f8, f8, {H, T}), dtp(pfh_.xsc_sc, f32, {1, T}),
        };
        pb.tpc(isa_.at("m5_mtp_res_dual_norm_f8_gaudi2"), ts, dsrf_p(mv_.rms_eps), {T, 1, 1, 1, 1}, 0, t_tpcs, s1, s2);
    }

    const int s3 = pb.alloc_sob();
    pb.mme(pf_mme_.at(p + "mqa_qkv_f8"), pfh_.x_f8, mtp.mqa_wqkv.q, pfh_.mqa_qkv, s2, s3);
    pb.mme(pf_mme_.at(p + "idx_wkw"),    pfh_.x_bf, mtp.idx_wkw,    pfh_.mqa_ikw, -1, s3);

    if (use_f8_ik) {
        const DirectTpcTensor tq[] = {
            dtp(pfh_.mqa_qkv, bf, {QKV_D, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
            dtp(pfh_.mqa_ikw, bf, {ID + INH, T}), dtp(mtp.idx_knw, bf, {ID}), dtp(mtp.idx_knb, bf, {ID}),
            dtp(pfh_.rows, i32, {T}), dtp(pfh_.mqa_q, bf, {4096, T}),
            dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {D, kPfCapVirt}),
            dtp(D0, f8, {ID, kPfCapVirt}), dtp(D0, f32, {kPfCapVirt}),
        };
        const int tags[] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 3, 4};
        pb.tpc(isa_.at("m5_mqa_qkv_commit_f8ik_gaudi2"), tq, dsrf_p(mv_.idx_eps), {T * 37u, 1, 1, 1, 1}, 0, 24u, s3, -1, 0x2, tags);
    } else {
        const DirectTpcTensor tq[] = {
            dtp(pfh_.mqa_qkv, bf, {QKV_D, T}), dtp(pfh_.x_sc, f32, {1, T}), dtp(mtp.mqa_wqkv.s_int, f32, {QKV_D}),
            dtp(pfh_.mqa_ikw, bf, {ID + INH, T}), dtp(mtp.idx_knw, bf, {ID}), dtp(mtp.idx_knb, bf, {ID}),
            dtp(pfh_.rows, i32, {T}), dtp(pfh_.mqa_q, bf, {4096, T}),
            dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {D, kPfCapVirt}), dtp(D0, bf, {ID, kPfCapVirt}),
        };
        const int tags[] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 3};
        pb.tpc(isa_.at("m5_mqa_qkv_commit_f8s_gaudi2"), tq, dsrf_p(mv_.idx_eps), {T * 37u, 1, 1, 1, 1}, 0, 24u, s3, -1, 0x2, tags);
    }

    P->prepare();
    auto& ref = *P;
    pf_mtp_sync_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::run_prefill(std::span<const int32_t> tokens,
                                 const M5DirectStateView& st,
                                 bool want_logits,
                                 std::vector<float>* logits_out,
                                 int32_t* argmax_out,
                                 std::span<const M5DirectImgInject> img_inj) {
    if (!prefill_ready_) throw std::logic_error("m5_direct_pf: not initialized");
    const uint32_t T_valid = uint32_t(tokens.size());
    if (T_valid == 0u || T_valid > kMaxPfT)
        throw std::invalid_argument("m5_direct_pf: unsupported T_valid=" + std::to_string(T_valid));
    const uint32_t T = prefill_pad_bucket(T_valid);
    if (T != T_valid && pf_force_gdp_wy_)
        throw std::invalid_argument("m5_direct_pf: partial T=" + std::to_string(T_valid) + " unsupported with G2E_M5_GDP_WY=1");
    const uint32_t avail = st.pos + T_valid;
    if (avail > 1048576u) throw std::runtime_error("m5_direct_pf: avail > 1M");
    const uint32_t req_cap = prefill_kv_required_cap(avail);
    if (req_cap > st.cap) throw std::runtime_error("m5_direct_pf: cap too small");

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> toks_h;
    const int32_t* toks_ptr = tokens.data();
    if (T != T_valid) {
        toks_h.resize(T, tokens[T_valid - 1u]);
        std::memcpy(toks_h.data(), tokens.data(), T_valid * sizeof(int32_t));
        toks_ptr = toks_h.data();
    }
    std::vector<int32_t> rows_h(T, -1);
    for (uint32_t t = 0; t < T_valid; ++t) rows_h[t] = int32_t(st.pos + t);
    int32_t pos0_h[16]{};
    pos0_h[0]  = int32_t(st.pos);
    pos0_h[15] = int32_t(avail);
    const DirectRuntime::PdmaH2D h2d[] = {
        {toks_ptr,      pfh_.toks, T * 4u},
        {rows_h.data(), pfh_.rows, T * 4u},
        {pos0_h,        pfh_.pos0, sizeof(pos0_h)},
    };
    rt_->pdma_h2d_scatter_sync(h2d);

    const uint32_t NC = T / 16u;
    const uint32_t nc_blk = std::min<uint32_t>(NC, 8u);
    const uint32_t n_wy_tiles = NC / nc_blk;
    const bool need_iq = (avail > 2048u);
    const bool use_f8_ik = fp8_ik_ready_ && (st.ik_scale != nullptr);

    std::vector<DirectPlan*> chain;
    chain.reserve(40);

    const bool pf_prof = (std::getenv("G2E_M5_PF_STAGE_PROF") != nullptr);
    const bool pf_moe_prof = (std::getenv("G2E_M5_PF_PROF") && std::atoi(std::getenv("G2E_M5_PF_PROF")) > 0);
    static const bool moe_overlap_cfg = !(std::getenv("G2E_M5_PF_MOE_OVERLAP") &&
                                          std::string(std::getenv("G2E_M5_PF_MOE_OVERLAP")) == "0");
    const bool moe_overlap = moe_overlap_cfg && rt_->chain_enabled() && !pf_prof && !pf_moe_prof;
    double ms_gdp_pre = 0.0, ms_gdp_wy = 0.0, ms_wy_fl = 0.0, ms_gdp_post = 0.0;
    double ms_mqa_pre = 0.0, ms_mqa_att = 0.0, ms_mqa_po = 0.0, ms_moe = 0.0, ms_moe_po = 0.0;
    auto pclk = []() { return std::chrono::steady_clock::now(); };
    auto dms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    int cur_s = 0;
    {
        DirectPlan* pe = &get_pf_embed(T);
        rt_->run_chain(std::span<DirectPlan* const>(&pe, 1));
    }
    if (!img_inj.empty()) run_img_inject(img_inj, pfh_.streams[0]);

    for (uint32_t b = 0; b < uint32_t(mv_.blocks.size()); ++b) {
        const auto& bv = mv_.blocks[b];
        const int nxt_s = cur_s ^ 1;
        const uint64_t s_in  = pfh_.streams[cur_s];
        const uint64_t s_out = pfh_.streams[nxt_s];
        const uint64_t s_mid = (bv.ffn_kind == 0) ? s_out : pfh_.streams[2];
        const bool ovl_moe = moe_overlap && (bv.ffn_kind == 2);
        uint32_t moe_prev_inflight = 0u;

        if (bv.is_gdp) {
            const auto tg0 = pclk();
            const uint32_t gi = uint32_t(bv.mixer_idx);
            const uint64_t ssm_in   = (*st.gdp_ssm_in)[gi];
            const uint64_t ssm_out  = (*st.gdp_ssm_out)[gi];
            const uint64_t conv_in  = (*st.gdp_conv_in)[gi];
            const uint64_t conv_out = (*st.gdp_conv_out)[gi];

            chain.clear();
            DirectPlan& p_pre = get_pf_gdp_pre(T, bv.ffn_kind == 2);
            p_pre.patch_addr(0, s_in);
            p_pre.patch_addr(1, bv.attn_rl);
            p_pre.patch_addr(2, bv.attn_nw);
            if (bv.ffn_kind == 2) {
                p_pre.patch_addr(3, bv.sc_rl);
                p_pre.patch_addr(4, bv.sc_nw);
                p_pre.patch_addr(5, bv.moe_gate);
                p_pre.patch_addr(6, bv.moe_dn.q);
                p_pre.patch_addr(9, bv.moe_bias);
                p_pre.patch_addr(10, bv.moe_dn.s_int);
            }
            p_pre.patch_addr(7, bv.gdp_wqkvg.q);
            p_pre.patch_addr(8, bv.gdp_wdb);
            p_pre.patch_addr(11, bv.gdp_wqkvg.s_int);
            p_pre.patch_addr(12, conv_in);
            p_pre.patch_addr(13, bv.gdp_conv);
            p_pre.patch_addr(14, conv_out);
            p_pre.patch_srf(0, T_valid);
            chain.push_back(&p_pre);
            if (ovl_moe) {
                // Run [p_pre, hist/rplan, gather] + inline D2H of s_cnt_ in ONE host wait!
                // MoE SRAM metadata [36.0..36.26 MiB) is completely disjoint from WY SRAM (<25.1 MiB).
                DirectPlan& ph = get_hist_plan(T, pfh_.top_idx);
                DirectPlan& pg = get_gather_plan(T, pfh_.lat, pfh_.top_idx);
                chain.push_back(&ph);
                chain.push_back(&pg);
                rt_->run_chain_io(chain, nullptr, 0, 0, s_cnt_, host_cnt_.data(), kExperts * sizeof(int32_t));
                chain.clear();
            } else if (pf_prof) {
                rt_->flush_patches(chain);
                rt_->run_chain(chain);
                chain.clear();
                ms_gdp_pre += dms(tg0, pclk());
            }
            const auto tg1 = pclk();

            if (!pf_force_gdp_wy_) {
                DirectPlan& ps = get_pf_gdp_seq1(T);
                ps.patch_addr(0, ssm_in);
                ps.patch_addr(1, bv.gdp_alog);
                ps.patch_addr(2, bv.gdp_dtb);
                ps.patch_addr(3, ssm_out);
                ps.patch_srf(0, T_valid);
                chain.push_back(&ps);
            } else {
                constexpr uint32_t kWyMidSlots = 30u;
                const uint32_t T_blk = nc_blk * 16u;
                for (uint32_t ti = 0; ti < n_wy_tiles; ++ti) {
                    const bool is_first = (ti == 0u);
                    const bool is_last  = (ti + 1u == n_wy_tiles);
                    const uint32_t wy_slot = (is_first || is_last) ? 0u : ((ti - 1u) % kWyMidSlots);
                    if (!is_first && !is_last && ti > 1u && wy_slot == 0u) {
                        rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
                        chain.clear();
                    }
                    DirectPlan& pw = get_pf_gdp_wy_tile(nc_blk, is_first, is_last, wy_slot);
                    const uint64_t t_tile = uint64_t(ti) * T_blk;
                    pw.patch_addr(0, bv.gdp_alog);
                    pw.patch_addr(1, bv.gdp_dtb);
                    if (is_first) pw.patch_addr(2, ssm_in);
                    if (is_last)  pw.patch_addr(3, ssm_out);
                    pw.patch_addr(4, pfh_.qkv_c + t_tile * 16896ull * 2ull);
                    pw.patch_addr(5, pfh_.db    + t_tile * 96ull    * 2ull);
                    pw.patch_addr(6, pfh_.gdp_y + t_tile * 64ull * 24ull * 4ull);
                    chain.push_back(&pw);
                }
            }
            if (pf_prof) {
                const auto tfw0 = pclk();
                rt_->flush_patches(chain);
                const auto tfw1 = pclk();
                rt_->run_chain(chain);
                chain.clear();
                ms_gdp_wy += dms(tg1, pclk());
                ms_wy_fl  += dms(tfw0, tfw1);
            }
            const auto tg2 = pclk();

            DirectPlan& p_post = get_pf_gdp_post(T, bv.ffn_kind);
            p_post.patch_addr(0, bv.gdp_wqkvg.s_lin);
            p_post.patch_addr(1, bv.gdp_onorm);
            p_post.patch_addr(2, bv.gdp_wo.q);
            p_post.patch_addr(3, bv.gdp_wo.s_int);
            p_post.patch_addr(4, s_in);
            p_post.patch_addr(5, bv.attn_wl);
            p_post.patch_addr(6, bv.attn_rt);
            p_post.patch_addr(7, s_mid);
            if (bv.ffn_kind == 1) {
                p_post.patch_addr(8,  bv.ffn_rl);
                p_post.patch_addr(9,  bv.ffn_nw);
                p_post.patch_addr(10, bv.ffn_w1.q);
                p_post.patch_addr(11, bv.ffn_w1.s_int);
                p_post.patch_addr(12, bv.ffn_w2.q);
                p_post.patch_addr(13, bv.ffn_w2.s_int);
                p_post.patch_addr(14, bv.ffn_wl);
                p_post.patch_addr(15, bv.ffn_rt);
                p_post.patch_addr(16, s_out);
            }
            chain.push_back(&p_post);
            if (ovl_moe) {
                // Flush WY+post patches synchronously, then launch WY+post asynchronously so CPU LPT +
                // dynamic MME ECB gen runs completely in parallel with WY+post on the card!
                rt_->flush_patches(chain);
                moe_prev_inflight = rt_->submit_chain(chain);
            } else if (pf_prof) {
                rt_->flush_patches(chain);
                rt_->run_chain(chain);
                ms_gdp_post += dms(tg2, pclk());
            } else {
                rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
            }
        } else {
            const auto tm0 = pclk();
            const uint32_t mi = uint32_t(bv.mixer_idx);
            const uint64_t kc  = (*st.k_cache)[mi];
            const uint64_t vc  = (*st.v_cache)[mi];
            const uint64_t ikc = (*st.ik_cache)[mi];
            const uint64_t iks = use_f8_ik ? (*st.ik_scale)[mi] : 0ull;

            DirectPlan& p_pre = get_pf_mqa_pre(T, bv.ffn_kind == 2, need_iq, use_f8_ik);
            p_pre.patch_addr(0, s_in);
            p_pre.patch_addr(1, bv.attn_rl);
            p_pre.patch_addr(2, bv.attn_nw);
            if (bv.ffn_kind == 2) {
                p_pre.patch_addr(3, bv.sc_rl);
                p_pre.patch_addr(4, bv.sc_nw);
                p_pre.patch_addr(5, bv.moe_gate);
                p_pre.patch_addr(6, bv.moe_dn.q);
                p_pre.patch_addr(7, bv.moe_bias);
                p_pre.patch_addr(8, bv.moe_dn.s_int);
            }
            p_pre.patch_addr(9,  bv.mqa_wqkv.q);
            p_pre.patch_addr(10, bv.idx_wkw);
            p_pre.patch_addr(11, bv.mqa_wqkv.s_int);
            p_pre.patch_addr(12, bv.idx_knw);
            p_pre.patch_addr(13, bv.idx_knb);
            p_pre.patch_addr(14, kc);
            p_pre.patch_addr(15, vc);
            p_pre.patch_addr(16, ikc);
            if (use_f8_ik) p_pre.patch_addr(20, iks);
            if (need_iq) {
                p_pre.patch_addr(17, bv.idx_qnw);
                p_pre.patch_addr(18, bv.idx_qnb);
                p_pre.patch_addr(19, bv.idx_wq);
            }
            if (ovl_moe) {
                DirectPlan& ph = get_hist_plan(T, pfh_.top_idx);
                DirectPlan& pg = get_gather_plan(T, pfh_.lat, pfh_.top_idx);
                DirectPlan* pre_ch[] = {&p_pre, &ph, &pg};
                rt_->run_chain_io(pre_ch, nullptr, 0, 0, s_cnt_, host_cnt_.data(), kExperts * sizeof(int32_t));
            } else {
                DirectPlan* pp = &p_pre;
                rt_->run_chain_io(std::span<DirectPlan* const>(&pp, 1), nullptr, 0, 0, 0, nullptr, 0);
            }
            const auto tm1 = pclk();

            run_pf_mqa_attn(T, T_valid, st.pos, kc, vc, ikc, iks);
            const auto tm2 = pclk();

            DirectPlan& p_po = get_pf_mqa_post_o(T);
            p_po.patch_addr(0, bv.mqa_wo.q);
            p_po.patch_addr(1, s_in);
            p_po.patch_addr(2, bv.mqa_wo.s_int);
            p_po.patch_addr(3, bv.attn_wl);
            p_po.patch_addr(4, bv.attn_rt);
            p_po.patch_addr(5, s_mid);
            DirectPlan* ppo = &p_po;
            if (ovl_moe) {
                rt_->flush_patches(std::span<DirectPlan* const>(&ppo, 1));
                moe_prev_inflight = rt_->submit_chain(std::span<DirectPlan* const>(&ppo, 1));
            } else {
                rt_->run_chain_io(std::span<DirectPlan* const>(&ppo, 1), nullptr, 0, 0, 0, nullptr, 0);
            }
            if (pf_prof) {
                const auto tm3 = pclk();
                ms_mqa_pre += dms(tm0, tm1);
                ms_mqa_att += dms(tm1, tm2);
                ms_mqa_po  += dms(tm2, tm3);
            }
        }

        if (bv.ffn_kind == 2) {
            const auto tf0 = pclk();
            if (ovl_moe) {
                finish_prefill_moe_overlapped(T, bv, s_out, moe_prev_inflight);
            } else {
                run_prefill_moe(T, pfh_.lat, pfh_.top_idx, pfh_.top_rw,
                                bv.w1_wq, bv.w1_bs, bv.w2_wq, bv.w2_bs, bv.moe_norm, pfh_.comb);
                const auto tf1 = pclk();
                DirectPlan& p_mp = get_pf_moe_post(T);
                p_mp.patch_addr(0, bv.ffn_rl);
                p_mp.patch_addr(1, bv.ffn_nw);
                p_mp.patch_addr(2, bv.moe_up.q);
                p_mp.patch_addr(3, bv.sh_w1.q);
                p_mp.patch_addr(4, bv.sh_w1.s_int);
                p_mp.patch_addr(5, bv.sh_w2.q);
                p_mp.patch_addr(6, bv.moe_up.s_int);
                p_mp.patch_addr(7, bv.sh_w2.s_int);
                p_mp.patch_addr(8, bv.ffn_wl);
                p_mp.patch_addr(9, bv.ffn_rt);
                p_mp.patch_addr(10, s_out);
                DirectPlan* pmp = &p_mp;
                rt_->run_chain_io(std::span<DirectPlan* const>(&pmp, 1), nullptr, 0, 0, 0, nullptr, 0);
                if (pf_prof) {
                    const auto tf2 = pclk();
                    ms_moe    += dms(tf0, tf1);
                    ms_moe_po += dms(tf1, tf2);
                }
            }
        }
        cur_s = nxt_s;
    }
    if (pf_prof && T >= 2048u) {
        const double tot_p = dms(t0, pclk());
        std::fprintf(stderr, "[pf_prof T=%u pos=%u f8ik=%d] tot=%.1fms | gdp_pre=%.1f gdp_wy=%.1f(fl=%.1f) gdp_post=%.1f | mqa_pre=%.1f mqa_att=%.1f mqa_po=%.1f | moe=%.1f moe_po=%.1f\n",
                     T, st.pos, int(use_f8_ik), tot_p, ms_gdp_pre, ms_gdp_wy, ms_wy_fl, ms_gdp_post, ms_mqa_pre, ms_mqa_att, ms_mqa_po, ms_moe, ms_moe_po);
    }

    const bool want_am = (!want_logits && argmax_out != nullptr);
    const bool exp_hf = st.export_h_final && (st.h_final_dst != 0);
    if (want_logits || want_am || exp_hf) {
        const uint64_t lg_dst = st.logits_dst ? st.logits_dst : dec_logits_buf_.address();
        DirectPlan& p_hd = get_pf_head(T, want_logits, want_am, exp_hf);
        p_hd.patch_addr(0, pfh_.streams[cur_s]);
        if (exp_hf) {
            p_hd.patch_addr(1, st.h_final_dst);
            p_hd.patch_addr(2, st.h_final_dst + uint64_t(T_valid - 1u) * 3072ull * 2ull);
        } else {
            p_hd.patch_addr(4, pfh_.streams[cur_s] + uint64_t(T_valid - 1u) * 9216ull * 2ull);
        }
        if (want_logits || want_am) p_hd.patch_addr(3, lg_dst);
        DirectPlan* phd = &p_hd;
        if (want_am) {
            rt_->run_chain_io(std::span<DirectPlan* const>(&phd, 1), nullptr, 0, 0,
                              ds_.argmax, argmax_out, sizeof(int32_t));
        } else {
            rt_->run_chain_io(std::span<DirectPlan* const>(&phd, 1), nullptr, 0, 0, 0, nullptr, 0);
        }

        if (want_logits) {
            constexpr size_t V = 262144ull;
            if (logits_out) {
                logits_out->resize(V);
                rt_->download_sync(lg_dst, logits_out->data(), V * sizeof(float));
                if (argmax_out) {
                    const float* lp = logits_out->data();
                    argmax_out[0] = int32_t(std::max_element(lp, lp + V) - lp);
                }
            } else if (argmax_out) {
                std::vector<float> tmp(V);
                rt_->download_sync(lg_dst, tmp.data(), V * sizeof(float));
                argmax_out[0] = int32_t(std::max_element(tmp.begin(), tmp.end()) - tmp.begin());
            }
        }
    }

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Mistral5Direct::run_mtp_kv_sync(std::span<const int32_t> tokens,
                                     std::span<const int32_t> rows,
                                     uint64_t h_in_addr,
                                     uint32_t cap,
                                     uint64_t kc, uint64_t vc, uint64_t ikc, uint64_t iks) {
    (void)cap;
    if (!prefill_ready_ || !mv_.mtp.enabled) throw std::logic_error("m5_direct_pf: mtp kv sync not ready");
    const uint32_t T = uint32_t(tokens.size());
    if (!valid_pf_T(T) || rows.size() != T) throw std::invalid_argument("m5_direct_pf: bad mtp kv sync T");
    const bool use_f8_ik = fp8_ik_ready_ && (iks != 0ull);

    const DirectRuntime::PdmaH2D h2d[] = {
        {tokens.data(), pfh_.toks, T * 4u},
        {rows.data(),   pfh_.rows, T * 4u},
    };
    rt_->pdma_h2d_scatter_sync(h2d);
    DirectPlan& p_sync = get_pf_mtp_kvsync(T, use_f8_ik);
    p_sync.patch_addr(0, h_in_addr);
    p_sync.patch_addr(1, kc);
    p_sync.patch_addr(2, vc);
    p_sync.patch_addr(3, ikc);
    if (use_f8_ik) p_sync.patch_addr(4, iks);
    DirectPlan* ps = &p_sync;
    rt_->flush_patches(std::span<DirectPlan* const>(&ps, 1));
    rt_->run_chain(std::span<DirectPlan* const>(&ps, 1));
}

}  // namespace g2e
