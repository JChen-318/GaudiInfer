// Rolling-SRAM MME Grouped-NVFP4 Direct Prefill MoE engine for Qwen3.8-Flash-Next (Qwen4Exp).
// Supports T in {128, 512, 1024} (with valid_t <= T).
// Dequantizes active NVFP4 expert weights directly into Gaudi2's 48 MiB on-chip SRAM in a 2-half
// hardware ping-pong (3 experts/half for w13, 6 experts/half for w2 = 37.5 MiB total, ZERO HBM BF16 weight traffic!),
// overlapped with Dual-MME DirectDynMmeSet grouped GEMMs chained across all 16-step chunks in ONE run_chain().
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_exp.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace g2e {

namespace {

std::string LwPf(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor ptt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> psrf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

constexpr uint64_t kPfW13ExpBytes   = 1280ull * 2560ull * 2ull;        // 6,553,600 B (6.25 MiB)
constexpr uint64_t kPfW2ExpBytes    = 2560ull * 640ull * 2ull;         // 3,276,800 B (3.125 MiB)
constexpr uint64_t kPfSramHalfBytes = 3ull * kPfW13ExpBytes;           // 19,660,800 B (18.75 MiB == 6 * kPfW2ExpBytes)

// Private SOBs inside each 40-step ping-pong chunk plan
constexpr int kPfSobDeqBase = 0;   // 0..39
constexpr int kPfSobMmeE    = 40;  // cumulative credits for even steps s=0,2,...,38
constexpr int kPfSobMmeO    = 41;  // cumulative credits for odd  steps s=1,3,...,39

// Must match q4e_pf_rplan_gaudi2.c::pf_alloc_rows() exactly!
uint32_t pf_alloc_rows(uint32_t c) {
    const uint32_t q = c >> 8;
    const uint32_t r = c & 255u;
    uint32_t rr = 256u;
    if (r == 0) rr = 0;
    else if (r <= 16)  rr = 16;
    else if (r <= 32)  rr = 32;
    else if (r <= 64)  rr = 64;
    else if (r <= 96)  rr = 96;
    else if (r <= 128) rr = 128;
    else if (r <= 144) rr = 144;
    else if (r <= 160) rr = 160;
    else if (r <= 192) rr = 192;
    else if (r <= 224) rr = 224;
    return (q << 8) + rr;
}

uint32_t pf_tile_bucket(uint32_t c) {
    if (c <= 16u)  return 0u;
    if (c <= 32u)  return 1u;
    if (c <= 64u)  return 2u;
    if (c <= 96u)  return 3u;
    if (c <= 128u) return 4u;
    if (c <= 144u) return 5u;
    if (c <= 160u) return 6u;
    if (c <= 192u) return 7u;
    if (c <= 224u) return 8u;
    if (c <= 256u) return 9u;
    return 10u;
}

uint32_t bucket_index(uint32_t T) {
    if (T == 128u) return 0u;
    if (T == 512u) return 1u;
    if (T == 1024u) return 2u;
    if (T == 2048u) return 3u;
    if (T == 4096u) return 4u;
    if (T == 8192u) return 5u;
    throw std::invalid_argument("q4e_dprefill: unsupported T=" + std::to_string(T) + " (expected 128, 512, 1024, 2048, 4096, or 8192)");
}

uint32_t pf_tile_idx(uint32_t m) {
    switch (m) {
        case 16:  return 0;
        case 32:  return 1;
        case 64:  return 2;
        case 96:  return 3;
        case 128: return 4;
        case 192: return 5;
        case 256: return 6;
        default: break;
    }
    throw std::logic_error("q4e_dprefill: bad MME tile size " + std::to_string(m));
}

template <typename Fn>
void emit_pf_tiles(uint32_t c, Fn&& fn) {
    const uint32_t q = c >> 8;
    const uint32_t r = c & 255u;
    for (uint32_t i = 0; i < q; ++i) fn(256u);
    if (r == 0) return;
    if (r <= 16)       fn(16u);
    else if (r <= 32)  fn(32u);
    else if (r <= 64)  fn(64u);
    else if (r <= 96)  fn(96u);
    else if (r <= 128) fn(128u);
    else if (r <= 144) { fn(128u); fn(16u); }
    else if (r <= 160) { fn(128u); fn(32u); }
    else if (r <= 192) fn(192u);
    else if (r <= 224) { fn(192u); fn(32u); }
    else               fn(256u);
}

}  // namespace

void Qwen4ExpDirect::init_pf() {
    if (!ready_ || !rt_) return;
    if (const char* e = std::getenv("G2E_Q4E_DPREFILL"); e && std::string(e) == "0") return;

    const char* dd = std::getenv("G2E_Q4E_MME_DIR");
    const std::string mme_dir = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4e";
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);

    static const char* kPfKernels[] = {
        "q4e_pf_deq_sram_gaudi2",
        "q4e_pf_hist_gaudi2",
        "q4e_pf_rplan_vec_gaudi2",
        "q4e_pf_rplan_base_gaudi2",
        "q4e_pf_gather_bf16_gaudi2",
        "q4e_pf_swiglu_g_bf16_gaudi2",
        "q4e_pf_combine_hc_bf16_gaudi2",
        "q4e_hc_inj_v8_bf16_gaudi2",
        "q4e_mlp_shg_bf16_gaudi2",
    };
    for (const char* k : kPfKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4e_dprefill] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    static const char* kPfMme[] = {
        "p_bgt16", "p_bgt32", "p_bgt64", "p_bgt96", "p_bgt128", "p_bgt192", "p_bgt256",
        "p_bdt16", "p_bdt32", "p_bdt64", "p_bdt96", "p_bdt128", "p_bdt192", "p_bdt256",
        "p_hc_down_128",  "p_hc_up_128",  "p_hc_inj_128",  "p_mlp_gsh_128",  "p_mlp_shg_128",  "p_mlp_shdn_128",
        "p_hc_down_512",  "p_hc_up_512",  "p_hc_inj_512",  "p_mlp_gsh_512",  "p_mlp_shg_512",  "p_mlp_shdn_512",
        "p_hc_down_1024", "p_hc_up_1024", "p_hc_inj_1024", "p_mlp_gsh_1024", "p_mlp_shg_1024", "p_mlp_shdn_1024",
    };
    for (const char* n : kPfMme) {
        if (!std::filesystem::exists(mme_dir + "/" + n)) {
            std::fprintf(stderr, "[q4e_dprefill] disabled (missing MME template %s/%s)\n", mme_dir.c_str(), n);
            return;
        }
    }

    for (const char* k : kPfKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const char* n : kPfMme) {
        if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    }
    static const char* kPfMme2048[] = {
        "p_hc_down_2048", "p_hc_up_2048", "p_hc_inj_2048", "p_mlp_gsh_2048", "p_mlp_shg_2048", "p_mlp_shdn_2048",
    };
    bool has_2048 = true;
    for (const char* n : kPfMme2048) {
        if (!std::filesystem::exists(mme_dir + "/" + n)) { has_2048 = false; break; }
    }
    pf_max_t_ = has_2048 ? 8192u : 1024u;
    if (has_2048) {
        for (const char* n : kPfMme2048) {
            if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
        }
    }
    static const char* kPfOptKernels[] = {
        "q4e_hc_mix_q8_bf16_gaudi2",
        "q4e_route512_hist_gaudi2",
        "q4e_pf_gather_f8_copy_gaudi2",
        "q4e_sh_act_f8s_bf16_gaudi2",
    };
    for (const char* k : kPfOptKernels) {
        if (!isa_.count(k) && std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
        }
    }
    bool has_gsh_f8 = true;
    for (const char* ts : {"128", "512", "1024", "2048"}) {
        const std::string nm = std::string("p_mlp_gsh_") + ts + "_f8";
        if (std::filesystem::exists(mme_dir + "/" + nm)) {
            if (!mme_.count(nm)) mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
        } else if (std::string(ts) != "2048" || has_2048) {
            has_gsh_f8 = false;
        }
    }
    static const char* kBgtNames[7]    = {"p_bgt16", "p_bgt32", "p_bgt64", "p_bgt96", "p_bgt128", "p_bgt192", "p_bgt256"};
    static const char* kBdtNames[7]    = {"p_bdt16", "p_bdt32", "p_bdt64", "p_bdt96", "p_bdt128", "p_bdt192", "p_bdt256"};
    static const char* kBgtF8Names[7]  = {"p_bgt16_f8", "p_bgt32_f8", "p_bgt64_f8", "p_bgt96_f8", "p_bgt128_f8", "p_bgt192_f8", "p_bgt256_f8"};
    static const char* kBdtF8Names[7]  = {"p_bdt16_f8", "p_bdt32_f8", "p_bdt64_f8", "p_bdt96_f8", "p_bdt128_f8", "p_bdt192_f8", "p_bdt256_f8"};
    static const char* kBgtF8bNames[7] = {"p_bgt16_f8b", "p_bgt32_f8b", "p_bgt64_f8b", "p_bgt96_f8b", "p_bgt128_f8b", "p_bgt192_f8b", "p_bgt256_f8b"};
    static const char* kBdtF8bNames[7] = {"p_bdt16_f8b", "p_bdt32_f8b", "p_bdt64_f8b", "p_bdt96_f8b", "p_bdt128_f8b", "p_bdt192_f8b", "p_bdt256_f8b"};
    static const char* kPfF8Kernels[] = {
        "q4e_pf_deq_sram_f8_gaudi2",
        "q4e_pf_gather_f8_gaudi2",
        "q4e_pf_swiglu_g_f8_gaudi2",
        "q4e_pf_combine_hc_f8_gaudi2",
    };
    const bool want_fp8 = !(std::getenv("G2E_Q4E_PF_FP8") && std::string(std::getenv("G2E_Q4E_PF_FP8")) == "0");
    bool has_fp8 = want_fp8;
    if (has_fp8) {
        for (const char* k : kPfF8Kernels) {
            if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) { has_fp8 = false; break; }
        }
        for (int i = 0; i < 7 && has_fp8; ++i) {
            if (!std::filesystem::exists(mme_dir + "/" + kBgtF8Names[i]) ||
                !std::filesystem::exists(mme_dir + "/" + kBdtF8Names[i])) {
                has_fp8 = false;
            }
        }
    }
    const bool want_f8b = !(std::getenv("G2E_Q4E_PF_F8B") && std::string(std::getenv("G2E_Q4E_PF_F8B")) == "0");
    bool has_f8b = has_fp8 && want_f8b &&
                   std::filesystem::exists(tpc_dir + "/q4e_pf_swiglu_g_f8b_gaudi2.o") &&
                   std::filesystem::exists(tpc_dir + "/q4e_pf_combine_hc_f8b_gaudi2.o");
    for (int i = 0; i < 7 && has_f8b; ++i) {
        if (!std::filesystem::exists(mme_dir + "/" + kBgtF8bNames[i]) ||
            !std::filesystem::exists(mme_dir + "/" + kBdtF8bNames[i])) {
            has_f8b = false;
        }
    }
    pf_fp8_ = has_fp8;
    pf_f8b_ = has_f8b;
    pf_use_q8_ = pf_fp8_ && isa_.count("q4e_hc_mix_q8_bf16_gaudi2") && isa_.count("q4e_pf_gather_f8_copy_gaudi2") &&
                 !(std::getenv("G2E_Q4E_PF_Q8") && std::string(std::getenv("G2E_Q4E_PF_Q8")) == "0");
    pf_use_rth_ = isa_.count("q4e_route512_hist_gaudi2") &&
                  !(std::getenv("G2E_Q4E_PF_RTH") && std::string(std::getenv("G2E_Q4E_PF_RTH")) == "0");
    // Keep mlp.gate_sh in BF16 by default for 100% lossless 512-way Top-10 routing (opt-in FP8 via G2E_Q4E_PF_GSHF8=1)
    pf_use_gsh_f8_ = pf_use_q8_ && pf_use_rth_ && fp8_dense_ready_ && has_gsh_f8 &&
                     isa_.count("q4e_sh_act_f8s_bf16_gaudi2") &&
                     (std::getenv("G2E_Q4E_PF_GSHF8") && std::string(std::getenv("G2E_Q4E_PF_GSHF8")) == "1");

    // Rolling 2-half SRAM weight ping-pong buffer:
    //   FP8 B13=7 / B2=14 = 43.75 MiB (nc13: 3->2, nc2: 2->1!) when >= 44.75 MiB SRAM usable,
    //   otherwise 37.5 MiB (B13=6/B2=12 FP8 or B13=3/B2=6 BF16).
    const bool use_sram = !(std::getenv("G2E_Q4E_PF_SRAM") && std::string(std::getenv("G2E_Q4E_PF_SRAM")) == "0");
    const bool allow_b7 = !(std::getenv("G2E_Q4E_PF_B13") && std::string(std::getenv("G2E_Q4E_PF_B13")) == "6");
    const uint64_t half_7 = 7ull * (kPfW13ExpBytes / 2ull);  // 22,937,600 B (21.875 MiB == 14 * w2_fp8)
    const bool use_b7 = pf_fp8_ && use_sram && allow_b7 && (rt_->sram_usable() >= 2ull * half_7 + (1ull << 20));
    pf_b13_ = use_b7 ? 7u : (pf_fp8_ ? 6u : kPfB13);
    pf_b2_  = use_b7 ? 14u : (pf_fp8_ ? 12u : kPfB2);
    const uint64_t sram_half_bytes = use_b7 ? half_7 : kPfSramHalfBytes;
    if (pf_fp8_) {
        for (const char* k : kPfF8Kernels) {
            if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
        }
        if (pf_f8b_) {
            isa_["q4e_pf_swiglu_g_f8b_gaudi2"]   = rt_->load_tpc_elf(tpc_dir + "/q4e_pf_swiglu_g_f8b_gaudi2.o");
            isa_["q4e_pf_combine_hc_f8b_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_pf_combine_hc_f8b_gaudi2.o");
            const bool want_cbn = !(std::getenv("G2E_Q4E_PF_CB_NORM") && std::string(std::getenv("G2E_Q4E_PF_CB_NORM")) == "0");
            if (want_cbn && std::filesystem::exists(tpc_dir + "/q4e_pf_combine_hc_norm_f8b_gaudi2.o")) {
                isa_["q4e_pf_combine_hc_norm_f8b_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_pf_combine_hc_norm_f8b_gaudi2.o");
                pf_fuse_cb_norm_ = true;
            }
        }
        const char* const* bgt_n = pf_f8b_ ? kBgtF8bNames : kBgtF8Names;
        const char* const* bdt_n = pf_f8b_ ? kBdtF8bNames : kBdtF8Names;
        for (int i = 0; i < 7; ++i) {
            if (!mme_.count(bgt_n[i])) mme_[bgt_n[i]] = MmeTemplate::load_dir(mme_dir + "/" + bgt_n[i]);
            if (!mme_.count(bdt_n[i])) mme_[bdt_n[i]] = MmeTemplate::load_dir(mme_dir + "/" + bdt_n[i]);
            pf_bgt_[i] = &mme_.at(bgt_n[i]);
            pf_bdt_[i] = &mme_.at(bdt_n[i]);
        }
    } else {
        for (int i = 0; i < 7; ++i) {
            pf_bgt_[i] = &mme_.at(kBgtNames[i]);
            pf_bdt_[i] = &mme_.at(kBdtNames[i]);
        }
    }

    const uint64_t total_pp = 2ull * sram_half_bytes;
    if (use_sram && rt_->sram_usable() >= total_pp + 256ull) {
        const uint64_t sbase = al256(rt_->sram_base());
        pf_sram_half_[0] = sbase;
        pf_sram_half_[1] = sbase + sram_half_bytes;
        pf_sram_ = true;
    } else {
        pf_sram_fb_ = DeviceBuffer(m_.dev_, total_pp + 256ull);
        const uint64_t fbase = al256(pf_sram_fb_.address());
        pf_sram_half_[0] = fbase;
        pf_sram_half_[1] = fbase + sram_half_bytes;
        pf_sram_ = false;
    }

    // Small/medium prefill MoE buffers packed into one contiguous HBM DeviceBuffer
    const auto& c = m_.cfg_;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t F = c.moe_inter, E = c.experts, J = c.topk;
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256(at + std::max<uint64_t>(bytes, 256ull));
        return o;
    };
    pf_.hn         = take(uint64_t(kPfMaxT) * HC_H * 2);
    pf_.hc_d0      = take(uint64_t(kPfMaxT) * R * 2);
    pf_.hc_d1      = take(uint64_t(kPfMaxT) * R * 2);
    pf_.hc_u       = take(uint64_t(kPfMaxT) * HC_H * 2);
    pf_.x_in       = take(uint64_t(kPfMaxT) * H * 2);
    pf_.x_f8       = take(uint64_t(kPfMaxT) * H);
    pf_.x_sc       = take(uint64_t(kPfMaxT) * 64 * 4);
    pf_.inj_raw    = take(uint64_t(kPfMaxT) * c.hc_count * 2);
    pf_.mlp_gsh    = take(uint64_t(kPfMaxT) * (E + 2 * F) * 2);
    pf_.mlp_shg    = take(uint64_t(kPfMaxT) * 2);
    pf_.mlp_sh_act = take(uint64_t(kPfMaxT) * F * 2);
    pf_.mlp_sh_dn  = take(uint64_t(kPfMaxT) * H * 2);
    pf_.mlp_idx    = take(uint64_t(kPfMaxT) * J * 4);
    pf_.mlp_rw     = take(uint64_t(kPfMaxT) * J * 4);
    pf_.hist       = take(E * 24 * 4);
    pf_.cnt        = take(E * 4);
    pf_.exp_base   = take((E + 1) * 4);
    pf_.off        = take(E * 24 * 4);
    pf_.slot_row   = take(uint64_t(kPfMaxT) * 64 * 4);       // 256B-aligned per token -> ZERO 24-TPC L0D cache-line races!
    pf_.row_exp    = take(uint64_t(kPfFlatRows) * 4);
    pf_.xq_scale   = take(uint64_t(kPfFlatRows) * 4);        // Compact {1, R_flat} (verified 0 races in HBM!)
    pf_.aq_scale   = take(uint64_t(kPfFlatRows) * 4);        // Compact {1, R_flat} (64-row aligned TPC stride!)
    pf_.e13        = take(kPfE13Count * 4);
    pf_.e2         = take(kPfE2Count * 4);
    pf_.ctrl       = take(256);

    pf_small_hbm_ = DeviceBuffer(m_.dev_, at);
    const uint64_t sb = pf_small_hbm_.address();
    for (uint64_t* f : {
             &pf_.hn, &pf_.hc_d0, &pf_.hc_d1, &pf_.hc_u, &pf_.x_in, &pf_.x_f8, &pf_.x_sc, &pf_.inj_raw,
             &pf_.mlp_gsh, &pf_.mlp_shg, &pf_.mlp_sh_act, &pf_.mlp_sh_dn,
             &pf_.mlp_idx, &pf_.mlp_rw,
             &pf_.hist, &pf_.cnt, &pf_.exp_base, &pf_.off, &pf_.slot_row, &pf_.row_exp,
             &pf_.xq_scale, &pf_.aq_scale,
             &pf_.e13, &pf_.e2, &pf_.ctrl}) {
        *f += sb;
    }

    // Place hot 256B-aligned combine metadata into free on-chip SRAM tail without ever exceeding sram_usable()!
    if (pf_sram_) {
        uint64_t sm = al256(pf_sram_half_[1] + sram_half_bytes);
        const uint64_t sm_end = rt_->sram_base() + rt_->sram_usable();
        auto try_sm = [&](uint64_t& ptr, uint64_t bytes) {
            const uint64_t need = al256(std::max<uint64_t>(bytes, 256ull));
            if (sm + need <= sm_end) {
                ptr = sm;
                sm += need;
            }
        };
        try_sm(pf_.aq_scale, uint64_t(kPfFlatRows) * 4);
        try_sm(pf_.xq_scale, uint64_t(kPfFlatRows) * 4);
        try_sm(pf_.mlp_shg,  uint64_t(kPfMaxT) * 2);
        try_sm(pf_.inj_raw,  uint64_t(kPfMaxT) * c.hc_count * 2);
        try_sm(pf_.slot_row, uint64_t(kPfMaxT) * 64 * 4);
    }

    // Large flat activation buffers (FP8 halves xq & aq; f8b halves gu/y_flat)
    const uint64_t act_eb = pf_fp8_ ? 1ull : 2ull;
    const uint64_t out_eb = pf_f8b_ ? 2ull : 4ull;
    pf_xq_   = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * H * act_eb);
    pf_gu_y_ = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * H * out_eb);
    pf_aq_   = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * F * act_eb);
    if (pf_fuse_cb_norm_) {
        pf_ahc_hn_ = DeviceBuffer(m_.dev_, uint64_t(kPfMaxT) * HC_H * 2ull);
    }

    // Dynamic MME ECB set for all w13 + w2 ping-pong batches!
    pf_dyn_ = std::make_unique<DirectDynMmeSet>(*rt_, kPfDynStages, 512u, 2u << 20);

    // Initialize pf_.ctrl: [0] = 0 (valid_t), [64] = -1 (1-TPC barrier nop sentinel)
    int32_t init_ctrl[64] = {};
    init_ctrl[16] = -1;  // byte offset 64
    rt_->pdma_h2d_sync(init_ctrl, pf_.ctrl, sizeof(init_ctrl));
    pf_last_vt_ = 0;

    pf_ready_ = true;
    std::fprintf(stderr, "[q4e_dprefill] ready (Rolling-%s %.2f MiB ping-pong, MoE=%s [B13=%u,B2=%u,S=%u,q8=%d,rth=%d,gshF8=%d,cbn=%d], buckets=%s, flat_rows=%u, HBM=%.1f MiB)\n",
                 pf_sram_ ? "SRAM" : "HBM", double(total_pp) / double(1u << 20),
                 pf_f8b_ ? "FP8-MME-BF16out" : (pf_fp8_ ? "FP8-MME" : "BF16-MME"),
                 pf_b13_, pf_b2_, kPfStepsPerChunk, int(pf_use_q8_), int(pf_use_rth_), int(pf_use_gsh_f8_), int(pf_fuse_cb_norm_),
                 has_2048 ? "128/512/1024/2048/4096/8192" : "128/512/1024", kPfFlatRows,
                 double(at + pf_xq_.size() + pf_gu_y_.size() + pf_aq_.size() + pf_ahc_hn_.size()) / double(1u << 20));
}

DirectPlan& Qwen4ExpDirect::get_pf_plan_a1(uint32_t L, uint32_t bi, uint64_t h_mid, bool hn_ready) {
    const auto key = std::make_tuple(L, bi, hn_ready);
    if (auto it = pf_plan_a1_.find(key); it != pf_plan_a1_.end()) {
        auto& c = it->second;
        if (!hn_ready && c.h_mid != h_mid) {
            c.plan->patch_addr(0, h_mid);
            c.h_mid = h_mid;
        }
        return *c.plan;
    }
    const uint32_t T = kPfBuckets[bi];
    const uint32_t mT = std::min<uint32_t>(T, 2048u);
    const uint32_t nh = T / mT;  // 1 for T<=2048, 2 for T=4096 (reuses *_2048 MME templates!)
    const std::string ts = std::to_string(mT);
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t F = c.moe_inter, E = c.experts, J = c.topk;
    const uint64_t arena = m_.w_.arena().address();
    auto WL = [&](const char* part) { return arena + m_.w_.at(LwPf(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;

    // 1. mhc.norm (skipped when fused into preceding GDN/QSA custom_q4e_hc_inject_norm_bf16_gaudi2 -> pf_.hn!)
    int s_hn = -1;
    if (!hn_ready) {
        s_hn = nsob++;
        const DirectTpcTensor t[] = {
            ptt(h_mid, bf, {HC_H, T}),
            ptt(WL("mhc.norm"), bf, {HC_H}),
            ptt(pf_.hn, bf, {HC_H, T}),
        };
        const int tags[] = {0, -1, -1};
        P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, psrf(c.eps), {4, T, 1, 1, 1}, 1, 24, -1, 0, s_hn, 0xf, tags);
    }

    // 2. mhc.down MME (1..4 halves of mT) — mhc.inj MME overlaps behind hc_mix_q8 TPC in step 5 for 0.00 ms cost!
    const int s_d0 = nsob++;
    const auto& t_dn = mme_.at("p_hc_down_" + ts);
    for (uint32_t h = 0; h < nh; ++h) {
        P->add_mme(t_dn, pf_.hn + uint64_t(h) * mT * HC_H * 2, WL("mhc.down"), pf_.hc_d0 + uint64_t(h) * mT * R * 2,
                   0, (h == 0 && s_hn >= 0) ? s_hn : -1, (h == 0 && s_hn >= 0) ? 24u : 0u, s_d0);
    }
    const uint32_t d0_cnt = nh * t_dn.signal_count;

    // 3. mhc silu(d0 * 0.25) -> d1
    const int s_d1 = nsob++;
    {
        const DirectTpcTensor t[] = {ptt(pf_.hc_d0, bf, {R, T}), ptt(pf_.hc_d1, bf, {R, T})};
        P->add_tpc_grid(isa_.at("q4e_hc_silu_qtr_bf16_gaudi2"), t, {}, {3, T, 1, 1, 1}, 1, 24, s_d0, d0_cnt, s_d1);
    }

    // 4. mhc.up
    const int s_u = nsob++;
    const auto& t_up = mme_.at("p_hc_up_" + ts);
    for (uint32_t h = 0; h < nh; ++h) {
        P->add_mme(t_up, pf_.hc_d1 + uint64_t(h) * mT * R * 2, WL("mhc.up"), pf_.hc_u + uint64_t(h) * mT * HC_H * 2,
                   0, h == 0 ? s_d1 : -1, h == 0 ? 24u : 0u, s_u);
    }

    // 5. mhc mix -> x_in (+ fused x_f8 + x_sc when pf_use_q8_!) OVERLAPPED with mhc.inj MME on idle MMEs (0.00 ms!)
    const int s_xm = nsob++;
    if (pf_use_q8_) {
        const int32_t wbf = 1;
        const DirectTpcTensor t[] = {
            ptt(pf_.hn, bf, {HC_H, T}), ptt(pf_.hc_u, bf, {HC_H, T}),
            ptt(pf_.x_in, bf, {H, T}), ptt(pf_.x_f8, DType::F8, {H, T}), ptt(pf_.x_sc, f32, {64, T}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), t, psrf(wbf), {T, 1, 1, 1, 1}, 0, 24, s_u, nh * t_up.signal_count, s_xm);
    } else {
        const DirectTpcTensor t[] = {
            ptt(pf_.hn, bf, {HC_H, T}), ptt(pf_.hc_u, bf, {HC_H, T}), ptt(pf_.x_in, bf, {H, T}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_mix_bf16_gaudi2"), t, {}, {H / 128, T, 1, 1, 1}, 1, 24, s_u, nh * t_up.signal_count, s_xm);
    }
    const auto& t_inj = mme_.at("p_hc_inj_" + ts);
    for (uint32_t h = 0; h < nh; ++h) {
        P->add_mme(t_inj, pf_.hn + uint64_t(h) * mT * HC_H * 2, WL("mhc.inj"), pf_.inj_raw + uint64_t(h) * mT * c.hc_count * 2,
                   0, h == 0 ? s_u : -1, h == 0 ? nh * t_up.signal_count : 0u, s_xm);
    }
    const uint32_t xm_cnt = 24u + nh * t_inj.signal_count;

    // 6. mlp.gate_sh MME (FP8 when pf_use_gsh_f8_!) + mlp.sh_gate TPC overlapped on 24 TPCs
    const int s_gsh = nsob++;
    const bool use_gsh_f8 = pf_use_gsh_f8_ && mme_.count("p_mlp_gsh_" + ts + "_f8");
    uint32_t gsh_mme_sigs = 0;
    if (use_gsh_f8) {
        const auto& t_gsh = mme_.at("p_mlp_gsh_" + ts + "_f8");
        const uint64_t w_gsh_q = fp8_q_addr(LwPf(L, "mlp.gate_sh"));
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_gsh, pf_.x_f8 + uint64_t(h) * mT * H, w_gsh_q,
                       pf_.mlp_gsh + uint64_t(h) * mT * (E + 2 * F) * 2, 0, h == 0 ? s_xm : -1, h == 0 ? xm_cnt : 0u, s_gsh);
        }
        gsh_mme_sigs = nh * t_gsh.signal_count;
    } else {
        const auto& t_gsh = mme_.at("p_mlp_gsh_" + ts);
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_gsh, pf_.x_in + uint64_t(h) * mT * H * 2, WL("mlp.gate_sh"),
                       pf_.mlp_gsh + uint64_t(h) * mT * (E + 2 * F) * 2, 0, h == 0 ? s_xm : -1, h == 0 ? xm_cnt : 0u, s_gsh);
        }
        gsh_mme_sigs = nh * t_gsh.signal_count;
    }
    const uint32_t shg_blks = (T + 127u) / 128u;
    const uint32_t shg_tpcs = std::min<uint32_t>(24u, shg_blks);
    {
        const DirectTpcTensor t[] = {
            ptt(pf_.x_in, bf, {H, T}), ptt(WL("mlp.sh_gate"), bf, {H, 1}), ptt(pf_.mlp_shg, bf, {T}),
        };
        P->add_tpc_grid(isa_.at("q4e_mlp_shg_bf16_gaudi2"), t, {}, {shg_blks, 1, 1, 1, 1}, 0, shg_tpcs, s_xm, xm_cnt, s_gsh);
    }
    const uint32_t gsh_cnt = gsh_mme_sigs + shg_tpcs;

    // 7. Routing + histogram -> cnt[512] + off[512, 24]
    const int s_hi = nsob++;
    if (pf_use_rth_) {
        const int32_t f8s = use_gsh_f8 ? 1 : 0;
        const DirectTpcTensor t[] = {
            ptt(pf_.mlp_gsh, bf, {E + 2 * F, T}),
            ptt(use_gsh_f8 ? fp8_sint_addr(LwPf(L, "mlp.gate_sh")) : pf_.x_sc, f32, {E + 2 * F}),
            ptt(pf_.x_sc, f32, {64, T}),
            ptt(pf_.ctrl, i32, {1}),
            ptt(pf_.mlp_idx, i32, {J, T}),
            ptt(pf_.mlp_rw, f32, {J, T}),
            ptt(pf_.hist, i32, {E, 24}),
        };
        P->add_tpc_grid(isa_.at("q4e_route512_hist_gaudi2"), t, psrf(f8s), {24, 1, 1, 1, 1}, 0, 24, s_gsh, gsh_cnt, s_hi);
    } else {
        const int s_rt = nsob++;
        {
            const DirectTpcTensor t[] = {
                ptt(pf_.mlp_gsh, bf, {E + 2 * F, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.mlp_rw, f32, {J, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, s_gsh, gsh_cnt, s_rt);
        }
        {
            const DirectTpcTensor t[] = {
                ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.ctrl, i32, {1}), ptt(pf_.hist, i32, {E, 24}),
            };
            P->add_tpc_grid(isa_.at("q4e_pf_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rt, 24, s_hi);
        }
    }
    {
        const DirectTpcTensor t[] = {
            ptt(pf_.hist, i32, {E, 24}), ptt(pf_.cnt, i32, {E}), ptt(pf_.off, i32, {E, 24}),
        };
        P->add_tpc_grid(isa_.at("q4e_pf_rplan_vec_gaudi2"), t, {}, {E / 64, 1, 1, 1, 1}, 0, 8, s_hi, 24, -1);
    }

    P->prepare();
    auto& ref = *P;
    pf_plan_a1_[key] = {std::move(P), h_mid, 0, 0};
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_pf_plan_a2(uint32_t L, uint32_t bi) {
    const uint32_t T = kPfBuckets[bi];
    const uint32_t mT = std::min<uint32_t>(T, 2048u);
    const std::string ts = std::to_string(mT);
    const uint64_t arena = m_.w_.arena().address();
    auto WL = [&](const char* part) { return arena + m_.w_.at(LwPf(L, part)).offset; };
    const bool use_gsh_f8 = pf_use_gsh_f8_ && mme_.count("p_mlp_gsh_" + ts + "_f8");

    auto it = pf_plan_a2_.find(bi);
    if (it == pf_plan_a2_.end()) {
        const uint32_t nh = T / mT;
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts, J = c.topk;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

        auto P = std::make_unique<DirectPlan>(*rt_);
        int nsob = 0;

        const int s_sha = nsob++;
        if (use_gsh_f8) {
            const DirectTpcTensor t[] = {
                ptt(pf_.mlp_gsh, bf, {E + 2 * F, T}),
                ptt(fp8_sint_addr(LwPf(L, "mlp.gate_sh")), f32, {E + 2 * F}),
                ptt(pf_.x_sc, f32, {64, T}),
                ptt(pf_.mlp_sh_act, bf, {F, T}),
            };
            const int tags[] = {-1, 1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_sh_act_f8s_bf16_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, -1, 0, s_sha, 0xf, tags);
        } else {
            const DirectTpcTensor t[] = {ptt(pf_.mlp_gsh, bf, {E + 2 * F, T}), ptt(pf_.mlp_sh_act, bf, {F, T})};
            P->add_tpc_grid(isa_.at("q4e_sh_act_bf16_gaudi2"), t, {}, {F / 128, T, 1, 1, 1}, 1, 24, -1, 0, s_sha);
        }
        const auto& t_shdn = mme_.at("p_mlp_shdn_" + ts);
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_shdn, pf_.mlp_sh_act + uint64_t(h) * mT * F * 2, WL("mlp.sh_dn"),
                       pf_.mlp_sh_dn + uint64_t(h) * mT * H * 2, 0, h == 0 ? s_sha : -1, h == 0 ? 24u : 0u, -1,
                       {-1, 0, -1, -1});
        }

        const int s_rp = nsob++;
        {
            const DirectTpcTensor t[] = {ptt(pf_.cnt, i32, {E}), ptt(pf_.exp_base, i32, {E + 1})};
            P->add_tpc_grid(isa_.at("q4e_pf_rplan_base_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, s_rp);
        }
        if (pf_use_q8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_f8, DType::F8, {H, T}), ptt(pf_.x_sc, f32, {64, T}),
                ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}),
                ptt(pf_xq_.address(), DType::F8, {H, kPfFlatRows}),
                ptt(pf_.xq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_pf_gather_f8_copy_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rp, 1, -1);
        } else if (pf_fp8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_in, bf, {H, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}),
                ptt(pf_xq_.address(), DType::F8, {H, kPfFlatRows}),
                ptt(pf_.xq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_pf_gather_f8_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rp, 1, -1);
        } else {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_in, bf, {H, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}), ptt(pf_xq_.address(), bf, {H, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_pf_gather_bf16_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rp, 1, -1);
        }

        P->prepare();
        it = pf_plan_a2_.emplace(bi, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, WL("mlp.sh_dn"));
    if (use_gsh_f8) ref.patch_addr(1, fp8_sint_addr(LwPf(L, "mlp.gate_sh")));
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_pf_w13_chunk(uint32_t L, uint32_t ci) {
    const uint64_t arena = m_.w_.arena().address();
    const uint64_t wL = arena + m_.w_.at(LwPf(L, "w13.wq")).offset;
    const uint64_t bL = arena + m_.w_.at(LwPf(L, "w13.bs")).offset;
    auto it = pf_w13_chunks_.find(ci);
    if (it == pf_w13_chunks_.end()) {
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;
        const auto odt = pf_fp8_ ? DType::F8 : DType::BF16;
        const auto u8 = DType::U8, f8 = DType::F8, i32 = DType::I32;
        const uint64_t deq_isa = isa_.at(pf_fp8_ ? "q4e_pf_deq_sram_f8_gaudi2" : "q4e_pf_deq_sram_gaudi2");
        const uint32_t B13 = pf_b13_;
        const int32_t ks = pf_fp8_ ? 0 : 8;  // ks=0 -> flat-24 zero-overhead ex32 loop (perfect balance for B13=7 or 6!)
        const uint32_t g13 = pf_fp8_ ? 24u : (5u * uint32_t(ks) * B13);
        const uint32_t max_b13 = (E + B13 - 1u) / B13;
        const uint32_t max_steps = std::min<uint32_t>(kPfStepsPerChunk, max_b13 - ci * kPfStepsPerChunk);
        const int tags[] = {0, 1, -1, -1};

        auto P = std::make_unique<DirectPlan>(*rt_);
        for (uint32_t s = 0; s < max_steps; ++s) {
            const uint32_t gb = ci * kPfStepsPerChunk + s;
            const uint64_t e_addr = pf_.e13 + uint64_t(gb) * B13 * 4;
            const uint64_t sram_dst = pf_sram_half_[s & 1u];
            const int sig_mme = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;

            P->set_opt_id(int(s));
            int wait_sob = -1;
            if (s >= 2) {
                P->set_next_dyn_wait(int(s - 2));
                wait_sob = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;
            }
            if (s == 0) {
                const DirectTpcTensor t[] = {
                    ptt(wL, u8, {2 * F, H / 2, E}),
                    ptt(bL, f8, {2 * F, H / 16, E}),
                    ptt(e_addr, i32, {B13}),
                    ptt(sram_dst, odt, {2 * F, H, B13}),
                };
                P->add_tpc_grid(deq_isa, t, psrf(ks), {g13, 1, 1, 1, 1},
                                0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0xf, tags);
            } else {
                const std::pair<uint32_t, uint64_t> delta[] = {{2u, e_addr}, {3u, sram_dst}};
                P->add_tpc_grid_delta(delta, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s));
            }
            P->set_opt_id(-1);
            P->add_dyn_mme(pf_dyn_.get(), gb, kPfSobDeqBase + int(s), sig_mme);
        }

        // 1-TPC barrier nops waiting on all even & odd MME stages of this chunk before advancing run_chain()
        const DirectTpcTensor nop_t[] = {
            ptt(wL, u8, {2 * F, H / 2, E}),
            ptt(bL, f8, {2 * F, H / 16, E}),
            ptt(pf_.ctrl + 64, i32, {1}),
            ptt(pf_sram_half_[0], odt, {2 * F, H, 1}),
        };
        const int32_t ks1 = 1;
        P->set_opt_id(int(kPfStepsPerChunk));
        P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
        P->add_tpc_grid(deq_isa, nop_t, psrf(ks1), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xf, tags);
        P->set_opt_id(int(kPfStepsPerChunk + 1));
        P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
        P->add_tpc_grid(deq_isa, nop_t, psrf(ks1), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xf, tags);
        P->set_opt_id(-1);

        P->prepare();
        it = pf_w13_chunks_.emplace(ci, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, wL);
    ref.patch_addr(1, bL);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_pf_w2_chunk(uint32_t L, uint32_t ci) {
    const uint64_t arena = m_.w_.arena().address();
    const uint64_t wL = arena + m_.w_.at(LwPf(L, "w2.wq")).offset;
    const uint64_t bL = arena + m_.w_.at(LwPf(L, "w2.bs")).offset;
    auto it = pf_w2_chunks_.find(ci);
    if (it == pf_w2_chunks_.end()) {
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;
        const auto odt = pf_fp8_ ? DType::F8 : DType::BF16;
        const auto u8 = DType::U8, f8 = DType::F8, i32 = DType::I32;
        const uint64_t deq_isa = isa_.at(pf_fp8_ ? "q4e_pf_deq_sram_f8_gaudi2" : "q4e_pf_deq_sram_gaudi2");
        const uint32_t B2 = pf_b2_;
        const int32_t ks = pf_fp8_ ? 0 : 4;  // ks=0 -> flat-24 zero-overhead ex32 loop (perfect balance for B2=14 or 12!)
        const uint32_t g2 = pf_fp8_ ? 24u : (10u * uint32_t(ks) * B2);
        const uint32_t max_b2 = (E + B2 - 1u) / B2;
        const uint32_t max_steps = std::min<uint32_t>(kPfStepsPerChunk, max_b2 - ci * kPfStepsPerChunk);
        const int tags[] = {0, 1, -1, -1};

        auto P = std::make_unique<DirectPlan>(*rt_);
        for (uint32_t s = 0; s < max_steps; ++s) {
            const uint32_t gb = ci * kPfStepsPerChunk + s;
            const uint64_t e_addr = pf_.e2 + uint64_t(gb) * B2 * 4;
            const uint64_t sram_dst = pf_sram_half_[s & 1u];
            const int sig_mme = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;

            P->set_opt_id(int(s));
            int wait_sob = -1;
            if (s >= 2) {
                P->set_next_dyn_wait(int(s - 2));
                wait_sob = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;
            }
            if (s == 0) {
                const DirectTpcTensor t[] = {
                    ptt(wL, u8, {H, F / 2, E}),
                    ptt(bL, f8, {H, F / 16, E}),
                    ptt(e_addr, i32, {B2}),
                    ptt(sram_dst, odt, {H, F, B2}),
                };
                P->add_tpc_grid(deq_isa, t, psrf(ks), {g2, 1, 1, 1, 1},
                                0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0xf, tags);
            } else {
                const std::pair<uint32_t, uint64_t> delta[] = {{2u, e_addr}, {3u, sram_dst}};
                P->add_tpc_grid_delta(delta, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s));
            }
            P->set_opt_id(-1);
            P->add_dyn_mme(pf_dyn_.get(), kPfDynBaseW2 + gb, kPfSobDeqBase + int(s), sig_mme);
        }

        const DirectTpcTensor nop_t[] = {
            ptt(wL, u8, {H, F / 2, E}),
            ptt(bL, f8, {H, F / 16, E}),
            ptt(pf_.ctrl + 64, i32, {1}),
            ptt(pf_sram_half_[0], odt, {H, F, 1}),
        };
        const int32_t ks1 = 1;
        P->set_opt_id(int(kPfStepsPerChunk));
        P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
        P->add_tpc_grid(deq_isa, nop_t, psrf(ks1), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xf, tags);
        P->set_opt_id(int(kPfStepsPerChunk + 1));
        P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
        P->add_tpc_grid(deq_isa, nop_t, psrf(ks1), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xf, tags);
        P->set_opt_id(-1);

        P->prepare();
        it = pf_w2_chunks_.emplace(ci, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, wL);
    ref.patch_addr(1, bL);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_pf_swiglu_plan(uint32_t L) {
    const uint64_t gL = m_.w_.arena().address() + m_.w_.at(LwPf(L, "w13.g")).offset;
    if (!pf_swiglu_plan_) {
        const auto& c = m_.cfg_;
        const uint32_t F = c.moe_inter, E = c.experts;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

        auto P = std::make_unique<DirectPlan>(*rt_);
        if (pf_fp8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_gu_y_.address(), pf_f8b_ ? bf : f32, {2 * F, kPfFlatRows}),
                ptt(pf_.cnt, i32, {E}),
                ptt(gL, f32, {2, E}),
                ptt(pf_.exp_base, i32, {E + 1}),
                ptt(pf_.xq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_aq_.address(), DType::F8, {F, kPfFlatRows}),
                ptt(pf_.aq_scale, f32, {1, kPfFlatRows}),
            };
            const int tags[] = {-1, -1, 0, -1, -1, -1, -1};
            P->add_tpc_grid(isa_.at(pf_f8b_ ? "q4e_pf_swiglu_g_f8b_gaudi2" : "q4e_pf_swiglu_g_f8_gaudi2"),
                            t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xf, tags);
        } else {
            const DirectTpcTensor t[] = {
                ptt(pf_gu_y_.address(), f32, {2 * F, kPfFlatRows}),
                ptt(pf_.cnt, i32, {E}),
                ptt(gL, f32, {2, E}),
                ptt(pf_.exp_base, i32, {E + 1}),
                ptt(pf_aq_.address(), bf, {F, kPfFlatRows}),
            };
            const int tags[] = {-1, -1, 0, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_pf_swiglu_g_bf16_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xf, tags);
        }
        P->prepare();
        pf_swiglu_plan_ = std::move(P);
    }
    pf_swiglu_plan_->patch_addr(0, gL);
    return *pf_swiglu_plan_;
}

DirectPlan& Qwen4ExpDirect::get_pf_combine_plan(uint32_t L, uint32_t bi, uint64_t h_mid, uint64_t h_out, uint32_t valid_t,
                                                bool emit_next_ahc_hn) {
    const bool do_norm = emit_next_ahc_hn && pf_fuse_cb_norm_ && (L + 1u < m_.cfg_.layers);
    const uint64_t arena = m_.w_.arena().address();
    const uint64_t gL = arena + m_.w_.at(LwPf(L, "w2.g")).offset;
    const uint64_t next_nw = do_norm ? (arena + m_.w_.at(LwPf(L + 1u, "ahc.norm")).offset) : 0ull;
    const auto key = std::make_pair(bi, do_norm);
    auto it = pf_combine_plan_.find(key);
    if (it == pf_combine_plan_.end()) {
        const uint32_t T = kPfBuckets[bi];
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), E = c.experts, J = c.topk;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

        auto P = std::make_unique<DirectPlan>(*rt_);
        const int srf_tags[] = {0};
        const int32_t vt = int32_t(valid_t);
        if (do_norm) {
            const DirectTpcTensor t[] = {
                ptt(pf_gu_y_.address(), bf, {H, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
                ptt(pf_.mlp_idx, i32, {J, T}),
                ptt(pf_.mlp_rw, f32, {J, T}),
                ptt(gL, f32, {E}),
                ptt(pf_.aq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_.mlp_sh_dn, bf, {H, T}),
                ptt(pf_.mlp_shg, bf, {1, T}),
                ptt(h_mid, bf, {HC_H, T}),
                ptt(pf_.inj_raw, bf, {c.hc_count, T}),
                ptt(next_nw, bf, {HC_H}),
                ptt(h_out, bf, {HC_H, T}),
                ptt(pf_ahc_hn_.address(), bf, {HC_H, T}),
            };
            const int tags[] = {-1, -1, -1, -1, 2, -1, -1, -1, 0, -1, 3, 1, -1};
            const int srf_tags2[] = {0, -1};
            struct { int32_t vt; float eps; } prm{vt, c.eps};
            P->add_tpc_grid(isa_.at("q4e_pf_combine_hc_norm_f8b_gaudi2"),
                            t, psrf(prm), {24, 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xf, tags, 0, srf_tags2);
        } else if (pf_fp8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_gu_y_.address(), pf_f8b_ ? bf : f32, {H, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
                ptt(pf_.mlp_idx, i32, {J, T}),
                ptt(pf_.mlp_rw, f32, {J, T}),
                ptt(gL, f32, {E}),
                ptt(pf_.aq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_.mlp_sh_dn, bf, {H, T}),
                ptt(pf_.mlp_shg, bf, {1, T}),
                ptt(h_mid, bf, {HC_H, T}),
                ptt(pf_.inj_raw, bf, {c.hc_count, T}),
                ptt(h_out, bf, {HC_H, T}),
            };
            const int tags[] = {-1, -1, -1, -1, 2, -1, -1, -1, 0, -1, 1};
            P->add_tpc_grid(isa_.at(pf_f8b_ ? "q4e_pf_combine_hc_f8b_gaudi2" : "q4e_pf_combine_hc_f8_gaudi2"),
                            t, psrf(vt), {24, 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xf, tags, 0, srf_tags);
        } else {
            const DirectTpcTensor t[] = {
                ptt(pf_gu_y_.address(), f32, {H, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
                ptt(pf_.mlp_idx, i32, {J, T}),
                ptt(pf_.mlp_rw, f32, {J, T}),
                ptt(gL, f32, {E}),
                ptt(pf_.mlp_sh_dn, bf, {H, T}),
                ptt(pf_.mlp_shg, bf, {1, T}),
                ptt(h_mid, bf, {HC_H, T}),
                ptt(pf_.inj_raw, bf, {c.hc_count, T}),
                ptt(h_out, bf, {HC_H, T}),
            };
            const int tags[] = {-1, -1, -1, -1, 2, -1, -1, 0, -1, 1};
            P->add_tpc_grid(isa_.at("q4e_pf_combine_hc_bf16_gaudi2"), t, psrf(vt), {24, 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xf, tags, 0, srf_tags);
        }
        P->prepare();
        it = pf_combine_plan_.emplace(key, PfCachedPlan{std::move(P), h_mid, h_out, valid_t}).first;
    }
    auto& cp = it->second;
    if (cp.h_mid != h_mid)     { cp.plan->patch_addr(0, h_mid); cp.h_mid = h_mid; }
    if (cp.h_out != h_out)     { cp.plan->patch_addr(1, h_out); cp.h_out = h_out; }
    if (cp.valid_t != valid_t) { cp.plan->patch_srf(0, valid_t); cp.valid_t = valid_t; }
    cp.plan->patch_addr(2, gL);
    if (do_norm) cp.plan->patch_addr(3, next_nw);
    return *cp.plan;
}

void Qwen4ExpDirect::prefill_moe_layer(uint32_t L, uint32_t T, uint32_t valid_t, uint64_t h_mid, uint64_t h_out,
                                       bool hn_ready, bool emit_next_ahc_hn) {
    if (!pf_ready_) throw std::logic_error("q4e_dprefill: prefill_moe_layer called when not ready");
    const uint32_t bi = bucket_index(T);
    if (valid_t == 0 || valid_t > T) valid_t = T;
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;

    // Keep only the active prefill T-bucket cached in hbm_shared (~15 MiB instead of ~85 MiB across 6 buckets!)
    if (pf_cached_bi_ != bi) {
        if (!pf_plan_a1_.empty() || !pf_plan_a2_.empty() || !pf_combine_plan_.empty()) {
            pf_plan_a1_.clear();
            pf_plan_a2_.clear();
            pf_combine_plan_.clear();
        }
        pf_cached_bi_ = bi;
    }

    if (valid_t != pf_last_vt_) {
        const int32_t vt_i = int32_t(valid_t);
        rt_->pdma_h2d_sync(&vt_i, pf_.ctrl, 4);
        pf_last_vt_ = valid_t;
    }

    // ---- Stage 1: Plan A1 (through pf_rplan_vec -> cnt[512] ready!) ----
    DirectPlan& pa1 = get_pf_plan_a1(L, bi, h_mid, hn_ready);
    DirectPlan& pa2 = get_pf_plan_a2(L, bi);
    pa1.run();

    // ---- Stage 2: Download cnt[512] (2 KiB), launch Plan A2 ASYNC, and pack DirectDynMmeSet 100% OVERLAPPED! ----
    const auto th0 = std::chrono::steady_clock::now();
    rt_->pdma_d2h_sync(pf_.cnt, pf_host_cnt_.data(), E * sizeof(int32_t));
    const auto th_d2h = std::chrono::steady_clock::now();

    std::array<uint32_t, 512> exp_base{};
    std::array<int32_t, 512> active_raw{};
    uint32_t n_act = 0;
    uint32_t r_tot = 0;
    std::array<uint32_t, 11> bcnt{};
    for (uint32_t e = 0; e < E; ++e) {
        exp_base[e] = r_tot;
        const uint32_t cnt = uint32_t(pf_host_cnt_[e]);
        if (cnt > 0) {
            active_raw[n_act++] = int32_t(e);
            ++bcnt[pf_tile_bucket(cnt)];
            r_tot += pf_alloc_rows(cnt);
        }
    }
    if (r_tot > kPfFlatRows) {
        throw std::runtime_error("q4e_dprefill: flat rows overflow (" + std::to_string(r_tot) +
                                 " > " + std::to_string(kPfFlatRows) + ")");
    }
    DirectPlan& cb = get_pf_combine_plan(L, bi, h_mid, h_out, valid_t, emit_next_ahc_hn);
    if (n_act == 0) {
        pa2.run();
        cb.run();
        return;
    }

    const uint32_t B13 = pf_b13_;
    const uint32_t B2  = pf_b2_;
    const uint64_t w13_exp_bytes = pf_fp8_ ? (kPfW13ExpBytes / 2ull) : kPfW13ExpBytes;
    const uint64_t w2_exp_bytes  = pf_fp8_ ? (kPfW2ExpBytes / 2ull)  : kPfW2ExpBytes;
    const uint64_t act_eb        = pf_fp8_ ? 1ull : 2ull;
    const uint64_t out_eb        = pf_f8b_ ? 2ull : 4ull;
    const uint32_t n_b13 = (n_act + B13 - 1u) / B13;
    const uint32_t n_b2  = (n_act + B2  - 1u) / B2;
    const uint32_t nc13  = (n_b13 + kPfStepsPerChunk - 1u) / kPfStepsPerChunk;
    const uint32_t nc2   = (n_b2  + kPfStepsPerChunk - 1u) / kPfStepsPerChunk;

    // Materialize any lazy per-layer chunks BEFORE submit_chain(pa2) so prepare() never overlaps SCAL!
    std::vector<DirectPlan*> w13_ptrs(nc13), w2_ptrs(nc2);
    for (uint32_t ci = 0; ci < nc13; ++ci) w13_ptrs[ci] = &get_pf_w13_chunk(L, ci);
    DirectPlan& sw = get_pf_swiglu_plan(L);
    for (uint32_t ci = 0; ci < nc2; ++ci)  w2_ptrs[ci]  = &get_pf_w2_chunk(L, ci);

    // Kick off Plan A2 (pf_rplan_base + pf_gather_f8 + sh_act + sh_dn) ASYNC on Gaudi2 while CPU packs ECBs!
    DirectPlan* pa2_ptr = &pa2;
    rt_->flush_patches(std::span<DirectPlan* const>(&pa2_ptr, 1));
    const uint32_t pa2_fl = rt_->submit_chain(std::span<DirectPlan* const>(&pa2_ptr, 1));

    // O(512) counting-sort active_e by MME tile class -> 95%+ consecutive identical templates & 3x smaller QMAN ECBs!
    std::array<uint32_t, 11> boff{};
    for (uint32_t b = 1; b < 11; ++b) boff[b] = boff[b - 1] + bcnt[b - 1];
    std::array<int32_t, 512> active_e{};
    for (uint32_t i = 0; i < n_act; ++i) {
        const int32_t e = active_raw[i];
        const uint32_t b = pf_tile_bucket(uint32_t(pf_host_cnt_[uint32_t(e)]));
        active_e[boff[b]++] = e;
    }

    pf_dyn_->reset();
    const uint32_t sob_e_abs = rt_->sob_base() + uint32_t(kPfSobMmeE);
    const uint32_t sob_o_abs = rt_->sob_base() + uint32_t(kPfSobMmeO);
    const uint64_t xq_base   = pf_xq_.address();
    const uint64_t guy_base  = pf_gu_y_.address();
    const uint64_t aq_base   = pf_aq_.address();

    std::vector<DirectMmeJob> jobs;
    jobs.reserve(32);

    std::vector<DirectPlan*> chain;
    chain.reserve(nc13 + 1 + nc2 + 1);
    for (uint32_t ci = 0; ci < nc13; ++ci) {
        const uint32_t b0 = ci * kPfStepsPerChunk;
        const uint32_t m = std::min<uint32_t>(kPfStepsPerChunk, n_b13 - b0);
        DirectPlan& ch = *w13_ptrs[ci];

        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = pf_sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < B13; ++k) {
                const uint32_t idx = gb * B13 + k;
                const int32_t e = (idx < n_act) ? active_e[idx] : -1;
                pf_host_e_lists_[idx] = e;
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * w13_exp_bytes;
                uint32_t row = exp_base[uint32_t(e)];
                emit_pf_tiles(uint32_t(pf_host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = xq_base + uint64_t(row) * H * act_eb;
                    const uint64_t c_addr = guy_base + uint64_t(row) * (2 * F) * out_eb;
                    jobs.push_back({pf_bgt_[pf_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = pf_dyn_->set_stage(gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr;
            else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kPfStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kPfStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kPfStepsPerChunk) | (m >= 2 ? (1ull << (kPfStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    // SwiGLU + w13.g scaling (between w13 and w2)
    chain.push_back(&sw);

    // Build ONLY active w2 chunks (0..nc2-1)
    for (uint32_t ci = 0; ci < nc2; ++ci) {
        const uint32_t b0 = ci * kPfStepsPerChunk;
        const uint32_t m = std::min<uint32_t>(kPfStepsPerChunk, n_b2 - b0);
        DirectPlan& ch = *w2_ptrs[ci];

        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = pf_sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < B2; ++k) {
                const uint32_t idx = gb * B2 + k;
                const int32_t e = (idx < n_act) ? active_e[idx] : -1;
                pf_host_e_lists_[kPfE13Count + idx] = e;
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * w2_exp_bytes;
                uint32_t row = exp_base[uint32_t(e)];
                emit_pf_tiles(uint32_t(pf_host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = aq_base + uint64_t(row) * F * act_eb;
                    const uint64_t c_addr = guy_base + uint64_t(row) * H * out_eb;
                    jobs.push_back({pf_bdt_[pf_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = pf_dyn_->set_stage(kPfDynBaseW2 + gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr;
            else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kPfStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kPfStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kPfStepsPerChunk) | (m >= 2 ? (1ull << (kPfStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    // Final combine + w2.g + shared expert + HC inject
    chain.push_back(&cb);

    // Wait for Plan A2 (gather_f8 + sh_dn) to complete before uploading e_lists & dynamic ECBs
    rt_->wait_chain(pa2_fl);

    // Upload dynamic MME ECBs + contiguous e13|e2 in ONE single 2-xfer SCAL PDMA batch (sigs=1)!
    const auto th_pack = std::chrono::steady_clock::now();
    const uint32_t e_bytes = uint32_t((kPfE13Count + n_b2 * B2) * 4u);
    const std::tuple<const void*, uint64_t, uint32_t> extra_xfers[] = {
        {pf_host_e_lists_.data(), pf_.e13, e_bytes},
    };
    pf_dyn_->upload_with_extra(extra_xfers);
    const auto th1 = std::chrono::steady_clock::now();
    pf_last_d2h_ms_  = std::chrono::duration<double, std::milli>(th_d2h - th0).count();
    pf_last_pack_ms_ = std::chrono::duration<double, std::milli>(th_pack - th_d2h).count();
    pf_last_h2d_ms_  = std::chrono::duration<double, std::milli>(th1 - th_pack).count();
    pf_last_host_ms_ = std::chrono::duration<double, std::milli>(th1 - th0).count();
    pf_last_chain_ms_ = rt_->run_chain(chain) * 1e-3;
}

void Qwen4ExpDirect::profile_prefill_moe(uint32_t T) {
    if (!pf_ready_) return;
    const uint32_t bi = bucket_index(T);
    const uint32_t L = 0;
    const uint64_t h0 = m_.h_buf_[0].address(), h1 = m_.h_buf_[1].address();
    // Warmup 2 calls
    prefill_moe_layer(L, T, T, h0, h1);
    prefill_moe_layer(L, T, T, h0, h1);

    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts, J = c.topk;
    uint32_t n_act = 0, r_tot = 0;
    for (uint32_t e = 0; e < E; ++e) {
        if (pf_host_cnt_[e] > 0) {
            ++n_act;
            r_tot += pf_alloc_rows(uint32_t(pf_host_cnt_[e]));
        }
    }

    const int reps = 5;
    double tot_ms = 0.0, host_ms = 0.0, chain_ms = 0.0, d2h_ms = 0.0, pack_ms = 0.0, h2d_ms = 0.0;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        prefill_moe_layer(L, T, T, h0, h1);
        tot_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        host_ms += pf_last_host_ms_;
        d2h_ms  += pf_last_d2h_ms_;
        pack_ms += pf_last_pack_ms_;
        h2d_ms  += pf_last_h2d_ms_;
        chain_ms += pf_last_chain_ms_;
    }
    const double avg_ms = tot_ms / double(reps);
    host_ms /= double(reps);
    d2h_ms /= double(reps); pack_ms /= double(reps); h2d_ms /= double(reps);
    chain_ms /= double(reps);
    // Isolate Plan A1, Plan A2, SwiGLU, Combine, plus Plan A sub-ops & pure deq rate!
    double pa1_ms = 0.0, pa2_ms = 0.0, sw_ms = 0.0, cb_ms = 0.0;
    DirectPlan& pa1 = get_pf_plan_a1(L, bi, h0);
    DirectPlan& pa2 = get_pf_plan_a2(L, bi);
    DirectPlan& sw = get_pf_swiglu_plan(L);
    DirectPlan& cb = get_pf_combine_plan(L, bi, h0, h1, T);
    for (int r = 0; r < reps; ++r) {
        pa1_ms += pa1.run() * 1e-3;
        pa2_ms += pa2.run() * 1e-3;
        sw_ms  += sw.run() * 1e-3;
        cb_ms  += cb.run() * 1e-3;
    }
    pa1_ms /= double(reps); pa2_ms /= double(reps); sw_ms /= double(reps); cb_ms /= double(reps);

    auto time_one = [&](DirectPlan& p) {
        p.prepare();
        p.run();
        double s = 0.0;
        for (int r = 0; r < reps; ++r) s += p.run() * 1e-3;
        return s / double(reps);
    };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;
    const uint64_t arena = m_.w_.arena().address();
    double rt_ms = 0.0, hi_ms = 0.0, rp_ms = 0.0, ga_ms = 0.0, d13_us = 0.0, d2_us = 0.0;
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {ptt(pf_.mlp_gsh, bf, {E + 2 * F, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.mlp_rw, f32, {J, T})};
        P.add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        rt_ms = time_one(P);
    }
    {
        DirectPlan P(*rt_);
        const DirectTpcTensor t[] = {ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.ctrl, i32, {1}), ptt(pf_.hist, i32, {E, 24})};
        P.add_tpc_grid(isa_.at("q4e_pf_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        hi_ms = time_one(P);
    }
    {
        DirectPlan P(*rt_);
        int nsob = 0;
        const int s_v = nsob++;
        const DirectTpcTensor tv[] = {ptt(pf_.hist, i32, {E, 24}), ptt(pf_.cnt, i32, {E}), ptt(pf_.off, i32, {E, 24})};
        P.add_tpc_grid(isa_.at("q4e_pf_rplan_vec_gaudi2"), tv, {}, {E / 64, 1, 1, 1, 1}, 0, 8, -1, 0, s_v);
        const DirectTpcTensor tb[] = {ptt(pf_.cnt, i32, {E}), ptt(pf_.exp_base, i32, {E + 1})};
        P.add_tpc_grid(isa_.at("q4e_pf_rplan_base_gaudi2"), tb, {}, {1, 1, 1, 1, 1}, 0, 1, s_v, 8, -1);
        rp_ms = time_one(P);
    }
    {
        DirectPlan P(*rt_);
        if (pf_use_q8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_f8, f8, {H, T}), ptt(pf_.x_sc, f32, {64, T}),
                ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}),
                ptt(pf_xq_.address(), f8, {H, kPfFlatRows}),
                ptt(pf_.xq_scale, f32, {1, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
            };
            P.add_tpc_grid(isa_.at("q4e_pf_gather_f8_copy_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        } else if (pf_fp8_) {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_in, bf, {H, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}), ptt(pf_xq_.address(), f8, {H, kPfFlatRows}),
                ptt(pf_.xq_scale, f32, {1, kPfFlatRows}), ptt(pf_.slot_row, i32, {64, T}),
            };
            P.add_tpc_grid(isa_.at("q4e_pf_gather_f8_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        } else {
            const DirectTpcTensor t[] = {
                ptt(pf_.x_in, bf, {H, T}), ptt(pf_.mlp_idx, i32, {J, T}), ptt(pf_.off, i32, {E, 24}),
                ptt(pf_.exp_base, i32, {E + 1}), ptt(pf_.ctrl, i32, {1}), ptt(pf_xq_.address(), bf, {H, kPfFlatRows}),
                ptt(pf_.slot_row, i32, {64, T}),
            };
            P.add_tpc_grid(isa_.at("q4e_pf_gather_bf16_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        }
        ga_ms = time_one(P);
    }
    const auto odt = pf_fp8_ ? f8 : bf;
    const uint64_t deq_isa = isa_.at(pf_fp8_ ? "q4e_pf_deq_sram_f8_gaudi2" : "q4e_pf_deq_sram_gaudi2");
    {
        DirectPlan P(*rt_);
        const int32_t ks = pf_fp8_ ? 0 : 8;
        const uint32_t g13 = pf_fp8_ ? 24u : (5u * uint32_t(ks) * pf_b13_);
        const DirectTpcTensor t[] = {
            ptt(arena + m_.w_.at(LwPf(0, "w13.wq")).offset, u8, {2 * F, H / 2, E}),
            ptt(arena + m_.w_.at(LwPf(0, "w13.bs")).offset, f8, {2 * F, H / 16, E}),
            ptt(pf_.e13, i32, {pf_b13_}),
            ptt(pf_sram_half_[0], odt, {2 * F, H, pf_b13_}),
        };
        P.add_tpc_grid(deq_isa, t, psrf(ks), {g13, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        d13_us = time_one(P) * 1000.0;
    }
    {
        DirectPlan P(*rt_);
        const int32_t ks = pf_fp8_ ? 0 : 4;
        const uint32_t g2 = pf_fp8_ ? 24u : (10u * uint32_t(ks) * pf_b2_);
        const DirectTpcTensor t[] = {
            ptt(arena + m_.w_.at(LwPf(0, "w2.wq")).offset, u8, {H, F / 2, E}),
            ptt(arena + m_.w_.at(LwPf(0, "w2.bs")).offset, f8, {H, F / 16, E}),
            ptt(pf_.e2, i32, {pf_b2_}),
            ptt(pf_sram_half_[0], odt, {H, F, pf_b2_}),
        };
        P.add_tpc_grid(deq_isa, t, psrf(ks), {g2, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        d2_us = time_one(P) * 1000.0;
    }
    const uint32_t n_b13 = (n_act + pf_b13_ - 1u) / pf_b13_;
    const uint32_t n_b2  = (n_act + pf_b2_  - 1u) / pf_b2_;
    const double deq_est = (d13_us * n_b13 + d2_us * n_b2) * 1e-3;

    std::printf("[pf_moe_prof T=%u] total=%.3f ms/L (48L=%.1f ms -> %.0f tok/s MoE) | pa1=%.3f pa2=%.3f (rt=%.3f hi=%.3f rp=%.3f ga=%.3f) host=%.3f (d2h=%.3f pack+pa2=%.3f h2d=%.3f) chain=%.3f (sw=%.3f cb=%.3f deq+mme=%.3f [deq_est=%.3f: d13=%.1fus d2=%.1fus]) | actE=%u/512 flatR=%u ecbs=%u code=%.1f KiB (%s)\n",
                T, avg_ms, avg_ms * 48.0, double(T) * 1000.0 / (avg_ms * 48.0),
                pa1_ms, pa2_ms, rt_ms, hi_ms, rp_ms, ga_ms,
                host_ms, d2h_ms, pack_ms, h2d_ms, chain_ms, sw_ms, cb_ms, chain_ms - sw_ms - cb_ms,
                deq_est, d13_us, d2_us, n_act, r_tot,
                pf_dyn_->last_ecb_count(), double(pf_dyn_->last_code_bytes()) / 1024.0,
                pf_sram_ ? "SRAM" : "HBM");
}

}  // namespace g2e
