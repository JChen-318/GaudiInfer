// Rolling-SRAM Exact Lossless BF16 Grouped Direct Prefill MoE Engine for Qwen4-35B-A3B-FP8 (Qwen4Moe).
// Supports T in {128, 512, 1024, 2048, 4096, 8192} (with valid_t <= T).
// Dequantizes active [128,128]-block FP8 experts directly into Gaudi2's 48 MiB on-chip SRAM in a 2-half
// hardware ping-pong (4 w13 experts/half = 16 MiB, 8 w2 experts/half = 16 MiB -> 32 MiB total, ZERO HBM BF16 weight
// traffic, ZERO quantization loss!), overlapped with Dual-MME DirectDynMmeSet grouped BF16 GEMMs!
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/qwen4_moe.hpp"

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

std::string LwPfM(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t al256pf(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor pttm(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> psrfm(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

constexpr uint32_t kPfBuckets[6] = {128u, 512u, 1024u, 2048u, 4096u, 8192u};

constexpr uint64_t kPfW13ExpBytes    = 1024ull * 2048ull * 2ull;  // 4.00 MiB (BF16 [1024, 2048])
constexpr uint64_t kPfW2ExpBytes     = 2048ull * 512ull  * 2ull;  // 2.00 MiB (BF16 [2048, 512])
constexpr uint64_t kPfW13ExpBytesFp8 = 1024ull * 2048ull;         // 2.00 MiB (FP8  [1024, 2048])
constexpr uint64_t kPfW2ExpBytesFp8  = 2048ull * 512ull;          // 1.00 MiB (FP8  [2048, 512])
constexpr uint64_t kPfSramHalfBytes  = 4ull * kPfW13ExpBytes;     // 16.00 MiB == 8*w13_f8 == 16*w2_f8

// Private SOBs inside each 32-step ping-pong chunk plan
constexpr int kPfSobDeqBase = 0;   // 0..31
constexpr int kPfSobMmeE    = 32;  // cumulative credits for even steps s=0,2,...,30
constexpr int kPfSobMmeO    = 33;  // cumulative credits for odd  steps s=1,3,...,31

// Must match q4e_pf_rplan_base_gaudi2.c::pf_alloc_rows() exactly!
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
    for (uint32_t i = 0; i < 6; ++i)
        if (kPfBuckets[i] == T) return i;
    throw std::invalid_argument("q4m_dprefill: unsupported T=" + std::to_string(T));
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
    throw std::logic_error("q4m_dprefill: bad MME tile size " + std::to_string(m));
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

void Qwen4MoeDirect::init_pf() {
    if (!ready_ || !rt_ || !fp8_dense_ready_) return;
    if (const char* e = std::getenv("G2E_Q4M_DPREFILL"); e && std::string(e) == "0") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    static const char* kPfKernels[] = {
        "q4m_route256_hist_gaudi2",
        "q4e_pf_rplan_vec_gaudi2",
        "q4e_pf_rplan_base_gaudi2",
        "q4e_pf_gather_bf16_gaudi2",
        "q4m_pf_deq_f8b128_bf16_gaudi2",
        "q4m_pf_swiglu_bf16_gaudi2",
        "q4m_pf_combine_hc_norm_bf16_gaudi2",
        "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
        "q4e_hc_mix_q8_f8s_bf16_gaudi2",
        "q4e_sh_act_f8s_bf16_gaudi2",
        "q4e_mlp_shg_bf16_gaudi2",
    };
    for (const char* k : kPfKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4m_dprefill] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    static const char* kBgtNames[7] = {"p_bgt16", "p_bgt32", "p_bgt64", "p_bgt96", "p_bgt128", "p_bgt192", "p_bgt256"};
    static const char* kBdtNames[7] = {"p_bdt16", "p_bdt32", "p_bdt64", "p_bdt96", "p_bdt128", "p_bdt192", "p_bdt256"};
    for (int i = 0; i < 7; ++i) {
        if (!std::filesystem::exists(mme_dir_ + "/" + kBgtNames[i]) ||
            !std::filesystem::exists(mme_dir_ + "/" + kBdtNames[i])) {
            std::fprintf(stderr, "[q4m_dprefill] disabled (missing %s or %s)\n", kBgtNames[i], kBdtNames[i]);
            return;
        }
    }
    std::vector<std::string> req_mme;
    for (const char* ts : {"128", "512", "1024", "2048"}) {
        req_mme.push_back(std::string("p_hc_down_") + ts + "_f8");
        req_mme.push_back(std::string("p_hc_up_")   + ts + "_f8");
        req_mme.push_back(std::string("p_hc_inj_")  + ts);
        req_mme.push_back(std::string("p_mlp_gsh_") + ts + "_f8");
        req_mme.push_back(std::string("p_mlp_shdn_") + ts);
    }
    for (const auto& n : req_mme) {
        if (!std::filesystem::exists(mme_dir_ + "/" + n)) {
            std::fprintf(stderr, "[q4m_dprefill] disabled (missing MME template %s/%s)\n", mme_dir_.c_str(), n.c_str());
            return;
        }
    }

    for (const char* k : kPfKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (int i = 0; i < 7; ++i) {
        if (!mme_.count(kBgtNames[i])) mme_[kBgtNames[i]] = MmeTemplate::load_dir(mme_dir_ + "/" + kBgtNames[i]);
        if (!mme_.count(kBdtNames[i])) mme_[kBdtNames[i]] = MmeTemplate::load_dir(mme_dir_ + "/" + kBdtNames[i]);
        pf_bgt_[i] = &mme_.at(kBgtNames[i]);
        pf_bdt_[i] = &mme_.at(kBdtNames[i]);
    }
    for (const auto& n : req_mme) {
        if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
    }
    pf_max_t_ = 8192u;

    // Optional Native-FP8 Rolling-SRAM MoE (2x MME TFLOPS, 2x smaller SRAM/HBM, exact per-expert smax_e!)
    const bool want_fp8_moe = !(std::getenv("G2E_Q4M_PF_FP8_MOE") && std::string(std::getenv("G2E_Q4M_PF_FP8_MOE")) == "0");
    if (want_fp8_moe) {
        static const char* kPfFp8Kernels[] = {
            "q4m_pf_deq_f8b128_f8_gaudi2",
            "q4m_pf_gather_f8_gaudi2",
            "q4m_pf_swiglu_f8_gaudi2",
        };
        static const char* kBgtF8[7] = {"p_bgt16_f8b", "p_bgt32_f8b", "p_bgt64_f8b", "p_bgt96_f8b", "p_bgt128_f8b", "p_bgt192_f8b", "p_bgt256_f8b"};
        static const char* kBdtF8[7] = {"p_bdt16_f8b", "p_bdt32_f8b", "p_bdt64_f8b", "p_bdt96_f8b", "p_bdt128_f8b", "p_bdt192_f8b", "p_bdt256_f8b"};
        bool ok = true;
        for (const char* k : kPfFp8Kernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) ok = false;
        }
        for (int i = 0; i < 7 && ok; ++i) {
            if (!std::filesystem::exists(mme_dir_ + "/" + kBgtF8[i]) ||
                !std::filesystem::exists(mme_dir_ + "/" + kBdtF8[i])) ok = false;
        }
        if (ok) {
            for (const char* k : kPfFp8Kernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            for (int i = 0; i < 7; ++i) {
                if (!mme_.count(kBgtF8[i])) mme_[kBgtF8[i]] = MmeTemplate::load_dir(mme_dir_ + "/" + kBgtF8[i]);
                if (!mme_.count(kBdtF8[i])) mme_[kBdtF8[i]] = MmeTemplate::load_dir(mme_dir_ + "/" + kBdtF8[i]);
                pf_bgt_f8_[i] = &mme_.at(kBgtF8[i]);
                pf_bdt_f8_[i] = &mme_.at(kBdtF8[i]);
            }
            pf_fp8_moe_ = true;
        }
    }

    // Optional fused hc_mix + mlp.sh_gate (kills 2.56 GiB x_in HBM traffic + 40 shg launches!) & FP8 mlp.sh_dn (2x MME!)
    const auto& c = m_.cfg_;
    if (c.hidden == 2048 && c.hc_count == 4 &&
        (isa_.count("q4m_hc_mix_q8_shg_f8s_bf16_gaudi2") || std::filesystem::exists(tpc_dir + "/q4m_hc_mix_q8_shg_f8s_bf16_gaudi2.o"))) {
        if (!isa_.count("q4m_hc_mix_q8_shg_f8s_bf16_gaudi2"))
            isa_["q4m_hc_mix_q8_shg_f8s_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_hc_mix_q8_shg_f8s_bf16_gaudi2.o");
        pf_fused_shg_ = true;
    }
    if (c.shared_inter == 512 && c.experts == 256 &&
        (isa_.count("q4m_sh_act_f8s_q8_gaudi2") || std::filesystem::exists(tpc_dir + "/q4m_sh_act_f8s_q8_gaudi2.o"))) {
        bool ok_sh = true;
        for (const char* ts : {"128", "512", "1024", "2048"}) {
            if (!std::filesystem::exists(mme_dir_ + "/p_mlp_shdn_" + ts + "_f8")) ok_sh = false;
        }
        if (ok_sh) {
            if (!isa_.count("q4m_sh_act_f8s_q8_gaudi2"))
                isa_["q4m_sh_act_f8s_q8_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4m_sh_act_f8s_q8_gaudi2.o");
            for (const char* ts : {"128", "512", "1024", "2048"}) {
                const std::string n = std::string("p_mlp_shdn_") + ts + "_f8";
                if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
            }
            pf_fp8_shdn_ = true;
        }
    }

    // 2-half Rolling-SRAM ping-pong weight buffer: dynamically uses up to 2 x 22 MiB = 44 MiB SRAM (B13=11, B2=22 -> 24/12 steps)!
    const bool use_sram = !(std::getenv("G2E_Q4M_PF_SRAM") && std::string(std::getenv("G2E_Q4M_PF_SRAM")) == "0");
    uint64_t half_bytes = kPfSramHalfBytes;
    pf_b13_fp8_ = kPfB13Fp8;
    pf_b2_fp8_  = kPfB2Fp8;
    if (use_sram && pf_fp8_moe_) {
        const uint64_t avail = rt_->sram_usable();
        const uint64_t meta_reserve = (2ull << 20) + (768ull << 10);  // 2.75 MiB for all hot pf_ metadata in SRAM
        uint32_t want_b13 = 0;
        if (const char* eb = std::getenv("G2E_Q4M_PF_B13"); eb && *eb) want_b13 = uint32_t(std::strtoul(eb, nullptr, 10));
        uint32_t cand_b13 = (want_b13 >= 8u && want_b13 <= 11u) ? want_b13 : 11u;
        while (cand_b13 > 8u && (uint64_t(cand_b13) * kPfW13ExpBytesFp8 * 2ull + meta_reserve + 512ull > avail)) --cand_b13;
        pf_b13_fp8_ = cand_b13;
        pf_b2_fp8_  = cand_b13 * 2u;
        half_bytes  = uint64_t(cand_b13) * kPfW13ExpBytesFp8;
    }
    const uint64_t total_pp = 2ull * half_bytes;
    if (use_sram && rt_->sram_usable() >= total_pp + 256ull) {
        const uint64_t sbase = al256pf(rt_->sram_base());
        pf_sram_half_[0] = sbase;
        pf_sram_half_[1] = sbase + half_bytes;
        pf_sram_ = true;
    } else {
        pf_sram_fb_ = DeviceBuffer(m_.dev_, total_pp + 256ull);
        const uint64_t fbase = al256pf(pf_sram_fb_.address());
        pf_sram_half_[0] = fbase;
        pf_sram_half_[1] = fbase + half_bytes;
        pf_sram_ = false;
    }

    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t F = c.moe_inter, E = c.experts, J = c.topk;
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256pf(at + std::max<uint64_t>(bytes, 256ull));
        return o;
    };
    // IMPORTANT: pf_.hn MUST stay at offset 0 of pf_small_hbm_ so prefill_hn_buf() aliases it!
    pf_.hn         = take(uint64_t(kPfMaxT) * HC_H * 2);
    pf_.hc_d0      = take(uint64_t(kPfMaxT) * R * 2);
    pf_.hc_d1      = take(uint64_t(kPfMaxT) * R);            // F8 [R, T]
    pf_.hc_u       = take(uint64_t(kPfMaxT) * HC_H * 2);
    pf_.x_in       = take(uint64_t(kPfMaxT) * H * 2);
    pf_.x_f8       = take(uint64_t(kPfMaxT) * HC_H);         // F8 [8192, T] (shared for hn & x_in!)
    pf_.x_sc       = take(uint64_t(kPfMaxT) * 64 * 4);
    pf_.inj_raw    = take(uint64_t(kPfMaxT) * c.hc_count * 2);
    pf_.mlp_gsh    = take(uint64_t(kPfMaxT) * (E + 2 * c.shared_inter) * 2);
    pf_.mlp_shg    = take(uint64_t(kPfMaxT) * 2);
    pf_.mlp_sh_act = take(uint64_t(kPfMaxT) * c.shared_inter * 2);
    pf_.mlp_sh_dn  = take(uint64_t(kPfMaxT) * H * 2);
    pf_.mlp_idx    = take(uint64_t(kPfMaxT) * J * 4);
    pf_.mlp_rw     = take(uint64_t(kPfMaxT) * J * 4);
    pf_.hist       = take(E * 24 * 4);
    pf_.cnt        = take(E * 4);
    pf_.exp_base   = take((E + 1) * 4);
    pf_.off        = take(E * 24 * 4);
    pf_.slot_row   = take(uint64_t(kPfMaxT) * 64 * 4);       // 256B-aligned per token -> 0 L0D races!
    pf_.e13        = take(kPfE13Count * 4);
    pf_.e2         = take(kPfE2Count * 4);
    pf_.ctrl       = take(256);

    pf_small_hbm_ = DeviceBuffer(m_.dev_, at);
    m_.stream_.zero(pf_small_hbm_, 0, pf_small_hbm_.size());
    m_.stream_.synchronize();
    const uint64_t sb = pf_small_hbm_.address();
    for (uint64_t* f : {
             &pf_.hn, &pf_.hc_d0, &pf_.hc_d1, &pf_.hc_u, &pf_.x_in, &pf_.x_f8, &pf_.x_sc, &pf_.inj_raw,
             &pf_.mlp_gsh, &pf_.mlp_shg, &pf_.mlp_sh_act, &pf_.mlp_sh_dn,
             &pf_.mlp_idx, &pf_.mlp_rw,
             &pf_.hist, &pf_.cnt, &pf_.exp_base, &pf_.off, &pf_.slot_row,
             &pf_.e13, &pf_.e2, &pf_.ctrl}) {
        *f += sb;
    }
    pf_.mlp_sh_sc = pf_.mlp_sh_act + (4ull << 20);  // aliases second half of 8 MiB mlp_sh_act (4 MiB f8 + 2 MiB f32!)

    // Place ALL hot gather/combine scalar metadata right after ping-pong halves in usable SRAM
    // (Prefill never reads Decode sram_w_ and marks sram_w_dirty_ = true automatically!)
    uint32_t pf_meta_in_sram = 0;
    if (pf_sram_) {
        uint64_t sm = al256pf(pf_sram_half_[1] + half_bytes);
        const uint64_t sm_end = rt_->sram_base() + rt_->sram_usable();
        auto try_sm = [&](uint64_t& ptr, uint64_t bytes) {
            const uint64_t need = al256pf(std::max<uint64_t>(bytes, 256ull));
            if (sm + need <= sm_end) {
                ptr = sm;
                sm += need;
                ++pf_meta_in_sram;
            }
        };
        try_sm(pf_.mlp_shg,  uint64_t(kPfMaxT) * 2);
        try_sm(pf_.inj_raw,  uint64_t(kPfMaxT) * c.hc_count * 2);
        try_sm(pf_.slot_row, uint64_t(kPfMaxT) * 64 * 4);
        try_sm(pf_.mlp_idx,  uint64_t(kPfMaxT) * J * 4);
        try_sm(pf_.mlp_rw,   uint64_t(kPfMaxT) * J * 4);
        try_sm(pf_.off,      E * 24 * 4);
        try_sm(pf_.hist,     E * 24 * 4);
        try_sm(pf_.cnt,      E * 4);
        try_sm(pf_.exp_base, (E + 1) * 4);
        // NOTE: pf_.ctrl MUST stay in HBM! Synapse recipes clobber SRAM between layers while pf_.ctrl persists.
    }

    // Large flat activation buffers (~460 MiB FP8 / ~620 MiB BF16)
    pf_xq_     = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * H * (pf_fp8_moe_ ? 1ull : 2ull));
    pf_gu_y_   = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * H * 2ull);  // shares [1024, R] (w13) & [2048, R] (w2)!
    pf_aq_     = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * F * (pf_fp8_moe_ ? 1ull : 2ull));
    pf_ahc_hn_ = DeviceBuffer(m_.dev_, uint64_t(kPfMaxT) * HC_H * 2ull);
    pf_ahc_f8_ = DeviceBuffer(m_.dev_, uint64_t(kPfMaxT) * HC_H);
    pf_ahc_sc_ = DeviceBuffer(m_.dev_, uint64_t(kPfMaxT) * 64 * 4ull);

    if (pf_fp8_moe_) {
        pf_row_sc_ = DeviceBuffer(m_.dev_, uint64_t(kPfFlatRows) * 64ull * 4ull);
        m_.stream_.zero(pf_row_sc_, 0, pf_row_sc_.size());
        m_.stream_.synchronize();
        pf_smax_buf_ = DeviceBuffer(m_.dev_, uint64_t(c.layers) * 4096ull);
        std::vector<float> smax_host(uint64_t(c.layers) * 1024ull, 0.0f);
        const uint32_t n13_e = uint32_t(((2 * F) / 128u) * (H / 128u));  // 8 * 16 = 128
        const uint32_t n2_e  = uint32_t((H / 128u) * (F / 128u));        // 16 * 4 = 64
        std::vector<float> s13_tmp(E * n13_e), s2_tmp(E * n2_e);
        const uint64_t arena = m_.w_.arena().address();
        for (uint32_t L = 0; L < c.layers; ++L) {
            rt_->pdma_d2h_sync(arena + m_.w_.at(LwPfM(L, "w13.s")).offset, s13_tmp.data(), s13_tmp.size() * sizeof(float));
            rt_->pdma_d2h_sync(arena + m_.w_.at(LwPfM(L, "w2.s")).offset,  s2_tmp.data(),  s2_tmp.size() * sizeof(float));
            float* dst = smax_host.data() + uint64_t(L) * 1024ull;
            for (uint32_t e = 0; e < E; ++e) {
                float m13 = 1e-12f;
                const float* p13 = s13_tmp.data() + uint64_t(e) * n13_e;
                for (uint32_t k = 0; k < n13_e; ++k) {
                    const float a = std::abs(p13[k]);
                    if (a > m13) m13 = a;
                }
                float m2 = 1e-12f;
                const float* p2 = s2_tmp.data() + uint64_t(e) * n2_e;
                for (uint32_t k = 0; k < n2_e; ++k) {
                    const float a = std::abs(p2[k]);
                    if (a > m2) m2 = a;
                }
                dst[e]       = m13;
                dst[256 + e] = 1.0f / m13;
                dst[512 + e] = m2;
                dst[768 + e] = 1.0f / m2;
            }
        }
        rt_->pdma_h2d_sync(smax_host.data(), pf_smax_buf_.address(), smax_host.size() * sizeof(float));
    }

    pf_dyn_ = std::make_unique<DirectDynMmeSet>(*rt_, kPfDynStages, 512u, 2u << 20);

    // Init pf_.ctrl: [0] = 0 (valid_t), byte 64 ([16]) = -1 (1-TPC nop barrier sentinel)
    int32_t init_ctrl[64] = {};
    init_ctrl[16] = -1;
    rt_->pdma_h2d_sync(init_ctrl, pf_.ctrl, sizeof(init_ctrl));
    pf_last_vt_ = 0;

    // DirectPlan 100% SRAM-Resident GDN State Loop + In-SRAM Zero-Concat C=128 Schur Merge (ZERO extra HBM!)
    const bool want_pf_gdn = !(std::getenv("G2E_Q4M_PF_GDN_DIRECT") && std::string(std::getenv("G2E_Q4M_PF_GDN_DIRECT")) == "0");
    if (want_pf_gdn && pf_sram_ && c.lin_v_heads == 32 && c.lin_k_dim == 128 && c.lin_v_dim == 128) {
        static const char* kGdnMme[3] = {"p_gdn_ws_32", "p_gdn_ds_32", "p_gdn_o2_32"};
        static const char* kGdnTpc[2] = {"q4m_pf_gdn_sub_add_bf16_gaudi2", "q4m_pf_gdn_sram_upd_gaudi2"};
        bool gok = true;
        for (const char* n : kGdnMme) if (!std::filesystem::exists(mme_dir_ + "/" + n)) gok = false;
        for (const char* k : kGdnTpc) if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) gok = false;
        if (gok) {
            for (const char* n : kGdnMme) if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
            for (const char* k : kGdnTpc) if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            const uint64_t s0 = pf_sram_half_[0];
            pfg_u_       = pf_gu_y_.address() + kPfgOffU;
            pfg_w_       = pf_gu_y_.address() + kPfgOffW;
            pfg_qd_      = pf_gu_y_.address() + kPfgOffQd;
            pfg_kd_      = pf_gu_y_.address() + kPfgOffKd;
            pfg_out_c_   = pf_xq_.address()   + kPfgOffOutC;
            pfg_p_intra_ = pf_aq_.address()   + kPfgOffPIntra;
            pfg_gl_      = pf_aq_.address()   + kPfgOffGl;

            const bool want_c128 = !(std::getenv("G2E_Q4M_PF_GDN_C128") && std::string(std::getenv("G2E_Q4M_PF_GDN_C128")) == "0");
            if (want_c128 && rt_->sram_base() + rt_->sram_usable() >= s0 + (34ull << 20) + 4096ull) {
                static const char* kC128Mme[4] = {"p_gdn_ws_128", "p_gdn_ds_128", "p_gdn_o2_128", "p_gdn_m_ck_32"};
                const char* kC128Tpc = "q4m_pf_gdn_merge128_sram_gaudi2";
                bool c128_ok = isa_.count(kC128Tpc) || std::filesystem::exists(tpc_dir + "/" + kC128Tpc + ".o");
                for (const char* n : kC128Mme) if (!std::filesystem::exists(mme_dir_ + "/" + n)) c128_ok = false;
                if (c128_ok) {
                    for (const char* n : kC128Mme) if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
                    if (!isa_.count(kC128Tpc)) isa_[kC128Tpc] = rt_->load_tpc_elf(tpc_dir + "/" + kC128Tpc + ".o");
                    pf_gdn_c128_ = true;
                }
            }

            if (pf_gdn_c128_) {
                const bool want_pp = !(std::getenv("G2E_Q4M_PF_GDN_PP") && std::string(std::getenv("G2E_Q4M_PF_GDN_PP")) == "0");
                pf_gdn_c128_pp_ = want_pp && (rt_->sram_base() + rt_->sram_usable() >= s0 + (34ull << 20) + 4096ull);
                pfg_s_eo_    = s0 + (0ull << 20);
                pfg_sb_[0]   = s0 + (2ull << 20);
                pfg_sb_[1]   = s0 + (3ull << 20);
                pfg_ws_      = s0 + (4ull << 20);
                pfg_delta_   = s0 + (5ull << 20);
                pfg_ds_      = s0 + (6ull << 20);
                pfg_o1_[0]   = s0 + (7ull << 20);
                pfg_o1_[1]   = s0 + (8ull << 20);
                pfg_o2_[0]   = s0 + (9ull << 20);
                pfg_o2_[1]   = s0 + (10ull << 20);
                if (pf_gdn_c128_pp_) {
                    // 34.0 MiB + 512 B ZERO-ALIAS Disjoint-SRAM Ping-Pong C=128 (n_pairs=2 per half):
                    // [11..21M) pairs[0], [21..31M) pairs[1], [31..34M) L1 Schur temps (100% disjoint from Stage C [4..11M)!)
                    pfg_pairs_pp_[0] = s0 + (11ull << 20);                 // 10.0 MiB: 2 C=128 pairs x 5 MiB
                    pfg_pairs_pp_[1] = s0 + (21ull << 20);                 // 10.0 MiB: 2 C=128 pairs x 5 MiB
                    pfg_m_cba_       = s0 + (31ull << 20);                 //  0.5 MiB: 2 x 256 KiB
                    pfg_m_dq_        = s0 + (31ull << 20) + (512ull << 10);//  0.5 MiB: 2 x 256 KiB
                    pfg_m_cu_        = s0 + (32ull << 20);                 //  1.0 MiB: 2 x 512 KiB
                    pfg_m_cw_        = s0 + (33ull << 20);                 //  1.0 MiB: 2 x 512 KiB
                    pfg_gl_m_pp_[0]  = s0 + (34ull << 20);                 //  256 B: 2 x 128 B
                    pfg_gl_m_pp_[1]  = s0 + (34ull << 20) + 256ull;        //  256 B: 2 x 128 B
                    pfg_pairs_       = pfg_pairs_pp_[0];
                    pfg_gl_m_        = pfg_gl_m_pp_[0];
                } else {
                    // 33.0 MiB non-PP n_pairs=4 Schur merge fallback
                    pfg_pairs_   = s0 + (11ull << 20);   // 20 MiB: 4 C=128 pairs x 5 MiB
                    pfg_m_cba_   = s0 + (31ull << 20);   // 1.0 MiB: 4 x 256 KiB
                    pfg_m_dq_    = s0 + (32ull << 20);   // 1.0 MiB: 4 x 256 KiB
                    pfg_m_cu_    = s0 + (4ull << 20);    // 2.0 MiB: 4 x 512 KiB (reuses idle ws+delta during L1 merge!)
                    pfg_m_cw_    = s0 + (6ull << 20);    // 2.0 MiB: 4 x 512 KiB (reuses idle ds+o1[0] during L1 merge!)
                    pfg_gl_m_    = s0 + (33ull << 20);   // 512 B: 4 x 128 B
                }
            } else {
                pfg_s_eo_    = s0 + (0ull << 20);
                pfg_sb_[0]   = s0 + (2ull << 20);
                pfg_sb_[1]   = s0 + (3ull << 20);
                pfg_ws_      = s0 + (4ull << 20);
                pfg_delta_   = s0 + (4ull << 20) + (512ull << 10);
                pfg_ds_      = s0 + (5ull << 20);
                pfg_o1_[0]   = s0 + (6ull << 20);
                pfg_o1_[1]   = s0 + (6ull << 20) + (512ull << 10);
                pfg_o2_[0]   = s0 + (7ull << 20);
                pfg_o2_[1]   = s0 + (7ull << 20) + (512ull << 10);
            }
            pf_gdn_ready_ = true;
        }
    }

    // DirectPlan Rolling-SRAM Sparse QSA Indexer + Tile Selector (ZERO sc4 HBM traffic, <0.5 GiB Synapse workspace!)
    const bool want_pf_qsa = !(std::getenv("G2E_Q4M_PF_QSA_DIRECT") && std::string(std::getenv("G2E_Q4M_PF_QSA_DIRECT")) == "0");
    if (want_pf_qsa && pf_sram_ && c.indexer_heads == 4 && c.indexer_dim == 128 &&
        rt_->sram_base() + rt_->sram_usable() >= pf_sram_half_[0] + (36ull << 20)) {
        static const char* kQsaMme[4] = {"p_idx_1024_8192", "p_idx_1024_4096", "p_idx_512_8192", "p_idx_512_4096"};
        static const char* kQsaTpc[3] = {
            "q4m_pf_qsa_pack_iq_s2_bf16_gaudi2",
            "q4m_pf_qsa_score_tilemax_sram_gaudi2",
            "q4m_pf_qsa_tile_select_bf16_gaudi2",
        };
        bool qok = true;
        for (const char* n : kQsaMme) if (!std::filesystem::exists(mme_dir_ + "/" + n)) qok = false;
        for (const char* k : kQsaTpc) if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) qok = false;
        if (qok) {
            for (const char* n : kQsaMme) if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
            for (const char* k : kQsaTpc) if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            const uint64_t s0 = pf_sram_half_[0];
            pfq_sc_[0]    = s0 + (0ull << 20);   // 16.0 MiB SRAM ping-pong buffer 0
            pfq_sc_[1]    = s0 + (16ull << 20);  // 16.0 MiB SRAM ping-pong buffer 1
            pfq_iq_s2_    = s0 + (32ull << 20);  //  4.0 MiB SRAM strided idx_q
            pfq_tile_bsc_ = pf_gu_y_.address();  // Reuse idle 256 MiB MoE buffer (0 extra HBM! max 16 MiB BF16 @ 1M)
            pfq_sel_blks_ = DeviceBuffer(m_.dev_, al256pf(64ull * 1024ull * 4ull));  // 256 KiB
            pfq_bo_dev_   = DeviceBuffer(m_.dev_, 64ull * 256ull);                   // 16 KiB (bo = k * 4096 @ k*256B)
            std::vector<int32_t> bo_host(64 * 64, 0);
            for (int k = 0; k < 64; ++k) bo_host[size_t(k) * 64] = k * 4096;
            rt_->pdma_h2d_sync(bo_host.data(), pfq_bo_dev_.address(), 64ull * 256ull);
            const char* kGather = "q4e_qsa_tile_gather_kv_bf16_gaudi2";
            if (!isa_.count(kGather) && std::filesystem::exists(tpc_dir + "/" + kGather + ".o")) {
                isa_[kGather] = rt_->load_tpc_elf(tpc_dir + "/" + kGather + ".o");
            }
            pf_qsa_gather_ready_ = (isa_.count(kGather) != 0);
            pf_qsa_ready_ = true;
        }
    }

    pf_ready_ = true;
    std::fprintf(stderr, "[q4m_dprefill] ready (Rolling-%s %.1f MiB ping-pong, meta=%u/9 SRAM, %s MoE [B13=%u,B2=%u,S=%u], gdn_sram=%s, qsa_sram=%s, buckets=128..8192, HBM=%.1f MiB)\n",
                 pf_sram_ ? "SRAM" : "HBM", double(total_pp) / double(1u << 20), pf_meta_in_sram,
                 pf_fp8_moe_ ? "Native-FP8" : "exact BF16",
                 pf_fp8_moe_ ? pf_b13_fp8_ : kPfB13, pf_fp8_moe_ ? pf_b2_fp8_ : kPfB2, kPfStepsPerChunk,
                 pf_gdn_ready_ ? (pf_gdn_c128_pp_ ? "C128-PP" : (pf_gdn_c128_ ? "C128" : "C64")) : "off",
                 pf_qsa_ready_ ? "on" : "off",
                 double(at + pf_xq_.size() + pf_gu_y_.size() + pf_aq_.size() +
                        pf_row_sc_.size() + pf_smax_buf_.size() +
                        pf_ahc_hn_.size() + pf_ahc_f8_.size() + pf_ahc_sc_.size()) / double(1u << 20));
}

DirectPlan& Qwen4MoeDirect::get_pf_plan_a1(uint32_t L, uint32_t bi, uint64_t h_mid, bool hn_ready, bool hn_q8_ready) {
    const bool skip_q8 = hn_ready && hn_q8_ready;
    const auto key = std::make_tuple(L, bi, hn_ready, skip_q8);
    if (auto it = pf_plan_a1_.find(key); it != pf_plan_a1_.end()) {
        auto& cp = it->second;
        if (!hn_ready && cp.h_mid != h_mid) {
            cp.plan->patch_addr(0, h_mid);
            cp.h_mid = h_mid;
        }
        return *cp.plan;
    }
    const uint32_t T = kPfBuckets[bi];
    const uint32_t mT = std::min<uint32_t>(T, 2048u);
    const uint32_t nh = T / mT;
    const std::string ts = std::to_string(mT);
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t E = c.experts, J = c.topk, SHF = c.shared_inter;
    const uint64_t arena = m_.w_.arena().address();
    auto WL = [&](const char* part) { return arena + m_.w_.at(LwPfM(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;

    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;

    // 1. mhc.norm + row_quant_f8 (BOTH skipped when fused in preceding hc_inject_norm_q8!)
    int s_hn = -1;
    if (!hn_ready) {
        s_hn = nsob++;
        const DirectTpcTensor t[] = {
            pttm(h_mid, bf, {HC_H, T}), pttm(WL("mhc.norm"), bf, {HC_H}), pttm(pf_.hn, bf, {HC_H, T}),
        };
        const int tags[] = {0, -1, -1};
        P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, psrfm(c.eps), {4, T, 1, 1, 1}, 1, 24, -1, 0, s_hn, 0xa, tags);
    }
    int s_hq = -1;
    if (!skip_q8) {
        s_hq = nsob++;
        const DirectTpcTensor t[] = {pttm(pf_.hn, bf, {HC_H, T}), pttm(pf_.x_f8, f8, {HC_H, T}), pttm(pf_.x_sc, f32, {64, T})};
        P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24,
                        s_hn >= 0 ? s_hn : -1, s_hn >= 0 ? 24u : 0u, s_hq, 0xa);
    }

    // 2-4. Chunk-pipelined FP8 mhc.down -> silu_qtr -> mhc.up -> hc_mix_shg -> mlp.gate_sh + overlapped mhc.inj!
    // When pf_fused_shg_ && nh > 1 (T=4096/8192), pipeline MME & TPC per mT=2048 chunk (100% bit-exact!).
    // Aliasing proof for pf_.x_f8: mhc_down(0) reads [0..16 MiB) and signals s_d0[0] -> silu_qtr(0) -> mhc_up(0) ->
    // hc_mix_shg(0) BEFORE any hc_mix_shg(0..nh-1) writes [0..16 MiB); mhc_down(1..nh-1) only read [16..64 MiB)!
    const auto& t_dn  = mme_.at("p_hc_down_" + ts + "_f8");
    const auto& t_up  = mme_.at("p_hc_up_" + ts + "_f8");
    const auto& t_inj = mme_.at("p_hc_inj_" + ts);
    const auto& t_gsh = mme_.at("p_mlp_gsh_" + ts + "_f8");
    const uint64_t w_dn_q  = fp8_q_addr(LwPfM(L, "mhc.down"));
    const uint64_t w_up_q  = fp8_q_addr(LwPfM(L, "mhc.up"));
    const uint64_t w_gsh_q = fp8_q_addr(LwPfM(L, "mlp.gate_sh"));

    const int s_gsh = nsob++;
    uint32_t gsh_cnt = nh * t_gsh.signal_count;
    if (pf_fused_shg_ && nh > 1u) {
        std::vector<int> s_d0(nh), s_d1(nh), s_u(nh), s_xm(nh);
        for (uint32_t h = 0; h < nh; ++h) {
            s_d0[h] = nsob++; s_d1[h] = nsob++; s_u[h] = nsob++; s_xm[h] = nsob++;
        }
        auto emit_dn = [&](uint32_t h, bool first) {
            P->add_mme(t_dn, pf_.x_f8 + uint64_t(h) * mT * HC_H, w_dn_q, pf_.hc_d0 + uint64_t(h) * mT * R * 2,
                       0, (first && s_hq >= 0) ? s_hq : -1, (first && s_hq >= 0) ? 24u : 0u, s_d0[h]);
        };
        auto emit_up = [&](uint32_t h) {
            P->add_mme(t_up, pf_.hc_d1 + uint64_t(h) * mT * R, w_up_q, pf_.hc_u + uint64_t(h) * mT * HC_H * 2,
                       0, s_d1[h], 24u, s_u[h]);
        };
        auto emit_sq = [&](uint32_t h) {
            const DirectTpcTensor t[] = {
                pttm(pf_.hc_d0 + uint64_t(h) * mT * R * 2, bf, {R, mT}),
                pttm(pf_.x_sc  + uint64_t(h) * mT * 64 * 4, f32, {64, mT}),
                pttm(fp8_sint_addr(LwPfM(L, "mhc.down"), false), f32, {R}),
                pttm(pf_.hc_d1 + uint64_t(h) * mT * R, f8, {R, mT}),
                pttm(pf_.x_sc  + uint64_t(h) * mT * 64 * 4, f32, {64, mT}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {},
                            {(R == 256u) ? mT : (mT / 4u), 1, 1, 1, 1}, 0, 24, s_d0[h], t_dn.signal_count, s_d1[h], 0x2);
        };
        auto emit_mix = [&](uint32_t h) {
            const DirectTpcTensor t[] = {
                pttm(pf_.hn      + uint64_t(h) * mT * HC_H * 2, bf, {HC_H, mT}),
                pttm(pf_.hc_u    + uint64_t(h) * mT * HC_H * 2, bf, {HC_H, mT}),
                pttm(pf_.x_sc    + uint64_t(h) * mT * 64 * 4,   f32, {64, mT}),
                pttm(fp8_snat_bf16_addr(LwPfM(L, "mhc.up"), false), bf, {HC_H}),
                pttm(WL("mlp.sh_gate"), bf, {H}),
                pttm(pf_.x_f8    + uint64_t(h) * mT * H,        f8, {H, mT}),
                pttm(pf_.x_sc    + uint64_t(h) * mT * 64 * 4,   f32, {64, mT}),
                pttm(pf_.mlp_shg + uint64_t(h) * mT * 2,        bf, {mT}),
            };
            P->add_tpc_grid(isa_.at("q4m_hc_mix_q8_shg_f8s_bf16_gaudi2"), t, {},
                            {mT / 2u, 1, 1, 1, 1}, 0, 24, s_u[h], t_up.signal_count, s_xm[h], 0x2);
        };
        auto emit_gsh = [&](uint32_t h) {
            // Dedicated MME fence_id=2 for s_xm[h] prevents mix(0..1) completion from adding credits to
            // MME fence_id=3 while up(2..3) is still waiting on s_d1[2..3]!
            P->add_mme(t_gsh, pf_.x_f8 + uint64_t(h) * mT * H, w_gsh_q,
                       pf_.mlp_gsh + uint64_t(h) * mT * (E + 2 * SHF) * 2, 0, s_xm[h], 24u, s_gsh,
                       {-1, -1, -1, -1}, 2);
        };

        // MME queue interleaved for nh==4; TPC queue matches MME signal order 1-to-1 so TPC fence 3 is strictly monotonic!
        if (nh == 4u) {
            emit_dn(0, true); emit_dn(1, false); emit_up(0);
            emit_dn(2, false); emit_up(1);
            emit_dn(3, false); emit_up(2); emit_up(3);
            emit_sq(0); emit_sq(1); emit_mix(0);
            emit_sq(2); emit_mix(1); emit_sq(3); emit_mix(2); emit_mix(3);
        } else {
            for (uint32_t h = 0; h < nh; ++h) emit_dn(h, h == 0u);
            for (uint32_t h = 0; h < nh; ++h) emit_up(h);
            for (uint32_t h = 0; h < nh; ++h) emit_sq(h);
            for (uint32_t h = 0; h < nh; ++h) emit_mix(h);
        }
        for (uint32_t h = 0; h < nh; ++h) {
            emit_gsh(h);
            // Interleave mhc.inj(h) immediately after mlp_gsh(h): hides inj(0..nh-2) inside free MME bubbles
            // while TPC runs hc_mix_shg(1..nh-1), and inj(nh-1) behind route256_hist + rplan_vec!
            P->add_mme(t_inj, pf_.hn + uint64_t(h) * mT * HC_H * 2, WL("mhc.inj"),
                       pf_.inj_raw + uint64_t(h) * mT * c.hc_count * 2, 0, -1, 0u, -1);
        }
    } else {
        const int s_d0 = nsob++;
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_dn, pf_.x_f8 + uint64_t(h) * mT * HC_H, w_dn_q, pf_.hc_d0 + uint64_t(h) * mT * R * 2,
                       0, (h == 0 && s_hq >= 0) ? s_hq : -1, (h == 0 && s_hq >= 0) ? 24u : 0u, s_d0);
        }
        const int s_d1 = nsob++;
        {
            const DirectTpcTensor t[] = {
                pttm(pf_.hc_d0, bf, {R, T}), pttm(pf_.x_sc, f32, {64, T}),
                pttm(fp8_sint_addr(LwPfM(L, "mhc.down"), false), f32, {R}),
                pttm(pf_.hc_d1, f8, {R, T}), pttm(pf_.x_sc, f32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {(R == 256u) ? T : (T / 4u), 1, 1, 1, 1}, 0, 24,
                            s_d0, nh * t_dn.signal_count, s_d1, 0x2);
        }
        const int s_u = nsob++;
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_up, pf_.hc_d1 + uint64_t(h) * mT * R, w_up_q, pf_.hc_u + uint64_t(h) * mT * HC_H * 2,
                       0, h == 0 ? s_d1 : -1, h == 0 ? 24u : 0u, s_u);
        }
        const int s_xm = nsob++;
        if (pf_fused_shg_) {
            const DirectTpcTensor t[] = {
                pttm(pf_.hn, bf, {HC_H, T}), pttm(pf_.hc_u, bf, {HC_H, T}),
                pttm(pf_.x_sc, f32, {64, T}), pttm(fp8_snat_bf16_addr(LwPfM(L, "mhc.up"), false), bf, {HC_H}),
                pttm(WL("mlp.sh_gate"), bf, {H}),
                pttm(pf_.x_f8, f8, {H, T}), pttm(pf_.x_sc, f32, {64, T}), pttm(pf_.mlp_shg, bf, {T}),
            };
            P->add_tpc_grid(isa_.at("q4m_hc_mix_q8_shg_f8s_bf16_gaudi2"), t, {}, {T / 2u, 1, 1, 1, 1}, 0, 24,
                            s_u, nh * t_up.signal_count, s_xm, 0x2);
        } else {
            const int32_t wbf = 1;
            const DirectTpcTensor t[] = {
                pttm(pf_.hn, bf, {HC_H, T}), pttm(pf_.hc_u, bf, {HC_H, T}),
                pttm(pf_.x_sc, f32, {64, T}), pttm(fp8_snat_bf16_addr(LwPfM(L, "mhc.up"), false), bf, {HC_H}),
                pttm(pf_.x_in, bf, {H, T}), pttm(pf_.x_f8, f8, {H, T}), pttm(pf_.x_sc, f32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, psrfm(wbf), {T, 1, 1, 1, 1}, 0, 24,
                            s_u, nh * t_up.signal_count, s_xm, 0x2);
        }
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_inj, pf_.hn + uint64_t(h) * mT * HC_H * 2, WL("mhc.inj"),
                       pf_.inj_raw + uint64_t(h) * mT * c.hc_count * 2,
                       0, h == 0 ? s_u : -1, h == 0 ? nh * t_up.signal_count : 0u, s_xm);
        }
        const uint32_t xm_cnt = 24u + nh * t_inj.signal_count;
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_gsh, pf_.x_f8 + uint64_t(h) * mT * H, w_gsh_q,
                       pf_.mlp_gsh + uint64_t(h) * mT * (E + 2 * SHF) * 2,
                       0, h == 0 ? s_xm : -1, h == 0 ? xm_cnt : 0u, s_gsh);
        }
        if (!pf_fused_shg_) {
            const uint32_t shg_blks = (T + 127u) / 128u;
            const uint32_t shg_tpcs = std::min<uint32_t>(24u, shg_blks);
            const DirectTpcTensor t[] = {
                pttm(pf_.x_in, bf, {H, T}), pttm(WL("mlp.sh_gate"), bf, {H, 1}), pttm(pf_.mlp_shg, bf, {T}),
            };
            P->add_tpc_grid(isa_.at("q4e_mlp_shg_bf16_gaudi2"), t, {}, {shg_blks, 1, 1, 1, 1}, 0, shg_tpcs, s_xm, xm_cnt, s_gsh);
            gsh_cnt += shg_tpcs;
        }
    }

    // 5. Fused Top-8-of-256 Router + VLM Histogram -> 4-TPC vectorized prefix-sum -> cnt[256] + off[256, 24]!
    const int s_hi = nsob++;
    {
        const int32_t use_f8s = 1;
        const DirectTpcTensor t[] = {
            pttm(pf_.mlp_gsh, bf, {E + 2 * SHF, T}),
            pttm(fp8_sint_addr(LwPfM(L, "mlp.gate_sh"), false), f32, {E + 2 * SHF}),
            pttm(pf_.x_sc, f32, {64, T}),
            pttm(pf_.ctrl, i32, {1}),
            pttm(pf_.mlp_idx, i32, {J, T}),
            pttm(pf_.mlp_rw, f32, {J, T}),
            pttm(pf_.hist, i32, {E, 24}),
        };
        P->add_tpc_grid(isa_.at("q4m_route256_hist_gaudi2"), t, psrfm(use_f8s), {24, 1, 1, 1, 1}, 0, 24, s_gsh, gsh_cnt, s_hi, 0xa);
    }
    {
        const DirectTpcTensor t[] = {
            pttm(pf_.hist, i32, {E, 24}), pttm(pf_.cnt, i32, {E}), pttm(pf_.off, i32, {E, 24}),
        };
        P->add_tpc_grid(isa_.at("q4e_pf_rplan_vec_gaudi2"), t, {}, {E / 64, 1, 1, 1, 1}, 0, E / 64, s_hi, 24, -1, 0xa);
    }

    prepare_plan(*P, 2);
    auto& ref = *P;
    pf_plan_a1_[key] = {std::move(P), h_mid, 0, 0};
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_pf_plan_ahc(uint32_t L, uint32_t bi, uint64_t h_in, uint64_t inj_out,
                                            bool hn_ready, bool write_bf16) {
    const auto key = std::make_tuple(L, bi, hn_ready, write_bf16);
    if (auto it = pf_plan_ahc_.find(key); it != pf_plan_ahc_.end()) {
        auto& cp = it->second;
        if (!hn_ready && cp.h_mid != h_in) {
            cp.plan->patch_addr(0, h_in);
            cp.h_mid = h_in;
        }
        if (cp.h_out != inj_out) {
            pf_plan_ahc_.erase(it);
        } else {
            return *cp.plan;
        }
    }
    const uint32_t T = kPfBuckets[bi];
    const uint32_t mT = std::min<uint32_t>(T, 2048u);
    const uint32_t nh = T / mT;
    const std::string ts = std::to_string(mT);
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t arena = m_.w_.arena().address();
    auto WL = [&](const char* part) { return arena + m_.w_.at(LwPfM(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, f8 = DType::F8;
    const uint64_t ahc_hn = pf_ahc_hn_.address();
    const uint64_t ahc_f8 = pf_ahc_f8_.address();
    const uint64_t ahc_sc = pf_ahc_sc_.address();

    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;

    int s_hn = -1, s_hq = nsob++;
    if (!hn_ready) {
        s_hn = nsob++;
        const DirectTpcTensor t[] = {
            pttm(h_in, bf, {HC_H, T}), pttm(WL("ahc.norm"), bf, {HC_H}), pttm(ahc_hn, bf, {HC_H, T}),
        };
        const int tags[] = {0, -1, -1};
        P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, psrfm(c.eps), {4, T, 1, 1, 1}, 1, 24, -1, 0, s_hn, 0xa, tags);
    }
    {
        const DirectTpcTensor tq[] = {pttm(ahc_hn, bf, {HC_H, T}), pttm(ahc_f8, f8, {HC_H, T}), pttm(ahc_sc, f32, {64, T})};
        P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {T, 1, 1, 1, 1}, 0, 24,
                        s_hn, s_hn >= 0 ? 24u : 0u, s_hq, 0x2);
    }
    const auto& t_dn  = mme_.at("p_hc_down_" + ts + "_f8");
    const auto& t_up  = mme_.at("p_hc_up_" + ts + "_f8");
    const auto& t_inj = mme_.at("p_hc_inj_" + ts);
    const uint64_t w_dn_q = fp8_q_addr(LwPfM(L, "ahc.down"));
    const uint64_t w_up_q = fp8_q_addr(LwPfM(L, "ahc.up"));
    const int32_t wbf = write_bf16 ? 1 : 0;

    if (nh > 1u) {
        std::vector<int> s_d0(nh), s_d1(nh), s_u(nh);
        for (uint32_t h = 0; h < nh; ++h) {
            s_d0[h] = nsob++; s_d1[h] = nsob++; s_u[h] = nsob++;
        }
        auto emit_dn = [&](uint32_t h, bool first) {
            P->add_mme(t_dn, ahc_f8 + uint64_t(h) * mT * HC_H, w_dn_q, pf_.hc_d0 + uint64_t(h) * mT * R * 2,
                       0, (first && s_hq >= 0) ? s_hq : -1, (first && s_hq >= 0) ? 24u : 0u, s_d0[h]);
        };
        auto emit_up = [&](uint32_t h) {
            P->add_mme(t_up, pf_.hc_d1 + uint64_t(h) * mT * R, w_up_q, pf_.hc_u + uint64_t(h) * mT * HC_H * 2,
                       0, s_d1[h], 24u, s_u[h]);
        };
        auto emit_sq = [&](uint32_t h) {
            const DirectTpcTensor t[] = {
                pttm(pf_.hc_d0 + uint64_t(h) * mT * R * 2, bf, {R, mT}),
                pttm(ahc_sc    + uint64_t(h) * mT * 64 * 4, f32, {64, mT}),
                pttm(fp8_sint_addr(LwPfM(L, "ahc.down"), false), f32, {R}),
                pttm(pf_.hc_d1 + uint64_t(h) * mT * R, f8, {R, mT}),
                pttm(ahc_sc    + uint64_t(h) * mT * 64 * 4, f32, {64, mT}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {},
                            {(R == 256u) ? mT : (mT / 4u), 1, 1, 1, 1}, 0, 24, s_d0[h], t_dn.signal_count, s_d1[h], 0x2);
        };
        auto emit_mix = [&](uint32_t h) {
            const DirectTpcTensor t[] = {
                pttm(ahc_hn    + uint64_t(h) * mT * HC_H * 2, bf, {HC_H, mT}),
                pttm(pf_.hc_u  + uint64_t(h) * mT * HC_H * 2, bf, {HC_H, mT}),
                pttm(ahc_sc    + uint64_t(h) * mT * 64 * 4,   f32, {64, mT}),
                pttm(fp8_snat_bf16_addr(LwPfM(L, "ahc.up"), false), bf, {HC_H}),
                pttm(pf_.x_in  + uint64_t(h) * mT * H * 2,    bf, {H, mT}),
                pttm(pf_.x_f8  + uint64_t(h) * mT * H,        f8, {H, mT}),
                pttm(pf_.x_sc  + uint64_t(h) * mT * 64 * 4,   f32, {64, mT}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, psrfm(wbf),
                            {mT, 1, 1, 1, 1}, 0, 24, s_u[h], t_up.signal_count, -1, 0x2);
        };

        if (nh == 4u) {
            emit_dn(0, true); emit_dn(1, false); emit_up(0);
            emit_dn(2, false); emit_up(1);
            emit_dn(3, false); emit_up(2); emit_up(3);
            emit_sq(0); emit_sq(1); emit_mix(0);
            emit_sq(2); emit_mix(1); emit_sq(3); emit_mix(2); emit_mix(3);
        } else {
            for (uint32_t h = 0; h < nh; ++h) emit_dn(h, h == 0u);
            for (uint32_t h = 0; h < nh; ++h) emit_up(h);
            for (uint32_t h = 0; h < nh; ++h) emit_sq(h);
            for (uint32_t h = 0; h < nh; ++h) emit_mix(h);
        }
        // ahc.inj(0..nh-1) runs on MME AFTER ahc.up(nh-1), 100% hidden behind hc_mix_q8_f8s(1..nh-1) on TPC!
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_inj, ahc_hn + uint64_t(h) * mT * HC_H * 2, WL("ahc.inj"),
                       inj_out + uint64_t(h) * mT * c.hc_count * 2, 0, -1, 0u, -1);
        }
    } else {
        const int s_d0 = nsob++;
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_dn, ahc_f8 + uint64_t(h) * mT * HC_H, w_dn_q, pf_.hc_d0 + uint64_t(h) * mT * R * 2,
                       0, (h == 0 && s_hq >= 0) ? s_hq : -1, (h == 0 && s_hq >= 0) ? 24u : 0u, s_d0);
        }
        const int s_d1 = nsob++;
        {
            const DirectTpcTensor t[] = {
                pttm(pf_.hc_d0, bf, {R, T}), pttm(ahc_sc, f32, {64, T}),
                pttm(fp8_sint_addr(LwPfM(L, "ahc.down"), false), f32, {R}),
                pttm(pf_.hc_d1, f8, {R, T}), pttm(ahc_sc, f32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {(R == 256u) ? T : (T / 4u), 1, 1, 1, 1}, 0, 24,
                            s_d0, nh * t_dn.signal_count, s_d1, 0x2);
        }
        const int s_u = nsob++;
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_up, pf_.hc_d1 + uint64_t(h) * mT * R, w_up_q, pf_.hc_u + uint64_t(h) * mT * HC_H * 2,
                       0, h == 0 ? s_d1 : -1, h == 0 ? 24u : 0u, s_u);
        }
        {
            const DirectTpcTensor t[] = {
                pttm(ahc_hn, bf, {HC_H, T}), pttm(pf_.hc_u, bf, {HC_H, T}),
                pttm(ahc_sc, f32, {64, T}), pttm(fp8_snat_bf16_addr(LwPfM(L, "ahc.up"), false), bf, {HC_H}),
                pttm(pf_.x_in, bf, {H, T}), pttm(pf_.x_f8, f8, {H, T}), pttm(pf_.x_sc, f32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, psrfm(wbf), {T, 1, 1, 1, 1}, 0, 24,
                            s_u, nh * t_up.signal_count, -1, 0x2);
        }
        for (uint32_t h = 0; h < nh; ++h) {
            P->add_mme(t_inj, ahc_hn + uint64_t(h) * mT * HC_H * 2, WL("ahc.inj"),
                       inj_out + uint64_t(h) * mT * c.hc_count * 2,
                       0, h == 0 ? s_u : -1, h == 0 ? nh * t_up.signal_count : 0u, -1);
        }
    }

    prepare_plan(*P, 2);
    auto& ref = *P;
    pf_plan_ahc_[key] = {std::move(P), h_in, inj_out, 0};
    return ref;
}

void Qwen4MoeDirect::prefill_ahc(uint32_t L, uint32_t T, uint64_t h_in, uint64_t inj_out,
                                 bool hn_ready, bool write_bf16) {
    const uint32_t bi = bucket_index(T);
    pf_cached_bi_ = bi;
    DirectPlan& P = get_pf_plan_ahc(L, bi, h_in, inj_out, hn_ready, write_bf16);
    DirectPlan* arr[1] = {&P};
    pf_last_ahc_ms_ = rt_->run_chain(arr) * 1e-3;
}

DirectPlan& Qwen4MoeDirect::get_pf_plan_a2(uint32_t L, uint32_t bi) {
    const uint32_t T = kPfBuckets[bi];
    const auto key = std::make_pair(L, bi);
    auto it = pf_plan_a2_.find(key);
    if (it == pf_plan_a2_.end()) {
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, SHF = c.shared_inter, E = c.experts, J = c.topk;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;

        auto P = std::make_unique<DirectPlan>(*rt_);
        int nsob = 0;

        // Exact MME-tile-aligned exp_base scan FIRST (1 TPC, ~5 us) so gather starts immediately after sh_act!
        const int s_rp = nsob++;
        {
            const DirectTpcTensor t[] = {pttm(pf_.cnt, i32, {E}), pttm(pf_.exp_base, i32, {E + 1})};
            P->add_tpc_grid(isa_.at("q4e_pf_rplan_base_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, s_rp, 0xa);
        }

        // Shared expert SwiGLU (+ FP8 quant); p_mlp_shdn MME runs overlapped with SwiGLU TPC in get_pf_swiglu_plan!
        if (pf_fp8_shdn_) {
            const DirectTpcTensor t[] = {
                pttm(pf_.mlp_gsh, bf, {E + 2 * SHF, T}),
                pttm(fp8_sint_addr(LwPfM(L, "mlp.gate_sh"), false), f32, {E + 2 * SHF}),
                pttm(pf_.x_sc, f32, {64, T}),
                pttm(pf_.mlp_sh_act, DType::F8, {SHF, T}),
                pttm(pf_.mlp_sh_sc, f32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4m_sh_act_f8s_q8_gaudi2"), t, {}, {T / 2u, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
        } else {
            const DirectTpcTensor t[] = {
                pttm(pf_.mlp_gsh, bf, {E + 2 * SHF, T}),
                pttm(fp8_sint_addr(LwPfM(L, "mlp.gate_sh"), false), f32, {E + 2 * SHF}),
                pttm(pf_.x_sc, f32, {64, T}),
                pttm(pf_.mlp_sh_act, bf, {SHF, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_sh_act_f8s_bf16_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
        }

        // 24-TPC expert-contiguous gather into pf_xq_!
        if (pf_fp8_moe_) {
            const DirectTpcTensor t[] = {
                pttm(pf_.x_f8, DType::F8, {H, T}),
                pttm(pf_.x_sc, f32, {64, T}),
                pttm(pf_.mlp_idx, i32, {J, T}),
                pttm(pf_.off, i32, {E, 24}),
                pttm(pf_.exp_base, i32, {E + 1}),
                pttm(pf_smax_w13_addr(L), f32, {E}),
                pttm(pf_smax_w2_addr(L), f32, {E}),
                pttm(pf_.ctrl, i32, {1}),
                pttm(pf_xq_.address(), DType::F8, {H, kPfFlatRows}),
                pttm(pf_row_sc_.address(), f32, {64, kPfFlatRows}),
                pttm(pf_.slot_row, i32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4m_pf_gather_f8_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rp, 1, -1, 0x2);
        } else {
            const DirectTpcTensor t[] = {
                pttm(pf_.x_in, bf, {H, T}),
                pttm(pf_.mlp_idx, i32, {J, T}),
                pttm(pf_.off, i32, {E, 24}),
                pttm(pf_.exp_base, i32, {E + 1}),
                pttm(pf_.ctrl, i32, {1}),
                pttm(pf_xq_.address(), bf, {H, kPfFlatRows}),
                pttm(pf_.slot_row, i32, {64, T}),
            };
            P->add_tpc_grid(isa_.at("q4e_pf_gather_bf16_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rp, 1, -1);
        }

        prepare_plan(*P, 2);
        it = pf_plan_a2_.emplace(key, std::move(P)).first;
    }
    return *it->second;
}

DirectPlan& Qwen4MoeDirect::get_pf_w13_chunk(uint32_t L, uint32_t ci) {
    const auto key = std::make_pair(L, ci);
    auto it = pf_w13_chunks_.find(key);
    if (it == pf_w13_chunks_.end()) {
        const uint64_t arena = m_.w_.arena().address();
        const uint64_t wqL = arena + m_.w_.at(LwPfM(L, "w13.q")).offset;
        const uint64_t wsL = arena + m_.w_.at(LwPfM(L, "w13.s")).offset;
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;
        const auto f8 = DType::F8, f32 = DType::F32, i32 = DType::I32, bf = DType::BF16;
        const uint32_t b13 = pf_fp8_moe_ ? pf_b13_fp8_ : kPfB13;
        const uint64_t deq_isa = isa_.at(pf_fp8_moe_ ? "q4m_pf_deq_f8b128_f8_gaudi2" : "q4m_pf_deq_f8b128_bf16_gaudi2");
        const int32_t mode_w13 = 1;
        const uint32_t max_b13 = (E + b13 - 1u) / b13;
        const uint32_t max_steps = std::min<uint32_t>(kPfStepsPerChunk, max_b13 - ci * kPfStepsPerChunk);

        auto P = std::make_unique<DirectPlan>(*rt_);
        for (uint32_t s = 0; s < max_steps; ++s) {
            const uint32_t gb = ci * kPfStepsPerChunk + s;
            const uint64_t e_addr = pf_.e13 + uint64_t(gb) * b13 * 4;
            const uint64_t sram_dst = pf_sram_half_[s & 1u];
            const int sig_mme = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;

            P->set_opt_id(int(s));
            int wait_sob = -1;
            if (s >= 2) {
                P->set_next_dyn_wait(int(s - 2));
                wait_sob = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;
            }
            if (s == 0) {
                if (pf_fp8_moe_) {
                    const DirectTpcTensor t[] = {
                        pttm(wqL, f8, {2 * F, H, E}),
                        pttm(wsL, f32, {(2 * F) / 128, H / 128, E}),
                        pttm(pf_inv_smax_w13_addr(L), f32, {E}),
                        pttm(e_addr, i32, {b13}),
                        pttm(sram_dst, f8, {2 * F, H, b13}),
                    };
                    P->add_tpc_grid(deq_isa, t, psrfm(mode_w13), {24, 1, 1, 1, 1},
                                    0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
                } else {
                    const DirectTpcTensor t[] = {
                        pttm(wqL, f8, {2 * F, H, E}),
                        pttm(wsL, f32, {(2 * F) / 128, H / 128, E}),
                        pttm(e_addr, i32, {b13}),
                        pttm(sram_dst, bf, {2 * F, H, b13}),
                    };
                    P->add_tpc_grid(deq_isa, t, psrfm(mode_w13), {24, 1, 1, 1, 1},
                                    0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
                }
            } else {
                const uint32_t d_e = pf_fp8_moe_ ? 3u : 2u;
                const uint32_t d_o = pf_fp8_moe_ ? 4u : 3u;
                const std::pair<uint32_t, uint64_t> delta[] = {{d_e, e_addr}, {d_o, sram_dst}};
                P->add_tpc_grid_delta(delta, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
            }
            P->set_opt_id(-1);
            P->add_dyn_mme(pf_dyn_.get(), gb, kPfSobDeqBase + int(s), sig_mme);
        }

        // 1-TPC barrier nops waiting on all even & odd MME stages of this chunk
        if (pf_fp8_moe_) {
            const DirectTpcTensor nop_t[] = {
                pttm(wqL, f8, {2 * F, H, E}),
                pttm(wsL, f32, {(2 * F) / 128, H / 128, E}),
                pttm(pf_inv_smax_w13_addr(L), f32, {E}),
                pttm(pf_.ctrl + 64, i32, {1}),
                pttm(pf_sram_half_[0], f8, {2 * F, H, 1}),
            };
            P->set_opt_id(int(kPfStepsPerChunk));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w13), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xa);
            P->set_opt_id(int(kPfStepsPerChunk + 1));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w13), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xa);
        } else {
            const DirectTpcTensor nop_t[] = {
                pttm(wqL, f8, {2 * F, H, E}),
                pttm(wsL, f32, {(2 * F) / 128, H / 128, E}),
                pttm(pf_.ctrl + 64, i32, {1}),
                pttm(pf_sram_half_[0], bf, {2 * F, H, 1}),
            };
            P->set_opt_id(int(kPfStepsPerChunk));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w13), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xf);
            P->set_opt_id(int(kPfStepsPerChunk + 1));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w13), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xf);
        }
        P->set_opt_id(-1);

        prepare_plan(*P, 2);
        it = pf_w13_chunks_.emplace(key, std::move(P)).first;
    }
    return *it->second;
}

DirectPlan& Qwen4MoeDirect::get_pf_w2_chunk(uint32_t L, uint32_t ci) {
    const auto key = std::make_pair(L, ci);
    auto it = pf_w2_chunks_.find(key);
    if (it == pf_w2_chunks_.end()) {
        const uint64_t arena = m_.w_.arena().address();
        const uint64_t wqL = arena + m_.w_.at(LwPfM(L, "w2.q")).offset;
        const uint64_t wsL = arena + m_.w_.at(LwPfM(L, "w2.s")).offset;
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;
        const auto f8 = DType::F8, f32 = DType::F32, i32 = DType::I32, bf = DType::BF16;
        const uint32_t b2 = pf_fp8_moe_ ? pf_b2_fp8_ : kPfB2;
        const uint64_t deq_isa = isa_.at(pf_fp8_moe_ ? "q4m_pf_deq_f8b128_f8_gaudi2" : "q4m_pf_deq_f8b128_bf16_gaudi2");
        const int32_t mode_w2 = 0;
        const uint32_t max_b2 = (E + b2 - 1u) / b2;
        const uint32_t max_steps = std::min<uint32_t>(kPfStepsPerChunk, max_b2 - ci * kPfStepsPerChunk);

        auto P = std::make_unique<DirectPlan>(*rt_);
        for (uint32_t s = 0; s < max_steps; ++s) {
            const uint32_t gb = ci * kPfStepsPerChunk + s;
            const uint64_t e_addr = pf_.e2 + uint64_t(gb) * b2 * 4;
            const uint64_t sram_dst = pf_sram_half_[s & 1u];
            const int sig_mme = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;

            P->set_opt_id(int(s));
            int wait_sob = -1;
            if (s >= 2) {
                P->set_next_dyn_wait(int(s - 2));
                wait_sob = (s & 1u) ? kPfSobMmeO : kPfSobMmeE;
            }
            if (s == 0) {
                if (pf_fp8_moe_) {
                    const DirectTpcTensor t[] = {
                        pttm(wqL, f8, {H, F, E}),
                        pttm(wsL, f32, {H / 128, F / 128, E}),
                        pttm(pf_inv_smax_w2_addr(L), f32, {E}),
                        pttm(e_addr, i32, {b2}),
                        pttm(sram_dst, f8, {H, F, b2}),
                    };
                    P->add_tpc_grid(deq_isa, t, psrfm(mode_w2), {24, 1, 1, 1, 1},
                                    0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
                } else {
                    const DirectTpcTensor t[] = {
                        pttm(wqL, f8, {H, F, E}),
                        pttm(wsL, f32, {H / 128, F / 128, E}),
                        pttm(e_addr, i32, {b2}),
                        pttm(sram_dst, bf, {H, F, b2}),
                    };
                    P->add_tpc_grid(deq_isa, t, psrfm(mode_w2), {24, 1, 1, 1, 1},
                                    0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
                }
            } else {
                const uint32_t d_e = pf_fp8_moe_ ? 3u : 2u;
                const uint32_t d_o = pf_fp8_moe_ ? 4u : 3u;
                const std::pair<uint32_t, uint64_t> delta[] = {{d_e, e_addr}, {d_o, sram_dst}};
                P->add_tpc_grid_delta(delta, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kPfSobDeqBase + int(s), 0x2);
            }
            P->set_opt_id(-1);
            P->add_dyn_mme(pf_dyn_.get(), kPfDynBaseW2 + gb, kPfSobDeqBase + int(s), sig_mme);
        }

        if (pf_fp8_moe_) {
            const DirectTpcTensor nop_t[] = {
                pttm(wqL, f8, {H, F, E}),
                pttm(wsL, f32, {H / 128, F / 128, E}),
                pttm(pf_inv_smax_w2_addr(L), f32, {E}),
                pttm(pf_.ctrl + 64, i32, {1}),
                pttm(pf_sram_half_[0], f8, {H, F, 1}),
            };
            P->set_opt_id(int(kPfStepsPerChunk));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w2), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xa);
            P->set_opt_id(int(kPfStepsPerChunk + 1));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w2), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xa);
        } else {
            const DirectTpcTensor nop_t[] = {
                pttm(wqL, f8, {H, F, E}),
                pttm(wsL, f32, {H / 128, F / 128, E}),
                pttm(pf_.ctrl + 64, i32, {1}),
                pttm(pf_sram_half_[0], bf, {H, F, 1}),
            };
            P->set_opt_id(int(kPfStepsPerChunk));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 2));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w2), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeE, 1, -1, 0xf);
            P->set_opt_id(int(kPfStepsPerChunk + 1));
            P->set_next_dyn_wait(int(kPfStepsPerChunk - 1));
            P->add_tpc_grid(deq_isa, nop_t, psrfm(mode_w2), {1, 1, 1, 1, 1}, 0, 1, kPfSobMmeO, 1, -1, 0xf);
        }
        P->set_opt_id(-1);

        prepare_plan(*P, 2);
        it = pf_w2_chunks_.emplace(key, std::move(P)).first;
    }
    return *it->second;
}

DirectPlan& Qwen4MoeDirect::get_pf_swiglu_plan(uint32_t L, uint32_t bi) {
    const auto key = std::make_pair(L, bi);
    auto it = pf_swiglu_plans_.find(key);
    if (it == pf_swiglu_plans_.end()) {
        const uint32_t T = kPfBuckets[bi];
        const uint32_t mT = std::min<uint32_t>(T, 2048u);
        const std::string ts = std::to_string(mT);
        const uint64_t arena = m_.w_.arena().address();
        auto WL = [&](const char* part) { return arena + m_.w_.at(LwPfM(L, part)).offset; };
        const uint32_t nh = T / mT;
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, SHF = c.shared_inter, F = c.moe_inter, E = c.experts;
        auto P = std::make_unique<DirectPlan>(*rt_);
        if (pf_fp8_moe_) {
            const DirectTpcTensor t[] = {
                pttm(pf_gu_y_.address(), DType::BF16, {2 * F, kPfFlatRows}),
                pttm(pf_.exp_base, DType::I32, {E + 1}),
                pttm(pf_row_sc_.address(), DType::F32, {64, kPfFlatRows}),
                pttm(pf_aq_.address(), DType::F8, {F, kPfFlatRows}),
            };
            P->add_tpc_grid(isa_.at("q4m_pf_swiglu_f8_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
        } else {
            const DirectTpcTensor t[] = {
                pttm(pf_gu_y_.address(), DType::BF16, {2 * F, kPfFlatRows}),
                pttm(pf_.exp_base, DType::I32, {E + 1}),
                pttm(pf_aq_.address(), DType::BF16, {F, kPfFlatRows}),
            };
            P->add_tpc_grid(isa_.at("q4m_pf_swiglu_bf16_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
        }
        // Hide 100% of shared-expert mlp.sh_dn MME behind SwiGLU TPC (MME is otherwise 100% idle during sw!)
        if (pf_fp8_shdn_) {
            const auto& t_shdn = mme_.at("p_mlp_shdn_" + ts + "_f8");
            const uint64_t w_shdn_q = fp8_q_addr(LwPfM(L, "mlp.sh_dn"));
            for (uint32_t h = 0; h < nh; ++h) {
                P->add_mme(t_shdn, pf_.mlp_sh_act + uint64_t(h) * mT * SHF, w_shdn_q,
                           pf_.mlp_sh_dn + uint64_t(h) * mT * H * 2, 0, -1, 0u, -1);
            }
        } else {
            const auto& t_shdn = mme_.at("p_mlp_shdn_" + ts);
            for (uint32_t h = 0; h < nh; ++h) {
                P->add_mme(t_shdn, pf_.mlp_sh_act + uint64_t(h) * mT * SHF * 2, WL("mlp.sh_dn"),
                           pf_.mlp_sh_dn + uint64_t(h) * mT * H * 2, 0, -1, 0u, -1);
            }
        }
        prepare_plan(*P, 2);
        it = pf_swiglu_plans_.emplace(key, std::move(P)).first;
    }
    return *it->second;
}

DirectPlan& Qwen4MoeDirect::get_pf_combine_plan(uint32_t L, uint32_t bi, uint64_t h_mid, uint64_t h_out,
                                                uint32_t valid_t, bool emit_next_ahc_hn) {
    (void)emit_next_ahc_hn;
    const auto key = std::make_tuple(L, bi, h_mid);
    auto it = pf_combine_plan_.find(key);
    if (it == pf_combine_plan_.end()) {
        const auto& c = m_.cfg_;
        const uint64_t arena = m_.w_.arena().address();
        const std::string next_nw_name = (L + 1u < c.layers) ? LwPfM(L + 1u, "ahc.norm") : std::string("final_hc.norm");
        const uint64_t next_nw = arena + m_.w_.at(next_nw_name).offset;
        const uint64_t shdn_w_bf16 = pf_fp8_shdn_ ? fp8_snat_bf16_addr(LwPfM(L, "mlp.sh_dn"), false) : next_nw;
        const uint32_t T = kPfBuckets[bi];
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), J = c.topk;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
        auto P = std::make_unique<DirectPlan>(*rt_);
        const DirectTpcTensor t[] = {
            pttm(pf_gu_y_.address(), bf, {H, kPfFlatRows}),
            pttm(pf_.slot_row, i32, {64, T}),
            pttm(pf_.mlp_rw, f32, {J, T}),
            pttm(pf_.mlp_sh_dn, bf, {H, T}),
            pttm(pf_.mlp_shg, bf, {1, T}),
            pttm(h_mid, bf, {HC_H, T}),
            pttm(pf_.inj_raw, bf, {c.hc_count, T}),
            pttm(next_nw, bf, {HC_H}),
            pttm(h_out, bf, {HC_H, T}),
            pttm(pf_ahc_hn_.address(), bf, {HC_H, T}),
            pf_fp8_moe_ ? pttm(pf_row_sc_.address(), f32, {64, kPfFlatRows}) : pttm(pf_ahc_f8_.address(), f8, {HC_H, T}),
            pttm(pf_.mlp_sh_sc, f32, {64, T}),
            pttm(shdn_w_bf16, bf, {H}),
        };
        const int tags[] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, -1, -1, -1, -1};
        const int srf_tags[] = {0, -1, -1};
        struct { int32_t vt; float eps; int32_t flags; } prm{int32_t(valid_t), c.eps,
            (pf_fp8_moe_ ? 1 : 0) | (pf_fp8_shdn_ ? 2 : 0)};
        P->add_tpc_grid(isa_.at("q4m_pf_combine_hc_norm_bf16_gaudi2"), t, psrfm(prm), {24, 1, 1, 1, 1},
                        0, 24, -1, 0, -1, 0x2, tags, 0, srf_tags);
        prepare_plan(*P, 2);
        it = pf_combine_plan_.emplace(key, PfCachedPlan{std::move(P), h_mid, h_out, valid_t}).first;
    }
    auto& cp = it->second;
    if (cp.h_out != h_out)     { cp.plan->patch_addr(1, h_out); cp.h_out = h_out; }
    if (cp.valid_t != valid_t) { cp.plan->patch_srf(0, valid_t); cp.valid_t = valid_t; }
    return *cp.plan;
}

void Qwen4MoeDirect::prefill_moe_layer(uint32_t L, uint32_t T, uint32_t valid_t, uint64_t h_mid, uint64_t h_out,
                                       bool hn_ready, bool emit_next_ahc_hn, bool hn_q8_ready) {
    if (!pf_ready_) throw std::logic_error("q4m_dprefill: prefill_moe_layer called when not ready");
    const uint32_t bi = bucket_index(T);
    if (valid_t == 0 || valid_t > T) valid_t = T;
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts;
    pf_cached_bi_ = bi;

    if (valid_t != pf_last_vt_) {
        const int32_t vt_i = int32_t(valid_t);
        rt_->pdma_h2d_sync(&vt_i, pf_.ctrl, 4);
        pf_last_vt_ = valid_t;
    }

    // ---- Stage 1: Plan A1 (HC read + FP8 gate_sh + Top-8-of-256 router+hist -> cnt[256]!) ----
    static const bool pf_prof = (std::getenv("G2E_Q4M_PF_PROF") && std::string(std::getenv("G2E_Q4M_PF_PROF")) == "1");
    static const bool pf_subprof = (std::getenv("G2E_Q4M_PF_SUBPROF") && std::string(std::getenv("G2E_Q4M_PF_SUBPROF")) == "1");
    static bool pf_a1_probed = false;
    if (pf_subprof && !pf_a1_probed && L == 0 && T == 8192u && hn_ready) {
        pf_a1_probed = true;
        const uint32_t mT = 2048u, nh = 4u, HC_H = c.hc_hidden(), R = c.hc_lowrank, SHF = c.shared_inter, J = c.topk;
        const uint64_t arena = m_.w_.arena().address();
        auto WL = [&](const char* part) { return arena + m_.w_.at(LwPfM(0, part)).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
        auto time1 = [&](const char* nm, auto&& fn) {
            DirectPlan P(*rt_); fn(P); P.prepare(); P.run();
            const auto s0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 5; ++r) P.run();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count() / 5.0;
            std::fprintf(stderr, "  [pf_a1_sub T=8192] %-22s %.3f ms (x40 = %.1f ms)\n", nm, ms, ms * 40.0);
        };
        time1("row_quant_f8(8192)", [&](DirectPlan& P) {
            const DirectTpcTensor t[] = {pttm(pf_.hn, bf, {HC_H, T}), pttm(pf_.x_f8, f8, {HC_H, T}), pttm(pf_.x_sc, f32, {64, T})};
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        });
        time1("mme:mhc_down_f8", [&](DirectPlan& P) {
            const auto& m = mme_.at("p_hc_down_2048_f8");
            for (uint32_t h = 0; h < nh; ++h)
                P.add_mme(m, pf_.x_f8 + uint64_t(h) * mT * HC_H, fp8_q_addr(LwPfM(0, "mhc.down")), pf_.hc_d0 + uint64_t(h) * mT * R * 2, 0, -1, 0, -1);
        });
        time1("tpc:hc_silu_qtr_q8", [&](DirectPlan& P) {
            const DirectTpcTensor t[] = {pttm(pf_.hc_d0, bf, {R, T}), pttm(pf_.x_sc, f32, {64, T}), pttm(fp8_sint_addr(LwPfM(0, "mhc.down"), false), f32, {R}), pttm(pf_.hc_d1, f8, {R, T}), pttm(pf_.x_sc, f32, {64, T})};
            P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        });
        time1("mme:mhc_up_f8", [&](DirectPlan& P) {
            const auto& m = mme_.at("p_hc_up_2048_f8");
            for (uint32_t h = 0; h < nh; ++h)
                P.add_mme(m, pf_.hc_d1 + uint64_t(h) * mT * R, fp8_q_addr(LwPfM(0, "mhc.up")), pf_.hc_u + uint64_t(h) * mT * HC_H * 2, 0, -1, 0, -1);
        });
        time1("tpc:hc_mix_q8_f8s", [&](DirectPlan& P) {
            const int32_t wbf = 1;
            const DirectTpcTensor t[] = {pttm(pf_.hn, bf, {HC_H, T}), pttm(pf_.hc_u, bf, {HC_H, T}), pttm(pf_.x_sc, f32, {64, T}), pttm(fp8_snat_bf16_addr(LwPfM(0, "mhc.up"), false), bf, {HC_H}), pttm(pf_.x_in, bf, {H, T}), pttm(pf_.x_f8, f8, {H, T}), pttm(pf_.x_sc, f32, {64, T})};
            P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, psrfm(wbf), {T, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        });
        time1("mme:mhc_inj(bf16)", [&](DirectPlan& P) {
            const auto& m = mme_.at("p_hc_inj_2048");
            for (uint32_t h = 0; h < nh; ++h)
                P.add_mme(m, pf_.hn + uint64_t(h) * mT * HC_H * 2, WL("mhc.inj"), pf_.inj_raw + uint64_t(h) * mT * c.hc_count * 2, 0, -1, 0, -1);
        });
        time1("mme:mlp_gsh_f8", [&](DirectPlan& P) {
            const auto& m = mme_.at("p_mlp_gsh_2048_f8");
            for (uint32_t h = 0; h < nh; ++h)
                P.add_mme(m, pf_.x_f8 + uint64_t(h) * mT * H, fp8_q_addr(LwPfM(0, "mlp.gate_sh")), pf_.mlp_gsh + uint64_t(h) * mT * (E + 2 * SHF) * 2, 0, -1, 0, -1);
        });
        time1("tpc:route256_hist", [&](DirectPlan& P) {
            const int32_t u8 = 1;
            const DirectTpcTensor t[] = {pttm(pf_.mlp_gsh, bf, {E + 2 * SHF, T}), pttm(fp8_sint_addr(LwPfM(0, "mlp.gate_sh"), false), f32, {E + 2 * SHF}), pttm(pf_.x_sc, f32, {64, T}), pttm(pf_.ctrl, i32, {1}), pttm(pf_.mlp_idx, i32, {J, T}), pttm(pf_.mlp_rw, f32, {J, T}), pttm(pf_.hist, i32, {E, 24})};
            P.add_tpc_grid(isa_.at("q4m_route256_hist_gaudi2"), t, psrfm(u8), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        });
    }
    const auto ta1 = std::chrono::steady_clock::now();
    DirectPlan& pa1 = get_pf_plan_a1(L, bi, h_mid, hn_ready, hn_q8_ready);
    DirectPlan& pa2 = get_pf_plan_a2(L, bi);
    pa1.run();
    pf_last_a1_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta1).count();

    // ---- Stage 2: Launch Plan A2 ASYNC IMMEDIATELY (cached per layer -> ZERO flush_patches!) while PDMA downloads cnt[256] + CPU packs ECBs! ----
    const auto th0 = std::chrono::steady_clock::now();
    DirectPlan* pa2_ptr = &pa2;
    const uint32_t pa2_fl = rt_->submit_chain(std::span<DirectPlan* const>(&pa2_ptr, 1));

    rt_->pdma_d2h_sync(pf_.cnt, pf_host_cnt_.data(), E * sizeof(int32_t));

    std::array<uint32_t, 256> exp_base{};
    std::array<int32_t, 256> active_raw{};
    uint32_t n_act = 0, r_tot = 0;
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
        rt_->wait_chain(pa2_fl);
        throw std::runtime_error("q4m_dprefill: flat rows overflow (" + std::to_string(r_tot) + ")");
    }
    DirectPlan& sw = get_pf_swiglu_plan(L, bi);
    DirectPlan& cb = get_pf_combine_plan(L, bi, h_mid, h_out, valid_t, emit_next_ahc_hn);
    if (n_act == 0) {
        rt_->wait_chain(pa2_fl);
        sw.run();
        cb.run();
        return;
    }

    const uint32_t b13 = pf_fp8_moe_ ? pf_b13_fp8_ : kPfB13;
    const uint32_t b2  = pf_fp8_moe_ ? pf_b2_fp8_  : kPfB2;
    const uint64_t w13_eb = pf_fp8_moe_ ? kPfW13ExpBytesFp8 : kPfW13ExpBytes;
    const uint64_t w2_eb  = pf_fp8_moe_ ? kPfW2ExpBytesFp8  : kPfW2ExpBytes;
    const uint64_t a_es   = pf_fp8_moe_ ? 1ull : 2ull;
    const MmeTemplate* const* bgt_tbl = pf_fp8_moe_ ? pf_bgt_f8_ : pf_bgt_;
    const MmeTemplate* const* bdt_tbl = pf_fp8_moe_ ? pf_bdt_f8_ : pf_bdt_;

    const uint32_t n_b13 = (n_act + b13 - 1u) / b13;
    const uint32_t n_b2  = (n_act + b2  - 1u) / b2;
    const uint32_t nc13  = (n_b13 + kPfStepsPerChunk - 1u) / kPfStepsPerChunk;
    const uint32_t nc2   = (n_b2  + kPfStepsPerChunk - 1u) / kPfStepsPerChunk;

    std::vector<DirectPlan*> w13_ptrs(nc13), w2_ptrs(nc2);
    for (uint32_t ci = 0; ci < nc13; ++ci) w13_ptrs[ci] = &get_pf_w13_chunk(L, ci);
    for (uint32_t ci = 0; ci < nc2; ++ci)  w2_ptrs[ci]  = &get_pf_w2_chunk(L, ci);

    // Greedy LPT per-step row-load balancing (100% bit-exact!): ensures EVERY double-buffered step has
    // equal MME rows -> 100% MME || deq overlap (eliminates tiny-step MME starvation & huge-step deq starvation),
    // then sorts within each step by pf_tile_bucket ascending to keep QMAN ECB diffs tiny!
    static const bool pf_bal = !(std::getenv("G2E_Q4M_PF_BAL") && std::string(std::getenv("G2E_Q4M_PF_BAL")) == "0");
    std::array<int32_t, kPfE13Count> e13_sched{};
    std::array<int32_t, kPfE2Count>  e2_sched{};
    e13_sched.fill(-1);
    e2_sched.fill(-1);
    if (pf_bal) {
        std::sort(active_raw.begin(), active_raw.begin() + n_act, [&](int32_t a, int32_t b) {
            return pf_host_cnt_[uint32_t(a)] > pf_host_cnt_[uint32_t(b)];
        });
        auto build_lpt = [&](int32_t* dst, uint32_t n_steps, uint32_t per_step) {
            std::array<uint32_t, 64> s_rows{}, s_cnt{};
            for (uint32_t i = 0; i < n_act; ++i) {
                const int32_t e = active_raw[i];
                const uint32_t rw = pf_alloc_rows(uint32_t(pf_host_cnt_[uint32_t(e)]));
                uint32_t best = 0, best_r = UINT32_MAX;
                for (uint32_t s = 0; s < n_steps; ++s) {
                    if (s_cnt[s] < per_step && s_rows[s] < best_r) {
                        best_r = s_rows[s];
                        best = s;
                    }
                }
                dst[best * per_step + s_cnt[best]++] = e;
                s_rows[best] += rw;
            }
            for (uint32_t s = 0; s < n_steps; ++s) {
                int32_t* base = dst + s * per_step;
                std::sort(base, base + s_cnt[s], [&](int32_t a, int32_t b) {
                    return pf_tile_bucket(uint32_t(pf_host_cnt_[uint32_t(a)])) <
                           pf_tile_bucket(uint32_t(pf_host_cnt_[uint32_t(b)]));
                });
            }
        };
        build_lpt(e13_sched.data(), n_b13, b13);
        build_lpt(e2_sched.data(),  n_b2,  b2);
    } else {
        std::array<uint32_t, 11> boff{};
        for (uint32_t b = 1; b < 11; ++b) boff[b] = boff[b - 1] + bcnt[b - 1];
        for (uint32_t i = 0; i < n_act; ++i) {
            const int32_t e = active_raw[i];
            const uint32_t b = pf_tile_bucket(uint32_t(pf_host_cnt_[uint32_t(e)]));
            const uint32_t p = boff[b]++;
            e13_sched[p] = e;
            e2_sched[p]  = e;
        }
    }

    pf_dyn_->reset();
    const uint32_t sob_e_abs = rt_->sob_base() + uint32_t(kPfSobMmeE);
    const uint32_t sob_o_abs = rt_->sob_base() + uint32_t(kPfSobMmeO);
    const uint64_t xq_base   = pf_xq_.address();
    const uint64_t guy_base  = pf_gu_y_.address();
    const uint64_t aq_base   = pf_aq_.address();

    std::vector<DirectMmeJob> jobs;
    jobs.reserve(64);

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
            for (uint32_t k = 0; k < b13; ++k) {
                const uint32_t idx = gb * b13 + k;
                const int32_t e = e13_sched[idx];
                pf_host_e_lists_[idx] = e;
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * w13_eb;
                uint32_t row = exp_base[uint32_t(e)];
                emit_pf_tiles(uint32_t(pf_host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = xq_base  + uint64_t(row) * H * a_es;
                    const uint64_t c_addr = guy_base + uint64_t(row) * (2 * F) * 2ull;
                    jobs.push_back({bgt_tbl[pf_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = pf_dyn_->set_stage(gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kPfStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kPfStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kPfStepsPerChunk) | (m >= 2 ? (1ull << (kPfStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    chain.push_back(&sw);

    for (uint32_t ci = 0; ci < nc2; ++ci) {
        const uint32_t b0 = ci * kPfStepsPerChunk;
        const uint32_t m = std::min<uint32_t>(kPfStepsPerChunk, n_b2 - b0);
        DirectPlan& ch = *w2_ptrs[ci];

        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = pf_sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < b2; ++k) {
                const uint32_t idx = gb * b2 + k;
                const int32_t e = e2_sched[idx];
                pf_host_e_lists_[kPfE13Count + idx] = e;
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * w2_eb;
                uint32_t row = exp_base[uint32_t(e)];
                emit_pf_tiles(uint32_t(pf_host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = aq_base  + uint64_t(row) * F * a_es;
                    const uint64_t c_addr = guy_base + uint64_t(row) * H * 2ull;
                    jobs.push_back({bdt_tbl[pf_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = pf_dyn_->set_stage(kPfDynBaseW2 + gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kPfStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kPfStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kPfStepsPerChunk) | (m >= 2 ? (1ull << (kPfStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    chain.push_back(&cb);

    // Upload e13/e2 + dynamic MME ECBs CONCURRENTLY with pa2 (pa2 never reads pf_.e13 or pf_dyn_!) -> hides PDMA H2D!
    const uint32_t e_bytes = uint32_t((kPfE13Count + n_b2 * b2) * 4u);
    const std::tuple<const void*, uint64_t, uint32_t> extra_xfers[] = {
        {pf_host_e_lists_.data(), pf_.e13, e_bytes},
    };
    pf_dyn_->upload_with_extra(extra_xfers);
    rt_->wait_chain(pa2_fl);
    pf_last_host_ms_  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
    if (pf_prof && (L == 0 || L == 3)) {
        const auto tw13_0 = std::chrono::steady_clock::now();
        std::vector<DirectPlan*> c_w13(w13_ptrs.begin(), w13_ptrs.end());
        const double ms_w13 = rt_->run_chain(c_w13) * 1e-3;
        std::vector<DirectPlan*> c_sw = {&sw};
        const double ms_sw = rt_->run_chain(c_sw) * 1e-3;
        std::vector<DirectPlan*> c_w2(w2_ptrs.begin(), w2_ptrs.end());
        const double ms_w2 = rt_->run_chain(c_w2) * 1e-3;
        std::vector<DirectPlan*> c_cb = {&cb};
        const double ms_cb = rt_->run_chain(c_cb) * 1e-3;
        pf_last_chain_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw13_0).count();
        std::fprintf(stderr, "  [pf_moe L%02u T=%u vt=%u act=%u rtot=%u] a1=%.3f host+a2+up=%.3f | w13=%.3f sw=%.3f w2=%.3f cb=%.3f (chain=%.3f) ms\n",
                     L, T, valid_t, n_act, r_tot, pf_last_a1_ms_, pf_last_host_ms_, ms_w13, ms_sw, ms_w2, ms_cb, pf_last_chain_ms_);
    } else {
        pf_last_chain_ms_ = rt_->run_chain(chain) * 1e-3;
    }
}

DirectPlan& Qwen4MoeDirect::get_pfg_init_plan(uint64_t ssm_in_addr) {
    if (!pfg_init_plan_) {
        const auto bf = DType::BF16, f32 = DType::F32;
        auto P = std::make_unique<DirectPlan>(*rt_);
        const int32_t mode0 = 0;
        const DirectTpcTensor t[] = {
            pttm(ssm_in_addr, f32, {128, 128, 32}),
            pttm(pfg_s_eo_, f32, {128, 128, 32}),
            pttm(pfg_gl_, f32, {32}),
            pttm(pfg_ds_, bf, {128, 128, 32}),
            pttm(pfg_sb_[0], bf, {128, 128, 32}),
        };
        const int tags[] = {0, -1, -1, -1, -1};
        P->add_tpc_grid(isa_.at("q4m_pf_gdn_sram_upd_gaudi2"), t, psrfm(mode0), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xf, tags);
        prepare_plan(*P, 4);
        pfg_init_plan_ = std::move(P);
    }
    pfg_init_plan_->patch_addr(0, ssm_in_addr);
    return *pfg_init_plan_;
}

DirectPlan& Qwen4MoeDirect::get_pfg_fini_plan(uint64_t ssm_out_addr, uint64_t out_c_tail_addr) {
    if (!pfg_fini_plan_) {
        const auto bf = DType::BF16, f32 = DType::F32;
        const uint32_t rows = pf_gdn_c128_ ? 4096u : 2048u;
        const int32_t flags = pf_gdn_c128_ ? (2 | 4) : 2;
        const uint32_t cmd  = pf_gdn_c128_ ? 0xa : 0xf;
        const int32_t mode2 = 2;
        auto P = std::make_unique<DirectPlan>(*rt_);
        const DirectTpcTensor t_sa[] = {
            pttm(pfg_u_, bf, {128, rows}),
            pttm(pfg_ws_, bf, {128, rows}),
            pttm(pfg_delta_, bf, {128, rows}),
            pttm(pfg_o1_[1], bf, {128, rows}),
            pttm(pfg_o2_[1], bf, {128, rows}),
            pttm(out_c_tail_addr, bf, {128, rows}),
        };
        const int sa_tags[] = {-1, -1, -1, -1, -1, 0};
        P->add_tpc_grid(isa_.at("q4m_pf_gdn_sub_add_bf16_gaudi2"), t_sa, psrfm(flags), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, cmd, sa_tags);

        const DirectTpcTensor t_upd[] = {
            pttm(ssm_out_addr, f32, {128, 128, 32}),
            pttm(pfg_s_eo_, f32, {128, 128, 32}),
            pttm(pfg_gl_, f32, {32}),
            pttm(pfg_ds_, bf, {128, 128, 32}),
            pttm(pfg_sb_[0], bf, {128, 128, 32}),
        };
        const int upd_tags[] = {1, -1, -1, -1, -1};
        P->add_tpc_grid(isa_.at("q4m_pf_gdn_sram_upd_gaudi2"), t_upd, psrfm(mode2), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, cmd, upd_tags);
        prepare_plan(*P, 4);
        pfg_fini_plan_ = std::move(P);
    }
    pfg_fini_plan_->patch_addr(0, out_c_tail_addr);
    pfg_fini_plan_->patch_addr(1, ssm_out_addr);
    return *pfg_fini_plan_;
}

void Qwen4MoeDirect::build_pf_gdn_plans() {
    if (pf_gdn_plans_built_) return;
    const auto bf = DType::BF16, f32 = DType::F32;
    const uint64_t isa_sa  = isa_.at("q4m_pf_gdn_sub_add_bf16_gaudi2");
    const uint64_t isa_upd = isa_.at("q4m_pf_gdn_sram_upd_gaudi2");

    if (pf_gdn_c128_) {
        // 2a. Exact Non-PP In-SRAM C=128 BODY plans [0..7]: 2 super-blocks x 4 C=128 pairs = 16 C=64 chunks!
        // 100% barrier-safe (zero races on o1/o2/pairs/gl_m, cos >= 0.9737 PASS at T=1024!).
        const auto& t_mck   = mme_.at("p_gdn_m_ck_32");
        const auto& t_o264  = mme_.at("p_gdn_o2_32");
        const auto& t_ws128 = mme_.at("p_gdn_ws_128");
        const auto& t_ds128 = mme_.at("p_gdn_ds_128");
        const auto& t_o2128 = mme_.at("p_gdn_o2_128");
        const uint64_t isa_mrg = isa_.at("q4m_pf_gdn_merge128_sram_gaudi2");
        const uint32_t s_mck = t_mck.signal_count, s_o264 = t_o264.signal_count;
        const uint32_t s_ws128 = t_ws128.signal_count, s_ds128 = t_ds128.signal_count, s_o2128 = t_o2128.signal_count;

        constexpr int kSobCba = 0, kSobL1M = 1, kSobMerged = 2, kSobWs = 3;
        constexpr int kSobDelta = 4, kSobDs = 5, kSobS = 6;

        if (!pf_gdn_c128_pp_) for (uint32_t c = 0; c < 8u; ++c) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            uint32_t c_cba = 0, c_l1m = 0, c_mrg = 0, c_ws = 0, c_delta = 0, c_ds = 0, c_s = 0;

            for (uint32_t sb = 0; sb < 2u; ++sb) {
                const uint32_t c0 = c * 16u + sb * 8u;
                // Stage A: 4 pairs L1 Schur MMEs (m_cba, m_dq -> m_cu, m_cw).
                // For sb==1, pfg_m_cba_ & pfg_m_dq_ ([31..33 MiB)) are 100% disjoint from Stage C -> overlap with sb=0's sram_upd!
                // Only m_cu waits on kSobCba (which includes sb=0 k=3's t_o2128!) and m_cw waits on kSobS (sram_upd finished reading ds!).
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
                    const uint64_t ob = oa + (512ull << 10);
                    P->add_mme(t_mck, pfg_w_ + ob, pfg_kd_ + oa, pfg_m_cba_ + uint64_t(k) * (256ull << 10),
                               0, -1, 0u, kSobCba);
                    c_cba += s_mck;
                }
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
                    const uint64_t ob = oa + (512ull << 10);
                    P->add_mme(t_mck, pfg_qd_ + ob, pfg_kd_ + oa, pfg_m_dq_ + uint64_t(k) * (256ull << 10),
                               0, -1, 0u, kSobL1M);
                    c_l1m += s_mck;
                }
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
                    P->add_mme(t_o264, pfg_m_cba_ + uint64_t(k) * (256ull << 10), pfg_u_ + oa,
                               pfg_m_cu_ + uint64_t(k) * (512ull << 10), 0,
                               k == 0u ? kSobCba : -1, k == 0u ? c_cba : 0u, kSobL1M);
                    c_l1m += s_o264;
                }
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
                    P->add_mme(t_o264, pfg_m_cba_ + uint64_t(k) * (256ull << 10), pfg_w_ + oa,
                               pfg_m_cw_ + uint64_t(k) * (512ull << 10), 0,
                               (sb > 0u && k == 0u) ? kSobS : -1, (sb > 0u && k == 0u) ? c_s : 0u, kSobL1M);
                    c_l1m += s_o264;
                }
                // Stage B: 24-TPC merge128 (4 pairs -> 20 MiB pfg_pairs_ + 512B pfg_gl_m_)
                {
                    const uint64_t off512 = uint64_t(c0) * (512ull << 10);
                    const uint64_t off256 = uint64_t(c0) * (256ull << 10);
                    const uint64_t off_gl = uint64_t(c0) * 128ull;
                    const DirectTpcTensor t_mrg[] = {
                        pttm(pfg_u_       + off512, bf,  {128, 64, 32, 8}),
                        pttm(pfg_w_       + off512, bf,  {128, 64, 32, 8}),
                        pttm(pfg_qd_      + off512, bf,  {128, 64, 32, 8}),
                        pttm(pfg_kd_      + off512, bf,  {128, 64, 32, 8}),
                        pttm(pfg_p_intra_ + off256, bf,  {128, 32, 32, 8}),
                        pttm(pfg_gl_      + off_gl, f32, {32, 8}),
                        pttm(pfg_m_dq_,             bf,  {128, 32, 32, 4}),
                        pttm(pfg_m_cu_,             bf,  {128, 64, 32, 4}),
                        pttm(pfg_m_cw_,             bf,  {128, 64, 32, 4}),
                        pttm(pfg_pairs_,            bf,  {128, 128, 32, 20}),
                        pttm(pfg_gl_m_,             f32, {32, 4}),
                    };
                    P->add_tpc_grid(isa_mrg, t_mrg, {}, {24, 1, 1, 1, 1}, 0, 24, kSobL1M, c_l1m, kSobMerged, 0x2);
                    c_mrg += 24u;
                }
                // Stage C: 4 sequential C=128 steps in SRAM!
                for (uint32_t k = 0; k < 4u; ++k) {
                    const uint32_t p    = c * 8u + sb * 4u + k;
                    const uint32_t cur  = k & 1u, nxt = cur ^ 1u;
                    const uint64_t pb   = pfg_pairs_ + uint64_t(k) * (5ull << 20);
                    const uint64_t u_m  = pb + (0ull << 20), w_m  = pb + (1ull << 20);
                    const uint64_t qd_m = pb + (2ull << 20), kd_m = pb + (3ull << 20), p_m = pb + (4ull << 20);

                    P->add_mme(t_ws128, w_m, pfg_sb_[cur], pfg_ws_, 0,
                               k == 0u ? kSobMerged : kSobS, k == 0u ? c_mrg : c_s, kSobWs);
                    c_ws += s_ws128;
                    P->add_mme(t_ws128, qd_m, pfg_sb_[cur], pfg_o1_[cur], 0, -1, 0u, -1);

                    const int32_t flags = (p == 0u) ? 1 : (3 | 4);
                    const uint64_t out_prev = (p > 0u) ? (pfg_out_c_ + uint64_t(2u * (p - 1u)) * (512ull << 10)) : pfg_out_c_;
                    const DirectTpcTensor t_sa[] = {
                        pttm(u_m,          bf, {128, 4096}),
                        pttm(pfg_ws_,      bf, {128, 4096}),
                        pttm(pfg_delta_,   bf, {128, 4096}),
                        pttm(pfg_o1_[nxt], bf, {128, 4096}),
                        pttm(pfg_o2_[nxt], bf, {128, 4096}),
                        pttm(out_prev,     bf, {128, 4096}),
                    };
                    P->add_tpc_grid(isa_sa, t_sa, psrfm(flags), {24, 1, 1, 1, 1}, 0, 24, kSobWs, c_ws, kSobDelta, 0x2);
                    c_delta += 24u;

                    P->add_mme(t_ds128, pfg_delta_, kd_m, pfg_ds_, 0, kSobDelta, c_delta, kSobDs);
                    c_ds += s_ds128;
                    const bool sb0_last = (sb == 0u && k == 3u);
                    P->add_mme(t_o2128, p_m, pfg_delta_, pfg_o2_[cur], 0, -1, 0u, sb0_last ? kSobCba : -1);
                    if (sb0_last) c_cba += s_o2128;

                    const int32_t mode1 = 1;
                    const DirectTpcTensor t_upd[] = {
                        pttm(pfg_u_, f32, {128, 128, 32}),
                        pttm(pfg_s_eo_, f32, {128, 128, 32}),
                        pttm(pfg_gl_m_ + uint64_t(k) * 128ull, f32, {32}),
                        pttm(pfg_ds_, bf, {128, 128, 32}),
                        pttm(pfg_sb_[nxt], bf, {128, 128, 32}),
                    };
                    const bool is_end = (sb == 1u && k == 3u);
                    P->add_tpc_grid(isa_upd, t_upd, psrfm(mode1), {24, 1, 1, 1, 1}, 0, 24,
                                    kSobDs, c_ds, is_end ? -1 : kSobS, 0x2);
                    if (!is_end) c_s += 24u;
                }
            }
            prepare_plan(*P, 4);
            pfg_body_[c] = std::move(P);
        }

        pf_gdn_plans_built_ = true;
        return;
    }

    // 2b. Fallback C=64 BODY plans [0..7]: 16 steps each (128 steps total for T=8192), ZERO runtime patches!
    const auto& t_ws = mme_.at("p_gdn_ws_32");
    const auto& t_ds = mme_.at("p_gdn_ds_32");
    const auto& t_o2 = mme_.at("p_gdn_o2_32");
    const uint32_t s_ws = t_ws.signal_count, s_ds = t_ds.signal_count;
    constexpr int kSobWs = 0, kSobO1 = 1, kSobDelta = 2, kSobDs = 3, kSobO2 = 4, kSobS = 5;
    for (uint32_t c = 0; c < 8u; ++c) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        uint32_t c_ws = 0, c_delta = 0, c_ds = 0, c_s = 0;
        for (uint32_t s = 0; s < 16u; ++s) {
            const uint32_t i = c * 16u + s;
            const uint64_t off512 = uint64_t(i) * (512ull << 10);
            const uint64_t off256 = uint64_t(i) * (256ull << 10);
            const uint64_t off_gl = uint64_t(i) * 128ull;
            const uint32_t cur = i & 1u, nxt = cur ^ 1u;

            // MME: ws = w[i] @ Sb[cur]^T (waits SOB_S for s > 0), then o1 = qd[i] @ Sb[cur]^T (merged, 0 wait!)
            P->add_mme(t_ws, pfg_w_ + off512, pfg_sb_[cur], pfg_ws_, 0,
                       s > 0 ? kSobS : -1, s > 0 ? c_s : 0u, kSobWs);
            c_ws += s_ws;
            P->add_mme(t_ws, pfg_qd_ + off512, pfg_sb_[cur], pfg_o1_[cur], 0, -1, 0u, kSobO1);

            // TPC (overlaps o1!): delta = u[i] - ws  (+ out_c[i-1] = o1[nxt] + o2[nxt] when i > 0)
            const int32_t flags = (i == 0u) ? 1 : 3;
            const uint64_t out_prev = (i > 0u) ? (pfg_out_c_ + uint64_t(i - 1u) * (512ull << 10)) : pfg_out_c_;
            const DirectTpcTensor t_sa[] = {
                pttm(pfg_u_ + off512, bf, {128, 2048}),
                pttm(pfg_ws_, bf, {128, 2048}),
                pttm(pfg_delta_, bf, {128, 2048}),
                pttm(pfg_o1_[nxt], bf, {128, 2048}),
                pttm(pfg_o2_[nxt], bf, {128, 2048}),
                pttm(out_prev, bf, {128, 2048}),
            };
            P->add_tpc_grid(isa_sa, t_sa, psrfm(flags), {24, 1, 1, 1, 1}, 0, 24, kSobWs, c_ws, kSobDelta, 0x2);
            c_delta += 24u;

            // MME: ds = delta^T @ kd[i] (waits SOB_DELTA), then o2 = p_intra[i] @ delta (merged, 0 wait!)
            P->add_mme(t_ds, pfg_delta_, pfg_kd_ + off512, pfg_ds_, 0, kSobDelta, c_delta, kSobDs);
            c_ds += s_ds;
            P->add_mme(t_o2, pfg_p_intra_ + off256, pfg_delta_, pfg_o2_[cur], 0, -1, 0u, (s == 15u) ? -1 : kSobO2);

            // TPC (overlaps o2!): S_eo = S_eo * gl[i] + ds; Sb[nxt] = bf16(S_eo)
            const int32_t mode1 = 1;
            const DirectTpcTensor t_upd[] = {
                pttm(pfg_u_, f32, {128, 128, 32}),
                pttm(pfg_s_eo_, f32, {128, 128, 32}),
                pttm(pfg_gl_ + off_gl, f32, {32}),
                pttm(pfg_ds_, bf, {128, 128, 32}),
                pttm(pfg_sb_[nxt], bf, {128, 128, 32}),
            };
            P->add_tpc_grid(isa_upd, t_upd, psrfm(mode1), {24, 1, 1, 1, 1}, 0, 24,
                            kSobDs, c_ds, (s == 15u) ? -1 : kSobS, 0x2);
            if (s < 15u) c_s += 24u;
        }
        prepare_plan(*P, 4);
        pfg_body_[c] = std::move(P);
    }

    pf_gdn_plans_built_ = true;
}

DirectPlan& Qwen4MoeDirect::get_pfg_pp_plan(uint32_t c, bool is_last) {
    const auto key = std::make_pair(c, is_last);
    if (auto it = pfg_pp_plans_.find(key); it != pfg_pp_plans_.end()) return *it->second;
    const auto& t_mck   = mme_.at("p_gdn_m_ck_32");
    const auto& t_o264  = mme_.at("p_gdn_o2_32");
    const auto& t_ws128 = mme_.at("p_gdn_ws_128");
    const auto& t_ds128 = mme_.at("p_gdn_ds_128");
    const auto& t_o2128 = mme_.at("p_gdn_o2_128");
    const uint64_t isa_sa  = isa_.at("q4m_pf_gdn_sub_add_bf16_gaudi2");
    const uint64_t isa_upd = isa_.at("q4m_pf_gdn_sram_upd_gaudi2");
    const uint64_t isa_mrg = isa_.at("q4m_pf_gdn_merge128_sram_gaudi2");
    const uint32_t s_mck = t_mck.signal_count, s_o264 = t_o264.signal_count;
    const uint32_t s_ws128 = t_ws128.signal_count, s_ds128 = t_ds128.signal_count;
    const auto bf = DType::BF16, f32 = DType::F32;

    // Disjoint-SRAM Ping-Pong C=128 Body Plan (4 super-blocks = 8 C=128 pairs = 16 C=64 chunks per plan):
    // - Fits well inside DirectPlan monitor pool (<=42 MME, <=600 TPC monitors).
    // - Stage A(gsb+1) (m_cba, m_dq, m_cu, m_cw in disjoint [31..34 MiB)) hides behind Stage C(gsb) k=0 TPCs.
    // - Stage B(gsb+1) (merge128 n_pairs=2 -> disjoint pairs[slot^1]) overlaps Stage C(gsb) k=1 MMEs (ds128 + o2128).
    // - Dedicated kSobS0 (ONLY sram_upd k=0 -> ws128 k=1) vs kSobS1 (merge128 + sram_upd k=1 -> ws128 next k=0):
    //   ZERO credit-stealing, ZERO data races!
    // - Plan c (when !is_last) prefetches Stage A+B for plan c+1's first super-block into slot 0 -> 0 inter-plan prologue!
    constexpr int kSobCba = 0, kSobL1M = 1, kSobWs = 2, kSobDelta = 3, kSobDs = 4, kSobS0 = 5, kSobS1 = 6;

    auto P = std::make_unique<DirectPlan>(*rt_);
    uint32_t c_cba = 0, c_l1m = 0, c_ws = 0, c_delta = 0, c_ds = 0, c_s0 = 0, c_s1 = 0;

    auto emit_stage_a_cba_dq = [&](uint32_t gsb) {
        const uint32_t c0 = gsb * 4u;
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
            const uint64_t ob = oa + (512ull << 10);
            P->add_mme(t_mck, pfg_w_ + ob, pfg_kd_ + oa, pfg_m_cba_ + uint64_t(k) * (256ull << 10),
                       0, -1, 0u, kSobCba);
            c_cba += s_mck;
        }
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
            const uint64_t ob = oa + (512ull << 10);
            P->add_mme(t_mck, pfg_qd_ + ob, pfg_kd_ + oa, pfg_m_dq_ + uint64_t(k) * (256ull << 10),
                       0, -1, 0u, kSobL1M);
            c_l1m += s_mck;
        }
    };
    auto emit_stage_a_cucw = [&](uint32_t gsb) {
        const uint32_t c0 = gsb * 4u;
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
            // Dedicated MME fence_id=2 for kSobCba prevents early m_cba completion from adding
            // a credit to MME fence_id=3 while ds128(k=0) is still waiting on kSobDelta!
            P->add_mme(t_o264, pfg_m_cba_ + uint64_t(k) * (256ull << 10), pfg_u_ + oa,
                       pfg_m_cu_ + uint64_t(k) * (512ull << 10), 0,
                       k == 0u ? kSobCba : -1, k == 0u ? c_cba : 0u, kSobL1M, {-1, -1, -1, -1},
                       k == 0u ? 2 : -1);
            c_l1m += s_o264;
        }
        for (uint32_t k = 0; k < 2u; ++k) {
            const uint64_t oa = uint64_t(c0 + 2u * k) * (512ull << 10);
            P->add_mme(t_o264, pfg_m_cba_ + uint64_t(k) * (256ull << 10), pfg_w_ + oa,
                       pfg_m_cw_ + uint64_t(k) * (512ull << 10), 0, -1, 0u, kSobL1M);
            c_l1m += s_o264;
        }
    };
    auto emit_stage_b_merge = [&](uint32_t gsb, int sig_sob, bool wait_l1m) {
        const uint32_t c0   = gsb * 4u;
        const uint32_t slot = gsb & 1u;
        const uint64_t off512 = uint64_t(c0) * (512ull << 10);
        const uint64_t off256 = uint64_t(c0) * (256ull << 10);
        const uint64_t off_gl = uint64_t(c0) * 128ull;
        const DirectTpcTensor t_mrg[] = {
            pttm(pfg_u_       + off512, bf,  {128, 64, 32, 4}),
            pttm(pfg_w_       + off512, bf,  {128, 64, 32, 4}),
            pttm(pfg_qd_      + off512, bf,  {128, 64, 32, 4}),
            pttm(pfg_kd_      + off512, bf,  {128, 64, 32, 4}),
            pttm(pfg_p_intra_ + off256, bf,  {128, 32, 32, 4}),
            pttm(pfg_gl_      + off_gl, f32, {32, 4}),
            pttm(pfg_m_dq_,             bf,  {128, 32, 32, 2}),
            pttm(pfg_m_cu_,             bf,  {128, 64, 32, 2}),
            pttm(pfg_m_cw_,             bf,  {128, 64, 32, 2}),
            pttm(pfg_pairs_pp_[slot],   bf,  {128, 128, 32, 10}),
            pttm(pfg_gl_m_pp_[slot],    f32, {32, 2}),
        };
        // Pipelined merge128(gsb+1) runs in strict TPC FIFO after sub_add(k=1), which waited on ws128(k=1),
        // which itself ran strictly after m_dq/m_cu/m_cw(gsb+1) on MME! Using wait_sob=-1 avoids arming an
        // early kSobL1M monitor on shared TPC fence_id=3 that would steal sub_add(k=1)'s fence credit!
        P->add_tpc_grid(isa_mrg, t_mrg, {}, {24, 1, 1, 1, 1}, 0, 24,
                        wait_l1m ? kSobL1M : -1, wait_l1m ? c_l1m : 0u, sig_sob, 0x2);
        if (sig_sob == kSobS1) c_s1 += 24u;
    };

    // Prologue ONLY on plan c == 0 (plans c > 0 already have slot 0 filled by plan c - 1!)
    if (c == 0u) {
        emit_stage_a_cba_dq(0u);
        emit_stage_a_cucw(0u);
        emit_stage_b_merge(0u, kSobS1, true);
    }

    // 4 super-blocks per plan (slot = sb & 1 -> 0, 1, 0, 1; next plan's sb=0 always lands in slot 0!)
    for (uint32_t sb = 0; sb < 4u; ++sb) {
        const uint32_t gsb = c * 4u + sb;
        const uint32_t slot = sb & 1u;
        const bool is_plan_end = (sb == 3u);
        const bool has_next_global = !(is_last && is_plan_end);

        // Pair k=0 (cur=0, nxt=1)
        {
            const uint32_t p    = gsb * 2u;
            const uint64_t pb   = pfg_pairs_pp_[slot];
            const uint64_t u_m  = pb + (0ull << 20), w_m  = pb + (1ull << 20);
            const uint64_t qd_m = pb + (2ull << 20), kd_m = pb + (3ull << 20), p_m = pb + (4ull << 20);

            const bool wait_s = (c == 0u || sb > 0u);
            P->add_mme(t_ws128, w_m,  pfg_sb_[0], pfg_ws_,    0, wait_s ? kSobS1 : -1, wait_s ? c_s1 : 0u, kSobWs);
            c_ws += s_ws128;
            P->add_mme(t_ws128, qd_m, pfg_sb_[0], pfg_o1_[0], 0, -1, 0u, -1);

            const int32_t flags = (p == 0u) ? 1 : (3 | 4);
            const uint64_t out_prev = (p > 0u) ? (pfg_out_c_ + uint64_t(2u * (p - 1u)) * (512ull << 10)) : pfg_out_c_;
            const DirectTpcTensor t_sa[] = {
                pttm(u_m,        bf, {128, 4096}),
                pttm(pfg_ws_,    bf, {128, 4096}),
                pttm(pfg_delta_, bf, {128, 4096}),
                pttm(pfg_o1_[1], bf, {128, 4096}),
                pttm(pfg_o2_[1], bf, {128, 4096}),
                pttm(out_prev,   bf, {128, 4096}),
            };
            P->add_tpc_grid(isa_sa, t_sa, psrfm(flags), {24, 1, 1, 1, 1}, 0, 24, kSobWs, c_ws, kSobDelta, 0x2);
            c_delta += 24u;

            if (has_next_global) emit_stage_a_cba_dq(gsb + 1u);

            P->add_mme(t_ds128, pfg_delta_, kd_m,       pfg_ds_,    0, kSobDelta, c_delta, kSobDs);
            c_ds += s_ds128;
            P->add_mme(t_o2128, p_m,        pfg_delta_, pfg_o2_[0], 0, -1, 0u, -1);

            const int32_t mode1 = 1;
            const DirectTpcTensor t_upd[] = {
                pttm(pfg_u_,               f32, {128, 128, 32}),
                pttm(pfg_s_eo_,            f32, {128, 128, 32}),
                pttm(pfg_gl_m_pp_[slot],   f32, {32}),
                pttm(pfg_ds_,              bf,  {128, 128, 32}),
                pttm(pfg_sb_[1],           bf,  {128, 128, 32}),
            };
            P->add_tpc_grid(isa_upd, t_upd, psrfm(mode1), {24, 1, 1, 1, 1}, 0, 24, kSobDs, c_ds, kSobS0, 0x2);
            c_s0 += 24u;

            if (has_next_global) emit_stage_a_cucw(gsb + 1u);
        }

        // Pair k=1 (cur=1, nxt=0)
        {
            const uint32_t p    = gsb * 2u + 1u;
            const uint64_t pb   = pfg_pairs_pp_[slot] + (5ull << 20);
            const uint64_t u_m  = pb + (0ull << 20), w_m  = pb + (1ull << 20);
            const uint64_t qd_m = pb + (2ull << 20), kd_m = pb + (3ull << 20), p_m = pb + (4ull << 20);

            P->add_mme(t_ws128, w_m,  pfg_sb_[1], pfg_ws_,    0, kSobS0, c_s0, kSobWs);
            c_ws += s_ws128;
            P->add_mme(t_ws128, qd_m, pfg_sb_[1], pfg_o1_[1], 0, -1, 0u, -1);

            const int32_t flags = 3 | 4;
            const uint64_t out_prev = pfg_out_c_ + uint64_t(2u * (p - 1u)) * (512ull << 10);
            const DirectTpcTensor t_sa[] = {
                pttm(u_m,        bf, {128, 4096}),
                pttm(pfg_ws_,    bf, {128, 4096}),
                pttm(pfg_delta_, bf, {128, 4096}),
                pttm(pfg_o1_[0], bf, {128, 4096}),
                pttm(pfg_o2_[0], bf, {128, 4096}),
                pttm(out_prev,   bf, {128, 4096}),
            };
            P->add_tpc_grid(isa_sa, t_sa, psrfm(flags), {24, 1, 1, 1, 1}, 0, 24, kSobWs, c_ws, kSobDelta, 0x2);
            c_delta += 24u;

            P->add_mme(t_ds128, pfg_delta_, kd_m,       pfg_ds_,    0, kSobDelta, c_delta, kSobDs);
            c_ds += s_ds128;
            P->add_mme(t_o2128, p_m,        pfg_delta_, pfg_o2_[1], 0, -1, 0u, -1);

            // Overlap merge128(gsb+1) on TPC with ds128(k=1) + o2128(k=1) on MME!
            // Both merge128(gsb+1) and sram_upd(k=1) signal kSobS1 (or host SOB at plan end) -> ZERO races!
            if (has_next_global) emit_stage_b_merge(gsb + 1u, is_plan_end ? -1 : kSobS1, false);

            const int32_t mode1 = 1;
            const DirectTpcTensor t_upd[] = {
                pttm(pfg_u_,                     f32, {128, 128, 32}),
                pttm(pfg_s_eo_,                  f32, {128, 128, 32}),
                pttm(pfg_gl_m_pp_[slot] + 128ull,f32, {32}),
                pttm(pfg_ds_,                    bf,  {128, 128, 32}),
                pttm(pfg_sb_[0],                 bf,  {128, 128, 32}),
            };
            P->add_tpc_grid(isa_upd, t_upd, psrfm(mode1), {24, 1, 1, 1, 1}, 0, 24,
                            kSobDs, c_ds, is_plan_end ? -1 : kSobS1, 0x2);
            if (!is_plan_end) c_s1 += 24u;
        }
    }

    prepare_plan(*P, 4);
    return *(pfg_pp_plans_[key] = std::move(P));
}

void Qwen4MoeDirect::prefill_gdn_state_loop(uint32_t n_chunks, uint64_t ssm_in_addr, uint64_t ssm_out_addr) {
    if (!pf_gdn_ready_ || n_chunks == 0 || (n_chunks % 16u) != 0 || n_chunks > 128u) {
        throw std::invalid_argument("q4m_dprefill: bad prefill_gdn_state_loop n_chunks=" + std::to_string(n_chunks));
    }
    build_pf_gdn_plans();
    DirectPlan& p_init = get_pfg_init_plan(ssm_in_addr);
    DirectPlan& p_fini = get_pfg_fini_plan(ssm_out_addr, pfg_out_c_ + uint64_t(n_chunks - (pf_gdn_c128_ ? 2u : 1u)) * (512ull << 10));
    const uint32_t n_body = n_chunks / 16u;
    std::vector<DirectPlan*> chain;
    chain.reserve(n_body + 2u);
    chain.push_back(&p_init);
    if (pf_gdn_c128_pp_) {
        for (uint32_t c = 0; c < n_body; ++c) chain.push_back(&get_pfg_pp_plan(c, c + 1u == n_body));
    } else {
        for (uint32_t c = 0; c < n_body; ++c) chain.push_back(pfg_body_[c].get());
    }
    chain.push_back(&p_fini);
    pf_last_gdn_loop_ms_ = rt_->run_chain(chain) * 1e-3;
}

void Qwen4MoeDirect::prefill_qsa_tile_select(uint32_t T, uint32_t qt, uint32_t NB, uint32_t M_sel,
                                             uint64_t idx_q_addr, uint64_t blk_k_addr, uint64_t pos0_addr,
                                             bool full_res,
                                             uint32_t gather_cap, uint64_t k_cache_addr, uint64_t v_cache_addr) {
    if (!pf_qsa_ready_ || T == 0 || (T % 128u) != 0 || NB < 4096u || (NB % 4096u) != 0 || NB > 262144u) {
        throw std::invalid_argument("q4m_dprefill: bad prefill_qsa_tile_select T=" + std::to_string(T) + " NB=" + std::to_string(NB));
    }
    sram_w_dirty_ = true;
    static const int env_long_stride = []() {
        const char* e = std::getenv("G2E_Q4M_QSA_LONG_STRIDE");
        if (!e || !*e) return 1;  // Default: full-resolution stride=1 across 16K..1M (zero query subsampling)
        if (std::string(e) == "auto" || std::string(e) == "0") return 0;  // opt-in progressive (s2@128K, s4@256K, s8@384K+)
        const int v = std::atoi(e);
        return (v == 1 || v == 2 || v == 4 || v == 8) ? v : 1;
    }();
    static const bool pf_prof = (std::getenv("G2E_Q4M_PF_PROF") && std::string(std::getenv("G2E_Q4M_PF_PROF")) == "1");
    uint32_t t_step = 1u;
    if (T >= 2048u && qt == 256u && NB >= 32768u) {
        if (env_long_stride > 0) {
            if (env_long_stride >= 2) {
                t_step = (full_res || NB < 65536u) ? 2u : uint32_t(env_long_stride);
            }
        } else {
            if (full_res || NB < 65536u)       t_step = 2u;
            else if (NB < 98304u)              t_step = 4u;
            else                               t_step = 8u;
        }
    }
    while (t_step > 1u && (T / t_step) < 256u) t_step >>= 1;
    const bool use_pack    = (t_step > 1u);
    const uint32_t T_q     = T / t_step;
    const uint32_t N_TILES = T / qt;
    uint32_t q_sh = 0;
    for (uint32_t v = qt / t_step; v > 1u; v >>= 1) ++q_sh;

    const bool nb8k        = ((NB % 8192u) == 0u);
    const uint32_t NB_sub  = nb8k ? 8192u : 4096u;
    const uint32_t T_sub   = (T_q >= 256u) ? 256u : 128u;
    const char* mme_nm     = (T_sub == 256u)
                                 ? (nb8k ? "p_idx_1024_8192" : "p_idx_1024_4096")
                                 : (nb8k ? "p_idx_512_8192"  : "p_idx_512_4096");
    const uint32_t n_steps     = T_q / T_sub;
    const uint32_t n_tiles_sub = T_sub >> q_sh;
    const uint32_t n_chunks    = NB / NB_sub;
    const uint32_t n_slots     = std::min<uint32_t>(n_chunks, 8u);

    const auto cfg_key = std::make_tuple(T, qt, NB, M_sel, t_step, NB_sub, idx_q_addr, pos0_addr);
    if (cfg_key != pfq_cached_key_ || pfq_chunk_plans_.size() != n_slots || !pfq_sel_plan_) {
        pfq_pack_plan_.reset();
        pfq_chunk_plans_.clear();
        pfq_sel_plan_.reset();

        const auto bf = DType::BF16, i32 = DType::I32;
        if (use_pack) {
            int32_t stride_sh = 0;
            for (uint32_t v = t_step; v > 1u; v >>= 1) ++stride_sh;
            auto P = std::make_unique<DirectPlan>(*rt_);
            const DirectTpcTensor tp[] = {
                pttm(idx_q_addr, bf, {128, 4, T}),
                pttm(pfq_iq_s2_, bf, {128, 4, T_q}),
            };
            const uint32_t act = std::min<uint32_t>(24u, T_q);
            P->add_tpc_grid(isa_.at("q4m_pf_qsa_pack_iq_s2_bf16_gaudi2"), tp, psrfm(stride_sh),
                            {T_q, 1, 1, 1, 1}, 0, act, -1, 0, -1, 0xa);
            prepare_plan(*P, 4);
            pfq_pack_plan_ = std::move(P);
        }

        const auto& t_idx = mme_.at(mme_nm);
        const uint64_t isa_tm = isa_.at("q4m_pf_qsa_score_tilemax_sram_gaudi2");
        const uint64_t iq_base = use_pack ? pfq_iq_s2_ : idx_q_addr;
        const uint64_t a_stride = uint64_t(T_sub) * 4ull * 128ull * 2ull;
        const uint32_t nb_groups = NB_sub / 128u;
        const uint32_t flat_grid = nb_groups * n_tiles_sub;
        const uint32_t act_tpc = std::min<uint32_t>(24u, flat_grid);

        pfq_chunk_plans_.reserve(n_slots);
        for (uint32_t sl = 0; sl < n_slots; ++sl) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            constexpr int kSobMmeE = 0, kSobMmeO = 1, kSobTpcE = 2, kSobTpcO = 3;
            uint32_t c_me = 0, c_mo = 0, c_te = 0, c_to = 0;
            for (uint32_t st = 0; st < n_steps; ++st) {
                const uint32_t b = st & 1u;
                const int mme_w_sob = (st < 2u) ? -1 : (b ? kSobTpcO : kSobTpcE);
                const uint32_t mme_w_cnt = (st < 2u) ? 0u : (b ? c_to : c_te);
                const int mme_s_sob = b ? kSobMmeO : kSobMmeE;
                P->add_mme(t_idx, iq_base + uint64_t(st) * a_stride, blk_k_addr, pfq_sc_[b],
                           0, mme_w_sob, mme_w_cnt, mme_s_sob, {-1, 0, -1, -1});
                if (b) c_mo += t_idx.signal_count;
                else   c_me += t_idx.signal_count;

                const bool is_last_p = (st + 2u >= n_steps);
                const int tpc_s_sob = is_last_p ? -1 : (b ? kSobTpcO : kSobTpcE);
                struct { int32_t ro; int32_t to; int32_t ts; int32_t qsh; } prm{
                    0, int32_t(st * n_tiles_sub), int32_t(t_step), int32_t(q_sh)
                };
                const DirectTpcTensor tt[] = {
                    pttm(pfq_sc_[b],           bf,  {NB_sub, 4, T_sub}),
                    pttm(pos0_addr,            i32, {1}),
                    pttm(pfq_bo_dev_.address(),i32, {1}),
                    pttm(pfq_tile_bsc_,        bf,  {NB, N_TILES}),
                };
                const int tags[] = {-1, -1, 1, -1};
                P->add_tpc_grid(isa_tm, tt, psrfm(prm), {flat_grid, 1, 1, 1, 1}, 0, act_tpc,
                                mme_s_sob, b ? c_mo : c_me, tpc_s_sob, 0xa, tags);
                if (!is_last_p) {
                    if (b) c_to += act_tpc;
                    else   c_te += act_tpc;
                }
            }
            prepare_plan(*P, 4);
            pfq_chunk_plans_.push_back(std::move(P));
        }

        {
            auto P = std::make_unique<DirectPlan>(*rt_);
            struct { int32_t ro; int32_t qt; } tsp{0, int32_t(qt)};
            const DirectTpcTensor ts[] = {
                pttm(pfq_tile_bsc_,           bf,  {NB, N_TILES}),
                pttm(pos0_addr,               i32, {1}),
                pttm(pfq_sel_blks_.address(), i32, {M_sel, N_TILES}),
            };
            const uint32_t act_sel = std::min<uint32_t>(24u, N_TILES);
            P->add_tpc_grid(isa_.at("q4m_pf_qsa_tile_select_bf16_gaudi2"), ts, psrfm(tsp),
                            {N_TILES, 1, 1, 1, 1}, 0, act_sel, -1, 0, -1, 0xa);
            prepare_plan(*P, 4);
            pfq_sel_plan_ = std::move(P);
        }

        pfq_cached_key_ = cfg_key;
    }

    const bool do_gather = (gather_cap > 0 && k_cache_addr != 0 && v_cache_addr != 0 && pf_qsa_gather_fits(T, qt, M_sel));
    if (do_gather) {
        const auto gkey = std::make_tuple(T, qt, M_sel, gather_cap);
        if (gkey != pfq_gather_key_ || !pfq_gather_plan_) {
            const uint32_t S_eff = 4u * M_sel;
            const uint64_t one   = pf_qsa_kv_stride(T, qt, M_sel);
            const uint64_t base  = pf_gu_y_.address();
            const auto bf = DType::BF16, i32 = DType::I32;
            auto P = std::make_unique<DirectPlan>(*rt_);
            const DirectTpcTensor tg[] = {
                pttm(pfq_sel_blks_.address(), i32, {M_sel, N_TILES}),
                pttm(k_cache_addr,            bf,  {256, gather_cap, 2}),
                pttm(v_cache_addr,            bf,  {256, gather_cap, 2}),
                pttm(base + 0ull * one,       bf,  {256, S_eff, N_TILES}),
                pttm(base + 1ull * one,       bf,  {256, S_eff, N_TILES}),
                pttm(base + 2ull * one,       bf,  {256, S_eff, N_TILES}),
                pttm(base + 3ull * one,       bf,  {256, S_eff, N_TILES}),
            };
            const int tags[] = {-1, 0, 1, -1, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_qsa_tile_gather_kv_bf16_gaudi2"), tg, {},
                            {M_sel / 8u, N_TILES, 1, 1, 1}, 0, 24u, -1, 0, -1, 0xa, tags);
            prepare_plan(*P, 4);
            pfq_gather_plan_ = std::move(P);
            pfq_gather_key_  = gkey;
        }
        pfq_gather_plan_->patch_addr(0, k_cache_addr);
        pfq_gather_plan_->patch_addr(1, v_cache_addr);
    }

    double tot_us = 0.0, sel_us = 0.0;
    std::vector<DirectPlan*> chain;
    chain.reserve(n_slots + 3u);
    for (uint32_t base = 0; base < n_chunks; base += n_slots) {
        chain.clear();
        if (base == 0 && use_pack) chain.push_back(pfq_pack_plan_.get());
        const uint32_t take = std::min<uint32_t>(n_slots, n_chunks - base);
        for (uint32_t j = 0; j < take; ++j) {
            const uint32_t k = base + j;
            pfq_chunk_plans_[j]->patch_addr(0, blk_k_addr + uint64_t(k) * uint64_t(NB_sub) * 128ull * 2ull);
            pfq_chunk_plans_[j]->patch_addr(1, pfq_bo_dev_.address() + (uint64_t(k) * uint64_t(NB_sub) / 4096ull) * 256ull);
            chain.push_back(pfq_chunk_plans_[j].get());
        }
        if (!pf_prof && base + take >= n_chunks) {
            chain.push_back(pfq_sel_plan_.get());
            if (do_gather) chain.push_back(pfq_gather_plan_.get());
        }
        tot_us += rt_->run_chain(chain);
    }
    if (pf_prof) {
        DirectPlan* sp_arr[2] = {pfq_sel_plan_.get(), do_gather ? pfq_gather_plan_.get() : nullptr};
        sel_us = rt_->run_chain(std::span<DirectPlan*>(sp_arr, do_gather ? 2u : 1u));
        tot_us += sel_us;
    }
    pf_last_qsa_idx_ms_ = tot_us * 1e-3;
    pf_last_qsa_sel_ms_ = sel_us * 1e-3;
}

}  // namespace g2e
