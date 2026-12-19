// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B) Direct Rolling-SRAM Exact BF16 MXFP4 Prefill MoE Engine.
#include "g2e/mistral5_direct.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace g2e {
namespace {

uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor dtt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> dsrf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

constexpr uint64_t kExpBytes    = 768ull * 4096ull * 2ull;  // 6.00 MiB BF16 (identical for w1 and w2!)
constexpr uint64_t kHalfBytes   = Mistral5Direct::kBatch * kExpBytes;  // 18.00 MiB/half -> 36.00 MiB total

// Private SOBs inside each 32-step Rolling-SRAM ping-pong chunk plan
constexpr int kSobDeqBase = 0;   // 0..31
constexpr int kSobMmeE    = 32;  // cumulative credits for even steps s = 0,2,...,30
constexpr int kSobMmeO    = 33;  // cumulative credits for odd  steps s = 1,3,...,31

// Must match m5_pf_rplan_base_gaudi2.c::m5_pf_alloc_rows() bit-for-bit!
uint32_t m5_alloc_rows(uint32_t c) {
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

uint32_t m5_tile_bucket(uint32_t c) {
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

uint32_t m5_tile_idx(uint32_t m) {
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
    throw std::logic_error("m5_direct: bad MME tile M=" + std::to_string(m));
}

template <typename Fn>
void m5_emit_tiles(uint32_t c, Fn&& fn) {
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

Mistral5Direct::Mistral5Direct(const Device& dev, const Stream& stream, float clamp_scale, float rms_eps)
    : dev_(dev), clamp_scale_(clamp_scale), rms_eps_(rms_eps) {
    if (const char* e = std::getenv("G2E_NO_DIRECT_MME"); e && std::string(e) == "1") return;
    if (const char* e = std::getenv("G2E_M5_DPREFILL"); e && std::string(e) == "0") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const std::string mme_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m5";

    static const char* kKernels[] = {
        "m5_pf_hist_gaudi2",
        "m5_pf_rplan_vec_gaudi2",
        "m5_pf_rplan_base_gaudi2",
        "m5_pf_gather_gaudi2",
        "m5_pf_deq_sram_gaudi2",
        "m5_pf_clamped_relu2_gaudi2",
        "m5_pf_combine_norm_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[m5_direct] disabled (missing TPC object %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    static constexpr uint32_t kTiles[7] = {16, 32, 64, 96, 128, 192, 256};
    for (uint32_t m : kTiles) {
        const std::string d1 = mme_dir + "/m5_w1_" + std::to_string(m);
        const std::string d2 = mme_dir + "/m5_w2_" + std::to_string(m);
        if (!std::filesystem::exists(d1) || !std::filesystem::exists(d2)) {
            std::fprintf(stderr, "[m5_direct] disabled (missing MME descriptor %s or %s)\n", d1.c_str(), d2.c_str());
            return;
        }
    }

    try {
        rt_ = std::make_unique<DirectRuntime>(dev);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[m5_direct] disabled (DirectRuntime init failed: %s)\n", e.what());
        return;
    }

    DirectRuntime::Options ro;
    ro.spin_wait    = true;
    ro.mme_diff     = true;
    ro.pdma_patches = true;
    rt_->set_options(ro);

    for (const char* k : kKernels) {
        isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (int i = 0; i < 7; ++i) {
        mme_w1_[i] = MmeTemplate::load_dir(mme_dir + "/m5_w1_" + std::to_string(kTiles[i]));
        mme_w2_[i] = MmeTemplate::load_dir(mme_dir + "/m5_w2_" + std::to_string(kTiles[i]));
    }

    // Allocate 48 MiB on-chip SRAM layout: 2 x 18 MiB rolling weight halves + ~200 KiB hot metadata!
    uint64_t sp = al256(rt_->sram_base());
    auto salloc = [&](uint64_t bytes) {
        const uint64_t p = sp;
        sp = al256(sp + bytes);
        return p;
    };
    sram_half_[0] = salloc(kHalfBytes);
    sram_half_[1] = salloc(kHalfBytes);
    s_hist_       = salloc(uint64_t(kExperts) * 24ull * sizeof(int32_t));
    s_cnt_        = salloc(uint64_t(kExperts) * sizeof(int32_t));
    s_off_        = salloc(uint64_t(kExperts) * 24ull * sizeof(int32_t));
    s_exp_base_   = salloc(uint64_t(kExperts + 1) * sizeof(int32_t));
    s_e_list_     = salloc(uint64_t(kMaxSteps) * kBatch * sizeof(int32_t));
    s_slot_row_   = salloc(uint64_t(kTopK) * kMaxPfT * sizeof(int32_t));
    s_nop_neg1_   = salloc(256);

    const uint64_t sram_used = sp - rt_->sram_base();
    if (sram_used > rt_->sram_usable()) {
        std::fprintf(stderr, "[m5_direct] disabled (SRAM %.2f MiB > usable %.2f MiB)\n",
                     double(sram_used) / double(1u << 20), double(rt_->sram_usable()) / double(1u << 20));
        rt_.reset();
        return;
    }

    const int32_t neg1 = -1;
    rt_->pdma_h2d_sync(&neg1, s_nop_neg1_, sizeof(neg1));

    // Allocate HBM flat workspaces and zero x_flat_ once (prevents NaN in pad rows)
    x_flat_   = DeviceBuffer(dev, uint64_t(kFlatRows) * kLatent * 2ull);
    act_flat_ = DeviceBuffer(dev, uint64_t(kFlatRows) * kInter  * 2ull);
    y_flat_   = DeviceBuffer(dev, uint64_t(kFlatRows) * kLatent * 2ull);
    stream.zero(x_flat_, 0, x_flat_.size());
    stream.synchronize();

    // Dynamic MME set: 344 stages (172 w1 + 172 w2), up to 1536 ECBs, 6 MiB code (supports T=4096!)
    dyn_ = std::make_unique<DirectDynMmeSet>(*rt_, kDynStages, 1536u, 6u << 20);
    ready_ = true;
    std::fprintf(stderr, "[m5_direct] Rolling-SRAM Exact BF16 MXFP4 Prefill MoE ready (SRAM %.2f/%.2f MiB, B=%u, maxT=%u)\n",
                 double(sram_used) / double(1u << 20), double(rt_->sram_usable()) / double(1u << 20), kBatch, kMaxPfT);
}

DirectPlan& Mistral5Direct::get_hist_plan(uint32_t T, uint64_t idx_addr) {
    auto it = hist_plans_.find(T);
    if (it == hist_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        P->set_tpc_merge(true);
        P->set_tpc_lean(true);
        const auto i32 = DType::I32;
        const DirectTpcTensor t0[] = {
            dtt(idx_addr, i32, {kTopK, T}),
            dtt(s_hist_,  i32, {kExperts, 24}),
        };
        const int tags0[] = {0, -1};
        P->add_tpc_grid(isa_.at("m5_pf_hist_gaudi2"), t0, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, 0, 0xa, tags0);

        const DirectTpcTensor t1[] = {
            dtt(s_hist_, i32, {kExperts, 24}),
            dtt(s_cnt_,  i32, {kExperts}),
            dtt(s_off_,  i32, {kExperts, 24}),
        };
        P->add_tpc_grid(isa_.at("m5_pf_rplan_vec_gaudi2"), t1, {}, {kExperts / 64, 1, 1, 1, 1}, 0, kExperts / 64, 0, 24, 1, 0xa);

        const DirectTpcTensor t2[] = {
            dtt(s_cnt_,      i32, {kExperts}),
            dtt(s_exp_base_, i32, {kExperts + 1}),
        };
        P->add_tpc_grid(isa_.at("m5_pf_rplan_base_gaudi2"), t2, {}, {1, 1, 1, 1, 1}, 0, 1, 1, kExperts / 64, -1, 0xa);

        P->prepare();
        PatchedPlan pp;
        pp.plan = std::move(P);
        pp.addrs[0] = idx_addr;
        it = hist_plans_.emplace(T, std::move(pp)).first;
    } else if (it->second.addrs[0] != idx_addr) {
        it->second.plan->patch_addr(0, idx_addr);
        it->second.addrs[0] = idx_addr;
    }
    return *it->second.plan;
}

DirectPlan& Mistral5Direct::get_gather_plan(uint32_t T, uint64_t lat_addr, uint64_t idx_addr) {
    auto it = gather_plans_.find(T);
    if (it == gather_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        P->set_tpc_merge(true);
        P->set_tpc_lean(true);
        const auto bf = DType::BF16, i32 = DType::I32;
        const DirectTpcTensor t[] = {
            dtt(lat_addr,        bf,  {kLatent, T}),
            dtt(idx_addr,        i32, {kTopK, T}),
            dtt(s_off_,          i32, {kExperts, 24}),
            dtt(s_exp_base_,     i32, {kExperts + 1}),
            dtt(x_flat_.address(), bf, {kLatent, kFlatRows}),
            dtt(s_slot_row_,     i32, {kTopK, T}),
        };
        const int tags[] = {0, 1, -1, -1, -1, -1};
        P->add_tpc_grid(isa_.at("m5_pf_gather_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, tags);
        P->prepare();
        PatchedPlan pp;
        pp.plan = std::move(P);
        pp.addrs[0] = lat_addr;
        pp.addrs[1] = idx_addr;
        it = gather_plans_.emplace(T, std::move(pp)).first;
    } else {
        if (it->second.addrs[0] != lat_addr) { it->second.plan->patch_addr(0, lat_addr); it->second.addrs[0] = lat_addr; }
        if (it->second.addrs[1] != idx_addr) { it->second.plan->patch_addr(1, idx_addr); it->second.addrs[1] = idx_addr; }
    }
    return *it->second.plan;
}

DirectPlan& Mistral5Direct::get_act_plan() {
    if (!act_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const DirectTpcTensor t[] = {
            dtt(act_flat_.address(), DType::BF16, {kInter, kFlatRows}),
            dtt(s_exp_base_,         DType::I32,  {kExperts + 1}),
            dtt(act_flat_.address(), DType::BF16, {kInter, kFlatRows}),
        };
        P->add_tpc_grid(isa_.at("m5_pf_clamped_relu2_gaudi2"), t, dsrf(clamp_scale_), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
        P->prepare();
        act_plan_ = std::move(P);
    }
    return *act_plan_;
}

DirectPlan& Mistral5Direct::get_combine_plan(uint32_t T, uint64_t rw_addr, uint64_t norm_w_addr, uint64_t comb_out_addr) {
    auto it = combine_plans_.find(T);
    if (it == combine_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const DirectTpcTensor t[] = {
            dtt(y_flat_.address(), bf,  {kLatent, kFlatRows}),
            dtt(s_slot_row_,       i32, {kTopK, T}),
            dtt(rw_addr,           f32, {kTopK, T}),
            dtt(norm_w_addr,       bf,  {kLatent}),
            dtt(comb_out_addr,     bf,  {kLatent, T}),
        };
        const int tags[] = {-1, -1, 0, 1, 2};
        P->add_tpc_grid(isa_.at("m5_pf_combine_norm_gaudi2"), t, dsrf(rms_eps_), {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2, tags);
        P->prepare();
        PatchedPlan pp;
        pp.plan = std::move(P);
        pp.addrs[0] = rw_addr;
        pp.addrs[1] = norm_w_addr;
        pp.addrs[2] = comb_out_addr;
        it = combine_plans_.emplace(T, std::move(pp)).first;
    } else {
        if (it->second.addrs[0] != rw_addr)       { it->second.plan->patch_addr(0, rw_addr);       it->second.addrs[0] = rw_addr; }
        if (it->second.addrs[1] != norm_w_addr)   { it->second.plan->patch_addr(1, norm_w_addr);   it->second.addrs[1] = norm_w_addr; }
        if (it->second.addrs[2] != comb_out_addr) { it->second.plan->patch_addr(2, comb_out_addr); it->second.addrs[2] = comb_out_addr; }
    }
    return *it->second.plan;
}

DirectPlan& Mistral5Direct::get_deq_chunk(bool is_w1, uint32_t ci) {
    const auto key = std::make_pair(is_w1, ci);
    auto it = chunk_plans_.find(key);
    if (it != chunk_plans_.end()) return *it->second;

    const uint32_t cols = is_w1 ? kInter : kLatent;
    const uint32_t K    = is_w1 ? kLatent : kInter;
    const uint32_t max_steps = std::min<uint32_t>(kStepsPerChunk, kMaxSteps - ci * kStepsPerChunk);
    const uint32_t dyn_base  = is_w1 ? 0u : kDynBaseW2;
    const uint64_t deq_isa   = isa_.at("m5_pf_deq_sram_gaudi2");
    const auto u8 = DType::U8, i32 = DType::I32, bf = DType::BF16;
    const uint64_t dummy = x_flat_.address();
    const int deq_tags[] = {0, 1, -1, -1};

    auto P = std::make_unique<DirectPlan>(*rt_);
    for (uint32_t s = 0; s < max_steps; ++s) {
        const uint32_t gb = ci * kStepsPerChunk + s;
        const uint64_t e_addr   = s_e_list_ + uint64_t(gb) * kBatch * sizeof(int32_t);
        const uint64_t sram_dst = sram_half_[s & 1u];
        const int sig_mme = (s & 1u) ? kSobMmeO : kSobMmeE;

        P->set_opt_id(int(s));
        int wait_sob = -1;
        if (s >= 2) {
            P->set_next_dyn_wait(int(s - 2));
            wait_sob = (s & 1u) ? kSobMmeO : kSobMmeE;
        }
        if (s == 0) {
            const DirectTpcTensor t[] = {
                dtt(dummy,    u8,  {cols, K / 2, kExperts}),
                dtt(dummy,    u8,  {cols, K / 32, kExperts}),
                dtt(e_addr,   i32, {kBatch}),
                dtt(sram_dst, bf,  {cols, K, kBatch}),
            };
            P->add_tpc_grid(deq_isa, t, {}, {24, 1, 1, 1, 1},
                            0, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kSobDeqBase + int(s), 0x2, deq_tags);
        } else {
            const std::pair<uint32_t, uint64_t> delta[] = {{2u, e_addr}, {3u, sram_dst}};
            P->add_tpc_grid_delta(delta, 24, wait_sob, wait_sob >= 0 ? 1u : 0u, kSobDeqBase + int(s), 0x2);
        }
        P->set_opt_id(-1);
        P->add_dyn_mme(dyn_.get(), dyn_base + gb, kSobDeqBase + int(s), sig_mme);
    }

    // Two 1-TPC barrier NOPs (e_list[0] = -1) ensuring all even & odd MME stages finish before next plan!
    const DirectTpcTensor nop_t[] = {
        dtt(dummy,         u8,  {cols, K / 2, kExperts}),
        dtt(dummy,         u8,  {cols, K / 32, kExperts}),
        dtt(s_nop_neg1_,   i32, {1}),
        dtt(sram_half_[0], bf,  {cols, K, 1}),
    };
    P->set_opt_id(int(kStepsPerChunk));
    P->set_next_dyn_wait(int(kStepsPerChunk - 2));
    P->add_tpc_grid(deq_isa, nop_t, {}, {1, 1, 1, 1, 1}, 0, 1, kSobMmeE, 1, -1, 0xa, deq_tags);
    P->set_opt_id(int(kStepsPerChunk + 1));
    P->set_next_dyn_wait(int(kStepsPerChunk - 1));
    P->add_tpc_grid(deq_isa, nop_t, {}, {1, 1, 1, 1, 1}, 0, 1, kSobMmeO, 1, -1, 0xa, deq_tags);
    P->set_opt_id(-1);

    P->prepare();
    auto& ref = *P;
    chunk_plans_.emplace(key, std::move(P));
    return ref;
}

void Mistral5Direct::run_prefill_moe(uint32_t T,
                                     uint64_t lat_addr,
                                     uint64_t top_idx_addr,
                                     uint64_t top_rw_addr,
                                     uint64_t w1_wq_addr,
                                     uint64_t w1_bs_addr,
                                     uint64_t w2_wq_addr,
                                     uint64_t w2_bs_addr,
                                     uint64_t norm_w_addr,
                                     uint64_t comb_out_addr) {
    if (!ready_) throw std::logic_error("m5_direct: not initialized");
    if (T == 0 || T > kMaxPfT) throw std::invalid_argument("m5_direct: T out of range (1..4096)");

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Histogram + vectorized prefix sum + tile-aligned exp_base
    DirectPlan& ph = get_hist_plan(T, top_idx_addr);
    DirectPlan& pg = get_gather_plan(T, lat_addr, top_idx_addr);
    DirectPlan& pa = get_act_plan();
    DirectPlan& pc = get_combine_plan(T, top_rw_addr, norm_w_addr, comb_out_addr);
    {
        DirectPlan* dirty[] = {&ph, &pg, &pc};
        rt_->flush_patches(dirty);
    }
    ph.run();

    // 2. Complete Gather cleanly BEFORE reusing shared host_sob / pdma_host for PDMA D2H,
    //    lazy get_deq_chunk::prepare(), flush_patches(dirty_deq), and dyn_->upload_with_extra().
    //    (Overlapping pg on host_sob allows wait_fence() to consume pg's credit early while
    //    PDMA TX is still streaming from pdma_host, corrupting get_deq_chunk ECBs.)
    pg.run();
    rt_->pdma_d2h_sync(s_cnt_, host_cnt_.data(), kExperts * sizeof(int32_t));

    std::array<uint32_t, kExperts> exp_base{};
    std::array<int32_t, kExperts> active{};
    uint32_t n_act = 0, r_tot = 0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        exp_base[e] = r_tot;
        const uint32_t c = uint32_t(host_cnt_[e]);
        if (c > 0) {
            active[n_act++] = int32_t(e);
            r_tot += m5_alloc_rows(c);
        }
    }
    if (r_tot > kFlatRows) {
        throw std::runtime_error("m5_direct: flat rows overflow (" + std::to_string(r_tot) + ")");
    }
    if (n_act == 0) {
        pc.run();
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    const uint32_t n_steps = (n_act + kBatch - 1u) / kBatch;
    const uint32_t nc      = (n_steps + kStepsPerChunk - 1u) / kStepsPerChunk;

    // Greedy LPT per-step row balancing: maximizes MME || TPC-dequant overlap across every double-buffered step!
    std::sort(active.begin(), active.begin() + n_act, [&](int32_t a, int32_t b) {
        return host_cnt_[uint32_t(a)] > host_cnt_[uint32_t(b)];
    });
    host_e_list_.fill(-1);
    std::array<uint32_t, kMaxSteps> s_rows{}, s_cnt{};
    for (uint32_t i = 0; i < n_act; ++i) {
        const int32_t e = active[i];
        const uint32_t rw = m5_alloc_rows(uint32_t(host_cnt_[uint32_t(e)]));
        uint32_t best = 0, best_r = UINT32_MAX;
        for (uint32_t s = 0; s < n_steps; ++s) {
            if (s_cnt[s] < kBatch && s_rows[s] < best_r) {
                best_r = s_rows[s];
                best = s;
            }
        }
        host_e_list_[best * kBatch + s_cnt[best]++] = e;
        s_rows[best] += rw;
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        int32_t* base = host_e_list_.data() + s * kBatch;
        std::sort(base, base + s_cnt[s], [&](int32_t a, int32_t b) {
            return m5_tile_bucket(uint32_t(host_cnt_[uint32_t(a)])) <
                   m5_tile_bucket(uint32_t(host_cnt_[uint32_t(b)]));
        });
    }

    std::vector<DirectPlan*> w1_ptrs(nc), w2_ptrs(nc), dirty_deq;
    dirty_deq.reserve(2 * nc);
    for (uint32_t ci = 0; ci < nc; ++ci) {
        w1_ptrs[ci] = &get_deq_chunk(true,  ci);
        w2_ptrs[ci] = &get_deq_chunk(false, ci);
        w1_ptrs[ci]->patch_addr(0, w1_wq_addr);
        w1_ptrs[ci]->patch_addr(1, w1_bs_addr);
        w2_ptrs[ci]->patch_addr(0, w2_wq_addr);
        w2_ptrs[ci]->patch_addr(1, w2_bs_addr);
        dirty_deq.push_back(w1_ptrs[ci]);
        dirty_deq.push_back(w2_ptrs[ci]);
    }
    rt_->flush_patches(dirty_deq);

    dyn_->reset();
    const uint32_t sob_e_abs = rt_->sob_base() + uint32_t(kSobMmeE);
    const uint32_t sob_o_abs = rt_->sob_base() + uint32_t(kSobMmeO);
    const uint64_t xf_base   = x_flat_.address();
    const uint64_t af_base   = act_flat_.address();
    const uint64_t yf_base   = y_flat_.address();

    std::vector<DirectMmeJob> jobs;
    jobs.reserve(32);
    std::vector<DirectPlan*> chain;
    chain.reserve(2 * nc + 2);

    // Pack Pass 1 (w1: [M, 768] @ [768, 4096] -> [M, 4096])
    for (uint32_t ci = 0; ci < nc; ++ci) {
        const uint32_t b0 = ci * kStepsPerChunk;
        const uint32_t m  = std::min<uint32_t>(kStepsPerChunk, n_steps - b0);
        DirectPlan& ch = *w1_ptrs[ci];
        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < kBatch; ++k) {
                const int32_t e = host_e_list_[gb * kBatch + k];
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * kExpBytes;
                uint32_t row = exp_base[uint32_t(e)];
                m5_emit_tiles(uint32_t(host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = xf_base + uint64_t(row) * kLatent * 2ull;
                    const uint64_t c_addr = af_base + uint64_t(row) * kInter  * 2ull;
                    jobs.push_back({&mme_w1_[m5_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = dyn_->set_stage(gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kStepsPerChunk) | (m >= 2 ? (1ull << (kStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    // In-place Clamped Squared-ReLU over active rows [0..r_tot)
    chain.push_back(&pa);

    // Pack Pass 2 (w2: [M, 4096] @ [4096, 768] -> [M, 768])
    for (uint32_t ci = 0; ci < nc; ++ci) {
        const uint32_t b0 = ci * kStepsPerChunk;
        const uint32_t m  = std::min<uint32_t>(kStepsPerChunk, n_steps - b0);
        DirectPlan& ch = *w2_ptrs[ci];
        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < kBatch; ++k) {
                const int32_t e = host_e_list_[gb * kBatch + k];
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * kExpBytes;
                uint32_t row = exp_base[uint32_t(e)];
                m5_emit_tiles(uint32_t(host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = af_base + uint64_t(row) * kInter  * 2ull;
                    const uint64_t c_addr = yf_base + uint64_t(row) * kLatent * 2ull;
                    jobs.push_back({&mme_w2_[m5_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = dyn_->set_stage(kDynBaseW2 + gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kStepsPerChunk) | (m >= 2 ? (1ull << (kStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    // Weighted gather-combine + routed_expert_norm
    chain.push_back(&pc);

    // Upload dynamic MME ECBs + e_list in ONE PDMA batch (Gather already completed above).
    const uint32_t e_bytes = uint32_t(n_steps * kBatch * sizeof(int32_t));
    const std::tuple<const void*, uint64_t, uint32_t> extra[] = {
        {host_e_list_.data(), s_e_list_, e_bytes},
    };
    dyn_->upload_with_extra(extra);

    // Execute entire [w1 ping-pong -> clamped_relu2 -> w2 ping-pong -> combine_norm] in ONE hardware chain!
    static const int pf_prof = std::getenv("G2E_M5_PF_PROF") ? std::atoi(std::getenv("G2E_M5_PF_PROF")) : 0;
    if (pf_prof > 0) {
        const double ms_pre = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double ms_w1 = rt_->run_chain(w1_ptrs) * 1e-3;
        DirectPlan* pa_p = &pa;
        const double ms_act = rt_->run_chain(std::span<DirectPlan* const>(&pa_p, 1)) * 1e-3;
        const double ms_w2 = rt_->run_chain(w2_ptrs) * 1e-3;
        DirectPlan* pc_p = &pc;
        const double ms_cb = rt_->run_chain(std::span<DirectPlan* const>(&pc_p, 1)) * 1e-3;
        double ms_deq1 = 0.0, ms_deq2 = 0.0;
        if (pf_prof >= 2 && T == 2048) {
            auto time_deq = [&](bool is_w1, uint64_t wq, uint64_t bs) {
                const uint32_t cols = is_w1 ? kInter : kLatent, K = is_w1 ? kLatent : kInter;
                DirectPlan dp(*rt_);
                const auto u8 = DType::U8, i32 = DType::I32, bf = DType::BF16;
                for (uint32_t s = 0; s < 32; ++s) {
                    const DirectTpcTensor t[] = {
                        dtt(wq, u8, {cols, K / 2, kExperts}), dtt(bs, u8, {cols, K / 32, kExperts}),
                        dtt(s_e_list_ + uint64_t(s) * kBatch * 4ull, i32, {kBatch}),
                        dtt(sram_half_[s & 1u], bf, {cols, K, kBatch}),
                    };
                    dp.add_tpc_grid(isa_.at("m5_pf_deq_sram_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0x2);
                }
                dp.prepare();
                DirectPlan* a[1] = {&dp};
                rt_->run_chain(a);
                double us = rt_->run_chain(a);
                return (us / 32.0) * n_steps * 1e-3;
            };
            ms_deq1 = time_deq(true,  w1_wq_addr, w1_bs_addr);
            ms_deq2 = time_deq(false, w2_wq_addr, w2_bs_addr);
        }
        std::fprintf(stderr, "  [m5_pf_prof T=%u act=%u rtot=%u steps=%u] pre+up=%.3f | w1=%.3f(deq=%.3f) act=%.3f w2=%.3f(deq=%.3f) cb=%.3f (tot=%.3f ms)\n",
                     T, n_act, r_tot, n_steps, ms_pre, ms_w1, ms_deq1, ms_act, ms_w2, ms_deq2, ms_cb, ms_pre + ms_w1 + ms_act + ms_w2 + ms_cb);
    } else {
        rt_->run_chain(chain);
    }
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Mistral5Direct::finish_prefill_moe_overlapped(uint32_t T,
                                                   const M5DirectBlockView& bv,
                                                   uint64_t s_out,
                                                   uint32_t prev_inflight) {
    const auto t0 = std::chrono::steady_clock::now();

    std::array<uint32_t, kExperts> exp_base{};
    std::array<int32_t, kExperts> active{};
    uint32_t n_act = 0, r_tot = 0;
    for (uint32_t e = 0; e < kExperts; ++e) {
        exp_base[e] = r_tot;
        const uint32_t c = uint32_t(host_cnt_[e]);
        if (c > 0) {
            active[n_act++] = int32_t(e);
            r_tot += m5_alloc_rows(c);
        }
    }
    if (r_tot > kFlatRows) {
        if (prev_inflight > 0) rt_->wait_chain(prev_inflight);
        throw std::runtime_error("m5_direct: flat rows overflow (" + std::to_string(r_tot) + ")");
    }

    const uint32_t n_steps = n_act ? ((n_act + kBatch - 1u) / kBatch) : 0u;
    const uint32_t nc      = n_act ? ((n_steps + kStepsPerChunk - 1u) / kStepsPerChunk) : 0u;

    // Never call lazy DirectPlan::prepare() while prev_inflight > 0 (prepare() uses host_sob & pdma_host).
    if (prev_inflight > 0) {
        bool need_prepare = (pf_moe_post_plans_.count(T) == 0) || (combine_plans_.count(T) == 0) || (!act_plan_);
        for (uint32_t ci = 0; ci < nc && !need_prepare; ++ci) {
            if (!has_deq_chunk(true, ci) || !has_deq_chunk(false, ci)) need_prepare = true;
        }
        if (need_prepare) {
            rt_->wait_chain(prev_inflight);
            prev_inflight = 0u;
        }
    }

    DirectPlan& pc   = get_combine_plan(T, pfh_.top_rw, bv.moe_norm, pfh_.comb);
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

    if (n_act == 0) {
        if (prev_inflight > 0) rt_->wait_chain(prev_inflight);
        DirectPlan* empty_chain[] = {&pc, &p_mp};
        rt_->run_chain_io(empty_chain, nullptr, 0, 0, 0, nullptr, 0);
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Greedy LPT per-step row balancing (runs on CPU overlapped with prev_inflight on device!)
    std::sort(active.begin(), active.begin() + n_act, [&](int32_t a, int32_t b) {
        return host_cnt_[uint32_t(a)] > host_cnt_[uint32_t(b)];
    });
    host_e_list_.fill(-1);
    std::array<uint32_t, kMaxSteps> s_rows{}, s_cnt{};
    for (uint32_t i = 0; i < n_act; ++i) {
        const int32_t e = active[i];
        const uint32_t rw = m5_alloc_rows(uint32_t(host_cnt_[uint32_t(e)]));
        uint32_t best = 0, best_r = UINT32_MAX;
        for (uint32_t s = 0; s < n_steps; ++s) {
            if (s_cnt[s] < kBatch && s_rows[s] < best_r) {
                best_r = s_rows[s];
                best = s;
            }
        }
        host_e_list_[best * kBatch + s_cnt[best]++] = e;
        s_rows[best] += rw;
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        int32_t* base = host_e_list_.data() + s * kBatch;
        std::sort(base, base + s_cnt[s], [&](int32_t a, int32_t b) {
            return m5_tile_bucket(uint32_t(host_cnt_[uint32_t(a)])) <
                   m5_tile_bucket(uint32_t(host_cnt_[uint32_t(b)]));
        });
    }

    DirectPlan& pa = get_act_plan();
    std::vector<DirectPlan*> w1_ptrs(nc), w2_ptrs(nc), dirty_plans;
    dirty_plans.reserve(2 * nc + 2);
    for (uint32_t ci = 0; ci < nc; ++ci) {
        w1_ptrs[ci] = &get_deq_chunk(true,  ci);
        w2_ptrs[ci] = &get_deq_chunk(false, ci);
        w1_ptrs[ci]->patch_addr(0, bv.w1_wq);
        w1_ptrs[ci]->patch_addr(1, bv.w1_bs);
        w2_ptrs[ci]->patch_addr(0, bv.w2_wq);
        w2_ptrs[ci]->patch_addr(1, bv.w2_bs);
        dirty_plans.push_back(w1_ptrs[ci]);
        dirty_plans.push_back(w2_ptrs[ci]);
    }
    dirty_plans.push_back(&pc);
    dirty_plans.push_back(&p_mp);

    dyn_->reset();
    const uint32_t sob_e_abs = rt_->sob_base() + uint32_t(kSobMmeE);
    const uint32_t sob_o_abs = rt_->sob_base() + uint32_t(kSobMmeO);
    const uint64_t xf_base   = x_flat_.address();
    const uint64_t af_base   = act_flat_.address();
    const uint64_t yf_base   = y_flat_.address();

    std::vector<DirectMmeJob> jobs;
    jobs.reserve(32);
    std::vector<DirectPlan*> chain;
    chain.reserve(2 * nc + 3);

    for (uint32_t ci = 0; ci < nc; ++ci) {
        const uint32_t b0 = ci * kStepsPerChunk;
        const uint32_t m  = std::min<uint32_t>(kStepsPerChunk, n_steps - b0);
        DirectPlan& ch = *w1_ptrs[ci];
        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < kBatch; ++k) {
                const int32_t e = host_e_list_[gb * kBatch + k];
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * kExpBytes;
                uint32_t row = exp_base[uint32_t(e)];
                m5_emit_tiles(uint32_t(host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = xf_base + uint64_t(row) * kLatent * 2ull;
                    const uint64_t c_addr = af_base + uint64_t(row) * kInter  * 2ull;
                    jobs.push_back({&mme_w1_[m5_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = dyn_->set_stage(gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kStepsPerChunk) | (m >= 2 ? (1ull << (kStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    chain.push_back(&pa);

    for (uint32_t ci = 0; ci < nc; ++ci) {
        const uint32_t b0 = ci * kStepsPerChunk;
        const uint32_t m  = std::min<uint32_t>(kStepsPerChunk, n_steps - b0);
        DirectPlan& ch = *w2_ptrs[ci];
        uint32_t cum_e = 0, cum_o = 0;
        for (uint32_t s = 0; s < m; ++s) {
            const uint32_t gb = b0 + s;
            const uint64_t sram_b = sram_half_[s & 1u];
            jobs.clear();
            for (uint32_t k = 0; k < kBatch; ++k) {
                const int32_t e = host_e_list_[gb * kBatch + k];
                if (e < 0) continue;
                const uint64_t b_addr = sram_b + uint64_t(k) * kExpBytes;
                uint32_t row = exp_base[uint32_t(e)];
                m5_emit_tiles(uint32_t(host_cnt_[uint32_t(e)]), [&](uint32_t mt) {
                    const uint64_t a_addr = af_base + uint64_t(row) * kInter  * 2ull;
                    const uint64_t c_addr = yf_base + uint64_t(row) * kLatent * 2ull;
                    jobs.push_back({&mme_w2_[m5_tile_idx(mt)], a_addr, b_addr, c_addr, 0});
                    row += mt;
                });
            }
            const bool is_odd = (s & 1u) != 0;
            const uint32_t cr = dyn_->set_stage(kDynBaseW2 + gb, jobs, true, 24u, 3u, is_odd ? sob_o_abs : sob_e_abs);
            if (is_odd) cum_o += cr; else cum_e += cr;
            if (s + 2 < m) ch.set_dyn_wait(int(s), is_odd ? cum_o : cum_e);
        }
        ch.set_dyn_wait(int(kStepsPerChunk - 2), cum_e);
        if (m >= 2) ch.set_dyn_wait(int(kStepsPerChunk - 1), cum_o);
        const uint64_t mask = ((1ull << m) - 1ull) |
                              (1ull << kStepsPerChunk) | (m >= 2 ? (1ull << (kStepsPerChunk + 1)) : 0ull);
        ch.set_opt_mask(mask);
        chain.push_back(&ch);
    }

    chain.push_back(&pc);
    chain.push_back(&p_mp);

    // Upload dynamic MME ECBs + e_list + dirty deq/pc/p_mp ECBs in ONE PDMA batch while waiting prev_inflight!
    const uint32_t e_bytes = uint32_t(n_steps * kBatch * sizeof(int32_t));
    const std::tuple<const void*, uint64_t, uint32_t> extra[] = {
        {host_e_list_.data(), s_e_list_, e_bytes},
    };
    dyn_->upload_with_extra(extra, prev_inflight, dirty_plans);

    // Execute [w1 ping-pong -> clamped_relu2 -> w2 ping-pong -> combine_norm -> moe_post] in ONE chain!
    rt_->run_chain(chain);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Mistral5Direct::invalidate_sram() {
    sram_const_dirty_ = true;
}

void Mistral5Direct::restore_sram_constants() {
    if (sram_const_dirty_ && ready_ && rt_) {
        const int32_t neg1 = -1;
        rt_->pdma_h2d_sync(&neg1, s_nop_neg1_, sizeof(neg1));
        sram_const_dirty_ = false;
    }
}

void Mistral5Direct::run_img_inject(std::span<const M5DirectImgInject> groups, uint64_t streams_addr) {
    const M5DirectImgInject* first = nullptr;
    for (const auto& g : groups) {
        if (!g.src_rows.empty() && g.src_rows.size() == g.dst_rows.size()) {
            first = &g;
            break;
        }
    }
    if (!first) return;
    if (!ready_ || !rt_) throw std::logic_error("m5_direct: img inject not ready");

    if (!img_inject_plan_) {
        const char* td = std::getenv("G2E_TPC_OBJ_DIR");
        const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
        if (!isa_.count("m5_img_inject_wide_gaudi2"))
            isa_["m5_img_inject_wide_gaudi2"] =
                rt_->load_tpc_elf(tpc_dir + "/m5_img_inject_wide_gaudi2.o");

        img_idx_buf_ = DeviceBuffer(dev_, 8192ull * sizeof(int32_t));
        const uint64_t idx_base = img_idx_buf_.address();

        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto bf = DType::BF16, i32 = DType::I32;
        const DirectTpcTensor ts[] = {
            dtt(first->feats_addr, bf, {3072, 1048576}),
            dtt(idx_base, i32, {4096}),
            dtt(idx_base + 4096ull * sizeof(int32_t), i32, {4096}),
            dtt(streams_addr, bf, {9216, 4096}),
        };
        const int tags[] = {0, 1, 2, 3};
        const uint32_t srf0[1] = {0};
        const int srf_tags[] = {0};
        P->add_tpc_grid(isa_.at("m5_img_inject_wide_gaudi2"), ts,
                        std::span<const uint32_t>(srf0, 1), {24, 1, 1, 1, 1}, 0, 24,
                        -1, 0, -1, 0x2, tags, 0u, srf_tags);
        P->prepare();
        img_inject_plan_ = std::move(P);
    }

    const uint64_t idx_base = img_idx_buf_.address();
    const uint64_t dst_idx_base = idx_base + 4096ull * sizeof(int32_t);
    for (const auto& g : groups) {
        if (g.src_rows.empty() || g.src_rows.size() != g.dst_rows.size()) continue;
        for (size_t off = 0; off < g.src_rows.size(); off += 4096u) {
            const size_t n = std::min<size_t>(4096u, g.src_rows.size() - off);
            const DirectRuntime::PdmaH2D h2d[] = {
                {g.src_rows.data() + off, idx_base,     uint32_t(n * sizeof(int32_t))},
                {g.dst_rows.data() + off, dst_idx_base, uint32_t(n * sizeof(int32_t))},
            };
            rt_->pdma_h2d_scatter_sync(h2d);
            img_inject_plan_->patch_addr(0, g.feats_addr);
            img_inject_plan_->patch_addr(1, idx_base);
            img_inject_plan_->patch_addr(2, dst_idx_base);
            img_inject_plan_->patch_addr(3, streams_addr);
            img_inject_plan_->patch_srf(0, uint32_t(n));
            DirectPlan* p = img_inject_plan_.get();
            rt_->flush_patches(std::span<DirectPlan* const>(&p, 1));
            rt_->run_chain(std::span<DirectPlan* const>(&p, 1));
        }
    }
}

}  // namespace g2e
