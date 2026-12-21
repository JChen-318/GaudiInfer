// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B 0-Synapse Direct-SCAL Engine (Prefill + Decode + Verify-16).
// 100% isolated module: zero Synapse graphs, zero cross-model coupling.
#include "g2e/muse15.hpp"
#include "g2e/muse15_mme_templates.hpp"
#include "g2e/graph.hpp"
#include "perf_lib_layer_params.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e {
namespace {

uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor dt(uint64_t addr, DType d, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = d;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (auto s : sizes) t.sizes[i++] = s;
    for (; i < 5; ++i) t.sizes[i] = 1;
    return t;
}

uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

bool is_batch2_template(const MmeTemplate& tmpl) {
    if (tmpl.descs.size() != 2 || tmpl.descs[0].engine != 0 || tmpl.descs[1].engine != 1) return false;
    const auto& w0 = tmpl.descs[0].words;
    const auto& w1 = tmpl.descs[1].words;
    const uint32_t out0_d2 = w0[(0x234u - 8u) / 4u];
    const uint32_t out1_d2 = w1[(0x234u - 8u) / 4u];
    const uint32_t st0_d0  = w0[(0x138u - 8u) / 4u];
    const uint32_t st1_d0  = w1[(0x138u - 8u) / 4u];
    return (out0_d2 != out1_d2) && (st0_d0 == st1_d0);
}

struct PB {
    DirectPlan& P;
    int next_sob = 0;
    std::array<uint32_t, 128> cr{};

    explicit PB(DirectPlan& p) : P(p) {}
    int sob() {
        if (next_sob >= 120) throw std::logic_error("muse15_direct: SOB overflow");
        cr[size_t(next_sob)] = 0;
        return next_sob++;
    }
    void tpc(uint64_t isa, std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
             std::array<uint32_t, 5> grid, uint32_t split_dim, uint32_t tpcs,
             int wait_sob, int sig_sob, uint32_t tpc_cmd = 0x2,
             std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_tpc_grid(isa, ts, srfs, grid, split_dim, tpcs, wait_sob, wt, sig_sob, tpc_cmd, t_tags, 0u, s_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += tpcs;
    }
    void mme(const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
             int wait_sob, int sig_sob, std::array<int, 4> patch_tags = {-1, -1, -1, -1}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_mme(tmpl, a, b, c0, 0, wait_sob, wt, sig_sob, patch_tags);
        if (sig_sob >= 0) cr[size_t(sig_sob)] += tmpl.signal_count;
    }
    void mme_pair(const MmeTemplate& tmpl,
                  uint64_t a0, uint64_t b0, uint64_t c0,
                  uint64_t a1, uint64_t b1, uint64_t c1,
                  int wait_sob, int sig_sob,
                  std::array<int, 4> patch0 = {-1, -1, -1, -1},
                  std::array<int, 4> patch1 = {-1, -1, -1, -1}) {
        const uint32_t wt = (wait_sob >= 0) ? cr[size_t(wait_sob)] : 0u;
        P.add_mme_pair(tmpl, a0, b0, c0, a1, b1, c1, wait_sob, wt, sig_sob, patch0, patch1);
        if (sig_sob >= 0) {
            uint32_t e0s = 0;
            for (const auto& d : tmpl.descs) {
                if (d.engine == 0 && d.signals()) ++e0s;
            }
            cr[size_t(sig_sob)] += 2u * e0s;
        }
    }
    void mme_heads(const MmeTemplate& tmpl,
                   uint64_t a0, uint64_t b0, uint64_t c0,
                   uint64_t a1, uint64_t b1, uint64_t c1,
                   int wait_sob, int sig_sob,
                   std::array<int, 4> patch0 = {-1, -1, -1, -1},
                   std::array<int, 4> patch1 = {-1, -1, -1, -1}) {
        if (is_batch2_template(tmpl)) {
            mme_pair(tmpl, a0, b0, c0, a1, b1, c1, wait_sob, sig_sob, patch0, patch1);
        } else {
            mme(tmpl, a0, b0, c0, wait_sob, sig_sob, patch0);
            mme(tmpl, a1, b1, c1, wait_sob, sig_sob, patch1);
        }
    }
};

std::string m15_t_prefix(uint32_t T) {
    if (T == 1)  return "d1_";
    if (T == 4)  return "b4_";
    if (T == 8)  return "b8_";
    if (T == 16) return "v16_";
    return "pf" + std::to_string(T) + "_";
}

}  // namespace

Muse15Direct::Muse15Direct(const Device& dev, const Stream& stream, const M15ModelView& mv)
    : dev_(dev), stream_(stream), mv_(mv) {
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const char* md = std::getenv("G2E_M15_MME_DIR");
    mme_dir_ = (md && *md) ? std::string(md) : (std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m15");

    static const char* kKernels[] = {
        "m15_embed_norm_q8_gaudi2",
        "m15_embed_norm_q8_mm_gaudi2",
        "m15_post_add_norm_q8_gaudi2",
        "m15_qkv_prep_commit_gaudi2",
        "m15_attn_sm_tile_gaudi2",
        "m15_attn_sm_tile_f8_gaudi2",
        "m15_attn_acc_gate_q8_gaudi2",
        "m15_attn_acc_gate_f8_gaudi2",
        "m15_swiglu_q8_gaudi2",
        "m15_lm_softcap_topk_gaudi2",
    };
    for (const char* k : kKernels) {
        const std::string p = tpc_dir + "/" + k + ".o";
        if (!std::filesystem::exists(p)) {
            std::fprintf(stderr, "[muse15_direct] missing TPC kernel %s\n", p.c_str());
            return;
        }
    }
    if (!muse15_has_mme_template("d1_qkvg_f8", mme_dir_)) {
        std::fprintf(stderr, "[muse15_direct] missing MME templates under %s (no on-disk override, not in embedded bundle)\n",
                     mme_dir_.c_str());
        return;
    }

    {
        // Synapse must configure the TPC/MME QMAN/MMU engines once per process before direct dispatch.
        DeviceBuffer wb(dev_, 1u << 20);
        stream_.zero(wb, 0, wb.size());
        stream_.synchronize();
        GraphBuilder g(dev_);
        const auto a = g.input("a", DType::BF16, {16, 16});
        const auto b = g.input("b", DType::BF16, {16, 16});
        const auto m = g.temp("m", DType::BF16, {16, 16});
        const auto o = g.input("o", DType::BF16, {16, 16});
        g.gemm(a, b, m, false, true);
        g.op("silu_fwd_bf16", {m}, {o});
        auto r = g.compile("muse15_direct_warmup");
        std::vector<Binding> bs = {{"a", &wb, 0}, {"b", &wb, 4096}, {"o", &wb, 8192}};
        r->enqueue(stream_, bs);
        stream_.synchronize();
    }

    rt_ = std::make_unique<DirectRuntime>(dev_);
    DirectRuntime::Options ro;
    ro.spin_wait = true;
    ro.mme_diff = true;
    ro.pdma_patches = true;
    ro.tpc_merge = std::getenv("G2E_M15_TPC_MERGE") && std::atoi(std::getenv("G2E_M15_TPC_MERGE")) != 0;
    rt_->set_options(ro);
    for (const char* k : kKernels) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    use_fp8_proj_ = !mv_.cfg.bf16_all;
    auto env_flag = [](const char* k, bool def_v) {
        const char* s = std::getenv(k);
        return s ? (std::atoi(s) != 0) : def_v;
    };
    fp8_kv_ = use_fp8_proj_ && env_flag("G2E_M15_FP8_KV", true);
    use_gu_bf16_sc_ = use_fp8_proj_ && env_flag("G2E_M15_GU_BF16_SC", true);
    prefill_swiglu_exact_ = env_flag("G2E_M15_PREFILL_SWIGLU_EXACT", true);
    force_step_path_ = env_flag("G2E_M15_STEP", false);
    {
        const char* pcm = std::getenv("G2E_M15_PF_CACHE_MAX");
        const int v = pcm ? std::atoi(pcm) : 3;
        prefill_cache_max_ = size_t(v > 0 ? v : 1);
    }
    const std::string smg_path = tpc_dir + "/m15_sdpa_merge_gate_q8_gaudi2.o";
    if (std::filesystem::exists(smg_path)) {
        isa_["m15_sdpa_merge_gate_q8_gaudi2"] = rt_->load_tpc_elf(smg_path);
    }
    const std::string p2t_path = tpc_dir + "/m15_pan_2tok_gaudi2.o";
    if (std::filesystem::exists(p2t_path)) {
        isa_["m15_pan_2tok_gaudi2"] = rt_->load_tpc_elf(p2t_path);
    }
    const std::string s2t_path = tpc_dir + "/m15_swiglu_2tok_gaudi2.o";
    if (std::filesystem::exists(s2t_path)) {
        isa_["m15_swiglu_2tok_gaudi2"] = rt_->load_tpc_elf(s2t_path);
    }
    const std::string qff_path = tpc_dir + "/m15_qkv_fast_f8_gaudi2.o";
    if (std::filesystem::exists(qff_path)) {
        isa_["m15_qkv_fast_f8_gaudi2"] = rt_->load_tpc_elf(qff_path);
    }
    const std::string sm1p_path = tpc_dir + "/m15_attn_sm_1pass_f8_gaudi2.o";
    if (std::filesystem::exists(sm1p_path)) {
        isa_["m15_attn_sm_1pass_f8_gaudi2"] = rt_->load_tpc_elf(sm1p_path);
    }
    const std::string sm1w_path = tpc_dir + "/m15_attn_sm_1pass_wrp_f8_gaudi2.o";
    if (std::filesystem::exists(sm1w_path)) {
        isa_["m15_attn_sm_1pass_wrp_f8_gaudi2"] = rt_->load_tpc_elf(sm1w_path);
    }
    const std::string smu_path = tpc_dir + "/m15_attn_sm_unm_f8_gaudi2.o";
    if (std::filesystem::exists(smu_path)) {
        isa_["m15_attn_sm_unm_f8_gaudi2"] = rt_->load_tpc_elf(smu_path);
    }
    const std::string smw_path = tpc_dir + "/m15_attn_sm_wrp_f8_gaudi2.o";
    if (std::filesystem::exists(smw_path)) {
        isa_["m15_attn_sm_wrp_f8_gaudi2"] = rt_->load_tpc_elf(smw_path);
    }
    const std::string smc_path = tpc_dir + "/m15_attn_sm_caus_f8_gaudi2.o";
    if (std::filesystem::exists(smc_path)) {
        isa_["m15_attn_sm_caus_f8_gaudi2"] = rt_->load_tpc_elf(smc_path);
    }
    const std::string vcq_path = tpc_dir + "/m15_vc_copy_q_gaudi2.o";
    if (std::filesystem::exists(vcq_path)) {
        isa_["m15_vc_copy_q_gaudi2"] = rt_->load_tpc_elf(vcq_path);
    }
    use_sm_1p_ = fp8_kv_ && env_flag("G2E_M15_SM_1P", false) &&
                 isa_.count("m15_attn_sm_1pass_f8_gaudi2") != 0 && isa_.count("m15_attn_sm_1pass_wrp_f8_gaudi2") != 0;
    use_sm_fast_ = fp8_kv_ && !use_sm_1p_ && env_flag("G2E_M15_SM_FAST", true) &&
                   isa_.count("m15_attn_sm_unm_f8_gaudi2") != 0 && isa_.count("m15_attn_sm_wrp_f8_gaudi2") != 0 &&
                   isa_.count("m15_attn_sm_caus_f8_gaudi2") != 0;
    use_attn_overlap_ = env_flag("G2E_M15_ATTN_OVERLAP", true);
    use_attn_sram_ = env_flag("G2E_M15_ATTN_SRAM", true);
    use_loc3_merge_ = env_flag("G2E_M15_LOC3_MERGE", true);
    if (use_sm_1p_) std::fprintf(stderr, "[muse15_direct] 1-pass H3 SM (UNM+WRP) enabled\n");
    if (use_sm_fast_) std::fprintf(stderr, "[muse15_direct] zero-spill 2-pass SM (UNM+WRP+CAUS) enabled\n");
    if (use_attn_overlap_) std::fprintf(stderr, "[muse15_direct] MME||TPC attention ping-pong overlap enabled\n");
    if (use_attn_sram_) std::fprintf(stderr, "[muse15_direct] attention o_acc+pv_buf SRAM placement enabled\n");
    if (use_loc3_merge_) std::fprintf(stderr, "[muse15_direct] 3-sliding-layer merged V16 plan enabled\n");
    use_sdpa_pf_ = fp8_kv_ && env_flag("G2E_M15_SDPA", false) &&
                   isa_.count("m15_sdpa_merge_gate_q8_gaudi2") != 0;
    if (use_sdpa_pf_) std::fprintf(stderr, "[muse15_direct] Hybrid Synapse sdpa_recomp_fwd_hf8 prefill enabled\n");
    if (use_gu_bf16_sc_ && env_flag("G2E_M15_GU_SRAM", true)) {
        const uint64_t stride = al256(2ull * mv_.cfg.intermediate * 2ull);
        const uint64_t gu_total = uint64_t(mv_.cfg.layers) * stride;
        if (gu_total <= rt_->sram_usable()) {
            const uint64_t gu_off = (rt_->sram_usable() - gu_total) & ~255ull;
            gu_sram_base_ = rt_->sram_base() + gu_off;
            gu_sram_reserved_ = rt_->sram_usable() - gu_off;
            gu_sram_mirror_.assign(size_t(gu_total), 0);
            for (uint32_t L = 0; L < mv_.cfg.layers; ++L) {
                if (!mv_.layers[L].gu.s_bf16) continue;
                const uint64_t bytes = 2ull * mv_.cfg.intermediate * 2ull;
                HostBuffer hb(dev_, bytes);
                rt_->pdma_d2h_sync(mv_.layers[L].gu.s_bf16, hb.data(), bytes);
                std::memcpy(gu_sram_mirror_.data() + size_t(L) * size_t(stride), hb.data(), size_t(bytes));
                const uint64_t dst = gu_sram_base_ + uint64_t(L) * stride;
                rt_->pdma_h2d_sync(hb.data(), dst, bytes);
                mv_.layers[L].gu.s_bf16 = dst;
            }
            std::fprintf(stderr, "[muse15_direct] cached %uL BF16 gu.s_int in SRAM @0x%llx (%llu B reserved, %.2f MiB)\n",
                         mv_.cfg.layers,
                         (unsigned long long)gu_sram_base_,
                         (unsigned long long)gu_sram_reserved_,
                         double(mv_.cfg.layers) * double(stride) / double(1ull << 20));
        } else {
            std::fprintf(stderr, "[muse15_direct] gu.s_int SRAM skipped: need %llu B > usable %llu B\n",
                         (unsigned long long)gu_total, (unsigned long long)rt_->sram_usable());
        }
    }
    if (fp8_kv_) std::fprintf(stderr, "[muse15_direct] FP8 KV cache + _f8bf attention enabled (s_q=32, s_k=16, s_v=4)\n");

    ensure_scratch(64u);
    ensure_attn_scratch(256u, kTile4K);
    ready_ = true;
}

Muse15Direct::~Muse15Direct() = default;

void Muse15Direct::restore_sram_cache() {
    if (gu_sram_base_ && !gu_sram_mirror_.empty()) {
        rt_->pdma_h2d_sync(gu_sram_mirror_.data(), gu_sram_base_, gu_sram_mirror_.size());
    }
}

void Muse15Direct::zero_new_target_kv(uint32_t global_cap, uint32_t pos0,
                                      std::span<const uint64_t> k_caches,
                                      std::span<const uint64_t> v_caches) {
    const uint32_t layers = uint32_t(std::min<size_t>(mv_.cfg.layers, std::min(k_caches.size(), v_caches.size())));
    if (!layers) return;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t row_bytes = uint64_t(mv_.cfg.head_dim) * eb;
    bool any = false;
    auto mark = [&](uint64_t addr, uint64_t bytes) -> bool {
        auto it = zeroed_kv_map_.find(addr);
        if (it != zeroed_kv_map_.end() && it->second == bytes) return false;
        zeroed_kv_map_[addr] = bytes;
        return true;
    };
    auto zero_range = [&](uint64_t addr, uint64_t bytes) {
        if (!bytes || (addr & 3ull) != 0 || (bytes & 3ull) != 0) return;
        constexpr uint64_t kMaxChunkBytes = 1ull << 30;  // 1 GiB per memset (always fits uint32_t dword count)
        uint64_t off = 0;
        while (off < bytes) {
            const uint64_t chunk = std::min<uint64_t>(kMaxChunkBytes, bytes - off);
            check(synMemsetD32Async(addr + off, 0, uint32_t(chunk / 4ull), stream_.handle()),
                  "muse15_direct zero kv cache");
            off += chunk;
        }
        any = true;
    };
    for (uint32_t L = 0; L < layers; ++L) {
        const uint32_t cap = mv_.cfg.is_sliding[L] ? kLocalRingCap : global_cap;
        if (!cap) continue;
        const uint64_t bytes = uint64_t(mv_.cfg.kv_heads) * uint64_t(cap) * row_bytes;
        const uint64_t addrs[2] = {k_caches[L], v_caches[L]};
        bool fresh[2] = {false, false};
        for (int w = 0; w < 2; ++w) {
            if (addrs[w]) fresh[w] = mark(addrs[w], bytes);
        }
        if (!fresh[0] && !fresh[1]) continue;
        // After set_capacity() grew the KV cache, rows [0, pos0) were copied from the old allocation; zero only the
        // unwritten tail per KV head. A fresh engine (pos0 == 0) zeroes the whole buffer.
        const uint32_t start_row = std::min<uint32_t>(pos0, cap);
        for (int w = 0; w < 2; ++w) {
            if (!fresh[w]) continue;
            if (start_row == 0u) {
                zero_range(addrs[w], bytes);
            } else {
                for (uint32_t h = 0; h < mv_.cfg.kv_heads; ++h) {
                    const uint64_t head_base = addrs[w] + uint64_t(h) * uint64_t(cap) * row_bytes;
                    zero_range(head_base + uint64_t(start_row) * row_bytes,
                               uint64_t(cap - start_row) * row_bytes);
                }
            }
        }
    }
    if (any) stream_.synchronize();
}

void Muse15Direct::enable_vc_capture(bool on) {
    if (vc_enabled_ == on) return;
    if (on) {
        if (!fp8_kv_ || !isa_.count("m15_vc_copy_q_gaudi2")) {
            std::fprintf(stderr, "[muse15_direct] VeriCompact Q capture requires FP8 KV and m15_vc_copy_q_gaudi2\n");
            return;
        }
        const uint32_t nL = mv_.cfg.layers;
        if (nL > 39u && !mv_.layers[23].is_sliding && !mv_.layers[31].is_sliding && !mv_.layers[39].is_sliding) {
            vc_layers_ = {23, 31, 39};
        }
        if (!vc_q_buf_.size()) {
            vc_q_buf_ = DeviceBuffer(dev_, al256(3ull * 2ull * 256ull * 128ull));  // 192 KiB
            stream_.zero(vc_q_buf_, 0, vc_q_buf_.size());
            stream_.synchronize();
        }
        std::fprintf(stderr, "[muse15_direct] VeriCompact Q capture enabled on global NoPE layers [%d,%d,%d]\n",
                     vc_layers_[0], vc_layers_[1], vc_layers_[2]);
    }
    vc_enabled_ = on;
    invalidate_buckets();
}

void Muse15Direct::set_fp8_lm_head(uint64_t q_addr, uint64_t s_lin_addr) {
    if (lm_f8_q_ != q_addr || lm_f8_s_ != s_lin_addr) {
        lm_f8_q_ = q_addr;
        lm_f8_s_ = s_lin_addr;
        if (lm_f8_s_ != 0) {
            const uint32_t V = mv_.cfg.vocab;
            lm_f8_s_host_.resize(V);
            rt_->pdma_d2h_sync(lm_f8_s_, lm_f8_s_host_.data(), uint64_t(V) * 4ull);
        } else {
            lm_f8_s_host_.clear();
        }
        invalidate_buckets();
    }
}

void Muse15Direct::set_embed_spans(std::vector<MuseEmbedSpan> spans) {
    const uint64_t row_bytes = uint64_t(mv_.cfg.hidden) * 2ull;
    for (const auto& sp : spans) {
        if (!sp.feats) throw std::out_of_range("Muse15Direct::set_embed_spans: null features buffer");
        const uint64_t nbytes = uint64_t(sp.tok_len) * row_bytes;
        if (sp.byte_offset > sp.feats->size() || nbytes > sp.feats->size() - sp.byte_offset)
            throw std::out_of_range("Muse15Direct::set_embed_spans: span out of bounds");
    }
    embed_spans_ = std::move(spans);
}

bool Muse15Direct::prepare_mm_embed(uint32_t pos0, uint32_t T, uint32_t Tb, uint64_t& out_ext_addr) {
    out_ext_addr = 0;
    if (embed_spans_.empty() || T == 0) return false;
    const uint32_t chunk_end = pos0 + T;
    struct Hit {
        const MuseEmbedSpan* sp;
        uint32_t a0, a1;
    };
    std::vector<Hit> hits;
    for (const auto& sp : embed_spans_) {
        if (!sp.feats || sp.tok_len == 0) continue;
        const uint32_t a0 = std::max(pos0, sp.tok_start);
        const uint32_t a1 = std::min(chunk_end, sp.tok_start + sp.tok_len);
        if (a0 < a1) hits.push_back({&sp, a0, a1});
    }
    if (hits.empty()) return false;

    int32_t* ext_map = reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_ext_map_off_);
    for (uint32_t i = 0; i < Tb; ++i) ext_map[i] = -1;

    const uint64_t row_bytes = uint64_t(mv_.cfg.hidden) * 2ull;
    const DeviceBuffer* single_buf = hits[0].sp->feats;
    uint64_t min_off = UINT64_MAX;
    uint64_t max_end_off = 0;
    bool can_zero_copy = true;
    for (const auto& h : hits) {
        if (h.sp->feats != single_buf) { can_zero_copy = false; break; }
        const uint64_t s_off = h.sp->byte_offset + uint64_t(h.a0 - h.sp->tok_start) * row_bytes;
        const uint64_t e_off = s_off + uint64_t(h.a1 - h.a0) * row_bytes;
        min_off = std::min(min_off, s_off);
        max_end_off = std::max(max_end_off, e_off);
    }
    if (can_zero_copy) {
        if ((min_off & 255ull) != 0 || ((max_end_off - min_off) / row_bytes) > 262144ull) {
            can_zero_copy = false;
        } else {
            for (const auto& h : hits) {
                const uint64_t s_off = h.sp->byte_offset + uint64_t(h.a0 - h.sp->tok_start) * row_bytes;
                if (((s_off - min_off) % row_bytes) != 0) { can_zero_copy = false; break; }
            }
        }
    }

    if (can_zero_copy) {
        out_ext_addr = single_buf->address() + min_off;
        for (const auto& h : hits) {
            const uint64_t s_off = h.sp->byte_offset + uint64_t(h.a0 - h.sp->tok_start) * row_bytes;
            const int32_t base_row = int32_t((s_off - min_off) / row_bytes);
            for (uint32_t p = h.a0; p < h.a1; ++p) {
                ext_map[p - pos0] = base_row + int32_t(p - h.a0);
            }
        }
        return true;
    }

    // Multi-buffer fallback (e.g., separate DeviceBuffers in unit tests): pack overlapping rows into mm_ext_buf_.
    uint32_t total_rows = 0;
    for (const auto& h : hits) total_rows += (h.a1 - h.a0);
    const uint64_t need_bytes = al256(uint64_t(total_rows) * row_bytes);
    if (mm_ext_buf_.size() < need_bytes) mm_ext_buf_ = DeviceBuffer(dev_, need_bytes);
    uint32_t dst_row = 0;
    for (const auto& h : hits) {
        const uint32_t cnt = h.a1 - h.a0;
        const uint64_t src_off = h.sp->byte_offset + uint64_t(h.a0 - h.sp->tok_start) * row_bytes;
        const uint64_t dst_off = uint64_t(dst_row) * row_bytes;
        stream_.copy(*h.sp->feats, src_off, mm_ext_buf_, dst_off, uint64_t(cnt) * row_bytes);
        for (uint32_t k = 0; k < cnt; ++k) ext_map[(h.a0 - pos0) + k] = int32_t(dst_row + k);
        dst_row += cnt;
    }
    stream_.synchronize();
    out_ext_addr = mm_ext_buf_.address();
    return true;
}

DirectPlan* Muse15Direct::ensure_emb_mm(std::unique_ptr<DirectPlan>& slot, uint32_t Tb, bool tpc_lean, uint64_t ext_addr) {
    if (!slot) {
        const uint32_t H = mv_.cfg.hidden;
        const uint32_t V = mv_.cfg.vocab;
        const uint64_t ctrl_ids_addr = ctrl_pack_.address() + ctrl_ids_off_;
        const uint64_t ctrl_ext_map_addr = ctrl_pack_.address() + ctrl_ext_map_off_;
        const uint32_t rms_eps_b = f32_bits(mv_.cfg.rms_norm_eps);
        const uint64_t isa_emb_mm = isa_.at("m15_embed_norm_q8_mm_gaudi2");
        slot = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) slot->set_tpc_lean(true);
        PB b(*slot);
        DirectTpcTensor ts[] = {
            dt(ctrl_ids_addr,         DType::I32,  {Tb}),
            dt(mv_.embed,             DType::BF16, {H, V}),
            dt(mv_.layers[0].in_norm, DType::BF16, {H}),
            dt(ext_addr,              DType::BF16, {H, 262144u}),
            dt(ctrl_ext_map_addr,     DType::I32,  {Tb}),
            dt(h_buf_.address(),      DType::BF16, {H, Tb}),
            dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
            dt(x_f8_.address(),       DType::F8,   {H, Tb}),
            dt(x_sc_.address(),       DType::F32,  {64, Tb}),
        };
        const int ttags[9] = {-1, -1, -1, 1, -1, -1, -1, -1, -1};
        uint32_t srfs[] = {rms_eps_b, use_fp8_proj_ ? 1u : 2u};
        b.tpc(isa_emb_mm, ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1, 0x2, ttags);
        slot->prepare();
    } else {
        slot->patch_addr(1, ext_addr);
    }
    return slot.get();
}

int32_t Muse15Direct::run_forward_embeds(const DeviceBuffer& embeds_bf16, uint64_t byte_offset, uint32_t T,
                                         uint32_t pos0, std::span<const uint64_t> k_caches,
                                         std::span<const uint64_t> v_caches, uint32_t global_cap,
                                         bool want_logits, bool want_argmax,
                                         float* logits_out, uint64_t taps_dst, uint32_t taps_stride_rows) {
    if (T == 0) return -1;
    auto saved_spans = std::move(embed_spans_);
    struct RestoreSpans {
        std::vector<MuseEmbedSpan>& dst;
        std::vector<MuseEmbedSpan> saved;
        ~RestoreSpans() { dst = std::move(saved); }
    } guard{embed_spans_, std::move(saved_spans)};
    set_embed_spans({MuseEmbedSpan{&embeds_bf16, byte_offset, pos0, T}});
    std::vector<int32_t> dummy_toks(T, mv_.cfg.pad_token_id);
    return run_forward(dummy_toks, pos0, k_caches, v_caches, global_cap, want_logits, want_argmax,
                       logits_out, taps_dst, taps_stride_rows);
}

std::vector<float> Muse15Direct::debug_embed_normed(std::span<const int32_t> tokens, uint32_t pos0) {
    const uint32_t T_total = uint32_t(tokens.size());
    const uint32_t H = mv_.cfg.hidden;
    std::vector<float> out(size_t(T_total) * H);
    if (T_total == 0) return out;
    const uint32_t kMaxChunk = 2048u;
    for (uint32_t off = 0; off < T_total; off += kMaxChunk) {
        const uint32_t T = std::min<uint32_t>(kMaxChunk, T_total - off);
        uint32_t Tb = 2048u;
        for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
            if (T <= b) { Tb = b; break; }
        }
        ensure_scratch(Tb);
        int32_t* ids_p = reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_ids_off_);
        for (uint32_t i = 0; i < T; ++i) ids_p[i] = tokens[off + i];
        for (uint32_t i = T; i < Tb; ++i) ids_p[i] = mv_.cfg.pad_token_id;
        *reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_pos_off_) = int32_t(pos0 + off);
        uint64_t ext_addr = 0;
        const bool has_mm = prepare_mm_embed(pos0 + off, T, Tb, ext_addr);
        const size_t pack_bytes = size_t(ctrl_cs_off_);
        std::unique_ptr<DirectPlan> pl;
        DirectPlan* p = nullptr;
        if (has_mm) {
            p = ensure_emb_mm(pl, Tb, false, ext_addr);
        } else {
            pl = std::make_unique<DirectPlan>(*rt_);
            PB b(*pl);
            const uint32_t V = mv_.cfg.vocab;
            DirectTpcTensor ts[] = {
                dt(ctrl_pack_.address() + ctrl_ids_off_, DType::I32,  {Tb}),
                dt(mv_.embed,                            DType::BF16, {H, V}),
                dt(mv_.layers[0].in_norm,                DType::BF16, {H}),
                dt(h_buf_.address(),                     DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),                    DType::BF16, {H, Tb}),
                dt(x_f8_.address(),                      DType::F8,   {H, Tb}),
                dt(x_sc_.address(),                      DType::F32,  {64, Tb}),
            };
            uint32_t srfs[] = {f32_bits(mv_.cfg.rms_norm_eps), use_fp8_proj_ ? 1u : 2u};
            b.tpc(isa_.at("m15_embed_norm_q8_gaudi2"), ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
            pl->prepare();
            p = pl.get();
        }
        DirectPlan* chain[] = {p};
        rt_->run_chain_io(chain, h2d_pack_.data(), ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);
        const uint64_t bytes = uint64_t(T) * H * 2ull;
        std::vector<uint16_t> raw(size_t(T) * H);
        rt_->pdma_d2h_sync(h_buf_.address(), raw.data(), bytes);
        for (size_t i = 0; i < raw.size(); ++i) {
            const uint32_t u = uint32_t(raw[i]) << 16;
            float v = 0.0f;
            std::memcpy(&v, &u, 4);
            out[size_t(off) * H + i] = v;
        }
    }
    return out;
}

const MmeTemplate& Muse15Direct::tmpl(const std::string& name) {
    auto it = mme_.find(name);
    if (it != mme_.end()) return it->second;
    MmeTemplate t = muse15_load_mme_template(name, mme_dir_);
    return mme_.emplace(name, std::move(t)).first->second;
}

void Muse15Direct::invalidate_buckets() {
    ++invalidate_buckets_count_;
    buckets_.clear();
    batch_buckets_.clear();
    batch_slot_fused_[0].clear();
    batch_slot_fused_[1].clear();
    batch_attn_pool_.clear();
    last_batch_Tb_ = 0;
    prefill_cache_.clear();
    prefill_lru_.clear();
}

void Muse15Direct::maybe_evict_prefills(uint32_t keep_tb, uint64_t high_water_bytes) {
    if (!rt_) return;
    while (rt_->code_pool_bytes() > high_water_bytes && !prefill_lru_.empty()) {
        auto it = prefill_lru_.end();
        for (auto p = prefill_lru_.begin(); p != prefill_lru_.end(); ++p) {
            if (uint32_t(*p & 0xffffffffull) != keep_tb) { it = p; break; }
        }
        if (it == prefill_lru_.end()) break;
        const uint64_t victim = *it;
        prefill_lru_.erase(it);
        prefill_cache_.erase(victim);
    }
}

void Muse15Direct::ensure_scratch(uint32_t T) {
    if (h_buf_.size() && T <= max_T_) return;
    invalidate_buckets();
    max_T_ = std::max(max_T_, T);
    const uint64_t H = mv_.cfg.hidden;         // 6656
    const uint64_t F = mv_.cfg.intermediate;   // 19968
    const uint64_t Q = mv_.cfg.q_dim();        // 4096
    const uint64_t QKVG = mv_.cfg.qkvg_dim();  // 8704
    const uint64_t V = mv_.cfg.vocab;          // 202048
    const uint64_t M = uint64_t(max_T_) * mv_.cfg.g_ratio();  // 16 * T

    ctrl_ids_off_ = 0;
    ctrl_pos_off_ = al256(uint64_t(max_T_) * 4);
    ctrl_ext_map_off_ = ctrl_pos_off_ + 8ull * 256ull;  // 8 independent 256B-aligned pos0 slots for B=1..8
    ctrl_cs_off_  = ctrl_ext_map_off_ + al256(uint64_t(max_T_) * 4);
    const uint64_t pack_bytes = ctrl_cs_off_ + al256(uint64_t(max_T_) * 4 * 64 * 4);
    ctrl_pack_  = DeviceBuffer(dev_, pack_bytes);
    h2d_pack_.assign(size_t(pack_bytes), 0);
    dummy_taps_ = DeviceBuffer(dev_, al256(uint64_t(std::min<uint32_t>(max_T_, 2048u)) * 5ull * H * 2ull));
    h_buf_      = DeviceBuffer(dev_, al256(uint64_t(max_T_) * H * 2));
    raw_buf_    = DeviceBuffer(dev_, al256(uint64_t(max_T_) * std::max<uint64_t>(2 * F, QKVG) * 2));
    x_bf16_     = DeviceBuffer(dev_, al256(uint64_t(max_T_) * H * 2));
    x_f8_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * H));
    x_sc_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 64 * 4));
    q_buf_      = DeviceBuffer(dev_, al256(2ull * M * 128 * 2));
    g_sig_      = DeviceBuffer(dev_, al256(uint64_t(max_T_) * Q * 2));
    kv_bf16_buf_= DeviceBuffer(dev_, al256(uint64_t(max_T_) * 512 * 2));
    o_f8_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * Q));
    o_sc_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 64 * 4));
    y_bf16_     = DeviceBuffer(dev_, al256(uint64_t(max_T_) * F * 2));
    cmax_buf_   = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 24 * 64 * 4));
    y_f8_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * F));
    y_sc_       = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 64 * 4));
    logits_buf_ = DeviceBuffer(dev_, al256(uint64_t(std::min<uint32_t>(max_T_, 16u)) * V * 4));
    part_val_   = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 24 * 64 * 4));
    part_idx_   = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 24 * 64 * 4));
    part_meta_  = DeviceBuffer(dev_, al256(uint64_t(max_T_) * 6 * 64 * 4));
    out_val_    = DeviceBuffer(dev_, al256(std::max<uint64_t>(uint64_t(max_T_), 8ull) * 64 * 4));
    out_argmax_ = DeviceBuffer(dev_, al256(std::max<uint64_t>(uint64_t(max_T_), 8ull) * 64 * 4));

    for (const DeviceBuffer* zb : {&h_buf_, &x_bf16_, &x_f8_, &x_sc_, &g_sig_, &o_f8_, &o_sc_, &out_argmax_}) {
        if (zb->size()) stream_.zero(*zb, 0, zb->size());
    }
    stream_.synchronize();

    argmax_host_= std::make_unique<HostBuffer>(dev_, al256(std::max<uint64_t>(uint64_t(max_T_), 8ull) * 64 * 4));
    logits_host_= std::make_unique<HostBuffer>(dev_, al256(V * 4));
}

void Muse15Direct::ensure_attn_scratch(uint32_t QT, uint32_t S_tile) {
    const uint32_t Mq = QT * mv_.cfg.g_ratio();
    if (scores_buf_[0].size() && Mq <= max_Mq_ && S_tile <= max_St_) return;
    invalidate_buckets();
    max_Mq_ = std::max(max_Mq_, Mq);
    max_St_ = std::max(max_St_, S_tile);
    for (int s = 0; s < 2; ++s) {
        scores_buf_[s] = DeviceBuffer(dev_, al256(2ull * max_Mq_ * max_St_ * 2ull));
        probs_buf_[s]  = DeviceBuffer(dev_, al256(2ull * max_Mq_ * max_St_ * 2ull));
        pv_buf_[s]     = DeviceBuffer(dev_, al256(2ull * max_Mq_ * 128ull * 2ull));
        m_buf_[s]      = DeviceBuffer(dev_, al256(2ull * max_Mq_ * 64ull * 4ull));
        l_buf_[s]      = DeviceBuffer(dev_, al256(2ull * max_Mq_ * 64ull * 4ull));
        alpha_buf_[s]  = DeviceBuffer(dev_, al256(2ull * max_Mq_ * 64ull * 4ull));
    }
    o_acc_ = DeviceBuffer(dev_, al256(2ull * max_Mq_ * 128ull * 4ull));
    const uint64_t o_sz  = al256(2ull * max_Mq_ * 128ull * 4ull);
    const uint64_t pv_sz = al256(2ull * max_Mq_ * 128ull * 2ull);
    const uint64_t attn_budget = (rt_->sram_usable() > gu_sram_reserved_)
                                     ? (rt_->sram_usable() - gu_sram_reserved_) : 0ull;
    const uint64_t sram_o = rt_->sram_base();
    bool place_sram = use_attn_sram_ && (o_sz + 2ull * pv_sz) <= attn_budget;
    if (place_sram) {
        const uint64_t pv0_c = sram_o + o_sz;
        const uint64_t pv1_c = pv0_c + pv_sz;
        place_sram = (gu_sram_reserved_ == 0) || (pv1_c + pv_sz <= gu_sram_base_);
    }
    if (place_sram) {
        o_acc_addr_ = sram_o;
        pv_addr_[0] = o_acc_addr_ + o_sz;
        pv_addr_[1] = pv_addr_[0] + pv_sz;
        attn_in_sram_ = true;
    } else {
        o_acc_addr_ = o_acc_.address();
        pv_addr_[0] = pv_buf_[0].address();
        pv_addr_[1] = pv_buf_[1].address();
        attn_in_sram_ = false;
    }
}

void Muse15Direct::ensure_sdpa_scratch(uint32_t Tb, uint32_t n_splits) {
    if (!sdpa_sc_.size()) {
        sdpa_sc_ = DeviceBuffer(dev_, 2048);
        HostBuffer hsc(dev_, 2048);
        std::memset(hsc.data(), 0, 2048);
        const float sv[5] = {1.0f, 1.0f, 0.25f, 128.0f, 1.0f / 128.0f};
        for (int i = 0; i < 5; ++i) std::memcpy(static_cast<uint8_t*>(hsc.data()) + i * 256, &sv[i], 4);
        stream_.upload(hsc, 0, sdpa_sc_, 0, 2048);
        stream_.synchronize();
        sdpa_kv_lin_ = DeviceBuffer(dev_, al256(2ull * 2ull * kLocalRingCap * 128ull));  // K + V contiguous [2,4096,128]
    }
    if (Tb > sdpa_max_T_ || n_splits > sdpa_max_splits_) {
        sdpa_max_T_ = std::max(sdpa_max_T_, Tb);
        sdpa_max_splits_ = std::max(sdpa_max_splits_, std::max(n_splits, 8u));
        const uint64_t o_per = 2ull * 16ull * sdpa_max_T_ * 128ull * 2ull;
        const uint64_t m_per = 2ull * 16ull * sdpa_max_T_ * 2ull;
        sdpa_o_all_ = DeviceBuffer(dev_, al256(uint64_t(sdpa_max_splits_) * o_per));
        sdpa_m_all_ = DeviceBuffer(dev_, al256(uint64_t(sdpa_max_splits_) * m_per));
        sdpa_l_all_ = DeviceBuffer(dev_, al256(uint64_t(sdpa_max_splits_) * m_per));
    }
}

Recipe& Muse15Direct::get_sdpa_recipe(uint32_t Q, uint32_t K, bool causal, bool swa, bool stats) {
    const uint64_t key = (uint64_t(Q) << 32) | (uint64_t(K) << 8) |
                         (causal ? 4ull : 0ull) | (swa ? 2ull : 0ull) | (stats ? 1ull : 0ull);
    auto it = sdpa_recipes_.find(key);
    if (it != sdpa_recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    auto dsq = g.input("dsq", DType::F32, {1});
    auto dsk = g.input("dsk", DType::F32, {1});
    auto dv  = g.input("dv",  DType::F32, {1});
    auto qs  = g.input("qs",  DType::F32, {1});
    auto ds  = g.input("ds",  DType::F32, {1});
    ns_Sdpa::ParamsV7 p{};
    p.scale = 1.0f / 512.0f;
    p.is_causal = causal;
    p.is_inference = !stats;
    p.softmax_mode = SdpaSoftmaxMode_t::SDPA_SOFTMAX_HF8_1C;
    p.flags = 0x4002f00;
    p.wl = swa ? 0 : -1;
    p.wr = swa ? int(mv_.cfg.sliding_window - 1u) : -1;
    for (int h = 0; h < 2; ++h) {
        const std::string hs = std::to_string(h);
        auto q = g.input("q" + hs, DType::F8, {1, 16, Q, 128});
        auto k = g.input("k" + hs, DType::F8, {1, 1,  K, 128});
        auto v = g.input("v" + hs, DType::F8, {1, 1,  K, 128});
        auto o = g.input("o" + hs, DType::BF16, {1, 16, Q, 128});
        std::vector<TensorId> ins = {q, k, v, kNoTensor, kNoTensor, dsq, dsk, dv, qs, kNoTensor, ds, kNoTensor, kNoTensor};
        std::vector<TensorId> outs = {o};
        if (stats) {
            outs.push_back(g.input("m" + hs, DType::BF16, {1, 16, Q, 1}));
            outs.push_back(g.input("l" + hs, DType::BF16, {1, 16, Q, 1}));
        }
        g.op("sdpa_recomp_fwd_hf8", std::span<const TensorId>(ins), std::span<const TensorId>(outs), &p, sizeof(p));
    }
    const std::string nm = "m15_sdpa_q" + std::to_string(Q) + "_k" + std::to_string(K) +
                           (causal ? "_c" : "") + (swa ? "_swa" : "") + (stats ? "_st" : "");
    auto r = g.compile(nm);
    return *sdpa_recipes_.emplace(key, std::move(r)).first->second;
}

void Muse15Direct::fill_rope_host(uint32_t pos0, uint32_t T, float* dst) {
    // Exact FP64 cos/sin -> F32 for NeoX half-split [0..63], [64..127], packed for TPC ev/od pairs:
    //   [64, 4, T] = (cos_e, cos_o, sin_e, sin_o), lanes 0..31 hold -sin, lanes 32..63 hold +sin!
    const double theta = double(mv_.cfg.rope_theta);
    const uint32_t D = mv_.cfg.head_dim;  // 128
    float inv[64];
    for (uint32_t k = 0; k < D / 2; ++k) {
        inv[k] = float(1.0 / std::pow(theta, double(2 * k) / double(D)));
    }
    for (uint32_t t = 0; t < T; ++t) {
        const double p = double(pos0 + t);
        float* base = dst + size_t(t) * 256;
        float* ce = base;
        float* co = base + 64;
        float* se = base + 128;
        float* so = base + 192;
        for (uint32_t l = 0; l < 64; ++l) {
            const uint32_t d_e = 2 * l;        // 0, 2, ..., 126
            const uint32_t d_o = d_e + 1;      // 1, 3, ..., 127
            const uint32_t f_e = d_e % (D / 2);
            const uint32_t f_o = d_o % (D / 2);
            const double ang_e = p * double(inv[f_e]);
            const double ang_o = p * double(inv[f_o]);
            ce[l] = float(std::cos(ang_e));
            co[l] = float(std::cos(ang_o));
            const float sn_e = float(std::sin(ang_e));
            const float sn_o = float(std::sin(ang_o));
            se[l] = (d_e < D / 2) ? -sn_e : sn_e;
            so[l] = (d_o < D / 2) ? -sn_o : sn_o;
        }
    }
}

std::unique_ptr<DirectPlan> Muse15Direct::build_attn_group(
    uint32_t Tb, uint32_t L, uint32_t tb, uint32_t te, uint32_t n_tiles_q,
    std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches, uint32_t global_cap,
    uint32_t single_S_tile, uint32_t tile_step, bool use_wrp, uint32_t unm_end, bool patch_kv) {
    const auto& lv = mv_.layers[L];
    const uint32_t cap = lv.is_sliding ? kLocalRingCap : global_cap;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t Mq = Tb * mv_.cfg.g_ratio();
    const std::string ap = "a" + std::to_string(Tb) + "_";
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t kv_head_bytes = uint64_t(cap) * 128ull * eb;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const uint32_t S_tile = (n_tiles_q == 1u) ? single_S_tile : tile_step;
    const bool allow_unm = use_sm_fast_ && fp8_kv_ && !lv.is_sliding && ((Mq & 3u) == 0u);
    const bool allow_wrp = use_sm_fast_ && fp8_kv_ && lv.is_sliding && use_wrp && S_tile == kTile4K && ((Mq & 3u) == 0u);
    const uint64_t isa_sm_def = isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_sm_unm = allow_unm ? isa_.at("m15_attn_sm_unm_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_sm_wrp = allow_wrp ? isa_.at("m15_attn_sm_wrp_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    auto plan = std::make_unique<DirectPlan>(*rt_);
    if (tpc_lean) plan->set_tpc_lean(true);
    PB b(*plan);
    const uint32_t nt = te - tb;
    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);
    const uint64_t dummy_kv = scores_buf_[0].address();

    auto emit_qk = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = tb + k;
        const int slot = int(k & 1u);
        const uint32_t k_base = ti * tile_step;
        const uint64_t k0 = patch_kv ? dummy_kv : (k_caches[L] + uint64_t(k_base) * 128ull * eb);
        const uint64_t k1 = patch_kv ? dummy_kv : (k0 + kv_head_bytes);
        const uint64_t sc0 = scores_buf_[slot].address();
        const uint64_t sc1 = sc0 + uint64_t(Mq) * S_tile * 2ull;
        if (patch_kv) {
            const std::array<int, 4> p0 = {-1, 10 + int(k) * 4 + 0, -1, -1};
            const std::array<int, 4> p1 = {-1, 10 + int(k) * 4 + 1, -1, -1};
            b.mme_heads(t_qk, q_buf_.address(), k0, sc0,
                        q_buf_.address() + uint64_t(Mq) * 128ull * eb, k1, sc1, w_sob, s_sob, p0, p1);
        } else {
            b.mme_heads(t_qk, q_buf_.address(), k0, sc0,
                        q_buf_.address() + uint64_t(Mq) * 128ull * eb, k1, sc1, w_sob, s_sob);
        }
    };
    auto emit_sm = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = tb + k;
        const int slot = int(k & 1u);
        const bool is_last = (ti + 1u == n_tiles_q);
        const int mi_i = int(ti & 1u);
        const int mo_i = int((ti + 1u) & 1u);
        const bool is_unm = allow_unm && (ti < unm_end);
        const bool is_wrp = allow_wrp && (nt == 1u);
        const uint64_t k_isa = is_wrp ? isa_sm_wrp : (is_unm ? isa_sm_unm : isa_sm_def);
        const uint32_t g0 = (is_wrp || is_unm) ? (Mq >> 2) : Mq;
        DirectTpcTensor sts[] = {
            dt(scores_buf_[slot].address(), DType::BF16, {S_tile, Mq, 2}),
            dt(ctrl_pos_addr,               DType::I32,  {1}),
            dt(m_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(probs_buf_[slot].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, Mq, 2}),
            dt(m_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
        };
        if (fp8_kv_) {
            uint32_t ssrfs[] = {
                ti * tile_step, ti, is_last ? 1u : 0u,
                lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                cap, lv.is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu,
                f32_bits(1.0f / 512.0f), f32_bits(0.25f)
            };
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob);
        } else {
            uint32_t ssrfs[] = {
                ti * tile_step, ti, is_last ? 1u : 0u,
                lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                cap, lv.is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu
            };
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob);
        }
    };
    auto emit_pv = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = tb + k;
        const int slot = int(k & 1u);
        const uint64_t v0 = patch_kv ? dummy_kv : (v_caches[L] + uint64_t(ti * tile_step) * 128ull * eb);
        const uint64_t v1 = patch_kv ? dummy_kv : (v0 + kv_head_bytes);
        const uint64_t pr0 = probs_buf_[slot].address();
        const uint64_t pr1 = pr0 + uint64_t(Mq) * S_tile * eb;
        const uint64_t pv0 = pv_addr_[slot];
        const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
        if (patch_kv) {
            const std::array<int, 4> p0 = {-1, 10 + int(k) * 4 + 2, -1, -1};
            const std::array<int, 4> p1 = {-1, 10 + int(k) * 4 + 3, -1, -1};
            b.mme_heads(t_pv, pr0, v0, pv0, pr1, v1, pv1, w_sob, s_sob, p0, p1);
        } else {
            b.mme_heads(t_pv, pr0, v0, pv0, pr1, v1, pv1, w_sob, s_sob);
        }
    };
    auto emit_acc = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = tb + k;
        const int slot = int(k & 1u);
        const bool is_last = (ti + 1u == n_tiles_q);
        const int mo_i = int((ti + 1u) & 1u);
        uint32_t asrfs[] = {ti, is_last ? 1u : 0u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, Tb}),
                dt(o_f8_.address(),             DType::F8,   {Q, Tb}),
                dt(o_sc_.address(),             DType::F32,  {64, Tb}),
            };
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), w_sob, s_sob);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, Tb}),
                dt(o_f8_.address(),             DType::F8,   {Q, Tb}),
                dt(o_sc_.address(),             DType::F32,  {64, Tb}),
            };
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), w_sob, s_sob);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        }
    };

    if (nt == 1u) {
        const int sq = b.sob(), ss = b.sob(), sp = b.sob();
        emit_qk(0, -1, sq);
        emit_sm(0, sq, ss);
        emit_pv(0, ss, sp);
        emit_acc(0, sp, -1);
    } else if (use_attn_overlap_ && nt >= 2u) {
        // Combined-SOB race-free MME||TPC overlap DAG: sr[k] aggregates all signalers
        // {qk(k), sm(k-1), acc(k-2)} so cross-TPC transitions (e.g. unm->sm_tile or tpcs<24)
        // never race while keeping MME (qk/pv) overlapped with TPC (sm/acc).
        std::vector<int> sr(nt + 1u), sp(nt);
        for (uint32_t k = 0; k <= nt; ++k) sr[k] = b.sob();
        for (uint32_t k = 0; k < nt; ++k) sp[k] = b.sob();
        emit_qk(0, -1, sr[0]);
        emit_qk(1, -1, sr[1]);
        emit_sm(0, sr[0], sr[1]);
        emit_pv(0, sr[1], sp[0]);
        for (uint32_t k = 1u; k < nt; ++k) {
            if (k + 1u < nt) emit_qk(k + 1u, sr[k], sr[k + 1u]);
            emit_sm(k, sr[k], sr[k + 1u]);
            emit_acc(k - 1u, sp[k - 1u], sr[k + 1u]);
            emit_pv(k, sr[k + 1u], sp[k]);
        }
        emit_acc(nt - 1u, sp[nt - 1u], -1);
    } else {
        std::vector<int> sq(nt), ss(nt), sp(nt), sa(nt);
        for (uint32_t k = 0; k < nt; ++k) { sq[k] = b.sob(); ss[k] = b.sob(); sp[k] = b.sob(); sa[k] = b.sob(); }
        int prev = -1;
        for (uint32_t k = 0; k < nt; ++k) {
            emit_qk(k, prev, sq[k]);
            emit_sm(k, sq[k], ss[k]);
            emit_pv(k, ss[k], sp[k]);
            const int s_next = (k + 1u == nt) ? -1 : sa[k];
            emit_acc(k, sp[k], s_next);
            prev = s_next;
        }
    }
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Muse15Direct::build_loc3_wrp_plan(
    uint32_t Tb, uint32_t L0, std::span<const uint64_t> k_caches,
    std::span<const uint64_t> v_caches, uint32_t global_cap) {
    (void)global_cap;
    const uint32_t nL = mv_.cfg.layers;
    const uint32_t H = mv_.cfg.hidden;
    const uint32_t F = mv_.cfg.intermediate;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t QKVG = mv_.cfg.qkvg_dim();
    const uint32_t M = Tb * mv_.cfg.g_ratio();
    const uint32_t cap = kLocalRingCap;
    const uint32_t S_tile = kTile4K;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t kv_head_bytes = uint64_t(cap) * 128ull * eb;
    const std::string tp = m15_t_prefix(Tb);
    const std::string ap = "a" + std::to_string(Tb) + "_";
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const uint64_t ctrl_cs_addr  = ctrl_pack_.address() + ctrl_cs_off_;
    const uint32_t rms_eps_b  = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t post_eps_b = f32_bits(mv_.cfg.post_norm_eps);
    const uint32_t q_scale_b  = f32_bits(mv_.cfg.q_attn_scale() * (fp8_kv_ ? 32.0f : 1.0f));
    const uint64_t isa_pan = isa_.at("m15_post_add_norm_q8_gaudi2");
    const uint64_t isa_qkv = isa_.at("m15_qkv_prep_commit_gaudi2");
    const uint64_t isa_swi = isa_.at("m15_swiglu_q8_gaudi2");
    const bool allow_wrp = use_sm_fast_ && fp8_kv_ && ((M & 3u) == 0u);
    const uint64_t isa_sm  = allow_wrp ? isa_.at("m15_attn_sm_wrp_f8_gaudi2")
                                       : isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    auto plan = std::make_unique<DirectPlan>(*rt_);
    if (tpc_lean) plan->set_tpc_lean(true);
    PB b(*plan);
    int prev_sob = -1;
    for (uint32_t j = 0; j < 3u; ++j) {
        const uint32_t L = L0 + j;
        const auto& lv = mv_.layers[L];
        const uint32_t qk_n = lv.kv_bf16 ? 8192u : QKVG;

        // 1. QKVG + qkv_prep_commit
        const int s_qkv = b.sob();
        if (lv.kv_bf16) {
            b.mme(tmpl(tp + "qg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), prev_sob, s_qkv);
            b.mme(tmpl(tp + "kv_bf16"), x_bf16_.address(), lv.kv_bf16_w, kv_bf16_buf_.address(), prev_sob, s_qkv);
        } else {
            b.mme(tmpl(tp + "qkvg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), prev_sob, s_qkv);
        }
        const int s_qp = b.sob();
        const uint32_t qflags = (use_fp8_proj_ ? 1u : 0u) | (lv.use_rope ? 2u : 0u) |
                                (lv.is_sliding ? 4u : 0u) | (lv.kv_bf16 ? 8u : 0u) |
                                (fp8_kv_ ? 16u : 0u);
        DirectTpcTensor qts[] = {
            dt(raw_buf_.address(),     DType::BF16, {qk_n, Tb}),
            dt(kv_bf16_buf_.address(), DType::BF16, {512, Tb}),
            dt(x_sc_.address(),        DType::F32,  {64, Tb}),
            dt(lv.qkvg.s_int,          DType::F32,  {qk_n}),
            dt(ctrl_cs_addr,           DType::F32,  {64, 4, Tb}),
            dt(ctrl_pos_addr,          DType::I32,  {1}),
            dt(q_buf_.address(),       fp8_kv_ ? DType::F8 : DType::BF16, {128, M, 2}),
            dt(g_sig_.address(),       DType::BF16, {Q, Tb}),
            dt(k_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
            dt(v_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
        };
        uint32_t qsrfs[] = {rms_eps_b, q_scale_b, 0xffffffffu, qflags};
        const int tk0 = int(20u + j * 4u + 0u);
        const int tk1 = int(20u + j * 4u + 1u);
        const int tv0 = int(20u + j * 4u + 2u);
        const int tv1 = int(20u + j * 4u + 3u);
        const int qttags[10] = {-1, -1, -1, -1, -1, -1, -1, -1, tk0, tv0};
        b.tpc(isa_qkv, qts, qsrfs, {32u, Tb, 1, 1, 1}, (Tb >= 8u) ? 1u : 0u,
              std::min<uint32_t>((Tb >= 8u) ? Tb : 32u, 24u), s_qkv, s_qp, 0x2, qttags);

        // 2. Local 4K wrapped-ring attention (1 tile, sm_wrp)
        const int s_qk = b.sob(), s_sm = b.sob(), s_pv = b.sob(), s_acc = b.sob();
        const uint64_t k0 = k_caches[L], k1 = k0 + kv_head_bytes;
        const uint64_t sc0 = scores_buf_[0].address(), sc1 = sc0 + uint64_t(M) * S_tile * 2ull;
        b.mme_heads(t_qk, q_buf_.address(), k0, sc0,
                    q_buf_.address() + uint64_t(M) * 128ull * eb, k1, sc1, s_qp, s_qk,
                    {-1, tk0, -1, -1}, {-1, tk1, -1, -1});
        const uint32_t g0 = allow_wrp ? (M >> 2) : M;
        DirectTpcTensor sts[] = {
            dt(scores_buf_[0].address(), DType::BF16, {S_tile, M, 2}),
            dt(ctrl_pos_addr,            DType::I32,  {1}),
            dt(m_buf_[0].address(),      DType::F32,  {64, M, 2}),
            dt(l_buf_[0].address(),      DType::F32,  {64, M, 2}),
            dt(probs_buf_[0].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, M, 2}),
            dt(m_buf_[1].address(),      DType::F32,  {64, M, 2}),
            dt(l_buf_[1].address(),      DType::F32,  {64, M, 2}),
            dt(alpha_buf_[0].address(),  DType::F32,  {64, M, 2}),
        };
        if (fp8_kv_) {
            uint32_t ssrfs[] = {0u, 0u, 1u, mv_.cfg.sliding_window, cap, 1u,
                                0xffffffffu, 0xffffffffu, f32_bits(1.0f / 512.0f), f32_bits(0.25f)};
            b.tpc(isa_sm, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), s_qk, s_sm);
        } else {
            uint32_t ssrfs[] = {0u, 0u, 1u, mv_.cfg.sliding_window, cap, 1u, 0xffffffffu, 0xffffffffu};
            b.tpc(isa_sm, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), s_qk, s_sm);
        }
        const uint64_t v0 = v_caches[L], v1 = v0 + kv_head_bytes;
        const uint64_t pr0 = probs_buf_[0].address(), pr1 = pr0 + uint64_t(M) * S_tile * eb;
        const uint64_t pv0 = pv_addr_[0], pv1 = pv0 + uint64_t(M) * 128ull * 2ull;
        b.mme_heads(t_pv, pr0, v0, pv0, pr1, v1, pv1, s_sm, s_pv,
                    {-1, tv0, -1, -1}, {-1, tv1, -1, -1});
        uint32_t asrfs[] = {0u, 1u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[0],             DType::BF16, {128, M, 2}),
                dt(alpha_buf_[0].address(), DType::F32,  {64, M, 2}),
                dt(o_acc_addr_,             DType::F32,  {128, M, 2}),
                dt(g_sig_.address(),        DType::BF16, {Q, Tb}),
                dt(o_f8_.address(),         DType::F8,   {Q, Tb}),
                dt(o_sc_.address(),         DType::F32,  {64, Tb}),
            };
            b.tpc(isa_acc, ats, asrfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_pv, s_acc);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[0],             DType::BF16, {128, M, 2}),
                dt(alpha_buf_[0].address(), DType::F32,  {64, M, 2}),
                dt(l_buf_[1].address(),     DType::F32,  {64, M, 2}),
                dt(o_acc_addr_,             DType::F32,  {128, M, 2}),
                dt(g_sig_.address(),        DType::BF16, {Q, Tb}),
                dt(o_f8_.address(),         DType::F8,   {Q, Tb}),
                dt(o_sc_.address(),         DType::F32,  {64, Tb}),
            };
            b.tpc(isa_acc, ats, asrfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_pv, s_acc);
        }

        // 3. o_proj + p1 + gu + swiglu + dn + p2
        const int s_o = b.sob();
        b.mme(tmpl(tp + "o_f8"), o_f8_.address(), lv.o.w, raw_buf_.address(), s_acc, s_o);
        const int s_p1 = b.sob();
        DirectTpcTensor p1ts[] = {
            dt(h_buf_.address(),   DType::BF16, {H, Tb}),
            dt(raw_buf_.address(), DType::BF16, {H, Tb}),
            dt(o_sc_.address(),    DType::F32,  {64, Tb}),
            dt(lv.o.s_int,         DType::F32,  {H}),
            dt(lv.post_attn_norm,  DType::BF16, {H}),
            dt(lv.pre_ffn_norm,    DType::BF16, {H}),
            dt(h_buf_.address(),   DType::BF16, {H, Tb}),
            dt(h_buf_.address(),   DType::BF16, {H, Tb}),
            dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
            dt(x_f8_.address(),    DType::F8,   {H, Tb}),
            dt(x_sc_.address(),    DType::F32,  {64, Tb}),
        };
        const uint32_t f1 = (use_fp8_proj_ ? 1u : 0u) | (1u << 2) | (use_fp8_proj_ ? (1u << 4) : (1u << 3));
        uint32_t p1srfs[] = {rms_eps_b, post_eps_b, f1};
        b.tpc(isa_pan, p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_o, s_p1);

        const int s_gu = b.sob();
        b.mme(tmpl(tp + "gu_f8"), x_f8_.address(), lv.gu.w, raw_buf_.address(), s_p1, s_gu);
        const int s_sw1 = b.sob();
        const bool gu_b16 = use_gu_bf16_sc_ && lv.gu.s_bf16 != 0;
        DirectTpcTensor swts[] = {
            dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
            dt(x_sc_.address(),     DType::F32,  {64, Tb}),
            dt(gu_b16 ? lv.gu.s_bf16 : lv.gu.s_int, gu_b16 ? DType::BF16 : DType::F32, {2 * F}),
            dt(y_bf16_.address(),   DType::BF16, {F, Tb}),
            dt(cmax_buf_.address(), DType::F32,  {64, 24, Tb}),
            dt(y_f8_.address(),     DType::F8,   {F, Tb}),
            dt(y_sc_.address(),     DType::F32,  {64, Tb}),
        };
        uint32_t sw2[] = {2u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
        b.tpc(isa_swi, swts, sw2, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_gu, s_sw1);

        const int s_dn = b.sob();
        b.mme(tmpl(tp + "dn_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

        int tap_idx = -1;
        for (int k = 0; k < 5; ++k) if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
        const bool is_final = (L + 1u == nL);
        const uint64_t next_nw = is_final ? mv_.final_norm : mv_.layers[L + 1u].in_norm;
        const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) | (is_final ? 0u : (1u << 2)) |
                            (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                      : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
        DirectTpcTensor p2ts[] = {
            dt(h_buf_.address(),   DType::BF16, {H, Tb}),
            dt(raw_buf_.address(), DType::BF16, {H, Tb}),
            dt(y_sc_.address(),    DType::F32,  {64, Tb}),
            dt(lv.dn.s_int,        DType::F32,  {H}),
            dt(lv.post_ffn_norm,   DType::BF16, {H}),
            dt(next_nw,            DType::BF16, {H}),
            dt(h_buf_.address(),   DType::BF16, {H, Tb}),
            dt(tap_idx >= 0 ? dummy_taps_.address() : h_buf_.address(),
               DType::BF16, {tap_idx >= 0 ? 5u * H : H, Tb}),
            dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
            dt(x_f8_.address(),    DType::F8,   {H, Tb}),
            dt(x_sc_.address(),    DType::F32,  {64, Tb}),
        };
        uint32_t p2srfs[] = {rms_eps_b, post_eps_b, f2};
        const int s_out = (j == 2u) ? -1 : b.sob();
        if (tap_idx >= 0) {
            const int ttags[11] = {-1,-1,-1,-1,-1,-1,-1, int(10u + j * 2u), -1,-1,-1};
            const int stags[3]  = {-1,-1, int(11u + j * 2u)};
            b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, s_out, 0x2, ttags, stags);
        } else {
            b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, s_out);
        }
        prev_sob = s_out;
    }
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Muse15Direct::build_loc_prefill_plan(
    uint32_t Tb, uint32_t QT, uint32_t S_tile, uint32_t L,
    std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches, bool wrapped) {
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t M = Tb * mv_.cfg.g_ratio();
    const uint32_t Mq = QT * mv_.cfg.g_ratio();
    const uint32_t QN = Tb / QT;
    const uint32_t cap = kLocalRingCap;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t kv_head_bytes = uint64_t(cap) * 128ull * eb;
    const uint64_t q_head_stride = uint64_t(M) * 128ull * eb;
    const std::string ap = "pa" + std::to_string(QT) + "_";
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const bool use_wrp_1p = use_sm_1p_ && fp8_kv_ && wrapped && S_tile == kTile4K;
    const bool use_wrp_fast = use_sm_fast_ && fp8_kv_ && wrapped && S_tile == kTile4K && ((Mq & 3u) == 0u);
    const bool use_caus_fast = use_sm_fast_ && fp8_kv_ && !wrapped && S_tile <= kTileK && ((Mq & 3u) == 0u);
    const uint64_t isa_sm  = use_wrp_1p ? isa_.at("m15_attn_sm_1pass_wrp_f8_gaudi2")
                           : use_wrp_fast ? isa_.at("m15_attn_sm_wrp_f8_gaudi2")
                           : use_caus_fast ? isa_.at("m15_attn_sm_caus_f8_gaudi2")
                           : isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");

    auto plan = std::make_unique<DirectPlan>(*rt_);
    PB b(*plan);

    auto q_st = [&](uint32_t q) -> uint32_t {
        // Triangular shrinking is valid ONLY when pos0 == 0 (guaranteed when S_tile == kTileK && Tb == kTileK);
        // for Tb < kTileK with S_tile == kTileK, pos0 > 0 (e.g. prefix-cache resume) so keys extend up to S_tile!
        if (S_tile != kTileK || Tb != kTileK) return S_tile;
        const uint32_t e = (q + 1u) * QT;
        for (uint32_t c : {512u, 1024u, 2048u}) {
            if (e <= c) return c;
        }
        return kTileK;
    };
    auto emit_qk = [&](uint32_t q, int w_sob, int s_sob) {
        const uint32_t st = q_st(q);
        const int slot = int(q & 1u);
        const uint64_t q0_a = q_buf_.address() + uint64_t(q * QT) * mv_.cfg.g_ratio() * 128ull * eb;
        const uint64_t q1_a = q0_a + q_head_stride;
        const uint64_t sc0 = scores_buf_[slot].address();
        const uint64_t sc1 = sc0 + uint64_t(Mq) * st * 2ull;
        b.mme_heads(tmpl(ap + "qk_" + std::to_string(st) + suf), q0_a, k_caches[L], sc0,
                    q1_a, k_caches[L] + kv_head_bytes, sc1, w_sob, s_sob,
                    {-1, 10, -1, -1}, {-1, 11, -1, -1});
    };
    auto emit_sm = [&](uint32_t q, int w_sob, int s_sob) {
        const uint32_t st = q_st(q);
        const int slot = int(q & 1u);
        const uint32_t pos_enc = uint32_t(-(int32_t(q * QT) + 2));
        DirectTpcTensor sts[] = {
            dt(scores_buf_[slot].address(), DType::BF16, {st, Mq, 2}),
            dt(ctrl_pos_addr,               DType::I32,  {1}),
            dt(m_buf_[slot].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[slot].address(),      DType::F32,  {64, Mq, 2}),
            dt(probs_buf_[slot].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {st, Mq, 2}),
            dt(m_buf_[slot].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[slot].address(),      DType::F32,  {64, Mq, 2}),
            dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
        };
        if (fp8_kv_) {
            uint32_t ssrfs[] = {0u, 0u, 1u, mv_.cfg.sliding_window, cap, 1u, pos_enc, 0u,
                                f32_bits(1.0f / 512.0f), f32_bits(0.25f)};
            const int stags[10] = {-1,-1,-1,-1,-1,-1,-1, 2, -1, -1};
            const uint32_t g0 = (use_wrp_fast || use_caus_fast) ? (Mq >> 2) : Mq;
            b.tpc(isa_sm, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2, {}, stags);
        } else {
            uint32_t ssrfs[] = {0u, 0u, 1u, mv_.cfg.sliding_window, cap, 1u, pos_enc, 0u};
            const int stags[8] = {-1,-1,-1,-1,-1,-1,-1, 2};
            b.tpc(isa_sm, sts, ssrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob, 0x2, {}, stags);
        }
    };
    auto emit_pv = [&](uint32_t q, int w_sob, int s_sob) {
        const uint32_t st = q_st(q);
        const int slot = int(q & 1u);
        const uint64_t pr0 = probs_buf_[slot].address();
        const uint64_t pr1 = pr0 + uint64_t(Mq) * st * eb;
        const uint64_t pv0 = pv_addr_[slot];
        const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
        b.mme_heads(tmpl(ap + "pv_" + std::to_string(st) + suf), pr0, v_caches[L], pv0,
                    pr1, v_caches[L] + kv_head_bytes, pv1, w_sob, s_sob,
                    {-1, 12, -1, -1}, {-1, 13, -1, -1});
    };
    auto emit_acc = [&](uint32_t q, int w_sob, int s_sob) {
        const uint32_t q0 = q * QT;
        const int slot = int(q & 1u);
        uint32_t asrfs[] = {0u, 1u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],                        DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),            DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                           DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address() + uint64_t(q0)*Q*2,   DType::BF16, {Q, QT}),
                dt(o_f8_.address() + uint64_t(q0)*Q,      DType::F8,   {Q, QT}),
                dt(o_sc_.address() + uint64_t(q0)*64*4,   DType::F32,  {64, QT}),
            };
            b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), w_sob, s_sob);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],                        DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),            DType::F32,  {64, Mq, 2}),
                dt(l_buf_[slot].address(),                DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                           DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address() + uint64_t(q0)*Q*2,   DType::BF16, {Q, QT}),
                dt(o_f8_.address() + uint64_t(q0)*Q,      DType::F8,   {Q, QT}),
                dt(o_sc_.address() + uint64_t(q0)*64*4,   DType::F32,  {64, QT}),
            };
            b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), w_sob, s_sob);
        }
    };

    if (use_attn_overlap_ && QN >= 2u) {
        // Combined-SOB race-free MME||TPC overlap DAG: sr[q] aggregates {qk(q), sm(q-1), acc(q-2)}
        // so cross-TPC / MME-vs-TPC ping-pong buffer reuses (scores, probs, alpha, pv, l_buf) never race.
        std::vector<int> sr(QN + 1u), sp(QN);
        for (uint32_t q = 0; q <= QN; ++q) sr[q] = b.sob();
        for (uint32_t q = 0; q < QN; ++q) sp[q] = b.sob();
        emit_qk(0, -1, sr[0]);
        emit_qk(1, -1, sr[1]);
        emit_sm(0, sr[0], sr[1]);
        emit_pv(0, sr[1], sp[0]);
        for (uint32_t q = 1u; q < QN; ++q) {
            if (q + 1u < QN) emit_qk(q + 1u, sr[q], sr[q + 1u]);
            emit_sm(q, sr[q], sr[q + 1u]);
            emit_acc(q - 1u, sp[q - 1u], sr[q + 1u]);
            emit_pv(q, sr[q + 1u], sp[q]);
        }
        emit_acc(QN - 1u, sp[QN - 1u], -1);
    } else {
        std::vector<int> sq(QN), ss(QN), sp(QN), sa(QN);
        for (uint32_t q = 0; q < QN; ++q) { sq[q] = b.sob(); ss[q] = b.sob(); sp[q] = b.sob(); sa[q] = b.sob(); }
        int prev = -1;
        for (uint32_t q = 0; q < QN; ++q) {
            emit_qk(q, prev, sq[q]);
            emit_sm(q, sq[q], ss[q]);
            emit_pv(q, ss[q], sp[q]);
            const int s_next = (q + 1u == QN) ? -1 : sa[q];
            emit_acc(q, sp[q], s_next);
            prev = s_next;
        }
    }
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Muse15Direct::build_glob_reuse_plan(
    uint32_t QT, uint32_t S_tile, uint32_t nt, bool ti_gt_0, bool is_end, uint32_t cap, bool is_sliding,
    uint32_t unm_mask) {
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t Mq = QT * mv_.cfg.g_ratio();
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const std::string ap = "pa" + std::to_string(QT) + "_";
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const bool use_caus_glob = use_sm_fast_ && fp8_kv_ && !is_sliding && ((Mq & 3u) == 0u);
    const uint64_t isa_sm  = use_caus_glob ? isa_.at("m15_attn_sm_caus_f8_gaudi2")
                           : isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_sm_u = (use_sm_1p_ && fp8_kv_ && !is_sliding) ? isa_.at("m15_attn_sm_1pass_f8_gaudi2")
                            : (use_sm_fast_ && fp8_kv_ && !is_sliding && ((Mq & 3u) == 0u)) ? isa_.at("m15_attn_sm_unm_f8_gaudi2")
                            : isa_sm;
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);

    // Use dummy valid aligned addresses inside scratch; patched via patch_addr/patch_srf before every dispatch!
    const uint64_t dummy_kv = scores_buf_[0].address();
    auto plan = std::make_unique<DirectPlan>(*rt_);
    PB b(*plan);

    auto emit_qk = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t sc0 = scores_buf_[slot].address();
        const uint64_t sc1 = sc0 + uint64_t(Mq) * S_tile * 2ull;
        const std::array<int, 4> p0 = {1, 10 + int(k) * 4 + 0, -1, -1};
        const std::array<int, 4> p1 = {2, 10 + int(k) * 4 + 1, -1, -1};
        b.mme_heads(t_qk, q_buf_.address(), dummy_kv, sc0, q_buf_.address(), dummy_kv, sc1, w_sob, s_sob, p0, p1);
    };
    auto emit_sm = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = (ti_gt_0 ? 2u : 0u) + k;
        const bool is_last = is_end && (k + 1u == nt);
        const int slot = int(k & 1u);
        const int mi_i = int(ti & 1u);
        const int mo_i = int((ti + 1u) & 1u);
        DirectTpcTensor sts[] = {
            dt(scores_buf_[slot].address(), DType::BF16, {S_tile, Mq, 2}),
            dt(ctrl_pos_addr,               DType::I32,  {1}),
            dt(m_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(probs_buf_[slot].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, Mq, 2}),
            dt(m_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
        };
        if (fp8_kv_) {
            uint32_t ssrfs[] = {0u, ti, is_last ? 1u : 0u, is_sliding ? mv_.cfg.sliding_window : 0u, cap, is_sliding ? 1u : 0u, uint32_t(-2), 0u,
                                f32_bits(1.0f / 512.0f), f32_bits(0.25f)};
            const int stags[10] = {100 + int(k), -1, -1, -1, -1, -1, 200, 201, -1, -1};
            const uint64_t k_isa = (!is_sliding && (unm_mask & (1u << k))) ? isa_sm_u : isa_sm;
            const uint32_t g0 = (use_caus_glob || (use_sm_fast_ && k_isa == isa_sm_u && k_isa != isa_sm)) ? (Mq >> 2) : Mq;
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2, {}, stags);
        } else {
            uint32_t ssrfs[] = {0u, ti, is_last ? 1u : 0u, is_sliding ? mv_.cfg.sliding_window : 0u, cap, is_sliding ? 1u : 0u, uint32_t(-2), 0u};
            const int stags[8] = {100 + int(k), -1, -1, -1, -1, -1, 200, 201};
            b.tpc(isa_sm, sts, ssrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob, 0x2, {}, stags);
        }
    };
    auto emit_pv = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t pr0 = probs_buf_[slot].address();
        const uint64_t pr1 = pr0 + uint64_t(Mq) * S_tile * eb;
        const uint64_t pv0 = pv_addr_[slot];
        const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
        const std::array<int, 4> p0 = {-1, 10 + int(k) * 4 + 2, -1, -1};
        const std::array<int, 4> p1 = {-1, 10 + int(k) * 4 + 3, -1, -1};
        b.mme_heads(t_pv, pr0, dummy_kv, pv0, pr1, dummy_kv, pv1, w_sob, s_sob, p0, p1);
    };
    auto emit_acc = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = (ti_gt_0 ? 2u : 0u) + k;
        const bool is_last = is_end && (k + 1u == nt);
        const int slot = int(k & 1u);
        const int mo_i = int((ti + 1u) & 1u);
        uint32_t asrfs[] = {ti, is_last ? 1u : 0u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, QT}),
                dt(o_f8_.address(),             DType::F8,   {Q, QT}),
                dt(o_sc_.address(),             DType::F32,  {64, QT}),
            };
            const int ttags[6] = {-1, -1, -1, 3, 4, 5};
            if (is_last) b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), w_sob, s_sob, 0x2, ttags);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, QT}),
                dt(o_f8_.address(),             DType::F8,   {Q, QT}),
                dt(o_sc_.address(),             DType::F32,  {64, QT}),
            };
            const int ttags[7] = {-1, -1, -1, -1, 3, 4, 5};
            if (is_last) b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), w_sob, s_sob, 0x2, ttags);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        }
    };

    if (use_attn_overlap_ && nt >= 2u) {
        // Combined-SOB race-free MME||TPC overlap DAG: sr[k] aggregates {qk(k), sm(k-1), acc(k-2)}
        // so cross-TPC transitions (unm->sm_tile on m_buf/l_buf, acc(nt-2)->acc(nt-1) on o_acc)
        // and MME-vs-TPC ping-pong buffer reuses (scores, probs, alpha, pv) never race.
        std::vector<int> sr(nt + 1u), sp(nt);
        for (uint32_t k = 0; k <= nt; ++k) sr[k] = b.sob();
        for (uint32_t k = 0; k < nt; ++k) sp[k] = b.sob();
        emit_qk(0, -1, sr[0]);
        emit_qk(1, -1, sr[1]);
        emit_sm(0, sr[0], sr[1]);
        emit_pv(0, sr[1], sp[0]);
        for (uint32_t k = 1u; k < nt; ++k) {
            if (k + 1u < nt) emit_qk(k + 1u, sr[k], sr[k + 1u]);
            emit_sm(k, sr[k], sr[k + 1u]);
            emit_acc(k - 1u, sp[k - 1u], sr[k + 1u]);
            emit_pv(k, sr[k + 1u], sp[k]);
        }
        emit_acc(nt - 1u, sp[nt - 1u], -1);
    } else {
        std::vector<int> sq(nt), ss(nt), sp(nt), sa(nt);
        for (uint32_t k = 0; k < nt; ++k) { sq[k] = b.sob(); ss[k] = b.sob(); sp[k] = b.sob(); sa[k] = b.sob(); }
        int prev = -1;
        for (uint32_t k = 0; k < nt; ++k) {
            emit_qk(k, prev, sq[k]);
            emit_sm(k, sq[k], ss[k]);
            emit_pv(k, ss[k], sp[k]);
            const int s_next = (k + 1u == nt) ? -1 : sa[k];
            emit_acc(k, sp[k], s_next);
            prev = s_next;
        }
    }
    plan->prepare();
    return plan;
}

Muse15Direct::CachedBucket& Muse15Direct::get_bucket(
    uint32_t Tb, std::span<const uint64_t> k_caches,
    std::span<const uint64_t> v_caches, uint32_t global_cap) {
    const uint64_t bkey = (uint64_t(global_cap) << 32) | uint64_t(Tb);
    auto it = buckets_.find(bkey);
    if (it != buckets_.end()) {
        auto& cb = *it->second;
        if (cb.tap_layers == mv_.tap_layers) return cb;
        buckets_.erase(it);
    }
    maybe_evict_prefills(2048u, 88ull << 20);
    maybe_evict_prefills(0u, 102ull << 20);
    auto ucb = std::make_unique<CachedBucket>();
    auto& cb = *ucb;
    cb.Tb = Tb;
    cb.global_cap = global_cap;
    cb.tap_layers = mv_.tap_layers;

    const uint32_t H = mv_.cfg.hidden;
    const uint32_t F = mv_.cfg.intermediate;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t QKVG = mv_.cfg.qkvg_dim();
    const uint32_t V = mv_.cfg.vocab;
    const uint32_t M = Tb * mv_.cfg.g_ratio();
    const std::string tp = m15_t_prefix(Tb);
    const uint64_t ctrl_ids_addr = ctrl_pack_.address() + ctrl_ids_off_;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const uint64_t ctrl_cs_addr  = ctrl_pack_.address() + ctrl_cs_off_;
    const uint32_t rms_eps_b  = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t post_eps_b = f32_bits(mv_.cfg.post_norm_eps);
    const uint32_t q_scale_b  = f32_bits(mv_.cfg.q_attn_scale() * (fp8_kv_ ? 32.0f : 1.0f));
    const uint32_t mdc_b      = f32_bits(mv_.cfg.mult_div_cap());
    const uint32_t cap_b      = f32_bits(mv_.cfg.final_logit_softcapping);
    const uint64_t isa_emb = isa_.at("m15_embed_norm_q8_gaudi2");
    const uint64_t isa_pan = isa_.at("m15_post_add_norm_q8_gaudi2");
    const uint64_t isa_qkv = isa_.at("m15_qkv_prep_commit_gaudi2");
    const uint64_t isa_swi = isa_.at("m15_swiglu_q8_gaudi2");
    const uint64_t isa_lm  = isa_.at("m15_lm_softcap_topk_gaudi2");
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    // 0. Embedding
    {
        cb.emb = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) cb.emb->set_tpc_lean(true);
        PB b(*cb.emb);
        DirectTpcTensor ts[] = {
            dt(ctrl_ids_addr,         DType::I32,  {Tb}),
            dt(mv_.embed,             DType::BF16, {H, V}),
            dt(mv_.layers[0].in_norm, DType::BF16, {H}),
            dt(h_buf_.address(),      DType::BF16, {H, Tb}),
            dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
            dt(x_f8_.address(),       DType::F8,   {H, Tb}),
            dt(x_sc_.address(),       DType::F32,  {64, Tb}),
        };
        uint32_t srfs[] = {rms_eps_b, use_fp8_proj_ ? 1u : 2u};
        b.tpc(isa_emb, ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
        cb.emb->prepare();
    }

    const uint32_t nL = mv_.cfg.layers;
    cb.qkv.resize(nL);
    cb.ffn.resize(nL);
    for (int bkt = 0; bkt < 5; ++bkt) {
        cb.loc_attn_s[bkt].resize(nL);
        cb.glob_1t[bkt].resize(nL);
    }
    cb.loc_attn_4k.resize(nL);
    cb.loc_attn_4k_wrp.resize(nL);
    cb.loc3_wrp.resize(nL);
    cb.glob_tail_ng.assign(nL, 0u);
    cb.glob_tail_unm.assign(nL, 0xffffffffu);
    cb.glob_tail.resize(nL);

    for (uint32_t L = 0; L < nL; ++L) {
        const auto& lv = mv_.layers[L];
        const uint32_t cap = lv.is_sliding ? kLocalRingCap : global_cap;
        const uint32_t qk_n = lv.kv_bf16 ? 8192u : QKVG;

        // 1. QKVG + qkv_prep_commit (reads ctrl_pos_ dynamically!)
        {
            cb.qkv[L] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.qkv[L]->set_tpc_lean(true);
            PB b(*cb.qkv[L]);
            const int s_qkv = b.sob();
            if (lv.kv_bf16) {
                b.mme(tmpl(tp + "qg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
                b.mme(tmpl(tp + "kv_bf16"), x_bf16_.address(), lv.kv_bf16_w, kv_bf16_buf_.address(), -1, s_qkv);
            } else {
                b.mme(tmpl(tp + "qkvg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
            }
            const uint32_t flags = (use_fp8_proj_ ? 1u : 0u) | (lv.use_rope ? 2u : 0u) |
                                   (lv.is_sliding ? 4u : 0u) | (lv.kv_bf16 ? 8u : 0u) |
                                   (fp8_kv_ ? 16u : 0u);
            DirectTpcTensor qts[] = {
                dt(raw_buf_.address(),     DType::BF16, {qk_n, Tb}),
                dt(kv_bf16_buf_.address(), DType::BF16, {512, Tb}),
                dt(x_sc_.address(),        DType::F32,  {64, Tb}),
                dt(lv.qkvg.s_int,          DType::F32,  {qk_n}),
                dt(ctrl_cs_addr,           DType::F32,  {64, 4, Tb}),
                dt(ctrl_pos_addr,          DType::I32,  {1}),
                dt(q_buf_.address(),       fp8_kv_ ? DType::F8 : DType::BF16, {128, M, 2}),
                dt(g_sig_.address(),       DType::BF16, {Q, Tb}),
                dt(k_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
                dt(v_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
            };
            uint32_t qsrfs[] = {rms_eps_b, q_scale_b, 0xffffffffu, flags};
            int vc_slot = -1;
            if (vc_enabled_ && fp8_kv_ && (Tb == 1u || Tb == 16u)) {
                for (int si = 0; si < 3; ++si) {
                    if (vc_layers_[size_t(si)] == int(L)) { vc_slot = si; break; }
                }
            }
            const int s_qp = (vc_slot >= 0) ? b.sob() : -1;
            const int qttags[10] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, 2};
            b.tpc(isa_qkv, qts, qsrfs, {32u, Tb, 1, 1, 1}, (Tb >= 8u) ? 1u : 0u,
                  std::min<uint32_t>((Tb >= 8u) ? Tb : 32u, 24u), s_qkv, s_qp, 0x2, qttags);
            if (vc_slot >= 0) {
                DirectTpcTensor vts[] = {
                    dt(q_buf_.address(),    DType::F8, {128, M, 2}),
                    dt(vc_q_buf_.address(), DType::F8, {128, 256, 2, 3}),
                };
                const int vttags[2] = {-1, 3};
                uint32_t vsrfs[] = {uint32_t(vc_slot)};
                b.tpc(isa_.at("m15_vc_copy_q_gaudi2"), vts, vsrfs, {Tb, 1, 1, 1, 1}, 0,
                      std::min<uint32_t>(Tb, 16u), s_qp, -1, 0x2, vttags);
            }
            cb.qkv[L]->prepare();
        }

        // 2. Sliding attention plans (loc_attn_s[0..4], loc_attn_4k, loc_attn_4k_wrp) are built lazily on demand
        //    in run_forward_impl() to keep SCAL hbm_shared code-pool footprint minimal at 64K/128K+.

        // 3. o_proj + p1 + gate_up + sw0 + sw1 + dn + p2 (tap_addr & f2 patchable on tap layers!)
        {
            cb.ffn[L] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.ffn[L]->set_tpc_lean(true);
            PB b(*cb.ffn[L]);
            const int s_o = b.sob();
            b.mme(tmpl(tp + "o_f8"), o_f8_.address(), lv.o.w, raw_buf_.address(), -1, s_o);

            const int s_p1 = b.sob();
            DirectTpcTensor p1ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(o_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.o.s_int,         DType::F32,  {H}),
                dt(lv.post_attn_norm,  DType::BF16, {H}),
                dt(lv.pre_ffn_norm,    DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            const uint32_t f1 = (use_fp8_proj_ ? 1u : 0u) | (1u << 2) | (use_fp8_proj_ ? (1u << 4) : (1u << 3));
            uint32_t p1srfs[] = {rms_eps_b, post_eps_b, f1};
            b.tpc(isa_pan, p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_o, s_p1);

            const int s_gu = b.sob();
            b.mme(tmpl(tp + "gu_f8"), x_f8_.address(), lv.gu.w, raw_buf_.address(), s_p1, s_gu);

            const int s_sw1 = b.sob();
            const bool gu_b16 = use_gu_bf16_sc_ && lv.gu.s_bf16 != 0;
            DirectTpcTensor swts[] = {
                dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
                dt(x_sc_.address(),     DType::F32,  {64, Tb}),
                dt(gu_b16 ? lv.gu.s_bf16 : lv.gu.s_int, gu_b16 ? DType::BF16 : DType::F32, {2 * F}),
                dt(y_bf16_.address(),   DType::BF16, {F, Tb}),
                dt(cmax_buf_.address(), DType::F32,  {64, 24, Tb}),
                dt(y_f8_.address(),     DType::F8,   {F, Tb}),
                dt(y_sc_.address(),     DType::F32,  {64, Tb}),
            };
            if (Tb >= 4u) {
                uint32_t sw2[] = {2u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw2, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_gu, s_sw1);
            } else {
                const int s_sw0 = b.sob();
                uint32_t sw0[] = {0u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw0, {24u, Tb, 1, 1, 1}, 0, 24u, s_gu, s_sw0);
                uint32_t sw1[] = {1u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw1, {24u, Tb, 1, 1, 1}, 0, 24u, s_sw0, s_sw1);
            }

            const int s_dn = b.sob();
            b.mme(tmpl(tp + "dn_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            const bool is_final = (L + 1u == nL);
            const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
            const uint64_t next_nw = is_final ? mv_.final_norm : mv_.layers[L + 1u].in_norm;
            const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                (is_final ? 0u : (1u << 2)) |
                                (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3)) : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
            DirectTpcTensor p2ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.dn.s_int,        DType::F32,  {H}),
                dt(lv.post_ffn_norm,   DType::BF16, {H}),
                dt(next_nw,            DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(tap_idx >= 0 ? dummy_taps_.address() : h_buf_.address(),
                   DType::BF16, {tap_idx >= 0 ? 5u * H : H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            uint32_t p2srfs[] = {rms_eps_b, post_eps_b, f2};
            if (tap_idx >= 0) {
                const int ttags[11] = {-1,-1,-1,-1,-1,-1,-1, 1, -1,-1,-1};
                const int stags[3]  = {-1,-1, 2};
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1, 0x2, ttags, stags);
            } else if (use_fp8_proj_ && !is_final && Tb >= 48u && H == 6656u && isa_.count("m15_pan_2tok_gaudi2")) {
                DirectTpcTensor p2fast[] = {
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                    dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                    dt(lv.dn.s_int,        DType::F32,  {H}),
                    dt(lv.post_ffn_norm,   DType::BF16, {H}),
                    dt(next_nw,            DType::BF16, {H}),
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                    dt(x_sc_.address(),    DType::F32,  {64, Tb}),
                };
                uint32_t p2fsrfs[] = {rms_eps_b, post_eps_b};
                b.tpc(isa_.at("m15_pan_2tok_gaudi2"), p2fast, p2fsrfs, {Tb, 1, 1, 1, 1}, 0, 24u, s_dn, -1);
            } else {
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1);
            }
            cb.ffn[L]->prepare();
        }
    }

    // 4. LM Head (argmax & logits plans cached separately; FP8 fast when set, else BF16 exact)
    const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
    {
        cb.lm_argmax = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) cb.lm_argmax->set_tpc_lean(true);
        PB b(*cb.lm_argmax);
        const int s_lm = b.sob();
        if (use_f8_lm) {
            b.mme(tmpl(tp + "lmhead_f8"), x_f8_.address(), lm_f8_q_, logits_buf_.address(), -1, s_lm);
        } else {
            b.mme(tmpl(tp + "lmhead_bf16"), x_bf16_.address(), mv_.lm_head, logits_buf_.address(), -1, s_lm);
        }
        const int s_a0 = b.sob();
        DirectTpcTensor lts[] = {
            dt(logits_buf_.address(), DType::F32, {V, Tb}),
            dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
            dt(x_sc_.address(),       DType::F32, {64, Tb}),
            dt(part_val_.address(),   DType::F32, {64, 24, Tb}),
            dt(part_idx_.address(),   DType::I32, {64, 24, Tb}),
            dt(part_meta_.address(),  DType::F32, {64, 6, Tb}),
            dt(out_val_.address(),    DType::F32, {64, Tb}),
            dt(out_argmax_.address(), DType::I32, {64, Tb}),
        };
        uint32_t sr0[] = {0u, 1u, use_f8_lm ? 1u : 0u, mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
        b.tpc(isa_lm, lts, sr0, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, s_a0);
        uint32_t sr1[] = {1u, 1u, 0u, 0u, mdc_b, cap_b};
        b.tpc(isa_lm, lts, sr1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, -1);
        cb.lm_argmax->prepare();
    }
    {
        cb.lm_logits = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) cb.lm_logits->set_tpc_lean(true);
        PB b(*cb.lm_logits);
        const int s_lm = b.sob();
        if (use_f8_lm) {
            b.mme(tmpl(tp + "lmhead_f8"), x_f8_.address(), lm_f8_q_, logits_buf_.address(), -1, s_lm);
        } else {
            b.mme(tmpl(tp + "lmhead_bf16"), x_bf16_.address(), mv_.lm_head, logits_buf_.address(), -1, s_lm);
        }
        if (use_f8_lm || mv_.cfg.final_logit_softcapping > 0.0f) {
            DirectTpcTensor lts[] = {
                dt(logits_buf_.address(), DType::F32, {V, Tb}),
                dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
                dt(x_sc_.address(),       DType::F32, {64, Tb}),
                dt(part_val_.address(),   DType::F32, {64, 24, Tb}),
                dt(part_idx_.address(),   DType::I32, {64, 24, Tb}),
                dt(part_meta_.address(),  DType::F32, {64, 6, Tb}),
                dt(out_val_.address(),    DType::F32, {64, Tb}),
                dt(out_argmax_.address(), DType::I32, {64, Tb}),
            };
            uint32_t sr2[] = {2u, 1u, use_f8_lm ? 1u : 0u, mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr2, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, -1);
        }
        cb.lm_logits->prepare();
    }
    if (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u) {
        cb.lm_topk = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) cb.lm_topk->set_tpc_lean(true);
        PB b(*cb.lm_topk);
        const int s_lm = b.sob();
        if (use_f8_lm) {
            b.mme(tmpl(tp + "lmhead_f8"), x_f8_.address(), lm_f8_q_, logits_buf_.address(), -1, s_lm);
        } else {
            b.mme(tmpl(tp + "lmhead_bf16"), x_bf16_.address(), mv_.lm_head, logits_buf_.address(), -1, s_lm);
        }
        constexpr uint32_t P = 3u;
        DirectTpcTensor lts[] = {
            dt(logits_buf_.address(), DType::F32, {V, Tb}),
            dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
            dt(x_sc_.address(),       DType::F32, {64, Tb}),
            dt(part_val_.address(),   DType::F32, {256, P, Tb}),
            dt(part_idx_.address(),   DType::I32, {256, P, Tb}),
            dt(part_meta_.address(),  DType::F32, {64, P, Tb}),
            dt(out_val_.address(),    DType::F32, {64, Tb}),
            dt(out_argmax_.address(), DType::I32, {64, Tb}),
        };
        uint32_t sr3[] = {3u, P, use_f8_lm ? 1u : 0u,
                          mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
        const uint32_t n_wi = P * Tb;
        b.tpc(isa_lm, lts, sr3, {n_wi, 1, 1, 1, 1}, 0, std::min<uint32_t>(n_wi, 24u), s_lm, -1);
        cb.lm_topk->prepare();
    }

    auto [ins, _] = buckets_.emplace(bkey, std::move(ucb));
    return *ins->second;
}

Muse15Direct::CachedPrefill& Muse15Direct::get_prefill(
    uint32_t Tb, uint32_t QT, std::span<const uint64_t> k_caches,
    std::span<const uint64_t> v_caches, uint32_t global_cap, bool sdpa_q) {
    const uint64_t pkey = (uint64_t(global_cap) << 32) | uint64_t(Tb);
    auto it = prefill_cache_.find(pkey);
    if (it != prefill_cache_.end()) {
        auto& cp = *it->second;
        bool ok = (cp.QT == QT && cp.tap_layers == mv_.tap_layers && cp.sdpa_q == sdpa_q);
        if (ok) {
            auto lit = std::find(prefill_lru_.begin(), prefill_lru_.end(), pkey);
            if (lit != prefill_lru_.end()) prefill_lru_.erase(lit);
            prefill_lru_.push_back(pkey);
            return cp;
        }
        prefill_cache_.erase(it);
        auto lit = std::find(prefill_lru_.begin(), prefill_lru_.end(), pkey);
        if (lit != prefill_lru_.end()) prefill_lru_.erase(lit);
    }
    // Bounded LRU: keep all hot prefill buckets ({32, 64, 512, 1024, 2048}) resident in the
    // shared 256 MiB SCAL hbm_shared pool without evicting earlier warm buckets.
    while (prefill_cache_.size() >= prefill_cache_max_ && !prefill_lru_.empty()) {
        const uint64_t victim = prefill_lru_.front();
        prefill_lru_.erase(prefill_lru_.begin());
        prefill_cache_.erase(victim);
    }
    while (prefill_cache_.size() >= prefill_cache_max_ && !prefill_cache_.empty()) {
        prefill_cache_.erase(prefill_cache_.begin());
    }
    maybe_evict_prefills(Tb, 80ull << 20);
    auto ucp = std::make_unique<CachedPrefill>();
    auto& cp = *ucp;
    cp.Tb = Tb;
    cp.QT = QT;
    cp.global_cap = global_cap;
    cp.tap_layers = mv_.tap_layers;
    cp.sdpa_q = sdpa_q;

    const uint32_t H = mv_.cfg.hidden;
    const uint32_t F = mv_.cfg.intermediate;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t QKVG = mv_.cfg.qkvg_dim();
    const uint32_t V = mv_.cfg.vocab;
    const uint32_t M = Tb * mv_.cfg.g_ratio();
    const std::string tp = m15_t_prefix(Tb);
    const uint64_t ctrl_ids_addr = ctrl_pack_.address() + ctrl_ids_off_;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const uint64_t ctrl_cs_addr  = ctrl_pack_.address() + ctrl_cs_off_;
    const uint32_t rms_eps_b  = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t post_eps_b = f32_bits(mv_.cfg.post_norm_eps);
    const uint32_t q_scale_b  = f32_bits(mv_.cfg.q_attn_scale() * (fp8_kv_ ? 32.0f : 1.0f));
    const uint64_t isa_emb = isa_.at("m15_embed_norm_q8_gaudi2");
    const uint64_t isa_pan = isa_.at("m15_post_add_norm_q8_gaudi2");
    const uint64_t isa_qkv = isa_.at("m15_qkv_prep_commit_gaudi2");
    const uint64_t isa_swi = isa_.at("m15_swiglu_q8_gaudi2");

    // 0. Embedding
    {
        cp.emb = std::make_unique<DirectPlan>(*rt_);
        PB b(*cp.emb);
        DirectTpcTensor ts[] = {
            dt(ctrl_ids_addr,         DType::I32,  {Tb}),
            dt(mv_.embed,             DType::BF16, {H, V}),
            dt(mv_.layers[0].in_norm, DType::BF16, {H}),
            dt(h_buf_.address(),      DType::BF16, {H, Tb}),
            dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
            dt(x_f8_.address(),       DType::F8,   {H, Tb}),
            dt(x_sc_.address(),       DType::F32,  {64, Tb}),
        };
        uint32_t srfs[] = {rms_eps_b, use_fp8_proj_ ? 1u : 2u};
        b.tpc(isa_emb, ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
        cp.emb->prepare();
    }

    const uint32_t nL = mv_.cfg.layers;
    cp.qkv.resize(nL);
    cp.ffn.resize(nL);
    for (uint32_t L = 0; L < nL; ++L) {
        const auto& lv = mv_.layers[L];
        const uint32_t cap = lv.is_sliding ? kLocalRingCap : global_cap;
        const uint32_t qk_n = lv.kv_bf16 ? 8192u : QKVG;

        // 1. QKVG + qkv_prep_commit (reads ctrl_pos_ dynamically!)
        {
            cp.qkv[L] = std::make_unique<DirectPlan>(*rt_);
            PB b(*cp.qkv[L]);
            const int s_qkv = b.sob();
            if (lv.kv_bf16) {
                b.mme(tmpl(tp + "qg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
                b.mme(tmpl(tp + "kv_bf16"), x_bf16_.address(), lv.kv_bf16_w, kv_bf16_buf_.address(), -1, s_qkv);
            } else {
                b.mme(tmpl(tp + "qkvg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
            }
            if (use_fp8_proj_ && fp8_kv_ && !lv.kv_bf16 && Tb >= 48u && isa_.count("m15_qkv_fast_f8_gaudi2")) {
                const uint32_t qff = (lv.use_rope ? 1u : 0u) | (lv.is_sliding ? 2u : 0u) | (sdpa_q ? 4u : 0u);
                DirectTpcTensor qfts[] = {
                    dt(raw_buf_.address(),     DType::BF16, {qk_n, Tb}),
                    dt(x_sc_.address(),        DType::F32,  {64, Tb}),
                    dt(lv.qkvg.s_int,          DType::F32,  {qk_n}),
                    dt(ctrl_cs_addr,           DType::F32,  {64, 4, Tb}),
                    dt(ctrl_pos_addr,          DType::I32,  {1}),
                    sdpa_q ? dt(q_buf_.address(), DType::F8, {128, Tb, 16, 2})
                           : dt(q_buf_.address(), DType::F8, {128, M, 2}),
                    dt(g_sig_.address(),       DType::BF16, {Q, Tb}),
                    dt(k_caches[L],            DType::F8,   {128, cap, 2}),
                    dt(v_caches[L],            DType::F8,   {128, cap, 2}),
                };
                uint32_t qfsrfs[] = {rms_eps_b, q_scale_b, qff};
                const int qftags[9] = {-1, -1, -1, -1, -1, -1, -1, 1, 2};
                b.tpc(isa_.at("m15_qkv_fast_f8_gaudi2"), qfts, qfsrfs, {Tb, 1, 1, 1, 1}, 0, 24u, s_qkv, -1, 0x2, qftags);
            } else {
                const uint32_t flags = (use_fp8_proj_ ? 1u : 0u) | (lv.use_rope ? 2u : 0u) |
                                       (lv.is_sliding ? 4u : 0u) | (lv.kv_bf16 ? 8u : 0u) |
                                       (fp8_kv_ ? 16u : 0u) | (sdpa_q ? 32u : 0u);
                DirectTpcTensor qts[] = {
                    dt(raw_buf_.address(),     DType::BF16, {qk_n, Tb}),
                    dt(kv_bf16_buf_.address(), DType::BF16, {512, Tb}),
                    dt(x_sc_.address(),        DType::F32,  {64, Tb}),
                    dt(lv.qkvg.s_int,          DType::F32,  {qk_n}),
                    dt(ctrl_cs_addr,           DType::F32,  {64, 4, Tb}),
                    dt(ctrl_pos_addr,          DType::I32,  {1}),
                    sdpa_q ? dt(q_buf_.address(), DType::F8, {128, Tb, 16, 2})
                           : dt(q_buf_.address(), fp8_kv_ ? DType::F8 : DType::BF16, {128, M, 2}),
                    dt(g_sig_.address(),       DType::BF16, {Q, Tb}),
                    dt(k_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
                    dt(v_caches[L],            fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
                };
                uint32_t qsrfs[] = {rms_eps_b, q_scale_b, 0xffffffffu, flags};
                const int qttags[10] = {-1, -1, -1, -1, -1, -1, -1, -1, 1, 2};
                b.tpc(isa_qkv, qts, qsrfs, {32u, Tb, 1, 1, 1}, 1u, std::min<uint32_t>(Tb, 24u), s_qkv, -1, 0x2, qttags);
            }
            cp.qkv[L]->prepare();
        }

        // 2. FFN (tap_addr & f2 patchable on the 5 tap layers!)
        {
            cp.ffn[L] = std::make_unique<DirectPlan>(*rt_);
            PB b(*cp.ffn[L]);
            const int s_o = b.sob();
            b.mme(tmpl(tp + "o_f8"), o_f8_.address(), lv.o.w, raw_buf_.address(), -1, s_o);

            const int s_p1 = b.sob();
            if (use_fp8_proj_ && Tb >= 48u && H == 6656u && isa_.count("m15_pan_2tok_gaudi2")) {
                DirectTpcTensor p1ts[] = {
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                    dt(o_sc_.address(),    DType::F32,  {64, Tb}),
                    dt(lv.o.s_int,         DType::F32,  {H}),
                    dt(lv.post_attn_norm,  DType::BF16, {H}),
                    dt(lv.pre_ffn_norm,    DType::BF16, {H}),
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                    dt(x_sc_.address(),    DType::F32,  {64, Tb}),
                };
                uint32_t p1srfs[] = {rms_eps_b, post_eps_b};
                b.tpc(isa_.at("m15_pan_2tok_gaudi2"), p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, 24u, s_o, s_p1);
            } else {
                DirectTpcTensor p1ts[] = {
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                    dt(o_sc_.address(),    DType::F32,  {64, Tb}),
                    dt(lv.o.s_int,         DType::F32,  {H}),
                    dt(lv.post_attn_norm,  DType::BF16, {H}),
                    dt(lv.pre_ffn_norm,    DType::BF16, {H}),
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                    dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                    dt(x_sc_.address(),    DType::F32,  {64, Tb}),
                };
                const uint32_t f1 = (use_fp8_proj_ ? 1u : 0u) | (1u << 2) | (use_fp8_proj_ ? (1u << 4) : (1u << 3));
                uint32_t p1srfs[] = {rms_eps_b, post_eps_b, f1};
                b.tpc(isa_pan, p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_o, s_p1);
            }

            const int s_gu = b.sob();
            b.mme(tmpl(tp + "gu_f8"), x_f8_.address(), lv.gu.w, raw_buf_.address(), s_p1, s_gu);

            const int s_sw1 = b.sob();
            const bool gu_b16 = use_gu_bf16_sc_ && lv.gu.s_bf16 != 0;
            if (!prefill_swiglu_exact_ && gu_b16 && Tb >= 48u && F == 19968u && isa_.count("m15_swiglu_2tok_gaudi2")) {
                DirectTpcTensor swts[] = {
                    dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
                    dt(x_sc_.address(),     DType::F32,  {64, Tb}),
                    dt(lv.gu.s_bf16,        DType::BF16, {2 * F}),
                    dt(y_f8_.address(),     DType::F8,   {F, Tb}),
                    dt(y_sc_.address(),     DType::F32,  {64, Tb}),
                };
                b.tpc(isa_.at("m15_swiglu_2tok_gaudi2"), swts, {}, {Tb, 1, 1, 1, 1}, 0, 24u, s_gu, s_sw1);
            } else {
                DirectTpcTensor swts[] = {
                    dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
                    dt(x_sc_.address(),     DType::F32,  {64, Tb}),
                    dt(gu_b16 ? lv.gu.s_bf16 : lv.gu.s_int, gu_b16 ? DType::BF16 : DType::F32, {2 * F}),
                    dt(y_bf16_.address(),   DType::BF16, {F, Tb}),
                    dt(cmax_buf_.address(), DType::F32,  {64, 24, Tb}),
                    dt(y_f8_.address(),     DType::F8,   {F, Tb}),
                    dt(y_sc_.address(),     DType::F32,  {64, Tb}),
                };
                uint32_t sw2[] = {2u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw2, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_gu, s_sw1);
            }

            const int s_dn = b.sob();
            b.mme(tmpl(tp + "dn_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            const bool is_final = (L + 1u == nL);
            const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
            const uint64_t next_nw = is_final ? mv_.final_norm : mv_.layers[L + 1u].in_norm;
            const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                (is_final ? 0u : (1u << 2)) |
                                (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3)) : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
            DirectTpcTensor p2ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.dn.s_int,        DType::F32,  {H}),
                dt(lv.post_ffn_norm,   DType::BF16, {H}),
                dt(next_nw,            DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(tap_idx >= 0 ? dummy_taps_.address() : h_buf_.address(),
                   DType::BF16, {tap_idx >= 0 ? 5u * H : H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            uint32_t p2srfs[] = {rms_eps_b, post_eps_b, f2};
            if (tap_idx >= 0) {
                const int ttags[11] = {-1,-1,-1,-1,-1,-1,-1, 1, -1,-1,-1};
                const int stags[3]  = {-1,-1, 2};
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1, 0x2, ttags, stags);
            } else if (use_fp8_proj_ && !is_final && Tb >= 48u && H == 6656u && isa_.count("m15_pan_2tok_gaudi2")) {
                DirectTpcTensor p2fast[] = {
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                    dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                    dt(lv.dn.s_int,        DType::F32,  {H}),
                    dt(lv.post_ffn_norm,   DType::BF16, {H}),
                    dt(next_nw,            DType::BF16, {H}),
                    dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                    dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                    dt(x_sc_.address(),    DType::F32,  {64, Tb}),
                };
                uint32_t p2fsrfs[] = {rms_eps_b, post_eps_b};
                b.tpc(isa_.at("m15_pan_2tok_gaudi2"), p2fast, p2fsrfs, {Tb, 1, 1, 1, 1}, 0, 24u, s_dn, -1);
            } else {
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1);
            }
            cp.ffn[L]->prepare();
        }
    }

    auto [ins, _] = prefill_cache_.emplace(pkey, std::move(ucp));
    prefill_lru_.push_back(pkey);
    return *ins->second;
}

int32_t Muse15Direct::run_forward(std::span<const int32_t> tokens, uint32_t pos0,
                                  std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                                  uint32_t global_cap, bool want_logits, bool want_argmax,
                                  float* logits_out, uint64_t taps_dst, uint32_t taps_stride_rows,
                                  int32_t* argmax_all_out, bool all_rows_logits, uint64_t vc_q_dst) {
    return run_forward_impl(tokens, pos0, k_caches, v_caches, global_cap, want_logits, want_argmax,
                            logits_out, taps_dst, taps_stride_rows, argmax_all_out, all_rows_logits, nullptr, vc_q_dst);
}

void Muse15Direct::run_forward_topk(std::span<const int32_t> tokens, uint32_t pos0,
                                    std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                                    uint32_t global_cap, Topk256Row* out_rows, uint64_t taps_dst,
                                    uint64_t vc_q_dst) {
    if (!out_rows || tokens.empty() || tokens.size() > 16u) {
        throw std::invalid_argument("muse15_direct: run_forward_topk expects 1..16 tokens");
    }
    (void)run_forward_impl(tokens, pos0, k_caches, v_caches, global_cap, false, false,
                           nullptr, taps_dst, 0u, nullptr, false, out_rows, vc_q_dst);
}

void Muse15Direct::download_logits_row_rescaled(uint32_t row, float row_xsc, float* dst) {
    const uint32_t V = mv_.cfg.vocab;
    rt_->pdma_d2h_sync(logits_buf_.address() + uint64_t(row) * V * 4ull, dst, uint64_t(V) * 4ull);
    const bool use_wsc = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && lm_f8_s_host_.size() == V);
    const float sc_cap = mv_.cfg.final_logit_softcapping;
    const float mdc = mv_.cfg.mult_div_cap();
    for (uint32_t j = 0; j < V; ++j) {
        float x = dst[j];
        if (use_wsc) x = (x * row_xsc) * lm_f8_s_host_[j];
        if (sc_cap > 0.0f) x = sc_cap * std::tanh(x * mdc);
        dst[j] = x;
    }
}

int32_t Muse15Direct::run_forward_impl(std::span<const int32_t> tokens, uint32_t pos0,
                                       std::span<const uint64_t> k_caches, std::span<const uint64_t> v_caches,
                                       uint32_t global_cap, bool want_logits, bool want_argmax,
                                       float* logits_out, uint64_t taps_dst, uint32_t taps_stride_rows,
                                       int32_t* argmax_all_out, bool all_rows_logits, Topk256Row* topk_out,
                                       uint64_t vc_q_dst) {
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0) return -1;
    zero_new_target_kv(global_cap, pos0, k_caches, v_caches);
    static const uint32_t kMaxChunk = [](){
        const char* e = std::getenv("G2E_M15_PF_CHUNK");
        const uint32_t v = e ? uint32_t(std::atoi(e)) : 2048u;
        return (v == 512u || v == 1024u || v == 2048u) ? v : 2048u;
    }();
    if (T > kMaxChunk) {
        int32_t last = -1;
        for (uint32_t off = 0; off < T; off += kMaxChunk) {
            const uint32_t n = std::min<uint32_t>(kMaxChunk, T - off);
            const bool is_last_chunk = (off + n == T);
            const uint64_t t_dst = taps_dst ? (taps_dst + uint64_t(off) * 5ull * mv_.cfg.hidden * 2ull) : 0ull;
            last = run_forward(tokens.subspan(off, n), pos0 + off, k_caches, v_caches, global_cap,
                               want_logits && is_last_chunk, want_argmax && is_last_chunk,
                               is_last_chunk ? logits_out : nullptr, t_dst, taps_stride_rows,
                               nullptr, false, vc_q_dst);
        }
        return last;
    }
    uint32_t Tb = 2048u;
    for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        if (T <= b) { Tb = b; break; }
    }
    if ((want_logits || want_argmax) && T > 16u) {
        const uint32_t head_n = T - 1u;
        run_forward(tokens.subspan(0, head_n), pos0, k_caches, v_caches, global_cap,
                    false, false, nullptr, taps_dst, taps_stride_rows, nullptr, false, vc_q_dst);
        const uint64_t tail_taps = taps_dst ? (taps_dst + uint64_t(head_n) * 5ull * mv_.cfg.hidden * 2ull) : 0ull;
        return run_forward(tokens.subspan(head_n, 1u), pos0 + head_n, k_caches, v_caches, global_cap,
                           want_logits, want_argmax, logits_out, tail_taps, taps_stride_rows,
                           nullptr, false, vc_q_dst);
    }
    ensure_scratch(Tb);
    const auto t0 = std::chrono::steady_clock::now();

    // Pack IDs, pos0, optional multimodal ext_row_map, and exact FP64-derived RoPE cos/sin into ONE contiguous H2D buffer
    int32_t* ids_p = reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_ids_off_);
    for (uint32_t i = 0; i < T; ++i) ids_p[i] = tokens[i];
    for (uint32_t i = T; i < Tb; ++i) ids_p[i] = mv_.cfg.pad_token_id;
    *reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_pos_off_) = int32_t(pos0);
    uint64_t mm_ext_addr = 0;
    const bool has_mm = prepare_mm_embed(pos0, T, Tb, mm_ext_addr);
    fill_rope_host(pos0, Tb, reinterpret_cast<float*>(h2d_pack_.data() + ctrl_cs_off_));
    const size_t pack_bytes = size_t(ctrl_cs_off_) + size_t(Tb) * 256ull * 4ull;

    const uint32_t end_p = pos0 + Tb;
    const uint32_t n_local_tiles = (end_p <= 2048u) ? 1u : 2u;
    const uint32_t V = mv_.cfg.vocab;
    const uint64_t ctrl_ids_addr = ctrl_pack_.address() + ctrl_ids_off_;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const uint64_t ctrl_ext_map_addr = ctrl_pack_.address() + ctrl_ext_map_off_;
    const uint64_t ctrl_cs_addr  = ctrl_pack_.address() + ctrl_cs_off_;

    // Fast persistent-plan path for decode & verify-16 (Tb <= 16): ZERO rebuilds, ONE run_chain_io!
    const bool m15_step = force_step_path_;
    if (Tb <= 16u && !m15_step) {
        static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;
        CachedBucket& cb = get_bucket(Tb, k_caches, v_caches, global_cap);
        const uint32_t nL = mv_.cfg.layers;
        const bool is_final_base = true;
        (void)is_final_base;
        std::vector<DirectPlan*> chain;
        chain.reserve(2u + nL * 4u);
        chain.push_back(has_mm ? ensure_emb_mm(cb.emb_mm, Tb, tpc_lean, mm_ext_addr) : cb.emb.get());

        static constexpr uint32_t kSTiles[5] = {128u, 256u, 512u, 1024u, 2048u};
        static const bool no_sbkt = std::getenv("G2E_M15_NO_SBKT") && std::atoi(std::getenv("G2E_M15_NO_SBKT")) != 0;
        int s_bkt = 4;
        if (!no_sbkt && end_p <= 2048u) {
            for (int k = 0; k < 5; ++k) {
                if (end_p <= kSTiles[k]) { s_bkt = k; break; }
            }
        }
        const uint32_t tile_step = ((global_cap % kTile4K) == 0u) ? kTile4K : kTileK;
        const uint32_t ng = (pos0 + Tb + tile_step - 1u) / tile_step;
        const uint32_t n_unm = pos0 / tile_step;
        constexpr uint32_t kFullGrp = 8u;  // even; 17 SOBs << 120; O(1) pooled plans across ANY context length (262K/1M+)!
        const uint32_t nfull = n_unm / kFullGrp;
        const uint32_t tail_tb = nfull * kFullGrp;
        const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
        const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
        const uint64_t glob_head_bytes = uint64_t(global_cap) * 128ull * eb;
        const uint64_t loc_head_bytes  = uint64_t(kLocalRingCap) * 128ull * eb;
        const uint64_t eff_vc_q_dst    = vc_q_dst ? vc_q_dst : vc_q_buf_.address();
        bool h2d_sent = false;
        auto flush_chain = [&]() {
            if (chain.empty()) return;
            if (!h2d_sent) {
                rt_->run_chain_io(chain, h2d_pack_.data(), ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);
                h2d_sent = true;
            } else {
                rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
            }
            chain.clear();
        };
        auto patch_single_tile_kv = [&](DirectPlan* pl, uint32_t L, uint64_t head_bytes) {
            pl->patch_addr(10, k_caches[L]);
            pl->patch_addr(11, k_caches[L] + head_bytes);
            pl->patch_addr(12, v_caches[L]);
            pl->patch_addr(13, v_caches[L] + head_bytes);
        };

        for (uint32_t L = 0; L < nL; ++L) {
            const auto& lv = mv_.layers[L];
            if (use_loc3_merge_ && Tb == 16u && end_p > kLocalRingCap && L + 2u < nL &&
                lv.is_sliding && mv_.layers[L + 1u].is_sliding && mv_.layers[L + 2u].is_sliding) {
                if (!cb.loc3_wrp[L]) {
                    maybe_evict_prefills(2048u, 92ull << 20);
                    maybe_evict_prefills(0u, 106ull << 20);
                    cb.loc3_wrp[L] = build_loc3_wrp_plan(Tb, L, k_caches, v_caches, global_cap);
                }
                for (uint32_t j = 0; j < 3u; ++j) {
                    const uint32_t Lj = L + j;
                    cb.loc3_wrp[L]->patch_addr(int(20u + j * 4u + 0u), k_caches[Lj]);
                    cb.loc3_wrp[L]->patch_addr(int(20u + j * 4u + 1u), k_caches[Lj] + loc_head_bytes);
                    cb.loc3_wrp[L]->patch_addr(int(20u + j * 4u + 2u), v_caches[Lj]);
                    cb.loc3_wrp[L]->patch_addr(int(20u + j * 4u + 3u), v_caches[Lj] + loc_head_bytes);
                    int tap_idx = -1;
                    for (int k = 0; k < 5; ++k) if (mv_.tap_layers[size_t(k)] == int(Lj)) { tap_idx = k; break; }
                    if (tap_idx >= 0) {
                        const bool is_final = (Lj + 1u == nL);
                        const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                            (taps_dst ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                            (is_final ? 0u : (1u << 2)) |
                                            (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                                      : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
                        cb.loc3_wrp[L]->patch_addr(int(10u + j * 2u), taps_dst ? taps_dst : dummy_taps_.address());
                        cb.loc3_wrp[L]->patch_srf(int(11u + j * 2u), f2);
                    }
                }
                chain.push_back(cb.loc3_wrp[L].get());
                L += 2u;
                continue;
            }
            cb.qkv[L]->patch_addr(1, k_caches[L]);
            cb.qkv[L]->patch_addr(2, v_caches[L]);
            if (vc_enabled_ && fp8_kv_ && (Tb == 1u || Tb == 16u) &&
                (vc_layers_[0] == int(L) || vc_layers_[1] == int(L) || vc_layers_[2] == int(L))) {
                cb.qkv[L]->patch_addr(3, eff_vc_q_dst);
            }
            chain.push_back(cb.qkv[L].get());
            if (lv.is_sliding) {
                if (n_local_tiles == 1u) {
                    if (!cb.loc_attn_s[s_bkt][L]) {
                        maybe_evict_prefills(2048u, 92ull << 20);
                        maybe_evict_prefills(0u, 106ull << 20);
                        cb.loc_attn_s[s_bkt][L] = build_attn_group(Tb, L, 0u, 1u, 1u, k_caches, v_caches, global_cap, kSTiles[s_bkt], kTileK, false, 0u, true);
                    }
                    patch_single_tile_kv(cb.loc_attn_s[s_bkt][L].get(), L, loc_head_bytes);
                    chain.push_back(cb.loc_attn_s[s_bkt][L].get());
                } else if (end_p <= kLocalRingCap) {
                    if (!cb.loc_attn_4k[L]) {
                        maybe_evict_prefills(2048u, 92ull << 20);
                        maybe_evict_prefills(0u, 106ull << 20);
                        cb.loc_attn_4k[L] = build_attn_group(Tb, L, 0u, 1u, 1u, k_caches, v_caches, global_cap, kTile4K, kTile4K, false, 0u, true);
                    }
                    patch_single_tile_kv(cb.loc_attn_4k[L].get(), L, loc_head_bytes);
                    chain.push_back(cb.loc_attn_4k[L].get());
                } else {
                    if (!cb.loc_attn_4k_wrp[L]) {
                        maybe_evict_prefills(2048u, 92ull << 20);
                        maybe_evict_prefills(0u, 106ull << 20);
                        cb.loc_attn_4k_wrp[L] = build_attn_group(Tb, L, 0u, 1u, 1u, k_caches, v_caches, global_cap, kTile4K, kTile4K, true, 0u, true);
                    }
                    patch_single_tile_kv(cb.loc_attn_4k_wrp[L].get(), L, loc_head_bytes);
                    chain.push_back(cb.loc_attn_4k_wrp[L].get());
                }
            } else if (end_p <= kTileK) {
                if (!cb.glob_1t[s_bkt][L]) {
                    maybe_evict_prefills(2048u, 92ull << 20);
                    maybe_evict_prefills(0u, 106ull << 20);
                    cb.glob_1t[s_bkt][L] = build_attn_group(Tb, L, 0u, 1u, 1u, k_caches, v_caches, global_cap, kSTiles[s_bkt], kTileK, false, 0u, true);
                }
                patch_single_tile_kv(cb.glob_1t[s_bkt][L].get(), L, glob_head_bytes);
                chain.push_back(cb.glob_1t[s_bkt][L].get());
            } else if (ng == 1u) {
                if (!cb.glob_tail[L] || cb.glob_tail_ng[L] != 1u || cb.glob_tail_unm[L] != 0u) {
                    maybe_evict_prefills(2048u, 92ull << 20);
                    maybe_evict_prefills(0u, 106ull << 20);
                    cb.glob_tail[L] = build_attn_group(Tb, L, 0u, 1u, 1u, k_caches, v_caches, global_cap, tile_step, tile_step, false, 0u, true);
                    cb.glob_tail_ng[L] = 1u;
                    cb.glob_tail_unm[L] = 0u;
                }
                patch_single_tile_kv(cb.glob_tail[L].get(), L, glob_head_bytes);
                chain.push_back(cb.glob_tail[L].get());
            } else {
                for (uint32_t g = 0; g < nfull; ++g) {
                    const uint32_t pidx = (g == 0u) ? 0u : 1u;
                    const size_t max_pool = (Tb == 16u) ? 13u : 4u;
                    auto& pool = cb.glob_unm_pool[pidx];
                    DirectPlan* gp = nullptr;
                    for (auto& up : pool) {
                        bool busy = false;
                        for (DirectPlan* prev_p : chain) {
                            if (prev_p == up.get()) { busy = true; break; }
                        }
                        if (!busy) { gp = up.get(); break; }
                    }
                    if (!gp) {
                        if (pool.size() >= max_pool) {
                            flush_chain();
                            gp = pool[0].get();
                        } else {
                            maybe_evict_prefills(2048u, 92ull << 20);
                            maybe_evict_prefills(0u, 106ull << 20);
                            const uint32_t tb_tmpl = (pidx == 0u) ? 0u : kFullGrp;
                            auto np = build_attn_group(Tb, L, tb_tmpl, tb_tmpl + kFullGrp, tb_tmpl + kFullGrp + 2u,
                                                       k_caches, v_caches, global_cap, tile_step, tile_step,
                                                       false, tb_tmpl + kFullGrp, true);
                            gp = np.get();
                            pool.push_back(std::move(np));
                        }
                    }
                    for (uint32_t k = 0; k < kFullGrp; ++k) {
                        const uint64_t off = uint64_t(g * kFullGrp + k) * tile_step * 128ull * eb;
                        const uint64_t k0 = k_caches[L] + off;
                        const uint64_t v0 = v_caches[L] + off;
                        gp->patch_addr(10 + int(k) * 4 + 0, k0);
                        gp->patch_addr(10 + int(k) * 4 + 1, k0 + glob_head_bytes);
                        gp->patch_addr(10 + int(k) * 4 + 2, v0);
                        gp->patch_addr(10 + int(k) * 4 + 3, v0 + glob_head_bytes);
                    }
                    chain.push_back(gp);
                }
                if (!cb.glob_tail[L] || cb.glob_tail_ng[L] != ng || cb.glob_tail_unm[L] != n_unm) {
                    maybe_evict_prefills(2048u, 92ull << 20);
                    maybe_evict_prefills(0u, 106ull << 20);
                    cb.glob_tail[L] = build_attn_group(Tb, L, tail_tb, ng, ng, k_caches, v_caches, global_cap, tile_step, tile_step, false, n_unm, true);
                    cb.glob_tail_ng[L] = ng;
                    cb.glob_tail_unm[L] = n_unm;
                }
                for (uint32_t k = 0; k < ng - tail_tb; ++k) {
                    const uint64_t off = uint64_t(tail_tb + k) * tile_step * 128ull * eb;
                    const uint64_t k0 = k_caches[L] + off;
                    const uint64_t v0 = v_caches[L] + off;
                    cb.glob_tail[L]->patch_addr(10 + int(k) * 4 + 0, k0);
                    cb.glob_tail[L]->patch_addr(10 + int(k) * 4 + 1, k0 + glob_head_bytes);
                    cb.glob_tail[L]->patch_addr(10 + int(k) * 4 + 2, v0);
                    cb.glob_tail[L]->patch_addr(10 + int(k) * 4 + 3, v0 + glob_head_bytes);
                }
                chain.push_back(cb.glob_tail[L].get());
            }
            // Patch tap_addr + f2 on the 5 tap layers (dirty-checked in DirectPlan, so 0 work when unchanged!)
            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            if (tap_idx >= 0) {
                const bool is_final = (L + 1u == nL);
                const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                    (taps_dst ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                    (is_final ? 0u : (1u << 2)) |
                                    (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                              : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
                cb.ffn[L]->patch_addr(1, taps_dst ? taps_dst : dummy_taps_.address());
                cb.ffn[L]->patch_srf(2, f2);
            }
            chain.push_back(cb.ffn[L].get());
        }

        const bool do_lm = (want_logits || want_argmax || topk_out != nullptr);
        if (do_lm) {
            if (topk_out != nullptr) {
                if (!cb.lm_topk) throw std::runtime_error("muse15_direct: lm_topk plan not initialized");
                chain.push_back(cb.lm_topk.get());
            } else if (want_argmax && !want_logits) chain.push_back(cb.lm_argmax.get());
            else if (cb.lm_logits) chain.push_back(cb.lm_logits.get());
        }

        if (do_lm && topk_out != nullptr) {
            rt_->run_chain_io(chain, h2d_sent ? nullptr : h2d_pack_.data(), h2d_sent ? 0 : ctrl_pack_.address(), h2d_sent ? 0 : pack_bytes, 0, nullptr, 0);
            constexpr size_t kC = 768u;
            constexpr size_t kM = 3u * 64u;
            tk_pv_host_.resize(size_t(T) * kC);
            tk_pi_host_.resize(size_t(T) * kC);
            tk_pm_host_.resize(size_t(T) * kM);
            rt_->pdma_d2h_sync(part_val_.address(), tk_pv_host_.data(), uint64_t(T) * kC * 4ull);
            rt_->pdma_d2h_sync(part_idx_.address(), tk_pi_host_.data(), uint64_t(T) * kC * 4ull);
            rt_->pdma_d2h_sync(part_meta_.address(), tk_pm_host_.data(), uint64_t(T) * kM * 4ull);
            for (uint32_t t = 0; t < T; ++t) {
                std::memcpy(topk_out[t].val, tk_pv_host_.data() + size_t(t) * kC, kC * 4ull);
                std::memcpy(topk_out[t].idx, tk_pi_host_.data() + size_t(t) * kC, kC * 4ull);
                const float* pm = tk_pm_host_.data() + size_t(t) * kM;
                topk_out[t].max_bound = std::max({pm[0], pm[64], pm[128]});
                topk_out[t].row_xsc = pm[2];
            }
            last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return -1;
        }
        if (do_lm && want_argmax && !want_logits) {
            int32_t am_local[64]{};
            rt_->run_chain_io(chain, h2d_sent ? nullptr : h2d_pack_.data(), h2d_sent ? 0 : ctrl_pack_.address(), h2d_sent ? 0 : pack_bytes,
                              out_argmax_.address(), am_local, size_t(Tb) * 4ull);
            if (argmax_all_out) {
                for (uint32_t i = 0; i < T; ++i) argmax_all_out[i] = am_local[i];
            }
            last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return am_local[T - 1u];
        }
        rt_->run_chain_io(chain, h2d_sent ? nullptr : h2d_pack_.data(), h2d_sent ? 0 : ctrl_pack_.address(), h2d_sent ? 0 : pack_bytes, 0, nullptr, 0);
        int32_t argmax_id = -1;
        if (do_lm && want_logits && logits_out) {
            if (all_rows_logits) {
                rt_->pdma_d2h_sync(logits_buf_.address(), logits_out, uint64_t(T) * V * 4ull);
            } else {
                rt_->pdma_d2h_sync(logits_buf_.address() + uint64_t(T - 1u) * V * 4ull, logits_out, uint64_t(V) * 4ull);
            }
            if (want_argmax) {
                const float* row = all_rows_logits ? (logits_out + size_t(T - 1u) * V) : logits_out;
                int32_t bi = 0;
                float bv = row[0];
                for (uint32_t i = 1; i < V; ++i) {
                    if (row[i] > bv) { bv = row[i]; bi = int32_t(i); }
                }
                argmax_id = bi;
            }
        }
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return argmax_id;
    }

    // Fast hybrid prefill path: Direct-SCAL QKV/FFN + Native Gaudi2 FP8 sdpa_recomp_fwd_hf8 Attention!
    if (use_sdpa_pf_ && kv_k_bufs_ && kv_v_bufs_ && !want_logits && !want_argmax && !m15_step &&
        ((Tb == 2048u && (pos0 % 2048u == 0u)) || (pos0 == 0u && (Tb == 512u || Tb == 1024u)))) {
        const uint32_t nL = mv_.cfg.layers;
        const uint32_t Q = mv_.cfg.q_dim();
        const uint32_t max_sp = (pos0 / 8192u) + 2u;
        ensure_sdpa_scratch(Tb, max_sp);
        CachedPrefill& cp = get_prefill(Tb, 256u, k_caches, v_caches, global_cap, true);

        const uint64_t o_h_bytes = 16ull * Tb * 128ull * 2ull;
        const uint64_t o_sp_bytes = 2ull * o_h_bytes;
        const uint64_t m_h_bytes = 16ull * Tb * 2ull;
        const uint64_t m_sp_bytes = 2ull * m_h_bytes;
        const uint64_t q_h_bytes = 16ull * Tb * 128ull;
        const uint64_t kv_lin_half = 2ull * kLocalRingCap * 128ull;
        const uint64_t isa_smg = isa_.at("m15_sdpa_merge_gate_q8_gaudi2");

        if (cp.sdpa_o_addr != sdpa_o_all_.address() || cp.sdpa_m_addr != sdpa_m_all_.address() ||
            cp.sdpa_l_addr != sdpa_l_all_.address() || cp.sdpa_kv_addr != sdpa_kv_lin_.address()) {
            cp.sdpa_gather.clear();
            cp.sdpa_gather.resize(nL);
            cp.sdpa_merge.clear();
            cp.sdpa_o_addr = sdpa_o_all_.address();
            cp.sdpa_m_addr = sdpa_m_all_.address();
            cp.sdpa_l_addr = sdpa_l_all_.address();
            cp.sdpa_kv_addr = sdpa_kv_lin_.address();
        } else if (cp.sdpa_gather.size() != nL) {
            cp.sdpa_gather.resize(nL);
        }

        auto get_gather = [&](uint32_t L, uint32_t ep_m) -> DirectPlan* {
            auto& slot = cp.sdpa_gather[L];
            if (!slot) {
                slot = std::make_unique<DirectPlan>(*rt_);
                PB b(*slot);
                DirectTpcTensor ts[] = {
                    dt(k_caches[L],                          DType::F8,   {128, kLocalRingCap, 2}),
                    dt(v_caches[L],                          DType::F8,   {128, kLocalRingCap, 2}),
                    dt(sdpa_m_all_.address(),                DType::BF16, {1}),
                    dt(sdpa_kv_lin_.address() + kv_lin_half, DType::F8,   {128, kLocalRingCap, 2}),  // g_sig <- v_lin
                    dt(sdpa_kv_lin_.address(),               DType::F8,   {128, kLocalRingCap, 2}),  // o_f8  <- k_lin
                    dt(o_sc_.address(),                      DType::F32,  {64, Tb}),
                };
                uint32_t sr[] = {1u, kLocalRingCap, ep_m};
                const int ttags[6] = {1, 2, -1, -1, -1, -1};
                const int stags[3] = {-1, -1, 2};
                b.tpc(isa_smg, ts, sr, {kLocalRingCap, 2u, 1, 1, 1}, 0, 24u, -1, -1, 0u, ttags, stags);
                slot->prepare();
            } else {
                slot->patch_addr(1, k_caches[L]);
                slot->patch_addr(2, v_caches[L]);
                slot->patch_srf(2, ep_m);
            }
            return slot.get();
        };
        auto get_merge = [&](uint32_t ns) -> DirectPlan* {
            auto& slot = cp.sdpa_merge[ns];
            if (!slot) {
                slot = std::make_unique<DirectPlan>(*rt_);
                PB b(*slot);
                DirectTpcTensor ts[] = {
                    dt(sdpa_o_all_.address(), DType::BF16, {128, Tb, 16, 2, ns}),
                    dt(sdpa_m_all_.address(), DType::BF16, {Tb, 16, 2, ns}),
                    dt(sdpa_l_all_.address(), DType::BF16, {Tb, 16, 2, ns}),
                    dt(g_sig_.address(),      DType::BF16, {Q, Tb}),
                    dt(o_f8_.address(),       DType::F8,   {Q, Tb}),
                    dt(o_sc_.address(),       DType::F32,  {64, Tb}),
                };
                uint32_t sr[] = {0u, ns, 0u};
                b.tpc(isa_smg, ts, sr, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
                slot->prepare();
            }
            return slot.get();
        };

        auto run_sdpa_call = [&](Recipe& r, const DeviceBuffer& kb, uint64_t k_base_row, uint64_t cap_rows,
                                 const DeviceBuffer& vb, uint32_t sp_idx, bool stats) {
            const uint64_t h0_off = k_base_row * 128ull;
            const uint64_t h1_off = (cap_rows + k_base_row) * 128ull;
            std::vector<Binding> bs = {
                {"dsq", &sdpa_sc_, 0}, {"dsk", &sdpa_sc_, 256}, {"dv", &sdpa_sc_, 512},
                {"qs",  &sdpa_sc_, 768}, {"ds", &sdpa_sc_, 1024},
                {"q0", &q_buf_, 0},         {"k0", &kb, h0_off}, {"v0", &vb, h0_off}, {"o0", &sdpa_o_all_, sp_idx * o_sp_bytes},
                {"q1", &q_buf_, q_h_bytes}, {"k1", &kb, h1_off}, {"v1", &vb, h1_off}, {"o1", &sdpa_o_all_, sp_idx * o_sp_bytes + o_h_bytes},
            };
            if (stats) {
                bs.push_back({"m0", &sdpa_m_all_, sp_idx * m_sp_bytes});
                bs.push_back({"l0", &sdpa_l_all_, sp_idx * m_sp_bytes});
                bs.push_back({"m1", &sdpa_m_all_, sp_idx * m_sp_bytes + m_h_bytes});
                bs.push_back({"l1", &sdpa_l_all_, sp_idx * m_sp_bytes + m_h_bytes});
            }
            r.enqueue(stream_, bs);
        };

        // Pre-upload + emb + L0.qkv (+ optional L0 gather)
        std::vector<DirectPlan*> pre;
        pre.push_back(has_mm ? ensure_emb_mm(cp.emb_mm, Tb, false, mm_ext_addr) : cp.emb.get());
        cp.qkv[0]->patch_addr(1, k_caches[0]);
        cp.qkv[0]->patch_addr(2, v_caches[0]);
        pre.push_back(cp.qkv[0].get());
        const bool l0_wrap = mv_.layers[0].is_sliding && (pos0 > 0u);
        if (l0_wrap) pre.push_back(get_gather(0u, (pos0 - (mv_.cfg.sliding_window - 1u)) & (kLocalRingCap - 1u)));
        rt_->run_chain_io(pre, h2d_pack_.data(), ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);

        for (uint32_t L = 0; L < nL; ++L) {
            const auto& lv = mv_.layers[L];
            uint32_t ns = 1u;
            if (lv.is_sliding) {
                if (pos0 == 0u) {
                    run_sdpa_call(get_sdpa_recipe(Tb, Tb, true, false, false),
                                  (*kv_k_bufs_)[L], 0, kLocalRingCap, (*kv_v_bufs_)[L], 0, false);
                } else {
                    auto& r = get_sdpa_recipe(Tb, kLocalRingCap, false, true, false);
                    std::vector<Binding> bs = {
                        {"dsq", &sdpa_sc_, 0}, {"dsk", &sdpa_sc_, 256}, {"dv", &sdpa_sc_, 512},
                        {"qs",  &sdpa_sc_, 768}, {"ds", &sdpa_sc_, 1024},
                        {"q0", &q_buf_, 0},         {"k0", &sdpa_kv_lin_, 0}, {"v0", &sdpa_kv_lin_, kv_lin_half},
                        {"o0", &sdpa_o_all_, 0},
                        {"q1", &q_buf_, q_h_bytes}, {"k1", &sdpa_kv_lin_, uint64_t(kLocalRingCap) * 128ull},
                        {"v1", &sdpa_kv_lin_, kv_lin_half + uint64_t(kLocalRingCap) * 128ull},
                        {"o1", &sdpa_o_all_, o_h_bytes},
                    };
                    r.enqueue(stream_, bs);
                }
            } else {
                if (pos0 == 0u) {
                    run_sdpa_call(get_sdpa_recipe(Tb, Tb, true, false, false),
                                  (*kv_k_bufs_)[L], 0, global_cap, (*kv_v_bufs_)[L], 0, false);
                } else {
                    uint32_t sp = 0u;
                    const uint32_t n8 = pos0 / 8192u;
                    if (n8 > 0u) {
                        Recipe& r8 = get_sdpa_recipe(Tb, 8192u, false, false, true);
                        for (uint32_t i = 0; i < n8; ++i) {
                            run_sdpa_call(r8, (*kv_k_bufs_)[L], uint64_t(i) * 8192ull, global_cap,
                                          (*kv_v_bufs_)[L], sp++, true);
                        }
                    }
                    const uint32_t rem = pos0 % 8192u;
                    if (rem > 0u) {
                        run_sdpa_call(get_sdpa_recipe(Tb, rem, false, false, true),
                                      (*kv_k_bufs_)[L], uint64_t(n8) * 8192ull, global_cap,
                                      (*kv_v_bufs_)[L], sp++, true);
                    }
                    run_sdpa_call(get_sdpa_recipe(Tb, Tb, true, false, true),
                                  (*kv_k_bufs_)[L], pos0, global_cap, (*kv_v_bufs_)[L], sp++, true);
                    ns = sp;
                }
            }
            stream_.synchronize();

            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            if (tap_idx >= 0) {
                const bool is_final = (L + 1u == nL);
                const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                    (taps_dst ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                    (is_final ? 0u : (1u << 2)) |
                                    (is_final ? (1u << 3) : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
                cp.ffn[L]->patch_addr(1, taps_dst ? taps_dst : dummy_taps_.address());
                cp.ffn[L]->patch_srf(2, f2);
            }

            std::vector<DirectPlan*> post;
            post.push_back(get_merge(ns));
            post.push_back(cp.ffn[L].get());
            if (L + 1u < nL) {
                cp.qkv[L + 1u]->patch_addr(1, k_caches[L + 1u]);
                cp.qkv[L + 1u]->patch_addr(2, v_caches[L + 1u]);
                post.push_back(cp.qkv[L + 1u].get());
                const bool nw = mv_.layers[L + 1u].is_sliding && (pos0 > 0u);
                if (nw) post.push_back(get_gather(L + 1u, (pos0 - (mv_.cfg.sliding_window - 1u)) & (kLocalRingCap - 1u)));
            }
            rt_->run_chain_io(post, nullptr, 0, 0, 0, nullptr, 0);
        }
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return -1;
    }

    // Fast persistent-plan prefill path (Tb > 16, !want_logits, !want_argmax):
    // QT=256 + S_tile=4096 + MME/TPC ping-pong overlap + zero-rebuild patch_addr global reuse (32K..1M safe)!
    if (Tb > 16u && !want_logits && !want_argmax && !m15_step) {
        const uint32_t qt_env = std::getenv("G2E_M15_QT") ? uint32_t(std::atoi(std::getenv("G2E_M15_QT"))) : 0u;
        const uint32_t QT = (qt_env == 32u || qt_env == 64u || qt_env == 128u || qt_env == 256u || qt_env == 512u)
                            ? std::min<uint32_t>(Tb, qt_env)
                            : ((Tb >= 512u) ? 512u : ((Tb >= 256u) ? 256u : ((Tb >= 64u) ? 64u : ((Tb >= 32u) ? 32u : Tb))));
        const uint32_t pf_st = (QT >= 128u && (global_cap % kTile4K) == 0u && end_p > kTileK) ? kTile4K : kTileK;
        ensure_attn_scratch(QT, (QT >= 128u) ? kTile4K : kTileK);
        CachedPrefill& cp = get_prefill(Tb, QT, k_caches, v_caches, global_cap);

        const uint32_t nL = mv_.cfg.layers;
        const uint32_t Q = mv_.cfg.q_dim();
        const uint32_t M = Tb * mv_.cfg.g_ratio();
        const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
        const uint64_t q_head_stride = uint64_t(M) * 128ull * eb;

        const uint32_t loc_st = (end_p <= kTileK) ? [&]() -> uint32_t {
            const uint32_t min_s = (QT >= 128u) ? 512u : 256u;
            for (uint32_t st_c : {min_s, 512u, 1024u, 2048u}) {
                if (end_p <= st_c) return st_c;
            }
            return kTileK;
        }() : ((QT >= 128u) ? kTile4K : kTileK);

        if (cp.loc_s_tile != loc_st) {
            cp.loc_attn.clear();
            cp.loc_attn.resize(nL);
            cp.loc_attn_wrp.clear();
            cp.loc_attn_wrp.resize(nL);
            cp.loc_s_tile = loc_st;
        }

        std::vector<DirectPlan*> chain;
        chain.reserve(1u + nL * 4u);
        chain.push_back(has_mm ? ensure_emb_mm(cp.emb_mm, Tb, false, mm_ext_addr) : cp.emb.get());
        bool h2d_sent = false;
        auto flush_chain_io = [&]() {
            if (chain.empty()) return;
            if (!h2d_sent) {
                rt_->run_chain_io(chain, h2d_pack_.data(), ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);
                h2d_sent = true;
            } else {
                rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
            }
            chain.clear();
        };

        for (uint32_t L = 0; L < nL; ++L) {
            const auto& lv = mv_.layers[L];
            const uint32_t cap = lv.is_sliding ? kLocalRingCap : global_cap;
            const uint64_t kv_head_bytes = uint64_t(cap) * 128ull * eb;
            cp.qkv[L]->patch_addr(1, k_caches[L]);
            cp.qkv[L]->patch_addr(2, v_caches[L]);
            chain.push_back(cp.qkv[L].get());

            if (lv.is_sliding && (loc_st == kTile4K || end_p <= kTileK)) {
                const bool is_wrp = (loc_st == kTile4K) && (end_p > kLocalRingCap);
                auto& lvec = is_wrp ? cp.loc_attn_wrp : cp.loc_attn;
                if (!lvec[L]) {
                    maybe_evict_prefills(Tb, 92ull << 20);
                    lvec[L] = build_loc_prefill_plan(Tb, QT, loc_st, L, k_caches, v_caches, is_wrp);
                }
                lvec[L]->patch_addr(10, k_caches[L]);
                lvec[L]->patch_addr(11, k_caches[L] + kv_head_bytes);
                lvec[L]->patch_addr(12, v_caches[L]);
                lvec[L]->patch_addr(13, v_caches[L] + kv_head_bytes);
                lvec[L]->patch_srf(2, end_p);
                chain.push_back(lvec[L].get());
            } else {
                const uint32_t g_st = lv.is_sliding ? kTileK : pf_st;
                for (uint32_t q0 = 0; q0 < Tb; q0 += QT) {
                    const uint32_t nt_q = lv.is_sliding ? n_local_tiles : ((pos0 + q0 + QT + g_st - 1u) / g_st);
                    const uint64_t q0_addr = q_buf_.address() + uint64_t(q0) * mv_.cfg.g_ratio() * 128ull * eb;
                    const uint64_t q1_addr = q0_addr + q_head_stride;
                    const uint64_t g_addr  = g_sig_.address() + uint64_t(q0) * Q * 2ull;
                    const uint64_t of_addr = o_f8_.address() + uint64_t(q0) * Q;
                    const uint64_t os_addr = o_sc_.address() + uint64_t(q0) * 64ull * 4ull;
                    const uint32_t pos_enc = uint32_t(-(int32_t(q0) + 2));
                    const uint32_t max_blk = 8u;
                    for (uint32_t tb = 0; tb < nt_q; tb += max_blk) {
                        const uint32_t nt = std::min<uint32_t>(max_blk, nt_q - tb);
                        const bool ti_gt_0 = (tb > 0u);
                        const bool is_end = (tb + nt == nt_q);
                        uint32_t unm_mask = 0u;
                        if ((use_sm_1p_ || use_sm_fast_) && !lv.is_sliding) {
                            for (uint32_t k = 0; k < nt; ++k) {
                                if ((tb + k + 1u) * g_st <= pos0 + q0 + 1u) unm_mask |= (1u << k);
                            }
                        }
                        const uint64_t rkey = (uint64_t(g_st) << 32) | (uint64_t(nt) << 16) |
                                              (uint64_t(unm_mask) << 4) |
                                              (lv.is_sliding ? 4ull : 0ull) | (ti_gt_0 ? 2ull : 0ull) | (is_end ? 1ull : 0ull);
                        auto& pool = cp.glob_reuse[rkey];
                        DirectPlan* gp = nullptr;
                        for (auto& g_item : pool) {
                            bool in_chain = false;
                            for (DirectPlan* prev_p : chain) {
                                if (prev_p == g_item.plan.get()) { in_chain = true; break; }
                            }
                            if (!in_chain) { gp = g_item.plan.get(); break; }
                        }
                        if (!gp) {
                            if (pool.size() >= 2u || chain.size() >= 120u) {
                                flush_chain_io();
                                gp = pool.empty() ? nullptr : pool[0].plan.get();
                            }
                            if (!gp) {
                                maybe_evict_prefills(Tb, 92ull << 20);
                                GlobReusePlan np;
                                np.plan = build_glob_reuse_plan(QT, g_st, nt, ti_gt_0, is_end, cap, lv.is_sliding, unm_mask);
                                np.nt = nt;
                                gp = np.plan.get();
                                pool.push_back(std::move(np));
                            }
                        }
                        gp->patch_addr(1, q0_addr);
                        gp->patch_addr(2, q1_addr);
                        if (is_end) {
                            gp->patch_addr(3, g_addr);
                            gp->patch_addr(4, of_addr);
                            gp->patch_addr(5, os_addr);
                        }
                        for (uint32_t k = 0; k < nt; ++k) {
                            const uint32_t k_base = (tb + k) * g_st;
                            const uint64_t k0 = k_caches[L] + uint64_t(k_base) * 128ull * eb;
                            const uint64_t v0 = v_caches[L] + uint64_t(k_base) * 128ull * eb;
                            gp->patch_addr(10 + int(k) * 4 + 0, k0);
                            gp->patch_addr(10 + int(k) * 4 + 1, k0 + kv_head_bytes);
                            gp->patch_addr(10 + int(k) * 4 + 2, v0);
                            gp->patch_addr(10 + int(k) * 4 + 3, v0 + kv_head_bytes);
                            gp->patch_srf(100 + int(k), k_base);
                        }
                        gp->patch_srf(200, pos_enc);
                        gp->patch_srf(201, end_p);
                        chain.push_back(gp);
                    }
                }
            }

            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            if (tap_idx >= 0) {
                const bool is_final = (L + 1u == nL);
                const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                    (taps_dst ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                    (is_final ? 0u : (1u << 2)) |
                                    (is_final ? (1u << 3) : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
                cp.ffn[L]->patch_addr(1, taps_dst ? taps_dst : dummy_taps_.address());
                cp.ffn[L]->patch_srf(2, f2);
            }
            chain.push_back(cp.ffn[L].get());
        }

        flush_chain_io();
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return -1;
    }

    // Dynamic path (prefill Tb > 16 or G2E_M15_STEP=1)
    ++step_path_calls_;
    rt_->pdma_h2d_sync(h2d_pack_.data(), ctrl_pack_.address(), pack_bytes);

    const uint32_t H = mv_.cfg.hidden;
    const uint32_t F = mv_.cfg.intermediate;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t QKVG = mv_.cfg.qkvg_dim();
    const uint32_t M = Tb * mv_.cfg.g_ratio();
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0 && (Tb == 1u || Tb == 4u || Tb == 8u || Tb == 16u));
    const std::string tp = m15_t_prefix(Tb);
    const uint32_t qt_env = std::getenv("G2E_M15_QT") ? uint32_t(std::atoi(std::getenv("G2E_M15_QT"))) : 0u;
    const uint32_t QT = (qt_env == 16u || qt_env == 32u || qt_env == 64u)
                        ? std::min<uint32_t>(Tb, qt_env)
                        : ((Tb >= 64u) ? 64u : ((Tb >= 32u) ? 32u : Tb));
    const std::string ap = (QT >= 32u ? "pa" : "a") + std::to_string(QT) + "_";

    const uint32_t rms_eps_b = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t post_eps_b = f32_bits(mv_.cfg.post_norm_eps);
    const uint32_t q_scale_b = f32_bits(mv_.cfg.q_attn_scale() * (fp8_kv_ ? 32.0f : 1.0f));
    const uint32_t mdc_b = f32_bits(mv_.cfg.mult_div_cap());
    const uint32_t cap_b = f32_bits(mv_.cfg.final_logit_softcapping);

    const uint64_t isa_emb  = isa_.at("m15_embed_norm_q8_gaudi2");
    const uint64_t isa_pan  = isa_.at("m15_post_add_norm_q8_gaudi2");
    const uint64_t isa_qkv  = isa_.at("m15_qkv_prep_commit_gaudi2");
    const uint64_t isa_sm   = isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_acc  = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const uint64_t isa_swi  = isa_.at("m15_swiglu_q8_gaudi2");
    const uint64_t isa_lm   = isa_.at("m15_lm_softcap_topk_gaudi2");

    std::vector<std::unique_ptr<DirectPlan>> plans;
    std::vector<DirectPlan*> chain;
    auto new_plan = [&]() -> DirectPlan& {
        plans.push_back(std::make_unique<DirectPlan>(*rt_));
        DirectPlan* p = plans.back().get();
        chain.push_back(p);
        return *p;
    };

    // 0. Embedding + weightless RMSNorm (+ optional multimodal span overwrite) + L0.in_norm + FP8 quant
    {
        PB b(new_plan());
        uint32_t srfs[] = {rms_eps_b, use_fp8_proj_ ? 1u : 2u};
        if (has_mm) {
            DirectTpcTensor ts[] = {
                dt(ctrl_ids_addr,         DType::I32,  {Tb}),
                dt(mv_.embed,             DType::BF16, {H, V}),
                dt(mv_.layers[0].in_norm, DType::BF16, {H}),
                dt(mm_ext_addr,           DType::BF16, {H, 262144u}),
                dt(ctrl_ext_map_addr,     DType::I32,  {Tb}),
                dt(h_buf_.address(),      DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
                dt(x_f8_.address(),       DType::F8,   {H, Tb}),
                dt(x_sc_.address(),       DType::F32,  {64, Tb}),
            };
            b.tpc(isa_.at("m15_embed_norm_q8_mm_gaudi2"), ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
        } else {
            DirectTpcTensor ts[] = {
                dt(ctrl_ids_addr,         DType::I32,  {Tb}),
                dt(mv_.embed,             DType::BF16, {H, V}),
                dt(mv_.layers[0].in_norm, DType::BF16, {H}),
                dt(h_buf_.address(),      DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
                dt(x_f8_.address(),       DType::F8,   {H, Tb}),
                dt(x_sc_.address(),       DType::F32,  {64, Tb}),
            };
            b.tpc(isa_emb, ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
        }
    }

    for (uint32_t L = 0; L < mv_.cfg.layers; ++L) {
        const auto& lv = mv_.layers[L];
        const uint32_t cap = lv.is_sliding ? kLocalRingCap : global_cap;
        const uint32_t qk_n = lv.kv_bf16 ? 8192u : QKVG;

        // 1. Pre-attention: QKVG GEMM + qkv_prep_commit
        {
            PB b(new_plan());
            const int s_qkv = b.sob();
            if (lv.kv_bf16) {
                b.mme(tmpl(tp + "qg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
                b.mme(tmpl(tp + "kv_bf16"), x_bf16_.address(), lv.kv_bf16_w, kv_bf16_buf_.address(), -1, s_qkv);
            } else {
                b.mme(tmpl(tp + "qkvg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, s_qkv);
            }
            const uint32_t flags = (use_fp8_proj_ ? 1u : 0u) |
                                   (lv.use_rope ? 2u : 0u) |
                                   (lv.is_sliding ? 4u : 0u) |
                                   (lv.kv_bf16 ? 8u : 0u) |
                                   (fp8_kv_ ? 16u : 0u);
            DirectTpcTensor qts[] = {
                dt(raw_buf_.address(),    DType::BF16, {qk_n, Tb}),
                dt(kv_bf16_buf_.address(),DType::BF16, {512, Tb}),
                dt(x_sc_.address(),       DType::F32,  {64, Tb}),
                dt(lv.qkvg.s_int,         DType::F32,  {qk_n}),
                dt(ctrl_cs_addr,          DType::F32,  {64, 4, Tb}),
                dt(ctrl_pos_addr,         DType::I32,  {1}),
                dt(q_buf_.address(),      fp8_kv_ ? DType::F8 : DType::BF16, {128, M, 2}),
                dt(g_sig_.address(),      DType::BF16, {Q, Tb}),
                dt(k_caches[L],           fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
                dt(v_caches[L],           fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
            };
            uint32_t qsrfs[] = {rms_eps_b, q_scale_b, pos0, flags};
            b.tpc(isa_qkv, qts, qsrfs, {32u, Tb, 1, 1, 1}, (Tb >= 8u) ? 1u : 0u, std::min<uint32_t>((Tb >= 8u) ? Tb : 32u, 24u), s_qkv, -1);
        }

        // 2. Tiled online-softmax attention (S_tile = 2048, QT <= 64; batches up to 4 tiles per DirectPlan!)
        const uint64_t kv_head_bytes = uint64_t(cap) * 128ull * eb;
        const uint64_t q_head_stride = uint64_t(M) * 128ull * eb;
        const uint32_t Mq = QT * mv_.cfg.g_ratio();
        for (uint32_t q0 = 0; q0 < Tb; q0 += QT) {
            const uint32_t pos_q = pos0 + q0;
            const uint32_t n_tiles_q = lv.is_sliding ? n_local_tiles : ((pos_q + QT + kTileK - 1u) / kTileK);
            const uint64_t q0_addr = q_buf_.address() + uint64_t(q0) * mv_.cfg.g_ratio() * 128ull * eb;
            const uint64_t q1_addr = q0_addr + q_head_stride;
            const uint64_t g_addr  = g_sig_.address() + uint64_t(q0) * Q * 2ull;
            const uint64_t of_addr = o_f8_.address() + uint64_t(q0) * Q;
            const uint64_t os_addr = o_sc_.address() + uint64_t(q0) * 64ull * 4ull;
            for (uint32_t tb = 0; tb < n_tiles_q; tb += 4u) {
                PB b(new_plan());
                int prev_done = -1;
                const uint32_t te = std::min(n_tiles_q, tb + 4u);
                for (uint32_t ti = tb; ti < te; ++ti) {
                    const uint32_t k_base = ti * kTileK;
                    const bool is_last = (ti + 1u == n_tiles_q);
                    uint32_t S_tile = kTileK;
                    if (n_tiles_q == 1u) {
                        const uint32_t min_s = (QT >= 32u) ? 256u : 128u;
                        for (uint32_t st_c : {min_s, 256u, 512u, 1024u, 2048u}) {
                            if (end_p <= st_c) { S_tile = st_c; break; }
                        }
                    }
                    const int mi_i = int(ti & 1u);
                    const int mo_i = int((ti + 1u) & 1u);
                    const uint64_t k0 = k_caches[L] + uint64_t(k_base) * 128ull * eb;
                    const uint64_t k1 = k0 + kv_head_bytes;
                    const uint64_t v0 = v_caches[L] + uint64_t(k_base) * 128ull * eb;
                    const uint64_t v1 = v0 + kv_head_bytes;
                    const uint64_t sc0 = scores_buf_[0].address();
                    const uint64_t sc1 = sc0 + uint64_t(Mq) * S_tile * 2ull;
                    const uint64_t pr0 = probs_buf_[0].address();
                    const uint64_t pr1 = pr0 + uint64_t(Mq) * S_tile * eb;

                    // Dual-MME parallel GQA 16:1 attention: engine 0 = KV head 0, engine 1 = KV head 1 (works for ANY cap up to 1M!)
                    const int s_qk = b.sob();
                    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
                    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);
                    b.mme_heads(t_qk, q0_addr, k0, sc0, q1_addr, k1, sc1, prev_done, s_qk);

                    const int s_sm = b.sob();
                    DirectTpcTensor sts[] = {
                        dt(scores_buf_[0].address(), DType::BF16, {S_tile, Mq, 2}),
                        dt(ctrl_pos_addr,            DType::I32,  {1}),
                        dt(m_buf_[mi_i].address(),   DType::F32,  {64, Mq, 2}),
                        dt(l_buf_[mi_i].address(),   DType::F32,  {64, Mq, 2}),
                        dt(probs_buf_[0].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, Mq, 2}),
                        dt(m_buf_[mo_i].address(),   DType::F32,  {64, Mq, 2}),
                        dt(l_buf_[mo_i].address(),   DType::F32,  {64, Mq, 2}),
                        dt(alpha_buf_[0].address(),  DType::F32,  {64, Mq, 2}),
                    };
                    if (fp8_kv_) {
                        uint32_t ssrfs[] = {
                            k_base, ti, is_last ? 1u : 0u,
                            lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                            cap, lv.is_sliding ? 1u : 0u, pos_q, end_p,
                            f32_bits(1.0f / 512.0f), f32_bits(0.25f)
                        };
                        b.tpc(isa_sm, sts, ssrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), s_qk, s_sm);
                    } else {
                        uint32_t ssrfs[] = {
                            k_base, ti, is_last ? 1u : 0u,
                            lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                            cap, lv.is_sliding ? 1u : 0u, pos_q, end_p
                        };
                        b.tpc(isa_sm, sts, ssrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), s_qk, s_sm);
                    }

                    const int s_pv = b.sob();
                    const uint64_t pv0 = pv_buf_[0].address();
                    const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
                    b.mme_heads(t_pv, pr0, v0, pv0, pr1, v1, pv1, s_sm, s_pv);

                    const int s_acc = (ti + 1u == te) ? -1 : b.sob();
                    uint32_t asrfs[] = {ti, is_last ? 1u : 0u};
                    if (fp8_kv_) {
                        DirectTpcTensor ats[] = {
                            dt(pv_buf_[0].address(),     DType::BF16, {128, Mq, 2}),
                            dt(alpha_buf_[0].address(),  DType::F32,  {64, Mq, 2}),
                            dt(o_acc_.address(),         DType::F32,  {128, Mq, 2}),
                            dt(g_addr,                   DType::BF16, {Q, QT}),
                            dt(of_addr,                  DType::F8,   {Q, QT}),
                            dt(os_addr,                  DType::F32,  {64, QT}),
                        };
                        if (is_last) {
                            b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), s_pv, s_acc);
                        } else {
                            b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), s_pv, s_acc);
                        }
                    } else {
                        DirectTpcTensor ats[] = {
                            dt(pv_buf_[0].address(),     DType::BF16, {128, Mq, 2}),
                            dt(alpha_buf_[0].address(),  DType::F32,  {64, Mq, 2}),
                            dt(l_buf_[mo_i].address(),   DType::F32,  {64, Mq, 2}),
                            dt(o_acc_.address(),         DType::F32,  {128, Mq, 2}),
                            dt(g_addr,                   DType::BF16, {Q, QT}),
                            dt(of_addr,                  DType::F8,   {Q, QT}),
                            dt(os_addr,                  DType::F32,  {64, QT}),
                        };
                        if (is_last) {
                            b.tpc(isa_acc, ats, asrfs, {QT, 1, 1, 1, 1}, 0, std::min<uint32_t>(QT, 24u), s_pv, s_acc);
                        } else {
                            b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), s_pv, s_acc);
                        }
                    }
                    prev_done = s_acc;
                }
            }
        }

        // 3. o_proj + post_attn_norm + pre_ffn_norm + gate_up + SwiGLU + down + post_ffn_norm + next in_norm (or final_norm)
        {
            PB b(new_plan());
            const int s_o = b.sob();
            b.mme(tmpl(tp + "o_f8"), o_f8_.address(), lv.o.w, raw_buf_.address(), -1, s_o);

            const int s_p1 = b.sob();
            DirectTpcTensor p1ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(o_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.o.s_int,         DType::F32,  {H}),
                dt(lv.post_attn_norm,  DType::BF16, {H}),
                dt(lv.pre_ffn_norm,    DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            const uint32_t f1 = (use_fp8_proj_ ? 1u : 0u) | (1u << 2) | (use_fp8_proj_ ? (1u << 4) : (1u << 3));
            uint32_t p1srfs[] = {rms_eps_b, post_eps_b, f1};
            b.tpc(isa_pan, p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_o, s_p1);

            const int s_gu = b.sob();
            b.mme(tmpl(tp + "gu_f8"), x_f8_.address(), lv.gu.w, raw_buf_.address(), s_p1, s_gu);

            const int s_sw1 = b.sob();
            const bool gu_b16 = use_gu_bf16_sc_ && lv.gu.s_bf16 != 0;
            DirectTpcTensor swts[] = {
                dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
                dt(x_sc_.address(),     DType::F32,  {64, Tb}),
                dt(gu_b16 ? lv.gu.s_bf16 : lv.gu.s_int, gu_b16 ? DType::BF16 : DType::F32, {2 * F}),
                dt(y_bf16_.address(),   DType::BF16, {F, Tb}),
                dt(cmax_buf_.address(), DType::F32,  {64, 24, Tb}),
                dt(y_f8_.address(),     DType::F8,   {F, Tb}),
                dt(y_sc_.address(),     DType::F32,  {64, Tb}),
            };
            if (Tb >= 4u) {
                uint32_t sw2[] = {2u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw2, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_gu, s_sw1);
            } else {
                const int s_sw0 = b.sob();
                uint32_t sw0[] = {0u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw0, {24u, Tb, 1, 1, 1}, 0, 24u, s_gu, s_sw0);
                uint32_t sw1[] = {1u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
                b.tpc(isa_swi, swts, sw1, {24u, Tb, 1, 1, 1}, 0, 24u, s_sw0, s_sw1);
            }

            const int s_dn = b.sob();
            b.mme(tmpl(tp + "dn_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

            int tap_idx = -1;
            if (taps_dst) {
                for (int k = 0; k < 5; ++k) {
                    if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
                }
            }
            const bool is_final = (L + 1u == mv_.cfg.layers);
            const uint64_t next_nw = is_final ? mv_.final_norm : mv_.layers[L + 1u].in_norm;
            const uint64_t tap_addr = (tap_idx >= 0) ? taps_dst : h_buf_.address();
            const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                (tap_idx >= 0 ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                (is_final ? 0u : (1u << 2)) |
                                (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                          : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
            DirectTpcTensor p2ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.dn.s_int,        DType::F32,  {H}),
                dt(lv.post_ffn_norm,   DType::BF16, {H}),
                dt(next_nw,            DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(tap_addr,           DType::BF16, {tap_idx >= 0 ? 5u * H : H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            uint32_t p2srfs[] = {rms_eps_b, post_eps_b, f2};
            b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1);
        }
    }

    // 4. LM Head (FP8 fast or BF16 exact) + Softcap + Argmax (when requested and Tb <= 16)
    const bool do_lm = (want_logits || want_argmax) && (Tb <= 16u);
    if (do_lm) {
        PB b(new_plan());
        const int s_lm = b.sob();
        if (use_f8_lm) {
            b.mme(tmpl(tp + "lmhead_f8"), x_f8_.address(), lm_f8_q_, logits_buf_.address(), -1, s_lm);
        } else {
            b.mme(tmpl(tp + "lmhead_bf16"), x_bf16_.address(), mv_.lm_head, logits_buf_.address(), -1, s_lm);
        }
        DirectTpcTensor lts[] = {
            dt(logits_buf_.address(), DType::F32, {V, Tb}),
            dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
            dt(x_sc_.address(),       DType::F32, {64, Tb}),
            dt(part_val_.address(),   DType::F32, {64, 24, Tb}),
            dt(part_idx_.address(),   DType::I32, {64, 24, Tb}),
            dt(part_meta_.address(),  DType::F32, {64, 6, Tb}),
            dt(out_val_.address(),    DType::F32, {64, Tb}),
            dt(out_argmax_.address(), DType::I32, {64, Tb}),
        };
        if (want_argmax && !want_logits) {
            const int s_a0 = b.sob();
            uint32_t sr0[] = {0u, 1u, use_f8_lm ? 1u : 0u,
                              mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr0, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, s_a0);
            uint32_t sr1[] = {1u, 1u, 0u, 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, -1);
        } else if (mv_.cfg.final_logit_softcapping > 0.0f || use_f8_lm) {
            uint32_t sr2[] = {2u, 1u, use_f8_lm ? 1u : 0u,
                              mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr2, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, -1);
        }
    }

    for (auto* p : chain) p->prepare();
    static const int max_plan = std::getenv("G2E_M15_MAX_PLAN") ? std::atoi(std::getenv("G2E_M15_MAX_PLAN")) : -1;
    if (m15_step) {
        const size_t lim = (max_plan >= 0) ? std::min<size_t>(size_t(max_plan), chain.size()) : chain.size();
        std::fprintf(stderr, "[m15_step] T=%u Tb=%u running %zu/%zu plans (embed=0x%llx h_buf=0x%llx)\n",
                     T, Tb, lim, chain.size(),
                     (unsigned long long)mv_.embed, (unsigned long long)h_buf_.address());
        for (size_t i = 0; i < lim; ++i) {
            std::fprintf(stderr, "[m15_step]   plan %zu ...\n", i);
            std::fflush(stderr);
            DirectPlan* one[] = {chain[i]};
            rt_->run_chain(one);
            std::fprintf(stderr, "[m15_step]   plan %zu OK\n", i);
        }
    } else if (max_plan >= 0 && size_t(max_plan) < chain.size()) {
        std::vector<DirectPlan*> sub(chain.begin(), chain.begin() + max_plan);
        rt_->run_chain(sub);
    } else {
        rt_->run_chain(chain);
    }
    int32_t argmax_id = -1;
    if (do_lm && want_logits && logits_out) {
        const float* argmax_row = logits_out;
        if (all_rows_logits) {
            HostBuffer all_host(dev_, al256(uint64_t(T) * V * 4ull));
            stream_.download(logits_buf_, 0, all_host, 0, uint64_t(T) * V * 4ull);
            stream_.synchronize();
            std::memcpy(logits_out, all_host.data(), size_t(T) * V * 4ull);
            argmax_row = logits_out + size_t(T - 1u) * V;
        } else {
            stream_.download(logits_buf_, uint64_t(T - 1u) * V * 4ull, *logits_host_, 0, uint64_t(V) * 4ull);
            stream_.synchronize();
            std::memcpy(logits_out, logits_host_->data(), size_t(V) * 4);
        }
        if (want_argmax) {
            int32_t bi = 0;
            float bv = argmax_row[0];
            for (uint32_t i = 1; i < V; ++i) {
                if (argmax_row[i] > bv) { bv = argmax_row[i]; bi = int32_t(i); }
            }
            argmax_id = bi;
        }
    } else if (do_lm && want_argmax) {
        stream_.download(out_argmax_, 0, *argmax_host_, 0, uint64_t(Tb) * 4ull);
        stream_.synchronize();
        const int32_t* ap = reinterpret_cast<const int32_t*>(argmax_host_->data());
        if (argmax_all_out) {
            for (uint32_t i = 0; i < T; ++i) argmax_all_out[i] = ap[i];
        }
        argmax_id = ap[T - 1u];
    }
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return argmax_id;
}

Muse15Direct::CachedBatchBucket& Muse15Direct::get_batch_bucket(uint32_t Tb, uint32_t Ts) {
    auto it = batch_buckets_.find(Tb);
    if (it != batch_buckets_.end()) {
        auto& cb = *it->second;
        if (cb.Ts == Ts && cb.tap_layers == mv_.tap_layers) return cb;
        batch_buckets_.erase(it);
    }
    maybe_evict_prefills(2048u, 80ull << 20);
    maybe_evict_prefills(0u, 96ull << 20);

    auto ucb = std::make_unique<CachedBatchBucket>();
    auto& cb = *ucb;
    cb.Tb = Tb;
    cb.Ts = Ts;
    cb.Bb = Tb / Ts;
    cb.tap_layers = mv_.tap_layers;

    const uint32_t H = mv_.cfg.hidden;
    const uint32_t F = mv_.cfg.intermediate;
    const uint32_t V = mv_.cfg.vocab;
    const uint32_t nL = mv_.cfg.layers;
    const std::string tp = m15_t_prefix(Tb);
    const std::string lm_tp = m15_t_prefix(Ts);
    const uint64_t ctrl_ids_addr = ctrl_pack_.address() + ctrl_ids_off_;
    const uint32_t rms_eps_b  = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t post_eps_b = f32_bits(mv_.cfg.post_norm_eps);
    const uint32_t mdc_b      = f32_bits(mv_.cfg.mult_div_cap());
    const uint32_t cap_b      = f32_bits(mv_.cfg.final_logit_softcapping);
    const uint64_t isa_emb = isa_.at("m15_embed_norm_q8_gaudi2");
    const uint64_t isa_pan = isa_.at("m15_post_add_norm_q8_gaudi2");
    const uint64_t isa_swi = isa_.at("m15_swiglu_q8_gaudi2");
    const uint64_t isa_lm  = isa_.at("m15_lm_softcap_topk_gaudi2");
    const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0);
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    // 0. Batched embedding + L0.in_norm + FP8 quant for all Tb rows
    {
        cb.emb = std::make_unique<DirectPlan>(*rt_);
        if (tpc_lean) cb.emb->set_tpc_lean(true);
        PB b(*cb.emb);
        DirectTpcTensor ts[] = {
            dt(ctrl_ids_addr,         DType::I32,  {Tb}),
            dt(mv_.embed,             DType::BF16, {H, V}),
            dt(mv_.layers[0].in_norm, DType::BF16, {H}),
            dt(h_buf_.address(),      DType::BF16, {H, Tb}),
            dt(x_bf16_.address(),     DType::BF16, {H, Tb}),
            dt(x_f8_.address(),       DType::F8,   {H, Tb}),
            dt(x_sc_.address(),       DType::F32,  {64, Tb}),
        };
        uint32_t srfs[] = {rms_eps_b, use_fp8_proj_ ? 1u : 2u};
        b.tpc(isa_emb, ts, srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), -1, -1);
        cb.emb->prepare();
    }

    cb.qkvg.resize(nL);
    cb.ffn.resize(nL);
    for (uint32_t L = 0; L < nL; ++L) {
        const auto& lv = mv_.layers[L];
        // 1. Shared QKVG MME GEMM across all Tb rows
        {
            cb.qkvg[L] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.qkvg[L]->set_tpc_lean(true);
            PB b(*cb.qkvg[L]);
            if (lv.kv_bf16) {
                b.mme(tmpl(tp + "qg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, -1);
                b.mme(tmpl(tp + "kv_bf16"), x_bf16_.address(), lv.kv_bf16_w, kv_bf16_buf_.address(), -1, -1);
            } else {
                b.mme(tmpl(tp + "qkvg_f8"), x_f8_.address(), lv.qkvg.w, raw_buf_.address(), -1, -1);
            }
            cb.qkvg[L]->prepare();
        }
        // 2. Shared FFN (o_proj + p1 + gate_up + exact SwiGLU + down + p2 with optional tap store) across all Tb rows
        {
            cb.ffn[L] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.ffn[L]->set_tpc_lean(true);
            PB b(*cb.ffn[L]);
            const int s_o = b.sob();
            b.mme(tmpl(tp + "o_f8"), o_f8_.address(), lv.o.w, raw_buf_.address(), -1, s_o);

            const int s_p1 = b.sob();
            DirectTpcTensor p1ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(o_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.o.s_int,         DType::F32,  {H}),
                dt(lv.post_attn_norm,  DType::BF16, {H}),
                dt(lv.pre_ffn_norm,    DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            const uint32_t f1 = (use_fp8_proj_ ? 1u : 0u) | (1u << 2) | (use_fp8_proj_ ? (1u << 4) : (1u << 3));
            uint32_t p1srfs[] = {rms_eps_b, post_eps_b, f1};
            b.tpc(isa_pan, p1ts, p1srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_o, s_p1);

            const int s_gu = b.sob();
            b.mme(tmpl(tp + "gu_f8"), x_f8_.address(), lv.gu.w, raw_buf_.address(), s_p1, s_gu);

            const int s_sw1 = b.sob();
            const bool gu_b16 = use_gu_bf16_sc_ && lv.gu.s_bf16 != 0;
            DirectTpcTensor swts[] = {
                dt(raw_buf_.address(),  DType::BF16, {2 * F, Tb}),
                dt(x_sc_.address(),     DType::F32,  {64, Tb}),
                dt(gu_b16 ? lv.gu.s_bf16 : lv.gu.s_int, gu_b16 ? DType::BF16 : DType::F32, {2 * F}),
                dt(y_bf16_.address(),   DType::BF16, {F, Tb}),
                dt(cmax_buf_.address(), DType::F32,  {64, 24, Tb}),
                dt(y_f8_.address(),     DType::F8,   {F, Tb}),
                dt(y_sc_.address(),     DType::F32,  {64, Tb}),
            };
            uint32_t sw2[] = {2u, use_fp8_proj_ ? (gu_b16 ? 2u : 1u) : 0u};
            b.tpc(isa_swi, swts, sw2, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_gu, s_sw1);

            const int s_dn = b.sob();
            b.mme(tmpl(tp + "dn_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

            int tap_idx = -1;
            for (int k = 0; k < 5; ++k) {
                if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
            }
            const bool is_final = (L + 1u == nL);
            const uint64_t next_nw = is_final ? mv_.final_norm : mv_.layers[L + 1u].in_norm;
            const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                (is_final ? 0u : (1u << 2)) |
                                (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                          : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
            DirectTpcTensor p2ts[] = {
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(raw_buf_.address(), DType::BF16, {H, Tb}),
                dt(y_sc_.address(),    DType::F32,  {64, Tb}),
                dt(lv.dn.s_int,        DType::F32,  {H}),
                dt(lv.post_ffn_norm,   DType::BF16, {H}),
                dt(next_nw,            DType::BF16, {H}),
                dt(h_buf_.address(),   DType::BF16, {H, Tb}),
                dt(tap_idx >= 0 ? dummy_taps_.address() : h_buf_.address(),
                   DType::BF16, {tap_idx >= 0 ? 5u * H : H, Tb}),
                dt(x_bf16_.address(),  DType::BF16, {H, Tb}),
                dt(x_f8_.address(),    DType::F8,   {H, Tb}),
                dt(x_sc_.address(),    DType::F32,  {64, Tb}),
            };
            uint32_t p2srfs[] = {rms_eps_b, post_eps_b, f2};
            if (tap_idx >= 0) {
                const int ttags[11] = {-1,-1,-1,-1,-1,-1,-1, 1, -1,-1,-1};
                const int stags[3]  = {-1,-1, 2};
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1, 0x2, ttags, stags);
            } else {
                b.tpc(isa_pan, p2ts, p2srfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_dn, -1);
            }
            cb.ffn[L]->prepare();
        }
    }

    // 3. Per-slot LM head plans (Argmax, Topk, Logits, Raw) writing to disjoint per-slot output slices!
    cb.lm_argmax.resize(cb.Bb);
    cb.lm_topk.resize(cb.Bb);
    cb.lm_logits.resize(cb.Bb);
    cb.lm_raw.resize(cb.Bb);
    for (uint32_t bi = 0; bi < cb.Bb; ++bi) {
        const uint64_t xf8_b   = x_f8_.address()   + uint64_t(bi) * Ts * H;
        const uint64_t xbf16_b = x_bf16_.address() + uint64_t(bi) * Ts * H * 2ull;
        const uint64_t xsc_b   = x_sc_.address()   + uint64_t(bi) * Ts * 64ull * 4ull;
        const uint64_t pv_b    = part_val_.address()  + uint64_t(bi) * Ts * 24ull * 64ull * 4ull;
        const uint64_t pi_b    = part_idx_.address()  + uint64_t(bi) * Ts * 24ull * 64ull * 4ull;
        const uint64_t pm_b    = part_meta_.address() + uint64_t(bi) * Ts * 6ull * 64ull * 4ull;
        const uint64_t ov_b    = out_val_.address()    + uint64_t(bi) * 256ull;
        const uint64_t oa_b    = out_argmax_.address() + uint64_t(bi) * 256ull;
        auto emit_lm_mme = [&](PB& b, int sig_sob) {
            if (use_f8_lm) b.mme(tmpl(lm_tp + "lmhead_f8"), xf8_b, lm_f8_q_, logits_buf_.address(), -1, sig_sob);
            else           b.mme(tmpl(lm_tp + "lmhead_bf16"), xbf16_b, mv_.lm_head, logits_buf_.address(), -1, sig_sob);
        };
        {
            cb.lm_argmax[bi] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.lm_argmax[bi]->set_tpc_lean(true);
            PB b(*cb.lm_argmax[bi]);
            const int s_lm = b.sob();
            emit_lm_mme(b, s_lm);
            const int s_a0 = b.sob();
            DirectTpcTensor lts[] = {
                dt(logits_buf_.address(), DType::F32, {V, Ts}),
                dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
                dt(xsc_b, DType::F32, {64, Ts}),
                dt(pv_b,  DType::F32, {64, 24, Ts}),
                dt(pi_b,  DType::I32, {64, 24, Ts}),
                dt(pm_b,  DType::F32, {64, 6, Ts}),
                dt(ov_b,  DType::F32, {64, Ts}),
                dt(oa_b,  DType::I32, {64, Ts}),
            };
            uint32_t sr0[] = {0u, 1u, use_f8_lm ? 1u : 0u, mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr0, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, s_a0);
            uint32_t sr1[] = {1u, 1u, 0u, 0u, mdc_b, cap_b};
            b.tpc(isa_lm, lts, sr1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, -1);
            cb.lm_argmax[bi]->prepare();
        }
        {
            cb.lm_topk[bi] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.lm_topk[bi]->set_tpc_lean(true);
            PB b(*cb.lm_topk[bi]);
            const int s_lm = b.sob();
            emit_lm_mme(b, s_lm);
            constexpr uint32_t P = 3u;
            DirectTpcTensor lts[] = {
                dt(logits_buf_.address(), DType::F32, {V, Ts}),
                dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
                dt(xsc_b, DType::F32, {64, Ts}),
                dt(pv_b,  DType::F32, {256, P, Ts}),
                dt(pi_b,  DType::I32, {256, P, Ts}),
                dt(pm_b,  DType::F32, {64, P, Ts}),
                dt(ov_b,  DType::F32, {64, Ts}),
                dt(oa_b,  DType::I32, {64, Ts}),
            };
            uint32_t sr3[] = {3u, P, use_f8_lm ? 1u : 0u, mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
            const uint32_t n_wi = P * Ts;
            b.tpc(isa_lm, lts, sr3, {n_wi, 1, 1, 1, 1}, 0, std::min<uint32_t>(n_wi, 24u), s_lm, -1);
            cb.lm_topk[bi]->prepare();
        }
        {
            cb.lm_logits[bi] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.lm_logits[bi]->set_tpc_lean(true);
            PB b(*cb.lm_logits[bi]);
            const int s_lm = b.sob();
            emit_lm_mme(b, s_lm);
            if (use_f8_lm || mv_.cfg.final_logit_softcapping > 0.0f) {
                DirectTpcTensor lts[] = {
                    dt(logits_buf_.address(), DType::F32, {V, Ts}),
                    dt(use_f8_lm ? lm_f8_s_ : mv_.final_norm, DType::F32, {V}),
                    dt(xsc_b, DType::F32, {64, Ts}),
                    dt(pv_b,  DType::F32, {64, 24, Ts}),
                    dt(pi_b,  DType::I32, {64, 24, Ts}),
                    dt(pm_b,  DType::F32, {64, 6, Ts}),
                    dt(ov_b,  DType::F32, {64, Ts}),
                    dt(oa_b,  DType::I32, {64, Ts}),
                };
                uint32_t sr2[] = {2u, 1u, use_f8_lm ? 1u : 0u, mv_.cfg.final_logit_softcapping > 0.0f ? 1u : 0u, mdc_b, cap_b};
                b.tpc(isa_lm, lts, sr2, {24u, 1, 1, 1, 1}, 0, 24u, s_lm, -1);
            }
            cb.lm_logits[bi]->prepare();
        }
        {
            cb.lm_raw[bi] = std::make_unique<DirectPlan>(*rt_);
            if (tpc_lean) cb.lm_raw[bi]->set_tpc_lean(true);
            PB b(*cb.lm_raw[bi]);
            emit_lm_mme(b, -1);
            cb.lm_raw[bi]->prepare();
        }
    }

    auto [ins, _] = batch_buckets_.emplace(Tb, std::move(ucb));
    return *ins->second;
}

std::unique_ptr<DirectPlan> Muse15Direct::build_batch_slot_fused_plan(
    uint32_t Ts, uint32_t L, uint32_t bi, uint32_t cap, uint32_t S_tile, uint32_t nt,
    bool is_end, bool use_wrp, uint32_t unm_mask, uint32_t tile_step, int vc_slot) {
    const auto& lv = mv_.layers[L];
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t QKVG = mv_.cfg.qkvg_dim();
    const uint32_t qk_n = lv.kv_bf16 ? 8192u : QKVG;
    const uint32_t Mq = Ts * mv_.cfg.g_ratio();
    const std::string ap = "a" + std::to_string(Ts) + "_";
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint32_t rms_eps_b = f32_bits(mv_.cfg.rms_norm_eps);
    const uint32_t q_scale_b = f32_bits(mv_.cfg.q_attn_scale() * (fp8_kv_ ? 32.0f : 1.0f));
    const uint64_t isa_qkv = isa_.at("m15_qkv_prep_commit_gaudi2");
    const bool allow_unm = use_sm_fast_ && fp8_kv_ && !lv.is_sliding && ((Mq & 3u) == 0u);
    const bool allow_wrp = use_sm_fast_ && fp8_kv_ && lv.is_sliding && use_wrp && S_tile == kTile4K && ((Mq & 3u) == 0u);
    const uint64_t isa_sm_def = isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_sm_unm = allow_unm ? isa_.at("m15_attn_sm_unm_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_sm_wrp = allow_wrp ? isa_.at("m15_attn_sm_wrp_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    const uint64_t dummy_kv = scores_buf_[0].address();
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    // Baked per-(Ts, L, bi) buffer slices: zero dynamic patching except KV caches (+ VC Q dst on VC layers).
    const uint64_t raw_b = raw_buf_.address() + uint64_t(bi) * Ts * qk_n * 2ull;
    const uint64_t kv_bf16_b = kv_bf16_buf_.address() + uint64_t(bi) * Ts * 512ull * 2ull;
    const uint64_t xsc_b = x_sc_.address() + uint64_t(bi) * Ts * 64ull * 4ull;
    const uint64_t w_sc = lv.qkvg.s_int ? lv.qkvg.s_int : raw_buf_.address();
    const uint64_t cs_b  = ctrl_pack_.address() + ctrl_cs_off_  + uint64_t(bi) * Ts * 256ull * 4ull;
    const uint64_t pos_b = ctrl_pack_.address() + ctrl_pos_off_ + uint64_t(bi) * 256ull;
    const uint64_t g_b   = g_sig_.address() + uint64_t(bi) * Ts * Q * 2ull;
    const uint64_t of_b  = o_f8_.address()  + uint64_t(bi) * Ts * Q;
    const uint64_t os_b  = o_sc_.address()  + uint64_t(bi) * Ts * 64ull * 4ull;

    auto plan = std::make_unique<DirectPlan>(*rt_);
    if (tpc_lean) plan->set_tpc_lean(true);
    PB b(*plan);

    // 1. qkv_prep_commit -> signals s_qp
    const int s_qp = b.sob();
    const uint32_t qflags = (use_fp8_proj_ ? 1u : 0u) | (lv.use_rope ? 2u : 0u) |
                            (lv.is_sliding ? 4u : 0u) | (lv.kv_bf16 ? 8u : 0u) |
                            (fp8_kv_ ? 16u : 0u);
    DirectTpcTensor qts[] = {
        dt(raw_b,     DType::BF16, {qk_n, Ts}),
        dt(kv_bf16_b, DType::BF16, {512, Ts}),
        dt(xsc_b,     DType::F32,  {64, Ts}),
        dt(w_sc,      DType::F32,  {qk_n}),
        dt(cs_b,      DType::F32,  {64, 4, Ts}),
        dt(pos_b,     DType::I32,  {1}),
        dt(q_buf_.address(), fp8_kv_ ? DType::F8 : DType::BF16, {128, Mq, 2}),
        dt(g_b,       DType::BF16, {Q, Ts}),
        dt(dummy_kv,  fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
        dt(dummy_kv,  fp8_kv_ ? DType::F8 : DType::BF16, {128, cap, 2}),
    };
    const int qttags[10] = {-1, -1, -1, -1, -1, -1, -1, -1, 8, 9};
    uint32_t qsrfs[] = {rms_eps_b, q_scale_b, 0xffffffffu, qflags};
    b.tpc(isa_qkv, qts, qsrfs, {32u, Ts, 1, 1, 1}, (Ts >= 8u) ? 1u : 0u,
          std::min<uint32_t>((Ts >= 8u) ? Ts : 32u, 24u), -1, s_qp, 0x2, qttags);

    auto emit_vc_copy = [&]() {
        if (vc_slot < 0) return;
        DirectTpcTensor vts[] = {
            dt(q_buf_.address(),    DType::F8, {128, Mq, 2}),
            dt(vc_q_buf_.address(), DType::F8, {128, 256, 2, 3}),
        };
        const int vttags[2] = {-1, 10};
        uint32_t vsrfs[] = {uint32_t(vc_slot)};
        // Runs on TPC immediately after qkv_prep (overlapped under MME qk(0)) and signals host_sob (-1).
        b.tpc(isa_.at("m15_vc_copy_q_gaudi2"), vts, vsrfs, {Ts, 1, 1, 1, 1}, 0,
              std::min<uint32_t>(Ts, 16u), s_qp, -1, 0x2, vttags);
    };

    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);
    auto emit_qk = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t sc0 = scores_buf_[slot].address();
        const uint64_t sc1 = sc0 + uint64_t(Mq) * S_tile * 2ull;
        const std::array<int, 4> p0 = {-1, 100 + int(k) * 4 + 0, -1, -1};
        const std::array<int, 4> p1 = {-1, 100 + int(k) * 4 + 1, -1, -1};
        b.mme_heads(t_qk, q_buf_.address(), dummy_kv, sc0,
                    q_buf_.address() + uint64_t(Mq) * 128ull * eb, dummy_kv, sc1, w_sob, s_sob, p0, p1);
    };
    auto emit_sm = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t k_base = k * tile_step;
        const uint32_t ti = k;
        const int slot = int(k & 1u);
        const bool is_last = is_end && (k + 1u == nt);
        const int mi_i = int(ti & 1u);
        const int mo_i = int((ti + 1u) & 1u);
        const bool is_unm = allow_unm && ((unm_mask & (1u << k)) != 0u);
        const bool is_wrp = allow_wrp && (nt == 1u);
        const uint64_t k_isa = is_wrp ? isa_sm_wrp : (is_unm ? isa_sm_unm : isa_sm_def);
        const uint32_t g0 = (is_wrp || is_unm) ? (Mq >> 2) : Mq;
        DirectTpcTensor sts[] = {
            dt(scores_buf_[slot].address(), DType::BF16, {S_tile, Mq, 2}),
            dt(pos_b,                       DType::I32,  {1}),
            dt(m_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(probs_buf_[slot].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, Mq, 2}),
            dt(m_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
        };
        if (fp8_kv_) {
            uint32_t ssrfs[] = {
                k_base, ti, is_last ? 1u : 0u,
                lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                cap, lv.is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu,
                f32_bits(1.0f / 512.0f), f32_bits(0.25f)
            };
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2);
        } else {
            uint32_t ssrfs[] = {
                k_base, ti, is_last ? 1u : 0u,
                lv.is_sliding ? mv_.cfg.sliding_window : 0u,
                cap, lv.is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu
            };
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2);
        }
    };
    auto emit_pv = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t pr0 = probs_buf_[slot].address();
        const uint64_t pr1 = pr0 + uint64_t(Mq) * S_tile * eb;
        const uint64_t pv0 = pv_addr_[slot];
        const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
        const std::array<int, 4> p0 = {-1, 100 + int(k) * 4 + 2, -1, -1};
        const std::array<int, 4> p1 = {-1, 100 + int(k) * 4 + 3, -1, -1};
        b.mme_heads(t_pv, pr0, dummy_kv, pv0, pr1, dummy_kv, pv1, w_sob, s_sob, p0, p1);
    };
    auto emit_acc = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = k;
        const int slot = int(k & 1u);
        const bool is_last = is_end && (k + 1u == nt);
        const int mo_i = int((ti + 1u) & 1u);
        uint32_t asrfs[] = {ti, is_last ? 1u : 0u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_b,                         DType::BF16, {Q, Ts}),
                dt(of_b,                        DType::F8,   {Q, Ts}),
                dt(os_b,                        DType::F32,  {64, Ts}),
            };
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Ts, 1, 1, 1, 1}, 0, std::min<uint32_t>(Ts, 24u), w_sob, s_sob, 0x2);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_b,                         DType::BF16, {Q, Ts}),
                dt(of_b,                        DType::F8,   {Q, Ts}),
                dt(os_b,                        DType::F32,  {64, Ts}),
            };
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Ts, 1, 1, 1, 1}, 0, std::min<uint32_t>(Ts, 24u), w_sob, s_sob, 0x2);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        }
    };

    if (nt == 1u) {
        const int sq = b.sob(), ss = b.sob(), sp = b.sob();
        emit_qk(0, s_qp, sq);
        emit_vc_copy();
        emit_sm(0, sq, ss);
        emit_pv(0, ss, sp);
        emit_acc(0, sp, -1);
    } else if (use_attn_overlap_ && nt >= 2u) {
        std::vector<int> sr(nt + 1u), sp(nt);
        for (uint32_t k = 0; k <= nt; ++k) sr[k] = b.sob();
        for (uint32_t k = 0; k < nt; ++k) sp[k] = b.sob();
        emit_qk(0, s_qp, sr[0]);
        emit_qk(1, -1, sr[1]);
        emit_vc_copy();
        emit_sm(0, sr[0], sr[1]);
        emit_pv(0, sr[1], sp[0]);
        for (uint32_t k = 1u; k < nt; ++k) {
            if (k + 1u < nt) emit_qk(k + 1u, sr[k], sr[k + 1u]);
            emit_sm(k, sr[k], sr[k + 1u]);
            emit_acc(k - 1u, sp[k - 1u], sr[k + 1u]);
            emit_pv(k, sr[k + 1u], sp[k]);
        }
        emit_acc(nt - 1u, sp[nt - 1u], -1);
    } else {
        std::vector<int> sq(nt), ss(nt), sp(nt), sa(nt);
        for (uint32_t k = 0; k < nt; ++k) { sq[k] = b.sob(); ss[k] = b.sob(); sp[k] = b.sob(); sa[k] = b.sob(); }
        int prev = s_qp;
        for (uint32_t k = 0; k < nt; ++k) {
            emit_qk(k, prev, sq[k]);
            if (k == 0u) emit_vc_copy();
            emit_sm(k, sq[k], ss[k]);
            emit_pv(k, ss[k], sp[k]);
            const int s_next = (k + 1u == nt) ? -1 : sa[k];
            emit_acc(k, sp[k], s_next);
            prev = s_next;
        }
    }
    plan->prepare();
    return plan;
}

std::unique_ptr<DirectPlan> Muse15Direct::build_batch_attn_plan(
    uint32_t Ts, uint32_t S_tile, uint32_t nt, bool ti_gt_0, bool is_end,
    bool is_sliding, bool use_wrp, uint32_t unm_mask, uint32_t tile_step) {
    (void)tile_step;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t Mq = Ts * mv_.cfg.g_ratio();
    const std::string ap = "a" + std::to_string(Ts) + "_";
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const bool allow_unm = use_sm_fast_ && fp8_kv_ && !is_sliding && ((Mq & 3u) == 0u);
    const bool allow_wrp = use_sm_fast_ && fp8_kv_ && is_sliding && use_wrp && S_tile == kTile4K && ((Mq & 3u) == 0u);
    const uint64_t isa_sm_def = isa_.at(fp8_kv_ ? "m15_attn_sm_tile_f8_gaudi2" : "m15_attn_sm_tile_gaudi2");
    const uint64_t isa_sm_unm = allow_unm ? isa_.at("m15_attn_sm_unm_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_sm_wrp = allow_wrp ? isa_.at("m15_attn_sm_wrp_f8_gaudi2") : isa_sm_def;
    const uint64_t isa_acc = isa_.at(fp8_kv_ ? "m15_attn_acc_gate_f8_gaudi2" : "m15_attn_acc_gate_q8_gaudi2");
    const std::string suf = fp8_kv_ ? "_f8bf" : "";
    static const bool tpc_lean = std::getenv("G2E_M15_TPC_LEAN") && std::atoi(std::getenv("G2E_M15_TPC_LEAN")) != 0;

    auto plan = std::make_unique<DirectPlan>(*rt_);
    if (tpc_lean) plan->set_tpc_lean(true);
    PB b(*plan);
    const MmeTemplate& t_qk = tmpl(ap + "qk_" + std::to_string(S_tile) + suf);
    const MmeTemplate& t_pv = tmpl(ap + "pv_" + std::to_string(S_tile) + suf);
    const uint64_t dummy_kv = scores_buf_[0].address();

    auto emit_qk = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t sc0 = scores_buf_[slot].address();
        const uint64_t sc1 = sc0 + uint64_t(Mq) * S_tile * 2ull;
        const std::array<int, 4> p0 = {-1, 10 + int(k) * 4 + 0, -1, -1};
        const std::array<int, 4> p1 = {-1, 10 + int(k) * 4 + 1, -1, -1};
        b.mme_heads(t_qk, q_buf_.address(), dummy_kv, sc0,
                    q_buf_.address() + uint64_t(Mq) * 128ull * eb, dummy_kv, sc1, w_sob, s_sob, p0, p1);
    };
    auto emit_sm = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = (ti_gt_0 ? 2u : 0u) + k;
        const int slot = int(k & 1u);
        const bool is_last = is_end && (k + 1u == nt);
        const int mi_i = int(ti & 1u);
        const int mo_i = int((ti + 1u) & 1u);
        const bool is_unm = allow_unm && ((unm_mask & (1u << k)) != 0u);
        const bool is_wrp = allow_wrp && (nt == 1u);
        const uint64_t k_isa = is_wrp ? isa_sm_wrp : (is_unm ? isa_sm_unm : isa_sm_def);
        const uint32_t g0 = (is_wrp || is_unm) ? (Mq >> 2) : Mq;
        DirectTpcTensor sts[] = {
            dt(scores_buf_[slot].address(), DType::BF16, {S_tile, Mq, 2}),
            dt(ctrl_pos_addr,               DType::I32,  {1}),
            dt(m_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mi_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(probs_buf_[slot].address(),  fp8_kv_ ? DType::F8 : DType::BF16, {S_tile, Mq, 2}),
            dt(m_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
            dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
        };
        const int ttags[8] = {-1, 1, -1, -1, -1, -1, -1, -1};
        if (fp8_kv_) {
            uint32_t ssrfs[] = {
                0u, ti, is_last ? 1u : 0u,
                is_sliding ? mv_.cfg.sliding_window : 0u,
                kLocalRingCap, is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu,
                f32_bits(1.0f / 512.0f), f32_bits(0.25f)
            };
            const int stags[10] = {100 + int(k), -1, -1, -1, 200, -1, -1, -1, -1, -1};
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2, ttags, stags);
        } else {
            uint32_t ssrfs[] = {
                0u, ti, is_last ? 1u : 0u,
                is_sliding ? mv_.cfg.sliding_window : 0u,
                kLocalRingCap, is_sliding ? 1u : 0u, 0xffffffffu, 0xffffffffu
            };
            const int stags[8] = {100 + int(k), -1, -1, -1, 200, -1, -1, -1};
            b.tpc(k_isa, sts, ssrfs, {g0, 2, 1, 1, 1}, 0, std::min<uint32_t>(g0, 24u), w_sob, s_sob, 0x2, ttags, stags);
        }
    };
    auto emit_pv = [&](uint32_t k, int w_sob, int s_sob) {
        const int slot = int(k & 1u);
        const uint64_t pr0 = probs_buf_[slot].address();
        const uint64_t pr1 = pr0 + uint64_t(Mq) * S_tile * eb;
        const uint64_t pv0 = pv_addr_[slot];
        const uint64_t pv1 = pv0 + uint64_t(Mq) * 128ull * 2ull;
        const std::array<int, 4> p0 = {-1, 10 + int(k) * 4 + 2, -1, -1};
        const std::array<int, 4> p1 = {-1, 10 + int(k) * 4 + 3, -1, -1};
        b.mme_heads(t_pv, pr0, dummy_kv, pv0, pr1, dummy_kv, pv1, w_sob, s_sob, p0, p1);
    };
    auto emit_acc = [&](uint32_t k, int w_sob, int s_sob) {
        const uint32_t ti = (ti_gt_0 ? 2u : 0u) + k;
        const int slot = int(k & 1u);
        const bool is_last = is_end && (k + 1u == nt);
        const int mo_i = int((ti + 1u) & 1u);
        uint32_t asrfs[] = {ti, is_last ? 1u : 0u};
        if (fp8_kv_) {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, Ts}),
                dt(o_f8_.address(),             DType::F8,   {Q, Ts}),
                dt(o_sc_.address(),             DType::F32,  {64, Ts}),
            };
            const int ttags[6] = {-1, -1, -1, 3, 4, 5};
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Ts, 1, 1, 1, 1}, 0, std::min<uint32_t>(Ts, 24u), w_sob, s_sob, 0x2, ttags);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        } else {
            DirectTpcTensor ats[] = {
                dt(pv_addr_[slot],              DType::BF16, {128, Mq, 2}),
                dt(alpha_buf_[slot].address(),  DType::F32,  {64, Mq, 2}),
                dt(l_buf_[mo_i].address(),      DType::F32,  {64, Mq, 2}),
                dt(o_acc_addr_,                 DType::F32,  {128, Mq, 2}),
                dt(g_sig_.address(),            DType::BF16, {Q, Ts}),
                dt(o_f8_.address(),             DType::F8,   {Q, Ts}),
                dt(o_sc_.address(),             DType::F32,  {64, Ts}),
            };
            const int ttags[7] = {-1, -1, -1, -1, 3, 4, 5};
            if (is_last) b.tpc(isa_acc, ats, asrfs, {Ts, 1, 1, 1, 1}, 0, std::min<uint32_t>(Ts, 24u), w_sob, s_sob, 0x2, ttags);
            else b.tpc(isa_acc, ats, asrfs, {Mq, 2, 1, 1, 1}, 0, std::min<uint32_t>(Mq, 24u), w_sob, s_sob);
        }
    };

    if (nt == 1u) {
        const int sq = b.sob(), ss = b.sob(), sp = b.sob();
        emit_qk(0, -1, sq);
        emit_sm(0, sq, ss);
        emit_pv(0, ss, sp);
        emit_acc(0, sp, -1);
    } else if (use_attn_overlap_ && nt >= 2u) {
        std::vector<int> sr(nt + 1u), sp(nt);
        for (uint32_t k = 0; k <= nt; ++k) sr[k] = b.sob();
        for (uint32_t k = 0; k < nt; ++k) sp[k] = b.sob();
        emit_qk(0, -1, sr[0]);
        emit_qk(1, -1, sr[1]);
        emit_sm(0, sr[0], sr[1]);
        emit_pv(0, sr[1], sp[0]);
        for (uint32_t k = 1u; k < nt; ++k) {
            if (k + 1u < nt) emit_qk(k + 1u, sr[k], sr[k + 1u]);
            emit_sm(k, sr[k], sr[k + 1u]);
            emit_acc(k - 1u, sp[k - 1u], sr[k + 1u]);
            emit_pv(k, sr[k + 1u], sp[k]);
        }
        emit_acc(nt - 1u, sp[nt - 1u], -1);
    } else {
        std::vector<int> sq(nt), ss(nt), sp(nt), sa(nt);
        for (uint32_t k = 0; k < nt; ++k) { sq[k] = b.sob(); ss[k] = b.sob(); sp[k] = b.sob(); sa[k] = b.sob(); }
        int prev = -1;
        for (uint32_t k = 0; k < nt; ++k) {
            emit_qk(k, prev, sq[k]);
            emit_sm(k, sq[k], ss[k]);
            emit_pv(k, ss[k], sp[k]);
            const int s_next = (k + 1u == nt) ? -1 : sa[k];
            emit_acc(k, sp[k], s_next);
            prev = s_next;
        }
    }
    plan->prepare();
    return plan;
}

void Muse15Direct::run_forward_batch_v16(std::span<const BatchDecodeReq> reqs, uint64_t taps_dst) {
    run_forward_batch_impl(reqs, 16u, taps_dst);
}

void Muse15Direct::run_forward_batch_1(std::span<const BatchDecodeReq> reqs, uint64_t taps_dst) {
    run_forward_batch_impl(reqs, 1u, taps_dst);
}

void Muse15Direct::download_batch_logits_row_rescaled(uint32_t batch_idx, uint32_t row, uint32_t Ts,
                                                      float row_xsc, float* dst) {
    auto it = batch_buckets_.find(last_batch_Tb_);
    if (it == batch_buckets_.end() || it->second->Ts != Ts || batch_idx >= it->second->lm_raw.size()) {
        throw std::runtime_error("muse15_direct: batch logits fallback requested without matching batch bucket");
    }
    DirectPlan* one[] = {it->second->lm_raw[batch_idx].get()};
    rt_->run_chain_io(one, nullptr, 0, 0, 0, nullptr, 0);
    download_logits_row_rescaled(row, row_xsc, dst);
}

void Muse15Direct::run_forward_batch_impl(std::span<const BatchDecodeReq> reqs, uint32_t Ts, uint64_t taps_dst) {
    const uint32_t B = uint32_t(reqs.size());
    if (B == 0u || B > 8u) {
        throw std::invalid_argument("muse15_direct: run_forward_batch expects 1..8 slots");
    }
    if (Ts != 1u && Ts != 16u) {
        throw std::invalid_argument("muse15_direct: run_forward_batch expects Ts in {1, 16}");
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (reqs[b].tokens.size() != Ts) {
            throw std::invalid_argument("muse15_direct: batch req token length != Ts");
        }
        zero_new_target_kv(reqs[b].global_cap, reqs[b].pos0, reqs[b].k_caches, reqs[b].v_caches);
    }

    uint32_t Bb = 8u;
    if (Ts == 16u) {
        Bb = (B <= 2u) ? 2u : ((B <= 4u) ? 4u : 8u);
    } else {
        Bb = (B <= 4u) ? 4u : 8u;
    }
    const uint32_t Tb = Bb * Ts;
    ensure_scratch(Tb);
    const auto t0 = std::chrono::steady_clock::now();

    // Pack all B slots' token IDs, per-slot 256B-aligned pos0_d, and RoPE cos/sin into ONE H2D buffer
    int32_t* ids_p = reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_ids_off_);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t i = 0; i < Ts; ++i) ids_p[b * Ts + i] = reqs[b].tokens[i];
        *reinterpret_cast<int32_t*>(h2d_pack_.data() + ctrl_pos_off_ + size_t(b) * 256u) = int32_t(reqs[b].pos0);
        fill_rope_host(reqs[b].pos0, Ts,
                       reinterpret_cast<float*>(h2d_pack_.data() + ctrl_cs_off_) + size_t(b) * Ts * 256u);
    }
    for (uint32_t i = B * Ts; i < Tb; ++i) ids_p[i] = mv_.cfg.pad_token_id;
    const size_t pack_bytes = size_t(ctrl_cs_off_) + size_t(Tb) * 256ull * 4ull;

    CachedBatchBucket& cb = get_batch_bucket(Tb, Ts);
    last_batch_Tb_ = Tb;

    const uint32_t nL = mv_.cfg.layers;
    const uint32_t Q = mv_.cfg.q_dim();
    const uint32_t V = mv_.cfg.vocab;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t loc_head_bytes = uint64_t(kLocalRingCap) * 128ull * eb;
    const uint64_t ctrl_pos_addr = ctrl_pack_.address() + ctrl_pos_off_;
    const bool use_f8_lm = (lm_f8_q_ != 0 && lm_f8_s_ != 0);
    static constexpr uint32_t kSTiles[5] = {128u, 256u, 512u, 1024u, 2048u};
    static const bool no_sbkt = std::getenv("G2E_M15_NO_SBKT") && std::atoi(std::getenv("G2E_M15_NO_SBKT")) != 0;
    constexpr uint32_t kFullGrp = 8u;
    const size_t ts_idx = (Ts == 16u) ? 1u : 0u;
    if (batch_slot_fused_[ts_idx].size() != nL) batch_slot_fused_[ts_idx].resize(nL);

    std::vector<DirectPlan*> chain;
    chain.reserve(1u + nL * (B + 2u) + B);
    bool h2d_sent = false;
    auto flush_chain = [&]() {
        if (chain.empty()) return;
        if (!h2d_sent) {
            rt_->run_chain_io(chain, h2d_pack_.data(), ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);
            h2d_sent = true;
        } else {
            rt_->run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
        }
        chain.clear();
    };
    auto acquire_pool = [&](std::vector<std::unique_ptr<DirectPlan>>& pool, size_t max_pool, auto&& build_fn) -> DirectPlan* {
        for (auto& up : pool) {
            bool busy = false;
            for (DirectPlan* prev_p : chain) {
                if (prev_p == up.get()) { busy = true; break; }
            }
            if (!busy) return up.get();
        }
        if (pool.size() >= max_pool) {
            flush_chain();
            return pool[0].get();
        }
        maybe_evict_prefills(2048u, 120ull << 20);
        maybe_evict_prefills(0u, 150ull << 20);
        auto np = build_fn();
        DirectPlan* gp = np.get();
        pool.push_back(std::move(np));
        return gp;
    };

    chain.push_back(cb.emb.get());

    for (uint32_t L = 0; L < nL; ++L) {
        const auto& lv = mv_.layers[L];
        int vc_slot = -1;
        if (vc_enabled_ && fp8_kv_) {
            for (int si = 0; si < 3; ++si) {
                if (vc_layers_[size_t(si)] == int(L)) { vc_slot = si; break; }
            }
        }

        // 1. Shared batched QKVG MME across all Tb rows
        chain.push_back(cb.qkvg[L].get());

        // 2. Per active slot b = 0..B-1: persistent fused qkv_prep + group-0 attention (0 dirty ECBs on steady rounds!)
        for (uint32_t b = 0; b < B; ++b) {
            const auto& rq = reqs[b];
            const uint32_t cap = lv.is_sliding ? kLocalRingCap : rq.global_cap;
            const uint64_t kv_head_bytes = lv.is_sliding ? loc_head_bytes : (uint64_t(rq.global_cap) * 128ull * eb);
            const uint64_t pos_b = ctrl_pos_addr + uint64_t(b) * 256ull;
            const uint64_t g_b   = g_sig_.address() + uint64_t(b) * Ts * Q * 2ull;
            const uint64_t of_b  = o_f8_.address()  + uint64_t(b) * Ts * Q;
            const uint64_t os_b  = o_sc_.address()  + uint64_t(b) * Ts * 64ull * 4ull;

            const uint32_t end_p = rq.pos0 + Ts;
            int s_bkt = 4;
            if (!no_sbkt && end_p <= 2048u) {
                for (int k = 0; k < 5; ++k) {
                    if (end_p <= kSTiles[k]) { s_bkt = k; break; }
                }
            }

            // Compute group-0 fused parameters
            uint32_t g0_S_tile = kTileK;
            uint32_t g0_tile_step = kTileK;
            uint32_t g0_nt = 1u;
            uint32_t g0_unm_mask = 0u;
            bool g0_is_end = true;
            bool g0_use_wrp = false;
            uint32_t ng_total = 1u;
            uint32_t n_unm_total = 0u;

            if (lv.is_sliding) {
                if (end_p <= kTileK) {
                    g0_S_tile = kSTiles[s_bkt];
                    g0_tile_step = kTileK;
                } else if (end_p <= kLocalRingCap) {
                    g0_S_tile = kTile4K;
                    g0_tile_step = kTile4K;
                } else {
                    g0_S_tile = kTile4K;
                    g0_tile_step = kTile4K;
                    g0_use_wrp = true;
                }
            } else if (end_p <= kTileK) {
                g0_S_tile = kSTiles[s_bkt];
                g0_tile_step = kTileK;
            } else {
                g0_tile_step = ((rq.global_cap % kTile4K) == 0u) ? kTile4K : kTileK;
                g0_S_tile = g0_tile_step;
                ng_total = (end_p + g0_tile_step - 1u) / g0_tile_step;
                n_unm_total = rq.pos0 / g0_tile_step;
                g0_nt = std::min<uint32_t>(kFullGrp, ng_total);
                g0_is_end = (g0_nt == ng_total);
                for (uint32_t k = 0; k < g0_nt; ++k) {
                    if (k < n_unm_total) g0_unm_mask |= (1u << k);
                }
            }

            const uint64_t fkey = (1ull << 63) | (uint64_t(cap) << 36) | (uint64_t(g0_S_tile) << 20) |
                                  (uint64_t(g0_nt) << 12) | (uint64_t(g0_unm_mask) << 4) |
                                  (g0_use_wrp ? 4ull : 0ull) | (g0_is_end ? 2ull : 0ull) |
                                  (g0_tile_step == kTile4K ? 1ull : 0ull);
            auto& fentry = batch_slot_fused_[ts_idx][L][b];
            if (!fentry.plan || fentry.key != fkey) {
                fentry.plan.reset();
                maybe_evict_prefills(2048u, 120ull << 20);
                maybe_evict_prefills(0u, 150ull << 20);
                fentry.plan = build_batch_slot_fused_plan(Ts, L, b, cap, g0_S_tile, g0_nt, g0_is_end,
                                                          g0_use_wrp, g0_unm_mask, g0_tile_step, vc_slot);
                fentry.key = fkey;
            }
            DirectPlan* fp = fentry.plan.get();
            fp->patch_addr(8, rq.k_caches[L]);
            fp->patch_addr(9, rq.v_caches[L]);
            if (vc_slot >= 0) fp->patch_addr(10, rq.vc_q_dst ? rq.vc_q_dst : vc_q_buf_.address());
            for (uint32_t k = 0; k < g0_nt; ++k) {
                const uint64_t off = uint64_t(k) * g0_tile_step * 128ull * eb;
                const uint64_t k0 = rq.k_caches[L] + off;
                const uint64_t v0 = rq.v_caches[L] + off;
                fp->patch_addr(100 + int(k) * 4 + 0, k0);
                fp->patch_addr(100 + int(k) * 4 + 1, k0 + kv_head_bytes);
                fp->patch_addr(100 + int(k) * 4 + 2, v0);
                fp->patch_addr(100 + int(k) * 4 + 3, v0 + kv_head_bytes);
            }
            chain.push_back(fp);

            // Overflow groups (ONLY on global layers with context > 32K)
            if (!g0_is_end) {
                for (uint32_t tb = kFullGrp; tb < ng_total; tb += kFullGrp) {
                    const uint32_t nt = std::min<uint32_t>(kFullGrp, ng_total - tb);
                    const bool is_end = (tb + nt == ng_total);
                    uint32_t unm_mask = 0u;
                    for (uint32_t k = 0; k < nt; ++k) {
                        if (tb + k < n_unm_total) unm_mask |= (1u << k);
                    }
                    const uint64_t akey = (uint64_t(Ts) << 44) | (uint64_t(g0_tile_step) << 28) |
                                          (uint64_t(nt) << 20) | (uint64_t(unm_mask) << 8) |
                                          4ull | (is_end ? 2ull : 0ull) | (g0_tile_step == kTile4K ? 1ull : 0ull);
                    DirectPlan* ap = acquire_pool(batch_attn_pool_[akey], 16u, [&]() {
                        return build_batch_attn_plan(Ts, g0_tile_step, nt, true, is_end, false,
                                                     false, unm_mask, g0_tile_step);
                    });
                    ap->patch_addr(1, pos_b);
                    if (is_end) {
                        ap->patch_addr(3, g_b);
                        ap->patch_addr(4, of_b);
                        ap->patch_addr(5, os_b);
                    }
                    for (uint32_t k = 0; k < nt; ++k) {
                        const uint32_t k_base = (tb + k) * g0_tile_step;
                        const uint64_t off = uint64_t(k_base) * 128ull * eb;
                        const uint64_t k0 = rq.k_caches[L] + off;
                        const uint64_t v0 = rq.v_caches[L] + off;
                        ap->patch_addr(10 + int(k) * 4 + 0, k0);
                        ap->patch_addr(10 + int(k) * 4 + 1, k0 + kv_head_bytes);
                        ap->patch_addr(10 + int(k) * 4 + 2, v0);
                        ap->patch_addr(10 + int(k) * 4 + 3, v0 + kv_head_bytes);
                        ap->patch_srf(100 + int(k), k_base);
                    }
                    ap->patch_srf(200, cap);
                    chain.push_back(ap);
                }
            }
        }

        // 3. Shared batched FFN across all Tb rows (+ contiguous DFlash2 taps store on the 5 tap layers!)
        int tap_idx = -1;
        for (int k = 0; k < 5; ++k) {
            if (mv_.tap_layers[size_t(k)] == int(L)) { tap_idx = k; break; }
        }
        if (tap_idx >= 0) {
            const bool is_final = (L + 1u == nL);
            const uint32_t f2 = (use_fp8_proj_ ? 1u : 0u) |
                                (taps_dst ? ((1u << 1) | (uint32_t(tap_idx & 7) << 8)) : 0u) |
                                (is_final ? 0u : (1u << 2)) |
                                (is_final ? (use_f8_lm ? (1u << 4) : (1u << 3))
                                          : (use_fp8_proj_ ? (1u << 4) : (1u << 3)));
            cb.ffn[L]->patch_addr(1, taps_dst ? taps_dst : dummy_taps_.address());
            cb.ffn[L]->patch_srf(2, f2);
        }
        chain.push_back(cb.ffn[L].get());
    }

    // 4. Per-slot LM heads: chain all Argmax + Topk slots first (fast!), then run any Logits slots sequentially.
    bool any_argmax = false;
    bool any_topk = false;
    bool any_logits = false;
    for (uint32_t b = 0; b < B; ++b) {
        if (reqs[b].lm_mode == BatchLmMode::Argmax) {
            chain.push_back(cb.lm_argmax[b].get());
            any_argmax = true;
        } else if (reqs[b].lm_mode == BatchLmMode::Topk) {
            chain.push_back(cb.lm_topk[b].get());
            any_topk = true;
        } else {
            any_logits = true;
        }
    }

    if (any_argmax && !any_topk && !any_logits) {
        std::array<int32_t, 8 * 64> am_local{};
        rt_->run_chain_io(chain, h2d_sent ? nullptr : h2d_pack_.data(),
                          h2d_sent ? 0 : ctrl_pack_.address(), h2d_sent ? 0 : pack_bytes,
                          out_argmax_.address(), am_local.data(), size_t(B) * 256ull);
        for (uint32_t b = 0; b < B; ++b) {
            if (reqs[b].argmax_out) {
                for (uint32_t i = 0; i < Ts; ++i) reqs[b].argmax_out[i] = am_local[size_t(b) * 64u + i];
            }
        }
    } else {
        flush_chain();
        if (any_argmax) {
            std::array<int32_t, 8 * 64> am_local{};
            rt_->pdma_d2h_sync(out_argmax_.address(), am_local.data(), uint64_t(B) * 256ull);
            for (uint32_t b = 0; b < B; ++b) {
                if (reqs[b].lm_mode == BatchLmMode::Argmax && reqs[b].argmax_out) {
                    for (uint32_t i = 0; i < Ts; ++i) reqs[b].argmax_out[i] = am_local[size_t(b) * 64u + i];
                }
            }
        }
        if (any_topk) {
            constexpr size_t kC = 768u;
            constexpr size_t kM = 3u * 64u;
            tk_pv_host_.resize(size_t(Ts) * kC);
            tk_pi_host_.resize(size_t(Ts) * kC);
            tk_pm_host_.resize(size_t(Ts) * kM);
            for (uint32_t b = 0; b < B; ++b) {
                if (reqs[b].lm_mode != BatchLmMode::Topk || !reqs[b].topk_out) continue;
                const uint64_t pv_b = part_val_.address()  + uint64_t(b) * Ts * 24ull * 64ull * 4ull;
                const uint64_t pi_b = part_idx_.address()  + uint64_t(b) * Ts * 24ull * 64ull * 4ull;
                const uint64_t pm_b = part_meta_.address() + uint64_t(b) * Ts * 6ull * 64ull * 4ull;
                rt_->pdma_d2h_sync(pv_b, tk_pv_host_.data(), uint64_t(Ts) * kC * 4ull);
                rt_->pdma_d2h_sync(pi_b, tk_pi_host_.data(), uint64_t(Ts) * kC * 4ull);
                rt_->pdma_d2h_sync(pm_b, tk_pm_host_.data(), uint64_t(Ts) * kM * 4ull);
                for (uint32_t t = 0; t < Ts; ++t) {
                    std::memcpy(reqs[b].topk_out[t].val, tk_pv_host_.data() + size_t(t) * kC, kC * 4ull);
                    std::memcpy(reqs[b].topk_out[t].idx, tk_pi_host_.data() + size_t(t) * kC, kC * 4ull);
                    const float* pm = tk_pm_host_.data() + size_t(t) * kM;
                    reqs[b].topk_out[t].max_bound = std::max({pm[0], pm[64], pm[128]});
                    reqs[b].topk_out[t].row_xsc = pm[2];
                }
            }
        }
        if (any_logits) {
            for (uint32_t b = 0; b < B; ++b) {
                if (reqs[b].lm_mode != BatchLmMode::Logits || !reqs[b].logits_out) continue;
                DirectPlan* one[] = {cb.lm_logits[b].get()};
                rt_->run_chain_io(one, nullptr, 0, 0, 0, nullptr, 0);
                rt_->pdma_d2h_sync(logits_buf_.address(), reqs[b].logits_out, uint64_t(Ts) * V * 4ull);
            }
        }
    }

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace g2e
