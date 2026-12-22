// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B-assistant (DFlash2-b16) Direct-SCAL Speculative Drafter.
#include "g2e/muse15_dflash2.hpp"
#include "g2e/muse15_mme_templates.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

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
        if (next_sob >= 120) throw std::logic_error("muse15_dflash2: SOB overflow");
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

struct DF2BatchedD2H {
    const Stream& stream;
    HostBuffer& stage;
    struct Pending { uint64_t stage_off; uint8_t* dst; uint64_t bytes; };
    std::vector<Pending> ops;
    uint64_t used = 0;

    void flush() {
        if (ops.empty()) return;
        stream.synchronize();
        const uint8_t* base = stage.as<uint8_t>();
        for (const auto& op : ops) {
            std::memcpy(op.dst, base + op.stage_off, size_t(op.bytes));
        }
        ops.clear();
        used = 0;
    }

    void copy(const DeviceBuffer& src, uint64_t src_off, uint64_t bytes, uint8_t* dst) {
        while (bytes > 0) {
            const uint64_t avail = stage.size() - used;
            if (avail == 0) {
                flush();
                continue;
            }
            const uint64_t n = std::min(bytes, avail);
            stream.download(src, src_off, stage, used, n);
            ops.push_back({used, dst, n});
            used += n;
            src_off += n;
            dst += n;
            bytes -= n;
        }
    }
};

struct DF2BatchedH2D {
    const Stream& stream;
    HostBuffer& stage;
    uint64_t used = 0;

    void flush() {
        if (used == 0) return;
        stream.synchronize();
        used = 0;
    }

    void copy(const uint8_t* src, const DeviceBuffer& dst, uint64_t dst_off, uint64_t bytes) {
        uint8_t* base = stage.as<uint8_t>();
        while (bytes > 0) {
            const uint64_t avail = stage.size() - used;
            if (avail == 0) {
                flush();
                continue;
            }
            const uint64_t n = std::min(bytes, avail);
            std::memcpy(base + used, src, size_t(n));
            stream.upload(stage, used, dst, dst_off, n);
            used += n;
            src += n;
            dst_off += n;
            bytes -= n;
        }
    }
};

}  // namespace

Muse15DF2Config Muse15DF2Config::from_pack(const WeightPack& pack, bool one_based_taps) {
    const auto j = nlohmann::json::parse(pack.header_json());
    Muse15DF2Config c;
    c.layers           = j.value("layers", 5u);
    c.hidden           = j.value("hidden", 6656u);
    c.intermediate     = j.value("intermediate", 19968u);
    c.heads            = j.value("heads", 32u);
    c.kv_heads         = j.value("kv_heads", 8u);
    c.head_dim         = j.value("head_dim", 128u);
    c.vocab            = j.value("vocab", 202048u);
    c.sliding_window   = j.value("sliding_window", 2048u);
    c.block_size       = j.value("block_size", 16u);
    c.conv_group_size  = j.value("conv_group_size", 16u);
    c.conv_kernel_size = j.value("conv_kernel_size", 2u);
    c.mask_token_id    = j.value("mask_token_id", 201818);
    c.selector_rank    = j.value("selector_rank", 256u);
    c.selector_top_k   = j.value("selector_top_k", 16u);
    c.eps              = j.value("rms_norm_eps", 1e-5f);
    c.rope_theta       = j.value("rope_theta", 500000.0f);
    c.fp8              = (j.value("quant", std::string("fp8_143_per_row")) == "fp8_143_per_row");
    if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
        for (size_t i = 0; i < 5 && i < j["target_layer_ids"].size(); ++i) {
            int raw = j["target_layer_ids"][i].get<int>();
            c.target_layer_ids[i] = one_based_taps ? (raw - 1) : raw;
        }
    }
    return c;
}

uint64_t Muse15DFlash2::interleave_scale(const std::string& name) {
    const auto& info = w_.at(name);
    const uint64_t N = info.bytes / 4;
    std::vector<float> lin(N);
    HostBuffer hb(dev_, info.bytes);
    stream_.download(w_.arena(), info.offset, hb, 0, info.bytes);
    stream_.synchronize();
    std::memcpy(lin.data(), hb.data(), info.bytes);
    const auto intl = DirectRuntime::interleave_f32_scales(lin);
    std::memcpy(hb.data(), intl.data(), info.bytes);
    DeviceBuffer db(dev_, info.bytes);
    stream_.upload(hb, 0, db, 0, info.bytes);
    stream_.synchronize();
    const uint64_t addr = db.address();
    s_int_bufs_.push_back(std::move(db));
    return addr;
}

const MmeTemplate& Muse15DFlash2::tmpl(const std::string& name) {
    auto it = mme_.find(name);
    if (it != mme_.end()) return it->second;
    return mme_.emplace(name, muse15_load_mme_template(name, mme_dir_)).first->second;
}

Muse15DFlash2::Muse15DFlash2(const Device& dev, const Stream& stream, DirectRuntime& rt,
                             const WeightPack& draft_pack, uint64_t embed_addr, uint64_t lm_head_addr,
                             bool one_based_taps, uint32_t max_slots)
    : dev_(dev), stream_(stream), rt_(rt), w_(draft_pack),
      cfg_(Muse15DF2Config::from_pack(draft_pack, one_based_taps)),
      embed_addr_(embed_addr), lm_head_addr_(lm_head_addr) {
    if (!cfg_.fp8) {
        throw std::runtime_error(
            "muse15_df2: BF16 drafter pack is not supported (requires quant=\"fp8_143_per_row\"); "
            "re-convert with tools/convert_muse15_dflash2.py (FP8 is enabled by default, or pass --fp8)");
    }
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? std::string(td) : std::string(G2E_TPC_OBJ_DIR);
    const char* md = std::getenv("G2E_M15_MME_DIR");
    mme_dir_ = (md && *md) ? std::string(md) : (std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_m15");

    static const char* kKernels[] = {
        "m15_df2_embed_gaudi2",
        "m15_df2_norm_f8s_q8_gaudi2",
        "m15_df2_gconv_q8_gaudi2",
        "m15_df2_ctx_kv_prep_f8s_gaudi2",
        "m15_df2_qkv_prep_f8s_gaudi2",
        "m15_df2_sm_gaudi2",
        "m15_df2_attn_merge_q8_gaudi2",
        "m15_swiglu_q8_gaudi2",
        "m15_df2_top16_part_gaudi2",
        "m15_df2_top16_part_f8s_gaudi2",
        "m15_df2_select_gaudi2",
        "m15_quant_rows_bf16_f8_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[muse15_df2] missing TPC kernel %s/%s.o\n", tpc_dir.c_str(), k);
            return;
        }
    }
    if (!muse15_has_mme_template("df2_qkv_16_f8", mme_dir_) ||
        !muse15_has_mme_template("df2_o_16_f8", mme_dir_) ||
        !muse15_has_mme_template("df2_15_lmhead_bf16", mme_dir_)) {
        std::fprintf(stderr, "[muse15_df2] missing MME templates under %s\n", mme_dir_.c_str());
        return;
    }
    for (const char* k : kKernels) isa_[k] = rt_.load_tpc_elf(tpc_dir + "/" + k + ".o");

    static const char* kOptionalKernels[] = {
        "m15_vc_ctx_kv_raw_gaudi2",
        "m15_vc_blkmean_f8_gaudi2",
        "m15_vc_score_qk_gaudi2",
        "m15_vc_score_sm_gaudi2",
        "m15_vc_topk_sel_gaudi2",
        "m15_vc_gather_rerope_gaudi2",
    };
    for (const char* k : kOptionalKernels) {
        const std::string p = tpc_dir + "/" + k + ".o";
        if (std::filesystem::exists(p)) isa_[k] = rt_.load_tpc_elf(p);
    }
    auto wa = [&](const std::string& nm) { return w_.arena().address() + w_.at(nm).offset; };
    auto load_lin = [&](const std::string& nm) {
        LinView v;
        v.w = wa(nm + ".w");
        v.s_int = interleave_scale(nm + ".s");
        if (!v.w || !v.s_int)
            throw std::runtime_error("muse15_df2: missing FP8 weight or scale address for " + nm);
        return v;
    };

    hidden_norm_ = wa("hidden_norm");
    final_norm_  = wa("norm");
    sel_hproj_   = wa("sel.hproj");
    sel_pred_    = wa("sel.pred");
    sel_succ_    = wa("sel.succ");
    fc_.w        = wa("fc");  // BF16: consumes raw BF16 target taps directly without extra quant pass!
    ctx_kv_      = load_lin("ctx_kv");

    layers_.resize(cfg_.layers);
    const uint64_t kn_bytes = uint64_t(cfg_.layers) * cfg_.head_dim * 2ull;
    k_norms_cat_ = DeviceBuffer(dev_, al256(kn_bytes));
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        auto& lv = layers_[i];
        lv.in_norm   = wa(p + "in_norm");
        lv.post_norm = wa(p + "post_norm");
        lv.aconv_bk  = wa(p + "aconv_bk");
        lv.aconv_kp  = wa(p + "aconv_kp");
        lv.mconv_bk  = wa(p + "mconv_bk");
        lv.mconv_kp  = wa(p + "mconv_kp");
        lv.q_norm    = wa(p + "q_norm");
        lv.k_norm    = wa(p + "k_norm");
        lv.qkv       = load_lin(p + "qkv");
        lv.o         = load_lin(p + "o");
        lv.gu        = load_lin(p + "gu");
        lv.dn        = load_lin(p + "dn");
        const auto& kni = w_.at(p + "k_norm");
        stream_.copy(w_.arena(), kni.offset, k_norms_cat_, uint64_t(i) * cfg_.head_dim * 2ull, kni.bytes);
    }
    stream_.synchronize();

    const uint64_t H = cfg_.hidden;         // 6656
    const uint64_t F = cfg_.intermediate;   // 19968
    const uint64_t Q = cfg_.heads * cfg_.head_dim;       // 4096
    const uint64_t KV = cfg_.kv_heads;                   // 8
    const uint64_t B = cfg_.block_size;                  // 16
    const uint64_t S = B - 1u;                           // 15
    const uint64_t NG = H / cfg_.conv_group_size;        // 416
    const uint64_t R = 4u * B;                           // 64

    blk_ids_off_ = 0;
    anchor_off_  = 256;
    ctx_len_off_ = 512;
    cs_blk_off_  = 768;
    const uint64_t ctrl_bytes = cs_blk_off_ + al256(B * 4 * 64 * 4);
    ctrl_pack_    = DeviceBuffer(dev_, ctrl_bytes);
    h2d_pack_.assign(size_t(ctrl_bytes), 0);
    out_cands_off_ = 0;
    out_edge_off_  = 1024;
    out_toks_off_  = 2048;
    out_pack_     = DeviceBuffer(dev_, 2304);
    d2h_pack_.assign(2304, 0);
    h_buf_        = DeviceBuffer(dev_, al256(B * H * 2));
    xn_bf16_      = DeviceBuffer(dev_, al256(B * H * 2));
    xn_f8_        = DeviceBuffer(dev_, al256(B * H));
    xn_sc_        = DeviceBuffer(dev_, al256(B * 64 * 4));
    raw_buf_      = DeviceBuffer(dev_, al256(B * std::max<uint64_t>(2 * F, 6144) * 2));
    coeff_buf_    = DeviceBuffer(dev_, al256(B * 4 * NG * 2));
    q_buf_        = DeviceBuffer(dev_, al256(KV * R * 128 * 2));
    k_blk_        = DeviceBuffer(dev_, al256(KV * B * 128 * 2));
    v_blk_        = DeviceBuffer(dev_, al256(KV * B * 128 * 2));
    sc_ctx_       = DeviceBuffer(dev_, al256(KV * R * 2048 * 2));
    pr_ctx_       = DeviceBuffer(dev_, al256(KV * R * 2048 * 2));
    o_ctx_        = DeviceBuffer(dev_, al256(KV * R * 128 * 2));
    o_blk_        = DeviceBuffer(dev_, al256(KV * R * 128 * 2));
    ao_f8_        = DeviceBuffer(dev_, al256(B * Q));
    ao_sc_        = DeviceBuffer(dev_, al256(B * 64 * 4));
    y_bf16_       = DeviceBuffer(dev_, al256(B * F * 2));
    cmax_buf_     = DeviceBuffer(dev_, al256(B * 24 * 64 * 4));
    y_f8_         = DeviceBuffer(dev_, al256(B * F));
    y_sc_         = DeviceBuffer(dev_, al256(B * 64 * 4));
    h_proj_       = DeviceBuffer(dev_, al256(S * cfg_.selector_rank * 2));
    logits_       = DeviceBuffer(dev_, al256(S * cfg_.vocab * 4));
    part_val_     = DeviceBuffer(dev_, al256(S * 3 * 16 * 4));
    part_idx_     = DeviceBuffer(dev_, al256(S * 3 * 16 * 4));
    t16_scr_      = DeviceBuffer(dev_, al256(S * 3 * 64 * 4));

    // Zero all one-time scratch/control buffers at allocation so recycled HBM (which can hold NaN/Inf bit patterns
    // from a previous engine) can never poison masked MME products or unused lanes of any kernel.
    auto zero_alloc = [&](const DeviceBuffer& b) {
        if (b.size()) stream_.zero(b, 0, b.size());
    };
    for (const DeviceBuffer* b : {&ctrl_pack_, &out_pack_, &h_buf_, &xn_bf16_, &xn_f8_, &xn_sc_, &raw_buf_,
                                  &coeff_buf_, &q_buf_, &k_blk_, &v_blk_, &sc_ctx_, &pr_ctx_, &o_ctx_, &o_blk_,
                                  &ao_f8_, &ao_sc_, &y_bf16_, &cmax_buf_, &y_f8_, &y_sc_, &h_proj_, &logits_,
                                  &part_val_, &part_idx_, &t16_scr_}) {
        zero_alloc(*b);
    }
    stream_.synchronize();

    const bool want_f8_lm = !(std::getenv("G2E_M15_DF2_BF16_LM") && std::atoi(std::getenv("G2E_M15_DF2_BF16_LM")) != 0);
    if (want_f8_lm && (cfg_.vocab % 64u == 0) && (cfg_.hidden % 256u == 0) && (cfg_.hidden / 128u <= 52u) &&
        muse15_has_mme_template("df2_15_lmhead_f8", mme_dir_)) {
        const auto qt0 = std::chrono::steady_clock::now();
        lm_f8_q_ = DeviceBuffer(dev_, uint64_t(cfg_.vocab) * cfg_.hidden);
        lm_f8_s_ = DeviceBuffer(dev_, uint64_t(cfg_.vocab) * 4ull);
        DirectPlan qp(rt_);
        DirectTpcTensor qts[] = {
            dt(lm_head_addr_,      DType::BF16, {cfg_.hidden, cfg_.vocab}),
            dt(lm_f8_q_.address(), DType::F8,   {cfg_.hidden, cfg_.vocab}),
            dt(lm_f8_s_.address(), DType::F32,  {cfg_.vocab}),
        };
        qp.add_tpc_grid(isa_.at("m15_quant_rows_bf16_f8_gaudi2"), qts, {},
                        {cfg_.vocab / 64u, 1, 1, 1, 1}, 0, 24u, -1, 0, -1, 0x2);
        qp.prepare();
        DirectPlan* qchain[] = {&qp};
        rt_.run_chain_io(qchain, nullptr, 0, 0, 0, nullptr, 0);
        use_f8_lm_ = true;
        const double qms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qt0).count();
        std::fprintf(stderr, "[muse15_df2] quantized lm_head to fp8_143 (%.2f GiB) in %.1f ms\n",
                     double(lm_f8_q_.size()) / double(1ull << 30), qms);
    }

    ensure_ingest_scratch(64u);
    slots_.reserve(std::max(1u, max_slots));
    for (uint32_t i = 0; i < std::max(1u, max_slots); ++i) add_slot();
    ready_ = true;
}

Muse15DFlash2::~Muse15DFlash2() = default;

uint32_t Muse15DFlash2::add_slot() {
    const uint64_t ring_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * cfg_.sliding_window * cfg_.head_dim * 2ull;
    SlotState s;
    s.ctx_k_ring = DeviceBuffer(dev_, ring_bytes);
    s.ctx_v_ring = DeviceBuffer(dev_, ring_bytes);
    if (vc_enabled_) {
        const uint64_t raw_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * vc_cap_ * cfg_.head_dim * 2ull;
        const uint64_t km_bytes  = 3ull * 2ull * vc_max_blks_ * cfg_.head_dim * 2ull;
        const uint64_t q_bytes   = al256(3ull * 2ull * 256ull * 128ull);
        s.ctx_k_raw = DeviceBuffer(dev_, raw_bytes);
        s.ctx_v_raw = DeviceBuffer(dev_, raw_bytes);
        s.ctx_k_vc = DeviceBuffer(dev_, ring_bytes);
        s.ctx_v_vc = DeviceBuffer(dev_, ring_bytes);
        s.vc_km_buf = DeviceBuffer(dev_, km_bytes);
        s.vc_q_buf = DeviceBuffer(dev_, q_bytes);
        s.vc_k_addrs = vc_k_addrs_;
        s.vc_global_cap = vc_global_cap_;
        s.vc_km_done_blks = 0;
    }
    for (const DeviceBuffer* b : {&s.ctx_k_ring, &s.ctx_v_ring, &s.ctx_k_vc, &s.ctx_v_vc, &s.vc_km_buf,
                                  &s.vc_q_buf, &s.ctx_k_raw, &s.ctx_v_raw}) {
        if (b->size()) stream_.zero(*b, 0, b->size());
    }
    stream_.synchronize();
    s.ctx_pos = 0;
    s.swa_valid_lo = 0;
    s.swa_valid_hi = 0;
    s.vc_fallback_active = false;
    slots_.push_back(std::move(s));
    return uint32_t(slots_.size() - 1);
}

void Muse15DFlash2::select_slot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    active_slot_ = slot;
}

void Muse15DFlash2::reset_slot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    auto& s = slots_[slot];
    s.ctx_pos = 0;
    s.vc_km_done_blks = 0;
    s.swa_valid_lo = 0;
    s.swa_valid_hi = 0;
    s.vc_fallback_active = false;
}

void Muse15DFlash2::rollback_slot(uint32_t slot, uint32_t pos) {
    if (slot >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    auto& s = slots_[slot];
    s.vc_fallback_active = vc_enabled_ && (pos > vc_cap_);
    if (pos == 0u) {
        s.ctx_pos = 0u;
        s.vc_km_done_blks = 0u;
        s.swa_valid_lo = 0u;
        s.swa_valid_hi = 0u;
        return;
    }
    if (!vc_enabled_ && pos != s.ctx_pos) {
        throw std::runtime_error("muse15_df2: rollback_slot requires VeriCompact linear KV");
    }
    if (pos < s.ctx_pos) {
        s.ctx_pos = pos;
        if (vc_blk_sz_ > 0u) {
            s.vc_km_done_blks = std::min<uint32_t>(s.vc_km_done_blks, pos / vc_blk_sz_);
        }
    }
    s.swa_valid_hi = std::min<uint32_t>(s.swa_valid_hi, pos);
    if (s.swa_valid_lo > s.swa_valid_hi) s.swa_valid_lo = s.swa_valid_hi;
}

uint64_t Muse15DFlash2::vc_raw_row_bytes() const {
    if (!vc_enabled_) return 0ull;
    return uint64_t(cfg_.layers) * uint64_t(cfg_.kv_heads) * 2ull * uint64_t(cfg_.head_dim) * 2ull;
}

uint64_t Muse15DFlash2::ring_row_bytes() const {
    return uint64_t(cfg_.layers) * uint64_t(cfg_.kv_heads) * 2ull * uint64_t(cfg_.head_dim) * 2ull;
}

void Muse15DFlash2::save_vc_raw_host(uint32_t slot_id, uint32_t start_row, uint32_t num_rows,
                                     uint8_t* dst, HostBuffer& stage) const {
    if (!vc_enabled_ || num_rows == 0) return;
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    if (uint64_t(start_row) + uint64_t(num_rows) > vc_cap_)
        throw std::out_of_range("muse15_df2: save_vc_raw_host exceeds vc_cap");
    const auto& s = slots_[slot_id];
    const uint64_t row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t cp = uint64_t(num_rows) * row_b;
    const uint64_t stride_lh = uint64_t(vc_cap_) * row_b;
    DF2BatchedD2H batch{stream_, stage, {}, 0};
    uint64_t off = 0;
    const uint32_t n_lh = cfg_.layers * cfg_.kv_heads;
    for (uint32_t lh = 0; lh < n_lh; ++lh) {
        const uint64_t base = uint64_t(lh) * stride_lh + uint64_t(start_row) * row_b;
        batch.copy(s.ctx_k_raw, base, cp, dst + off);
        off += cp;
        batch.copy(s.ctx_v_raw, base, cp, dst + off);
        off += cp;
    }
    batch.flush();
}

void Muse15DFlash2::load_vc_raw_host(uint32_t slot_id, uint32_t start_row, uint32_t num_rows,
                                     const uint8_t* src, HostBuffer& stage, uint32_t src_stride_rows) {
    if (!vc_enabled_ || num_rows == 0) return;
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    if (uint64_t(start_row) + uint64_t(num_rows) > vc_cap_)
        throw std::out_of_range("muse15_df2: load_vc_raw_host exceeds vc_cap");
    auto& s = slots_[slot_id];
    const uint64_t row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t cp = uint64_t(num_rows) * row_b;
    const uint64_t plane_stride = uint64_t(src_stride_rows ? src_stride_rows : num_rows) * row_b;
    const uint64_t stride_lh = uint64_t(vc_cap_) * row_b;
    DF2BatchedH2D batch{stream_, stage, 0};
    uint64_t off = 0;
    const uint32_t n_lh = cfg_.layers * cfg_.kv_heads;
    for (uint32_t lh = 0; lh < n_lh; ++lh) {
        const uint64_t base = uint64_t(lh) * stride_lh + uint64_t(start_row) * row_b;
        batch.copy(src + off, s.ctx_k_raw, base, cp);
        off += plane_stride;
        batch.copy(src + off, s.ctx_v_raw, base, cp);
        off += plane_stride;
    }
    batch.flush();
}

void Muse15DFlash2::save_ring_host(uint32_t slot_id, uint32_t rows, uint8_t* dst, HostBuffer& stage) const {
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    rows = std::min(rows, cfg_.sliding_window);
    if (rows == 0) return;
    const auto& s = slots_[slot_id];
    const uint64_t row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t cp = uint64_t(rows) * row_b;
    const uint64_t stride_lh = uint64_t(cfg_.sliding_window) * row_b;
    DF2BatchedD2H batch{stream_, stage, {}, 0};
    uint64_t off = 0;
    const uint32_t n_lh = cfg_.layers * cfg_.kv_heads;
    for (uint32_t lh = 0; lh < n_lh; ++lh) {
        const uint64_t base = uint64_t(lh) * stride_lh;
        batch.copy(s.ctx_k_ring, base, cp, dst + off);
        off += cp;
        batch.copy(s.ctx_v_ring, base, cp, dst + off);
        off += cp;
    }
    batch.flush();
}

void Muse15DFlash2::load_ring_host(uint32_t slot_id, uint32_t rows, const uint8_t* src, HostBuffer& stage) {
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    rows = std::min(rows, cfg_.sliding_window);
    if (rows == 0) return;
    auto& s = slots_[slot_id];
    const uint64_t row_b = uint64_t(cfg_.head_dim) * 2ull;
    const uint64_t cp = uint64_t(rows) * row_b;
    const uint64_t stride_lh = uint64_t(cfg_.sliding_window) * row_b;
    DF2BatchedH2D batch{stream_, stage, 0};
    uint64_t off = 0;
    const uint32_t n_lh = cfg_.layers * cfg_.kv_heads;
    for (uint32_t lh = 0; lh < n_lh; ++lh) {
        const uint64_t base = uint64_t(lh) * stride_lh;
        batch.copy(src + off, s.ctx_k_ring, base, cp);
        off += cp;
        batch.copy(src + off, s.ctx_v_ring, base, cp);
        off += cp;
    }
    batch.flush();
}

void Muse15DFlash2::set_restored_state(uint32_t slot_id, uint32_t ctx_pos, uint32_t swa_lo,
                                       uint32_t swa_hi, bool vc_fallback) {
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    auto& s = slots_[slot_id];
    s.ctx_pos = ctx_pos;
    s.vc_km_done_blks = 0u;
    s.swa_valid_lo = swa_lo;
    s.swa_valid_hi = swa_hi;
    s.vc_fallback_active = vc_fallback;
}

void Muse15DFlash2::set_slot_vc_kv_ptrs(uint32_t slot_id, std::span<const uint64_t> global_k_addrs, uint32_t global_cap) {
    if (slot_id >= slots_.size()) throw std::out_of_range("muse15_df2: bad slot");
    auto& s = slots_[slot_id];
    s.vc_global_cap = global_cap;
    for (size_t i = 0; i < 3; ++i) {
        const uint32_t L = uint32_t(vc_layers_[i]);
        if (L < global_k_addrs.size()) s.vc_k_addrs[i] = global_k_addrs[L];
    }
    if (slot_id == active_slot_) {
        vc_global_cap_ = global_cap;
        vc_k_addrs_ = s.vc_k_addrs;
    }
}

void Muse15DFlash2::set_vc_kv_ptrs(std::span<const uint64_t> global_k_addrs, uint32_t global_cap) {
    vc_global_cap_ = global_cap;
    for (size_t i = 0; i < 3; ++i) {
        const uint32_t L = uint32_t(vc_layers_[i]);
        if (L < global_k_addrs.size()) vc_k_addrs_[i] = global_k_addrs[L];
    }
    if (!slots_.empty() && active_slot_ < slots_.size()) {
        slots_[active_slot_].vc_global_cap = global_cap;
        slots_[active_slot_].vc_k_addrs = vc_k_addrs_;
    }
}

uint64_t Muse15DFlash2::slot_vc_q_addr(uint32_t slot_id) const {
    if (slot_id < slots_.size() && slots_[slot_id].vc_q_buf.size()) {
        return slots_[slot_id].vc_q_buf.address();
    }
    return vc_q_addr_;
}

void Muse15DFlash2::enable_vericompact(uint32_t max_ctx_cap, std::span<const uint64_t> global_k_addrs,
                                       uint32_t global_cap, uint64_t vc_q_addr, std::array<int, 3> vc_layers) {
    static const char* kReq[] = {
        "m15_vc_ctx_kv_raw_gaudi2", "m15_vc_blkmean_f8_gaudi2", "m15_vc_score_qk_gaudi2",
        "m15_vc_score_sm_gaudi2", "m15_vc_topk_sel_gaudi2", "m15_vc_gather_rerope_gaudi2",
    };
    for (const char* k : kReq) {
        if (!isa_.count(k)) {
            std::fprintf(stderr, "[muse15_df2] VeriCompact disabled: missing kernel %s\n", k);
            return;
        }
    }
    const auto env_u32 = [](const char* k, uint32_t def) {
        const char* v = std::getenv(k);
        return v ? uint32_t(std::atoi(v)) : def;
    };
    vc_blk_sz_ = 32u;
    vc_sink_   = (env_u32("G2E_M15_VC_SINK", 64u) / 32u) * 32u;
    vc_dist_   = (env_u32("G2E_M15_VC_DIST", 1024u) / 32u) * 32u;
    if (vc_dist_ == 0u || vc_dist_ > 62u * 32u) vc_dist_ = 1024u;
    if (vc_sink_ + vc_dist_ >= 2048u) vc_sink_ = 64u;
    vc_local_  = 2048u - vc_sink_ - vc_dist_;
    vc_cap_    = std::min<uint32_t>(std::max<uint32_t>(max_ctx_cap, 4096u), 262144u);
    vc_max_blks_ = ((vc_cap_ / vc_blk_sz_) + 63u) & ~63u;
    vc_q_addr_ = vc_q_addr;
    vc_layers_ = vc_layers;
    set_vc_kv_ptrs(global_k_addrs, global_cap);

    const uint64_t raw_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * vc_cap_ * cfg_.head_dim * 2ull;
    const uint64_t km_bytes  = 3ull * 2ull * vc_max_blks_ * cfg_.head_dim * 2ull;
    const uint64_t q_bytes   = al256(3ull * 2ull * 256ull * 128ull);
    const uint64_t ring_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * cfg_.sliding_window * cfg_.head_dim * 2ull;
    for (auto& s : slots_) {
        s.ctx_k_raw = DeviceBuffer(dev_, raw_bytes);
        s.ctx_v_raw = DeviceBuffer(dev_, raw_bytes);
        s.ctx_k_vc = DeviceBuffer(dev_, ring_bytes);
        s.ctx_v_vc = DeviceBuffer(dev_, ring_bytes);
        s.vc_km_buf = DeviceBuffer(dev_, km_bytes);
        s.vc_q_buf = DeviceBuffer(dev_, q_bytes);
        s.vc_k_addrs = vc_k_addrs_;
        s.vc_global_cap = vc_global_cap_;
        s.vc_km_done_blks = 0;
        s.vc_fallback_active = false;
        for (const DeviceBuffer* b : {&s.ctx_k_raw, &s.ctx_v_raw, &s.ctx_k_vc, &s.ctx_v_vc, &s.vc_km_buf, &s.vc_q_buf}) {
            if (b->size()) stream_.zero(*b, 0, b->size());
        }
    }

    const uint64_t cs_bytes = al256(2048ull * 4ull * 64ull * 4ull);
    vc_cs_compact_ = DeviceBuffer(dev_, cs_bytes);
    std::vector<float> cs_h(2048ull * 256ull, 0.0f);
    fill_rope_128(0u, 2048u, cs_h.data());
    rt_.pdma_h2d_sync(cs_h.data(), vc_cs_compact_.address(), cs_h.size() * 4ull);
    vc_cs_repair_ = DeviceBuffer(dev_, cs_bytes);
    vc_cs_repair_host_.assign(2048ull * 256ull, 0.0f);

    vc_sel_id_  = DeviceBuffer(dev_, al256(2048ull * 4ull));
    vc_sel_pos_ = DeviceBuffer(dev_, al256(2048ull * 4ull));
    vc_sel_host_.resize(2048u);
    for (uint32_t i = 0; i < 2048u; ++i) vc_sel_host_[i] = int32_t(i);
    rt_.pdma_h2d_sync(vc_sel_host_.data(), vc_sel_id_.address(), 2048ull * 4ull);

    vc_sc_buf_ = DeviceBuffer(dev_, al256(uint64_t(vc_max_blks_) * 16ull * 2ull * 3ull * 4ull));
    vc_pr_buf_ = DeviceBuffer(dev_, al256(uint64_t(vc_max_blks_) * 16ull * 2ull * 3ull * 4ull));
    vc_scr_    = DeviceBuffer(dev_, 256ull);
    for (const DeviceBuffer* b : {&vc_cs_repair_, &vc_sel_pos_, &vc_sc_buf_, &vc_pr_buf_, &vc_scr_}) {
        if (b->size()) stream_.zero(*b, 0, b->size());
    }
    stream_.synchronize();

    ingest_cache_.clear();
    draft_cache_.clear();
    vc_sel_cache_.clear();
    vc_id_gather_cache_.clear();
    vc_repair_cache_.clear();
    vc_gather_calls_ = 0;
    vc_bypass_calls_ = 0;
    vc_ceiling_notice_logged_ = false;
    vc_enabled_ = true;
    std::fprintf(stderr,
                 "[muse15_df2] VeriCompact enabled (cap=%u, M=2048: sink=%u dist=%u local=%u, b=32, layers=[%d,%d,%d], kv=%.2f GiB)\n",
                 vc_cap_, vc_sink_, vc_dist_, vc_local_, vc_layers_[0], vc_layers_[1], vc_layers_[2],
                 double(slots_.size() * (raw_bytes * 2ull + ring_bytes * 2ull + km_bytes) + cs_bytes) / double(1ull << 30));
}

void Muse15DFlash2::vc_update_blkmeans(SlotState& slot, uint32_t end_blk) {
    if (end_blk <= slot.vc_km_done_blks) return;
    const uint32_t blk_beg = slot.vc_km_done_blks;
    const uint32_t n_new = end_blk - blk_beg;
    const uint32_t gcap = slot.vc_global_cap ? slot.vc_global_cap : vc_global_cap_;
    DirectPlan p(rt_);
    PB b(p);
    for (uint32_t si = 0; si < 3; ++si) {
        const uint64_t k_addr = slot.vc_k_addrs[si] ? slot.vc_k_addrs[si] : vc_k_addrs_[si];
        DirectTpcTensor ts[] = {
            dt(k_addr,                  DType::F8,   {128, gcap, 2}),
            dt(slot.vc_km_buf.address(),DType::BF16, {128, vc_max_blks_, 2, 3}),
        };
        uint32_t srfs[] = {blk_beg, si};
        b.tpc(isa_.at("m15_vc_blkmean_f8_gaudi2"), ts, srfs, {n_new, 2u, 1, 1, 1}, 0,
              std::min<uint32_t>(n_new, 24u), -1, -1);
    }
    p.prepare();
    DirectPlan* chain[] = {&p};
    rt_.run_chain_io(chain, nullptr, 0, 0, 0, nullptr, 0);
    slot.vc_km_done_blks = end_blk;
}

DirectPlan& Muse15DFlash2::vc_get_select_plan(uint32_t slot_id, uint32_t nc_bkt) {
    auto& slot = slots_[slot_id];
    const uint64_t q_addr = slot_vc_q_addr(slot_id);
    const uint64_t key = uint64_t(nc_bkt);
    auto it = vc_sel_cache_.find(key);
    if (it != vc_sel_cache_.end()) {
        it->second->patch_addr(1, q_addr);
        it->second->patch_addr(2, slot.vc_km_buf.address());
        it->second->patch_addr(3, slot.ctx_k_raw.address());
        it->second->patch_addr(4, slot.ctx_v_raw.address());
        it->second->patch_addr(5, slot.ctx_k_vc.address());
        it->second->patch_addr(6, slot.ctx_v_vc.address());
        return *it->second;
    }

    auto plan = std::make_unique<DirectPlan>(rt_);
    PB b(*plan);
    const int s_qk = b.sob(), s_sm = b.sob(), s_tk = b.sob();

    DirectTpcTensor qkts[] = {
        dt(q_addr,                  DType::F8,   {128, 256, 2, 3}),
        dt(slot.vc_km_buf.address(),DType::BF16, {128, vc_max_blks_, 2, 3}),
        dt(vc_sc_buf_.address(),    DType::F32,  {vc_max_blks_, 16, 2, 3}),
    };
    const int qk_ttags[3] = {1, 2, -1};
    uint32_t qks[] = {0u, vc_sink_ / vc_blk_sz_, vc_dist_ / vc_blk_sz_, f32_bits(1.0f / 512.0f)};
    const int qk_stags[4] = {10, 11, 12, -1};
    b.tpc(isa_.at("m15_vc_score_qk_gaudi2"), qkts, qks, {nc_bkt, 6u, 1, 1, 1}, 0,
          std::min<uint32_t>(nc_bkt, 24u), -1, s_qk, 0x2, qk_ttags, qk_stags);

    DirectTpcTensor smts[] = {
        dt(vc_sc_buf_.address(), DType::F32, {vc_max_blks_, 16, 2, 3}),
        dt(vc_pr_buf_.address(), DType::F32, {vc_max_blks_, 16, 2, 3}),
    };
    uint32_t sms[] = {vc_sink_ / vc_blk_sz_, vc_dist_ / vc_blk_sz_};
    const int sm_stags[2] = {11, 12};
    b.tpc(isa_.at("m15_vc_score_sm_gaudi2"), smts, sms, {96u, 1, 1, 1, 1}, 0, 24u, s_qk, s_sm, 0x2, {}, sm_stags);

    DirectTpcTensor tkts[] = {
        dt(vc_pr_buf_.address(),  DType::F32, {vc_max_blks_, 16, 2, 3}),
        dt(vc_sel_pos_.address(), DType::I32, {2048}),
        dt(vc_scr_.address(),     DType::I32, {64}),
    };
    uint32_t tks[] = {2048u, vc_sink_, vc_dist_, vc_local_, vc_blk_sz_, vc_sink_ / vc_blk_sz_, vc_dist_ / vc_blk_sz_};
    const int tk_stags[7] = {13, -1, -1, -1, -1, 11, 12};
    b.tpc(isa_.at("m15_vc_topk_sel_gaudi2"), tkts, tks, {1u, 1, 1, 1, 1}, 0, 1u, s_sm, s_tk, 0x2, {}, tk_stags);

    DirectTpcTensor gts[] = {
        dt(slot.ctx_k_raw.address(),  DType::BF16, {128, vc_cap_, 8, 5}),
        dt(slot.ctx_v_raw.address(),  DType::BF16, {128, vc_cap_, 8, 5}),
        dt(vc_sel_pos_.address(),     DType::I32,  {2048}),
        dt(vc_cs_compact_.address(),  DType::F32,  {64, 4, 2048}),
        dt(slot.ctx_k_vc.address(),   DType::BF16, {128, 2048, 8, 5}),
        dt(slot.ctx_v_vc.address(),   DType::BF16, {128, 2048, 8, 5}),
    };
    const int g_ttags[6] = {3, 4, -1, -1, 5, 6};
    uint32_t gs[] = {2048u};
    b.tpc(isa_.at("m15_vc_gather_rerope_gaudi2"), gts, gs, {64u, 40u, 1, 1, 1}, 0, 24u, s_tk, -1, 0x2, g_ttags);

    plan->prepare();
    auto [ins, _] = vc_sel_cache_.emplace(key, std::move(plan));
    return *ins->second;
}

DirectPlan& Muse15DFlash2::vc_get_gather_plan(uint32_t slot_id, uint64_t sel_addr, uint32_t n_valid) {
    auto& slot = slots_[slot_id];
    const uint64_t key = ((sel_addr == vc_sel_pos_.address() ? 1ull : 0ull) << 32) | uint64_t(n_valid);
    auto it = vc_id_gather_cache_.find(key);
    if (it != vc_id_gather_cache_.end()) {
        it->second->patch_addr(1, slot.ctx_k_raw.address());
        it->second->patch_addr(2, slot.ctx_v_raw.address());
        it->second->patch_addr(3, slot.ctx_k_vc.address());
        it->second->patch_addr(4, slot.ctx_v_vc.address());
        return *it->second;
    }

    auto plan = std::make_unique<DirectPlan>(rt_);
    PB b(*plan);
    DirectTpcTensor gts[] = {
        dt(slot.ctx_k_raw.address(),  DType::BF16, {128, vc_cap_, 8, 5}),
        dt(slot.ctx_v_raw.address(),  DType::BF16, {128, vc_cap_, 8, 5}),
        dt(sel_addr,                  DType::I32,  {2048}),
        dt(vc_cs_compact_.address(),  DType::F32,  {64, 4, 2048}),
        dt(slot.ctx_k_vc.address(),   DType::BF16, {128, 2048, 8, 5}),
        dt(slot.ctx_v_vc.address(),   DType::BF16, {128, 2048, 8, 5}),
    };
    const int g_ttags[6] = {1, 2, -1, -1, 3, 4};
    uint32_t gs[] = {n_valid};
    const uint32_t ng = (n_valid + 31u) / 32u;
    b.tpc(isa_.at("m15_vc_gather_rerope_gaudi2"), gts, gs, {ng, 40u, 1, 1, 1}, 0, std::min<uint32_t>(ng, 24u), -1, -1, 0x2, g_ttags);
    plan->prepare();
    auto [ins, _] = vc_id_gather_cache_.emplace(key, std::move(plan));
    return *ins->second;
}

DirectPlan& Muse15DFlash2::vc_get_repair_plan(uint32_t slot_id, bool use_cs_repair, uint32_t n_valid) {
    auto& slot = slots_[slot_id];
    const uint64_t key = ((use_cs_repair ? 1ull : 0ull) << 32) | uint64_t(n_valid);
    auto it = vc_repair_cache_.find(key);
    if (it != vc_repair_cache_.end()) {
        it->second->patch_addr(1, slot.ctx_k_raw.address());
        it->second->patch_addr(2, slot.ctx_v_raw.address());
        it->second->patch_addr(3, slot.ctx_k_ring.address());
        it->second->patch_addr(4, slot.ctx_v_ring.address());
        return *it->second;
    }

    auto plan = std::make_unique<DirectPlan>(rt_);
    PB b(*plan);
    DirectTpcTensor gts[] = {
        dt(slot.ctx_k_raw.address(), DType::BF16, {128, vc_cap_, 8, 5}),
        dt(slot.ctx_v_raw.address(), DType::BF16, {128, vc_cap_, 8, 5}),
        dt(use_cs_repair ? vc_sel_pos_.address() : vc_sel_id_.address(), DType::I32, {2048}),
        dt(use_cs_repair ? vc_cs_repair_.address() : vc_cs_compact_.address(), DType::F32, {64, 4, 2048}),
        dt(slot.ctx_k_ring.address(), DType::BF16, {128, 2048, 8, 5}),
        dt(slot.ctx_v_ring.address(), DType::BF16, {128, 2048, 8, 5}),
    };
    const int g_ttags[6] = {1, 2, -1, -1, 3, 4};
    uint32_t gs[] = {n_valid};
    const uint32_t ng = (n_valid + 31u) / 32u;
    b.tpc(isa_.at("m15_vc_gather_rerope_gaudi2"), gts, gs, {ng, 40u, 1, 1, 1}, 0, std::min<uint32_t>(ng, 24u), -1, -1, 0x2, g_ttags);
    plan->prepare();
    auto [ins, _] = vc_repair_cache_.emplace(key, std::move(plan));
    return *ins->second;
}

void Muse15DFlash2::vc_repair_swa_ring(uint32_t slot_id, uint32_t raw_hi) {
    if (!vc_enabled_) return;
    auto& slot = slots_[slot_id];
    raw_hi = std::min<uint32_t>(raw_hi, vc_cap_);
    if (raw_hi == 0u) return;
    if (raw_hi <= 2048u) {
        DirectPlan& gp = vc_get_repair_plan(slot_id, false, raw_hi);
        DirectPlan* gchain[] = {&gp};
        rt_.run_chain_io(gchain, nullptr, 0, 0, 0, nullptr, 0);
        slot.swa_valid_lo = 0u;
        slot.swa_valid_hi = raw_hi;
        ++vc_gather_calls_;
    } else {
        const uint32_t lo = raw_hi - 2048u;
        for (uint32_t p = lo; p < raw_hi; ++p) {
            const uint32_t m = p & 2047u;
            vc_sel_host_[m] = int32_t(p);
            fill_rope_128(p, 1u, vc_cs_repair_host_.data() + size_t(m) * 256ull);
        }
        rt_.pdma_h2d_sync(vc_sel_host_.data(), vc_sel_pos_.address(), 2048ull * 4ull);
        rt_.pdma_h2d_sync(vc_cs_repair_host_.data(), vc_cs_repair_.address(),
                          vc_cs_repair_host_.size() * sizeof(float));
        DirectPlan& gp = vc_get_repair_plan(slot_id, true, 2048u);
        DirectPlan* gchain[] = {&gp};
        rt_.run_chain_io(gchain, nullptr, 0, 0, 0, nullptr, 0);
        slot.swa_valid_lo = lo;
        slot.swa_valid_hi = raw_hi;
        ++vc_gather_calls_;
    }
}

void Muse15DFlash2::ensure_ingest_scratch(uint32_t T) {
    if (max_ing_T_ >= T) return;
    ingest_cache_.clear();
    max_ing_T_ = std::max<uint32_t>(T, 64u);
    const uint64_t H = cfg_.hidden;
    const uint64_t L_KVD = uint64_t(cfg_.layers) * cfg_.kv_heads * 2ull * cfg_.head_dim;  // 10240
    ing_pos_off_ = 0;
    ing_cs_off_  = 256;
    const uint64_t ibytes = ing_cs_off_ + al256(uint64_t(max_ing_T_) * 4 * 64 * 4);
    ing_ctrl_pack_ = DeviceBuffer(dev_, ibytes);
    ing_h2d_pack_.assign(size_t(ibytes), 0);
    ctx_raw_    = DeviceBuffer(dev_, al256(uint64_t(max_ing_T_) * H * 2));
    ctx_kv_raw_ = DeviceBuffer(dev_, al256(uint64_t(max_ing_T_) * L_KVD * 2));
    ctx_f8_     = DeviceBuffer(dev_, al256(uint64_t(max_ing_T_) * H));
    ctx_sc_     = DeviceBuffer(dev_, al256(uint64_t(max_ing_T_) * 64 * 4));
    for (const DeviceBuffer* b : {&ing_ctrl_pack_, &ctx_raw_, &ctx_kv_raw_, &ctx_f8_, &ctx_sc_}) {
        if (b->size()) stream_.zero(*b, 0, b->size());
    }
    stream_.synchronize();
}

void Muse15DFlash2::fill_rope_128(uint32_t pos0, uint32_t count, float* dst) const {
    const double theta = double(cfg_.rope_theta);
    const uint32_t D = cfg_.head_dim;  // 128
    float inv[64];
    for (uint32_t k = 0; k < D / 2; ++k) inv[k] = float(1.0 / std::pow(theta, double(2 * k) / double(D)));
    for (uint32_t t = 0; t < count; ++t) {
        const double p = double(pos0 + t);
        float* base = dst + size_t(t) * 256;
        float* ce = base; float* co = base + 64; float* se = base + 128; float* so = base + 192;
        for (uint32_t l = 0; l < 64; ++l) {
            const uint32_t d_e = 2 * l, d_o = d_e + 1;
            const double ang_e = p * double(inv[d_e % (D / 2)]);
            const double ang_o = p * double(inv[d_o % (D / 2)]);
            ce[l] = float(std::cos(ang_e));
            co[l] = float(std::cos(ang_o));
            const float sn_e = float(std::sin(ang_e)), sn_o = float(std::sin(ang_o));
            se[l] = (d_e < D / 2) ? -sn_e : sn_e;
            so[l] = (d_o < D / 2) ? -sn_o : sn_o;
        }
    }
}

uint32_t Muse15DFlash2::ctx_bucket(uint32_t valid_ctx) const {
    for (uint32_t b : {128u, 256u, 512u, 1024u, 2048u}) {
        if (valid_ctx <= b) return b;
    }
    return 2048u;
}

DirectPlan& Muse15DFlash2::get_ingest_plan(uint32_t Tb, uint32_t ingest_mode, uint64_t taps_dev_addr,
                                           uint64_t k_ring, uint64_t v_ring, uint64_t k_raw, uint64_t v_raw) {
    const uint64_t key = (uint64_t(ingest_mode) << 32) | uint64_t(Tb);
    auto it = ingest_cache_.find(key);
    if (it != ingest_cache_.end()) {
        it->second->patch_addr(1, taps_dev_addr);
        if (ingest_mode == 1u) {
            it->second->patch_addr(2, k_raw);
            it->second->patch_addr(3, v_raw);
        } else {
            it->second->patch_addr(2, k_ring);
            it->second->patch_addr(3, v_ring);
            if (ingest_mode == 2u) {
                it->second->patch_addr(4, k_raw);
                it->second->patch_addr(5, v_raw);
            }
        }
        return *it->second;
    }
    const uint32_t H = cfg_.hidden;
    const uint32_t eps_b = f32_bits(cfg_.eps);
    const std::string sT = std::to_string(Tb);
    auto plan = std::make_unique<DirectPlan>(rt_);
    PB b(*plan);
    const int s_fc = b.sob();
    b.mme(tmpl("df2_fc_" + sT + "_bf16"), taps_dev_addr, fc_.w, ctx_raw_.address(), -1, s_fc, {1, -1, -1, -1});
    const int s_n = b.sob();
    DirectTpcTensor nts[] = {
        dt(ctx_raw_.address(), DType::BF16, {H, Tb}),
        dt(ctx_sc_.address(),  DType::F32,  {64, Tb}),
        dt(ctx_sc_.address(),  DType::F32,  {H}),  // unused when flags=4 (fc is BF16)
        dt(hidden_norm_,       DType::BF16, {H}),
        dt(ctx_raw_.address(), DType::BF16, {H, Tb}),
        dt(ctx_f8_.address(),  DType::F8,   {H, Tb}),
        dt(ctx_sc_.address(),  DType::F32,  {64, Tb}),
    };
    uint32_t nsrfs[] = {eps_b, 4u};
    b.tpc(isa_.at("m15_df2_norm_f8s_q8_gaudi2"), nts, nsrfs, {Tb, 1, 1, 1, 1}, 0, std::min<uint32_t>(Tb, 24u), s_fc, s_n);

    const int s_kv = b.sob();
    b.mme(tmpl("df2_ctx_kv_" + sT + "_f8"), ctx_f8_.address(), ctx_kv_.w, ctx_kv_raw_.address(), s_n, s_kv);

    uint32_t csrfs[] = {eps_b};
    if (ingest_mode == 1u) {
        // VC raw only (mid-range: full history accumulates in ctx_k_raw/ctx_v_raw).
        DirectTpcTensor cts[] = {
            dt(ctx_kv_raw_.address(),                   DType::BF16, {10240u, Tb}),
            dt(ctx_sc_.address(),                       DType::F32,  {64, Tb}),
            dt(ctx_kv_.s_int,                           DType::F32,  {10240u}),
            dt(k_norms_cat_.address(),                  DType::BF16, {128, 5}),
            dt(ing_ctrl_pack_.address() + ing_pos_off_, DType::I32,  {2}),
            dt(k_raw,                                   DType::BF16, {128, vc_cap_, 8, 5}),
            dt(v_raw,                                   DType::BF16, {128, vc_cap_, 8, 5}),
        };
        const int ctags[7] = {-1,-1,-1,-1,-1, 2, 3};
        b.tpc(isa_.at("m15_vc_ctx_kv_raw_gaudi2"), cts, csrfs, {40u, Tb, 1, 1, 1}, 0, 24u, s_kv, -1, 0x2, ctags);
    } else {
        if (ingest_mode == 0u || ingest_mode == 2u || ingest_mode == 3u) {
            // Ring write (non-VC, VC near-ceiling dual-write, or VC post-ceiling ring-only).
            DirectTpcTensor cts[] = {
                dt(ctx_kv_raw_.address(),                 DType::BF16, {10240u, Tb}),
                dt(ctx_sc_.address(),                     DType::F32,  {64, Tb}),
                dt(ctx_kv_.s_int,                         DType::F32,  {10240u}),
                dt(k_norms_cat_.address(),                DType::BF16, {128, 5}),
                dt(ing_ctrl_pack_.address() + ing_cs_off_,DType::F32,  {64, 4, Tb}),
                dt(ing_ctrl_pack_.address() + ing_pos_off_,DType::I32, {2}),
                dt(k_ring,                                DType::BF16, {128, 2048, 8, 5}),
                dt(v_ring,                                DType::BF16, {128, 2048, 8, 5}),
            };
            const int ctags[8] = {-1,-1,-1,-1,-1,-1, 2, 3};
            b.tpc(isa_.at("m15_df2_ctx_kv_prep_f8s_gaudi2"), cts, csrfs, {40u, Tb, 1, 1, 1}, 0, 24u, s_kv, -1, 0x2, ctags);
        }
        if (ingest_mode == 2u) {
            // VC raw write from the same ctx_kv_raw_ MME output (dual-write with the ring above).
            DirectTpcTensor cts[] = {
                dt(ctx_kv_raw_.address(),                   DType::BF16, {10240u, Tb}),
                dt(ctx_sc_.address(),                       DType::F32,  {64, Tb}),
                dt(ctx_kv_.s_int,                           DType::F32,  {10240u}),
                dt(k_norms_cat_.address(),                  DType::BF16, {128, 5}),
                dt(ing_ctrl_pack_.address() + ing_pos_off_, DType::I32,  {2}),
                dt(k_raw,                                   DType::BF16, {128, vc_cap_, 8, 5}),
                dt(v_raw,                                   DType::BF16, {128, vc_cap_, 8, 5}),
            };
            const int ctags[7] = {-1,-1,-1,-1,-1, 4, 5};
            b.tpc(isa_.at("m15_vc_ctx_kv_raw_gaudi2"), cts, csrfs, {40u, Tb, 1, 1, 1}, 0, 24u, s_kv, -1, 0x2, ctags);
        }
    }
    plan->prepare();
    auto [ins, _] = ingest_cache_.emplace(key, std::move(plan));
    return *ins->second;
}

void Muse15DFlash2::ingest_context(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0) {
    if (!ready_ || T == 0) return;
    if (T > 2048u) {
        for (uint32_t off = 0; off < T; off += 2048u) {
            const uint32_t n = std::min<uint32_t>(2048u, T - off);
            ingest_context(taps_dev_addr + uint64_t(off) * 5ull * cfg_.hidden * 2ull, n, pos0 + off);
        }
        return;
    }
    uint32_t Tb = 2048u;
    for (uint32_t b : {1u, 16u, 64u, 256u, 512u, 2048u}) {
        if (T <= b) { Tb = b; break; }
    }
    ensure_ingest_scratch(Tb);
    int32_t* pbuf = reinterpret_cast<int32_t*>(ing_h2d_pack_.data() + ing_pos_off_);
    pbuf[0] = int32_t(pos0);
    pbuf[1] = int32_t(T);
    fill_rope_128(pos0, Tb, reinterpret_cast<float*>(ing_h2d_pack_.data() + ing_cs_off_));
    const size_t pack_bytes = size_t(ing_cs_off_) + size_t(Tb) * 256ull * 4ull;

    auto& slot = slots_[active_slot_];
    uint32_t ingest_mode = 0u;
    const uint64_t end_pos_pre = uint64_t(pos0) + uint64_t(T);
    if (vc_enabled_) {
        if (pos0 >= vc_cap_) {
            ingest_mode = 3u;  // post-ceiling ring only (ctx_k_raw capped at vc_cap_)
        } else if (pos0 >= 2048u && end_pos_pre <= uint64_t(vc_cap_) - 2048u) {
            ingest_mode = 1u;  // mid-range raw only
        } else {
            ingest_mode = 2u;  // near-start / near-ceiling dual-write (raw + ring)
        }
    }
    if (vc_enabled_ && (ingest_mode == 3u || (ingest_mode == 2u && end_pos_pre > uint64_t(vc_cap_)))) {
        // Crossing or entering the post-ceiling regime where ctx_k_raw is capped at vc_cap_.
        // Before writing [pos0, end_pos_pre), ensure pre-existing ring positions [need_lo, raw_hi)
        // are present in ctx_k_ring with real-position RoPE without overwriting live post-ceiling entries.
        const uint32_t raw_hi = std::min<uint32_t>(pos0, vc_cap_);
        const uint32_t need_lo = (end_pos_pre > 2048ull) ? uint32_t(end_pos_pre - 2048ull) : 0u;
        const bool ring_has_post_ceiling = (pos0 > vc_cap_) && (slot.swa_valid_hi > vc_cap_);
        if (!ring_has_post_ceiling && raw_hi > need_lo &&
            (slot.swa_valid_lo > need_lo || slot.swa_valid_hi < raw_hi)) {
            vc_repair_swa_ring(active_slot_, raw_hi);
        }
    }
    DirectPlan& P = get_ingest_plan(Tb, ingest_mode, taps_dev_addr,
                                    slot.ctx_k_ring.address(), slot.ctx_v_ring.address(),
                                    slot.ctx_k_raw.address(), slot.ctx_v_raw.address());
    DirectPlan* chain[] = {&P};
    rt_.run_chain_io(chain, ing_h2d_pack_.data(), ing_ctrl_pack_.address(), pack_bytes, 0, nullptr, 0);
    slot.ctx_pos = pos0 + T;
    if (ingest_mode != 1u) {
        // Mode 0/2/3 wrote real-position RoPE keys/values into the SWA ring.
        const uint32_t wlo = pos0;
        const uint32_t whi = pos0 + T;
        uint32_t nlo = wlo;
        uint32_t nhi = whi;
        if (slot.swa_valid_hi > slot.swa_valid_lo &&
            wlo <= slot.swa_valid_hi && whi >= slot.swa_valid_lo) {
            nlo = std::min(slot.swa_valid_lo, wlo);
            nhi = std::max(slot.swa_valid_hi, whi);
        }
        if (nhi - nlo > 2048u) nlo = nhi - 2048u;
        slot.swa_valid_lo = nlo;
        slot.swa_valid_hi = nhi;
    }
}

Muse15DFlash2::DraftPlanSet& Muse15DFlash2::get_draft_plans(uint32_t slot_id, uint32_t S_ctx, bool use_vc_buf) {
    auto& slot = slots_[slot_id];
    const DeviceBuffer& k_ctx_buf = use_vc_buf ? slot.ctx_k_vc : slot.ctx_k_ring;
    const DeviceBuffer& v_ctx_buf = use_vc_buf ? slot.ctx_v_vc : slot.ctx_v_ring;
    const uint64_t kv_ring_layer_bytes = uint64_t(cfg_.kv_heads) * 2048ull * 128ull * 2ull;
    const uint64_t kv_ring_head_bytes  = 2048ull * 128ull * 2ull;
    const uint32_t KV = cfg_.kv_heads;

    const uint64_t key = uint64_t(S_ctx);
    auto it = draft_cache_.find(key);
    if (it != draft_cache_.end()) {
        auto& ds = it->second;
        for (uint32_t L = 0; L < cfg_.layers; ++L) {
            DirectPlan* lp = ds.plans[1u + L].get();
            const uint64_t kl_base = k_ctx_buf.address() + uint64_t(L) * kv_ring_layer_bytes;
            const uint64_t vl_base = v_ctx_buf.address() + uint64_t(L) * kv_ring_layer_bytes;
            for (uint32_t kv = 0; kv < KV; ++kv) {
                lp->patch_addr(10 + int(kv), kl_base + uint64_t(kv) * kv_ring_head_bytes);
                lp->patch_addr(30 + int(kv), vl_base + uint64_t(kv) * kv_ring_head_bytes);
            }
        }
        return ds;
    }

    DraftPlanSet ds;
    const uint32_t B = cfg_.block_size;
    const uint32_t S = B - 1u;
    const uint32_t H = cfg_.hidden;
    const uint32_t F = cfg_.intermediate;
    const uint32_t Q = cfg_.heads * cfg_.head_dim;
    const uint32_t NG = H / cfg_.conv_group_size;
    const uint32_t R = 4u * B;
    const uint32_t V = cfg_.vocab;
    const uint32_t eps_b = f32_bits(cfg_.eps);
    const std::string sS = std::to_string(S_ctx);

    const uint64_t ctrl_blk_addr    = ctrl_pack_.address() + blk_ids_off_;
    const uint64_t ctrl_anchor_addr = ctrl_pack_.address() + anchor_off_;
    const uint64_t ctrl_ctxlen_addr = ctrl_pack_.address() + ctx_len_off_;
    const uint64_t ctrl_csblk_addr  = ctrl_pack_.address() + cs_blk_off_;
    const uint64_t out_cands_addr   = out_pack_.address() + out_cands_off_;
    const uint64_t out_edge_addr    = out_pack_.address() + out_edge_off_;
    const uint64_t out_toks_addr    = out_pack_.address() + out_toks_off_;

    const uint64_t isa_emb  = isa_.at("m15_df2_embed_gaudi2");
    const uint64_t isa_nrm  = isa_.at("m15_df2_norm_f8s_q8_gaudi2");
    const uint64_t isa_gc   = isa_.at("m15_df2_gconv_q8_gaudi2");
    const uint64_t isa_qkv  = isa_.at("m15_df2_qkv_prep_f8s_gaudi2");
    const uint64_t isa_sm   = isa_.at("m15_df2_sm_gaudi2");
    const uint64_t isa_amq  = isa_.at("m15_df2_attn_merge_q8_gaudi2");
    const uint64_t isa_swi  = isa_.at("m15_swiglu_q8_gaudi2");
    const uint64_t isa_t16  = isa_.at("m15_df2_top16_part_gaudi2");
    const uint64_t isa_sel  = isa_.at("m15_df2_select_gaudi2");

    auto new_plan = [&]() -> DirectPlan& {
        ds.plans.push_back(std::make_unique<DirectPlan>(rt_));
        DirectPlan* p = ds.plans.back().get();
        ds.chain.push_back(p);
        return *p;
    };

    // 0. Raw un-normed embedding gather + L0.in_norm
    {
        PB b(new_plan());
        const int s_e = b.sob();
        DirectTpcTensor ets[] = {
            dt(embed_addr_,    DType::BF16, {H, V}),
            dt(ctrl_blk_addr,  DType::I32,  {B}),
            dt(h_buf_.address(), DType::BF16, {H, B}),
        };
        b.tpc(isa_emb, ets, {}, {H / 128u, B, 1, 1, 1}, 0, 24u, -1, s_e);
        DirectTpcTensor nts[] = {
            dt(h_buf_.address(),   DType::BF16, {H, B}),
            dt(xn_sc_.address(),   DType::F32,  {64, B}),
            dt(layers_[0].in_norm, DType::F32,  {H}),
            dt(layers_[0].in_norm, DType::BF16, {H}),
            dt(xn_bf16_.address(), DType::BF16, {H, B}),
            dt(xn_f8_.address(),   DType::F8,   {H, B}),
            dt(xn_sc_.address(),   DType::F32,  {64, B}),
        };
        uint32_t ns[] = {eps_b, 2u};
        b.tpc(isa_nrm, nts, ns, {B, 1, 1, 1, 1}, 0, B, s_e, -1);
    }

    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        const auto& lv = layers_[L];
        PB b(new_plan());
        const int s_akp = b.sob();
        b.mme(tmpl("df2_conv_kp_16"), xn_bf16_.address(), lv.aconv_kp, coeff_buf_.address(), -1, s_akp);

        const int s_ag0 = b.sob();
        DirectTpcTensor gc0ts[] = {
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
            dt(lv.o.s_int,           DType::F32,  {H}),
            dt(coeff_buf_.address(), DType::BF16, {4 * NG, B}),
            dt(lv.aconv_bk,          DType::BF16, {H, 2, 2}),
            dt(h_buf_.address(),     DType::BF16, {H, B}),
            dt(lv.post_norm,         DType::BF16, {H}),
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_f8_.address(),     DType::F8,   {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
        };
        uint32_t gc0s[] = {eps_b, 16u};
        b.tpc(isa_gc, gc0ts, gc0s, {B, 1, 1, 1, 1}, 0, B, s_akp, s_ag0);

        const int s_qkv = b.sob();
        b.mme(tmpl("df2_qkv_16_f8"), xn_f8_.address(), lv.qkv.w, raw_buf_.address(), s_ag0, s_qkv);

        const int s_qp = b.sob();
        DirectTpcTensor qts[] = {
            dt(raw_buf_.address(), DType::BF16, {6144u, B}),
            dt(xn_sc_.address(),   DType::F32,  {64, B}),
            dt(lv.qkv.s_int,       DType::F32,  {6144u}),
            dt(lv.q_norm,          DType::BF16, {128}),
            dt(lv.k_norm,          DType::BF16, {128}),
            dt(ctrl_csblk_addr,    DType::F32,  {64, 4, B}),
            dt(q_buf_.address(),   DType::BF16, {128, R, KV}),
            dt(k_blk_.address(),   DType::BF16, {128, B, KV}),
            dt(v_blk_.address(),   DType::BF16, {128, B, KV}),
        };
        uint32_t qs[] = {eps_b};
        b.tpc(isa_qkv, qts, qs, {KV, B, 1, 1, 1}, 1, B, s_qkv, s_qp);

        const uint64_t kl_base = k_ctx_buf.address() + uint64_t(L) * kv_ring_layer_bytes;
        const uint64_t vl_base = v_ctx_buf.address() + uint64_t(L) * kv_ring_layer_bytes;
        const int s_qk = b.sob();
        const MmeTemplate& t_qk = tmpl("df2_qk16_" + sS);
        for (uint32_t kv = 0; kv < KV; kv += 2u) {
            const uint64_t q0 = q_buf_.address() + uint64_t(kv) * R * 128 * 2;
            const uint64_t q1 = q0 + uint64_t(R) * 128 * 2;
            const uint64_t k0 = kl_base + uint64_t(kv) * kv_ring_head_bytes;
            const uint64_t k1 = k0 + kv_ring_head_bytes;
            const uint64_t sc0 = sc_ctx_.address() + uint64_t(kv) * R * S_ctx * 2;
            const uint64_t sc1 = sc0 + uint64_t(R) * S_ctx * 2;
            b.mme_heads(t_qk, q0, k0, sc0, q1, k1, sc1, (kv == 0u || is_batch2_template(t_qk)) ? s_qp : -1, s_qk,
                        {-1, 10 + int(kv), -1, -1}, {-1, 10 + int(kv) + 1, -1, -1});
        }

        const int s_sm = b.sob();
        DirectTpcTensor sts[] = {
            dt(sc_ctx_.address(), DType::BF16, {S_ctx, R, KV}),
            dt(q_buf_.address(),  DType::BF16, {128, R, KV}),
            dt(k_blk_.address(),  DType::BF16, {128, B, KV}),
            dt(v_blk_.address(),  DType::BF16, {128, B, KV}),
            dt(ctrl_ctxlen_addr,  DType::I32,  {2}),
            dt(pr_ctx_.address(), DType::BF16, {S_ctx, R, KV}),
            dt(o_blk_.address(),  DType::BF16, {128, R, KV}),
        };
        b.tpc(isa_sm, sts, {}, {KV * R, 1, 1, 1, 1}, 0, 24u, s_qk, s_sm);

        const int s_pv = b.sob();
        const MmeTemplate& t_pv = tmpl("df2_pv16_" + sS);
        for (uint32_t kv = 0; kv < KV; kv += 2u) {
            const uint64_t p0 = pr_ctx_.address() + uint64_t(kv) * R * S_ctx * 2;
            const uint64_t p1 = p0 + uint64_t(R) * S_ctx * 2;
            const uint64_t v0 = vl_base + uint64_t(kv) * kv_ring_head_bytes;
            const uint64_t v1 = v0 + kv_ring_head_bytes;
            const uint64_t o0 = o_ctx_.address() + uint64_t(kv) * R * 128 * 2;
            const uint64_t o1 = o0 + uint64_t(R) * 128 * 2;
            b.mme_heads(t_pv, p0, v0, o0, p1, v1, o1, (kv == 0u || is_batch2_template(t_pv)) ? s_sm : -1, s_pv,
                        {-1, 30 + int(kv), -1, -1}, {-1, 30 + int(kv) + 1, -1, -1});
        }

        const int s_am = b.sob();
        DirectTpcTensor ats[] = {
            dt(o_ctx_.address(), DType::BF16, {128, R, KV}),
            dt(o_blk_.address(), DType::BF16, {128, R, KV}),
            dt(ao_f8_.address(), DType::F8,   {Q, B}),
            dt(ao_sc_.address(), DType::F32,  {64, B}),
        };
        b.tpc(isa_amq, ats, {}, {B, 1, 1, 1, 1}, 0, B, s_pv, s_am);

        const int s_o = b.sob();
        b.mme(tmpl("df2_o_16_f8"), ao_f8_.address(), lv.o.w, raw_buf_.address(), s_am, s_o);

        const int s_ag1 = b.sob();
        DirectTpcTensor gc1ts[] = {
            dt(raw_buf_.address(),   DType::BF16, {H, B}),
            dt(ao_sc_.address(),     DType::F32,  {64, B}),
            dt(lv.o.s_int,           DType::F32,  {H}),
            dt(coeff_buf_.address(), DType::BF16, {4 * NG, B}),
            dt(lv.aconv_bk,          DType::BF16, {H, 2, 2}),
            dt(h_buf_.address(),     DType::BF16, {H, B}),
            dt(lv.post_norm,         DType::BF16, {H}),
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_f8_.address(),     DType::F8,   {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
        };
        uint32_t gc1s[] = {eps_b, 1u | 2u | 4u | 8u};
        b.tpc(isa_gc, gc1ts, gc1s, {B, 1, 1, 1, 1}, 0, B, s_o, s_ag1);

        const int s_mkp = b.sob();
        b.mme(tmpl("df2_conv_kp_16"), xn_bf16_.address(), lv.mconv_kp, coeff_buf_.address(), s_ag1, s_mkp);

        const int s_mg0 = b.sob();
        DirectTpcTensor mg0ts[] = {
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
            dt(lv.dn.s_int,          DType::F32,  {H}),
            dt(coeff_buf_.address(), DType::BF16, {4 * NG, B}),
            dt(lv.mconv_bk,          DType::BF16, {H, 2, 2}),
            dt(h_buf_.address(),     DType::BF16, {H, B}),
            dt(lv.post_norm,         DType::BF16, {H}),
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_f8_.address(),     DType::F8,   {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
        };
        b.tpc(isa_gc, mg0ts, gc0s, {B, 1, 1, 1, 1}, 0, B, s_mkp, s_mg0);

        const int s_gu = b.sob();
        b.mme(tmpl("df2_gu_16_f8"), xn_f8_.address(), lv.gu.w, raw_buf_.address(), s_mg0, s_gu);

        const int s_sw1 = b.sob();
        DirectTpcTensor swts[] = {
            dt(raw_buf_.address(),  DType::BF16, {2 * F, B}),
            dt(xn_sc_.address(),    DType::F32,  {64, B}),
            dt(lv.gu.s_int,         DType::F32,  {2 * F}),
            dt(y_bf16_.address(),   DType::BF16, {F, B}),
            dt(cmax_buf_.address(), DType::F32,  {64, 24, B}),
            dt(y_f8_.address(),     DType::F8,   {F, B}),
            dt(y_sc_.address(),     DType::F32,  {64, B}),
        };
        uint32_t sw2[] = {2u, 1u};
        b.tpc(isa_swi, swts, sw2, {B, 1, 1, 1, 1}, 0, B, s_gu, s_sw1);

        const int s_dn = b.sob();
        b.mme(tmpl("df2_dn_16_f8"), y_f8_.address(), lv.dn.w, raw_buf_.address(), s_sw1, s_dn);

        const uint64_t nxt_nw = (L + 1u == cfg_.layers) ? final_norm_ : layers_[L + 1u].in_norm;
        uint32_t gc_last[] = {eps_b, (L + 1u == cfg_.layers && use_f8_lm_) ? (1u | 2u | 4u | 8u | 16u) : (1u | 2u | 4u | 8u)};
        DirectTpcTensor mg1ts[] = {
            dt(raw_buf_.address(),   DType::BF16, {H, B}),
            dt(y_sc_.address(),      DType::F32,  {64, B}),
            dt(lv.dn.s_int,          DType::F32,  {H}),
            dt(coeff_buf_.address(), DType::BF16, {4 * NG, B}),
            dt(lv.mconv_bk,          DType::BF16, {H, 2, 2}),
            dt(h_buf_.address(),     DType::BF16, {H, B}),
            dt(nxt_nw,               DType::BF16, {H}),
            dt(xn_bf16_.address(),   DType::BF16, {H, B}),
            dt(xn_f8_.address(),     DType::F8,   {H, B}),
            dt(xn_sc_.address(),     DType::F32,  {64, B}),
        };
        b.tpc(isa_gc, mg1ts, gc_last, {B, 1, 1, 1, 1}, 0, B, s_dn, -1);
    }

    // 6. Draft Head (rows 1..15)
    {
        PB b(new_plan());
        const uint64_t x_tail = xn_bf16_.address() + uint64_t(H) * 2ull;
        const int s_lm = b.sob();
        const int s_t16 = b.sob();
        b.mme(tmpl("df2_hproj_15"), x_tail, sel_hproj_, h_proj_.address(), -1, s_t16);
        if (use_f8_lm_) {
            const uint64_t x_tail_f8 = xn_f8_.address() + uint64_t(H);
            const uint64_t x_tail_sc = xn_sc_.address() + 64ull * 4ull;
            b.mme(tmpl("df2_15_lmhead_f8"), x_tail_f8, lm_f8_q_.address(), logits_.address(), -1, s_lm);
            DirectTpcTensor t16ts[] = {
                dt(logits_.address(),   DType::F32, {V, S}),
                dt(lm_f8_s_.address(),  DType::F32, {V}),
                dt(x_tail_sc,           DType::F32, {64, S}),
                dt(part_val_.address(), DType::F32, {16, 3, S}),
                dt(part_idx_.address(), DType::I32, {16, 3, S}),
                dt(t16_scr_.address(),  DType::I32, {64, 3, S}),
            };
            b.tpc(isa_.at("m15_df2_top16_part_f8s_gaudi2"), t16ts, {}, {3u * S, 1, 1, 1, 1}, 0, 24u, s_lm, s_t16);
        } else {
            b.mme(tmpl("df2_15_lmhead_bf16"), x_tail, lm_head_addr_, logits_.address(), -1, s_lm);
            DirectTpcTensor t16ts[] = {
                dt(logits_.address(),   DType::F32, {V, S}),
                dt(part_val_.address(), DType::F32, {16, 3, S}),
                dt(part_idx_.address(), DType::I32, {16, 3, S}),
                dt(t16_scr_.address(),  DType::I32, {64, 3, S}),
            };
            b.tpc(isa_t16, t16ts, {}, {3u * S, 1, 1, 1, 1}, 0, 24u, s_lm, s_t16);
        }
        DirectTpcTensor selts[] = {
            dt(part_val_.address(),   DType::F32,  {16, 3, S}),
            dt(part_idx_.address(),   DType::I32,  {16, 3, S}),
            dt(sel_pred_,             DType::BF16, {cfg_.selector_rank, V}),
            dt(sel_succ_,             DType::BF16, {cfg_.selector_rank, V}),
            dt(h_proj_.address(),     DType::BF16, {cfg_.selector_rank, S}),
            dt(ctrl_anchor_addr,      DType::I32,  {16}),
            dt(out_cands_addr,        DType::I32,  {16, S}),
            dt(out_edge_addr,         DType::F32,  {16, S}),
            dt(out_toks_addr,         DType::I32,  {S}),
            dt(t16_scr_.address(),    DType::F32,  {64, 3, S}),
        };
        // DFlash2 CandidateSelector scores raw logits + bilinear edge (Muse output_multiplier/softcap
        // shrinks unary gaps by ~5.8x relative to edge scores and drastically lowers draft acceptance).
        uint32_t sel_srfs[] = {
            f32_bits(0.0f),
            f32_bits(0.0f),
            0u,
        };
        const int sel_stags[] = {-1, -1, 99};
        b.tpc(isa_sel, selts, sel_srfs, {1u, 1, 1, 1, 1}, 0, 1u, s_t16, -1, 0x2, {}, sel_stags);
    }

    for (auto* p : ds.chain) p->prepare();
    auto [ins, _] = draft_cache_.emplace(key, std::move(ds));
    return ins->second;
}

void Muse15DFlash2::draft(int32_t anchor_id, uint32_t pos, DraftOutput& out, int32_t vc_last_acc,
                          float temp_eff, const float* rand_u_15) {
    if (!ready_) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t B = cfg_.block_size;
    auto& slot = slots_[active_slot_];
    const uint32_t valid_ctx = std::min<uint32_t>(slot.ctx_pos, cfg_.sliding_window);
    const uint32_t S_ctx = ctx_bucket(valid_ctx);

    uint32_t q_pos0 = pos;
    bool vc_compacted = false;
    if (vc_enabled_) {
        const uint32_t cpos = std::min<uint32_t>(slot.ctx_pos, vc_cap_);
        const uint32_t start_blk = vc_sink_ / vc_blk_sz_;
        const uint32_t n_pick = vc_dist_ / vc_blk_sz_;
        const uint32_t local_lim = (cpos > vc_local_) ? (cpos - vc_local_) : 0u;
        const uint32_t end_blk = local_lim / vc_blk_sz_;
        const bool vc_over_ceiling = (pos >= 262144u) || (slot.ctx_pos > vc_cap_) || (end_blk > 8192u);
        if (vc_over_ceiling) {
            if (!vc_ceiling_notice_logged_) {
                std::fprintf(stderr,
                             "[muse15_df2] VeriCompact ceiling reached (pos=%u, ctx_pos=%u, vc_cap=%u): "
                             "falling back to SWA-2048 ring\n",
                             pos, slot.ctx_pos, vc_cap_);
                vc_ceiling_notice_logged_ = true;
            }
            slot.vc_fallback_active = true;
            vc_compacted = false;
            q_pos0 = pos;
            if (slot.ctx_pos > 0u) {
                if (slot.ctx_pos > vc_cap_) {
                    // Post-ceiling tokens live only in the SWA ring (ctx_k_raw is capped).
                    const uint32_t need_lo = (slot.ctx_pos > 2048u) ? (slot.ctx_pos - 2048u) : 0u;
                    const bool covered = (slot.swa_valid_lo <= need_lo) &&
                                         (slot.swa_valid_hi >= slot.ctx_pos);
                    if (!covered && slot.swa_valid_hi <= vc_cap_) {
                        vc_repair_swa_ring(active_slot_, vc_cap_);
                    }
                } else {
                    const uint32_t need_hi = cpos;
                    const uint32_t need_lo = (need_hi > 2048u) ? (need_hi - 2048u) : 0u;
                    if (slot.swa_valid_lo > need_lo || slot.swa_valid_hi < need_hi) {
                        vc_repair_swa_ring(active_slot_, need_hi);
                    }
                }
            }
        } else {
            slot.vc_fallback_active = false;
            if (slot.ctx_pos > 0u) {
                if (cpos <= 2048u) {
                    if (slot.swa_valid_lo == 0u && slot.swa_valid_hi == cpos) {
                        // SWA ring already holds real-RoPE positions 0..cpos-1: skip repair.
                        ++vc_bypass_calls_;
                    } else {
                        vc_repair_swa_ring(active_slot_, cpos);
                    }
                    q_pos0 = cpos;
                    vc_compacted = false;
                } else if (end_blk > start_blk + n_pick) {
                    vc_update_blkmeans(slot, end_blk);
                    const uint32_t v_beg = start_blk >> 6;
                    const uint32_t v_end = (end_blk + 63u) >> 6;
                    const uint32_t nc = std::max<uint32_t>(1u, v_end - v_beg);
                    uint32_t nc_bkt = 128u;
                    for (uint32_t c : {4u, 8u, 16u, 32u, 64u, 128u}) {
                        if (nc <= c) { nc_bkt = c; break; }
                    }
                    DirectPlan& sp = vc_get_select_plan(active_slot_, nc_bkt);
                    const uint32_t la = uint32_t(std::clamp<int32_t>(vc_last_acc, 0, 15));
                    sp.patch_srf(10, la);
                    sp.patch_srf(11, start_blk);
                    sp.patch_srf(12, end_blk);
                    sp.patch_srf(13, cpos);
                    DirectPlan* schain[] = {&sp};
                    rt_.run_chain_io(schain, nullptr, 0, 0, 0, nullptr, 0);
                    q_pos0 = 2048u;
                    vc_compacted = true;
                } else {
                    for (uint32_t i = 0; i < 2048u; ++i) vc_sel_host_[i] = int32_t(cpos - 2048u + i);
                    rt_.pdma_h2d_sync(vc_sel_host_.data(), vc_sel_pos_.address(), 2048ull * 4ull);
                    DirectPlan& gp = vc_get_gather_plan(active_slot_, vc_sel_pos_.address(), 2048u);
                    DirectPlan* gchain[] = {&gp};
                    rt_.run_chain_io(gchain, nullptr, 0, 0, 0, nullptr, 0);
                    q_pos0 = 2048u;
                    vc_compacted = true;
                }
            }
        }
    }

    int32_t* bp = reinterpret_cast<int32_t*>(h2d_pack_.data() + blk_ids_off_);
    bp[0] = anchor_id;
    for (uint32_t i = 1; i < B; ++i) bp[i] = cfg_.mask_token_id;
    const bool sampled_q = (temp_eff > 0.0f && std::isfinite(temp_eff) && rand_u_15 != nullptr);
    int32_t* ap = reinterpret_cast<int32_t*>(h2d_pack_.data() + anchor_off_);
    ap[0] = anchor_id;
    for (uint32_t s = 0; s < 15u; ++s) {
        if (sampled_q) {
            const float u = std::clamp(rand_u_15[s], 0.0f, 0.9999999f);
            ap[1u + s] = int32_t(f32_bits(u));
        } else {
            ap[1u + s] = 0;
        }
    }
    int32_t* cl = reinterpret_cast<int32_t*>(h2d_pack_.data() + ctx_len_off_);
    cl[0] = vc_compacted ? int32_t(valid_ctx) : int32_t(slot.ctx_pos);
    cl[1] = vc_compacted ? 1 : 0;
    fill_rope_128(q_pos0, B, reinterpret_cast<float*>(h2d_pack_.data() + cs_blk_off_));

    DraftPlanSet& ds = get_draft_plans(active_slot_, S_ctx, vc_compacted);
    ds.plans.back()->patch_srf(99, sampled_q ? f32_bits(temp_eff) : 0u);
    rt_.run_chain_io(ds.chain, h2d_pack_.data(), ctrl_pack_.address(), h2d_pack_.size(),
                     out_pack_.address(), d2h_pack_.data(), d2h_pack_.size());

    std::memcpy(out.cand_ids.data(), d2h_pack_.data() + out_cands_off_, out.cand_ids.size() * 4);
    std::memcpy(out.edge_scores.data(), d2h_pack_.data() + out_edge_off_, out.edge_scores.size() * 4);
    std::memcpy(out.draft_tokens.data(), d2h_pack_.data() + out_toks_off_, out.draft_tokens.size() * 4);
    if (sampled_q) {
        out.node_q = out.edge_scores;
        out.has_proposal_q = true;
    } else {
        out.has_proposal_q = false;
    }
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace g2e
