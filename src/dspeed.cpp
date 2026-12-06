#include "g2e/dspeed.hpp"
#include "g2e/numeric.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace g2e {

namespace {

constexpr float kF32Tiny = 1e-12f;  // matches drafter.py _F32_TINY
constexpr uint64_t kCtlStage = 2ull << 20;      // [2 MiB .. ~2.04 MiB): ctl_ H2D source
constexpr uint64_t kIdxStage = 3ull << 20;      // [3 MiB .. 3 MiB+256B): idx_buf_ H2D source
constexpr uint64_t kPreOutBase = 4ull << 20;    // [4 MiB .. 32 MiB): per-slot pre_out_ D2H regions (2 MiB stride)
constexpr uint64_t kPreOutStride = 2ull << 20;
constexpr uint32_t kMaxStagedSlots = 14u;       // slots 0..13 zero-copy in staging_; >=14 uses 0..2 MiB + host copy

void output(GraphBuilder& g, const std::string& name, TensorId src) {
    const auto& d = g.desc(src);
    const auto out = g.input(name, d.dtype, d.shape);
    g.op("identity", {src}, {out});
}

std::string Lw(uint32_t L, const std::string& part) {
    return "layers." + std::to_string(L) + "." + part;
}

uint64_t align128(uint64_t x) { return (x + 127) & ~uint64_t(127); }

struct Inputs {
    GraphBuilder& g;
    std::map<std::string, TensorId> ids;
    TensorId operator()(const std::string& name, DType dt, Shape shape) {
        if (auto it = ids.find(name); it != ids.end()) return it->second;
        return ids[name] = g.input(name, dt, std::move(shape));
    }
};

// NeoX RoPE over full head: x [T, heads, D] BF16 with cos/sin [T, 1, D/2] F32 -> BF16
TensorId rope_full(Ops& o, TensorId x, TensorId cosv, TensorId sinv, uint64_t D, const std::string& n) {
    const auto f = o.cast(x, DType::F32, n + "_f");
    const auto s = o.split(f, 2, {D / 2, D / 2}, n + "_s");
    const auto o1 = o.sub(o.mul(s[0], cosv, n + "_1c"), o.mul(s[1], sinv, n + "_2s"), n + "_o1");
    const auto o2 = o.add(o.mul(s[1], cosv, n + "_2c"), o.mul(s[0], sinv, n + "_1s"), n + "_o2");
    return o.cast(o.concat({o1, o2}, 2, n + "_c"), DType::BF16, n + "_b");
}

// Byte layout of pre_out_ (all 128-byte aligned for single-shot download):
//   cand_g   : [31, 32]      I32   =     3,968 B -> off 0
//   q_last   : [31, 512]     F32   =    63,488 B -> off 4,096
//   rms_last : [31, 1]       F32   =       124 B -> off 67,584
//   A        : [31, 32]      F32   =     3,968 B -> off 67,712
//   B        : [31, 32, 512] BF16  = 1,015,808 B -> off 71,680
//   bn2      : [31, 1]       F32   =       124 B -> off 1,087,488
//   bw4      : [31, 512]     F32   =    63,488 B -> off 1,087,616
//   total    :                     = 1,151,104 B
struct PreOutLayout {
    uint64_t off_cand = 0;
    uint64_t off_q = 0;
    uint64_t off_rms = 0;
    uint64_t off_A = 0;
    uint64_t off_B = 0;
    uint64_t off_bn2 = 0;
    uint64_t off_bw4 = 0;
    uint64_t total = 0;

    static PreOutLayout make(uint32_t S, uint32_t K, uint32_t R) {
        PreOutLayout L;
        uint64_t p = 0;
        L.off_cand = p; p = align128(p + uint64_t(S) * K * 4);
        L.off_q    = p; p = align128(p + uint64_t(S) * R * 4);
        L.off_rms  = p; p = align128(p + uint64_t(S) * 4);
        L.off_A    = p; p = align128(p + uint64_t(S) * K * 4);
        L.off_B    = p; p = align128(p + uint64_t(S) * K * R * 2);
        L.off_bn2  = p; p = align128(p + uint64_t(S) * 4);
        L.off_bw4  = p; p = align128(p + uint64_t(S) * R * 4);
        L.total = p;
        return L;
    }
};

}  // namespace

bool DSpeed::is_dspeed_pack(const WeightPack& pack) {
    try {
        const auto j = nlohmann::json::parse(pack.header_json());
        if (j.contains("config") && j["config"].contains("dspeed_config")) return true;
        if (j.contains("tensors") && j["tensors"].contains("dspeed.pos_emb_w")) return true;
    } catch (...) {}
    return false;
}

DSpeed::DSpeed(const Device& device, const Stream& stream, const WeightPack& draft, const WeightPack& target,
               uint32_t max_context)
    : dev_(device), stream_(stream), w_(draft), tw_(target), max_ctx_(max_context), staging_(device, 32u << 20) {
    const auto j = nlohmann::json::parse(draft.header_json());
    const auto& c = j.at("config");
    layers_ = c.at("num_hidden_layers");
    hidden_ = c.at("hidden_size");
    heads_ = c.at("num_attention_heads");
    kv_heads_ = c.at("num_key_value_heads");
    head_dim_ = c.at("head_dim");
    inter_ = c.at("intermediate_size");
    vocab_ = c.at("vocab_size");
    window_ = c.value("sliding_window", 0u);
    eps_ = c.at("rms_norm_eps");
    theta_ = c.at("rope_theta");

    const auto& dc = c.at("dflash_config");
    mask_token_ = dc.at("mask_token_id");
    target_layers_ = dc.at("target_layer_ids").get<std::vector<uint32_t>>();
    const auto& br = dc.at("selected_prefix_code_bridge");
    code_ = br.at("code_size");
    rank_ = br.at("rank");
    bridge_eps_ = br.at("eps");

    if (target_layers_.size() != kFeatures) throw std::runtime_error("dspeed: expected 5 target layers");
    if (max_ctx_ % 128) throw std::invalid_argument("dspeed: max_context must be a multiple of 128");
    seqs_.resize(1);

    if (c.contains("dspeed_config")) {
        const auto& dsc = c.at("dspeed_config");
        branch_decay_ = dsc.value("branch_decay", 0.85f);
        ms_heads_ = dsc.value("ms_heads", 4u);
        ms_head_dim_ = dsc.value("ms_head_dim", 64u);
        if (dsc.contains("t10_calibration")) {
            const auto& cal = dsc.at("t10_calibration");
            trunk_floor_ = cal.value("trunk_floor", 0.20f);
            trunk_slope_ = cal.value("trunk_slope", 0.80f);
        }
    }
    is_ms32_ = w_.has("dspeed.pos_emb_w");
    // Default to full 248K vocab + FP8 lm_head (zero Chinese OOV, matches DSpine-b16, faster + higher AL across all langs!).
    // Set G2E_DSPEED_SHORTLIST=1 to use the 98,304 English/Code shortlist (A100 BF16 spec); G2E_DSPEED_LM_BF16=1 forces BF16.
    const bool want_short = (std::getenv("G2E_DSPEED_SHORTLIST") != nullptr) &&
                            (std::getenv("G2E_DSPEED_NO_SHORTLIST") == nullptr);
    use_short_ = w_.has("dspeed.short_ids") && want_short;
    short_v_ = use_short_ ? uint32_t(w_.at("dspeed.short_ids").shape.at(0)) : vocab_;
    const bool force_bf16 = (std::getenv("G2E_DSPEED_LM_BF16") != nullptr);
    const bool force_fp8 = (std::getenv("G2E_DSPEED_LM_FP8") != nullptr);
    lm8_on_ = force_fp8 || (!use_short_ && !force_bf16);
    w8_on_ = (std::getenv("G2E_DSPEED_BF16") == nullptr) && (hidden_ % 64 == 0) &&
             ((heads_ * head_dim_) % 64 == 0) && (inter_ % 64 == 0);

    // Ring buffer for 8K sliding window + 32-token block (rounded to 128)
    ring_ = window_ ? std::min<uint32_t>((window_ + kBlock + 127) / 128 * 128, max_ctx_) : max_ctx_;
    slot_pos_.assign(ring_, -1);
    const uint64_t kv_bytes = uint64_t(kv_heads_) * ring_ * head_dim_ * 2;
    for (uint32_t L = 0; L < layers_; ++L) {
        k_cache_.emplace_back(dev_, kv_bytes);
        v_cache_.emplace_back(dev_, kv_bytes);
    }

    // RoPE tables & causal [32, 32] mask
    {
        const uint64_t R2 = head_dim_ / 2, rows = uint64_t(max_ctx_) + kBlock;
        if ((R2 * 4) % 128) throw std::runtime_error("dspeed: head_dim/2 * 4 bytes must be a multiple of 128");
        cos_tab_ = DeviceBuffer(dev_, rows * R2 * 4);
        sin_tab_ = DeviceBuffer(dev_, rows * R2 * 4);
        const uint64_t per = staging_.size() / (R2 * 4) / 2;
        for (uint64_t r0 = 0; r0 < rows; r0 += per) {
            const uint64_t n = std::min(per, rows - r0);
            auto* cs = staging_.as<float>();
            auto* sn = cs + per * R2;
            for (uint64_t r = 0; r < n; ++r)
                for (uint64_t i = 0; i < R2; ++i) {
                    const double a = double(r0 + r) * std::pow(theta_, -double(2 * i) / double(head_dim_));
                    cs[r * R2 + i] = float(std::cos(a));
                    sn[r * R2 + i] = float(std::sin(a));
                }
            stream_.upload(staging_, 0, cos_tab_, r0 * R2 * 4, n * R2 * 4);
            stream_.upload(staging_, per * R2 * 4, sin_tab_, r0 * R2 * 4, n * R2 * 4);
            stream_.synchronize();
        }
        causal_ = DeviceBuffer(dev_, uint64_t(kBlock) * kBlock * 4);
        auto* m = staging_.as<float>();
        for (uint32_t t = 0; t < kBlock; ++t)
            for (uint32_t u = 0; u < kBlock; ++u) m[t * kBlock + u] = u <= t ? 0.f : -1e30f;
        stream_.upload(staging_, 0, causal_, 0, uint64_t(kBlock) * kBlock * 4);
        stream_.synchronize();
    }

    // Controls: 0=ids[32], 256=anchor[1], 512=posm1[1], 768=lo[32], 4096=sp[ring]
    ctl_ = DeviceBuffer(dev_, 4096 + align128(uint64_t(ring_) * 4));
    idx_buf_ = DeviceBuffer(dev_, 256);
    const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
    pre_out_ = DeviceBuffer(dev_, pre_lay.total);

    {
        const auto c = Ops::topk2_constants(kSMax, short_v_, kTopK, kTopkChunk);
        topk_aux_ = DeviceBuffer(dev_, align128(c.size() * 4));
        std::memcpy(staging_.data(), c.data(), c.size() * 4);
        stream_.upload(staging_, 0, topk_aux_, 0, c.size() * 4);
        stream_.synchronize();
    }

    build_tables();
    reset();
    std::fprintf(stderr, "[dspeed] loaded MS32=%d, block=%u, shortlist=%u (lm_fp8=%d, w8=%d), ring=%u, branch_decay=%.2f\n",
                 int(is_ms32_), kBlock, short_v_, int(lm8_on_), int(w8_on_), ring_, branch_decay_);
}

DSpeed::~DSpeed() { flush_pending(); }

uint64_t DSpeed::pre_out_stage_off(uint32_t slot) const {
    return slot < kMaxStagedSlots ? (kPreOutBase + uint64_t(slot) * kPreOutStride) : 0ull;
}

uint32_t DSpeed::active_sb() const {
    static const bool no_bucket = std::getenv("G2E_DSPEED_NO_SB_BUCKET") != nullptr;
    if (no_bucket || ring_ <= 512u) return ring_;
    int64_t hi = -1;
    for (uint32_t i = ring_; i-- > 0;) {
        if (slot_pos_[i] >= 0) { hi = int64_t(i); break; }
    }
    const uint32_t need = uint32_t(hi + 1);
    for (uint32_t b : {512u, 2048u, 4096u}) {
        if (b < ring_ && need <= b) return b;
    }
    return ring_;
}

void DSpeed::flush_pending() {
    if (!pre_in_flight_) return;
    if (pre_ev_) pre_ev_->synchronize();
    if (ev0_ && ev1_) last_ms_ = Event::elapsed_ms(*ev0_, *ev1_);
    pre_in_flight_ = false;
    if (pre_slot_ == active_) {
        pre_ready_ = true;
        pre_ready_pos_ = pre_pos_;
        pre_ready_anchor_ = pre_anchor_;
        if (active_ >= kMaxStagedSlots) {
            const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
            pre_saved_.resize(pre_lay.total);
            std::memcpy(pre_saved_.data(), staging_.as<uint8_t>(), pre_lay.total);
        }
    }
}

void DSpeed::build_tables() {
    const uint64_t H = hidden_, C = code_, R = rank_, V = vocab_;
    // 1. Host tables: gate_bias, w4_diag, short_ids
    {
        const auto gb_raw = w_.read("bridge.gate.bias");
        gate_bias_host_.resize(R);
        for (uint64_t i = 0; i < R; ++i) {
            uint16_t b;
            std::memcpy(&b, gb_raw.data() + 2 * i, 2);
            gate_bias_host_[i] = from_bf16(b);
        }
        const auto wd_raw = w_.read("dspeed.w4_diag");
        w4_diag_host_.resize(R);
        std::memcpy(w4_diag_host_.data(), wd_raw.data(), R * 4);
        if (use_short_) {
            const auto sid_raw = w_.read("dspeed.short_ids");
            short_ids_host_.resize(short_v_);
            std::memcpy(short_ids_host_.data(), sid_raw.data(), uint64_t(short_v_) * 4);
        }
    }

    // 2. Precompute cb_s & cb_v on Gaudi2 in chunks and download to host RAM (0 persistent HBM!)
    {
        uint64_t rows = V;
        for (uint64_t parts = 1; parts <= 256; ++parts)
            if (V % parts == 0 && V / parts <= 8192) { rows = V / parts; break; }
        DeviceBuffer tmp_tsv(dev_, rows * 2 * R * 2);
        GraphBuilder g(dev_);
        Ops o(g);
        const auto cb = g.input("cb", DType::BF16, {rows, C});
        const auto pv = g.input("pv", DType::BF16, {2 * R, C});
        const auto codes = o.cast(o.mul(o.cast(cb, DType::F32, "cbf"),
                                        o.constant(float(std::sqrt(double(C))), {1}, "sqc"), "cbs"),
                                  DType::BF16, "cbb");
        output(g, "tsv", o.linear_bf16(codes, pv, "tsv_v", DType::BF16));
        auto r = g.compile("dspeed_cbsv_" + std::to_string(rows));

        cb_s_host_.resize(V * R);
        cb_v_host_.resize(V * R);
        const auto& cbw = w_.at("bridge.codebook");
        const uint64_t pv_off = w_.at("bridge.packed").offset + R * C * 2;
        for (uint64_t start = 0; start < V; start += rows) {
            const Binding b[] = {
                {"cb", &w_.arena(), cbw.offset + start * C * 2},
                {"pv", &w_.arena(), pv_off},
                {"tsv", &tmp_tsv, 0},
            };
            r->enqueue(stream_, b);
            stream_.download(tmp_tsv, 0, staging_, 0, rows * 2 * R * 2);
            stream_.synchronize();
            const auto* src = staging_.as<uint16_t>();
            for (uint64_t i = 0; i < rows; ++i) {
                const uint64_t gi = start + i;
                float* ds = cb_s_host_.data() + gi * R;
                float* dv = cb_v_host_.data() + gi * R;
                const uint16_t* srow = src + i * 2 * R;
                for (uint64_t k = 0; k < R; ++k) {
                    ds[k] = from_bf16(srow[k]);
                    dv[k] = from_bf16(srow[R + k]);
                }
            }
        }
    }

    // 3. Gather shortlist head_w [short_v_, H] BF16 from target lm_head (and optional FP8 quant)
    if (use_short_) {
        head_w_ = DeviceBuffer(dev_, uint64_t(short_v_) * H * 2);
        GraphBuilder g(dev_);
        Ops o(g);
        const auto lm = g.input("lm_head", DType::BF16, {V, H});
        const auto sid = g.input("short_ids", DType::I32, {uint64_t(short_v_)});
        output(g, "head_w", o.gather_rows(lm, sid, "hw_g"));
        auto r = g.compile("dspeed_gather_short_" + std::to_string(short_v_));
        const Binding b[] = {
            tw_.bind("lm_head", "lm_head"),
            w_.bind("short_ids", "dspeed.short_ids"),
            {"head_w", &head_w_, 0},
        };
        r->enqueue(stream_, b);
        stream_.synchronize();
    }
    if (lm8_on_) {
        const uint64_t SV = short_v_;
        uint64_t piece = SV;
        for (uint64_t p = 1; p <= 64; ++p)
            if (SV % p == 0 && SV / p <= 16384 && ((SV / p) * 4) % 128 == 0) { piece = SV / p; break; }
        head8_ = DeviceBuffer(dev_, SV * H);
        head8s_ = DeviceBuffer(dev_, SV * 4);
        GraphBuilder g(dev_);
        Ops o(g);
        const auto [codes, scale] = o.quantize(g.input("w", DType::BF16, {piece, H}), "q");
        output(g, "codes", codes);
        output(g, "scale", scale);
        auto r = g.compile("dspeed_headq_" + std::to_string(piece));
        const DeviceBuffer* src_buf = use_short_ ? &head_w_ : &tw_.arena();
        const uint64_t src_base = use_short_ ? 0 : tw_.at("lm_head").offset;
        for (uint64_t row = 0; row < SV; row += piece) {
            const Binding b[] = {
                {"w", src_buf, src_base + row * H * 2},
                {"codes", &head8_, row * H},
                {"scale", &head8s_, row * 4},
            };
            r->enqueue(stream_, b);
        }
        stream_.synchronize();
    }

    // 4. Pack per-layer QKV and Gate+Up weights (quantize all 5-layer + FC weights to FP8 E4M3 when w8_on_!)
    {
        const uint64_t NH = heads_, KV = kv_heads_, D = head_dim_, F = inter_;
        if (!w8_on_) {
            const uint64_t q_bytes = NH * D * H * 2, kv_bytes = KV * D * H * 2, qkv_layer = q_bytes + 2 * kv_bytes;
            const uint64_t f_bytes = F * H * 2, gu_layer = 2 * f_bytes;
            qkv_w_ = DeviceBuffer(dev_, layers_ * qkv_layer);
            gu_w_ = DeviceBuffer(dev_, layers_ * gu_layer);
            for (uint32_t L = 0; L < layers_; ++L) {
                const auto& qw = w_.at(Lw(L, "self_attn.q_proj.weight"));
                const auto& kw = w_.at(Lw(L, "self_attn.k_proj.weight"));
                const auto& vw = w_.at(Lw(L, "self_attn.v_proj.weight"));
                stream_.copy(w_.arena(), qw.offset, qkv_w_, L * qkv_layer, q_bytes);
                stream_.copy(w_.arena(), kw.offset, qkv_w_, L * qkv_layer + q_bytes, kv_bytes);
                stream_.copy(w_.arena(), vw.offset, qkv_w_, L * qkv_layer + q_bytes + kv_bytes, kv_bytes);
                const auto& gw = w_.at(Lw(L, "mlp.gate_proj.weight"));
                const auto& uw = w_.at(Lw(L, "mlp.up_proj.weight"));
                stream_.copy(w_.arena(), gw.offset, gu_w_, L * gu_layer, f_bytes);
                stream_.copy(w_.arena(), uw.offset, gu_w_, L * gu_layer + f_bytes, f_bytes);
            }
            stream_.synchronize();
        } else {
            auto quant_mat = [&](const DeviceBuffer& src, uint64_t src_off, DeviceBuffer& dst_c, uint64_t c_off,
                                 DeviceBuffer& dst_s, uint64_t s_off, uint64_t rows, uint64_t cols) {
                const std::string key = "dspeed_wq8_" + std::to_string(rows) + "x" + std::to_string(cols);
                auto it = recipes_.find(key);
                if (it == recipes_.end()) {
                    GraphBuilder g(dev_);
                    Ops o(g);
                    const auto w_in = g.input("w", DType::BF16, {rows, cols});
                    const auto q_out = g.input("codes", DType::F8, {rows, cols});
                    const auto s_out = g.input("scale", DType::F32, {rows, 1});
                    g.op("custom_q4e_row_quant_f8_gaudi2", {w_in}, {q_out, s_out});
                    it = recipes_.emplace(key, g.compile(key)).first;
                }
                const Binding b[] = {{"w", &src, src_off}, {"codes", &dst_c, c_off}, {"scale", &dst_s, s_off}};
                it->second->enqueue(stream_, b);
            };
            const uint64_t qkv_r = (NH + 2 * KV) * D, q_r = NH * D, kv_r = KV * D;
            qkv8_ = DeviceBuffer(dev_, layers_ * qkv_r * H);
            qkv8s_ = DeviceBuffer(dev_, layers_ * qkv_r * 4);
            all_kv8_ = DeviceBuffer(dev_, layers_ * 2 * kv_r * H);
            all_kv8s_ = DeviceBuffer(dev_, layers_ * 2 * kv_r * 4);
            o8_ = DeviceBuffer(dev_, layers_ * H * q_r);
            o8s_ = DeviceBuffer(dev_, layers_ * H * 4);
            gu8_ = DeviceBuffer(dev_, layers_ * 2 * F * H);
            gu8s_ = DeviceBuffer(dev_, layers_ * 2 * F * 4);
            dn8_ = DeviceBuffer(dev_, layers_ * H * F);
            dn8s_ = DeviceBuffer(dev_, layers_ * H * 4);
            fc8_ = DeviceBuffer(dev_, kFeatures * H * H);
            fc8s_ = DeviceBuffer(dev_, kFeatures * H * 4);
            for (uint32_t k = 0; k < kFeatures; ++k) {
                const auto& fw = w_.at("fc." + std::to_string(k));
                quant_mat(w_.arena(), fw.offset, fc8_, uint64_t(k) * H * H, fc8s_, uint64_t(k) * H * 4, H, H);
            }
            for (uint32_t L = 0; L < layers_; ++L) {
                const auto& qw = w_.at(Lw(L, "self_attn.q_proj.weight"));
                const auto& kw = w_.at(Lw(L, "self_attn.k_proj.weight"));
                const auto& vw = w_.at(Lw(L, "self_attn.v_proj.weight"));
                const auto& ow = w_.at(Lw(L, "self_attn.o_proj.weight"));
                const auto& gw = w_.at(Lw(L, "mlp.gate_proj.weight"));
                const auto& uw = w_.at(Lw(L, "mlp.up_proj.weight"));
                const auto& dw = w_.at(Lw(L, "mlp.down_proj.weight"));
                const uint64_t qb = uint64_t(L) * qkv_r * H, qs = uint64_t(L) * qkv_r * 4;
                quant_mat(w_.arena(), qw.offset, qkv8_, qb, qkv8s_, qs, q_r, H);
                quant_mat(w_.arena(), kw.offset, qkv8_, qb + q_r * H, qkv8s_, qs + q_r * 4, kv_r, H);
                quant_mat(w_.arena(), vw.offset, qkv8_, qb + (q_r + kv_r) * H, qkv8s_, qs + (q_r + kv_r) * 4, kv_r, H);
                stream_.copy(qkv8_, qb + q_r * H, all_kv8_, uint64_t(L) * 2 * kv_r * H, 2 * kv_r * H);
                stream_.copy(qkv8s_, qs + q_r * 4, all_kv8s_, uint64_t(L) * 2 * kv_r * 4, 2 * kv_r * 4);
                quant_mat(w_.arena(), ow.offset, o8_, uint64_t(L) * H * q_r, o8s_, uint64_t(L) * H * 4, H, q_r);
                const uint64_t gb = uint64_t(L) * 2 * F * H, gs = uint64_t(L) * 2 * F * 4;
                quant_mat(w_.arena(), gw.offset, gu8_, gb, gu8s_, gs, F, H);
                quant_mat(w_.arena(), uw.offset, gu8_, gb + F * H, gu8s_, gs + F * 4, F, H);
                quant_mat(w_.arena(), dw.offset, dn8_, uint64_t(L) * H * F, dn8s_, uint64_t(L) * H * 4, H, F);
            }
            stream_.synchronize();
        }
    }
}

void DSpeed::precompile(const std::function<void(size_t, size_t)>& progress) {
    std::vector<uint32_t> pieces;
    for (uint32_t n = 1; n <= 512; n *= 2) pieces.push_back(n);
    std::vector<uint32_t> idx_pieces = {1, 2, 4, 8, 16, 32};
    std::vector<uint32_t> sbs;
    if (std::getenv("G2E_DSPEED_NO_SB_BUCKET") == nullptr) {
        for (uint32_t b : {512u, 2048u, 4096u})
            if (b < ring_) sbs.push_back(b);
    }
    sbs.push_back(ring_);
    const size_t total = sbs.size() + pieces.size() + idx_pieces.size();
    size_t done = 0;
    for (uint32_t sb : sbs) {
        block_recipe(sb);
        if (progress) progress(++done, total);
    }
    for (uint32_t n : pieces) {
        append_recipe(n);
        if (progress) progress(++done, total);
    }
    for (uint32_t n : idx_pieces) {
        append_indexed_recipe(n);
        if (progress) progress(++done, total);
    }
}

uint64_t DSpeed::state_bytes() const {
    uint64_t b = 0;
    for (const auto& c : k_cache_) b += c.size();
    for (const auto& c : v_cache_) b += c.size();
    return b;
}

void DSpeed::save_state(const HostBuffer& dst, uint64_t off) const {
    const_cast<DSpeed*>(this)->flush_pending();
    for (const auto* v : {&k_cache_, &v_cache_})
        for (const auto& c : *v) {
            stream_.download(c, 0, dst, off, c.size());
            off += c.size();
        }
}

void DSpeed::load_state(const HostBuffer& src, uint64_t off, std::vector<int64_t> slot_pos) {
    flush_pending();
    pre_ready_ = false;
    if (slot_pos.size() != slot_pos_.size()) throw std::invalid_argument("dspeed: slot positions of another ring");
    for (auto* v : {&k_cache_, &v_cache_})
        for (auto& c : *v) {
            stream_.upload(src, off, c, 0, c.size());
            off += c.size();
        }
    slot_pos_ = std::move(slot_pos);
    zeroed_ = true;
}

uint32_t DSpeed::add_slot() {
    flush_pending();
    Seq q;
    for (const auto* v : {&k_cache_, &v_cache_})
        for (const auto& c : *v) {
            auto& dst = (v == &k_cache_) ? q.k : q.v;
            dst.emplace_back(dev_, c.size());
            stream_.zero(dst.back(), 0, c.size());
        }
    q.slot_pos.assign(slot_pos_.size(), -1);
    stream_.synchronize();
    seqs_.push_back(std::move(q));
    return uint32_t(seqs_.size() - 1);
}

void DSpeed::select_slot(uint32_t slot) {
    if (slot >= seqs_.size()) throw std::out_of_range("dspeed: no such slot");
    if (slot == active_) return;
    flush_pending();  // completes in-flight D2H into active_'s staging region & preserves pre_ready_!
    auto sw = [&](Seq& q) {
        std::swap(k_cache_, q.k);
        std::swap(v_cache_, q.v);
        std::swap(slot_pos_, q.slot_pos);
        std::swap(pre_ready_, q.pre_ready);
        std::swap(pre_ready_pos_, q.pre_ready_pos);
        std::swap(pre_ready_anchor_, q.pre_ready_anchor);
        std::swap(pre_saved_, q.pre_saved);
    };
    sw(seqs_[active_]);
    sw(seqs_[slot]);
    active_ = slot;
    block_bind_.clear();  // k_cache_/v_cache_ buffers changed to new slot
    block_bind_sb_ = 0;
}

void DSpeed::reset() {
    flush_pending();
    pre_ready_ = false;
    std::fill(slot_pos_.begin(), slot_pos_.end(), -1);
    if (zeroed_) return;
    for (auto* v : {&k_cache_, &v_cache_})
        for (auto& b : *v) stream_.zero(b, 0, b.size());
    stream_.synchronize();
    zeroed_ = true;
}

Recipe& DSpeed::append_recipe(uint32_t n) {
    const std::string key = "dspeed_append_n" + std::to_string(n) + (w8_on_ ? "_w8f" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    const uint64_t H = hidden_, KV = kv_heads_, D = head_dim_;
    GraphBuilder g(dev_);
    Ops o(g);
    Inputs in{g, {}};
    const auto cosv = in("cos", DType::F32, {n, 1, D / 2}), sinv = in("sin", DType::F32, {n, 1, D / 2});
    TensorId acc = kNoTensor;
    for (uint32_t k = 0; k < kFeatures; ++k) {
        const auto fk = in("feat" + std::to_string(k), DType::BF16, {n, H});
        TensorId part;
        if (w8_on_) {
            const auto pbf = o.fp8_linear(fk, in("fc8." + std::to_string(k), DType::F8, {H, H}),
                                          in("fc8s." + std::to_string(k), DType::F32, {H}), "fc" + std::to_string(k));
            part = o.cast(pbf, DType::F32, "fcf" + std::to_string(k));
        } else {
            part = o.linear_bf16(fk, in("fc." + std::to_string(k), DType::BF16, {H, H}), "fc" + std::to_string(k), DType::F32);
        }
        acc = acc == kNoTensor ? part : o.add(acc, part, "fcs" + std::to_string(k));
    }
    const auto ctx = o.rms_norm(o.cast(acc, DType::BF16, "fcb"), in("hidden_norm.weight", DType::BF16, {H}), eps_, false, "ctx");
    std::vector<TensorId> kv_layers;
    if (w8_on_) {
        const auto ctx_c = o.temp("ctx_c", DType::F8, {n, H});
        const auto ctx_s = o.temp("ctx_s", DType::F32, {n, 1});
        g.op("custom_q4e_row_quant_f8_gaudi2", {ctx}, {ctx_c, ctx_s});
        const auto all_kv = o.fp8_gemm(ctx_c, ctx_s, in("all_kv8", DType::F8, {layers_ * 2 * KV * D, H}),
                                       in("all_kv8s", DType::F32, {layers_ * 2 * KV * D}), "all_kv");
        kv_layers = o.split(all_kv, 1, std::vector<uint64_t>(layers_, 2 * KV * D), "all_kvs");
    }
    for (uint32_t L = 0; L < layers_; ++L) {
        const std::string p = "L" + std::to_string(L) + ".";
        const auto kv = w8_on_
            ? kv_layers[L]
            : o.linear_bf16(ctx, in(p + "kv_w", DType::BF16, {2 * KV * D, H}), p + "kv");
        const auto kvs = o.split(kv, 1, {KV * D, KV * D}, p + "kvs");
        const auto k = rope_full(o, o.rms_norm(o.reshape(kvs[0], {n, KV, D}, p + "k3"),
                                               in(Lw(L, "self_attn.k_norm.weight"), DType::BF16, {D}), eps_, false, p + "kn"),
                                 cosv, sinv, D, p + "kr");
        const auto v = o.reshape(kvs[1], {n, KV, D}, p + "v3");
        auto heads = [&](TensorId t3, const std::string& nm) {
            auto parts = o.split(o.transpose(t3, {1, 0, 2}, nm + "_t"), 0, std::vector<uint64_t>(KV, 1), nm + "_h");
            for (uint64_t h = 0; h < KV; ++h) parts[h] = o.reshape(parts[h], {n, D}, nm + std::to_string(h));
            return parts;
        };
        const auto kh = heads(k, p + "kh"), vh = heads(v, p + "vh");
        for (uint64_t h = 0; h < KV; ++h) {
            output(g, p + "kout" + std::to_string(h), kh[h]);
            output(g, p + "vout" + std::to_string(h), vh[h]);
        }
    }
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& DSpeed::append_indexed_recipe(uint32_t n) {
    const std::string key = "dspeed_append_idx_n" + std::to_string(n) + (w8_on_ ? "_w8f" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    const uint64_t H = hidden_, KV = kv_heads_, D = head_dim_;
    GraphBuilder g(dev_);
    Ops o(g);
    Inputs in{g, {}};
    const auto idx = in("idx", DType::I32, {n});
    const auto cosv = in("cos", DType::F32, {n, 1, D / 2}), sinv = in("sin", DType::F32, {n, 1, D / 2});
    TensorId acc = kNoTensor;
    for (uint32_t k = 0; k < kFeatures; ++k) {
        const auto fk_all = in("feat" + std::to_string(k), DType::BF16, {kBlock, H});
        const auto fk = o.gather_rows(fk_all, idx, "fg" + std::to_string(k));
        TensorId part;
        if (w8_on_) {
            const auto pbf = o.fp8_linear(fk, in("fc8." + std::to_string(k), DType::F8, {H, H}),
                                          in("fc8s." + std::to_string(k), DType::F32, {H}), "fc" + std::to_string(k));
            part = o.cast(pbf, DType::F32, "fcf" + std::to_string(k));
        } else {
            part = o.linear_bf16(fk, in("fc." + std::to_string(k), DType::BF16, {H, H}), "fc" + std::to_string(k), DType::F32);
        }
        acc = acc == kNoTensor ? part : o.add(acc, part, "fcs" + std::to_string(k));
    }
    const auto ctx = o.rms_norm(o.cast(acc, DType::BF16, "fcb"), in("hidden_norm.weight", DType::BF16, {H}), eps_, false, "ctx");
    std::vector<TensorId> kv_layers;
    if (w8_on_) {
        const auto ctx_c = o.temp("ctx_c", DType::F8, {n, H});
        const auto ctx_s = o.temp("ctx_s", DType::F32, {n, 1});
        g.op("custom_q4e_row_quant_f8_gaudi2", {ctx}, {ctx_c, ctx_s});
        const auto all_kv = o.fp8_gemm(ctx_c, ctx_s, in("all_kv8", DType::F8, {layers_ * 2 * KV * D, H}),
                                       in("all_kv8s", DType::F32, {layers_ * 2 * KV * D}), "all_kv");
        kv_layers = o.split(all_kv, 1, std::vector<uint64_t>(layers_, 2 * KV * D), "all_kvs");
    }
    for (uint32_t L = 0; L < layers_; ++L) {
        const std::string p = "L" + std::to_string(L) + ".";
        const auto kv = w8_on_
            ? kv_layers[L]
            : o.linear_bf16(ctx, in(p + "kv_w", DType::BF16, {2 * KV * D, H}), p + "kv");
        const auto kvs = o.split(kv, 1, {KV * D, KV * D}, p + "kvs");
        const auto k = rope_full(o, o.rms_norm(o.reshape(kvs[0], {n, KV, D}, p + "k3"),
                                               in(Lw(L, "self_attn.k_norm.weight"), DType::BF16, {D}), eps_, false, p + "kn"),
                                 cosv, sinv, D, p + "kr");
        const auto v = o.reshape(kvs[1], {n, KV, D}, p + "v3");
        auto heads = [&](TensorId t3, const std::string& nm) {
            auto parts = o.split(o.transpose(t3, {1, 0, 2}, nm + "_t"), 0, std::vector<uint64_t>(KV, 1), nm + "_h");
            for (uint64_t h = 0; h < KV; ++h) parts[h] = o.reshape(parts[h], {n, D}, nm + std::to_string(h));
            return parts;
        };
        const auto kh = heads(k, p + "kh"), vh = heads(v, p + "vh");
        for (uint64_t h = 0; h < KV; ++h) {
            output(g, p + "kout" + std::to_string(h), kh[h]);
            output(g, p + "vout" + std::to_string(h), vh[h]);
        }
    }
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

void DSpeed::append_context(const DeviceBuffer& feats, uint64_t slot_stride, uint32_t n, uint32_t pos,
                            uint32_t marked, uint32_t feat_row) {
    if (!n) return;
    flush_pending();
    pre_ready_ = false;
    const uint32_t mark_n = std::min(n, marked);
    if (pos + mark_n > max_ctx_ || pos + n > max_ctx_ + kBlock) throw std::out_of_range("dspeed: context full");
    const uint64_t H = hidden_, KV = kv_heads_, D = head_dim_, R2 = D / 2;
    const uint64_t q_r = uint64_t(heads_) * D;
    const uint64_t q_bytes = q_r * H * 2, kv_bytes = KV * D * H * 2;
    const uint64_t qkv_layer = q_bytes + 2 * kv_bytes;
    uint32_t done = 0;
    while (done < n) {
        const uint32_t at = (pos + done) % ring_;
        const uint32_t room = std::min(n - done, ring_ - at);
        uint32_t piece = 512;
        while (piece > room) piece /= 2;
        auto& r = append_recipe(piece);
        std::vector<Binding> b = {
            {"cos", &cos_tab_, uint64_t(pos + done) * R2 * 4},
            {"sin", &sin_tab_, uint64_t(pos + done) * R2 * 4},
            w_.bind("hidden_norm.weight", "hidden_norm.weight"),
        };
        for (uint32_t k = 0; k < kFeatures; ++k) {
            b.push_back({"feat" + std::to_string(k), &feats, k * slot_stride + uint64_t(feat_row + done) * H * 2});
            if (w8_on_) {
                b.push_back({"fc8." + std::to_string(k), &fc8_, uint64_t(k) * H * H});
                b.push_back({"fc8s." + std::to_string(k), &fc8s_, uint64_t(k) * H * 4});
            } else {
                b.push_back(w_.bind("fc." + std::to_string(k), "fc." + std::to_string(k)));
            }
        }
        if (w8_on_) {
            b.push_back({"all_kv8", &all_kv8_, 0});
            b.push_back({"all_kv8s", &all_kv8s_, 0});
        }
        for (uint32_t L = 0; L < layers_; ++L) {
            const std::string p = "L" + std::to_string(L) + ".";
            if (!w8_on_) {
                b.push_back({p + "kv_w", &qkv_w_, L * qkv_layer + q_bytes});
            }
            b.push_back(w_.bind(Lw(L, "self_attn.k_norm.weight"), Lw(L, "self_attn.k_norm.weight")));
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t off = (h * ring_ + at) * D * 2;
                b.push_back({p + "kout" + std::to_string(h), &k_cache_[L], off});
                b.push_back({p + "vout" + std::to_string(h), &v_cache_[L], off});
            }
        }
        r.enqueue(stream_, b);
        for (uint32_t i = 0; i < piece; ++i)
            slot_pos_[at + i] = (done + i < mark_n) ? int64_t(pos + done + i) : -1;
        done += piece;
    }
}

void DSpeed::append_context_indexed(const DeviceBuffer& feats, uint64_t slot_stride,
                                    std::span<const int32_t> acc_nodes, uint32_t pos) {
    const uint32_t m = uint32_t(acc_nodes.size());
    if (!m) return;
    if (m > kBlock) throw std::invalid_argument("dspeed: append_context_indexed m > kBlock");
    if (pos + m > max_ctx_) throw std::out_of_range("dspeed: context full");
    flush_pending();
    pre_ready_ = false;

    // Fast path: contiguous [0, 1, ..., m-1] -> single power-of-2 padded append_recipe(np) launch when no ring wrap!
    // Avoids decomposing e.g. m=7 into 3 separate Synapse launches (4+2+1) AND skips gather/idx upload.
    bool contig = true;
    for (uint32_t i = 0; i < m; ++i)
        if (acc_nodes[i] != int32_t(i)) { contig = false; break; }
    if (contig) {
        uint32_t np = 1;
        while (np < m && np * 2 <= kBlock) np *= 2;
        if ((pos % ring_) + np <= ring_ && pos + np <= max_ctx_ + kBlock) {
            append_context(feats, slot_stride, np, pos, m, 0);
        } else {
            append_context(feats, slot_stride, m, pos);
        }
        return;
    }

    const uint64_t H = hidden_, KV = kv_heads_, D = head_dim_, R2 = D / 2;
    const uint64_t q_r = uint64_t(heads_) * D;
    const uint64_t q_bytes = q_r * H * 2, kv_bytes = KV * D * H * 2;
    const uint64_t qkv_layer = q_bytes + 2 * kv_bytes;

    // Decompose into power-of-two pieces <= ring_ - at (handles ring wrap cleanly)
    uint32_t done = 0;
    while (done < m) {
        const uint32_t rem = m - done;
        const uint32_t at = (pos + done) % ring_;
        const uint32_t room = ring_ - at;
        // Prefer 1 padded launch when possible (no wrap); otherwise exact power of two
        uint32_t np = 1;
        while (np < rem && np * 2 <= kBlock) np *= 2;
        uint32_t take = rem;
        if (np > room) {
            np = 1;
            while (np * 2 <= std::min(rem, room) && np * 2 <= kBlock) np *= 2;
            take = np;
        }
        if (stage_ev_ && stage_ev_->recorded()) stage_ev_->synchronize();
        auto* idp = reinterpret_cast<int32_t*>(staging_.as<uint8_t>() + kIdxStage);
        for (uint32_t i = 0; i < np; ++i) idp[i] = acc_nodes[done + std::min(i, take - 1)];
        stream_.upload(staging_, kIdxStage, idx_buf_, 0, uint64_t(np) * 4);
        if (!stage_ev_) stage_ev_ = std::make_unique<Event>(dev_);
        stage_ev_->record(stream_);

        auto& r = append_indexed_recipe(np);
        std::vector<Binding> b = {
            {"idx", &idx_buf_, 0},
            {"cos", &cos_tab_, uint64_t(pos + done) * R2 * 4},
            {"sin", &sin_tab_, uint64_t(pos + done) * R2 * 4},
            w_.bind("hidden_norm.weight", "hidden_norm.weight"),
        };
        for (uint32_t k = 0; k < kFeatures; ++k) {
            b.push_back({"feat" + std::to_string(k), &feats, k * slot_stride});
            if (w8_on_) {
                b.push_back({"fc8." + std::to_string(k), &fc8_, uint64_t(k) * H * H});
                b.push_back({"fc8s." + std::to_string(k), &fc8s_, uint64_t(k) * H * 4});
            } else {
                b.push_back(w_.bind("fc." + std::to_string(k), "fc." + std::to_string(k)));
            }
        }
        if (w8_on_) {
            b.push_back({"all_kv8", &all_kv8_, 0});
            b.push_back({"all_kv8s", &all_kv8s_, 0});
        }
        for (uint32_t L = 0; L < layers_; ++L) {
            const std::string p = "L" + std::to_string(L) + ".";
            if (!w8_on_) {
                b.push_back({p + "kv_w", &qkv_w_, L * qkv_layer + q_bytes});
            }
            b.push_back(w_.bind(Lw(L, "self_attn.k_norm.weight"), Lw(L, "self_attn.k_norm.weight")));
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t off = (h * ring_ + at) * D * 2;
                b.push_back({p + "kout" + std::to_string(h), &k_cache_[L], off});
                b.push_back({p + "vout" + std::to_string(h), &v_cache_[L], off});
            }
        }
        r.enqueue(stream_, b);
        for (uint32_t i = 0; i < np; ++i)
            slot_pos_[at + i] = (i < take) ? int64_t(pos + done + i) : -1;
        done += take;
    }
}

Recipe& DSpeed::block_recipe(uint32_t sb) {
    static const bool no_fuse = std::getenv("G2E_DSPEED_NO_FUSE") != nullptr;
    static const int fuse_mask = [] {
        if (const char* e = std::getenv("G2E_DS_FUSE_MASK")) return std::atoi(e);
        return 15;  // bit0=attn, bit1=gate, bit2=post
    }();
    const bool can_fuse = !no_fuse && w8_on_ && is_ms32_ && (head_dim_ == 128) && ((heads_ % 2) == 0) &&
                          (heads_ <= 64) && ((rank_ % 256) == 0) && ((hidden_ % 512) == 0) &&
                          (hidden_ <= 8192) && ((sb % 128) == 0) && (sb <= 8704);
    const bool fuse_attn = can_fuse && ((fuse_mask & 1) != 0);
    const bool fuse_gate = can_fuse && ((fuse_mask & 2) != 0);
    const bool fuse_post = can_fuse && ((fuse_mask & 4) != 0);
    const std::string key = "dspeed_block_b16_fqkv_T" + std::to_string(kBlock) + "_sb" + std::to_string(sb) +
                            "_sv" + std::to_string(short_v_) + (is_ms32_ ? "_ms32" : "") +
                            (lm8_on_ ? "_l8" : "") + (w8_on_ ? "_w8" : "") +
                            ((fuse_attn || fuse_gate || fuse_post) ? ("_fm" + std::to_string((fuse_attn?1:0)|(fuse_gate?2:0)|(fuse_post?4:0))) : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    const uint64_t T = kBlock, S = kSMax, H = hidden_, NH = heads_, KV = kv_heads_, D = head_dim_,
                   G = NH / KV, F = inter_, C = code_, R = rank_, V = vocab_, SV = short_v_,
                   K = kTopK, Sb = sb, MH = ms_heads_, MD = ms_head_dim_, RMS = MH * MD;
    GraphBuilder g(dev_);
    Ops o(g);
    Inputs in{g, {}};
    auto W = [&](const std::string& name, Shape s) { return in(name, DType::BF16, std::move(s)); };
    auto row_q8 = [&](TensorId x, const std::string& nm) -> std::pair<TensorId, TensorId> {
        const auto xs = o.shape(x);
        const auto c = o.temp(nm + "_c", DType::F8, xs);
        const auto s = o.temp(nm + "_s", DType::F32, {xs[0], 1});
        g.op("custom_q4e_row_quant_f8_gaudi2", {x}, {c, s});
        return {c, s};
    };

    const auto cosv = in("cos", DType::F32, {T, 1, D / 2});
    const auto sinv = in("sin", DType::F32, {T, 1, D / 2});
    const auto sp = in("sp", DType::F32, {1, Sb});
    const auto mk_hi = o.binary("min", o.sub(in("posm1", DType::F32, {1, 1}), sp, "mk_h"), o.constant(0.f, {1, 1}, "mk_z"), "mk_hm");
    const auto mk_lo = o.binary("min", o.sub(sp, in("lo", DType::F32, {T, 1}), "mk_l"), o.constant(0.f, {1, 1}, "mk_z2"), "mk_lm");
    const auto ring_mask2 = o.cast(o.mul(o.add(mk_lo, mk_hi, "mk_s"), o.constant(1e30f, {1, 1}, "mk_big"), "mk_c"),
                                   DType::BF16, "mk_b");  // [T, Sb]
    const auto ring_mask = fuse_attn ? kNoTensor : o.reshape(ring_mask2, {1, 1, T, Sb}, "mk_4");
    const auto causal4 = fuse_attn ? kNoTensor : o.reshape(in("causal", DType::F32, {T, T}), {1, 1, T, T}, "causal4");

    const auto anchor = in("anchor", DType::I32, {1});
    const auto codebook = W("bridge.codebook", {V, C});
    const auto packed_w = W("bridge.packed", {3 * R, C});
    const auto gate_b_bf = W("bridge.gate.bias", {R});
    const auto gate_b = fuse_gate ? kNoTensor : o.cast(gate_b_bf, DType::F32, "gateb");
    const float sqrt_c = float(std::sqrt(double(C)));
    const auto anchor_codes = o.cast(o.mul(o.cast(o.gather_rows(codebook, anchor, "acb"), DType::F32, "acf"),
                                           o.constant(sqrt_c, {1}, "sqc"), "acs"), DType::BF16, "acodes");  // [1, C]

    TensorId x0 = o.gather_rows(in("embed", DType::BF16, {V, H}), in("ids", DType::I32, {T}), "x0");
    if (is_ms32_) x0 = o.add(x0, W("dspeed.pos_emb_w", {T, H}), "x0_pos");
    TensorId residual = x0;
    TensorId x_in = o.rms_norm(x0, W(Lw(0, "input_layernorm.weight"), {H}), eps_, false, "in0");
    TensorId x_c = kNoTensor, x_s = kNoTensor;
    if (fuse_post) {
        std::tie(x_c, x_s) = row_q8(x_in, "in0q");
    }

    TensorId base_last_1 = kNoTensor, rms_last_1 = kNoTensor, q_last_1 = kNoTensor, x_tail = kNoTensor;
    const auto scale = o.constant(float(1.0 / std::sqrt(double(D))), {1}, "scale");
    const auto cos2 = o.reshape(cosv, {T, D / 2}, "cos2");
    const auto sin2 = o.reshape(sinv, {T, D / 2}, "sin2");
    const auto ms_scale = o.constant(float(1.0 / std::sqrt(double(MD))), {1}, "ms_scale");

    for (uint32_t L = 0; L < layers_; ++L) {
        const std::string p = "L" + std::to_string(L) + ".";
        // ---- Self-attention over ring KV cache + intra-block causal (fused QKV norm+RoPE+transpose+scale!)
        TensorId qsc, kb, vb;
        const auto qkv = fuse_post
            ? o.fp8_gemm(x_c, x_s, in(p + "qkv8", DType::F8, {(NH + 2 * KV) * D, H}),
                         in(p + "qkv8s", DType::F32, {(NH + 2 * KV) * D}), p + "qkv")
            : (w8_on_
                   ? o.fp8_linear(x_in, in(p + "qkv8", DType::F8, {(NH + 2 * KV) * D, H}),
                                  in(p + "qkv8s", DType::F32, {(NH + 2 * KV) * D}), p + "qkv")
                   : o.linear_bf16(x_in, W(p + "qkv_w", {(NH + 2 * KV) * D, H}), p + "qkv"));
        if (D == 128) {
            qsc = o.temp(p + "qsb", DType::BF16, {KV, G * T, D});
            kb = o.temp(p + "kt", DType::BF16, {KV, T, D});
            vb = o.temp(p + "vt", DType::BF16, {KV, T, D});
            const float qp[2] = {eps_, float(1.0 / std::sqrt(double(D)))};
            g.op("flashinfer_gaudi_dspine_qkv_prep_bf16_gaudi2",
                 {qkv, W(Lw(L, "self_attn.q_norm.weight"), {D}), W(Lw(L, "self_attn.k_norm.weight"), {D}), cos2, sin2},
                 {qsc, kb, vb}, qp, sizeof(qp));
        } else {
            const auto qkvs = o.split(qkv, 1, {NH * D, KV * D, KV * D}, p + "qkvs");
            const auto q = rope_full(o, o.rms_norm(o.reshape(qkvs[0], {T, NH, D}, p + "q3"),
                                                   W(Lw(L, "self_attn.q_norm.weight"), {D}), eps_, false, p + "qn"),
                                     cosv, sinv, D, p + "qr");
            const auto k = rope_full(o, o.rms_norm(o.reshape(qkvs[1], {T, KV, D}, p + "k3"),
                                                   W(Lw(L, "self_attn.k_norm.weight"), {D}), eps_, false, p + "kn"),
                                     cosv, sinv, D, p + "kr");
            const auto v = o.reshape(qkvs[2], {T, KV, D}, p + "v3");
            const auto q4 = o.reshape(o.transpose(q, {1, 0, 2}, p + "qt"), {KV, G * T, D}, p + "q4");
            kb = o.transpose(k, {1, 0, 2}, p + "kt");
            vb = o.transpose(v, {1, 0, 2}, p + "vt");
            qsc = o.cast(o.mul(o.cast(q4, DType::F32, p + "qf"), scale, p + "qm"), DType::BF16, p + "qsb");
        }

        TensorId kc, vc;
        if (Sb == ring_) {
            kc = in(p + "kc", DType::BF16, {KV, Sb, D});
            vc = in(p + "vc", DType::BF16, {KV, Sb, D});
        } else {
            std::vector<TensorId> kch(KV), vch(KV);
            for (uint64_t h = 0; h < KV; ++h) {
                kch[h] = in(p + "kc" + std::to_string(h), DType::BF16, {1, Sb, D});
                vch[h] = in(p + "vc" + std::to_string(h), DType::BF16, {1, Sb, D});
            }
            kc = o.concat(kch, 0, p + "kcc");
            vc = o.concat(vch, 0, p + "vcc");
        }

        TensorId hsum, mlp;
        if (fuse_attn) {
            const auto s1 = o.reshape(o.batch_gemm(qsc, kc, p + "sc", false, true, DType::BF16), {NH * T, Sb}, p + "s12");
            const auto s2 = o.reshape(o.batch_gemm(qsc, kb, p + "sn", false, true, DType::F32), {NH * T, T}, p + "s22");
            const auto p1 = o.temp(p + "p1", DType::BF16, {NH * T, Sb});
            const auto p2 = o.temp(p + "p2", DType::BF16, {NH * T, T});
            const auto inv_l = o.temp(p + "il", DType::F32, {NH * T, 1});
            g.op("flashinfer_gaudi_dspeed_attn_sm_bf16_gaudi2", {s1, s2, ring_mask2}, {p1, p2, inv_l});
            const auto o1 = o.reshape(o.batch_gemm(o.reshape(p1, {KV, G * T, Sb}, p + "p13"), vc, p + "oc", false, false, DType::F32),
                                      {NH, T, D}, p + "o13");
            const auto o2 = o.reshape(o.batch_gemm(o.reshape(p2, {KV, G * T, T}, p + "p23"), vb, p + "on", false, false, DType::F32),
                                      {NH, T, D}, p + "o23");
            const auto att_c = o.temp(p + "ac", DType::F8, {T, NH * D});
            const auto att_s = o.temp(p + "as", DType::F32, {T, 1});
            g.op("flashinfer_gaudi_dspeed_attn_merge_q8_bf16_gaudi2",
                 {o1, o2, o.reshape(inv_l, {NH, T, 1}, p + "il3")}, {att_c, att_s});
            const auto onq = o.fp8_gemm_add_rmsnorm_quant(
                att_c, att_s,
                in(p + "o8", DType::F8, {H, NH * D}), in(p + "o8s", DType::F32, {H}),
                residual, W(Lw(L, "post_attention_layernorm.weight"), {H}), eps_, p + "onq");
            hsum = onq.residual_out;
            const auto [act_c, act_s] = o.fp8_gemm_silu_mul_quant(
                onq.codes, onq.scale,
                in(p + "gu8", DType::F8, {2 * F, H}), in(p + "gu8s", DType::F32, {2 * F}), p + "gumq");
            mlp = o.fp8_gemm(act_c, act_s,
                             in(p + "dn8", DType::F8, {H, F}), in(p + "dn8s", DType::F32, {H}), p + "dn");
        } else {
            const auto s1 = o.add(o.reshape(o.batch_gemm(qsc, kc, p + "sc", false, true, DType::BF16), {KV, G, T, Sb}, p + "s14"),
                                  ring_mask, p + "s1m");
            const auto s2 = o.add(o.reshape(o.batch_gemm(qsc, kb, p + "sn", false, true, DType::F32), {KV, G, T, T}, p + "s24"),
                                  causal4, p + "s2m");
            const auto mx = o.binary("max", o.cast(o.reduce("max", s1, 3, p + "m1"), DType::F32, p + "m1f"),
                                     o.reduce("max", s2, 3, p + "m2"), p + "mm");
            const auto p1 = o.unary("exp", o.sub(s1, o.cast(mx, DType::BF16, p + "mb"), p + "d1"), p + "p1");
            const auto p2 = o.unary("exp", o.sub(s2, mx, p + "d2"), p + "p2");
            const auto lsum = o.add(o.cast(o.reduce("sum", p1, 3, p + "l1"), DType::F32, p + "l1f"),
                                    o.reduce("sum", p2, 3, p + "l2"), p + "l");
            const auto o1 = o.batch_gemm(o.reshape(p1, {KV, G * T, Sb}, p + "p13"), vc, p + "oc", false, false, DType::F32);
            const auto o2 = o.batch_gemm(o.cast(o.reshape(p2, {KV, G * T, T}, p + "p23"), DType::BF16, p + "p2b"),
                                         vb, p + "on", false, false, DType::F32);
            const auto att3 = o.div(o.add(o1, o2, p + "ao"), o.reshape(lsum, {KV, G * T, 1}, p + "l3"), p + "an");
            const auto att = o.reshape(o.transpose(o.reshape(o.cast(att3, DType::BF16, p + "attb"), {NH, T, D}, p + "a3"),
                                                   {1, 0, 2}, p + "at"), {T, NH * D}, p + "a2");

            // ---- O-proj + Residual + Post-Attn RMSNorm + MLP
            if (w8_on_) {
                const auto [att_c, att_s] = row_q8(att, p + "aq");
                const auto onq = o.fp8_gemm_add_rmsnorm_quant(
                    att_c, att_s,
                    in(p + "o8", DType::F8, {H, NH * D}), in(p + "o8s", DType::F32, {H}),
                    residual, W(Lw(L, "post_attention_layernorm.weight"), {H}), eps_, p + "onq");
                hsum = onq.residual_out;
                const auto [act_c, act_s] = o.fp8_gemm_silu_mul_quant(
                    onq.codes, onq.scale,
                    in(p + "gu8", DType::F8, {2 * F, H}), in(p + "gu8s", DType::F32, {2 * F}), p + "gumq");
                mlp = o.fp8_gemm(act_c, act_s,
                                 in(p + "dn8", DType::F8, {H, F}), in(p + "dn8s", DType::F32, {H}), p + "dn");
            } else {
                const auto attn = o.linear_bf16(att, W(Lw(L, "self_attn.o_proj.weight"), {H, NH * D}), p + "o");
                hsum = o.add(residual, attn, p + "h");
                const auto x2 = o.rms_norm(hsum, W(Lw(L, "post_attention_layernorm.weight"), {H}), eps_, false, p + "x2");
                const auto gu = o.linear_bf16(x2, W(p + "gu_w", {2 * F, H}), p + "gu");
                const auto act = o.temp(p + "act", DType::BF16, {T, F});
                g.op("flashinfer_gaudi_silu_and_mul_bf16_gaudi2", {gu}, {act});
                mlp = o.linear_bf16(act, W(Lw(L, "mlp.down_proj.weight"), {H, F}), p + "dn");
            }
        }

        // ---- CodeBridge + MS32v1 (fused Stage A, B, C & D TPC kernels -> exact match to drafter.py:500-534)
        const auto raw = o.temp(p + "raw", DType::BF16, {T, H});
        const auto normd = o.temp(p + "nb", DType::BF16, {T, H});
        const auto rms = o.temp(p + "rms", DType::F32, {T, 1});
        const auto ms = o.temp(p + "ms", DType::F32, {T, 1});
        {
            const float bn_p[2] = {1.0f / float(H), bridge_eps_};
            g.op("flashinfer_gaudi_dspine_bridge_norm_bf16_gaudi2", {hsum, mlp}, {raw, normd, rms, ms}, bn_p, sizeof(bn_p));
        }
        const auto proj = o.linear_bf16(normd, W("bridge.read." + std::to_string(L), {C, H}), p + "pj", DType::BF16);
        const auto codes = o.temp(p + "codes", DType::BF16, {T, C});
        {
            const float bc_p[2] = {sqrt_c, bridge_eps_};
            g.op("flashinfer_gaudi_dspine_bridge_codes_bf16_gaudi2", {proj, anchor_codes}, {codes}, bc_p, sizeof(bc_p));
        }

        TensorId msg_adj_1 = kNoTensor, qb_1 = kNoTensor;
        if (fuse_gate) {
            const auto packed = o.linear_bf16(codes, packed_w, p + "pk", DType::BF16);  // [T, 3R] BF16
            msg_adj_1 = o.temp(p + "mgb", DType::BF16, {S, R});
            g.op("flashinfer_gaudi_dspeed_bridge_gate_bf16_gaudi2", {packed, gate_b_bf}, {msg_adj_1});
            if (L + 1 == layers_) {
                const auto qall = o.split(packed, 1, {R, 2 * R}, p + "qsp")[0];
                qb_1 = o.cast(o.split(qall, 0, {1, S}, p + "qb1")[1], DType::F32, p + "qbf");
            }
        } else {
            const auto packed = o.linear_bf16(codes, packed_w, p + "pk", DType::F32);  // [T, 3R]
            const auto qsv = o.split(packed, 1, {R, R, R}, p + "qsv");
            qb_1 = o.split(qsv[0], 0, {1, S}, p + "qb1")[1];
            const auto sb_0 = o.split(qsv[1], 0, {S, 1}, p + "sb0")[0];
            const auto vb_0 = o.split(qsv[2], 0, {S, 1}, p + "vb0")[0];
            const auto gate = o.unary("sigmoid", o.add(o.add(qb_1, sb_0, p + "gs"), gate_b, p + "gsb"), p + "gt");
            msg_adj_1 = o.cast(o.mul(gate, vb_0, p + "mgf"), DType::BF16, p + "mgb");  // [S, R]
        }

        const bool use_fused_post = fuse_post && (L + 1 < layers_);
        const DType delta_dt = use_fused_post ? DType::BF16 : DType::F32;
        const auto delta_adj_1 = o.linear_bf16(msg_adj_1, W("bridge.write." + std::to_string(L), {H, R}), p + "da", delta_dt);

        TensorId delta_ms_1 = kNoTensor;
        if (is_ms32_) {
            const std::string msp = "dspeed.layers." + std::to_string(L) + ".";
            const auto mqkv = o.linear_bf16(codes, W(msp + "ms_qkv_w", {3 * RMS, C}), p + "mqkv", DType::F32);
            const auto msp3 = o.split(mqkv, 1, {RMS, RMS, RMS}, p + "ms3");
            const auto mq = o.transpose(o.reshape(msp3[0], {T, MH, MD}, p + "mq3"), {1, 0, 2}, p + "mqt");
            const auto mk = o.transpose(o.reshape(msp3[1], {T, MH, MD}, p + "mk3"), {1, 0, 2}, p + "mkt");
            const auto mv = o.transpose(o.reshape(msp3[2], {T, MH, MD}, p + "mv3"), {1, 0, 2}, p + "mvt");
            const auto msc = o.add(o.mul(o.batch_gemm(mq, mk, p + "mbg", false, true, DType::F32), ms_scale, p + "mssc"),
                                   in(msp + "ms_bias_baked", DType::F32, {MH, T, T}), p + "msb");
            const auto msm = o.softmax(msc, p + "msm");
            const auto mo = o.cast(o.reshape(o.transpose(o.batch_gemm(msm, mv, p + "mov", false, false, DType::F32),
                                                         {1, 0, 2}, p + "mot"), {T, RMS}, p + "mo2"), DType::BF16, p + "mob");
            const auto mo_1 = o.split(mo, 0, {1, S}, p + "mos")[1];
            delta_ms_1 = o.linear_bf16(mo_1, W(msp + "ms_write_w", {H, RMS}), p + "dms", delta_dt);
        }

        const auto next_nw = (L + 1 < layers_) ? W(Lw(L + 1, "input_layernorm.weight"), {H}) : W("norm.weight", {H});
        if (use_fused_post) {
            const auto out = o.temp(p + "out", DType::BF16, {T, H});
            const auto xc = o.temp(p + "xc", DType::F8, {T, H});
            const auto xs = o.temp(p + "xs", DType::F32, {T, 1});
            const float bp_p[2] = {1.0f / float(H), eps_};
            g.op("flashinfer_gaudi_dspeed_bridge_post_q8_bf16_gaudi2",
                 {raw, delta_ms_1, delta_adj_1, rms, next_nw}, {out, xc, xs}, bp_p, sizeof(bp_p));
            residual = out;
            x_c = xc;
            x_s = xs;
        } else {
            const auto f = o.cast(raw, DType::F32, p + "f");
            const auto f_sp = o.split(f, 0, {1, S}, p + "fsp");
            const auto rms_1 = o.split(rms, 0, {1, S}, p + "rmssp")[1];  // [S, 1]
            TensorId base_cur_1 = f_sp[1];
            if (is_ms32_) base_cur_1 = o.add(f_sp[1], o.mul(rms_1, delta_ms_1, p + "rdms"), p + "bcur");
            const auto out_1 = o.add(base_cur_1, o.mul(rms_1, delta_adj_1, p + "rda"), p + "o1");
            if (L + 1 < layers_) {
                const auto out = o.cast(o.concat({f_sp[0], out_1}, 0, p + "ocat"), DType::BF16, p + "out");
                residual = out;
                x_in = o.rms_norm(out, next_nw, eps_, false, p + "next");
            } else {
                x_tail = o.rms_norm(o.cast(out_1, DType::BF16, p + "o1b"), next_nw, eps_, false, p + "next");
                base_last_1 = base_cur_1;
                rms_last_1 = rms_1;
                q_last_1 = qb_1;
            }
        }
    }

    // ---- Algebraic PreFGCB Tail (exact match to drafter.py:536-548; out_nw pushed into base & w4 + BF16 B!)
    const auto head_w = in("head_w", DType::BF16, {SV, H});
    TensorId logits;
    if (lm8_on_) {
        const auto [rc, rs] = (H % 64 == 0) ? row_q8(x_tail, "rq") : o.quantize(x_tail, "rq");
        logits = o.fp8_gemm(rc, rs, in("head8", DType::F8, {SV, H}), in("head8s", DType::F32, {SV}), "lg");
    } else {
        logits = o.linear_bf16(x_tail, head_w, "lg", DType::F32);
    }
    const auto cand_loc = o.topk2(logits, uint32_t(K), kTopkChunk,
                                  in("tk_consts", DType::I32, {SV + 2 * S}), "tk").second;  // [S, K] I32
    const auto cand_flat = o.reshape(cand_loc, {S * K}, "cflat");
    TensorId cand_global = cand_loc;
    if (use_short_) {
        const auto sid2 = o.reshape(in("short_ids", DType::I32, {SV}), {SV, 1}, "sid2");
        cand_global = o.reshape(o.gather_rows(sid2, cand_flat, "cg_g"), {S, K}, "cg");
    }

    const auto w_cand = o.reshape(o.gather_rows(head_w, cand_flat, "wc_g"), {S, K, H}, "wc3");
    const auto out_nw_f = o.cast(W("norm.weight", {H}), DType::F32, "nwf");
    const auto base_scaled = o.cast(o.mul(base_last_1, out_nw_f, "bsf"), DType::BF16, "bsb");  // [S, H] BF16
    const auto base_bf = o.cast(base_last_1, DType::BF16, "baseb");                            // [S, H] BF16

    // A [S, K] F32 = bmm(w_cand, (base * out_nw).unsqueeze(-1)).squeeze(-1)
    const auto A_t = o.reshape(o.batch_gemm(w_cand, o.reshape(base_scaled, {S, H, 1}, "base3"), "A_bg", false, false, DType::F32),
                               {S, K}, "A_out");
    // B [S, K, R] BF16 = w_cand @ (out_nw[:, None] * feat_write_w[4])  (half PCIe D2H + half host L2!)
    const auto w4 = W("bridge.write." + std::to_string(layers_ - 1), {H, R});
    const auto w4_scaled = o.cast(o.mul(o.cast(w4, DType::F32, "w4f"),
                                        o.reshape(out_nw_f, {H, 1}, "nwf2"), "w4sf"), DType::BF16, "w4sb");
    const auto B_flat = o.temp("B_flat", DType::BF16, {S * K, R});
    g.gemm(o.reshape(w_cand, {S * K, H}, "wc2"), w4_scaled, B_flat, false, false);
    const auto B_t = o.reshape(B_flat, {S, K, R}, "B_out");
    // bn2 [S, 1] F32 = sum(base^2, dim=-1)
    const auto bn2_t = o.reduce("sum", o.mul(base_last_1, base_last_1, "b2"), 1, "bn2_out");
    // bw4 [S, R] F32 = base_bf @ feat_write_w[4]
    const auto bw4_t = o.temp("bw4_out", DType::F32, {S, R});
    g.gemm(base_bf, w4, bw4_t, false, false);

    output(g, "cand_g", cand_global);
    output(g, "q_last", q_last_1);
    output(g, "rms_last", rms_last_1);
    output(g, "A", A_t);
    output(g, "B", B_t);
    output(g, "bn2", bn2_t);
    output(g, "bw4", bw4_t);

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

void DSpeed::enqueue_pre_fgcb(int32_t anchor, uint32_t pos) {
    if (pos + kBlock > max_ctx_) throw std::out_of_range("dspeed: context full");
    flush_pending();
    pre_ready_ = false;
    const uint64_t H = hidden_, NH = heads_, KV = kv_heads_, D = head_dim_, F = inter_, R2 = D / 2;
    const uint64_t q_r = NH * D, qkv_r = q_r + 2 * KV * D;
    const uint64_t qkv_layer = qkv_r * H * 2;
    const uint64_t gu_layer = 2 * F * H * 2;
    const uint32_t sb = active_sb();

    // Pack control block into disjoint kCtlStage region of staging_ (zero collision with kIdxStage / per-slot pre_out)
    auto* c = staging_.as<uint8_t>() + kCtlStage;
    auto* ids = reinterpret_cast<int32_t*>(c);
    ids[0] = anchor;
    for (uint32_t t = 1; t < kBlock; ++t) ids[t] = mask_token_;
    *reinterpret_cast<int32_t*>(c + 256) = anchor;
    *reinterpret_cast<float*>(c + 512) = float(pos) - 1.0f;
    auto* lo = reinterpret_cast<float*>(c + 768);
    for (uint32_t t = 0; t < kBlock; ++t) {
        const int64_t l = window_ ? std::max<int64_t>(0, int64_t(pos + t) - int64_t(window_) + 1) : 0;
        lo[t] = float(l);
    }
    auto* sp = reinterpret_cast<float*>(c + 4096);
    for (uint32_t i = 0; i < sb; ++i) sp[i] = float(slot_pos_[i]);
    stream_.upload(staging_, kCtlStage, ctl_, 0, 4096 + uint64_t(sb) * 4);

    auto& r = block_recipe(sb);
    const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
    if (block_bind_.empty() || block_bind_sb_ != sb) {
        block_bind_sb_ = sb;
        block_bind_ = {
            {"cos", &cos_tab_, 0},
            {"sin", &sin_tab_, 0},
            {"ids", &ctl_, 0},
            {"anchor", &ctl_, 256},
            {"posm1", &ctl_, 512},
            {"lo", &ctl_, 768},
            {"sp", &ctl_, 4096},
            tw_.bind("embed", "embed"),
            w_.bind("bridge.codebook", "bridge.codebook"),
            w_.bind("bridge.packed", "bridge.packed"),
            w_.bind("bridge.gate.bias", "bridge.gate.bias"),
            w_.bind("norm.weight", "norm.weight"),
            {"tk_consts", &topk_aux_, 0},
            {"cand_g", &pre_out_, pre_lay.off_cand},
            {"q_last", &pre_out_, pre_lay.off_q},
            {"rms_last", &pre_out_, pre_lay.off_rms},
            {"A", &pre_out_, pre_lay.off_A},
            {"B", &pre_out_, pre_lay.off_B},
            {"bn2", &pre_out_, pre_lay.off_bn2},
            {"bw4", &pre_out_, pre_lay.off_bw4},
        };
        for (const auto& t : r.tensors()) {
            if (t.name == "causal") { block_bind_.push_back({"causal", &causal_, 0}); break; }
        }
        if (is_ms32_) block_bind_.push_back(w_.bind("dspeed.pos_emb_w", "dspeed.pos_emb_w"));
        if (use_short_) {
            block_bind_.push_back({"head_w", &head_w_, 0});
            block_bind_.push_back(w_.bind("short_ids", "dspeed.short_ids"));
        } else {
            block_bind_.push_back(tw_.bind("head_w", "lm_head"));
        }
        if (lm8_on_) {
            block_bind_.push_back({"head8", &head8_, 0});
            block_bind_.push_back({"head8s", &head8s_, 0});
        }
        for (uint32_t L = 0; L < layers_; ++L) {
            const std::string p = "L" + std::to_string(L) + ".";
            if (w8_on_) {
                block_bind_.push_back({p + "qkv8", &qkv8_, uint64_t(L) * qkv_r * H});
                block_bind_.push_back({p + "qkv8s", &qkv8s_, uint64_t(L) * qkv_r * 4});
                block_bind_.push_back({p + "o8", &o8_, uint64_t(L) * H * q_r});
                block_bind_.push_back({p + "o8s", &o8s_, uint64_t(L) * H * 4});
                block_bind_.push_back({p + "gu8", &gu8_, uint64_t(L) * 2 * F * H});
                block_bind_.push_back({p + "gu8s", &gu8s_, uint64_t(L) * 2 * F * 4});
                block_bind_.push_back({p + "dn8", &dn8_, uint64_t(L) * H * F});
                block_bind_.push_back({p + "dn8s", &dn8s_, uint64_t(L) * H * 4});
            } else {
                block_bind_.push_back({p + "qkv_w", &qkv_w_, L * qkv_layer});
                block_bind_.push_back({p + "gu_w", &gu_w_, L * gu_layer});
                block_bind_.push_back(w_.bind(Lw(L, "self_attn.o_proj.weight"), Lw(L, "self_attn.o_proj.weight")));
                block_bind_.push_back(w_.bind(Lw(L, "mlp.down_proj.weight"), Lw(L, "mlp.down_proj.weight")));
            }
            if (sb == ring_) {
                block_bind_.push_back({p + "kc", &k_cache_[L], 0});
                block_bind_.push_back({p + "vc", &v_cache_[L], 0});
            } else {
                for (uint64_t h = 0; h < KV; ++h) {
                    const uint64_t hoff = h * uint64_t(ring_) * D * 2;
                    block_bind_.push_back({p + "kc" + std::to_string(h), &k_cache_[L], hoff});
                    block_bind_.push_back({p + "vc" + std::to_string(h), &v_cache_[L], hoff});
                }
            }
            block_bind_.push_back(w_.bind(Lw(L, "input_layernorm.weight"), Lw(L, "input_layernorm.weight")));
            block_bind_.push_back(w_.bind(Lw(L, "self_attn.q_norm.weight"), Lw(L, "self_attn.q_norm.weight")));
            block_bind_.push_back(w_.bind(Lw(L, "self_attn.k_norm.weight"), Lw(L, "self_attn.k_norm.weight")));
            block_bind_.push_back(w_.bind(Lw(L, "post_attention_layernorm.weight"), Lw(L, "post_attention_layernorm.weight")));
            block_bind_.push_back(w_.bind("bridge.read." + std::to_string(L), "bridge.read." + std::to_string(L)));
            block_bind_.push_back(w_.bind("bridge.write." + std::to_string(L), "bridge.write." + std::to_string(L)));
            if (is_ms32_) {
                const std::string msp = "dspeed.layers." + std::to_string(L) + ".";
                block_bind_.push_back(w_.bind(msp + "ms_qkv_w", msp + "ms_qkv_w"));
                block_bind_.push_back(w_.bind(msp + "ms_write_w", msp + "ms_write_w"));
                block_bind_.push_back(w_.bind(msp + "ms_bias_baked", msp + "ms_bias_baked"));
            }
        }
    }
    block_bind_[0].offset = uint64_t(pos) * R2 * 4;
    block_bind_[1].offset = uint64_t(pos) * R2 * 4;

    if (!ev0_) {
        ev0_ = std::make_unique<Event>(dev_);
        ev1_ = std::make_unique<Event>(dev_);
        pre_ev_ = std::make_unique<Event>(dev_);
    }
    ev0_->record(stream_);
    r.enqueue(stream_, block_bind_);
    ev1_->record(stream_);
    stream_.download(pre_out_, 0, staging_, pre_out_stage_off(active_), pre_lay.total);
    pre_ev_->record(stream_);
    pre_in_flight_ = true;
    pre_slot_ = active_;
    pre_anchor_ = anchor;
    pre_pos_ = pos;
}

void DSpeed::run_pre_fgcb_to_staging(int32_t anchor, uint32_t pos) {
    if (pre_in_flight_ && pre_slot_ == active_ && pre_anchor_ == anchor && pre_pos_ == pos) {
        flush_pending();
        pre_ready_ = false;
        return;
    }
    if (pre_ready_ && pre_ready_anchor_ == anchor && pre_ready_pos_ == pos) {
        if (active_ >= kMaxStagedSlots) {
            const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
            std::memcpy(staging_.as<uint8_t>(), pre_saved_.data(), pre_lay.total);
        }
        pre_ready_ = false;
        return;
    }
    enqueue_pre_fgcb(anchor, pos);
    flush_pending();
    pre_ready_ = false;
}

DSpeed::PreFGCBOut DSpeed::run_pre_fgcb(int32_t anchor, uint32_t pos) {
    run_pre_fgcb_to_staging(anchor, pos);
    const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
    const uint8_t* base = staging_.as<uint8_t>() + pre_out_stage_off(active_);
    PreFGCBOut out;
    out.cand_g.assign(reinterpret_cast<const int32_t*>(base + pre_lay.off_cand),
                      reinterpret_cast<const int32_t*>(base + pre_lay.off_cand) + kSMax * kTopK);
    out.q_last.assign(reinterpret_cast<const float*>(base + pre_lay.off_q),
                      reinterpret_cast<const float*>(base + pre_lay.off_q) + kSMax * rank_);
    out.rms_last.assign(reinterpret_cast<const float*>(base + pre_lay.off_rms),
                        reinterpret_cast<const float*>(base + pre_lay.off_rms) + kSMax);
    out.A.assign(reinterpret_cast<const float*>(base + pre_lay.off_A),
                 reinterpret_cast<const float*>(base + pre_lay.off_A) + kSMax * kTopK);
    const uint64_t nb = uint64_t(kSMax) * kTopK * rank_;
    out.B_f32.resize(nb);
    const auto* b16 = reinterpret_cast<const uint16_t*>(base + pre_lay.off_B);
    for (uint64_t i = 0; i < nb; ++i) out.B_f32[i] = from_bf16(b16[i]);
    out.bn2.assign(reinterpret_cast<const float*>(base + pre_lay.off_bn2),
                   reinterpret_cast<const float*>(base + pre_lay.off_bn2) + kSMax);
    out.bw4.assign(reinterpret_cast<const float*>(base + pre_lay.off_bw4),
                   reinterpret_cast<const float*>(base + pre_lay.off_bw4) + kSMax * rank_);
    return out;
}

void DSpeed::build_tree_metadata(std::span<const int32_t> parents,
                                 std::span<const int32_t> depths,
                                 std::span<const int32_t> ranks,
                                 std::vector<std::vector<int32_t>>& children,
                                 std::vector<int32_t>& meta_i32,
                                 std::vector<float>& anc_mask) {
    const int N = int(parents.size());
    if (N < 1 || N > int(kMaxTree) || int(depths.size()) != N || int(ranks.size()) != N)
        throw std::invalid_argument("dspeed: build_tree_metadata invalid node count");
    children.assign(size_t(N), {});
    meta_i32.assign(size_t(7 * N), 0);
    anc_mask.assign(size_t(N * N), -1.0e30f);

    for (int u = 1; u < N; ++u) children[parents[u]].push_back(u);
    for (int u = 0; u < N; ++u) {
        if (children[u].size() > 1) {
            std::sort(children[u].begin(), children[u].end(),
                      [&](int32_t a, int32_t b) { return ranks[a] < ranks[b]; });
        }
    }

    int sub_sz[kMaxTree];
    for (int u = 0; u < N; ++u) sub_sz[u] = 1;
    for (int u = N - 1; u >= 1; --u) sub_sz[parents[u]] += sub_sz[u];

    // Lightest-first DFS guarantees at most floor(log2(N)) <= 6 active stack slots for ANY N<=64 tree!
    // Heaviest child is pushed FIRST (with free_sl = sl) so it runs LAST and frees sl before descending.
    // Lightest child is pushed LAST (with ls = -1) so it inherits live register state with zero load.
    int32_t dfs_order[kMaxTree], load_slot[kMaxTree], save_slot[kMaxTree];
    std::vector<int32_t> free_slots;
    free_slots.reserve(kMaxDfsSlots);
    for (int s = int(kMaxDfsSlots) - 1; s >= 0; --s) free_slots.push_back(s);

    struct Frame { int32_t u, ls, free_sl; };
    std::vector<Frame> stack;
    stack.reserve(size_t(N));
    stack.push_back({0, -1, -1});
    int step_idx = 0;
    while (!stack.empty()) {
        const Frame fr = stack.back();
        stack.pop_back();
        dfs_order[step_idx] = fr.u;
        load_slot[step_idx] = fr.ls;
        if (fr.free_sl >= 0) free_slots.push_back(fr.free_sl);

        const auto& ch = children[fr.u];
        if (ch.size() == 1) {
            save_slot[step_idx] = -1;
            stack.push_back({ch[0], -1, -1});
        } else if (ch.size() >= 2) {
            std::vector<int32_t> sorted(ch.begin(), ch.end());
            std::sort(sorted.begin(), sorted.end(), [&](int32_t a, int32_t b) {
                return sub_sz[a] > sub_sz[b];
            });
            if (free_slots.empty()) throw std::runtime_error("dspeed: DFS stack exceeded kMaxDfsSlots");
            const int32_t sl = free_slots.back();
            free_slots.pop_back();
            save_slot[step_idx] = sl;
            // Heaviest child (sorted[0]) pushed first -> runs last and frees `sl`
            stack.push_back({sorted[0], sl, sl});
            // Middle children run after lightest, loading `sl` without freeing it
            for (size_t i = 1; i + 1 < sorted.size(); ++i) {
                stack.push_back({sorted[i], sl, -1});
            }
            // Lightest child (sorted.back()) pushed last -> runs next directly on live state
            stack.push_back({sorted.back(), -1, -1});
        } else {
            save_slot[step_idx] = -1;
        }
        ++step_idx;
    }

    // Exact 4-tap causal conv1d ancestor indices into [conv_in[0..2], raw_qkv[0..N-1]] of length 3 + N
    auto back = [&](int32_t idx) -> int32_t {
        if (idx >= 3) {
            const int32_t u = idx - 3;
            return (u == 0) ? 2 : (3 + parents[u]);
        }
        return (idx > 0) ? (idx - 1) : 0;
    };
    for (int u = 0; u < N; ++u) {
        const int32_t w2 = back(3 + u);
        const int32_t w1 = back(w2);
        const int32_t w0 = back(w1);
        meta_i32[0 * N + u] = depths[u];
        meta_i32[1 * N + u] = w0;
        meta_i32[2 * N + u] = w1;
        meta_i32[3 * N + u] = w2;
        meta_i32[4 * N + u] = dfs_order[u];
        meta_i32[5 * N + u] = load_slot[u];
        meta_i32[6 * N + u] = save_slot[u];
    }

    // Exact ancestor mask [N, N] (0.0f if k is ancestor of u or k == u, else -1e30f)
    uint64_t anc_bits[kMaxTree];
    for (int u = 0; u < N; ++u) {
        anc_bits[u] = (1ull << u);
        if (parents[u] >= 0) anc_bits[u] |= anc_bits[parents[u]];
        for (int k = 0; k < N; ++k)
            anc_mask[u * N + k] = ((anc_bits[u] >> k) & 1ull) ? 0.0f : -1e30f;
    }
}

void DSpeed::build_tree_metadata(const std::array<int32_t, kBlock>& parents,
                                 const std::array<int32_t, kBlock>& depths,
                                 const std::array<int32_t, kBlock>& ranks,
                                 std::array<std::vector<int32_t>, kBlock>& children,
                                 std::array<int32_t, 7 * kBlock>& meta_i32,
                                 std::array<float, kBlock * kBlock>& anc_mask) {
    std::vector<std::vector<int32_t>> ch_v;
    std::vector<int32_t> meta_v;
    std::vector<float> anc_v;
    build_tree_metadata(std::span<const int32_t>(parents), std::span<const int32_t>(depths),
                        std::span<const int32_t>(ranks), ch_v, meta_v, anc_v);
    for (size_t u = 0; u < kBlock; ++u) children[u] = std::move(ch_v[u]);
    std::copy(meta_v.begin(), meta_v.end(), meta_i32.begin());
    std::copy(anc_v.begin(), anc_v.end(), anc_mask.begin());
}

static inline float ld1_to_f32(float v) { return v; }
static inline float ld1_to_f32(uint16_t v) { return from_bf16(v); }

#if defined(__x86_64__)
__attribute__((target("avx2,fma")))
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.0f);
    const __m256 hi = _mm256_set1_ps(88.0f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 t = _mm256_mul_ps(x, log2e);
    const __m256 nf = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(t, nf);
    __m256 p = _mm256_set1_ps(0.0096181291f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0555041087f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265070f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931471806f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i ni = _mm256_add_epi32(_mm256_cvtps_epi32(nf), _mm256_set1_epi32(127));
    const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(ni, 23));
    return _mm256_mul_ps(p, pow2);
}

__attribute__((target("avx2,fma")))
static inline float hsum_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
static inline __m256 ld8_to_f32(const float* p) { return _mm256_loadu_ps(p); }

__attribute__((target("avx2,fma")))
static inline __m256 ld8_to_f32(const uint16_t* p) {
    const __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16));
}

template <typename BT>
__attribute__((target("avx2,fma")))
static void fgcb_step_avx2(const float* sp, const float* vp, const float* qj, const float* gb,
                           const float* bw4, const float* wd, const float* Aj, const BT* Bj,
                           float* mp, uint32_t R, uint32_t K, float rms_j, float bn2_j,
                           float inv_h, float eps, float inv_t, float* lg_c, float& max_v) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_zero = _mm256_set1_ps(-0.0f);
    __m256 v_cross = _mm256_setzero_ps();
    __m256 v_mw4m = _mm256_setzero_ps();
    uint32_t r = 0;
    for (; r + 8 <= R; r += 8) {
        const __m256 z = _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(qj + r), _mm256_loadu_ps(sp + r)),
                                       _mm256_loadu_ps(gb + r));
        const __m256 nz = _mm256_xor_ps(z, neg_zero);
        const __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(nz)));
        const __m256 mv = _mm256_mul_ps(sig, _mm256_loadu_ps(vp + r));
        _mm256_storeu_ps(mp + r, mv);
        v_cross = _mm256_fmadd_ps(_mm256_loadu_ps(bw4 + r), mv, v_cross);
        v_mw4m = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(wd + r), mv), mv, v_mw4m);
    }
    float cross = hsum_avx2(v_cross), m_w4_m = hsum_avx2(v_mw4m);
    for (; r < R; ++r) {
        const float z = qj[r] + sp[r] + gb[r];
        const float mv = (1.0f / (1.0f + std::exp(-z))) * vp[r];
        mp[r] = mv;
        cross += bw4[r] * mv;
        m_w4_m += wd[r] * mv * mv;
    }
    const float u_norm2 = std::max(bn2_j + 2.0f * rms_j * cross + rms_j * rms_j * m_w4_m, 1e-6f);
    const float scale_lg = (1.0f / std::sqrt(u_norm2 * inv_h + eps)) * inv_t;

    max_v = -1e30f;
    uint32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        const BT* b0 = Bj + uint64_t(k + 0) * R;
        const BT* b1 = Bj + uint64_t(k + 1) * R;
        const BT* b2 = Bj + uint64_t(k + 2) * R;
        const BT* b3 = Bj + uint64_t(k + 3) * R;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        uint32_t j = 0;
        for (; j + 8 <= R; j += 8) {
            const __m256 m8 = _mm256_loadu_ps(mp + j);
            a0 = _mm256_fmadd_ps(ld8_to_f32(b0 + j), m8, a0);
            a1 = _mm256_fmadd_ps(ld8_to_f32(b1 + j), m8, a1);
            a2 = _mm256_fmadd_ps(ld8_to_f32(b2 + j), m8, a2);
            a3 = _mm256_fmadd_ps(ld8_to_f32(b3 + j), m8, a3);
        }
        float d[4] = {hsum_avx2(a0), hsum_avx2(a1), hsum_avx2(a2), hsum_avx2(a3)};
        for (; j < R; ++j) {
            d[0] += ld1_to_f32(b0[j]) * mp[j]; d[1] += ld1_to_f32(b1[j]) * mp[j];
            d[2] += ld1_to_f32(b2[j]) * mp[j]; d[3] += ld1_to_f32(b3[j]) * mp[j];
        }
        for (int u = 0; u < 4; ++u) {
            const float v = (Aj[k + u] + rms_j * d[u]) * scale_lg;
            lg_c[k + u] = v;
            if (v > max_v) max_v = v;
        }
    }
    for (; k < K; ++k) {
        const BT* brow = Bj + uint64_t(k) * R;
        float dot = 0.0f;
        for (uint32_t j = 0; j < R; ++j) dot += ld1_to_f32(brow[j]) * mp[j];
        const float v = (Aj[k] + rms_j * dot) * scale_lg;
        lg_c[k] = v;
        if (v > max_v) max_v = v;
    }
}
#endif

template <typename BT>
DSpeed::TreeDraft DSpeed::build_tree_from_raw(int32_t anchor, const int32_t* cand_g, const float* q_last,
                                              const float* rms_last, const float* A, const BT* B_ptr,
                                              const float* bn2, const float* bw4_all,
                                              bool sample_mode, float temperature,
                                              std::mt19937_64* rng, const float* explicit_rand_u,
                                              int top_k, float top_p, float min_p,
                                              uint32_t tree_nodes) const {
    const auto t0 = std::chrono::steady_clock::now();
    static const bool no_filter = std::getenv("G2E_DSPEED_NO_FILTER") != nullptr;
    if (tree_nodes < 1 || tree_nodes > kMaxTree)
        throw std::invalid_argument("dspeed: tree_nodes out of range [1..64]");
    const uint32_t N = tree_nodes;
    constexpr uint32_t S_MAX = kSMax, K = kTopK, M = kMTop;
    const uint32_t MF = N * M;
    const uint32_t R = rank_;
    const float inv_t = sample_mode ? (1.0f / std::max(temperature, 1e-5f)) : 1.0f;
    const float br_dec = branch_decay_;
    const float inv_h = 1.0f / float(hidden_);
    const bool do_filter = sample_mode && !no_filter && (top_k > 0 || top_p < 1.0f || min_p > 0.0f);
    const uint32_t eff_k = (top_k > 0) ? std::min<uint32_t>(uint32_t(top_k), K) : K;
#if defined(__x86_64__)
    static const bool has_avx2_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif

    // Frontier arrays
    float f_score[kMaxF];
    int32_t f_tok[kMaxF], f_par[kMaxF], f_dep[kMaxF], f_ontr[kMaxF], f_rank[kMaxF];
    std::fill(f_score, f_score + MF, -1.0f);

    // Random draws for sample_mode
    float ru_buf[kMaxF];
    const float* ru = explicit_rand_u;
    if (sample_mode && !ru) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        if (rng) {
            for (uint32_t i = 0; i < MF; ++i) ru_buf[i] = dist(*rng);
        } else {
            thread_local std::mt19937_64 fallback_rng(42);
            for (uint32_t i = 0; i < MF; ++i) ru_buf[i] = dist(fallback_rng);
        }
        ru = ru_buf;
    }

    TreeDraft out;
    out.nodes = N;
    out.tokens.assign(N, 0);
    out.parents.assign(N, -1);
    out.depths.assign(N, 0);
    out.ranks.assign(N, 0);
    out.cand_g.assign(cand_g, cand_g + S_MAX * K);
    out.out_q.assign(N * K, 0.0f);
    out.tokens[0] = anchor;
    out.parents[0] = -1;
    out.depths[0] = 0;
    out.ranks[0] = 0;

    int32_t cur_tok = anchor;
    int32_t cur_dep = 0;
    float cur_score = 1.0f;
    int32_t cur_ontr = 1;

    alignas(64) float m_vec[512];  // R == 512
    std::vector<float> m_dyn;
    float* mp = (R <= 512) ? m_vec : (m_dyn.resize(R), m_dyn.data());

    for (uint32_t step = 0; step < N; ++step) {
        if (step < N - 1 && uint32_t(cur_dep) < S_MAX) {
            const float* sp = cb_s_host_.data() + uint64_t(cur_tok) * R;
            const float* vp = cb_v_host_.data() + uint64_t(cur_tok) * R;
            const float* qj = q_last + uint64_t(cur_dep) * R;
            const float* gb = gate_bias_host_.data();
            const float* bw4 = bw4_all + uint64_t(cur_dep) * R;
            const float* wd = w4_diag_host_.data();
            const float rms_j = rms_last[cur_dep];
            const float bn2_j = bn2[cur_dep];
            const float* Aj = A + uint64_t(cur_dep) * K;
            const BT* Bj = B_ptr + uint64_t(cur_dep) * K * R;

            float lg_c[K];
            float max_v = -1e30f;
#if defined(__x86_64__)
            if (has_avx2_fma) {
                fgcb_step_avx2(sp, vp, qj, gb, bw4, wd, Aj, Bj, mp, R, K, rms_j, bn2_j, inv_h, eps_, inv_t, lg_c, max_v);
            } else
#endif
            {
                float cross = 0.0f, m_w4_m = 0.0f;
                for (uint32_t r = 0; r < R; ++r) {
                    const float z = qj[r] + sp[r] + gb[r];
                    const float sig = 1.0f / (1.0f + std::exp(-z));
                    const float mv = sig * vp[r];
                    mp[r] = mv;
                    cross += bw4[r] * mv;
                    m_w4_m += wd[r] * mv * mv;
                }
                const float u_norm2 = std::max(bn2_j + 2.0f * rms_j * cross + rms_j * rms_j * m_w4_m, 1e-6f);
                const float scale_lg = (1.0f / std::sqrt(u_norm2 * inv_h + eps_)) * inv_t;
                for (uint32_t k = 0; k < K; ++k) {
                    const BT* brow = Bj + uint64_t(k) * R;
                    float dot = 0.0f;
                    for (uint32_t r = 0; r < R; ++r) dot += ld1_to_f32(brow[r]) * mp[r];
                    const float v = (Aj[k] + rms_j * dot) * scale_lg;
                    lg_c[k] = v;
                    if (v > max_v) max_v = v;
                }
            }

            float q_c[K];
            float ex_sum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                q_c[k] = std::exp(lg_c[k] - max_v);
                ex_sum += q_c[k];
            }
            const float inv_sum = 1.0f / ex_sum;
            for (uint32_t k = 0; k < K; ++k) q_c[k] *= inv_sum;

            // Align proposal distribution q_c with target's (top_k, top_p, min_p) support in sample_mode.
            // 100% strictly lossless: out_q stores the exact filtered q_c consumed by verify_tree_exact_lossless.
            float max_q = 0.0f;
            if (do_filter) {
                uint32_t ord[K];
                for (uint32_t k = 0; k < K; ++k) ord[k] = k;
                std::sort(ord, ord + K, [&](uint32_t a, uint32_t b) {
                    return q_c[a] > q_c[b] || (q_c[a] == q_c[b] && a < b);
                });
                const float pmax = q_c[ord[0]];
                float before = 0.0f, kept = 0.0f;
                for (uint32_t rk = 0; rk < K; ++rk) {
                    const uint32_t j = ord[rk];
                    const float pj = q_c[j];
                    const bool keep = (rk == 0) ||
                                      (rk < eff_k && before <= top_p && (min_p <= 0.0f || pj >= min_p * pmax));
                    before += pj;
                    if (keep) kept += pj;
                    else q_c[j] = 0.0f;
                }
                const float inv_kept = (kept > 0.0f) ? (1.0f / kept) : 1.0f;
                for (uint32_t k = 0; k < K; ++k) q_c[k] *= inv_kept;
                max_q = q_c[ord[0]];
            } else {
                for (uint32_t k = 0; k < K; ++k)
                    if (q_c[k] > max_q) max_q = q_c[k];
            }
            float* oq = out.out_q.data() + uint64_t(step) * K;
            std::memcpy(oq, q_c, sizeof(q_c));

            float rem_q[K];
            std::memcpy(rem_q, q_c, sizeof(q_c));
            float rem_sum = 1.0f;
            float prev_sc = 1e9f;
            const int32_t* cj = cand_g + uint64_t(cur_dep) * K;

            for (uint32_t r = 0; r < M; ++r) {
                if (r > 0 && rem_sum <= 1e-12f) break;
                uint32_t idx_r = 0;
                if (sample_mode) {
                    const float u_r = ru[step * M + r] * rem_sum;
                    float cdf = 0.0f;
                    bool found = false;
                    for (uint32_t k = 0; k < K; ++k) {
                        cdf += rem_q[k];
                        if (cdf >= u_r && rem_q[k] > 0.0f) {
                            idx_r = k;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        float bv = -1.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            if (rem_q[k] > bv) { bv = rem_q[k]; idx_r = k; }
                        }
                    }
                } else {
                    float bv = -1.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        if (rem_q[k] > bv) { bv = rem_q[k]; idx_r = k; }
                    }
                }

                const float prob_r = rem_q[idx_r];
                rem_q[idx_r] = 0.0f;
                const float rem_sum_next = std::max(rem_sum - prob_r, 0.0f);

                const int32_t is_tr = (cur_ontr == 1 && r == 0) ? 1 : 0;
                const float dec = (cur_ontr == 1) ? 1.0f : br_dec;
                float sc_raw;
                if (sample_mode) {
                    const float eff_p = (r == 0)
                        ? (trunk_floor_ + trunk_slope_ * max_q)
                        : ((1.0f - trunk_floor_) - trunk_slope_ * max_q) * (prob_r / std::max(rem_sum, 1e-6f));
                    sc_raw = cur_score * eff_p * dec;
                } else {
                    sc_raw = cur_score * prob_r * dec;
                }
                const float sc_r = std::max(std::min(sc_raw, prev_sc * 0.9999f), 1e-12f * float(M - r));
                prev_sc = sc_r;
                rem_sum = rem_sum_next;

                const uint32_t f_idx = step * M + r;
                f_score[f_idx] = sc_r;
                f_tok[f_idx] = cj[idx_r];
                f_par[f_idx] = int32_t(step);
                f_dep[f_idx] = cur_dep + 1;
                f_ontr[f_idx] = is_tr;
                f_rank[f_idx] = int32_t(r);
            }
        }

        if (step < N - 1) {
            const uint32_t f_lim = (step + 1) * M;
            uint32_t best_f = 0;
            float best_sc = f_score[0];
            for (uint32_t i = 1; i < f_lim; ++i) {
                if (f_score[i] > best_sc) {
                    best_sc = f_score[i];
                    best_f = i;
                }
            }
            f_score[best_f] = -1.0f;

            const uint32_t next_node = step + 1;
            cur_tok = f_tok[best_f];
            cur_dep = f_dep[best_f];
            cur_ontr = f_ontr[best_f];
            cur_score = best_sc;

            out.tokens[next_node] = cur_tok;
            out.parents[next_node] = f_par[best_f];
            out.depths[next_node] = cur_dep;
            out.ranks[next_node] = f_rank[best_f];
        }
    }

    build_tree_metadata(out.parents, out.depths, out.ranks, out.children, out.meta_i32, out.anc_mask);
    const_cast<DSpeed*>(this)->last_tree_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

DSpeed::TreeDraft DSpeed::build_tree_from_pre(int32_t anchor, const PreFGCBOut& pre, bool sample_mode,
                                              float temperature, std::mt19937_64* rng,
                                              const float* explicit_rand_u,
                                              int top_k, float top_p, float min_p,
                                              uint32_t tree_nodes) const {
    return build_tree_from_raw(anchor, pre.cand_g.data(), pre.q_last.data(), pre.rms_last.data(),
                               pre.A.data(), pre.B_f32.data(), pre.bn2.data(), pre.bw4.data(),
                               sample_mode, temperature, rng, explicit_rand_u, top_k, top_p, min_p, tree_nodes);
}

DSpeed::TreeDraft DSpeed::draft_tree(int32_t anchor, uint32_t pos, bool sample_mode, float temperature,
                                     std::mt19937_64* rng, int top_k, float top_p, float min_p,
                                     uint32_t tree_nodes) {
    run_pre_fgcb_to_staging(anchor, pos);
    const auto pre_lay = PreOutLayout::make(kSMax, kTopK, rank_);
    const uint8_t* base = staging_.as<uint8_t>() + pre_out_stage_off(active_);
    return build_tree_from_raw(
        anchor,
        reinterpret_cast<const int32_t*>(base + pre_lay.off_cand),
        reinterpret_cast<const float*>(base + pre_lay.off_q),
        reinterpret_cast<const float*>(base + pre_lay.off_rms),
        reinterpret_cast<const float*>(base + pre_lay.off_A),
        reinterpret_cast<const uint16_t*>(base + pre_lay.off_B),
        reinterpret_cast<const float*>(base + pre_lay.off_bn2),
        reinterpret_cast<const float*>(base + pre_lay.off_bw4),
        sample_mode, temperature, rng, nullptr, top_k, top_p, min_p, tree_nodes);
}

}  // namespace g2e
