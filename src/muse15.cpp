// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B Engine Wrapper (weights, scale interleaving, multi-slot KV, prefix cache).
#include "g2e/muse15.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace g2e {
namespace {

uint64_t m15_padded_bucket_span(uint32_t n) {
    const uint64_t full = (uint64_t(n) / 2048ull) * 2048ull;
    const uint32_t rem = n % 2048u;
    if (rem == 0u) return full;
    for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        if (rem <= b) return full + b;
    }
    return full + 2048ull;
}

struct M15BatchedD2H {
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

struct M15BatchedH2D {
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

Muse15Config Muse15Config::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    Muse15Config c;
    c.layers                  = j.value("layers", 52u);
    c.hidden                  = j.value("hidden", 6656u);
    c.intermediate            = j.value("intermediate", 19968u);
    c.heads                   = j.value("heads", 32u);
    c.kv_heads                = j.value("kv_heads", 2u);
    c.head_dim                = j.value("head_dim", 128u);
    c.vocab                   = j.value("vocab", 202048u);
    c.sliding_window          = j.value("sliding_window", 2048u);
    c.max_position_embeddings = j.value("max_position_embeddings", 1048576u);
    c.rms_norm_eps            = j.value("rms_norm_eps", 1e-5f);
    c.post_norm_eps           = j.value("post_norm_eps", 1e-8f);
    c.qk_scale_factor         = j.value("qk_scale_factor", 3.87f);
    c.output_multiplier       = j.value("output_multiplier", 0.19611613513818404f);
    c.final_logit_softcapping = j.value("final_logit_softcapping", 20.0f);
    c.rope_theta              = j.value("rope_theta", 500000.0f);
    c.kv_bf16                 = j.value("kv_bf16", false);
    c.bf16_all                = (j.value("quant", std::string("fp8_143_per_row")) == "bf16");
    c.bos_token_id            = j.value("bos_token_id", 200000);
    c.pad_token_id            = j.value("pad_token_id", 200018);
    if (j.contains("eos_token_ids") && j["eos_token_ids"].is_array()) {
        c.eos_token_ids.clear();
        for (const auto& x : j["eos_token_ids"]) c.eos_token_ids.push_back(x.get<int32_t>());
    }
    c.is_sliding.assign(c.layers, false);
    c.use_rope.assign(c.layers, false);
    if (j.contains("layer_types")) {
        for (uint32_t i = 0; i < c.layers && i < j["layer_types"].size(); ++i)
            c.is_sliding[i] = (j["layer_types"][i].get<std::string>() == "sliding_attention");
    }
    if (j.contains("layer_rope_theta")) {
        for (uint32_t i = 0; i < c.layers && i < j["layer_rope_theta"].size(); ++i)
            c.use_rope[i] = (j["layer_rope_theta"][i].get<float>() > 0.0f);
    }
    return c;
}

uint64_t Muse15::interleave_scale(const std::string& name) {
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

Muse15::Muse15(const Device& dev, const Stream& stream, const WeightPack& weights,
               uint32_t max_context, uint32_t max_slots, uint32_t init_cap)
    : dev_(dev), stream_(stream), w_(weights), cfg_(Muse15Config::from_pack(weights)),
      max_ctx_(std::min(max_context, cfg_.max_position_embeddings)),
      max_slots_(std::max(1u, max_slots)) {
    auto waddr = [&](const std::string& nm) { return w_.arena().address() + w_.at(nm).offset; };
    M15ModelView mv;
    mv.cfg = cfg_;
    mv.embed = waddr("embed");
    mv.lm_head = waddr("lm_head");
    mv.final_norm = waddr("final_norm");
    mv.layers.resize(cfg_.layers);
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const std::string p = "L" + std::to_string(i) + ".";
        auto& lv = mv.layers[i];
        lv.is_sliding = cfg_.is_sliding[i];
        lv.use_rope = cfg_.use_rope[i];
        lv.kv_bf16 = cfg_.kv_bf16;
        lv.in_norm = waddr(p + "in_norm");
        lv.post_attn_norm = waddr(p + "post_attn_norm");
        lv.pre_ffn_norm = waddr(p + "pre_ffn_norm");
        lv.post_ffn_norm = waddr(p + "post_ffn_norm");
        if (cfg_.bf16_all) {
            lv.qkvg.w = waddr(p + "qkvg");
            lv.o.w    = waddr(p + "o");
            lv.gu.w   = waddr(p + "gate_up");
            lv.dn.w   = waddr(p + "down");
        } else {
            if (cfg_.kv_bf16) {
                lv.qkvg.w = waddr(p + "qg.w");
                lv.qkvg.s_int = interleave_scale(p + "qg.s");
                lv.kv_bf16_w = waddr(p + "kv");
            } else {
                lv.qkvg.w = waddr(p + "qkvg.w");
                lv.qkvg.s_int = interleave_scale(p + "qkvg.s");
            }
            lv.o.w    = waddr(p + "o.w");
            lv.o.s_int = interleave_scale(p + "o.s");
            lv.gu.w   = waddr(p + "gate_up.w");
            lv.gu.s_int = interleave_scale(p + "gate_up.s");
            {
                const auto& info = w_.at(p + "gate_up.s");
                const uint64_t N = info.bytes / 4;
                std::vector<float> lin(N);
                HostBuffer hb(dev_, info.bytes);
                stream_.download(w_.arena(), info.offset, hb, 0, info.bytes);
                stream_.synchronize();
                std::memcpy(lin.data(), hb.data(), info.bytes);
                std::vector<uint16_t> b16(N);
                for (uint64_t j = 0; j < N; ++j) {
                    uint32_t u = 0;
                    // Linear order (NOT interleaved!): v_bf16_ld_tnsr_b reads linear [0..127], matching v_bf16_ld_tnsr_b(raw).
                    std::memcpy(&u, &lin[j], 4);
                    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
                    b16[j] = uint16_t(u);
                }
                const uint64_t bbytes = N * 2ull;
                HostBuffer hbb(dev_, bbytes);
                std::memcpy(hbb.data(), b16.data(), bbytes);
                DeviceBuffer dbb(dev_, bbytes);
                stream_.upload(hbb, 0, dbb, 0, bbytes);
                stream_.synchronize();
                lv.gu.s_bf16 = dbb.address();
                s_int_bufs_.push_back(std::move(dbb));
            }
            lv.dn.w   = waddr(p + "down.w");
            lv.dn.s_int = interleave_scale(p + "down.s");
        }
    }
    direct_ = std::make_unique<Muse15Direct>(dev_, stream_, mv);
    fp8_kv_ = direct_->fp8_kv();
    seqs_.resize(1);
    global_cap_ = std::min(std::max(init_cap, 2048u), max_ctx_);
    alloc_seq(seqs_[0], global_cap_);
    reset();
}

Muse15::~Muse15() = default;

void Muse15::alloc_seq(Seq& s, uint32_t gcap) {
    s.k_cache.resize(cfg_.layers);
    s.v_cache.resize(cfg_.layers);
    s.global_cap = gcap;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const uint32_t cap = cfg_.is_sliding[i] ? Muse15Direct::kLocalRingCap : gcap;
        const uint64_t bytes = uint64_t(cfg_.kv_heads) * cap * cfg_.head_dim * eb;
        s.k_cache[i] = DeviceBuffer(dev_, bytes);
        s.v_cache[i] = DeviceBuffer(dev_, bytes);
        if (bytes > 0) {
            stream_.zero(s.k_cache[i], 0, bytes);
            stream_.zero(s.v_cache[i], 0, bytes);
        }
    }
    stream_.synchronize();
    if (direct_) {
        for (uint32_t i = 0; i < cfg_.layers; ++i) {
            direct_->mark_kv_buf_zeroed(s.k_cache[i].address(), s.k_cache[i].size());
            direct_->mark_kv_buf_zeroed(s.v_cache[i].address(), s.v_cache[i].size());
        }
    }
    sync_addrs(s);
}

void Muse15::sync_addrs(Seq& s) {
    s.k_addr.resize(cfg_.layers);
    s.v_addr.resize(cfg_.layers);
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        s.k_addr[i] = s.k_cache[i].address();
        s.v_addr[i] = s.v_cache[i].address();
    }
    if (direct_ && &s == &seqs_[active_slot_]) {
        direct_->set_active_kv_bufs(&s.k_cache, &s.v_cache);
    }
}

void Muse15::reset() {
    pos_ = 0;
    seqs_[active_slot_].pos = 0;
}

void Muse15::set_capacity(uint32_t cap) {
    cap = std::min(std::max(cap, 2048u), max_ctx_);
    if (cap == global_cap_) {
        if (on_capacity_change_) on_capacity_change_(active_k_addrs(), global_cap_);
        return;
    }
    auto& s = seqs_[active_slot_];
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_sliding[i]) continue;
        if (direct_) {
            direct_->forget_kv_buf(s.k_cache[i].address());
            direct_->forget_kv_buf(s.v_cache[i].address());
        }
        const uint64_t bytes = uint64_t(cfg_.kv_heads) * cap * cfg_.head_dim * eb;
        DeviceBuffer nk(dev_, bytes), nv(dev_, bytes);
        const uint32_t keep = std::min(pos_, cap);
        if (keep > 0) {
            for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
                const uint64_t old_off = h * global_cap_ * cfg_.head_dim * eb;
                const uint64_t new_off = h * cap * cfg_.head_dim * eb;
                const uint64_t cp = uint64_t(keep) * cfg_.head_dim * eb;
                stream_.copy(s.k_cache[i], old_off, nk, new_off, cp);
                stream_.copy(s.v_cache[i], old_off, nv, new_off, cp);
                const uint64_t tail_b = uint64_t(cap - keep) * cfg_.head_dim * eb;
                if (tail_b > 0) {
                    stream_.zero(nk, new_off + cp, tail_b);
                    stream_.zero(nv, new_off + cp, tail_b);
                }
            }
        } else if (bytes > 0) {
            stream_.zero(nk, 0, bytes);
            stream_.zero(nv, 0, bytes);
        }
        stream_.synchronize();
        s.k_cache[i] = std::move(nk);
        s.v_cache[i] = std::move(nv);
        if (direct_) {
            direct_->mark_kv_buf_zeroed(s.k_cache[i].address(), s.k_cache[i].size());
            direct_->mark_kv_buf_zeroed(s.v_cache[i].address(), s.v_cache[i].size());
        }
    }
    if (pos_ > cap) { pos_ = cap; s.pos = cap; }
    global_cap_ = cap;
    s.global_cap = cap;
    sync_addrs(s);
    if (on_capacity_change_) on_capacity_change_(active_k_addrs(), global_cap_);
    if (on_slot_capacity_change_) on_slot_capacity_change_(active_slot_, active_k_addrs(), global_cap_);
}

uint32_t Muse15::add_slot(uint32_t cap) {
    Seq s;
    alloc_seq(s, cap ? cap : global_cap_);
    seqs_.push_back(std::move(s));
    const uint32_t id = uint32_t(seqs_.size() - 1);
    if (on_slot_capacity_change_) on_slot_capacity_change_(id, seqs_[id].k_addr, seqs_[id].global_cap);
    return id;
}

void Muse15::select_slot(uint32_t slot) {
    if (slot >= seqs_.size()) throw std::out_of_range("muse15: bad slot");
    seqs_[active_slot_].pos = pos_;
    active_slot_ = slot;
    pos_ = seqs_[active_slot_].pos;
    global_cap_ = seqs_[active_slot_].global_cap;
    if (direct_) direct_->set_active_kv_bufs(&seqs_[active_slot_].k_cache, &seqs_[active_slot_].v_cache);
    if (on_capacity_change_) on_capacity_change_(active_k_addrs(), global_cap_);
    if (on_slot_capacity_change_) on_slot_capacity_change_(active_slot_, active_k_addrs(), global_cap_);
}

uint64_t Muse15::slot_kv(uint32_t slot) const {
    const auto& s = seqs_.at(slot);
    uint64_t tot = 0;
    for (const auto& b : s.k_cache) tot += b.size();
    for (const auto& b : s.v_cache) tot += b.size();
    return tot;
}

uint64_t Muse15::kv_bytes_for(uint32_t gcap) const {
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    uint64_t tot = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const uint32_t cap = cfg_.is_sliding[i] ? Muse15Direct::kLocalRingCap : gcap;
        tot += 2ull * uint64_t(cfg_.kv_heads) * cap * cfg_.head_dim * eb;
    }
    return tot;
}

uint32_t Muse15::round_capacity(uint32_t needed) const {
    if (needed >= max_ctx_) return max_ctx_;
    uint32_t c = 4096u;
    while (c < needed && c < max_ctx_) {
        const uint32_t next = std::min(max_ctx_, c * 2u);
        if (next == c) break;
        c = next;
    }
    return std::min(c, max_ctx_);
}

uint64_t Muse15::kv_total() const {
    uint64_t tot = 0;
    for (const auto& s : seqs_) {
        for (const auto& b : s.k_cache) tot += b.size();
        for (const auto& b : s.v_cache) tot += b.size();
    }
    return tot;
}

void Muse15::set_tap_layers(std::array<int, 5> layers) {
    if (direct_) direct_->set_tap_layers(layers);
}

void Muse15::set_embed_spans(std::vector<MuseEmbedSpan> spans) {
    if (direct_) direct_->set_embed_spans(std::move(spans));
}

void Muse15::clear_embed_spans() {
    if (direct_) direct_->clear_embed_spans();
}

std::vector<float> Muse15::forward(std::span<const int32_t> tokens, bool want_logits) {
    const uint32_t T = uint32_t(tokens.size());
    const uint64_t padded_end = uint64_t(pos_) + m15_padded_bucket_span(T);
    const uint32_t need = uint32_t(std::min<uint64_t>(padded_end, uint64_t(max_ctx_)));
    ensure_capacity(need);
    std::vector<float> out(want_logits ? cfg_.vocab : 0u);
    auto& s = seqs_[active_slot_];
    direct_->run_forward(tokens, pos_, s.k_addr, s.v_addr, global_cap_,
                         want_logits, false, want_logits ? out.data() : nullptr);
    pos_ += T;
    s.pos = pos_;
    return out;
}

std::vector<float> Muse15::forward_embeds(const DeviceBuffer& embeds_bf16, uint64_t byte_offset, uint32_t T,
                                          bool want_logits) {
    const uint64_t padded_end = uint64_t(pos_) + m15_padded_bucket_span(T);
    const uint32_t need = uint32_t(std::min<uint64_t>(padded_end, uint64_t(max_ctx_)));
    ensure_capacity(need);
    std::vector<float> out(want_logits ? cfg_.vocab : 0u);
    auto& s = seqs_[active_slot_];
    direct_->run_forward_embeds(embeds_bf16, byte_offset, T, pos_, s.k_addr, s.v_addr, global_cap_,
                                want_logits, false, want_logits ? out.data() : nullptr);
    pos_ += T;
    s.pos = pos_;
    return out;
}

int32_t Muse15::forward_argmax(std::span<const int32_t> tokens) {
    const uint32_t T = uint32_t(tokens.size());
    const uint64_t padded_end = uint64_t(pos_) + m15_padded_bucket_span(T);
    const uint32_t need = uint32_t(std::min<uint64_t>(padded_end, uint64_t(max_ctx_)));
    ensure_capacity(need);
    auto& s = seqs_[active_slot_];
    int32_t id = direct_->run_forward(tokens, pos_, s.k_addr, s.v_addr, global_cap_, false, true);
    pos_ += T;
    s.pos = pos_;
    return id;
}

uint64_t Muse15::state_bytes(uint32_t pos) const {
    uint64_t tot = 0;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const uint64_t rows = cfg_.is_sliding[i] ? std::min<uint64_t>(pos, Muse15Direct::kLocalRingCap) : pos;
        tot += 2ull * cfg_.kv_heads * rows * cfg_.head_dim * eb;
    }
    return tot;
}

void Muse15::save_state_host(uint8_t* dst) const {
    const auto& s = seqs_[active_slot_];
    uint64_t off = 0;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const uint32_t cap = cfg_.is_sliding[i] ? Muse15Direct::kLocalRingCap : global_cap_;
        const uint32_t rows = cfg_.is_sliding[i] ? std::min(pos_, Muse15Direct::kLocalRingCap) : pos_;
        const uint64_t cp = uint64_t(rows) * cfg_.head_dim * eb;
        if (!cp) continue;
        HostBuffer hb(dev_, cp);
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            stream_.download(s.k_cache[i], h * cap * cfg_.head_dim * eb, hb, 0, cp);
            stream_.synchronize();
            std::memcpy(dst + off, hb.data(), cp); off += cp;
            stream_.download(s.v_cache[i], h * cap * cfg_.head_dim * eb, hb, 0, cp);
            stream_.synchronize();
            std::memcpy(dst + off, hb.data(), cp); off += cp;
        }
    }
}

void Muse15::load_state_host(const uint8_t* src, uint32_t pos) {
    if (pos > global_cap_) set_capacity(pos);
    auto& s = seqs_[active_slot_];
    uint64_t off = 0;
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        const uint32_t cap = cfg_.is_sliding[i] ? Muse15Direct::kLocalRingCap : global_cap_;
        const uint32_t rows = cfg_.is_sliding[i] ? std::min(pos, Muse15Direct::kLocalRingCap) : pos;
        const uint64_t cp = uint64_t(rows) * cfg_.head_dim * eb;
        if (!cp) continue;
        HostBuffer hb(dev_, cp);
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            std::memcpy(hb.data(), src + off, cp); off += cp;
            stream_.upload(hb, 0, s.k_cache[i], h * cap * cfg_.head_dim * eb, cp);
            stream_.synchronize();
            std::memcpy(hb.data(), src + off, cp); off += cp;
            stream_.upload(hb, 0, s.v_cache[i], h * cap * cfg_.head_dim * eb, cp);
            stream_.synchronize();
        }
    }
    pos_ = pos;
    s.pos = pos;
}

uint64_t Muse15::global_kv_row_bytes() const {
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    uint64_t n_glob = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) ++n_glob;
    }
    return n_glob * 2ull * uint64_t(cfg_.kv_heads) * uint64_t(cfg_.head_dim) * eb;
}

uint64_t Muse15::local_rings_bytes_for(uint32_t rows) const {
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t r = std::min<uint64_t>(rows, Muse15Direct::kLocalRingCap);
    uint64_t n_loc = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_sliding[i]) ++n_loc;
    }
    return n_loc * 2ull * uint64_t(cfg_.kv_heads) * r * uint64_t(cfg_.head_dim) * eb;
}

void Muse15::save_global_kv_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                                 uint8_t* dst, HostBuffer& stage) const {
    if (num_rows == 0) return;
    const auto& s = seqs_.at(slot);
    if (uint64_t(start_row) + uint64_t(num_rows) > s.global_cap) {
        throw std::out_of_range("muse15: save_global_kv_host range exceeds slot global_cap");
    }
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t row_b = uint64_t(cfg_.head_dim) * eb;
    const uint64_t cp = uint64_t(num_rows) * row_b;
    M15BatchedD2H batch{stream_, stage, {}, 0};
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_sliding[i]) continue;
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            const uint64_t base = (h * uint64_t(s.global_cap) + uint64_t(start_row)) * row_b;
            batch.copy(s.k_cache[i], base, cp, dst + off);
            off += cp;
            batch.copy(s.v_cache[i], base, cp, dst + off);
            off += cp;
        }
    }
    batch.flush();
}

void Muse15::load_global_kv_host(uint32_t slot, uint32_t start_row, uint32_t num_rows,
                                 const uint8_t* src, HostBuffer& stage, uint32_t src_stride_rows) {
    if (num_rows == 0) return;
    auto& s = seqs_.at(slot);
    if (uint64_t(start_row) + uint64_t(num_rows) > s.global_cap) {
        throw std::out_of_range("muse15: load_global_kv_host range exceeds slot global_cap");
    }
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t row_b = uint64_t(cfg_.head_dim) * eb;
    const uint64_t cp = uint64_t(num_rows) * row_b;
    const uint64_t plane_stride = uint64_t(src_stride_rows ? src_stride_rows : num_rows) * row_b;
    M15BatchedH2D batch{stream_, stage, 0};
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_sliding[i]) continue;
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            const uint64_t base = (h * uint64_t(s.global_cap) + uint64_t(start_row)) * row_b;
            batch.copy(src + off, s.k_cache[i], base, cp);
            off += plane_stride;
            batch.copy(src + off, s.v_cache[i], base, cp);
            off += plane_stride;
        }
    }
    batch.flush();
}

void Muse15::save_local_rings_host(uint32_t slot, uint32_t rows, uint8_t* dst, HostBuffer& stage) const {
    rows = std::min(rows, Muse15Direct::kLocalRingCap);
    if (rows == 0) return;
    const auto& s = seqs_.at(slot);
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t row_b = uint64_t(cfg_.head_dim) * eb;
    const uint64_t cp = uint64_t(rows) * row_b;
    M15BatchedD2H batch{stream_, stage, {}, 0};
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) continue;
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            const uint64_t base = h * uint64_t(Muse15Direct::kLocalRingCap) * row_b;
            batch.copy(s.k_cache[i], base, cp, dst + off);
            off += cp;
            batch.copy(s.v_cache[i], base, cp, dst + off);
            off += cp;
        }
    }
    batch.flush();
}

void Muse15::load_local_rings_host(uint32_t slot, uint32_t rows, const uint8_t* src, HostBuffer& stage) {
    rows = std::min(rows, Muse15Direct::kLocalRingCap);
    if (rows == 0) return;
    auto& s = seqs_.at(slot);
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    const uint64_t row_b = uint64_t(cfg_.head_dim) * eb;
    const uint64_t cp = uint64_t(rows) * row_b;
    M15BatchedH2D batch{stream_, stage, 0};
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) continue;
        for (uint64_t h = 0; h < cfg_.kv_heads; ++h) {
            const uint64_t base = h * uint64_t(Muse15Direct::kLocalRingCap) * row_b;
            batch.copy(src + off, s.k_cache[i], base, cp);
            off += cp;
            batch.copy(src + off, s.v_cache[i], base, cp);
            off += cp;
        }
    }
    batch.flush();
}

uint64_t Muse15::local_rings_bytes() const {
    const uint64_t eb = fp8_kv_ ? 1ull : 2ull;
    uint64_t tot = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) continue;
        tot += 2ull * cfg_.kv_heads * Muse15Direct::kLocalRingCap * cfg_.head_dim * eb;
    }
    return tot;
}

void Muse15::save_local_rings_dev(DeviceBuffer& dst) const {
    const auto& s = seqs_[active_slot_];
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) continue;
        const uint64_t kb = s.k_cache[i].size();
        const uint64_t vb = s.v_cache[i].size();
        stream_.copy(s.k_cache[i], 0, dst, off, kb);
        off += kb;
        stream_.copy(s.v_cache[i], 0, dst, off, vb);
        off += vb;
    }
    stream_.synchronize();
}

void Muse15::load_local_rings_dev(const DeviceBuffer& src) {
    auto& s = seqs_[active_slot_];
    uint64_t off = 0;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (!cfg_.is_sliding[i]) continue;
        const uint64_t kb = s.k_cache[i].size();
        const uint64_t vb = s.v_cache[i].size();
        stream_.copy(src, off, s.k_cache[i], 0, kb);
        off += kb;
        stream_.copy(src, off, s.v_cache[i], 0, vb);
        off += vb;
    }
    stream_.synchronize();
}

}  // namespace g2e
