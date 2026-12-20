// Qwen3.8-Flash-Next (Qwen4Exp) server backend (48L 512E NVFP4 MoE + QSA + PLE + DFlash2).
// Isolated module: zero includes or symbols from Qwen3.5 / Qwen4-MoE / Inkling-2 / H3.
#include "common.hpp"
#include "dflash2_verify.hpp"

#include "g2e/qwen4_dflash2.hpp"
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/vision.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace g2e::server {
namespace {

class Qwen4ExpBackend final : public ServerBackend {
public:
    explicit Qwen4ExpBackend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    void load() override { load_q4e(); }
    bool is_qwen4() const override { return true; }
    bool has_vision() const override { return vision != nullptr; }
    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        return preprocess_image(rgb, w, h, vision->min_pixels(), opt.max_image_pixels);
    }
    int32_t image_token() const override { return vision->image_token(); }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", q4e_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = q4e->engine_summary();
        j["drafter"] = q4e->dflash2_ready()
            ? (q4e->dflash2()->tree16_ready() ? "DFlash2-0TrTree16" : "DFlash2-B8")
            : "none";
        j["prefix_cache"] = {{"host_gib", double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"host_budget_gib", double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"disk_gib", 0.0}, {"spare_pinned_gib", 0.0},
                             {"chunks", 0}, {"snapshots", ink_snap_count.load(std::memory_order_relaxed)},
                             {"hits", ink_snap_hits.load(std::memory_order_relaxed)},
                             {"misses", ink_snap_misses.load(std::memory_order_relaxed)},
                             {"restored_tokens", ink_snap_restored_tokens.load(std::memory_order_relaxed)}};
    }

    ojson prefix_budget_response(double requested_gb) override {
        ojson out = {{"ok", true}, {"host_budget_gib", requested_gb}};
        out["host_budget_gib"] = double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30);
        out["host_gib"] = double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30);
        out["spare_pinned_gib"] = 0.0;
        out["chunks"] = 0;
        out["snapshots"] = ink_snap_count.load(std::memory_order_relaxed);
        return out;
    }

    std::string banner_suffix() const override {
        return q4e->dflash2_ready()
            ? ", Qwen3.8-Flash-Next NVFP4 MoE + DFlash2-B8 speculative decoding"
            : ", Qwen3.8-Flash-Next NVFP4 MoE";
    }

private:
    int32_t im_start = -1;
    std::unique_ptr<Vision> vision;
    std::unique_ptr<Qwen4Exp> q4e;
    uint64_t q4e_kv_budget_tokens = 0;
    struct Q4eSlot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        uint64_t salt = 0, used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0, pi = 0;
        std::vector<size_t> points;
        int32_t pending_tok = 0;
        bool snap_pending = false;
        std::vector<float> snap_end_logits;
        std::mt19937_64 rng;
        std::unique_ptr<DeviceBuffer> image_feats;
        std::vector<Qwen4Exp::ImageSpan> img_spans;
        bool has_next_d16 = false;
        uint32_t next_d16_pos = 0;
        int32_t next_d16_anchor = 0;
        Qwen4ExpDFlash2::Draft16Output next_d16;
    };
    std::vector<Q4eSlot> q4e_slots;
    struct Q4eSnap {
        std::vector<int32_t> tokens;
        uint64_t salt = 0, used = 0, bytes = 0;
        std::array<int64_t, 2> ple_ctx{};
        int64_t mrope_delta = 0;
        std::vector<float> last_logits;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
    };
    std::vector<Q4eSnap> q4e_snaps;
    uint64_t q4e_snap_budget = 0, q4e_snap_tick = 0;

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        q4e_snap_budget = req;
        ink_snap_budget_live.store(req, std::memory_order_relaxed);
        if (!q4e_snap_budget) {
            for (auto& st : q4e_slots) {
                st.snap_pending = false;
                st.snap_end_logits.clear();
            }
        }
        uint64_t held = 0;
        for (const auto& sn : q4e_snaps) held += sn.bytes;
        if (held > q4e_snap_budget) {
            stream->synchronize();
            while (held > q4e_snap_budget && !q4e_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < q4e_snaps.size(); ++i)
                    if (q4e_snaps[i].used < q4e_snaps[v].used) v = i;
                held -= q4e_snaps[v].bytes;
                q4e_snaps.erase(q4e_snaps.begin() + long(v));
            }
        }
        ink_snap_used_bytes.store(held, std::memory_order_relaxed);
        ink_snap_count.store(q4e_snaps.size(), std::memory_order_relaxed);
        std::fprintf(stderr, "[g2e] qwen4_exp host-RAM prefix cache budget updated: %.1f GiB (resident %.2f GiB)\n",
                     double(q4e_snap_budget) / double(1ull << 30), double(held) / double(1ull << 30));
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    // ---- Qwen3.8-Flash-Next (Qwen4Exp) engine -------------------------------------------------------------------
    void load_q4e() {
        opt.max_model_len = (opt.max_model_len + 1023u) / 1024u * 1024u;
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const bool compact_fp8 = !(std::getenv("G2E_Q4E_DIRECT") && std::string(std::getenv("G2E_Q4E_DIRECT")) == "0") &&
                                 !(std::getenv("G2E_Q4E_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DENSE_FP8")) == "0") &&
                                 !(std::getenv("G2E_Q4E_COMPACT_FP8") && std::string(std::getenv("G2E_Q4E_COMPACT_FP8")) == "0");
        const auto up = compact_fp8
            ? target->upload_compact(*dev, *stream, [](const WeightEntry& e) {
                  return !Qwen4Exp::is_fp8_only_dense_weight(e.name);
              })
            : target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] qwen4_exp weights %.2f GiB%s in %.1f s\n", up.gib,
                     compact_fp8 ? " (compact FP8-only dense)" : "", up.seconds);
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 4096u);
        q4e = std::make_unique<Qwen4Exp>(*dev, *stream, *target, opt.model_dir, opt.max_model_len, opt.slots, init_cap);
        if (!opt.draft_pack.empty() && !std::getenv("G2E_Q4E_NO_SPEC")) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            if (q4e->attach_dflash2(*draft)) {
                std::fprintf(stderr, "[g2e] qwen4_exp DFlash2 drafter %.2f GiB in %.1f s\n", du.gib, du.seconds);
            } else {
                std::fprintf(stderr, "[g2e] qwen4_exp: DFlash2 attach failed; running without speculation\n");
                draft.reset();
            }
        }
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            vision = std::make_unique<Vision>(*dev, *stream, *vpack);
            if (!opt.max_image_pixels) opt.max_image_pixels = std::min<uint64_t>(vision->max_pixels(), 4194304ull);
            std::fprintf(stderr, "[g2e] qwen4_exp vision weights %.2f GiB in %.1f s (images up to %llu pixels)\n",
                         vu.gib, vu.seconds, (unsigned long long)opt.max_image_pixels);
        }
        eos = {q4e->config().eos_token_id};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        const auto ims = tok->encode("<|im_start|>");
        if (ims.size() == 1) im_start = ims[0];
        std::fprintf(stderr, "[g2e] qwen4_exp engine: %s\n", q4e->engine_summary().c_str());

        // Warm-up: compile/load core recipes (short prefill + T=1 decode + DFlash2 B=8 verify + T=128/64 prefill)
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = tok->encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        q4e->forward(ids, true);
        for (int i = 0; i < 2; ++i) q4e->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
        if (q4e->dflash2_ready() && q4e->direct() && q4e->direct()->verify_ready()) {
            Qwen4ExpDFlash2::DraftOutput dout;
            q4e->dflash2()->draft(ids.back(), q4e->position(), dout);
            std::array<int32_t, 8> blk{};
            blk[0] = ids.back();
            for (int k = 0; k < 7; ++k) blk[size_t(k + 1)] = dout.draft_tokens[size_t(k)];
            std::array<std::array<int32_t, 3>, 8> pos3d{};
            const uint32_t p0 = q4e->position();
            for (int k = 0; k < 8; ++k) { const int32_t p = int32_t(p0 + uint32_t(k)); pos3d[size_t(k)] = {p, p, p}; }
            std::array<int32_t, 8> am{};
            q4e->direct()->verify_block(blk, pos3d, false, nullptr, &am);
            q4e->direct()->commit_verify(1, std::span<const int32_t>(blk.data(), 1));
            std::vector<float> vl;
            const uint32_t p1 = q4e->position();
            for (int k = 0; k < 8; ++k) { const int32_t p = int32_t(p1 + uint32_t(k)); pos3d[size_t(k)] = {p, p, p}; }
            q4e->direct()->verify_block(blk, pos3d, true, &vl, nullptr);
            q4e->direct()->commit_verify(1, std::span<const int32_t>(blk.data(), 1));
        }
        if (q4e->dflash2_ready() && q4e->dflash2()->draft16_ready() && q4e->direct() && q4e->direct()->verify16_ready()) {
            Qwen4ExpDFlash2::Draft16Output d16;
            q4e->dflash2()->draft16(ids.back(), q4e->position(), true, d16);
            // Warm up Verify16 regardless of whether adaptive draft16 returned 8 or 16 nodes
            if (d16.count != 16) {
                for (int k = 8; k < 16; ++k) {
                    d16.tokens[size_t(k)] = d16.tokens[size_t(k - 8)];
                    d16.par[size_t(k)]    = k - 1;
                    d16.depth[size_t(k)]  = d16.depth[size_t(k - 1)] + 1u;
                }
            }
            {
                std::array<std::array<int32_t, 3>, 16> pos3d{};
                const uint32_t p0 = q4e->position();
                for (int k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(p0 + d16.depth[size_t(k)]);
                    pos3d[size_t(k)] = {p, p, p};
                }
                std::array<int32_t, 16> am16{};
                q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, false, nullptr, &am16);
                const int32_t pth[1] = {0};
                q4e->direct()->commit_verify16(1, pth, std::span<const int32_t>(d16.tokens.data(), 1));
                std::vector<float> vl16;
                const uint32_t p1 = q4e->position();
                for (int k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(p1 + d16.depth[size_t(k)]);
                    pos3d[size_t(k)] = {p, p, p};
                }
                q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, &vl16, nullptr);
                q4e->direct()->commit_verify16(1, pth, std::span<const int32_t>(d16.tokens.data(), 1));
            }
        }
        {
            const size_t pf_w = (q4e->direct() && q4e->direct()->prefill_ready()) ? 128u : 64u;
            std::vector<int32_t> blk = ids;
            while (blk.size() < pf_w) blk.push_back(ids.back());
            q4e->reset();
            q4e->forward(std::span<const int32_t>(blk.data(), pf_w), true);
        }
        q4e->reset();
        q4e->set_capacity(0);
        for (uint32_t k = 1; k < opt.slots; ++k) q4e->add_slot(0);
        q4e->select_slot(0);

        const auto dinfo = dev->info();
        const uint64_t free_now = dinfo.free_bytes;
        device_free_bytes = free_now;
        device_total_bytes = dinfo.total_bytes;
        const double margin_gb = [&]() {
            if (const char* e = std::getenv("G2E_Q4E_HBM_MARGIN_GB"); e && *e)
                return std::clamp(std::atof(e), 0.5, 16.0);
            return (opt.slots <= 1) ? 1.0 : 1.5;
        }();
        const uint64_t kQ4eMargin = uint64_t(margin_gb * double(1ull << 30));
        const uint64_t max_kv = free_now > kQ4eMargin ? free_now - kQ4eMargin : 0;
        if (opt.kv_gib > 0) {
            const uint64_t req_kv = uint64_t(opt.kv_gib * double(1ull << 30));
            kv_budget = std::min(req_kv, max_kv);
        } else {
            kv_budget = max_kv;
        }
        q4e_slots.resize(opt.slots);
        kv_used = q4e->kv_total();
        q4e_kv_budget_tokens = kv_budget / std::max<uint64_t>(1, q4e->kv_bytes_for(1));
        std::fprintf(stderr, "[g2e] qwen4_exp warm-up %.1f s | %u slots, KV budget %.2f GiB (%.0fK tokens, device free %.2f GiB)\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                     opt.slots, double(kv_budget) / double(1ull << 30),
                     double(q4e_kv_budget_tokens) / 1024.0, double(free_now) / double(1ull << 30));
        {
            const char* e = std::getenv("G2E_PREFIX_CACHE_GB");
            q4e_snap_budget = uint64_t(std::max(0.0, e ? std::atof(e) : 64.0) * double(1ull << 30));
            ink_snap_budget_live.store(q4e_snap_budget, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] qwen4_exp host-RAM prefix cache budget %.1f GiB\n",
                         double(q4e_snap_budget) / double(1ull << 30));
        }
        sched_thread = std::thread([this] { q4e_scheduler(); });
        sched_thread.detach();
    }

    uint64_t q4e_kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048u) + 17u);
        return q4e->kv_bytes_for(q4e->round_capacity(want));
    }

    int pick_q4e_slot(const Job& job, uint64_t salt) const {
        int best = -1;
        size_t best_match = 0;
        int best_fit = -1;
        const uint32_t need_rows = uint32_t(job.prompt.size() + 16);
        for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
            const auto& st = q4e_slots[s];
            if (st.phase != Q4eSlot::Idle) continue;
            const size_t match = job.images.empty() && st.salt == salt && !st.history.empty() &&
                                 st.history.size() < job.prompt.size() &&
                                 q4e->slot_position(s) == st.history.size() &&
                                 std::equal(st.history.begin(), st.history.end(), job.prompt.begin())
                                     ? st.history.size() : 0;
            const uint32_t cap = q4e->slot_capacity(s);
            const int fit = cap >= need_rows ? 2 : (cap > 0 ? 1 : 0);
            const bool clean = !st.snap_pending;
            const bool best_clean = (best >= 0) ? !q4e_slots[size_t(best)].snap_pending : false;
            const bool better = best < 0 || match > best_match ||
                                (match == best_match &&
                                 ((clean && !best_clean) ||
                                  (clean == best_clean &&
                                   (fit > best_fit ||
                                    (fit == best_fit && st.used < q4e_slots[size_t(best)].used)))));
            if (better) { best = int(s); best_match = match; best_fit = fit; }
        }
        return best;
    }

    bool reserve_q4e_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t min_cap = q4e->round_capacity(std::min<uint32_t>(need_rows, opt.max_model_len));
        const uint32_t cur_cap = q4e->slot_capacity(slot);
        if (min_cap <= cur_cap) return true;
        const uint32_t grow_rows = std::max<uint32_t>(need_rows, cur_cap ? std::min<uint32_t>(cur_cap * 2u, opt.max_model_len) : 4096u);
        uint32_t want_cap = q4e->round_capacity(std::min<uint32_t>(grow_rows, opt.max_model_len));
        if (want_cap > min_cap && q4e->kv_total() + (q4e->kv_bytes_for(want_cap) - q4e->kv_bytes_for(cur_cap)) > kv_budget)
            want_cap = min_cap;
        const uint64_t delta = q4e->kv_bytes_for(want_cap) - q4e->kv_bytes_for(cur_cap);
        while (q4e->kv_total() + delta > kv_budget) {
            int v = -1;
            for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                if (s != slot && q4e_slots[s].phase == Q4eSlot::Idle && q4e->slot_capacity(s) > 0 &&
                    (v < 0 || q4e_slots[s].used < q4e_slots[size_t(v)].used))
                    v = int(s);
            }
            if (v < 0) return false;
            q4e_flush_slot_snapshot(uint32_t(v));
            q4e->select_slot(uint32_t(v));
            q4e->set_capacity(0);
            q4e_slots[size_t(v)].history.clear();
            q4e_slots[size_t(v)].snap_pending = false;
            q4e_slots[size_t(v)].snap_end_logits.clear();
            ++kv_evictions;
        }
        q4e->select_slot(slot);
        q4e->set_capacity(want_cap);
        kv_used = q4e->kv_total();
        return true;
    }

    bool q4e_snapshot(uint32_t s, const std::vector<int32_t>& prompt, size_t n, uint64_t salt,
                      const std::vector<float>* end_logits = nullptr,
                      const std::function<bool()>& should_abort = {}) {
        if (!q4e_snap_budget || n < 16) return true;
        int existing = -1;
        for (size_t i = 0; i < q4e_snaps.size(); ++i) {
            auto& sn = q4e_snaps[i];
            if (sn.salt == salt && sn.tokens.size() == n && std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) {
                sn.used = ++q4e_snap_tick;
                if (!(end_logits && !end_logits->empty() && sn.last_logits.empty())) return true;
                existing = int(i);
                break;
            }
        }
        q4e->select_slot(s);
        const uint64_t bytes = (q4e->state_bytes(uint32_t(n)) + 4095) / 4096 * 4096;
        if (bytes > q4e_snap_budget) return true;
        try {
            if (should_abort && should_abort()) return false;
            Q4eSnap sn;
            sn.buf = alloc_snap_host(bytes);
            if (!q4e->save_state_host(sn.buf.get(), sn.ple_ctx, sn.mrope_delta, should_abort)) return false;
            sn.tokens.assign(prompt.begin(), prompt.begin() + long(n));
            sn.salt = salt;
            sn.bytes = bytes;
            sn.used = ++q4e_snap_tick;
            if (end_logits && !end_logits->empty()) sn.last_logits = *end_logits;

            if (existing >= 0) q4e_snaps.erase(q4e_snaps.begin() + existing);
            uint64_t held = 0;
            for (const auto& x : q4e_snaps) held += x.bytes;
            while (held + bytes > q4e_snap_budget && !q4e_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < q4e_snaps.size(); ++i)
                    if (q4e_snaps[i].used < q4e_snaps[v].used) v = i;
                held -= q4e_snaps[v].bytes;
                q4e_snaps.erase(q4e_snaps.begin() + long(v));
            }
            q4e_snaps.push_back(std::move(sn));
            uint64_t held_now = 0;
            for (const auto& x : q4e_snaps) held_now += x.bytes;
            ink_snap_used_bytes.store(held_now, std::memory_order_relaxed);
            ink_snap_count.store(q4e_snaps.size(), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] qwen4_exp: host snapshot skipped (%s)\n", e.what());
        }
        return true;
    }

    void q4e_flush_slot_snapshot(uint32_t s, bool allow_abort = false) {
        auto& st = q4e_slots[s];
        if (!st.snap_pending) return;
        if (!q4e_snap_budget || st.history.size() < 16 || q4e->slot_position(s) != st.history.size()) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
            return;
        }
        std::function<bool()> abort_cb;
        if (allow_abort) {
            abort_cb = [this]() { return queued() > 0 || has_pending_prefix_budget(); };
        }
        const bool ok = q4e_snapshot(s, st.history, st.history.size(), st.salt,
                                     st.snap_end_logits.empty() ? nullptr : &st.snap_end_logits, abort_cb);
        if (ok) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
        }
    }

    bool q4e_emit(uint32_t s, int32_t t) {
        auto& st = q4e_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        st.r.tokens.push_back(t);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancel = false;
        {
            std::lock_guard lk(job.mu);
            job.tokens.push_back(t);
            job.cv.notify_one();
            cancel = job.cancel;
        }
        if (!sp.ignore_eos && std::find(eos.begin(), eos.end(), t) != eos.end()) { st.r.finish = "stop"; return false; }
        if (std::find(sp.stop_token_ids.begin(), sp.stop_token_ids.end(), t) != sp.stop_token_ids.end()) {
            st.r.finish = "stop";
            st.r.stop_token = t;
            return false;
        }
        if (cancel) { st.r.finish = "abort"; return false; }
        if (st.r.tokens.size() >= sp.max_tokens) { st.r.finish = "length"; return false; }
        return true;
    }

    void q4e_finish_slot(uint32_t s, const std::string& error = "", bool drop_kv = false) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        auto job = std::move(st.job);
        st.phase = Q4eSlot::Idle;
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.used = ++sched_tick;
        if (!error.empty()) {
            try {
                q4e->select_slot(s);
                if (drop_kv) q4e->set_capacity(0);
                else q4e->reset();
            } catch (...) {}
            st.history.clear();
            st.snap_pending = false;
            st.snap_end_logits.clear();
        }
        if (!job) return;
        st.r.decode_ms = st.t1.time_since_epoch().count()
                             ? std::chrono::duration<double, std::milli>(clk::now() - st.t1).count()
                             : 0.0;
        const uint32_t dec_toks = st.r.tokens.size() > 1 ? uint32_t(st.r.tokens.size() - 1) : 0u;
        st.r.drafts_accepted = dec_toks > st.r.rounds ? dec_toks - st.r.rounds : 0u;
        const bool want_snap = error.empty() && st.r.finish != "abort" && job->images.empty() &&
                               !st.history.empty() && q4e->slot_position(s) == st.history.size();
        if (!want_snap || st.history.size() != job->prompt.size()) st.snap_end_logits.clear();
        st.snap_pending = want_snap && (q4e_snap_budget > 0);
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(st.r);
            job->error = error;
            job->done = true;
            job->cv.notify_one();
        }
    }

    void q4e_begin_slot(uint32_t s, std::shared_ptr<Job> job) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.r.finish = "length";
        st.t0 = clk::now();
        st.t1 = {};
        st.at = 0;
        st.pi = 0;
        st.points.clear();
        st.img_spans.clear();
        st.has_next_d16 = false;
        st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed) : std::random_device{}());
        st.used = ++sched_tick;
        st.phase = Q4eSlot::Prefill;

        const auto& prompt = st.job->prompt;
        const auto& sp = st.job->sp;
        const uint64_t salt = job_image_salt(*st.job);
        if (!reserve_q4e_kv(s, uint32_t(prompt.size() + 16))) {
            q4e_finish_slot(s, "not enough device memory for the KV cache of this request", true);
            return;
        }
        q4e->select_slot(s);

        const bool live = st.job->images.empty() && st.salt == salt && !st.history.empty() &&
                          st.history.size() < prompt.size() &&
                          std::equal(st.history.begin(), st.history.end(), prompt.begin()) &&
                          q4e->position() == st.history.size();
        if (live) {
            st.snap_pending = false;
            st.snap_end_logits.clear();
        } else if (st.snap_pending) {
            q4e_flush_slot_snapshot(s);
            q4e->select_slot(s);
        }
        int best = -1;
        if (st.job->images.empty()) {
            for (size_t i = 0; i < q4e_snaps.size(); ++i) {
                const auto& sn = q4e_snaps[i];
                if (sn.salt != salt || sn.tokens.size() > prompt.size()) continue;
                if (sn.tokens.size() == prompt.size() && sn.last_logits.empty()) continue;
                if ((live && sn.tokens.size() <= st.history.size()) ||
                    (best >= 0 && sn.tokens.size() <= q4e_snaps[size_t(best)].tokens.size()))
                    continue;
                if (std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) best = int(i);
            }
        }
        std::vector<float> exact_logits;
        if (best >= 0) {
            auto& sn = q4e_snaps[size_t(best)];
            q4e->load_state_host(sn.buf.get(), uint32_t(sn.tokens.size()), sn.ple_ctx, sn.mrope_delta);
            if (sn.tokens.size() == prompt.size()) exact_logits = sn.last_logits;
            st.history = sn.tokens;
            sn.used = ++q4e_snap_tick;
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else if (live) {
            st.at = st.history.size();
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(st.at, std::memory_order_relaxed);
        } else {
            q4e->reset();
            st.history.clear();
            if (q4e_snap_budget && st.job->images.empty()) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
        }
        st.salt = salt;
        st.r.reused_tokens = uint32_t(st.at);

        if (!st.job->images.empty() && vision) {
            const uint64_t rowb = uint64_t(vision->out_hidden()) * 2;
            uint64_t rows = 0;
            for (const auto& im : st.job->images) rows += im.tokens();
            if (!st.image_feats || st.image_feats->size() < rows * rowb)
                st.image_feats = std::make_unique<DeviceBuffer>(*dev, rows * rowb);
            uint64_t at_row = 0;
            size_t k = 0;
            for (size_t i = 0; i < prompt.size() && k < st.job->images.size();) {
                if (prompt[i] != vision->image_token()) { ++i; continue; }
                const auto& im = st.job->images[k++];
                vision->encode(im, *st.image_feats, at_row * rowb);
                st.img_spans.push_back({uint32_t(i), im.grid_h / 2, im.grid_w / 2, st.image_feats.get(), at_row * rowb});
                at_row += im.tokens();
                i += im.tokens();
            }
        }
        if (q4e_snap_budget > 0 && st.job->images.empty() && im_start >= 0 && prompt.size() > st.at + 1024) {
            // Snapshot only at reusable long turn/system boundaries (>= 512 tokens apart, >= 512 before prompt end)
            // so short system prompts never fragment T=8192 Direct Prefill chunks.
            size_t last_pt = st.at;
            for (size_t i = st.at + 512; i + 512 <= prompt.size(); ++i) {
                if (prompt[i] == im_start && i >= last_pt + 512) {
                    st.points.push_back(i);
                    last_pt = i;
                }
            }
            if (st.points.size() > 4) {
                // Keep first boundary (system prompt) and last 3 turn boundaries
                std::vector<size_t> keep = {st.points.front()};
                keep.insert(keep.end(), st.points.end() - 3, st.points.end());
                st.points = std::move(keep);
            }
        }
        if (st.at < prompt.size()) st.points.push_back(prompt.size());

        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            const int32_t first = sample_logits(exact_logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = Q4eSlot::Decode;
            if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
        }
    }

    void q4e_step_prefill(uint32_t s, bool solo) {
        using clk = std::chrono::steady_clock;
        auto& st = q4e_slots[s];
        auto& job = *st.job;
        const auto& prompt = job.prompt;
        const auto& sp = job.sp;
        q4e->select_slot(s);

        std::vector<float> logits;
        bool aborted = false;
        if (!st.img_spans.empty()) {
            logits = q4e->prefill_images(prompt, st.img_spans, true);
            st.history = prompt;
            st.at = prompt.size();
            live_prefill_tokens.fetch_add(prompt.size(), std::memory_order_relaxed);
        } else {
            const size_t kSeg = (q4e->direct() && q4e->direct()->prefill_ready())
                                    ? size_t(q4e->direct()->prefill_max_t())
                                    : 256u;
            while (st.at < prompt.size()) {
                while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
                size_t n = std::min(kSeg, prompt.size() - st.at);
                if (st.pi < st.points.size()) n = std::min(n, st.points[st.pi] - st.at);
                const bool last = st.at + n == prompt.size();
                logits = q4e->forward(std::span<const int32_t>(prompt.data() + st.at, n), last);
                st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + n));
                st.at += n;
                live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                    q4e_snapshot(s, prompt, st.at, st.salt, nullptr);
                bool cancel = false;
                {
                    std::lock_guard lk(job.mu);
                    cancel = job.cancel;
                }
                if (cancel) { st.r.finish = "abort"; aborted = true; break; }
                if (!solo || queued() > 0) break;
            }
        }
        if (aborted) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            q4e_finish_slot(s);
            return;
        }
        if (st.at == prompt.size()) {
            const int32_t first = sample_logits(logits, sp, st.rng);
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            if (job.images.empty() && sp.max_tokens <= 1) st.snap_end_logits = std::move(logits);
            else st.snap_end_logits.clear();
            st.pending_tok = first;
            st.phase = Q4eSlot::Decode;
            if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
        }
    }



    // Batched multi-sequence prefill for B in {2, 4, 8} concurrent text-only prompts sharing ONE Rolling-SRAM MoE pass.
    bool q4e_step_prefill_batch(const std::vector<uint32_t>& pf_slots, bool solo) {
        using clk = std::chrono::steady_clock;
        static const bool no_pf_batch = std::getenv("G2E_Q4E_NO_PF_BATCH") != nullptr;
        if (no_pf_batch || pf_slots.size() < 2 || !q4e->direct() || !q4e->direct()->prefill_ready()) return false;

        struct Cand { uint32_t slot; size_t avail; };
        std::vector<Cand> cands;
        cands.reserve(pf_slots.size());
        for (uint32_t s : pf_slots) {
            auto& st = q4e_slots[s];
            if (!st.job || !st.img_spans.empty()) continue;
            bool cancel = false;
            {
                std::lock_guard lk(st.job->mu);
                cancel = st.job->cancel;
            }
            if (cancel) continue;
            while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
            size_t lim = st.job->prompt.size();
            if (st.pi < st.points.size()) lim = std::min(lim, st.points[st.pi]);
            const size_t avail = lim > st.at ? lim - st.at : 0;
            if (avail >= 64u && q4e->slot_position(s) == st.at) cands.push_back({s, avail});
        }
        if (cands.size() < 2) return false;
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.avail > b.avail; });

        const uint32_t max_t = q4e->direct()->prefill_max_t();
        const uint32_t t_cap = solo ? max_t : std::min<uint32_t>(max_t, 4096u);
        static constexpr uint32_t kBuckets[] = {8192u, 4096u, 2048u, 1024u, 512u, 128u};
        static constexpr uint32_t kBs[] = {8u, 4u, 2u};
        uint32_t best_B = 0, best_L = 0, best_T = 0;
        for (uint32_t B : kBs) {
            if (cands.size() < B) continue;
            const size_t min_avail = cands[B - 1].avail;
            for (uint32_t T_tot : kBuckets) {
                if (T_tot > t_cap || (T_tot % B) != 0) continue;
                const uint32_t L = T_tot / B;
                if (L < 64u || (L % 64u) != 0 || L > min_avail) continue;
                if (T_tot > best_T || (T_tot == best_T && B > best_B)) {
                    best_B = B; best_L = L; best_T = T_tot;
                }
                break;
            }
        }
        if (best_B < 2) return false;

        std::vector<uint32_t> chosen(best_B);
        std::vector<std::span<const int32_t>> spans(best_B);
        bool any_last = false;
        for (uint32_t b = 0; b < best_B; ++b) {
            const uint32_t s = cands[b].slot;
            auto& st = q4e_slots[s];
            if (!reserve_q4e_kv(s, uint32_t(st.at + best_L + 16u))) return false;
            chosen[b] = s;
            spans[b] = std::span<const int32_t>(st.job->prompt.data() + st.at, best_L);
            if (st.at + best_L == st.job->prompt.size()) any_last = true;
        }

        std::vector<std::vector<float>> logits_vec;
        q4e->prefill_batch(chosen, spans, any_last, any_last ? &logits_vec : nullptr, nullptr, true);

        for (uint32_t b = 0; b < best_B; ++b) {
            const uint32_t s = chosen[b];
            auto& st = q4e_slots[s];
            const auto& prompt = st.job->prompt;
            st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + best_L));
            st.at += best_L;
            live_prefill_tokens.fetch_add(best_L, std::memory_order_relaxed);
            const bool last = (st.at == prompt.size());
            if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                q4e_snapshot(s, prompt, st.at, st.salt, nullptr);
            if (last) {
                const int32_t first = sample_logits(logits_vec[b], st.job->sp, st.rng);
                st.t1 = clk::now();
                st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
                if (st.job->sp.max_tokens <= 1) st.snap_end_logits = std::move(logits_vec[b]);
                else st.snap_end_logits.clear();
                st.pending_tok = first;
                st.phase = Q4eSlot::Decode;
                if (!q4e_emit(s, first) || q4e->slot_position(s) + 1 >= opt.max_model_len) q4e_finish_slot(s);
            }
        }
        return true;
    }

    // 2-slot batched speculative decode (2 x T=8 = 16 rows sharing ONE FP8 dense + Hybrid MoE + LM Head pass!).
    // Uses 0Tr-FGCB-Tree (N=8 prefix of 1-pass draft16) for BOTH greedy (T=0) AND 100% lossless Eq.11 (T>0)!
    bool q4e_step_decode_pair(uint32_t sA, uint32_t sB) {
        static const bool no_b2x8 = std::getenv("G2E_Q4E_NO_BATCH_DECODE") != nullptr;
        if (no_b2x8 || sA == sB || !q4e->dflash2_ready() || !q4e->direct() || !q4e->direct()->verify_batch_2x8_ready())
            return false;
        auto& stA = q4e_slots[sA];
        auto& stB = q4e_slots[sB];
        if (!stA.job || !stB.job) return false;
        const auto& spA = stA.job->sp;
        const auto& spB = stB.job->sp;
        const uint32_t posA = q4e->slot_position(sA);
        const uint32_t posB = q4e->slot_position(sB);
        const size_t leftA = spA.max_tokens > stA.r.tokens.size() ? spA.max_tokens - stA.r.tokens.size() : 0;
        const size_t leftB = spB.max_tokens > stB.r.tokens.size() ? spB.max_tokens - stB.r.tokens.size() : 0;
        if (posA + 8u > opt.max_model_len || posB + 8u > opt.max_model_len || leftA < 2 || leftB < 2) return false;
        if (!reserve_q4e_kv(sA, posA + 8u) || !reserve_q4e_kv(sB, posB + 8u)) return false;
        stA.has_next_d16 = false;
        stB.has_next_d16 = false;

        std::array<int32_t, 8> blkA{}, blkB{};
        std::array<int32_t, 8> parA{-1, 0, 1, 2, 3, 4, 5, 6}, parB{-1, 0, 1, 2, 3, 4, 5, 6};
        std::array<std::array<int32_t, 3>, 8> pos3dA{}, pos3dB{};
        Qwen4ExpDFlash2::Draft16Output d16A, d16B;
        const bool use_tree8 = q4e->dflash2()->tree16_ready();
        if (use_tree8) {
            q4e->select_slot(sA); const int64_t deltaA = q4e->mrope_delta();
            q4e->select_slot(sB); const int64_t deltaB = q4e->mrope_delta();
            std::array<float, 64> ruA{}, ruB{};
            std::uniform_real_distribution<float> uf(0.0f, 1.0f);
            if (!spA.greedy()) for (float& u : ruA) u = uf(stA.rng);
            if (!spB.greedy()) for (float& u : ruB) u = uf(stB.rng);
            q4e->dflash2()->draft_2x8(
                sA, stA.pending_tok, posA, sB, stB.pending_tok, posB, d16A, d16B,
                spA.greedy() ? 0.0f : float(spA.temperature), spA.greedy() ? nullptr : ruA.data(),
                spB.greedy() ? 0.0f : float(spB.temperature), spB.greedy() ? nullptr : ruB.data());
            for (uint32_t k = 0; k < 8; ++k) {
                blkA[k] = d16A.tokens[k]; parA[k] = d16A.par[k];
                blkB[k] = d16B.tokens[k]; parB[k] = d16B.par[k];
                const int32_t pA = int32_t(int64_t(posA + d16A.depth[k]) + deltaA);
                const int32_t pB = int32_t(int64_t(posB + d16B.depth[k]) + deltaB);
                pos3dA[k] = {pA, pA, pA};
                pos3dB[k] = {pB, pB, pB};
            }
        } else {
            Qwen4ExpDFlash2::DraftOutput doutA, doutB;
            q4e->select_slot(sA);
            const int64_t deltaA = q4e->mrope_delta();
            q4e->dflash2()->draft(stA.pending_tok, posA, doutA);
            q4e->select_slot(sB);
            const int64_t deltaB = q4e->mrope_delta();
            q4e->dflash2()->draft(stB.pending_tok, posB, doutB);
            blkA[0] = stA.pending_tok;
            blkB[0] = stB.pending_tok;
            for (uint32_t k = 0; k < 7; ++k) {
                blkA[size_t(k + 1)] = doutA.draft_tokens[k];
                blkB[size_t(k + 1)] = doutB.draft_tokens[k];
            }
            for (uint32_t k = 0; k < 8; ++k) {
                const int32_t pA = int32_t(int64_t(posA + k) + deltaA);
                const int32_t pB = int32_t(int64_t(posB + k) + deltaB);
                pos3dA[k] = {pA, pA, pA};
                pos3dB[k] = {pB, pB, pB};
                d16A.tokens[k] = blkA[k]; d16A.par[k] = parA[k]; d16A.depth[k] = k;
                d16B.tokens[k] = blkB[k]; d16B.par[k] = parB[k]; d16B.depth[k] = k;
            }
        }

        const bool want_logits = !spA.greedy() || !spB.greedy();
        const bool use_tk64 = want_logits && q4e->direct()->v16_topk64_ready() &&
                              (spA.greedy() || (spA.top_k > 0 && spA.top_k <= 64)) &&
                              (spB.greedy() || (spB.top_k > 0 && spB.top_k <= 64));
        std::array<int32_t, 8> amA{}, amB{};
        q4e->direct()->verify_batch_2x8(
            sA, blkA, pos3dA, sB, blkB, pos3dB, want_logits,
            nullptr, (!want_logits && spA.greedy()) ? &amA : nullptr,
            nullptr, (!want_logits && spB.greedy()) ? &amB : nullptr,
            parA, parB, use_tk64);

        Qwen4ExpDirect::TopK64Part tk16[16];
        if (use_tk64) q4e->direct()->download_v16_topk64_all(tk16);

        thread_local std::vector<float> q4e_lrow;
        const size_t V = q4e->config().vocab;
        if (want_logits && !use_tk64 && q4e_lrow.size() != V) q4e_lrow.resize(V);
        auto eval_half = [&](uint32_t row_base, const SamplingParams& sp, std::mt19937_64& rng,
                             const Qwen4ExpDFlash2::Draft16Output& d16,
                             const std::array<int32_t, 8>& blk, const std::array<int32_t, 8>& par,
                             const std::array<int32_t, 8>& am,
                             std::vector<int32_t>& path, std::vector<int32_t>& acc_toks,
                             std::vector<int32_t>& emitted) {
            path.clear(); acc_toks.clear(); emitted.clear();
            auto fetch_row = [&](int32_t cur) -> const float* {
                q4e->direct()->download_v16_logits_row(row_base + uint32_t(cur), q4e_lrow.data());
                return q4e_lrow.data();
            };
            if (sp.greedy()) {
                int32_t cur = 0;
                path.push_back(0);
                acc_toks.push_back(blk[0]);
                while (true) {
                    int32_t tok = 0;
                    if (!want_logits) {
                        tok = am[size_t(cur)];
                    } else if (use_tk64) {
                        const uint32_t row_id = row_base + uint32_t(cur);
                        tok = build_target_dist_topk64(tk16[row_id], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v16_raw_logits_rescaled(row_id, xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        })[0].first;
                    } else {
                        const float* row = fetch_row(cur);
                        tok = int32_t(std::max_element(row, row + V) - row);
                    }
                    emitted.push_back(tok);
                    int32_t nxt = -1;
                    for (int32_t n = cur + 1; n < 8; ++n) {
                        if (par[size_t(n)] == cur && blk[size_t(n)] == tok) { nxt = n; break; }
                    }
                    if (nxt >= 0) {
                        path.push_back(nxt);
                        acc_toks.push_back(tok);
                        cur = nxt;
                    } else {
                        break;
                    }
                }
            } else if (use_tk64) {
                q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                    const uint32_t row_id = row_base + uint32_t(cur);
                    return build_target_dist_topk64(tk16[row_id], V, sp, [&](float xsc) -> const float* {
                        if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                        q4e->direct()->download_v16_raw_logits_rescaled(row_id, xsc, q4e_lrow.data());
                        return q4e_lrow.data();
                    });
                }, rng, path, acc_toks, emitted, 8);
            } else {
                q4e_eq11_verify_tree(d16, fetch_row, V, sp, rng, path, acc_toks, emitted, 8);
            }
        };

        std::vector<int32_t> pathA, accTokA, emitA, pathB, accTokB, emitB;
        pathA.reserve(8); accTokA.reserve(8); emitA.reserve(8);
        pathB.reserve(8); accTokB.reserve(8); emitB.reserve(8);
        eval_half(0u, spA, stA.rng, d16A, blkA, parA, amA, pathA, accTokA, emitA);
        eval_half(8u, spB, stB.rng, d16B, blkB, parB, amB, pathB, accTokB, emitB);

        auto emit_half = [&](uint32_t s, uint32_t pos, const std::vector<int32_t>& emitted,
                             uint32_t& m_out, int32_t& last_out) -> bool {
            uint32_t m = 0;
            int32_t last_tok = emitted.back();
            bool keep = true;
            for (size_t i = 0; i < emitted.size(); ++i) {
                const int32_t tok_i = emitted[i];
                last_tok = tok_i;
                ++m;
                if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) { keep = false; break; }
            }
            m_out = m;
            last_out = last_tok;
            return keep;
        };

        uint32_t mA = 0, mB = 0;
        int32_t lastA = emitA.back(), lastB = emitB.back();
        const bool keepA = emit_half(sA, posA, emitA, mA, lastA);
        const bool keepB = emit_half(sB, posB, emitB, mB, lastB);

        q4e->direct()->commit_batch_2x8(
            mA, std::span<const int32_t>(accTokA.data(), mA),
            mB, std::span<const int32_t>(accTokB.data(), mB),
            std::span<const int32_t>(pathA.data(), mA),
            std::span<const int32_t>(pathB.data(), mB));

        stA.history.insert(stA.history.end(), accTokA.begin(), accTokA.begin() + long(mA));
        stA.pending_tok = lastA;
        stA.r.rounds++;
        stB.history.insert(stB.history.end(), accTokB.begin(), accTokB.begin() + long(mB));
        stB.pending_tok = lastB;
        stB.r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

        if (!keepA || q4e->slot_position(sA) + 1 >= opt.max_model_len) q4e_finish_slot(sA);
        if (!keepB || q4e->slot_position(sB) + 1 >= opt.max_model_len) q4e_finish_slot(sB);
        return true;
    }

    void q4e_step_decode(uint32_t s) {
        auto& st = q4e_slots[s];
        const auto& sp = st.job->sp;
        q4e->select_slot(s);
        const uint32_t pos = q4e->position();
        if (pos + 1 >= opt.max_model_len) { q4e_finish_slot(s); return; }

        const size_t tok_left = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;

        // Fast path 1: Verify16 + 0Tr-FGCB-Tree (greedy AND lossless Eq.11 T>0, both dense & sparse long-context!)
        static const bool no_v16 = std::getenv("G2E_Q4E_NO_VERIFY16") != nullptr;
        const bool can_v16 = !no_v16 && q4e->dflash2_ready() && q4e->dflash2()->draft16_ready() &&
                             q4e->direct() && q4e->direct()->verify16_ready() &&
                             pos + 16u <= opt.max_model_len && tok_left >= 2;
        if (can_v16 && reserve_q4e_kv(s, pos + 16u)) {
            q4e->select_slot(s);
            Qwen4ExpDFlash2::Draft16Output d16;
            if (st.has_next_d16 && st.next_d16_pos == pos && st.next_d16_anchor == st.pending_tok) {
                d16 = st.next_d16;
                st.has_next_d16 = false;
            } else {
                st.has_next_d16 = false;
                const bool allow_tree = sp.greedy() || q4e->dflash2()->tree16_ready();
                if (sp.greedy()) {
                    q4e->dflash2()->draft16(st.pending_tok, pos, allow_tree, d16);
                } else {
                    std::array<float, 64> rand_u{};
                    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                    for (float& u : rand_u) u = uf(st.rng);
                    q4e->dflash2()->draft16(st.pending_tok, pos, allow_tree, d16, float(sp.temperature), rand_u.data());
                }
            }
            if (d16.count == 16) {
                std::array<std::array<int32_t, 3>, 16> pos3d{};
                const int64_t delta = q4e->mrope_delta();
                for (uint32_t k = 0; k < 16; ++k) {
                    const int32_t p = int32_t(int64_t(pos + d16.depth[k]) + delta);
                    pos3d[k] = {p, p, p};
                }
                std::vector<int32_t> acc_path, acc_toks, emitted;
                acc_path.reserve(16); acc_toks.reserve(16); emitted.reserve(16);
                if (sp.greedy()) {
                    std::array<int32_t, 16> v_am{};
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, false, nullptr, &v_am);
                    if (q4e->dflash2_ready() && pos > 2048u) q4e->dflash2()->vc_set_topb_valid(s, true);
                    int32_t cur = 0;
                    acc_path.push_back(0);
                    acc_toks.push_back(d16.tokens[0]);
                    while (true) {
                        const int32_t tok = v_am[size_t(cur)];
                        emitted.push_back(tok);
                        int32_t nxt = -1;
                        for (int32_t n = cur + 1; n < 16; ++n) {
                            if (d16.par[size_t(n)] == cur && d16.tokens[size_t(n)] == tok) { nxt = n; break; }
                        }
                        if (nxt >= 0) {
                            acc_path.push_back(nxt);
                            acc_toks.push_back(tok);
                            cur = nxt;
                        } else {
                            break;
                        }
                    }
                } else if (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v16_topk64_ready()) {
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, nullptr, nullptr, true);
                    if (q4e->dflash2_ready() && pos > 2048u) q4e->dflash2()->vc_set_topb_valid(s, true);
                    Qwen4ExpDirect::TopK64Part tk16[16];
                    q4e->direct()->download_v16_topk64_all(tk16);
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                        return build_target_dist_topk64(tk16[size_t(cur)], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v16_raw_logits_rescaled(uint32_t(cur), xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }, st.rng, acc_path, acc_toks, emitted);
                } else {
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                    q4e->direct()->verify_block16(d16.tokens, pos3d, d16.par, true, nullptr, nullptr);
                    if (q4e->dflash2_ready() && pos > 2048u) q4e->dflash2()->vc_set_topb_valid(s, true);
                    auto fetch_row = [&](int32_t cur) -> const float* {
                        q4e->direct()->download_v16_logits_row(uint32_t(cur), q4e_lrow.data());
                        return q4e_lrow.data();
                    };
                    q4e_eq11_verify_tree(d16, fetch_row, V, sp, st.rng, acc_path, acc_toks, emitted);
                }

                uint32_t m = 0;
                int32_t last_tok = emitted.back();
                bool keep = true;
                for (size_t i = 0; i < emitted.size(); ++i) {
                    const int32_t tok_i = emitted[i];
                    last_tok = tok_i;
                    ++m;
                    if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                        keep = false;
                        break;
                    }
                }
                const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
                const bool want_nd = keep && (pos + m + 16u <= opt.max_model_len) && (tok_left_after >= 2);
                Qwen4ExpDirect::CommitNextDraft nd;
                std::array<float, 64> next_ru{};
                if (want_nd) {
                    nd.next_anchor = last_tok;
                    nd.out = &st.next_d16;
                    if (!sp.greedy()) {
                        nd.temp = float(sp.temperature);
                        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                        for (float& u : next_ru) u = uf(st.rng);
                        nd.rand_u_64 = next_ru.data();
                    }
                }
                q4e->direct()->commit_verify16(m, std::span<const int32_t>(acc_path.data(), m),
                                               std::span<const int32_t>(acc_toks.data(), m),
                                               want_nd ? &nd : nullptr);
                if (want_nd && nd.done) {
                    st.has_next_d16 = true;
                    st.next_d16_pos = pos + m;
                    st.next_d16_anchor = last_tok;
                } else {
                    st.has_next_d16 = false;
                }
                st.history.insert(st.history.end(), acc_toks.begin(), acc_toks.begin() + long(m));
                st.pending_tok = last_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
                return;
            }
            if (d16.count == 8 && q4e->direct()->verify_ready()) {
                std::array<int32_t, 8> blk8{};
                std::array<int32_t, 8> par8{};
                std::array<std::array<int32_t, 3>, 8> pos3d8{};
                const int64_t delta = q4e->mrope_delta();
                for (uint32_t k = 0; k < 8; ++k) {
                    blk8[k] = d16.tokens[k];
                    par8[k] = d16.par[k];
                    const int32_t p = int32_t(int64_t(pos + d16.depth[k]) + delta);
                    pos3d8[k] = {p, p, p};
                }
                std::vector<int32_t> acc_path, acc_toks, emitted;
                acc_path.reserve(8); acc_toks.reserve(8); emitted.reserve(8);
                if (sp.greedy()) {
                    std::array<int32_t, 8> v_am{};
                    q4e->direct()->verify_block(blk8, pos3d8, false, nullptr, &v_am, par8);
                    int32_t cur = 0;
                    acc_path.push_back(0);
                    acc_toks.push_back(blk8[0]);
                    while (true) {
                        const int32_t tok = v_am[size_t(cur)];
                        emitted.push_back(tok);
                        int32_t nxt = -1;
                        for (int32_t n = cur + 1; n < 8; ++n) {
                            if (par8[size_t(n)] == cur && blk8[size_t(n)] == tok) { nxt = n; break; }
                        }
                        if (nxt >= 0) {
                            acc_path.push_back(nxt);
                            acc_toks.push_back(tok);
                            cur = nxt;
                        } else {
                            break;
                        }
                    }
                } else if (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v8_topk64_ready()) {
                    q4e->direct()->verify_block(blk8, pos3d8, true, nullptr, nullptr, par8, true);
                    Qwen4ExpDirect::TopK64Part tk8[8];
                    q4e->direct()->download_v8_topk64_all(tk8);
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    q4e_eq11_verify_tree_dist(d16, [&](int32_t cur) {
                        return build_target_dist_topk64(tk8[size_t(cur)], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v8_raw_logits_rescaled(uint32_t(cur), xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }, st.rng, acc_path, acc_toks, emitted, 8);
                } else {
                    thread_local std::vector<float> q4e_lrow;
                    const size_t V = q4e->config().vocab;
                    if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                    q4e->direct()->verify_block(blk8, pos3d8, true, nullptr, nullptr, par8);
                    auto fetch_row = [&](int32_t cur) -> const float* {
                        q4e->direct()->download_v8_logits_row(uint32_t(cur), q4e_lrow.data());
                        return q4e_lrow.data();
                    };
                    q4e_eq11_verify_tree(d16, fetch_row, V, sp, st.rng, acc_path, acc_toks, emitted, 8);
                }

                uint32_t m = 0;
                int32_t last_tok = emitted.back();
                bool keep = true;
                for (size_t i = 0; i < emitted.size(); ++i) {
                    const int32_t tok_i = emitted[i];
                    last_tok = tok_i;
                    ++m;
                    if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                        keep = false;
                        break;
                    }
                }
                const size_t tok_left_after = sp.max_tokens > st.r.tokens.size() ? sp.max_tokens - st.r.tokens.size() : 0;
                const bool want_nd = keep && (pos + m + 16u <= opt.max_model_len) && (tok_left_after >= 2);
                Qwen4ExpDirect::CommitNextDraft nd;
                std::array<float, 64> next_ru{};
                if (want_nd) {
                    nd.next_anchor = last_tok;
                    nd.out = &st.next_d16;
                    if (!sp.greedy()) {
                        nd.temp = float(sp.temperature);
                        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                        for (float& u : next_ru) u = uf(st.rng);
                        nd.rand_u_64 = next_ru.data();
                    }
                }
                q4e->direct()->commit_verify(m, std::span<const int32_t>(acc_toks.data(), m),
                                             std::span<const int32_t>(acc_path.data(), m),
                                             want_nd ? &nd : nullptr);
                if (want_nd && nd.done) {
                    st.has_next_d16 = true;
                    st.next_d16_pos = pos + m;
                    st.next_d16_anchor = last_tok;
                } else {
                    st.has_next_d16 = false;
                }
                st.history.insert(st.history.end(), acc_toks.begin(), acc_toks.begin() + long(m));
                st.pending_tok = last_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
                return;
            }
        }
        st.has_next_d16 = false;

        // Fast path 2: Verify8 fallback (when pos + 8 <= max_model_len < pos + 16, or adaptive B=8 / Verify16 disabled)
        const bool can_spec = q4e->dflash2_ready() && q4e->direct() && q4e->direct()->verify_ready() &&
                              pos + 8u <= opt.max_model_len && tok_left >= 2;
        if (can_spec && reserve_q4e_kv(s, pos + 8u)) {
            q4e->select_slot(s);
            Qwen4ExpDFlash2::DraftOutput dout;
            q4e->dflash2()->draft(st.pending_tok, pos, dout);

            std::array<int32_t, 8> blk{};
            blk[0] = st.pending_tok;
            for (uint32_t k = 0; k < 7; ++k) blk[size_t(k + 1)] = dout.draft_tokens[k];

            std::array<std::array<int32_t, 3>, 8> pos3d{};
            const int64_t delta = q4e->mrope_delta();
            for (uint32_t k = 0; k < 8; ++k) {
                const int32_t p = int32_t(int64_t(pos + k) + delta);
                pos3d[k] = {p, p, p};
            }

            uint32_t j = 0;
            int32_t bonus = 0;
            if (sp.greedy()) {
                std::array<int32_t, 8> v_am{};
                q4e->direct()->verify_block(blk, pos3d, false, nullptr, &v_am);
                if (q4e->dflash2_ready() && pos > 2048u) q4e->dflash2()->vc_set_topb_valid(s, true);
                while (j < 7 && v_am[j] == blk[size_t(j + 1)]) ++j;
                bonus = v_am[j];
            } else {
                const bool use_tk64 = (sp.top_k > 0 && sp.top_k <= 64 && q4e->direct()->v8_topk64_ready());
                Qwen4ExpDirect::TopK64Part tk8[8];
                thread_local std::vector<float> q4e_lrow;
                const size_t V = q4e->config().vocab;
                if (!use_tk64 && q4e_lrow.size() != V) q4e_lrow.resize(V);
                q4e->direct()->verify_block(blk, pos3d, true, nullptr, nullptr, {}, use_tk64);
                if (q4e->dflash2_ready() && pos > 2048u) q4e->dflash2()->vc_set_topb_valid(s, true);
                if (use_tk64) q4e->direct()->download_v8_topk64_all(tk8);
                auto row_dist = [&](uint32_t r) {
                    if (use_tk64) {
                        return build_target_dist_topk64(tk8[r], V, sp, [&](float xsc) -> const float* {
                            if (q4e_lrow.size() != V) q4e_lrow.resize(V);
                            q4e->direct()->download_v8_raw_logits_rescaled(r, xsc, q4e_lrow.data());
                            return q4e_lrow.data();
                        });
                    }
                    q4e->direct()->download_v8_logits_row(r, q4e_lrow.data());
                    return build_target_dist(q4e_lrow.data(), V, sp);
                };
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::vector<std::pair<int32_t, double>> rej_p;
                while (j < 7) {
                    auto pa = row_dist(j);
                    const int32_t dtok = blk[size_t(j + 1)];
                    double pd = 0.0;
                    for (const auto& [id, pr] : pa)
                        if (id == dtok) { pd = pr; break; }
                    if (u01(st.rng) < pd) {
                        ++j;
                    } else {
                        rej_p = std::move(pa);
                        break;
                    }
                }
                if (j == 7) {
                    bonus = draw_dist(row_dist(7u), st.rng);
                } else {
                    const int32_t dtok = blk[size_t(j + 1)];
                    double total = 0.0;
                    for (const auto& [id, pr] : rej_p)
                        if (id != dtok) total += pr;
                    if (total <= 0.0) {
                        bonus = draw_dist(rej_p, st.rng);
                    } else {
                        double u = std::uniform_real_distribution<double>(0.0, total)(st.rng);
                        bonus = rej_p.back().first;
                        for (const auto& [id, pr] : rej_p) {
                            if (id == dtok) continue;
                            u -= pr;
                            if (u <= 0.0) { bonus = id; break; }
                        }
                    }
                }
            }

            uint32_t m = 0;
            int32_t last_tok = bonus;
            bool keep = true;
            for (uint32_t i = 0; i <= j; ++i) {
                const int32_t tok_i = (i < j) ? blk[size_t(i + 1)] : bonus;
                last_tok = tok_i;
                ++m;
                if (!q4e_emit(s, tok_i) || pos + m + 1 >= opt.max_model_len) {
                    keep = false;
                    break;
                }
            }
            q4e->direct()->commit_verify(m, std::span<const int32_t>(blk.data(), m));
            st.history.insert(st.history.end(), blk.begin(), blk.begin() + long(m));
            st.pending_tok = last_tok;
            st.r.rounds++;
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            if (!keep || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
            return;
        }

        if (!reserve_q4e_kv(s, pos + 1)) {
            q4e_finish_slot(s, "KV cache budget exceeded during decode", true);
            return;
        }
        q4e->select_slot(s);
        int32_t nt = 0;
        if (sp.greedy()) {
            nt = q4e->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
        } else {
            const auto lg = q4e->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
            nt = sample_logits(lg, sp, st.rng);
        }
        st.history.push_back(st.pending_tok);
        st.pending_tok = nt;
        st.r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
        if (!q4e_emit(s, nt) || q4e->position() + 1 >= opt.max_model_len) q4e_finish_slot(s);
    }

    void q4e_scheduler() {
        while (true) {
            std::vector<std::pair<uint32_t, std::shared_ptr<Job>>> starting;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& st : q4e_slots)
                        if (st.phase != Q4eSlot::Idle || st.snap_pending) return true;
                    return false;
                });
                uint64_t held = 0;
                for (uint32_t s = 0; s < q4e_slots.size(); ++s)
                    if (q4e_slots[s].phase != Q4eSlot::Idle) held += q4e->slot_kv(s);
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = q4e_kv_estimate(*job);
                    if (need > kv_budget) {
                        std::lock_guard jl(job->mu);
                        job->error = "not enough device memory for the KV cache of this request";
                        job->done = true;
                        job->cv.notify_one();
                        queue.pop_front();
                        continue;
                    }
                    if (held + need > kv_budget) break;
                    const uint64_t salt = job_image_salt(*job);
                    const int s = pick_q4e_slot(*job, salt);
                    if (s < 0) break;
                    held += need;
                    q4e_slots[size_t(s)].phase = Q4eSlot::Prefill;
                    starting.push_back({uint32_t(s), job});
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (auto& [s, job] : starting) {
                try {
                    q4e_begin_slot(s, std::move(job));
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_exp slot %u begin: %s\n", s, e.what());
                    q4e_finish_slot(s, e.what(), true);
                }
            }
            std::vector<uint32_t> decoding, prefilling;
            for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                if (q4e_slots[s].phase == Q4eSlot::Decode) decoding.push_back(s);
                else if (q4e_slots[s].phase == Q4eSlot::Prefill) prefilling.push_back(s);
            }
            std::sort(prefilling.begin(), prefilling.end(), [&](uint32_t a, uint32_t b) {
                return q4e_slots[a].used < q4e_slots[b].used;
            });

            size_t di = 0;
            while (di < decoding.size()) {
                if (di + 1 < decoding.size()) {
                    const uint32_t sA = decoding[di], sB = decoding[di + 1];
                    bool batched = false;
                    try {
                        batched = q4e_step_decode_pair(sA, sB);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp slots (%u,%u) batch decode: %s\n", sA, sB, e.what());
                        q4e_finish_slot(sA, e.what(), true);
                        q4e_finish_slot(sB, e.what(), true);
                        batched = true;
                    }
                    if (batched) { di += 2; continue; }
                }
                const uint32_t s = decoding[di++];
                try {
                    q4e_step_decode(s);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] qwen4_exp slot %u decode: %s\n", s, e.what());
                    q4e_finish_slot(s, e.what(), true);
                }
            }
            if (!prefilling.empty()) {
                bool batched_pf = false;
                if (prefilling.size() >= 2) {
                    try {
                        batched_pf = q4e_step_prefill_batch(prefilling, decoding.empty());
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp batch prefill failed (%s); falling back\n", e.what());
                    }
                }
                if (!batched_pf) {
                    const uint32_t s = prefilling.front();
                    try {
                        q4e_step_prefill(s, decoding.empty());
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] qwen4_exp slot %u prefill: %s\n", s, e.what());
                        q4e_finish_slot(s, e.what(), true);
                    }
                }
            } else if (decoding.empty() && queued() == 0) {
                for (uint32_t s = 0; s < q4e_slots.size(); ++s) {
                    if (q4e_slots[s].phase == Q4eSlot::Idle && q4e_slots[s].snap_pending) {
                        q4e_flush_slot_snapshot(s, true);
                        break;
                    }
                }
            }
            uint32_t active = 0, ndec = 0, npf = 0;
            for (const auto& st : q4e_slots) {
                active += (st.phase != Q4eSlot::Idle);
                ndec += (st.phase == Q4eSlot::Decode);
                npf += (st.phase == Q4eSlot::Prefill);
            }
            slots_active = active;
            slots_decoding = ndec;
            slots_prefilling = npf;
            const uint64_t kvu = q4e->kv_total();
            if (kvu != kv_used.load(std::memory_order_relaxed) || !starting.empty() || active == 0) {
                kv_used = kvu;
                device_free_bytes = dev->info().free_bytes;
            }
        }
    }

};

}  // namespace

std::unique_ptr<ServerBackend> make_qwen4_exp_backend(Options opt) {
    return std::make_unique<Qwen4ExpBackend>(std::move(opt));
}

}  // namespace g2e::server
