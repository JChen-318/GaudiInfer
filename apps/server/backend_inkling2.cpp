// Inkling-2-Mini server backend (looped NVFP4/MXFP8 MoE + DSpark + dynamic KV + InklingVision).
// Isolated module: zero includes or symbols from Qwen3.5 / Qwen4 / H3.
#include "common.hpp"

#include "g2e/inkling2.hpp"
#include "g2e/inkling2_dspark.hpp"
#include "g2e/inkling_vision.hpp"

#include <algorithm>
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

class Inkling2Backend final : public ServerBackend {
public:
    explicit Inkling2Backend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    void load() override { load_inkling(); }
    bool is_inkling() const override { return true; }
    bool has_vision() const override { return ink_vision != nullptr; }
    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        return preprocess_inkling_image(rgb, w, h, ink_max_image_tokens, ink_vision->patch(), ink_vision->merge());
    }
    int32_t image_token() const override { return ink_vision->image_token(); }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", ink_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = ink->engine_summary();
        j["bf16_cache"] = {{"mode", ink_bf16_mode},
                           {"cached_layers", ink_bf16_cached},
                           {"total_layers", ink_bf16_total},
                           {"staging", ink_bf16_staging},
                           {"bytes_gib", double(ink_bf16_bytes) / double(1ull << 30)},
                           {"kv_budget_gib", double(kv_budget) / double(1ull << 30)},
                           {"kv_budget_tokens", ink_kv_budget_tokens},
                           {"drafter_kv_reserve_gib", double(ink_dspark_kv_reserve) / double(1ull << 30)}};
        j["drafter"] = ink_drafter ? "DSpark" : "none";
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

    std::string banner_suffix() const override { return ", Inkling-2 looped MoE"; }

private:
    std::unique_ptr<Inkling2> ink;
    std::unique_ptr<InklingVision> ink_vision;
    std::unique_ptr<InkDSpark> ink_drafter;
    int ink_taps_owner = -1;
    double spec_succ_g = 2.6, spec_tri_g = 4.0, spec_cost_g[5] = {0, 8.6, 13.5, 15.7, 17.3};
    double spec_succ_s = 2.4, spec_tri_s = 4.0, spec_cost_s[5] = {0, 9.2, 14.5, 16.5, 18.0};
    uint32_t ink_max_image_tokens = 4096;
    std::string ink_bf16_mode;
    uint32_t ink_bf16_cached = 0, ink_bf16_total = 0;
    bool ink_bf16_staging = false;
    uint64_t ink_bf16_bytes = 0, ink_kv_budget_tokens = 0, ink_dspark_kv_reserve = 0;
    struct InkSlot {
        enum Phase : uint8_t { Idle = 0, Prefill = 1, Decode = 2 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        std::vector<int32_t> history;
        uint64_t salt = 0;
        bool history_draft = false;
        uint64_t used = 0;
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        size_t at = 0, pi = 0;
        std::vector<size_t> points;
        bool spec = false;
        uint32_t last_rows = 0;
        uint64_t tap_row_off = 0;
        uint32_t plain_left = 0;
        bool probe = false;
        int32_t pending_tok = 0;
        std::mt19937_64 rng;
        std::unique_ptr<DeviceBuffer> image_feats;
        struct PendingImg { uint32_t pos, rows; uint64_t off; };
        std::vector<PendingImg> pending_imgs;
    };
    std::vector<InkSlot> ink_slots;
    struct InkSnap {
        std::vector<int32_t> tokens;
        uint64_t salt = 0, used = 0, bytes = 0, draft_off = 0;
        bool has_draft = false;
        std::vector<float> last_logits;
        std::vector<uint16_t> last_taps;
        std::unique_ptr<HostBuffer> buf;
    };
    std::vector<InkSnap> ink_snaps;
    uint64_t ink_snap_budget = 0, ink_snap_tick = 0;

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        ink_snap_budget = req;
        ink_snap_budget_live.store(req, std::memory_order_relaxed);
        uint64_t held = 0;
        for (const auto& sn : ink_snaps) held += sn.bytes;
        if (held > ink_snap_budget) {
            stream->synchronize();
            while (held > ink_snap_budget && !ink_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < ink_snaps.size(); ++i)
                    if (ink_snaps[i].used < ink_snaps[v].used) v = i;
                held -= ink_snaps[v].bytes;
                ink_snaps.erase(ink_snaps.begin() + long(v));
            }
        }
        ink_snap_used_bytes.store(held, std::memory_order_relaxed);
        ink_snap_count.store(ink_snaps.size(), std::memory_order_relaxed);
        std::fprintf(stderr, "[g2e] inkling2 host-RAM prefix cache budget updated: %.1f GiB (resident %.2f GiB)\n",
                     double(ink_snap_budget) / double(1ull << 30), double(held) / double(1ull << 30));
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    // ---- Inkling-2 engine --------------------------------------------------------------------------------------
    void load_inkling() {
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
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] inkling2 weights %.2f GiB in %.1f s\n", up.gib, up.seconds);
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 16384u);
        ink = std::make_unique<Inkling2>(*dev, *stream, *target, opt.max_model_len, opt.slots, init_cap);
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            ink_vision = std::make_unique<InklingVision>(*dev, *stream, *vpack);
            // one image token per 40x40 cell; larger images are shrunk to fit (default 4096 tokens)
            if (opt.max_image_pixels) ink_max_image_tokens = uint32_t(std::max<uint64_t>(1, opt.max_image_pixels / 1600));
            std::fprintf(stderr, "[g2e] inkling vision weights %.2f GiB in %.1f s (images up to %u tokens)\n", vu.gib, vu.seconds,
                         ink_max_image_tokens);
        }
        eos = {ink->config().eos};
        if (gc.contains("eos_token_id")) {
            eos.clear();
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        const std::string eng_summary = ink->engine_summary();
        std::fprintf(stderr, "[g2e] inkling2 engine: %s\n", eng_summary.c_str());
        // the drafts are verified through the Direct engine: without it the drafter would only take device memory
        const bool can_spec = ink_spec_on();
        if (!opt.draft_pack.empty() && !can_spec)
            std::fprintf(stderr, "[g2e] inkling2: --draft-pack ignored (speculation needs the Direct engine)\n");
        if (!opt.draft_pack.empty() && can_spec && !std::getenv("G2E_INK_NO_SPEC")) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            ink_drafter = std::make_unique<InkDSpark>(*dev, *stream, *draft, *target, opt.max_model_len);
            std::fprintf(stderr, "[g2e] inkling2 DSpark drafter %.2f GiB in %.1f s (max ctx %u)\n", du.gib, du.seconds,
                         ink_drafter->max_context());
        }
        // warm-up: Direct decode + DSpark first (allocates Synapse workspace before BF16 cache sizing), then
        // explicit BF16 cache sizing once all packs are loaded, then prefill warm-up
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> ids = tok->encode(tpl->render({{"messages", ojson::array({{{"role", "user"}, {"content", "Hello"}}})},
                                                           {"add_generation_prompt", true}}));
        while (ids.size() < 511) ids.push_back(ids.back());
        const bool direct_active = ink->direct_engine();
        const bool direct_full_dec = ink->direct_full_decode();
        if (direct_full_dec) {
            if (ink_drafter) {
                ink->set_aux_capture(true);
                ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
                ink_drafter->precompile();
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), 1, 0);
                ink->invalidate_sram();
                const auto d = ink_drafter->draft(ids.back(), ink->position(), ink->taps(), 0, ink->tap_stride(), 3);
                ink->invalidate_sram();
                {
                    std::mt19937_64 warm_rng(42);
                    (void)ink_drafter->draft_sampled(ids.back(), ink->position(), ink->taps(), 0, ink->tap_stride(),
                                                     0.7f, 50, 0.95f, 0.0f, warm_rng, 3);
                    ink->invalidate_sram();
                }
                for (uint32_t T = 2; T <= 4; ++T) {
                    if (!ink->can_verify(T)) continue;
                    std::vector<int32_t> blk = {ids.back()};
                    blk.insert(blk.end(), d.begin(), d.begin() + (T - 1));
                    ink->verify(blk);
                    ink->accept(1);
                }
                ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
                ink->set_aux_capture(false);
                ink_drafter->reset();
            } else {
                for (int i = 0; i < 3; ++i) ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
            }
            ink->reset();
        }
        // Size the static BF16 expert cache once all packs and non-prefill workspaces are resident.
        // InkDirect::init_bf16_cache reserves kMarginBytes (4 GiB) + max(0, kv_need_bytes - ink->kv_total());
        // pass target KV need plus any unallocated lazy DSpark KV slots. No-op in Synapse-only mode (24/24 expanded at load).
        const uint64_t dspark_kv_total = ink_drafter ? uint64_t(opt.slots) * ink_drafter->slot_bytes() : 0;
        const uint64_t dspark_kv_held = (ink_drafter && ink_drafter->slot_allocated(0)) ? ink_drafter->slot_bytes() : 0;
        const uint64_t dspark_kv_unalloc = dspark_kv_total - dspark_kv_held;
        const uint64_t kv_rows_need = std::min<uint64_t>(uint64_t(opt.slots) * opt.max_model_len, 1048576ull);
        const uint64_t target_kv_need = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30))
                                                       : ink->kv_bytes_for(uint32_t(kv_rows_need));
        ink->init_bf16_cache(target_kv_need + dspark_kv_unalloc);
        // Prefill warm-up: masked short/tail prefill, full 1024-token chunk, and (when Direct decode was off) decode
        ink->forward(ids, true);
        if (!direct_full_dec) {
            for (int i = 0; i < 3; ++i) ink->forward_argmax(std::span<const int32_t>(&ids.back(), 1));
        }
        {
            std::vector<int32_t> big = ids;
            while (big.size() < 1024) big.push_back(ids.back());
            for (const size_t n : {size_t(17), size_t(1024)}) {
                ink->reset();
                ink->forward(std::span<const int32_t>(big.data(), n), true);
            }
            ink->reset();
        }
        if (ink_drafter) {
            ink->reset();
            ink->set_aux_capture(true);
            ink->set_tap_hook([&](uint32_t p0, uint32_t n) {
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), n, p0);
                ink->invalidate_sram();
            });
            ink->forward(ids, true);
            ink->set_tap_hook({});
            ink->set_aux_capture(false);
            ink_drafter->reset();
            ink_drafter->set_slot_allocated(0, false);
        }
        ink->reset();
        ink->set_capacity(0);
        // Create remaining slots lazily (0 KV bytes) and fix the shared dynamic KV budget from what is left
        for (uint32_t k = 1; k < opt.slots; ++k) {
            ink->add_slot(0);
            if (ink_drafter) ink_drafter->add_slot(false);
        }
        ink->select_slot(0);
        const auto dinfo = dev->info();
        const uint64_t free_now = dinfo.free_bytes;
        device_free_bytes = free_now;
        device_total_bytes = dinfo.total_bytes;
        const uint64_t reserve = kMarginBytes + dspark_kv_total;
        const uint64_t max_kv = free_now > reserve ? free_now - reserve : 0;
        if (opt.kv_gib > 0) {
            const uint64_t req_kv = uint64_t(opt.kv_gib * double(1ull << 30));
            if (req_kv > max_kv) {
                std::fprintf(stderr, "[g2e] inkling2: --kv-cache-gib %.2f exceeds available %.2f GiB (after %.0f GiB margin%s); clamping\n",
                             opt.kv_gib, double(max_kv) / double(1ull << 30), double(kMarginBytes) / double(1ull << 30),
                             dspark_kv_total ? " + drafter KV" : "");
                kv_budget = max_kv;
            } else {
                kv_budget = req_kv;
            }
        } else {
            kv_budget = max_kv;
        }
        ink_slots.resize(opt.slots);
        kv_used = ink->kv_total();
        const auto& icfg = ink->config();
        ink_bf16_cached = 0;
        ink_bf16_total = icfg.layers;
        for (uint32_t L = 0; L < icfg.layers; ++L)
            if (ink->bf16_layer(L).cached) ++ink_bf16_cached;
        ink_bf16_staging = ink->bf16_staging_w13() != 0;
        const uint64_t layer_bf16_bytes = ((ink->bf16_w13_bytes() + 255ull) & ~255ull) +
                                          ((ink->bf16_w2_bytes() + 255ull) & ~255ull);
        ink_bf16_bytes = uint64_t(ink_bf16_cached + (ink_bf16_staging ? 1u : 0u)) * layer_bf16_bytes;
        if (!direct_active) {
            ink_bf16_mode = "synapse";
        } else {
            const char* env = std::getenv("G2E_INK_BF16_CACHE");
            ink_bf16_mode = (env && *env) ? std::string(env) : std::string("auto");
        }
        ink_dspark_kv_reserve = dspark_kv_total;
        ink_kv_budget_tokens = kv_budget / ink->kv_bytes_for(1);
        std::fprintf(stderr, "[g2e] inkling2 warm-up %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
        const std::string dspark_note = dspark_kv_total
            ? ", drafter KV reserve " + std::to_string(uint64_t(std::llround(double(dspark_kv_total) / double(1ull << 20)))) + " MiB"
            : std::string();
        std::fprintf(stderr, "[g2e] inkling2 %u slots (max ctx %u, batched Direct=%d): bf16_cache mode=%s %u/%u layers%s (%.2f GiB), "
                             "KV budget %.2f GiB (%llu tokens = %.0fK)%s (device free %.2f GiB)\n",
                     opt.slots, opt.max_model_len, int(ink->can_decode_batch()),
                     ink_bf16_mode.c_str(), ink_bf16_cached, ink_bf16_total, ink_bf16_staging ? "+staging" : "",
                     double(ink_bf16_bytes) / double(1ull << 30),
                     double(kv_budget) / double(1ull << 30), (unsigned long long)ink_kv_budget_tokens,
                     double(ink_kv_budget_tokens) / 1024.0, dspark_note.c_str(), double(free_now) / double(1ull << 30));
        {
            const char* e = std::getenv("G2E_INK_SNAPSHOT_GB");
            ink_snap_budget = uint64_t(std::max(0.0, e ? std::atof(e) : 32.0) * double(1ull << 30));
            ink_snap_budget_live.store(ink_snap_budget, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2e] inkling2 host-RAM prefix cache budget %.1f GiB\n", double(ink_snap_budget) / double(1ull << 30));
        }
        sched_thread = std::thread([this] { ink_scheduler(); });
        sched_thread.detach();
    }

    // speculation: on when the Direct engine verifies 4-token blocks (G2E_INK_SPEC=1 forces it on, 0 off)
    bool ink_spec_on() const {
        static const int spec_env = std::getenv("G2E_INK_SPEC") ? std::atoi(std::getenv("G2E_INK_SPEC")) : -1;
        return spec_env > 0 || (spec_env < 0 && ink->can_verify(4));
    }
    bool ink_job_spec(const Job& job) const {
        return ink_drafter && ink_spec_on() && job.prompt.size() + 16 < ink_drafter->max_context();
    }

    uint64_t ink_kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048u) + 17u);
        return ink->kv_bytes_for(ink->round_capacity(want));
    }

    int pick_ink_slot(const Job& job, uint64_t salt, bool spec) const {
        int best = -1;
        size_t best_match = 0;
        int best_fit = -1;
        bool best_same = false;
        const uint32_t need_rows = uint32_t(job.prompt.size() + 16);
        const uint32_t cur_slot = ink->slot();
        for (uint32_t s = 0; s < ink_slots.size(); ++s) {
            const auto& st = ink_slots[s];
            if (st.phase != InkSlot::Idle) continue;
            const size_t match = job.images.empty() && st.salt == salt && !st.history.empty() &&
                                 (!spec || st.history_draft) && st.history.size() < job.prompt.size() &&
                                 ink->slot_position(s) == st.history.size() &&
                                 std::equal(st.history.begin(), st.history.end(), job.prompt.begin())
                                     ? st.history.size()
                                     : 0;
            const uint32_t cap = ink->slot_capacity(s);
            const int fit = cap >= need_rows ? 2 : (cap > 0 ? 1 : 0);
            // Among equally-fitting uncached slots, prefer the currently active slot whose prefill plans are already hot.
            const bool same = (s == cur_slot) && (fit == 2);
            const bool better = best < 0 || match > best_match ||
                                (match == best_match &&
                                 (fit > best_fit ||
                                  (fit == best_fit &&
                                   (same > best_same ||
                                    (same == best_same && st.used < ink_slots[size_t(best)].used)))));
            if (better) {
                best = int(s);
                best_match = match;
                best_fit = fit;
                best_same = same;
            }
        }
        return best;
    }

    bool reserve_ink_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t min_cap = ink->round_capacity(std::min<uint32_t>(need_rows, opt.max_model_len));
        const uint32_t cur_cap = ink->slot_capacity(slot);
        if (min_cap <= cur_cap) return true;
        const uint32_t grow_rows = std::max<uint32_t>(need_rows, cur_cap ? std::min<uint32_t>(cur_cap * 2u, opt.max_model_len) : 16384u);
        uint32_t want_cap = ink->round_capacity(std::min<uint32_t>(grow_rows, opt.max_model_len));
        if (want_cap > min_cap && ink->kv_total() + (ink->kv_bytes_for(want_cap) - ink->kv_bytes_for(cur_cap)) > kv_budget)
            want_cap = min_cap;
        const uint64_t delta = ink->kv_bytes_for(want_cap) - ink->kv_bytes_for(cur_cap);
        while (ink->kv_total() + delta > kv_budget) {
            int v = -1;
            for (uint32_t s = 0; s < ink_slots.size(); ++s) {
                if (s != slot && ink_slots[s].phase == InkSlot::Idle && ink->slot_capacity(s) > 0 &&
                    (v < 0 || ink_slots[s].used < ink_slots[size_t(v)].used))
                    v = int(s);
            }
            if (v < 0) return false;
            ink->select_slot(uint32_t(v));
            ink->set_capacity(0);
            ink_slots[size_t(v)].history.clear();
            ink_slots[size_t(v)].history_draft = false;
            if (ink_drafter) ink_drafter->set_slot_allocated(uint32_t(v), false);
            ++kv_evictions;
        }
        ink->select_slot(slot);
        ink->set_capacity(want_cap);
        kv_used = ink->kv_total();
        return true;
    }

    void ink_snapshot(uint32_t s, const std::vector<int32_t>& prompt, size_t n, uint64_t salt, bool with_draft,
                      uint32_t last_rows, const std::vector<float>* end_logits = nullptr) {
        if (!ink_snap_budget || n < 16) return;
        const bool want_draft = with_draft && ink_drafter != nullptr && ink_drafter->slot_allocated(s) &&
                                n <= ink_drafter->max_context();
        int existing = -1;
        for (size_t i = 0; i < ink_snaps.size(); ++i) {
            auto& sn = ink_snaps[i];
            if (sn.salt == salt && sn.tokens.size() == n && std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) {
                sn.used = ++ink_snap_tick;
                const bool need_draft = want_draft && !sn.has_draft;
                const bool need_logits = end_logits && !end_logits->empty() && sn.last_logits.empty();
                const bool need_taps = want_draft && end_logits && sn.last_taps.empty();
                if (!need_draft && !need_logits && !need_taps) return;
                existing = int(i);
                break;
            }
        }
        ink->select_slot(s);
        const uint64_t tbytes = (ink->state_bytes(uint32_t(n)) + 4095) / 4096 * 4096;
        const uint64_t bytes = tbytes + (want_draft ? ink_drafter->rows_bytes(uint32_t(n)) : 0);
        if (bytes > ink_snap_budget) return;
        try {
            if (existing >= 0) ink_snaps.erase(ink_snaps.begin() + existing);
            uint64_t held = 0;
            for (auto& sn : ink_snaps) held += sn.bytes;
            while (held + bytes > ink_snap_budget && !ink_snaps.empty()) {
                size_t v = 0;
                for (size_t i = 1; i < ink_snaps.size(); ++i) if (ink_snaps[i].used < ink_snaps[v].used) v = i;
                held -= ink_snaps[v].bytes;
                ink_snaps.erase(ink_snaps.begin() + long(v));
            }
            InkSnap sn;
            sn.tokens.assign(prompt.begin(), prompt.begin() + long(n));
            sn.salt = salt;
            sn.bytes = bytes;
            sn.used = ++ink_snap_tick;
            sn.has_draft = want_draft;
            sn.buf = std::make_unique<HostBuffer>(*dev, bytes);
            ink->save_state(*sn.buf, 0);
            sn.draft_off = want_draft ? tbytes : 0;
            if (want_draft) {
                ink_drafter->select_slot(s);
                ink_drafter->save_rows(*sn.buf, tbytes, uint32_t(n));
            }
            if (end_logits && !end_logits->empty()) {
                sn.last_logits = *end_logits;
                if (want_draft && last_rows > 0 && ink_taps_owner == int(s)) {
                    const uint64_t H = ink->config().hidden, rowb = H * 2;
                    const uint64_t row_off = uint64_t(last_rows - 1) * rowb;
                    HostBuffer th(*dev, 4 * rowb);
                    for (uint64_t k = 0; k < 4; ++k)
                        stream->download(ink->taps(), k * ink->tap_stride() + row_off, th, k * rowb, rowb);
                    stream->synchronize();
                    sn.last_taps.assign(th.as<uint16_t>(), th.as<uint16_t>() + 4 * H);
                } else {
                    stream->synchronize();
                }
            } else {
                stream->synchronize();
            }
            ink_snaps.push_back(std::move(sn));
            uint64_t held_now = 0;
            for (const auto& x : ink_snaps) held_now += x.bytes;
            ink_snap_used_bytes.store(held_now, std::memory_order_relaxed);
            ink_snap_count.store(ink_snaps.size(), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] inkling2: host snapshot skipped (%s)\n", e.what());
        }
    }

    bool ink_emit(uint32_t s, int32_t t) {
        auto& st = ink_slots[s];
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

    void ink_finish_slot(uint32_t s, const std::string& error = "", bool drop_kv = false) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto job = std::move(st.job);
        st.phase = InkSlot::Idle;
        st.pending_imgs.clear();
        st.used = ++sched_tick;
        if (!error.empty()) {
            try {
                ink->select_slot(s);
                if (drop_kv) ink->set_capacity(0);
                else ink->reset();
            } catch (...) {}
            st.history.clear();
            st.history_draft = false;
            if (ink_drafter && drop_kv) {
                try { ink_drafter->set_slot_allocated(s, false); } catch (...) {}
            }
            if (ink_taps_owner == int(s)) ink_taps_owner = -1;
        }
        if (!job) return;
        st.r.decode_ms = st.t1.time_since_epoch().count()
                             ? std::chrono::duration<double, std::milli>(clk::now() - st.t1).count()
                             : 0.0;
        st.r.drafts_accepted = uint32_t(st.r.tokens.size()) > st.r.rounds
                                   ? uint32_t(st.r.tokens.size()) - st.r.rounds
                                   : 0u;
        const bool want_snap = error.empty() && st.r.finish != "abort" && job->images.empty() &&
                               !st.history.empty() && ink->slot_position(s) == st.history.size();
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(st.r);
            job->error = error;
            job->done = true;
            job->cv.notify_one();
        }
        if (want_snap) {
            const bool cap_draft = st.spec && st.history_draft && ink_drafter != nullptr &&
                                   ink_drafter->slot_allocated(s) && st.history.size() <= ink_drafter->max_context();
            ink_snapshot(s, st.history, st.history.size(), st.salt, cap_draft, st.last_rows, nullptr);
        }
    }

    void ink_begin_slot(uint32_t s, std::shared_ptr<Job> job) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.r.finish = "length";
        st.t0 = clk::now();
        st.t1 = {};
        st.at = 0;
        st.pi = 0;
        st.points.clear();
        st.pending_imgs.clear();
        st.last_rows = 0;
        st.tap_row_off = 0;
        st.plain_left = 0;
        st.probe = false;
        st.rng.seed(st.job->sp.seed >= 0 ? uint64_t(st.job->sp.seed) : std::random_device{}());
        st.used = ++sched_tick;
        st.phase = InkSlot::Prefill;

        const auto& prompt = st.job->prompt;
        const auto& sp = st.job->sp;
        const uint64_t salt = job_image_salt(*st.job);
        const bool spec = ink_job_spec(*st.job);
        st.spec = spec;

        if (!reserve_ink_kv(s, uint32_t(prompt.size() + 16))) {
            ink_finish_slot(s, "not enough device memory for the KV cache of this request", true);
            return;
        }
        ink->select_slot(s);
        ink->set_aux_capture(false);
        const bool live = st.salt == salt && !st.history.empty() && (!spec || st.history_draft) &&
                          st.history.size() < prompt.size() &&
                          std::equal(st.history.begin(), st.history.end(), prompt.begin()) &&
                          ink->position() == st.history.size();
        int best = -1;
        for (size_t i = 0; i < ink_snaps.size(); ++i) {
            const auto& sn = ink_snaps[i];
            if (sn.salt != salt || sn.tokens.size() > prompt.size()) continue;
            if (spec && !sn.has_draft) continue;
            if (sn.tokens.size() == prompt.size()) {
                const bool can_exact = !sn.last_logits.empty() && (!spec || !sn.last_taps.empty());
                if (!can_exact) continue;
            }
            if ((live && sn.tokens.size() <= st.history.size()) ||
                (best >= 0 && sn.tokens.size() <= ink_snaps[size_t(best)].tokens.size()))
                continue;
            if (std::equal(sn.tokens.begin(), sn.tokens.end(), prompt.begin())) best = int(i);
        }
        std::vector<float> exact_logits;
        if (best >= 0) {
            auto& sn = ink_snaps[size_t(best)];
            ink->load_state(*sn.buf, 0, uint32_t(sn.tokens.size()));
            if (spec && ink_drafter && sn.has_draft) {
                ink_drafter->select_slot(s);
                ink_drafter->set_slot_allocated(s, true);
                ink_drafter->load_rows(*sn.buf, sn.draft_off, uint32_t(sn.tokens.size()));
            }
            if (sn.tokens.size() == prompt.size()) {
                exact_logits = sn.last_logits;
                if (spec && !sn.last_taps.empty()) {
                    const uint64_t H = ink->config().hidden, rowb = H * 2;
                    HostBuffer th(*dev, 4 * rowb);
                    std::memcpy(th.data(), sn.last_taps.data(), 4 * rowb);
                    for (uint64_t k = 0; k < 4; ++k)
                        stream->upload(th, k * rowb, ink->taps(), k * ink->tap_stride(), rowb);
                    stream->synchronize();
                    st.last_rows = 1;
                    st.tap_row_off = 0;
                    ink_taps_owner = int(s);
                } else {
                    stream->synchronize();
                }
            } else {
                stream->synchronize();
            }
            st.history = sn.tokens;
            st.history_draft = spec && sn.has_draft;
            sn.used = ++ink_snap_tick;
            st.at = st.history.size();
        } else if (live) {
            st.at = st.history.size();
            if (!spec) st.history_draft = false;
        } else {
            // Reclaim stale giant KV buffers (>32K and >2x needed) when global KV exceeds 75% of budget
            const uint32_t need_cap = ink->round_capacity(std::min<uint32_t>(uint32_t(prompt.size() + 16), opt.max_model_len));
            const uint32_t shrink_to = std::max<uint32_t>(32768u, need_cap);
            if (ink->slot_capacity(s) > shrink_to * 2u && ink->kv_total() > (kv_budget * 3u) / 4u) {
                ink->set_capacity(shrink_to);
                kv_used = ink->kv_total();
            }
            ink->reset();
            st.history.clear();
            st.history_draft = spec;
            if (spec && ink_drafter) {
                ink_drafter->select_slot(s);
                ink_drafter->set_slot_allocated(s, true);
                ink_drafter->reset();
            }
        }
        st.salt = salt;
        st.r.reused_tokens = uint32_t(st.at);

        // Encode any images not yet in the reused prefix into this slot's private buffer
        if (!st.job->images.empty()) {
            const uint64_t rowb = uint64_t(ink_vision->out_hidden()) * 2;
            uint64_t rows = 0;
            for (const auto& im : st.job->images) rows += im.tokens();
            if (!st.image_feats || st.image_feats->size() < rows * rowb)
                st.image_feats = std::make_unique<DeviceBuffer>(*dev, rows * rowb);
            size_t k = 0;
            uint64_t off = 0;
            for (size_t i = 0; i < prompt.size() && k < st.job->images.size();) {
                if (prompt[i] != ink_vision->image_token()) { ++i; continue; }
                const auto& im = st.job->images[k++];
                const uint32_t n = im.tokens();
                if (i + n > st.at) {
                    ink_vision->encode(im, *st.image_feats, off);
                    ink->invalidate_sram();
                    st.pending_imgs.push_back({uint32_t(i), n, off});
                }
                off += n * rowb;
                i += n;
            }
        }

        if (prompt.size() > st.at + 2048) {
            for (size_t i = prompt.size() - 32; i-- > st.at + 1024;)
                if (prompt[i] >= 200000 && prompt[i] <= 200003) {
                    const size_t pt = (i / 1024u) * 1024u;
                    if (pt >= st.at + 1024u && pt + 1024u <= prompt.size()) st.points.push_back(pt);
                    break;
                }
        }
        if (st.at < prompt.size()) st.points.push_back(prompt.size());

        // 100% exact prefix cache hit: emit first token immediately and enter Decode!
        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            const int32_t first = sample_logits(exact_logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = InkSlot::Decode;
            if (!ink_emit(s, first) || ink->slot_position(s) + 1 >= opt.max_model_len)
                ink_finish_slot(s);
        }
    }

    void ink_step_prefill(uint32_t s, bool solo) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto& job = *st.job;
        const auto& prompt = job.prompt;
        const auto& sp = job.sp;

        ink->select_slot(s);
        const bool capture = st.spec && st.history_draft && ink_drafter != nullptr &&
                             ink_drafter->slot_allocated(s) && prompt.size() <= ink_drafter->max_context();
        if (capture) {
            ink_drafter->select_slot(s);
            ink->set_aux_capture(true);
            ink->set_tap_hook([&](uint32_t p0, uint32_t n) {
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), n, p0);
                ink->invalidate_sram();
                st.last_rows = n;
                ink_taps_owner = int(s);
            });
        } else {
            ink->set_aux_capture(false);
            ink->set_tap_hook({});
        }
        ink->clear_injections();
        for (const auto& im : st.pending_imgs)
            if (im.pos + im.rows > st.at)
                ink->inject_rows(st.image_feats.get(), im.off, im.pos, im.rows);

        constexpr size_t kSeg = 2048;
        std::vector<float> logits;
        bool aborted = false;
        while (st.at < prompt.size()) {
            while (st.pi < st.points.size() && st.points[st.pi] <= st.at) ++st.pi;
            size_t n = std::min(kSeg, prompt.size() - st.at);
            if (st.pi < st.points.size()) n = std::min(n, st.points[st.pi] - st.at);
            const bool last = st.at + n == prompt.size();
            logits = ink->forward(std::span<const int32_t>(prompt.data() + st.at, n), last);
            st.history.insert(st.history.end(), prompt.begin() + long(st.at), prompt.begin() + long(st.at + n));
            st.at += n;
            live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
            if (!last && st.pi < st.points.size() && st.points[st.pi] == st.at)
                ink_snapshot(s, prompt, st.at, st.salt, capture, st.last_rows, nullptr);
            bool cancel = false;
            {
                std::lock_guard lk(job.mu);
                cancel = job.cancel;
            }
            if (cancel) { st.r.finish = "abort"; aborted = true; break; }
            if (!solo) break;  // yield back to decoding requests after 1 segment!
            // If solo, yield immediately if a new request just arrived in queue so it can be admitted
            if (queued() > 0) break;
        }
        ink->clear_injections();
        ink->set_tap_hook({});
        ink->set_aux_capture(false);

        if (aborted) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            ink_finish_slot(s);
            return;
        }
        if (st.at == prompt.size()) {
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            st.pending_imgs.clear();
            st.tap_row_off = st.last_rows > 0 ? uint64_t(st.last_rows - 1) * ink->config().hidden * 2 : 0;
            const int32_t first = sample_logits(logits, sp, st.rng);
            st.pending_tok = first;
            st.phase = InkSlot::Decode;
            const bool keep = ink_emit(s, first) && ink->slot_position(s) + 1 < opt.max_model_len;
            if (!keep) ink_finish_slot(s);
        }
    }

    void ink_step_decode_solo(uint32_t s) {
        using clk = std::chrono::steady_clock;
        auto& st = ink_slots[s];
        auto& job = *st.job;
        const auto& sp = job.sp;
        const uint32_t apos = ink->slot_position(s);
        if (apos + 1 >= opt.max_model_len) { ink_finish_slot(s); return; }

        const bool can_spec = st.spec && st.history_draft && ink_drafter != nullptr &&
                              ink_drafter->slot_allocated(s) && apos + 9 < ink_drafter->max_context();
        if (!reserve_ink_kv(s, apos + (can_spec ? 10u : 1u))) {
            ink_finish_slot(s, "KV cache budget exceeded during decode", true);
            return;
        }
        ink->select_slot(s);
        if (can_spec) {
            ink_drafter->select_slot(s);
            ink->set_aux_capture(true);
            const auto c0 = clk::now();
            const bool greedy = sp.greedy();
            double& spec_succ = greedy ? spec_succ_g : spec_succ_s;
            double& spec_tri = greedy ? spec_tri_g : spec_tri_s;
            double* spec_cost = greedy ? spec_cost_g : spec_cost_s;
            const double q = std::clamp(spec_succ / std::max(spec_tri, 1e-9), 0.01, 0.99);
            uint32_t T = 1, Ts = 0;
            double best_s = 1e30;
            if (ink_taps_owner == int(s) && st.plain_left == 0 && apos + 9 < opt.max_model_len) {
                for (uint32_t t = 2; t <= 4; ++t) {
                    if (!ink->can_verify(t)) continue;
                    const double e = (1.0 - std::pow(q, double(t))) / (1.0 - q);
                    if (spec_cost[t] / e < best_s) { best_s = spec_cost[t] / e; Ts = t; }
                }
            }
            if (Ts && (best_s < spec_cost[1] || st.probe)) T = Ts;
            st.probe = false;
            if (T == 1 && st.plain_left == 0 && ink_taps_owner == int(s)) st.plain_left = 8;
            if (T == 1) {
                int32_t nt = 0;
                if (greedy) {
                    nt = ink->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
                } else {
                    const auto lg = ink->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
                    nt = sample_logits(lg, sp, st.rng);
                }
                ink_drafter->append(ink->taps(), 0, ink->tap_stride(), 1, apos);
                ink->invalidate_sram();
                ink_taps_owner = int(s);
                st.history.push_back(st.pending_tok);
                st.tap_row_off = 0;
                st.pending_tok = nt;
                spec_cost[1] = 0.9 * spec_cost[1] + 0.1 * std::chrono::duration<double, std::milli>(clk::now() - c0).count();
                if (st.plain_left > 0 && --st.plain_left == 0) st.probe = true;
                st.r.rounds++;
                ink->set_aux_capture(false);
                if (!ink_emit(s, nt) || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
                return;
            }
            const uint64_t V = ink->config().vocab;
            std::vector<int32_t> d;
            uint32_t j = 0;
            int32_t bonus = 0;
            if (greedy) {
                d = ink_drafter->draft(st.pending_tok, apos, ink->taps(), st.tap_row_off, ink->tap_stride(), T - 1);
                ink->invalidate_sram();
                std::vector<int32_t> blk = {st.pending_tok};
                blk.insert(blk.end(), d.begin(), d.end());
                const auto vl = ink->verify(blk);
                auto tgt = [&](uint32_t row) {
                    return int32_t(std::max_element(vl.begin() + long(row * V), vl.begin() + long((row + 1) * V)) -
                                   (vl.begin() + long(row * V)));
                };
                while (j + 1 < T && d[j] == tgt(j)) ++j;
                bonus = tgt(j);
            } else {
                const auto sd = ink_drafter->draft_sampled(st.pending_tok, apos, ink->taps(), st.tap_row_off, ink->tap_stride(),
                                                           sp.temperature, sp.top_k, sp.top_p, sp.min_p, st.rng, T - 1);
                ink->invalidate_sram();
                d = sd.drafts;
                std::vector<int32_t> blk = {st.pending_tok};
                blk.insert(blk.end(), d.begin(), d.end());
                const auto vl = ink->verify(blk);
                const uint32_t K = sd.k;
                auto q_of = [&](uint32_t step, int32_t id) {
                    double qp = 0.0;
                    const size_t base = size_t(step) * K;
                    for (uint32_t k = 0; k < K; ++k)
                        if (sd.cand_ids[base + k] == id) qp += double(sd.cand_q[base + k]);
                    return qp;
                };
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                std::vector<std::pair<int32_t, double>> rej_p;
                while (j + 1 < T) {
                    auto pa = build_target_dist(vl.data() + uint64_t(j) * V, V, sp);
                    double pd = 0.0;
                    for (const auto& [id, pr] : pa)
                        if (id == d[j]) { pd = pr; break; }
                    const double qd = q_of(j, d[j]);
                    if (u01(st.rng) < std::min(1.0, pd / std::max(qd, 1e-30))) {
                        ++j;
                    } else {
                        rej_p = std::move(pa);
                        break;
                    }
                }
                if (j + 1 == T) {
                    bonus = draw_dist(build_target_dist(vl.data() + uint64_t(j) * V, V, sp), st.rng);
                } else {
                    std::vector<double> w;
                    w.reserve(rej_p.size());
                    double total = 0.0;
                    for (const auto& [id, pr] : rej_p) {
                        const double rw = std::max(0.0, pr - q_of(j, id));
                        w.push_back(rw);
                        total += rw;
                    }
                    if (total <= 0.0) {
                        bonus = draw_dist(rej_p, st.rng);
                    } else {
                        double u = std::uniform_real_distribution<double>(0.0, total)(st.rng);
                        bonus = rej_p.back().first;
                        for (size_t idx = 0; idx < rej_p.size(); ++idx) {
                            u -= w[idx];
                            if (u <= 0.0) { bonus = rej_p[idx].first; break; }
                        }
                    }
                }
            }
            uint32_t m = 0;
            int32_t last = st.pending_tok;
            bool stop = false;
            for (uint32_t i = 0; i <= j; ++i) {
                last = i < j ? d[i] : bonus;
                ++m;
                if (!ink_emit(s, last)) { stop = true; break; }
            }
            ink->accept(m);
            ink_drafter->append(ink->taps(), 0, ink->tap_stride(), m, apos);
            ink->invalidate_sram();
            ink_taps_owner = int(s);
            st.history.push_back(st.pending_tok);
            for (uint32_t i = 0; i + 1 < m; ++i) st.history.push_back(d[i]);
            st.pending_tok = last;
            st.tap_row_off = uint64_t(m - 1) * ink->config().hidden * 2;
            spec_succ = 0.95 * spec_succ + j;
            spec_tri = 0.95 * spec_tri + (j + 1 < T ? j + 1 : T - 1);
            spec_cost[T] = 0.9 * spec_cost[T] + 0.1 * std::chrono::duration<double, std::milli>(clk::now() - c0).count();
            st.r.rounds++;
            ink->set_aux_capture(false);
            if (stop || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
            return;
        }
        // Plain Zero-Synapse Direct decode (greedy argmax or sampled logits)
        ink->set_aux_capture(false);
        int32_t nt = 0;
        if (sp.greedy()) {
            nt = ink->forward_argmax(std::span<const int32_t>(&st.pending_tok, 1));
        } else {
            const auto lg = ink->forward(std::span<const int32_t>(&st.pending_tok, 1), true);
            nt = sample_logits(lg, sp, st.rng);
        }
        st.history.push_back(st.pending_tok);
        st.history_draft = false;
        st.pending_tok = nt;
        st.r.rounds++;
        if (!ink_emit(s, nt) || ink->position() + 1 >= opt.max_model_len) ink_finish_slot(s);
    }

    void ink_step_decode_batch(const std::vector<uint32_t>& grp) {
        ink->set_aux_capture(false);
        std::vector<uint32_t> active;
        active.reserve(grp.size());
        for (uint32_t s : grp) {
            const uint32_t pos = ink->slot_position(s);
            if (pos + 1 >= opt.max_model_len) { ink_finish_slot(s); continue; }
            if (!reserve_ink_kv(s, pos + 1)) {
                ink_finish_slot(s, "KV cache budget exceeded during batched decode", true);
                continue;
            }
            active.push_back(s);
        }
        if (active.empty()) return;
        if (active.size() == 1) { ink_step_decode_solo(active[0]); return; }
        std::vector<int32_t> toks(active.size());
        std::vector<uint8_t> want_lg(active.size());
        for (size_t i = 0; i < active.size(); ++i) {
            auto& st = ink_slots[active[i]];
            toks[i] = st.pending_tok;
            want_lg[i] = st.job->sp.greedy() ? 0u : 1u;
            st.history_draft = false;
        }
        ink_taps_owner = -1;
        auto out = ink->decode_batch(active, toks, want_lg);
        for (size_t i = 0; i < active.size(); ++i) {
            const uint32_t s = active[i];
            auto& st = ink_slots[s];
            st.history.push_back(st.pending_tok);
            st.r.rounds++;
            const int32_t nt = want_lg[i] ? sample_logits(out.logits[i], st.job->sp, st.rng) : out.argmax[i];
            st.pending_tok = nt;
            if (!ink_emit(s, nt) || ink->slot_position(s) + 1 >= opt.max_model_len) ink_finish_slot(s);
        }
    }

    void ink_scheduler() {
        static const bool no_batch = std::getenv("G2E_NO_BATCH") != nullptr;
        while (true) {
            std::vector<std::pair<uint32_t, std::shared_ptr<Job>>> starting;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& st : ink_slots) if (st.phase != InkSlot::Idle) return true;
                    return false;
                });
                uint64_t held = 0;
                for (uint32_t s = 0; s < ink_slots.size(); ++s)
                    if (ink_slots[s].phase != InkSlot::Idle) held += ink->slot_kv(s);
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = ink_kv_estimate(*job);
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
                    const bool spec = ink_job_spec(*job);
                    const int s = pick_ink_slot(*job, salt, spec);
                    if (s < 0) break;
                    held += need;
                    ink_slots[size_t(s)].phase = InkSlot::Prefill;  // reserve before unlocking
                    starting.push_back({uint32_t(s), job});
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (auto& [s, job] : starting) {
                try {
                    ink_begin_slot(s, std::move(job));
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 slot %u begin: %s\n", s, e.what());
                    ink_finish_slot(s, e.what(), true);
                }
            }
            // 1: collect active decoding slots & oldest prefilling slot
            std::vector<uint32_t> decoding;
            int oldest_pf = -1;
            for (uint32_t s = 0; s < ink_slots.size(); ++s) {
                if (ink_slots[s].phase == InkSlot::Decode) {
                    decoding.push_back(s);
                } else if (ink_slots[s].phase == InkSlot::Prefill) {
                    if (oldest_pf < 0 || ink_slots[s].used < ink_slots[size_t(oldest_pf)].used) oldest_pf = int(s);
                }
            }
            // 2: run decode step (batched Bp in {2,4,8} when >= 2 decoding, else solo Direct / DSpark)
            if (decoding.size() >= 2 && !no_batch && ink->can_decode_batch()) {
                try {
                    live_decode_rounds.fetch_add(decoding.size(), std::memory_order_relaxed);
                    ink_step_decode_batch(decoding);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 batched decode: %s\n", e.what());
                    for (uint32_t s : decoding) ink_finish_slot(s, e.what(), true);
                }
            } else {
                for (uint32_t s : decoding) {
                    try {
                        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                        ink_step_decode_solo(s);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "[g2e] inkling2 slot %u decode: %s\n", s, e.what());
                        ink_finish_slot(s, e.what(), true);
                    }
                }
            }
            // 3: advance oldest prefill slot (1 segment of 2048 if decoding is active, else continuous)
            if (oldest_pf >= 0) {
                const uint32_t s = uint32_t(oldest_pf);
                try {
                    ink_step_prefill(s, decoding.empty());
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] inkling2 slot %u prefill: %s\n", s, e.what());
                    ink_finish_slot(s, e.what(), true);
                }
            }
            uint32_t active = 0, ndec = 0, npf = 0;
            for (const auto& st : ink_slots) {
                active += (st.phase != InkSlot::Idle);
                ndec += (st.phase == InkSlot::Decode);
                npf += (st.phase == InkSlot::Prefill);
            }
            slots_active = active;
            slots_decoding = ndec;
            slots_prefilling = npf;
            const uint64_t kvu = ink->kv_total();
            if (kvu != kv_used.load(std::memory_order_relaxed) || !starting.empty() || active == 0) {
                kv_used = kvu;
                device_free_bytes = dev->info().free_bytes;
            }
        }
    }

};

}  // namespace

std::unique_ptr<ServerBackend> make_inkling2_backend(Options opt) {
    return std::make_unique<Inkling2Backend>(std::move(opt));
}

}  // namespace g2e::server
