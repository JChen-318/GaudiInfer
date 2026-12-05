// Qwen3.8-27B / Qwen3.5 server backend (DSpeed + DSpine + dynamic KV + PrefixCache + Vision).
// Isolated module: zero includes or symbols from Qwen4 / Inkling-2 / H3.
#include "common.hpp"

#include "g2e/dspeed.hpp"
#include "g2e/dspine.hpp"
#include "g2e/generator.hpp"
#include "g2e/prefix_cache.hpp"
#include "g2e/qwen35.hpp"
#include "g2e/vision.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace g2e::server {
namespace {

class Qwen35Backend final : public ServerBackend {
public:
    explicit Qwen35Backend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    bool has_vision() const override { return vision != nullptr; }
    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        return preprocess_image(rgb, w, h, vision->min_pixels(), opt.max_image_pixels);
    }
    int32_t image_token() const override { return vision->image_token(); }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", gens.size()}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load()}};
        j["drafter"] = dspeed ? "DSpeed-R32" : (drafter ? "DSpine-b16" : "none");
        if (prefix) {
            const auto& c = prefix_stats;
            j["prefix_cache"] = {{"host_gib", double(c.host_bytes) / (1ull << 30)},
                                 {"host_budget_gib", double(c.host_budget) / (1ull << 30)},
                                 {"disk_gib", double(c.disk_bytes) / (1ull << 30)},
                                 {"spare_pinned_gib", double(c.spare_bytes) / (1ull << 30)},
                                 {"chunks", c.chunks}, {"snapshots", c.snapshots},
                                 {"hits", c.hits}, {"misses", c.misses},
                                 {"restored_tokens", c.restored_tokens}};
        }
    }

    ojson prefix_budget_response(double requested_gb) override {
        ojson out = {{"ok", true}, {"host_budget_gib", requested_gb}};
        if (prefix) {
            std::lock_guard lock(stats_mu);
            const auto& c = prefix_stats;
            out["host_budget_gib"] = double(c.host_budget) / (1ull << 30);
            out["host_gib"] = double(c.host_bytes) / (1ull << 30);
            out["spare_pinned_gib"] = double(c.spare_bytes) / (1ull << 30);
            out["chunks"] = c.chunks;
            out["snapshots"] = c.snapshots;
        }
        return out;
    }

    std::string banner_suffix() const override {
        if (dspeed) return ", DSpeed (MS32v1 + FGCB-Tree32) speculative decoding";
        if (drafter) return ", DSpine speculative decoding";
        return "";
    }

private:
    std::unique_ptr<Qwen35> model;
    std::unique_ptr<DSpine> drafter;
    std::unique_ptr<DSpeed> dspeed;
    std::unique_ptr<Generator> gen;
    std::unique_ptr<PrefixCache> prefix;
    int32_t im_start = -1;
    std::unique_ptr<Vision> vision;
    std::unique_ptr<DeviceBuffer> image_feats;
    std::vector<std::unique_ptr<Generator>> gens;
    std::vector<std::shared_ptr<Job>> running;
    std::vector<uint64_t> slot_used;
    PrefixCache::Stats prefix_stats;

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        if (prefix) {
            prefix->set_host_budget(req);
            const auto st = prefix->stats();
            {
                std::lock_guard slk(stats_mu);
                prefix_stats = st;
            }
            std::fprintf(stderr, "[g2e] prefix cache budget updated: %.1f GiB host (resident %.2f GiB, spare %.2f GiB)\n",
                         double(st.host_budget) / double(1ull << 30), double(st.host_bytes) / double(1ull << 30),
                         double(st.spare_bytes) / double(1ull << 30));
        }
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

public:
    // a free slot for the job: the one whose history it extends the most, else one without KV caches, else the least
    // recently used (its state is in the prefix cache); -1: none free
    int pick_slot(const Job& job) const {
        int best = -1;
        size_t best_match = 0;
        bool best_empty = false;
        for (size_t s = 0; s < gens.size(); ++s) {
            if (running[s]) continue;
            const auto& h = gens[s]->history();
            const size_t match = job.images.empty() && h.size() < job.prompt.size() &&
                                 std::equal(h.begin(), h.end(), job.prompt.begin()) ? h.size() : 0;
            const bool empty = model->slot_kv(uint32_t(s)) == 0;
            const bool better = best < 0 || match > best_match ||
                                (match == best_match && (empty > best_empty ||
                                                         (empty == best_empty && slot_used[s] < slot_used[size_t(best)])));
            if (better) {
                best = int(s);
                best_match = match;
                best_empty = empty;
            }
        }
        return best;
    }
    // dynamic KV: make room for `extra` more bytes on `slot` by freeing idle slots, least recently used first
    bool reserve_kv(uint32_t slot, uint64_t extra) {
        while (model->kv_total() + extra > kv_budget) {
            int v = -1;
            for (size_t s = 0; s < gens.size(); ++s)
                if (s != slot && !running[s] && model->slot_kv(uint32_t(s)) &&
                    (v < 0 || slot_used[s] < slot_used[size_t(v)]))
                    v = int(s);
            if (v < 0) return false;
            gens[size_t(v)]->release();
            ++kv_evictions;
        }
        return true;
    }
    // the KV bytes a job takes at its start (Generator::begin)
    uint64_t kv_estimate(const Job& job) const {
        const uint32_t P = uint32_t(job.prompt.size());
        const uint32_t want = std::min<uint32_t>(opt.max_model_len, P + std::min<uint32_t>(job.sp.max_tokens, 2048) + 17);
        return model->kv_bytes_for(model->round_capacity(want));
    }
    void begin_job(size_t s, const std::shared_ptr<Job>& job) {
        Generator& g = *gens[s];
        // images: features of every image, then one span per placeholder run (in prompt order); the image prefill
        // runs in the generator's first step, right below (the feature buffer is shared)
        std::vector<Qwen35::ImageSpan> spans;
        const auto& prompt = job->prompt;
        if (!job->images.empty()) {
            if (dspeed) dspeed->flush_pending();
            const auto& images = job->images;
            uint64_t rows = 0;
            for (const auto& im : images) rows += im.tokens();
            const uint64_t bytes = rows * vision->out_hidden() * 2;
            if (!image_feats || image_feats->size() < bytes) image_feats = std::make_unique<DeviceBuffer>(*dev, bytes);
            uint64_t at = 0;
            size_t k = 0;
            for (size_t i = 0; i < prompt.size() && k < images.size();) {
                if (prompt[i] != vision->image_token()) { ++i; continue; }
                const auto& im = images[k++];
                vision->encode(im, *image_feats, at * vision->out_hidden() * 2);
                spans.push_back({uint32_t(i), im.grid_h / 2, im.grid_w / 2, image_feats.get(), at * vision->out_hidden() * 2});
                at += im.tokens();
                i += im.tokens();
            }
        }
        if (prefix && im_start >= 0) {  // snapshots at the last two message starts (last user message, assistant header)
            std::vector<uint32_t> points;
            for (size_t i = prompt.size(); i-- > 0 && points.size() < 2;)
                if (prompt[i] == im_start) points.push_back(uint32_t(i));
            g.set_snapshot_points(std::move(points));
        }
        Job* jp = job.get();
        g.start(prompt, job->sp, [this, jp](std::span<const int32_t> toks) {
            if (!toks.empty()) {
                live_decode_tokens.fetch_add(toks.size(), std::memory_order_relaxed);
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
            }
            std::lock_guard lk(jp->mu);
            jp->tokens.insert(jp->tokens.end(), toks.begin(), toks.end());
            jp->cv.notify_one();
            return !jp->cancel;
        }, spans);
        running[s] = job;
        slot_used[s] = ++sched_tick;
        if (!spans.empty()) step_job(s);  // the image prefill while the features are in place
    }
    void finish_job(size_t s, GenerationResult gen, std::string error) {
        auto job = std::move(running[s]);
        running[s].reset();
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(gen);
            job->error = std::move(error);
            job->done = true;
            job->cv.notify_one();
        }
    }
    void save_slot_prefix(size_t s) {
        if (!prefix) return;
        try {
            gens[s]->save_prefix();
            std::lock_guard lk(stats_mu);
            prefix_stats = prefix->stats();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] slot %zu: prefix cache save failed: %s\n", s, e.what());
        }
    }
    void step_job(size_t s, uint32_t prefill_step = kPrefillStep) {
        Generator& g = *gens[s];
        try {
            const size_t p0 = g.prefill_done();
            const bool done = g.step(prefill_step);
            const size_t p1 = g.prefill_done();
            if (p1 > p0) live_prefill_tokens.fetch_add(p1 - p0, std::memory_order_relaxed);
            if (done) {
                finish_job(s, g.take_result(), "");
                save_slot_prefix(s);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] slot %zu: %s\n", s, e.what());
            try { g.abort(); } catch (...) {}
            finish_job(s, {}, e.what());
        }
    }
    void step_batch_jobs(const std::vector<size_t>& group) {
        std::vector<Generator*> gp;
        for (size_t s : group) gp.push_back(gens[s].get());
        try {
            const auto done = Generator::step_batch(gp);
            std::vector<size_t> to_save;
            for (size_t k = 0; k < group.size(); ++k)
                if (done[k]) {
                    finish_job(group[k], gens[group[k]]->take_result(), "");
                    to_save.push_back(group[k]);
                }
            for (size_t s : to_save) save_slot_prefix(s);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] batched round: %s\n", e.what());
            for (size_t s : group) {
                if (!running[s]) continue;
                try { gens[s]->abort(); } catch (...) {}
                finish_job(s, {}, e.what());
            }
        }
    }
    void scheduler() {
        while (true) {
            std::vector<std::shared_ptr<Job>> starting;
            std::vector<size_t> where;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait(lk, [&] {
                    if (has_pending_prefix_budget()) return true;
                    if (!queue.empty()) return true;
                    for (const auto& r : running) if (r) return true;
                    return false;
                });
                uint64_t held = 0;  // KV of the running requests (and of those admitted now)
                for (size_t s = 0; s < gens.size(); ++s)
                    if (running[s]) held += model->slot_kv(uint32_t(s));
                while (!queue.empty()) {
                    auto& job = queue.front();
                    const uint64_t need = kv_estimate(*job);
                    if (need > kv_budget) {  // never fits
                        std::lock_guard jl(job->mu);
                        job->error = "not enough device memory for the KV cache of this request";
                        job->done = true;
                        job->cv.notify_one();
                        queue.pop_front();
                        continue;
                    }
                    if (held + need > kv_budget) break;  // wait for running requests to finish
                    const int s = pick_slot(*job);
                    if (s < 0) break;
                    held += need;
                    running[size_t(s)] = job;  // reserved (begin_job below, outside the lock)
                    starting.push_back(job);
                    where.push_back(size_t(s));
                    queue.pop_front();
                }
            }
            apply_pending_prefix_budget();
            for (size_t k = 0; k < starting.size(); ++k) {
                try {
                    begin_job(where[k], starting[k]);
                } catch (const std::exception& e) {
                    try { gens[where[k]]->abort(); } catch (...) {}
                    finish_job(where[k], {}, e.what());
                }
            }
            // decoding first (one round each), then one prefill segment of the oldest prompt (first come first
            // served: its first token comes as early as possible, later prompts wait their turn instead of all
            // finishing together; the decoding requests stall for at most one segment per pass)
            // the decoding rounds of greedy text requests are batched: one verification forward for up to
            // kMaxBatch slots (the dense layers read their weights once); the others step one by one
            static const bool no_batch = std::getenv("G2E_NO_BATCH") != nullptr;
            int oldest = -1;
            bool has_decoding = false;
            std::vector<size_t> batch;
            for (size_t s = 0; s < gens.size(); ++s) {
                if (!running[s] || !gens[s]->busy()) continue;
                if (gens[s]->prefilling()) {
                    if (oldest < 0 || slot_used[s] < slot_used[size_t(oldest)]) oldest = int(s);
                } else if (!no_batch && gens[s]->batchable()) {
                    has_decoding = true;
                    batch.push_back(s);
                } else {
                    has_decoding = true;
                    step_job(s);
                }
            }
            for (size_t k = 0; k < batch.size(); k += Qwen35::kMaxBatch) {
                const std::vector<size_t> group(batch.begin() + long(k),
                                                batch.begin() + long(std::min<size_t>(batch.size(), k + Qwen35::kMaxBatch)));
                if (group.size() == 1) step_job(group[0]);
                else step_batch_jobs(group);
            }
            if (oldest >= 0) step_job(size_t(oldest), has_decoding ? kPrefillStep : kPrefillStepSolo);
            uint32_t active = 0, decoding = 0, prefilling = 0;
            for (size_t s = 0; s < running.size(); ++s) {
                if (!running[s]) continue;
                ++active;
                if (gens[s]->busy() && gens[s]->prefilling()) ++prefilling;
                else ++decoding;
            }
            kv_used = model->kv_total();
            slots_active = active;
            slots_decoding = decoding;
            slots_prefilling = prefilling;
        }
    }


    void load() override {
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));
        const auto gc = ojson::parse(read_file(opt.model_dir + "/generation_config.json"));
        for (const char* k : {"temperature", "top_p", "top_k", "min_p"})
            if (gc.contains(k)) gen_defaults[k] = gc[k];
        if (gc.contains("eos_token_id")) {
            if (gc["eos_token_id"].is_array()) for (auto& e : gc["eos_token_id"]) eos.push_back(e.get<int32_t>());
            else eos.push_back(gc["eos_token_id"].get<int32_t>());
        }
        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        std::fprintf(stderr, "[g2e] target weights %.2f GiB in %.1f s\n", up.gib, up.seconds);
        model = std::make_unique<Qwen35>(*dev, *stream, *target, opt.max_model_len, 1);
        if (!opt.draft_pack.empty()) {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto du = draft->upload(*dev, *stream);
            if (DSpeed::is_dspeed_pack(*draft)) {
                dspeed = std::make_unique<DSpeed>(*dev, *stream, *draft, *target, opt.max_model_len);
                model->set_capture(dspeed->target_layers());
                std::fprintf(stderr, "[g2e] DSpeed drafter weights %.2f GiB in %.1f s\n", du.gib, du.seconds);
            } else {
                drafter = std::make_unique<DSpine>(*dev, *stream, *draft, *target, opt.max_model_len);
                model->set_capture(drafter->target_layers());
                std::fprintf(stderr, "[g2e] drafter weights %.2f GiB in %.1f s\n", du.gib, du.seconds);
            }
        }
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            vision = std::make_unique<Vision>(*dev, *stream, *vpack);
            if (!opt.max_image_pixels) opt.max_image_pixels = std::min<uint64_t>(vision->max_pixels(), 4194304ull);
            std::fprintf(stderr, "[g2e] vision weights %.2f GiB in %.1f s (images up to %llu pixels)\n", vu.gib, vu.seconds,
                         (unsigned long long)opt.max_image_pixels);
        }
        gen = std::make_unique<Generator>(*model, drafter.get(), eos, opt.max_model_len);
        if (dspeed) gen->set_dspeed(dspeed.get());
        {   // prefix cache: G2E_PREFIX_CACHE_GB of host memory (default 64, 0: off, live-resizable via /v1/prefix_cache),
            // G2E_PREFIX_DISK_DIR + G2E_PREFIX_DISK_GB for a disk tier
            const char* gb = std::getenv("G2E_PREFIX_CACHE_GB");
            const double host_gb = std::max(0.0, gb ? std::atof(gb) : 64.0);
            const char* dir = std::getenv("G2E_PREFIX_DISK_DIR");
            const char* dgb = std::getenv("G2E_PREFIX_DISK_GB");
            prefix = std::make_unique<PrefixCache>(*dev, *model, drafter.get(), uint64_t(host_gb * (1ull << 30)),
                                                   dir ? dir : "", uint64_t((dgb ? std::atof(dgb) : 0.0) * (1ull << 30)),
                                                   dspeed.get());
            gen->set_prefix_cache(prefix.get());
            prefix_stats = prefix->stats();
            const auto ims = tok->encode("<|im_start|>");
            if (ims.size() == 1) im_start = ims[0];
            std::fprintf(stderr, "[g2e] prefix cache: %.0f GiB host%s%s\n", host_gb, dir ? ", disk " : "", dir ? dir : "");
        }
        // every recipe a request can need (compiled once, then loaded from the recipe cache)
        const auto p0 = std::chrono::steady_clock::now();
        auto report = [&](const char* what) {
            return [what, p0](size_t done, size_t total) {
                if (done == total || done % 20 == 0)
                    std::fprintf(stderr, "[g2e] %s recipes %zu/%zu (%.0f s)\n", what, done, total,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count());
            };
        };
        model->precompile(report("target"));
        if (drafter) drafter->precompile(report("drafter"));
        if (dspeed) dspeed->precompile(report("dspeed"));
        // warm-up: load (or compile) the recipes of a short request, greedy and sampled
        const auto w0 = std::chrono::steady_clock::now();
        const auto ids = tok->encode("<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
        SamplingParams sp;
        sp.temperature = 0;
        sp.max_tokens = 40;
        gen->generate(ids, sp, [](std::span<const int32_t>) { return true; });
        sp.temperature = 1;
        sp.top_k = 20;
        sp.max_tokens = 4;
        gen->generate(ids, sp, [](std::span<const int32_t>) { return true; });
        gen->reset();
        std::fprintf(stderr, "[g2e] warm-up %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count());
        // slots: up to opt.slots requests at once, each up to max_model_len; the KV caches are allocated as the
        // requests need them, within one budget (the device memory left, less a margin for workspace growth)
        gens.push_back(std::move(gen));
        for (uint32_t k = 1; k < opt.slots; ++k) {
            const uint32_t s = model->add_slot(0);
            if (drafter) drafter->add_slot();
            if (dspeed) dspeed->add_slot();
            auto g = std::make_unique<Generator>(*model, drafter.get(), eos, opt.max_model_len);
            if (dspeed) g->set_dspeed(dspeed.get());
            g->set_slot(s);
            if (prefix) g->set_prefix_cache(prefix.get());
            gens.push_back(std::move(g));
        }
        running.resize(gens.size());
        slot_used.assign(gens.size(), 0);
        const uint64_t held = model->kv_total(), free_now = dev->info().free_bytes;
        kv_budget = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30))
                                   : held + (free_now > kMarginBytes ? free_now - kMarginBytes : 0);
        gens[0]->release();  // slot 0's warm-up caches go back to the budget
        for (auto& g : gens) {
            g->set_kv_reserve([this](uint32_t slot, uint64_t extra) { return reserve_kv(slot, extra); });
            g->set_defer_prefix_save(true);
        }
        std::fprintf(stderr, "[g2e] %u slots, dynamic KV caches: budget %.1f GiB = %.0fK context rows in all (device free %.1f GiB)\n",
                     opt.slots, double(kv_budget) / (1ull << 30),
                     double(kv_budget) / double(model->kv_bytes_for(1)) / 1024.0, double(free_now) / (1ull << 30));
        sched_thread = std::thread([this] { scheduler(); });
        sched_thread.detach();
    }


};

}  // namespace

std::unique_ptr<ServerBackend> make_qwen35_backend(Options opt) {
    return std::make_unique<Qwen35Backend>(std::move(opt));
}

}  // namespace g2e::server
