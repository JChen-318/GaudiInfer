// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B (+ DFlash2-b16 + VeriCompact + 50L ViT-G/14 Image/Video) OpenAI HTTP backend.
// 100% isolated module: zero cross-model includes.
#include "common.hpp"
#include "muse_verify.hpp"
#include "muse_vision_cache.hpp"

#include "g2e/muse15.hpp"
#include "g2e/muse15_dflash2.hpp"
#include "g2e/muse_video.hpp"
#include "g2e/muse_vision.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace g2e::server {
namespace {

DirectTpcTensor m15_tpc_tensor(uint64_t addr, DType dtype, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dtype;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (uint32_t s : sizes) t.sizes[i++] = s;
    for (; i < 5u; ++i) t.sizes[i] = 1u;
    return t;
}

std::string resolve_tpc_obj_dir() {
    if (const char* td = std::getenv("G2E_TPC_OBJ_DIR"); td && *td) return td;
#ifdef G2E_TPC_OBJ_DIR
    return std::string(G2E_TPC_OBJ_DIR);
#else
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const auto cand = exe.parent_path() / "tpc" / "flashinfer_gaudi";
        if (std::filesystem::exists(cand)) return cand.string();
    }
    return {};
#endif
}

struct ClearEmbedSpansGuard {
    Muse15Direct* direct = nullptr;
    ~ClearEmbedSpansGuard() {
        if (direct) direct->clear_embed_spans();
    }
};

using MuseChunkKey = std::array<uint8_t, 32>;

struct MuseChunkKeyHash {
    size_t operator()(const MuseChunkKey& k) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < 32; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, k.data() + i, sizeof(w));
            h ^= w;
            h *= 0x100000001b3ull;
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return size_t(h);
    }
};

static constexpr uint32_t kMusePcChunk = 2048u;

std::vector<MuseChunkKey> compute_muse_chunk_keys(const std::vector<int32_t>& tokens,
                                                  const std::vector<MuseMediaSpanKey>& media,
                                                  uint32_t n_chunks) {
    std::vector<MuseChunkKey> keys;
    keys.reserve(n_chunks);
    MuseChunkKey prev{};
    std::vector<uint8_t> buf;
    buf.reserve(32u + 4u + size_t(kMusePcChunk) * 4u + 256u);
    auto append_u32 = [&](uint32_t v) {
        buf.push_back(uint8_t(v & 0xffu));
        buf.push_back(uint8_t((v >> 8) & 0xffu));
        buf.push_back(uint8_t((v >> 16) & 0xffu));
        buf.push_back(uint8_t((v >> 24) & 0xffu));
    };
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint64_t c_beg = uint64_t(c) * kMusePcChunk;
        const uint64_t c_end = c_beg + kMusePcChunk;
        buf.clear();
        if (c == 0) {
            static constexpr uint8_t kTag[8] = {'M', '1', '5', 'P', 'C', 'V', '1', 0};
            buf.insert(buf.end(), kTag, kTag + sizeof(kTag));
        } else {
            buf.insert(buf.end(), prev.begin(), prev.end());
        }
        append_u32(c);
        for (uint32_t i = 0; i < kMusePcChunk; ++i) {
            append_u32(uint32_t(tokens[size_t(c_beg) + i]));
        }
        // Commit every media span intersecting [c_beg, c_end) with its exact SHA-256 digest.
        uint32_t n_ov = 0;
        const size_t cnt_off = buf.size();
        append_u32(0u);
        for (const auto& sp : media) {
            const uint64_t sp_beg = uint64_t(sp.tok_start);
            const uint64_t sp_end = sp_beg + uint64_t(sp.tok_len);
            if (sp_beg < c_end && sp_end > c_beg) {
                ++n_ov;
                append_u32(sp.tok_start);
                append_u32(sp.tok_len);
                buf.insert(buf.end(), sp.sha256.begin(), sp.sha256.end());
            }
        }
        buf[cnt_off + 0] = uint8_t(n_ov & 0xffu);
        buf[cnt_off + 1] = uint8_t((n_ov >> 8) & 0xffu);
        buf[cnt_off + 2] = uint8_t((n_ov >> 16) & 0xffu);
        buf[cnt_off + 3] = uint8_t((n_ov >> 24) & 0xffu);
        prev = sha256_bytes(buf.data(), buf.size());
        keys.push_back(prev);
    }
    return keys;
}

class Muse15Backend final : public ServerBackend {
public:
    explicit Muse15Backend(Options opt_in) : ServerBackend(std::move(opt_in)) {}
    ~Muse15Backend() override { shutdown(); }

    void load() override { load_m15(); }
    void shutdown() override { teardown_m15(); }

    bool is_muse15() const override { return true; }
    bool has_vision() const override { return bool(muse_vision); }
    bool has_video() const override { return bool(muse_vision); }

    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        if (!muse_vision) throw HttpError(400, "Muse vision encoder is not loaded");
        const auto& vc = muse_vision->config();
        return preprocess_muse_image(rgb, w, h, muse_max_image_tokens, vc.patch_size, vc.merge_size,
                                     vc.patch_temporal);
    }

    MuseVideo preprocess_video_bytes(const uint8_t* data, size_t size) const override {
        return preprocess_video_bytes_cancellable(data, size, nullptr);
    }

    MuseVideo preprocess_video_bytes_cancellable(const uint8_t* data, size_t size,
                                                 const std::atomic<bool>* cancel) const override {
        if (!muse_vision) throw HttpError(400, "Muse vision encoder is not loaded");
        const auto& vc = muse_vision->config();
        MuseVideoDecodeOptions vopt;
        vopt.max_tokens = vc.max_video_frame_tokens;
        vopt.patch_size = vc.patch_size;
        vopt.merge_size = vc.merge_size;
        vopt.patch_temporal = vc.patch_temporal;
        vopt.video_compression_ratio = vc.video_compression_ratio;
        vopt.target_fps = double(vc.video_fps);
        vopt.max_frames = vc.video_num_frames;
        vopt.cancel = cancel;
        return decode_muse_video_bytes(data, size, vopt);
    }

    MuseVideo preprocess_video_frames(const std::vector<std::vector<uint8_t>>& rgb_frames, int width,
                                      int height) const override {
        return preprocess_video_frames_cancellable(rgb_frames, width, height, nullptr);
    }

    MuseVideo preprocess_video_frames_cancellable(const std::vector<std::vector<uint8_t>>& rgb_frames,
                                                  int width, int height,
                                                  const std::atomic<bool>* cancel) const override {
        if (!muse_vision) throw HttpError(400, "Muse vision encoder is not loaded");
        const auto& vc = muse_vision->config();
        std::vector<const uint8_t*> ptrs;
        ptrs.reserve(rgb_frames.size());
        for (const auto& f : rgb_frames) ptrs.push_back(f.data());
        return preprocess_muse_video_frames(ptrs, width, height, {}, vc.max_video_frame_tokens,
                                            vc.patch_size, vc.merge_size, vc.patch_temporal,
                                            vc.video_compression_ratio, double(vc.video_fps), cancel);
    }

    int32_t image_token() const override {
        return muse_vision ? muse_vision->image_token_id() : (m15 ? m15->config().image_token_id : 200092);
    }

    std::string render_chat(const ojson& vars) const override {
        ojson v = vars;
        if (!v.contains("bos_token") || v["bos_token"].is_null())
            v["bos_token"] = "<|begin_of_text|>";
        return tpl->render(v);
    }

    std::vector<int32_t> render_chat_tokens(const ojson& vars, std::vector<VisionImage>& images,
                                            std::vector<JobImageSpan>& out_spans) const override {
        out_spans.clear();
        const std::vector<int32_t> raw = tok->encode(render_chat(vars));
        std::vector<uint32_t> counts;
        counts.reserve(images.size());
        for (const auto& im : images) counts.push_back(im.tokens());
        const int32_t img_tok = image_token();
        const int32_t img_start_tok = muse_vision ? muse_vision->image_start_token_id() : 200080;
        const int32_t img_end_tok = muse_vision ? muse_vision->image_end_token_id() : 200081;
        std::vector<std::pair<uint32_t, uint32_t>> raw_spans;
        std::vector<int32_t> expanded;
        try {
            expanded = expand_muse_chat_tokens(raw, counts, img_tok, img_start_tok, img_end_tok, raw_spans);
        } catch (const std::invalid_argument& e) {
            throw HttpError(400, e.what());
        }
        out_spans.reserve(raw_spans.size());
        for (const auto& sp : raw_spans) out_spans.push_back({sp.first, sp.second});
        return expanded;
    }

    std::vector<int32_t> render_chat_tokens_mm(const ojson& vars, std::vector<VisionImage>& images,
                                               std::vector<std::shared_ptr<const MuseVideo>>& videos,
                                               std::vector<JobImageSpan>& out_image_spans,
                                               std::vector<JobMediaSpan>& out_media_spans) const override {
        out_image_spans.clear();
        out_media_spans.clear();
        const std::vector<int32_t> raw = tok->encode(render_chat(vars));
        std::vector<uint32_t> counts;
        counts.reserve(images.size());
        for (const auto& im : images) counts.push_back(im.tokens());
        std::vector<MuseVideoExpandDesc> vdescs;
        vdescs.reserve(videos.size());
        for (const auto& vp : videos) {
            if (!vp)
                throw HttpError(400, "Muse video: null video entry");
            const auto& v = *vp;
            if (v.grid_t == 0 || v.tokens_per_group == 0 ||
                v.pair_timestamps.size() != size_t(v.grid_t) || v.group_hashes.size() != size_t(v.grid_t))
                throw HttpError(400, "Muse video: invalid grid_t/tokens_per_group/timestamps/hashes");
            MuseVideoExpandDesc d;
            d.tokens_per_group = v.tokens_per_group;
            d.group_timestamp_tokens.resize(v.grid_t);
            for (uint32_t g = 0; g < v.grid_t; ++g) {
                d.group_timestamp_tokens[g] =
                    tok->encode(muse_format_video_timestamp(v.pair_timestamps[g]), false);
            }
            vdescs.push_back(std::move(d));
        }
        const int32_t img_tok = image_token();
        const int32_t img_start_tok = muse_vision ? muse_vision->image_start_token_id() : 200080;
        const int32_t img_end_tok = muse_vision ? muse_vision->image_end_token_id() : 200081;
        const int32_t vid_tok = muse_vision ? muse_vision->video_token_id() : 200091;
        const int32_t vid_start_tok = muse_vision ? muse_vision->vid_start_token_id() : 200082;
        const int32_t vid_end_tok = muse_vision ? muse_vision->vid_end_token_id() : 200083;
        const int32_t vid_sep_tok = muse_vision ? muse_vision->vid_frame_separator_token_id() : 200087;
        std::vector<MuseExpandedMediaSpan> spans;
        std::vector<int32_t> expanded;
        try {
            expanded = expand_muse_multimodal_tokens(raw, counts, vdescs, img_tok, img_start_tok,
                                                     img_end_tok, vid_tok, vid_start_tok, vid_end_tok,
                                                     vid_sep_tok, spans);
        } catch (const std::invalid_argument& e) {
            throw HttpError(400, e.what());
        }
        out_image_spans.resize(images.size());
        std::vector<uint8_t> image_seen(images.size(), 0);
        out_media_spans.reserve(spans.size());
        for (const auto& sp : spans) {
            out_media_spans.push_back(
                JobMediaSpan{sp.tok_start, sp.tok_len, sp.is_video, sp.media_idx, sp.group_idx});
            if (!sp.is_video) {
                if (sp.media_idx >= images.size())
                    throw HttpError(400, "Muse vision: image span index out of bounds");
                out_image_spans[sp.media_idx] = JobImageSpan{sp.tok_start, sp.tok_len};
                image_seen[sp.media_idx] = 1;
            } else if (sp.media_idx >= videos.size()) {
                throw HttpError(400, "Muse vision: video span index out of bounds");
            }
        }
        for (size_t i = 0; i < image_seen.size(); ++i)
            if (!image_seen[i]) throw HttpError(400, "Muse vision: missing image span");
        return expanded;
    }

    void fill_stats(ojson& j) override {
        refresh_device_memory();
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load()},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"vit_encoding", slots_vit_encoding_.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load()) / double(1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / double(1ull << 30)},
                      {"kv_evictions", kv_evictions.load()},
                      {"kv_budget_tokens", m15_kv_budget_tokens},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        j["engine"] = "muse15-direct-fp8";
        j["fp8"] = true;
        j["direct"] = bool(m15 && m15->ready());
        j["drafter"] = (df2 && df2->ready() && use_spec) ? "dflash2-b16-fp8" : "none";

        const uint64_t target_w = target_weight_bytes_;
        const uint64_t draft_w = draft_weight_bytes_;
        const uint64_t vision_w = vision_weight_bytes_;
        j["weight_hbm_gib"] = double(target_w + draft_w + vision_w) / double(1ull << 30);
        j["target_weight_hbm_gib"] = double(target_w) / double(1ull << 30);
        j["draft_weight_hbm_gib"] = double(draft_w) / double(1ull << 30);
        j["vision_weight_hbm_gib"] = double(vision_w) / double(1ull << 30);

        const uint64_t dc = spec_draft_calls_.load(std::memory_order_relaxed);
        const uint64_t dt = spec_draft_tokens_.load(std::memory_order_relaxed);
        const uint64_t acc = spec_accepted_tokens_.load(std::memory_order_relaxed);
        const double dus = double(spec_draft_us_.load(std::memory_order_relaxed));
        const double vus = double(spec_verify_us_.load(std::memory_order_relaxed));
        j["spec"] = {{"enabled", bool(df2 && df2->ready() && use_spec)},
                     {"drafter", (df2 && df2->ready() && use_spec) ? "dflash2-b16-fp8" : "none"},
                     {"vericompact", bool(df2 && df2->vc_enabled())},
                     {"draft_calls", dc},
                     {"draft_tokens", dt},
                     {"accepted_tokens", acc},
                     {"mean_accept", dc ? double(acc) / double(dc) : 0.0},
                     {"draft_ms", dc ? dus / (1000.0 * double(dc)) : 0.0},
                     {"verify_ms", dc ? vus / (1000.0 * double(dc)) : 0.0}};

        j["vision"] = has_vision();
        j["video"] = has_video();
        j["vision_encodes"] = muse_vision_encodes_.load(std::memory_order_relaxed);
        j["video_encodes"] = muse_video_encodes_.load(std::memory_order_relaxed);
        j["video_groups_encoded"] = muse_video_groups_encoded_.load(std::memory_order_relaxed);
        j["vision_feature_cache"] = {
            {"entries", muse_vf_entries_.load(std::memory_order_relaxed)},
            {"bytes", muse_vf_used_bytes_.load(std::memory_order_relaxed)},
            {"budget_bytes", muse_vf_budget_live_.load(std::memory_order_relaxed)},
            {"host_mib", double(muse_vf_used_bytes_.load(std::memory_order_relaxed)) / double(1ull << 20)},
            {"budget_mib", double(muse_vf_budget_live_.load(std::memory_order_relaxed)) / double(1ull << 20)},
            {"hits", muse_vf_hits_.load(std::memory_order_relaxed)},
            {"misses", muse_vf_misses_.load(std::memory_order_relaxed)}};

        j["prefix_cache"] = {{"host_gib", double(pc_host_bytes_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                             {"host_budget_gib", double(pc_host_budget_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                             {"disk_gib", 0.0},
                             {"spare_pinned_gib", double(pc_spare_pinned_bytes_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                             {"chunks", pc_chunks_.load(std::memory_order_relaxed)},
                             {"snapshots", pc_snapshots_.load(std::memory_order_relaxed)},
                             {"hits", pc_hits_.load(std::memory_order_relaxed)},
                             {"misses", pc_misses_.load(std::memory_order_relaxed)},
                             {"restored_tokens", pc_restored_tokens_.load(std::memory_order_relaxed)}};
    }

    ojson prefix_budget_response(double /*requested_gb*/) override {
        return {{"ok", true},
                {"host_budget_gib", double(pc_host_budget_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                {"host_gib", double(pc_host_bytes_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                {"spare_pinned_gib", double(pc_spare_pinned_bytes_.load(std::memory_order_relaxed)) / double(1ull << 30)},
                {"chunks", pc_chunks_.load(std::memory_order_relaxed)},
                {"snapshots", pc_snapshots_.load(std::memory_order_relaxed)}};
    }

    std::string banner_suffix() const override {
        std::string s = ", Muse 1.5 30B FP8";
        if (df2 && df2->ready() && use_spec) {
            s += df2->vc_enabled() ? " + DFlash2-b16 + VeriCompact" : " + DFlash2-b16";
        }
        if (muse_vision) s += " + Vision+Video";
        return s;
    }

private:
    std::unique_ptr<Muse15> m15;
    std::unique_ptr<Muse15DFlash2> df2;
    std::unique_ptr<MuseVision> muse_vision;
    std::unique_ptr<DeviceBuffer> taps_buf;
    std::unique_ptr<DeviceBuffer> own_lm_f8_q_, own_lm_f8_s_;
    std::unique_ptr<HostBuffer> muse_vf_stage_, muse_vf_batch_;
    MuseVisionFeatCache muse_vf_cache_{512ull << 20};
    uint32_t muse_max_image_tokens = 4096;
    bool use_spec = false;
    bool prefix_cache_enabled_ = true;
    float df2_temp_scale_ = 0.85f;
    uint64_t m15_kv_budget_tokens = 0;
    uint64_t target_weight_bytes_ = 0;
    uint64_t draft_weight_bytes_ = 0;
    uint64_t vision_weight_bytes_ = 0;

    std::atomic<bool> stop_sched_{false};
    bool torn_down_ = false;

    // Per-slot continuous batching state (C=1..8) + in-HBM hybrid SWA/Full-Attention prefix cache.
    struct SwaCkpt {
        uint32_t pos = 0;
        uint32_t ring_hi = 0;
        std::vector<MuseMediaSpanKey> media_spans;
        std::unique_ptr<DeviceBuffer> buf;
    };
    struct VitWorkSpan {
        size_t k = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
        bool is_video = false;
        uint32_t media_idx = 0;
        uint32_t group_idx = 0;
    };
    struct VitVideoQueue {
        uint32_t media_idx = 0;
        std::vector<size_t> wis;
        size_t pos = 0;
        bool counted_video = false;
    };
    struct VitSlotState {
        std::vector<VitWorkSpan> work;
        size_t scan_cursor = 0;
        std::map<uint32_t, std::vector<size_t>> video_misses;
        std::vector<VitVideoQueue> vid_queues;
        size_t vid_cursor = 0;
        bool queues_built = false;
        void clear() {
            work.clear();
            scan_cursor = 0;
            video_misses.clear();
            vid_queues.clear();
            vid_cursor = 0;
            queues_built = false;
        }
    };
    struct M15Slot {
        enum Phase : uint8_t { Idle = 0, VitEncode = 1, Prefill = 2, Decode = 3 };
        Phase phase = Idle;
        std::shared_ptr<Job> job;
        // Persistent in-HBM resident prefix state (survives across Idle for Live In-HBM reuse).
        std::vector<int32_t> resident_tokens;
        std::vector<MuseMediaSpanKey> resident_media;
        uint32_t resident_df2_pos = 0;
        uint32_t resident_ring_hi = 0;
        std::vector<SwaCkpt> swa_ckpts;
        uint64_t last_used_tick = 0;

        // Active request runtime state.
        GenerationResult r;
        std::chrono::steady_clock::time_point t0{}, t1{};
        std::mt19937_64 rng;
        std::vector<MuseMediaSpanKey> req_media;
        std::unique_ptr<DeviceBuffer> media_feats;
        std::vector<MuseEmbedSpan> pending_embed_spans;
        VitSlotState vit;
        uint32_t prefill_off = 0;
        uint32_t prefill_lcp = 0;
        uint32_t prefill_keep_from = 0;
        int32_t anchor = -1;
        int32_t vc_last_acc = 0;
        bool use_topk_cert = false;
    };
    std::vector<M15Slot> m15_slots_;
    std::vector<std::unique_ptr<DeviceBuffer>> swa_pool_;
    size_t max_swa_ckpts_ = 48;
    uint64_t swa_ring_bytes_ = 0;
    uint64_t slot_tick_ = 0;
    uint32_t prefill_rr_cursor_ = 0;
    uint32_t vit_rr_cursor_ = 0;
    uint32_t prefill_chunk_lim_ = 2048u;
    uint32_t vit_chunk_groups_ = 16u;
    std::atomic<uint32_t> slots_vit_encoding_{0};

    // Multi-Session 2048-Chunk Global KV + SWA/DFlash-2 Host RAM PrefixCache
    struct LruNode {
        bool is_snap = false;
        uint64_t snap_id = 0;
        MuseChunkKey chunk_key{};
    };
    struct HostChunk {
        MuseChunkKey key{};
        uint32_t chunk_idx = 0;
        bool has_vc = false;
        uint64_t global_bytes = 0;
        uint64_t vc_bytes = 0;
        uint64_t bytes = 0;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
        std::list<LruNode>::iterator lru_it;
    };
    struct HostSnap {
        uint64_t id = 0;
        uint32_t pos = 0;
        uint32_t ring_hi = 0;
        uint32_t ring_rows = 0;
        uint32_t tail_rows = 0;
        bool has_df2_vc = false;
        bool has_df2_ring = false;
        uint32_t df2_ring_rows = 0;
        uint32_t df2_swa_lo = 0;
        uint32_t df2_swa_hi = 0;
        std::vector<int32_t> tokens;
        std::vector<MuseMediaSpanKey> media;
        std::vector<MuseChunkKey> chunk_keys;
        uint64_t ring_bytes = 0;
        uint64_t tail_global_bytes = 0;
        uint64_t tail_vc_bytes = 0;
        uint64_t df2_ring_bytes = 0;
        uint64_t bytes = 0;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
        std::list<LruNode>::iterator lru_it;
    };
    static constexpr uint64_t kPcStageBytes = 80ull << 20;  // 80 MiB pinned staging (fits 78 MiB 39L rings in 1 sync)
    std::unique_ptr<HostBuffer> pc_stage_;
    std::unordered_map<MuseChunkKey, HostChunk, MuseChunkKeyHash> host_chunks_;
    std::unordered_map<uint64_t, HostSnap> host_snaps_;
    std::list<LruNode> host_lru_;  // front = MRU, back = LRU
    uint64_t host_bytes_ = 0;
    uint64_t host_budget_ = 0;
    uint64_t next_snap_id_ = 1;

    std::atomic<uint64_t> pc_host_bytes_{0}, pc_host_budget_{0}, pc_spare_pinned_bytes_{0};
    std::atomic<size_t> pc_chunks_{0}, pc_snapshots_{0};
    std::atomic<uint64_t> pc_hits_{0}, pc_misses_{0}, pc_restored_tokens_{0};
    std::atomic<uint64_t> spec_draft_calls_{0}, spec_draft_tokens_{0}, spec_accepted_tokens_{0};
    std::atomic<uint64_t> spec_draft_us_{0}, spec_verify_us_{0};
    std::atomic<uint64_t> muse_vision_encodes_{0}, muse_video_encodes_{0}, muse_video_groups_encoded_{0};
    std::atomic<size_t> muse_vf_entries_{0};
    std::atomic<uint64_t> muse_vf_used_bytes_{0}, muse_vf_budget_live_{0}, muse_vf_hits_{0}, muse_vf_misses_{0};

    void publish_pc_stats() {
        pc_host_bytes_.store(host_bytes_, std::memory_order_relaxed);
        pc_host_budget_.store(host_budget_, std::memory_order_relaxed);
        pc_spare_pinned_bytes_.store(pc_stage_ ? pc_stage_->size() : 0ull, std::memory_order_relaxed);
        pc_chunks_.store(host_chunks_.size(), std::memory_order_relaxed);
        pc_snapshots_.store(host_snaps_.size(), std::memory_order_relaxed);
    }

    HostBuffer& ensure_pc_stage() {
        if (!pc_stage_) {
            pc_stage_ = std::make_unique<HostBuffer>(*dev, kPcStageBytes);
            publish_pc_stats();
        }
        return *pc_stage_;
    }

    void host_pc_touch_chunk(const MuseChunkKey& key) {
        auto it = host_chunks_.find(key);
        if (it == host_chunks_.end()) return;
        host_lru_.splice(host_lru_.begin(), host_lru_, it->second.lru_it);
    }

    void host_pc_touch_snap(HostSnap& sn) {
        host_lru_.splice(host_lru_.begin(), host_lru_, sn.lru_it);
    }

    void host_pc_drop_snap(uint64_t snap_id) {
        auto it = host_snaps_.find(snap_id);
        if (it == host_snaps_.end()) return;
        host_bytes_ -= it->second.bytes;
        host_lru_.erase(it->second.lru_it);
        host_snaps_.erase(it);
    }

    void host_pc_drop_chunk(const MuseChunkKey& key) {
        auto it = host_chunks_.find(key);
        if (it == host_chunks_.end()) return;
        host_bytes_ -= it->second.bytes;
        host_lru_.erase(it->second.lru_it);
        host_chunks_.erase(it);
        // Prune any snapshot referencing this evicted chunk so dead snapshots never waste RAM.
        std::vector<uint64_t> dead;
        for (const auto& [sid, sn] : host_snaps_) {
            for (const auto& ck : sn.chunk_keys) {
                if (ck == key) { dead.push_back(sid); break; }
            }
        }
        for (uint64_t sid : dead) host_pc_drop_snap(sid);
    }

    void host_pc_clear() {
        host_snaps_.clear();
        host_chunks_.clear();
        host_lru_.clear();
        host_bytes_ = 0;
        publish_pc_stats();
    }

    bool host_pc_make_room(uint64_t need_bytes, const std::vector<MuseChunkKey>* pinned_chunks = nullptr) {
        if (need_bytes > host_budget_) return false;
        auto is_pinned = [&](const MuseChunkKey& ck) {
            if (!pinned_chunks) return false;
            for (const auto& pk : *pinned_chunks) {
                if (pk == ck) return true;
            }
            return false;
        };
        auto rit = host_lru_.end();
        while (host_bytes_ + need_bytes > host_budget_ && !host_lru_.empty()) {
            if (rit == host_lru_.begin()) break;
            --rit;
            const LruNode node = *rit;
            if (!node.is_snap && is_pinned(node.chunk_key)) continue;
            // Drop the entry and restart scan from LRU tail (drop_chunk may erase dependent snaps).
            if (node.is_snap) host_pc_drop_snap(node.snap_id);
            else host_pc_drop_chunk(node.chunk_key);
            rit = host_lru_.end();
        }
        publish_pc_stats();
        return (host_bytes_ + need_bytes <= host_budget_);
    }

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        host_budget_ = prefix_cache_enabled_ ? req : 0ull;
        if (host_budget_ == 0ull) {
            host_pc_clear();
            pc_stage_.reset();
        } else {
            host_pc_make_room(0ull);
        }
        publish_pc_stats();
        std::fprintf(stderr,
                     "[g2e] muse15 host-RAM prefix cache budget updated: %.2f GiB (resident %.2f GiB, %zu chunks, %zu snaps)\n",
                     double(host_budget_) / double(1ull << 30),
                     double(host_bytes_) / double(1ull << 30),
                     host_chunks_.size(), host_snaps_.size());
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    void host_pc_save(uint32_t slot, const std::vector<int32_t>& tokens, uint32_t pos,
                      uint32_t ring_hi, const std::vector<MuseMediaSpanKey>& media) {
        if (!prefix_cache_enabled_ || host_budget_ == 0ull || !m15) return;
        const uint32_t min_len = media.empty() ? 64u : 16u;
        if (pos < min_len || pos > tokens.size()) return;
        if (m15->slot_position(slot) != pos) return;
        if (muse_cuts_any_media(media, pos)) return;

        const bool save_df2 = (use_spec && df2 != nullptr);
        const bool save_vc = save_df2 && df2->vc_enabled() && (pos <= df2->vc_cap());
        const bool save_df2_ring = save_df2 && !save_vc;
        if (save_df2 && df2->ctx_pos(slot) != pos) return;

        const uint32_t whole = pos / kMusePcChunk;
        const uint32_t tail = pos % kMusePcChunk;
        const auto pref_media = muse_media_in_prefix(media, pos);
        const auto chunk_keys = compute_muse_chunk_keys(tokens, pref_media, whole);

        const uint64_t g_row_b = m15->global_kv_row_bytes();
        const uint64_t vc_row_b = save_vc ? df2->vc_raw_row_bytes() : 0ull;
        const uint64_t chunk_g_b = uint64_t(kMusePcChunk) * g_row_b;
        const uint64_t chunk_vc_b = uint64_t(kMusePcChunk) * vc_row_b;
        const uint64_t chunk_tot_b = chunk_g_b + chunk_vc_b;

        try {
            // 1. Save any missing 2048-token chunks (Target Global KV + optional DFlash2 VC raw KV).
            for (uint32_t c = 0; c < whole; ++c) {
                const auto& ck = chunk_keys[c];
                auto it = host_chunks_.find(ck);
                if (it != host_chunks_.end()) {
                    if (!save_vc || it->second.has_vc) {
                        host_pc_touch_chunk(ck);
                        continue;
                    }
                    host_pc_drop_chunk(ck);
                }
                if (!host_pc_make_room(chunk_tot_b, &chunk_keys)) {
                    publish_pc_stats();
                    return;
                }
                HostBuffer& stage = ensure_pc_stage();
                HostChunk item;
                item.key = ck;
                item.chunk_idx = c;
                item.has_vc = save_vc;
                item.global_bytes = chunk_g_b;
                item.vc_bytes = chunk_vc_b;
                item.bytes = chunk_tot_b;
                item.buf = alloc_snap_host(chunk_tot_b);
                m15->save_global_kv_host(slot, c * kMusePcChunk, kMusePcChunk, item.buf.get(), stage);
                if (save_vc) {
                    df2->save_vc_raw_host(slot, c * kMusePcChunk, kMusePcChunk, item.buf.get() + chunk_g_b, stage);
                }
                host_lru_.push_front(LruNode{false, 0, ck});
                item.lru_it = host_lru_.begin();
                host_bytes_ += item.bytes;
                host_chunks_.emplace(ck, std::move(item));
            }

            // 2. Deduplicate exact existing snapshot.
            for (auto& [sid, sn] : host_snaps_) {
                (void)sid;
                if (sn.pos == pos && sn.ring_hi == ring_hi &&
                    sn.has_df2_vc == save_vc && sn.has_df2_ring == save_df2_ring &&
                    sn.media == pref_media &&
                    sn.tokens.size() == pos &&
                    std::equal(sn.tokens.begin(), sn.tokens.end(), tokens.begin())) {
                    host_pc_touch_snap(sn);
                    for (const auto& ck : sn.chunk_keys) host_pc_touch_chunk(ck);
                    publish_pc_stats();
                    return;
                }
            }

            // 3. Save snapshot (39L SWA rings + open tail global KV + optional VC raw tail / DFlash2 ring).
            const uint32_t ring_rows = std::min<uint32_t>(std::max(ring_hi, pos), Muse15Direct::kLocalRingCap);
            const uint64_t ring_b = m15->local_rings_bytes_for(ring_rows);
            const uint64_t tail_g_b = uint64_t(tail) * g_row_b;
            const uint64_t tail_vc_b = save_vc ? (uint64_t(tail) * vc_row_b) : 0ull;
            const uint32_t df2_ring_rows = save_df2_ring ? std::min<uint32_t>(pos, df2->config().sliding_window) : 0u;
            const uint64_t df2_ring_b = save_df2_ring ? (uint64_t(df2_ring_rows) * df2->ring_row_bytes()) : 0ull;
            const uint64_t snap_tot_b = ring_b + tail_g_b + tail_vc_b + df2_ring_b;

            if (snap_tot_b == 0ull || !host_pc_make_room(snap_tot_b, &chunk_keys)) {
                publish_pc_stats();
                return;
            }
            HostBuffer& stage = ensure_pc_stage();
            HostSnap sn;
            sn.id = next_snap_id_++;
            sn.pos = pos;
            sn.ring_hi = std::max(ring_hi, pos);
            sn.ring_rows = ring_rows;
            sn.tail_rows = tail;
            sn.has_df2_vc = save_vc;
            sn.has_df2_ring = save_df2_ring;
            sn.df2_ring_rows = df2_ring_rows;
            if (save_df2_ring) {
                sn.df2_swa_lo = df2->swa_valid_lo(slot);
                sn.df2_swa_hi = df2->swa_valid_hi(slot);
            }
            sn.tokens.assign(tokens.begin(), tokens.begin() + long(pos));
            sn.media = pref_media;
            sn.chunk_keys = chunk_keys;
            sn.ring_bytes = ring_b;
            sn.tail_global_bytes = tail_g_b;
            sn.tail_vc_bytes = tail_vc_b;
            sn.df2_ring_bytes = df2_ring_b;
            sn.bytes = snap_tot_b;
            sn.buf = alloc_snap_host(snap_tot_b);

            uint64_t off = 0;
            if (ring_b > 0) {
                m15->save_local_rings_host(slot, ring_rows, sn.buf.get() + off, stage);
                off += ring_b;
            }
            if (tail > 0) {
                m15->save_global_kv_host(slot, whole * kMusePcChunk, tail, sn.buf.get() + off, stage);
                off += tail_g_b;
                if (save_vc) {
                    df2->save_vc_raw_host(slot, whole * kMusePcChunk, tail, sn.buf.get() + off, stage);
                    off += tail_vc_b;
                }
            }
            if (save_df2_ring && df2_ring_rows > 0) {
                df2->save_ring_host(slot, df2_ring_rows, sn.buf.get() + off, stage);
                off += df2_ring_b;
            }

            host_lru_.push_front(LruNode{true, sn.id, {}});
            sn.lru_it = host_lru_.begin();
            host_bytes_ += sn.bytes;
            const uint64_t sid = sn.id;
            host_snaps_.emplace(sid, std::move(sn));
            // Touch chunks AFTER snapshot so shared base chunks stay MRU above individual snapshots.
            for (const auto& ck : chunk_keys) host_pc_touch_chunk(ck);
            publish_pc_stats();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 host prefix cache save skipped: %s\n", e.what());
            publish_pc_stats();
        }
    }

    uint64_t host_pc_find_best(const std::vector<int32_t>& prompt,
                               const std::vector<MuseMediaSpanKey>& req_media,
                               uint32_t& out_lcp) const {
        out_lcp = 0;
        if (!prefix_cache_enabled_ || host_budget_ == 0ull || host_snaps_.empty() || prompt.size() <= 1u)
            return 0ull;
        const uint32_t T = uint32_t(prompt.size());
        const uint32_t sw = m15->config().sliding_window;
        const uint32_t ring_cap = Muse15Direct::kLocalRingCap;
        const bool need_df2 = (use_spec && df2 != nullptr);
        const bool vc_on = (need_df2 && df2->vc_enabled());

        uint64_t best_id = 0;
        uint32_t best_lcp = 0;
        for (const auto& [sid, sn] : host_snaps_) {
            if (need_df2) {
                if (vc_on) {
                    if (!sn.has_df2_vc && !sn.has_df2_ring) continue;
                } else {
                    if (!sn.has_df2_ring) continue;
                }
            }
            size_t max_lcp = std::min<size_t>(sn.pos, size_t(T - 1u));
            if (need_df2 && sn.has_df2_vc) {
                max_lcp = std::min<size_t>(max_lcp, size_t(df2->vc_cap()));
            }
            if (max_lcp <= best_lcp) continue;
            const uint32_t L = muse_longest_valid_prefix(sn.tokens, sn.media, prompt, req_media, max_lcp);
            if (L <= best_lcp) continue;
            if (need_df2 && sn.has_df2_ring && sn.pos > df2->config().sliding_window && L != sn.pos) continue;
            const uint32_t need_from = (L > sw) ? (L - sw) : 0u;
            if (sn.ring_hi > need_from + ring_cap) continue;

            const uint32_t whole_L = L / kMusePcChunk;
            const uint32_t tail_L = L % kMusePcChunk;
            const uint32_t chunks_need = whole_L + ((tail_L > 0u && whole_L < sn.chunk_keys.size()) ? 1u : 0u);
            if (chunks_need > sn.chunk_keys.size()) continue;
            bool all_ok = true;
            for (uint32_t c = 0; c < chunks_need; ++c) {
                auto it = host_chunks_.find(sn.chunk_keys[c]);
                if (it == host_chunks_.end() || (need_df2 && sn.has_df2_vc && !it->second.has_vc)) {
                    all_ok = false;
                    break;
                }
            }
            if (!all_ok) continue;
            best_id = sid;
            best_lcp = L;
        }
        out_lcp = best_lcp;
        return best_id;
    }

    void host_pc_restore(uint32_t slot, uint64_t snap_id, uint32_t lcp, uint32_t& out_ring_hi) {
        auto sit = host_snaps_.find(snap_id);
        if (sit == host_snaps_.end()) throw std::runtime_error("muse15_pc: snapshot missing on restore");
        HostSnap& sn = sit->second;
        HostBuffer& stage = ensure_pc_stage();
        const uint32_t whole_L = lcp / kMusePcChunk;
        const uint32_t tail_L = lcp % kMusePcChunk;
        const bool need_df2 = (use_spec && df2 != nullptr);

        // 1. Restore whole 2048-token chunks (Global KV + optional DFlash2 VC raw KV).
        for (uint32_t c = 0; c < whole_L; ++c) {
            const HostChunk& ck = host_chunks_.at(sn.chunk_keys[c]);
            m15->load_global_kv_host(slot, c * kMusePcChunk, kMusePcChunk, ck.buf.get(), stage);
            if (need_df2 && sn.has_df2_vc) {
                df2->load_vc_raw_host(slot, c * kMusePcChunk, kMusePcChunk, ck.buf.get() + ck.global_bytes, stage);
            }
        }
        // 2. Restore tail rows [whole_L * 2048, lcp) either from next whole chunk or from snapshot tail.
        if (tail_L > 0u) {
            if (whole_L < sn.chunk_keys.size()) {
                const HostChunk& ck = host_chunks_.at(sn.chunk_keys[whole_L]);
                m15->load_global_kv_host(slot, whole_L * kMusePcChunk, tail_L, ck.buf.get(), stage, kMusePcChunk);
                if (need_df2 && sn.has_df2_vc) {
                    df2->load_vc_raw_host(slot, whole_L * kMusePcChunk, tail_L,
                                          ck.buf.get() + ck.global_bytes, stage, kMusePcChunk);
                }
            } else {
                const uint64_t g_off = sn.ring_bytes;
                m15->load_global_kv_host(slot, whole_L * kMusePcChunk, tail_L,
                                         sn.buf.get() + g_off, stage, sn.tail_rows);
                if (need_df2 && sn.has_df2_vc) {
                    const uint64_t vc_off = sn.ring_bytes + sn.tail_global_bytes;
                    df2->load_vc_raw_host(slot, whole_L * kMusePcChunk, tail_L,
                                          sn.buf.get() + vc_off, stage, sn.tail_rows);
                }
            }
        }
        // 3. Restore 39L Local SWA-2048 rings.
        if (sn.ring_bytes > 0) {
            m15->load_local_rings_host(slot, sn.ring_rows, sn.buf.get(), stage);
        }
        // 4. Restore DFlash2 state.
        if (need_df2) {
            if (sn.has_df2_vc) {
                df2->set_restored_state(slot, lcp, 0u, 0u, false);
            } else if (sn.has_df2_ring) {
                const uint64_t r_off = sn.ring_bytes + sn.tail_global_bytes + sn.tail_vc_bytes;
                if (sn.df2_ring_rows > 0) {
                    df2->load_ring_host(slot, sn.df2_ring_rows, sn.buf.get() + r_off, stage);
                }
                df2->set_restored_state(slot, lcp, sn.df2_swa_lo, sn.df2_swa_hi,
                                        df2->vc_enabled() && lcp > df2->vc_cap());
            }
        }
        out_ring_hi = sn.ring_hi;

        // Touch snapshot then referenced chunks so chunks stay MRU above snapshot.
        host_pc_touch_snap(sn);
        const uint32_t chunks_used = whole_L + ((tail_L > 0u && whole_L < sn.chunk_keys.size()) ? 1u : 0u);
        for (uint32_t c = 0; c < chunks_used; ++c) host_pc_touch_chunk(sn.chunk_keys[c]);
    }

    void publish_vf_stats() {
        muse_vf_entries_.store(muse_vf_cache_.entries(), std::memory_order_relaxed);
        muse_vf_used_bytes_.store(muse_vf_cache_.bytes(), std::memory_order_relaxed);
        muse_vf_budget_live_.store(muse_vf_cache_.budget_bytes(), std::memory_order_relaxed);
        muse_vf_hits_.store(muse_vf_cache_.hits(), std::memory_order_relaxed);
        muse_vf_misses_.store(muse_vf_cache_.misses(), std::memory_order_relaxed);
    }

    bool is_cancelled(const std::shared_ptr<Job>& job) const {
        if (stop_sched_.load(std::memory_order_relaxed) || shutting_down.load(std::memory_order_relaxed))
            return true;
        if (!job) return true;
        std::lock_guard lk(job->mu);
        return job->cancel;
    }

    void teardown_m15() {
        if (torn_down_) return;
        torn_down_ = true;
        stop_sched_.store(true, std::memory_order_release);
        std::deque<std::shared_ptr<Job>> leftover;
        {
            std::lock_guard lk(sched_mu);
            leftover.swap(queue);
        }
        for (auto& j : leftover) {
            if (!j) continue;
            {
                std::lock_guard jlk(j->mu);
                j->cancel = true;
                j->error = "server shutting down";
                j->done = true;
            }
            j->cv.notify_all();
        }
        {
            std::lock_guard clk(cfg_mu);
            prefix_budget_pending = false;
            cfg_cv.notify_all();
        }
        sched_cv.notify_all();
        if (sched_thread.joinable()) sched_thread.join();

        if (stream) {
            try { stream->synchronize(); } catch (...) {}
        }
        for (auto& st : m15_slots_) {
            st.swa_ckpts.clear();
            st.media_feats.reset();
            st.pending_embed_spans.clear();
            st.resident_tokens.clear();
            st.resident_media.clear();
            st.job.reset();
        }
        m15_slots_.clear();
        swa_pool_.clear();
        host_pc_clear();
        pc_stage_.reset();
        publish_pc_stats();
        muse_vf_stage_.reset();
        muse_vf_batch_.reset();
        muse_vf_cache_.clear();
        df2.reset();
        taps_buf.reset();
        own_lm_f8_q_.reset();
        own_lm_f8_s_.reset();
        muse_vision.reset();
        m15.reset();
        draft.reset();
        vpack.reset();
        target.reset();
        stream.reset();
        dev.reset();
    }

    void refresh_device_memory() {
        if (!dev) return;
        const auto info = dev->info();
        device_free_bytes.store(info.free_bytes, std::memory_order_relaxed);
        device_total_bytes.store(info.total_bytes, std::memory_order_relaxed);
    }

    static uint32_t round_tb(uint32_t n) {
        for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
            if (n <= b) return b;
        }
        return 2048u;
    }

    void clear_slot_resident(uint32_t s) {
        auto& st = m15_slots_[s];
        st.resident_tokens.clear();
        st.resident_media.clear();
        st.resident_df2_pos = 0;
        st.resident_ring_hi = 0;
        for (auto& ck : st.swa_ckpts) {
            if (ck.buf) swa_pool_.push_back(std::move(ck.buf));
        }
        st.swa_ckpts.clear();
    }

    void truncate_slot_swa_ckpts(uint32_t s, uint32_t max_pos) {
        auto& ckpts = m15_slots_[s].swa_ckpts;
        while (!ckpts.empty() && ckpts.back().pos > max_pos) {
            if (ckpts.back().buf) swa_pool_.push_back(std::move(ckpts.back().buf));
            ckpts.pop_back();
        }
    }

    void save_slot_swa_ckpt(uint32_t s, uint32_t pos, uint32_t ring_hi,
                            const std::vector<MuseMediaSpanKey>& media_spans) {
        if (!prefix_cache_enabled_ || max_swa_ckpts_ == 0 || swa_ring_bytes_ == 0 || pos < 2048u) return;
        auto& ckpts = m15_slots_[s].swa_ckpts;
        if (!ckpts.empty() && ckpts.back().pos == pos) return;
        std::unique_ptr<DeviceBuffer> buf;
        if (!swa_pool_.empty()) {
            buf = std::move(swa_pool_.back());
            swa_pool_.pop_back();
        } else if (ckpts.size() < max_swa_ckpts_) {
            buf = std::make_unique<DeviceBuffer>(*dev, swa_ring_bytes_);
        } else if (ckpts.size() >= 2u) {
            size_t victim = 1;
            uint32_t best_gap = UINT32_MAX;
            for (size_t i = 1; i + 1 < ckpts.size(); ++i) {
                const uint32_t gap = ckpts[i + 1].pos - ckpts[i - 1].pos;
                if (gap < best_gap) { best_gap = gap; victim = i; }
            }
            buf = std::move(ckpts[victim].buf);
            ckpts.erase(ckpts.begin() + long(victim));
        } else {
            buf = std::move(ckpts[0].buf);
            ckpts.erase(ckpts.begin());
        }
        m15->select_slot(s);
        m15->save_local_rings_dev(*buf);
        ckpts.push_back({pos, ring_hi, muse_media_in_prefix(media_spans, pos), std::move(buf)});
    }

    void reserve_kv(uint32_t slot, uint32_t need_rows) {
        const uint32_t max_alloc = opt.max_model_len + 2048u;
        need_rows = std::min(need_rows, max_alloc);
        if (need_rows <= m15->slot_capacity(slot)) return;
        const uint32_t target_cap = m15->round_capacity(need_rows);
        const uint64_t new_b = m15->kv_bytes_for(target_cap);
        const uint64_t old_b = m15->slot_kv(slot);
        const uint64_t delta = new_b > old_b ? (new_b - old_b) : 0ull;
        while (kv_budget > 0 && m15->kv_total() + delta > kv_budget) {
            int victim = -1;
            uint64_t best_tick = UINT64_MAX;
            for (uint32_t v = 0; v < m15_slots_.size(); ++v) {
                if (v == slot || m15_slots_[v].phase != M15Slot::Idle) continue;
                if (m15->slot_capacity(v) <= 4096u) continue;
                if (m15_slots_[v].last_used_tick < best_tick) {
                    best_tick = m15_slots_[v].last_used_tick;
                    victim = int(v);
                }
            }
            if (victim < 0) break;
            const uint32_t vs = uint32_t(victim);
            m15->select_slot(vs);
            m15->reset();
            m15->set_capacity(4096u);
            if (df2) df2->reset_slot(vs);
            clear_slot_resident(vs);
            kv_evictions.fetch_add(1, std::memory_order_relaxed);
        }
        m15->select_slot(slot);
        m15->set_capacity(target_cap);
        refresh_device_memory();
        kv_used.store(m15->kv_total(), std::memory_order_relaxed);
    }

    std::string snippet_around(const std::vector<int32_t>& toks, size_t at) const {
        if (!tok || toks.empty()) return "";
        const size_t beg = (at > 4) ? (at - 4) : 0;
        const size_t end = std::min(toks.size(), at + 8);
        std::string s = tok->decode(std::span<const int32_t>(toks.data() + beg, end - beg), false);
        for (char& ch : s) if (ch == '\n' || ch == '\r') ch = ' ';
        if (s.size() > 96) s.resize(96);
        return s;
    }

    static std::vector<MuseMediaSpanKey> build_req_media(const Job& job) {
        std::vector<MuseMediaSpanKey> out;
        if (!job.media_spans.empty()) {
            out.reserve(job.media_spans.size());
            uint64_t prev_end = 0;
            uint32_t prev_start = 0;
            for (size_t i = 0; i < job.media_spans.size(); ++i) {
                const auto& sp = job.media_spans[i];
                if (sp.tok_len == 0)
                    throw std::runtime_error("Muse vision: empty media span");
                if (uint64_t(sp.tok_start) + uint64_t(sp.tok_len) > job.prompt.size())
                    throw std::runtime_error("Muse vision: media span out of prompt bounds");
                if (i > 0 && (sp.tok_start <= prev_start || uint64_t(sp.tok_start) < prev_end))
                    throw std::runtime_error("Muse vision: media spans overlap or are unsorted");
                prev_end = uint64_t(sp.tok_start) + uint64_t(sp.tok_len);
                prev_start = sp.tok_start;
                MuseMediaSpanKey m;
                m.tok_start = sp.tok_start;
                m.tok_len = sp.tok_len;
                if (sp.is_video) {
                    if (sp.media_idx >= job.videos.size() || !job.videos[sp.media_idx])
                        throw std::runtime_error("Muse vision: video media index out of bounds");
                    const auto& vid = *job.videos[sp.media_idx];
                    if (sp.group_idx >= vid.grid_t || sp.group_idx >= vid.group_hashes.size())
                        throw std::runtime_error("Muse vision: video group index out of bounds");
                    if (sp.tok_len != vid.tokens_per_group)
                        throw std::runtime_error("Muse vision: video span token count mismatch");
                    m.sha256 = vid.group_hashes[sp.group_idx];
                } else {
                    if (sp.media_idx >= job.images.size())
                        throw std::runtime_error("Muse vision: image media index out of bounds");
                    const auto& im = job.images[sp.media_idx];
                    if (sp.tok_len != im.tokens())
                        throw std::runtime_error("Muse vision: image span token count mismatch");
                    m.sha256 = im.has_content_hash ? im.content_hash : sha256_muse_image(im, 'I');
                }
                out.push_back(m);
            }
            return out;
        }
        if (!job.videos.empty())
            throw std::runtime_error("Muse vision: video input without media spans");
        if (job.images.size() != job.image_spans.size())
            throw std::runtime_error("Muse vision: images/image_spans size mismatch");
        out.reserve(job.images.size());
        for (size_t i = 0; i < job.images.size(); ++i) {
            const auto& sp = job.image_spans[i];
            if (uint64_t(sp.tok_start) + uint64_t(sp.tok_len) > job.prompt.size())
                throw std::runtime_error("Muse vision: image span out of prompt bounds");
            if (i > 0 &&
                uint64_t(sp.tok_start) < uint64_t(out.back().tok_start) + uint64_t(out.back().tok_len))
                throw std::runtime_error("Muse vision: image spans overlap or are unsorted");
            const auto& im = job.images[i];
            if (sp.tok_len != im.tokens())
                throw std::runtime_error("Muse vision: image span token count mismatch");
            MuseMediaSpanKey m;
            m.tok_start = sp.tok_start;
            m.tok_len = sp.tok_len;
            m.sha256 = im.has_content_hash ? im.content_hash : sha256_muse_image(im, 'I');
            out.push_back(m);
        }
        return out;
    }

    static uint32_t muse_longest_valid_prefix(const std::vector<int32_t>& cached_toks,
                                              const std::vector<MuseMediaSpanKey>& cached_media,
                                              const std::vector<int32_t>& req_toks,
                                              const std::vector<MuseMediaSpanKey>& req_media,
                                              size_t max_lcp) {
        size_t L = 0;
        while (L < max_lcp && cached_toks[L] == req_toks[L]) ++L;
        while (L > 0) {
            size_t clamped = L;
            for (const auto& sp : req_media) {
                if (sp.tok_start < clamped && clamped < size_t(sp.tok_start) + size_t(sp.tok_len))
                    clamped = std::min(clamped, size_t(sp.tok_start));
            }
            for (const auto& sp : cached_media) {
                if (sp.tok_start < clamped && clamped < size_t(sp.tok_start) + size_t(sp.tok_len))
                    clamped = std::min(clamped, size_t(sp.tok_start));
            }
            if (clamped != L) {
                L = clamped;
                continue;
            }
            const auto cm = muse_media_in_prefix(cached_media, L);
            const auto rm = muse_media_in_prefix(req_media, L);
            const size_t mn = std::min(cm.size(), rm.size());
            size_t mismatch_at = L;
            for (size_t i = 0; i < mn; ++i) {
                if (!(cm[i] == rm[i])) {
                    mismatch_at = std::min<size_t>(cm[i].tok_start, rm[i].tok_start);
                    break;
                }
            }
            if (mismatch_at == L && cm.size() != rm.size()) {
                const auto& extra = (cm.size() > mn) ? cm[mn] : rm[mn];
                mismatch_at = std::min(mismatch_at, size_t(extra.tok_start));
            }
            if (mismatch_at != L) {
                L = mismatch_at;
                continue;
            }
            break;
        }
        return uint32_t(L);
    }

    void upload_vf_to_device(const uint8_t* src, const DeviceBuffer& dst, uint64_t offset, uint64_t bytes) {
        if (!muse_vf_stage_) muse_vf_stage_ = std::make_unique<HostBuffer>(*dev, 8ull << 20);
        uint64_t done = 0;
        while (done < bytes) {
            const uint64_t n = std::min<uint64_t>(muse_vf_stage_->size(), bytes - done);
            std::memcpy(muse_vf_stage_->data(), src + done, size_t(n));
            stream->upload(*muse_vf_stage_, 0, dst, offset + done, n);
            stream->synchronize();
            done += n;
        }
    }

    void download_vf_from_device(const DeviceBuffer& src, uint64_t offset, uint64_t bytes,
                                 std::vector<uint8_t>& out) {
        if (!muse_vf_stage_) muse_vf_stage_ = std::make_unique<HostBuffer>(*dev, 8ull << 20);
        out.resize(size_t(bytes));
        uint64_t done = 0;
        while (done < bytes) {
            const uint64_t n = std::min<uint64_t>(muse_vf_stage_->size(), bytes - done);
            stream->download(src, offset + done, *muse_vf_stage_, 0, n);
            stream->synchronize();
            std::memcpy(out.data() + done, muse_vf_stage_->data(), size_t(n));
            done += n;
        }
    }

    struct RestoreSramGuard {
        Muse15* m = nullptr;
        bool armed = false;
        ~RestoreSramGuard() {
            if (armed && m) {
                try { m->direct().restore_sram_cache(); } catch (...) {}
            }
        }
    };

    // Prepare bounded chunked ViT encoding state for slot `s` (fast CPU + DeviceBuffer alloc, non-blocking).
    // Returns true if work remains (slot should enter VitEncode), false if all spans were skipped via Lazy ViT Skip.
    bool prepare_vit_for_slot(uint32_t s) {
        auto& st = m15_slots_[s];
        st.vit.clear();
        st.media_feats.reset();
        st.pending_embed_spans.clear();
        if (st.req_media.empty()) return false;
        if (!muse_vision)
            throw std::runtime_error("Muse vision encoder is not loaded");

        const uint32_t out_hidden = muse_vision->out_hidden();
        const bool has_ms = !st.job->media_spans.empty();
        if (has_ms && st.job->media_spans.size() != st.req_media.size())
            throw std::runtime_error("Muse vision: media_spans/req_media size mismatch");

        st.vit.work.reserve(st.req_media.size());
        uint64_t total_bytes = 0;
        for (size_t k = 0; k < st.req_media.size(); ++k) {
            // Lazy ViT Skipping: skip spans fully covered by the reused prefix [0, prefill_lcp).
            if (muse_span_covered_by_prefix(st.req_media[k], st.prefill_lcp)) continue;
            VitWorkSpan w;
            w.k = k;
            if (has_ms) {
                const auto& ms = st.job->media_spans[k];
                w.is_video = ms.is_video;
                w.media_idx = ms.media_idx;
                w.group_idx = ms.group_idx;
            } else {
                if (k >= st.job->images.size())
                    throw std::runtime_error("Muse vision: image span index out of bounds");
                w.is_video = false;
                w.media_idx = uint32_t(k);
                w.group_idx = 0;
            }
            w.bytes = uint64_t(st.req_media[k].tok_len) * uint64_t(out_hidden) * 2ull;
            if (w.bytes > std::numeric_limits<uint64_t>::max() - total_bytes)
                throw std::runtime_error("Muse vision: feature buffer size overflow");
            w.off = total_bytes;
            total_bytes += w.bytes;
            st.vit.work.push_back(w);
        }
        if (st.vit.work.empty()) return false;

        st.media_feats = std::make_unique<DeviceBuffer>(*dev, total_bytes);
        st.pending_embed_spans.reserve(st.vit.work.size());
        for (const auto& w : st.vit.work) {
            st.pending_embed_spans.push_back(MuseEmbedSpan{
                st.media_feats.get(), w.off, st.req_media[w.k].tok_start, st.req_media[w.k].tok_len});
        }
        return true;
    }

    // Execute ONE bounded ViT encoding chunk for slot `s` so sibling decoding slots interleave smoothly!
    // CRITICAL INVARIANT: restores Muse15Direct's SRAM gu.s_int cache after EVERY ViT Synapse chunk!
    // Returns true if this step executed a Synapse ViT graph on device.
    bool step_vit_slot(uint32_t s, uint32_t max_groups_per_step, bool yield_per_chunk) {
        auto& st = m15_slots_[s];
        if (st.phase != M15Slot::VitEncode) return false;
        if (is_cancelled(st.job)) {
            st.r.finish = "abort";
            finish_slot(s);
            return false;
        }
        bool ran_vit_graph = false;
        try {
            RestoreSramGuard sram_guard{m15.get(), false};
            const uint32_t out_hidden = muse_vision->out_hidden();
            const auto& vc = muse_vision->config();
            const uint64_t patch_dim = uint64_t(vc.patch_temporal) * 3ull *
                                       uint64_t(vc.patch_size) * uint64_t(vc.patch_size);

            // Stage A: scan spans for Vision Feature LRU hits, encode individual images, queue video misses.
            uint32_t vf_uploads_this_step = 0;
            while (st.vit.scan_cursor < st.vit.work.size()) {
                if (is_cancelled(st.job)) {
                    publish_vf_stats();
                    st.r.finish = "abort";
                    finish_slot(s);
                    return ran_vit_graph;
                }
                const size_t wi = st.vit.scan_cursor++;
                const auto& w = st.vit.work[wi];
                const auto& span = st.req_media[w.k];
                MuseVisionFeatKey fk;
                fk.sha256 = span.sha256;
                fk.tokens = span.tok_len;
                fk.hidden = out_hidden;
                const std::vector<uint8_t>* cached = muse_vf_cache_.lookup(fk);
                if (cached && cached->size() == w.bytes) {
                    upload_vf_to_device(cached->data(), *st.media_feats, w.off, w.bytes);
                    ++vf_uploads_this_step;
                    if (yield_per_chunk && vf_uploads_this_step >= 64u) {
                        publish_vf_stats();
                        return ran_vit_graph;
                    }
                } else if (!w.is_video) {
                    if (w.media_idx >= st.job->images.size())
                        throw std::runtime_error("Muse vision: image media index out of bounds");
                    const auto& im = st.job->images[w.media_idx];
                    sram_guard.armed = true;
                    muse_vision->encode(im, *st.media_feats, w.off);
                    ran_vit_graph = true;
                    muse_vision_encodes_.fetch_add(1, std::memory_order_relaxed);
                    if (muse_vf_cache_.enabled() && w.bytes <= muse_vf_cache_.budget_bytes()) {
                        std::vector<uint8_t> blob;
                        download_vf_from_device(*st.media_feats, w.off, w.bytes, blob);
                        muse_vf_cache_.insert(fk, std::move(blob));
                    }
                    publish_vf_stats();
                    if (yield_per_chunk) {
                        // RestoreSramGuard restores SRAM cache on return so sibling decoders run safely.
                        return true;
                    }
                } else {
                    st.vit.video_misses[w.media_idx].push_back(wi);
                }
            }

            if (!st.vit.queues_built) {
                st.vit.vid_queues.reserve(st.vit.video_misses.size());
                for (auto& [midx, wis] : st.vit.video_misses) {
                    if (!wis.empty()) st.vit.vid_queues.push_back(VitVideoQueue{midx, std::move(wis), 0u, false});
                }
                st.vit.video_misses.clear();
                st.vit.vid_cursor = 0;
                st.vit.queues_built = true;
            }

            // Stage B: encode ONE bounded chunk of video groups (even group count preserves max_B=2 parity!).
            while (st.vit.vid_cursor < st.vit.vid_queues.size()) {
                if (is_cancelled(st.job)) {
                    publish_vf_stats();
                    st.r.finish = "abort";
                    finish_slot(s);
                    return ran_vit_graph;
                }
                auto& vq = st.vit.vid_queues[st.vit.vid_cursor];
                if (vq.pos >= vq.wis.size()) {
                    ++st.vit.vid_cursor;
                    continue;
                }
                if (vq.media_idx >= st.job->videos.size() || !st.job->videos[vq.media_idx])
                    throw std::runtime_error("Muse vision: video media index out of bounds");
                const auto& vid = *st.job->videos[vq.media_idx];
                const uint64_t NP = uint64_t(vid.grid_h) * uint64_t(vid.grid_w);
                const uint64_t group_floats = NP * patch_dim;
                const uint64_t expect_floats = uint64_t(vid.grid_t) * group_floats;
                if (patch_dim == 0 || vid.patches.size() != expect_floats)
                    throw std::runtime_error("Muse vision: video patch tensor mismatch");

                const uint32_t rem = uint32_t(vq.wis.size() - vq.pos);
                uint32_t M = std::min<uint32_t>(rem, std::max<uint32_t>(2u, max_groups_per_step));
                if (M < rem && M > 1u && (M & 1u) != 0u) --M;

                std::vector<float> batch(size_t(uint64_t(M) * group_floats));
                for (uint32_t j = 0; j < M; ++j) {
                    const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                    if (w.group_idx >= vid.grid_t)
                        throw std::runtime_error("Muse vision: video group index out of bounds");
                    std::memcpy(batch.data() + size_t(j) * group_floats,
                                vid.patches.data() + size_t(w.group_idx) * group_floats,
                                size_t(group_floats * sizeof(float)));
                }
                const uint64_t bytes_per_group =
                    uint64_t(vid.tokens_per_group) * uint64_t(out_hidden) * 2ull;
                bool contiguous = true;
                uint64_t expect_off = st.vit.work[vq.wis[vq.pos]].off;
                for (uint32_t j = 0; j < M; ++j) {
                    const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                    if (w.off != expect_off || w.bytes != bytes_per_group) {
                        contiguous = false;
                        break;
                    }
                    expect_off += bytes_per_group;
                }
                sram_guard.armed = true;
                if (contiguous) {
                    muse_vision->encode_patches(batch.data(), M, vid.grid_h, vid.grid_w,
                                                true, *st.media_feats, st.vit.work[vq.wis[vq.pos]].off);
                } else {
                    DeviceBuffer tmp(*dev, uint64_t(M) * bytes_per_group);
                    muse_vision->encode_patches(batch.data(), M, vid.grid_h, vid.grid_w,
                                                true, tmp, 0);
                    for (uint32_t j = 0; j < M; ++j) {
                        const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                        stream->copy(tmp, uint64_t(j) * bytes_per_group, *st.media_feats, w.off, bytes_per_group);
                    }
                    stream->synchronize();
                }
                ran_vit_graph = true;
                if (!vq.counted_video) {
                    muse_vision_encodes_.fetch_add(1, std::memory_order_relaxed);
                    muse_video_encodes_.fetch_add(1, std::memory_order_relaxed);
                    vq.counted_video = true;
                }
                muse_video_groups_encoded_.fetch_add(M, std::memory_order_relaxed);

                if (muse_vf_cache_.enabled()) {
                    std::vector<uint32_t> keep;
                    keep.reserve(M);
                    for (uint32_t j = 0; j < M; ++j) {
                        const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                        if (w.bytes <= muse_vf_cache_.budget_bytes()) keep.push_back(j);
                    }
                    if (!keep.empty()) {
                        const bool keep_contig = [&]() {
                            uint64_t expect = st.vit.work[vq.wis[vq.pos + keep[0]]].off;
                            for (uint32_t j : keep) {
                                const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                                if (w.off != expect || w.bytes != bytes_per_group) return false;
                                expect += w.bytes;
                            }
                            return true;
                        }();
                        uint64_t total = 0;
                        if (keep_contig) total = uint64_t(keep.size()) * bytes_per_group;
                        else
                            for (uint32_t j : keep) total += st.vit.work[vq.wis[vq.pos + j]].bytes;
                        if (!muse_vf_batch_ || muse_vf_batch_->size() < total) {
                            muse_vf_batch_ = std::make_unique<HostBuffer>(*dev, total);
                        }
                        if (keep_contig) {
                            stream->download(*st.media_feats, st.vit.work[vq.wis[vq.pos + keep[0]]].off,
                                             *muse_vf_batch_, 0, total);
                            stream->synchronize();
                            const uint8_t* base = muse_vf_batch_->as<uint8_t>();
                            for (size_t q = 0; q < keep.size(); ++q) {
                                const auto& w = st.vit.work[vq.wis[vq.pos + keep[q]]];
                                MuseVisionFeatKey fk;
                                fk.sha256 = st.req_media[w.k].sha256;
                                fk.tokens = st.req_media[w.k].tok_len;
                                fk.hidden = out_hidden;
                                const uint64_t off = uint64_t(q) * bytes_per_group;
                                std::vector<uint8_t> blob(base + size_t(off), base + size_t(off + bytes_per_group));
                                muse_vf_cache_.insert(fk, std::move(blob));
                            }
                        } else {
                            uint64_t off = 0;
                            for (uint32_t j : keep) {
                                const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                                stream->download(*st.media_feats, w.off, *muse_vf_batch_, off, w.bytes);
                                off += w.bytes;
                            }
                            stream->synchronize();
                            const uint8_t* base = muse_vf_batch_->as<uint8_t>();
                            off = 0;
                            for (uint32_t j : keep) {
                                const auto& w = st.vit.work[vq.wis[vq.pos + j]];
                                MuseVisionFeatKey fk;
                                fk.sha256 = st.req_media[w.k].sha256;
                                fk.tokens = st.req_media[w.k].tok_len;
                                fk.hidden = out_hidden;
                                std::vector<uint8_t> blob(base + size_t(off), base + size_t(off + w.bytes));
                                off += w.bytes;
                                muse_vf_cache_.insert(fk, std::move(blob));
                            }
                        }
                    }
                }
                vq.pos += M;
                if (vq.pos >= vq.wis.size()) ++st.vit.vid_cursor;
                publish_vf_stats();
                // Always yield after a video ViT chunk so scheduler can check cancellations, admit
                // waiting jobs, and advance active decoding slots after RestoreSramGuard runs!
                if (st.vit.vid_cursor < st.vit.vid_queues.size()) return true;
            }

            // All ViT work finished! Restore SRAM cache before transitioning to Prefill.
            publish_vf_stats();
            st.vit.clear();
            st.phase = M15Slot::Prefill;
            return ran_vit_graph;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 slot %u ViT encode error: %s\n", s, e.what());
            publish_vf_stats();
            finish_slot(s, e.what());
            return ran_vit_graph;
        }
    }

    void load_m15() {
        opt.max_model_len = std::max<uint32_t>(4096u, (opt.max_model_len + 2047u) / 2048u * 2048u);
        opt.slots = std::clamp(opt.slots, 1u, 8u);
        // Uniform prefill chunk size guarantees 100% deterministic KV & greedy parity between C=1 and C=2..8.
        prefill_chunk_lim_ = (opt.slots == 1u) ? 2048u : 1024u;
        if (const char* pce = std::getenv("G2E_M15_PREFILL_CHUNK"); pce && *pce) {
            const uint32_t v = uint32_t(std::atoi(pce));
            if (v == 512u || v == 1024u || v == 2048u) prefill_chunk_lim_ = v;
        }
        vit_chunk_groups_ = 16u;
        if (const char* vce = std::getenv("G2E_M15_VIT_CHUNK_GROUPS"); vce && *vce) {
            const int v = std::atoi(vce);
            if (v >= 2) vit_chunk_groups_ = uint32_t((v / 2) * 2);
        }
        tok = std::make_unique<Tokenizer>(opt.model_dir + "/tokenizer.json");
        tpl = std::make_unique<ChatTemplate>(read_file(opt.model_dir + "/chat_template.jinja"));

        // Official Muse-Glimmer-1.5-30B generation_config.json defaults
        gen_defaults["temperature"] = 1.0;
        gen_defaults["top_p"] = 0.95;
        gen_defaults["top_k"] = 64;
        try {
            const std::string gc_path = opt.model_dir + "/generation_config.json";
            if (std::filesystem::exists(gc_path)) {
                auto gc = ojson::parse(read_file(gc_path));
                for (const char* k : {"temperature", "top_p", "top_k", "min_p", "repetition_penalty"}) {
                    if (gc.contains(k) && gc[k].is_number()) gen_defaults[k] = gc[k];
                }
            }
        } catch (...) {}

        if (const char* e = std::getenv("G2E_MUSE_DF2_TEMP_SCALE"); e && *e) {
            const float s = float(std::atof(e));
            if (std::isfinite(s) && s > 0.0f) df2_temp_scale_ = s;
        }

        target = std::make_unique<WeightPack>(opt.target_pack);
        dev = std::make_unique<Device>();
        stream = std::make_unique<Stream>(*dev);
        const auto up = target->upload(*dev, *stream);
        target_weight_bytes_ = target->arena().size();
        std::fprintf(stderr, "[g2e] muse15 target %.2f GiB in %.1f s\n", up.gib, up.seconds);

        // Optional 50L ViT-G/14 BF16 Vision + Video encoder
        if (!opt.vision_pack.empty()) {
            vpack = std::make_unique<WeightPack>(opt.vision_pack);
            const auto vu = vpack->upload(*dev, *stream);
            muse_vision = std::make_unique<MuseVision>(*dev, *stream, *vpack);
            vision_weight_bytes_ = muse_vision->weight_hbm_bytes();
            const auto& vc = muse_vision->config();
            muse_max_image_tokens = vc.max_image_tokens;
            if (opt.max_image_pixels > 0) {
                const uint64_t patch_side = uint64_t(vc.patch_size) * uint64_t(vc.merge_size);
                const uint64_t px_per_tok = patch_side * patch_side;
                if (px_per_tok > 0) {
                    const uint64_t lim = opt.max_image_pixels / px_per_tok;
                    muse_max_image_tokens = uint32_t(std::clamp<uint64_t>(lim, 1ull, uint64_t(vc.max_image_tokens)));
                }
            }
            uint64_t vf_mib = 512ull;
            if (const char* e = std::getenv("G2E_MUSE_VISION_CACHE_MIB"); e && *e) {
                const long long v = std::atoll(e);
                vf_mib = v > 0 ? uint64_t(v) : 0ull;
            }
            muse_vf_cache_.set_budget(vf_mib << 20);
            publish_vf_stats();
            std::fprintf(stderr,
                         "[g2e] muse15 vision weights %.2f GiB in %.1f s (max_image_tokens=%u, vf_cache=%.1f MiB)\n",
                         vu.gib, vu.seconds, muse_max_image_tokens,
                         double(muse_vf_cache_.budget_bytes()) / double(1ull << 20));
            const char* wm = std::getenv("G2E_MUSE_VISION_WARMUP");
            const bool do_warmup = (!wm || *wm == '\0' || std::atoi(wm) != 0);
            if (do_warmup) {
                const auto vw0 = std::chrono::steady_clock::now();
                muse_vision->warmup({256u, 1024u, 4096u});
                const double vw_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - vw0).count();
                std::fprintf(stderr, "[g2e] muse15 vision warmup (buckets 256/1024/4096) done in %.1f s\n",
                             vw_s);
                const auto vv0 = std::chrono::steady_clock::now();
                muse_vision->warmup_video({256u, 1024u, 4096u});
                const double vv_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - vv0).count();
                std::fprintf(stderr,
                             "[g2e] muse15 vision video warmup (buckets 256/1024/4096) done in %.1f s\n",
                             vv_s);
            }
        }

        // Preallocate per-slot KV cleanly within Gaudi2 96 GiB HBM:
        // - slots==1: 262K initial cap (~1.74 GiB) for 0% C=1 regression.
        // - slots==2..4: 131K initial cap (~0.89 GiB/slot = 3.56 GiB for 4 slots), grows dynamically on demand.
        // - slots==5..8: 65K initial cap (~0.48 GiB/slot = 3.87 GiB for 8 slots), grows dynamically on demand.
        const uint32_t max_ctx_alloc = opt.max_model_len + 2048u;
        const uint32_t init_cap = (opt.slots == 1u)
                                      ? std::min<uint32_t>(max_ctx_alloc, 262144u)
                                      : std::min<uint32_t>(max_ctx_alloc, (opt.slots <= 4u) ? 131072u : 65536u);
        m15 = std::make_unique<Muse15>(*dev, *stream, *target, max_ctx_alloc, opt.slots, init_cap);
        if (!m15->ready()) throw std::runtime_error("Muse15Direct failed to initialize");
        for (uint32_t s = 1u; s < opt.slots; ++s) (void)m15->add_slot(init_cap);
        m15->select_slot(0u);
        eos = m15->config().eos_token_ids;

        const bool want_bf16_lm = (std::getenv("G2E_M15_BF16_LM") && std::atoi(std::getenv("G2E_M15_BF16_LM")) != 0);
        if (!opt.draft_pack.empty() && opt.spec_mode != "off") {
            draft = std::make_unique<WeightPack>(opt.draft_pack);
            const auto dup = draft->upload(*dev, *stream);
            draft_weight_bytes_ = draft->arena().size();
            std::fprintf(stderr, "[g2e] muse15_df2 draft %.2f GiB in %.1f s\n", dup.gib, dup.seconds);
            const char* ob_env = std::getenv("G2E_M15_DF2_ONE_BASED");
            const bool one_based_taps = ob_env ? (std::atoi(ob_env) != 0) : false;
            df2 = std::make_unique<Muse15DFlash2>(*dev, *stream, m15->direct().runtime(), *draft,
                                                  m15->embed_addr(), m15->lm_head_addr(), one_based_taps, opt.slots);
            if (!df2->ready()) throw std::runtime_error("Muse15DFlash2 failed to initialize");
            m15->set_tap_layers(df2->tap_layers());
            if (df2->has_fp8_lm_head() && !want_bf16_lm) {
                m15->direct().set_fp8_lm_head(df2->lm_f8_q_addr(), df2->lm_f8_s_addr());
                std::fprintf(stderr, "[g2e] muse15 target FP8 lm_head enabled (reusing df2 quantized head)\n");
            }
            use_spec = true;
            const char* vc_env = std::getenv("G2E_M15_VC");
            if (!vc_env || std::atoi(vc_env) != 0) {
                m15->direct().enable_vc_capture(true);
                if (m15->direct().vc_enabled()) {
                    uint32_t vc_cap = std::min<uint32_t>(max_ctx_alloc, 262144u);
                    if (const char* vce = std::getenv("G2E_M15_VC_CAP"); vce && *vce) {
                        const uint32_t req_vc = uint32_t(std::atoi(vce));
                        if (req_vc >= 4096u) vc_cap = std::min<uint32_t>(req_vc, 262144u);
                    } else if (opt.slots > 1u) {
                        const auto dinfo = dev->info();
                        const uint64_t reserve_hbm = 18ull << 30;
                        const uint64_t avail_vc = (dinfo.free_bytes > reserve_hbm) ? (dinfo.free_bytes - reserve_hbm) : 0ull;
                        const uint64_t vc_budget = std::min<uint64_t>(22ull << 30, avail_vc);
                        const uint64_t per_slot_fixed = 96ull << 20;
                        const uint64_t per_tok_vc = 20480ull;  // BF16 [5, 8, vc_cap, 128] K + V
                        while (vc_cap > 8192u &&
                               uint64_t(opt.slots) * (uint64_t(vc_cap) * per_tok_vc + per_slot_fixed) > vc_budget) {
                            vc_cap >>= 1;
                        }
                    }
                    df2->enable_vericompact(vc_cap, m15->slot_k_addrs(0), m15->slot_capacity(0),
                                            m15->direct().vc_q_addr(), m15->direct().vc_layers());
                    for (uint32_t s = 0u; s < opt.slots; ++s) {
                        df2->set_slot_vc_kv_ptrs(s, m15->slot_k_addrs(s), m15->slot_capacity(s));
                    }
                    m15->set_on_slot_capacity_change([this](uint32_t slot, std::span<const uint64_t> k_addrs, uint32_t gcap) {
                        if (df2 && df2->vc_enabled()) df2->set_slot_vc_kv_ptrs(slot, k_addrs, gcap);
                    });
                }
            }
            taps_buf = std::make_unique<DeviceBuffer>(*dev, 2048ull * 5ull * m15->config().hidden * 2ull);
        }
        if (!want_bf16_lm && !m15->direct().has_fp8_lm_head()) {
            const auto& cfg = m15->config();
            const uint32_t V = cfg.vocab;
            const uint32_t H = cfg.hidden;
            const std::string tpc_dir = resolve_tpc_obj_dir();
            const std::string kpath = tpc_dir.empty() ? std::string()
                                                      : (tpc_dir + "/m15_quant_rows_bf16_f8_gaudi2.o");
            if ((V % 64u == 0u) && (H % 256u == 0u) && (H / 128u <= 52u) &&
                !kpath.empty() && std::filesystem::exists(kpath)) {
                const auto qt0 = std::chrono::steady_clock::now();
                auto& rt = m15->direct().runtime();
                const uint64_t isa_q = rt.load_tpc_elf(kpath);
                own_lm_f8_q_ = std::make_unique<DeviceBuffer>(*dev, uint64_t(V) * H);
                own_lm_f8_s_ = std::make_unique<DeviceBuffer>(*dev, uint64_t(V) * 4ull);
                target_weight_bytes_ += own_lm_f8_q_->size() + own_lm_f8_s_->size();
                DirectPlan qp(rt);
                DirectTpcTensor qts[] = {
                    m15_tpc_tensor(m15->lm_head_addr(), DType::BF16, {H, V}),
                    m15_tpc_tensor(own_lm_f8_q_->address(), DType::F8, {H, V}),
                    m15_tpc_tensor(own_lm_f8_s_->address(), DType::F32, {V}),
                };
                qp.add_tpc_grid(isa_q, qts, {}, {V / 64u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1, 0x2u);
                qp.prepare();
                DirectPlan* qchain[] = {&qp};
                rt.run_chain_io(qchain, nullptr, 0, 0, 0, nullptr, 0);
                m15->direct().set_fp8_lm_head(own_lm_f8_q_->address(), own_lm_f8_s_->address());
                const double qms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - qt0).count();
                std::fprintf(stderr, "[g2e] muse15 target FP8 lm_head enabled (standalone quantized head, %.2f GiB in %.1f ms)\n",
                             double(own_lm_f8_q_->size()) / double(1ull << 30), qms);
            } else {
                std::fprintf(stderr,
                             "[g2e] muse15 target FP8 lm_head unavailable (standalone quantization prerequisites not met)\n");
            }
        }

        // Warmup common buckets in descending order so scratch allocations never invalidate cached buckets.
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> warm(2048, 100);
        warm[0] = m15->config().bos_token_id;
        for (uint32_t wl : {2048u, 1024u, 512u, 16u}) {
            m15->reset();
            const uint64_t tdst = taps_buf ? taps_buf->address() : 0ull;
            (void)m15->direct().run_forward(std::span<const int32_t>(warm.data(), wl), 0,
                                            m15->active_k_addrs(), m15->active_v_addrs(),
                                            m15->active_global_cap(), false, true, nullptr, tdst);
        }
        int32_t one = warm[1];
        (void)m15->direct().run_forward(std::span<const int32_t>(&one, 1), 16u,
                                        m15->active_k_addrs(), m15->active_v_addrs(),
                                        m15->active_global_cap(), false, true);
        {
            const uint64_t wtdst = taps_buf ? taps_buf->address() : 0ull;
            Muse15Direct::Topk256Row tk1{};
            m15->direct().run_forward_topk(std::span<const int32_t>(&one, 1), 16u,
                                           m15->active_k_addrs(), m15->active_v_addrs(),
                                           m15->active_global_cap(), &tk1, wtdst);
            std::array<int32_t, 16> w16{};
            w16[0] = one;
            for (int i = 1; i < 16; ++i) w16[size_t(i)] = 100 + i;
            std::array<Muse15Direct::Topk256Row, 16> tk16{};
            m15->direct().run_forward_topk(std::span<const int32_t>(w16.data(), 16), 16u,
                                           m15->active_k_addrs(), m15->active_v_addrs(),
                                           m15->active_global_cap(), tk16.data(), wtdst);
        }
        if (use_spec && df2) {
            df2->reset_slot(0);
            for (uint32_t ing_t : {2048u, 512u, 256u, 64u, 16u, 1u}) {
                df2->ingest_context(taps_buf->address(), ing_t, 0);
            }
            df2->reset_slot(0);
            df2->ingest_context(taps_buf->address(), 16u, 0);
            Muse15DFlash2::DraftOutput wd;
            df2->draft(one, 16u, wd);
            std::array<int32_t, 16> wb{};
            wb[0] = one;
            for (int k = 0; k < 15; ++k) wb[size_t(k + 1)] = wd.draft_tokens[size_t(k)];
            std::array<int32_t, 16> wam{};
            m15->direct().run_forward(wb, 16u, m15->active_k_addrs(), m15->active_v_addrs(),
                                      m15->active_global_cap(), false, true, nullptr,
                                      taps_buf->address(), 0, wam.data(), false, df2->slot_vc_q_addr(0));
            df2->reset_slot(0);
        }
        // Warmup batched decode buckets when --slots >= 2 so first concurrent batch has zero compile latency.
        if (opt.slots >= 2u) {
            std::array<int32_t, 16> wb{};
            for (int k = 0; k < 16; ++k) wb[size_t(k)] = 100 + k;
            std::array<int32_t, 16> wam_dummy{};
            const uint64_t tdst = taps_buf ? taps_buf->address() : 0ull;
            auto warm_batch = [&](uint32_t nb, bool v16) {
                if (nb > opt.slots) return;
                std::vector<Muse15Direct::BatchDecodeReq> reqs(nb);
                for (uint32_t b = 0; b < nb; ++b) {
                    reqs[b].tokens = v16 ? std::span<const int32_t>(wb.data(), 16u)
                                         : std::span<const int32_t>(&one, 1u);
                    reqs[b].pos0 = 16u;
                    reqs[b].k_caches = m15->slot_k_addrs(b);
                    reqs[b].v_caches = m15->slot_v_addrs(b);
                    reqs[b].global_cap = m15->slot_capacity(b);
                    reqs[b].vc_q_dst = (use_spec && df2) ? df2->slot_vc_q_addr(b) : 0ull;
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Argmax;
                    reqs[b].argmax_out = wam_dummy.data();
                }
                if (v16) m15->direct().run_forward_batch_v16(reqs, tdst);
                else     m15->direct().run_forward_batch_1(reqs, tdst);
            };
            if (use_spec && df2) {
                for (uint32_t nb : {2u, 4u, 8u}) warm_batch(nb, true);
            } else {
                warm_batch(std::min<uint32_t>(opt.slots, 4u), false);
                if (opt.slots >= 5u) warm_batch(opt.slots, false);
            }
            for (uint32_t s = 0u; s < opt.slots; ++s) {
                m15->select_slot(s);
                m15->reset();
                if (df2) df2->reset_slot(s);
            }
            m15->select_slot(0u);
        }
        m15->reset();
        const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        std::fprintf(stderr, "[g2e] muse15 warmup done in %.1f s (slots=%u, spec=%s, vision=%d, df2_temp_scale=%.2f)\n",
                     warm_s, opt.slots, use_spec ? "dflash2-b16" : "off", int(has_vision()), df2_temp_scale_);
        std::fprintf(stderr, "[g2e] muse15 warm cache: prefill_cache_size=%zu bucket_cache_size=%zu invalidate_buckets_count=%llu\n",
                     m15->direct().prefill_cache_size(),
                     m15->direct().bucket_cache_size(),
                     (unsigned long long)m15->direct().invalidate_buckets_count());

        m15_slots_.resize(opt.slots);
        const char* pc_env = std::getenv("G2E_M15_PREFIX_CACHE");
        prefix_cache_enabled_ = (!pc_env || std::atoi(pc_env) != 0);
        swa_ring_bytes_ = m15->local_rings_bytes();
        max_swa_ckpts_ = (opt.slots == 1u) ? 48u : std::max<size_t>(4u, 32u / opt.slots);
        if (const char* ck_env = std::getenv("G2E_M15_SWA_CKPTS"); ck_env && *ck_env) {
            max_swa_ckpts_ = size_t(std::clamp(std::atoi(ck_env), 0, 128));
        }
        {
            const char* pgb = std::getenv("G2E_PREFIX_CACHE_GB");
            const double gb = std::clamp(pgb && *pgb ? std::atof(pgb) : 64.0, 0.0, 512.0);
            host_budget_ = prefix_cache_enabled_ ? uint64_t(gb * double(1ull << 30)) : 0ull;
            publish_pc_stats();
        }
        if (prefix_cache_enabled_) {
            std::fprintf(stderr,
                         "[g2e] muse15 hybrid in-HBM + Host-RAM PrefixCache enabled (host_budget=%.1f GiB, 2048-tok chunks, swa_ckpts=%zu x %.0f MiB = %.2f GiB max)\n",
                         double(host_budget_) / double(1ull << 30),
                         max_swa_ckpts_, double(swa_ring_bytes_) / double(1ull << 20),
                         double(max_swa_ckpts_ * swa_ring_bytes_) / double(1ull << 30));
        }
        const auto info = dev->info();
        device_free_bytes.store(info.free_bytes, std::memory_order_relaxed);
        device_total_bytes.store(info.total_bytes, std::memory_order_relaxed);
        const uint64_t kv_now = m15->kv_total();
        const uint64_t avail = info.free_bytes + kv_now > kMarginBytes ? info.free_bytes + kv_now - kMarginBytes : kv_now;
        kv_budget = opt.kv_gib > 0 ? uint64_t(opt.kv_gib * double(1ull << 30)) : avail;
        kv_used.store(kv_now, std::memory_order_relaxed);
        const uint64_t per_tok_b = 13ull * 2ull * 2ull * m15->config().head_dim * m15->direct().kv_elem_bytes();
        m15_kv_budget_tokens = per_tok_b ? kv_budget / per_tok_b : 0;

        sched_thread = std::thread([this] { m15_scheduler(); });
    }

    bool is_stop_tok(int32_t tok_id, const SamplingParams& sp, GenerationResult& r) const {
        if (sp.ignore_eos) return false;
        for (int32_t e : eos) if (tok_id == e) { r.stop_token = tok_id; return true; }
        for (int32_t e : sp.stop_token_ids) if (tok_id == e) { r.stop_token = tok_id; return true; }
        return false;
    }

    bool emit_tok(const std::shared_ptr<Job>& job, int32_t tok_id, GenerationResult& r) {
        if (is_stop_tok(tok_id, job->sp, r)) {
            r.finish = "stop";
            return false;
        }
        r.tokens.push_back(tok_id);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancelled = stop_sched_.load(std::memory_order_relaxed) || shutting_down.load(std::memory_order_relaxed);
        {
            std::lock_guard lk(job->mu);
            job->tokens.push_back(tok_id);
            if (job->cancel) cancelled = true;
        }
        job->cv.notify_one();
        if (cancelled) { r.finish = "abort"; return false; }
        if (r.tokens.size() >= job->sp.max_tokens) { r.finish = "length"; return false; }
        return true;
    }

    struct LiveMatch {
        uint32_t lcp = 0;
        uint32_t raw_lcp = 0;
        int best_ck = -1;
        bool ring_ok = false;
    };

    LiveMatch compute_slot_live_match(uint32_t s, const std::vector<int32_t>& prompt,
                                      const std::vector<MuseMediaSpanKey>& req_media) const {
        LiveMatch m;
        const auto& st = m15_slots_[s];
        const uint32_t T = uint32_t(prompt.size());
        if (!prefix_cache_enabled_ || st.resident_tokens.empty() || T <= 1u) return m;
        const uint32_t sw = m15->config().sliding_window;
        const uint32_t ring_cap = Muse15Direct::kLocalRingCap;
        const bool vc_on = (use_spec && df2 && df2->vc_enabled());

        size_t max_lcp = std::min<size_t>(st.resident_tokens.size(), size_t(T - 1u));
        if (use_spec && df2) max_lcp = std::min<size_t>(max_lcp, size_t(st.resident_df2_pos));
        if (vc_on) max_lcp = std::min<size_t>(max_lcp, size_t(df2->vc_cap()));
        m.raw_lcp = muse_longest_valid_prefix(st.resident_tokens, st.resident_media, prompt, req_media, max_lcp);
        const uint32_t need_from = (m.raw_lcp > sw) ? (m.raw_lcp - sw) : 0u;
        m.ring_ok = (st.resident_ring_hi <= need_from + ring_cap);
        const bool df2_ok = !use_spec || (df2 && (vc_on || m.raw_lcp == st.resident_df2_pos));
        if (m.raw_lcp > 0u && m.ring_ok && df2_ok) {
            m.lcp = m.raw_lcp;
        } else if (m.raw_lcp >= 2048u && (!use_spec || (df2 && vc_on))) {
            for (int i = int(st.swa_ckpts.size()) - 1; i >= 0; --i) {
                const auto& ck = st.swa_ckpts[size_t(i)];
                if (ck.pos <= m.raw_lcp) {
                    const uint32_t ck_need = (ck.pos > sw) ? (ck.pos - sw) : 0u;
                    if (ck.ring_hi <= ck_need + ring_cap &&
                        muse_prefix_matches(st.resident_tokens, ck.media_spans, prompt, req_media, ck.pos)) {
                        m.best_ck = i;
                        m.lcp = ck.pos;
                        break;
                    }
                }
            }
        }
        return m;
    }

    void finish_slot(uint32_t s, const std::string& err = {}) {
        using clk = std::chrono::steady_clock;
        auto& st = m15_slots_[s];
        const bool was_pre_decode = (st.phase == M15Slot::Prefill || st.phase == M15Slot::VitEncode);
        const bool was_decode = (st.phase == M15Slot::Decode);
        if (was_decode && err.empty()) {
            st.r.decode_ms = std::chrono::duration<double, std::milli>(clk::now() - st.t1).count();
            const uint32_t pos = m15->slot_position(s);
            if (st.r.finish != "abort" && pos > st.r.prompt_tokens && st.resident_tokens.size() == pos) {
                host_pc_save(s, st.resident_tokens, pos, st.resident_ring_hi, st.resident_media);
            }
        }
        if (!err.empty() || was_pre_decode) {
            if (m15) {
                m15->select_slot(s);
                m15->reset();
                m15->direct().clear_embed_spans();
                if (!err.empty()) m15->direct().restore_sram_cache();
            }
            if (df2) df2->reset_slot(s);
            clear_slot_resident(s);
        }
        st.vit.clear();
        st.media_feats.reset();
        st.pending_embed_spans.clear();
        st.req_media.clear();
        if (st.job) {
            auto j = std::move(st.job);
            {
                std::lock_guard lk(j->mu);
                j->gen = std::move(st.r);
                j->error = err;
                j->done = true;
            }
            j->cv.notify_all();
        }
        st.r = GenerationResult{};
        st.phase = M15Slot::Idle;
        st.last_used_tick = ++slot_tick_;
    }

    int pick_idle_slot_for(const std::vector<int32_t>& prompt,
                           const std::vector<MuseMediaSpanKey>& req_media,
                           LiveMatch& out_best_match) const {
        int best_s = -1;
        uint32_t best_lcp = 0;
        bool best_empty = false;
        uint64_t best_tick = UINT64_MAX;
        for (uint32_t s = 0; s < m15_slots_.size(); ++s) {
            const auto& st = m15_slots_[s];
            if (st.phase != M15Slot::Idle) continue;
            const LiveMatch lm = compute_slot_live_match(s, prompt, req_media);
            const bool is_empty = st.resident_tokens.empty();
            bool better = false;
            if (best_s < 0) {
                better = true;
            } else if (lm.lcp > best_lcp) {
                better = true;
            } else if (lm.lcp == best_lcp && best_lcp == 0u) {
                if (is_empty != best_empty) better = is_empty;
                else if (st.last_used_tick < best_tick) better = true;
            } else if (lm.lcp == best_lcp && st.last_used_tick < best_tick) {
                better = true;
            }
            if (better) {
                best_s = int(s);
                best_lcp = lm.lcp;
                best_empty = is_empty;
                best_tick = st.last_used_tick;
                out_best_match = lm;
            }
        }
        return best_s;
    }

    void admit_job(uint32_t s, std::shared_ptr<Job> job,
                   std::vector<MuseMediaSpanKey> req_media, const LiveMatch& lm) {
        using clk = std::chrono::steady_clock;
        auto& st = m15_slots_[s];
        st.job = std::move(job);
        st.r = GenerationResult{};
        st.r.prompt_tokens = uint32_t(st.job->prompt.size());
        st.t0 = clk::now();
        st.t1 = st.t0;
        const auto& sp = st.job->sp;
        st.rng.seed(sp.seed >= 0 ? uint64_t(sp.seed)
                                 : (uint64_t(clk::now().time_since_epoch().count()) ^ (uint64_t(s + 1u) * 0x9e3779b97f4a7c15ull)));
        st.req_media = std::move(req_media);
        st.media_feats.reset();
        st.pending_embed_spans.clear();
        st.anchor = -1;
        st.vc_last_acc = 0;
        st.use_topk_cert = !sp.greedy() && sp.top_k >= 1 && sp.top_k <= 64;
        st.phase = M15Slot::Prefill;

        try {
            const auto& prompt = st.job->prompt;
            const uint32_t T = uint32_t(prompt.size());
            const uint32_t sw = m15->config().sliding_window;
            const bool vc_on = (use_spec && df2 && df2->vc_enabled());

            reserve_kv(s, T + std::min<uint32_t>(sp.max_tokens, 2048u) + 64u);
            m15->select_slot(s);
            if (df2) df2->select_slot(s);

            uint32_t lcp_host = 0;
            const uint64_t best_host_snap = host_pc_find_best(prompt, st.req_media, lcp_host);

            uint32_t lcp = 0;
            const char* reuse_src = "miss";
            if (lm.lcp > 0u && lm.lcp >= lcp_host) {
                if (lm.best_ck >= 0) {
                    const auto& ck = st.swa_ckpts[size_t(lm.best_ck)];
                    m15->load_local_rings_dev(*ck.buf);
                    st.resident_ring_hi = ck.ring_hi;
                    reuse_src = "swa_ckpt";
                } else {
                    reuse_src = "live";
                }
                lcp = lm.lcp;
                pc_hits_.fetch_add(1, std::memory_order_relaxed);
                pc_restored_tokens_.fetch_add(lcp, std::memory_order_relaxed);
                m15->set_slot_position(s, lcp);
                if (use_spec && df2) df2->rollback_slot(s, lcp);
                st.resident_tokens.resize(lcp);
                st.resident_media = muse_media_in_prefix(st.resident_media, lcp);
                st.resident_df2_pos = lcp;
                truncate_slot_swa_ckpts(s, lcp);
            } else if (lcp_host > 0u && best_host_snap != 0ull) {
                const auto rt0 = clk::now();
                uint32_t restored_ring_hi = lcp_host;
                m15->reset();
                if (df2) df2->reset_slot(s);
                clear_slot_resident(s);
                host_pc_restore(s, best_host_snap, lcp_host, restored_ring_hi);
                lcp = lcp_host;
                reuse_src = "host_ram";
                pc_hits_.fetch_add(1, std::memory_order_relaxed);
                pc_restored_tokens_.fetch_add(lcp, std::memory_order_relaxed);
                m15->set_slot_position(s, lcp);
                st.resident_tokens.assign(prompt.begin(), prompt.begin() + long(lcp));
                st.resident_media = muse_media_in_prefix(st.req_media, lcp);
                st.resident_ring_hi = restored_ring_hi;
                st.resident_df2_pos = lcp;
                const double rms = std::chrono::duration<double, std::milli>(clk::now() - rt0).count();
                std::fprintf(stderr,
                             "[muse15_pc] slot=%u host_ram restore T=%u reused=%u (%.1f%%) in %.1f ms (host=%.2f/%.1f GiB, chunks=%zu, snaps=%zu)\n",
                             s, T, lcp, 100.0 * double(lcp) / double(T), rms,
                             double(host_bytes_) / double(1ull << 30), double(host_budget_) / double(1ull << 30),
                             host_chunks_.size(), host_snaps_.size());
            } else {
                pc_misses_.fetch_add(1, std::memory_order_relaxed);
                m15->reset();
                if (df2) df2->reset_slot(s);
                clear_slot_resident(s);
            }
            if (prefix_cache_enabled_ && (lcp == 0u || (lcp + 2048u < T && reuse_src[0] != 'h'))) {
                std::fprintf(stderr,
                             "[muse15_pc] slot=%u %s T=%u res=%zu df2=%u ring_hi=%u ckpts=%zu raw_lcp=%u host_lcp=%u used=%u ring_ok=%d vc=%d diff=(%d vs %d) prev=\"%s\" new=\"%s\"\n",
                             s, reuse_src, T, st.resident_tokens.size(), st.resident_df2_pos, st.resident_ring_hi,
                             st.swa_ckpts.size(), lm.raw_lcp, lcp_host, lcp, int(lm.ring_ok), int(vc_on),
                             (size_t(lm.raw_lcp) < st.resident_tokens.size()) ? st.resident_tokens[size_t(lm.raw_lcp)] : -1,
                             (size_t(lm.raw_lcp) < prompt.size()) ? prompt[size_t(lm.raw_lcp)] : -1,
                             snippet_around(st.resident_tokens, lm.raw_lcp).c_str(),
                             snippet_around(prompt, lm.raw_lcp).c_str());
            }
            st.r.reused_tokens = lcp;
            st.prefill_lcp = lcp;
            st.prefill_off = lcp;
            st.prefill_keep_from = vc_on ? lcp : std::max<uint32_t>(lcp, (T > sw) ? (T - sw) : 0u);

            if (is_cancelled(st.job)) {
                st.r.finish = "abort";
                finish_slot(s);
                return;
            }
            if (prepare_vit_for_slot(s)) {
                st.phase = M15Slot::VitEncode;
            } else {
                st.phase = M15Slot::Prefill;
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 slot %u admission error: %s\n", s, e.what());
            finish_slot(s, e.what());
        }
    }

    void step_prefill_slot(uint32_t s, bool yield_after_chunk) {
        using clk = std::chrono::steady_clock;
        auto& st = m15_slots_[s];
        if (st.phase != M15Slot::Prefill) return;
        if (is_cancelled(st.job)) {
            st.r.finish = "abort";
            finish_slot(s);
            return;
        }
        try {
            const auto& prompt = st.job->prompt;
            const auto& sp = st.job->sp;
            const uint32_t T = uint32_t(prompt.size());
            const uint32_t head_n = T > 1u ? (T - 1u) : 0u;
            const uint32_t sw = m15->config().sliding_window;
            const uint32_t ring_cap = Muse15Direct::kLocalRingCap;
            const bool vc_on = (use_spec && df2 && df2->vc_enabled());
            const uint32_t chunk_lim = prefill_chunk_lim_;

            m15->select_slot(s);
            if (df2) df2->select_slot(s);

            ClearEmbedSpansGuard embed_guard{&m15->direct()};
            if (!st.pending_embed_spans.empty()) {
                m15->direct().set_embed_spans(st.pending_embed_spans);
            }

            while (st.prefill_off < head_n) {
                if (is_cancelled(st.job)) {
                    st.r.finish = "abort";
                    finish_slot(s);
                    return;
                }
                const uint32_t off = st.prefill_off;
                uint32_t n = std::min<uint32_t>(chunk_lim, head_n - off);
                const uint32_t rem_to_align = (off % chunk_lim) ? (chunk_lim - (off % chunk_lim)) : 0u;
                if (rem_to_align > 0u && head_n - off >= chunk_lim + rem_to_align) {
                    n = rem_to_align;
                }
                const uint32_t next_4k = ((off / 4096u) + 1u) * 4096u;
                if (off < next_4k && off + n > next_4k) n = next_4k - off;
                const uint32_t need_cap =
                    std::max<uint32_t>(T + std::min<uint32_t>(sp.max_tokens, 2048u) + 64u, off + round_tb(n));
                if (need_cap > m15->slot_capacity(s)) {
                    m15->set_slot_position(s, off);
                    reserve_kv(s, need_cap);
                    m15->select_slot(s);
                }
                const uint64_t tdst = (use_spec && taps_buf && off + n > st.prefill_keep_from) ? taps_buf->address() : 0ull;
                m15->direct().run_forward(std::span<const int32_t>(prompt.data() + off, n), off,
                                          m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                          m15->slot_capacity(s), false, false, nullptr, tdst);
                st.resident_ring_hi = std::max(st.resident_ring_hi, off + round_tb(n));
                if (use_spec && df2 && tdst) {
                    const uint32_t skip = (off < st.prefill_keep_from) ? (st.prefill_keep_from - off) : 0u;
                    const uint64_t src = tdst + uint64_t(skip) * 5ull * m15->config().hidden * 2ull;
                    df2->ingest_context(src, n - skip, off + skip);
                    st.resident_df2_pos = off + n;
                }
                st.prefill_off = off + n;
                live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                if ((st.prefill_off % 4096u) == 0u && st.prefill_off >= 4096u && st.prefill_off < head_n) {
                    const uint32_t ck_need = (st.prefill_off > sw) ? (st.prefill_off - sw) : 0u;
                    if (st.resident_ring_hi <= ck_need + ring_cap) {
                        save_slot_swa_ckpt(s, st.prefill_off, st.resident_ring_hi, st.req_media);
                        if (host_budget_ > 0ull && !muse_cuts_any_media(st.req_media, st.prefill_off) &&
                            (!use_spec || (df2 && vc_on && st.resident_df2_pos == st.prefill_off))) {
                            m15->set_slot_position(s, st.prefill_off);
                            host_pc_save(s, prompt, st.prefill_off, st.resident_ring_hi, st.req_media);
                        }
                    }
                }
                if (yield_after_chunk) return;
            }

            if (is_cancelled(st.job)) {
                st.r.finish = "abort";
                finish_slot(s);
                return;
            }

            // Final 1-token prefill step (produces first generated token + transitions slot to Decode).
            const uint32_t last_pos = head_n;
            const uint32_t need_cap =
                std::max<uint32_t>(T + std::min<uint32_t>(sp.max_tokens, 2048u) + 64u, last_pos + 1u);
            if (need_cap > m15->slot_capacity(s)) {
                m15->set_slot_position(s, last_pos);
                reserve_kv(s, need_cap);
                m15->select_slot(s);
            }
            const uint64_t tdst = (use_spec && taps_buf) ? taps_buf->address() : 0ull;
            const uint64_t vc_q = (use_spec && df2) ? df2->slot_vc_q_addr(s) : 0ull;
            const size_t V = m15->config().vocab;
            int32_t first_tok = -1;
            if (sp.greedy()) {
                first_tok = m15->direct().run_forward(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                                      m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                                      m15->slot_capacity(s), false, true, nullptr, tdst, 0u,
                                                      nullptr, false, vc_q);
            } else if (st.use_topk_cert) {
                Muse15Direct::Topk256Row tk{};
                std::vector<float> fb_row;
                m15->direct().run_forward_topk(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                               m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                               m15->slot_capacity(s), &tk, tdst, vc_q);
                const auto dist = build_target_dist_topk64(tk, V, sp, [&](float xsc) -> const float* {
                    fb_row.resize(V);
                    m15->direct().download_logits_row_rescaled(0u, xsc, fb_row.data());
                    return fb_row.data();
                });
                first_tok = draw_dist(dist, st.rng);
            } else {
                std::vector<float> lg(V);
                m15->direct().run_forward(std::span<const int32_t>(prompt.data() + last_pos, 1), last_pos,
                                          m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                          m15->slot_capacity(s), true, false, lg.data(), tdst, 0u,
                                          nullptr, false, vc_q);
                const auto dist = build_target_dist(lg.data(), V, sp);
                first_tok = draw_dist(dist, st.rng);
            }
            st.resident_ring_hi = std::max(st.resident_ring_hi, last_pos + 1u);
            if (use_spec && df2 && taps_buf) {
                df2->ingest_context(taps_buf->address(), 1u, last_pos);
                st.resident_df2_pos = T;
            }
            st.resident_tokens.assign(prompt.begin(), prompt.end());
            st.resident_media = st.req_media;
            m15->set_slot_position(s, T);
            if (T >= 2048u && (st.swa_ckpts.empty() || T >= st.swa_ckpts.back().pos + 512u)) {
                const uint32_t ck_need = (T > sw) ? (T - sw) : 0u;
                if (st.resident_ring_hi <= ck_need + ring_cap) {
                    save_slot_swa_ckpt(s, T, st.resident_ring_hi, st.req_media);
                }
            }
            host_pc_save(s, st.resident_tokens, T, st.resident_ring_hi, st.resident_media);
            live_prefill_tokens.fetch_add(1u, std::memory_order_relaxed);

            // Release prompt-only media buffers and transition to Decode.
            st.media_feats.reset();
            st.pending_embed_spans.clear();
            st.t1 = clk::now();
            st.r.prompt_ms = std::chrono::duration<double, std::milli>(st.t1 - st.t0).count();
            st.anchor = first_tok;
            st.vc_last_acc = 0;
            st.phase = M15Slot::Decode;

            if (!emit_tok(st.job, first_tok, st.r) || T + 1u >= opt.max_model_len) {
                finish_slot(s);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 slot %u prefill error: %s\n", s, e.what());
            finish_slot(s, e.what());
        }
    }

    void step_decode_single(uint32_t s, bool allow_spec) {
        using clk = std::chrono::steady_clock;
        auto& st = m15_slots_[s];
        if (st.phase != M15Slot::Decode) return;
        if (is_cancelled(st.job)) {
            st.r.finish = "abort";
            finish_slot(s);
            return;
        }
        try {
            const auto& sp = st.job->sp;
            const size_t V = m15->config().vocab;
            const uint32_t pos = m15->slot_position(s);
            reserve_kv(s, pos + (allow_spec ? 16u : 1u));
            m15->select_slot(s);
            if (df2) df2->select_slot(s);
            const uint64_t vc_q = (use_spec && df2) ? df2->slot_vc_q_addr(s) : 0ull;

            if (allow_spec && use_spec && df2 && pos + 16u < opt.max_model_len) {
                Muse15DFlash2::DraftOutput dout;
                const auto dt0 = clk::now();
                if (sp.greedy()) {
                    df2->draft(st.anchor, pos, dout, st.vc_last_acc);
                } else {
                    const float draft_temp =
                        (sp.temperature >= 0.5f)
                            ? std::max(0.05f, float(sp.temperature) * df2_temp_scale_)
                            : float(sp.temperature);
                    std::array<float, 15> rand_u{};
                    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                    for (float& u : rand_u) u = uf(st.rng);
                    df2->draft(st.anchor, pos, dout, st.vc_last_acc, draft_temp, rand_u.data());
                }
                const auto dt1 = clk::now();

                std::array<int32_t, 16> blk{};
                blk[0] = st.anchor;
                for (int k = 0; k < 15; ++k) blk[size_t(k + 1)] = dout.draft_tokens[size_t(k)];

                uint32_t acc = 0;
                std::vector<int32_t> acc_toks, emitted;
                const auto vt0 = clk::now();
                if (sp.greedy()) {
                    std::array<int32_t, 16> am{};
                    m15->direct().run_forward(blk, pos, m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                              m15->slot_capacity(s), false, true, nullptr,
                                              taps_buf->address(), 0, am.data(), false, vc_q);
                    while (acc < 15u && am[acc] == blk[acc + 1u]) {
                        emitted.push_back(blk[acc + 1u]);
                        ++acc;
                    }
                    emitted.push_back(am[acc]);
                } else {
                    MuseDraftBlock mblk;
                    mblk.count = 16;
                    mblk.tokens = blk;
                    mblk.cand_ids = dout.cand_ids;
                    mblk.node_q = dout.node_q;
                    mblk.has_proposal_q = dout.has_proposal_q;
                    if (st.use_topk_cert) {
                        std::array<Muse15Direct::Topk256Row, 16> tk_all{};
                        std::vector<float> fb_row;
                        m15->direct().run_forward_topk(blk, pos, m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                                       m15->slot_capacity(s), tk_all.data(), taps_buf->address(), vc_q);
                        muse_verify_sampled_dist(
                            mblk,
                            [&](uint32_t k) {
                                return build_target_dist_topk64(tk_all[k], V, sp, [&](float xsc) -> const float* {
                                    fb_row.resize(V);
                                    m15->direct().download_logits_row_rescaled(k, xsc, fb_row.data());
                                    return fb_row.data();
                                });
                            },
                            st.rng, acc_toks, emitted);
                    } else {
                        std::vector<float> logits_all(16ull * V);
                        m15->direct().run_forward(blk, pos, m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                                  m15->slot_capacity(s), true, false, logits_all.data(),
                                                  taps_buf->address(), 0, nullptr, true, vc_q);
                        if (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
                            muse_verify_sampled_pure_temp(
                                mblk,
                                [&](uint32_t k) -> const float* { return logits_all.data() + size_t(k) * V; },
                                V, sp, st.rng, acc_toks, emitted);
                        } else {
                            muse_verify_sampled_dist(
                                mblk,
                                [&](uint32_t k) {
                                    return build_target_dist(logits_all.data() + size_t(k) * V, V, sp);
                                },
                                st.rng, acc_toks, emitted);
                        }
                    }
                    acc = acc_toks.size() > 1u ? uint32_t(acc_toks.size() - 1u) : 0u;
                }
                const auto vt1 = clk::now();
                spec_draft_calls_.fetch_add(1, std::memory_order_relaxed);
                spec_draft_tokens_.fetch_add(15u, std::memory_order_relaxed);
                spec_accepted_tokens_.fetch_add(acc, std::memory_order_relaxed);
                spec_draft_us_.fetch_add(
                    uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(dt1 - dt0).count()),
                    std::memory_order_relaxed);
                spec_verify_us_.fetch_add(
                    uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(vt1 - vt0).count()),
                    std::memory_order_relaxed);

                bool cont = true;
                uint32_t step = uint32_t(emitted.size());
                for (uint32_t i = 0; i < emitted.size(); ++i) {
                    const int32_t t = emitted[i];
                    st.anchor = t;
                    if (!emit_tok(st.job, t, st.r)) {
                        cont = false;
                        step = i + 1u;
                        break;
                    }
                }
                for (uint32_t i = 0; i < step; ++i) st.resident_tokens.push_back(blk[i]);
                st.resident_ring_hi = std::max(st.resident_ring_hi, pos + 16u);
                if (step > 0u) {
                    df2->ingest_context(taps_buf->address(), step, pos);
                    st.resident_df2_pos = pos + step;
                }
                st.vc_last_acc = int32_t(acc);
                m15->set_slot_position(s, pos + step);
                if (cont && pos + step >= 2048u &&
                    (st.swa_ckpts.empty() || pos + step >= st.swa_ckpts.back().pos + 2048u)) {
                    const uint32_t dpos = pos + step;
                    const uint32_t dneed = (dpos > m15->config().sliding_window) ? (dpos - m15->config().sliding_window) : 0u;
                    if (st.resident_ring_hi <= dneed + Muse15Direct::kLocalRingCap) {
                        save_slot_swa_ckpt(s, dpos, st.resident_ring_hi, st.resident_media);
                    }
                }
                st.r.rounds++;
                st.r.drafts_offered += 15u;
                st.r.drafts_accepted += acc;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!cont || is_cancelled(st.job) || pos + step + 1u >= opt.max_model_len) {
                    if (cont && is_cancelled(st.job)) st.r.finish = "abort";
                    finish_slot(s);
                }
            } else {
                const bool save_taps = (use_spec && df2 && taps_buf);
                const uint64_t tdst = save_taps ? taps_buf->address() : 0ull;
                int32_t next_tok = -1;
                if (sp.greedy()) {
                    next_tok = m15->direct().run_forward(std::span<const int32_t>(&st.anchor, 1), pos,
                                                         m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                                         m15->slot_capacity(s), false, true, nullptr, tdst, 0u,
                                                         nullptr, false, vc_q);
                } else if (st.use_topk_cert) {
                    Muse15Direct::Topk256Row tk{};
                    std::vector<float> fb_row;
                    m15->direct().run_forward_topk(std::span<const int32_t>(&st.anchor, 1), pos,
                                                   m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                                   m15->slot_capacity(s), &tk, tdst, vc_q);
                    const auto dist = build_target_dist_topk64(tk, V, sp, [&](float xsc) -> const float* {
                        fb_row.resize(V);
                        m15->direct().download_logits_row_rescaled(0u, xsc, fb_row.data());
                        return fb_row.data();
                    });
                    next_tok = draw_dist(dist, st.rng);
                } else {
                    std::vector<float> lg1(V);
                    m15->direct().run_forward(std::span<const int32_t>(&st.anchor, 1), pos,
                                              m15->slot_k_addrs(s), m15->slot_v_addrs(s),
                                              m15->slot_capacity(s), true, false, lg1.data(), tdst, 0u,
                                              nullptr, false, vc_q);
                    const auto dist = build_target_dist(lg1.data(), V, sp);
                    next_tok = draw_dist(dist, st.rng);
                }
                st.resident_tokens.push_back(st.anchor);
                st.resident_ring_hi = std::max(st.resident_ring_hi, pos + 1u);
                if (save_taps) {
                    df2->ingest_context(tdst, 1u, pos);
                    st.resident_df2_pos = pos + 1u;
                }
                m15->set_slot_position(s, pos + 1u);
                st.anchor = next_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                const bool cont = emit_tok(st.job, next_tok, st.r);
                if (!cont || is_cancelled(st.job) || pos + 2u >= opt.max_model_len) {
                    if (cont && is_cancelled(st.job)) st.r.finish = "abort";
                    finish_slot(s);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 slot %u decode error: %s\n", s, e.what());
            finish_slot(s, e.what());
        }
    }

    void step_decode_batch_v16(const std::vector<uint32_t>& group) {
        using clk = std::chrono::steady_clock;
        std::vector<uint32_t> ready;
        ready.reserve(group.size());
        for (uint32_t s : group) {
            auto& st = m15_slots_[s];
            if (is_cancelled(st.job)) {
                st.r.finish = "abort";
                finish_slot(s);
                continue;
            }
            try {
                reserve_kv(s, m15->slot_position(s) + 16u);
                ready.push_back(s);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] muse15 slot %u kv reserve error: %s\n", s, e.what());
                finish_slot(s, e.what());
            }
        }
        if (ready.empty()) return;
        if (ready.size() == 1u) {
            step_decode_single(ready[0], true);
            return;
        }

        const uint32_t B = uint32_t(ready.size());
        const size_t V = m15->config().vocab;
        const uint64_t slot_taps_bytes = 16ull * 5ull * m15->config().hidden * 2ull;
        try {
            std::vector<Muse15DFlash2::DraftOutput> douts(B);
            std::vector<std::array<int32_t, 16>> blks(B);
            std::vector<uint32_t> positions(B);
            std::vector<std::array<int32_t, 16>> am_outs(B);
            std::vector<std::array<Muse15Direct::Topk256Row, 16>> tk_outs(B);
            std::vector<std::vector<float>> lg_outs(B);
            std::vector<Muse15Direct::BatchDecodeReq> reqs(B);

            const auto dt0 = clk::now();
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t s = ready[b];
                auto& st = m15_slots_[s];
                const auto& sp = st.job->sp;
                positions[b] = m15->slot_position(s);
                df2->select_slot(s);
                if (sp.greedy()) {
                    df2->draft(st.anchor, positions[b], douts[b], st.vc_last_acc);
                } else {
                    const float draft_temp =
                        (sp.temperature >= 0.5f)
                            ? std::max(0.05f, float(sp.temperature) * df2_temp_scale_)
                            : float(sp.temperature);
                    std::array<float, 15> rand_u{};
                    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
                    for (float& u : rand_u) u = uf(st.rng);
                    df2->draft(st.anchor, positions[b], douts[b], st.vc_last_acc, draft_temp, rand_u.data());
                }
                blks[b][0] = st.anchor;
                for (int k = 0; k < 15; ++k) blks[b][size_t(k + 1)] = douts[b].draft_tokens[size_t(k)];

                reqs[b].tokens = blks[b];
                reqs[b].pos0 = positions[b];
                reqs[b].k_caches = m15->slot_k_addrs(s);
                reqs[b].v_caches = m15->slot_v_addrs(s);
                reqs[b].global_cap = m15->slot_capacity(s);
                reqs[b].vc_q_dst = df2->slot_vc_q_addr(s);
                if (sp.greedy()) {
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Argmax;
                    reqs[b].argmax_out = am_outs[b].data();
                } else if (st.use_topk_cert) {
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Topk;
                    reqs[b].topk_out = tk_outs[b].data();
                } else {
                    lg_outs[b].resize(16ull * V);
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Logits;
                    reqs[b].logits_out = lg_outs[b].data();
                }
            }
            const auto dt1 = clk::now();

            const auto vt0 = clk::now();
            m15->direct().run_forward_batch_v16(reqs, taps_buf->address());
            const auto vt1 = clk::now();

            const uint64_t draft_us_tot = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(dt1 - dt0).count());
            const uint64_t verify_us_tot = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(vt1 - vt0).count());
            spec_draft_us_.fetch_add(draft_us_tot, std::memory_order_relaxed);
            spec_verify_us_.fetch_add(verify_us_tot, std::memory_order_relaxed);

            std::vector<int32_t> acc_toks, emitted;
            std::vector<float> fb_row;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t s = ready[b];
                auto& st = m15_slots_[s];
                const auto& sp = st.job->sp;
                const uint32_t pos = positions[b];
                uint32_t acc = 0;
                acc_toks.clear();
                emitted.clear();

                if (sp.greedy()) {
                    while (acc < 15u && am_outs[b][acc] == blks[b][acc + 1u]) {
                        emitted.push_back(blks[b][acc + 1u]);
                        ++acc;
                    }
                    emitted.push_back(am_outs[b][acc]);
                } else {
                    MuseDraftBlock mblk;
                    mblk.count = 16;
                    mblk.tokens = blks[b];
                    mblk.cand_ids = douts[b].cand_ids;
                    mblk.node_q = douts[b].node_q;
                    mblk.has_proposal_q = douts[b].has_proposal_q;
                    if (st.use_topk_cert) {
                        muse_verify_sampled_dist(
                            mblk,
                            [&](uint32_t k) {
                                return build_target_dist_topk64(tk_outs[b][k], V, sp, [&](float xsc) -> const float* {
                                    fb_row.resize(V);
                                    m15->direct().download_batch_logits_row_rescaled(b, k, 16u, xsc, fb_row.data());
                                    return fb_row.data();
                                });
                            },
                            st.rng, acc_toks, emitted);
                    } else if (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f) {
                        muse_verify_sampled_pure_temp(
                            mblk,
                            [&](uint32_t k) -> const float* { return lg_outs[b].data() + size_t(k) * V; },
                            V, sp, st.rng, acc_toks, emitted);
                    } else {
                        muse_verify_sampled_dist(
                            mblk,
                            [&](uint32_t k) {
                                return build_target_dist(lg_outs[b].data() + size_t(k) * V, V, sp);
                            },
                            st.rng, acc_toks, emitted);
                    }
                    acc = acc_toks.size() > 1u ? uint32_t(acc_toks.size() - 1u) : 0u;
                }

                spec_draft_calls_.fetch_add(1, std::memory_order_relaxed);
                spec_draft_tokens_.fetch_add(15u, std::memory_order_relaxed);
                spec_accepted_tokens_.fetch_add(acc, std::memory_order_relaxed);

                bool cont = true;
                uint32_t step = uint32_t(emitted.size());
                for (uint32_t i = 0; i < emitted.size(); ++i) {
                    const int32_t t = emitted[i];
                    st.anchor = t;
                    if (!emit_tok(st.job, t, st.r)) {
                        cont = false;
                        step = i + 1u;
                        break;
                    }
                }
                for (uint32_t i = 0; i < step; ++i) st.resident_tokens.push_back(blks[b][i]);
                st.resident_ring_hi = std::max(st.resident_ring_hi, pos + 16u);
                if (step > 0u) {
                    df2->select_slot(s);
                    df2->ingest_context(taps_buf->address() + uint64_t(b) * slot_taps_bytes, step, pos);
                    st.resident_df2_pos = pos + step;
                }
                st.vc_last_acc = int32_t(acc);
                m15->set_slot_position(s, pos + step);
                if (cont && pos + step >= 2048u &&
                    (st.swa_ckpts.empty() || pos + step >= st.swa_ckpts.back().pos + 2048u)) {
                    const uint32_t dpos = pos + step;
                    const uint32_t dneed = (dpos > m15->config().sliding_window) ? (dpos - m15->config().sliding_window) : 0u;
                    if (st.resident_ring_hi <= dneed + Muse15Direct::kLocalRingCap) {
                        save_slot_swa_ckpt(s, dpos, st.resident_ring_hi, st.resident_media);
                    }
                }
                st.r.rounds++;
                st.r.drafts_offered += 15u;
                st.r.drafts_accepted += acc;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                if (!cont || is_cancelled(st.job) || pos + step + 1u >= opt.max_model_len) {
                    if (cont && is_cancelled(st.job)) st.r.finish = "abort";
                    finish_slot(s);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 batch_v16 decode error: %s\n", e.what());
            for (uint32_t s : ready) finish_slot(s, e.what());
        }
    }

    void step_decode_batch_1(const std::vector<uint32_t>& group) {
        std::vector<uint32_t> ready;
        ready.reserve(group.size());
        for (uint32_t s : group) {
            auto& st = m15_slots_[s];
            if (is_cancelled(st.job)) {
                st.r.finish = "abort";
                finish_slot(s);
                continue;
            }
            try {
                reserve_kv(s, m15->slot_position(s) + 1u);
                ready.push_back(s);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] muse15 slot %u kv reserve error: %s\n", s, e.what());
                finish_slot(s, e.what());
            }
        }
        if (ready.empty()) return;
        if (ready.size() == 1u) {
            step_decode_single(ready[0], false);
            return;
        }

        const uint32_t B = uint32_t(ready.size());
        const size_t V = m15->config().vocab;
        const bool save_taps = (use_spec && df2 && taps_buf);
        const uint64_t tdst = save_taps ? taps_buf->address() : 0ull;
        const uint64_t row_taps_bytes = 5ull * m15->config().hidden * 2ull;
        try {
            std::vector<int32_t> in_toks(B);
            std::vector<uint32_t> positions(B);
            std::vector<int32_t> am_outs(B, -1);
            std::vector<Muse15Direct::Topk256Row> tk_outs(B);
            std::vector<std::vector<float>> lg_outs(B);
            std::vector<Muse15Direct::BatchDecodeReq> reqs(B);

            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t s = ready[b];
                auto& st = m15_slots_[s];
                const auto& sp = st.job->sp;
                in_toks[b] = st.anchor;
                positions[b] = m15->slot_position(s);
                reqs[b].tokens = std::span<const int32_t>(&in_toks[b], 1u);
                reqs[b].pos0 = positions[b];
                reqs[b].k_caches = m15->slot_k_addrs(s);
                reqs[b].v_caches = m15->slot_v_addrs(s);
                reqs[b].global_cap = m15->slot_capacity(s);
                reqs[b].vc_q_dst = (use_spec && df2) ? df2->slot_vc_q_addr(s) : 0ull;
                if (sp.greedy()) {
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Argmax;
                    reqs[b].argmax_out = &am_outs[b];
                } else if (st.use_topk_cert) {
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Topk;
                    reqs[b].topk_out = &tk_outs[b];
                } else {
                    lg_outs[b].resize(V);
                    reqs[b].lm_mode = Muse15Direct::BatchLmMode::Logits;
                    reqs[b].logits_out = lg_outs[b].data();
                }
            }

            m15->direct().run_forward_batch_1(reqs, tdst);

            std::vector<float> fb_row;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t s = ready[b];
                auto& st = m15_slots_[s];
                const auto& sp = st.job->sp;
                const uint32_t pos = positions[b];
                int32_t next_tok = -1;
                if (sp.greedy()) {
                    next_tok = am_outs[b];
                } else if (st.use_topk_cert) {
                    const auto dist = build_target_dist_topk64(tk_outs[b], V, sp, [&](float xsc) -> const float* {
                        fb_row.resize(V);
                        m15->direct().download_batch_logits_row_rescaled(b, 0u, 1u, xsc, fb_row.data());
                        return fb_row.data();
                    });
                    next_tok = draw_dist(dist, st.rng);
                } else {
                    const auto dist = build_target_dist(lg_outs[b].data(), V, sp);
                    next_tok = draw_dist(dist, st.rng);
                }
                st.resident_tokens.push_back(in_toks[b]);
                st.resident_ring_hi = std::max(st.resident_ring_hi, pos + 1u);
                if (save_taps) {
                    df2->select_slot(s);
                    df2->ingest_context(tdst + uint64_t(b) * row_taps_bytes, 1u, pos);
                    st.resident_df2_pos = pos + 1u;
                }
                m15->set_slot_position(s, pos + 1u);
                st.anchor = next_tok;
                st.r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                const bool cont = emit_tok(st.job, next_tok, st.r);
                if (!cont || is_cancelled(st.job) || pos + 2u >= opt.max_model_len) {
                    if (cont && is_cancelled(st.job)) st.r.finish = "abort";
                    finish_slot(s);
                }
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[g2e] muse15 batch_1 decode error: %s\n", e.what());
            for (uint32_t s : ready) finish_slot(s, e.what());
        }
    }

    void m15_scheduler() {
        while (!stop_sched_.load(std::memory_order_acquire)) {
            apply_pending_prefix_budget();

            // 1. Admit queued jobs into idle slots (matching best live in-HBM prefix first).
            while (!stop_sched_.load(std::memory_order_acquire)) {
                bool has_idle = false;
                for (const auto& st : m15_slots_) {
                    if (st.phase == M15Slot::Idle) { has_idle = true; break; }
                }
                if (!has_idle) break;
                std::shared_ptr<Job> job;
                {
                    std::lock_guard lk(sched_mu);
                    if (queue.empty()) break;
                    job = std::move(queue.front());
                    queue.pop_front();
                }
                if (!job) continue;
                if (is_cancelled(job)) {
                    {
                        std::lock_guard jlk(job->mu);
                        job->gen.prompt_tokens = uint32_t(job->prompt.size());
                        job->gen.finish = "abort";
                        job->done = true;
                    }
                    job->cv.notify_all();
                    continue;
                }
                std::vector<MuseMediaSpanKey> req_media;
                try {
                    req_media = build_req_media(*job);
                } catch (const std::exception& e) {
                    {
                        std::lock_guard jlk(job->mu);
                        job->error = e.what();
                        job->done = true;
                    }
                    job->cv.notify_all();
                    continue;
                }
                LiveMatch lm;
                const int s = pick_idle_slot_for(job->prompt, req_media, lm);
                if (s < 0) {
                    std::lock_guard lk(sched_mu);
                    queue.push_front(std::move(job));
                    break;
                }
                admit_job(uint32_t(s), std::move(job), std::move(req_media), lm);
            }

            uint32_t n_act = 0, n_vit = 0, n_pf = 0, n_dec = 0;
            for (const auto& st : m15_slots_) {
                if (st.phase == M15Slot::VitEncode) { ++n_act; ++n_vit; }
                else if (st.phase == M15Slot::Prefill) { ++n_act; ++n_pf; }
                else if (st.phase == M15Slot::Decode) { ++n_act; ++n_dec; }
            }
            slots_active.store(n_act, std::memory_order_relaxed);
            slots_vit_encoding_.store(n_vit, std::memory_order_relaxed);
            slots_prefilling.store(n_pf + n_vit, std::memory_order_relaxed);
            slots_decoding.store(n_dec, std::memory_order_relaxed);

            if (n_act == 0) {
                std::unique_lock lk(sched_mu);
                sched_cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return stop_sched_.load(std::memory_order_acquire) ||
                           !queue.empty() || has_pending_prefix_budget();
                });
                continue;
            }

            // 2a. Step ONE bounded ViT encoding chunk (restoring SRAM gu.s_int cache right after EVERY chunk!)
            //     so active decoding slots interleave between chunks instead of freezing for 8-10s!
            bool ran_vit_chunk = false;
            if (n_vit > 0) {
                const uint32_t n_slots = uint32_t(m15_slots_.size());
                const uint32_t chunk_groups =
                    (n_dec > 0) ? vit_chunk_groups_ : std::max<uint32_t>(vit_chunk_groups_, 32u);
                for (uint32_t i = 0; i < n_slots; ++i) {
                    const uint32_t s = (vit_rr_cursor_ + i) % n_slots;
                    if (m15_slots_[s].phase == M15Slot::VitEncode) {
                        vit_rr_cursor_ = (s + 1u) % n_slots;
                        ran_vit_chunk = step_vit_slot(s, chunk_groups, n_dec > 0);
                        break;
                    }
                }
            }

            // 2b. Step prefilling slots (skip on this tick if a heavy ViT chunk just ran while decoders wait,
            //     so decoding slots immediately advance between ViT chunks with bounded ITL!).
            if (n_pf > 0 && !(ran_vit_chunk && n_dec > 0)) {
                const bool yield_chunk = (n_dec > 0 || n_pf > 1 || n_vit > 0);
                const uint32_t n_slots = uint32_t(m15_slots_.size());
                if (n_dec == 0 && n_pf == 1 && n_vit == 0) {
                    for (uint32_t s = 0; s < n_slots; ++s) {
                        if (m15_slots_[s].phase == M15Slot::Prefill) {
                            step_prefill_slot(s, false);
                            break;
                        }
                    }
                } else {
                    for (uint32_t i = 0; i < n_slots; ++i) {
                        const uint32_t s = (prefill_rr_cursor_ + i) % n_slots;
                        if (m15_slots_[s].phase == M15Slot::Prefill) {
                            prefill_rr_cursor_ = (s + 1u) % n_slots;
                            step_prefill_slot(s, yield_chunk);
                            break;
                        }
                    }
                }
            }

            // 3. Step all decoding slots (zero-regression C=1 fast path or true batched B x 16 / B x 1!).
            std::vector<uint32_t> spec_group, plain_group;
            spec_group.reserve(m15_slots_.size());
            plain_group.reserve(m15_slots_.size());
            for (uint32_t s = 0; s < m15_slots_.size(); ++s) {
                const auto& st = m15_slots_[s];
                if (st.phase != M15Slot::Decode) continue;
                const uint32_t spos = m15->slot_position(s);
                if (use_spec && df2 && spos + 16u < opt.max_model_len) spec_group.push_back(s);
                else plain_group.push_back(s);
            }
            if (spec_group.size() == 1u) {
                step_decode_single(spec_group[0], true);
            } else if (spec_group.size() >= 2u) {
                step_decode_batch_v16(spec_group);
            }
            if (plain_group.size() == 1u) {
                step_decode_single(plain_group[0], false);
            } else if (plain_group.size() >= 2u) {
                step_decode_batch_1(plain_group);
            }
        }
        // Gracefully abort any in-flight slots on shutdown.
        for (uint32_t s = 0; s < m15_slots_.size(); ++s) {
            if (m15_slots_[s].phase != M15Slot::Idle) {
                m15_slots_[s].r.finish = "abort";
                finish_slot(s, "server shutting down");
            }
        }
        slots_vit_encoding_.store(0, std::memory_order_relaxed);
        slots_prefilling.store(0, std::memory_order_relaxed);
        slots_decoding.store(0, std::memory_order_relaxed);
        slots_active.store(0, std::memory_order_relaxed);
    }
};

}  // namespace

std::unique_ptr<ServerBackend> make_muse15_backend(Options opt) {
    return std::make_unique<Muse15Backend>(std::move(opt));
}

}  // namespace g2e::server
