// Header-only, CPU-only data structures and policies for Muse multimodal
// prefix matching, the Host-RAM Vision Feature LRU cache, and Muse
// token-level image framing.  Zero GPU/Synapse/model-specific includes:
// this header must compile cleanly both standalone on CPU and inside the
// Muse backend translation unit.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <list>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e::server {

// ---------------------------------------------------------------------------
// 1. Content-addressed media spans and multimodal prefix helpers
// ---------------------------------------------------------------------------

struct MuseMediaSpanKey {
    uint32_t tok_start = 0;
    uint32_t tok_len = 0;
    std::array<uint8_t, 32> sha256{};
    bool operator==(const MuseMediaSpanKey&) const = default;
};

// True iff L falls strictly inside any media span (tok_start, tok_start+tok_len).
inline bool muse_cuts_any_media(const std::vector<MuseMediaSpanKey>& spans, size_t L) {
    for (const auto& sp : spans) {
        const uint64_t s = static_cast<uint64_t>(sp.tok_start);
        const uint64_t e = s + static_cast<uint64_t>(sp.tok_len);
        if (s < static_cast<uint64_t>(L) && static_cast<uint64_t>(L) < e) return true;
    }
    return false;
}

// All media spans completely contained in the token prefix [0, L).
inline std::vector<MuseMediaSpanKey> muse_media_in_prefix(
    const std::vector<MuseMediaSpanKey>& spans, size_t L) {
    std::vector<MuseMediaSpanKey> out;
    for (const auto& sp : spans) {
        const uint64_t e = static_cast<uint64_t>(sp.tok_start) + static_cast<uint64_t>(sp.tok_len);
        if (e <= static_cast<uint64_t>(L)) out.push_back(sp);
    }
    return out;
}

// True iff cached_toks/cached_media is a valid prefix match of the requested
// token/media sequence at prefix length L: both sequences hold at least L
// tokens, neither side has a media span cut by L, the token IDs match exactly
// over [0, L), and the media spans fully contained in the prefix are identical
// (including their content-addressed SHA-256 digests, so different images of
// identical dimensions never alias even though their token IDs coincide).
inline bool muse_prefix_matches(const std::vector<int32_t>& cached_toks,
                                const std::vector<MuseMediaSpanKey>& cached_media,
                                const std::vector<int32_t>& req_toks,
                                const std::vector<MuseMediaSpanKey>& req_media,
                                size_t L) {
    if (L > cached_toks.size() || L > req_toks.size()) return false;
    if (muse_cuts_any_media(req_media, L)) return false;
    if (muse_cuts_any_media(cached_media, L)) return false;
    const auto last = cached_toks.begin() + static_cast<std::ptrdiff_t>(L);
    if (!std::equal(cached_toks.begin(), last, req_toks.begin())) return false;
    return muse_media_in_prefix(cached_media, L) == muse_media_in_prefix(req_media, L);
}

// True iff the media span is fully covered by the token prefix [0, prefix_len).
// Used by Lazy ViT Skipping: an image's vision features are reusable only when
// the entire image token span is already inside the reused prefix.
inline bool muse_span_covered_by_prefix(const MuseMediaSpanKey& sp, size_t prefix_len) {
    return size_t(sp.tok_start) + size_t(sp.tok_len) <= prefix_len;
}

// ---------------------------------------------------------------------------
// 2. Host-RAM Vision Feature LRU cache
// ---------------------------------------------------------------------------

struct MuseVisionFeatKey {
    std::array<uint8_t, 32> sha256{};
    uint32_t tokens = 0;
    uint32_t hidden = 0;
    bool operator==(const MuseVisionFeatKey&) const = default;
};

struct MuseVisionFeatKeyHash {
    size_t operator()(const MuseVisionFeatKey& key) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        auto feed = [&h](uint8_t b) {
            h ^= b;
            h *= 0x100000001b3ull;
        };
        for (uint8_t b : key.sha256) feed(b);
        for (int shift = 0; shift < 32; shift += 8)
            feed(static_cast<uint8_t>((key.tokens >> shift) & 0xffu));
        for (int shift = 0; shift < 32; shift += 8)
            feed(static_cast<uint8_t>((key.hidden >> shift) & 0xffu));
        // Final avalanche (MurmurHash3 fmix64) for well-mixed buckets.
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

class MuseVisionFeatCache {
public:
    explicit MuseVisionFeatCache(uint64_t budget_bytes = 512ull << 20)
        : budget_bytes_(budget_bytes) {}

    MuseVisionFeatCache(const MuseVisionFeatCache& other)
        : budget_bytes_(other.budget_bytes_),
          used_bytes_(other.used_bytes_),
          hits_(other.hits_),
          misses_(other.misses_) {
        for (const Entry& e : other.lru_) {
            lru_.push_back(e);
            index_.emplace(lru_.back().key, std::prev(lru_.end()));
        }
    }

    MuseVisionFeatCache& operator=(const MuseVisionFeatCache& other) {
        if (this != &other) {
            budget_bytes_ = other.budget_bytes_;
            used_bytes_ = other.used_bytes_;
            hits_ = other.hits_;
            misses_ = other.misses_;
            lru_.clear();
            index_.clear();
            for (const Entry& e : other.lru_) {
                lru_.push_back(e);
                index_.emplace(lru_.back().key, std::prev(lru_.end()));
            }
        }
        return *this;
    }

    // Moved-from caches are reset to the empty, disabled state: entries()==0,
    // bytes()==0, budget_bytes()==0, hits()==misses()==0, !enabled().
    // The moved-from object remains a valid cache that can be reused.
    MuseVisionFeatCache(MuseVisionFeatCache&& other) noexcept
        : lru_(std::move(other.lru_)),
          index_(std::move(other.index_)),
          budget_bytes_(other.budget_bytes_),
          used_bytes_(other.used_bytes_),
          hits_(other.hits_),
          misses_(other.misses_) {
        other.lru_.clear();
        other.index_.clear();
        other.budget_bytes_ = 0;
        other.used_bytes_ = 0;
        other.hits_ = 0;
        other.misses_ = 0;
    }

    MuseVisionFeatCache& operator=(MuseVisionFeatCache&& other) noexcept {
        if (this != &other) {
            lru_ = std::move(other.lru_);
            index_ = std::move(other.index_);
            budget_bytes_ = other.budget_bytes_;
            used_bytes_ = other.used_bytes_;
            hits_ = other.hits_;
            misses_ = other.misses_;
            other.lru_.clear();
            other.index_.clear();
            other.budget_bytes_ = 0;
            other.used_bytes_ = 0;
            other.hits_ = 0;
            other.misses_ = 0;
        }
        return *this;
    }
    ~MuseVisionFeatCache() = default;

    // Set Host-RAM budget.  0 disables the cache and clears all entries.
    // Non-zero budgets evict LRU entries until used_bytes_ <= budget.
    void set_budget(uint64_t budget_bytes) {
        budget_bytes_ = budget_bytes;
        if (budget_bytes_ == 0) {
            clear();
            return;
        }
        while (used_bytes_ > budget_bytes_ && !lru_.empty()) evict_lru();
    }

    // Drop all cached features, keeping cumulative hits/misses counters
    // monotonic (matching /stats prefix_cache counters).
    void clear() {
        lru_.clear();
        index_.clear();
        used_bytes_ = 0;
    }

    bool enabled() const noexcept { return budget_bytes_ > 0; }

    // Disabled lookups return nullptr without touching hits/misses.
    // On hit, promotes the entry to MRU front and returns a stable pointer
    // valid until that entry is erased/replaced or the cache is cleared.
    const std::vector<uint8_t>* lookup(const MuseVisionFeatKey& key) {
        if (!enabled()) return nullptr;
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        return &it->second->data;
    }

    // Insert/replace a feature blob.  Returns false without evicting anything
    // when disabled, data is empty, or data exceeds the whole budget.
    bool insert(const MuseVisionFeatKey& key, std::vector<uint8_t> data) {
        if (!enabled() || data.empty() || data.size() > budget_bytes_) return false;
        const uint64_t nbytes = static_cast<uint64_t>(data.size());
        // nbytes <= budget_bytes_ here, so budget_bytes_ - nbytes cannot wrap.
        // Eviction compares against that difference instead of forming
        // used_bytes_ + nbytes, which keeps the addition below overflow-free.
        auto it = index_.find(key);
        if (it != index_.end()) {
            auto list_it = it->second;
            lru_.splice(lru_.begin(), lru_, list_it);
            // Invariant: used_bytes_ is the sum of all entry sizes >= old size.
            used_bytes_ -= static_cast<uint64_t>(list_it->data.size());
            list_it->data = std::move(data);
            // list_it is at the MRU front and nbytes <= budget_bytes_, so it
            // is never evicted here; after the loop used_bytes_ <= budget-nbytes.
            while (!lru_.empty() && used_bytes_ > budget_bytes_ - nbytes) evict_lru();
            used_bytes_ += nbytes;
            return true;
        }
        while (!lru_.empty() && used_bytes_ > budget_bytes_ - nbytes) evict_lru();
        lru_.emplace_front(Entry{key, std::move(data)});
        index_.emplace(key, lru_.begin());
        used_bytes_ += nbytes;
        return true;
    }

    size_t entries() const noexcept { return lru_.size(); }
    uint64_t bytes() const noexcept { return used_bytes_; }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }

private:
    struct Entry {
        MuseVisionFeatKey key;
        std::vector<uint8_t> data;
    };

    void evict_lru() {
        auto back = std::prev(lru_.end());
        used_bytes_ -= static_cast<uint64_t>(back->data.size());
        index_.erase(back->key);
        lru_.erase(back);
    }

    std::list<Entry> lru_;  // front = MRU, back = LRU
    std::unordered_map<MuseVisionFeatKey, typename std::list<Entry>::iterator,
                       MuseVisionFeatKeyHash>
        index_;
    uint64_t budget_bytes_ = 0;
    uint64_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// ---------------------------------------------------------------------------
// 3. Token-level image framing helper
// ---------------------------------------------------------------------------

// Expand each Muse image placeholder token in rendered_tokens into the framed
// sequence <image_start> <image_token>*N <image_end>, recording the span of
// the N patch tokens only (never including the start/end delimiters).
// Throws std::invalid_argument when the placeholder count does not match
// image_token_counts.size() or when any image_token_counts entry is zero.
inline std::vector<int32_t> expand_muse_chat_tokens(
    const std::vector<int32_t>& rendered_tokens,
    const std::vector<uint32_t>& image_token_counts,
    int32_t image_token_id,
    int32_t image_start_token_id,
    int32_t image_end_token_id,
    std::vector<std::pair<uint32_t, uint32_t>>& out_spans) {
    out_spans.clear();

    size_t n_placeholders = 0;
    for (int32_t t : rendered_tokens) {
        if (t == image_token_id) ++n_placeholders;
    }
    if (n_placeholders != image_token_counts.size()) {
        throw std::invalid_argument(
            "expand_muse_chat_tokens: image placeholder count (" +
            std::to_string(n_placeholders) + ") does not match image_token_counts.size() (" +
            std::to_string(image_token_counts.size()) + ")");
    }
    for (uint32_t n : image_token_counts) {
        if (n == 0) {
            throw std::invalid_argument(
                "expand_muse_chat_tokens: image_token_counts must be > 0");
        }
    }

    size_t expanded_size = rendered_tokens.size();
    for (uint32_t n : image_token_counts) expanded_size += size_t(n) + 2;
    std::vector<int32_t> out;
    out.reserve(expanded_size);

    size_t k = 0;
    for (int32_t t : rendered_tokens) {
        if (t != image_token_id) {
            out.push_back(t);
            continue;
        }
        const uint32_t n = image_token_counts[k++];
        out.push_back(image_start_token_id);
        const uint32_t patch_start = static_cast<uint32_t>(out.size());
        out.insert(out.end(), size_t(n), image_token_id);
        out.push_back(image_end_token_id);
        out_spans.emplace_back(patch_start, n);
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. Canonical mixed image + video token framing
// ---------------------------------------------------------------------------

// Per-video expansion description.  Each temporal group g in
// [0, grid_t) gets `tokens_per_group` video placeholder tokens preceded by
// its pre-tokenized timestamp tokens (e.g. "Time: %.1fs").  Consecutive
// groups are separated by vid_frame_separator_token_id.
struct MuseVideoExpandDesc {
    uint32_t tokens_per_group = 0;
    std::vector<std::vector<int32_t>> group_timestamp_tokens;
};

// Recorded span of a single media group's placeholder tokens only (never
// including start/end delimiters or timestamp tokens).  Images contribute
// one span with group_idx == 0; videos contribute one span per temporal
// group g in [0, grid_t).
struct MuseExpandedMediaSpan {
    uint32_t tok_start = 0;
    uint32_t tok_len = 0;
    bool is_video = false;
    uint32_t media_idx = 0;
    uint32_t group_idx = 0;
    bool operator==(const MuseExpandedMediaSpan&) const = default;
};

// Expand Muse image and video placeholders in rendered_tokens in a single
// left-to-right pass:
//   image_token_id -> <image_start> image_token*N <image_end>
//   video_token_id -> <vid_start> ts[0] video_token*M
//                     [ <vid_frame_separator> ts[g] video_token*M ]*
//                     <vid_end>
// out_spans receives one span per image and one span per video temporal
// group, covering only the patch/video placeholder tokens, strictly sorted
// and non-overlapping.
// Throws std::invalid_argument on any validation failure.
inline std::vector<int32_t> expand_muse_multimodal_tokens(
    const std::vector<int32_t>& rendered_tokens,
    const std::vector<uint32_t>& image_token_counts,
    const std::vector<MuseVideoExpandDesc>& videos,
    int32_t image_token_id,
    int32_t image_start_token_id,
    int32_t image_end_token_id,
    int32_t video_token_id,
    int32_t vid_start_token_id,
    int32_t vid_end_token_id,
    int32_t vid_frame_separator_token_id,
    std::vector<MuseExpandedMediaSpan>& out_spans) {
    out_spans.clear();

    if (image_token_id == video_token_id) {
        throw std::invalid_argument(
            "expand_muse_multimodal_tokens: image_token_id and video_token_id "
            "must differ");
    }

    size_t n_image_placeholders = 0;
    size_t n_video_placeholders = 0;
    for (int32_t t : rendered_tokens) {
        if (t == image_token_id) {
            ++n_image_placeholders;
        } else if (t == video_token_id) {
            ++n_video_placeholders;
        }
    }
    if (n_image_placeholders != image_token_counts.size()) {
        throw std::invalid_argument(
            "expand_muse_multimodal_tokens: image placeholder count (" +
            std::to_string(n_image_placeholders) +
            ") does not match image_token_counts.size() (" +
            std::to_string(image_token_counts.size()) + ")");
    }
    if (n_video_placeholders != videos.size()) {
        throw std::invalid_argument(
            "expand_muse_multimodal_tokens: video placeholder count (" +
            std::to_string(n_video_placeholders) +
            ") does not match videos.size() (" + std::to_string(videos.size()) + ")");
    }
    for (uint32_t n : image_token_counts) {
        if (n == 0) {
            throw std::invalid_argument(
                "expand_muse_multimodal_tokens: image_token_counts must be > 0");
        }
    }
    for (size_t v_idx = 0; v_idx < videos.size(); ++v_idx) {
        const MuseVideoExpandDesc& v = videos[v_idx];
        if (v.tokens_per_group == 0) {
            throw std::invalid_argument(
                "expand_muse_multimodal_tokens: videos[" + std::to_string(v_idx) +
                "].tokens_per_group must be > 0");
        }
        if (v.group_timestamp_tokens.empty()) {
            throw std::invalid_argument(
                "expand_muse_multimodal_tokens: videos[" + std::to_string(v_idx) +
                "].group_timestamp_tokens must be non-empty");
        }
        for (size_t g = 0; g < v.group_timestamp_tokens.size(); ++g) {
            for (int32_t ts_tok : v.group_timestamp_tokens[g]) {
                if (ts_tok == image_token_id || ts_tok == video_token_id) {
                    throw std::invalid_argument(
                        "expand_muse_multimodal_tokens: videos[" +
                        std::to_string(v_idx) + "].group_timestamp_tokens[" +
                        std::to_string(g) +
                        "] contains a media placeholder token");
                }
            }
        }
    }

    auto checked_add = [](size_t a, size_t b) -> size_t {
        if (b > std::numeric_limits<size_t>::max() - a) {
            throw std::invalid_argument(
                "expand_muse_multimodal_tokens: expanded token count overflow");
        }
        return a + b;
    };

    // Exact expanded size with overflow-safe arithmetic.  Placeholder counts
    // are validated above and image/video ids differ, so the number of
    // placeholder tokens replaced is <= rendered_tokens.size().
    size_t expanded_size =
        rendered_tokens.size() - image_token_counts.size() - videos.size();
    for (uint32_t n : image_token_counts) {
        expanded_size = checked_add(expanded_size, static_cast<size_t>(n) + 2);
    }
    for (const MuseVideoExpandDesc& v : videos) {
        const size_t grid_t = v.group_timestamp_tokens.size();
        // vid_start + vid_end + (grid_t - 1) separators.
        expanded_size = checked_add(expanded_size, grid_t);
        expanded_size = checked_add(expanded_size, 1);
        for (const auto& ts : v.group_timestamp_tokens) {
            expanded_size = checked_add(expanded_size, ts.size());
            expanded_size = checked_add(expanded_size, static_cast<size_t>(v.tokens_per_group));
        }
    }

    std::vector<int32_t> out;
    out.reserve(expanded_size);

    size_t img_k = 0;
    size_t vid_k = 0;
    for (int32_t t : rendered_tokens) {
        if (t == image_token_id) {
            const uint32_t n = image_token_counts[img_k];
            out.push_back(image_start_token_id);
            const uint32_t patch_start = static_cast<uint32_t>(out.size());
            out.insert(out.end(), static_cast<size_t>(n), image_token_id);
            out.push_back(image_end_token_id);
            out_spans.push_back(MuseExpandedMediaSpan{
                patch_start, n, false, static_cast<uint32_t>(img_k), 0});
            ++img_k;
            continue;
        }
        if (t == video_token_id) {
            const MuseVideoExpandDesc& v = videos[vid_k];
            const size_t grid_t = v.group_timestamp_tokens.size();
            out.push_back(vid_start_token_id);
            for (size_t g = 0; g < grid_t; ++g) {
                if (g > 0) out.push_back(vid_frame_separator_token_id);
                const auto& ts = v.group_timestamp_tokens[g];
                out.insert(out.end(), ts.begin(), ts.end());
                const uint32_t group_start = static_cast<uint32_t>(out.size());
                out.insert(out.end(), static_cast<size_t>(v.tokens_per_group), video_token_id);
                out_spans.push_back(MuseExpandedMediaSpan{
                    group_start, v.tokens_per_group, true,
                    static_cast<uint32_t>(vid_k), static_cast<uint32_t>(g)});
            }
            out.push_back(vid_end_token_id);
            ++vid_k;
            continue;
        }
        out.push_back(t);
    }
    return out;
}

}  // namespace g2e::server
