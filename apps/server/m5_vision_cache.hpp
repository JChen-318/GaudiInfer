// Header-only, CPU-only data structures and policies for Mistral 5 Vision
// prefix snapshots (Defect 2: burst-image snap points + linear multi-turn
// snapshot supersession) and the Host-RAM Vision Feature LRU cache
// (Defect 3).  Zero GPU/Synapse includes: this header must compile cleanly
// both standalone on CPU and inside backend_mistral5.cpp.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e::server {

// ---------------------------------------------------------------------------
// 1. Image metadata and prefix helpers
// ---------------------------------------------------------------------------

struct M5ImgMeta {
    uint32_t tok_start = 0, tok_len = 0;
    std::array<uint8_t, 32> hash{};
    bool operator==(const M5ImgMeta& o) const = default;
};

// All images completely contained in the token prefix [0, L).
inline std::vector<M5ImgMeta> imgs_in_prefix(const std::vector<M5ImgMeta>& all, size_t L) {
    std::vector<M5ImgMeta> out;
    for (const auto& im : all) {
        if (size_t(im.tok_start) + size_t(im.tok_len) <= L) out.push_back(im);
    }
    return out;
}

// True iff L falls strictly inside any image span (start, end).
inline bool cuts_any_image(const std::vector<M5ImgMeta>& all, size_t L) {
    for (const auto& im : all) {
        const size_t s = size_t(im.tok_start);
        const size_t e = size_t(im.tok_start) + size_t(im.tok_len);
        if (s < L && L < e) return true;
    }
    return false;
}

// True iff old_toks/old_imgs is a valid strict prefix snapshot of the new
// token/image sequence: shorter, token prefix equal, cut-free boundary, and
// exactly the images fully contained in the new prefix.
inline bool is_strict_prefix_snap(const std::vector<int32_t>& old_toks,
                                  const std::vector<M5ImgMeta>& old_imgs,
                                  const std::vector<int32_t>& new_toks,
                                  const std::vector<M5ImgMeta>& new_imgs) {
    if (!(old_toks.size() < new_toks.size())) return false;
    if (cuts_any_image(new_imgs, old_toks.size())) return false;
    if (!std::equal(old_toks.begin(), old_toks.end(), new_toks.begin())) return false;
    return old_imgs == imgs_in_prefix(new_imgs, old_toks.size());
}

// ---------------------------------------------------------------------------
// 2. Burst-image snap_points coalescing (Defect 2a)
// ---------------------------------------------------------------------------

// Compute prefill chunk/snapshot alignment points for new images.
// Qualifying images are those whose end lies in (at, prompt_len), is at least
// 16 tokens, and does not cut any requested image.  Consecutive qualifying
// images whose next start is less than burst_gap tokens past the current
// cluster end are coalesced into one snapshot taken at the cluster end.
// Returns sorted unique snapshot points.
inline std::vector<size_t> compute_m5_snap_points(const std::vector<M5ImgMeta>& req_imgs,
                                                  size_t at, size_t prompt_len,
                                                  uint32_t burst_gap = 4096u) {
    std::vector<M5ImgMeta> cand;
    cand.reserve(req_imgs.size());
    for (const auto& im : req_imgs) {
        const size_t img_end = size_t(im.tok_start) + size_t(im.tok_len);
        if (img_end > at && img_end < prompt_len && img_end >= 16u &&
            !cuts_any_image(req_imgs, img_end)) {
            cand.push_back(im);
        }
    }
    auto end_of = [](const M5ImgMeta& im) {
        return size_t(im.tok_start) + size_t(im.tok_len);
    };
    std::sort(cand.begin(), cand.end(), [&](const M5ImgMeta& a, const M5ImgMeta& b) {
        if (a.tok_start != b.tok_start) return a.tok_start < b.tok_start;
        return end_of(a) < end_of(b);
    });

    std::vector<size_t> out;
    bool have_cluster = false;
    size_t cur_end = 0;
    for (const auto& im : cand) {
        const size_t img_end = end_of(im);
        const size_t start = size_t(im.tok_start);
        if (!have_cluster) {
            have_cluster = true;
            cur_end = img_end;
            continue;
        }
        const bool same_burst =
            start <= cur_end || (start - cur_end) < size_t(burst_gap);
        if (same_burst) {
            cur_end = std::max(cur_end, img_end);
        } else {
            out.push_back(cur_end);
            cur_end = img_end;
        }
    }
    if (have_cluster) out.push_back(cur_end);

    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// ---------------------------------------------------------------------------
// 3. Linear multi-turn lineage snapshot supersession (Defect 2b)
// ---------------------------------------------------------------------------

enum class M5SnapKind : uint8_t { ImageBoundary = 0, PromptEnd = 1, TurnEnd = 2 };

// Return indices of existing snapshots that are made obsolete by a new
// snapshot of kind new_kind.  Only existing snapshots that are valid strict
// prefix ancestors of (new_toks, new_imgs) are ever considered:
//   * PromptEnd: supersedes all older PromptEnd strict-prefix ancestors.
//                Never touches ImageBoundary or TurnEnd.
//   * TurnEnd:   supersedes all older TurnEnd strict-prefix ancestors.
//                Never touches PromptEnd (preserves S1 exact-match
//                last_logits) or ImageBoundary.
//   * ImageBoundary: among ImageBoundary strict-prefix ancestors, if there
//                is more than one, keeps the single ancestor with the largest
//                (tokens.size(), used) (ties keep the first/lowest index) and
//                supersedes all others.  A single ancestor is kept (e.g. S4a
//                [imgA] survives [imgA, imgB] for S4b).
// The returned indices are sorted DESCENDING so callers can safely erase:
//   for (size_t idx : superseded) snaps.erase(snaps.begin() + long(idx));
template <typename SnapT>
std::vector<size_t> collect_superseded_snaps(const std::vector<SnapT>& snaps,
                                             const std::vector<int32_t>& new_toks,
                                             const std::vector<M5ImgMeta>& new_imgs,
                                             M5SnapKind new_kind) {
    std::vector<size_t> out;
    if (new_kind == M5SnapKind::ImageBoundary) {
        std::vector<size_t> ancestors;
        for (size_t i = 0; i < snaps.size(); ++i) {
            const auto& sn = snaps[i];
            if (sn.kind != M5SnapKind::ImageBoundary) continue;
            if (is_strict_prefix_snap(sn.tokens, sn.imgs, new_toks, new_imgs)) {
                ancestors.push_back(i);
            }
        }
        if (ancestors.size() > 1) {
            size_t keep = ancestors.front();
            for (size_t idx : ancestors) {
                const auto& a = snaps[idx];
                const auto& b = snaps[keep];
                if (a.tokens.size() > b.tokens.size() ||
                    (a.tokens.size() == b.tokens.size() && a.used > b.used)) {
                    keep = idx;
                }
            }
            for (size_t idx : ancestors) {
                if (idx != keep) out.push_back(idx);
            }
        }
    } else {
        for (size_t i = 0; i < snaps.size(); ++i) {
            const auto& sn = snaps[i];
            if (sn.kind != new_kind) continue;
            if (is_strict_prefix_snap(sn.tokens, sn.imgs, new_toks, new_imgs)) {
                out.push_back(i);
            }
        }
    }
    std::sort(out.begin(), out.end(), std::greater<size_t>());
    return out;
}

// ---------------------------------------------------------------------------
// 4. Host-RAM Vision Feature LRU cache (Defect 3)
// ---------------------------------------------------------------------------

struct M5VisionFeatKey {
    std::array<uint8_t, 32> hash{};
    uint32_t rows_tok = 0, cols_tok = 0, out_hidden = 0;
    bool operator==(const M5VisionFeatKey&) const = default;
};

struct M5VisionFeatKeyHash {
    size_t operator()(const M5VisionFeatKey& key) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        auto feed = [&h](uint8_t b) {
            h ^= b;
            h *= 0x100000001b3ull;
        };
        for (uint8_t b : key.hash) feed(b);
        for (int shift = 0; shift < 32; shift += 8)
            feed(static_cast<uint8_t>((key.rows_tok >> shift) & 0xffu));
        for (int shift = 0; shift < 32; shift += 8)
            feed(static_cast<uint8_t>((key.cols_tok >> shift) & 0xffu));
        for (int shift = 0; shift < 32; shift += 8)
            feed(static_cast<uint8_t>((key.out_hidden >> shift) & 0xffu));
        // Final avalanche (MurmurHash3 fmix64) for well-mixed buckets.
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ull;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

class M5VisionFeatCache {
public:
    explicit M5VisionFeatCache(uint64_t budget_bytes = 256ull << 20)
        : budget_bytes_(budget_bytes) {}

    M5VisionFeatCache(const M5VisionFeatCache& other)
        : budget_bytes_(other.budget_bytes_),
          used_bytes_(other.used_bytes_),
          hits_(other.hits_),
          misses_(other.misses_) {
        for (const Entry& e : other.lru_) {
            lru_.push_back(e);
            index_.emplace(lru_.back().key, std::prev(lru_.end()));
        }
    }

    M5VisionFeatCache& operator=(const M5VisionFeatCache& other) {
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
    // used_bytes()==0, budget_bytes()==0, hits()==misses()==0, !enabled().
    // The moved-from object remains a valid cache that can be reused.
    M5VisionFeatCache(M5VisionFeatCache&& other) noexcept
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

    M5VisionFeatCache& operator=(M5VisionFeatCache&& other) noexcept {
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
    ~M5VisionFeatCache() = default;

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
    const std::vector<uint8_t>* lookup(const M5VisionFeatKey& key) {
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
    bool insert(const M5VisionFeatKey& key, std::vector<uint8_t> data) {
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

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    size_t entries() const noexcept { return lru_.size(); }
    uint64_t used_bytes() const noexcept { return used_bytes_; }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }

private:
    struct Entry {
        M5VisionFeatKey key;
        std::vector<uint8_t> data;
    };

    void evict_lru() {
        auto back = std::prev(lru_.end());
        used_bytes_ -= static_cast<uint64_t>(back->data.size());
        index_.erase(back->key);
        lru_.erase(back);
    }

    std::list<Entry> lru_;  // front = MRU, back = LRU
    std::unordered_map<M5VisionFeatKey, typename std::list<Entry>::iterator,
                       M5VisionFeatKeyHash>
        index_;
    uint64_t budget_bytes_ = 0;
    uint64_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

}  // namespace g2e::server
