// SPDX-License-Identifier: Apache-2.0
// Sparse-word + LZSS loader for the built-in Muse-Glimmer-1.5-30B + DFlash2-b16 MME descriptor bundle.
#include "g2e/muse15_mme_templates.hpp"

#include "g2e/muse15_mme_bundle.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2e {
namespace {

namespace bundle_ns = muse15_mme_bundle_detail;

struct SparseWord {
    uint8_t idx;
    uint32_t val;
};

struct BundleData {
    uint32_t num_templates = 0;
    uint32_t num_pairs = 0;
    uint32_t num_patterns = 0;
    uint32_t num_entries = 0;
    uint32_t num_descs = 0;
    std::vector<SparseWord> pairs;
    std::vector<uint32_t> pat_off;  // num_patterns + 1
    std::vector<uint16_t> entries;  // entry -> pair id
    std::vector<std::string> names;
    std::unordered_map<std::string, uint32_t> index;
    std::vector<uint32_t> counts;   // per template
    std::vector<uint32_t> seq_off;  // num_templates + 1 into seq
    std::vector<uint16_t> seq;      // global pattern-id sequence
};

int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return int(c - 'A');
    if (c >= 'a' && c <= 'z') return int(c - 'a') + 26;
    if (c >= '0' && c <= '9') return int(c - '0') + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::vector<uint8_t> b64_decode(const char* s, size_t n) {
    std::vector<uint8_t> out;
    out.reserve(n / 4 * 3 + 3);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '=') break;
        const int v = b64_value(c);
        if (v < 0) throw std::runtime_error("muse15_mme_templates: invalid base64 in bundle stream");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((acc >> bits) & 0xffu));
        }
    }
    return out;
}

std::vector<uint8_t> lzss_decode(const std::vector<uint8_t>& in) {
    std::vector<uint8_t> out;
    size_t i = 0;
    while (i < in.size()) {
        const uint8_t c = in[i++];
        if (c < 128) {
            const size_t n = size_t(c) + 1;
            if (i + n > in.size()) throw std::runtime_error("muse15_mme_templates: truncated LZSS literal");
            out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(i),
                       in.begin() + static_cast<std::ptrdiff_t>(i + n));
            i += n;
        } else {
            if (i + 2 > in.size()) throw std::runtime_error("muse15_mme_templates: truncated LZSS match");
            const size_t len = size_t(c & 0x7fu) + 3;
            const size_t off = size_t(in[i]) | (size_t(in[i + 1]) << 8);
            i += 2;
            if (off == 0 || off > out.size()) throw std::runtime_error("muse15_mme_templates: bad LZSS match offset");
            const size_t start = out.size() - off;
            out.reserve(out.size() + len);
            for (size_t k = 0; k < len; ++k) out.push_back(out[start + k]);
        }
    }
    return out;
}

std::vector<uint8_t> lzss_compress(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    const size_t n = data.size();
    std::unordered_map<uint32_t, std::vector<uint32_t>> head;
    auto key_at = [&](size_t i) -> uint32_t {
        return uint32_t(data[i]) | (uint32_t(data[i + 1]) << 8) | (uint32_t(data[i + 2]) << 16);
    };
    std::vector<uint8_t> lit;
    auto flush_lit = [&]() {
        size_t pos = 0;
        while (pos < lit.size()) {
            const size_t chunk = std::min<size_t>(128, lit.size() - pos);
            out.push_back(uint8_t(chunk - 1));
            out.insert(out.end(), lit.begin() + static_cast<std::ptrdiff_t>(pos),
                       lit.begin() + static_cast<std::ptrdiff_t>(pos + chunk));
            pos += chunk;
        }
        lit.clear();
    };
    size_t i = 0;
    while (i < n) {
        size_t best_len = 0, best_off = 0;
        if (i + 3 <= n) {
            const uint32_t key = key_at(i);
            const auto it = head.find(key);
            if (it != head.end()) {
                const auto& v = it->second;
                const size_t start = v.size() > 64 ? v.size() - 64 : 0;
                for (size_t k = v.size(); k > start; --k) {
                    const size_t j = v[k - 1];
                    if (i - j > 32768) continue;
                    size_t l = 0;
                    while (l < 130 && i + l < n && data[j + l] == data[i + l]) ++l;
                    if (l > best_len) {
                        best_len = l;
                        best_off = i - j;
                        if (l == 130) break;
                    }
                }
            }
        }
        if (best_len >= 3) {
            flush_lit();
            out.push_back(uint8_t(0x80u | uint8_t(best_len - 3)));
            out.push_back(uint8_t(best_off & 0xffu));
            out.push_back(uint8_t((best_off >> 8) & 0xffu));
            for (size_t k = i; k < i + best_len && k + 3 <= n; ++k) head[key_at(k)].push_back(uint32_t(k));
            i += best_len;
        } else {
            lit.push_back(data[i]);
            if (i + 3 <= n) head[key_at(i)].push_back(uint32_t(i));
            ++i;
            if (lit.size() >= 128) flush_lit();
        }
    }
    flush_lit();
    return out;
}

std::vector<uint8_t> decode_stream(const char* s, size_t n) {
    const std::vector<uint8_t> packed = b64_decode(s, n);
    return lzss_decode(packed);
}

void require_size(const std::vector<uint8_t>& v, size_t expected, const char* what) {
    if (v.size() != expected)
        throw std::runtime_error(std::string("muse15_mme_templates: corrupt ") + what + " size " +
                                 std::to_string(v.size()) + " (expected " + std::to_string(expected) + ")");
}

BundleData load_bundle() {
    BundleData b;
    b.num_templates = bundle_ns::kNumTemplates;
    b.num_pairs = bundle_ns::kNumPairs;
    b.num_patterns = bundle_ns::kNumPatterns;
    b.num_entries = bundle_ns::kNumEntries;
    b.num_descs = bundle_ns::kNumDescs;

    const std::vector<uint8_t> pair_idx = decode_stream(bundle_ns::kPairIdx, sizeof(bundle_ns::kPairIdx) - 1);
    const std::vector<uint8_t> pair_val0 = decode_stream(bundle_ns::kPairVal0, sizeof(bundle_ns::kPairVal0) - 1);
    const std::vector<uint8_t> pair_val1 = decode_stream(bundle_ns::kPairVal1, sizeof(bundle_ns::kPairVal1) - 1);
    const std::vector<uint8_t> pair_val2 = decode_stream(bundle_ns::kPairVal2, sizeof(bundle_ns::kPairVal2) - 1);
    const std::vector<uint8_t> pair_val3 = decode_stream(bundle_ns::kPairVal3, sizeof(bundle_ns::kPairVal3) - 1);
    require_size(pair_idx, b.num_pairs, "pair index stream");
    require_size(pair_val0, b.num_pairs, "pair value0 stream");
    require_size(pair_val1, b.num_pairs, "pair value1 stream");
    require_size(pair_val2, b.num_pairs, "pair value2 stream");
    require_size(pair_val3, b.num_pairs, "pair value3 stream");
    b.pairs.resize(b.num_pairs);
    for (uint32_t i = 0; i < b.num_pairs; ++i) {
        b.pairs[i].idx = pair_idx[i];
        b.pairs[i].val = uint32_t(pair_val0[i]) | (uint32_t(pair_val1[i]) << 8) |
                         (uint32_t(pair_val2[i]) << 16) | (uint32_t(pair_val3[i]) << 24);
        if (b.pairs[i].idx >= 182) throw std::runtime_error("muse15_mme_templates: sparse word index out of range");
    }

    const std::vector<uint8_t> pat_len_lo = decode_stream(bundle_ns::kPatLenLo, sizeof(bundle_ns::kPatLenLo) - 1);
    const std::vector<uint8_t> pat_len_hi = decode_stream(bundle_ns::kPatLenHi, sizeof(bundle_ns::kPatLenHi) - 1);
    require_size(pat_len_lo, b.num_patterns, "pattern delta length lo stream");
    require_size(pat_len_hi, b.num_patterns, "pattern delta length hi stream");
    std::vector<uint32_t> delta_off(size_t(b.num_patterns) + 1, 0);
    for (uint32_t i = 0; i < b.num_patterns; ++i) {
        const uint32_t len = uint32_t(pat_len_lo[i]) | (uint32_t(pat_len_hi[i]) << 8);
        delta_off[i + 1] = delta_off[i] + len;
    }
    if (delta_off.back() != b.num_entries)
        throw std::runtime_error("muse15_mme_templates: corrupt sparse pattern delta entry count");

    const std::vector<uint8_t> ent_lo = decode_stream(bundle_ns::kEntLo, sizeof(bundle_ns::kEntLo) - 1);
    const std::vector<uint8_t> ent_hi = decode_stream(bundle_ns::kEntHi, sizeof(bundle_ns::kEntHi) - 1);
    require_size(ent_lo, b.num_entries, "pattern delta op lo stream");
    require_size(ent_hi, b.num_entries, "pattern delta op hi stream");
    std::vector<uint16_t> delta_ops(b.num_entries);
    for (uint32_t i = 0; i < b.num_entries; ++i) {
        const uint16_t op = uint16_t(uint16_t(ent_lo[i]) | (uint16_t(ent_hi[i]) << 8));
        if ((op & 0x7fffu) >= b.num_pairs)
            throw std::runtime_error("muse15_mme_templates: sparse pair id out of range");
        delta_ops[i] = op;
    }

    // Expand pattern deltas (bit 15 = delete, lower 15 bits = pair id) into full sorted assignment lists.
    std::array<uint16_t, 182> cur_pid;
    cur_pid.fill(0xffffu);
    b.entries.clear();
    b.pat_off.assign(size_t(b.num_patterns) + 1, 0);
    for (uint32_t pi = 0; pi < b.num_patterns; ++pi) {
        for (uint32_t e = delta_off[pi]; e < delta_off[pi + 1]; ++e) {
            const uint16_t op = delta_ops[e];
            const uint16_t pid = uint16_t(op & 0x7fffu);
            const uint8_t idx = b.pairs[pid].idx;
            if (op & 0x8000u) cur_pid[idx] = 0xffffu;
            else cur_pid[idx] = pid;
        }
        for (uint8_t idx = 0; idx < 182; ++idx) {
            if (cur_pid[idx] != 0xffffu) b.entries.push_back(cur_pid[idx]);
        }
        b.pat_off[pi + 1] = uint32_t(b.entries.size());
    }

    if (b.num_templates > 0) {
        const std::vector<uint8_t> name_bytes = decode_stream(bundle_ns::kNames, sizeof(bundle_ns::kNames) - 1);
        std::string cur;
        for (uint8_t c : name_bytes) {
            if (c == uint8_t('\n')) {
                b.names.push_back(cur);
                cur.clear();
            } else {
                cur.push_back(char(c));
            }
        }
        b.names.push_back(cur);
        if (b.names.size() != size_t(b.num_templates))
            throw std::runtime_error("muse15_mme_templates: corrupt template name count");
        b.index.reserve(b.names.size() * 2);
        for (uint32_t i = 0; i < b.num_templates; ++i) {
            if (!b.index.emplace(b.names[i], i).second)
                throw std::runtime_error("muse15_mme_templates: duplicate template name " + b.names[i]);
        }
    }

    const std::vector<uint8_t> count_lo = decode_stream(bundle_ns::kCountLo, sizeof(bundle_ns::kCountLo) - 1);
    const std::vector<uint8_t> count_hi = decode_stream(bundle_ns::kCountHi, sizeof(bundle_ns::kCountHi) - 1);
    require_size(count_lo, b.num_templates, "template descriptor count lo stream");
    require_size(count_hi, b.num_templates, "template descriptor count hi stream");
    b.counts.resize(b.num_templates);
    b.seq_off.assign(size_t(b.num_templates) + 1, 0);
    for (uint32_t i = 0; i < b.num_templates; ++i) {
        const uint32_t nd = uint32_t(count_lo[i]) | (uint32_t(count_hi[i]) << 8);
        if (nd == 0 || (nd & 1u) != 0)
            throw std::runtime_error("muse15_mme_templates: corrupt template descriptor count");
        b.counts[i] = nd;
        b.seq_off[i + 1] = b.seq_off[i] + nd;
    }
    if (b.seq_off.back() != b.num_descs)
        throw std::runtime_error("muse15_mme_templates: template descriptor total mismatch");

    const std::vector<uint8_t> seq_lo = decode_stream(bundle_ns::kSeqLo, sizeof(bundle_ns::kSeqLo) - 1);
    const std::vector<uint8_t> seq_hi = decode_stream(bundle_ns::kSeqHi, sizeof(bundle_ns::kSeqHi) - 1);
    require_size(seq_lo, b.num_descs, "descriptor pattern sequence lo stream");
    require_size(seq_hi, b.num_descs, "descriptor pattern sequence hi stream");
    b.seq.resize(b.num_descs);
    for (uint32_t i = 0; i < b.num_descs; ++i) {
        b.seq[i] = uint16_t(uint16_t(seq_lo[i]) | (uint16_t(seq_hi[i]) << 8));
        if (b.seq[i] >= b.num_patterns)
            throw std::runtime_error("muse15_mme_templates: descriptor pattern id out of range");
    }
    return b;
}

const BundleData& bundle() {
    static const BundleData data = load_bundle();
    return data;
}

bool has_txt_files(const std::filesystem::path& dir) {
    // Must mirror MmeTemplate::load_dir's exact descriptor filename pattern, otherwise an
    // unrelated .txt file in an override directory would select load_dir() and then throw.
    static const std::regex fn_re(R"(act_(\d+)_mme_descriptor_dump_(\d+)\.txt$)");
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return false;
    std::filesystem::directory_iterator it(dir, ec);
    if (ec) return false;
    for (const auto& entry : it) {
        std::error_code e2;
        if (!entry.is_regular_file(e2) || e2) continue;
        const std::string name = entry.path().filename().string();
        if (std::regex_search(name, fn_re)) return true;
    }
    return false;
}

MmeTemplate decode_template(const BundleData& b, uint32_t idx) {
    const uint32_t nd = b.counts.at(idx);
    MmeTemplate t;
    std::array<uint32_t, 182> words{};
    uint32_t pos = b.seq_off.at(idx);
    for (uint32_t di = 0; di < nd; ++di) {
        const uint16_t pid = b.seq.at(pos++);
        if (pid >= b.num_patterns) throw std::runtime_error("muse15_mme_templates: corrupt pattern id");
        for (uint32_t e = b.pat_off[pid]; e < b.pat_off[pid + 1]; ++e) {
            const SparseWord& sw = b.pairs[b.entries[e]];
            words[sw.idx] = sw.val;
        }
        MmeDesc d;
        d.act = di / 2;
        d.engine = di % 2;
        d.words = words;
        if (d.signals()) ++t.signal_count;
        t.engine_mask |= (1u << d.engine);
        t.descs.push_back(d);
    }
    if (t.descs.empty()) throw std::runtime_error("muse15_mme_templates: empty template");
    return t;
}

bool verify_stream_roundtrip(const char* name, const char* data, size_t n, size_t expected_size, std::string& err) {
    try {
        const std::vector<uint8_t> raw = decode_stream(data, n);
        if (expected_size != size_t(-1) && raw.size() != expected_size) {
            err = std::string("stream ") + name + " decoded size " + std::to_string(raw.size()) +
                  " expected " + std::to_string(expected_size);
            return false;
        }
        const std::vector<uint8_t> recompressed = lzss_compress(raw);
        const std::vector<uint8_t> recovered = lzss_decode(recompressed);
        if (recovered != raw) {
            err = std::string("stream ") + name + " LZSS round-trip mismatch";
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("stream ") + name + ": " + e.what();
        return false;
    }
    return true;
}

}  // namespace

bool muse15_has_embedded_mme(const std::string& name) {
    const BundleData& b = bundle();
    return b.index.find(name) != b.index.end();
}

bool muse15_has_mme_template(const std::string& name, const std::string& override_dir) {
    if (!override_dir.empty() && has_txt_files(std::filesystem::path(override_dir) / name)) return true;
    return muse15_has_embedded_mme(name);
}

MmeTemplate muse15_load_mme_template(const std::string& name, const std::string& override_dir) {
    if (!override_dir.empty()) {
        const std::filesystem::path dir = std::filesystem::path(override_dir) / name;
        if (has_txt_files(dir)) return MmeTemplate::load_dir(dir.string());
    }
    const BundleData& b = bundle();
    const auto it = b.index.find(name);
    if (it == b.index.end()) throw std::runtime_error("muse15_mme_templates: unknown template '" + name + "'");
    return decode_template(b, it->second);
}

std::vector<std::string> muse15_embedded_mme_names() { return bundle().names; }

size_t muse15_embedded_mme_count() { return bundle().names.size(); }

bool muse15_verify_embedded_mme_bundle(std::string* error) {
    std::string err;
    struct StreamCheck {
        const char* name;
        const char* data;
        size_t size;
        size_t expected;
    };
    const StreamCheck checks[] = {
        {"pair_idx", bundle_ns::kPairIdx, sizeof(bundle_ns::kPairIdx) - 1, bundle_ns::kNumPairs},
        {"pair_val0", bundle_ns::kPairVal0, sizeof(bundle_ns::kPairVal0) - 1, bundle_ns::kNumPairs},
        {"pair_val1", bundle_ns::kPairVal1, sizeof(bundle_ns::kPairVal1) - 1, bundle_ns::kNumPairs},
        {"pair_val2", bundle_ns::kPairVal2, sizeof(bundle_ns::kPairVal2) - 1, bundle_ns::kNumPairs},
        {"pair_val3", bundle_ns::kPairVal3, sizeof(bundle_ns::kPairVal3) - 1, bundle_ns::kNumPairs},
        {"pat_len_lo", bundle_ns::kPatLenLo, sizeof(bundle_ns::kPatLenLo) - 1, bundle_ns::kNumPatterns},
        {"pat_len_hi", bundle_ns::kPatLenHi, sizeof(bundle_ns::kPatLenHi) - 1, bundle_ns::kNumPatterns},
        {"ent_lo", bundle_ns::kEntLo, sizeof(bundle_ns::kEntLo) - 1, bundle_ns::kNumEntries},
        {"ent_hi", bundle_ns::kEntHi, sizeof(bundle_ns::kEntHi) - 1, bundle_ns::kNumEntries},
        {"names", bundle_ns::kNames, sizeof(bundle_ns::kNames) - 1, size_t(-1)},
        {"count_lo", bundle_ns::kCountLo, sizeof(bundle_ns::kCountLo) - 1, bundle_ns::kNumTemplates},
        {"count_hi", bundle_ns::kCountHi, sizeof(bundle_ns::kCountHi) - 1, bundle_ns::kNumTemplates},
        {"seq_lo", bundle_ns::kSeqLo, sizeof(bundle_ns::kSeqLo) - 1, bundle_ns::kNumDescs},
        {"seq_hi", bundle_ns::kSeqHi, sizeof(bundle_ns::kSeqHi) - 1, bundle_ns::kNumDescs},
    };
    for (const auto& c : checks) {
        if (!verify_stream_roundtrip(c.name, c.data, c.size, c.expected, err)) {
            if (error) *error = err;
            return false;
        }
    }
    try {
        const BundleData& b = bundle();
        for (uint32_t i = 0; i < b.num_templates; ++i) {
            const MmeTemplate t = decode_template(b, i);
            if (t.descs.empty() || t.engine_mask == 0) {
                if (error) *error = "empty template " + b.names[i];
                return false;
            }
        }
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
    if (error) error->clear();
    return true;
}

}  // namespace g2e
