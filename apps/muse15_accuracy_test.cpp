// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B golden parity & precision diagnostics harness.
//
// Evaluates the active Muse15 precision configuration against:
//   - tests/muse_golden/text_bf16_golden.npz   (logits/top-k + 5 DFlash2 taps)
//   - tests/muse_golden/dflash2_golden.npz     (DFlash2 candidate/top1 agreement)
//
// CLI:
//   muse15_accuracy_test --target packs/muse15-30b-fp8.g2w
//       [--draft packs/muse15-30b-dflash2-fp8.g2w]
//       [--text-golden tests/muse_golden/text_bf16_golden.npz]
//       [--df2-golden tests/muse_golden/dflash2_golden.npz]
//       [--one-based-taps 0|1|both|auto] [--probe-taps]
//       [--min-top1 N] [--strict-top1]
//       [--bf16-lm] [--diag-vf8] [--diag-only] [--json-out path]
//
// Precision is selected with the same environment variables as the server:
//   G2E_M15_FP8_KV=0|1   G2E_M15_BF16_LM=0|1   G2E_M15_PREFILL_SWIGLU_EXACT=0|1
//   G2E_M15_DF2_ONE_BASED=0|1   G2E_TPC_OBJ_DIR=path
//
// Exit status is fail-closed: any non-finite logit/metric or a top1_match below
// --min-top1 (default 6 with --strict-top1, else 0) yields a non-zero exit code.
#include "g2e/muse15.hpp"
#include "g2e/muse15_dflash2.hpp"
#include "g2e/numeric.hpp"
#include "g2e/runtime.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__has_include)
#  if __has_include(<zlib.h>)
#    include <zlib.h>
#    define G2E_M15_ACC_HAVE_ZLIB 1
#  endif
#endif

using namespace g2e;
using json = nlohmann::json;

namespace {

// ---------------------------------------------------------------------------------------------------------
// Minimal read-only .npz (ZIP stored/deflated) + .npy reader
// ---------------------------------------------------------------------------------------------------------

struct Npy {
    char kind = 0;  // 'f' (float32/float16), 'i' (int32), 'b' (bfloat16 byte-order marker)
    int width = 0;  // 2 or 4
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;
};

uint16_t rd16(const std::vector<uint8_t>& b, size_t o) {
    if (o + 2 > b.size()) throw std::runtime_error("npz: truncated u16");
    return uint16_t(b[o]) | (uint16_t(b[o + 1]) << 8);
}

uint32_t rd32(const std::vector<uint8_t>& b, size_t o) {
    if (o + 4 > b.size()) throw std::runtime_error("npz: truncated u32");
    return uint32_t(b[o]) | (uint32_t(b[o + 1]) << 8) | (uint32_t(b[o + 2]) << 16) |
           (uint32_t(b[o + 3]) << 24);
}

std::vector<uint8_t> inflate_raw_entry(const uint8_t* src, size_t n, uint64_t expected_size,
                                       const std::string& name) {
#ifdef G2E_M15_ACC_HAVE_ZLIB
    if (n > 0x7fffffffu || expected_size > 0x7fffffffu)
        throw std::runtime_error("npz: entry too large for single-shot zlib: " + name);
    std::vector<uint8_t> out(static_cast<size_t>(expected_size));
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK)
        throw std::runtime_error("npz: inflateInit2 failed for " + name);
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
    zs.avail_in = static_cast<uInt>(n);
    zs.next_out = reinterpret_cast<Bytef*>(out.data());
    zs.avail_out = static_cast<uInt>(out.size());
    int ret = Z_OK;
    // Deflated npz members are one raw deflate stream. Loop to finish even if output fills exactly.
    uint8_t tail[1];
    bool used_tail = false;
    for (;;) {
        ret = inflate(&zs, Z_FINISH);
        if (ret == Z_STREAM_END) break;
        if (ret == Z_OK) {
            if (zs.avail_out == 0) {
                used_tail = true;
                zs.next_out = tail;
                zs.avail_out = 1;
                ret = inflate(&zs, Z_FINISH);
                if (ret != Z_STREAM_END)
                    throw std::runtime_error("npz: deflated entry larger than declared size: " + name);
                break;
            }
            continue;
        }
        inflateEnd(&zs);
        throw std::runtime_error("npz: inflate failed (" + std::to_string(ret) + ") for " + name);
    }
    const size_t produced = static_cast<size_t>(zs.total_out) - (used_tail ? 1u : 0u);
    inflateEnd(&zs);
    if (produced != out.size())
        throw std::runtime_error("npz: deflated size mismatch for " + name + ": got " +
                                 std::to_string(produced) + " expected " + std::to_string(out.size()));
    return out;
#else
    (void)src;
    (void)n;
    (void)expected_size;
    throw std::runtime_error("npz: entry '" + name + "' is deflated but this binary was built without zlib");
#endif
}

Npy parse_npy(const std::vector<uint8_t>& z, const std::string& name) {
    if (z.size() < 10 || std::memcmp(z.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("npy: bad magic in " + name);
    const int major = z[6];
    size_t hlen = 0, hstart = 0;
    if (major == 1) {
        hlen = rd16(z, 8);
        hstart = 10;
    } else {
        hlen = rd32(z, 8);
        hstart = 12;
    }
    if (hstart + hlen > z.size()) throw std::runtime_error("npy: bad header length in " + name);
    const std::string h(reinterpret_cast<const char*>(z.data() + hstart), hlen);
    auto field = [&](const char* key) -> std::string {
        const auto p = h.find(key);
        if (p == std::string::npos) throw std::runtime_error(std::string("npy: missing ") + key + " in " + name);
        const auto colon = h.find(':', p);
        if (colon == std::string::npos) throw std::runtime_error("npy: bad header in " + name);
        return h.substr(colon + 1);
    };
    const std::string d = field("'descr'");
    const auto q0 = d.find('\'');
    const auto q1 = d.find('\'', q0 == std::string::npos ? std::string::npos : q0 + 1);
    if (q0 == std::string::npos || q1 == std::string::npos)
        throw std::runtime_error("npy: bad descr in " + name);
    const std::string descr = d.substr(q0 + 1, q1 - q0 - 1);
    Npy a;
    if (descr == "<f4" || descr == "|f4") { a.kind = 'f'; a.width = 4; }
    else if (descr == "<i4" || descr == "|i4") { a.kind = 'i'; a.width = 4; }
    else if (descr == "<f2" || descr == "|f2") { a.kind = 'f'; a.width = 2; }
    else if (descr == "<V2" || descr == "|V2") {
        a.kind = 'b'; a.width = 2;
    }
    else throw std::runtime_error("npy: unsupported descr '" + descr + "' in " + name);
    const std::string s = field("'shape'");
    const auto p0 = s.find('(');
    const auto p1 = s.find(')');
    if (p0 == std::string::npos || p1 == std::string::npos || p1 < p0)
        throw std::runtime_error("npy: bad shape in " + name);
    size_t i = p0 + 1;
    while (i < p1) {
        while (i < p1 && (s[i] == ' ' || s[i] == ',')) ++i;
        if (i >= p1) break;
        uint64_t v = 0;
        bool any = false;
        while (i < p1 && s[i] >= '0' && s[i] <= '9') { v = v * 10 + uint64_t(s[i] - '0'); ++i; any = true; }
        if (!any) throw std::runtime_error("npy: bad shape integer in " + name);
        a.shape.push_back(int64_t(v));
    }
    const size_t data_off = hstart + hlen;
    if (data_off > z.size()) throw std::runtime_error("npy: truncated header/data in " + name);
    a.raw.assign(z.begin() + std::ptrdiff_t(data_off), z.end());
    uint64_t count = 1;
    for (auto d0 : a.shape) count *= uint64_t(d0);
    if (a.raw.size() != count * uint64_t(a.width))
        throw std::runtime_error("npy: data size mismatch in " + name + ": got " + std::to_string(a.raw.size()) +
                                 " expected " + std::to_string(count * uint64_t(a.width)));
    return a;
}

std::map<std::string, Npy> load_npz(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open npz: " + path);
    const auto end = f.tellg();
    if (end <= 0) throw std::runtime_error("empty npz: " + path);
    const size_t sz = size_t(end);
    std::vector<uint8_t> buf(sz);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), std::streamsize(sz));
    if (!f) throw std::runtime_error("read failed: " + path);
    const size_t min_eocd = 22;
    if (buf.size() < min_eocd) throw std::runtime_error("zip: too small: " + path);
    size_t eocd = SIZE_MAX;
    const size_t scan0 = buf.size() > 65557 ? buf.size() - 65557 : 0;
    for (size_t p = buf.size() - min_eocd + 1; p-- > scan0;) {
        if (rd32(buf, p) == 0x06054b50u) { eocd = p; break; }
    }
    if (eocd == SIZE_MAX) throw std::runtime_error("zip: EOCD not found: " + path);
    const uint16_t nent = rd16(buf, eocd + 10);
    const uint32_t cd_off = rd32(buf, eocd + 16);
    std::map<std::string, Npy> out;
    size_t p = cd_off;
    for (uint16_t e = 0; e < nent; ++e) {
        if (rd32(buf, p) != 0x02014b50u) throw std::runtime_error("zip: bad central header in " + path);
        const uint16_t method = rd16(buf, p + 10);
        const uint32_t csize = rd32(buf, p + 20);
        const uint32_t usize = rd32(buf, p + 24);
        const uint16_t nlen = rd16(buf, p + 28);
        const uint16_t elen = rd16(buf, p + 30);
        const uint16_t clen = rd16(buf, p + 32);
        const uint32_t loff = rd32(buf, p + 42);
        if (p + 46 + nlen > buf.size()) throw std::runtime_error("zip: bad name in " + path);
        const std::string name(reinterpret_cast<const char*>(buf.data() + p + 46), nlen);
        p += 46 + nlen + elen + clen;
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) continue;
        if (size_t(loff) + 30 > buf.size() || rd32(buf, loff) != 0x04034b50u)
            throw std::runtime_error("zip: bad local header for " + name);
        const uint16_t lnlen = rd16(buf, loff + 26);
        const uint16_t lelen = rd16(buf, loff + 28);
        const size_t data_off = size_t(loff) + 30 + lnlen + lelen;
        if (data_off + csize > buf.size()) throw std::runtime_error("zip: bad data range for " + name);
        std::vector<uint8_t> member;
        if (method == 0) {
            if (csize != usize)
                throw std::runtime_error("zip: stored entry size mismatch for " + name);
            member.assign(buf.begin() + std::ptrdiff_t(data_off),
                          buf.begin() + std::ptrdiff_t(data_off + csize));
        } else if (method == 8) {
            member = inflate_raw_entry(buf.data() + data_off, csize, usize, name);
        } else {
            throw std::runtime_error("zip: unsupported compression method " + std::to_string(method) +
                                     " for " + name);
        }
        out.emplace(name.substr(0, name.size() - 4), parse_npy(member, name));
    }
    return out;
}

template <class T>
void validate_npy_dtype(const Npy& a, const std::string& name) {
    bool ok = false;
    const char* want = "unsupported";
    if constexpr (std::is_same_v<T, float>) {
        ok = (a.kind == 'f' && a.width == 4);
        want = "float32 (<f4)";
    } else if constexpr (std::is_same_v<T, int32_t>) {
        ok = (a.kind == 'i' && a.width == 4);
        want = "int32 (<i4)";
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        ok = ((a.kind == 'f' || a.kind == 'b') && a.width == 2);
        want = "float16/bfloat16 (<f2/|V2)";
    } else {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t> ||
                          std::is_same_v<T, uint16_t>,
                      "as_vec<T>: unsupported requested type");
    }
    if (!ok) {
        throw std::runtime_error("golden array dtype mismatch for " + name + ": expected " + want +
                                 " got kind='" + std::string(1, a.kind) + "' width=" +
                                 std::to_string(a.width));
    }
}

template <class T>
std::vector<T> as_vec(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing array: " + name);
    const auto& a = it->second;
    validate_npy_dtype<T>(a, name);
    if (a.raw.size() % sizeof(T) != 0)
        throw std::runtime_error("golden array bad byte size: " + name);
    std::vector<T> v(a.raw.size() / sizeof(T));
    if (!v.empty()) std::memcpy(v.data(), a.raw.data(), a.raw.size());
    return v;
}

// ---------------------------------------------------------------------------------------------------------
// Golden containers and metrics
// ---------------------------------------------------------------------------------------------------------

struct TextGolden {
    std::vector<int32_t> input_ids;
    std::vector<float> embed_normed, layer0_out, layer3_out, layer51_out, final_norm_out;
    std::vector<float> last_logits;
    std::vector<int32_t> all_top64_idx;
    std::vector<float> all_top64_val;
    std::vector<float> tap[5];
    std::vector<std::string> tap_names = {"tap_1", "tap_13", "tap_25", "tap_37", "tap_49"};
    std::vector<int> engine_layers = {0, 12, 24, 36, 48};
    size_t T = 0, H = 0, V = 0;
};

struct Df2Golden {
    int32_t anchor_id = 0;
    int32_t pos0 = 0;
    std::vector<int32_t> blk_ids;
    std::vector<float> ctx_h, layer0_out, final_norm_out;
    std::vector<int32_t> cand_ids;
    std::vector<float> unary_soft, edge_scores;
    std::vector<int32_t> draft_tokens;
};

TextGolden load_text_golden(const std::string& path) {
    auto z = load_npz(path);
    TextGolden g;
    const auto it_h = z.find("layer0_out");
    if (it_h == z.end()) throw std::runtime_error("text golden missing layer0_out");
    if (it_h->second.shape.size() != 2)
        throw std::runtime_error("text golden layer0_out must be 2-D");
    g.T = size_t(it_h->second.shape[0]);
    g.H = size_t(it_h->second.shape[1]);
    g.input_ids = as_vec<int32_t>(z, "input_ids");
    g.embed_normed = as_vec<float>(z, "embed_normed");
    g.layer0_out = as_vec<float>(z, "layer0_out");
    g.layer3_out = as_vec<float>(z, "layer3_out");
    g.layer51_out = as_vec<float>(z, "layer51_out");
    g.final_norm_out = as_vec<float>(z, "final_norm_out");
    g.last_logits = as_vec<float>(z, "last_logits");
    g.all_top64_idx = as_vec<int32_t>(z, "all_top64_idx");
    g.all_top64_val = as_vec<float>(z, "all_top64_val");
    for (int k = 0; k < 5; ++k) g.tap[k] = as_vec<float>(z, g.tap_names[size_t(k)]);
    g.V = g.last_logits.size();
    if (g.input_ids.size() != g.T)
        throw std::runtime_error("text golden input_ids length != T");
    if (g.tap[0].size() != g.T * g.H)
        throw std::runtime_error("text golden tap_1 shape mismatch");
    if (g.all_top64_idx.size() != g.T * 64 || g.all_top64_val.size() != g.T * 64)
        throw std::runtime_error("text golden all_top64 shape mismatch");
    return g;
}

Df2Golden load_df2_golden(const std::string& path) {
    auto z = load_npz(path);
    Df2Golden g;
    auto scalar_i32 = [&](const char* name) -> int32_t {
        auto v = as_vec<int32_t>(z, name);
        if (v.size() != 1) throw std::runtime_error(std::string("df2 golden ") + name + " must be scalar");
        return v[0];
    };
    g.anchor_id = scalar_i32("anchor_id");
    g.pos0 = scalar_i32("pos0");
    g.blk_ids = as_vec<int32_t>(z, "blk_ids");
    g.ctx_h = as_vec<float>(z, "ctx_h");
    g.layer0_out = as_vec<float>(z, "layer0_out");
    g.final_norm_out = as_vec<float>(z, "final_norm_out");
    g.cand_ids = as_vec<int32_t>(z, "cand_ids");
    g.unary_soft = as_vec<float>(z, "unary_soft");
    g.edge_scores = as_vec<float>(z, "edge_scores");
    g.draft_tokens = as_vec<int32_t>(z, "draft_tokens");
    if (g.blk_ids.size() != 16 || g.cand_ids.size() != 15 * 16 || g.unary_soft.size() != 15 * 16 ||
        g.edge_scores.size() != 15 * 16 || g.draft_tokens.size() != 15)
        throw std::runtime_error("df2 golden tensor size mismatch");
    return g;
}

struct Metrics {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double cosine_sim = 0.0;
    bool finite = true;
    size_t count = 0;
};

Metrics compare_vectors(const float* ref, const float* got, size_t n) {
    Metrics m;
    m.count = n;
    if (n == 0) { m.cosine_sim = 1.0; return m; }
    double dot = 0.0, nr = 0.0, ng = 0.0, d2 = 0.0, md = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], p = got[i];
        if (!std::isfinite(r) || !std::isfinite(p)) m.finite = false;
        dot += r * p;
        nr += r * r;
        ng += p * p;
        const double d = p - r;
        d2 += d * d;
        md = std::max(md, std::fabs(d));
    }
    m.rel_l2 = std::sqrt(d2) / std::max(std::sqrt(nr), 1e-12);
    m.max_abs = md;
    if (nr <= 0.0 || ng <= 0.0) m.cosine_sim = (nr <= 0.0 && ng <= 0.0) ? 1.0 : 0.0;
    else m.cosine_sim = dot / (std::sqrt(nr) * std::sqrt(ng));
    return m;
}

Metrics compare_vectors(const std::vector<float>& ref, const std::vector<float>& got) {
    if (ref.size() != got.size())
        throw std::runtime_error("compare size mismatch: " + std::to_string(ref.size()) + " vs " +
                                 std::to_string(got.size()));
    return compare_vectors(ref.data(), got.data(), ref.size());
}

json maybe_num(double v) {
    if (std::isfinite(v)) return json(v);
    return json(nullptr);
}

bool metrics_finite(const Metrics& m) {
    return m.finite && std::isfinite(m.rel_l2) && std::isfinite(m.max_abs) &&
           std::isfinite(m.cosine_sim);
}

json metrics_json(const Metrics& m) {
    json j;
    j["rel_l2"] = maybe_num(m.rel_l2);
    j["max_abs"] = maybe_num(m.max_abs);
    j["cosine_sim"] = maybe_num(m.cosine_sim);
    j["finite"] = m.finite;
    j["metrics_finite"] = metrics_finite(m);
    j["count"] = m.count;
    return j;
}

int32_t argmax_f32(const float* p, size_t n) {
    if (n == 0) return -1;
    return int32_t(std::max_element(p, p + n) - p);
}

std::vector<int32_t> topk_ids(const float* p, size_t n, size_t k) {
    if (n == 0 || k == 0) return {};
    const size_t kk = std::min(k, n);
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), int32_t(0));
    std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(kk), idx.end(),
                      [&](int32_t a, int32_t b) {
                          const float va = p[size_t(a)], vb = p[size_t(b)];
                          if (va != vb) return va > vb;
                          return a < b;
                      });
    idx.resize(kk);
    return idx;
}

bool topk_set_equal(std::vector<int32_t> a, std::vector<int32_t> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

size_t topk_overlap(std::vector<int32_t> a, std::vector<int32_t> b) {
    size_t hit = 0;
    for (int32_t x : a) {
        if (std::find(b.begin(), b.end(), x) != b.end()) ++hit;
    }
    return hit;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

bool env_flag(const char* k, bool def) {
    const char* s = std::getenv(k);
    if (!s || !*s) return def;
    return std::atoi(s) != 0;
}

std::string resolve_tpc_obj_dir() {
    if (const char* td = std::getenv("G2E_TPC_OBJ_DIR"); td && *td) return td;
#ifdef G2E_TPC_OBJ_DIR
    if (*G2E_TPC_OBJ_DIR) return std::string(G2E_TPC_OBJ_DIR);
#endif
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) {
        const auto cand = exe.parent_path() / "tpc" / "flashinfer_gaudi";
        if (std::filesystem::exists(cand)) return cand.string();
    }
    return {};
}

DirectTpcTensor make_tpc_tensor(uint64_t addr, DType dtype, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dtype;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (uint32_t s : sizes) t.sizes[i++] = s;
    for (; i < 5u; ++i) t.sizes[i] = 1u;
    return t;
}

size_t round_tb_size(size_t T) {
    for (size_t b : {size_t(1), size_t(4), size_t(8), size_t(16), size_t(32), size_t(64),
                     size_t(128), size_t(256), size_t(512), size_t(1024), size_t(2048)}) {
        if (T <= b) return b;
    }
    return 2048;
}

// ---------------------------------------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------------------------------------

json inspect_v_cache(Muse15& m, const TextGolden& golden, size_t valid_rows) {
    json j;
    j["mode"] = m.direct().fp8_kv() ? "fp8_v_cache_saturation" : "bf16_v_cache_counterfactual";
    j["static_v_f8_scale"] = 4.0;
    j["static_v_f8_clip_value"] = 240.0;
    j["static_v_f8_input_clip_threshold"] = 60.0;
    j["valid_rows"] = valid_rows;
    j["fp8_kv_active"] = m.direct().fp8_kv();
    const uint32_t L = m.config().layers;
    const uint32_t kvh = m.config().kv_heads;
    const uint32_t D = m.config().head_dim;
    const uint32_t gc = m.active_global_cap();
    const auto vaddrs = m.active_v_addrs();
    const uint64_t elem_bytes = m.direct().kv_elem_bytes();
    auto& rt = m.direct().runtime();
    uint64_t checked = 0, saturated = 0, abs_gt60 = 0, nan_codes = 0, cache_bytes_dl = 0;
    double max_abs = 0.0;
    std::vector<uint8_t> buf;
    for (uint32_t layer = 0; layer < L; ++layer) {
        const uint32_t cap = m.config().is_sliding[layer] ? Muse15Direct::kLocalRingCap : gc;
        const uint64_t bytes = uint64_t(kvh) * uint64_t(cap) * uint64_t(D) * elem_bytes;
        if (buf.size() < bytes) buf.resize(size_t(bytes));
        rt.pdma_d2h_sync(vaddrs[layer], buf.data(), size_t(bytes));
        cache_bytes_dl += bytes;
        for (uint32_t kh = 0; kh < kvh; ++kh) {
            for (size_t p = 0; p < valid_rows; ++p) {
                for (uint32_t d = 0; d < D; ++d) {
                    const size_t idx = size_t(d) + size_t(D) * (p + size_t(cap) * size_t(kh));
                    if (elem_bytes == 1) {
                        const uint8_t code = buf[idx];
                        if (code == 0x7fu || code == 0xffu) ++nan_codes;
                        if (code == 0x77u || code == 0xf7u) ++saturated;
                    } else {
                        uint16_t h = 0;
                        std::memcpy(&h, buf.data() + idx * 2, 2);
                        const float v = from_bf16(h);
                        const double av = std::fabs(double(v));
                        max_abs = std::max(max_abs, av);
                        if (av > 60.0) ++abs_gt60;
                        if (!std::isfinite(v)) ++nan_codes;
                    }
                    ++checked;
                }
            }
        }
    }
    (void)golden;
    j["elements_checked"] = checked;
    j["cache_bytes_downloaded"] = cache_bytes_dl;
    j["nan_codes"] = nan_codes;
    j["finite"] = (nan_codes == 0);
    j["all_finite"] = (nan_codes == 0);
    if (elem_bytes == 1) {
        j["v_cache_saturated_elements"] = saturated;
        j["v_cache_saturated_pct"] = checked ? maybe_num(100.0 * double(saturated) / double(checked)) : json(nullptr);
        j["note"] = "FP8 KV stores V_f8 = E4M3(V * 4.0) saturating at 240 => |V| > 60 clips; saturated code count is an upper bound on clipped values.";
    } else {
        j["bf16_v_abs_gt60_elements"] = abs_gt60;
        j["bf16_v_abs_gt60_pct"] = checked ? maybe_num(100.0 * double(abs_gt60) / double(checked)) : json(nullptr);
        j["bf16_v_abs_max"] = maybe_num(max_abs);
        j["note"] = "BF16 KV cache used as counterfactual: counts |V| > 60 values that static FP8 V_f8 would clip.";
    }
    return j;
}

json run_prefill64_diag(Muse15& m, Stream& stream, const TextGolden& golden, bool swiglu_exact,
                        const std::string& json_out) {
    json j;
    constexpr uint32_t P = 64;
    std::vector<int32_t> prompt(P);
    for (uint32_t i = 0; i < P; ++i) prompt[i] = golden.input_ids[size_t(i) % golden.input_ids.size()];
    m.reset();
    stream.synchronize();
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> lg = m.forward(std::span<const int32_t>(prompt.data(), prompt.size()), true);
    stream.synchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const size_t V = m.config().vocab;
    if (lg.size() != V) throw std::runtime_error("diag prefill64: unexpected logits size");
    bool finite = all_finite(lg);
    const int32_t am = argmax_f32(lg.data(), lg.size());
    const auto top5 = topk_ids(lg.data(), lg.size(), 5);
    double l2 = 0.0, mx = 0.0, sum = 0.0;
    for (float v : lg) {
        l2 += double(v) * double(v);
        sum += double(v);
        mx = std::max(mx, std::fabs(double(v)));
    }
    if (!std::isfinite(l2) || !std::isfinite(sum) || !std::isfinite(mx) ||
        !std::isfinite(ms))
        finite = false;
    j["prompt_tokens"] = P;
    j["ms"] = maybe_num(ms);
    j["finite"] = finite;
    j["all_finite"] = finite;
    j["argmax"] = am;
    j["top5_ids"] = top5;
    j["logits_l2"] = maybe_num(std::sqrt(l2));
    j["logits_sum"] = maybe_num(sum);
    j["logits_max_abs"] = maybe_num(mx);
    j["prefill_swiglu_exact"] = swiglu_exact;
    if (!json_out.empty()) {
        const std::string path = json_out + ".prefill64.f32";
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write prefill64 logits: " + path);
        f.write(reinterpret_cast<const char*>(lg.data()), std::streamsize(lg.size() * sizeof(float)));
        if (!f) throw std::runtime_error("write failed: " + path);
        j["logits_path"] = path;
    } else {
        j["logits_path"] = nullptr;
    }
    return j;
}

// ---------------------------------------------------------------------------------------------------------
// Golden comparison helpers
// ---------------------------------------------------------------------------------------------------------

json evaluate_text_forward(Muse15& m, const Device& dev, Stream& stream, const TextGolden& g,
                           double elapsed_s) {
    const uint32_t H = m.config().hidden;
    const uint32_t V = m.config().vocab;
    if (H != g.H || V != g.V)
        throw std::runtime_error("text golden geometry mismatch: golden H=" + std::to_string(g.H) +
                                 " V=" + std::to_string(g.V) + " engine H=" + std::to_string(H) +
                                 " V=" + std::to_string(V));
    const size_t T = g.T;
    const size_t taps_rows = std::max<size_t>(16, round_tb_size(T));
    DeviceBuffer taps_dev(dev, uint64_t(taps_rows) * 5ull * H * 2ull);
    std::vector<float> all_logits(T * size_t(V), 0.0f);
    m.reset();
    stream.synchronize();
    m.direct().run_forward(std::span<const int32_t>(g.input_ids.data(), g.input_ids.size()), 0,
                           m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                           true, true, all_logits.data(), taps_dev.address(), 0, nullptr, true);
    json out;
    out["prompt_tokens"] = g.input_ids;
    out["duration_s"] = maybe_num(elapsed_s);
    bool finite_logits = all_finite(all_logits);
    bool metrics_ok = true;
    out["all_rows_finite"] = finite_logits;

    // Last-row full-vocab metrics.
    std::vector<float> got_last(all_logits.end() - std::ptrdiff_t(V), all_logits.end());
    const Metrics lm = compare_vectors(g.last_logits, got_last);
    if (!metrics_finite(lm)) metrics_ok = false;
    const int32_t got_last_top1 = argmax_f32(got_last.data(), V);
    const int32_t gold_last_top1 = g.all_top64_idx[size_t(T - 1) * 64];
    const auto got_last_top5 = topk_ids(got_last.data(), V, 5);
    std::vector<int32_t> gold_last_top5;
    for (int k = 0; k < 5; ++k) gold_last_top5.push_back(g.all_top64_idx[size_t(T - 1) * 64 + size_t(k)]);
    out["last_logits"] = metrics_json(lm);
    out["last_logits"]["top1_got"] = got_last_top1;
    out["last_logits"]["top1_gold"] = gold_last_top1;
    out["last_logits"]["top1_match"] = (got_last_top1 == gold_last_top1);
    out["last_logits"]["top5_got"] = got_last_top5;
    out["last_logits"]["top5_gold"] = gold_last_top5;
    out["last_logits"]["top5_overlap"] = topk_overlap(gold_last_top5, got_last_top5);
    out["last_logits"]["top5_match"] = topk_set_equal(gold_last_top5, got_last_top5);

    // Per-row metrics over the golden top-64 values + top1/top5 ID agreement.
    std::vector<float> agg_ref, agg_got;
    agg_ref.reserve(T * 64);
    agg_got.reserve(T * 64);
    json per_row = json::array();
    int top1_hits = 0, top5_set_hits = 0;
    size_t top5_overlap_total = 0;
    for (size_t r = 0; r < T; ++r) {
        const float* row = all_logits.data() + r * size_t(V);
        std::vector<float> rref(64), rgot(64);
        for (size_t k = 0; k < 64; ++k) {
            const int32_t id = g.all_top64_idx[r * 64 + k];
            if (id < 0 || uint32_t(id) >= V) throw std::runtime_error("golden top64 id out of range");
            rref[k] = g.all_top64_val[r * 64 + k];
            rgot[k] = row[size_t(id)];
            agg_ref.push_back(rref[k]);
            agg_got.push_back(rgot[k]);
        }
        const Metrics rm = compare_vectors(rref, rgot);
        if (!metrics_finite(rm)) metrics_ok = false;
        const int32_t got_top1 = argmax_f32(row, V);
        const int32_t gold_top1 = g.all_top64_idx[r * 64];
        const auto got_top5 = topk_ids(row, V, 5);
        std::vector<int32_t> gold_top5;
        for (int k = 0; k < 5; ++k) gold_top5.push_back(g.all_top64_idx[r * 64 + size_t(k)]);
        const bool t1 = (got_top1 == gold_top1);
        const bool t5set = topk_set_equal(gold_top5, got_top5);
        const size_t ov = topk_overlap(gold_top5, got_top5);
        if (t1) ++top1_hits;
        if (t5set) ++top5_set_hits;
        top5_overlap_total += ov;
        json rj;
        rj["row"] = r;
        rj["rel_l2"] = maybe_num(rm.rel_l2);
        rj["max_abs"] = maybe_num(rm.max_abs);
        rj["cosine_sim"] = maybe_num(rm.cosine_sim);
        rj["finite"] = rm.finite;
        rj["metrics_finite"] = metrics_finite(rm);
        rj["top1_got"] = got_top1;
        rj["top1_gold"] = gold_top1;
        rj["top1_match"] = t1;
        rj["top5_overlap"] = ov;
        rj["top5_match"] = t5set;
        rj["top5_got"] = got_top5;
        rj["top5_gold"] = gold_top5;
        per_row.push_back(std::move(rj));
        std::printf("[accuracy] golden row %zu: rel_l2=%.6f max_abs=%.4g cos=%.8f top1=%d/%d(%d) "
                    "top5_overlap=%zu/5 set=%d\n",
                    r, rm.rel_l2, rm.max_abs, rm.cosine_sim, got_top1, gold_top1, int(t1), ov, int(t5set));
    }
    const Metrics agg = compare_vectors(agg_ref, agg_got);
    if (!metrics_finite(agg)) metrics_ok = false;
    json ag;
    ag["rel_l2"] = maybe_num(agg.rel_l2);
    ag["max_abs"] = maybe_num(agg.max_abs);
    ag["cosine_sim"] = maybe_num(agg.cosine_sim);
    ag["finite"] = agg.finite;
    ag["metrics_finite"] = metrics_finite(agg);
    ag["count"] = agg.count;
    ag["top1_match"] = top1_hits;
    ag["top1_total"] = T;
    ag["top5_match"] = top5_set_hits;
    ag["top5_match_rows"] = top5_set_hits;
    ag["top5_total"] = T;
    ag["top5_overlap_total"] = top5_overlap_total;
    ag["top5_overlap_max"] = T * 5;
    out["aggregate"] = ag;
    out["per_row"] = per_row;

    // Five golden taps (slot k captured after engine layer {0,12,24,36,48}).
    uint64_t taps_bytes = uint64_t(taps_rows) * 5ull * H * 2ull;
    HostBuffer hb(dev, taps_bytes);
    stream.download(taps_dev, 0, hb, 0, taps_bytes);
    stream.synchronize();
    const uint16_t* hp = hb.as<uint16_t>();
    std::vector<float> agg_tap_ref, agg_tap_got;
    json taps = json::array();
    for (int k = 0; k < 5; ++k) {
        std::vector<float> got(T * size_t(H));
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < H; ++d) {
                const size_t idx = (t * 5 + size_t(k)) * size_t(H) + size_t(d);
                got[t * size_t(H) + d] = from_bf16(hp[idx]);
            }
        }
        const Metrics tm = compare_vectors(g.tap[size_t(k)], got);
        if (!metrics_finite(tm)) metrics_ok = false;
        for (size_t i = 0; i < got.size(); ++i) {
            agg_tap_ref.push_back(g.tap[size_t(k)][i]);
            agg_tap_got.push_back(got[i]);
        }
        json tj;
        tj["name"] = g.tap_names[size_t(k)];
        tj["slot"] = k;
        tj["engine_layer"] = g.engine_layers[size_t(k)];
        tj["rel_l2"] = maybe_num(tm.rel_l2);
        tj["max_abs"] = maybe_num(tm.max_abs);
        tj["cosine_sim"] = maybe_num(tm.cosine_sim);
        tj["finite"] = tm.finite;
        tj["metrics_finite"] = metrics_finite(tm);
        tj["count"] = tm.count;
        taps.push_back(std::move(tj));
        std::printf("[accuracy] %s (engine L%d): rel_l2=%.6f max_abs=%.4g cos=%.8f finite=%d\n",
                    g.tap_names[size_t(k)].c_str(), g.engine_layers[size_t(k)], tm.rel_l2, tm.max_abs,
                    tm.cosine_sim, int(tm.finite));
    }
    const Metrics agg_tap = compare_vectors(agg_tap_ref, agg_tap_got);
    if (!metrics_finite(agg_tap)) metrics_ok = false;
    out["taps"] = taps;
    out["taps_aggregate"] = metrics_json(agg_tap);
    out["finite_logits"] = finite_logits;
    out["metrics_finite"] = metrics_ok;
    out["all_finite"] = finite_logits && metrics_ok;
    out["unexposed_golden_arrays"] = {"embed_normed", "layer3_out", "layer51_out", "final_norm_out"};
    out["unexposed_note"] = "Muse15Direct public API exposes logits and DFlash2 taps only; the other reference intermediates are not dumped by this engine.";
    std::printf("[accuracy] text aggregate: rel_l2=%.6f max_abs=%.4g cos=%.8f top1_match=%d/%zu "
                "top5_set=%d/%zu top5_overlap=%zu/%zu\n",
                agg.rel_l2, agg.max_abs, agg.cosine_sim, top1_hits, T, top5_set_hits, T,
                top5_overlap_total, T * 5);
    std::printf("[accuracy] last_logits: rel_l2=%.6f max_abs=%.4g cos=%.8f top1=%d/%d\n",
                lm.rel_l2, lm.max_abs, lm.cosine_sim, got_last_top1, gold_last_top1);
    std::printf("[accuracy] taps_aggregate: rel_l2=%.6f max_abs=%.4g cos=%.8f finite=%d\n",
                agg_tap.rel_l2, agg_tap.max_abs, agg_tap.cosine_sim,
                int(finite_logits && metrics_ok));
    return out;
}

json compare_df2_output(const Muse15DFlash2::DraftOutput& out, const Df2Golden& dg, uint32_t V,
                        const std::string& tag) {
    json j;
    int draft_match = 0, draft_valid = 0;
    std::vector<int32_t> draft_got, draft_gold;
    for (size_t s = 0; s < 15; ++s) {
        const int32_t got = out.draft_tokens[s];
        const int32_t gold = dg.draft_tokens[s];
        draft_got.push_back(got);
        draft_gold.push_back(gold);
        if (got == gold) ++draft_match;
        if (got >= 0 && uint32_t(got) < V) ++draft_valid;
    }
    int cand_exact = 0, cand_set_steps = 0, cand_top1_hits = 0;
    std::vector<float> edge_ref, edge_got;
    size_t aligned = 0, missing = 0;
    for (size_t s = 0; s < 15; ++s) {
        bool set_ok = true;
        for (size_t k = 0; k < 16; ++k) {
            const int32_t gid = dg.cand_ids[s * 16 + k];
            if (out.cand_ids[s * 16 + k] == gid) ++cand_exact;
            bool found = false;
            for (size_t kk = 0; kk < 16; ++kk) {
                if (out.cand_ids[s * 16 + kk] == gid) { found = true; break; }
            }
            if (!found) set_ok = false;
        }
        if (set_ok) ++cand_set_steps;
        if (out.cand_ids[s * 16] == dg.cand_ids[s * 16]) ++cand_top1_hits;
        for (size_t k = 0; k < 16; ++k) {
            const int32_t gid = dg.cand_ids[s * 16 + k];
            size_t match_j = 16;
            for (size_t j = 0; j < 16; ++j) {
                if (out.cand_ids[s * 16 + j] == gid) { match_j = j; break; }
            }
            if (match_j == 16) {
                ++missing;
                continue;
            }
            edge_ref.push_back(dg.edge_scores[s * 16 + k]);
            edge_got.push_back(out.edge_scores[s * 16 + match_j]);
            ++aligned;
        }
    }
    bool edges_finite = true;
    for (size_t i = 0; i < 15 * 16; ++i) {
        if (!std::isfinite(out.edge_scores[i]) || !std::isfinite(dg.edge_scores[i]))
            edges_finite = false;
    }
    bool ms_finite = std::isfinite(out.ms);
    bool edge_metrics_ok = true;
    j["draft_tokens_got"] = draft_got;
    j["draft_tokens_gold"] = draft_gold;
    j["draft_tokens_agreement"] = draft_match;
    j["draft_tokens_total"] = 15;
    j["draft_tokens_valid"] = draft_valid;
    j["draft_top1_vs_cand0"] = 0;
    {
        int count = 0;
        for (size_t s = 0; s < 15; ++s)
            if (out.draft_tokens[s] == out.cand_ids[s * 16]) ++count;
        j["draft_top1_vs_cand0"] = count;
    }
    j["cand_exact"] = cand_exact;
    j["cand_exact_total"] = 240;
    j["cand_set_match_steps"] = cand_set_steps;
    j["cand_set_total_steps"] = 15;
    j["cand_top1_agreement"] = cand_top1_hits;
    j["cand_top1_total"] = 15;
    j["edge_aligned"] = aligned;
    j["edge_missing"] = missing;
    j["edge_scores_finite"] = edges_finite;
    if (aligned > 0) {
        const Metrics em = compare_vectors(edge_ref, edge_got);
        edge_metrics_ok = metrics_finite(em);
        j["edge_scores_aligned"] = metrics_json(em);
        std::printf("[%s] draft_tokens agreement=%d/15 valid=%d cand_top1=%d/15 cand_exact=%d/240 "
                    "cand_set=%d/15 edge_aligned=%zu/240 missing=%zu\n",
                    tag.c_str(), draft_match, draft_valid, cand_top1_hits, cand_exact, cand_set_steps,
                    aligned, missing);
        std::printf("[%s] edge_scores aligned rel_l2=%.6f max_abs=%.4g cos=%.8f finite=%d\n",
                    tag.c_str(), em.rel_l2, em.max_abs, em.cosine_sim,
                    int(edges_finite && edge_metrics_ok));
    } else {
        j["edge_scores_aligned"] = nullptr;
        std::printf("[%s] draft_tokens agreement=%d/15 valid=%d cand_top1=%d/15 cand_exact=%d/240 "
                    "cand_set=%d/15 edge_aligned=0/240 missing=%zu\n",
                    tag.c_str(), draft_match, draft_valid, cand_top1_hits, cand_exact, cand_set_steps,
                    missing);
    }
    j["draft_ms_finite"] = ms_finite;
    j["all_finite"] = edges_finite && ms_finite && edge_metrics_ok;
    return j;
}

json evaluate_df2_golden(Muse15& m, const Device& dev, Stream& stream, Muse15DFlash2& df2,
                         const TextGolden& tg, const Df2Golden& dg) {
    const uint32_t H = m.config().hidden;
    const uint32_t V = m.config().vocab;
    if (dg.ctx_h.size() != tg.T * size_t(H))
        throw std::runtime_error("df2 golden ctx_h size mismatch with text T*H");
    const size_t rows = std::max<size_t>(16, round_tb_size(tg.T));
    std::vector<uint16_t> host(rows * 5ull * size_t(H), 0u);
    for (size_t t = 0; t < tg.T; ++t) {
        for (int k = 0; k < 5; ++k) {
            for (uint32_t d = 0; d < H; ++d) {
                const size_t idx = (t * 5 + size_t(k)) * size_t(H) + size_t(d);
                host[idx] = to_bf16(tg.tap[size_t(k)][t * size_t(H) + size_t(d)]);
            }
        }
    }
    DeviceBuffer taps_dev(dev, uint64_t(host.size()) * 2ull);
    {
        HostBuffer hb(dev, uint64_t(host.size()) * 2ull);
        std::memcpy(hb.data(), host.data(), host.size() * 2ull);
        stream.upload(hb, 0, taps_dev, 0, uint64_t(host.size()) * 2ull);
        stream.synchronize();
    }
    df2.select_slot(0);
    df2.reset_slot(0);
    df2.ingest_context(taps_dev.address(), uint32_t(tg.T), 0);
    Muse15DFlash2::DraftOutput out;
    df2.draft(dg.anchor_id, uint32_t(dg.pos0), out, 0);

    json j = compare_df2_output(out, dg, V, "df2");
    j["anchor_id"] = dg.anchor_id;
    j["pos0"] = dg.pos0;
    j["blk_ids_golden"] = dg.blk_ids;
    j["taps_source"] = "golden_text_taps";
    j["ctx_h_available"] = false;
    j["layer0_out_available"] = false;
    j["final_norm_out_available"] = false;
    j["unary_soft_available"] = false;
    j["unavailable_note"] = "Muse15DFlash2 public DraftOutput exposes cand_ids/edge_scores/draft_tokens; ctx_h/layer0_out/final_norm_out/unary_soft are not exposed.";
    j["draft_ms"] = maybe_num(out.ms);
    return j;
}

// Empirical golden probe: run the target engine with BOTH candidate tap-layer mappings,
// feed the actually captured engine taps into a DF2 drafter configured with the matching
// one_based_taps flag, and report draft/candidate/edge parity against dflash2_golden.npz.
json evaluate_df2_tap_probe(Muse15& m, const Device& dev, Stream& stream,
                            const WeightPack& draft_pack, const TextGolden& tg, const Df2Golden& dg,
                            bool one_based) {
    const uint32_t H = m.config().hidden;
    const uint32_t V = m.config().vocab;
    const size_t T = tg.T;
    const size_t taps_rows = std::max<size_t>(16, round_tb_size(T));
    Muse15DFlash2 df2(dev, stream, m.direct().runtime(), draft_pack, m.embed_addr(),
                      m.lm_head_addr(), one_based, 1u);
    if (!df2.ready())
        throw std::runtime_error("Muse15DFlash2 tap-probe drafter not ready (one_based=" +
                                 std::to_string(int(one_based)) + ")");
    const auto layers = df2.tap_layers();
    const std::array<int, 5> expected = one_based ? std::array<int, 5>{0, 12, 24, 36, 48}
                                                  : std::array<int, 5>{1, 13, 25, 37, 49};
    json j;
    j["one_based_taps"] = one_based;
    j["tap_layers"] = layers;
    j["expected_tap_layers"] = expected;
    j["tap_layers_match_expected"] = (layers == expected);

    // Capture actual engine taps for this mapping.
    m.set_tap_layers(layers);
    DeviceBuffer taps_dev(dev, uint64_t(taps_rows) * 5ull * size_t(H) * 2ull);
    m.reset();
    stream.synchronize();
    m.direct().run_forward(std::span<const int32_t>(tg.input_ids.data(), tg.input_ids.size()), 0,
                           m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                           false, true, nullptr, taps_dev.address(), 0, nullptr, false);
    stream.synchronize();

    // Compare each captured slot against the golden text taps (diagnostic side-by-side).
    uint64_t taps_bytes = uint64_t(taps_rows) * 5ull * size_t(H) * 2ull;
    HostBuffer hb(dev, taps_bytes);
    stream.download(taps_dev, 0, hb, 0, taps_bytes);
    stream.synchronize();
    const uint16_t* hp = hb.as<uint16_t>();
    json tap_metrics = json::array();
    bool taps_finite_ok = true;
    double tap_rel_l2_sum = 0.0;
    for (int k = 0; k < 5; ++k) {
        std::vector<float> got(T * size_t(H));
        for (size_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < H; ++d) {
                const size_t idx = (t * 5 + size_t(k)) * size_t(H) + size_t(d);
                got[t * size_t(H) + d] = from_bf16(hp[idx]);
            }
        }
        const Metrics tm = compare_vectors(tg.tap[size_t(k)], got);
        if (!metrics_finite(tm)) taps_finite_ok = false;
        tap_rel_l2_sum += std::isfinite(tm.rel_l2) ? tm.rel_l2 : 1e30;
        json tj;
        tj["name"] = tg.tap_names[size_t(k)];
        tj["slot"] = k;
        tj["engine_layer"] = layers[size_t(k)];
        tj["expected_engine_layer"] = expected[size_t(k)];
        tj["rel_l2"] = maybe_num(tm.rel_l2);
        tj["max_abs"] = maybe_num(tm.max_abs);
        tj["cosine_sim"] = maybe_num(tm.cosine_sim);
        tj["finite"] = tm.finite;
        tj["metrics_finite"] = metrics_finite(tm);
        tap_metrics.push_back(std::move(tj));
    }
    j["tap_vs_golden"] = tap_metrics;
    j["tap_vs_golden_finite"] = taps_finite_ok;
    j["tap_vs_golden_rel_l2_sum"] = maybe_num(tap_rel_l2_sum);

    // Ingest the engine-captured taps and compare the drafter against dflash2_golden.npz.
    df2.select_slot(0);
    df2.reset_slot(0);
    df2.ingest_context(taps_dev.address(), uint32_t(T), 0);
    Muse15DFlash2::DraftOutput out;
    df2.draft(dg.anchor_id, uint32_t(dg.pos0), out, 0);
    const std::string tag = "df2-probe one_based=" + std::to_string(int(one_based));
    json eval = compare_df2_output(out, dg, V, tag);
    j["eval"] = eval;
    j["draft_tokens_agreement"] = eval["draft_tokens_agreement"];
    j["draft_tokens_total"] = 15;
    j["cand_top1_agreement"] = eval["cand_top1_agreement"];
    j["cand_top1_total"] = 15;
    j["cand_exact"] = eval["cand_exact"];
    j["cand_exact_total"] = 240;
    j["edge_scores_aligned"] = eval["edge_scores_aligned"];
    j["all_finite"] = taps_finite_ok && eval.value("all_finite", false);

    auto num_or = [](const json& obj, const char* key) -> double {
        if (!obj.is_object()) return -1.0;
        const auto it = obj.find(key);
        return (it != obj.end() && it->is_number()) ? it->get<double>() : -1.0;
    };
    const json& es = eval["edge_scores_aligned"];
    int layer_buf[5];
    for (int k = 0; k < 5; ++k) layer_buf[k] = layers[size_t(k)];
    std::printf("[df2-probe] one_based=%d tap_layers=[%d,%d,%d,%d,%d] draft_tokens=%d/15 "
                "cand_top1=%d/15 edge_rel_l2=%.6f edge_max_abs=%.4g tap_rel_l2_sum=%.6f finite=%d\n",
                int(one_based), layer_buf[0], layer_buf[1], layer_buf[2], layer_buf[3], layer_buf[4],
                j["draft_tokens_agreement"].get<int>(), j["cand_top1_agreement"].get<int>(),
                num_or(es, "rel_l2"), num_or(es, "max_abs"), tap_rel_l2_sum,
                int(j["all_finite"].get<bool>()));
    stream.synchronize();
    return j;
}

// ---------------------------------------------------------------------------------------------------------
// CLI / main
// ---------------------------------------------------------------------------------------------------------

std::string json_out_path;
bool g_diag_only = false;
bool g_diag_vf8 = false;
std::string g_target, g_draft, g_text_golden, g_df2_golden;
bool g_bf16_lm_cli = false;
bool g_bf16_lm = false;
bool g_swiglu_exact = false;
std::string g_one_based_taps_mode;  // "" = auto; else "0", "1", "both", "auto"
bool g_probe_taps = false;
int g_min_top1 = 0;
bool g_min_top1_set = false;
bool g_strict_top1 = false;

void usage() {
    std::fprintf(stderr,
                 "Usage: muse15_accuracy_test --target T.g2w [--draft D.g2w] "
                 "[--text-golden text_bf16_golden.npz] [--df2-golden dflash2_golden.npz]\n"
                 "       [--one-based-taps 0|1|both|auto] [--probe-taps]\n"
                 "       [--min-top1 N] [--strict-top1]\n"
                 "       [--bf16-lm] [--diag-vf8] [--diag-only] [--json-out path]\n"
                 "  --one-based-taps: explicit 0|1|both; auto (default) reads G2E_M15_DF2_ONE_BASED\n"
                 "                    (nonzero=1, zero=0) when set, else both with --probe-taps,\n"
                 "                    else 0 (compiled default; 0 keeps raw pack tap layer ids)\n"
                 "  --probe-taps: run dual one_based=0 vs 1 DF2 golden probe, independent of main mode\n"
                 "  --min-top1: fail if golden top1_match < N (default 0; 6 with --strict-top1)\n"
                 "Env: G2E_M15_FP8_KV=0|1 G2E_M15_BF16_LM=0|1 G2E_M15_PREFILL_SWIGLU_EXACT=0|1\n"
                 "     G2E_M15_DF2_ONE_BASED=0|1 G2E_TPC_OBJ_DIR=path\n");
}

int run_accuracy() {
    const auto t_start = std::chrono::steady_clock::now();
    if (!DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "muse15_accuracy_test: DirectRuntime::ensure_scal_config() failed\n");
        return 2;
    }
    if (const char* o = std::getenv("OUT"); o && *o) {
        const std::string recipes = std::string(o) + "/recipes";
        const std::string habana = std::string(o) + "/habana_logs";
        std::filesystem::create_directories(recipes);
        std::filesystem::create_directories(habana);
        if (!std::getenv("G2E_RECIPE_CACHE")) setenv("G2E_RECIPE_CACHE", recipes.c_str(), 1);
        if (!std::getenv("HABANA_LOGS")) setenv("HABANA_LOGS", habana.c_str(), 1);
    }
    setenv("G2E_M15_BF16_LM", g_bf16_lm ? "1" : "0", 1);

    std::string ob_mode = g_one_based_taps_mode;
    if (ob_mode.empty() || ob_mode == "auto") {
        if (const char* ob_env = std::getenv("G2E_M15_DF2_ONE_BASED")) {
            ob_mode = (std::atoi(ob_env) != 0) ? "1" : "0";
        } else {
            ob_mode = g_probe_taps ? "both" : "0";
        }
    }
    const bool probe_both = g_probe_taps || (ob_mode == "both");
    const bool main_one_based = (ob_mode == "1" || ob_mode == "both");

    const bool fp8_kv_env = env_flag("G2E_M15_FP8_KV", true);
    g_swiglu_exact = env_flag("G2E_M15_PREFILL_SWIGLU_EXACT", false);

    const TextGolden tg = load_text_golden(g_text_golden);
    Df2Golden dg;
    const bool have_df2_golden = !g_df2_golden.empty();
    if (have_df2_golden) dg = load_df2_golden(g_df2_golden);

    Device dev;
    Stream stream(dev);
    const auto dinfo = dev.info();
    std::printf("[accuracy] device: %s free=%.2f GiB total=%.2f GiB\n", dinfo.name.c_str(),
                double(dinfo.free_bytes) / double(1ull << 30), double(dinfo.total_bytes) / double(1ull << 30));

    WeightPack wp(g_target);
    const auto up = wp.upload(dev, stream);
    std::printf("[accuracy] target upload %.3f GiB in %.2f s\n", up.gib, up.seconds);

    json root;
    root["schema"] = "muse15-accuracy-v1";
    root["target"] = g_target;
    root["draft"] = g_draft.empty() ? json(nullptr) : json(g_draft);
    root["text_golden"] = g_text_golden;
    root["df2_golden"] = g_df2_golden.empty() ? json(nullptr) : json(g_df2_golden);
    root["one_based_taps_mode"] = ob_mode;
    root["main_one_based_taps"] = main_one_based;
    root["probe_taps"] = probe_both;

    // Target engine (small KV capacity suffices for golden + diag prefill64).
    // Standalone FP8 lm_head buffers must outlive the target engine for the duration of run_accuracy().
    std::unique_ptr<DeviceBuffer> standalone_lm_f8_q;
    std::unique_ptr<DeviceBuffer> standalone_lm_f8_s;
    Muse15 m(dev, stream, wp, 131072u, 1u, 2048u);
    if (!m.ready()) throw std::runtime_error("Muse15 engine not ready");

    std::unique_ptr<WeightPack> dp;
    std::unique_ptr<Muse15DFlash2> df2;
    bool df2_ready = false;
    if (!g_draft.empty()) {
        dp = std::make_unique<WeightPack>(g_draft);
        const auto dup = dp->upload(dev, stream);
        std::printf("[accuracy] draft upload %.3f GiB in %.2f s\n", dup.gib, dup.seconds);
        df2 = std::make_unique<Muse15DFlash2>(dev, stream, m.direct().runtime(), *dp, m.embed_addr(),
                                               m.lm_head_addr(), main_one_based, 1u);
        df2_ready = df2->ready();
        if (!df2_ready) throw std::runtime_error("Muse15DFlash2 drafter not ready");
    }
    if (!g_bf16_lm) {
        if (df2_ready && df2->has_fp8_lm_head()) {
            m.direct().set_fp8_lm_head(df2->lm_f8_q_addr(), df2->lm_f8_s_addr());
            std::printf("[accuracy] target lm_head: FP8 (reusing df2 quantized head)\n");
        } else {
            const auto& cfg = m.config();
            const uint32_t V = cfg.vocab;
            const uint32_t H = cfg.hidden;
            const std::string tpc_dir = resolve_tpc_obj_dir();
            const std::string kpath = tpc_dir.empty()
                                          ? std::string()
                                          : (tpc_dir + "/m15_quant_rows_bf16_f8_gaudi2.o");
            if ((V % 64u != 0u) || (H % 256u != 0u) || (H / 128u > 52u) ||
                kpath.empty() || !std::filesystem::exists(kpath)) {
                throw std::runtime_error(
                    "FP8 lm_head requested but no quantized head came from DF2 and standalone "
                    "quantization prerequisites are not met (need V%64==0, H%256==0, H/128<=52, "
                    "and m15_quant_rows_bf16_f8_gaudi2.o under G2E_TPC_OBJ_DIR/tpc): kpath=" +
                    kpath);
            }
            const auto qt0 = std::chrono::steady_clock::now();
            auto& rt = m.direct().runtime();
            const uint64_t isa_q = rt.load_tpc_elf(kpath);
            standalone_lm_f8_q = std::make_unique<DeviceBuffer>(dev, uint64_t(V) * H);
            standalone_lm_f8_s = std::make_unique<DeviceBuffer>(dev, uint64_t(V) * 4ull);
            DirectPlan qp(rt);
            DirectTpcTensor qts[] = {
                make_tpc_tensor(m.lm_head_addr(), DType::BF16, {H, V}),
                make_tpc_tensor(standalone_lm_f8_q->address(), DType::F8, {H, V}),
                make_tpc_tensor(standalone_lm_f8_s->address(), DType::F32, {V}),
            };
            qp.add_tpc_grid(isa_q, qts, {}, {V / 64u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0u, -1, 0x2u);
            qp.prepare();
            DirectPlan* qchain[] = {&qp};
            rt.run_chain_io(qchain, nullptr, 0, 0, 0, nullptr, 0);
            m.direct().set_fp8_lm_head(standalone_lm_f8_q->address(), standalone_lm_f8_s->address());
            const double qms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - qt0).count();
            std::printf("[accuracy] target lm_head: FP8 (standalone quantized head, %.2f GiB in %.1f ms)\n",
                        double(standalone_lm_f8_q->size()) / double(1ull << 30), qms);
        }
    } else {
        std::printf("[accuracy] target lm_head: BF16\n");
    }

    // Golden taps are indexed by meta-muse 1-based post-layer labels {1,13,25,37,49};
    // one_based_taps=1 maps them to this engine's 0-based outputs {0,12,24,36,48}.
    std::array<int, 5> main_tap_layers = {0, 12, 24, 36, 48};
    if (df2_ready) main_tap_layers = df2->tap_layers();
    m.set_tap_layers(main_tap_layers);
    std::printf("[accuracy] tap layers (main one_based=%d): [%d,%d,%d,%d,%d]\n",
                int(main_one_based), main_tap_layers[0], main_tap_layers[1], main_tap_layers[2],
                main_tap_layers[3], main_tap_layers[4]);

    const bool fp8_kv_actual = m.direct().fp8_kv();
    const bool fp8_lm_actual = m.direct().has_fp8_lm_head();
    const bool bf16_lm_actual = !fp8_lm_actual;
    root["precision_config"] = {
        {"fp8_kv", fp8_kv_actual},
        {"bf16_kv", !fp8_kv_actual},
        {"fp8_lm", fp8_lm_actual},
        {"bf16_lm", bf16_lm_actual},
        {"prefill_swiglu_exact", g_swiglu_exact},
        {"env_fp8_kv", fp8_kv_env},
        {"env_bf16_lm", g_bf16_lm},
        {"pack_bf16_all", m.config().bf16_all},
    };
    std::printf("[accuracy] precision config: FP8_KV=%d (%s) FP8_LM=%d (%s) BF16_LM=%d PREFILL_SWIGLU_EXACT=%d\n",
                int(fp8_kv_actual), fp8_kv_actual ? "FP8_KV" : "BF16_KV",
                int(fp8_lm_actual), fp8_lm_actual ? "FP8_LM" : "BF16_LM",
                int(bf16_lm_actual), int(g_swiglu_exact));

    json text_eval;
    if (!g_diag_only) {
        const auto t0 = std::chrono::steady_clock::now();
        // text_bf16_golden.npz stores taps after 0-based layers {0,12,24,36,48}; align target taps for golden compare.
        m.set_tap_layers({0, 12, 24, 36, 48});
        // Single target forward for golden logits/taps; it leaves target V cache populated at pos 0..T-1.
        text_eval = evaluate_text_forward(m, dev, stream, tg, 0.0);
        m.set_tap_layers(main_tap_layers);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        text_eval["duration_s"] = maybe_num(elapsed);
    }

    json diag;
    bool diag_requested = g_diag_vf8 || g_diag_only;
    if (diag_requested) {
        json vdiag;
        if (!g_diag_only) {
            // evaluate_text_forward left V cache populated at positions 0..T-1.
            vdiag = inspect_v_cache(m, tg, tg.T);
        } else {
            // diag-only still needs a small target forward to populate V cache for static V_f8 check.
            const size_t T = tg.T;
            m.reset();
            m.direct().run_forward(std::span<const int32_t>(tg.input_ids.data(), tg.input_ids.size()), 0,
                                   m.active_k_addrs(), m.active_v_addrs(), m.active_global_cap(),
                                   false, true);
            vdiag = inspect_v_cache(m, tg, T);
        }
        diag["v_cache"] = vdiag;
        diag["prefill64"] = run_prefill64_diag(m, stream, tg, g_swiglu_exact, json_out_path);
        root["diag"] = diag;
        const auto& p64 = diag["prefill64"];
        std::printf("[accuracy][diag] prefill64: ms=%.2f argmax=%d top5=[%d,%d,%d,%d,%d] finite=%d swiglu_exact=%d\n",
                    p64["ms"].get<double>(), p64["argmax"].get<int>(),
                    p64["top5_ids"][0].get<int>(), p64["top5_ids"][1].get<int>(),
                    p64["top5_ids"][2].get<int>(), p64["top5_ids"][3].get<int>(),
                    p64["top5_ids"][4].get<int>(), int(p64["finite"].get<bool>()),
                    int(g_swiglu_exact));
        std::printf("[accuracy][diag] V cache: mode=%s checked=%llu saturated=%llu bf16_gt60=%llu\n",
                    vdiag["mode"].get<std::string>().c_str(),
                    (unsigned long long)vdiag["elements_checked"].get<uint64_t>(),
                    (unsigned long long)vdiag.value("v_cache_saturated_elements", uint64_t(0)),
                    (unsigned long long)vdiag.value("bf16_v_abs_gt60_elements", uint64_t(0)));
    } else {
        root["diag"] = nullptr;
    }

    if (!g_diag_only) {
        root["text_golden_eval"] = text_eval;
        if (df2_ready && have_df2_golden) {
            root["df2_golden_eval"] = evaluate_df2_golden(m, dev, stream, *df2, tg, dg);
        } else if (have_df2_golden && !df2_ready) {
            root["df2_golden_eval"] = {{"skipped", true}, {"reason", "draft pack not provided or drafter not ready"}};
        } else {
            root["df2_golden_eval"] = nullptr;
        }
    } else {
        root["text_golden_eval"] = nullptr;
        root["df2_golden_eval"] = nullptr;
    }

    // Dual one_based_taps (0 vs 1) empirical probe against dflash2_golden.npz.
    json probe = nullptr;
    if (probe_both) {
        if (df2_ready && have_df2_golden && dp) {
            json p;
            json p0 = evaluate_df2_tap_probe(m, dev, stream, *dp, tg, dg, false);
            json p1 = evaluate_df2_tap_probe(m, dev, stream, *dp, tg, dg, true);
            m.set_tap_layers(main_tap_layers);
            p["one_based_0"] = p0;
            p["one_based_1"] = p1;
            auto compact = [](const json& pj) {
                json s;
                s["tap_layers"] = pj["tap_layers"];
                s["draft_tokens_agreement"] = pj["draft_tokens_agreement"];
                s["draft_tokens_total"] = 15;
                s["cand_top1_agreement"] = pj["cand_top1_agreement"];
                s["cand_top1_total"] = 15;
                s["cand_exact"] = pj["cand_exact"];
                s["cand_exact_total"] = 240;
                s["edge_scores_aligned"] = pj["edge_scores_aligned"];
                s["tap_vs_golden_rel_l2_sum"] = pj["tap_vs_golden_rel_l2_sum"];
                s["all_finite"] = pj["all_finite"];
                return s;
            };
            json side;
            side["one_based_0"] = compact(p0);
            side["one_based_1"] = compact(p1);
            p["side_by_side"] = side;
            probe = p;
            auto edge_num = [](const json& pj, const char* key) -> double {
                const json& e = pj["edge_scores_aligned"];
                if (!e.is_object()) return -1.0;
                const auto it = e.find(key);
                return (it != e.end() && it->is_number()) ? it->get<double>() : -1.0;
            };
            std::printf("[df2-probe] SIDE-BY-SIDE one_based=0 draft=%d/15 cand_top1=%d/15 "
                        "edge_rel_l2=%.6f edge_max_abs=%.4g | one_based=1 draft=%d/15 "
                        "cand_top1=%d/15 edge_rel_l2=%.6f edge_max_abs=%.4g\n",
                        p0["draft_tokens_agreement"].get<int>(),
                        p0["cand_top1_agreement"].get<int>(), edge_num(p0, "rel_l2"),
                        edge_num(p0, "max_abs"), p1["draft_tokens_agreement"].get<int>(),
                        p1["cand_top1_agreement"].get<int>(), edge_num(p1, "rel_l2"),
                        edge_num(p1, "max_abs"));
        } else {
            probe = {{"skipped", true},
                     {"reason", "--one-based-taps both or --probe-taps requires --draft and --df2-golden"}};
            std::printf("[df2-probe] skipped: --draft and --df2-golden are required\n");
        }
    }
    root["df2_tap_probe"] = probe;

    bool finite_ok = true;
    std::string fail_reason;
    auto note_fail = [&](const std::string& msg) {
        if (!fail_reason.empty()) fail_reason += "; ";
        fail_reason += msg;
    };
    if (!g_diag_only) {
        if (!text_eval.value("all_finite", false)) {
            finite_ok = false;
            note_fail("non-finite logit or metric in text golden eval");
        }
    }
    if (diag_requested) {
        if (diag.contains("v_cache") && !diag["v_cache"].value("finite", false)) {
            finite_ok = false;
            note_fail("non-finite V cache value/code in diag");
        }
        if (diag.contains("prefill64") && !diag["prefill64"].value("finite", false)) {
            finite_ok = false;
            note_fail("non-finite prefill64 logits or metrics");
        }
    }
    if (!g_diag_only && root["df2_golden_eval"].is_object() &&
        root["df2_golden_eval"].contains("all_finite")) {
        if (!root["df2_golden_eval"].value("all_finite", false)) {
            finite_ok = false;
            note_fail("non-finite DF2 edge_scores or metrics");
        }
    }
    if (probe.is_object() && !probe.contains("skipped")) {
        if (!probe["one_based_0"].value("all_finite", false)) {
            finite_ok = false;
            note_fail("non-finite probe one_based=0 taps or metrics");
        }
        if (!probe["one_based_1"].value("all_finite", false)) {
            finite_ok = false;
            note_fail("non-finite probe one_based=1 taps or metrics");
        }
    }

    int min_top1 = g_min_top1;
    if (g_strict_top1 && !g_min_top1_set) min_top1 = 6;
    const bool have_top1 = (!g_diag_only) && text_eval.is_object() && text_eval.contains("aggregate");
    int top1_match = 0, top1_total = 0;
    if (have_top1) {
        top1_match = text_eval["aggregate"].value("top1_match", 0);
        top1_total = text_eval["aggregate"].value("top1_total", 0);
    }
    bool top1_ok = true;
    if (min_top1 > 0) {
        if (!have_top1) {
            top1_ok = false;
            note_fail("min-top1 requested but text golden top1_match is unavailable");
        } else if (top1_match < min_top1) {
            top1_ok = false;
            note_fail("top1_match " + std::to_string(top1_match) + "/" +
                      std::to_string(top1_total) + " < min_top1 " + std::to_string(min_top1));
        }
    }
    const bool ok = finite_ok && top1_ok;

    root["elapsed_s"] = maybe_num(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    root["ok"] = ok;
    root["finite_ok"] = finite_ok;
    root["top1_ok"] = top1_ok;
    root["top1_match"] = have_top1 ? json(top1_match) : json(nullptr);
    root["top1_total"] = have_top1 ? json(top1_total) : json(nullptr);
    root["min_top1"] = min_top1;
    root["strict_top1"] = g_strict_top1;
    root["fail_reason"] = ok ? "" : fail_reason;
    if (!json_out_path.empty()) {
        const std::filesystem::path p(json_out_path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
        std::ofstream f(json_out_path);
        if (!f) throw std::runtime_error("cannot write json-out: " + json_out_path);
        f << root.dump(2) << "\n";
        if (!f) throw std::runtime_error("failed writing json-out: " + json_out_path);
        std::printf("[accuracy] wrote JSON: %s\n", json_out_path.c_str());
    }
    if (ok) {
        std::printf("RESULT PASS\n");
        return 0;
    }
    std::printf("RESULT FAIL: %s\n", fail_reason.empty() ? "accuracy gate failed" : fail_reason.c_str());
    return 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing argument for " + a);
                return argv[++i];
            };
            if (a == "--target") g_target = next();
            else if (a == "--draft") g_draft = next();
            else if (a == "--text-golden") g_text_golden = next();
            else if (a == "--df2-golden") g_df2_golden = next();
            else if (a == "--bf16-lm") g_bf16_lm_cli = true;
            else if (a == "--one-based-taps") {
                const std::string v = next();
                if (v != "0" && v != "1" && v != "both" && v != "auto")
                    throw std::runtime_error("--one-based-taps must be 0, 1, both, or auto");
                g_one_based_taps_mode = v;
            }
            else if (a == "--probe-taps") g_probe_taps = true;
            else if (a == "--strict-top1") g_strict_top1 = true;
            else if (a == "--min-top1") {
                const std::string v = next();
                char* endp = nullptr;
                const long n = std::strtol(v.c_str(), &endp, 10);
                if (!endp || *endp != '\0' || v.empty() || n < 0 || n > 1000000)
                    throw std::runtime_error("invalid --min-top1 value: " + v);
                g_min_top1 = int(n);
                g_min_top1_set = true;
            }
            else if (a == "--diag-vf8") g_diag_vf8 = true;
            else if (a == "--diag-only") g_diag_only = true;
            else if (a == "--json-out") json_out_path = next();
            else if (a == "--help" || a == "-h") { usage(); return 0; }
            else throw std::runtime_error("unknown argument: " + a);
        }
        if (g_target.empty()) {
            usage();
            return 2;
        }
        if (g_text_golden.empty()) g_text_golden = "tests/muse_golden/text_bf16_golden.npz";
        if (g_bf16_lm_cli) g_bf16_lm = true;
        else g_bf16_lm = env_flag("G2E_M15_BF16_LM", false);
        if (g_diag_only) g_diag_vf8 = true;
        return run_accuracy();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "muse15_accuracy_test exception: %s\n", e.what());
        std::printf("RESULT FAIL: %s\n", e.what());
        return 1;
    }
}
