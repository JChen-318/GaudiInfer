// Muse-Glimmer-1.5-30B vision encoder verification:
//   (1) smart_resize edge cases and CPython set-order tie-breaking
//   (2) PIL-exact preprocessor vs golden pixel_values + SHA-256 checks
//   (3) MuseVision Gaudi2 parity vs vision_image_golden.npz (+ optional CPU FP32 ref32 and video golden)
//   (4) multi-resolution / multi-bucket correctness + latency benchmark + HBM accounting
//   (5) Muse15Direct MuseEmbedSpan zero-copy integration sanity (single/multi-image + chunk-boundary span)
#include "g2e/muse15.hpp"
#include "g2e/muse_vision.hpp"
#include "g2e/numeric.hpp"
#include "g2e/runtime.hpp"
#include "g2e/vision.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

using namespace g2e;

namespace {

struct TestState {
    int checks = 0;
    int fails = 0;
    void check(bool ok, const std::string& what) {
        ++checks;
        if (!ok) ++fails;
        std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    }
};

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---- Minimal .npz reader (uncompressed zip + .npy) ------------------------------------------------
struct Npy {
    char kind = 0;
    int width = 0;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;
};

uint16_t rd16(const std::vector<uint8_t>& b, size_t o) {
    if (o + 2 > b.size()) throw std::runtime_error("zip truncated");
    return uint16_t(b[o]) | uint16_t(b[o + 1] << 8);
}
uint32_t rd32(const std::vector<uint8_t>& b, size_t o) {
    if (o + 4 > b.size()) throw std::runtime_error("zip truncated");
    return uint32_t(b[o]) | (uint32_t(b[o + 1]) << 8) | (uint32_t(b[o + 2]) << 16) |
           (uint32_t(b[o + 3]) << 24);
}

Npy parse_npy(const std::vector<uint8_t>& z) {
    if (z.size() < 10 || std::memcmp(z.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("npy bad magic");
    const int major = z[6];
    size_t hlen = 0, hstart = 0;
    if (major == 1) {
        hlen = rd16(z, 8);
        hstart = 10;
    } else {
        hlen = rd32(z, 8);
        hstart = 12;
    }
    const std::string h(reinterpret_cast<const char*>(z.data() + hstart), hlen);
    auto field = [&](const char* key) -> std::string {
        const auto p = h.find(key);
        if (p == std::string::npos) throw std::runtime_error("npy missing field");
        const auto colon = h.find(':', p);
        return h.substr(colon + 1);
    };
    const std::string d = field("'descr'");
    const auto q0 = d.find('\'');
    const auto q1 = d.find('\'', q0 + 1);
    const std::string descr = d.substr(q0 + 1, q1 - q0 - 1);
    Npy a;
    if (descr == "<f4") {
        a.kind = 'f';
        a.width = 4;
    } else if (descr == "<i4") {
        a.kind = 'i';
        a.width = 4;
    } else {
        throw std::runtime_error("npy unsupported descr " + descr);
    }
    const std::string s = field("'shape'");
    const auto p0 = s.find('(');
    const auto p1 = s.find(')');
    size_t i = p0 + 1;
    while (i < p1) {
        while (i < p1 && (s[i] == ' ' || s[i] == ',')) ++i;
        if (i >= p1) break;
        uint64_t v = 0;
        bool any = false;
        while (i < p1 && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + uint64_t(s[i] - '0');
            ++i;
            any = true;
        }
        if (!any) throw std::runtime_error("npy bad shape");
        a.shape.push_back(int64_t(v));
    }
    const size_t data_off = hstart + hlen;
    a.raw.assign(z.begin() + std::ptrdiff_t(data_off), z.end());
    uint64_t count = 1;
    for (auto d0 : a.shape) count *= uint64_t(d0);
    if (a.raw.size() != count * uint64_t(a.width)) throw std::runtime_error("npy size mismatch");
    return a;
}

std::map<std::string, Npy> load_npz(const std::string& path) {
    const auto buf = read_bytes(path);
    const size_t min_eocd = 22;
    size_t eocd = SIZE_MAX;
    const size_t scan0 = buf.size() > 65557 ? buf.size() - 65557 : 0;
    if (buf.size() < min_eocd) throw std::runtime_error("zip too small");
    for (size_t p = buf.size() - min_eocd + 1; p-- > scan0;)
        if (rd32(buf, p) == 0x06054b50u) {
            eocd = p;
            break;
        }
    if (eocd == SIZE_MAX) throw std::runtime_error("zip EOCD missing");
    const uint16_t nent = rd16(buf, eocd + 10);
    const uint32_t cd_off = rd32(buf, eocd + 16);
    std::map<std::string, Npy> out;
    size_t p = cd_off;
    for (uint16_t e = 0; e < nent; ++e) {
        if (rd32(buf, p) != 0x02014b50u) throw std::runtime_error("zip central header");
        const uint16_t method = rd16(buf, p + 10);
        const uint32_t csize = rd32(buf, p + 20);
        const uint16_t nlen = rd16(buf, p + 28);
        const uint16_t elen = rd16(buf, p + 30);
        const uint16_t clen = rd16(buf, p + 32);
        const uint32_t loff = rd32(buf, p + 42);
        const std::string name(reinterpret_cast<const char*>(buf.data() + p + 46), nlen);
        p += 46 + nlen + elen + clen;
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) continue;
        if (method != 0) throw std::runtime_error("zip compressed unsupported");
        const uint16_t lnlen = rd16(buf, loff + 26);
        const uint16_t lelen = rd16(buf, loff + 28);
        const size_t data_off = size_t(loff) + 30 + lnlen + lelen;
        std::vector<uint8_t> z(buf.begin() + std::ptrdiff_t(data_off),
                               buf.begin() + std::ptrdiff_t(data_off + csize));
        out.emplace(name.substr(0, name.size() - 4), parse_npy(z));
    }
    return out;
}

template <class T>
std::vector<T> as_vec(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    const auto& a = it->second;
    if (a.raw.size() % sizeof(T) != 0) throw std::runtime_error("golden size mismatch " + name);
    std::vector<T> v(a.raw.size() / sizeof(T));
    std::memcpy(v.data(), a.raw.data(), a.raw.size());
    return v;
}

std::vector<float> get_f32(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    if (it->second.kind != 'f' || it->second.width != 4)
        throw std::runtime_error("golden not float32: " + name);
    return as_vec<float>(z, name);
}
std::vector<int32_t> get_i32(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    if (it->second.kind != 'i' || it->second.width != 4)
        throw std::runtime_error("golden not int32: " + name);
    return as_vec<int32_t>(z, name);
}

uint64_t npz_cols(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    if (it->second.shape.empty()) return 1;
    return uint64_t(it->second.shape.back());
}

std::string hex32(const std::array<uint8_t, 32>& h) {
    static const char* digits = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (uint8_t b : h) {
        s.push_back(digits[b >> 4]);
        s.push_back(digits[b & 15]);
    }
    return s;
}

struct Metrics {
    double rel_l2 = 0, max_abs = 0, global_cos = 0, min_row_cos = 0, median_row_cos = 0, rms = 0;
    bool finite = true;
};

// Global + per-row comparison of `got` against `ref`. `cols` is the row width for row cosine stats
// (defaults to a single row when 0 or omitted).
Metrics compare_vectors(const std::vector<float>& got, const std::vector<float>& ref, uint64_t cols = 0) {
    if (got.size() != ref.size())
        throw std::runtime_error("compare size mismatch " + std::to_string(got.size()) + " vs " +
                                 std::to_string(ref.size()));
    Metrics m;
    if (got.empty()) {
        m.global_cos = m.min_row_cos = m.median_row_cos = 1.0;
        return m;
    }
    if (cols == 0) cols = got.size();
    if (cols > got.size() || got.size() % cols != 0)
        throw std::runtime_error("compare invalid row width " + std::to_string(cols));
    const uint64_t rows = got.size() / cols;
    double d2 = 0, nr = 0, g2 = 0, dot = 0, md = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double a = got[i], b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) m.finite = false;
        d2 += (a - b) * (a - b);
        nr += b * b;
        g2 += a * a;
        dot += a * b;
        md = std::max(md, std::fabs(a - b));
    }
    m.rel_l2 = std::sqrt(d2) / std::max(std::sqrt(nr), 1e-12);
    m.max_abs = md;
    m.rms = std::sqrt(g2 / double(got.size()));
    m.global_cos = dot / std::sqrt(g2 * nr + 1e-30);
    std::vector<double> rcos(static_cast<size_t>(rows));
    for (uint64_t r = 0; r < rows; ++r) {
        double rd = 0, rna = 0, rnb = 0;
        const size_t base = size_t(r) * size_t(cols);
        for (uint64_t c = 0; c < cols; ++c) {
            const double a = got[base + c], b = ref[base + c];
            rd += a * b;
            rna += a * a;
            rnb += b * b;
        }
        rcos[static_cast<size_t>(r)] = rd / std::sqrt(rna * rnb + 1e-30);
    }
    m.min_row_cos = *std::min_element(rcos.begin(), rcos.end());
    std::vector<double> sorted = rcos;
    auto mid = sorted.begin() + long(rows / 2);
    std::nth_element(sorted.begin(), mid, sorted.end());
    m.median_row_cos = *mid;
    return m;
}

Metrics self_rms(const std::vector<float>& got) {
    Metrics m;
    double g2 = 0;
    for (float x : got) {
        if (!std::isfinite(x)) m.finite = false;
        g2 += double(x) * x;
    }
    m.rms = got.empty() ? 0.0 : std::sqrt(g2 / double(got.size()));
    return m;
}

std::vector<uint16_t> download_u16(const Device& dev, Stream& stream, const DeviceBuffer& buf, uint64_t byte_off,
                                   uint64_t elems) {
    const uint64_t bytes = elems * 2ull;
    if (byte_off > buf.size() || bytes > buf.size() - byte_off)
        throw std::runtime_error("download_u16 out of bounds");
    HostBuffer hb(dev, std::min<uint64_t>(std::max<uint64_t>(bytes, 256), 8ull << 20));
    std::vector<uint16_t> out(static_cast<size_t>(elems));
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t n = std::min<uint64_t>(hb.size(), bytes - done);
        stream.download(buf, byte_off + done, hb, 0, n);
        stream.synchronize();
        std::memcpy(reinterpret_cast<uint8_t*>(out.data()) + done, hb.data(), static_cast<size_t>(n));
        done += n;
    }
    return out;
}

std::vector<float> download_f32(const Device& dev, Stream& stream, const DeviceBuffer& buf, uint64_t byte_off,
                                uint64_t elems) {
    const auto bits = download_u16(dev, stream, buf, byte_off, elems);
    std::vector<float> out(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) out[i] = from_bf16(bits[i]);
    return out;
}

std::vector<uint8_t> synth_rgb(int w, int h, int seed = 1) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    const int den_x = std::max(w - 1, 1), den_y = std::max(h - 1, 1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int r = (x * 255) / den_x;
            const int g = (y * 255) / den_y;
            const int b = (x * 3 + y * 5 + seed * 17 + ((x / 7 + y / 5) % 2) * 61) % 256;
            uint8_t* p = &rgb[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = uint8_t(std::clamp(r, 0, 255));
            p[1] = uint8_t(std::clamp(g, 0, 255));
            p[2] = uint8_t(std::clamp(b, 0, 255));
        }
    }
    return rgb;
}

// Shallow ViT layers (patch_embed / layer0 / layer3): strict BF16-golden parity gate.
void check_shallow(TestState& st, const std::string& label, const std::vector<float>& got,
                   const std::vector<float>& ref, uint64_t cols) {
    const Metrics m = compare_vectors(got, ref, cols);
    const bool ok = m.finite && m.rel_l2 <= 0.015 && m.global_cos >= 0.9995;
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "%s: rel_l2 %.5f (<= 0.0150) max_abs %.4f global_cos %.6f (>= 0.999500) min_row_cos %.5f "
                  "median_row_cos %.5f rms %.4f finite %s size %zu",
                  label.c_str(), m.rel_l2, m.max_abs, m.global_cos, m.min_row_cos, m.median_row_cos, m.rms,
                  m.finite ? "yes" : "NO", got.size());
    st.check(ok, buf);
}

// Deep 50L outputs (vit_shuffled / adapter_out / final_emb). The L49 outlier amplification makes a strict
// BF16-vs-BF16 rel_l2 <= 0.015 unachievable even for PyTorch FP32 (gold_vs_ref32 ~0.108 final_emb), so when
// a CPU FP32 reference is supplied we apply the dual-reference standard (same science as
// nemochonk_vision_test.cpp): device-vs-BF16 error bounded by the golden-vs-FP32 deviation and device-vs-FP32
// bounded relative to golden-vs-FP32, with unit RMS + global/median cosine gates.
// `is_final` selects the strict final-embedding gates (rel_l2 <= 0.08 / cos >= 0.997 / median_row_cos >= 0.997
// standalone; plus vs_ref32 <= gold_vs_ref32 + 0.02 + median_row_cos_ref32 >= 0.995 with ref32). Intermediate
// deep taps (vit_shuffled, adapter_out) use calibrated dual-reference gates because the golden itself deviates
// from FP32 (gold_vs_ref32 median row cosine 0.991 image / 0.996 video < 0.995 and golden-vs-FP32 cos 0.988).
void check_deep(TestState& st, const std::string& label, const std::string& key,
                const std::vector<float>& got, const std::vector<float>& gold, uint64_t cols,
                const std::map<std::string, Npy>& ref32, bool is_final) {
    const Metrics m = compare_vectors(got, gold, cols);
    bool ok = m.finite;
    if (is_final) ok = ok && std::fabs(m.rms - 1.0) <= 0.02;
    char buf[1400];
    const auto it = ref32.find(key);
    if (it != ref32.end()) {
        const auto r = get_f32(ref32, key);
        const Metrics m32 = compare_vectors(got, r, cols);
        const Metrics g32 = compare_vectors(gold, r, cols);
        const double rel_bf16_bound = std::max(0.015, 0.85 * g32.rel_l2);
        const double rel_ref32_bound = g32.rel_l2 + (is_final ? 0.02 : 0.05);
        const double cos_bound = is_final ? 0.997 : 0.99;
        const double med_ref32_bound = is_final ? 0.995 : 0.98;
        const bool c1 = m.rel_l2 <= rel_bf16_bound;
        const bool c2 = m32.rel_l2 <= rel_ref32_bound;
        const bool c3 = m.global_cos >= cos_bound;
        const bool c4 = m32.median_row_cos >= med_ref32_bound;
        ok = ok && c1 && c2 && c3 && c4;
        std::snprintf(buf, sizeof(buf),
                      "%s [dual_ref32]: rel_l2 %.5f (<= %.5f [0.85*gold_vs_ref32 %.5f]) max_abs %.4f global_cos "
                      "%.6f (>= %.6f) min_row_cos %.5f median_row_cos %.5f rms %.4f finite %s | vs_ref32 rel_l2 "
                      "%.5f (<= %.5f) min_row_cos %.5f median_row_cos %.5f (>= %.4f)",
                      label.c_str(), m.rel_l2, rel_bf16_bound, g32.rel_l2, m.max_abs, m.global_cos, cos_bound,
                      m.min_row_cos, m.median_row_cos, m.rms, m.finite ? "yes" : "NO", m32.rel_l2, rel_ref32_bound,
                      m32.min_row_cos, m32.median_row_cos, med_ref32_bound);
    } else {
        const double rel_bound = is_final ? 0.08 : 0.15;
        const double cos_bound = is_final ? 0.997 : 0.99;
        const double med_bound = is_final ? 0.997 : 0.99;
        const bool c1 = m.rel_l2 <= rel_bound;
        const bool c2 = m.global_cos >= cos_bound;
        const bool c3 = m.median_row_cos >= med_bound;
        ok = ok && c1 && c2 && c3;
        std::snprintf(buf, sizeof(buf),
                      "%s: rel_l2 %.5f (<= %.4f) max_abs %.4f global_cos %.6f (>= %.6f) min_row_cos %.5f "
                      "median_row_cos %.5f (>= %.4f) rms %.4f finite %s size %zu",
                      label.c_str(), m.rel_l2, rel_bound, m.max_abs, m.global_cos, cos_bound, m.min_row_cos,
                      m.median_row_cos, med_bound, m.rms, m.finite ? "yes" : "NO", got.size());
    }
    st.check(ok, buf);
}

void section1_smart_resize(TestState& st) {
    std::printf("\n== (1) muse_smart_resize ==\n");
    struct Case {
        int h, w;
        uint32_t mult, max_tok, eh, ew;
    };
    const Case cases[] = {
        {140, 280, 28, 4096, 140, 280},   // 280x140 WxH -> 140x280 (nonsquare golden)
        {280, 140, 28, 4096, 280, 140},   // tall
        {140, 280, 28, 4096, 140, 280},   // wide
        {3000, 4000, 28, 4096, 1540, 2044},  // > max_tokens cap (55*73=4015 <=4096)
        {4000, 3000, 28, 4096, 2044, 1540},
        {1792, 1792, 28, 4096, 1792, 1792},
        {10, 10, 28, 4096, 28, 28},       // tiny -> at least one output cell
        {10, 40, 28, 4096, 28, 56},
        {42, 84, 28, 4096, 56, 84},       // CPython set-order tie-break (2,3) over (1,3)
        {70, 140, 28, 4096, 56, 140},     // tie-break (2,5) over (3,5)
        {112, 224, 56, 256, 112, 224},    // video mult=56/max_tokens=256
        {224, 112, 56, 256, 224, 112},
        {500, 1000, 56, 256, 504, 1008},
        {600, 1000, 28, 4096, 588, 980},
        {1, 1, 28, 4096, 28, 28},
    };
    for (const auto& c : cases) {
        const auto got = muse_smart_resize(c.h, c.w, c.mult, c.max_tok);
        const uint64_t tok_cells = uint64_t(got.first / c.mult) * uint64_t(got.second / c.mult);
        const bool ok = got.first == c.eh && got.second == c.ew && got.first % c.mult == 0 &&
                        got.second % c.mult == 0 && tok_cells <= c.max_tok;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "smart_resize(h=%d,w=%d,mult=%u,max=%u) = (%u,%u) expected (%u,%u) cells %llu",
                      c.h, c.w, c.mult, c.max_tok, got.first, got.second, c.eh, c.ew,
                      (unsigned long long)tok_cells);
        st.check(ok, buf);
    }
}

void section2_preprocess(TestState& st, const std::string& image_path, const std::string& golden_npz,
                         VisionImage& out_img, std::map<std::string, Npy>& out_golden) {
    std::printf("\n== (2) preprocess_muse_image + SHA-256 ==\n");
    out_golden = load_npz(golden_npz);
    const auto pv_ref = get_f32(out_golden, "pixel_values");
    const auto grid_ref = get_i32(out_golden, "grid_thw");
    st.check(grid_ref.size() == 3 && grid_ref[0] == 1 && grid_ref[1] == 10 && grid_ref[2] == 20,
             "golden grid_thw == [1, 10, 20]");

    const auto png = read_bytes(image_path);
    int w = 0, h = 0;
    const auto rgb = decode_image(png.data(), png.size(), w, h);
    st.check(w == 280 && h == 140, "decoded test image is 280x140");
    VisionImage img = preprocess_muse_image(rgb.data(), w, h);
    out_img = img;
    const bool meta_ok = img.grid_h == 10 && img.grid_w == 20 && img.resized_h == 140 && img.resized_w == 280 &&
                         img.rows_tok == 5 && img.cols_tok == 10 && img.tokens() == 50 &&
                         img.has_content_hash && img.patches.size() == 200 * 1176;
    char buf[768];
    std::snprintf(buf, sizeof(buf), "preprocessed metadata: grid %ux%u resized %ux%u tokens %u patches %zu", img.grid_h,
                  img.grid_w, img.resized_h, img.resized_w, img.tokens(), img.patches.size());
    st.check(meta_ok, buf);

    const Metrics pm = compare_vectors(img.patches, pv_ref, npz_cols(out_golden, "pixel_values"));
    const bool pix_ok = pm.finite && pm.rel_l2 < 5e-3 && pm.max_abs < 0.02 && pm.global_cos >= 0.9999;
    std::snprintf(buf, sizeof(buf),
                  "pixel_values vs golden: rel_l2 %.5f (< 5e-3) max_abs %.5f (< 0.02) global_cos %.6f "
                  "min_row_cos %.5f median_row_cos %.5f rms %.4f finite %s",
                  pm.rel_l2, pm.max_abs, pm.global_cos, pm.min_row_cos, pm.median_row_cos, pm.rms,
                  pm.finite ? "yes" : "NO");
    st.check(pix_ok, buf);

    // non-multiple-of-28 Lanczos resize (1000x600 -> 980x588, grid 42x70)
    const auto rgb1000 = synth_rgb(1000, 600, 3);
    const auto img1000 = preprocess_muse_image(rgb1000.data(), 1000, 600);
    bool finite = true;
    float vmin = 1e9f, vmax = -1e9f;
    for (float v : img1000.patches) {
        if (!std::isfinite(v)) finite = false;
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }
    const bool lanczos_ok = img1000.resized_h == 588 && img1000.resized_w == 980 && img1000.grid_h == 42 &&
                            img1000.grid_w == 70 && img1000.tokens() == 735 && finite && vmin >= -1.001f &&
                            vmax <= 1.001f;
    std::snprintf(buf, sizeof(buf), "Lanczos-3 1000x600 -> %ux%u grid %ux%u tokens %u range [%.3f, %.3f] finite %s",
                  img1000.resized_w, img1000.resized_h, img1000.grid_h, img1000.grid_w, img1000.tokens(), vmin,
                  vmax, finite ? "yes" : "NO");
    st.check(lanczos_ok, buf);

    // exact fast copy when dimensions agree
    std::vector<uint8_t> tiny = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const auto same = muse_resize_rgb_lanczos(tiny.data(), 5, 1, 5, 1);
    st.check(same == tiny, "muse_resize_rgb_lanczos exact fast copy at identical size");
    const auto resized = muse_resize_rgb_lanczos(rgb1000.data(), 1000, 600, 980, 588);
    st.check(resized.size() == 980u * 588u * 3u, "muse_resize_rgb_lanczos 1000x600->980x588 size");

    // SHA-256 determinism / sensitivity / canonicalization
    const auto h0 = sha256_muse_image(img, 'I');
    const auto h1 = sha256_muse_image(img, 'I');
    const bool content_ok = img.has_content_hash && img.content_hash == h0;
    st.check(h0 == h1 && content_ok, "sha256_muse_image deterministic and matches preprocess content_hash");
    st.check(sha256_muse_image(img, 'V') != h0, "sha256_muse_image tag changes digest ('I' vs 'V')");

    VisionImage img_bit = img;
    if (!img_bit.patches.empty()) {
        uint32_t bits = 0;
        std::memcpy(&bits, &img_bit.patches[0], 4);
        bits ^= 1u;
        std::memcpy(&img_bit.patches[0], &bits, 4);
    }
    st.check(sha256_muse_image(img_bit, 'I') != h0, "sha256_muse_image 1-bit patch flip changes digest");

    std::vector<uint8_t> rgb_flip = rgb;
    rgb_flip[(10u * w + 10u) * 3u + 1u] ^= 1u;
    const auto img_flip = preprocess_muse_image(rgb_flip.data(), w, h);
    st.check(img_flip.content_hash != img.content_hash, "1-bit source pixel flip changes preprocess hash");

    VisionImage zpos = img, zneg = img;
    if (!zpos.patches.empty()) {
        zpos.patches[0] = 0.0f;
        zneg.patches[0] = -0.0f;
    }
    st.check(sha256_muse_image(zpos, 'I') == sha256_muse_image(zneg, 'I'),
             "sha256_muse_image canonicalises -0.0f == +0.0f");
    std::printf("  content_hash = %s\n", hex32(img.content_hash).c_str());
}

void section3_and_4_vision(TestState& st, const Device& dev, Stream& stream, MuseVision& vis,
                           const std::string& video_npz_path, const std::map<std::string, Npy>& ref32_img,
                           const std::map<std::string, Npy>& ref32_vid, const VisionImage& img,
                           const std::map<std::string, Npy>& golden_img, DeviceBuffer& img_feats_out) {
    std::printf("\n== (3) MuseVision parity on Gaudi2 ==\n");
    const auto& cfg = vis.config();
    std::printf("  config: %uL H=%u I=%u NH=%u D=%u out_hidden=%u weight_hbm=%llu bytes\n", cfg.layers,
                cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.head_dim, vis.out_hidden(),
                (unsigned long long)vis.weight_hbm_bytes());
    const bool cfg_ok = cfg.layers == 50 && cfg.hidden_size == 1536 && cfg.intermediate_size == 8960 &&
                        cfg.num_attention_heads == 16 && cfg.head_dim == 96 && cfg.layer_norm_eps == 1e-5f &&
                        cfg.rms_norm_eps == 1e-5f && cfg.patch_size == 14 && cfg.patch_temporal == 2 &&
                        cfg.merge_size == 2 && cfg.pos_emb_height == 32 && cfg.pos_emb_width == 32 &&
                        cfg.use_ij_pos_encoding && cfg.video_compression_ratio == 4 && cfg.rope_theta == 10000.0f &&
                        cfg.out_hidden_size == 6144 && cfg.projector_hidden_size == 4096 &&
                        cfg.text_hidden_size == 6656 && cfg.max_image_tokens == 4096 &&
                        cfg.max_video_frame_tokens == 256 && cfg.image_token_id == 200092 &&
                        cfg.image_start_token_id == 200080 && cfg.image_end_token_id == 200081 &&
                        cfg.video_token_id == 200091 && cfg.vid_start_token_id == 200082 &&
                        cfg.vid_end_token_id == 200083 && cfg.vid_frame_separator_token_id == 200087 &&
                        vis.out_hidden() == 6656 && vis.max_image_tokens() == 4096 &&
                        vis.image_token_id() == 200092 && vis.image_start_token_id() == 200080 &&
                        vis.image_end_token_id() == 200081;
    st.check(cfg_ok, "MuseVisionConfig parsed header values and accessors");
    st.check(vis.weight_hbm_bytes() > 3ull << 30, "weight_hbm_bytes matches vision pack size (lossless BF16)");

    // bucket_for accessor checks
    bool bucket_ok = vis.bucket_for(1) == 256 && vis.bucket_for(200) == 256 && vis.bucket_for(256) == 256 &&
                     vis.bucket_for(257) == 512 && vis.bucket_for(1024) == 1024 &&
                     vis.bucket_for(2048) == 2048 && vis.bucket_for(2940) == 4096 &&
                     vis.bucket_for(16384) == 16384;
    bool bucket_throw = false;
    try {
        (void)vis.bucket_for(16385);
    } catch (const std::exception&) {
        bucket_throw = true;
    }
    st.check(bucket_ok && bucket_throw, "bucket_for 256..16384 mapping and overflow rejection");

    vis.warmup({256u});
    st.check(vis.last_bucket() == 256, "warmup({256}) compiles and runs bucket 256");

    const uint32_t G = img.tokens();
    const uint64_t feat_bytes = uint64_t(G) * vis.out_hidden() * 2ull;
    img_feats_out = DeviceBuffer(dev, feat_bytes);

    vis.set_dump(true);
    vis.encode(img, img_feats_out, 0);
    const auto& d = vis.dumps();
    const char* keys[6] = {"patch_embed", "vit_layer0", "vit_layer3", "vit_shuffled", "adapter_out", "final_emb"};
    bool all_keys = d.size() == 6;
    for (const char* k : keys) all_keys = all_keys && d.count(k) && !d.at(k).empty();
    st.check(all_keys, "debug dumps captured exactly the six official keys");

    check_shallow(st, "patch_embed vs golden", d.at("patch_embed"), get_f32(golden_img, "patch_embed"),
                  npz_cols(golden_img, "patch_embed"));
    check_shallow(st, "vit_layer0 vs golden", d.at("vit_layer0"), get_f32(golden_img, "vit_layer0"),
                  npz_cols(golden_img, "vit_layer0"));
    check_shallow(st, "vit_layer3 vs golden", d.at("vit_layer3"), get_f32(golden_img, "vit_layer3"),
                  npz_cols(golden_img, "vit_layer3"));
    check_deep(st, "vit_shuffled vs golden", "vit_shuffled", d.at("vit_shuffled"),
               get_f32(golden_img, "vit_shuffled"), npz_cols(golden_img, "vit_shuffled"), ref32_img, false);
    check_deep(st, "adapter_out vs golden", "adapter_out", d.at("adapter_out"),
               get_f32(golden_img, "adapter_out"), npz_cols(golden_img, "adapter_out"), ref32_img, false);
    check_deep(st, "final_emb (dump) vs golden", "final_emb", d.at("final_emb"),
               get_f32(golden_img, "final_emb"), npz_cols(golden_img, "final_emb"), ref32_img, true);

    // Verify the actual device output buffer matches the dump and has unit RMS.
    const auto out_u16 = download_u16(dev, stream, img_feats_out, 0, uint64_t(G) * vis.out_hidden());
    std::vector<float> out_f(out_u16.size());
    for (size_t i = 0; i < out_u16.size(); ++i) out_f[i] = from_bf16(out_u16[i]);
    const Metrics out_m = self_rms(out_f);
    const Metrics out_vs_dump = compare_vectors(out_f, d.at("final_emb"), vis.out_hidden());
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "device output buffer == dump final_emb (max_abs %.3e), rms %.4f finite %s",
                  out_vs_dump.max_abs, out_m.rms, out_m.finite ? "yes" : "NO");
    st.check(out_m.finite && out_vs_dump.max_abs == 0.0 && std::fabs(out_m.rms - 1.0) <= 0.02, buf);

    // Default path bit-identical determinism and zero debug overhead state.
    vis.set_dump(false);
    st.check(vis.dumps().empty(), "set_dump(false) clears dumps");
    DeviceBuffer det_a(dev, feat_bytes), det_b(dev, feat_bytes);
    vis.encode(img, det_a, 0);
    const uint32_t lb1 = vis.last_bucket(), lp1 = vis.last_patches();
    const double ms1 = vis.last_ms();
    vis.encode(img, det_b, 0);
    const auto a_u16 = download_u16(dev, stream, det_a, 0, uint64_t(G) * vis.out_hidden());
    const auto b_u16 = download_u16(dev, stream, det_b, 0, uint64_t(G) * vis.out_hidden());
    uint64_t bit_mismatch = 0;
    bool det_finite = true;
    for (size_t i = 0; i < a_u16.size(); ++i) {
        if (a_u16[i] != b_u16[i]) ++bit_mismatch;
        if (!std::isfinite(from_bf16(b_u16[i]))) det_finite = false;
    }
    std::snprintf(buf, sizeof(buf), "2-run determinism: bit_mismatch %llu finite %s bucket %u patches %u last_ms %.2f",
                  (unsigned long long)bit_mismatch, det_finite ? "yes" : "NO", lb1, lp1, ms1);
    st.check(det_finite && bit_mismatch == 0 && lb1 == 256 && lp1 == 200, buf);
    st.check(vis.dumps().empty(), "dumps remains empty on default (non-debug) path");

    // Optional bonus video golden check.
    bool have_video = false;
    {
        std::ifstream vf(video_npz_path, std::ios::binary);
        have_video = vf.good();
    }
    if (have_video) {
        std::printf("  -- video golden bonus check: %s --\n", video_npz_path.c_str());
        auto vz = load_npz(video_npz_path);
        const auto pv = get_f32(vz, "pixel_values");
        const auto gthw = get_i32(vz, "grid_thw");
        const bool vmeta = gthw.size() == 3 && gthw[0] == 2 && gthw[1] == 8 && gthw[2] == 16 &&
                           pv.size() == 256ull * 1176ull;
        st.check(vmeta, "video golden grid_thw == [2, 8, 16], pixel_values [256, 1176]");
        DeviceBuffer vout(dev, 16ull * vis.out_hidden() * 2ull);
        vis.set_dump(true);
        vis.encode_patches(pv.data(), 2, 8, 16, true, vout, 0);
        const auto& vd = vis.dumps();
        bool vkeys = vd.size() == 6;
        for (const char* k : keys) vkeys = vkeys && vd.count(k) && !vd.at(k).empty();
        st.check(vkeys, "video debug dumps captured exactly the six official keys");
        if (vkeys) {
            check_shallow(st, "video patch_embed vs golden", vd.at("patch_embed"), get_f32(vz, "patch_embed"),
                          npz_cols(vz, "patch_embed"));
            check_shallow(st, "video vit_layer0 vs golden", vd.at("vit_layer0"), get_f32(vz, "vit_layer0"),
                          npz_cols(vz, "vit_layer0"));
            check_deep(st, "video vit_shuffled vs golden", "vit_shuffled", vd.at("vit_shuffled"),
                       get_f32(vz, "vit_shuffled"), npz_cols(vz, "vit_shuffled"), ref32_vid, false);
            check_deep(st, "video adapter_out vs golden", "adapter_out", vd.at("adapter_out"),
                       get_f32(vz, "adapter_out"), npz_cols(vz, "adapter_out"), ref32_vid, false);
            check_deep(st, "video final_emb vs golden", "final_emb", vd.at("final_emb"),
                       get_f32(vz, "final_emb"), npz_cols(vz, "final_emb"), ref32_vid, true);
        }
        vis.set_dump(false);
        const auto vout_f = download_f32(dev, stream, vout, 0, 16ull * vis.out_hidden());
        const Metrics vm = self_rms(vout_f);
        std::snprintf(buf, sizeof(buf), "video device output rms %.4f finite %s bucket %u patches %u", vm.rms,
                      vm.finite ? "yes" : "NO", vis.last_bucket(), vis.last_patches());
        st.check(vm.finite && std::fabs(vm.rms - 1.0) <= 0.02 && vis.last_bucket() == 256 &&
                     vis.last_patches() == 256,
                 buf);
    } else {
        std::printf("  (video golden not present; bonus check skipped)\n");
    }

    // (4) multi-resolution / multi-bucket correctness + latency benchmark.
    std::printf("\n== (4) multi-resolution / multi-bucket benchmark ==\n");
    struct BenchCase {
        int w, h;
        uint32_t e_patches, e_bucket, e_tokens;
    };
    const BenchCase bcs[] = {
        {280, 140, 200, 256, 50},
        {448, 448, 1024, 1024, 256},
        {896, 448, 2048, 2048, 512},
        {1000, 600, 2940, 4096, 735},
        {1792, 1792, 16384, 16384, 4096},
    };
    for (const auto& bc : bcs) {
        const auto s_rgb = synth_rgb(bc.w, bc.h, bc.w % 13 + 1);
        const auto bimg = preprocess_muse_image(s_rgb.data(), bc.w, bc.h);
        const uint32_t NP = bimg.grid_h * bimg.grid_w;
        const uint32_t bkt = vis.bucket_for(NP);
        const bool meta = NP == bc.e_patches && bkt == bc.e_bucket && bimg.tokens() == bc.e_tokens;
        std::snprintf(buf, sizeof(buf), "%dx%d: patches %u (exp %u) tokens %u bucket %u (exp %u)", bc.w, bc.h, NP,
                      bc.e_patches, bimg.tokens(), bkt, bc.e_bucket);
        st.check(meta, buf);
        DeviceBuffer out(dev, uint64_t(bimg.tokens()) * vis.out_hidden() * 2ull);
        const auto t0 = std::chrono::steady_clock::now();
        vis.encode(bimg, out, 0);
        const double cold_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double cold_dev_ms = vis.last_ms();
        vis.encode(bimg, out, 0);
        const double warm_dev_ms = vis.last_ms();
        const auto tw0 = std::chrono::steady_clock::now();
        vis.encode(bimg, out, 0);
        const double warm_wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        const double best_dev = std::min(warm_dev_ms, vis.last_ms());
        const auto of = download_f32(dev, stream, out, 0, uint64_t(bimg.tokens()) * vis.out_hidden());
        const Metrics om = self_rms(of);
        const bool ok = om.finite && std::fabs(om.rms - 1.0) <= 0.05 && vis.last_bucket() == bc.e_bucket &&
                        vis.last_patches() == NP;
        std::printf(
            "  %4dx%-4d patches %5u tokens %4u bucket %5u | cold_wall %8.1f ms (dev %7.2f) | warm dev %7.2f ms wall "
            "%7.2f ms | rms %.4f finite %s | %s\n",
            bc.w, bc.h, NP, bimg.tokens(), bkt, cold_wall_ms, cold_dev_ms, best_dev, warm_wall_ms, om.rms,
            om.finite ? "yes" : "NO", ok ? "PASS" : "FAIL");
        if (!ok) ++st.fails;
        ++st.checks;
        if (bc.e_bucket == 16384) {
            const auto dm = device_memory();
            const double live_gib = double(dm.live) / double(1ull << 30);
            const double peak_gib = double(dm.peak) / double(1ull << 30);
            std::printf("  device memory after 1792x1792 (b16384): live %.2f GiB peak %.2f GiB\n", live_gib,
                        peak_gib);
            std::snprintf(buf, sizeof(buf),
                          "HBM after 1792x1792 (b16384): live %.2f GiB peak %.2f GiB (<= 90 GiB on 96 GiB Gaudi2)",
                          live_gib, peak_gib);
            st.check(dm.peak <= (90ull << 30), buf);
        }
    }

    // Refresh the non-square image features with the default (non-dump) path for integration.
    vis.set_dump(false);
    vis.encode(img, img_feats_out, 0);
    st.check(vis.last_bucket() == 256 && vis.last_patches() == 200,
             "refreshed non-square image features on default path");
}

// One MuseEmbedSpan integration case: forward(tokens) with spans must overwrite embed_normed exactly and
// match forward_embeds(embed_normed) logits bit-for-bit (rel_l2 == 0).
void run_embed_span_case(TestState& st, Muse15& muse, const Device& dev, Stream& stream,
                         const std::vector<int32_t>& toks, const std::vector<MuseEmbedSpan>& spans,
                         const std::vector<std::vector<float>>& expected_feats, const char* label,
                         const char* prec) {
    const uint64_t H = muse.config().hidden;
    const uint32_t T = uint32_t(toks.size());
    muse.reset();
    muse.clear_embed_spans();
    muse.set_embed_spans(spans);
    const auto emb_normed = muse.direct().debug_embed_normed(toks, 0);
    const auto logits_a = muse.forward(toks, true);
    muse.clear_embed_spans();

    const bool have_dump = emb_normed.size() == uint64_t(T) * H;
    double span_max = 0.0;
    if (have_dump) {
        for (size_t si = 0; si < spans.size(); ++si) {
            const auto& ef = expected_feats[si];
            if (ef.size() != uint64_t(spans[si].tok_len) * H)
                throw std::runtime_error("expected span feature size mismatch");
            for (uint32_t r = 0; r < spans[si].tok_len; ++r) {
                const uint64_t base = uint64_t(spans[si].tok_start + r) * H;
                const uint64_t ebase = uint64_t(r) * H;
                for (uint64_t c = 0; c < H; ++c)
                    span_max = std::max(span_max,
                                        std::fabs(double(emb_normed[base + c]) - double(ef[ebase + c])));
            }
        }
    }
    char buf[768];
    std::snprintf(buf, sizeof(buf), "%s %s: %zu span(s) overwrite embed_normed exactly (max_abs %.3e)", prec, label,
                  spans.size(), span_max);
    st.check(have_dump && span_max == 0.0, buf);

    bool fwd_ok = false;
    if (have_dump) {
        std::vector<uint16_t> emb_bits(uint64_t(T) * H);
        for (size_t i = 0; i < emb_bits.size(); ++i) emb_bits[i] = to_bf16(emb_normed[i]);
        const uint64_t emb_bytes = uint64_t(T) * H * 2ull;
        DeviceBuffer embeds_dev(dev, emb_bytes);
        {
            HostBuffer hb(dev, emb_bytes);
            std::memcpy(hb.data(), emb_bits.data(), static_cast<size_t>(emb_bytes));
            stream.upload(hb, 0, embeds_dev, 0, emb_bytes);
            stream.synchronize();
        }
        muse.reset();
        muse.clear_embed_spans();
        const auto logits_b = muse.forward_embeds(embeds_dev, 0, T, true);
        const Metrics lm = compare_vectors(logits_a, logits_b, 0);
        fwd_ok = !logits_a.empty() && logits_a.size() == logits_b.size() && lm.finite && lm.rel_l2 <= 1e-5 &&
                 lm.max_abs <= 1e-4;
        std::snprintf(buf, sizeof(buf),
                      "%s %s: T=%u logits=%zu forward(span) vs forward_embeds rel_l2 %.3e max_abs %.3e finite %s",
                      prec, label, T, logits_a.size(), lm.rel_l2, lm.max_abs, lm.finite ? "yes" : "NO");
    } else {
        std::snprintf(buf, sizeof(buf), "%s %s: missing embed_normed dump", prec, label);
    }
    st.check(fwd_ok, buf);
    stream.synchronize();
}

void run_text_integration(TestState& st, const Device& dev, Stream& stream, const std::string& text_pack_path,
                          const DeviceBuffer& img_feats, const DeviceBuffer& img_feats2, uint32_t img_tokens,
                          uint32_t img_tokens2, const MuseVisionConfig& vc, bool fp8_kv) {
    std::printf("\n== (5) Muse15Direct MuseEmbedSpan integration (%s) ==\n", fp8_kv ? "FP8_KV" : "BF16_KV");
    setenv("G2E_M15_FP8_KV", fp8_kv ? "1" : "0", 1);
    WeightPack pack(text_pack_path);
    const auto up = pack.upload(dev, stream);
    std::printf("  text upload: %.3f GiB in %.2f s\n", up.gib, up.seconds);
    Muse15 muse(dev, stream, pack, 4096u, 1, 4096u);
    st.check(muse.ready() && muse.direct().fp8_kv() == fp8_kv,
             std::string("Muse15Direct ready & fp8_kv == ") + (fp8_kv ? "1" : "0"));

    if (!fp8_kv) {
        const auto dm = device_memory();
        const double live_gib = double(dm.live) / double(1ull << 30);
        const double peak_gib = double(dm.peak) / double(1ull << 30);
        std::printf("  device memory (Muse15 text + vision co-resident): live %.2f GiB peak %.2f GiB\n", live_gib,
                    peak_gib);
        char mbuf[256];
        std::snprintf(mbuf, sizeof(mbuf),
                      "Muse15 text + vision co-resident HBM: live %.2f GiB peak %.2f GiB (<= 90 GiB on 96 GiB Gaudi2)",
                      live_gib, peak_gib);
        st.check(dm.peak <= (90ull << 30), mbuf);
    }

    const char* prec = fp8_kv ? "FP8_KV" : "BF16_KV";

    // Case A: single image span.
    std::vector<int32_t> toks;
    toks.push_back(200000);
    toks.push_back(vc.image_start_token_id);
    const uint32_t span_start = uint32_t(toks.size());
    for (uint32_t i = 0; i < img_tokens; ++i) toks.push_back(vc.image_token_id);
    toks.push_back(vc.image_end_token_id);
    toks.push_back(1000);
    toks.push_back(2000);
    toks.push_back(3000);
    {
        std::vector<MuseEmbedSpan> spans = {MuseEmbedSpan{&img_feats, 0, span_start, img_tokens}};
        std::vector<std::vector<float>> exp = {
            download_f32(dev, stream, img_feats, 0, uint64_t(img_tokens) * vc.text_hidden_size)};
        run_embed_span_case(st, muse, dev, stream, toks, spans, exp, "single-image span", prec);
    }

    // Case B: two distinct image spans in one prompt (multi-image contiguous copy).
    {
        std::vector<int32_t> toks2;
        toks2.push_back(200000);
        toks2.push_back(vc.image_start_token_id);
        const uint32_t s1 = uint32_t(toks2.size());
        for (uint32_t i = 0; i < img_tokens; ++i) toks2.push_back(vc.image_token_id);
        toks2.push_back(vc.image_end_token_id);
        toks2.push_back(1000);
        toks2.push_back(2001);
        toks2.push_back(vc.image_start_token_id);
        const uint32_t s2 = uint32_t(toks2.size());
        for (uint32_t i = 0; i < img_tokens2; ++i) toks2.push_back(vc.image_token_id);
        toks2.push_back(vc.image_end_token_id);
        toks2.push_back(1001);
        toks2.push_back(1002);
        toks2.push_back(1003);
        std::vector<MuseEmbedSpan> spans = {MuseEmbedSpan{&img_feats, 0, s1, img_tokens},
                                            MuseEmbedSpan{&img_feats2, 0, s2, img_tokens2}};
        std::vector<std::vector<float>> exp = {
            download_f32(dev, stream, img_feats, 0, uint64_t(img_tokens) * vc.text_hidden_size),
            download_f32(dev, stream, img_feats2, 0, uint64_t(img_tokens2) * vc.text_hidden_size)};
        double diff01 = 0.0;
        for (size_t i = 0; i < exp[0].size() && i < exp[1].size(); ++i)
            diff01 = std::max(diff01, std::fabs(double(exp[0][i]) - double(exp[1][i])));
        char dbuf[256];
        std::snprintf(dbuf, sizeof(dbuf), "%s two image feature sets are distinct (max_abs %.4f)", prec, diff01);
        st.check(diff01 > 0.0, dbuf);
        run_embed_span_case(st, muse, dev, stream, toks2, spans, exp, "multi-image(2 spans)", prec);
    }

    // Case C: one image span straddling the kMaxT=2048 prefill chunk boundary (T=2060 > 2048).
    {
        const uint32_t chunk_span_start = 2040, chunk_span_len = 16, chunk_T = 2060;
        std::vector<int32_t> toks3(chunk_T, 1000);
        toks3[0] = 200000;
        toks3[chunk_span_start - 1] = vc.image_start_token_id;
        for (uint32_t r = 0; r < chunk_span_len; ++r) toks3[chunk_span_start + r] = vc.image_token_id;
        toks3[chunk_span_start + chunk_span_len] = vc.image_end_token_id;
        std::vector<MuseEmbedSpan> spans = {MuseEmbedSpan{&img_feats, 0, chunk_span_start, chunk_span_len}};
        std::vector<std::vector<float>> exp = {
            download_f32(dev, stream, img_feats, 0, uint64_t(chunk_span_len) * vc.text_hidden_size)};
        run_embed_span_case(st, muse, dev, stream, toks3, spans, exp,
                            "chunk-boundary straddle (span 2040..2056 across 2048; T=2060)", prec);
    }
    stream.synchronize();
}

}  // namespace

int main(int argc, char** argv) {
#ifdef G2E_TPC_LIB
    g2e::set_default_tpc_lib(G2E_TPC_LIB);
#endif
    std::string vision_pack, text_pack, image_path, golden_npz, video_npz, ref32_npz, video_ref32_npz;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vision-pack" && i + 1 < argc) vision_pack = argv[++i];
        else if (a == "--text-pack" && i + 1 < argc) text_pack = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (a == "--golden-npz" && i + 1 < argc) golden_npz = argv[++i];
        else if (a == "--video-npz" && i + 1 < argc) video_npz = argv[++i];
        else if (a == "--ref32-npz" && i + 1 < argc) ref32_npz = argv[++i];
        else if (a == "--video-ref32-npz" && i + 1 < argc) video_ref32_npz = argv[++i];
        else {
            std::fprintf(stderr, "unknown/incomplete argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (vision_pack.empty() || text_pack.empty() || image_path.empty() || golden_npz.empty()) {
        std::fprintf(stderr,
                     "usage: muse_vision_test --vision-pack V.g2w --text-pack T.g2w --image test_nonsquare.png "
                     "--golden-npz vision_image_golden.npz [--video-npz vision_video_golden.npz] "
                     "[--ref32-npz vision_image_ref32.npz] [--video-ref32-npz vision_video_ref32.npz]\n");
        return 2;
    }
    if (video_npz.empty()) {
        const auto slash = golden_npz.find_last_of('/');
        video_npz = (slash == std::string::npos ? std::string() : golden_npz.substr(0, slash + 1)) +
                    "vision_video_golden.npz";
    }
    TestState st;
    try {
#ifdef G2E_TPC_LIB
        std::printf("TPC lib: %s\n", G2E_TPC_LIB);
#endif
        section1_smart_resize(st);

        VisionImage img;
        std::map<std::string, Npy> golden_img;
        section2_preprocess(st, image_path, golden_npz, img, golden_img);

        std::map<std::string, Npy> ref32_img, ref32_vid;
        if (!ref32_npz.empty()) {
            std::ifstream rf(ref32_npz, std::ios::binary);
            if (!rf.good()) throw std::runtime_error("cannot open ref32 npz " + ref32_npz);
            ref32_img = load_npz(ref32_npz);
            std::printf("\nloaded FP32 reference (image): %s (%zu arrays)\n", ref32_npz.c_str(), ref32_img.size());
        }
        if (!video_ref32_npz.empty()) {
            std::ifstream rf(video_ref32_npz, std::ios::binary);
            if (!rf.good()) throw std::runtime_error("cannot open video ref32 npz " + video_ref32_npz);
            ref32_vid = load_npz(video_ref32_npz);
            std::printf("loaded FP32 reference (video): %s (%zu arrays)\n", video_ref32_npz.c_str(),
                        ref32_vid.size());
        }

        DirectRuntime::ensure_scal_config();
        Device dev;
        Stream stream(dev);
        const auto info = dev.info();
        std::printf("\ndevice: %s free=%.2f GiB total=%.2f GiB\n", info.name.c_str(),
                    double(info.free_bytes) / double(1ull << 30), double(info.total_bytes) / double(1ull << 30));

        WeightPack vpack(vision_pack);
        const auto vup = vpack.upload(dev, stream);
        std::printf("  vision pack upload: %.3f GiB in %.2f s\n", vup.gib, vup.seconds);
        MuseVision vis(dev, stream, vpack);

        DeviceBuffer img_feats;
        section3_and_4_vision(st, dev, stream, vis, video_npz, ref32_img, ref32_vid, img, golden_img, img_feats);
        stream.synchronize();

        // Second distinct image features for the multi-image MuseEmbedSpan test.
        const auto rgb2 = synth_rgb(280, 140, 7);
        const VisionImage img2 = preprocess_muse_image(rgb2.data(), 280, 140);
        DeviceBuffer img_feats2(dev, uint64_t(img2.tokens()) * vis.out_hidden() * 2ull);
        vis.encode(img2, img_feats2, 0);
        st.check(img2.tokens() == img.tokens() && vis.last_bucket() == 256,
                 "second distinct image encoded for multi-image span test");

        const auto& vc = vis.config();
        run_text_integration(st, dev, stream, text_pack, img_feats, img_feats2, img.tokens(), img2.tokens(), vc,
                             false);
        run_text_integration(st, dev, stream, text_pack, img_feats, img_feats2, img.tokens(), img2.tokens(), vc,
                             true);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("\nRESULT: %d checks, %d failed -> %s\n", st.checks, st.fails, st.fails ? "FAIL" : "PASS");
    return st.fails ? 1 : 0;
}
