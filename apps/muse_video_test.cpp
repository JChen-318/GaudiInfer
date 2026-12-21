// Muse-Glimmer-1.5-30B canonical video input verification:
//   (1) canonical frame sampling and timestamp formatting edge cases
//   (2) frame-list preprocessing + MP4 decoding vs vision_video_golden.npz, SHA-256 checks, error paths
//   (3) expand_muse_multimodal_tokens unit tests (mixed image + video framing, delimiters, errors)
//   (4) Gaudi2 vision encoder video golden parity, chunked multi-group parity/isolation/speedup
#include "g2e/muse_video.hpp"
#include "g2e/muse_vision.hpp"
#include "g2e/numeric.hpp"
#include "g2e/runtime.hpp"
#include "g2e/vision.hpp"
#include "g2e/weights.hpp"
#include "server/muse_vision_cache.hpp"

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
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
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

std::vector<float> get_f32(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    if (it->second.kind != 'f' || it->second.width != 4)
        throw std::runtime_error("golden not float32: " + name);
    std::vector<float> v(it->second.raw.size() / sizeof(float));
    std::memcpy(v.data(), it->second.raw.data(), it->second.raw.size());
    return v;
}

std::vector<int32_t> get_i32(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end()) throw std::runtime_error("golden missing " + name);
    if (it->second.kind != 'i' || it->second.width != 4)
        throw std::runtime_error("golden not int32: " + name);
    std::vector<int32_t> v(it->second.raw.size() / sizeof(int32_t));
    std::memcpy(v.data(), it->second.raw.data(), it->second.raw.size());
    return v;
}

uint64_t npz_cols(const std::map<std::string, Npy>& z, const std::string& name) {
    const auto it = z.find(name);
    if (it == z.end() || it->second.shape.empty()) throw std::runtime_error("bad shape " + name);
    return uint64_t(it->second.shape.back());
}

struct Metrics {
    double rel_l2 = 0, max_abs = 0, global_cos = 0, min_row_cos = 0, median_row_cos = 0, rms = 0;
    bool finite = true;
};

Metrics compare_vectors(const std::vector<float>& got, const std::vector<float>& ref, uint64_t cols = 0) {
    Metrics m;
    if (got.size() != ref.size()) {
        m.finite = false;
        return m;
    }
    if (got.empty()) {
        m.global_cos = m.min_row_cos = m.median_row_cos = 1.0;
        return m;
    }
    if (cols == 0) cols = got.size();
    if (cols > got.size() || got.size() % cols != 0) throw std::runtime_error("compare invalid cols");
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

template <typename Fn>
bool throws_invalid(Fn&& fn, std::string* msg = nullptr) {
    try {
        fn();
    } catch (const std::invalid_argument& e) {
        if (msg) *msg = e.what();
        return true;
    } catch (const std::exception& e) {
        if (msg) *msg = std::string("wrong exception: ") + e.what();
        return false;
    }
    return false;
}

template <typename Fn>
bool throws_any(Fn&& fn, std::string* msg = nullptr) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (msg) *msg = e.what();
        return true;
    }
    return false;
}

std::vector<uint16_t> download_u16(const Device& dev, Stream& stream, const DeviceBuffer& buf,
                                   uint64_t byte_off, uint64_t elems) {
    const uint64_t bytes = elems * 2ull;
    if (byte_off > buf.size() || bytes > buf.size() - byte_off)
        throw std::runtime_error("download out of bounds");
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

std::vector<float> download_f32(const Device& dev, Stream& stream, const DeviceBuffer& buf,
                                uint64_t byte_off, uint64_t elems) {
    const auto bits = download_u16(dev, stream, buf, byte_off, elems);
    std::vector<float> out(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) out[i] = from_bf16(bits[i]);
    return out;
}

std::vector<float> make_patches(uint32_t grid_t, uint32_t np, uint64_t k, uint32_t seed) {
    std::vector<float> p(static_cast<size_t>(uint64_t(grid_t) * np * k));
    uint32_t s = seed;
    for (size_t i = 0; i < p.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (static_cast<float>(s >> 8) / 8388608.0f) * 0.75f;
    }
    return p;
}

std::vector<uint8_t> make_audio_only_wav() {
    const uint32_t rate = 8000;
    const uint32_t data_bytes = 1600;
    std::vector<uint8_t> w(44 + data_bytes, 0);
    auto put32 = [&](size_t off, uint32_t v) {
        for (int i = 0; i < 4; ++i) w[off + size_t(i)] = uint8_t(v >> (8 * i));
    };
    auto put16 = [&](size_t off, uint16_t v) {
        w[off] = uint8_t(v);
        w[off + 1] = uint8_t(v >> 8);
    };
    std::memcpy(w.data(), "RIFF", 4);
    put32(4, 36 + data_bytes);
    std::memcpy(w.data() + 8, "WAVE", 4);
    std::memcpy(w.data() + 12, "fmt ", 4);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, rate);
    put32(28, rate * 2);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(w.data() + 36, "data", 4);
    put32(40, data_bytes);
    return w;
}

// ---- (1) canonical sampling and timestamp formatting ---------------------------------------------
void test_sampling_and_timestamps(TestState& st) {
    std::printf("\n== (1) muse_sample_video_indices / muse_format_video_timestamp ==\n");
    {
        const auto p = muse_sample_video_indices(1, 1.0);
        st.check(p.frame_indices == std::vector<uint32_t>({0, 0}) && p.pair_timestamps.size() == 1 &&
                     p.pair_timestamps[0] == 0.0,
                 "F=1 -> [0,0], ts {0.0}");
    }
    {
        const auto p = muse_sample_video_indices(4, 2.0);
        st.check(p.frame_indices == std::vector<uint32_t>({0, 1, 2, 3}) &&
                     p.pair_timestamps == std::vector<double>({0.0, 1.0}),
                 "4f@2fps -> idx {0,1,2,3}, ts {0,1}");
    }
    {
        const auto p = muse_sample_video_indices(5, 2.5);
        st.check(p.frame_indices == std::vector<uint32_t>({0, 1, 2, 4}) &&
                     p.pair_timestamps == std::vector<double>({0.0, 1.0}),
                 "5 frame odd -> idx {0,1,2,4}, ts {0,1}");
    }
    {
        const auto p = muse_sample_video_indices(300, 10.0);
        std::vector<uint32_t> exp_idx(20);
        for (uint32_t k = 0; k < 20; ++k) exp_idx[k] = uint32_t((uint64_t(k) * 299ull) / 19ull);
        bool ts_ok = p.pair_timestamps.size() == 10;
        for (size_t g = 0; ts_ok && g < 10; ++g)
            ts_ok = std::fabs(p.pair_timestamps[g] - (double(exp_idx[2 * g]) * 10.0) / 300.0) < 1e-15;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "30fps 10s -> N=%zu idx[1]=%u idx[19]=%u ts[1]=%.12f ts[9]=%.12f",
                      p.frame_indices.size(), p.frame_indices.size() > 1 ? p.frame_indices[1] : 0,
                      p.frame_indices.empty() ? 0 : p.frame_indices.back(),
                      p.pair_timestamps.size() > 1 ? p.pair_timestamps[1] : 0.0,
                      p.pair_timestamps.empty() ? 0.0 : p.pair_timestamps.back());
        st.check(p.frame_indices == exp_idx && ts_ok && p.frame_indices.size() == 20 &&
                     p.frame_indices[1] == 15 && p.frame_indices[19] == 299 &&
                     std::fabs(p.pair_timestamps[1] - 1.0333333333333334) < 1e-15 &&
                     std::fabs(p.pair_timestamps[9] - 9.433333333333334) < 1e-15,
                 buf);
    }
    {
        const auto p = muse_sample_video_indices(18000, 600.0);
        std::vector<uint32_t> exp_idx(600);
        for (uint32_t k = 0; k < 600; ++k)
            exp_idx[k] = uint32_t((uint64_t(k) * 17999ull) / 599ull);
        bool ts_ok = p.pair_timestamps.size() == 300;
        for (size_t g = 0; ts_ok && g < 300; ++g)
            ts_ok = std::fabs(p.pair_timestamps[g] - (double(exp_idx[2 * g]) * 600.0) / 18000.0) < 1e-12;
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "30fps 10min capped at 600 -> N=%zu idx[1]=%u idx[last]=%u ts[1]=%.6f ts[299]=%.6f",
                      p.frame_indices.size(), p.frame_indices.size() > 1 ? p.frame_indices[1] : 0,
                      p.frame_indices.empty() ? 0 : p.frame_indices.back(),
                      p.pair_timestamps.size() > 1 ? p.pair_timestamps[1] : 0.0,
                      p.pair_timestamps.empty() ? 0.0 : p.pair_timestamps.back());
        st.check(p.frame_indices == exp_idx && ts_ok && p.frame_indices.size() == 600 &&
                     p.frame_indices.front() == 0 && p.frame_indices.back() == 17999 &&
                     p.pair_timestamps.size() == 300 && p.pair_timestamps[1] == 2.0,
                 buf);
    }
    {
        const auto p = muse_sample_video_indices(6, 0.2);
        st.check(p.frame_indices == std::vector<uint32_t>({0, 5}) && p.pair_timestamps.size() == 1 &&
                     p.pair_timestamps[0] == 0.0,
                 "short clip D=0.2s -> N=2 idx {0,5}");
    }
    {
        const auto p = muse_sample_video_indices(std::numeric_limits<uint32_t>::max(), 1e300, 2.0, 600);
        st.check(p.frame_indices.size() == 600 && p.frame_indices.front() == 0 &&
                     p.frame_indices.back() <= std::numeric_limits<uint32_t>::max() &&
                     p.pair_timestamps.size() == 300,
                 "huge frame_count/duration -> capped N=600");
    }
    {
        bool ok = true;
        std::string msg;
        ok &= throws_invalid([] { muse_sample_video_indices(0, 1.0); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 0.0); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, -1.0); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, std::numeric_limits<double>::quiet_NaN()); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, std::numeric_limits<double>::infinity()); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, 0.0); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, -2.0); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, std::numeric_limits<double>::infinity()); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, 2.0, 600, 1); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, 2.0, 600, 3); }, &msg);
        ok &= throws_invalid([] { muse_sample_video_indices(4, 1.0, 2.0, 1, 2); }, &msg);
        st.check(ok, "invalid sampling arguments throw std::invalid_argument");
    }
    const std::string z0 = muse_format_video_timestamp(0.0);
    const std::string zn = muse_format_video_timestamp(-0.0);
    const std::string one = muse_format_video_timestamp(1.0);
    const std::string half = muse_format_video_timestamp(1.25);
    const std::string hmm = muse_format_video_timestamp(12.34);
    st.check(z0 == "Time: 0.0s" && zn == "Time: 0.0s",
             "timestamp 0.0 / -0.0 -> \"Time: 0.0s\" (-0.0 canonicalized)");
    st.check(one == "Time: 1.0s", "timestamp 1.0 -> \"Time: 1.0s\"");
    st.check(half == "Time: 1.2s" || half == "Time: 1.3s", "timestamp 1.25 fixed-1 -> " + half);
    st.check(hmm == "Time: 12.3s", "timestamp 12.34 fixed-1 -> \"Time: 12.3s\"");
}

// ---- (2) preprocess, decode, SHA-256 and error handling ------------------------------------------
void test_sha256(TestState& st) {
    const std::vector<float> base = {1.0f, -0.0f, 0.1f, -0.5f, 123.25f, 0.0f, -0.0f};
    const auto h0 = sha256_muse_video_group(8, 16, 112, 224, 8, base.data(), base.size(), 'V');
    const auto h1 = sha256_muse_video_group(8, 16, 112, 224, 8, base.data(), base.size(), 'V');
    st.check(h0 == h1, "sha256_muse_video_group deterministic");
    st.check(hex32(h0) == "47cbad24f01dca5745f1d2b0985f679d1360a65844e21f1607f4aac74da3dfd7",
             "sha256_muse_video_group known FIPS-180-4 digest: " + hex32(h0));
    std::vector<float> flip = base;
    uint32_t bits = 0;
    std::memcpy(&bits, &flip[2], 4);
    bits ^= 1u;
    std::memcpy(&flip[2], &bits, 4);
    st.check(sha256_muse_video_group(8, 16, 112, 224, 8, flip.data(), flip.size(), 'V') != h0,
             "sha256_muse_video_group 1-bit patch flip changes digest");
    std::vector<float> zpos = base, zneg = base;
    zpos[1] = 0.0f;
    zneg[1] = -0.0f;
    st.check(sha256_muse_video_group(8, 16, 112, 224, 8, zpos.data(), zpos.size(), 'V') ==
                 sha256_muse_video_group(8, 16, 112, 224, 8, zneg.data(), zneg.size(), 'V'),
             "sha256_muse_video_group -0.0f == +0.0f canonicalization");
    const auto hi = sha256_muse_video_group(8, 16, 112, 224, 8, base.data(), base.size(), 'I');
    st.check(hi != h0 && hex32(hi) == "c359c9f7e79243b3aa6607a05337e64c044a6ab4d3f62760bab56ce20ca56fc0",
             "sha256_muse_video_group 'V' vs 'I' tag separation: I=" + hex32(hi));
    bool null_throws =
        throws_invalid([] { (void)sha256_muse_video_group(8, 16, 112, 224, 8, nullptr, 4, 'V'); });
    st.check(null_throws, "sha256_muse_video_group null pointer with non-zero length throws");
}

void test_preprocess_and_decode(TestState& st, const std::string& golden_dir) {
    std::printf("\n== (2) preprocess_muse_video_frames / decode_muse_video_bytes / SHA-256 / errors ==\n");
    const auto npz = load_npz(golden_dir + "/vision_video_golden.npz");
    const auto pv_ref = get_f32(npz, "pixel_values");
    const auto grid = get_i32(npz, "grid_thw");
    st.check(grid.size() == 3 && grid[0] == 2 && grid[1] == 8 && grid[2] == 16 &&
                 pv_ref.size() == 256u * 1176u,
             "golden grid_thw == [2,8,16], pixel_values [256,1176]");

    std::vector<std::vector<uint8_t>> rgb_storage;
    std::vector<const uint8_t*> ptrs;
    for (int i = 0; i < 4; ++i) {
        const auto png = read_bytes(golden_dir + "/test_video_frame_" + std::to_string(i) + ".png");
        int w = 0, h = 0;
        rgb_storage.push_back(decode_image(png.data(), png.size(), w, h));
        char buf[128];
        std::snprintf(buf, sizeof(buf), "frame %d decodes to 224x112", i);
        st.check(w == 224 && h == 112, buf);
    }
    for (auto& r : rgb_storage) ptrs.push_back(r.data());

    const auto vid = preprocess_muse_video_frames(ptrs, 224, 112, {0.0, 1.0});
    st.check(vid.grid_t == 2 && vid.grid_h == 8 && vid.grid_w == 16 && vid.resized_h == 112 &&
                 vid.resized_w == 224 && vid.tokens_per_group == 8 && vid.total_tokens() == 16 &&
                 vid.patches.size() == 256u * 1176u && vid.group_hashes.size() == 2 &&
                 vid.pair_timestamps == std::vector<double>({0.0, 1.0}),
             "preprocess metadata grid_t=2 grid=8x16 resized=112x224 tokens/group=8 total=16 ts={0,1}");
    const Metrics pm = compare_vectors(vid.patches, pv_ref);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "preprocess pixel_values vs golden: max_abs=%.9g rel_l2=%.9g global_cos=%.9f finite=%s",
                  pm.max_abs, pm.rel_l2, pm.global_cos, pm.finite ? "yes" : "NO");
    st.check(pm.finite && pm.max_abs == 0.0, buf);

    const auto vid_default = preprocess_muse_video_frames(ptrs, 224, 112);
    st.check(vid_default.pair_timestamps == std::vector<double>({0.0, 1.0}) &&
                 vid_default.patches == vid.patches,
             "default pair_timestamps (fps=2.0) -> {0,1}, identical patches");

    const std::vector<const uint8_t*> odd_ptrs = {ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[0]};
    const auto vid_odd = preprocess_muse_video_frames(odd_ptrs, 224, 112, {0.0, 1.0, 2.0});
    const size_t group_floats = 8u * 16u * 1176u;
    bool odd_ok = vid_odd.grid_t == 3 && vid_odd.tokens_per_group == 8 &&
                  vid_odd.pair_timestamps == std::vector<double>({0.0, 1.0, 2.0}) &&
                  vid_odd.patches.size() == 3 * group_floats && vid_odd.group_hashes.size() == 3;
    if (odd_ok) {
        const float* g2 = vid_odd.patches.data() + 2 * group_floats;
        const size_t slice = 3u * 14u * 14u;
        for (size_t tok = 0; tok < 8u * 16u && odd_ok; ++tok) {
            const float* p = g2 + tok * 1176u;
            for (size_t j = 0; j < slice; ++j)
                if (p[j] != p[slice + j]) {
                    odd_ok = false;
                    break;
                }
        }
    }
    st.check(odd_ok, "odd frame count (5) pads final frame into pair 2, 3 groups, timestamps preserved");

    const auto h0 = sha256_muse_video_group(8, 16, 112, 224, 8, vid.patches.data(), group_floats, 'V');
    const auto h1 = sha256_muse_video_group(8, 16, 112, 224, 8, vid.patches.data() + group_floats,
                                            group_floats, 'V');
    st.check(vid.group_hashes[0] == h0 && vid.group_hashes[1] == h1 && h0 != h1,
             "preprocess per-group hashes match sha256_muse_video_group(..., 'V')");

    const auto vid16 = preprocess_muse_video_frames(ptrs, 224, 112, {}, 256, 14, 2, 2, 16);
    st.check(vid16.grid_h == 8 && vid16.grid_w == 16 && vid16.tokens_per_group == 2 &&
                 vid16.grid_h % 8 == 0 && vid16.grid_w % 8 == 0,
             "vcr=16 (pool factor 4) aligned grid 8x16 tokens/group=2");

    bool pre_errors = true;
    std::string msg;
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames({}, 224, 112); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames({nullptr}, 224, 112); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 0, 112); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 224, -1); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 224, 112, {}, 256, 14, 2, 1); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 224, 112, {}, 256, 14, 2, 2, 3); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 224, 112, {}, 256, 14, 2, 2, 0); }, &msg);
    pre_errors &= throws_invalid([&] { preprocess_muse_video_frames(ptrs, 224, 112, {0.0}); }, &msg);
    pre_errors &= throws_invalid(
        [&] { preprocess_muse_video_frames(ptrs, 224, 112, {}, 256, 14, 2, 2, 4, 0.0); }, &msg);
    st.check(pre_errors, "invalid preprocess inputs throw std::invalid_argument");

    // decode_muse_video_bytes golden MP4
    const auto mp4 = read_bytes(golden_dir + "/test_video.mp4");
    const auto dv = decode_muse_video_bytes(mp4.data(), mp4.size());
    std::snprintf(buf, sizeof(buf),
                  "golden MP4: grid_t=%u grid=%ux%u tokens/group=%u total=%u ts=[%.3f,%.3f] patches=%zu",
                  dv.grid_t, dv.grid_h, dv.grid_w, dv.tokens_per_group, dv.total_tokens(),
                  dv.pair_timestamps.size() > 0 ? dv.pair_timestamps[0] : -1.0,
                  dv.pair_timestamps.size() > 1 ? dv.pair_timestamps[1] : -1.0, dv.patches.size());
    st.check(dv.grid_t == 2 && dv.grid_h == 8 && dv.grid_w == 16 && dv.tokens_per_group == 8 &&
                 dv.total_tokens() == 16 && dv.resized_h == 112 && dv.resized_w == 224 &&
                 dv.pair_timestamps == std::vector<double>({0.0, 1.0}) &&
                 dv.patches.size() == 256u * 1176u && dv.group_hashes.size() == 2,
             buf);
    const Metrics dm = compare_vectors(dv.patches, pv_ref);
    std::snprintf(buf, sizeof(buf),
                  "golden MP4 pixel_values vs golden: rel_l2=%.9g global_cos=%.9f max_abs=%.9g finite=%s",
                  dm.rel_l2, dm.global_cos, dm.max_abs, dm.finite ? "yes" : "NO");
    st.check(dm.finite && dm.global_cos >= 0.99, buf);
    const auto dh0 = sha256_muse_video_group(8, 16, 112, 224, 8, dv.patches.data(), group_floats, 'V');
    const auto dh1 = sha256_muse_video_group(8, 16, 112, 224, 8, dv.patches.data() + group_floats,
                                             group_floats, 'V');
    st.check(dv.group_hashes[0] == dh0 && dv.group_hashes[1] == dh1 && dh0 != dh1,
             "decoded MP4 per-group hashes match sha256_muse_video_group(..., 'V')");

    // Synthetic 5-minute 1080p 30fps (9000 source frames, 600 sampled) MP4: unblocks long videos by
    // scaling inside ffmpeg after select and budgeting raw RGB bytes from post-scale dimensions.
    {
        std::string out_dir;
        if (const char* env = std::getenv("OUT"); env && *env) out_dir = env;
        else out_dir = std::filesystem::temp_directory_path().string();
        const std::string five_min_path = out_dir + "/tmp_5min_1080p.mp4";
        struct CleanupFile {
            std::string path;
            ~CleanupFile() {
                if (!path.empty()) std::remove(path.c_str());
            }
        } cleanup{five_min_path};
        std::string ffmpeg_bin = "ffmpeg";
        if (const char* env = std::getenv("G2E_FFMPEG_BIN"); env && *env) ffmpeg_bin = env;
        const std::string cmd = "\"" + ffmpeg_bin +
                                "\" -y -v error -f lavfi -i color=c=blue:s=1920x1080:r=30:d=300 "
                                "-c:v libx264 -preset ultrafast -crf 28 -g 300 -bf 0 -pix_fmt yuv420p \"" +
                                five_min_path + "\"";
        const auto g0 = std::chrono::steady_clock::now();
        const int gen_rc = std::system(cmd.c_str());
        const double gen_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        std::error_code fec;
        const uint64_t gen_bytes = std::filesystem::file_size(five_min_path, fec);
        const bool gen_ok = gen_rc == 0 && !fec && gen_bytes > 0;
        char b5[768];
        std::snprintf(b5, sizeof(b5),
                      "synthetic 5-min 1080p30 source generated: rc=%d bytes=%llu wall=%.2fs", gen_rc,
                      static_cast<unsigned long long>(fec ? 0 : gen_bytes), gen_s);
        st.check(gen_ok, b5);
        if (gen_ok) {
            const auto mp4_5 = read_bytes(five_min_path);
            const auto d0 = std::chrono::steady_clock::now();
            const auto dv5 = decode_muse_video_bytes(mp4_5.data(), mp4_5.size());
            const double dec_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
            const auto exp_dims = muse_smart_resize(1080, 1920, 14u * 2u * 2u, 256u);
            const uint64_t patch_dim = 2ull * 3ull * 14ull * 14ull;
            const uint64_t exp_patches =
                uint64_t(dv5.grid_t) * dv5.grid_h * dv5.grid_w * patch_dim;
            bool ts_mono = true;
            for (size_t i = 1; i < dv5.pair_timestamps.size(); ++i)
                if (!(dv5.pair_timestamps[i] > dv5.pair_timestamps[i - 1])) ts_mono = false;
            const bool ts_ok = dv5.pair_timestamps.size() == 300 && ts_mono &&
                               dv5.pair_timestamps.front() == 0.0 &&
                               dv5.pair_timestamps.back() > 299.0 &&
                               dv5.pair_timestamps.back() <= 300.0;
            bool values_ok = dv5.patches.size() == exp_patches && exp_patches > 0;
            for (size_t i = 0; values_ok && i < dv5.patches.size(); i += 4099) {
                const float x = dv5.patches[i];
                if (!std::isfinite(x) || x < -1.0001f || x > 1.0001f) values_ok = false;
            }
            const uint64_t gfloats = uint64_t(dv5.grid_h) * dv5.grid_w * patch_dim;
            const bool hashes_ok =
                dv5.group_hashes.size() == 300 && gfloats > 0 &&
                dv5.group_hashes.front() ==
                    sha256_muse_video_group(dv5.grid_h, dv5.grid_w, dv5.resized_h, dv5.resized_w,
                                            dv5.tokens_per_group, dv5.patches.data(), gfloats, 'V') &&
                dv5.group_hashes.back() ==
                    sha256_muse_video_group(dv5.grid_h, dv5.grid_w, dv5.resized_h, dv5.resized_w,
                                            dv5.tokens_per_group,
                                            dv5.patches.data() + size_t(299u * gfloats), gfloats, 'V');
            const bool meta_ok =
                dv5.grid_t == 300 && dv5.grid_h > 0 && dv5.grid_w > 0 &&
                dv5.resized_h == exp_dims.first && dv5.resized_w == exp_dims.second &&
                dv5.resized_h == dv5.grid_h * 14u && dv5.resized_w == dv5.grid_w * 14u &&
                dv5.tokens_per_group == (dv5.grid_h / 4u) * (dv5.grid_w / 4u) &&
                dv5.total_tokens() == 300u * dv5.tokens_per_group;
            std::snprintf(b5, sizeof(b5),
                          "5-min 1080p30 MP4 -> grid_t=%u grid=%ux%u resized=%ux%u tokens/group=%u "
                          "total=%u ts=[%.3f..%.3f] patches=%zu (%.1f MiB) decode_wall=%.2fs gen_wall=%.2fs",
                          dv5.grid_t, dv5.grid_h, dv5.grid_w, dv5.resized_h, dv5.resized_w,
                          dv5.tokens_per_group, dv5.total_tokens(),
                          dv5.pair_timestamps.empty() ? -1.0 : dv5.pair_timestamps.front(),
                          dv5.pair_timestamps.empty() ? -1.0 : dv5.pair_timestamps.back(),
                          dv5.patches.size(),
                          double(dv5.patches.size() * sizeof(float)) / double(1ull << 20), dec_s, gen_s);
            st.check(meta_ok && ts_ok && values_ok && hashes_ok && dec_s < 60.0, b5);
        }
    }

    // Decode error paths: empty, null, corrupt, audio-only, oversize, invalid options.
    bool dec_errors = true;
    msg.clear();
    const uint8_t dummy = 0;
    dec_errors &= throws_any([&] { (void)decode_muse_video_bytes(&dummy, 0); }, &msg);
    dec_errors &= throws_any([&] { (void)decode_muse_video_bytes(nullptr, 4); }, &msg);
    std::vector<uint8_t> corrupt(256);
    for (size_t i = 0; i < corrupt.size(); ++i) corrupt[i] = uint8_t((i * 131u + 17u) & 0xffu);
    dec_errors &= throws_any([&] { (void)decode_muse_video_bytes(corrupt.data(), corrupt.size()); }, &msg);
    const auto wav = make_audio_only_wav();
    dec_errors &= throws_any([&] { (void)decode_muse_video_bytes(wav.data(), wav.size()); }, &msg);
    {
        MuseVideoDecodeOptions o;
        o.max_encoded_bytes = 32;
        dec_errors &=
            throws_any([&] { (void)decode_muse_video_bytes(mp4.data(), mp4.size(), o); }, &msg);
    }
    {
        MuseVideoDecodeOptions o;
        o.video_compression_ratio = 3;
        dec_errors &=
            throws_invalid([&] { (void)decode_muse_video_bytes(mp4.data(), mp4.size(), o); }, &msg);
    }
    st.check(dec_errors, "decode_muse_video_bytes rejects empty/null/corrupt/audio-only/oversize/options");
}

// ---- (3) expand_muse_multimodal_tokens framing ----------------------------------------------------
void test_expand_multimodal(TestState& st) {
    std::printf("\n== (3) expand_muse_multimodal_tokens ==\n");
    using namespace g2e::server;
    constexpr int32_t kImg = 200092, kImgStart = 200080, kImgEnd = 200081;
    constexpr int32_t kVid = 200091, kVidStart = 200082, kVidEnd = 200083, kVidSep = 200087;

    // Existing Phase 3a helper remains intact.
    {
        std::vector<std::pair<uint32_t, uint32_t>> spans;
        const auto out = expand_muse_chat_tokens({10, kImg, 20, kImg, 30}, {2u, 3u}, kImg, kImgStart,
                                                 kImgEnd, spans);
        st.check(out == std::vector<int32_t>({10, kImgStart, kImg, kImg, kImgEnd, 20, kImgStart, kImg,
                                              kImg, kImg, kImgEnd, 30}) &&
                     spans == std::vector<std::pair<uint32_t, uint32_t>>({{2, 2}, {7, 3}}),
                 "expand_muse_chat_tokens legacy behavior preserved");
    }
    // Text-only / image-only parity.
    {
        std::vector<MuseExpandedMediaSpan> spans = {MuseExpandedMediaSpan{1, 2, true, 0, 0}};
        const auto out = expand_muse_multimodal_tokens({1, 2, 3}, {}, {}, kImg, kImgStart, kImgEnd,
                                                       kVid, kVidStart, kVidEnd, kVidSep, spans);
        st.check(out == std::vector<int32_t>({1, 2, 3}) && spans.empty(),
                 "multimodal text-only identical, clears spans");
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> old_spans;
        const std::vector<int32_t> rendered = {10, kImg, 20, kImg, 30};
        const auto old_out =
            expand_muse_chat_tokens(rendered, {2u, 3u}, kImg, kImgStart, kImgEnd, old_spans);
        std::vector<MuseExpandedMediaSpan> spans;
        const auto new_out = expand_muse_multimodal_tokens(rendered, {2u, 3u}, {}, kImg, kImgStart,
                                                           kImgEnd, kVid, kVidStart, kVidEnd, kVidSep,
                                                           spans);
        bool spans_ok = spans.size() == old_spans.size();
        for (size_t i = 0; spans_ok && i < spans.size(); ++i)
            spans_ok = !spans[i].is_video && spans[i].media_idx == uint32_t(i) && spans[i].group_idx == 0 &&
                       spans[i].tok_start == old_spans[i].first && spans[i].tok_len == old_spans[i].second;
        st.check(new_out == old_out && spans_ok, "multimodal image-only matches expand_muse_chat_tokens");
    }
    // Single video, one temporal group.
    {
        MuseVideoExpandDesc v;
        v.tokens_per_group = 4;
        v.group_timestamp_tokens = {{700, 701, 702}};
        std::vector<MuseExpandedMediaSpan> spans;
        const auto out = expand_muse_multimodal_tokens({5, kVid, 6}, {}, {v}, kImg, kImgStart, kImgEnd,
                                                       kVid, kVidStart, kVidEnd, kVidSep, spans);
        const std::vector<int32_t> exp = {5, kVidStart, 700, 701, 702, kVid, kVid, kVid, kVid,
                                          kVidEnd, 6};
        st.check(out == exp && spans.size() == 1 &&
                     spans[0] == MuseExpandedMediaSpan{5, 4, true, 0, 0},
                 "single video 1 group framing + span excludes delimiters/timestamps");
    }
    // 6 temporal groups (delimiters/seps/spans).
    {
        MuseVideoExpandDesc v;
        v.tokens_per_group = 3;
        for (uint32_t g = 0; g < 6; ++g) v.group_timestamp_tokens.push_back({int32_t(800 + g * 10), int32_t(g)});
        std::vector<MuseExpandedMediaSpan> spans;
        const auto out = expand_muse_multimodal_tokens({kVid, 0}, {}, {v}, kImg, kImgStart, kImgEnd,
                                                       kVid, kVidStart, kVidEnd, kVidSep, spans);
        size_t expected_len = 1 + 1 + 1 + 6 * (2 + 3) + 5;
        bool ok = out.size() == expected_len && spans.size() == 6;
        size_t cursor = 1;  // after vid_start
        for (size_t g = 0; ok && g < 6; ++g) {
            if (out[cursor] != int32_t(800 + g * 10) || out[cursor + 1] != int32_t(g)) ok = false;
            cursor += 2;
            const uint32_t gstart = uint32_t(cursor);
            for (uint32_t t = 0; t < 3; ++t)
                if (out[cursor + t] != kVid) ok = false;
            ok = ok && spans[g] == MuseExpandedMediaSpan{gstart, 3, true, 0, uint32_t(g)};
            cursor += 3;
            if (g + 1 < 6) {
                if (out[cursor] != kVidSep) ok = false;
                ++cursor;
            }
        }
        ok = ok && out[cursor] == kVidEnd && out[cursor + 1] == 0;  // trailing text token
        st.check(ok, "video 6 groups: 5 separators, timestamps, 6 sorted spans, exact framing");
    }
    // Mixed left-to-right [img0, vid0(2g), img1, vid1(3g)].
    {
        MuseVideoExpandDesc v0, v1;
        v0.tokens_per_group = 2;
        v0.group_timestamp_tokens = {{11, 12}, {13}};
        v1.tokens_per_group = 4;
        v1.group_timestamp_tokens = {{21}, {22, 23}, {24}};
        const std::vector<int32_t> rendered = {10, kImg, 20, kVid, 30, kImg, 40, kVid, 50};
        std::vector<MuseExpandedMediaSpan> spans;
        const auto out = expand_muse_multimodal_tokens(rendered, {3u, 2u}, {v0, v1}, kImg, kImgStart,
                                                       kImgEnd, kVid, kVidStart, kVidEnd, kVidSep,
                                                       spans);
        std::vector<int32_t> exp;
        std::vector<MuseExpandedMediaSpan> exp_spans;
        auto emit = [&](int32_t tok) { exp.push_back(tok); };
        emit(10);
        emit(kImgStart);
        exp_spans.push_back({uint32_t(exp.size()), 3, false, 0, 0});
        for (int i = 0; i < 3; ++i) emit(kImg);
        emit(kImgEnd);
        emit(20);
        emit(kVidStart);
        emit(11);
        emit(12);
        exp_spans.push_back({uint32_t(exp.size()), 2, true, 0, 0});
        for (int i = 0; i < 2; ++i) emit(kVid);
        emit(kVidSep);
        emit(13);
        exp_spans.push_back({uint32_t(exp.size()), 2, true, 0, 1});
        for (int i = 0; i < 2; ++i) emit(kVid);
        emit(kVidEnd);
        emit(30);
        emit(kImgStart);
        exp_spans.push_back({uint32_t(exp.size()), 2, false, 1, 0});
        for (int i = 0; i < 2; ++i) emit(kImg);
        emit(kImgEnd);
        emit(40);
        emit(kVidStart);
        emit(21);
        exp_spans.push_back({uint32_t(exp.size()), 4, true, 1, 0});
        for (int i = 0; i < 4; ++i) emit(kVid);
        emit(kVidSep);
        emit(22);
        emit(23);
        exp_spans.push_back({uint32_t(exp.size()), 4, true, 1, 1});
        for (int i = 0; i < 4; ++i) emit(kVid);
        emit(kVidSep);
        emit(24);
        exp_spans.push_back({uint32_t(exp.size()), 4, true, 1, 2});
        for (int i = 0; i < 4; ++i) emit(kVid);
        emit(kVidEnd);
        emit(50);
        bool spans_ok = spans == exp_spans;
        for (size_t i = 0; spans_ok && i < spans.size(); ++i) {
            const auto& s = spans[i];
            const int32_t expected_tok = s.is_video ? kVid : kImg;
            for (uint32_t j = 0; j < s.tok_len; ++j)
                if (out[s.tok_start + j] != expected_tok) spans_ok = false;
            if (i > 0 && s.tok_start < spans[i - 1].tok_start + spans[i - 1].tok_len) spans_ok = false;
        }
        st.check(out == exp && spans_ok,
                 "mixed [img, vid(2g), img, vid(3g)] exact left-to-right tokens/spans, delimiters excluded");
    }
    // Odd number of groups (3) and pre-tokenized timestamp arrays with multiple tokens.
    {
        MuseVideoExpandDesc v;
        v.tokens_per_group = 5;
        v.group_timestamp_tokens = {{1, 2, 3}, {4}, {5, 6}};
        std::vector<MuseExpandedMediaSpan> spans;
        const auto out = expand_muse_multimodal_tokens({kVid, 99}, {}, {v}, kImg, kImgStart, kImgEnd,
                                                       kVid, kVidStart, kVidEnd, kVidSep, spans);
        bool ok = spans.size() == 3 &&
                  out.size() == size_t(1 + 3 + 5 + 1 + 1 + 5 + 1 + 2 + 5 + 1 + 1);
        for (size_t g = 0; ok && g < 3; ++g) {
            ok = spans[g].is_video && spans[g].media_idx == 0 && spans[g].group_idx == uint32_t(g) &&
                 spans[g].tok_len == 5;
            for (uint32_t j = 0; ok && j < 5; ++j) ok = ok && (out[spans[g].tok_start + j] == kVid);
        }
        st.check(ok, "odd 3-group video with multi-token timestamps exact length/spans");
    }
    // Error paths.
    {
        MuseVideoExpandDesc good;
        good.tokens_per_group = 2;
        good.group_timestamp_tokens = {{1}};
        std::vector<MuseExpandedMediaSpan> spans;
        bool ok = true;
        std::string msg;
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kImg}, {}, {}, kImg, kImgStart, kImgEnd, kVid,
                                                    kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {}, kImg, kImgStart, kImgEnd, kVid,
                                                    kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kImg}, {0u}, {}, kImg, kImgStart, kImgEnd, kVid,
                                                    kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        MuseVideoExpandDesc vid_in_ts = good;
        vid_in_ts.group_timestamp_tokens = {{1, kVid, 2}};
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {vid_in_ts}, kImg, kImgStart, kImgEnd,
                                                    kVid, kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        MuseVideoExpandDesc zero_tpg = good;
        zero_tpg.tokens_per_group = 0;
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {zero_tpg}, kImg, kImgStart, kImgEnd,
                                                    kVid, kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        MuseVideoExpandDesc empty_ts = good;
        empty_ts.group_timestamp_tokens.clear();
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {empty_ts}, kImg, kImgStart, kImgEnd,
                                                    kVid, kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({}, {}, {}, kImg, kImgStart, kImgEnd, kImg, kImgStart,
                                                    kImgEnd, kVidSep, spans);
            },
            &msg);
        MuseVideoExpandDesc bad_ts = good;
        bad_ts.group_timestamp_tokens = {{1, kImg, 2}};
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {bad_ts}, kImg, kImgStart, kImgEnd, kVid,
                                                    kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        MuseVideoExpandDesc bad_ts_v = good;
        bad_ts_v.group_timestamp_tokens = {{1, kVid}};
        ok &= throws_invalid(
            [&] {
                (void)expand_muse_multimodal_tokens({kVid}, {}, {bad_ts_v}, kImg, kImgStart, kImgEnd,
                                                    kVid, kVidStart, kVidEnd, kVidSep, spans);
            },
            &msg);
        st.check(ok, "expand_muse_multimodal_tokens error paths throw std::invalid_argument");
    }
}

// ---- (4) Gaudi2 vision encoder tests --------------------------------------------------------------
void test_gpu_golden(TestState& st, const Device& dev, Stream& stream, MuseVision& vis,
                     const std::string& golden_dir, const std::map<std::string, Npy>& vz) {
    std::printf("\n== (4a) MuseVision video golden parity (Gaudi2) ==\n");
    const auto pv = get_f32(vz, "pixel_values");
    const auto grid = get_i32(vz, "grid_thw");
    st.check(grid.size() == 3 && grid[0] == 2 && grid[1] == 8 && grid[2] == 16 &&
                 pv.size() == 256ull * 1176ull,
             "golden grid_thw==[2,8,16], pixel_values [256,1176]");

    const uint32_t out_tokens = 16;
    DeviceBuffer vout(dev, uint64_t(out_tokens) * vis.out_hidden() * 2ull);
    vis.set_dump(true);
    vis.encode_patches(pv.data(), 2, 8, 16, true, vout, 0);
    const auto& vd = vis.dumps();
    const char* keys[6] = {"patch_embed", "vit_layer0", "vit_layer3",
                           "vit_shuffled", "adapter_out", "final_emb"};
    bool keys_ok = vd.size() == 6;
    for (const char* k : keys) keys_ok = keys_ok && vd.count(k) && !vd.at(k).empty();
    st.check(keys_ok, "dumps() has exactly the six official keys");
    st.check(vis.video_pooled_dump().size() == 64ull * 1536ull,
             "video_pooled_dump() size == 64*1536");

    auto print_m = [](const char* label, const Metrics& m) {
        std::printf("    %-14s rel_l2 %.6f max_abs %.5f global_cos %.6f min_row %.6f median_row %.6f rms %.5f finite %s\n",
                    label, m.rel_l2, m.max_abs, m.global_cos, m.min_row_cos, m.median_row_cos, m.rms,
                    m.finite ? "yes" : "NO");
    };
    const Metrics m_pe = compare_vectors(vd.at("patch_embed"), get_f32(vz, "patch_embed"),
                                         npz_cols(vz, "patch_embed"));
    print_m("patch_embed", m_pe);
    st.check(m_pe.finite && m_pe.rel_l2 <= 0.015 && m_pe.global_cos >= 0.9995,
             "video patch_embed vs golden rel_l2<=0.015 global_cos>=0.9995");

    const Metrics m_l0 = compare_vectors(vd.at("vit_layer0"), get_f32(vz, "vit_layer0"),
                                         npz_cols(vz, "vit_layer0"));
    print_m("vit_layer0", m_l0);
    st.check(m_l0.finite && m_l0.rel_l2 <= 0.015 && m_l0.global_cos >= 0.9995,
             "video vit_layer0 vs golden rel_l2<=0.015 global_cos>=0.9995");

    const Metrics m_pool = compare_vectors(vis.video_pooled_dump(), get_f32(vz, "video_pooled"),
                                           npz_cols(vz, "video_pooled"));
    print_m("video_pooled", m_pool);
    st.check(m_pool.finite && m_pool.rel_l2 <= 0.15 && m_pool.global_cos >= 0.99,
             "video video_pooled vs golden rel_l2<=0.15 global_cos>=0.99");

    const Metrics m_sh = compare_vectors(vd.at("vit_shuffled"), get_f32(vz, "vit_shuffled"),
                                         npz_cols(vz, "vit_shuffled"));
    print_m("vit_shuffled", m_sh);
    st.check(m_sh.finite && m_sh.rel_l2 <= 0.15 && m_sh.global_cos >= 0.99,
             "video vit_shuffled vs golden rel_l2<=0.15 global_cos>=0.99");

    const Metrics m_ad = compare_vectors(vd.at("adapter_out"), get_f32(vz, "adapter_out"),
                                         npz_cols(vz, "adapter_out"));
    print_m("adapter_out", m_ad);
    st.check(m_ad.finite && m_ad.rel_l2 <= 0.15 && m_ad.global_cos >= 0.99,
             "video adapter_out vs golden rel_l2<=0.15 global_cos>=0.99");

    const Metrics m_fin = compare_vectors(vd.at("final_emb"), get_f32(vz, "final_emb"),
                                          npz_cols(vz, "final_emb"));
    print_m("final_emb", m_fin);
    st.check(m_fin.finite && m_fin.rel_l2 <= 0.08 && m_fin.global_cos >= 0.997 &&
                 m_fin.median_row_cos >= 0.997 && std::fabs(m_fin.rms - 1.0) <= 0.02,
             "video final_emb vs golden rel_l2<=0.08 global_cos>=0.997 median_row_cos>=0.997 |rms-1|<=0.02");

    const auto out_f = download_f32(dev, stream, vout, 0, uint64_t(out_tokens) * vis.out_hidden());
    const Metrics md = compare_vectors(out_f, vd.at("final_emb"), vis.out_hidden());
    st.check(md.finite && md.max_abs == 0.0, "device output buffer == dump final_emb (max_abs==0)");
    std::printf("    golden video last_bucket=%u last_patches=%u last_ms=%.2f\n", vis.last_bucket(),
                vis.last_patches(), vis.last_ms());

    vis.set_dump(false);
    st.check(vis.dumps().empty() && vis.video_pooled_dump().empty(),
             "set_dump(false) clears dumps and video_pooled_dump");

    // Non-dump deterministic golden parity: two independent runs must be bit-identical and match golden.
    {
        const uint64_t out_elems = uint64_t(out_tokens) * vis.out_hidden();
        DeviceBuffer nd1(dev, out_elems * 2ull);
        DeviceBuffer nd2(dev, out_elems * 2ull);
        vis.set_dump(false);
        vis.encode_patches(pv.data(), 2, 8, 16, true, nd1, 0);
        vis.encode_patches(pv.data(), 2, 8, 16, true, nd2, 0);
        const auto bits1 = download_u16(dev, stream, nd1, 0, out_elems);
        const auto bits2 = download_u16(dev, stream, nd2, 0, out_elems);
        uint64_t bit_diff = 0;
        for (size_t i = 0; i < bits1.size(); ++i)
            if (bits1[i] != bits2[i]) ++bit_diff;
        const auto nd_f = download_f32(dev, stream, nd1, 0, out_elems);
        const Metrics m_nd = compare_vectors(nd_f, get_f32(vz, "final_emb"), vis.out_hidden());
        print_m("nondump_final", m_nd);
        char nd_buf[768];
        std::snprintf(nd_buf, sizeof(nd_buf),
                      "non-dump 2-run bit_diff %llu, final_emb vs golden rel_l2 %.6f max_abs %.5f "
                      "global_cos %.6f min_row %.6f median_row %.6f rms %.5f finite %s",
                      (unsigned long long)bit_diff, m_nd.rel_l2, m_nd.max_abs, m_nd.global_cos,
                      m_nd.min_row_cos, m_nd.median_row_cos, m_nd.rms, m_nd.finite ? "yes" : "NO");
        st.check(bit_diff == 0 && m_nd.finite && m_nd.rel_l2 <= 0.08 && m_nd.global_cos >= 0.997 &&
                     m_nd.median_row_cos >= 0.997 && std::fabs(m_nd.rms - 1.0) <= 0.02,
                 nd_buf);
        st.check(vis.dumps().empty() && vis.video_pooled_dump().empty(),
                 "non-dump encode leaves dumps empty");
    }

    // End-to-end: decode_muse_video_bytes(test_video.mp4) -> MuseVision::encode_patches -> final_emb.
    std::printf("\n== (4b) MP4 decode -> Vision encode end-to-end ==\n");
    const auto mp4 = read_bytes(golden_dir + "/test_video.mp4");
    const auto dv = decode_muse_video_bytes(mp4.data(), mp4.size());
    st.check(dv.grid_t == 2 && dv.grid_h == 8 && dv.grid_w == 16 && dv.tokens_per_group == 8 &&
                 dv.total_tokens() == 16 && dv.patches.size() == 256u * 1176u,
             "decoded test_video.mp4 metadata for end-to-end encode");
    DeviceBuffer e2e_out(dev, uint64_t(dv.total_tokens()) * vis.out_hidden() * 2ull);
    vis.encode_patches(dv.patches.data(), dv.grid_t, dv.grid_h, dv.grid_w, true, e2e_out, 0);
    const auto e2e_f = download_f32(dev, stream, e2e_out, 0,
                                    uint64_t(dv.total_tokens()) * vis.out_hidden());
    const Metrics em = compare_vectors(e2e_f, get_f32(vz, "final_emb"), vis.out_hidden());
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "MP4 decode -> encode final_emb vs golden: rel_l2 %.6f max_abs %.5f global_cos %.6f "
                  "median_row_cos %.6f rms %.5f finite %s",
                  em.rel_l2, em.max_abs, em.global_cos, em.median_row_cos, em.rms,
                  em.finite ? "yes" : "NO");
    st.check(em.finite && em.global_cos >= 0.90, buf);
    vis.set_dump(false);
}

void test_gpu_chunked(TestState& st, const Device& dev, Stream& stream, MuseVision& vis,
                      double chunked_rel_l2_tol) {
    std::printf("\n== (4c) Chunked multi-group video ViT parity / isolation / speedup ==\n");
    const auto& vc = vis.config();
    const uint32_t pf = uint32_t(std::lround(std::sqrt(double(vc.video_compression_ratio))));
    const uint32_t mult = pf * vc.merge_size;
    struct Case {
        const char* name;
        uint32_t gt, gh, gw;
    };
    const Case cases[2] = {
        {"grid_t=8 8x16 NP=128", 8u, 8u, 16u},
        {"grid_t=6 32x32 NP=1024", 6u, 32u, 32u},
    };
    for (int ci = 0; ci < 2; ++ci) {
        const auto& c = cases[ci];
        const uint32_t NP = c.gh * c.gw;
        const uint32_t G_per = (c.gh / mult) * (c.gw / mult);
        const uint64_t K = uint64_t(vc.patch_temporal) * 3ull * uint64_t(vc.patch_size) * uint64_t(vc.patch_size);
        const auto patches = make_patches(c.gt, NP, K, 1234u + uint32_t(ci) * 77u);
        const uint64_t out_elems = uint64_t(c.gt) * G_per * vis.out_hidden();
        DeviceBuffer out_chunk(dev, out_elems * 2ull);
        DeviceBuffer out_single(dev, out_elems * 2ull);
        vis.set_dump(false);
        vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_chunk, 0, 16384u);
        const uint32_t chunk_bucket = vis.last_bucket();
        const uint32_t chunk_patches = vis.last_patches();
        vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_single, 0, 1u);
        const uint32_t single_bucket = vis.last_bucket();
        const uint32_t single_patches = vis.last_patches();
        std::printf("  -- %s: chunked bucket=%u patches=%u | single bucket=%u patches=%u --\n",
                    c.name, chunk_bucket, chunk_patches, single_bucket, single_patches);
        st.check(chunk_patches == c.gt * NP && single_patches == c.gt * NP,
                 std::string(c.name) + " last_patches telemetry equals grid_t*NP");

        const auto f_chunk = download_f32(dev, stream, out_chunk, 0, out_elems);
        const auto f_single = download_f32(dev, stream, out_single, 0, out_elems);
        const Metrics m = compare_vectors(f_chunk, f_single, vis.out_hidden());
        char buf[768];
        std::snprintf(buf, sizeof(buf),
                      "%s chunked vs single: rel_l2 %.6f (tol %.4f) max_abs %.5f global_cos %.6f "
                      "min_row %.6f median_row %.6f rms %.5f finite %s",
                      c.name, m.rel_l2, chunked_rel_l2_tol, m.max_abs, m.global_cos, m.min_row_cos,
                      m.median_row_cos, m.rms, m.finite ? "yes" : "NO");
        st.check(m.finite && m.rel_l2 <= chunked_rel_l2_tol && m.global_cos >= 0.99, buf);

        // Warm both paths, then measure device latency.
        vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_chunk, 0, 16384u);
        vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_single, 0, 1u);
        const int reps_chunk = 4;
        const int reps_single = ci == 0 ? 4 : 3;
        double sum_chunk = 0, sum_single = 0, best_chunk = 1e30, best_single = 1e30;
        for (int r = 0; r < reps_chunk; ++r) {
            vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_chunk, 0, 16384u);
            const double t = vis.last_ms();
            sum_chunk += t;
            best_chunk = std::min(best_chunk, t);
        }
        for (int r = 0; r < reps_single; ++r) {
            vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_single, 0, 1u);
            const double t = vis.last_ms();
            sum_single += t;
            best_single = std::min(best_single, t);
        }
        const double avg_chunk = sum_chunk / reps_chunk;
        const double avg_single = sum_single / reps_single;
        std::printf("    speedup %s: chunked avg %.2f ms (best %.2f) | single avg %.2f ms (best %.2f) | "
                    "speedup avg %.2fx best %.2fx\n",
                    c.name, avg_chunk, best_chunk, avg_single, best_single,
                    avg_chunk > 0 ? avg_single / avg_chunk : 0.0,
                    best_chunk > 0 ? best_single / best_chunk : 0.0);
        st.check(avg_chunk > 0.0 && avg_single > 0.0, std::string(c.name) + " latency telemetry finite");

        // Cross-group isolation: perturb group 1, all other groups must be bit-identical.
        auto pert = patches;
        const size_t group_floats = size_t(NP) * size_t(K);
        for (size_t i = 0; i < group_floats; ++i)
            pert[group_floats + i] = -pert[group_floats + i] + 0.25f;
        DeviceBuffer out_orig(dev, out_elems * 2ull);
        DeviceBuffer out_pert(dev, out_elems * 2ull);
        vis.encode_patches(patches.data(), c.gt, c.gh, c.gw, true, out_orig, 0, 16384u);
        vis.encode_patches(pert.data(), c.gt, c.gh, c.gw, true, out_pert, 0, 16384u);
        const auto bits_orig = download_u16(dev, stream, out_orig, 0, out_elems);
        const auto bits_pert = download_u16(dev, stream, out_pert, 0, out_elems);
        const uint64_t g_elems = uint64_t(G_per) * vis.out_hidden();
        uint64_t other_diff = 0, group1_diff = 0;
        for (uint32_t g = 0; g < c.gt; ++g) {
            const size_t base = size_t(g) * size_t(g_elems);
            for (uint64_t j = 0; j < g_elems; ++j) {
                if (bits_orig[base + size_t(j)] != bits_pert[base + size_t(j)]) {
                    if (g == 1) ++group1_diff;
                    else ++other_diff;
                }
            }
        }
        std::snprintf(buf, sizeof(buf),
                      "%s cross-group isolation (perturb group 1): other_groups bit_diff %llu, "
                      "group1 bit_diff %llu",
                      c.name, (unsigned long long)other_diff, (unsigned long long)group1_diff);
        st.check(other_diff == 0 && group1_diff > 0, buf);
    }
}

std::string find_default_golden_dir() {
    std::vector<std::filesystem::path> candidates;
    if (const char* env = std::getenv("G2E_MUSE_GOLDEN_DIR"); env && *env)
        candidates.push_back(std::filesystem::path(env));
    const std::filesystem::path here = std::filesystem::path(__FILE__);
    candidates.push_back(here.parent_path().parent_path() / "tests" / "muse_golden");
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    if (!ec) candidates.push_back(cwd / "tests" / "muse_golden");
    for (const auto& c : candidates) {
        std::error_code cec;
        if (std::filesystem::exists(c / "vision_video_golden.npz", cec) && !cec) return c.string();
    }
    return candidates.front().string();
}

}  // namespace

int main(int argc, char** argv) {
#ifdef G2E_TPC_LIB
    g2e::set_default_tpc_lib(G2E_TPC_LIB);
#endif
    bool cpu_only = false;
    std::string vision_pack, golden_dir;
    double chunked_rel_l2_tol = 1e-4;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--cpu-only") cpu_only = true;
            else if (a == "--vision-pack") vision_pack = next();
            else if (a == "--golden-dir") golden_dir = next();
            else if (a == "--chunked-rel-l2-tol") chunked_rel_l2_tol = std::stod(next());
            else {
                std::fprintf(stderr, "unknown/incomplete argument: %s\n", a.c_str());
                return 2;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "argument error: %s\n", e.what());
        return 2;
    }
    if (!std::isfinite(chunked_rel_l2_tol) || chunked_rel_l2_tol < 0.0) {
        std::fprintf(stderr, "invalid --chunked-rel-l2-tol\n");
        return 2;
    }
    if (golden_dir.empty()) golden_dir = find_default_golden_dir();
    {
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path(golden_dir) / "vision_video_golden.npz", ec) || ec) {
            std::fprintf(stderr, "cannot find vision_video_golden.npz in %s\n", golden_dir.c_str());
            return 2;
        }
    }
    if (!cpu_only && vision_pack.empty())
        std::printf("No --vision-pack supplied; running CPU-only checks.\n");
    const bool run_gpu = !cpu_only && !vision_pack.empty();

    TestState st;
    try {
        std::printf("Muse video verification (golden_dir=%s%s)\n", golden_dir.c_str(),
                    run_gpu ? ", Gaudi2" : ", CPU-only");
#ifdef G2E_TPC_LIB
        std::printf("TPC lib: %s\n", G2E_TPC_LIB);
#endif
        test_sampling_and_timestamps(st);
        test_sha256(st);
        test_preprocess_and_decode(st, golden_dir);
        test_expand_multimodal(st);
        if (run_gpu) {
            const auto vz = load_npz(golden_dir + "/vision_video_golden.npz");
            Device dev;
            Stream stream(dev);
            const auto info = dev.info();
            std::printf("\ndevice: %s free=%.2f GiB total=%.2f GiB\n", info.name.c_str(),
                        double(info.free_bytes) / double(1ull << 30),
                        double(info.total_bytes) / double(1ull << 30));
            WeightPack vpack(vision_pack);
            const auto vup = vpack.upload(dev, stream);
            std::printf("  vision pack upload: %.3f GiB in %.2f s\n", vup.gib, vup.seconds);
            MuseVision vis(dev, stream, vpack);
            test_gpu_golden(st, dev, stream, vis, golden_dir, vz);
            test_gpu_chunked(st, dev, stream, vis, chunked_rel_l2_tol);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("\nRESULT: %d checks, %d failed -> %s\n", st.checks, st.fails, st.fails ? "FAIL" : "PASS");
    return st.fails ? 1 : 0;
}
