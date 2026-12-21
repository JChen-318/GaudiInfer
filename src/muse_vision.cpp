#include "g2e/muse_vision.hpp"

#include "g2e/numeric.hpp"
#include "g2e/ops.hpp"

#include <perf_lib_layer_params.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2e {
namespace {

constexpr double kPi = 3.14159265358979323846;

uint64_t align128(uint64_t x) { return (x + 127) & ~uint64_t(127); }

bool env_flag_default_on(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (!env || !*env) return default_value;
    std::string v(env);
    while (!v.empty() && std::isspace(static_cast<unsigned char>(v.front()))) v.erase(v.begin());
    while (!v.empty() && std::isspace(static_cast<unsigned char>(v.back()))) v.pop_back();
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    return default_value;
}

bool env_flag_default_off(const char* name) { return env_flag_default_on(name, false); }

// Synchronize an in-flight async stream if an exception unwinds out of a double-buffered DMA loop,
// so freed/reused pinned host staging buffers can never be read by pending DMA after unwinding.
struct SyncOnThrow {
    const Stream* s;
    bool active;
    ~SyncOnThrow() {
        if (active && s) {
            try {
                s->synchronize();
            } catch (...) {
            }
        }
    }
};

uint32_t video_spatial_bucket_for(uint32_t np) {
    for (uint32_t s : {128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u})
        if (np <= s) return s;
    throw std::invalid_argument("muse vision: video too large (patches=" + std::to_string(np) + ")");
}

// ---------------------------------------------------------------------------------------------------
// CPython set-order smart_resize helpers (exact port of preprocess.h)
// ---------------------------------------------------------------------------------------------------
constexpr int32_t kSetTableSize = 8;
constexpr uint64_t kSetMask = kSetTableSize - 1;
constexpr int32_t kSetPerturbShift = 5;

inline uint64_t tuple2_hash(int32_t a, int32_t b) {
    constexpr uint64_t kPrime1 = 11400714785074694791ULL;
    constexpr uint64_t kPrime2 = 14029467366897019727ULL;
    constexpr uint64_t kPrime5 = 2870177450012600261ULL;
    uint64_t acc = kPrime5;
    for (const int32_t lane : {a, b}) {
        acc += static_cast<uint64_t>(lane) * kPrime2;
        acc = (acc << 31) | (acc >> 33);
        acc *= kPrime1;
    }
    acc += 2ULL ^ (kPrime5 ^ 3527539ULL);
    return acc == ~uint64_t{0} ? 1546275796ULL : acc;
}

struct GridCandidate {
    int32_t nph;
    int32_t npw;
};

inline int32_t grid_candidates_in_set_order(int32_t fh, int32_t ch, int32_t fw, int32_t cw,
                                            GridCandidate* out) {
    GridCandidate table[kSetTableSize];
    bool filled[kSetTableSize] = {};
    for (const int32_t nph : {fh, ch}) {
        for (const int32_t npw : {fw, cw}) {
            uint64_t perturb = tuple2_hash(nph, npw);
            uint64_t i = perturb & kSetMask;
            while (filled[i] && (table[i].nph != nph || table[i].npw != npw)) {
                perturb >>= kSetPerturbShift;
                i = (i * 5 + 1 + perturb) & kSetMask;
            }
            table[i] = GridCandidate{nph, npw};
            filled[i] = true;
        }
    }
    int32_t n = 0;
    for (int32_t i = 0; i < kSetTableSize; ++i) {
        if (filled[i]) out[n++] = table[i];
    }
    return n;
}

inline int32_t round_half_even(double x) {
    const double lower = std::floor(x);
    int64_t n = static_cast<int64_t>(lower);
    const double frac = x - lower;
    if (frac > 0.5 || (frac == 0.5 && (n % 2) != 0)) ++n;
    return static_cast<int32_t>(n);
}

// ---------------------------------------------------------------------------------------------------
// PIL-exact separable Lanczos-3 resize
// ---------------------------------------------------------------------------------------------------
constexpr int32_t kLanczosA = 3;
constexpr int32_t kResamplePrecisionBits = 22;

inline double lanczos_kernel(double x) {
    if (x == 0.0) return 1.0;
    if (x < 0.0) x = -x;
    if (x >= static_cast<double>(kLanczosA)) return 0.0;
    const double px = kPi * x;
    return (std::sin(px) / px) * (std::sin(px / kLanczosA) / (px / kLanczosA));
}

using ResampleAxis = MuseLanczosAxis;

inline MuseLanczosAxis precompute_resample_axis(int32_t in_size, int32_t out_size) {
    const double scale = static_cast<double>(in_size) / out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = kLanczosA * filterscale;

    MuseLanczosAxis ax;
    ax.ksize = static_cast<int32_t>(std::ceil(support)) * 2 + 1;
    ax.bounds.assign(static_cast<size_t>(out_size) * 2, 0);
    ax.kk.assign(static_cast<size_t>(out_size) * ax.ksize, 0);

    std::vector<double> k(static_cast<size_t>(ax.ksize), 0.0);
    for (int32_t xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        int32_t xmin = static_cast<int32_t>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int32_t xmax = static_cast<int32_t>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;

        double ww = 0.0;
        for (int32_t x = 0; x < xmax; ++x) {
            const double w = lanczos_kernel((x + xmin - center + 0.5) / filterscale);
            k[static_cast<size_t>(x)] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int32_t x = 0; x < xmax; ++x) k[static_cast<size_t>(x)] /= ww;
        }
        int32_t* out_k = ax.kk.data() + static_cast<size_t>(xx) * ax.ksize;
        for (int32_t x = 0; x < xmax; ++x) {
            const double v = k[static_cast<size_t>(x)] * (1 << kResamplePrecisionBits);
            out_k[x] = static_cast<int32_t>(v < 0 ? v - 0.5 : v + 0.5);
        }
        ax.bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
        ax.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }
    return ax;
}

inline uint8_t resample_clip8(int64_t acc) {
    const int64_t v = acc >> kResamplePrecisionBits;
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return static_cast<uint8_t>(v);
}

inline void resample_pass_x(const uint8_t* src, int32_t src_w, int32_t rows, const ResampleAxis& ax,
                            int32_t out_w, uint8_t* dst) {
    constexpr int64_t kInit = int64_t{1} << (kResamplePrecisionBits - 1);
    (void)src_w;
    for (int32_t y = 0; y < rows; ++y) {
        const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
        uint8_t* drow = dst + static_cast<size_t>(y) * out_w * 3;
        for (int32_t xx = 0; xx < out_w; ++xx) {
            const int32_t xmin = ax.bounds[static_cast<size_t>(xx) * 2 + 0];
            const int32_t xcnt = ax.bounds[static_cast<size_t>(xx) * 2 + 1];
            const int32_t* k = ax.kk.data() + static_cast<size_t>(xx) * ax.ksize;
            int64_t s0 = kInit, s1 = kInit, s2 = kInit;
            for (int32_t x = 0; x < xcnt; ++x) {
                const uint8_t* p = srow + static_cast<size_t>(xmin + x) * 3;
                s0 += static_cast<int64_t>(p[0]) * k[x];
                s1 += static_cast<int64_t>(p[1]) * k[x];
                s2 += static_cast<int64_t>(p[2]) * k[x];
            }
            drow[xx * 3 + 0] = resample_clip8(s0);
            drow[xx * 3 + 1] = resample_clip8(s1);
            drow[xx * 3 + 2] = resample_clip8(s2);
        }
    }
}

inline void transpose_rgb(const uint8_t* src, int32_t w, int32_t h, uint8_t* dst) {
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const uint8_t* p = src + (static_cast<size_t>(y) * w + x) * 3;
            uint8_t* q = dst + (static_cast<size_t>(x) * h + y) * 3;
            q[0] = p[0];
            q[1] = p[1];
            q[2] = p[2];
        }
    }
}

inline void resize_rgb_lanczos_plan_into(const uint8_t* src, const MuseLanczosPlan& plan, uint8_t* dst,
                                         MuseLanczosWorkspace* workspace) {
    if (plan.identity()) {
        if (dst != src) std::memcpy(dst, src, static_cast<size_t>(plan.src_w) * plan.src_h * 3);
        return;
    }
    MuseLanczosWorkspace local;
    MuseLanczosWorkspace& ws = workspace ? *workspace : local;
    const size_t horiz_bytes = static_cast<size_t>(plan.dst_w) * plan.src_h * 3;
    const size_t tv_bytes = static_cast<size_t>(plan.dst_w) * plan.dst_h * 3;
    if (ws.horiz.size() < horiz_bytes) ws.horiz.resize(horiz_bytes);
    if (ws.transposed.size() < horiz_bytes) ws.transposed.resize(horiz_bytes);
    if (ws.transposed_v.size() < tv_bytes) ws.transposed_v.resize(tv_bytes);
    resample_pass_x(src, plan.src_w, plan.src_h, plan.hx, plan.dst_w, ws.horiz.data());
    transpose_rgb(ws.horiz.data(), plan.dst_w, plan.src_h, ws.transposed.data());
    resample_pass_x(ws.transposed.data(), plan.src_h, plan.dst_w, plan.vx, plan.dst_h,
                    ws.transposed_v.data());
    transpose_rgb(ws.transposed_v.data(), plan.dst_h, plan.dst_w, dst);
}

inline std::vector<uint8_t> resize_rgb_lanczos_impl(const uint8_t* src, int32_t src_w, int32_t src_h,
                                                    int32_t dst_w, int32_t dst_h) {
    const MuseLanczosPlan plan = muse_prepare_lanczos_plan(src_w, src_h, dst_w, dst_h);
    std::vector<uint8_t> dst(static_cast<size_t>(dst_w) * dst_h * 3);
    muse_resize_rgb_lanczos_into(src, plan, dst.data(), nullptr);
    return dst;
}

// ---------------------------------------------------------------------------------------------------
// Self-contained FIPS-180-4 SHA-256
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
             0x5be0cd19u},
          buf_{}, buf_len_(0), total_len_(0) {}

    void update(const uint8_t* data, size_t len) {
        total_len_ += len;
        while (len > 0) {
            const size_t take = std::min<size_t>(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t bit_len = total_len_ * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) buf_[56 + i] = uint8_t(bit_len >> (56 - 8 * i));
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[size_t(i) * 4 + j] = uint8_t(h_[i] >> (24 - 8 * j));
        return out;
    }

private:
    void compress(const uint8_t* block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_;
    uint64_t total_len_;
};

void sha_update_u32le(Sha256& s, uint32_t v) {
    const uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    s.update(b, 4);
}

}  // namespace

// --------------------------------------------------------------------------------------------------------- Config
MuseVisionConfig MuseVisionConfig::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    if (j.value("model_type", std::string()) != "muse_vision")
        throw std::runtime_error("muse vision: pack model_type is not muse_vision");
    MuseVisionConfig c;
    c.layers = j.value("layers", 50u);
    c.hidden_size = j.value("hidden_size", 1536u);
    c.intermediate_size = j.value("intermediate_size", 8960u);
    c.num_attention_heads = j.value("num_attention_heads", 16u);
    if (c.num_attention_heads == 0) throw std::runtime_error("muse vision: zero attention heads");
    c.head_dim = j.value("head_dim", c.hidden_size / c.num_attention_heads);
    c.layer_norm_eps = j.value("layer_norm_eps", 1e-5);
    c.rms_norm_eps = j.value("rms_norm_eps", 1e-5);
    c.patch_size = j.value("patch_size", 14u);
    c.patch_temporal = j.value("patch_temporal", 2u);
    c.merge_size = j.value("merge_size", 2u);
    c.pos_emb_height = j.value("pos_emb_height", 32u);
    c.pos_emb_width = j.value("pos_emb_width", 32u);
    c.use_ij_pos_encoding = j.value("use_ij_pos_encoding", true);
    c.video_compression_ratio = j.value("video_compression_ratio", 4u);
    c.rope_theta = j.value("rope_theta", 10000.0);
    c.layer_types = j.value("layer_types", std::vector<std::string>{});
    c.out_hidden_size = j.value("out_hidden_size", 6144u);
    c.projector_hidden_size = j.value("projector_hidden_size", 4096u);
    c.text_hidden_size = j.value("text_hidden_size", 6656u);
    c.max_image_tokens = j.value("max_image_tokens", 4096u);
    c.max_video_frame_tokens = j.value("max_video_frame_tokens", 256u);
    c.image_token_id = j.value("image_token_id", 200092);
    c.image_start_token_id = j.value("image_start_token_id", 200080);
    c.image_end_token_id = j.value("image_end_token_id", 200081);
    c.video_token_id = j.value("video_token_id", 200091);
    c.vid_start_token_id = j.value("vid_start_token_id", 200082);
    c.vid_end_token_id = j.value("vid_end_token_id", 200083);
    c.vid_frame_separator_token_id = j.value("vid_frame_separator_token_id", 200087);
    c.video_fps = j.value("video_fps", 2.0);
    c.video_num_frames = j.value("video_num_frames", 600u);
    if (j.contains("image_mean") && j["image_mean"].is_array() && j["image_mean"].size() == 3)
        for (int i = 0; i < 3; ++i) c.image_mean[size_t(i)] = j["image_mean"][size_t(i)].get<float>();
    if (j.contains("image_std") && j["image_std"].is_array() && j["image_std"].size() == 3)
        for (int i = 0; i < 3; ++i) c.image_std[size_t(i)] = j["image_std"][size_t(i)].get<float>();
    if (c.layer_types.empty() || c.layer_types.size() != c.layers)
        throw std::runtime_error("muse vision: layer_types missing or wrong length");
    return c;
}

// --------------------------------------------------------------------------------------------------------- Preprocessing
std::pair<uint32_t, uint32_t> muse_smart_resize(int height, int width, uint32_t mult, uint32_t max_tokens) {
    if (height <= 0 || width <= 0 || mult == 0 || max_tokens == 0)
        throw std::invalid_argument("muse_smart_resize: bad dimensions/config");
    const double ph = static_cast<double>(mult);
    double ih = static_cast<double>(height) / ph;
    double iw = static_cast<double>(width) / ph;
    const double ratio = ih > 0.0 ? iw / ih : 1.0;
    if (ih * iw > static_cast<double>(max_tokens)) {
        ih = std::sqrt(static_cast<double>(max_tokens) / ratio);
        iw = ih * ratio;
    }
    GridCandidate cands[kSetTableSize];
    const int32_t nc = grid_candidates_in_set_order(static_cast<int32_t>(std::floor(ih)),
                                                    static_cast<int32_t>(std::ceil(ih)),
                                                    static_cast<int32_t>(std::floor(iw)),
                                                    static_cast<int32_t>(std::ceil(iw)), cands);
    const double aspect = static_cast<double>(height) / static_cast<double>(width);
    int32_t best_h = 0, best_w = 0;
    double best_cost = 0.0;
    bool found = false;
    for (int32_t i = 0; i < nc; ++i) {
        const int32_t nph = cands[i].nph, npw = cands[i].npw;
        if (nph < 1 || npw < 1 || static_cast<int64_t>(nph) * npw > static_cast<int64_t>(max_tokens)) continue;
        const double cost = std::abs(static_cast<double>(nph) / static_cast<double>(npw) - aspect);
        if (!found || cost < best_cost) {
            found = true;
            best_cost = cost;
            best_h = nph;
            best_w = npw;
        }
    }
    if (!found) {
        best_h = std::max(1, round_half_even(ih));
        best_w = std::max(1, round_half_even(iw));
    }
    return {static_cast<uint32_t>(best_h) * mult, static_cast<uint32_t>(best_w) * mult};
}

MuseLanczosPlan muse_prepare_lanczos_plan(int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
        throw std::invalid_argument("muse_prepare_lanczos_plan: bad dimensions");
    MuseLanczosPlan plan;
    plan.src_w = src_w;
    plan.src_h = src_h;
    plan.dst_w = dst_w;
    plan.dst_h = dst_h;
    if (!plan.identity()) {
        plan.hx = precompute_resample_axis(src_w, dst_w);
        plan.vx = precompute_resample_axis(src_h, dst_h);
    }
    return plan;
}

void muse_resize_rgb_lanczos_into(const uint8_t* src, const MuseLanczosPlan& plan, uint8_t* dst,
                                  MuseLanczosWorkspace* workspace) {
    if (!src || !dst || plan.src_w <= 0 || plan.src_h <= 0 || plan.dst_w <= 0 || plan.dst_h <= 0)
        throw std::invalid_argument("muse_resize_rgb_lanczos_into: bad buffer/dimensions");
    resize_rgb_lanczos_plan_into(src, plan, dst, workspace);
}

std::vector<uint8_t> muse_resize_rgb_lanczos(const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h) {
    if (!src || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0)
        throw std::invalid_argument("muse_resize_rgb_lanczos: bad buffer/dimensions");
    return resize_rgb_lanczos_impl(src, src_w, src_h, dst_w, dst_h);
}

std::array<uint8_t, 32> sha256_muse_image(const VisionImage& img, char tag) {
    Sha256 h;
    const uint8_t t = static_cast<uint8_t>(tag);
    h.update(&t, 1);
    sha_update_u32le(h, img.grid_h);
    sha_update_u32le(h, img.grid_w);
    sha_update_u32le(h, img.resized_h);
    sha_update_u32le(h, img.resized_w);
    sha_update_u32le(h, img.rows_tok);
    sha_update_u32le(h, img.cols_tok);
    for (float f : img.patches) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        if ((bits & 0x7fffffffu) == 0u) bits = 0u;
        sha_update_u32le(h, bits);
    }
    return h.finish();
}

VisionImage preprocess_muse_image(const uint8_t* rgb, int width, int height, uint32_t max_tokens,
                                  uint32_t patch_size, uint32_t merge_size, uint32_t patch_temporal) {
    if (!rgb || width <= 0 || height <= 0 || patch_size == 0 || merge_size == 0 || patch_temporal == 0 ||
        max_tokens == 0)
        throw std::invalid_argument("preprocess_muse_image: bad input/config");
    const uint32_t mult = patch_size * merge_size;
    const auto [rh, rw] = muse_smart_resize(height, width, mult, max_tokens);
    const auto resized = muse_resize_rgb_lanczos(rgb, width, height, static_cast<int>(rw), static_cast<int>(rh));
    VisionImage img;
    img.resized_h = rh;
    img.resized_w = rw;
    img.grid_h = rh / patch_size;
    img.grid_w = rw / patch_size;
    img.rows_tok = img.grid_h / merge_size;
    img.cols_tok = img.grid_w / merge_size;
    const uint64_t P = uint64_t(img.grid_h) * img.grid_w;
    const uint64_t C = 3, PS = patch_size, slice = C * PS * PS, K = uint64_t(patch_temporal) * slice;
    img.patches.resize(static_cast<size_t>(P * K));
    for (uint32_t py = 0; py < img.grid_h; ++py) {
        for (uint32_t px = 0; px < img.grid_w; ++px) {
            const uint64_t tok = uint64_t(py) * img.grid_w + px;
            float* dst = img.patches.data() + tok * K;
            for (uint32_t c = 0; c < 3; ++c) {
                for (uint32_t dy = 0; dy < patch_size; ++dy) {
                    const uint8_t* srow =
                        resized.data() + (static_cast<size_t>(py * patch_size + dy) * rw + px * patch_size) * 3;
                    for (uint32_t dx = 0; dx < patch_size; ++dx) {
                        const float v = (static_cast<float>(srow[dx * 3 + c]) / 255.0f - 0.5f) / 0.5f;
                        dst[(uint64_t(c) * patch_size + dy) * patch_size + dx] = v;
                    }
                }
            }
            for (uint32_t t = 1; t < patch_temporal; ++t)
                std::memcpy(dst + uint64_t(t) * slice, dst, slice * sizeof(float));
        }
    }
    img.content_hash = sha256_muse_image(img, 'I');
    img.has_content_hash = true;
    return img;
}

// --------------------------------------------------------------------------------------------------------- Encoder
MuseVision::MuseVision(const Device& device, const Stream& stream, const WeightPack& pack)
    : dev_(device), stream_(stream), w_(pack), cfg_(MuseVisionConfig::from_pack(pack)),
      staging_(std::make_unique<HostBuffer>(device, 1u << 20)) {
    if (cfg_.merge_size != 2 || cfg_.out_hidden_size != cfg_.hidden_size * 4)
        throw std::runtime_error("muse vision: unsupported merge_size/out_hidden_size");
    if (!cfg_.use_ij_pos_encoding)
        throw std::runtime_error("muse vision: only use_ij_pos_encoding=true supported");
    if (cfg_.num_attention_heads * cfg_.head_dim != cfg_.hidden_size)
        throw std::runtime_error("muse vision: hidden_size != heads * head_dim");
    if ((cfg_.head_dim / 2) % 2 != 0)
        throw std::runtime_error("muse vision: unsupported head_dim");
    for (const auto& lt : cfg_.layer_types)
        if (lt != "full_attention" && lt != "window_attention")
            throw std::runtime_error("muse vision: unknown layer_type " + lt);
    weight_hbm_bytes_ = pack.data_bytes();
    check_weights();
}

MuseVision::~MuseVision() = default;

void MuseVision::check_weights() const {
    const uint64_t E = cfg_.hidden_size, F = cfg_.intermediate_size, PH = cfg_.projector_hidden_size,
                   OH = cfg_.out_hidden_size, TH = cfg_.text_hidden_size;
    const uint64_t K = uint64_t(cfg_.patch_temporal) * 3ull * cfg_.patch_size * cfg_.patch_size;
    w_.check("patch_embed", DType::BF16, {E, K});
    w_.check("pos_embed", DType::BF16, {uint64_t(cfg_.pos_emb_height) * cfg_.pos_emb_width, E});
    w_.check("ln_pre.w", DType::BF16, {E});
    w_.check("ln_pre.b", DType::BF16, {E});
    w_.check("ln_post.w", DType::BF16, {E});
    w_.check("ln_post.b", DType::BF16, {E});
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        const std::string b = "L" + std::to_string(L) + ".";
        w_.check(b + "norm1.w", DType::BF16, {E});
        w_.check(b + "norm1.b", DType::BF16, {E});
        w_.check(b + "norm2.w", DType::BF16, {E});
        w_.check(b + "norm2.b", DType::BF16, {E});
        w_.check(b + "qkv.w", DType::BF16, {3ull * E, E});
        w_.check(b + "qkv.b", DType::BF16, {3ull * E});
        w_.check(b + "proj.w", DType::BF16, {E, E});
        w_.check(b + "proj.b", DType::BF16, {E});
        w_.check(b + "fc1.w", DType::BF16, {F, E});
        w_.check(b + "fc1.b", DType::BF16, {F});
        w_.check(b + "fc2.w", DType::BF16, {E, F});
        w_.check(b + "fc2.b", DType::BF16, {E});
    }
    w_.check("adapter.fc1", DType::BF16, {PH, OH});
    w_.check("adapter.fc2", DType::BF16, {PH, PH});
    w_.check("vision_proj", DType::BF16, {TH, PH});
}

uint32_t MuseVision::bucket_for(uint32_t patches) const {
    for (uint32_t b : {256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u})
        if (patches <= b) return b;
    throw std::invalid_argument("muse vision: image too large (patches=" + std::to_string(patches) + ")");
}

Recipe& MuseVision::recipe(uint32_t S_b, uint32_t B_b, bool is_video) {
    // Fused SDK BF16 LayerNorm fails image golden parity (vit_shuffled cos 0.9895 < 0.99,
    // final_emb rel_l2 0.102 > 0.08), so exact FP32-decomposed LayerNorm stays the default; the fused
    // variant remains available as an explicit opt-in experiment.
    const bool use_fused_ln = !is_video && env_flag_default_off("G2E_MUSE_VIT_FUSED_LN");
    const std::string key =
        is_video ? "muse_vision_S" + std::to_string(S_b) + "_B" + std::to_string(B_b) + "_vid" +
                       (dump_ ? "_dump" : "")
                 : "muse_vision_N" + std::to_string(S_b) + "_img" +
                       (use_fused_ln ? "_fusedln" : "") + (dump_ ? "_dump" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    const uint64_t E = cfg_.hidden_size, F = cfg_.intermediate_size, NH = cfg_.num_attention_heads,
                   HD = cfg_.head_dim, HALF = HD / 2, PH = cfg_.projector_hidden_size, OH = cfg_.out_hidden_size,
                   TH = cfg_.text_hidden_size, P = cfg_.patch_size, PT = cfg_.patch_temporal;
    const uint64_t K = PT * 3ull * P * P;
    const uint32_t pf = is_video ? uint32_t(std::lround(std::sqrt(double(cfg_.video_compression_ratio)))) : 1u;
    if (is_video && uint64_t(pf) * pf != cfg_.video_compression_ratio)
        throw std::runtime_error("muse vision: video_compression_ratio must be a square");

    GraphBuilder g(dev_);
    Ops o(g);
    std::map<std::string, TensorId> ids;
    auto in = [&](const std::string& name, DType dt, Shape shape) {
        if (auto it = ids.find(name); it != ids.end()) return it->second;
        return ids[name] = g.input(name, dt, std::move(shape));
    };
    auto W = [&](const std::string& name, Shape s) { return in(name, DType::BF16, std::move(s)); };
    // Exact FP32 LayerNorm composed from primitives (rounded once to BF16 at the end), matching
    // PyTorch's BF16 F.layer_norm closely (the SDK BF16 LayerNorm kernel rounds intermediates).
    auto exact_layer_norm = [&](TensorId x, const std::string& wname, const std::string& bname,
                                const std::string& nm) {
        const auto xf = o.cast(x, DType::F32, nm + "_xf");
        const auto invn = o.constant(1.0f / static_cast<float>(E), {1}, nm + "_invn");
        const auto mean = o.mul(o.reduce("sum", xf, 1, nm + "_sum"), invn, nm + "_mean");
        const auto xm = o.sub(xf, mean, nm + "_xm");
        const auto sq = o.mul(xm, xm, nm + "_sq");
        const auto var = o.mul(o.reduce("sum", sq, 1, nm + "_vs"), invn, nm + "_var");
        const auto epsc = o.constant(cfg_.layer_norm_eps, {1}, nm + "_eps");
        const auto rstd = o.unary("rsqrt", o.add(var, epsc, nm + "_veps"), nm + "_rstd");
        const auto norm = o.mul(xm, rstd, nm + "_norm");
        const auto wf = o.cast(W(wname, {E}), DType::F32, nm + "_wf");
        const auto bf = o.cast(W(bname, {E}), DType::F32, nm + "_bf");
        return o.cast(o.add(o.mul(norm, wf, nm + "_nw"), bf, nm + "_nb"), DType::BF16, nm + "_out");
    };
    // Linear + bias fused in FP32 accumulation then rounded once to BF16, matching F.linear on BF16.
    auto linear_bias = [&](TensorId x, const std::string& wname, uint64_t N, uint64_t Kdim,
                           const std::string& bname, const std::string& nm) {
        const auto y = o.linear_bf16(x, W(wname, {N, Kdim}), nm + "_gemm", DType::F32);
        const auto b = o.cast(W(bname, {N}), DType::F32, nm + "_bias_f32");
        return o.cast(o.add(y, b, nm + "_sum"), DType::BF16, nm + "_bf16");
    };
    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(HD)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    if (!is_video) {
        const uint32_t NPb = S_b;
        (void)B_b;
        const uint64_t NPool = NPb;
        if (NPool % 4 != 0) throw std::runtime_error("muse vision: bad bucket geometry");
        const uint64_t Gb = NPool / 4;

        const auto x = in("x", DType::BF16, {NPb, K});
        const auto pidx = in("pidx", DType::I32, {4 * NPb});
        const auto pw = in("pw", DType::F32, {4, NPb, 1});
        const auto cosv = in("cos", DType::F32, {NPb, 1, HALF});
        const auto sinv = in("sin", DType::F32, {NPb, 1, HALF});
        const auto win_id = in("win_id", DType::F32, {NPb});
        const auto mask_full = in("mask_full", DType::BF16, {1, 1, 1, NPb});
        const auto ones_text = in("ones_text_f32", DType::F32, {TH});
        const auto merge_idx = in("merge_idx", DType::I32, {NPb});
        auto image_ln = [&](TensorId t, const std::string& wname, const std::string& bname,
                            const std::string& nm) -> TensorId {
            if (use_fused_ln)
                return o.layer_norm(t, W(wname, {E}), W(bname, {E}), cfg_.layer_norm_eps, nm);
            return exact_layer_norm(t, wname, bname, nm);
        };

        // patch linear + bilinear position embedding (window order on device)
        const auto pe = o.linear_bf16(x, W("patch_embed", {E, K}), "patch_embed_lin");
        const auto pgf =
            o.cast(o.gather_rows(W("pos_embed", {uint64_t(cfg_.pos_emb_height) * cfg_.pos_emb_width, E}), pidx,
                                 "pos_gather"),
                   DType::F32, "pos_gf");
        const auto pos = o.reduce("sum", o.mul(o.reshape(pgf, {4, NPb, E}, "pos4"), pw, "pos_w"), 0, "pos_sum");
        const auto posb = o.cast(o.reshape(pos, {NPb, E}, "pos2"), DType::BF16, "pos_bf16");
        const auto patch_embed = o.add(pe, posb, "patch_embed_add");
        if (dump_) {
            const auto dpe = g.input("dump_patch_embed", DType::BF16, {NPb, E});
            g.op("identity", {patch_embed}, {dpe});
        }
        auto h = image_ln(patch_embed, "ln_pre.w", "ln_pre.b", "ln_pre");

        // Window additive mask [1,1,Nb,Nb] built once from win_id (-1 for padding, tile id for valid rows)
        const auto wcol = o.reshape(win_id, {NPb, 1}, "win_col");
        const auto wrow = o.reshape(win_id, {1, NPb}, "win_row");
        const auto wdiff = o.sub(wcol, wrow, "win_diff");
        const auto wabs = o.unary("abs", wdiff, "win_abs");
        const auto wone = o.constant(1.0f, {1, 1}, "win_one");
        const auto wmin = o.binary("min", wabs, wone, "win_min");
        const auto wneg = o.constant(-1.0e9f, {1, 1}, "win_neg");
        const auto win_mask = o.reshape(
            o.cast(o.mul(wmin, wneg, "win_mask_f32"), DType::BF16, "win_mask_bf16"), {1, 1, NPb, NPb}, "win_mask");

        auto rope = [&](TensorId t, const std::string& nm) {
            const auto xf = o.cast(t, DType::F32, nm + "_f32");
            const auto sp = o.split(xf, 2, {HALF, HALF}, nm + "_split");
            const auto o1 = o.sub(o.mul(sp[0], cosv, nm + "_1c"), o.mul(sp[1], sinv, nm + "_2s"), nm + "_o1");
            const auto o2 = o.add(o.mul(sp[1], cosv, nm + "_2c"), o.mul(sp[0], sinv, nm + "_1s"), nm + "_o2");
            return o.cast(o.concat({o1, o2}, 2, nm + "_cat"), DType::BF16, nm + "_bf16");
        };
        auto heads4 = [&](TensorId t, const std::string& nm) {
            return o.reshape(o.transpose(t, {1, 0, 2}, nm + "_t"), {1, NH, NPb, HD}, nm + "4");
        };

        for (uint32_t L = 0; L < cfg_.layers; ++L) {
            const std::string wb = "L" + std::to_string(L) + ".";
            const std::string p = "b" + std::to_string(L) + ".";
            const auto n1 = image_ln(h, wb + "norm1.w", wb + "norm1.b", p + "n1");
            const auto qkv = linear_bias(n1, wb + "qkv.w", 3ull * E, E, wb + "qkv.b", p + "qkv");
            const auto parts = o.split(qkv, 1, {E, E, E}, p + "qkv_s");
            const auto q3 = o.reshape(parts[0], {NPb, NH, HD}, p + "q3");
            const auto k3 = o.reshape(parts[1], {NPb, NH, HD}, p + "k3");
            const auto v3 = o.reshape(parts[2], {NPb, NH, HD}, p + "v3");
            const auto qr = rope(q3, p + "qr");
            const auto kr = rope(k3, p + "kr");
            const bool is_full = (cfg_.layer_types[L] == "full_attention");
            const auto q = heads4(qr, p + "q");
            const auto k = heads4(kr, p + "k");
            const auto v = heads4(v3, p + "v");
            const auto att = o.temp(p + "att", DType::BF16, {1, NH, NPb, HD});
            const TensorId mask = is_full ? mask_full : win_mask;
            std::vector<TensorId> ins = {q, k, v, mask, kNoTensor};
            for (int z = 0; z < 7; ++z) ins.push_back(kNoTensor);
            g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&att, 1), &sp,
                 sizeof(sp));
            const auto a2 = o.reshape(o.transpose(o.reshape(att, {NH, NPb, HD}, p + "a3"), {1, 0, 2}, p + "at"),
                                      {NPb, E}, p + "a2");
            const auto proj = linear_bias(a2, wb + "proj.w", E, E, wb + "proj.b", p + "proj");
            h = o.add(h, proj, p + "h1");
            const auto n2 = image_ln(h, wb + "norm2.w", wb + "norm2.b", p + "n2");
            const auto f1 = linear_bias(n2, wb + "fc1.w", F, E, wb + "fc1.b", p + "fc1");
            const auto act = o.gelu(f1, false, p + "gelu");
            const auto f2 = linear_bias(act, wb + "fc2.w", E, F, wb + "fc2.b", p + "fc2");
            h = o.add(h, f2, p + "h2");
            if (dump_ && (L == 0 || L == 3)) {
                const auto dl = g.input(L == 0 ? "dump_layer0" : "dump_layer3", DType::BF16, {NPb, E});
                g.op("identity", {h}, {dl});
            }
        }

        h = image_ln(h, "ln_post.w", "ln_post.b", "ln_post");
        const auto gathered = o.gather_rows(h, merge_idx, "merge_gather");  // [NPb, E]
        const auto m4 = o.reshape(gathered, {Gb, 4, E}, "merge4");
        const auto merged = o.reshape(o.transpose(m4, {0, 2, 1}, "merge_t"), {Gb, 4 * E}, "merged");
        if (dump_) {
            const auto ds = g.input("dump_shuffled", DType::BF16, {Gb, OH});
            g.op("identity", {merged}, {ds});
        }
        const auto af1 =
            o.gelu(o.linear_bf16(merged, W("adapter.fc1", {PH, OH}), "adapter_fc1"), false, "adapter_act1");
        const auto af2 =
            o.gelu(o.linear_bf16(af1, W("adapter.fc2", {PH, PH}), "adapter_fc2"), false, "adapter_act2");
        if (dump_) {
            const auto da = g.input("dump_adapter", DType::BF16, {Gb, PH});
            g.op("identity", {af2}, {da});
        }
        const auto vp = o.linear_bf16(af2, W("vision_proj", {TH, PH}), "vision_proj_out");
        const auto pn = o.cast(o.rms_norm(o.cast(vp, DType::F32, "vp_f32"), ones_text, cfg_.rms_norm_eps, false,
                                          "vp_norm"),
                               DType::BF16, "vp_bf16");
        const auto out = g.input("out", DType::BF16, {Gb, TH});
        g.op("identity", {pn}, {out});
        auto r = g.compile(key);
        return *(recipes_[key] = std::move(r));
    }

    // ---- Batched-B video graph: attention on [B_b, NH, S_b, HD], 2D linear/LN/GELU on [B_b*S_b, E] ----
    const uint64_t S = S_b, B = B_b;
    const uint64_t N_tot = B * S;
    const uint64_t NPool_tot = N_tot / (uint64_t(pf) * pf);
    if (NPool_tot % 4 != 0) throw std::runtime_error("muse vision: bad batched video bucket geometry");
    const uint64_t Gb_tot = NPool_tot / 4;

    const auto x = in("x", DType::BF16, {N_tot, K});
    const auto pidx = in("pidx", DType::I32, {4 * S});
    const auto pw = in("pw", DType::F32, {4, S, 1});
    const auto cosv = in("cos", DType::F32, {1, S, 1, HALF});
    const auto sinv = in("sin", DType::F32, {1, S, 1, HALF});
    const auto win_id = in("win_id", DType::F32, {S});
    const auto mask_full = in("mask_full", DType::BF16, {1, 1, 1, S});
    const auto ones_text = in("ones_text_f32", DType::F32, {TH});
    const auto pool_idx = in("pool_idx", DType::I32, {N_tot});
    const auto shuffle_idx = in("shuffle_idx", DType::I32, {NPool_tot});

    // patch linear + shared bilinear position embedding [1, S, E] broadcast over the batch axis
    const auto pe = o.linear_bf16(x, W("patch_embed", {E, K}), "patch_embed_lin");
    const auto pgf =
        o.cast(o.gather_rows(W("pos_embed", {uint64_t(cfg_.pos_emb_height) * cfg_.pos_emb_width, E}), pidx,
                             "pos_gather"),
               DType::F32, "pos_gf");
    const auto pos = o.reduce("sum", o.mul(o.reshape(pgf, {4, S, E}, "pos4"), pw, "pos_w"), 0, "pos_sum");
    const auto posb = o.cast(pos, DType::BF16, "pos_bf16");  // [1, S, E]
    const auto pe3 = o.reshape(pe, {B, S, E}, "pe_b3");
    const auto patch_embed = o.reshape(o.add(pe3, posb, "patch_embed_add"), {N_tot, E}, "patch_embed_2d");
    if (dump_) {
        const auto dpe = g.input("dump_patch_embed", DType::BF16, {N_tot, E});
        g.op("identity", {patch_embed}, {dpe});
    }
    // Video LayerNorm: use the SDK fused BF16 kernel, which is M-invariant across batch sizes
    // (the exact FP32 reduction decomposition above changes summation tiling with row count M).
    auto vln = [&](TensorId x, const std::string& wname, const std::string& bname, const std::string& nm) {
        return o.layer_norm(x, W(wname, {E}), W(bname, {E}), cfg_.layer_norm_eps, nm);
    };
    auto h = vln(patch_embed, "ln_pre.w", "ln_pre.b", "ln_pre");

    // Window additive mask [1,1,S,S] built once from win_id (-1 for padding, tile id for valid rows)
    const auto wcol = o.reshape(win_id, {S, 1}, "win_col");
    const auto wrow = o.reshape(win_id, {1, S}, "win_row");
    const auto wdiff = o.sub(wcol, wrow, "win_diff");
    const auto wabs = o.unary("abs", wdiff, "win_abs");
    const auto wone = o.constant(1.0f, {1, 1}, "win_one");
    const auto wmin = o.binary("min", wabs, wone, "win_min");
    const auto wneg = o.constant(-1.0e9f, {1, 1}, "win_neg");
    const auto win_mask = o.reshape(
        o.cast(o.mul(wmin, wneg, "win_mask_f32"), DType::BF16, "win_mask_bf16"), {1, 1, S, S}, "win_mask");

    auto rope = [&](TensorId t, const std::string& nm) {
        const auto xf = o.cast(t, DType::F32, nm + "_f32");
        const auto sp = o.split(xf, 3, {HALF, HALF}, nm + "_split");
        const auto o1 = o.sub(o.mul(sp[0], cosv, nm + "_1c"), o.mul(sp[1], sinv, nm + "_2s"), nm + "_o1");
        const auto o2 = o.add(o.mul(sp[1], cosv, nm + "_2c"), o.mul(sp[0], sinv, nm + "_1s"), nm + "_o2");
        return o.cast(o.concat({o1, o2}, 3, nm + "_cat"), DType::BF16, nm + "_bf16");
    };
    auto heads4 = [&](TensorId t, const std::string& nm) {
        return o.transpose(t, {0, 2, 1, 3}, nm + "_t");  // [B,S,NH,HD] -> [B,NH,S,HD]
    };

    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        const std::string wb = "L" + std::to_string(L) + ".";
        const std::string p = "b" + std::to_string(L) + ".";
        const auto n1 = vln(h, wb + "norm1.w", wb + "norm1.b", p + "n1");
        const auto qkv = linear_bias(n1, wb + "qkv.w", 3ull * E, E, wb + "qkv.b", p + "qkv");
        const auto parts = o.split(qkv, 1, {E, E, E}, p + "qkv_s");
        const auto q4 = o.reshape(parts[0], {B, S, NH, HD}, p + "q3");
        const auto k4 = o.reshape(parts[1], {B, S, NH, HD}, p + "k3");
        const auto v4 = o.reshape(parts[2], {B, S, NH, HD}, p + "v3");
        const auto qr = rope(q4, p + "qr");
        const auto kr = rope(k4, p + "kr");
        const bool is_full = (cfg_.layer_types[L] == "full_attention");
        const auto q = heads4(qr, p + "q");
        const auto k = heads4(kr, p + "k");
        const auto v = heads4(v4, p + "v");
        const auto att = o.temp(p + "att", DType::BF16, {B, NH, S, HD});
        const TensorId mask = is_full ? mask_full : win_mask;
        std::vector<TensorId> ins = {q, k, v, mask, kNoTensor};
        for (int z = 0; z < 7; ++z) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&att, 1), &sp,
             sizeof(sp));
        const auto a2 = o.reshape(o.transpose(att, {0, 2, 1, 3}, p + "at"), {N_tot, E}, p + "a2");
        const auto proj = linear_bias(a2, wb + "proj.w", E, E, wb + "proj.b", p + "proj");
        h = o.add(h, proj, p + "h1");
        const auto n2 = vln(h, wb + "norm2.w", wb + "norm2.b", p + "n2");
        const auto f1 = linear_bias(n2, wb + "fc1.w", F, E, wb + "fc1.b", p + "fc1");
        const auto act = o.gelu(f1, false, p + "gelu");
        const auto f2 = linear_bias(act, wb + "fc2.w", E, F, wb + "fc2.b", p + "fc2");
        h = o.add(h, f2, p + "h2");
        if (dump_ && (L == 0 || L == 3)) {
            const auto dl = g.input(L == 0 ? "dump_layer0" : "dump_layer3", DType::BF16, {N_tot, E});
            g.op("identity", {h}, {dl});
        }
    }

    h = vln(h, "ln_post.w", "ln_post.b", "ln_post");
    const auto gathered = o.gather_rows(h, pool_idx, "pool_gather");  // [N_tot, E]
    const auto p4 = o.reshape(o.cast(gathered, DType::F32, "pool_f32"), {NPool_tot, 4, E}, "pool4");
    const auto psum = o.reduce("sum", p4, 1, "pool_sum");
    const auto pinv = o.constant(0.25f, {1, 1, 1}, "pool_quarter");
    const auto pooled =
        o.reshape(o.cast(o.mul(psum, pinv, "pool_mean"), DType::BF16, "pool_bf16"), {NPool_tot, E}, "pooled");
    if (dump_) {
        const auto dp = g.input("dump_pooled", DType::BF16, {NPool_tot, E});
        g.op("identity", {pooled}, {dp});
    }
    const auto sg = o.gather_rows(pooled, shuffle_idx, "shuffle_gather");  // [NPool_tot, E]
    const auto s4 = o.reshape(sg, {Gb_tot, 4, E}, "shuffle4");
    const auto merged = o.reshape(o.transpose(s4, {0, 2, 1}, "shuffle_t"), {Gb_tot, 4 * E}, "shuffled");
    if (dump_) {
        const auto ds = g.input("dump_shuffled", DType::BF16, {Gb_tot, OH});
        g.op("identity", {merged}, {ds});
    }
    const auto af1 = o.gelu(o.linear_bf16(merged, W("adapter.fc1", {PH, OH}), "adapter_fc1"), false, "adapter_act1");
    const auto af2 = o.gelu(o.linear_bf16(af1, W("adapter.fc2", {PH, PH}), "adapter_fc2"), false, "adapter_act2");
    if (dump_) {
        const auto da = g.input("dump_adapter", DType::BF16, {Gb_tot, PH});
        g.op("identity", {af2}, {da});
    }
    const auto vp = o.linear_bf16(af2, W("vision_proj", {TH, PH}), "vision_proj_out");
    const auto pn = o.cast(o.rms_norm(o.cast(vp, DType::F32, "vp_f32"), ones_text, cfg_.rms_norm_eps, false,
                                      "vp_norm"),
                           DType::BF16, "vp_bf16");
    const auto out = g.input("out", DType::BF16, {Gb_tot, TH});
    g.op("identity", {pn}, {out});
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

std::vector<float> MuseVision::download_bf16_floats(const DeviceBuffer& buf, uint64_t byte_offset, uint64_t elems) {
    std::vector<float> out(static_cast<size_t>(elems));
    const uint64_t bytes = elems * 2ull;
    if (!dl_stage_) dl_stage_ = std::make_unique<HostBuffer>(dev_, 8ull << 20);
    const uint64_t chunk = dl_stage_->size();
    std::vector<uint16_t> tmp;
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t n = std::min(chunk, bytes - done);
        stream_.download(buf, byte_offset + done, *dl_stage_, 0, n);
        stream_.synchronize();
        tmp.resize(static_cast<size_t>(n / 2));
        std::memcpy(tmp.data(), dl_stage_->data(), static_cast<size_t>(n));
        for (size_t i = 0; i < tmp.size(); ++i) out[static_cast<size_t>(done / 2) + i] = from_bf16(tmp[i]);
        done += n;
    }
    return out;
}

void MuseVision::encode(const VisionImage& img, const DeviceBuffer& out_bf16, uint64_t byte_offset) {
    const uint64_t K = uint64_t(cfg_.patch_temporal) * 3ull * cfg_.patch_size * cfg_.patch_size;
    const uint64_t NP = uint64_t(img.grid_h) * img.grid_w;
    if (!NP || img.grid_h % cfg_.merge_size || img.grid_w % cfg_.merge_size ||
        img.patches.size() != NP * K)
        throw std::invalid_argument("muse vision: bad image grid / patches");
    encode_patches(img.patches.data(), 1, img.grid_h, img.grid_w, false, out_bf16, byte_offset);
}

void MuseVision::encode_patches(const float* patches_f32, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                                bool is_video, const DeviceBuffer& out_bf16, uint64_t byte_offset,
                                uint32_t max_chunk_patches) {
    video_pooled_dump_.clear();
    if (!patches_f32 || grid_t == 0 || grid_h == 0 || grid_w == 0)
        throw std::invalid_argument("muse vision: bad patches input");
    const uint64_t P = cfg_.patch_size, PT = cfg_.patch_temporal;
    const uint64_t K = PT * 3ull * P * P, E = cfg_.hidden_size, TH = cfg_.text_hidden_size, HALF = cfg_.head_dim / 2;
    const uint32_t pf = is_video ? uint32_t(std::lround(std::sqrt(double(cfg_.video_compression_ratio)))) : 1u;
    if (is_video && uint64_t(pf) * pf != cfg_.video_compression_ratio)
        throw std::runtime_error("muse vision: video_compression_ratio must be a square");
    const uint32_t MS = cfg_.merge_size;
    if (is_video) {
        if (grid_h % pf || grid_w % pf || (grid_h / pf) % MS || (grid_w / pf) % MS)
            throw std::invalid_argument("muse vision: video grid not divisible by pool*merge");
    } else if (grid_h % MS || grid_w % MS) {
        throw std::invalid_argument("muse vision: image grid not divisible by merge");
    }
    const uint64_t NP = uint64_t(grid_h) * grid_w;
    if (NP > 16384ull)
        throw std::invalid_argument("muse vision: image too large (patches=" + std::to_string(NP) + ")");
    const uint64_t Gw_p = is_video ? grid_w / pf : grid_w;
    const uint64_t Gh_p = is_video ? grid_h / pf : grid_h;
    const uint64_t G_per = (Gh_p / MS) * (Gw_p / MS);
    const uint64_t out_bytes = uint64_t(grid_t) * G_per * TH * 2ull;
    if (byte_offset > out_bf16.size() || out_bytes > out_bf16.size() - byte_offset)
        throw std::invalid_argument("muse vision: output buffer too small");

    if (!is_video) {
    const uint32_t NPb = bucket_for(uint32_t(NP));
    const uint64_t NPool = NPb;
    if (NPool % 4 != 0) throw std::runtime_error("muse vision: bad bucket geometry");
    const uint64_t Gb = NPool / 4;

    // Host metadata is identical for every temporal group.
    uint64_t off = 0;
    auto region = [&](uint64_t bytes) {
        const uint64_t o = align128(off);
        off = o + bytes;
        return o;
    };
    const uint64_t ox = region(NPb * K * 2ull);
    const uint64_t oi = region(4ull * NPb * 4ull);
    const uint64_t ow = region(4ull * NPb * 4ull);
    const uint64_t oc = region(NPb * HALF * 4ull);
    const uint64_t os = region(NPb * HALF * 4ull);
    const uint64_t owin = region(NPb * 4ull);
    const uint64_t omask = region(NPb * 2ull);
    const uint64_t oidx = region(NPb * 4ull);
    const uint64_t oones = region(TH * 4ull);
    const uint64_t total = align128(off);

    if (total > staging_->size()) staging_ = std::make_unique<HostBuffer>(dev_, total);
    if (total > in_bytes_) {
        in_ = DeviceBuffer(dev_, total);
        in_bytes_ = total;
    }
    const uint64_t scratch_need = Gb * TH * 2ull;
    if (scratch_need > out_scratch_bytes_) {
        out_scratch_ = DeviceBuffer(dev_, scratch_need);
        out_scratch_bytes_ = scratch_need;
    }

    // Window permutation: window order -> original spatial index.
    std::vector<int32_t> win_idx;
    std::vector<int32_t> tile_of_win;
    win_idx.reserve(static_cast<size_t>(NP));
    tile_of_win.reserve(static_cast<size_t>(NP));
    const uint32_t win_h = cfg_.pos_emb_height, win_w = cfg_.pos_emb_width;
    int32_t tile_id = 0;
    for (uint32_t bh = 0; bh * uint64_t(win_h) < grid_h; ++bh) {
        for (uint32_t bw = 0; bw * uint64_t(win_w) < grid_w; ++bw) {
            bool any = false;
            for (uint32_t iy = 0; iy < win_h; ++iy) {
                const uint32_t y = bh * win_h + iy;
                if (y >= grid_h) break;
                for (uint32_t ix = 0; ix < win_w; ++ix) {
                    const uint32_t x = bw * win_w + ix;
                    if (x >= grid_w) break;
                    win_idx.push_back(int32_t(y * grid_w + x));
                    tile_of_win.push_back(tile_id);
                    any = true;
                }
            }
            if (any) ++tile_id;
        }
    }
    if (win_idx.size() != NP) throw std::runtime_error("muse vision: window permutation size mismatch");
    std::vector<int32_t> orig_to_win(static_cast<size_t>(NP));
    for (uint32_t i = 0; i < NP; ++i) orig_to_win[size_t(win_idx[i])] = int32_t(i);

    auto* base = staging_->as<uint8_t>();
    auto* xh = reinterpret_cast<uint16_t*>(base + ox);
    auto* pidx_h = reinterpret_cast<int32_t*>(base + oi);
    auto* pw_h = reinterpret_cast<float*>(base + ow);
    auto* cos_h = reinterpret_cast<float*>(base + oc);
    auto* sin_h = reinterpret_cast<float*>(base + os);
    auto* win_id_h = reinterpret_cast<float*>(base + owin);
    auto* mask_h = reinterpret_cast<uint16_t*>(base + omask);
    auto* ones_h = reinterpret_cast<float*>(base + oones);
    for (uint64_t i = 0; i < TH; ++i) ones_h[i] = 1.0f;

    const uint32_t side_h = cfg_.pos_emb_height, side_w = cfg_.pos_emb_width;
    const float pos_table_h = static_cast<float>(side_h), pos_table_w = static_cast<float>(side_w);
    const uint64_t quarter = HALF / 2;
    std::vector<double> inv_freq(static_cast<size_t>(quarter));
    for (uint64_t i = 0; i < quarter; ++i)
        inv_freq[size_t(i)] = 1.0 / std::pow(double(cfg_.rope_theta), double(2 * i) / double(HALF));
    const uint16_t mask_ok = to_bf16(0.0f), mask_pad = to_bf16(-1.0e30f);

    for (uint64_t i = 0; i < NPb; ++i) {
        if (i < NP) {
            const uint32_t orig = static_cast<uint32_t>(win_idx[size_t(i)]);
            const uint32_t y = orig / grid_w, x = orig % grid_w;
            // bilinear pos embed corners (align_corners=False, zero padding)
            const float hg = (static_cast<float>(y) + 0.5f) * (pos_table_h / static_cast<float>(grid_h)) - 0.5f;
            const float wg = (static_cast<float>(x) + 0.5f) * (pos_table_w / static_cast<float>(grid_w)) - 0.5f;
            const int32_t hf = static_cast<int32_t>(std::floor(hg));
            const int32_t wf = static_cast<int32_t>(std::floor(wg));
            const int32_t hc = hf + 1, wc = wf + 1;
            const float hfr = hg - static_cast<float>(hf), wfr = wg - static_cast<float>(wf);
            const bool hfv = hf >= 0 && hf < static_cast<int32_t>(side_h);
            const bool hcv = hc >= 0 && hc < static_cast<int32_t>(side_h);
            const bool wfv = wf >= 0 && wf < static_cast<int32_t>(side_w);
            const bool wcv = wc >= 0 && wc < static_cast<int32_t>(side_w);
            const int32_t hf_c = std::clamp(hf, 0, static_cast<int32_t>(side_h) - 1);
            const int32_t hc_c = std::clamp(hc, 0, static_cast<int32_t>(side_h) - 1);
            const int32_t wf_c = std::clamp(wf, 0, static_cast<int32_t>(side_w) - 1);
            const int32_t wc_c = std::clamp(wc, 0, static_cast<int32_t>(side_w) - 1);
            const int32_t idx4[4] = {
                hf_c * static_cast<int32_t>(side_w) + wf_c,
                hf_c * static_cast<int32_t>(side_w) + wc_c,
                hc_c * static_cast<int32_t>(side_w) + wf_c,
                hc_c * static_cast<int32_t>(side_w) + wc_c,
            };
            const float wt4[4] = {
                (1.0f - hfr) * (1.0f - wfr) * ((hfv && wfv) ? 1.0f : 0.0f),
                (1.0f - hfr) * wfr * ((hfv && wcv) ? 1.0f : 0.0f),
                hfr * (1.0f - wfr) * ((hcv && wfv) ? 1.0f : 0.0f),
                hfr * wfr * ((hcv && wcv) ? 1.0f : 0.0f),
            };
            for (int c = 0; c < 4; ++c) {
                pidx_h[uint64_t(c) * NPb + i] = idx4[c];
                pw_h[uint64_t(c) * NPb + i] = wt4[c];
            }
            // 2D axial RoPE: width first then height, 1-indexed
            float* cr = cos_h + i * HALF;
            float* sr = sin_h + i * HALF;
            for (uint64_t k = 0; k < quarter; ++k) {
                const double aw = double(x + 1) * inv_freq[size_t(k)];
                cr[k] = static_cast<float>(std::cos(aw));
                sr[k] = static_cast<float>(std::sin(aw));
            }
            for (uint64_t k = 0; k < quarter; ++k) {
                const double ah = double(y + 1) * inv_freq[size_t(k)];
                cr[quarter + k] = static_cast<float>(std::cos(ah));
                sr[quarter + k] = static_cast<float>(std::sin(ah));
            }
            win_id_h[i] = static_cast<float>(tile_of_win[size_t(i)]);
            mask_h[i] = mask_ok;
        } else {
            for (int c = 0; c < 4; ++c) {
                pidx_h[uint64_t(c) * NPb + i] = 0;
                pw_h[uint64_t(c) * NPb + i] = 0.0f;
            }
            float* cr = cos_h + i * HALF;
            float* sr = sin_h + i * HALF;
            for (uint64_t k = 0; k < HALF; ++k) {
                cr[k] = 1.0f;
                sr[k] = 0.0f;
            }
            win_id_h[i] = -1.0f;
            mask_h[i] = mask_pad;
        }
    }

    {
        auto* midx = reinterpret_cast<int32_t*>(base + oidx);
        const uint64_t G_actual = (uint64_t(grid_h) / MS) * (uint64_t(grid_w) / MS);
        const uint64_t cols_b = grid_w / MS;
        for (uint64_t gg = 0; gg < Gb; ++gg) {
            int32_t v[4] = {0, 0, 0, 0};
            if (gg < G_actual) {
                const uint64_t br = gg / cols_b, bc = gg % cols_b;
                const uint32_t p00 = static_cast<uint32_t>((2 * br) * grid_w + 2 * bc);
                const uint32_t p01 = p00 + 1;
                const uint32_t p10 = p00 + grid_w;
                const uint32_t p11 = p10 + 1;
                v[0] = orig_to_win[p00];
                v[1] = orig_to_win[p01];
                v[2] = orig_to_win[p10];
                v[3] = orig_to_win[p11];
            }
            for (int q = 0; q < 4; ++q) midx[gg * 4ull + uint64_t(q)] = v[q];
        }
    }

    // Dump buffer offsets (only allocated when debug capture is enabled).
    uint64_t d_pe = 0, d_l0 = 0, d_l3 = 0, d_sh = 0, d_ad = 0;
    uint64_t d_total = 0;
    if (dump_) {
        d_pe = 0;
        d_l0 = align128(d_pe + NPb * E * 2ull);
        d_l3 = align128(d_l0 + NPb * E * 2ull);
        d_sh = align128(d_l3 + NPb * E * 2ull);
        d_ad = align128(d_sh + Gb * cfg_.out_hidden_size * 2ull);
        d_total = align128(d_ad + Gb * cfg_.projector_hidden_size * 2ull);
        if (d_total > dump_bytes_) {
            dump_dev_ = DeviceBuffer(dev_, d_total);
            dump_bytes_ = d_total;
        }
        dumps_.clear();
    }

    Recipe& r = recipe(NPb, 1, false);
    const std::vector<Binding> base_bindings = [&]() {
        std::vector<Binding> b;
        b.push_back({"x", &in_, ox});
        b.push_back({"pidx", &in_, oi});
        b.push_back({"pw", &in_, ow});
        b.push_back({"cos", &in_, oc});
        b.push_back({"sin", &in_, os});
        b.push_back({"win_id", &in_, owin});
        b.push_back({"mask_full", &in_, omask});
        b.push_back({"ones_text_f32", &in_, oones});
        b.push_back({"merge_idx", &in_, oidx});
        b.push_back({"out", &out_scratch_, 0});
        if (dump_) {
            b.push_back({"dump_patch_embed", &dump_dev_, d_pe});
            b.push_back({"dump_layer0", &dump_dev_, d_l0});
            b.push_back({"dump_layer3", &dump_dev_, d_l3});
            b.push_back({"dump_shuffled", &dump_dev_, d_sh});
            b.push_back({"dump_adapter", &dump_dev_, d_ad});
        }
        for (const auto& t : r.tensors())
            if (w_.has(t.name)) b.push_back(w_.bind(t.name, t.name));
        return b;
    }();

    double total_ms = 0.0;
    const uint64_t G_actual_group = G_per;
    for (uint32_t t = 0; t < grid_t; ++t) {
        const float* src = patches_f32 + uint64_t(t) * NP * K;
        for (uint64_t i = 0; i < NP; ++i) {
            const float* prow = src + uint64_t(win_idx[size_t(i)]) * K;
            uint16_t* d = xh + i * K;
            for (uint64_t k = 0; k < K; ++k) d[k] = to_bf16(prow[k]);
        }
        if (NPb > NP) std::memset(xh + NP * K, 0, static_cast<size_t>((NPb - NP) * K * 2ull));
        stream_.upload(*staging_, 0, in_, 0, total);
        Event e0(dev_), e1(dev_);
        e0.record(stream_);
        r.enqueue(stream_, base_bindings);
        if (G_actual_group > 0)
            stream_.copy(out_scratch_, 0, out_bf16, byte_offset + uint64_t(t) * G_actual_group * TH * 2ull,
                         G_actual_group * TH * 2ull);
        e1.record(stream_);
        stream_.synchronize();
        total_ms += Event::elapsed_ms(e0, e1);

        if (dump_) {
            const auto pe_f = download_bf16_floats(dump_dev_, d_pe, NPb * E);
            {
                std::vector<float> v(static_cast<size_t>(NP * E));
                for (uint64_t orig = 0; orig < NP; ++orig) {
                    const uint64_t wr = static_cast<uint64_t>(orig_to_win[size_t(orig)]);
                    std::memcpy(v.data() + orig * E, pe_f.data() + wr * E, static_cast<size_t>(E * sizeof(float)));
                }
                auto& dst = dumps_["patch_embed"];
                dst.insert(dst.end(), v.begin(), v.end());
            }
            for (int which = 0; which < 2; ++which) {
                const auto lf = download_bf16_floats(dump_dev_, which ? d_l3 : d_l0, NPb * E);
                auto& dst = dumps_[which ? "vit_layer3" : "vit_layer0"];
                dst.insert(dst.end(), lf.begin(), lf.begin() + static_cast<ptrdiff_t>(NP * E));
            }
            const uint64_t SH = cfg_.out_hidden_size, PH = cfg_.projector_hidden_size;
            const auto shf = download_bf16_floats(dump_dev_, d_sh, Gb * SH);
            {
                auto& dst = dumps_["vit_shuffled"];
                dst.insert(dst.end(), shf.begin(), shf.begin() + static_cast<ptrdiff_t>(G_actual_group * SH));
            }
            const auto adf = download_bf16_floats(dump_dev_, d_ad, Gb * PH);
            {
                auto& dst = dumps_["adapter_out"];
                dst.insert(dst.end(), adf.begin(), adf.begin() + static_cast<ptrdiff_t>(G_actual_group * PH));
            }
            const auto fnf = download_bf16_floats(out_scratch_, 0, G_actual_group * TH);
            auto& dst = dumps_["final_emb"];
            dst.insert(dst.end(), fnf.begin(), fnf.end());
        }
    }
    last_ms_ = total_ms;
    last_patches_ = uint32_t(uint64_t(grid_t) * NP);
    last_bucket_ = NPb;
    } else {
    // Video: batched-B path. Window permutation and local per-group spatial metadata.
    std::vector<int32_t> win_idx;
    std::vector<int32_t> tile_of_win;
    win_idx.reserve(static_cast<size_t>(NP));
    tile_of_win.reserve(static_cast<size_t>(NP));
    const uint32_t win_h = cfg_.pos_emb_height, win_w = cfg_.pos_emb_width;
    int32_t tile_id = 0;
    for (uint32_t bh = 0; bh * uint64_t(win_h) < grid_h; ++bh) {
        for (uint32_t bw = 0; bw * uint64_t(win_w) < grid_w; ++bw) {
            bool any = false;
            for (uint32_t iy = 0; iy < win_h; ++iy) {
                const uint32_t y = bh * win_h + iy;
                if (y >= grid_h) break;
                for (uint32_t ix = 0; ix < win_w; ++ix) {
                    const uint32_t x = bw * win_w + ix;
                    if (x >= grid_w) break;
                    win_idx.push_back(int32_t(y * grid_w + x));
                    tile_of_win.push_back(tile_id);
                    any = true;
                }
            }
            if (any) ++tile_id;
        }
    }
    if (win_idx.size() != NP) throw std::runtime_error("muse vision: window permutation size mismatch");
    std::vector<int32_t> orig_to_win(static_cast<size_t>(NP));
    for (uint32_t i = 0; i < NP; ++i) orig_to_win[size_t(win_idx[i])] = int32_t(i);

    const uint32_t side_h = cfg_.pos_emb_height, side_w = cfg_.pos_emb_width;
    const float pos_table_h = static_cast<float>(side_h), pos_table_w = static_cast<float>(side_w);
    const uint64_t quarter = HALF / 2;
    std::vector<double> inv_freq(static_cast<size_t>(quarter));
    for (uint64_t i = 0; i < quarter; ++i)
        inv_freq[size_t(i)] = 1.0 / std::pow(double(cfg_.rope_theta), double(2 * i) / double(HALF));

    std::vector<int32_t> loc_pidx(static_cast<size_t>(4ull * NP));
    std::vector<float> loc_pw(static_cast<size_t>(4ull * NP));
    std::vector<float> loc_cos(static_cast<size_t>(NP * HALF));
    std::vector<float> loc_sin(static_cast<size_t>(NP * HALF));
    for (uint64_t i = 0; i < NP; ++i) {
        const uint32_t orig = static_cast<uint32_t>(win_idx[size_t(i)]);
        const uint32_t y = orig / grid_w, x = orig % grid_w;
        const float hg = (static_cast<float>(y) + 0.5f) * (pos_table_h / static_cast<float>(grid_h)) - 0.5f;
        const float wg = (static_cast<float>(x) + 0.5f) * (pos_table_w / static_cast<float>(grid_w)) - 0.5f;
        const int32_t hf = static_cast<int32_t>(std::floor(hg));
        const int32_t wf = static_cast<int32_t>(std::floor(wg));
        const int32_t hc = hf + 1, wc = wf + 1;
        const float hfr = hg - static_cast<float>(hf), wfr = wg - static_cast<float>(wf);
        const bool hfv = hf >= 0 && hf < static_cast<int32_t>(side_h);
        const bool hcv = hc >= 0 && hc < static_cast<int32_t>(side_h);
        const bool wfv = wf >= 0 && wf < static_cast<int32_t>(side_w);
        const bool wcv = wc >= 0 && wc < static_cast<int32_t>(side_w);
        const int32_t hf_c = std::clamp(hf, 0, static_cast<int32_t>(side_h) - 1);
        const int32_t hc_c = std::clamp(hc, 0, static_cast<int32_t>(side_h) - 1);
        const int32_t wf_c = std::clamp(wf, 0, static_cast<int32_t>(side_w) - 1);
        const int32_t wc_c = std::clamp(wc, 0, static_cast<int32_t>(side_w) - 1);
        const int32_t idx4[4] = {
            hf_c * static_cast<int32_t>(side_w) + wf_c,
            hf_c * static_cast<int32_t>(side_w) + wc_c,
            hc_c * static_cast<int32_t>(side_w) + wf_c,
            hc_c * static_cast<int32_t>(side_w) + wc_c,
        };
        const float wt4[4] = {
            (1.0f - hfr) * (1.0f - wfr) * ((hfv && wfv) ? 1.0f : 0.0f),
            (1.0f - hfr) * wfr * ((hfv && wcv) ? 1.0f : 0.0f),
            hfr * (1.0f - wfr) * ((hcv && wfv) ? 1.0f : 0.0f),
            hfr * wfr * ((hcv && wcv) ? 1.0f : 0.0f),
        };
        for (int c = 0; c < 4; ++c) {
            loc_pidx[uint64_t(c) * NP + i] = idx4[c];
            loc_pw[uint64_t(c) * NP + i] = wt4[c];
        }
        float* cr = loc_cos.data() + i * HALF;
        float* sr = loc_sin.data() + i * HALF;
        for (uint64_t k = 0; k < quarter; ++k) {
            const double aw = double(x + 1) * inv_freq[size_t(k)];
            cr[k] = static_cast<float>(std::cos(aw));
            sr[k] = static_cast<float>(std::sin(aw));
        }
        for (uint64_t k = 0; k < quarter; ++k) {
            const double ah = double(y + 1) * inv_freq[size_t(k)];
            cr[quarter + k] = static_cast<float>(std::cos(ah));
            sr[quarter + k] = static_cast<float>(std::sin(ah));
        }
    }

    const uint64_t NPool_group = NP / (uint64_t(pf) * pf);
    if (NPool_group % 4ull != 0 || G_per * 4ull != NPool_group)
        throw std::runtime_error("muse vision: bad video pool geometry");

    const uint32_t S_b = video_spatial_bucket_for(uint32_t(NP));
    std::vector<int32_t> b_pidx(static_cast<size_t>(4ull * S_b), 0);
    std::vector<float> b_pw(static_cast<size_t>(4ull * S_b), 0.0f);
    std::vector<float> b_cos(static_cast<size_t>(uint64_t(S_b) * HALF), 1.0f);
    std::vector<float> b_sin(static_cast<size_t>(uint64_t(S_b) * HALF), 0.0f);
    std::vector<float> b_win(static_cast<size_t>(S_b), -1.0f);
    const uint16_t mask_ok = to_bf16(0.0f), mask_pad = to_bf16(-1.0e30f);
    std::vector<uint16_t> b_mask(static_cast<size_t>(S_b), mask_pad);
    for (uint64_t j = 0; j < NP; ++j) {
        for (int c = 0; c < 4; ++c) {
            b_pidx[uint64_t(c) * S_b + j] = loc_pidx[uint64_t(c) * NP + j];
            b_pw[uint64_t(c) * S_b + j] = loc_pw[uint64_t(c) * NP + j];
        }
        std::memcpy(b_cos.data() + j * HALF, loc_cos.data() + j * HALF, HALF * sizeof(float));
        std::memcpy(b_sin.data() + j * HALF, loc_sin.data() + j * HALF, HALF * sizeof(float));
        b_win[size_t(j)] = static_cast<float>(tile_of_win[size_t(j)]);
        b_mask[size_t(j)] = mask_ok;
    }

    const uint32_t eff_cap = std::min<uint32_t>(16384u, std::max<uint32_t>(S_b, max_chunk_patches));
    uint32_t max_B = 1u;
    if (max_chunk_patches != 0u && max_chunk_patches != 1u) {
        // Batched-B verification on Gaudi2: max_B=2 is the largest cap keeping batched-vs-single
        // parity tight (<=1e-4; bit-exact for NP=128/3072) while beating single-group latency on all
        // tested resolutions. Larger B (>=4) still shows residual BF16 kernel tiling drift at NP=1024.
        const uint32_t raw = std::max<uint32_t>(1u, std::min<uint32_t>(2u, eff_cap / S_b));
        while (max_B * 2u <= raw) max_B *= 2u;
    }
    if (dump_) dumps_.clear();
    double total_ms = 0.0;
    uint32_t max_bucket_used = 0;

    // Static spatial metadata (pidx/pw/cos/sin/win_id/mask_full/ones_text_f32) is invariant across
    // chunks: stage and upload it once per encode_patches() call.
    uint64_t meta_off = 0;
    auto meta_region = [&](uint64_t bytes) {
        const uint64_t o = align128(meta_off);
        meta_off = o + bytes;
        return o;
    };
    const uint64_t oi = meta_region(4ull * S_b * 4ull);
    const uint64_t ow = meta_region(4ull * S_b * 4ull);
    const uint64_t oc = meta_region(uint64_t(S_b) * HALF * 4ull);
    const uint64_t os = meta_region(uint64_t(S_b) * HALF * 4ull);
    const uint64_t owin = meta_region(uint64_t(S_b) * 4ull);
    const uint64_t omask = meta_region(uint64_t(S_b) * 2ull);
    const uint64_t oones = meta_region(TH * 4ull);
    const uint64_t meta_total = align128(meta_off);
    if (!meta_host_ || meta_host_->size() < meta_total)
        meta_host_ = std::make_unique<HostBuffer>(dev_, meta_total);
    if (meta_dev_.size() < meta_total) meta_dev_ = DeviceBuffer(dev_, meta_total);
    meta_bytes_ = meta_total;
    {
        auto* base = meta_host_->as<uint8_t>();
        std::memcpy(base + oi, b_pidx.data(), static_cast<size_t>(4ull * S_b * 4ull));
        std::memcpy(base + ow, b_pw.data(), static_cast<size_t>(4ull * S_b * 4ull));
        std::memcpy(base + oc, b_cos.data(), static_cast<size_t>(uint64_t(S_b) * HALF * 4ull));
        std::memcpy(base + os, b_sin.data(), static_cast<size_t>(uint64_t(S_b) * HALF * 4ull));
        std::memcpy(base + owin, b_win.data(), static_cast<size_t>(uint64_t(S_b) * 4ull));
        std::memcpy(base + omask, b_mask.data(), static_cast<size_t>(uint64_t(S_b) * 2ull));
        auto* ones_h = reinterpret_cast<float*>(base + oones);
        for (uint64_t i = 0; i < TH; ++i) ones_h[i] = 1.0f;
    }
    Event start_ev(dev_);
    SyncOnThrow sync_on_throw{&stream_, true};
    stream_.upload(*meta_host_, 0, meta_dev_, 0, meta_total);

    auto wait_slot = [&](int s) {
        if (pix_slot_pending_[s]) {
            pix_event_[s]->synchronize();
            pix_slot_pending_[s] = false;
        }
    };
    auto wait_all_slots = [&]() {
        wait_slot(0);
        wait_slot(1);
    };

    uint32_t idx_Bb = 0, idx_gchunk = 0;
    uint64_t idx_Ntot = 0, idx_Npool = 0;
    uint64_t idx_opidx = 0, idx_oshuf = 0, idx_total = 0;
    int slot = 0;
    bool timing_started = false;

    for (uint32_t t0 = 0; t0 < grid_t;) {
        const uint32_t rem_t = grid_t - t0;
        uint32_t p_ceil = 1u;
        while (p_ceil < rem_t) p_ceil <<= 1;
        const uint32_t lim = std::min<uint32_t>(rem_t, max_B);
        uint32_t p_floor = 1u;
        while (p_floor * 2u <= lim) p_floor *= 2u;
        uint32_t B_b, g_chunk;
        if (p_ceil <= max_B && (rem_t <= 2u || p_ceil - rem_t <= rem_t / 2u)) {
            B_b = p_ceil;
            g_chunk = rem_t;
        } else {
            B_b = p_floor;
            g_chunk = p_floor;
        }
        const uint64_t N_tot = uint64_t(B_b) * S_b;
        max_bucket_used = std::max(max_bucket_used, uint32_t(N_tot));
        const uint64_t NPool_tot = N_tot / (uint64_t(pf) * pf);
        if (NPool_tot % 4 != 0) throw std::runtime_error("muse vision: bad batched bucket geometry");
        const uint64_t Gb_tot = NPool_tot / 4;

        // Per-(B_b, g_chunk) pool/shuffle tables: upload only when that layout changes.
        if (B_b != idx_Bb || g_chunk != idx_gchunk || N_tot != idx_Ntot || NPool_tot != idx_Npool) {
            wait_all_slots();
            idx_opidx = 0;
            idx_oshuf = align128(N_tot * 4ull);
            idx_total = align128(idx_oshuf + NPool_tot * 4ull);
            if (!idx_host_ || idx_host_->size() < idx_total)
                idx_host_ = std::make_unique<HostBuffer>(dev_, idx_total);
            if (idx_dev_.size() < idx_total) idx_dev_ = DeviceBuffer(dev_, idx_total);
            idx_bytes_ = idx_total;
            auto* ibase = idx_host_->as<uint8_t>();
            auto* pool_h = reinterpret_cast<int32_t*>(ibase + idx_opidx);
            auto* shuf_h = reinterpret_cast<int32_t*>(ibase + idx_oshuf);
            std::memset(pool_h, 0, static_cast<size_t>(N_tot * sizeof(int32_t)));
            std::memset(shuf_h, 0, static_cast<size_t>(NPool_tot * sizeof(int32_t)));
            const uint64_t pw_dim = grid_w / pf;
            const uint64_t cols_b = Gw_p / MS;
            for (uint32_t g = 0; g < g_chunk; ++g) {
                const uint64_t base_patches = uint64_t(g) * S_b;
                const uint64_t base_pool = uint64_t(g) * NPool_group;
                for (uint64_t pcl = 0; pcl < NPool_group; ++pcl) {
                    const uint64_t pr = pcl / pw_dim, pcx = pcl % pw_dim;
                    const uint32_t y0 = static_cast<uint32_t>(pr * pf), x0 = static_cast<uint32_t>(pcx * pf);
                    const uint32_t p00 = y0 * grid_w + x0;
                    const uint32_t p01 = p00 + 1;
                    const uint32_t p10 = p00 + grid_w;
                    const uint32_t p11 = p10 + 1;
                    const uint64_t pc = base_pool + pcl;
                    pool_h[pc * 4ull + 0] = int32_t(base_patches + uint64_t(orig_to_win[p00]));
                    pool_h[pc * 4ull + 1] = int32_t(base_patches + uint64_t(orig_to_win[p01]));
                    pool_h[pc * 4ull + 2] = int32_t(base_patches + uint64_t(orig_to_win[p10]));
                    pool_h[pc * 4ull + 3] = int32_t(base_patches + uint64_t(orig_to_win[p11]));
                }
                for (uint64_t ggl = 0; ggl < G_per; ++ggl) {
                    const uint64_t br = ggl / cols_b, bc = ggl % cols_b;
                    const uint32_t q00 = static_cast<uint32_t>((2 * br) * pw_dim + 2 * bc);
                    const uint32_t q01 = q00 + 1;
                    const uint32_t q10 = q00 + static_cast<uint32_t>(pw_dim);
                    const uint32_t q11 = q10 + 1;
                    const uint64_t gg = uint64_t(g) * G_per + ggl;
                    shuf_h[gg * 4ull + 0] = int32_t(base_pool + q00);
                    shuf_h[gg * 4ull + 1] = int32_t(base_pool + q01);
                    shuf_h[gg * 4ull + 2] = int32_t(base_pool + q10);
                    shuf_h[gg * 4ull + 3] = int32_t(base_pool + q11);
                }
            }
            stream_.upload(*idx_host_, 0, idx_dev_, 0, idx_total);
            idx_Bb = B_b;
            idx_gchunk = g_chunk;
            idx_Ntot = N_tot;
            idx_Npool = NPool_tot;
        }

        // Double-buffered pixel staging: convert chunk k+1 on the CPU while Gaudi2 runs chunk k.
        const uint64_t pix_bytes = N_tot * K * 2ull;
        wait_slot(slot);
        if (!pix_host_[slot] || pix_host_[slot]->size() < pix_bytes)
            pix_host_[slot] = std::make_unique<HostBuffer>(dev_, pix_bytes);
        if (pix_dev_[slot].size() < pix_bytes) pix_dev_[slot] = DeviceBuffer(dev_, pix_bytes);
        {
            auto* xh = pix_host_[slot]->as<uint16_t>();
            for (uint32_t g = 0; g < B_b; ++g) {
                uint16_t* dst = xh + uint64_t(g) * S_b * K;
                if (g < g_chunk) {
                    const float* src = patches_f32 + uint64_t(t0 + g) * NP * K;
                    for (uint64_t j = 0; j < NP; ++j) {
                        const float* prow = src + uint64_t(win_idx[size_t(j)]) * K;
                        uint16_t* d = dst + j * K;
                        for (uint64_t k = 0; k < K; ++k) d[k] = to_bf16(prow[k]);
                    }
                    if (uint64_t(S_b) > NP)
                        std::memset(dst + NP * K, 0,
                                    static_cast<size_t>((uint64_t(S_b) - NP) * K * 2ull));
                } else {
                    std::memset(dst, 0, static_cast<size_t>(uint64_t(S_b) * K * 2ull));
                }
            }
        }
        stream_.upload(*pix_host_[slot], 0, pix_dev_[slot], 0, pix_bytes);

        const uint64_t SH = cfg_.out_hidden_size, PH = cfg_.projector_hidden_size;
        uint64_t d_pe = 0, d_l0 = 0, d_l3 = 0, d_pool = 0, d_sh = 0, d_ad = 0;
        uint64_t d_total = 0;
        if (dump_) {
            d_pe = 0;
            d_l0 = align128(d_pe + N_tot * E * 2ull);
            d_l3 = align128(d_l0 + N_tot * E * 2ull);
            d_sh = align128(d_l3 + N_tot * E * 2ull);
            d_ad = align128(d_sh + Gb_tot * SH * 2ull);
            d_pool = align128(d_ad + Gb_tot * PH * 2ull);
            d_total = align128(d_pool + NPool_tot * E * 2ull);
            if (d_total > dump_bytes_) {
                dump_dev_ = DeviceBuffer(dev_, d_total);
                dump_bytes_ = d_total;
            }
        }

        // When the bucket has no padded rows (Gb_tot == B_b * G_per) and the destination slice is
        // 128-byte aligned, bind the recipe output straight into out_bf16 (no D2D copy). Padded buckets
        // and dump mode still route through out_scratch_ so padding rows never spill past the caller slice.
        const bool exact_out_rows = (Gb_tot == uint64_t(B_b) * G_per);
        const uint64_t out_offset = byte_offset + uint64_t(t0) * G_per * TH * 2ull;
        const uint64_t out_tensor_bytes = Gb_tot * TH * 2ull;
        const bool direct_out = !dump_ && g_chunk == B_b && exact_out_rows &&
                                ((out_bf16.address() + out_offset) % 128ull == 0) &&
                                out_offset + out_tensor_bytes <= out_bf16.size();
        const uint64_t scratch_need = out_tensor_bytes;
        if (!direct_out && scratch_need > out_scratch_bytes_) {
            wait_all_slots();
            out_scratch_ = DeviceBuffer(dev_, scratch_need);
            out_scratch_bytes_ = scratch_need;
        }

        Recipe& r = recipe(S_b, B_b, true);
        std::vector<Binding> bindings;
        bindings.reserve(r.tensors().size());
        bindings.push_back({"x", &pix_dev_[slot], 0});
        bindings.push_back({"pidx", &meta_dev_, oi});
        bindings.push_back({"pw", &meta_dev_, ow});
        bindings.push_back({"cos", &meta_dev_, oc});
        bindings.push_back({"sin", &meta_dev_, os});
        bindings.push_back({"win_id", &meta_dev_, owin});
        bindings.push_back({"mask_full", &meta_dev_, omask});
        bindings.push_back({"ones_text_f32", &meta_dev_, oones});
        bindings.push_back({"pool_idx", &idx_dev_, idx_opidx});
        bindings.push_back({"shuffle_idx", &idx_dev_, idx_oshuf});
        if (direct_out)
            bindings.push_back({"out", &out_bf16, out_offset});
        else
            bindings.push_back({"out", &out_scratch_, 0});
        if (dump_) {
            bindings.push_back({"dump_patch_embed", &dump_dev_, d_pe});
            bindings.push_back({"dump_layer0", &dump_dev_, d_l0});
            bindings.push_back({"dump_layer3", &dump_dev_, d_l3});
            bindings.push_back({"dump_pooled", &dump_dev_, d_pool});
            bindings.push_back({"dump_shuffled", &dump_dev_, d_sh});
            bindings.push_back({"dump_adapter", &dump_dev_, d_ad});
        }
        for (const auto& t : r.tensors())
            if (w_.has(t.name)) bindings.push_back(w_.bind(t.name, t.name));

        std::unique_ptr<Event> dump_e0, dump_e1;
        if (!dump_) {
            if (!timing_started) {
                start_ev.record(stream_);
                timing_started = true;
            }
        } else {
            dump_e0 = std::make_unique<Event>(dev_);
            dump_e1 = std::make_unique<Event>(dev_);
            dump_e0->record(stream_);
        }
        r.enqueue(stream_, bindings);
        const uint64_t chunk_out_bytes = uint64_t(g_chunk) * G_per * TH * 2ull;
        if (!direct_out && chunk_out_bytes > 0)
            stream_.copy(out_scratch_, 0, out_bf16, out_offset, chunk_out_bytes);
        if (dump_) dump_e1->record(stream_);
        if (!pix_event_[slot]) pix_event_[slot] = std::make_unique<Event>(dev_);
        pix_event_[slot]->record(stream_);
        pix_slot_pending_[slot] = true;

        if (dump_) {
            stream_.synchronize();
            pix_slot_pending_[slot] = false;
            total_ms += Event::elapsed_ms(*dump_e0, *dump_e1);
            const auto pe_f = download_bf16_floats(dump_dev_, d_pe, N_tot * E);
            {
                std::vector<float> v(static_cast<size_t>(uint64_t(g_chunk) * NP * E));
                for (uint32_t g = 0; g < g_chunk; ++g) {
                    const uint64_t gb = uint64_t(g) * NP;
                    const uint64_t sb = uint64_t(g) * S_b;
                    for (uint64_t orig = 0; orig < NP; ++orig) {
                        const uint64_t wr = uint64_t(orig_to_win[size_t(orig)]);
                        std::memcpy(v.data() + (gb + orig) * E, pe_f.data() + (sb + wr) * E,
                                    static_cast<size_t>(E * sizeof(float)));
                    }
                }
                auto& dst = dumps_["patch_embed"];
                dst.insert(dst.end(), v.begin(), v.end());
            }
            for (int which = 0; which < 2; ++which) {
                const auto lf = download_bf16_floats(dump_dev_, which ? d_l3 : d_l0, N_tot * E);
                auto& dst = dumps_[which ? "vit_layer3" : "vit_layer0"];
                for (uint32_t g = 0; g < g_chunk; ++g) {
                    const uint64_t sb = uint64_t(g) * S_b;
                    dst.insert(dst.end(), lf.begin() + static_cast<ptrdiff_t>(sb * E),
                               lf.begin() + static_cast<ptrdiff_t>((sb + NP) * E));
                }
            }
            {
                const uint64_t pooled_elems = uint64_t(g_chunk) * NPool_group * E;
                const auto pfv = download_bf16_floats(dump_dev_, d_pool, pooled_elems);
                video_pooled_dump_.insert(video_pooled_dump_.end(), pfv.begin(), pfv.end());
            }
            {
                const uint64_t sh_elems = uint64_t(g_chunk) * G_per * SH;
                const auto shf = download_bf16_floats(dump_dev_, d_sh, sh_elems);
                auto& dst = dumps_["vit_shuffled"];
                dst.insert(dst.end(), shf.begin(), shf.end());
            }
            {
                const uint64_t ad_elems = uint64_t(g_chunk) * G_per * PH;
                const auto adf = download_bf16_floats(dump_dev_, d_ad, ad_elems);
                auto& dst = dumps_["adapter_out"];
                dst.insert(dst.end(), adf.begin(), adf.end());
            }
            {
                const uint64_t fn_elems = uint64_t(g_chunk) * G_per * TH;
                const auto fnf = download_bf16_floats(out_scratch_, 0, fn_elems);
                auto& dst = dumps_["final_emb"];
                dst.insert(dst.end(), fnf.begin(), fnf.end());
            }
        }
        t0 += g_chunk;
        slot ^= 1;
    }
    if (!dump_) {
        Event end_ev(dev_);
        end_ev.record(stream_);
        stream_.synchronize();
        pix_slot_pending_[0] = false;
        pix_slot_pending_[1] = false;
        total_ms = timing_started ? Event::elapsed_ms(start_ev, end_ev) : 0.0;
    } else {
        stream_.synchronize();
        pix_slot_pending_[0] = false;
        pix_slot_pending_[1] = false;
    }
    sync_on_throw.active = false;
    last_ms_ = total_ms;
    last_patches_ = uint32_t(uint64_t(grid_t) * NP);
    last_bucket_ = max_bucket_used;
    }
}

void MuseVision::warmup(const std::vector<uint32_t>& patch_buckets) {
    const uint64_t K = uint64_t(cfg_.patch_temporal) * 3ull * cfg_.patch_size * cfg_.patch_size;
    std::vector<uint32_t> done;
    for (uint32_t req : patch_buckets) {
        if (req == 0) continue;
        const uint32_t Nb = bucket_for(req);
        if (std::find(done.begin(), done.end(), Nb) != done.end()) continue;
        done.push_back(Nb);
        if (Nb % 16 != 0) throw std::runtime_error("muse vision: warmup bucket not divisible by 16");
        const uint32_t gh = 16, gw = Nb / 16;
        const uint32_t G = (gh / cfg_.merge_size) * (gw / cfg_.merge_size);
        std::vector<float> zeros(static_cast<size_t>(uint64_t(Nb) * K), 0.0f);
        DeviceBuffer out(dev_, uint64_t(G) * cfg_.text_hidden_size * 2ull);
        encode_patches(zeros.data(), 1, gh, gw, false, out, 0);
    }
}

void MuseVision::warmup_video(const std::vector<uint32_t>& patch_buckets) {
    const uint64_t K = uint64_t(cfg_.patch_temporal) * 3ull * cfg_.patch_size * cfg_.patch_size;
    const uint32_t pf = uint32_t(std::lround(std::sqrt(double(cfg_.video_compression_ratio))));
    if (uint64_t(pf) * pf != cfg_.video_compression_ratio)
        throw std::runtime_error("muse vision: video_compression_ratio must be a square");
    const uint32_t mult = pf * cfg_.merge_size;
    struct WarmCase {
        uint32_t S_b, B_b, gh, gw;
    };
    std::vector<WarmCase> cases;
    auto add_case = [&](uint32_t S_b, uint32_t B_b, uint32_t gh, uint32_t gw) {
        for (const auto& c : cases)
            if (c.S_b == S_b && c.B_b == B_b) return;
        cases.push_back({S_b, B_b, gh, gw});
    };
    std::vector<uint32_t> done;
    for (uint32_t req : patch_buckets) {
        if (req == 0) continue;
        const uint32_t Nb = bucket_for(req);
        if (std::find(done.begin(), done.end(), Nb) != done.end()) continue;
        done.push_back(Nb);
        // Match the production batched-B recipes with max_B = 2 exactly, deduplicated by (S_b, B_b).
        if (Nb == 256u) {
            add_case(128u, 2u, 8u, 16u);
        } else if (Nb == 512u) {
            add_case(256u, 2u, 16u, 16u);
        } else if (Nb == 1024u) {
            add_case(1024u, 1u, 32u, 32u);
            add_case(1024u, 2u, 32u, 32u);
        } else if (Nb == 2048u) {
            add_case(2048u, 1u, 32u, 64u);
            add_case(2048u, 2u, 32u, 64u);
        } else if (Nb == 4096u) {
            add_case(4096u, 1u, 64u, 64u);
            add_case(4096u, 2u, 64u, 64u);
        } else if (Nb == 8192u) {
            add_case(8192u, 1u, 64u, 128u);
            add_case(8192u, 2u, 64u, 128u);
        } else if (Nb == 16384u) {
            add_case(16384u, 1u, 128u, 128u);
        } else {
            throw std::runtime_error("muse vision: video warmup unsupported bucket " + std::to_string(Nb));
        }
    }
    for (const auto& c : cases) {
        if (c.gh % pf || c.gw % pf || (c.gh / pf) % cfg_.merge_size || (c.gw / pf) % cfg_.merge_size ||
            uint64_t(c.gh) * c.gw > c.S_b || video_spatial_bucket_for(c.gh * c.gw) != c.S_b)
            throw std::runtime_error("muse vision: video warmup geometry invalid for bucket " +
                                     std::to_string(c.S_b) + " B=" + std::to_string(c.B_b));
        const uint32_t grid_t = c.B_b;
        const uint32_t G = (c.gh / mult) * (c.gw / mult);
        std::vector<float> zeros(static_cast<size_t>(uint64_t(grid_t) * c.gh * c.gw * K), 0.0f);
        DeviceBuffer out(dev_, uint64_t(grid_t) * G * cfg_.text_hidden_size * 2ull);
        encode_patches(zeros.data(), grid_t, c.gh, c.gw, true, out, 0);
    }
}

void MuseVision::set_dump(bool on) {
    dump_ = on;
    dumps_.clear();
    video_pooled_dump_.clear();
    if (!on && dump_bytes_ > 0) {
        dump_dev_ = DeviceBuffer();
        dump_bytes_ = 0;
    }
}

}  // namespace g2e
