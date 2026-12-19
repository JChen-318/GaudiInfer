#include "g2e/nemochonk_vision.hpp"

#include "g2e/numeric.hpp"
#include "g2e/ops.hpp"

#include <perf_lib_layer_params.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace g2e {
namespace {

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align128(uint64_t x) { return (x + 127) & ~uint64_t(127); }

// Python round() on a non-negative value: nearest, ties to even.
int round_ties_even(double x) {
    const double fl = std::floor(x);
    const double d = x - fl;
    if (d > 0.5) return int(fl) + 1;
    if (d < 0.5) return int(fl);
    const int n = int(fl);
    return (n % 2 == 0) ? n : n + 1;
}

struct AreaTap {
    int di, si;
    float alpha;
};

// OpenCV computeResizeAreaTab (cn=1): dst index, src index, float weight.
std::vector<AreaTap> area_tabs(int ssize, int dsize) {
    const double inv_scale = double(dsize) / double(ssize);
    const double scale = 1.0 / inv_scale;
    std::vector<AreaTap> tab;
    tab.reserve(size_t(ssize) * 2);
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale;
        const double fsx2 = fsx1 + scale;
        const double cell_w = std::min(scale, ssize - fsx1);
        int sx1 = int(std::ceil(fsx1));
        int sx2 = int(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, float((sx1 - fsx1) / cell_w)});
        for (int sx = sx1; sx < sx2; ++sx) tab.push_back({dx, sx, float(1.0 / cell_w)});
        if (fsx2 - sx2 > 1e-3) tab.push_back({dx, sx2, float(std::min(std::min(fsx2 - sx2, 1.0), cell_w) / cell_w)});
    }
    return tab;
}

// True-area resize (OpenCV resizeArea_ / resizeAreaFast_) for float32 HWC, both dims <= 1x.
void resize_area_shrink(const float* src, int w, int h, int ow, int oh, float* dst) {
    if (ow == w && oh == h) {
        std::memcpy(dst, src, size_t(w) * h * 3 * sizeof(float));
        return;
    }
    if (w % ow == 0 && h % oh == 0) {
        // resizeAreaFast_: mean of the integer sx*sy block; row-major sum order, then * (1/area).
        const int sx = w / ow, sy = h / oh;
        const float inv = 1.0f / float(sx * sy);
        for (int dy = 0; dy < oh; ++dy)
            for (int dx = 0; dx < ow; ++dx)
                for (int c = 0; c < 3; ++c) {
                    float sum = 0.f;
                    for (int yy = 0; yy < sy; ++yy)
                        for (int xx = 0; xx < sx; ++xx) sum += src[(size_t(dy * sy + yy) * w + dx * sx + xx) * 3 + c];
                    dst[(size_t(dy) * ow + dx) * 3 + c] = sum * inv;
                }
        return;
    }
    const auto xtab = area_tabs(w, ow);
    const auto ytab = area_tabs(h, oh);
    std::vector<float> sum(size_t(ow) * 3), buf(size_t(ow) * 3);
    size_t y = 0;
    while (y < ytab.size()) {
        const int row = ytab[y].di;
        std::fill(sum.begin(), sum.end(), 0.f);
        bool first = true;
        while (y < ytab.size() && ytab[y].di == row) {
            std::fill(buf.begin(), buf.end(), 0.f);
            const int sy = ytab[y].si;
            const float beta = ytab[y].alpha;
            const float* S = src + size_t(sy) * w * 3;
            for (const auto& t : xtab)
                for (int c = 0; c < 3; ++c) buf[size_t(t.di) * 3 + c] += S[size_t(t.si) * 3 + c] * t.alpha;
            for (size_t i = 0; i < sum.size(); ++i) {
                if (first) sum[i] = beta * buf[i];
                else sum[i] += beta * buf[i];
            }
            first = false;
            ++y;
        }
        std::memcpy(dst + size_t(row) * ow * 3, sum.data(), sum.size() * sizeof(float));
    }
}

// INTER_AREA fallback when any dim grows (OpenCV SeparableKernel with area-mode coordinates, float).
void resize_area_bilinear(const float* src, int w, int h, int ow, int oh, float* dst) {
    const double inv_sx = double(ow) / double(w), inv_sy = double(oh) / double(h);
    const double scale_x = 1.0 / inv_sx, scale_y = 1.0 / inv_sy;
    std::vector<int> xofs(ow), yofs(oh);
    std::vector<float> a0(ow), a1(ow), b0(oh), b1(oh);
    int xmax = ow;
    for (int dx = 0; dx < ow; ++dx) {
        int sx = int(std::floor(dx * scale_x));
        float fx = float(double(dx + 1) - double(sx + 1) * inv_sx);
        fx = (fx <= 0.f) ? 0.f : float(fx - std::floor(fx));
        if (sx < 0) { fx = 0.f; sx = 0; }
        if (sx + 1 >= w) {
            xmax = std::min(xmax, dx);
            if (sx >= w - 1) { fx = 0.f; sx = w - 1; }
        }
        xofs[dx] = sx;
        a0[dx] = 1.f - fx;
        a1[dx] = fx;
    }
    for (int dy = 0; dy < oh; ++dy) {
        const int sy = int(std::floor(dy * scale_y));
        float fy = float(double(dy + 1) - double(sy + 1) * inv_sy);
        fy = (fy <= 0.f) ? 0.f : float(fy - std::floor(fy));
        yofs[dy] = sy;
        b0[dy] = 1.f - fy;
        b1[dy] = fy;
    }
    std::vector<float> buf(size_t(h) * ow * 3);
    for (int y = 0; y < h; ++y) {
        const float* S = src + size_t(y) * w * 3;
        for (int dx = 0; dx < ow; ++dx) {
            const int sx = xofs[dx];
            float* D = buf.data() + (size_t(y) * ow + dx) * 3;
            if (dx < xmax) {
                const float* s0 = S + size_t(sx) * 3;
                const float* s1 = S + size_t(sx + 1) * 3;
                for (int c = 0; c < 3; ++c) D[c] = s0[c] * a0[dx] + s1[c] * a1[dx];
            } else {
                const float* s0 = S + size_t(sx) * 3;
                for (int c = 0; c < 3; ++c) D[c] = s0[c];
            }
        }
    }
    for (int dy = 0; dy < oh; ++dy) {
        const int r0 = std::clamp(yofs[dy], 0, h - 1);
        const int r1 = std::clamp(yofs[dy] + 1, 0, h - 1);
        const float* B0 = buf.data() + size_t(r0) * ow * 3;
        const float* B1 = buf.data() + size_t(r1) * ow * 3;
        float* D = dst + size_t(dy) * ow * 3;
        for (size_t i = 0; i < size_t(ow) * 3; ++i) D[i] = B0[i] * b0[dy] + B1[i] * b1[dy];
    }
}

// ---------------------------------------------------------------------------------------------------
// Self-contained FIPS-180-4 SHA-256 (no external crypto dependency)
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
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u},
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

PixtralGrid pixtral_grid(int width, int height, const PixtralPreprocessConfig& cfg) {
    if (width <= 0 || height <= 0 || cfg.patch == 0 || cfg.merge == 0 || cfg.max_image_size <= 0)
        throw std::invalid_argument("pixtral_grid: bad dimensions/config");
    int w = width, h = height;
    const double ratio = std::max(double(h) / cfg.max_image_size, double(w) / cfg.max_image_size);
    if (ratio > 1.0) {
        w = std::max(round_ties_even(double(w) / ratio), 1);
        h = std::max(round_ties_even(double(h) / ratio), 1);
    }
    const int cell = int(cfg.patch * cfg.merge);
    PixtralGrid g;
    g.cols_tok = uint32_t((w - 1) / cell + 1);
    g.rows_tok = uint32_t((h - 1) / cell + 1);
    g.resized_w = g.cols_tok * cell;
    g.resized_h = g.rows_tok * cell;
    g.grid_h = 2 * g.rows_tok;
    g.grid_w = 2 * g.cols_tok;
    return g;
}

std::vector<int32_t> pixtral_image_tokens(uint32_t rows_tok, uint32_t cols_tok, int32_t image_token,
                                          int32_t break_token, int32_t end_token) {
    std::vector<int32_t> toks;
    toks.reserve(size_t(rows_tok) * (cols_tok + 1));
    for (uint32_t r = 0; r < rows_tok; ++r) {
        for (uint32_t c = 0; c < cols_tok; ++c) toks.push_back(image_token);
        toks.push_back(break_token);
    }
    if (!toks.empty()) toks.back() = end_token;
    return toks;
}

std::vector<float> pixtral_resize_area_f32(const float* src_hwc, int width, int height, int out_w, int out_h) {
    if (!src_hwc || width <= 0 || height <= 0 || out_w <= 0 || out_h <= 0)
        throw std::invalid_argument("pixtral_resize_area_f32: bad dimensions");
    std::vector<float> dst(size_t(out_w) * out_h * 3);
    if (out_w <= width && out_h <= height) resize_area_shrink(src_hwc, width, height, out_w, out_h, dst.data());
    else resize_area_bilinear(src_hwc, width, height, out_w, out_h, dst.data());
    return dst;
}

std::vector<float> pixtral_resize_normalize(const uint8_t* rgb, int width, int height, int out_w, int out_h) {
    if (!rgb || width <= 0 || height <= 0 || out_w <= 0 || out_h <= 0)
        throw std::invalid_argument("pixtral_resize_normalize: bad dimensions");
    std::vector<float> src(size_t(width) * height * 3);
    for (size_t i = 0; i < src.size(); ++i) src[i] = float(rgb[i]);
    const auto resized = pixtral_resize_area_f32(src.data(), width, height, out_w, out_h);
    std::vector<float> chw(size_t(3) * out_h * out_w);
    for (int y = 0; y < out_h; ++y)
        for (int x = 0; x < out_w; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = resized[(size_t(y) * out_w + x) * 3 + c] / 255.0f;
                chw[(size_t(c) * out_h + y) * out_w + x] = (v - kMean[c]) / kStd[c];
            }
    return chw;
}

PixtralImage preprocess_pixtral_image(const uint8_t* rgb, int width, int height, const PixtralPreprocessConfig& cfg) {
    const auto g = pixtral_grid(width, height, cfg);
    const auto chw = pixtral_resize_normalize(rgb, width, height, int(g.resized_w), int(g.resized_h));
    PixtralImage img;
    img.width = uint32_t(width);
    img.height = uint32_t(height);
    img.resized_w = g.resized_w;
    img.resized_h = g.resized_h;
    img.grid_h = g.grid_h;
    img.grid_w = g.grid_w;
    img.rows_tok = g.rows_tok;
    img.cols_tok = g.cols_tok;
    const uint32_t P = cfg.patch, NP = g.grid_h * g.grid_w, K = 3 * P * P;
    img.patches.resize(size_t(NP) * K);
    uint32_t p = 0;
    for (uint32_t pr = 0; pr < g.grid_h; ++pr)
        for (uint32_t pc = 0; pc < g.grid_w; ++pc, ++p)
            for (uint32_t c = 0; c < 3; ++c)
                for (uint32_t py = 0; py < P; ++py)
                    for (uint32_t px = 0; px < P; ++px)
                        img.patches[size_t(p) * K + (size_t(c) * P + py) * P + px] =
                            chw[(size_t(c) * g.resized_h + pr * P + py) * g.resized_w + pc * P + px];
    return img;
}

std::array<uint8_t, 32> sha256_pixtral_image(const PixtralImage& img) {
    Sha256 h;
    const uint32_t rows_tok = img.rows_tok ? img.rows_tok : img.grid_h / 2u;
    const uint32_t cols_tok = img.cols_tok ? img.cols_tok : img.grid_w / 2u;
    sha_update_u32le(h, img.grid_h);
    sha_update_u32le(h, img.grid_w);
    sha_update_u32le(h, img.resized_h);
    sha_update_u32le(h, img.resized_w);
    sha_update_u32le(h, rows_tok);
    sha_update_u32le(h, cols_tok);
    for (float f : img.patches) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        if ((bits & 0x7fffffffu) == 0u) bits = 0u;  // canonicalise -0.0f / +0.0f
        sha_update_u32le(h, bits);
    }
    return h.finish();
}

// ---------------------------------------------------------------------------------------------------
// Device encoder
// ---------------------------------------------------------------------------------------------------
NemochonkVision::NemochonkVision(const Device& device, const Stream& stream, const WeightPack& pack, int layer_limit)
    : dev_(device), stream_(stream), w_(pack), staging_(std::make_unique<HostBuffer>(device, 48u << 20)) {
    const auto j = nlohmann::json::parse(pack.header_json());
    if (!j.contains("vision_config")) throw std::runtime_error("nemochonk vision: pack has no vision_config");
    const auto& c = j.at("vision_config");
    depth_ = c.at("num_hidden_layers");
    hidden_ = c.at("hidden_size");
    heads_ = c.at("num_attention_heads");
    head_dim_ = c.value("head_dim", hidden_ / heads_);
    inter_ = c.at("intermediate_size");
    patch_ = c.value("patch_size", 14);
    merge_ = c.value("spatial_merge_size", 2);
    out_hidden_ = c.value("adapter_dim", 3072);
    max_image_size_ = c.value("max_image_size", c.value("image_size", 1540));
    eps_ = 1e-5f;
    theta_ = c.value("rope_theta", 10000.0f);
    image_token_ = c.value("image_token_id", 10);
    image_break_token_ = c.value("image_break_token_id", 12);
    image_end_token_ = c.value("image_end_token_id", 13);
    if (merge_ != 2) throw std::runtime_error("nemochonk vision: only spatial_merge_size=2 supported");
    if (head_dim_ % 2 != 0) throw std::runtime_error("nemochonk vision: odd head_dim");
    layers_ = (layer_limit < 0) ? 0u : ((layer_limit > 0) ? std::min<uint32_t>(depth_, uint32_t(layer_limit)) : depth_);
    check_weights();
}

NemochonkVision::~NemochonkVision() = default;

void NemochonkVision::check_weights() const {
    const uint64_t E = hidden_, F = inter_, O = out_hidden_;
    w_.check("vision.patch_conv", DType::BF16, {E, 3, patch_, patch_});
    w_.check("vision.ln_pre", DType::BF16, {E});
    for (uint32_t L = 0; L < layers_; ++L) {
        const std::string b = "vision.layers." + std::to_string(L) + ".";
        w_.check(b + "attn_norm", DType::BF16, {E});
        w_.check(b + "wq", DType::BF16, {E, E});
        w_.check(b + "wk", DType::BF16, {E, E});
        w_.check(b + "wv", DType::BF16, {E, E});
        w_.check(b + "wo", DType::BF16, {E, E});
        w_.check(b + "ffn_norm", DType::BF16, {E});
        w_.check(b + "w1", DType::BF16, {F, E});
        w_.check(b + "w3", DType::BF16, {F, E});
        w_.check(b + "w2", DType::BF16, {E, F});
    }
    w_.check("pre_mm_projector_norm", DType::BF16, {E});
    w_.check("patch_merger.merging_layer", DType::BF16, {E, uint64_t(merge_) * merge_ * E});
    w_.check("vision_language_adapter.w_in", DType::BF16, {O, E});
    w_.check("vision_language_adapter.w_out", DType::BF16, {O, O});
}

uint32_t NemochonkVision::bucket_for(uint32_t patches) const {
    for (uint32_t b : {4u, 64u, 256u, 1024u, 2048u, 4096u, 8192u, 12288u, 16384u})
        if (patches <= b) return b;
    throw std::invalid_argument("nemochonk vision: image too large (patches=" + std::to_string(patches) + ")");
}

Recipe& NemochonkVision::recipe(uint32_t NPb, uint32_t n_layers) {
    const std::string key = "nemochonk_vision_N" + std::to_string(NPb) + "_L" + std::to_string(n_layers);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    const uint64_t E = hidden_, NH = heads_, HD = head_dim_, F = inter_, O = out_hidden_, P = patch_;
    const uint64_t K = 3ull * P * P, R = HD / 2, M = uint64_t(merge_) * merge_;
    const uint64_t Gb = NPb / M;
    GraphBuilder g(dev_);
    Ops o(g);
    std::map<std::string, TensorId> ids;
    auto in = [&](const std::string& name, DType dt, Shape shape) {
        if (auto it = ids.find(name); it != ids.end()) return it->second;
        return ids[name] = g.input(name, dt, std::move(shape));
    };
    auto W = [&](const std::string& name, Shape s) { return in(name, DType::BF16, std::move(s)); };

    const auto x = in("x", DType::BF16, {NPb, K});
    const auto cosv = in("cos", DType::F32, {NPb, 1, R, 1});
    const auto sinv = in("sin", DType::F32, {NPb, 1, R, 1});
    const auto mask = in("mask", DType::BF16, {1, 1, 1, NPb});

    // Patch embedding: linear on flattened [C=3, P, P] patches, then ln_pre RMSNorm.
    TensorId h = o.linear_bf16(x, W("vision.patch_conv", {E, K}), "pe");
    h = o.rms_norm(h, W("vision.ln_pre", {E}), eps_, false, "lnpre");

    // 2D RoPE on interleaved pairs (FP32 rotation, BF16 output).
    auto rope = [&](TensorId t, const std::string& n) {
        const auto xf = o.split(o.reshape(o.cast(t, DType::F32, n + "_f"), {NPb, NH, R, 2}, n + "_p"), 3, {1, 1}, n + "_x");
        const auto o1 = o.sub(o.mul(xf[0], cosv, n + "_1c"), o.mul(xf[1], sinv, n + "_2s"), n + "_o1");
        const auto o2 = o.add(o.mul(xf[1], cosv, n + "_2c"), o.mul(xf[0], sinv, n + "_1s"), n + "_o2");
        return o.cast(o.reshape(o.concat({o1, o2}, 3, n + "_cat"), {NPb, NH, HD}, n + "_r"), DType::BF16, n + "_b");
    };
    auto heads4 = [&](TensorId t, const std::string& n) {  // [NP,NH,HD] -> [1,NH,NP,HD]
        return o.reshape(o.transpose(t, {1, 0, 2}, n + "_t"), {1, NH, NPb, HD}, n + "4");
    };
    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(HD)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    for (uint32_t L = 0; L < n_layers; ++L) {
        const std::string b = "vision.layers." + std::to_string(L) + ".", p = "b" + std::to_string(L) + ".";
        const auto n1 = o.rms_norm(h, W(b + "attn_norm", {E}), eps_, false, p + "n1");
        const auto q = heads4(rope(o.reshape(o.linear_bf16(n1, W(b + "wq", {E, E}), p + "wq"), {NPb, NH, HD}, p + "q3"), p + "qr"), p + "q");
        const auto k = heads4(rope(o.reshape(o.linear_bf16(n1, W(b + "wk", {E, E}), p + "wk"), {NPb, NH, HD}, p + "k3"), p + "kr"), p + "k");
        const auto v = heads4(o.reshape(o.linear_bf16(n1, W(b + "wv", {E, E}), p + "wv"), {NPb, NH, HD}, p + "v3"), p + "v");
        const auto att = o.temp(p + "att", DType::BF16, {1, NH, NPb, HD});
        std::vector<TensorId> ins = {q, k, v, mask, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&att, 1), &sp, sizeof(sp));
        const auto a2 = o.reshape(o.transpose(o.reshape(att, {NH, NPb, HD}, p + "a3"), {1, 0, 2}, p + "at"), {NPb, E}, p + "a2");
        h = o.add(h, o.linear_bf16(a2, W(b + "wo", {E, E}), p + "wo"), p + "h1");
        const auto n2 = o.rms_norm(h, W(b + "ffn_norm", {E}), eps_, false, p + "n2");
        const auto g1 = o.linear_bf16(n2, W(b + "w1", {F, E}), p + "w1");
        const auto g3 = o.linear_bf16(n2, W(b + "w3", {F, E}), p + "w3");
        const auto act = o.mul(o.silu(g1, p + "silu"), g3, p + "act");
        h = o.add(h, o.linear_bf16(act, W(b + "w2", {E, F}), p + "w2"), p + "h2");
    }

    // Pre-projector RMSNorm (per patch, before merging), then 2x2 merge, then adapter.
    h = o.rms_norm(h, W("pre_mm_projector_norm", {E}), eps_, false, "prenorm");
    const auto idx = in("merge_idx", DType::I32, {Gb * M});
    const auto gathered = o.gather_rows(h, idx, "gather");
    const auto merged = o.reshape(o.transpose(o.reshape(gathered, {Gb, M, E}, "g4"), {0, 2, 1}, "gt"), {Gb, M * E}, "m2");
    const auto m1 = o.linear_bf16(merged, W("patch_merger.merging_layer", {E, M * E}), "merger");
    const auto a1 = o.linear_bf16(m1, W("vision_language_adapter.w_in", {O, E}), "win");
    const auto ag = o.gelu(a1, true, "gelu");
    const auto y = o.linear_bf16(ag, W("vision_language_adapter.w_out", {O, O}), "wout");
    const auto out = g.input("out", DType::BF16, {Gb, O});
    g.op("identity", {y}, {out});
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

void NemochonkVision::encode(const PixtralImage& img, const DeviceBuffer& out, uint64_t offset) {
    encode_device(img, out, offset, -1);
}

void NemochonkVision::encode_device(const PixtralImage& img, const DeviceBuffer& out, uint64_t byte_offset, int32_t layers) {
    const uint64_t P = patch_, K = 3ull * P * P, R = head_dim_ / 2, M = uint64_t(merge_) * merge_;
    const uint64_t NP = uint64_t(img.grid_h) * img.grid_w, G = NP / M;
    if (!NP || img.grid_h % merge_ || img.grid_w % merge_ || img.patches.size() != NP * K)
        throw std::invalid_argument("nemochonk vision: bad image grid / patch count");
    uint32_t n_layers = layers_;
    if (layers >= 0) {
        n_layers = (layers == 0) ? depth_ : std::min<uint32_t>(depth_, uint32_t(layers));
        if (n_layers > layers_)
            throw std::invalid_argument("nemochonk vision: requested layers exceed configured layer_limit");
    }
    const uint64_t out_bytes = G * uint64_t(out_hidden_) * 2;
    if (byte_offset > out.size() || out_bytes > out.size() - byte_offset)
        throw std::invalid_argument("nemochonk vision: output buffer too small");
    const uint32_t NPb = bucket_for(uint32_t(NP));
    const uint64_t Gb = NPb / M;
    const uint64_t ox = 0, oc = align128(ox + NPb * K * 2), os = align128(oc + NPb * R * 4),
                   oi = align128(os + NPb * R * 4), om = align128(oi + Gb * M * 4), total = align128(om + NPb * 2);
    if (total > staging_->size()) staging_ = std::make_unique<HostBuffer>(dev_, total);
    if (total > in_bytes_) {
        in_ = DeviceBuffer(dev_, total);
        in_bytes_ = total;
    }
    auto* base = staging_->as<uint8_t>();
    auto* x = reinterpret_cast<uint16_t*>(base + ox);
    for (uint64_t i = 0; i < NP * K; ++i) x[i] = to_bf16(img.patches[i]);
    if (NPb > NP) std::memset(x + NP * K, 0, (NPb - NP) * K * 2);
    auto* cs = reinterpret_cast<float*>(base + oc);
    auto* sn = reinterpret_cast<float*>(base + os);
    // 2D RoPE: pair i<32 -> row * freq[2i], pair i>=32 -> col * freq[2(i-32)+1];
    // freq[j] = theta^(-2j/128) (precompute_freqs_cis_2d).
    const uint64_t Q = R / 2;
    std::vector<float> fh(Q), fw(Q);
    for (uint64_t i = 0; i < Q; ++i) {
        fh[i] = float(1.0 / std::pow(double(theta_), double(4 * i) / double(head_dim_)));
        fw[i] = float(1.0 / std::pow(double(theta_), double(4 * i + 2) / double(head_dim_)));
    }
    for (uint64_t p = 0; p < NP; ++p) {
        const uint64_t row = p / img.grid_w, col = p % img.grid_w;
        for (uint64_t i = 0; i < R; ++i) {
            const double angle = (i < Q) ? double(row) * fh[i] : double(col) * fw[i - Q];
            cs[p * R + i] = float(std::cos(angle));
            sn[p * R + i] = float(std::sin(angle));
        }
    }
    if (NPb > NP) {
        std::fill_n(cs + NP * R, (NPb - NP) * R, 1.0f);
        std::fill_n(sn + NP * R, (NPb - NP) * R, 0.0f);
    }
    auto* midx = reinterpret_cast<int32_t*>(base + oi);
    const uint32_t gw2 = img.grid_w / 2;
    for (uint64_t gg = 0; gg < G; ++gg) {
        const uint32_t gr = uint32_t(gg / gw2), gc = uint32_t(gg % gw2);
        const int32_t p00 = int32_t((2 * gr) * img.grid_w + 2 * gc);
        const int32_t p01 = p00 + 1, p10 = p00 + int32_t(img.grid_w), p11 = p10 + 1;
        midx[gg * 4 + 0] = p00; midx[gg * 4 + 1] = p01; midx[gg * 4 + 2] = p10; midx[gg * 4 + 3] = p11;
    }
    for (uint64_t gg = G; gg < Gb; ++gg) midx[gg * 4 + 0] = midx[gg * 4 + 1] = midx[gg * 4 + 2] = midx[gg * 4 + 3] = 0;
    auto* mk = reinterpret_cast<uint16_t*>(base + om);
    const uint16_t mk_ok = to_bf16(0.0f), mk_pad = to_bf16(-1e30f);
    std::fill_n(mk, NP, mk_ok);
    if (NPb > NP) std::fill_n(mk + NP, NPb - NP, mk_pad);

    stream_.upload(*staging_, 0, in_, 0, total);
    auto& r = recipe(NPb, n_layers);
    const DeviceBuffer* out_buf = &out;
    uint64_t out_off = byte_offset;
    const bool use_scratch = (Gb > G);
    if (use_scratch) {
        const uint64_t need = Gb * uint64_t(out_hidden_) * 2;
        if (need > out_scratch_bytes_) {
            out_scratch_ = DeviceBuffer(dev_, need);
            out_scratch_bytes_ = need;
        }
        out_buf = &out_scratch_;
        out_off = 0;
    }
    std::vector<Binding> b = {{"x", &in_, ox}, {"cos", &in_, oc}, {"sin", &in_, os}, {"merge_idx", &in_, oi},
                              {"mask", &in_, om}, {"out", out_buf, out_off}};
    for (const auto& t : r.tensors())
        if (w_.has(t.name)) b.push_back(w_.bind(t.name, t.name));
    Event e0(dev_), e1(dev_);
    e0.record(stream_);
    r.enqueue(stream_, b);
    if (use_scratch) stream_.copy(out_scratch_, 0, out, byte_offset, G * out_hidden_ * 2);
    e1.record(stream_);
    stream_.synchronize();
    last_ms_ = Event::elapsed_ms(e0, e1);
    last_patches_ = uint32_t(NP);
    last_bucket_ = NPb;
}

}  // namespace g2e
