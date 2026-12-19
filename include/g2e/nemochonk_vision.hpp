// NemoChonk Nano (Mistral 5 Nano) Pixtral vision encoder on the device.
//
// Preprocessing mirrors mistral_common ImageEncoder (grid = ceil(dim/28) merged tokens, cv2.INTER_AREA resize
// to (28*cols, 28*rows), CLIP normalisation, 14px patches row-major with inner [C, P, P] order).
// Tower: patch_conv (linear on 3*14*14) -> RMSNorm ln_pre -> 30 blocks (RMSNorm, 16-head x 128 bidirectional
// SDPA with 2D RoPE on interleaved pairs, RMSNorm, gated SiLU FFN w1/w3/w2) -> pre_mm_projector_norm (RMSNorm)
// -> 2x2 patch merger (channel-major unfold order, 8192->2048) -> adapter (w_in 2048->3072, GELU tanh, w_out).
// Pack: tools/convert_nemochonk.py --component vision (vision.g2w); see docs/nemochonk/vision.md / vision-impl.md.
#pragma once

#include "g2e/graph.hpp"
#include "g2e/runtime.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace g2e {

struct PixtralPreprocessConfig {
    uint32_t patch = 14;
    uint32_t merge = 2;
    int max_image_size = 1540;
};

struct PixtralGrid {
    uint32_t cols_tok = 0, rows_tok = 0;    // merged image tokens per side
    uint32_t resized_w = 0, resized_h = 0;  // pixels = 28 * tokens
    uint32_t grid_h = 0, grid_w = 0;        // 14px patches = 2 * tokens
    uint32_t tokens() const { return cols_tok * rows_tok; }
};

// One image after preprocessing: patches row-major over the (grid_h x grid_w) patch grid, each patch
// [C, P, P] flattened (C outer, row, col) matching patch_conv's weight layout.
struct PixtralImage {
    uint32_t width = 0, height = 0;        // original pixels
    uint32_t resized_w = 0, resized_h = 0; // resized pixels
    uint32_t grid_h = 0, grid_w = 0;       // patches
    uint32_t rows_tok = 0, cols_tok = 0;   // merged token grid (0 => derive from grid / 4)
    std::vector<float> patches;            // [grid_h * grid_w, 3 * P * P], already normalised
    uint32_t tokens() const { return (rows_tok && cols_tok) ? rows_tok * cols_tok : grid_h * grid_w / 4; }
};

// mistral_common ImageEncoder._image_to_num_tokens + resize target (downscale only if a side exceeds
// max_image_size; round() ties-to-even; ceil to patch*merge).
PixtralGrid pixtral_grid(int width, int height, const PixtralPreprocessConfig& cfg = {});

// Prompt layout for one image: ([IMG] * cols + [IMG_BREAK]) * rows, final [IMG_BREAK] -> [IMG_END].
std::vector<int32_t> pixtral_image_tokens(uint32_t rows_tok, uint32_t cols_tok, int32_t image_token = 10,
                                          int32_t break_token = 12, int32_t end_token = 13);

// OpenCV INTER_AREA-compatible float32 HWC resize (cv2.resize semantics: true area when both sides shrink,
// integer fast path, bilinear-emulation fallback when any side grows). Exposed for tests.
std::vector<float> pixtral_resize_area_f32(const float* src_hwc, int width, int height, int out_w, int out_h);

// RGB 8-bit -> normalised CHW float32 at (out_w, out_h) using pixtral_resize_area_f32 + CLIP stats.
std::vector<float> pixtral_resize_normalize(const uint8_t* rgb, int width, int height, int out_w, int out_h);

// Full preprocessing: RGB 8-bit -> PixtralImage (grid, resized size, normalised patches).
PixtralImage preprocess_pixtral_image(const uint8_t* rgb, int width, int height,
                                      const PixtralPreprocessConfig& cfg = {});

// Self-contained FIPS-180-4 SHA-256 over the image geometry and normalised pixels:
// (grid_h, grid_w, resized_h, resized_w, rows_tok, cols_tok) as little-endian u32, then every normalised
// float32 pixel as little-endian IEEE-754 bits with -0.0f canonicalised to +0.0f.
std::array<uint8_t, 32> sha256_pixtral_image(const PixtralImage& img);

class NemochonkVision {
public:
    // `layer_limit` 0 = all layers from the pack header (30); >0 stops after that many transformer blocks; <0 = 0 blocks
    // (still applies pre_mm_projector_norm + merger + adapter) for partial-layer parity tests.
    NemochonkVision(const Device& device, const Stream& stream, const WeightPack& pack, int layer_limit = 0);
    ~NemochonkVision();

    // Features of one image: BF16 [img.tokens(), out_hidden] written at `offset` of `out`. Synchronous.
    void encode(const PixtralImage& img, const DeviceBuffer& out, uint64_t offset);
    // Direct-on-device BF16 output at `byte_offset` of `out` (same launch path as encode; `layers` < 0 uses the
    // layer count configured at construction, 0 = all layers). Synchronous on the owner's stream.
    void encode_device(const PixtralImage& img, const DeviceBuffer& out, uint64_t byte_offset, int32_t layers = -1);

    uint32_t out_hidden() const { return out_hidden_; }
    uint32_t patch() const { return patch_; }
    uint32_t patch_size() const { return patch_; }
    uint32_t merge() const { return merge_; }
    uint32_t merge_size() const { return merge_; }
    uint32_t layers() const { return layers_; }
    uint32_t max_image_size() const { return max_image_size_; }
    int32_t image_token() const { return image_token_; }
    int32_t image_break_token() const { return image_break_token_; }
    int32_t image_end_token() const { return image_end_token_; }
    uint32_t bucket_for(uint32_t patches) const;
    double last_ms() const { return last_ms_; }
    uint32_t last_patches() const { return last_patches_; }
    uint32_t last_bucket() const { return last_bucket_; }

private:
    Recipe& recipe(uint32_t patches_bucket, uint32_t layers);
    void check_weights() const;

    Device dev_;
    const Stream& stream_;
    const WeightPack& w_;
    uint32_t depth_, layers_, hidden_, heads_, head_dim_, inter_, patch_, merge_, out_hidden_, max_image_size_;
    float eps_, theta_;
    int32_t image_token_, image_break_token_, image_end_token_;
    std::map<std::string, std::unique_ptr<Recipe>> recipes_;
    std::unique_ptr<HostBuffer> staging_;
    DeviceBuffer in_;
    uint64_t in_bytes_ = 0;
    DeviceBuffer out_scratch_;
    uint64_t out_scratch_bytes_ = 0;
    double last_ms_ = 0;
    uint32_t last_patches_ = 0, last_bucket_ = 0;
};

}  // namespace g2e
