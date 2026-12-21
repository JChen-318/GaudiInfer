// Muse-Glimmer-1.5-30B 50L ViT-G/14 vision encoder + adapter + projection on Gaudi2.
//
// Preprocessing: smart resize (CPython tuple-set tie-breaking) -> PIL-exact Lanczos-3 resize ->
// ((u8/255)-0.5)/0.5 normalisation -> temporal duplication -> patch flatten [pt, C, 14, 14].
// Tower: patch linear + bilinear 32x32 learned pos grid + LayerNorm ln_pre -> 50 blocks (LayerNorm,
// bias qkv, 2D axial RoPE theta=10000, 32x32 window or full bidirectional SDPA, bias proj + residual,
// LayerNorm, bias fc1, exact GELU, bias fc2 + residual) -> LayerNorm ln_post -> channel-major 2x2
// pixel shuffle (video: 2x2 FP32 spatial avg-pool first) -> adapter gelu(fc2(gelu(fc1))) -> vision_proj
// -> weightless FP32 RMSNorm. Weights are used losslessly in BF16.
#pragma once

#include "g2e/vision.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace g2e {

struct MuseVisionConfig {
    uint32_t layers = 50;
    uint32_t hidden_size = 1536;
    uint32_t intermediate_size = 8960;
    uint32_t num_attention_heads = 16;
    uint32_t head_dim = 96;
    float layer_norm_eps = 1e-5f;
    float rms_norm_eps = 1e-5f;
    uint32_t patch_size = 14;
    uint32_t patch_temporal = 2;
    uint32_t merge_size = 2;
    uint32_t pos_emb_height = 32;
    uint32_t pos_emb_width = 32;
    bool use_ij_pos_encoding = true;
    uint32_t video_compression_ratio = 4;
    float rope_theta = 10000.0f;
    std::vector<std::string> layer_types;
    uint32_t out_hidden_size = 6144;
    uint32_t projector_hidden_size = 4096;
    uint32_t text_hidden_size = 6656;
    uint32_t max_image_tokens = 4096;
    uint32_t max_video_frame_tokens = 256;
    int32_t image_token_id = 200092;
    int32_t image_start_token_id = 200080;
    int32_t image_end_token_id = 200081;
    int32_t video_token_id = 200091;
    int32_t vid_start_token_id = 200082;
    int32_t vid_end_token_id = 200083;
    int32_t vid_frame_separator_token_id = 200087;
    float video_fps = 2.0f;
    uint32_t video_num_frames = 600;
    std::array<float, 3> image_mean{{0.5f, 0.5f, 0.5f}};
    std::array<float, 3> image_std{{0.5f, 0.5f, 0.5f}};

    static MuseVisionConfig from_pack(const WeightPack& pack);
};

// Smart resize matching tools/muse_ref/muse_ref.py:smart_resize, including CPython set-order
// tie-breaking between equal-cost (floor/ceil) grid candidates. Returns {resized_h, resized_w}.
std::pair<uint32_t, uint32_t> muse_smart_resize(int height, int width, uint32_t mult = 28,
                                                uint32_t max_tokens = 4096);

// PIL-compatible Lanczos-3 (a=3, antialiased filterscale, 22-bit fixed-point separable H-then-V,
// clipped uint8 intermediate). Exact byte copy when dst dimensions equal source dimensions.
std::vector<uint8_t> muse_resize_rgb_lanczos(const uint8_t* src, int src_w, int src_h, int dst_w,
                                             int dst_h);

// Reusable Lanczos plan: precomputes both separable axes once so multi-frame callers (video decode)
// avoid rebuilding kernels for every frame. `muse_resize_rgb_lanczos_into` produces bit-identical
// output to `muse_resize_rgb_lanczos`; `workspace` is optional per-thread scratch reuse.
struct MuseLanczosAxis {
    int32_t ksize = 0;
    std::vector<int32_t> bounds;  // 2 per output pixel: {start, count}
    std::vector<int32_t> kk;      // out_size * ksize
};
struct MuseLanczosPlan {
    int src_w = 0, src_h = 0, dst_w = 0, dst_h = 0;
    MuseLanczosAxis hx, vx;
    bool identity() const { return src_w == dst_w && src_h == dst_h; }
};
struct MuseLanczosWorkspace {
    std::vector<uint8_t> horiz;
    std::vector<uint8_t> transposed;
    std::vector<uint8_t> transposed_v;
};
MuseLanczosPlan muse_prepare_lanczos_plan(int src_w, int src_h, int dst_w, int dst_h);
void muse_resize_rgb_lanczos_into(const uint8_t* src, const MuseLanczosPlan& plan, uint8_t* dst,
                                  MuseLanczosWorkspace* workspace = nullptr);

// Self-contained FIPS-180-4 SHA-256 over: 1-byte tag, little-endian u32 grid_h, grid_w, resized_h,
// resized_w, rows_tok, cols_tok, then each float32 patch value as little-endian IEEE-754 bits with
// -0.0f canonicalised to +0.0f.
std::array<uint8_t, 32> sha256_muse_image(const VisionImage& img, char tag = 'I');

// RGB 8-bit -> Muse VisionImage: smart_resize (mult=patch*merge) -> Lanczos-3 -> normalise
// ((u8/255)-0.5)/0.5 -> duplicate patch_temporal -> flatten [grid_h, grid_w, pt, C, ps, ps].
VisionImage preprocess_muse_image(const uint8_t* rgb, int width, int height, uint32_t max_tokens = 4096,
                                  uint32_t patch_size = 14, uint32_t merge_size = 2,
                                  uint32_t patch_temporal = 2);

class MuseVision {
public:
    MuseVision(const Device& device, const Stream& stream, const WeightPack& pack);
    ~MuseVision();

    // Features of one image: BF16 [tokens, text_hidden] written at byte_offset of out. Synchronous.
    void encode(const VisionImage& img, const DeviceBuffer& out_bf16, uint64_t byte_offset);

    // Direct patches input. patches_f32 is laid out [grid_t, grid_h, grid_w, pt, C, ps, ps] flattened to
    // [grid_t * grid_h * grid_w, patch_dim]. Each temporal group is encoded independently and its tokens
    // are written sequentially to out_bf16. is_video applies 2x2 FP32 spatial average pooling before the
    // channel-major 2x2 pixel shuffle. For video, temporal groups are packed along a batch dimension
    // (batched-B [B_b, NH, S_b, HD] attention) with strict structural cross-group isolation. Production
    // recipes use max_B = 2 (largest cap keeping BF16 batched-vs-single parity <= 1e-4 while speeding up
    // multi-group videos across all resolutions); max_chunk_patches caps B_b * S_b with S_b <= 16384,
    // and max_chunk_patches <= 1 forces one group at a time (B_b = 1).
    void encode_patches(const float* patches_f32, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                        bool is_video, const DeviceBuffer& out_bf16, uint64_t byte_offset,
                        uint32_t max_chunk_patches = 16384u);

    // Precompile the image recipes for patch_buckets.
    void warmup(const std::vector<uint32_t>& patch_buckets = {256u, 1024u, 4096u});
    // Precompile the exact production batched-B (max_B = 2) video recipes for the spatial buckets implied
    // by patch_buckets, deduplicated by (S_b, B_b) so each recipe is compiled and executed once:
    //   256 -> (128, 2); 512 -> (256, 2); 1024, 2048, 4096, 8192 -> (S_b, 1) and (S_b, 2);
    //   16384 -> (16384, 1).
    void warmup_video(const std::vector<uint32_t>& patch_buckets = {256u, 1024u, 4096u});

    const MuseVisionConfig& config() const { return cfg_; }
    uint32_t out_hidden() const { return cfg_.text_hidden_size; }
    uint32_t max_image_tokens() const { return cfg_.max_image_tokens; }
    int32_t image_token_id() const { return cfg_.image_token_id; }
    int32_t image_start_token_id() const { return cfg_.image_start_token_id; }
    int32_t image_end_token_id() const { return cfg_.image_end_token_id; }
    uint32_t max_video_frame_tokens() const { return cfg_.max_video_frame_tokens; }
    int32_t video_token_id() const { return cfg_.video_token_id; }
    int32_t vid_start_token_id() const { return cfg_.vid_start_token_id; }
    int32_t vid_end_token_id() const { return cfg_.vid_end_token_id; }
    int32_t vid_frame_separator_token_id() const { return cfg_.vid_frame_separator_token_id; }
    float video_fps() const { return cfg_.video_fps; }
    uint32_t video_num_frames() const { return cfg_.video_num_frames; }
    uint64_t weight_hbm_bytes() const { return weight_hbm_bytes_; }
    uint32_t bucket_for(uint32_t patches) const;
    double last_ms() const { return last_ms_; }
    uint32_t last_patches() const { return last_patches_; }
    uint32_t last_bucket() const { return last_bucket_; }

    // Default-OFF debug capture of patch_embed, vit_layer0, vit_layer3, vit_shuffled, adapter_out,
    // final_emb (float32). Enabling uses dedicated recipe variants; disabled adds no graph nodes.
    void set_dump(bool on);
    const std::map<std::string, std::vector<float>>& dumps() const { return dumps_; }
    // Video-only debug capture of the post-pool / pre-shuffle [NPool_actual, E] tensor (float32).
    // Kept separate from dumps() so the six official dump keys remain unchanged.
    const std::vector<float>& video_pooled_dump() const { return video_pooled_dump_; }

private:
    Recipe& recipe(uint32_t spatial_bucket, uint32_t batch_bucket, bool is_video);
    void check_weights() const;
    std::vector<float> download_bf16_floats(const DeviceBuffer& buf, uint64_t byte_offset, uint64_t elems);

    Device dev_;
    const Stream& stream_;
    const WeightPack& w_;
    MuseVisionConfig cfg_;
    uint64_t weight_hbm_bytes_ = 0;
    std::map<std::string, std::unique_ptr<Recipe>> recipes_;
    std::unique_ptr<HostBuffer> staging_;
    DeviceBuffer in_;
    uint64_t in_bytes_ = 0;
    // Video path: static spatial metadata uploaded once per encode_patches call; per-(B_b, g_chunk)
    // pool/shuffle tables uploaded only when that layout changes; double-buffered pixel staging
    // (2 pinned host buffers + 2 device buffers + 2 completion events) overlaps CPU conversion/H2D
    // of chunk k+1 with Gaudi2 ViT execution of chunk k.
    std::unique_ptr<HostBuffer> meta_host_;
    DeviceBuffer meta_dev_;
    uint64_t meta_bytes_ = 0;
    std::unique_ptr<HostBuffer> idx_host_;
    DeviceBuffer idx_dev_;
    uint64_t idx_bytes_ = 0;
    std::unique_ptr<HostBuffer> pix_host_[2];
    DeviceBuffer pix_dev_[2];
    std::unique_ptr<Event> pix_event_[2];
    bool pix_slot_pending_[2] = {false, false};
    DeviceBuffer out_scratch_;
    uint64_t out_scratch_bytes_ = 0;
    DeviceBuffer dump_dev_;
    uint64_t dump_bytes_ = 0;
    std::unique_ptr<HostBuffer> dl_stage_;
    bool dump_ = false;
    std::map<std::string, std::vector<float>> dumps_;
    std::vector<float> video_pooled_dump_;
    double last_ms_ = 0;
    uint32_t last_patches_ = 0, last_bucket_ = 0;
};

}  // namespace g2e
