// Qwen4-35B-A3B-FP8 (Qwen4MoeForConditionalGeneration) engine on Gaudi2.
// Prefill (T >= 128): Synapse Rocket-GDN + QSA dense/O(1)-tiled-sparse + Direct Rolling-SRAM Exact BF16 MoE.
// Short prompts & Decode (T < 128, T=1, Verify4/8/16): 100% Direct MME+TPC+SRAM FP8 + Native 1L MTP / RadixArk DFlash2.
#include "g2e/qwen4_moe.hpp"
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/gdn.hpp"
#include "g2e/numeric.hpp"

#include <nlohmann/json.hpp>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace g2e {

namespace {

constexpr float kMaskNeg = -1.0e9f;

std::string LwM(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }

void output_m(GraphBuilder& g, const std::string& name, TensorId t) {
    const auto d = g.desc(t);
    const auto out = g.input(name, d.dtype, d.shape);
    g.op("identity", {t}, {out});
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------- Config
Qwen4MoeConfig Qwen4MoeConfig::from_pack(const WeightPack& pack) {
    const auto hdr = nlohmann::json::parse(pack.header_json());
    const auto& c = hdr.at("config");
    Qwen4MoeConfig o;
    o.layers = hdr.value("layers", c.value("num_hidden_layers", 40u));
    o.hidden = c.value("hidden_size", 2048u);
    o.hc_count = c.value("hc_count", 4u);
    o.hc_lowrank = c.value("hc_lowrank_dim", 256u);
    o.vocab = c.value("vocab_size", 248320u);
    o.heads = c.value("num_attention_heads", 16u);
    o.kv_heads = c.value("num_key_value_heads", 2u);
    o.head_dim = c.value("head_dim", 256u);
    o.eps = c.value("rms_norm_eps", 1e-6f);
    o.has_mtp = hdr.value("has_mtp", false) && pack.has("mtp.L0.attn.qkv_idx");

    if (c.contains("rope_parameters")) {
        const auto& rp = c.at("rope_parameters");
        o.rope_theta = rp.value("rope_theta", 1e7);
        o.rotary_dim = uint32_t(std::llround(double(o.head_dim) * rp.value("partial_rotary_factor", 0.25)));
        if (rp.contains("mrope_section")) o.mrope_section = rp.at("mrope_section").get<std::vector<uint32_t>>();
    } else {
        o.rope_theta = c.value("rope_theta", 1e7);
        o.rotary_dim = uint32_t(std::llround(double(o.head_dim) * c.value("partial_rotary_factor", 0.25)));
    }

    o.indexer_heads = c.value("indexer_n_heads", 4u);
    o.indexer_kv_heads = c.value("indexer_n_kv_heads", 1u);
    o.indexer_dim = c.value("indexer_head_dim", 128u);
    o.indexer_compress = c.value("indexer_compress_ratio", 4u);
    o.indexer_budget = c.value("indexer_budget", 2048u);

    o.lin_k_heads = c.value("linear_num_key_heads", 16u);
    o.lin_v_heads = c.value("linear_num_value_heads", 32u);
    o.lin_k_dim = c.value("linear_key_head_dim", 128u);
    o.lin_v_dim = c.value("linear_value_head_dim", 128u);
    o.conv_kernel = c.value("linear_conv_kernel_dim", 4u);

    o.experts = c.value("num_experts", 256u);
    o.topk = c.value("num_experts_per_tok", 8u);
    o.moe_inter = c.value("moe_intermediate_size", 512u);
    o.shared_inter = c.value("shared_expert_intermediate_size", 512u);

    auto get_tok_id = [&](const char* key, int32_t def) -> int32_t {
        if (hdr.contains(key) && !hdr.at(key).is_null()) {
            const auto& v = hdr.at(key);
            return v.is_array() ? v.at(0).get<int32_t>() : v.get<int32_t>();
        }
        if (c.contains(key) && !c.at(key).is_null()) {
            const auto& v = c.at(key);
            return v.is_array() ? v.at(0).get<int32_t>() : v.get<int32_t>();
        }
        return def;
    };
    o.eos_token_id = get_tok_id("eos_token_id", 248044);
    o.image_token_id = get_tok_id("image_token_id", 248056);
    o.vision_start_id = get_tok_id("vision_start_token_id", 248053);
    o.vision_end_id = get_tok_id("vision_end_token_id", 248054);

    o.is_qsa.resize(o.layers, false);
    const auto kinds = hdr.contains("layer_kinds") ? hdr.at("layer_kinds").get<std::vector<std::string>>()
                                                   : c.at("layer_types").get<std::vector<std::string>>();
    for (uint32_t i = 0; i < o.layers; ++i) {
        const auto& k = kinds.at(i);
        o.is_qsa[i] = (k == "indexed_attention" || k == "full_attention");
    }

    if (hdr.contains("ple") && !hdr.at("ple").is_null()) {
        const auto& p = hdr.at("ple");
        o.ple.enabled = true;
        o.ple.layer_idx = p.at("layer_idx").get<uint32_t>();
        o.ple.shard_rows = p.at("shard_rows").get<uint32_t>();
        o.ple.num_shards = p.at("num_shards").get<uint32_t>();
        o.ple.head_dim = p.at("head_dim").get<uint32_t>();
        o.ple.ngram_size = p.at("ngram_size").get<uint32_t>();
        o.ple.heads_per_ngram = p.at("heads_per_ngram").get<uint32_t>();
        o.ple.embed_dim = p.at("ple_embed_dim").get<uint32_t>();
        o.ple.conv_kernel = p.at("ple_conv_kernel_size").get<uint32_t>();
        o.ple.weight_scale = p.at("weight_scale").get<float>();
        o.ple.eos_token_id = p.at("eos_token_id").get<int64_t>();
        o.ple.multipliers = p.at("layer_multipliers").get<std::vector<int64_t>>();
        o.ple.head_offsets = p.at("ngram_heads_offsets").get<std::vector<int64_t>>();
        o.ple.head_vocab_sizes = p.at("ngram_heads_vocab_sizes").get<std::vector<int64_t>>();
        if (p.contains("shard_files") && p.at("shard_files").is_array()) {
            o.ple.shard_files = p.at("shard_files").get<std::vector<std::string>>();
        }
    }
    return o;
}

// ------------------------------------------------------------------------------------------------------------- Qwen4Moe
Qwen4Moe::Qwen4Moe(const Device& device, const Stream& stream, const WeightPack& weights,
                   const std::string& model_dir, uint32_t max_context, uint32_t max_slots, uint32_t init_cap)
    : dev_(device), stream_(stream), ple_stream_(device), sync_ev_(device), w_(weights), cfg_(Qwen4MoeConfig::from_pack(weights)),
      max_ctx_(max_context), max_slots_(std::clamp(max_slots, 1u, 8u)), staging_(device, kStagingBytes) {
    if (max_ctx_ % 256) throw std::invalid_argument("qwen4_moe: max_context must be a multiple of 256");
    cap_ = (init_cap == UINT32_MAX) ? max_ctx_ : std::min(init_cap, max_ctx_);
    if (cap_ % 256) throw std::invalid_argument("qwen4_moe: init_cap must be a multiple of 256");

    if (cfg_.ple.enabled && !model_dir.empty()) ple_.open(model_dir, cfg_.ple);

    gdn_idx_.assign(cfg_.layers, -1);
    qsa_idx_.assign(cfg_.layers, -1);
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_qsa[i]) qsa_idx_[i] = int(n_qsa_++);
        else gdn_idx_[i] = int(n_gdn_++);
    }

    const uint32_t r2 = cfg_.rotary_dim / 2;
    inv_freq_.resize(r2);
    for (uint32_t i = 0; i < r2; ++i)
        inv_freq_[i] = float(1.0 / std::pow(cfg_.rope_theta, double(2 * i) / double(cfg_.rotary_dim)));

    const uint64_t H = cfg_.hidden, HC = cfg_.hc_count, NH = cfg_.heads, D = cfg_.head_dim;
    for (int s = 0; s < 2; ++s) h_[s] = DeviceBuffer(dev_, uint64_t(kMaxT) * HC * H * 2);
    ple_emb_    = DeviceBuffer(dev_, uint64_t(kMaxT) * H * 2);
    tok_ids_    = DeviceBuffer(dev_, uint64_t(kMaxT) * 4);
    rows_       = DeviceBuffer(dev_, uint64_t(kMaxT) * 4);
    pos0_buf_   = DeviceBuffer(dev_, 2048);
    cos_buf_    = DeviceBuffer(dev_, uint64_t(kMaxT) * r2 * 4);
    sin_buf_    = DeviceBuffer(dev_, uint64_t(kMaxT) * r2 * 4);
    mask_buf_   = DeviceBuffer(dev_, uint64_t(2048) * 2048 * 2);
    q_buf_      = DeviceBuffer(dev_, uint64_t(kMaxT) * NH * D * 2);
    gate_buf_   = DeviceBuffer(dev_, uint64_t(kMaxT) * NH * D * 2);
    idx_q_buf_  = DeviceBuffer(dev_, uint64_t(kMaxT) * cfg_.indexer_heads * cfg_.indexer_dim * 2);
    inj_scr_    = DeviceBuffer(dev_, uint64_t(kMaxT) * HC * 2);
    gdn_idx0_   = DeviceBuffer(dev_, 256);
    gdn_acc1_   = DeviceBuffer(dev_, 256);
    logits_buf_ = DeviceBuffer(dev_, uint64_t(max_slots_) * cfg_.vocab * 4);
    argmax_buf_ = DeviceBuffer(dev_, 256);

    {
        auto* p = staging_.as<int32_t>();
        p[0] = 0; p[1] = 1;
        stream_.upload(staging_, 0, gdn_idx0_, 0, 4);
        stream_.upload(staging_, 4, gdn_acc1_, 0, 4);
        for (uint32_t C : {8u, 16u, 32u, 64u}) {
            const std::string pref = "chunk" + std::to_string(C) + ".";
            for (const auto& gc : gdn_chunk_constants(C)) {
                const size_t bytes = gc.values.size() * 4;
                DeviceBuffer db(dev_, bytes);
                std::memcpy(staging_.data(), gc.values.data(), bytes);
                stream_.upload(staging_, 0, db, 0, bytes);
                stream_.synchronize();
                chunk_consts_.emplace(pref + gc.name, std::move(db));
            }
        }
        stream_.synchronize();
    }

    seqs_.resize(1);
    active_slot_ = 0;
    Seq s0;
    alloc_seq_states(s0, cap_);
    swap_seq(s0);
    reset();

    direct_ = std::make_unique<Qwen4MoeDirect>(*this);
    if (direct_->ready()) {
        // Warmup Synapse TPC + MME hardware context with one tiny head_recipe launch before DirectRuntime runs!
        stream_.zero(h_[0], 0, uint64_t(cfg_.hc_hidden()) * 2);
        auto& rh = head_recipe(1, true);
        const std::vector<Binding> b = {
            {"h_in", &h_[0], 0},
            w_.bind("final_hc.norm", "final_hc.norm"),
            w_.bind("final_hc.down", "final_hc.down"),
            w_.bind("final_hc.up",   "final_hc.up"),
            w_.bind("lm_head",       "lm_head"),
            {"logits_out", &logits_buf_, 0},
            {"argmax_out", &argmax_buf_, 0},
        };
        enqueue(rh, b);
        stream_.synchronize();
        synapse_dirty_ = false;
        direct_->finish_init();
    }
}

Qwen4Moe::~Qwen4Moe() = default;
bool Qwen4Moe::direct_ready() const { return direct_ && direct_->ready(); }
bool Qwen4Moe::dflash2_ready() const { return dflash2_ && dflash2_->ready(); }
bool Qwen4Moe::mtp_ready() const { return direct_ && direct_->mtp_ready(); }

bool Qwen4Moe::attach_dflash2(const WeightPack& draft_pack) {
    if (!direct_ || !direct_->ready() || !direct_->runtime()) {
        std::fprintf(stderr, "[qwen4_moe] cannot attach DFlash2 (DirectRuntime not ready)\n");
        return false;
    }
    DFlash2TargetView view{};
    view.dev                 = &dev_;
    view.stream              = &stream_;
    view.weights             = &w_;
    view.mme_dir             = direct_->mme_dir();
    view.fp8_ready           = direct_->fp8_dense_ready();
    view.lm_head_f8_q        = view.fp8_ready ? direct_->fp8_q_addr("lm_head") : 0;
    view.lm_head_f8_snat     = view.fp8_ready ? direct_->fp8_snat_addr("lm_head") : 0;
    view.isa_row_quant_f8    = direct_->tpc_isa("q4e_row_quant_f8_gaudi2");
    view.isa_fp8_rescale_bf16= direct_->tpc_isa("q4e_fp8_rescale_bf16_gaudi2");
    view.isa_fp8_rescale_f32 = direct_->tpc_isa("q4e_fp8_rescale_f32_gaudi2");
    view.dv_vocab            = direct_->dv_vocab();
    view.dv_lm_head_f8_q     = view.dv_vocab ? direct_->dv_head_q() : 0;
    view.dv_lm_head_f8_snat  = view.dv_vocab ? direct_->dv_head_s() : 0;
    view.dv_ids_dev          = direct_->dv_ids_dev();

    auto df = std::make_unique<Qwen4ExpDFlash2>(view, *direct_->runtime(), draft_pack, uint32_t(seqs_.size()));
    if (!df->ready()) return false;
    const auto& tids = df->config().target_layer_ids;
    tap_idx_.assign(cfg_.layers, -1);
    for (size_t k = 0; k < tids.size(); ++k) {
        if (tids[k] < cfg_.layers) tap_idx_[tids[k]] = int(k);
    }
    if (!taps_buf_.address()) {
        taps_buf_ = DeviceBuffer(dev_, uint64_t(kMaxT + 8) * tids.size() * cfg_.hidden * 2);
    }
    dflash2_ = std::move(df);
    if (std::getenv("G2E_Q4E_DF2_VC") && std::atoi(std::getenv("G2E_Q4E_DF2_VC")) != 0) {
        dflash2_->enable_vericompact(max_ctx_, direct_->vc_topb_addr(), direct_->vc_sc32_addr(), direct_->vc_max_b32());
    }
    dflash2_->select_slot(active_slot_);
    direct_->clear_layer_plans();
    return true;
}

void Qwen4Moe::alloc_seq_states(Seq& s, uint32_t cap) {
    s.cap = cap;
    s.pos = 0;
    s.mtp_pos = 0;
    s.state_side = 0;
    s.ssm_side = 0;
    s.mtp_side = 0;
    s.mrope_delta = 0;
    s.ple_ctx = {cfg_.ple.eos_token_id, cfg_.ple.eos_token_id};

    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t Cg = cfg_.gdn_conv_channels(), KC = cfg_.conv_kernel;
    const uint64_t HC_H = cfg_.hc_hidden();

    s.k_cache.resize(n_qsa_);
    s.v_cache.resize(n_qsa_);
    s.idx_blk_k.resize(n_qsa_);
    for (int side = 0; side < 2; ++side) {
        s.idx_tail_k[side].resize(n_qsa_);
        s.idx_tail_cs[side].resize(n_qsa_);
    }
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (cap > 0) {
            s.k_cache[qi]   = DeviceBuffer(dev_, KV * cap * D * 2);
            s.v_cache[qi]   = DeviceBuffer(dev_, KV * cap * D * 2);
            s.idx_blk_k[qi] = DeviceBuffer(dev_, uint64_t(blk_cap(cap)) * ID * 2);
        }
        for (int side = 0; side < 2; ++side) {
            s.idx_tail_k[side][qi]  = DeviceBuffer(dev_, uint64_t(cfg_.indexer_compress) * ID * 2);
            s.idx_tail_cs[side][qi] = DeviceBuffer(dev_, 2ull * 64 * 4);
        }
    }

    const uint64_t ssm_l_bytes  = HV * DV * DK * 4;
    const uint64_t conv_l_bytes = (KC - 1) * Cg * 2;
    for (int side = 0; side < 2; ++side) {
        s.gdn_ssm_slab[side]  = DeviceBuffer(dev_, uint64_t(n_gdn_) * ssm_l_bytes);
        s.gdn_conv_slab[side] = DeviceBuffer(dev_, uint64_t(n_gdn_) * conv_l_bytes);
        s.gdn_ssm[side].resize(n_gdn_);
        s.gdn_conv[side].resize(n_gdn_);
        for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
            s.gdn_ssm[side][gi]  = s.gdn_ssm_slab[side].view(uint64_t(gi) * ssm_l_bytes, ssm_l_bytes);
            s.gdn_conv[side][gi] = s.gdn_conv_slab[side].view(uint64_t(gi) * conv_l_bytes, conv_l_bytes);
        }
    }

    if (cfg_.ple.enabled) {
        for (int side = 0; side < 2; ++side)
            s.ple_conv[side] = DeviceBuffer(dev_, uint64_t(cfg_.ple_conv_state_len()) * HC_H * 2);
    }

    if (cfg_.has_mtp) {
        if (cap > 0) {
            s.mtp_k_cache   = DeviceBuffer(dev_, KV * cap * D * 2);
            s.mtp_v_cache   = DeviceBuffer(dev_, KV * cap * D * 2);
            s.mtp_idx_blk_k = DeviceBuffer(dev_, uint64_t(blk_cap(cap)) * ID * 2);
        }
        for (int side = 0; side < 2; ++side) {
            s.mtp_idx_tail_k[side]  = DeviceBuffer(dev_, uint64_t(cfg_.indexer_compress) * ID * 2);
            s.mtp_idx_tail_cs[side] = DeviceBuffer(dev_, 2ull * 64 * 4);
        }
        s.mtp_last_hc = DeviceBuffer(dev_, HC_H * 2);
    }
}

void Qwen4Moe::swap_seq(Seq& s) {
    std::swap(k_cache_, s.k_cache);
    std::swap(v_cache_, s.v_cache);
    std::swap(idx_blk_k_, s.idx_blk_k);
    for (int side = 0; side < 2; ++side) {
        std::swap(idx_tail_k_[side], s.idx_tail_k[side]);
        std::swap(idx_tail_cs_[side], s.idx_tail_cs[side]);
        std::swap(gdn_ssm_slab_[side], s.gdn_ssm_slab[side]);
        std::swap(gdn_conv_slab_[side], s.gdn_conv_slab[side]);
        std::swap(gdn_ssm_[side], s.gdn_ssm[side]);
        std::swap(gdn_conv_[side], s.gdn_conv[side]);
        std::swap(ple_conv_[side], s.ple_conv[side]);
        std::swap(mtp_idx_tail_k_[side], s.mtp_idx_tail_k[side]);
        std::swap(mtp_idx_tail_cs_[side], s.mtp_idx_tail_cs[side]);
    }
    std::swap(mtp_k_cache_, s.mtp_k_cache);
    std::swap(mtp_v_cache_, s.mtp_v_cache);
    std::swap(mtp_idx_blk_k_, s.mtp_idx_blk_k);
    std::swap(mtp_last_hc_, s.mtp_last_hc);
    std::swap(ple_ctx_, s.ple_ctx);
    std::swap(pos_, s.pos);
    std::swap(cap_, s.cap);
    std::swap(mtp_pos_, s.mtp_pos);
    std::swap(state_side_, s.state_side);
    std::swap(ssm_side_, s.ssm_side);
    std::swap(mtp_side_, s.mtp_side);
    std::swap(mrope_delta_, s.mrope_delta);
}

void Qwen4Moe::reset() {
    pos_ = 0;
    mtp_pos_ = 0;
    state_side_ = 0;
    ssm_side_ = 0;
    mtp_side_ = 0;
    mrope_delta_ = 0;
    ple_ctx_ = {cfg_.ple.eos_token_id, cfg_.ple.eos_token_id};
    for (int side = 0; side < 2; ++side) {
        for (auto& b : gdn_ssm_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : gdn_conv_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : idx_tail_k_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : idx_tail_cs_[side]) stream_.zero(b, 0, b.size());
        if (ple_conv_[side].size()) stream_.zero(ple_conv_[side], 0, ple_conv_[side].size());
        if (mtp_idx_tail_k_[side].size()) stream_.zero(mtp_idx_tail_k_[side], 0, mtp_idx_tail_k_[side].size());
        if (mtp_idx_tail_cs_[side].size()) stream_.zero(mtp_idx_tail_cs_[side], 0, mtp_idx_tail_cs_[side].size());
    }
    if (cap_ > 0) {
        // Dense QSA only ever reads [0..2048); sparse QSA masks all blocks >= pos/4 and clamps invalid blocks to 0.
        // set_capacity() already zeroes newly allocated KV/idx buffers once, so reset() only needs to clear the
        // first <=2048 rows (~44 MiB) instead of zeroing 11..23 GiB on every request at 512K..1M!
        const uint64_t z_rows = std::min<uint64_t>(cap_, 2048ull);
        const uint64_t row_b  = uint64_t(cfg_.head_dim) * 2ull;
        const uint64_t h_str  = uint64_t(cap_) * row_b;
        const uint64_t z_blk  = std::min<uint64_t>(cap_ / cfg_.indexer_compress, 512ull) * uint64_t(cfg_.indexer_dim) * 2ull;
        auto zero_kv_head = [&](const DeviceBuffer& b) {
            if (!b.size()) return;
            for (uint64_t h = 0; h < cfg_.kv_heads; ++h) stream_.zero(b, h * h_str, z_rows * row_b);
        };
        for (auto& b : k_cache_) zero_kv_head(b);
        for (auto& b : v_cache_) zero_kv_head(b);
        for (auto& b : idx_blk_k_) if (b.size()) stream_.zero(b, 0, z_blk);
        zero_kv_head(mtp_k_cache_);
        zero_kv_head(mtp_v_cache_);
        if (mtp_idx_blk_k_.size()) stream_.zero(mtp_idx_blk_k_, 0, z_blk);
    }
    if (mtp_last_hc_.size()) stream_.zero(mtp_last_hc_, 0, mtp_last_hc_.size());
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->reset_slot(active_slot_);
}

uint32_t Qwen4Moe::round_capacity(uint32_t rows) const {
    if (rows == 0) return 0;
    for (uint32_t c : {4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u, 524288u, 1048576u})
        if (rows <= c) return std::min(c, max_ctx_);
    return max_ctx_;
}

// The sparse-attention indexer scores more than 65536 blocks in chunks of 65536, so past that the block-key buffers
// are rounded up to whole chunks; the blocks beyond the sequence are masked by position.
// (384000 tokens = 96000 blocks -> 131072; the KV caches keep `cap` rows.)
uint32_t Qwen4Moe::blk_cap(uint32_t cap) const {
    const uint32_t nb = cap / cfg_.indexer_compress;
    return nb <= 65536u ? nb : (nb + 65535u) / 65536u * 65536u;
}

uint64_t Qwen4Moe::kv_bytes_for(uint32_t capacity) const {
    const uint64_t nq = uint64_t(n_qsa_) + (cfg_.has_mtp ? 1ull : 0ull);
    const uint64_t kv = nq * 2 * cfg_.kv_heads * capacity * cfg_.head_dim * 2;
    const uint64_t ik = nq * blk_cap(capacity) * cfg_.indexer_dim * 2;
    return kv + ik;
}

uint64_t Qwen4Moe::slot_kv(uint32_t slot) const {
    if (slot >= seqs_.size()) throw std::out_of_range("qwen4_moe: bad slot");
    return kv_bytes_for(slot == active_slot_ ? cap_ : seqs_[slot].cap);
}

uint64_t Qwen4Moe::kv_total() const {
    uint64_t tot = 0;
    for (uint32_t s = 0; s < seqs_.size(); ++s) tot += slot_kv(s);
    return tot;
}

uint32_t Qwen4Moe::slot_position(uint32_t slot) const { return slot == active_slot_ ? pos_ : seqs_.at(slot).pos; }
uint32_t Qwen4Moe::slot_capacity(uint32_t slot) const { return slot == active_slot_ ? cap_ : seqs_.at(slot).cap; }

uint32_t Qwen4Moe::add_slot(uint32_t capacity) {
    if (seqs_.size() >= max_slots_) throw std::runtime_error("qwen4_moe: max_slots reached");
    Seq s;
    alloc_seq_states(s, std::min(capacity, max_ctx_));
    const uint32_t id = uint32_t(seqs_.size());
    seqs_.push_back(std::move(s));
    if (dflash2_) dflash2_->add_slot();
    const uint32_t prev = active_slot_;
    select_slot(id);
    reset();
    select_slot(prev);
    return id;
}

void Qwen4Moe::select_slot(uint32_t slot) {
    if (slot >= seqs_.size()) throw std::out_of_range("qwen4_moe: bad slot");
    if (slot == active_slot_) return;
    swap_seq(seqs_[active_slot_]);
    active_slot_ = slot;
    swap_seq(seqs_[active_slot_]);
    if (dflash2_) dflash2_->select_slot(slot);
}

void Qwen4Moe::set_capacity(uint32_t capacity) {
    capacity = std::min(capacity, max_ctx_);
    if (capacity == cap_) return;
    if (capacity > 0 && capacity < pos_) throw std::invalid_argument("qwen4_moe: capacity < pos");
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    auto resize_one = [&](DeviceBuffer& kc, DeviceBuffer& vc, DeviceBuffer& ib, uint32_t cur_p) {
        if (capacity == 0) {
            kc = DeviceBuffer{}; vc = DeviceBuffer{}; ib = DeviceBuffer{};
            return;
        }
        DeviceBuffer nk(dev_, KV * capacity * D * 2);
        DeviceBuffer nv(dev_, KV * capacity * D * 2);
        DeviceBuffer ni(dev_, uint64_t(blk_cap(capacity)) * ID * 2);
        stream_.zero(nk, 0, nk.size());
        stream_.zero(nv, 0, nv.size());
        stream_.zero(ni, 0, ni.size());
        if (cur_p > 0 && cap_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                stream_.copy(kc, h * cap_ * D * 2, nk, h * capacity * D * 2, uint64_t(cur_p) * D * 2);
                stream_.copy(vc, h * cap_ * D * 2, nv, h * capacity * D * 2, uint64_t(cur_p) * D * 2);
            }
            const uint64_t nb = cur_p / cfg_.indexer_compress;
            if (nb > 0) stream_.copy(ib, 0, ni, 0, nb * ID * 2);
        }
        stream_.synchronize();
        kc = std::move(nk); vc = std::move(nv); ib = std::move(ni);
    };
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) resize_one(k_cache_[qi], v_cache_[qi], idx_blk_k_[qi], pos_);
    if (cfg_.has_mtp) resize_one(mtp_k_cache_, mtp_v_cache_, mtp_idx_blk_k_, mtp_pos_);
    cap_ = capacity;
    if (cap_ == 0) { pos_ = 0; mtp_pos_ = 0; }
    if (direct_) direct_->on_slot_resized(active_slot_);
}

// ------------------------------------------------------------------------------------------------------------- Host Prefix Cache State
uint64_t Qwen4Moe::state_bytes(uint32_t pos) const {
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos / cfg_.indexer_compress;
    uint64_t tot = 0;
    tot += uint64_t(n_qsa_) * 2 * KV * pos * D * 2;
    tot += uint64_t(n_qsa_) * nb * ID * 2;
    tot += uint64_t(n_qsa_) * (cfg_.indexer_compress * ID * 2 + 2ull * 64 * 4);
    tot += uint64_t(n_gdn_) * (cfg_.lin_v_heads * cfg_.lin_v_dim * cfg_.lin_k_dim * 4 +
                               (cfg_.conv_kernel - 1) * cfg_.gdn_conv_channels() * 2);
    if (cfg_.ple.enabled) tot += uint64_t(cfg_.ple_conv_state_len()) * cfg_.hc_hidden() * 2;
    if (cfg_.has_mtp) {
        const uint64_t mpos = (pos > 0) ? (pos - 1) : 0;
        const uint64_t mnb = mpos / cfg_.indexer_compress;
        tot += 2 * KV * mpos * D * 2 + mnb * ID * 2 + cfg_.indexer_compress * ID * 2 + 2ull * 64 * 4 + cfg_.hc_hidden() * 2;
    }
    if (dflash2_) tot += dflash2_->state_bytes();
    return tot;
}

void Qwen4Moe::save_state(const HostBuffer& dst, uint64_t off, std::array<int64_t, 2>& ple_ctx_out,
                          int64_t& mrope_delta_out) const {
    ple_ctx_out = ple_ctx_;
    mrope_delta_out = mrope_delta_;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    uint64_t p = off;
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t bytes = uint64_t(pos_) * D * 2;
                stream_.download(k_cache_[qi], h * cap_ * D * 2, dst, p, bytes); p += bytes;
                stream_.download(v_cache_[qi], h * cap_ * D * 2, dst, p, bytes); p += bytes;
            }
        }
        if (nb > 0) { stream_.download(idx_blk_k_[qi], 0, dst, p, nb * ID * 2); p += nb * ID * 2; }
        stream_.download(idx_tail_k_[state_side_][qi], 0, dst, p, idx_tail_k_[state_side_][qi].size()); p += idx_tail_k_[state_side_][qi].size();
        stream_.download(idx_tail_cs_[state_side_][qi], 0, dst, p, idx_tail_cs_[state_side_][qi].size()); p += idx_tail_cs_[state_side_][qi].size();
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        stream_.download(gdn_ssm_[ssm_side_][gi], 0, dst, p, gdn_ssm_[ssm_side_][gi].size()); p += gdn_ssm_[ssm_side_][gi].size();
        stream_.download(gdn_conv_[state_side_][gi], 0, dst, p, gdn_conv_[state_side_][gi].size()); p += gdn_conv_[state_side_][gi].size();
    }
    if (cfg_.ple.enabled) { stream_.download(ple_conv_[state_side_], 0, dst, p, ple_conv_[state_side_].size()); p += ple_conv_[state_side_].size(); }
    if (cfg_.has_mtp) {
        const uint64_t mpos = (pos_ > 0) ? (pos_ - 1) : 0;
        const uint64_t mnb = mpos / cfg_.indexer_compress;
        if (mpos > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t bytes = mpos * D * 2;
                stream_.download(mtp_k_cache_, h * cap_ * D * 2, dst, p, bytes); p += bytes;
                stream_.download(mtp_v_cache_, h * cap_ * D * 2, dst, p, bytes); p += bytes;
            }
        }
        if (mnb > 0) { stream_.download(mtp_idx_blk_k_, 0, dst, p, mnb * ID * 2); p += mnb * ID * 2; }
        stream_.download(mtp_idx_tail_k_[mtp_side_], 0, dst, p, mtp_idx_tail_k_[mtp_side_].size()); p += mtp_idx_tail_k_[mtp_side_].size();
        stream_.download(mtp_idx_tail_cs_[mtp_side_], 0, dst, p, mtp_idx_tail_cs_[mtp_side_].size()); p += mtp_idx_tail_cs_[mtp_side_].size();
        stream_.download(mtp_last_hc_, 0, dst, p, mtp_last_hc_.size()); p += mtp_last_hc_.size();
    }
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->save_state(active_slot_, dst, p);
}

void Qwen4Moe::load_state(const HostBuffer& src, uint64_t off, uint32_t pos,
                          const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in) {
    if (pos > cap_) set_capacity(round_capacity(pos));
    pos_ = pos;
    mtp_pos_ = (pos > 0) ? (pos - 1) : 0;
    state_side_ = 0; ssm_side_ = 0; mtp_side_ = 0;
    ple_ctx_ = ple_ctx_in;
    mrope_delta_ = mrope_delta_in;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    uint64_t p = off;
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t bytes = uint64_t(pos_) * D * 2;
                stream_.upload(src, p, k_cache_[qi], h * cap_ * D * 2, bytes); p += bytes;
                stream_.upload(src, p, v_cache_[qi], h * cap_ * D * 2, bytes); p += bytes;
            }
        }
        if (nb > 0) { stream_.upload(src, p, idx_blk_k_[qi], 0, nb * ID * 2); p += nb * ID * 2; }
        stream_.upload(src, p, idx_tail_k_[0][qi], 0, idx_tail_k_[0][qi].size()); p += idx_tail_k_[0][qi].size();
        stream_.upload(src, p, idx_tail_cs_[0][qi], 0, idx_tail_cs_[0][qi].size()); p += idx_tail_cs_[0][qi].size();
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        stream_.upload(src, p, gdn_ssm_[0][gi], 0, gdn_ssm_[0][gi].size()); p += gdn_ssm_[0][gi].size();
        stream_.upload(src, p, gdn_conv_[0][gi], 0, gdn_conv_[0][gi].size()); p += gdn_conv_[0][gi].size();
    }
    if (cfg_.ple.enabled) { stream_.upload(src, p, ple_conv_[0], 0, ple_conv_[0].size()); p += ple_conv_[0].size(); }
    if (cfg_.has_mtp) {
        const uint64_t mpos = mtp_pos_;
        const uint64_t mnb = mpos / cfg_.indexer_compress;
        if (mpos > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t bytes = mpos * D * 2;
                stream_.upload(src, p, mtp_k_cache_, h * cap_ * D * 2, bytes); p += bytes;
                stream_.upload(src, p, mtp_v_cache_, h * cap_ * D * 2, bytes); p += bytes;
            }
        }
        if (mnb > 0) { stream_.upload(src, p, mtp_idx_blk_k_, 0, mnb * ID * 2); p += mnb * ID * 2; }
        stream_.upload(src, p, mtp_idx_tail_k_[0], 0, mtp_idx_tail_k_[0].size()); p += mtp_idx_tail_k_[0].size();
        stream_.upload(src, p, mtp_idx_tail_cs_[0], 0, mtp_idx_tail_cs_[0].size()); p += mtp_idx_tail_cs_[0].size();
        stream_.upload(src, p, mtp_last_hc_, 0, mtp_last_hc_.size()); p += mtp_last_hc_.size();
    }
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->load_state(active_slot_, src, p, pos);
}

bool Qwen4Moe::save_state_host(uint8_t* dst, std::array<int64_t, 2>& ple_ctx_out, int64_t& mrope_delta_out,
                               const std::function<bool()>& should_abort) const {
    ple_ctx_out = ple_ctx_;
    mrope_delta_out = mrope_delta_;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    const uint64_t half_cap = (staging_.size() / 2) & ~255ull;
    uint8_t* st_ptr = staging_.as<uint8_t>();
    struct CopySpan { uint64_t st_off, dst_off, bytes; };
    std::vector<CopySpan> spans;
    std::thread copy_thr;
    struct Joiner { std::thread& t; ~Joiner() { if (t.joinable()) t.join(); } } joiner{copy_thr};
    int cur = 0; uint64_t cur_off = 0, p = 0; bool aborted = false;
    auto flush = [&]() -> bool {
        if (spans.empty()) return true;
        stream_.synchronize();
        if (copy_thr.joinable()) copy_thr.join();
        if (should_abort && should_abort()) { spans.clear(); cur_off = 0; aborted = true; return false; }
        auto batch = std::move(spans); spans.clear();
        copy_thr = std::thread([dst, st_ptr, b = std::move(batch)]() {
            for (const auto& sp : b) std::memcpy(dst + sp.dst_off, st_ptr + sp.st_off, sp.bytes);
        });
        cur = 1 - cur; cur_off = 0;
        return true;
    };
    auto pull = [&](const DeviceBuffer& src, uint64_t src_off, uint64_t bytes) -> bool {
        while (bytes > 0) {
            if (cur_off == half_cap && !flush()) return false;
            const uint64_t n = std::min(bytes, half_cap - cur_off);
            const uint64_t st_off = uint64_t(cur) * half_cap + cur_off;
            stream_.download(src, src_off, staging_, st_off, n);
            spans.push_back({st_off, p, n});
            cur_off += n; src_off += n; p += n; bytes -= n;
        }
        return true;
    };
    for (uint32_t qi = 0; qi < n_qsa_ && !aborted; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV && !aborted; ++h) {
                if (!pull(k_cache_[qi], h * cap_ * D * 2, uint64_t(pos_) * D * 2)) break;
                if (!pull(v_cache_[qi], h * cap_ * D * 2, uint64_t(pos_) * D * 2)) break;
            }
        }
        if (!aborted && nb > 0) pull(idx_blk_k_[qi], 0, nb * ID * 2);
        if (!aborted) pull(idx_tail_k_[state_side_][qi], 0, idx_tail_k_[state_side_][qi].size());
        if (!aborted) pull(idx_tail_cs_[state_side_][qi], 0, idx_tail_cs_[state_side_][qi].size());
    }
    for (uint32_t gi = 0; gi < n_gdn_ && !aborted; ++gi) {
        if (!pull(gdn_ssm_[ssm_side_][gi], 0, gdn_ssm_[ssm_side_][gi].size())) break;
        if (!pull(gdn_conv_[state_side_][gi], 0, gdn_conv_[state_side_][gi].size())) break;
    }
    if (!aborted && cfg_.ple.enabled) pull(ple_conv_[state_side_], 0, ple_conv_[state_side_].size());
    if (!aborted && cfg_.has_mtp) {
        const uint64_t mpos = (pos_ > 0) ? (pos_ - 1) : 0;
        const uint64_t mnb = mpos / cfg_.indexer_compress;
        if (mpos > 0) {
            for (uint64_t h = 0; h < KV && !aborted; ++h) {
                if (!pull(mtp_k_cache_, h * cap_ * D * 2, mpos * D * 2)) break;
                if (!pull(mtp_v_cache_, h * cap_ * D * 2, mpos * D * 2)) break;
            }
        }
        if (!aborted && mnb > 0) pull(mtp_idx_blk_k_, 0, mnb * ID * 2);
        if (!aborted) pull(mtp_idx_tail_k_[mtp_side_], 0, mtp_idx_tail_k_[mtp_side_].size());
        if (!aborted) pull(mtp_idx_tail_cs_[mtp_side_], 0, mtp_idx_tail_cs_[mtp_side_].size());
        if (!aborted) pull(mtp_last_hc_, 0, mtp_last_hc_.size());
    }
    if (!aborted) flush();
    if (copy_thr.joinable()) copy_thr.join();
    synapse_dirty_ = false;
    if (aborted || (should_abort && should_abort())) return false;
    if (dflash2_) dflash2_->save_state_raw(active_slot_, dst + p);
    return true;
}

void Qwen4Moe::load_state_host(const uint8_t* src, uint32_t pos, const std::array<int64_t, 2>& ple_ctx_in,
                               int64_t mrope_delta_in) {
    if (pos > cap_) set_capacity(round_capacity(pos));
    pos_ = pos;
    mtp_pos_ = (pos > 0) ? (pos - 1) : 0;
    state_side_ = 0; ssm_side_ = 0; mtp_side_ = 0;
    ple_ctx_ = ple_ctx_in;
    mrope_delta_ = mrope_delta_in;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    const uint64_t st_cap = staging_.size();
    uint8_t* st_ptr = staging_.as<uint8_t>();
    uint64_t st_off = 0, p = 0;
    auto flush = [&]() { if (st_off == 0) return; stream_.synchronize(); st_off = 0; };
    auto push = [&](const DeviceBuffer& dst, uint64_t dst_off, uint64_t bytes) {
        while (bytes > 0) {
            if (st_off == st_cap) flush();
            const uint64_t n = std::min(bytes, st_cap - st_off);
            std::memcpy(st_ptr + st_off, src + p, n);
            stream_.upload(staging_, st_off, dst, dst_off, n);
            st_off += n; dst_off += n; p += n; bytes -= n;
        }
    };
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                push(k_cache_[qi], h * cap_ * D * 2, uint64_t(pos_) * D * 2);
                push(v_cache_[qi], h * cap_ * D * 2, uint64_t(pos_) * D * 2);
            }
        }
        if (nb > 0) push(idx_blk_k_[qi], 0, nb * ID * 2);
        push(idx_tail_k_[0][qi], 0, idx_tail_k_[0][qi].size());
        push(idx_tail_cs_[0][qi], 0, idx_tail_cs_[0][qi].size());
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        push(gdn_ssm_[0][gi], 0, gdn_ssm_[0][gi].size());
        push(gdn_conv_[0][gi], 0, gdn_conv_[0][gi].size());
    }
    if (cfg_.ple.enabled) push(ple_conv_[0], 0, ple_conv_[0].size());
    if (cfg_.has_mtp) {
        const uint64_t mpos = mtp_pos_;
        const uint64_t mnb = mpos / cfg_.indexer_compress;
        if (mpos > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                push(mtp_k_cache_, h * cap_ * D * 2, mpos * D * 2);
                push(mtp_v_cache_, h * cap_ * D * 2, mpos * D * 2);
            }
        }
        if (mnb > 0) push(mtp_idx_blk_k_, 0, mnb * ID * 2);
        push(mtp_idx_tail_k_[0], 0, mtp_idx_tail_k_[0].size());
        push(mtp_idx_tail_cs_[0], 0, mtp_idx_tail_cs_[0].size());
        push(mtp_last_hc_, 0, mtp_last_hc_.size());
    }
    flush();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->load_state_raw(active_slot_, src + p, pos);
}

// ------------------------------------------------------------------------------------------------------------- Graph Helpers
std::pair<TensorId, TensorId> Qwen4Moe::build_hc_read(Ops& o, const std::string& p, TensorId h, uint32_t T,
                                                      bool with_inj, bool fp8, bool hn_pre) {
    auto& g = o.graph();
    const uint64_t HC_H = cfg_.hc_hidden(), R = cfg_.hc_lowrank, H = cfg_.hidden, HC = cfg_.hc_count;
    TensorId hn = kNoTensor;
    if (hn_pre) {
        hn = g.input("ahc_hn_in", DType::BF16, {T, HC_H});
    } else {
        const auto w_norm = g.input(p + "norm", DType::BF16, {HC_H});
        hn = o.temp(p + "hn", DType::BF16, {T, HC_H});
        const float eps = cfg_.eps;
        g.op("custom_q4e_hc_norm_bf16_gaudi2", {h, w_norm}, {hn}, &eps, sizeof(eps));
    }
    TensorId d0, d1, u;
    if (fp8) {
        const auto w_down   = g.input(p + "down",   DType::F8,  {R, HC_H});
        const auto w_down_s = g.input(p + "down.s", DType::F32, {R});
        const auto w_up     = g.input(p + "up",     DType::F8,  {HC_H, R});
        const auto w_up_s   = g.input(p + "up.s",   DType::F32, {HC_H});
        d0 = o.fp8_linear(hn, w_down, w_down_s, p + "d0");
        d1 = (T >= 16) ? [&]() { auto t = o.temp(p + "d1", DType::BF16, {T, R}); g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {t}); return t; }()
                       : o.silu(o.mul(d0, o.constant(0.25f, {1, 1}, p + "qtr", DType::BF16), p + "d4"), p + "d1");
        u = o.fp8_linear(d1, w_up, w_up_s, p + "u");
    } else {
        const auto w_down = g.input(p + "down", DType::BF16, {R, HC_H});
        const auto w_up   = g.input(p + "up",   DType::BF16, {HC_H, R});
        d0 = o.linear_bf16(hn, w_down, p + "d0");
        d1 = (T >= 16) ? [&]() { auto t = o.temp(p + "d1", DType::BF16, {T, R}); g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {t}); return t; }()
                       : o.silu(o.mul(d0, o.constant(0.25f, {1, 1}, p + "qtr", DType::BF16), p + "d4"), p + "d1");
        u = o.linear_bf16(d1, w_up, p + "u");
    }
    const auto x = o.temp(p + "x", DType::BF16, {T, H});
    g.op("custom_q4e_hc_mix_bf16_gaudi2", {hn, u}, {x});
    TensorId inj = kNoTensor;
    if (with_inj) {
        const auto w_inj = g.input(p + "inj", DType::BF16, {HC, HC_H});
        inj = o.linear_bf16(hn, w_inj, p + "inj_raw");
    }
    return {x, inj};
}

Qwen4Moe::HcReadQ8 Qwen4Moe::build_hc_read_q8(Ops& o, const std::string& p, TensorId h, uint32_t T,
                                              bool with_inj, bool write_bf16, bool hn_pre, bool fp8) {
    auto& g = o.graph();
    const uint64_t HC_H = cfg_.hc_hidden(), R = cfg_.hc_lowrank, H = cfg_.hidden, HC = cfg_.hc_count;
    TensorId hn = kNoTensor;
    if (hn_pre) {
        hn = g.input("ahc_hn_in", DType::BF16, {T, HC_H});
    } else {
        const auto w_norm = g.input(p + "norm", DType::BF16, {HC_H});
        hn = o.temp(p + "hn", DType::BF16, {T, HC_H});
        const float eps = cfg_.eps;
        g.op("custom_q4e_hc_norm_bf16_gaudi2", {h, w_norm}, {hn}, &eps, sizeof(eps));
    }
    const auto x    = o.temp(p + "x",    DType::BF16, {T, H});
    const auto x_f8 = o.temp(p + "x_f8", DType::F8,   {T, H});
    const auto x_sc = o.temp(p + "x_sc", DType::F32,  {T, 1});
    const int32_t wbf = write_bf16 ? 1 : 0;
    if (fp8) {
        // Ultra-fast zero-rescale FP8 ahc.down + ahc.up using pre-interleaved down.sint & BF16 up.sbf!
        TensorId hn_f8 = kNoTensor, hn_sc64 = kNoTensor;
        if (hn_pre) {
            hn_f8   = g.input("ahc_f8_in", DType::F8,  {T, HC_H});
            hn_sc64 = g.input("ahc_sc_in", DType::F32, {T, 64});
        } else {
            hn_f8   = o.temp(p + "hf8", DType::F8,  {T, HC_H});
            hn_sc64 = o.temp(p + "hsc", DType::F32, {T, 64});
            g.op("custom_q4e_row_quant_f8_gaudi2", {hn}, {hn_f8, hn_sc64});
        }
        const auto w_down      = g.input(p + "down",      DType::F8,   {R, HC_H});
        const auto w_down_sint = g.input(p + "down.sint", DType::F32,  {R});
        const auto w_up        = g.input(p + "up",        DType::F8,   {HC_H, R});
        const auto w_up_sbf    = g.input(p + "up.sbf",    DType::BF16, {HC_H});
        const auto d0_raw = o.fp8_gemm_raw(hn_f8, w_down, p + "d0");
        const auto d1_f8  = o.temp(p + "d1_f8", DType::F8,  {T, R});
        const auto d1_sc  = o.temp(p + "d1_sc", DType::F32, {T, 64});
        g.op("custom_q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2", {d0_raw, hn_sc64, w_down_sint}, {d1_f8, d1_sc});
        const auto u_raw  = o.fp8_gemm_raw(d1_f8, w_up, p + "u");
        g.op("custom_q4e_hc_mix_q8_f8s_bf16_gaudi2", {hn, u_raw, d1_sc, w_up_sbf}, {x, x_f8, x_sc}, &wbf, sizeof(wbf));
    } else {
        const auto w_down = g.input(p + "down", DType::BF16, {R, HC_H});
        const auto w_up   = g.input(p + "up",   DType::BF16, {HC_H, R});
        const auto d0 = o.linear_bf16(hn, w_down, p + "d0");
        const auto d1 = o.temp(p + "d1", DType::BF16, {T, R});
        g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {d1});
        const auto u = o.linear_bf16(d1, w_up, p + "u");
        g.op("custom_q4e_hc_mix_q8_bf16_gaudi2", {hn, u}, {x, x_f8, x_sc}, &wbf, sizeof(wbf));
    }

    TensorId inj = kNoTensor;
    if (with_inj) {
        const auto w_inj = g.input(p + "inj", DType::BF16, {HC, HC_H});
        inj = o.linear_bf16(hn, w_inj, p + "inj_raw");
    }
    return {x, x_f8, x_sc, inj};
}

// ------------------------------------------------------------------------------------------------------------- Recipes
Recipe& Qwen4Moe::embed_recipe(uint32_t T) {
    if (auto it = embed_rc_.find(T); it != embed_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const auto emb = g.input("embed", DType::BF16, {cfg_.vocab, cfg_.hidden});
    const auto ids = g.input("ids", DType::I32, {T});
    const auto x0 = o.gather_rows(emb, ids, "x0");
    const auto h = o.concat({x0, x0, x0, x0}, 1, "h4");
    output_m(g, "h_out", h);
    auto r = g.compile("q4m_embed_T" + std::to_string(T));
    return *(embed_rc_[T] = std::move(r));
}

Recipe& Qwen4Moe::ple_recipe(uint32_t T, bool fp8) {
    const auto key = std::make_pair(T, fp8);
    if (auto it = ple_rc_.find(key); it != ple_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), SL = cfg_.ple_conv_state_len();
    const auto h        = g.input("h_in", DType::BF16, {T, HC_H});
    const auto ple_emb  = g.input("ple_emb", DType::BF16, {T, H});
    const auto nk_w     = g.input("ple.norm_key", DType::BF16, {HC_H});
    const auto nq_w     = g.input("ple.norm_query", DType::BF16, {HC_H});
    const auto nc_w     = g.input("ple.norm_conv", DType::BF16, {HC_H});
    const auto conv_w   = g.input("ple.conv_w", DType::BF16, {cfg_.ple.conv_kernel, HC_H});
    const auto state_in = g.input("ple_state_in", DType::BF16, {SL, HC_H});
    const float eps = cfg_.eps;
    TensorId k_raw = kNoTensor, v = kNoTensor;
    if (fp8) {
        const auto [pq_c, pq_s] = o.quantize(ple_emb, "ple_q");
        k_raw = o.fp8_gemm(pq_c, pq_s, g.input("ple.key_proj", DType::F8, {HC_H, H}), g.input("ple.key_proj.s", DType::F32, {HC_H}), "pk");
        v     = o.fp8_gemm(pq_c, pq_s, g.input("ple.value_proj", DType::F8, {H, H}),  g.input("ple.value_proj.s", DType::F32, {H}), "pv");
    } else {
        k_raw = o.linear_bf16(ple_emb, g.input("ple.key_proj", DType::BF16, {HC_H, H}), "pk");
        v     = o.linear_bf16(ple_emb, g.input("ple.value_proj", DType::BF16, {H, H}), "pv");
    }
    const auto kn = o.temp("pkn", DType::BF16, {T, HC_H});
    const auto qn = o.temp("pqn", DType::BF16, {T, HC_H});
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {k_raw, nk_w}, {kn}, &eps, sizeof(eps));
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {h, nq_w}, {qn}, &eps, sizeof(eps));
    const auto gv = o.temp("pgv", DType::BF16, {T, HC_H});
    g.op("custom_q4e_ple_gate_bf16_gaudi2", {kn, qn, v}, {gv});
    const auto gvn = o.temp("pgvn", DType::BF16, {T, HC_H});
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {gv, nc_w}, {gvn}, &eps, sizeof(eps));
    const auto h_out = g.input("h_out", DType::BF16, {T, HC_H});
    const auto state_out = g.input("ple_state_out", DType::BF16, {SL, HC_H});
    g.op("custom_q4e_ple_conv_bf16_gaudi2", {gvn, gv, h, state_in, conv_w}, {h_out, state_out});
    auto r = g.compile("q4m_ple_v2_T" + std::to_string(T) + (fp8 ? "_f8" : ""));
    return *(ple_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::gdn_layer_recipe(uint32_t T, bool fp8, bool hn_pre) {
    const auto key = std::make_tuple(T, fp8, hn_pre);
    if (auto it = gdn_rc_.find(key); it != gdn_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t HK = cfg_.lin_k_heads, HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t C = cfg_.gdn_conv_channels(), KC = cfg_.conv_kernel;
    const bool use_rocket = (T >= 64 && (T % 64) == 0 && KC == 4);
    const bool use_q8 = fp8 && use_rocket;

    const auto h_in = g.input("h_in", DType::BF16, {T, HC_H});
    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor, inj_a = kNoTensor;
    if (use_q8) {
        const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T, true, true, hn_pre, false);
        x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
    } else {
        const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T, true, false, hn_pre);
        x_a = xa; inj_a = ia;
    }

    const auto ba_w    = g.input("gdn.ba",      DType::BF16, {2 * HV, H});
    const auto conv_w  = g.input("gdn.conv",    DType::BF16, {KC, C});
    const auto neg_a   = g.input("gdn.neg_a",   DType::F32,  {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32,  {HV});
    const auto norm_w  = g.input("gdn.norm",    DType::BF16, {DV});

    static const bool env_pf_f8s = (std::getenv("G2E_Q4M_PF_F8S") && std::string(std::getenv("G2E_Q4M_PF_F8S")) == "1");
    const bool use_f8s = use_q8 && env_pf_f8s;
    TensorId qkvz = kNoTensor;
    if (use_f8s) {
        qkvz = o.fp8_gemm_raw(x_f8, g.input("gdn.qkvz", DType::F8, {C + HV * DV, H}), "qkvz");
    } else if (use_q8) {
        qkvz = o.fp8_gemm(x_f8, x_sc, g.input("gdn.qkvz", DType::F8, {C + HV * DV, H}),
                          g.input("gdn.qkvz.s", DType::F32, {C + HV * DV}), "qkvz");
    } else if (fp8) {
        qkvz = o.fp8_linear(x_a, g.input("gdn.qkvz", DType::F8, {C + HV * DV, H}),
                            g.input("gdn.qkvz.s", DType::F32, {C + HV * DV}), "qkvz");
    } else {
        qkvz = o.linear_bf16(x_a, g.input("gdn.qkvz", DType::BF16, {C + HV * DV, H}), "qkvz");
    }
    const auto ba = o.linear_bf16(x_a, ba_w, "ba", DType::F32);
    TensorId gdec, beta;
    if (use_rocket) {
        gdec = o.temp("gdec", DType::F32, {T, HV});
        beta = o.temp("beta", DType::F32, {T, HV});
        g.op("custom_q4e_gdn_ba_prep_f32_gaudi2", {ba, dt_bias, neg_a}, {gdec, beta});
    } else {
        const auto bap = o.split(ba, 1, {HV, HV}, "ba_sp");
        gdec = o.mul(o.unary("softplus", o.add(bap[1], dt_bias, "adt"), "sp"), neg_a, "gdec");
        beta = o.unary("sigmoid", bap[0], "beta");
    }

    TensorId y_a = kNoTensor, y_sc_f8s = kNoTensor;
    const float eps = cfg_.eps;
    if (use_rocket) {
        const auto conv_in  = g.input("conv_in",  DType::BF16, {KC - 1, C});
        const auto conv_out = g.input("conv_out", DType::BF16, {KC - 1, C});
        const auto ssm_in   = g.input("ssm_in",   DType::F32,  {HV, DV, DK});
        const uint32_t nc = T / 64;
        const auto qc = o.temp("fqc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
        const auto kc = o.temp("fkc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
        const auto vc = o.temp("fvc", DType::BF16, {uint64_t(nc) * HV, 64, DV});
        TensorId qkvz_sbf = kNoTensor;
        if (use_f8s) {
            qkvz_sbf = g.input("gdn.qkvz.sbf", DType::BF16, {C + HV * DV});
            g.op("custom_q4e_gdn_conv_qkvz_f8s_bf16_gaudi2", {qkvz, qkvz_sbf, x_sc, conv_in, conv_w}, {qc, kc, vc, conv_out});
        } else {
            g.op("custom_q4e_gdn_conv_qkvz_bf16_gaudi2", {qkvz, conv_in, conv_w}, {qc, kc, vc, conv_out});
        }
        std::map<std::string, TensorId> csts;
        auto cst = [&](const std::string& nm, Shape sh) {
            const std::string k = "chunk64." + nm;
            if (auto it = csts.find(k); it != csts.end()) return it->second;
            return csts[k] = g.input(k, DType::F32, std::move(sh));
        };
        const auto [out_c, s_out] = g2e::gdn_chunks_fast(o, "fcks_", nc, {HK, HV, DK, DV, 1u, true, false},
                                                         cst, ssm_in, qc, kc, vc, gdec, beta);
        output_m(g, "ssm_out", s_out);
        if (fp8) {
            const auto gated_f8 = o.temp("gdn_gf8", DType::F8,  {T, HV * DV});
            const auto gated_sc = o.temp("gdn_gsc", DType::F32, {T, 1});
            if (use_f8s) {
                g.op("custom_q4e_gdn_norm_sig_q8_f8s_gaudi2", {out_c, qkvz, qkvz_sbf, x_sc, norm_w}, {gated_f8, gated_sc}, &eps, sizeof(eps));
                y_a = o.fp8_gemm_raw(gated_f8, g.input("gdn.out", DType::F8, {H, HV * DV}), "gdn_out");
                y_sc_f8s = gated_sc;
            } else {
                struct { float eps; int32_t B; } np{eps, 1};
                g.op("custom_q4e_gdn_norm_sig_q8_gaudi2", {out_c, qkvz, norm_w}, {gated_f8, gated_sc}, &np, sizeof(np));
                y_a = o.fp8_gemm(gated_f8, gated_sc, g.input("gdn.out", DType::F8, {H, HV * DV}),
                                 g.input("gdn.out.s", DType::F32, {H}), "gdn_out");
            }
        } else {
            const auto pz = o.split(qkvz, 1, {C, HV * DV}, "qkvz_sp");
            const auto core = o.reshape(o.transpose(o.reshape(out_c, {nc, HV, 64, DV}, "oc4"), {0, 2, 1, 3}, "oct"),
                                        {T, HV, DV}, "core");
            const auto gated = o.temp("gdn_gated", DType::BF16, {T, HV * DV});
            g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, pz[1], norm_w}, {gated}, &eps, sizeof(eps));
            y_a = o.linear_bf16(gated, g.input("gdn.out", DType::BF16, {H, HV * DV}), "gdn_out");
        }
    } else {
        const auto pz = o.split(qkvz, 1, {C, HV * DV}, "qkvz_sp");
        const auto conv_in = g.input("conv_in", DType::BF16, {KC - 1, C});
        const auto ssm_in  = g.input("ssm_in",  DType::F32,  {HV, DV, DK});
        const auto seq     = o.concat({conv_in, pz[0]}, 0, "cseq");
        output_m(g, "conv_out", o.split(seq, 0, {T, KC - 1}, "ctail")[1]);
        const auto seqf = o.cast(seq, DType::F32, "seqf");
        const auto taps = o.split(o.cast(conv_w, DType::F32, "cwf"), 0, std::vector<uint64_t>(KC, 1), "tap");
        TensorId accum = kNoTensor;
        for (uint64_t k = 0; k < KC; ++k) {
            std::vector<uint64_t> sizes;
            if (k) sizes.push_back(k);
            sizes.push_back(T);
            if (KC - 1 - k) sizes.push_back(KC - 1 - k);
            const auto win = o.split(seqf, 0, sizes, "win" + std::to_string(k))[k ? 1 : 0];
            const auto term = o.mul(win, taps[k], "term" + std::to_string(k));
            accum = accum == kNoTensor ? term : o.add(accum, term, "acc" + std::to_string(k));
        }
        const auto conv = o.silu(accum, "convf");
        const auto qkv = o.split(conv, 1, {HK * DK, HK * DK, HV * DV}, "conv_sp");
        auto l2 = [&](TensorId t, uint64_t heads, uint64_t d, const std::string& nm) {
            const auto t3 = o.reshape(t, {T, heads, d}, nm + "3");
            const auto ss = o.add(o.reduce("sum", o.mul(t3, t3, nm + "sq"), 2, nm + "ss"),
                                  o.constant(1e-6f, {1}, nm + "eps"), nm + "sse");
            return o.mul(t3, o.unary("rsqrt", ss, nm + "rs"), nm + "n");
        };
        const auto q = o.mul(l2(qkv[0], HK, DK, "gq"), o.constant(float(1.0 / std::sqrt(double(DK))), {1}, "gqsc"), "gqs");
        const auto k = l2(qkv[1], HK, DK, "gk");
        const auto v = o.reshape(qkv[2], {T, HV, DV}, "gv");
        TensorId core;
        if (T >= 8 && (T & (T - 1)) == 0) {
            const uint32_t Cck = std::min<uint32_t>(T, 64u);
            std::map<std::string, TensorId> csts;
            auto cst = [&](const std::string& nm, Shape sh) {
                const std::string key_c = "chunk" + std::to_string(Cck) + "." + nm;
                if (auto it = csts.find(key_c); it != csts.end()) return it->second;
                return csts[key_c] = g.input(key_c, DType::F32, std::move(sh));
            };
            const auto [core_f, s_out] = g2e::gdn_chunk(o, "ck_", Cck, {HK, HV, DK, DV}, cst, ssm_in, q, k, v, gdec, beta);
            output_m(g, "ssm_out", s_out);
            core = o.cast(core_f, DType::BF16, "core");
        } else {
            const auto decay = o.unary("exp", gdec, "decay");
            const auto qs = o.split(q, 0, std::vector<uint64_t>(T, 1), "qs");
            const auto ks = o.split(k, 0, std::vector<uint64_t>(T, 1), "ks");
            const auto vs = o.split(v, 0, std::vector<uint64_t>(T, 1), "vs");
            const auto ds = o.split(decay, 0, std::vector<uint64_t>(T, 1), "ds");
            const auto bs = o.split(beta, 0, std::vector<uint64_t>(T, 1), "bs");
            const uint64_t REP = HV / HK;
            auto expand = [&](TensorId h1, const std::string& nm) {
                const auto a = o.reshape(h1, {HK, 1, DK}, nm + "_1");
                return o.reshape(o.concat(std::vector<TensorId>(REP, a), 1, nm + "_c"), {HV, 1, DK}, nm);
            };
            TensorId S = ssm_in;
            std::vector<TensorId> outs;
            for (uint32_t t = 0; t < T; ++t) {
                const std::string ts = "t" + std::to_string(t) + "_";
                const auto kt = expand(ks[t], ts + "k"), qt = expand(qs[t], ts + "q");
                S = o.mul(S, o.reshape(ds[t], {HV, 1, 1}, ts + "d"), ts + "Sd");
                const auto kv = o.batch_gemm(kt, S, ts + "kv", false, true, DType::F32);
                const auto u = o.mul(o.sub(o.reshape(vs[t], {HV, 1, DV}, ts + "v"), kv, ts + "vm"),
                                     o.reshape(bs[t], {HV, 1, 1}, ts + "b"), ts + "u");
                S = o.add(S, o.batch_gemm(u, kt, ts + "uk", true, false, DType::F32), ts + "S");
                outs.push_back(o.reshape(o.batch_gemm(qt, S, ts + "o", false, true, DType::F32), {1, HV, DV}, ts + "or"));
            }
            output_m(g, "ssm_out", S);
            core = o.cast(o.concat(outs, 0, "corecat"), DType::BF16, "core");
        }
        const auto gated = o.temp("gdn_gated", DType::BF16, {T, HV * DV});
        g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, pz[1], norm_w}, {gated}, &eps, sizeof(eps));
        y_a = fp8 ? o.fp8_linear(gated, g.input("gdn.out", DType::F8, {H, HV * DV}), g.input("gdn.out.s", DType::F32, {H}), "gdn_out")
                  : o.linear_bf16(gated, g.input("gdn.out", DType::BF16, {H, HV * DV}), "gdn_out");
    }

    // Fuse mhc.norm (+ per-row FP8 quant when T>=48) into hc_inject_norm -> populates pf_.hn, pf_.x_f8, pf_.x_sc!
    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
    if (T >= 48u) {
        const auto hn_f8 = o.temp("hn_f8", DType::F8,  {T, HC_H});
        const auto hn_sc = o.temp("hn_sc", DType::F32, {T, 64});
        if (y_sc_f8s != kNoTensor) {
            g.op("custom_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2",
                 {h_in, y_a, inj_a, mhc_nw, y_sc_f8s, g.input("gdn.out.sbf", DType::BF16, {H})},
                 {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        } else {
            g.op("custom_q4m_hc_inject_norm_q8_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        }
        output_m(g, "hn_f8_out", hn_f8);
        output_m(g, "hn_sc_out", hn_sc);
    } else {
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
    }
    output_m(g, "h_out", h_mid);
    output_m(g, "hn_out", hn_mid);

    static const int env_mg = []() {
        const char* e = std::getenv("G2E_GDN_MERGE");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    static const bool env_blk16_g = (std::getenv("G2E_GDN_BLK16") && std::string(std::getenv("G2E_GDN_BLK16")) == "1");
    auto r = g.compile("q4m_gdn_v10k_m" + std::to_string(env_mg) + "_T" + std::to_string(T) +
                       (fp8 ? "_f8" : "") + (hn_pre ? "_ap" : "") + (env_blk16_g ? "_b16" : "") +
                       (use_f8s ? "_fs" : ""));
    return *(gdn_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::gdn_pre_recipe(uint32_t T, bool fp8, bool hn_pre, bool ahc_pre) {
    const bool do_ahc_pre = ahc_pre && fp8;
    const auto key = std::make_tuple(T, fp8, do_ahc_pre ? false : hn_pre, do_ahc_pre);
    if (auto it = gdn_pre_rc_.find(key); it != gdn_pre_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t HK = cfg_.lin_k_heads, HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t C = cfg_.gdn_conv_channels(), KC = cfg_.conv_kernel;
    const uint32_t nc = T / 64;

    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor;
    if (do_ahc_pre) {
        x_a = g.input("x_in", DType::BF16, {T, H});
        x_f8 = g.input("x_f8", DType::F8, {T, H});
        const auto x_sc64 = g.input("x_sc64", DType::F32, {T, 64});
        x_sc = o.split(x_sc64, 1, {1, 63}, "xsc1")[0];
    } else {
        const auto h_in = g.input("h_in", DType::BF16, {T, HC_H});
        TensorId inj_a = kNoTensor;
        if (fp8) {
            const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T, true, true, hn_pre, false);
            x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
        } else {
            const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T, true, false, hn_pre);
            x_a = xa; inj_a = ia;
        }
        output_m(g, "inj_out", inj_a);
    }

    const auto ba_w    = g.input("gdn.ba",      DType::BF16, {2 * HV, H});
    const auto conv_w  = g.input("gdn.conv",    DType::BF16, {KC, C});
    const auto neg_a   = g.input("gdn.neg_a",   DType::F32,  {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32,  {HV});

    static const bool env_pf_f8s = (std::getenv("G2E_Q4M_PF_F8S") && std::string(std::getenv("G2E_Q4M_PF_F8S")) == "1");
    const bool use_f8s = fp8 && env_pf_f8s;
    TensorId qkv = kNoTensor, z_part = kNoTensor;
    if (use_f8s) {
        // Raw FP8 MME outputs (ZERO standalone FP8 rescale epilogue!):
        // qkv rescaled in-register inside 4-head contiguous conv_qkvz_f8s; z rescaled in-register inside gdn_post!
        qkv    = o.fp8_gemm_raw(x_f8, g.input("gdn.qkv", DType::F8, {C, H}), "qkv");
        z_part = o.fp8_gemm_raw(x_f8, g.input("gdn.z", DType::F8, {HV * DV, H}), "z");
        output_m(g, "x_sc_out", x_sc);
    } else if (fp8) {
        // Zero-copy split of gdn.qkvz [12288, H] -> gdn.qkv [8192, H] + gdn.z [4096, H]:
        // eliminates 128 MiB/L strided z_out copy AND shrinks conv_qkvz input stride 24 KiB -> 16 KiB!
        qkv    = o.fp8_gemm(x_f8, x_sc, g.input("gdn.qkv", DType::F8, {C, H}),
                            g.input("gdn.qkv.s", DType::F32, {C}), "qkv");
        z_part = o.fp8_gemm(x_f8, x_sc, g.input("gdn.z", DType::F8, {HV * DV, H}),
                            g.input("gdn.z.s", DType::F32, {HV * DV}), "z");
    } else {
        const auto qkvz = o.linear_bf16(x_a, g.input("gdn.qkvz", DType::BF16, {C + HV * DV, H}), "qkvz");
        qkv    = qkvz;
        z_part = o.split(qkvz, 1, {C, HV * DV}, "qkvz_zsp")[1];
    }
    output_m(g, "z_out", z_part);

    const auto ba   = o.linear_bf16(x_a, ba_w, "ba", DType::F32);
    const auto gdec = o.temp("gdec", DType::F32, {T, HV});
    const auto beta = o.temp("beta", DType::F32, {T, HV});
    g.op("custom_q4e_gdn_ba_prep_f32_gaudi2", {ba, dt_bias, neg_a}, {gdec, beta});

    const auto conv_in  = g.input("conv_in",  DType::BF16, {KC - 1, C});
    const auto conv_out = g.input("conv_out", DType::BF16, {KC - 1, C});
    const auto qc = o.temp("fqc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
    const auto kc = o.temp("fkc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
    const auto vc = o.temp("fvc", DType::BF16, {uint64_t(nc) * HV, 64, DV});
    if (use_f8s) {
        g.op("custom_q4e_gdn_conv_qkvz_f8s_bf16_gaudi2",
             {qkv, g.input("gdn.qkv.sbf", DType::BF16, {C}), x_sc, conv_in, conv_w}, {qc, kc, vc, conv_out});
    } else {
        g.op("custom_q4e_gdn_conv_qkvz_bf16_gaudi2", {qkv, conv_in, conv_w}, {qc, kc, vc, conv_out});
    }

    std::map<std::string, TensorId> csts;
    auto cst = [&](const std::string& nm, Shape sh) {
        const std::string k = "chunk64." + nm;
        if (auto it = csts.find(k); it != csts.end()) return it->second;
        return csts[k] = g.input(k, DType::F32, std::move(sh));
    };
    const auto prep = g2e::gdn_chunks_prep(o, "fcks_", nc, {HK, HV, DK, DV, 1u, false, false},
                                           cst, qc, kc, vc, gdec, beta, true);
    output_m(g, "u_out",       prep.u);
    output_m(g, "w_out",       prep.w);
    output_m(g, "qd_out",      prep.qd);
    output_m(g, "kd_out",      prep.kd);
    output_m(g, "p_intra_out", prep.p_intra);
    output_m(g, "gl_out",      prep.gl);

    static const bool env_vlm_inv     = (std::getenv("G2E_GDN_VLM_INV") && std::string(std::getenv("G2E_GDN_VLM_INV")) == "1");
    static const bool env_blk16       = (std::getenv("G2E_GDN_BLK16") && std::string(std::getenv("G2E_GDN_BLK16")) == "1");
    static const bool env_fused_widen = (std::getenv("G2E_GDN_FUSED_WIDEN") && std::string(std::getenv("G2E_GDN_FUSED_WIDEN")) == "1");
    auto r = g.compile("q4m_gdn_pre_v10n_T" + std::to_string(T) + (fp8 ? "_f8" : "") +
                       (do_ahc_pre ? "_dp" : (hn_pre ? "_ap" : "")) + (env_vlm_inv ? "_vi" : (env_blk16 ? "_b16" : "")) +
                       (env_fused_widen ? "_fw" : "") + (use_f8s ? "_fs" : ""));
    return *(gdn_pre_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::gdn_post_recipe(uint32_t T, bool fp8) {
    const auto key = std::make_pair(T, fp8);
    if (auto it = gdn_post_rc_.find(key); it != gdn_post_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t HV = cfg_.lin_v_heads, DV = cfg_.lin_v_dim;
    const uint32_t nc = T / 64;
    const float eps = cfg_.eps;

    const auto h_in   = g.input("h_in",     DType::BF16, {T, HC_H});
    const auto out_c  = g.input("out_c",    DType::BF16, {uint64_t(nc) * HV, 64, DV});
    const auto z_in   = g.input("z_in",     DType::BF16, {T, HV * DV});
    const auto inj_a  = g.input("inj_in",   DType::BF16, {T, cfg_.hc_count});
    const auto norm_w = g.input("gdn.norm", DType::BF16, {DV});

    static const bool env_pf_f8s = (std::getenv("G2E_Q4M_PF_F8S") && std::string(std::getenv("G2E_Q4M_PF_F8S")) == "1");
    const bool use_f8s = fp8 && env_pf_f8s;
    TensorId y_a = kNoTensor, y_sc_f8s = kNoTensor;
    if (fp8) {
        const auto gated_f8 = o.temp("gdn_gf8", DType::F8,  {T, HV * DV});
        const auto gated_sc = o.temp("gdn_gsc", DType::F32, {T, 1});
        if (use_f8s) {
            const auto z_sbf   = g.input("gdn.z.sbf", DType::BF16, {HV * DV});
            const auto x_sc_in = g.input("x_sc_in",   DType::F32,  {T, 1});
            g.op("custom_q4e_gdn_norm_sig_q8_f8s_gaudi2", {out_c, z_in, z_sbf, x_sc_in, norm_w}, {gated_f8, gated_sc}, &eps, sizeof(eps));
            y_a = o.fp8_gemm_raw(gated_f8, g.input("gdn.out", DType::F8, {H, HV * DV}), "gdn_out");
            y_sc_f8s = gated_sc;
        } else {
            struct { float eps; int32_t B; } np{eps, 1};
            g.op("custom_q4e_gdn_norm_sig_q8_gaudi2", {out_c, z_in, norm_w}, {gated_f8, gated_sc}, &np, sizeof(np));
            y_a = o.fp8_gemm(gated_f8, gated_sc, g.input("gdn.out", DType::F8, {H, HV * DV}),
                             g.input("gdn.out.s", DType::F32, {H}), "gdn_out");
        }
    } else {
        const auto core = o.reshape(o.transpose(o.reshape(out_c, {nc, HV, 64, DV}, "oc4"), {0, 2, 1, 3}, "oct"),
                                    {T, HV, DV}, "core");
        const auto gated = o.temp("gdn_gated", DType::BF16, {T, HV * DV});
        g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, z_in, norm_w}, {gated}, &eps, sizeof(eps));
        y_a = o.linear_bf16(gated, g.input("gdn.out", DType::BF16, {H, HV * DV}), "gdn_out");
    }

    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
    const auto hn_f8  = o.temp("hn_f8",  DType::F8,   {T, HC_H});
    const auto hn_sc  = o.temp("hn_sc",  DType::F32,  {T, 64});
    if (y_sc_f8s != kNoTensor) {
        g.op("custom_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2",
             {h_in, y_a, inj_a, mhc_nw, y_sc_f8s, g.input("gdn.out.sbf", DType::BF16, {H})},
             {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
    } else {
        g.op("custom_q4m_hc_inject_norm_q8_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
    }
    output_m(g, "h_out", h_mid);
    output_m(g, "hn_out", hn_mid);
    output_m(g, "hn_f8_out", hn_f8);
    output_m(g, "hn_sc_out", hn_sc);

    auto r = g.compile("q4m_gdn_post_v10h_T" + std::to_string(T) + (fp8 ? "_f8" : "") + (use_f8s ? "_fs" : ""));
    return *(gdn_post_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::qsa_pre_recipe(uint32_t T, bool fp8, bool hn_pre, bool skip_q, bool ahc_pre) {
    const bool do_skip_q = skip_q && (T >= 16u) && ((T & 3u) == 0u);
    const bool use_q8 = fp8 && (T >= 512);
    const bool do_ahc_pre = ahc_pre && use_q8;
    const auto key = std::make_tuple(T, cap_, fp8, do_ahc_pre ? false : hn_pre, do_skip_q, do_ahc_pre);
    if (auto it = qsa_pre_rc_.find(key); it != qsa_pre_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t ID = cfg_.indexer_dim, INH = cfg_.indexer_heads, R2 = cfg_.rotary_dim / 2;
    const uint64_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID;
    const uint64_t CAP_BLK = blk_cap(cap_);

    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor;
    if (do_ahc_pre) {
        x_f8 = g.input("x_f8", DType::F8, {T, H});
        const auto x_sc64 = g.input("x_sc64", DType::F32, {T, 64});
        x_sc = o.split(x_sc64, 1, {1, 63}, "xsc1")[0];
    } else {
        const TensorId h_in = hn_pre ? kNoTensor : g.input("h_in", DType::BF16, {T, HC_H});
        TensorId inj_a = kNoTensor;
        if (use_q8) {
            const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T, true, false, hn_pre, false);
            x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
        } else {
            const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T, true, false, hn_pre);
            x_a = xa; inj_a = ia;
        }
        output_m(g, "inj_out", inj_a);
    }

    const auto q_norm     = g.input("attn.q_norm",  DType::BF16, {D});
    const auto k_norm     = g.input("attn.k_norm",  DType::BF16, {D});
    const auto idx_qn     = g.input("attn.idx_qn",  DType::BF16, {ID});
    const auto idx_kn     = g.input("attn.idx_kn",  DType::BF16, {ID});
    const auto cos_t      = g.input("cos",          DType::F32,  {T, R2});
    const auto sin_t      = g.input("sin",          DType::F32,  {T, R2});
    const auto rows       = g.input("rows",         DType::I32,  {T});
    const auto pos0       = g.input("pos0",         DType::I32,  {1});
    const auto tail_k_in  = g.input("idx_tail_k_in",  DType::BF16, {4, ID});
    const auto tail_cs_in = g.input("idx_tail_cs_in", DType::F32,  {2, 64});

    TensorId qkv_idx;
    if (use_q8) {
        qkv_idx = o.fp8_gemm(x_f8, x_sc, g.input("attn.qkv_idx", DType::F8, {QKV_W + IDX_W, H}),
                             g.input("attn.qkv_idx.s", DType::F32, {QKV_W + IDX_W}), "qkv_idx");
    } else if (fp8) {
        qkv_idx = o.fp8_linear(x_a, g.input("attn.qkv_idx", DType::F8, {QKV_W + IDX_W, H}),
                               g.input("attn.qkv_idx.s", DType::F32, {QKV_W + IDX_W}), "qkv_idx");
    } else {
        qkv_idx = o.linear_bf16(x_a, g.input("attn.qkv_idx", DType::BF16, {QKV_W + IDX_W, H}), "qkv_idx");
    }
    const auto qkv_main = o.split(qkv_idx, 1, {QKV_W, IDX_W}, "qkv_sp")[0];

    const auto q_out    = g.input("q_out",    DType::BF16, {T, NH, D});
    const auto gate_out = g.input("gate_out", DType::BF16, {T, NH * D});
    const auto k_new    = o.temp("k_new",     DType::BF16, {KV, T, D});
    const auto v_new    = o.temp("v_new",     DType::BF16, {KV, T, D});
    const float eps = cfg_.eps;
    g.op("flashinfer_gaudi_attn_qkv_prep_bf16_gaudi2",
         {qkv_main, q_norm, k_norm, cos_t, sin_t}, {q_out, gate_out, k_new, v_new}, &eps, sizeof(eps));

    const auto kc_out = g.input("k_cache", DType::BF16, {KV, cap_, D});
    const auto vc_out = g.input("v_cache", DType::BF16, {KV, cap_, D});
    g.op("custom_q4e_kv_commit_bf16_gaudi2", {k_new, v_new, rows}, {kc_out, vc_out});

    const auto idx_q_out   = do_skip_q ? o.temp("idx_q_unused", DType::BF16, {T, INH, ID})
                                       : g.input("idx_q_out",   DType::BF16, {T, INH, ID});
    const auto blk_k_out   = g.input("idx_blk_k",       DType::BF16, {CAP_BLK, ID});
    const auto tail_k_out  = g.input("idx_tail_k_out",  DType::BF16, {4, ID});
    const auto tail_cs_out = g.input("idx_tail_cs_out", DType::F32,  {2, 64});
    const float idx_eps = do_skip_q ? -eps : eps;
    g.op("custom_q4e_qsa_idx_prep_bf16_gaudi2",
         {qkv_idx, idx_qn, idx_kn, cos_t, sin_t, tail_k_in, tail_cs_in, pos0},
         {idx_q_out, blk_k_out, tail_k_out, tail_cs_out}, &idx_eps, sizeof(idx_eps));

    auto r = g.compile("q4m_qsa_pre_v10j_T" + std::to_string(T) + "_C" + std::to_string(cap_) +
                       (fp8 ? "_f8" : "") + (do_ahc_pre ? "_dp" : (hn_pre ? "_ap" : "")) + (do_skip_q ? "_nq" : ""));
    return *(qsa_pre_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::qsa_post_dense_recipe(uint32_t T, uint32_t Sb, bool fp8, bool is_causal_zero) {
    const auto key = std::make_tuple(T, Sb, fp8, is_causal_zero);
    if (auto it = qsa_post_dense_rc_.find(key); it != qsa_post_dense_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV;
    const bool use_f8q = fp8 && (KV == 2 && NH == 16 && D == 256);

    const auto h_in  = g.input("h_in",    DType::BF16, {T, HC_H});
    const auto q_in  = g.input("q_in",    DType::BF16, {T, NH, D});
    const auto gate  = g.input("gate_in", DType::BF16, {T, NH * D});
    const auto inj_a = g.input("inj_in",  DType::BF16, {T, cfg_.hc_count});
    const TensorId mask = is_causal_zero ? kNoTensor : g.input("mask", DType::BF16, {1, 1, T, Sb});

    const auto qh = o.split(o.transpose(q_in, {1, 0, 2}, "qt"), 0, std::vector<uint64_t>(KV, G), "qsp");
    static const bool use_fast_sm = (std::getenv("G2E_Q4M_QSA_FAST_SM") &&
                                     std::string(std::getenv("G2E_Q4M_QSA_FAST_SM")) == "1");
    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = is_causal_zero;
    sp.is_inference = true;
    sp.softmax_mode = use_fast_sm ? SdpaSoftmaxMode_t::SDPA_SOFTMAX_HF8_1C : SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    std::vector<TensorId> outs;
    for (uint64_t h = 0; h < KV; ++h) {
        const auto hs = std::to_string(h);
        const auto kc = g.input("kc" + hs, DType::BF16, {1, 1, Sb, D});
        const auto vc = g.input("vc" + hs, DType::BF16, {1, 1, Sb, D});
        const auto q4 = o.reshape(qh[h], {1, G, T, D}, "q4_" + hs);
        const auto oh = o.temp("oh_" + hs, DType::BF16, {1, G, T, D});
        std::vector<TensorId> ins = {q4, kc, vc, mask, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
        outs.push_back(o.reshape(oh, {G, T, D}, "o3_" + hs));
    }
    static const bool env_pf_f8s = (std::getenv("G2E_Q4M_PF_F8S") && std::string(std::getenv("G2E_Q4M_PF_F8S")) == "1");
    const bool use_o_f8s = use_f8q && env_pf_f8s && (T >= 48u);
    TensorId y_a = kNoTensor, y_sc_f8s = kNoTensor;
    if (use_f8q) {
        const auto gated_f8 = o.temp("agf8", DType::F8,  {T, NH * D});
        const auto gated_sc = o.temp("agsc", DType::F32, {T, 1});
        g.op("custom_q4e_qsa_gate_q8_gaudi2", {outs[0], outs[1], gate}, {gated_f8, gated_sc});
        if (use_o_f8s) {
            y_a = o.fp8_gemm_raw(gated_f8, g.input("attn.o", DType::F8, {H, NH * D}), "oproj");
            y_sc_f8s = gated_sc;
        } else {
            y_a = o.fp8_gemm(gated_f8, gated_sc, g.input("attn.o", DType::F8, {H, NH * D}),
                             g.input("attn.o.s", DType::F32, {H}), "oproj");
        }
    } else {
        const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {T, NH * D}, "att2");
        const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
        y_a = fp8 ? o.fp8_linear(gated, g.input("attn.o", DType::F8, {H, NH * D}), g.input("attn.o.s", DType::F32, {H}), "oproj")
                  : o.linear_bf16(gated, g.input("attn.o", DType::BF16, {H, NH * D}), "oproj");
    }

    const float eps = cfg_.eps;
    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
    if (T >= 48u) {
        const auto hn_f8 = o.temp("hn_f8", DType::F8,  {T, HC_H});
        const auto hn_sc = o.temp("hn_sc", DType::F32, {T, 64});
        if (y_sc_f8s != kNoTensor) {
            g.op("custom_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2",
                 {h_in, y_a, inj_a, mhc_nw, y_sc_f8s, g.input("attn.o.sbf", DType::BF16, {H})},
                 {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        } else {
            g.op("custom_q4m_hc_inject_norm_q8_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        }
        output_m(g, "hn_f8_out", hn_f8);
        output_m(g, "hn_sc_out", hn_sc);
    } else {
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
    }
    output_m(g, "h_out", h_mid);
    output_m(g, "hn_out", hn_mid);

    auto r = g.compile("q4m_qsa_dense_v10f_T" + std::to_string(T) + "_S" + std::to_string(Sb) +
                       (fp8 ? "_f8" : "") + (is_causal_zero ? "_cz" : "") + (use_fast_sm ? "_fsm" : "") +
                       (use_o_f8s ? "_fs" : ""));
    return *(qsa_post_dense_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::qsa_post_sparse_prefill_recipe(uint32_t T, uint32_t NB, uint32_t Sb, bool fp8, bool from_zero, bool ext_sel) {
    const bool use_fused_mask = (NB <= 16384u && (NB & 63u) == 0u && (Sb & 255u) == 0u);
    static const uint32_t env_msel = []() {
        const char* e = std::getenv("G2E_Q4M_QSA_MSEL");
        const uint32_t v = (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 640u;
        return (v >= 512u && (v & 63u) == 0u) ? v : 640u;
    }();
    static const uint32_t env_qt = []() {
        const char* e = std::getenv("G2E_Q4M_QSA_QTILE");
        const uint32_t v = (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 256u;
        return (v == 128u || v == 256u) ? v : 256u;
    }();
    const bool use_tile = ext_sel || ((NB <= 262144u && (NB & 63u) == 0u && (Sb & 255u) == 0u) && (Sb > 4096u) && ((T % 128u) == 0u));
    const bool split_4k = !ext_sel && (from_zero && use_fused_mask && T == 4096u && Sb == 4096u);
    const bool split_8k = !ext_sel && (from_zero && use_fused_mask && T == 8192u && Sb == 8192u);
    const uint32_t qt_ext = ((T % env_qt) == 0u) ? env_qt : 128u;
    const bool ext_gather = ext_sel && direct_ && direct_->pf_qsa_gather_fits(T, qt_ext, env_msel);
    const bool uses_cap = !split_4k && use_tile && !ext_gather;
    const auto key = std::make_tuple(T, ext_sel ? 0u : NB, (uses_cap || ext_gather) ? 0u : Sb, uses_cap ? cap_ : 0u, fp8, ext_sel ? false : from_zero, ext_sel);
    if (auto it = qsa_post_sparse_pf_rc_.find(key); it != qsa_post_sparse_pf_rc_.end()) return *it->second;
    const bool use_f8q  = fp8 && (cfg_.kv_heads == 2 && cfg_.heads == 16 && cfg_.head_dim == 256);

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV, ID = cfg_.indexer_dim, INH = cfg_.indexer_heads;
    const uint32_t KTOP = cfg_.block_topk();

    const auto h_in  = g.input("h_in",      DType::BF16, {T, HC_H});
    const auto q_in  = g.input("q_in",      DType::BF16, {T, NH, D});
    const auto gate  = g.input("gate_in",   DType::BF16, {T, NH * D});
    const auto inj_a = g.input("inj_in",    DType::BF16, {T, cfg_.hc_count});
    const TensorId idx_q = ext_sel ? kNoTensor : g.input("idx_q_in",  DType::BF16, {T, INH, ID});
    const TensorId blk_k = ext_sel ? kNoTensor : g.input("idx_blk_k", DType::BF16, {NB, ID});
    const auto pos0  = g.input("pos0",      DType::I32,  {1});

    const auto qh = o.split(o.transpose(q_in, {1, 0, 2}, "qt"), 0, {G, G}, "qsp");
    static const bool use_fast_sm = (std::getenv("G2E_Q4M_QSA_FAST_SM") &&
                                     std::string(std::getenv("G2E_Q4M_QSA_FAST_SM")) == "1");
    std::vector<TensorId> outs;
    auto run_sdpa = [&](TensorId q4, TensorId k4, TensorId v4, TensorId m4, uint64_t bsz, uint64_t qt_len,
                        bool causal, const std::string& nm) {
        ns_Sdpa::ParamsV7 sp{};
        sp.scale = float(1.0 / std::sqrt(double(D)));
        sp.is_causal = causal;
        sp.is_inference = true;
        sp.softmax_mode = use_fast_sm ? SdpaSoftmaxMode_t::SDPA_SOFTMAX_HF8_1C : SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
        sp.wl = sp.wr = -1;
        const auto oh = o.temp(nm, DType::BF16, {bsz, G, qt_len, D});
        std::vector<TensorId> ins = {q4, k4, v4, m4, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
        if (bsz == 1) return o.reshape(oh, {G, qt_len, D}, nm + "_3");
        return o.reshape(o.transpose(oh, {1, 0, 2, 3}, nm + "_tr"), {G, bsz * qt_len, D}, nm + "_3");
    };
    auto run_tiled_sparse = [&](TensorId tile_bsc, TensorId q0_sub, TensorId q1_sub, TensorId kc_all, TensorId vc_all,
                                int32_t row_off, uint32_t T_sub, uint64_t Q_TILE, uint32_t M_sel, const std::string& pfx,
                                TensorId ext_sel_in = kNoTensor)
                            -> std::pair<TensorId, TensorId> {
        const uint64_t N_TILES = T_sub / Q_TILE, S_EFF = uint64_t(M_sel) * 4u;
        TensorId sel = ext_sel_in;
        if (sel == kNoTensor) {
            sel = o.temp(pfx + "sel", DType::I32, {N_TILES, M_sel});
            struct { int32_t row_off; int32_t q_tile; } tsp{row_off, int32_t(Q_TILE)};
            g.op("custom_q4e_qsa_tile_select_gaudi2", {tile_bsc, pos0}, {sel}, &tsp, sizeof(tsp));
        }
        const auto m3  = o.temp(pfx + "msk", DType::BF16, {N_TILES, Q_TILE, S_EFF});
        g.op("custom_q4e_qsa_tile_mask_bf16_gaudi2", {sel, pos0}, {m3}, &row_off, sizeof(row_off));
        const auto ku0 = o.temp(pfx + "ku0", DType::BF16, {N_TILES, S_EFF, D});
        const auto ku1 = o.temp(pfx + "ku1", DType::BF16, {N_TILES, S_EFF, D});
        const auto vu0 = o.temp(pfx + "vu0", DType::BF16, {N_TILES, S_EFF, D});
        const auto vu1 = o.temp(pfx + "vu1", DType::BF16, {N_TILES, S_EFF, D});
        g.op("custom_q4e_qsa_tile_gather_kv_bf16_gaudi2", {sel, kc_all, vc_all}, {ku0, ku1, vu0, vu1});
        const auto m4  = o.reshape(m3, {N_TILES, 1, Q_TILE, S_EFF}, pfx + "m4");
        auto q_to_tile = [&](TensorId qsub, const std::string& nm) {
            return o.transpose(o.reshape(qsub, {G, N_TILES, Q_TILE, D}, nm + "r"), {1, 0, 2, 3}, nm + "t");
        };
        const auto o0 = run_sdpa(q_to_tile(q0_sub, pfx + "q0"), o.reshape(ku0, {N_TILES, 1, S_EFF, D}, pfx + "k0"),
                                 o.reshape(vu0, {N_TILES, 1, S_EFF, D}, pfx + "v0"), m4, N_TILES, Q_TILE, false, pfx + "oh0");
        const auto o1 = run_sdpa(q_to_tile(q1_sub, pfx + "q1"), o.reshape(ku1, {N_TILES, 1, S_EFF, D}, pfx + "k1"),
                                 o.reshape(vu1, {N_TILES, 1, S_EFF, D}, pfx + "v1"), m4, N_TILES, Q_TILE, false, pfx + "oh1");
        return {o0, o1};
    };

    const bool use_bf16_sc = ((NB & 127u) == 0u);
    if (split_4k) {
        const auto idx_q_hi = o.split(idx_q, 0, {2048, 2048}, "iqsp")[1];
        const auto pos_hi = o.add(pos0, o.cast(o.constant(2048.0f, {1}, "c2048f"), DType::I32, "c2048"), "pos_hi");
        const auto bsc_hi = o.temp("bsch", DType::F32, {2048, NB});
        if (use_bf16_sc) {
            const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {2048ull * INH, ID}, "iq2h"), blk_k, "isch", DType::BF16),
                                          {2048, INH, NB}, "sc4h");
            g.op("custom_q4m_qsa_score_bf16_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
        } else {
            const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {2048ull * INH, ID}, "iq2h"), blk_k, "isch", DType::F32),
                                          {2048, INH, NB}, "sc4h");
            g.op("custom_q4e_qsa_score_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
        }
        const auto bsc_sp = o.split(bsc_hi, 0, {1024, 1024}, "bscsp");
        const auto mask_m1 = o.temp("qmask_m1", DType::BF16, {1024, 3072});
        const auto mask_m2 = o.temp("qmask_m2", DType::BF16, {1024, 4096});
        const int32_t ro1 = 2048, ro2 = 3072;
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[0], pos0}, {mask_m1}, &ro1, sizeof(ro1));
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[1], pos0}, {mask_m2}, &ro2, sizeof(ro2));
        const auto m4_1 = o.reshape(mask_m1, {1, 1, 1024, 3072}, "m4_1");
        const auto m4_2 = o.reshape(mask_m2, {1, 1, 1024, 4096}, "m4_2");
        for (uint64_t h = 0; h < KV; ++h) {
            const auto hs = std::to_string(h);
            const auto kc = g.input("kc" + hs, DType::BF16, {1, 1, Sb, D});
            const auto vc = g.input("vc" + hs, DType::BF16, {1, 1, Sb, D});
            const auto kc_3k = o.split(kc, 2, {3072, 1024}, "k3k_" + hs)[0];
            const auto vc_3k = o.split(vc, 2, {3072, 1024}, "v3k_" + hs)[0];
            const auto kc_2k = o.split(kc_3k, 2, {2048, 1024}, "k2k_" + hs)[0];
            const auto vc_2k = o.split(vc_3k, 2, {2048, 1024}, "v2k_" + hs)[0];
            const auto q_sp  = o.split(qh[h], 1, {2048, 1024, 1024}, "q3w_" + hs);
            const auto o0 = run_sdpa(o.reshape(q_sp[0], {1, G, 2048, D}, "q0_" + hs), kc_2k, vc_2k, kNoTensor, 1, 2048, true,  "oh0_" + hs);
            const auto o1 = run_sdpa(o.reshape(q_sp[1], {1, G, 1024, D}, "q1_" + hs), kc_3k, vc_3k, m4_1,      1, 1024, false, "oh1_" + hs);
            const auto o2 = run_sdpa(o.reshape(q_sp[2], {1, G, 1024, D}, "q2_" + hs), kc,    vc,    m4_2,      1, 1024, false, "oh2_" + hs);
            outs.push_back(o.concat({o0, o1, o2}, 1, "o3_" + hs));
        }
    } else if (split_8k && use_tile) {
        // Unified Q_TILE=256 (24x256) tiled sparse QSA for ALL rows 2048..8191 + pure causal dense SDPA for 0..2047!
        // Eliminates 2k..4k sc4_lo, bsc_to_mask (5.4 ms), and 2x1K masked dense SDPA (10.0 ms)!
        const uint64_t qt_8k = env_qt;
        const uint64_t nt_8k = 6144ull / qt_8k;
        const auto idx_q_hi = o.split(idx_q, 0, {2048, 6144}, "iqsp")[1];
        TensorId tb_8k = kNoTensor;
        if (use_bf16_sc) {
            const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {6144ull * INH, ID}, "iq2h"), blk_k, "isch", DType::BF16),
                                          {6144, INH, NB}, "sc4h");
            tb_8k = o.temp("tu8_tbsc", DType::F32, {nt_8k, NB});
            struct { int32_t ro; int32_t bo; } tmp{2048, 0};
            g.op("custom_q4m_qsa_score_tilemax_bf16_gaudi2", {sc4_hi, pos0}, {tb_8k}, &tmp, sizeof(tmp));
        } else {
            const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {6144ull * INH, ID}, "iq2h"), blk_k, "isch", DType::F32),
                                          {6144, INH, NB}, "sc4h");
            const auto pos_hi = o.add(pos0, o.cast(o.constant(2048.0f, {1}, "c2048f"), DType::I32, "c2048"), "pos_hi");
            const auto bsc_hi = o.temp("bsch", DType::F32, {6144, NB});
            g.op("custom_q4e_qsa_score_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
            tb_8k = o.reshape(o.reduce("max", o.reshape(bsc_hi, {nt_8k, qt_8k, NB}, "tu8_br"), 1, "tu8_rmax"),
                              {nt_8k, NB}, "tu8_tbsc");
        }
        const auto kc_all = g.input("k_cache", DType::BF16, {KV, cap_, D});
        const auto vc_all = g.input("v_cache", DType::BF16, {KV, cap_, D});
        const auto q0_sp = o.split(qh[0], 1, {2048, 6144}, "q2w_0");
        const auto q1_sp = o.split(qh[1], 1, {2048, 6144}, "q2w_1");
        const auto [ot0, ot1] = run_tiled_sparse(tb_8k, q0_sp[1], q1_sp[1], kc_all, vc_all, 2048, 6144u, qt_8k, env_msel, "tu8_");
        const TensorId ots[2] = {ot0, ot1};
        const std::vector<TensorId> qsp_all[2] = {q0_sp, q1_sp};
        const auto kc_hsp = o.split(kc_all, 0, {1, 1}, "kchsp");
        const auto vc_hsp = o.split(vc_all, 0, {1, 1}, "vchsp");
        for (uint64_t h = 0; h < KV; ++h) {
            const auto hs = std::to_string(h);
            const auto kc_2k = (cap_ == 2048u) ? o.reshape(kc_hsp[h], {1, 1, 2048, D}, "k2r_" + hs)
                                               : o.reshape(o.split(kc_hsp[h], 1, {2048, cap_ - 2048}, "k2k_" + hs)[0], {1, 1, 2048, D}, "k2r_" + hs);
            const auto vc_2k = (cap_ == 2048u) ? o.reshape(vc_hsp[h], {1, 1, 2048, D}, "v2r_" + hs)
                                               : o.reshape(o.split(vc_hsp[h], 1, {2048, cap_ - 2048}, "v2k_" + hs)[0], {1, 1, 2048, D}, "v2r_" + hs);
            const auto o0 = run_sdpa(o.reshape(qsp_all[h][0], {1, G, 2048, D}, "q0_" + hs), kc_2k, vc_2k, kNoTensor, 1, 2048, true, "oh0_" + hs);
            outs.push_back(o.concat({o0, ots[h]}, 1, "o3_" + hs));
        }
    } else if (ext_sel) {
        // DirectRuntime Rolling-SRAM Indexer + Tile-Select (+ optional Direct KV Gather -> 1 cap-independent recipe for 16K..1M!)
        const uint64_t qt = qt_ext;
        const uint64_t N_TILES = T / qt;
        const uint64_t S_EFF = uint64_t(env_msel) * 4u;
        const auto sel_in = g.input("sel_blks_in", DType::I32, {N_TILES, env_msel});
        if (ext_gather) {
            const auto m3  = o.temp("tu_msk", DType::BF16, {N_TILES, qt, S_EFF});
            const int32_t row_off = 0;
            g.op("custom_q4e_qsa_tile_mask_bf16_gaudi2", {sel_in, pos0}, {m3}, &row_off, sizeof(row_off));
            const auto ku0 = g.input("ku0_in", DType::BF16, {N_TILES, S_EFF, D});
            const auto ku1 = g.input("ku1_in", DType::BF16, {N_TILES, S_EFF, D});
            const auto vu0 = g.input("vu0_in", DType::BF16, {N_TILES, S_EFF, D});
            const auto vu1 = g.input("vu1_in", DType::BF16, {N_TILES, S_EFF, D});
            const auto m4  = o.reshape(m3, {N_TILES, 1, qt, S_EFF}, "tu_m4");
            auto q_to_tile = [&](TensorId qsub, const std::string& nm) {
                return o.transpose(o.reshape(qsub, {G, N_TILES, qt, D}, nm + "r"), {1, 0, 2, 3}, nm + "t");
            };
            outs.push_back(run_sdpa(q_to_tile(qh[0], "tu_q0"), o.reshape(ku0, {N_TILES, 1, S_EFF, D}, "tu_k0"),
                                    o.reshape(vu0, {N_TILES, 1, S_EFF, D}, "tu_v0"), m4, N_TILES, qt, false, "tu_oh0"));
            outs.push_back(run_sdpa(q_to_tile(qh[1], "tu_q1"), o.reshape(ku1, {N_TILES, 1, S_EFF, D}, "tu_k1"),
                                    o.reshape(vu1, {N_TILES, 1, S_EFF, D}, "tu_v1"), m4, N_TILES, qt, false, "tu_oh1"));
        } else {
            const auto kc_all = g.input("k_cache", DType::BF16, {KV, cap_, D});
            const auto vc_all = g.input("v_cache", DType::BF16, {KV, cap_, D});
            const auto [ot0, ot1] = run_tiled_sparse(kNoTensor, qh[0], qh[1], kc_all, vc_all, 0, T, qt, env_msel, "tu_", sel_in);
            outs.push_back(ot0);
            outs.push_back(ot1);
        }
    } else if (use_tile) {
        const uint64_t qt = ((T % env_qt) == 0u) ? env_qt : 128u;
        const uint64_t sc4_bytes = uint64_t(T) * INH * NB * (use_bf16_sc ? 2ull : 4ull);
        TensorId tile_bsc = kNoTensor;
        if (sc4_bytes <= (1ull << 30)) {
            if (use_bf16_sc) {
                const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::BF16),
                                           {T, INH, NB}, "sc4");
                tile_bsc = o.temp("tu_tbsc", DType::F32, {T / qt, NB});
                struct { int32_t ro; int32_t bo; } tmp{0, 0};
                g.op("custom_q4m_qsa_score_tilemax_bf16_gaudi2", {sc4, pos0}, {tile_bsc}, &tmp, sizeof(tmp));
            } else {
                const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::F32),
                                           {T, INH, NB}, "sc4");
                const auto bsc = o.temp("bsc", DType::F32, {T, NB});
                g.op("custom_q4e_qsa_score_gaudi2", {sc4, pos0}, {bsc});
                tile_bsc = o.reshape(o.reduce("max", o.reshape(bsc, {T / qt, qt, NB}, "tu_br"), 1, "tu_rmax"),
                                     {T / qt, NB}, "tu_tbsc");
            }
        } else if (use_bf16_sc) {
            // Single-read NB-chunked indexer for 128K..1M context: reads blk_k ONCE (never re-reads 64 MiB blk_k along T!)
            static const int env_long_stride = []() {
                const char* e = std::getenv("G2E_Q4M_QSA_LONG_STRIDE");
                return (e && *e) ? std::atoi(e) : 1;
            }();
            const bool use_s2 = (env_long_stride == 2) && (T >= 2048u) && (qt == 256u) && (NB >= 32768u);
            const uint32_t T_q = use_s2 ? (T / 2u) : T;
            const TensorId iq_use = use_s2
                ? o.reshape(o.split(o.reshape(idx_q, {T / 2u, 2, INH, ID}, "iq_s2r"), 1, {1, 1}, "iq_s2p")[0],
                            {uint64_t(T_q) * INH, ID}, "iq2")
                : o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2");
            uint32_t NB_sub = use_s2 ? 32768u : 16384u;
            while (NB_sub > 128u && ((NB % NB_sub) != 0u || uint64_t(T_q) * INH * NB_sub * 2ull > (1ull << 30))) NB_sub >>= 1;
            const uint32_t n_sub = NB / NB_sub;
            const auto bk_subs = o.split(blk_k, 0, std::vector<uint64_t>(n_sub, NB_sub), "bk_nb");
            std::vector<TensorId> tb_parts;
            tb_parts.reserve(n_sub);
            for (uint32_t k = 0; k < n_sub; ++k) {
                const std::string ks = "nb" + std::to_string(k) + "_";
                const auto sc4_k = o.reshape(o.linear_bf16(iq_use, bk_subs[k], ks + "isc", DType::BF16),
                                             {T_q, INH, NB_sub}, ks + "sc4");
                const auto tb_k = o.temp(ks + "tb", DType::F32, {T / qt, NB_sub});
                struct { int32_t ro; int32_t bo; } tmp{use_s2 ? -1 : 0, int32_t(k * NB_sub)};
                g.op("custom_q4m_qsa_score_tilemax_bf16_gaudi2", {sc4_k, pos0}, {tb_k}, &tmp, sizeof(tmp));
                tb_parts.push_back(tb_k);
            }
            tile_bsc = o.concat(tb_parts, 1, "tu_tbsc");
        } else {
            uint32_t S_sub = T;
            while (S_sub > qt && (uint64_t(S_sub) * INH * NB * 4ull > (512ull << 20))) S_sub >>= 1;
            const uint32_t n_sub = T / S_sub;
            const auto iq_subs = o.split(idx_q, 0, std::vector<uint64_t>(n_sub, S_sub), "iq_ts");
            std::vector<TensorId> tb_parts;
            for (uint32_t k = 0; k < n_sub; ++k) {
                const std::string ks = "ts" + std::to_string(k) + "_";
                const auto sc4_k = o.reshape(o.linear_bf16(o.reshape(iq_subs[k], {uint64_t(S_sub) * INH, ID}, ks + "iq"), blk_k, ks + "isc", DType::F32),
                                             {S_sub, INH, NB}, ks + "sc4");
                const auto pos_k = (k == 0) ? pos0 : o.add(pos0, o.cast(o.constant(float(k * S_sub), {1}, ks + "of"), DType::I32, ks + "oi"), ks + "pos");
                const auto bsc_k = o.temp(ks + "bsc", DType::F32, {S_sub, NB});
                g.op("custom_q4e_qsa_score_gaudi2", {sc4_k, pos_k}, {bsc_k});
                tb_parts.push_back(o.reshape(o.reduce("max", o.reshape(bsc_k, {S_sub / qt, qt, NB}, ks + "br"), 1, ks + "rmax"),
                                             {S_sub / qt, NB}, ks + "tb"));
            }
            tile_bsc = o.concat(tb_parts, 0, "tu_tbsc");
        }
        const auto kc_all = g.input("k_cache", DType::BF16, {KV, cap_, D});
        const auto vc_all = g.input("v_cache", DType::BF16, {KV, cap_, D});
        const auto [ot0, ot1] = run_tiled_sparse(tile_bsc, qh[0], qh[1], kc_all, vc_all, 0, T, qt, env_msel, "tu_");
        outs.push_back(ot0);
        outs.push_back(ot1);
    } else {
        const auto bsc = o.temp("bsc", DType::F32, {T, NB});
        if (use_bf16_sc) {
            const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::BF16),
                                       {T, INH, NB}, "sc4");
            g.op("custom_q4m_qsa_score_bf16_gaudi2", {sc4, pos0}, {bsc});
        } else {
            const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::F32),
                                       {T, INH, NB}, "sc4");
            g.op("custom_q4e_qsa_score_gaudi2", {sc4, pos0}, {bsc});
        }
        const auto mask2 = o.temp("qmask", DType::BF16, {T, Sb});
        if (use_fused_mask) {
            const int32_t row_off = 0;
            g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc, pos0}, {mask2}, &row_off, sizeof(row_off));
        } else {
            const auto [top_v, top_b] = o.topk(bsc, KTOP, "itopk");
            (void)top_v;
            const int32_t k0 = 0;
            g.op("custom_q4e_qsa_mask_bf16_gaudi2", {top_b, pos0}, {mask2}, &k0, sizeof(k0));
        }
        const auto mask4 = o.reshape(mask2, {1, 1, T, Sb}, "m4");
        for (uint64_t h = 0; h < KV; ++h) {
            const auto hs = std::to_string(h);
            const auto kc = g.input("kc" + hs, DType::BF16, {1, 1, Sb, D});
            const auto vc = g.input("vc" + hs, DType::BF16, {1, 1, Sb, D});
            outs.push_back(run_sdpa(o.reshape(qh[h], {1, G, T, D}, "q4_" + hs), kc, vc, mask4, 1, T, false, "oh_" + hs));
        }
    }

    static const bool env_pf_f8s = (std::getenv("G2E_Q4M_PF_F8S") && std::string(std::getenv("G2E_Q4M_PF_F8S")) == "1");
    const bool use_o_f8s = use_f8q && env_pf_f8s && (T >= 48u);
    TensorId y_a = kNoTensor, y_sc_f8s = kNoTensor;
    if (use_f8q) {
        const auto gated_f8 = o.temp("agf8", DType::F8,  {T, NH * D});
        const auto gated_sc = o.temp("agsc", DType::F32, {T, 1});
        g.op("custom_q4e_qsa_gate_q8_gaudi2", {outs[0], outs[1], gate}, {gated_f8, gated_sc});
        if (use_o_f8s) {
            y_a = o.fp8_gemm_raw(gated_f8, g.input("attn.o", DType::F8, {H, NH * D}), "oproj");
            y_sc_f8s = gated_sc;
        } else {
            y_a = o.fp8_gemm(gated_f8, gated_sc, g.input("attn.o", DType::F8, {H, NH * D}),
                             g.input("attn.o.s", DType::F32, {H}), "oproj");
        }
    } else {
        const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {T, NH * D}, "att2");
        const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
        y_a = fp8 ? o.fp8_linear(gated, g.input("attn.o", DType::F8, {H, NH * D}), g.input("attn.o.s", DType::F32, {H}), "oproj")
                  : o.linear_bf16(gated, g.input("attn.o", DType::BF16, {H, NH * D}), "oproj");
    }

    const float eps = cfg_.eps;
    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
    if (T >= 48u) {
        const auto hn_f8 = o.temp("hn_f8", DType::F8,  {T, HC_H});
        const auto hn_sc = o.temp("hn_sc", DType::F32, {T, 64});
        if (y_sc_f8s != kNoTensor) {
            g.op("custom_q4m_hc_inject_norm_f8s_q8_bf16_gaudi2",
                 {h_in, y_a, inj_a, mhc_nw, y_sc_f8s, g.input("attn.o.sbf", DType::BF16, {H})},
                 {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        } else {
            g.op("custom_q4m_hc_inject_norm_q8_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid, hn_f8, hn_sc}, &eps, sizeof(eps));
        }
        output_m(g, "hn_f8_out", hn_f8);
        output_m(g, "hn_sc_out", hn_sc);
    } else {
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
    }
    output_m(g, "h_out", h_mid);
    output_m(g, "hn_out", hn_mid);

    static const bool use_ls2_tag = (std::getenv("G2E_Q4M_QSA_LONG_STRIDE") &&
                                     std::atoi(std::getenv("G2E_Q4M_QSA_LONG_STRIDE")) == 2);
    auto r = g.compile(std::string(ext_gather ? "q4m_qsa_sppre_ext_v12_T" : (ext_sel ? "q4m_qsa_sppre_ext_v11_T" : "q4m_qsa_sppre_v10k_T")) + std::to_string(T) +
                       (ext_sel ? "" : ("_B" + std::to_string(NB))) +
                       (ext_gather ? ("_tm" + std::to_string(env_msel) + "_qt" + std::to_string(env_qt))
                                   : (uses_cap ? ("_C" + std::to_string(cap_) + "_tm" + std::to_string(env_msel) + "_qt" + std::to_string(env_qt))
                                               : ("_S" + std::to_string(Sb)))) +
                       (fp8 ? "_f8" : "") + ((!ext_sel && from_zero) ? "_z" : "") + (use_fast_sm ? "_fsm" : "") +
                       (use_o_f8s ? "_fs" : "") + ((!ext_sel && use_ls2_tag && use_tile && NB >= 32768u && T >= 2048u) ? "_ls2" : ""));
    return *(qsa_post_sparse_pf_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::head_recipe(uint32_t T, bool argmax_only) {
    const auto key = std::make_pair(T, argmax_only);
    if (auto it = head_rc_.find(key); it != head_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t HC_H = cfg_.hc_hidden(), H = cfg_.hidden, V = cfg_.vocab;
    const auto h_in = g.input("h_in", DType::BF16, {T, HC_H});
    TensorId h_last = (T > 1) ? o.split(h_in, 0, {T - 1, 1}, "hlast")[1] : h_in;
    const auto [x_fin, _u] = build_hc_read(o, "final_hc.", h_last, 1, false);
    (void)_u;
    const auto lg = o.linear_bf16(x_fin, g.input("lm_head", DType::BF16, {V, H}), "logits", DType::F32);
    if (argmax_only) output_m(g, "argmax_out", o.argmax(lg, "am"));
    else             output_m(g, "logits_out", lg);
    auto r = g.compile("q4m_head_T" + std::to_string(T) + (argmax_only ? "_am" : "_lg"));
    return *(head_rc_[key] = std::move(r));
}

Recipe& Qwen4Moe::hc_mean_recipe(uint32_t T, int32_t tap_idx) {
    const auto key = std::make_pair(T, tap_idx);
    if (auto it = hc_mean_rc_.find(key); it != hc_mean_rc_.end()) return *it->second;
    GraphBuilder g(dev_);
    const auto h_in = g.input("h_in", DType::BF16, {T, cfg_.hc_hidden()});
    const auto taps = g.input("taps_out", DType::BF16, {T, 5 * cfg_.hidden});
    g.op("custom_q4e_hc_mean_bf16_gaudi2", {h_in}, {taps}, &tap_idx, sizeof(tap_idx));
    auto r = g.compile("q4m_hc_mean_T" + std::to_string(T) + "_k" + std::to_string(tap_idx));
    return *(hc_mean_rc_[key] = std::move(r));
}

// ------------------------------------------------------------------------------------------------------------- Execution
void Qwen4Moe::enqueue(Recipe& r, const std::vector<Binding>& all) {
    const auto rts = r.tensors();
    std::vector<Binding> used;
    used.reserve(rts.size());
    for (const auto& b : all) {
        for (const auto& td : rts) {
            if (td.name == b.name) { used.push_back(b); break; }
        }
    }
    r.enqueue(stream_, used);
}

uint32_t Qwen4Moe::dense_bucket(uint32_t rows) const {
    for (uint32_t b : {128u, 256u, 512u, 1024u, 2048u})
        if (rows <= b) return b;
    return 2048u;
}

uint32_t Qwen4Moe::block_bucket(uint32_t nb) const {
    for (uint32_t b : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u, 98304u, 131072u, 163840u, 196608u, 229376u, 262144u})
        if (nb <= b) return std::min(b, blk_cap(cap_));
    return blk_cap(cap_);
}

void Qwen4Moe::spin_sync_stream() const {
    sync_ev_.record(stream_);
    while (!sync_ev_.ready()) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
}

void Qwen4Moe::build_rope_tables(std::span<const std::array<int32_t, 3>> pos3d, float* cos_dst, float* sin_dst) const {
    const uint32_t r2 = cfg_.rotary_dim / 2;
    const uint32_t T = uint32_t(pos3d.size());
    if (T == 0) return;
    bool is_1d_seq = (pos3d[0][0] == pos3d[0][1] && pos3d[0][0] == pos3d[0][2]);
    const int32_t p0 = pos3d[0][0];
    if (is_1d_seq) {
        for (uint32_t t = 1; t < T; ++t) {
            const int32_t exp_p = p0 + int32_t(t);
            if (pos3d[t][0] != exp_p || pos3d[t][1] != exp_p || pos3d[t][2] != exp_p) { is_1d_seq = false; break; }
        }
    }
    if (is_1d_seq && T >= 16) {
        double dc[64], ds[64], cc[64], ss[64];
        for (uint32_t i = 0; i < r2; ++i) { dc[i] = std::cos(double(inv_freq_[i])); ds[i] = std::sin(double(inv_freq_[i])); }
        for (uint32_t t = 0; t < T; ++t) {
            if ((t & 255u) == 0u) {
                const double p = double(p0 + int32_t(t));
                for (uint32_t i = 0; i < r2; ++i) {
                    const double ang = p * double(inv_freq_[i]);
                    cc[i] = std::cos(ang); ss[i] = std::sin(ang);
                }
            }
            float* cd = cos_dst + uint64_t(t) * r2;
            float* sd = sin_dst + uint64_t(t) * r2;
            for (uint32_t i = 0; i < r2; ++i) {
                cd[i] = from_bf16(to_bf16(float(cc[i])));
                sd[i] = from_bf16(to_bf16(float(ss[i])));
                const double nc = cc[i] * dc[i] - ss[i] * ds[i];
                const double ns = ss[i] * dc[i] + cc[i] * ds[i];
                cc[i] = nc; ss[i] = ns;
            }
        }
        return;
    }
    const uint32_t h_lim = (cfg_.mrope_section.size() >= 2) ? cfg_.mrope_section[1] * 3 : 0;
    const uint32_t w_lim = (cfg_.mrope_section.size() >= 3) ? cfg_.mrope_section[2] * 3 : 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < r2; ++i) {
            int dim = 0;
            if (i < h_lim && (i % 3) == 1) dim = 1;
            else if (i < w_lim && (i % 3) == 2) dim = 2;
            const double ang = double(pos3d[t][dim]) * double(inv_freq_[i]);
            cos_dst[t * r2 + i] = from_bf16(to_bf16(float(std::cos(ang))));
            sin_dst[t * r2 + i] = from_bf16(to_bf16(float(std::sin(ang))));
        }
    }
}

void Qwen4Moe::run_chunk(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                         bool want_logits, std::vector<float>* logits, int32_t* argmax_out,
                         std::span<const ImageSpan> imgs, uint32_t chunk_tok_off,
                         bool capture_df2, bool feed_mtp) {
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0 || T > kMaxT) throw std::invalid_argument("qwen4_moe: bad chunk T");
    if (T == 1 && !dump_ && imgs.empty() && direct_enabled_ && direct_ && direct_->ready()) {
        if (synapse_dirty_) { stream_.synchronize(); synapse_dirty_ = false; }
        direct_->step(tokens[0], pos3d[0], want_logits, logits, argmax_out);
        return;
    }
    if (!direct_ || !direct_->prefill_ready()) {
        throw std::runtime_error("qwen4_moe: Direct Prefill MoE not ready (missing MME/TPC artifacts)");
    }
    synapse_dirty_ = true;
    if (direct_) direct_->mark_sram_weights_dirty();
    if (pos_ + T > max_ctx_) throw std::runtime_error("qwen4_moe: context length exceeded max_context");
    if (pos_ + T > cap_) set_capacity(round_capacity(pos_ + T));

    const auto t0 = std::chrono::steady_clock::now();
    static const bool pf_prof = (std::getenv("G2E_Q4M_PF_PROF") && std::string(std::getenv("G2E_Q4M_PF_PROF")) == "1");
    double ms_setup = 0, ms_embed = 0, ms_ple = 0, ms_ahc = 0, ms_gdn = 0, ms_gdn_pre = 0, ms_gdn_loop = 0, ms_gdn_post = 0, ms_qpre = 0, ms_qidx = 0, ms_qsel = 0, ms_qpost = 0;
    uint64_t rpost_ws_bytes = 0;
    double ms_moe_a1 = 0, ms_moe_host = 0, ms_moe_ch = 0, ms_head = 0, ms_mtp = 0, ms_df2 = 0;
    auto now_ms = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    const uint32_t r2 = cfg_.rotary_dim / 2;
    const uint32_t total_rows = pos_ + T;
    const bool dense_qsa = (total_rows <= cfg_.indexer_budget);
    const uint32_t Sb = dense_qsa ? dense_bucket(total_rows)
                                  : std::min(cap_, ((total_rows + 1023u) / 1024u) * 1024u);
    const uint32_t pf_T = (T <= 128u) ? 128u : T;  // supports any valid_t < 128 cleanly via T=128 bucket!

    uint64_t off = 0;
    auto take = [&](uint64_t bytes) { const uint64_t o = off; off = (off + bytes + 255) & ~255ull; return o; };
    const uint64_t o_ids  = take(T * 4);
    const uint64_t o_rows = take(T * 4);
    const uint64_t o_pos0 = take(4);
    const uint64_t o_cos  = take(uint64_t(T) * r2 * 4);
    const uint64_t o_sin  = take(uint64_t(T) * r2 * 4);
    const bool causal_zero = dense_qsa && (pos_ == 0 && T == Sb && T > 1);
    const bool need_mask_upload = dense_qsa && !causal_zero && (pos_ != mask_cached_pos_ || T != mask_cached_T_ || Sb != mask_cached_Sb_);
    const uint64_t o_mask = need_mask_upload ? take(uint64_t(T) * Sb * 2) : 0;
    const uint64_t o_ple  = (cfg_.ple.enabled && ple_.loaded()) ? take(uint64_t(T) * cfg_.hidden * 2) : 0;

    auto* base = staging_.as<uint8_t>();
    std::memcpy(base + o_ids, tokens.data(), T * 4);
    auto* rp = reinterpret_cast<int32_t*>(base + o_rows);
    for (uint32_t t = 0; t < T; ++t) rp[t] = int32_t(pos_ + t);
    *reinterpret_cast<int32_t*>(base + o_pos0) = int32_t(pos_);
    build_rope_tables(pos3d, reinterpret_cast<float*>(base + o_cos), reinterpret_cast<float*>(base + o_sin));
    if (need_mask_upload) {
        auto* mp = reinterpret_cast<uint16_t*>(base + o_mask);
        const uint16_t z = to_bf16(0.0f), neg = to_bf16(kMaskNeg);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t lim = std::min(pos_ + t + 1u, Sb);
            uint16_t* row = mp + uint64_t(t) * Sb;
            std::fill_n(row, lim, z);
            std::fill_n(row + lim, Sb - lim, neg);
        }
    }
    const bool overlap_ple = cfg_.ple.enabled && ple_.loaded() && cfg_.ple.layer_idx > 0 && !dump_ && T >= 512u;
    std::thread ple_thr;
    struct PleJoiner { std::thread& t; ~PleJoiner() { if (t.joinable()) t.join(); } } ple_joiner{ple_thr};
    if (cfg_.ple.enabled && ple_.loaded()) {
        if (overlap_ple) {
            // Overlap 100% of CPU Host-RAM PLE lookup with embed + L0 GDN + L0 MoE (~10 ms)!
            auto* ple_dst = reinterpret_cast<uint16_t*>(base + o_ple);
            ple_thr = std::thread([this, tokens, ple_dst]() {
                ple_.lookup(tokens, ple_ctx_, ple_dst);
            });
        } else {
            ple_.lookup(tokens, ple_ctx_, reinterpret_cast<uint16_t*>(base + o_ple));
        }
    }

    stream_.upload(staging_, o_ids,  tok_ids_,  0, T * 4);
    stream_.upload(staging_, o_rows, rows_,     0, T * 4);
    stream_.upload(staging_, o_pos0, pos0_buf_, 0, 4);
    stream_.upload(staging_, o_cos,  cos_buf_,  0, uint64_t(T) * r2 * 4);
    stream_.upload(staging_, o_sin,  sin_buf_,  0, uint64_t(T) * r2 * 4);
    if (need_mask_upload) {
        stream_.upload(staging_, o_mask, mask_buf_, 0, uint64_t(T) * Sb * 2);
        mask_cached_pos_ = pos_; mask_cached_T_ = T; mask_cached_Sb_ = Sb;
    }
    if (cfg_.ple.enabled && ple_.loaded() && !overlap_ple) {
        stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
    }
    if (pf_prof) { spin_sync_stream(); ms_setup = now_ms(t0); }

    int cur_h = 0;
    bool syn_pending = true;
    {
        const auto te = std::chrono::steady_clock::now();
        auto& r = embed_recipe(T);
        enqueue(r, {w_.bind("embed", "embed"), {"ids", &tok_ids_, 0}, {"h_out", &h_[cur_h], 0}});
        if (pf_prof) { spin_sync_stream(); syn_pending = false; ms_embed = now_ms(te); }
    }
    if (!imgs.empty()) {
        const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
        const bool fast_scatter = direct_enabled_ && direct_->img_scatter_ready();
        if (fast_scatter) { if (syn_pending) { spin_sync_stream(); syn_pending = false; } }
        else syn_pending = true;
        for (const auto& img : imgs) {
            const uint32_t i0 = img.start, i1 = img.start + img.tokens();
            const uint32_t c0 = chunk_tok_off, c1 = chunk_tok_off + T;
            const uint32_t o0 = std::max(i0, c0), o1 = std::min(i1, c1);
            if (o0 >= o1) continue;
            if (fast_scatter) {
                direct_->scatter_image_features(img.feats->address() + img.offset + uint64_t(o0 - i0) * H * 2,
                                                h_[cur_h].address() + uint64_t(o0 - c0) * HC_H * 2, o1 - o0);
            } else {
                for (uint32_t tok = o0; tok < o1; ++tok) {
                    const uint64_t src_off = img.offset + uint64_t(tok - i0) * H * 2;
                    const uint32_t row = tok - c0;
                    for (uint32_t s = 0; s < cfg_.hc_count; ++s) {
                        stream_.copy(*img.feats, src_off, h_[cur_h], (uint64_t(row) * HC_H + uint64_t(s) * H) * 2, H * 2);
                    }
                }
            }
        }
    }

    if (dump_) { dump_out_.clear(); ple_dump_out_.clear(); }
    const int next_side = 1 - state_side_;
    const int next_ssm = 1 - ssm_side_;
    const uint32_t NB = dense_qsa ? 0 : block_bucket(total_rows / cfg_.indexer_compress);
    const bool fp8_syn = direct_->fp8_dense_ready() && (T >= 512u);
    static const bool env_direct_ahc = (std::getenv("G2E_Q4M_PF_AHC_DIRECT") &&
                                        std::string(std::getenv("G2E_Q4M_PF_AHC_DIRECT")) == "1");
    const bool use_direct_ahc = env_direct_ahc && direct_enabled_ && direct_->prefill_ready() && fp8_syn &&
                                (T == 1024u || T == 2048u || T == 4096u || T == 8192u);
    auto sync_syn = [&]() {
        if (syn_pending) { spin_sync_stream(); syn_pending = false; }
    };
    auto push_lin = [&](std::vector<Binding>& b, const char* tname, const std::string& wname) {
        if (fp8_syn) {
            if (const auto* fw = direct_->find_fp8_weight(wname)) {
                b.push_back({tname, &direct_->fp8_w_q_buf(), fw->q_off});
                b.push_back({std::string(tname) + ".s", &direct_->fp8_w_snat_buf(), fw->snat_off});
                b.push_back({std::string(tname) + ".sbf", &direct_->fp8_w_snat_bf16_buf(), fw->snat_bf16_off});
                return;
            }
        }
        b.push_back(w_.bind(tname, wname));
    };

    bool ahc_hn_ready = false;
    bool ple_upload_pending = false;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.ple.enabled && i == cfg_.ple.layer_idx && ple_.loaded()) {
            const auto tp = std::chrono::steady_clock::now();
            if (ple_thr.joinable()) {
                ple_thr.join();
                stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
                syn_pending = true;
            } else if (ple_upload_pending) {
                ple_stream_.synchronize();
                ple_upload_pending = false;
            }
            ahc_hn_ready = false;
            const bool ple_f8 = fp8_syn && direct_->find_fp8_weight(LwM(i, "ple.key_proj")) && direct_->find_fp8_weight(LwM(i, "ple.value_proj"));
            auto& r = ple_recipe(T, ple_f8);
            std::vector<Binding> b = {
                {"h_in", &h_[cur_h], 0}, {"ple_emb", &ple_emb_, 0},
                w_.bind("ple.norm_key", LwM(i, "ple.norm_key")), w_.bind("ple.norm_query", LwM(i, "ple.norm_query")),
                w_.bind("ple.norm_conv", LwM(i, "ple.norm_conv")), w_.bind("ple.conv_w", LwM(i, "ple.conv_w")),
                {"ple_state_in", &ple_conv_[state_side_], 0}, {"h_out", &h_[1 - cur_h], 0},
                {"ple_state_out", &ple_conv_[next_side], 0},
            };
            push_lin(b, "ple.key_proj", LwM(i, "ple.key_proj"));
            push_lin(b, "ple.value_proj", LwM(i, "ple.value_proj"));
            enqueue(r, b);
            syn_pending = true;
            cur_h = 1 - cur_h;
            if (pf_prof) { sync_syn(); ms_ple += now_ms(tp); }
            if (dump_) {
                const uint64_t bytes = uint64_t(T) * cfg_.hc_hidden() * 2;
                ple_dump_out_.resize(bytes / 2);
                stream_.download(h_[cur_h], 0, staging_, 0, bytes);
                stream_.synchronize();
                syn_pending = false;
                std::memcpy(ple_dump_out_.data(), staging_.data(), bytes);
            }
        }

        const bool use_fp8_ahc = false;
        auto push_hc = [&](std::vector<Binding>& b, const char* dst_p, const char* src_p) {
            b.push_back(w_.bind(std::string(dst_p) + "norm", LwM(i, (std::string(src_p) + "norm").c_str())));
            if (use_fp8_ahc) {
                const auto* fd = direct_->find_fp8_weight(LwM(i, (std::string(src_p) + "down").c_str()));
                const auto* fu = direct_->find_fp8_weight(LwM(i, (std::string(src_p) + "up").c_str()));
                b.push_back({std::string(dst_p) + "down",      &direct_->fp8_w_q_buf(),         fd->q_off});
                b.push_back({std::string(dst_p) + "down.sint", &direct_->fp8_w_sint_buf(),      fd->sint_off});
                b.push_back({std::string(dst_p) + "up",        &direct_->fp8_w_q_buf(),         fu->q_off});
                b.push_back({std::string(dst_p) + "up.sbf",    &direct_->fp8_w_snat_bf16_buf(), fu->snat_bf16_off});
            } else {
                b.push_back(w_.bind(std::string(dst_p) + "down", LwM(i, (std::string(src_p) + "down").c_str())));
                b.push_back(w_.bind(std::string(dst_p) + "up",   LwM(i, (std::string(src_p) + "up").c_str())));
            }
            b.push_back(w_.bind(std::string(dst_p) + "inj",  LwM(i, (std::string(src_p) + "inj").c_str())));
        };

        const bool next_ahc = (T == pf_T) && (i + 1u < cfg_.layers) &&
                              !(cfg_.ple.enabled && ple_.loaded() && (i + 1u == cfg_.ple.layer_idx));
        if (!cfg_.is_qsa[i]) {
            const uint32_t gi = uint32_t(gdn_idx_[i]);
            const bool use_sram_gdn = direct_enabled_ && direct_->pf_gdn_ready() && fp8_syn &&
                                      (T >= 1024u) && ((T % 1024u) == 0u);
            if (use_sram_gdn) {
                const bool da_i = use_direct_ahc && ahc_hn_ready;
                if (da_i) {
                    sync_syn();
                    direct_->prefill_ahc(i, T, h_[cur_h].address(), inj_scr_.address(), true, true);
                    if (pf_prof) { const double ma = direct_->pf_last_ahc_ms(); ms_ahc += ma; ms_gdn += ma; ms_gdn_pre += ma; }
                }
                const auto tg_pre = std::chrono::steady_clock::now();
                auto& r_pre = gdn_pre_recipe(T, fp8_syn, ahc_hn_ready, da_i);
                std::vector<Binding> bp = {
                    {"h_in", &h_[cur_h], 0}, {"inj_out", &inj_scr_, 0},
                    {"x_in",   &direct_->prefill_small_buf(), direct_->prefill_x_in_off()},
                    {"x_f8",   &direct_->prefill_small_buf(), direct_->prefill_x_f8_off()},
                    {"x_sc64", &direct_->prefill_small_buf(), direct_->prefill_x_sc_off()},
                    w_.bind("gdn.ba", LwM(i, "gdn.ba")), w_.bind("gdn.conv", LwM(i, "gdn.conv")),
                    w_.bind("gdn.neg_a", LwM(i, "gdn.neg_a")), w_.bind("gdn.dt_bias", LwM(i, "gdn.dt_bias")),
                    {"conv_in", &gdn_conv_[state_side_][gi], 0}, {"conv_out", &gdn_conv_[next_side][gi], 0},
                    {"u_out",       &direct_->prefill_gdn_uwqk_buf(), Qwen4MoeDirect::kPfgOffU},
                    {"w_out",       &direct_->prefill_gdn_uwqk_buf(), Qwen4MoeDirect::kPfgOffW},
                    {"qd_out",      &direct_->prefill_gdn_uwqk_buf(), Qwen4MoeDirect::kPfgOffQd},
                    {"kd_out",      &direct_->prefill_gdn_uwqk_buf(), Qwen4MoeDirect::kPfgOffKd},
                    {"z_out",       &direct_->prefill_gdn_oz_buf(),   Qwen4MoeDirect::kPfgOffZ},
                    {"x_sc_out",    &direct_->prefill_gdn_oz_buf(),   Qwen4MoeDirect::kPfgOffXSc},
                    {"p_intra_out", &direct_->prefill_gdn_pg_buf(),   Qwen4MoeDirect::kPfgOffPIntra},
                    {"gl_out",      &direct_->prefill_gdn_pg_buf(),   Qwen4MoeDirect::kPfgOffGl},
                };
                if (!da_i && ahc_hn_ready) {
                    bp.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
                    bp.push_back({"ahc_f8_in", &direct_->prefill_ahc_f8_buf(), 0});
                    bp.push_back({"ahc_sc_in", &direct_->prefill_ahc_sc_buf(), 0});
                }
                if (fp8_syn) {
                    const auto* fw = direct_->find_fp8_weight(LwM(i, "gdn.qkvz"));
                    const uint64_t Cg = cfg_.gdn_conv_channels(), Hg = cfg_.hidden;
                    bp.push_back({"gdn.qkv",     &direct_->fp8_w_q_buf(),         fw->q_off});
                    bp.push_back({"gdn.qkv.s",   &direct_->fp8_w_snat_buf(),      fw->snat_off});
                    bp.push_back({"gdn.qkv.sbf", &direct_->fp8_w_snat_bf16_buf(), fw->snat_bf16_off});
                    bp.push_back({"gdn.z",       &direct_->fp8_w_q_buf(),         fw->q_off + Cg * Hg});
                    bp.push_back({"gdn.z.s",     &direct_->fp8_w_snat_buf(),      fw->snat_off + Cg * 4ull});
                    bp.push_back({"gdn.z.sbf",   &direct_->fp8_w_snat_bf16_buf(), fw->snat_bf16_off + Cg * 2ull});
                } else {
                    push_lin(bp, "gdn.qkvz", LwM(i, "gdn.qkvz"));
                }
                if (!da_i) push_hc(bp, "ahc.", "ahc.");
                for (const auto& [ck, cb] : chunk_consts_) bp.push_back({ck, &cb, 0});
                enqueue(r_pre, bp);
                syn_pending = true;
                sync_syn();
                if (pf_prof) { const double mp = now_ms(tg_pre); ms_gdn += mp; ms_gdn_pre += mp; }

                if (ple_thr.joinable() && (i + 1u == cfg_.ple.layer_idx)) {
                    // ple_thr has already finished during embed + L0 gdn_pre (~2.7 ms -> 0 ms join!),
                    // and ple_stream_.upload (~1.4 ms) completes during L0 gdn_loop + L0 gdn_post (~1.9 ms -> 0 ms PDMA stall in L0 moe!)
                    ple_thr.join();
                    ple_stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
                    ple_upload_pending = true;
                }

                const auto tg_lp = std::chrono::steady_clock::now();
                direct_->prefill_gdn_state_loop(T / 64u, gdn_ssm_[ssm_side_][gi].address(),
                                                gdn_ssm_[next_ssm][gi].address());
                if (pf_prof) { const double ml = now_ms(tg_lp); ms_gdn += ml; ms_gdn_loop += ml; }

                const auto tg_po = std::chrono::steady_clock::now();
                auto& r_post = gdn_post_recipe(T, fp8_syn);
                std::vector<Binding> bpo = {
                    {"h_in", &h_[cur_h], 0}, {"h_out", &h_[1 - cur_h], 0},
                    {"out_c", &direct_->prefill_gdn_oz_buf(), Qwen4MoeDirect::kPfgOffOutC},
                    {"z_in",  &direct_->prefill_gdn_oz_buf(), Qwen4MoeDirect::kPfgOffZ},
                    {"x_sc_in", &direct_->prefill_gdn_oz_buf(), Qwen4MoeDirect::kPfgOffXSc},
                    {"inj_in", &inj_scr_, 0},
                    w_.bind("gdn.norm", LwM(i, "gdn.norm")),
                    w_.bind("mhc.norm", LwM(i, "mhc.norm")),
                    {"hn_out", &direct_->prefill_hn_buf(), 0},
                    {"hn_f8_out", &direct_->prefill_small_buf(), direct_->prefill_x_f8_off()},
                    {"hn_sc_out", &direct_->prefill_small_buf(), direct_->prefill_x_sc_off()},
                };
                if (fp8_syn) {
                    const auto* fwz = direct_->find_fp8_weight(LwM(i, "gdn.qkvz"));
                    const uint64_t Cg = cfg_.gdn_conv_channels();
                    bpo.push_back({"gdn.z.sbf", &direct_->fp8_w_snat_bf16_buf(), fwz->snat_bf16_off + Cg * 2ull});
                }
                push_lin(bpo, "gdn.out", LwM(i, "gdn.out"));
                enqueue(r_post, bpo);
                syn_pending = true;
                cur_h = 1 - cur_h;
                sync_syn();
                if (pf_prof) { const double mpo = now_ms(tg_po); ms_gdn += mpo; ms_gdn_post += mpo; }
            } else {
                auto& r = gdn_layer_recipe(T, fp8_syn, ahc_hn_ready);
                std::vector<Binding> b = {
                    {"h_in", &h_[cur_h], 0}, {"h_out", &h_[1 - cur_h], 0},
                    w_.bind("gdn.ba", LwM(i, "gdn.ba")), w_.bind("gdn.conv", LwM(i, "gdn.conv")),
                    w_.bind("gdn.neg_a", LwM(i, "gdn.neg_a")), w_.bind("gdn.dt_bias", LwM(i, "gdn.dt_bias")),
                    w_.bind("gdn.norm", LwM(i, "gdn.norm")),
                    {"conv_in", &gdn_conv_[state_side_][gi], 0}, {"conv_out", &gdn_conv_[next_side][gi], 0},
                    {"ssm_in",  &gdn_ssm_[ssm_side_][gi], 0},    {"ssm_out",  &gdn_ssm_[next_ssm][gi], 0},
                    w_.bind("mhc.norm", LwM(i, "mhc.norm")),
                    {"hn_out", &direct_->prefill_hn_buf(), 0},
                };
                if (T >= 48u) {
                    b.push_back({"hn_f8_out", &direct_->prefill_small_buf(), direct_->prefill_x_f8_off()});
                    b.push_back({"hn_sc_out", &direct_->prefill_small_buf(), direct_->prefill_x_sc_off()});
                }
                if (ahc_hn_ready) {
                    b.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
                    b.push_back({"ahc_f8_in", &direct_->prefill_ahc_f8_buf(), 0});
                    b.push_back({"ahc_sc_in", &direct_->prefill_ahc_sc_buf(), 0});
                }
                push_lin(b, "gdn.qkvz", LwM(i, "gdn.qkvz"));
                push_lin(b, "gdn.out",  LwM(i, "gdn.out"));
                push_hc(b, "ahc.", "ahc.");
                for (const auto& [ck, cb] : chunk_consts_) b.push_back({ck, &cb, 0});
                const auto tg = std::chrono::steady_clock::now();
                enqueue(r, b);
                syn_pending = true;
                cur_h = 1 - cur_h;
                sync_syn();
                if (pf_prof) ms_gdn += now_ms(tg);
            }
            if (ple_thr.joinable() && (i + 1u == cfg_.ple.layer_idx)) {
                ple_thr.join();
                ple_stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
                ple_upload_pending = true;
            }
            direct_->prefill_moe_layer(i, pf_T, T, h_[cur_h].address(), h_[1 - cur_h].address(), true, next_ahc, T >= 48u);
            if (pf_prof) { ms_moe_a1 += direct_->pf_last_a1_ms(); ms_moe_host += direct_->pf_last_host_ms(); ms_moe_ch += direct_->pf_last_chain_ms(); }
            cur_h = 1 - cur_h;
            ahc_hn_ready = next_ahc;
        } else {
            const uint32_t qi = uint32_t(qsa_idx_[i]);
            {
                const bool da_i = use_direct_ahc && ahc_hn_ready;
                if (da_i) {
                    sync_syn();
                    direct_->prefill_ahc(i, T, h_[cur_h].address(), inj_scr_.address(), true, false);
                    if (pf_prof) { const double ma = direct_->pf_last_ahc_ms(); ms_ahc += ma; ms_qpre += ma; }
                }
                const auto tqp = std::chrono::steady_clock::now();
                auto& rpre = qsa_pre_recipe(T, fp8_syn, ahc_hn_ready, dense_qsa && (pos_ & 3u) == 0u, da_i);
                std::vector<Binding> b = {
                    {"h_in", &h_[cur_h], 0}, {"inj_out", &inj_scr_, 0},
                    {"x_f8",   &direct_->prefill_small_buf(), direct_->prefill_x_f8_off()},
                    {"x_sc64", &direct_->prefill_small_buf(), direct_->prefill_x_sc_off()},
                    w_.bind("attn.q_norm", LwM(i, "attn.q_norm")), w_.bind("attn.k_norm", LwM(i, "attn.k_norm")),
                    w_.bind("attn.idx_qn", LwM(i, "attn.idx_qn")), w_.bind("attn.idx_kn", LwM(i, "attn.idx_kn")),
                    {"cos", &cos_buf_, 0}, {"sin", &sin_buf_, 0}, {"rows", &rows_, 0}, {"pos0", &pos0_buf_, 0},
                    {"idx_tail_k_in", &idx_tail_k_[state_side_][qi], 0}, {"idx_tail_cs_in", &idx_tail_cs_[state_side_][qi], 0},
                    {"q_out", &q_buf_, 0}, {"gate_out", &gate_buf_, 0},
                    {"k_cache", &k_cache_[qi], 0}, {"v_cache", &v_cache_[qi], 0},
                    {"idx_q_out", &idx_q_buf_, 0}, {"idx_blk_k", &idx_blk_k_[qi], 0},
                    {"idx_tail_k_out", &idx_tail_k_[next_side][qi], 0}, {"idx_tail_cs_out", &idx_tail_cs_[next_side][qi], 0},
                };
                if (!da_i && ahc_hn_ready) {
                    b.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
                    b.push_back({"ahc_f8_in", &direct_->prefill_ahc_f8_buf(), 0});
                    b.push_back({"ahc_sc_in", &direct_->prefill_ahc_sc_buf(), 0});
                }
                push_lin(b, "attn.qkv_idx", LwM(i, "attn.qkv_idx"));
                if (!da_i) push_hc(b, "ahc.", "ahc.");
                enqueue(rpre, b);
                syn_pending = true;
                if (pf_prof) { sync_syn(); ms_qpre += now_ms(tqp); }
            }
            {
                const auto tqo = std::chrono::steady_clock::now();
                static const uint32_t env_msel_r = []() {
                    const char* e = std::getenv("G2E_Q4M_QSA_MSEL");
                    const uint32_t v = (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 640u;
                    return (v >= 512u && (v & 63u) == 0u) ? v : 640u;
                }();
                static const uint32_t env_qt_r = []() {
                    const char* e = std::getenv("G2E_Q4M_QSA_QTILE");
                    const uint32_t v = (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 256u;
                    return (v == 128u || v == 256u) ? v : 256u;
                }();
                const bool use_ext_sel = !dense_qsa && direct_enabled_ && direct_->pf_qsa_ready() &&
                                         (NB >= 4096u) && (NB <= 262144u) && ((NB % 4096u) == 0u) &&
                                         ((Sb & 255u) == 0u) && (Sb > 4096u) && ((T % 128u) == 0u) &&
                                         !(pos_ == 0 && (T == 4096u || T == 8192u) && Sb == T);
                const uint32_t qt_r = ((T % env_qt_r) == 0u) ? env_qt_r : 128u;
                const bool use_ext_gather = use_ext_sel && direct_->pf_qsa_gather_fits(T, qt_r, env_msel_r);
                if (use_ext_sel) {
                    sync_syn();
                    direct_->prefill_qsa_tile_select(T, qt_r, NB, env_msel_r,
                                                     idx_q_buf_.address(), idx_blk_k_[qi].address(), pos0_buf_.address(),
                                                     want_logits || argmax_out != nullptr,
                                                     use_ext_gather ? cap_ : 0u,
                                                     use_ext_gather ? k_cache_[qi].address() : 0ull,
                                                     use_ext_gather ? v_cache_[qi].address() : 0ull);
                    if (pf_prof) { ms_qidx += direct_->pf_last_qsa_idx_ms(); ms_qsel += direct_->pf_last_qsa_sel_ms(); }
                }
                Recipe& rpost = dense_qsa ? qsa_post_dense_recipe(T, Sb, fp8_syn, causal_zero)
                                          : qsa_post_sparse_prefill_recipe(T, NB, Sb, fp8_syn, pos_ == 0, use_ext_sel);
                if (pf_prof) rpost_ws_bytes = std::max(rpost_ws_bytes, rpost.workspace_bytes());
                const uint64_t head_stride = uint64_t(cap_) * cfg_.head_dim * 2;
                std::vector<Binding> b = {
                    {"h_in", &h_[cur_h], 0}, {"h_out", &h_[1 - cur_h], 0},
                    {"q_in", &q_buf_, 0}, {"gate_in", &gate_buf_, 0}, {"inj_in", &inj_scr_, 0},
                    {"idx_q_in", &idx_q_buf_, 0}, {"idx_blk_k", &idx_blk_k_[qi], 0},
                    {"k_cache", &k_cache_[qi], 0}, {"v_cache", &v_cache_[qi], 0},
                    {"kc0", &k_cache_[qi], 0}, {"kc1", &k_cache_[qi], head_stride},
                    {"vc0", &v_cache_[qi], 0}, {"vc1", &v_cache_[qi], head_stride},
                    {"mask", &mask_buf_, 0}, {"pos0", &pos0_buf_, 0},
                    w_.bind("mhc.norm", LwM(i, "mhc.norm")),
                    {"hn_out", &direct_->prefill_hn_buf(), 0},
                };
                if (use_ext_sel) {
                    b.push_back({"sel_blks_in", &direct_->prefill_qsa_sel_buf(), 0});
                    if (use_ext_gather) {
                        const uint64_t kv_st = direct_->pf_qsa_kv_stride(T, qt_r, env_msel_r);
                        const DeviceBuffer& kvb = direct_->prefill_qsa_kv_buf();
                        b.push_back({"ku0_in", &kvb, 0ull * kv_st});
                        b.push_back({"ku1_in", &kvb, 1ull * kv_st});
                        b.push_back({"vu0_in", &kvb, 2ull * kv_st});
                        b.push_back({"vu1_in", &kvb, 3ull * kv_st});
                    }
                }
                if (T >= 48u) {
                    b.push_back({"hn_f8_out", &direct_->prefill_small_buf(), direct_->prefill_x_f8_off()});
                    b.push_back({"hn_sc_out", &direct_->prefill_small_buf(), direct_->prefill_x_sc_off()});
                }
                push_lin(b, "attn.o", LwM(i, "attn.o"));
                enqueue(rpost, b);
                syn_pending = true;
                cur_h = 1 - cur_h;
                sync_syn();
                if (pf_prof) ms_qpost += now_ms(tqo);
                if (ple_thr.joinable() && (i + 1u == cfg_.ple.layer_idx)) {
                ple_thr.join();
                ple_stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
                ple_upload_pending = true;
            }
            direct_->prefill_moe_layer(i, pf_T, T, h_[cur_h].address(), h_[1 - cur_h].address(), true, next_ahc, T >= 48u);
                if (pf_prof) { ms_moe_a1 += direct_->pf_last_a1_ms(); ms_moe_host += direct_->pf_last_host_ms(); ms_moe_ch += direct_->pf_last_chain_ms(); }
                cur_h = 1 - cur_h;
                ahc_hn_ready = next_ahc;
            }
        }

        if (capture_df2 && dflash2_ && i < tap_idx_.size() && tap_idx_[i] >= 0) {
            auto& rm = hc_mean_recipe(T, int32_t(tap_idx_[i]));
            enqueue(rm, {{"h_in", &h_[cur_h], 0}, {"taps_out", &taps_buf_, 0}});
            syn_pending = true;
        }
        if (dump_) {
            const uint64_t bytes = uint64_t(T) * cfg_.hc_hidden() * 2;
            std::vector<uint16_t> d(bytes / 2);
            stream_.download(h_[cur_h], 0, staging_, 0, bytes);
            stream_.synchronize();
            syn_pending = false;
            std::memcpy(d.data(), staging_.data(), bytes);
            dump_out_.push_back(std::move(d));
        }
    }

    const uint32_t chunk_pos0 = pos_;
    state_side_ = next_side;
    ssm_side_   = next_ssm;
    pos_ += T;

    // 3. Final hyper_connection_mixer + lm_head (if requested)
    {
        const auto th = std::chrono::steady_clock::now();
        if (want_logits || argmax_out) {
            const bool am_only = (argmax_out != nullptr && !want_logits);
            auto& rh = head_recipe(T, am_only);
            enqueue(rh, {
                {"h_in", &h_[cur_h], 0},
                w_.bind("final_hc.norm", "final_hc.norm"),
                w_.bind("final_hc.down", "final_hc.down"),
                w_.bind("final_hc.up",   "final_hc.up"),
                w_.bind("lm_head",       "lm_head"),
                {"logits_out", &logits_buf_, 0},
                {"argmax_out", &argmax_buf_, 0},
            });
            if (am_only) {
                stream_.download(argmax_buf_, 0, staging_, 0, 4);
                stream_.synchronize();
                *argmax_out = *staging_.as<int32_t>();
            } else {
                const uint64_t bytes = uint64_t(cfg_.vocab) * 4;
                logits->resize(cfg_.vocab);
                stream_.download(logits_buf_, 0, staging_, 0, bytes);
                stream_.synchronize();
                std::memcpy(logits->data(), staging_.data(), bytes);
                if (argmax_out) *argmax_out = int32_t(std::max_element(logits->begin(), logits->end()) - logits->begin());
            }
        } else {
            stream_.synchronize();
        }
        if (pf_prof) ms_head = now_ms(th);
    }
    synapse_dirty_ = false;

    // 4. Feed Native 1L MTP KV-only cache only when MTP is active (saves ~9.4 ms/8K chunk in DFlash2 mode!)
    if (feed_mtp && mtp_active_ && cfg_.has_mtp && direct_->mtp_ready()) {
        const auto tm = std::chrono::steady_clock::now();
        if (chunk_pos0 > 0 && mtp_pos_ == chunk_pos0 - 1) {
            const int32_t t1[1] = {tokens[0]};
            const int32_t mp = int32_t(chunk_pos0 - 1) + int32_t(mrope_delta_);
            const std::array<int32_t, 3> mp3[1] = {{mp, mp, mp}};
            direct_->mtp_ingest_kv_only(t1, mtp_last_hc_.address(), chunk_pos0 - 1, mp3);
        }
        if (T > 1) {
            direct_->mtp_ingest_kv_only(tokens.subspan(1, T - 1), h_[cur_h].address(), chunk_pos0, pos3d.subspan(0, T - 1));
        }
        const uint64_t hc_bytes = uint64_t(cfg_.hc_hidden()) * 2;
        stream_.copy(h_[cur_h], uint64_t(T - 1) * hc_bytes, mtp_last_hc_, 0, hc_bytes);
        stream_.synchronize();
        if (pf_prof) ms_mtp = now_ms(tm);
    }

    // 5. Feed DFlash2 context ring
    if (dflash2_active() && taps_buf_.address() != 0) {
        const auto td2 = std::chrono::steady_clock::now();
        if (capture_df2) dflash2_->ingest_context(taps_buf_.address(), T, chunk_pos0);
        else             dflash2_->set_ctx_pos(active_slot_, chunk_pos0 + T);
        if (pf_prof) ms_df2 = now_ms(td2);
    }

    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (pf_prof) {
        const auto di = dev_.info();
        std::fprintf(stderr,
            "[pf_chunk pos=%u T=%u %s NB=%u Sb=%u] total=%.1f ms (%.0f tok/s) | "
            "setup=%.1f emb=%.1f ple=%.1f ahc=%.1f | gdn30=%.1f(pre=%.1f,lp=%.1f,po=%.1f) qpre10=%.1f qidx10=%.1f(sel=%.1f) qpost10=%.1f(ws=%.0fM,free=%.1fG) | "
            "moe40: a1=%.1f host+a2+up=%.1f chain=%.1f (tot=%.1f) | head=%.1f mtp=%.1f df2=%.1f\n",
            chunk_pos0, T, dense_qsa ? "DENSE" : "SPARSE", NB, Sb, last_ms_, double(T) * 1000.0 / last_ms_,
            ms_setup, ms_embed, ms_ple, ms_ahc, ms_gdn, ms_gdn_pre, ms_gdn_loop, ms_gdn_post, ms_qpre, ms_qidx, ms_qsel, ms_qpost,
            double(rpost_ws_bytes) / double(1u << 20), double(di.free_bytes) / double(1ull << 30),
            ms_moe_a1, ms_moe_host, ms_moe_ch, ms_moe_a1 + ms_moe_host + ms_moe_ch,
            ms_head, ms_mtp, ms_df2);
    }
}

void Qwen4Moe::run_tail_direct(std::span<const int32_t> tokens, bool want_logits,
                               std::vector<float>* logits, int32_t* argmax_out) {
    if (tokens.empty()) return;
    if (synapse_dirty_) { stream_.synchronize(); synapse_dirty_ = false; }
    size_t done = 0;
    const bool has_v8  = direct_->verify_ready(8);
    const bool has_v16 = direct_->verify_ready(16) && (!has_v8 || direct_->verify_plan_cached(16));
    const bool has_v4  = direct_->verify_ready(4);
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        uint32_t V = 0;
        if (rem >= 9 && has_v16 && pos_ + 16u <= max_ctx_)     V = 16;
        else if (rem >= 5 && has_v8 && pos_ + 8u <= max_ctx_)  V = 8;
        else if (rem >= 2 && has_v4 && pos_ + 4u <= max_ctx_)  V = 4;

        if (V > 0) {
            const uint32_t acc = uint32_t(std::min<size_t>(rem, V));
            const bool last = (done + acc == tokens.size());
            const uint32_t p0 = pos_;
            std::vector<int32_t> blk(V), par(V), path(acc);
            std::vector<std::array<int32_t, 3>> pos3d(V);
            for (uint32_t k = 0; k < V; ++k) {
                blk[k] = (k < acc) ? tokens[done + k] : tokens[done + acc - 1];
                par[k] = int32_t(k) - 1;
                const int32_t p = int32_t(int64_t(p0 + k) + mrope_delta_);
                pos3d[k] = {p, p, p};
            }
            for (uint32_t k = 0; k < acc; ++k) path[k] = int32_t(k);

            std::vector<float> vflat;
            std::vector<int32_t> vam;
            const bool need_lg = last && want_logits && (logits != nullptr);
            const bool need_am = last && (argmax_out != nullptr) && !need_lg;
            direct_->verify_block(V, blk, pos3d, par, need_lg, need_lg ? &vflat : nullptr,
                                  need_am ? &vam : nullptr, false, acc);
            if (need_lg) {
                const float* row = vflat.data() + uint64_t(acc - 1u) * cfg_.vocab;
                logits->assign(row, row + cfg_.vocab);
                if (argmax_out) *argmax_out = int32_t(std::max_element(logits->begin(), logits->end()) - logits->begin());
            } else if (need_am) {
                *argmax_out = vam[acc - 1u];
            }
            direct_->commit_verify(acc, path, tokens.subspan(done, acc));

            // Keep MTP KV in exact lockstep across verify tail (only when MTP is active)!
            if (mtp_active_ && cfg_.has_mtp && direct_->mtp_ready()) {
                if (p0 > 0 && mtp_pos_ == p0 - 1) {
                    const int32_t t1[1] = {tokens[done]};
                    const int32_t mp = int32_t(p0 - 1) + int32_t(mrope_delta_);
                    const std::array<int32_t, 3> mp3[1] = {{mp, mp, mp}};
                    direct_->mtp_ingest_kv_only(t1, mtp_last_hc_.address(), p0 - 1, mp3);
                }
                if (acc > 1) {
                    direct_->mtp_ingest_kv_only(tokens.subspan(done + 1, acc - 1), direct_->verify_hc_last_addr(), p0,
                                                std::span<const std::array<int32_t, 3>>(pos3d).subspan(0, acc - 1));
                }
                const uint64_t hc_bytes = uint64_t(cfg_.hc_hidden()) * 2;
                std::vector<uint8_t> tmp(hc_bytes);
                direct_->runtime()->pdma_d2h_sync(direct_->verify_hc_last_addr() + uint64_t(acc - 1) * hc_bytes, tmp.data(), hc_bytes);
                direct_->runtime()->pdma_h2d_sync(tmp.data(), mtp_last_hc_.address(), hc_bytes);
            }
            done += acc;
        } else {
            const bool last = (done + 1 == tokens.size());
            const int32_t p = int32_t(int64_t(pos_) + mrope_delta_);
            direct_->step(tokens[done], {p, p, p}, last && want_logits,
                          (last && want_logits) ? logits : nullptr,
                          last ? argmax_out : nullptr);
            done += 1;
        }
    }
}

std::vector<float> Qwen4Moe::forward(std::span<const int32_t> tokens, bool want_logits, bool capture_df2) {
    std::vector<float> out;
    if (tokens.empty()) return out;
    if (uint64_t(pos_) + tokens.size() > max_ctx_) throw std::runtime_error("qwen4_moe: context length exceeded max_context");
    if (uint64_t(pos_) + tokens.size() > cap_) set_capacity(round_capacity(uint32_t(pos_ + tokens.size())));
    const uint32_t dpf_max = (direct_enabled_ && direct_ && direct_->prefill_ready()) ? direct_->prefill_max_t() : 0u;
    size_t done = 0;
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        if (rem < 128u && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            run_tail_direct(tokens.subspan(done), want_logits, want_logits ? &out : nullptr, nullptr);
            break;
        }
        uint32_t T = 1;
        for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u}) {
            if (c <= dpf_max && rem >= c) { T = c; break; }
        }
        if (T == 1) T = uint32_t(std::min<size_t>(rem, 128u));
        std::vector<std::array<int32_t, 3>> pos3d(T);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t p = int32_t(int64_t(pos_ + t) + mrope_delta_);
            pos3d[t] = {p, p, p};
        }
        const bool last = (done + T == tokens.size());
        const bool need_df2 = capture_df2 && (!dflash2_ || dflash2_->vc_enabled() || (rem - T) < dflash2_->config().sliding_window);
        run_chunk(tokens.subspan(done, T), pos3d, last && want_logits, last && want_logits ? &out : nullptr, nullptr,
                  {}, 0, need_df2, true);
        done += T;
    }
    return out;
}

int32_t Qwen4Moe::forward_argmax(std::span<const int32_t> tokens) {
    if (tokens.empty()) return 0;
    if (uint64_t(pos_) + tokens.size() > max_ctx_) throw std::runtime_error("qwen4_moe: context length exceeded max_context");
    if (uint64_t(pos_) + tokens.size() > cap_) set_capacity(round_capacity(uint32_t(pos_ + tokens.size())));
    int32_t ans = 0;
    const uint32_t dpf_max = (direct_enabled_ && direct_ && direct_->prefill_ready()) ? direct_->prefill_max_t() : 0u;
    size_t done = 0;
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        if (rem < 128u && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            run_tail_direct(tokens.subspan(done), false, nullptr, &ans);
            break;
        }
        uint32_t T = 1;
        for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u}) {
            if (c <= dpf_max && rem >= c) { T = c; break; }
        }
        if (T == 1) T = uint32_t(std::min<size_t>(rem, 128u));
        std::vector<std::array<int32_t, 3>> pos3d(T);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t p = int32_t(int64_t(pos_ + t) + mrope_delta_);
            pos3d[t] = {p, p, p};
        }
        const bool last = (done + T == tokens.size());
        const bool need_df2 = !dflash2_ || dflash2_->vc_enabled() || (rem - T) < dflash2_->config().sliding_window;
        run_chunk(tokens.subspan(done, T), pos3d, false, nullptr, last ? &ans : nullptr, {}, 0, need_df2, true);
        done += T;
    }
    return ans;
}

std::vector<float> Qwen4Moe::prefill_images(std::span<const int32_t> tokens, std::span<const ImageSpan> images,
                                            bool want_logits) {
    if (images.empty()) return forward(tokens, want_logits);
    const uint32_t N = uint32_t(tokens.size());
    if (uint64_t(pos_) + N > max_ctx_) throw std::runtime_error("qwen4_moe: context length exceeded max_context");
    if (uint64_t(pos_) + N > cap_) set_capacity(round_capacity(pos_ + N));
    std::vector<std::array<int32_t, 3>> all_pos(N);
    int32_t cur = int32_t(int64_t(pos_) + mrope_delta_);
    int32_t max_p = cur - 1;
    size_t ii = 0;
    for (uint32_t tok = 0; tok < N;) {
        if (ii < images.size() && tok == images[ii].start) {
            const auto& im = images[ii++];
            for (uint32_t r = 0; r < im.grid_h; ++r)
                for (uint32_t c = 0; c < im.grid_w; ++c) {
                    const std::array<int32_t, 3> p3 = {cur, cur + int32_t(r), cur + int32_t(c)};
                    all_pos[tok++] = p3;
                    max_p = std::max({max_p, p3[0], p3[1], p3[2]});
                }
            cur += int32_t(std::max(im.grid_h, im.grid_w));
        } else {
            all_pos[tok++] = {cur, cur, cur};
            max_p = std::max(max_p, cur);
            ++cur;
        }
    }
    const uint32_t start_pos = pos_;
    uint32_t last_img_end = 0;
    for (const auto& im : images) last_img_end = std::max(last_img_end, im.start + im.tokens());
    const int64_t final_mrope_delta = int64_t(max_p + 1) - int64_t(start_pos + N);
    std::vector<float> out;
    const uint32_t dpf_max = (direct_enabled_ && direct_ && direct_->prefill_ready()) ? direct_->prefill_max_t() : 0u;
    size_t done = 0;
    while (done < N) {
        const size_t rem = N - done;
        if (done >= last_img_end && rem < 128u && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            mrope_delta_ = final_mrope_delta;
            run_tail_direct(tokens.subspan(done), want_logits, want_logits ? &out : nullptr, nullptr);
            break;
        }
        uint32_t T = 0;
        for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u}) {
            if (c <= dpf_max && rem >= c) { T = c; break; }
        }
        if (T == 0) T = uint32_t(std::min<size_t>(rem, 128u));
        const bool last = (done + T == N);
        const bool need_df2 = !dflash2_ || dflash2_->vc_enabled() || (rem - T) < dflash2_->config().sliding_window;
        run_chunk(tokens.subspan(done, T), std::span<const std::array<int32_t, 3>>(all_pos).subspan(done, T),
                  last && want_logits, last && want_logits ? &out : nullptr, nullptr, images, uint32_t(done), need_df2, true);
        done += T;
    }
    mrope_delta_ = final_mrope_delta;
    return out;
}

std::string Qwen4Moe::engine_summary() const {
    return "Qwen4Moe FP8 (" + std::to_string(cfg_.layers) + "L: " + std::to_string(n_gdn_) + " GDN-sigmoid + " +
           std::to_string(n_qsa_) + " QSA-2048, 256E top-8 FP8-b128, Host-RAM PLE FP8, decode=" +
           (direct_ ? direct_->summary() : "off") +
           (dflash2_ ? (", dflash2=" + dflash2_->summary()) : "") + ")";
}

}  // namespace g2e
