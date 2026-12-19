// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, MXFP4 experts) engine on Gaudi2.
#include "g2e/mistral5.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace g2e {

namespace {

void bind_output(GraphBuilder& g, const std::string& name, TensorId src) {
    const auto d = g.desc(src);
    const auto out = g.input(name, d.dtype, d.shape);
    g.op("identity", {src}, {out});
}

const char* ffn_tag(M5FfnKind ffn) {
    switch (ffn) {
        case M5FfnKind::None:  return "none";
        case M5FfnKind::Dense: return "dense";
        case M5FfnKind::MoE:   return "moe";
    }
    return "none";
}

bool env_flag(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return std::string(v) != "0";
}

}  // namespace

Mistral5Config Mistral5Config::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    if (j.value("model_type", "") != "mistral5")
        throw std::runtime_error("Mistral5Config: pack model_type is not 'mistral5'");
    const auto& c = j.at("config");
    Mistral5Config k;
    k.blocks = c.at("blocks").get<uint32_t>();
    k.hidden = c.at("hidden_size").get<uint32_t>();
    k.vocab = c.at("vocab_size").get<uint32_t>();
    k.num_residuals = c.value("num_residual_streams", 3u);
    k.max_forget = c.value("wide_residual_max_forget", 0.1f);
    k.rms_norm_eps = c.value("rms_norm_eps", 1e-5f);
    k.max_position_embeddings = c.value("max_position_embeddings", 1048576u);

    k.heads = c.value("num_attention_heads", 16u);
    k.kv_heads = c.value("num_key_value_heads", 1u);
    k.head_dim = c.value("head_dim", 256u);
    k.index_topk = c.value("index_topk", 2048u);
    k.index_heads = c.value("index_n_heads", 4u);
    k.index_head_dim = c.value("index_head_dim", 128u);
    k.indexer_norm_eps = c.value("indexer_norm_eps", 1e-6f);

    k.gdp_heads = c.value("gdp_heads", 24u);
    k.gdp_k_dim = c.value("gdp_k_dim", 128u);
    k.gdp_v_dim = c.value("gdp_v_dim", 64u);
    k.gdp_conv_kernel = c.value("gdp_conv_kernel", 4u);
    k.gdp_householder = c.value("gdp_num_householder", 3u);

    k.dense_inter = c.value("intermediate_size", 12288u);
    k.clamp_scale = c.value("clamped_relu2_scale", 16.0f);
    k.experts = c.value("num_experts", 512u);
    k.topk = c.value("num_experts_per_tok", 10u);
    k.moe_inter = c.value("moe_intermediate_size", 4096u);
    k.moe_latent = c.value("moe_latent_size", 768u);
    k.shared_inter = k.moe_inter * c.value("num_shared_experts", 1u);
    k.routed_scale = c.value("routed_scale", 3.16f);

    k.bos_token_id = c.value("bos_token_id", 1);
    k.eos_token_id = c.value("eos_token_id", 2);
    k.image_token_id = c.value("image_token_id", 10);
    k.think_start_id = c.value("think_start_id", 34);
    k.think_end_id = c.value("think_end_id", 35);
    k.has_mtp = c.value("has_mtp", false);
    k.mtp_depth = c.value("mtp_depth", 0u);

    const auto& lts = c.at("layer_types");
    const auto& fts = c.at("ffn_types");
    if (lts.size() != k.blocks || fts.size() != k.blocks)
        throw std::runtime_error("Mistral5Config: layer_types/ffn_types length mismatch");
    k.mixer_types.resize(k.blocks);
    k.ffn_types.resize(k.blocks);
    for (uint32_t i = 0; i < k.blocks; ++i) {
        const std::string lt = lts[i].get<std::string>();
        if (lt == "gdp") k.mixer_types[i] = M5MixerKind::GDP;
        else if (lt == "sparse_mqa") k.mixer_types[i] = M5MixerKind::SparseMQA;
        else throw std::runtime_error("Mistral5Config: unknown layer_type " + lt);

        const std::string ft = fts[i].get<std::string>();
        if (ft == "none") k.ffn_types[i] = M5FfnKind::None;
        else if (ft == "dense") k.ffn_types[i] = M5FfnKind::Dense;
        else if (ft == "moe") k.ffn_types[i] = M5FfnKind::MoE;
        else throw std::runtime_error("Mistral5Config: unknown ffn_type " + ft);
    }

    if (k.num_residuals != 3 || k.kv_heads != 1 || k.head_dim != 256 ||
        k.index_heads != 4 || k.index_head_dim != 128 ||
        k.gdp_heads != 24 || k.gdp_k_dim != 128 || k.gdp_v_dim != 64 || k.gdp_householder != 3 ||
        k.experts != 512 || k.topk != 10) {
        throw std::runtime_error("Mistral5Config: unsupported architecture parameters for Gaudi2 kernels");
    }
    return k;
}

Mistral5::Mistral5(const Device& device, const Stream& stream, const WeightPack& weights,
                   uint32_t max_context, uint32_t max_slots, uint32_t init_cap)
    : dev_(device),
      stream_(stream),
      sync_ev_(device),
      w_(weights),
      cfg_(Mistral5Config::from_pack(weights)),
      max_ctx_(std::max(max_context, 2048u)),
      max_slots_(std::max(max_slots, 1u)),
      tok_dev_(device, uint64_t(kMaxT) * sizeof(int32_t)),
      rows_dev_(device, uint64_t(kMaxT) * sizeof(int32_t)),
      pos0_dev_(device, sizeof(int32_t)),
      dummy_top_dev_(device, uint64_t(kMaxT) * sizeof(int32_t)),
      streams_{DeviceBuffer(device, uint64_t(kMaxT) * cfg_.streams_width() * 2),
               DeviceBuffer(device, uint64_t(kMaxT) * cfg_.streams_width() * 2)},
      x_sc_buf_(device, uint64_t(kMaxT) * cfg_.hidden * 2),
      x_sc_q_buf_(device, uint64_t(kMaxT) * cfg_.hidden),
      x_sc_s_buf_(device, uint64_t(kMaxT) * sizeof(float)),
      mqa_qkv_buf_(device, uint64_t(kMaxT) * (cfg_.heads * cfg_.head_dim + 2 * cfg_.kv_heads * cfg_.head_dim) * 2),
      mqa_ikw_buf_(device, uint64_t(kMaxT) * (cfg_.index_head_dim + cfg_.index_heads) * 2),
      mqa_iq_buf_(device, uint64_t(kMaxT) * cfg_.index_heads * cfg_.index_head_dim * 2),
      mtp_res_buf_(device, uint64_t(kMaxT) * cfg_.hidden * 2),
      mtp_h_buf_{DeviceBuffer(device, uint64_t(kMaxT) * cfg_.hidden * 2),
                 DeviceBuffer(device, uint64_t(kMaxT) * cfg_.hidden * 2)},
      h_final_dev_(device, uint64_t(kMaxT) * cfg_.hidden * 2),
      pf_lat_buf_(device, uint64_t(kMaxT) * cfg_.moe_latent * 2),
      pf_comb_buf_(device, uint64_t(kMaxT) * cfg_.moe_latent * 2),
      pf_idx_buf_(device, uint64_t(kMaxT) * cfg_.topk * sizeof(int32_t)),
      pf_rw_buf_(device, uint64_t(kMaxT) * cfg_.topk * sizeof(float)),
      logits_dev_(device, uint64_t(kMaxBatchT) * cfg_.vocab * sizeof(float)),
      argmax_dev_(device, uint64_t(kMaxBatchT) * sizeof(int32_t)),
      tok_host_(device, uint64_t(kMaxT) * sizeof(int32_t)),
      rows_host_(device, uint64_t(kMaxT) * sizeof(int32_t)),
      pos0_host_(device, sizeof(int32_t)),
      h_final_host_(device, uint64_t(kMaxT) * cfg_.hidden * 2),
      logits_host_(device, uint64_t(kMaxSpecT) * cfg_.vocab * sizeof(float)),
      argmax_host_(device, uint64_t(kMaxBatchT) * sizeof(int32_t)),
      dump_host_(device, uint64_t(kMaxT) * cfg_.streams_width() * 2) {
    gdp_idx_.assign(cfg_.blocks, -1);
    mqa_idx_.assign(cfg_.blocks, -1);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) gdp_idx_[b] = int(n_gdp_++);
        else mqa_idx_[b] = int(n_mqa_++);
    }

    fp8_dense_ = env_flag("G2E_M5_FP8", true);
    fp8_lm_ = env_flag("G2E_M5_FP8_LM", false);
    mtp_active_ = cfg_.has_mtp && w_.has("MTP.linear") && env_flag("G2E_M5_MTP", true);

    // Always quantize dense weights if G2E_M5_FP8=1, plus optionally FP8 lm_head for fast lossless MTP drafting!
    if (fp8_dense_ || fp8_lm_ || mtp_active_) {
        init_fp8_dense();
    }

    // Optional Direct Rolling-SRAM Exact BF16 MXFP4 Prefill MoE + Direct-SCAL T=1/T=4 FP8 Decode!
    if (cfg_.experts == Mistral5Direct::kExperts && cfg_.topk == Mistral5Direct::kTopK &&
        cfg_.moe_latent == Mistral5Direct::kLatent && cfg_.moe_inter == Mistral5Direct::kInter) {
        direct_ = std::make_unique<Mistral5Direct>(dev_, stream_, cfg_.clamp_scale, cfg_.rms_norm_eps);
        const bool want_direct_dec = !(std::getenv("G2E_M5_DIRECT_DECODE") &&
                                       std::string(std::getenv("G2E_M5_DIRECT_DECODE")) == "0");
        if (direct_->ready() && fp8_dense_ && want_direct_dec) {
            const uint64_t arena = w_.arena().address();
            auto WA = [&](const std::string& n) { return arena + w_.at(n).offset; };
            auto FL = [&](const std::string& n) {
                M5DirectFp8Lin l{};
                auto it = fp8_w_.find(n);
                if (it != fp8_w_.end()) {
                    l.q = it->second.q.address();
                    l.s_lin = it->second.s.address();
                    l.s_int = it->second.s_int.address();
                }
                return l;
            };
            M5DirectModelView mv{};
            mv.embed = WA("embed.weight");
            mv.ro_rl = WA("wide_readout.read_logit");
            mv.final_nw = WA("norm.weight");
            mv.lm_head_bf16 = WA("lm_head.weight");
            mv.lm_head_f8 = FL("lm_head.weight");
            mv.use_fp8_lm = fp8_lm_;
            mv.rms_eps = cfg_.rms_norm_eps;
            mv.idx_eps = cfg_.indexer_norm_eps;
            mv.max_forget = cfg_.max_forget;
            mv.clamp_scale = cfg_.clamp_scale;
            mv.routed_scale = cfg_.routed_scale;
            mv.blocks.resize(cfg_.blocks);
            for (uint32_t b = 0; b < cfg_.blocks; ++b) {
                const std::string p = "B" + std::to_string(b);
                auto& bv = mv.blocks[b];
                bv.is_gdp = (cfg_.mixer_types[b] == M5MixerKind::GDP);
                bv.ffn_kind = (cfg_.ffn_types[b] == M5FfnKind::None) ? 0
                            : (cfg_.ffn_types[b] == M5FfnKind::Dense ? 1 : 2);
                bv.mixer_idx = bv.is_gdp ? gdp_idx_[b] : mqa_idx_[b];
                bv.attn_rl = WA(p + ".attn.read_logit");
                bv.attn_wl = WA(p + ".attn.write_logit");
                bv.attn_rt = WA(p + ".attn.ret_logit");
                bv.attn_nw = WA(p + ".attn_norm.weight");
                if (bv.is_gdp) {
                    bv.gdp_wqkvg = FL(p + ".gdp.wqkvg");
                    bv.gdp_wo    = FL(p + ".gdp.wo");
                    bv.gdp_wdb   = WA(p + ".gdp.wdb");
                    bv.gdp_conv  = WA(p + ".gdp.conv");
                    bv.gdp_alog  = WA(p + ".gdp.a_log");
                    bv.gdp_dtb   = WA(p + ".gdp.dt_bias");
                    bv.gdp_onorm = WA(p + ".gdp.o_norm");
                } else {
                    bv.mqa_wqkv = FL(p + ".mqa.wqkv");
                    bv.mqa_wo   = FL(p + ".mqa.wo");
                    bv.idx_wkw  = WA(p + ".idx.wkw");
                    bv.idx_knw  = WA(p + ".idx.k_norm_w");
                    bv.idx_knb  = WA(p + ".idx.k_norm_b");
                    bv.idx_qnw  = WA(p + ".idx.q_norm_w");
                    bv.idx_qnb  = WA(p + ".idx.q_norm_b");
                    bv.idx_wq   = WA(p + ".idx.wq");
                }
                if (bv.ffn_kind != 0) {
                    bv.ffn_rl = WA(p + ".ffn.read_logit");
                    bv.ffn_wl = WA(p + ".ffn.write_logit");
                    bv.ffn_rt = WA(p + ".ffn.ret_logit");
                    bv.ffn_nw = WA(p + ".ffn_norm.weight");
                }
                if (bv.ffn_kind == 1) {
                    bv.ffn_w1 = FL(p + ".ffn.w1");
                    bv.ffn_w2 = FL(p + ".ffn.w2");
                } else if (bv.ffn_kind == 2) {
                    bv.sc_rl    = WA(p + ".sc.read_logit");
                    bv.sc_nw    = WA(p + ".sc_norm.weight");
                    bv.moe_gate = WA(p + ".moe.gate");
                    bv.moe_bias = WA(p + ".moe.bias");
                    bv.moe_norm = WA(p + ".moe.norm");
                    bv.moe_dn   = FL(p + ".moe.down");
                    bv.moe_up   = FL(p + ".moe.up");
                    bv.sh_w1    = FL(p + ".sh.w1");
                    bv.sh_w2    = FL(p + ".sh.w2");
                    bv.w1_wq    = WA(p + ".moe.w1.wq");
                    bv.w1_bs    = WA(p + ".moe.w1.bs");
                    bv.w2_wq    = WA(p + ".moe.w2.wq");
                    bv.w2_bs    = WA(p + ".moe.w2.bs");
                }
            }
            if (mtp_active_ && w_.has("MTP.linear")) {
                mv.mtp.enabled  = true;
                mv.mtp.norm_e   = WA("MTP.norm_e");
                mv.mtp.norm_h   = WA("MTP.norm_h");
                mv.mtp.norm     = WA("MTP.norm");
                mv.mtp.linear   = FL("MTP.linear");
                mv.mtp.attn_nw  = WA("MTP.L0.attn_norm.weight");
                mv.mtp.sc_nw    = WA("MTP.L0.sc_norm.weight");
                mv.mtp.ffn_nw   = WA("MTP.L0.ffn_norm.weight");
                mv.mtp.mqa_wqkv = FL("MTP.L0.mqa.wqkv");
                mv.mtp.mqa_wo   = FL("MTP.L0.mqa.wo");
                mv.mtp.idx_wkw  = WA("MTP.L0.idx.wkw");
                mv.mtp.idx_knw  = WA("MTP.L0.idx.k_norm_w");
                mv.mtp.idx_knb  = WA("MTP.L0.idx.k_norm_b");
                mv.mtp.idx_qnw  = WA("MTP.L0.idx.q_norm_w");
                mv.mtp.idx_qnb  = WA("MTP.L0.idx.q_norm_b");
                mv.mtp.idx_wq   = WA("MTP.L0.idx.wq");
                mv.mtp.moe_gate = WA("MTP.L0.moe.gate");
                mv.mtp.moe_bias = WA("MTP.L0.moe.bias");
                mv.mtp.moe_norm = WA("MTP.L0.moe.norm");
                mv.mtp.moe_dn   = FL("MTP.L0.moe.down");
                mv.mtp.moe_up   = FL("MTP.L0.moe.up");
                mv.mtp.sh_w1    = FL("MTP.L0.sh.w1");
                mv.mtp.sh_w2    = FL("MTP.L0.sh.w2");
                mv.mtp.w1_wq    = WA("MTP.L0.moe.w1.wq");
                mv.mtp.w1_bs    = WA("MTP.L0.moe.w1.bs");
                mv.mtp.w2_wq    = WA("MTP.L0.moe.w2.wq");
                mv.mtp.w2_bs    = WA("MTP.L0.moe.w2.bs");
            }
            direct_->init_decode(mv);
            direct_->init_prefill();
            direct_->init_batch_decode();
        }
    }
    fp8_ik_ = direct_ && direct_->decode_ready() && direct_->prefill_ready() &&
              direct_->fp8_ik_ready() && env_flag("G2E_M5_FP8_IK", false);

    // Allocate contiguous multi-slot GDP pools & MTP hidden pool (100% compatible with B=1 & B=2..8 strided!)
    {
        const uint64_t ssm_pool_b  = uint64_t(max_slots_) * 2ull * uint64_t(n_gdp_) * ssm_layer_bytes();
        const uint64_t conv_pool_b = uint64_t(max_slots_) * 2ull * uint64_t(n_gdp_) * conv_layer_bytes();
        gdp_ssm_pool_  = DeviceBuffer(dev_, ssm_pool_b);
        gdp_conv_pool_ = DeviceBuffer(dev_, conv_pool_b);
        stream_.zero(gdp_ssm_pool_, 0, ssm_pool_b);
        stream_.zero(gdp_conv_pool_, 0, conv_pool_b);
        if (mtp_active_) {
            const uint64_t lh_b = uint64_t(max_slots_) * uint64_t(cfg_.hidden) * 2ull;
            last_h_final_pool_ = DeviceBuffer(dev_, lh_b);
            stream_.zero(last_h_final_pool_, 0, lh_b);
        }
    }

    // Allocate shared contiguous T=4 GDP snapshot pools for 1-launch Direct-SCAL rollback (up to min(max_slots_,8) batch slots!)
    if (mtp_active_) {
        const uint64_t snap_slots = std::min<uint64_t>(max_slots_, 8ull);
        const uint64_t ssm_b  = snap_slots * uint64_t(n_gdp_) * kMaxSpecT * ssm_layer_bytes();
        const uint64_t conv_b = snap_slots * uint64_t(n_gdp_) * kMaxSpecT * conv_layer_bytes();
        gdp_ssm_snap_  = DeviceBuffer(dev_, ssm_b);
        gdp_conv_snap_ = DeviceBuffer(dev_, conv_b);
    }

    stream_.zero(dummy_top_dev_, 0, dummy_top_dev_.size());
    const uint32_t c0 = round_capacity(std::min(init_cap, max_ctx_));
    add_slot(c0);
    select_slot(0);
    if (direct_ && direct_->ready()) {
        // Warmup Synapse TPC + MME hardware context with one tiny head_recipe launch before any cold-start Direct plan runs!
        stream_.zero(streams_[0], 0, uint64_t(cfg_.streams_width()) * 2ull);
        const bool use_fp8_lm = fp8_lm_ && has_fp8("lm_head.weight");
        std::vector<Binding> hbs = {
            {"streams_in", &streams_[0], 0},
            w_.bind("wide_readout.read_logit", "wide_readout.read_logit"),
            w_.bind("norm.weight", "norm.weight"),
            {"argmax_out", &argmax_dev_, 0},
        };
        if (use_fp8_lm) bind_lin(hbs, "lm_head.weight", "lm_head.weight");
        else hbs.push_back(w_.bind("lm_head.weight", "lm_head.weight"));
        enqueue(head_recipe(1, true, false, false), hbs);
    }
    stream_.synchronize();
    synapse_dirty_ = false;
}

Mistral5::~Mistral5() = default;

void Mistral5::init_fp8_dense() {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> targets;
    if (fp8_dense_) {
        for (uint32_t b = 0; b < cfg_.blocks; ++b) {
            const std::string p = "B" + std::to_string(b);
            if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
                targets.push_back(p + ".gdp.wqkvg");
                targets.push_back(p + ".gdp.wo");
            } else {
                targets.push_back(p + ".mqa.wqkv");
                targets.push_back(p + ".mqa.wo");
            }
            if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
                targets.push_back(p + ".ffn.w1");
                targets.push_back(p + ".ffn.w2");
            } else if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                targets.push_back(p + ".moe.down");
                targets.push_back(p + ".moe.up");
                targets.push_back(p + ".sh.w1");
                targets.push_back(p + ".sh.w2");
            }
        }
        if (mtp_active_) {
            for (const char* k : {"MTP.linear", "MTP.L0.mqa.wqkv", "MTP.L0.mqa.wo",
                                  "MTP.L0.moe.down", "MTP.L0.moe.up", "MTP.L0.sh.w1", "MTP.L0.sh.w2"}) {
                if (w_.has(k)) targets.emplace_back(k);
            }
        }
    }
    if ((fp8_lm_ || mtp_active_) && w_.has("lm_head.weight")) {
        targets.emplace_back("lm_head.weight");
    }

    // Group by (N, K) shape so each unique shape compiles at most ONE tiny quantize recipe
    std::map<std::pair<uint64_t, uint64_t>, std::unique_ptr<Recipe>> qrecs;
    uint64_t total_f8_bytes = 0;
    for (const auto& name : targets) {
        if (!w_.has(name) || fp8_w_.count(name)) continue;
        const auto& desc = w_.at(name);
        if (desc.dtype != DType::BF16 || desc.shape.size() != 2 || (desc.shape[1] % 64) != 0) continue;
        const uint64_t N = desc.shape[0], K = desc.shape[1];
        auto key = std::make_pair(N, K);
        auto it = qrecs.find(key);
        if (it == qrecs.end()) {
            GraphBuilder g(dev_);
            const auto tx = g.input("x", DType::BF16, {N, K});
            const auto tq = g.input("q", DType::F8, {N, K});
            const auto ts = g.input("s", DType::F32, {N, 1});
            g.op("custom_m5_row_quant_f8_gaudi2", {tx}, {tq, ts});
            it = qrecs.emplace(key, g.compile("m5_qwt_" + std::to_string(N) + "x" + std::to_string(K))).first;
        }
        DeviceBuffer dq(dev_, N * K), ds(dev_, N * sizeof(float)), dsi(dev_, N * sizeof(float));
        Binding bs[] = {w_.bind("x", name), {"q", &dq, 0}, {"s", &ds, 0}};
        it->second->enqueue(stream_, bs);
        total_f8_bytes += N * K + 2 * N * sizeof(float);
        fp8_w_.emplace(name, Fp8Weight{std::move(dq), std::move(ds), std::move(dsi)});
    }
    stream_.synchronize();
    // Pre-interleave F32 weight scales [even 64, odd 64] per 128 for zero-shuffle Direct-SCAL decode!
    {
        uint64_t max_sb = 4096;
        for (const auto& [nm, fw] : fp8_w_) max_sb = std::max(max_sb, fw.s.size());
        HostBuffer hs(dev_, max_sb);
        for (auto& [nm, fw] : fp8_w_) {
            const size_t n = fw.s.size() / sizeof(float);
            if ((n % 128) != 0) continue;
            stream_.download(fw.s, 0, hs, 0, fw.s.size());
            stream_.synchronize();
            if (nm == "lm_head.weight") {
                lm_head_wsc_host_.assign(hs.as<const float>(), hs.as<const float>() + n);
            }
            auto il = DirectRuntime::interleave_f32_scales(std::span<const float>(hs.as<const float>(), n));
            std::memcpy(hs.data(), il.data(), fw.s.size());
            stream_.upload(hs, 0, fw.s_int, 0, fw.s.size());
            stream_.synchronize();
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[mistral5] quantized %zu dense weights to FP8 (%.2f GiB) in %.1f ms (fp8_dense=%d fp8_lm=%d)\n",
                 fp8_w_.size(), double(total_f8_bytes) / double(1ull << 30), ms, int(fp8_dense_), int(fp8_lm_));
}

void Mistral5::bind_lin(std::vector<Binding>& bs, const std::string& port, const std::string& wname) const {
    auto it = fp8_w_.find(wname);
    if (it != fp8_w_.end()) {
        bs.push_back({port, &it->second.q, 0});
        bs.push_back({port + "_s", &it->second.s, 0});
    } else {
        bs.push_back(w_.bind(port, wname));
    }
}

TensorId Mistral5::emit_fp8_gemm(Ops& o, TensorId xq, TensorId xs, const std::string& port,
                                 uint64_t T, uint64_t N, uint64_t K, const std::string& nm) const {
    auto& g = o.graph();
    const auto w = g.input(port, DType::F8, {N, K});
    const auto ws = g.input(port + "_s", DType::F32, {N});
    const auto out = o.temp(nm, DType::BF16, {T, N});
    ns_Fp8Gemm::ParamsV2 fp{};
    fp.transpose_a = false;
    fp.transpose_b = true;
    g.op("fp8_gemm_bf16", {xq, w, xs, ws, kNoTensor, kNoTensor, kNoTensor}, {out}, &fp, sizeof(fp));
    return out;
}

TensorId Mistral5::emit_lin_from_bf16(Ops& o, TensorId x, const std::string& port,
                                      uint64_t T, uint64_t N, uint64_t K, const std::string& nm,
                                      bool use_fp8, DType out_dt) const {
    auto& g = o.graph();
    if (!use_fp8) {
        return o.linear_bf16(x, g.input(port, DType::BF16, {N, K}), nm, out_dt);
    }
    const auto xq = o.temp(nm + "_q", DType::F8, {T, K});
    const auto xs = o.temp(nm + "_sc", DType::F32, {T, 1});
    g.op("custom_m5_row_quant_f8_gaudi2", {x}, {xq, xs});
    const auto yb = emit_fp8_gemm(o, xq, xs, port, T, N, K, nm + "_b");
    return (out_dt == DType::BF16) ? yb : o.cast(yb, out_dt, nm);
}

uint32_t Mistral5::round_capacity(uint32_t rows) const {
    const uint32_t r = std::max(rows, 2048u);
    const uint32_t aligned = std::max(((r + 2047u) / 2048u) * 2048u,
                                      Mistral5Direct::decode_kv_required_cap(r));
    const uint32_t lim = std::max(((max_ctx_ + 2047u) / 2048u) * 2048u,
                                  Mistral5Direct::decode_kv_required_cap(max_ctx_));
    return std::min(aligned, lim);
}

uint64_t Mistral5::kv_bytes_for(uint32_t capacity) const {
    const uint64_t kv_per_layer = 2ull * capacity * cfg_.head_dim * 2ull;  // K + V BF16
    const uint64_t ik_per_layer = fp8_ik_
        ? (uint64_t(capacity) * cfg_.index_head_dim + uint64_t(capacity) * sizeof(float))
        : (uint64_t(capacity) * cfg_.index_head_dim * 2ull);
    const uint64_t ssm_per_layer = 2ull * cfg_.gdp_heads * cfg_.gdp_v_dim * cfg_.gdp_k_dim * sizeof(float);
    const uint64_t conv_per_layer = 2ull * (cfg_.gdp_conv_kernel - 1) * cfg_.gdp_conv_dim() * 2ull;
    const uint64_t mqa_layers = n_mqa_ + (mtp_active_ ? 1u : 0u);
    return mqa_layers * (kv_per_layer + ik_per_layer) +
           uint64_t(n_gdp_) * (ssm_per_layer + conv_per_layer);
}

void Mistral5::alloc_seq_states(Seq& s, uint32_t slot_id, uint32_t cap) {
    s.cap = cap;
    s.pos = 0;
    s.mtp_pos = 0;
    s.state_side = 0;
    s.has_last_h = false;
    s.k_cache.clear(); s.v_cache.clear(); s.ik_cache.clear(); s.ik_scale.clear();
    s.k_cache.reserve(n_mqa_); s.v_cache.reserve(n_mqa_); s.ik_cache.reserve(n_mqa_);
    if (fp8_ik_) s.ik_scale.reserve(n_mqa_);
    const uint64_t kv_bytes = uint64_t(cap) * cfg_.head_dim * 2ull;
    const uint64_t ik_bytes = uint64_t(cap) * cfg_.index_head_dim * (fp8_ik_ ? 1ull : 2ull);
    const uint64_t iks_bytes = uint64_t(cap) * sizeof(float);
    for (uint32_t i = 0; i < n_mqa_; ++i) {
        s.k_cache.emplace_back(dev_, kv_bytes);
        s.v_cache.emplace_back(dev_, kv_bytes);
        s.ik_cache.emplace_back(dev_, ik_bytes);
        stream_.zero(s.k_cache.back(), 0, kv_bytes);
        stream_.zero(s.v_cache.back(), 0, kv_bytes);
        stream_.zero(s.ik_cache.back(), 0, ik_bytes);
        if (fp8_ik_) {
            s.ik_scale.emplace_back(dev_, iks_bytes);
            stream_.zero(s.ik_scale.back(), 0, iks_bytes);
        }
    }
    const uint64_t ssm_tot  = uint64_t(n_gdp_) * ssm_layer_bytes();
    const uint64_t conv_tot = uint64_t(n_gdp_) * conv_layer_bytes();
    for (int side = 0; side < 2; ++side) {
        stream_.zero(gdp_ssm_pool_,  ssm_slot_side_off(slot_id, side),  ssm_tot);
        stream_.zero(gdp_conv_pool_, conv_slot_side_off(slot_id, side), conv_tot);
    }
    if (mtp_active_) {
        s.mtp_k_cache = DeviceBuffer(dev_, kv_bytes);
        s.mtp_v_cache = DeviceBuffer(dev_, kv_bytes);
        s.mtp_ik_cache = DeviceBuffer(dev_, ik_bytes);
        stream_.zero(s.mtp_k_cache, 0, kv_bytes);
        stream_.zero(s.mtp_v_cache, 0, kv_bytes);
        stream_.zero(s.mtp_ik_cache, 0, ik_bytes);
        stream_.zero(last_h_final_pool_, last_h_slot_off(slot_id), uint64_t(cfg_.hidden) * 2ull);
        if (fp8_ik_) {
            s.mtp_ik_scale = DeviceBuffer(dev_, iks_bytes);
            stream_.zero(s.mtp_ik_scale, 0, iks_bytes);
        }
    }
}

void Mistral5::swap_seq(Seq& s) {
    std::swap(k_cache_, s.k_cache);
    std::swap(v_cache_, s.v_cache);
    std::swap(ik_cache_, s.ik_cache);
    std::swap(ik_scale_, s.ik_scale);
    std::swap(mtp_k_cache_, s.mtp_k_cache);
    std::swap(mtp_v_cache_, s.mtp_v_cache);
    std::swap(mtp_ik_cache_, s.mtp_ik_cache);
    std::swap(mtp_ik_scale_, s.mtp_ik_scale);
    std::swap(pos_, s.pos);
    std::swap(cap_, s.cap);
    std::swap(mtp_pos_, s.mtp_pos);
    std::swap(state_side_, s.state_side);
    std::swap(has_last_h_, s.has_last_h);
}

uint32_t Mistral5::add_slot(uint32_t capacity) {
    if (seqs_.size() >= max_slots_)
        throw std::runtime_error("Mistral5::add_slot: exceeds max_slots");
    const uint32_t slot_id = uint32_t(seqs_.size());
    Seq s;
    alloc_seq_states(s, slot_id, round_capacity(capacity));
    seqs_.push_back(std::move(s));
    return slot_id;
}

void Mistral5::select_slot(uint32_t slot) {
    if (slot >= seqs_.size()) throw std::out_of_range("Mistral5::select_slot");
    if (!k_cache_.empty()) {
        if (slot == active_slot_) return;
        swap_seq(seqs_[active_slot_]);
    }
    active_slot_ = slot;
    swap_seq(seqs_[active_slot_]);
}

void Mistral5::set_capacity(uint32_t capacity) {
    const uint32_t target = round_capacity(capacity);
    if (target == cap_) return;
    if (target < pos_) throw std::runtime_error("Mistral5::set_capacity: target < pos");
    const uint64_t ik_elem = fp8_ik_ ? 1ull : 2ull;
    const uint64_t new_kv  = uint64_t(target) * cfg_.head_dim * 2ull;
    const uint64_t new_ik  = uint64_t(target) * cfg_.index_head_dim * ik_elem;
    const uint64_t new_iks = uint64_t(target) * sizeof(float);
    const uint64_t copy_kv = uint64_t(pos_) * cfg_.head_dim * 2ull;
    const uint64_t copy_ik = uint64_t(pos_) * cfg_.index_head_dim * ik_elem;
    const uint64_t copy_iks = uint64_t(pos_) * sizeof(float);
    for (uint32_t i = 0; i < n_mqa_; ++i) {
        DeviceBuffer nk(dev_, new_kv), nv(dev_, new_kv), nik(dev_, new_ik);
        stream_.zero(nk, 0, new_kv);
        stream_.zero(nv, 0, new_kv);
        stream_.zero(nik, 0, new_ik);
        if (copy_kv) {
            stream_.copy(k_cache_[i], 0, nk, 0, copy_kv);
            stream_.copy(v_cache_[i], 0, nv, 0, copy_kv);
            stream_.copy(ik_cache_[i], 0, nik, 0, copy_ik);
        }
        k_cache_[i] = std::move(nk);
        v_cache_[i] = std::move(nv);
        ik_cache_[i] = std::move(nik);
        if (fp8_ik_) {
            DeviceBuffer niks(dev_, new_iks);
            stream_.zero(niks, 0, new_iks);
            if (copy_iks) stream_.copy(ik_scale_[i], 0, niks, 0, copy_iks);
            ik_scale_[i] = std::move(niks);
        }
    }
    if (mtp_active_) {
        DeviceBuffer nk(dev_, new_kv), nv(dev_, new_kv), nik(dev_, new_ik);
        stream_.zero(nk, 0, new_kv);
        stream_.zero(nv, 0, new_kv);
        stream_.zero(nik, 0, new_ik);
        const uint64_t mkv  = uint64_t(mtp_pos_) * cfg_.head_dim * 2ull;
        const uint64_t mik  = uint64_t(mtp_pos_) * cfg_.index_head_dim * ik_elem;
        const uint64_t miks = uint64_t(mtp_pos_) * sizeof(float);
        if (mkv) {
            stream_.copy(mtp_k_cache_, 0, nk, 0, mkv);
            stream_.copy(mtp_v_cache_, 0, nv, 0, mkv);
            stream_.copy(mtp_ik_cache_, 0, nik, 0, mik);
        }
        mtp_k_cache_ = std::move(nk);
        mtp_v_cache_ = std::move(nv);
        mtp_ik_cache_ = std::move(nik);
        if (fp8_ik_) {
            DeviceBuffer niks(dev_, new_iks);
            stream_.zero(niks, 0, new_iks);
            if (miks) stream_.copy(mtp_ik_scale_, 0, niks, 0, miks);
            mtp_ik_scale_ = std::move(niks);
        }
    }
    cap_ = target;
    stream_.synchronize();
}

void Mistral5::reset() {
    pos_ = 0;
    mtp_pos_ = 0;
    state_side_ = 0;
    has_last_h_ = false;
    spec_pending_T_ = 0;
    for (uint32_t i = 0; i < n_mqa_; ++i) {
        stream_.zero(k_cache_[i], 0, k_cache_[i].size());
        stream_.zero(v_cache_[i], 0, v_cache_[i].size());
        stream_.zero(ik_cache_[i], 0, ik_cache_[i].size());
        if (fp8_ik_) stream_.zero(ik_scale_[i], 0, ik_scale_[i].size());
    }
    const uint64_t ssm_tot  = uint64_t(n_gdp_) * ssm_layer_bytes();
    const uint64_t conv_tot = uint64_t(n_gdp_) * conv_layer_bytes();
    for (int side = 0; side < 2; ++side) {
        stream_.zero(gdp_ssm_pool_,  ssm_slot_side_off(active_slot_, side),  ssm_tot);
        stream_.zero(gdp_conv_pool_, conv_slot_side_off(active_slot_, side), conv_tot);
    }
    if (mtp_active_) {
        stream_.zero(mtp_k_cache_, 0, mtp_k_cache_.size());
        stream_.zero(mtp_v_cache_, 0, mtp_v_cache_.size());
        stream_.zero(mtp_ik_cache_, 0, mtp_ik_cache_.size());
        if (fp8_ik_) stream_.zero(mtp_ik_scale_, 0, mtp_ik_scale_.size());
        stream_.zero(last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
    }
    stream_.synchronize();
    synapse_dirty_ = false;
}

uint64_t Mistral5::slot_kv(uint32_t slot) const {
    return kv_bytes_for(slot == active_slot_ ? cap_ : seqs_.at(slot).cap);
}

uint64_t Mistral5::kv_total() const {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < seqs_.size(); ++i) sum += slot_kv(i);
    return sum;
}

uint32_t Mistral5::slot_position(uint32_t slot) const {
    return slot == active_slot_ ? pos_ : seqs_.at(slot).pos;
}

uint32_t Mistral5::slot_capacity(uint32_t slot) const {
    return slot == active_slot_ ? cap_ : seqs_.at(slot).cap;
}

uint64_t Mistral5::state_bytes(uint32_t pos) const {
    const uint64_t ik_per = fp8_ik_
        ? (uint64_t(pos) * cfg_.index_head_dim + uint64_t(pos) * sizeof(float))
        : (uint64_t(pos) * cfg_.index_head_dim * 2ull);
    const uint64_t kv_per = 2ull * pos * cfg_.head_dim * 2ull + ik_per;
    const uint64_t gdp_per = uint64_t(cfg_.gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * sizeof(float)
                           + uint64_t(cfg_.gdp_conv_kernel - 1) * cfg_.gdp_conv_dim() * 2ull;
    uint64_t tot = uint64_t(n_mqa_) * kv_per + uint64_t(n_gdp_) * gdp_per;
    if (mtp_active_) {
        const uint32_t mpos = pos > 0 ? pos - 1 : 0;
        const uint64_t mik_per = fp8_ik_
            ? (uint64_t(mpos) * cfg_.index_head_dim + uint64_t(mpos) * sizeof(float))
            : (uint64_t(mpos) * cfg_.index_head_dim * 2ull);
        tot += 2ull * mpos * cfg_.head_dim * 2ull + mik_per
             + uint64_t(cfg_.hidden) * 2ull;
    }
    return tot;
}

void Mistral5::save_state_host(uint8_t* dst) const {
    const uint64_t ik_elem = fp8_ik_ ? 1ull : 2ull;
    const uint64_t kv_b  = uint64_t(pos_) * cfg_.head_dim * 2ull;
    const uint64_t ik_b  = uint64_t(pos_) * cfg_.index_head_dim * ik_elem;
    const uint64_t iks_b = fp8_ik_ ? (uint64_t(pos_) * sizeof(float)) : 0ull;
    const uint64_t ssm_tot  = uint64_t(n_gdp_) * ssm_layer_bytes();
    const uint64_t conv_tot = uint64_t(n_gdp_) * conv_layer_bytes();
    constexpr uint64_t kStageBytes = 64ull << 20;
    if (!snap_stage_) snap_stage_ = std::make_unique<HostBuffer>(dev_, kStageBytes);
    const uint64_t stg_cap = snap_stage_->size();
    auto* stg_ptr = snap_stage_->as<uint8_t>();

    struct PendingCopy { uint64_t stg_off, dst_off, bytes; };
    std::vector<PendingCopy> pending;
    pending.reserve(64);
    uint64_t stg_used = 0, off = 0;
    auto flush = [&]() {
        if (pending.empty()) return;
        stream_.synchronize();
        for (const auto& p : pending) std::memcpy(dst + p.dst_off, stg_ptr + p.stg_off, p.bytes);
        pending.clear();
        stg_used = 0;
    };
    auto dl = [&](const DeviceBuffer& buf, uint64_t boff, uint64_t bytes) {
        uint64_t done = 0;
        while (done < bytes) {
            if (stg_used == stg_cap) flush();
            const uint64_t chunk = std::min(bytes - done, stg_cap - stg_used);
            stream_.download(buf, boff + done, *snap_stage_, stg_used, chunk);
            pending.push_back({stg_used, off + done, chunk});
            stg_used += chunk;
            done += chunk;
        }
        off += bytes;
    };
    for (uint32_t i = 0; i < n_mqa_; ++i) {
        dl(k_cache_[i], 0, kv_b);
        dl(v_cache_[i], 0, kv_b);
        dl(ik_cache_[i], 0, ik_b);
        if (fp8_ik_) dl(ik_scale_[i], 0, iks_b);
    }
    dl(gdp_ssm_pool_,  ssm_slot_side_off(active_slot_, state_side_),  ssm_tot);
    dl(gdp_conv_pool_, conv_slot_side_off(active_slot_, state_side_), conv_tot);
    if (mtp_active_) {
        const uint32_t mpos = pos_ > 0 ? pos_ - 1 : 0;
        const uint64_t mkv  = uint64_t(mpos) * cfg_.head_dim * 2ull;
        const uint64_t mik  = uint64_t(mpos) * cfg_.index_head_dim * ik_elem;
        const uint64_t miks = fp8_ik_ ? (uint64_t(mpos) * sizeof(float)) : 0ull;
        dl(mtp_k_cache_, 0, mkv);
        dl(mtp_v_cache_, 0, mkv);
        dl(mtp_ik_cache_, 0, mik);
        if (fp8_ik_) dl(mtp_ik_scale_, 0, miks);
        dl(last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
    }
    flush();
}

void Mistral5::load_state_host(const uint8_t* src, uint32_t pos) {
    if (pos > cap_) set_capacity(pos);
    reset();
    const uint64_t ik_elem = fp8_ik_ ? 1ull : 2ull;
    const uint64_t kv_b  = uint64_t(pos) * cfg_.head_dim * 2ull;
    const uint64_t ik_b  = uint64_t(pos) * cfg_.index_head_dim * ik_elem;
    const uint64_t iks_b = fp8_ik_ ? (uint64_t(pos) * sizeof(float)) : 0ull;
    const uint64_t ssm_tot  = uint64_t(n_gdp_) * ssm_layer_bytes();
    const uint64_t conv_tot = uint64_t(n_gdp_) * conv_layer_bytes();
    constexpr uint64_t kStageBytes = 64ull << 20;
    if (!snap_stage_) snap_stage_ = std::make_unique<HostBuffer>(dev_, kStageBytes);
    const uint64_t stg_cap = snap_stage_->size();
    auto* stg_ptr = snap_stage_->as<uint8_t>();

    uint64_t stg_used = 0, off = 0;
    auto flush = [&]() {
        if (!stg_used) return;
        stream_.synchronize();
        stg_used = 0;
    };
    auto ul = [&](const DeviceBuffer& buf, uint64_t boff, uint64_t bytes) {
        uint64_t done = 0;
        while (done < bytes) {
            if (stg_used == stg_cap) flush();
            const uint64_t chunk = std::min(bytes - done, stg_cap - stg_used);
            std::memcpy(stg_ptr + stg_used, src + off + done, chunk);
            stream_.upload(*snap_stage_, stg_used, buf, boff + done, chunk);
            stg_used += chunk;
            done += chunk;
        }
        off += bytes;
    };
    for (uint32_t i = 0; i < n_mqa_; ++i) {
        ul(k_cache_[i], 0, kv_b);
        ul(v_cache_[i], 0, kv_b);
        ul(ik_cache_[i], 0, ik_b);
        if (fp8_ik_) ul(ik_scale_[i], 0, iks_b);
    }
    ul(gdp_ssm_pool_,  ssm_slot_side_off(active_slot_, 0),  ssm_tot);
    ul(gdp_conv_pool_, conv_slot_side_off(active_slot_, 0), conv_tot);
    if (mtp_active_) {
        const uint32_t mpos = pos > 0 ? pos - 1 : 0;
        const uint64_t mkv  = uint64_t(mpos) * cfg_.head_dim * 2ull;
        const uint64_t mik  = uint64_t(mpos) * cfg_.index_head_dim * ik_elem;
        const uint64_t miks = fp8_ik_ ? (uint64_t(mpos) * sizeof(float)) : 0ull;
        ul(mtp_k_cache_, 0, mkv);
        ul(mtp_v_cache_, 0, mkv);
        ul(mtp_ik_cache_, 0, mik);
        if (fp8_ik_) ul(mtp_ik_scale_, 0, miks);
        ul(last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
        mtp_pos_ = mpos;
        has_last_h_ = (pos > 0);
    }
    flush();
    pos_ = pos;
    state_side_ = 0;
}

uint32_t Mistral5::kv_bucket(uint32_t avail) const {
    if (avail <= 128) return 128;
    if (avail <= 256) return 256;
    if (avail <= 512) return 512;
    if (avail <= 1024) return 1024;
    if (avail <= 2048) return 2048;
    uint32_t b = 4096;
    while (b < avail) b = (b < 32768) ? (b * 2) : (b + 16384);
    return b;
}

void Mistral5::invalidate_sram() {
    synapse_dirty_ = true;
    if (direct_) direct_->invalidate_sram();
}

void Mistral5::enqueue(Recipe& r, const std::vector<Binding>& all) {
    synapse_dirty_ = true;
    if (direct_) direct_->invalidate_sram();
    r.enqueue(stream_, all);
}

std::string Mistral5::engine_summary() const {
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "Mistral5 (%u blocks: %u GDP-WY + %u SparseMQA, MXFP4 %uE top-%u, %s dense, ik=%s, lm=%s, topk=%s, dbatch=%s, dprefill=%s, ddecode=%s, MTP=%s, cap=%u)",
                  cfg_.blocks, n_gdp_, n_mqa_, cfg_.experts, cfg_.topk,
                  fp8_dense_ ? "FP8" : "BF16",
                  fp8_ik_ ? "FP8" : "BF16",
                  fp8_lm_ ? "FP8" : "BF16",
                  topk_enabled() ? "on" : "off",
                  batch_decode_enabled() ? "on" : "off",
                  (direct_ && direct_->prefill_ready()) ? "Direct-SCAL(T<=4096)"
                      : ((direct_ && direct_->ready()) ? "SRAM-MME" : "synapse"),
                  (direct_ && direct_->decode_ready()) ? "Direct-SCAL" : "synapse",
                  mtp_active_ ? "on(d=3)" : "off", cap_);
    return buf;
}

// ---- Graph Builders ----

Recipe& Mistral5::embed_recipe(uint32_t T) {
    const std::string key = "m5_embed_T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto tok = g.input("tokens", DType::I32, {T});
    const auto emb = g.input("embed.weight", DType::BF16, {cfg_.vocab, cfg_.hidden});
    const auto e = o.gather_rows(emb, tok, "emb");
    const auto s = o.concat({e, e, e}, 1, "streams");
    bind_output(g, "streams_out", s);
    return *(recipes_[key] = g.compile(key));
}

TensorId Mistral5::build_ffn(Ops& o, TensorId streams_mid, TensorId x_sc, TensorId x_sc_q, TensorId x_sc_s,
                             uint32_t T, M5FfnKind ffn, bool use_fp8) {
    if (ffn == M5FfnKind::None) return streams_mid;
    auto& g = o.graph();
    const uint64_t H = cfg_.hidden;
    const auto ffn_rl = g.input("ffn.read_logit", DType::F32, {3});
    const auto ffn_wl = g.input("ffn.write_logit", DType::F32, {3});
    const auto ffn_rt = g.input("ffn.ret_logit", DType::F32, {3});
    const auto ffn_nw = g.input("ffn_norm.weight", DType::BF16, {H});

    const auto x_ffn = o.temp("x_ffn", DType::BF16, {T, H});
    TensorId x_ffn_q = kNoTensor, x_ffn_s = kNoTensor;
    if (use_fp8) {
        x_ffn_q = o.temp("x_ffn_q", DType::F8, {T, H});
        x_ffn_s = o.temp("x_ffn_s", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {streams_mid, ffn_rl, ffn_nw}, {x_ffn, x_ffn_q, x_ffn_s},
             &cfg_.rms_norm_eps, sizeof(float));
    } else {
        g.op("custom_m5_wide_read_norm_gaudi2", {streams_mid, ffn_rl, ffn_nw}, {x_ffn},
             &cfg_.rms_norm_eps, sizeof(float));
    }

    TensorId ffn_upd = kNoTensor;
    if (ffn == M5FfnKind::Dense) {
        const auto h1 = use_fp8 ? emit_fp8_gemm(o, x_ffn_q, x_ffn_s, "ffn.w1", T, cfg_.dense_inter, H, "ffn_w1")
                                : o.linear_bf16(x_ffn, g.input("ffn.w1", DType::BF16, {cfg_.dense_inter, H}), "ffn_w1");
        if (use_fp8) {
            const auto aq = o.temp("ffn_aq", DType::F8, {T, cfg_.dense_inter});
            const auto as = o.temp("ffn_as", DType::F32, {T, 1});
            g.op("custom_m5_clamped_relu2_f8_gaudi2", {h1}, {aq, as}, &cfg_.clamp_scale, sizeof(float));
            ffn_upd = emit_fp8_gemm(o, aq, as, "ffn.w2", T, H, cfg_.dense_inter, "ffn_w2");
        } else {
            const auto a1 = o.temp("ffn_act", DType::BF16, {T, cfg_.dense_inter});
            g.op("custom_m5_clamped_relu2_gaudi2", {h1}, {a1}, &cfg_.clamp_scale, sizeof(float));
            ffn_upd = o.linear_bf16(a1, g.input("ffn.w2", DType::BF16, {H, cfg_.dense_inter}), "ffn_w2");
        }
    } else {
        // MoE: routed experts run on pre-mixer x_sc; shared expert runs on post-mixer x_ffn.
        const uint64_t E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent, F = cfg_.moe_inter;
        const uint64_t KS = (T <= 4) ? 4ull : 1ull;  // Exact 24-TPC load balance at T=1..4!
        const auto gate_w = g.input("moe.gate", DType::F32, {E, H});
        const auto bias = g.input("moe.bias", DType::F32, {E});
        const auto m_norm = g.input("moe.norm", DType::BF16, {L});
        const auto w1_q = g.input("moe.w1.wq", DType::U8, {E, L / 2, F});
        const auto w1_s = g.input("moe.w1.bs", DType::U8, {E, L / 32, F});
        const auto w2_q = g.input("moe.w2.wq", DType::U8, {E, F / 2, L});
        const auto w2_s = g.input("moe.w2.bs", DType::U8, {E, F / 32, L});

        const auto x_sc_f32 = o.cast(x_sc, DType::F32, "x_sc_f32");
        const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
        g.gemm(x_sc_f32, gate_w, r_logits, false, true);

        const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
        const auto top_rw = o.temp("top_rw", DType::F32, {T, J});
        g.op("custom_m5_route512_gaudi2", {r_logits, bias}, {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));

        const auto lat = (use_fp8 && x_sc_q != kNoTensor)
                             ? emit_fp8_gemm(o, x_sc_q, x_sc_s, "moe.down", T, L, H, "moe_down")
                             : emit_lin_from_bf16(o, x_sc, "moe.down", T, L, H, "moe_down", use_fp8);
        const auto act = o.temp("moe_act", DType::BF16, {T, J, F});
        g.op("custom_m5_moe_up_mxfp4_gaudi2", {lat, top_idx, w1_q, w1_s}, {act}, &cfg_.clamp_scale, sizeof(float));
        const auto ys = o.temp("moe_ys", DType::BF16, {T, J * KS, L});
        g.op("custom_m5_moe_dn_mxfp4_gaudi2", {act, top_idx, w2_q, w2_s}, {ys});
        const auto comb = o.temp("moe_comb", DType::BF16, {T, L});
        g.op("custom_m5_moe_combine_norm_gaudi2", {ys, top_rw, m_norm}, {comb}, &cfg_.rms_norm_eps, sizeof(float));
        const auto routed_out = emit_lin_from_bf16(o, comb, "moe.up", T, H, L, "moe_up", use_fp8);

        const auto sh_h1 = use_fp8 ? emit_fp8_gemm(o, x_ffn_q, x_ffn_s, "sh.w1", T, cfg_.shared_inter, H, "sh_w1")
                                   : o.linear_bf16(x_ffn, g.input("sh.w1", DType::BF16, {cfg_.shared_inter, H}), "sh_w1");
        TensorId shared_out = kNoTensor;
        if (use_fp8) {
            const auto sh_aq = o.temp("sh_aq", DType::F8, {T, cfg_.shared_inter});
            const auto sh_as = o.temp("sh_as", DType::F32, {T, 1});
            g.op("custom_m5_clamped_relu2_f8_gaudi2", {sh_h1}, {sh_aq, sh_as}, &cfg_.clamp_scale, sizeof(float));
            shared_out = emit_fp8_gemm(o, sh_aq, sh_as, "sh.w2", T, H, cfg_.shared_inter, "sh_w2");
        } else {
            const auto sh_act = o.temp("sh_act", DType::BF16, {T, cfg_.shared_inter});
            g.op("custom_m5_clamped_relu2_gaudi2", {sh_h1}, {sh_act}, &cfg_.clamp_scale, sizeof(float));
            shared_out = o.linear_bf16(sh_act, g.input("sh.w2", DType::BF16, {H, cfg_.shared_inter}), "sh_w2");
        }

        ffn_upd = o.add(routed_out, shared_out, "ffn_sum");
    }

    const auto streams_out = o.temp("streams_ffn_out", DType::BF16, {T, cfg_.streams_width()});
    g.op("custom_m5_wide_write_gaudi2", {streams_mid, ffn_upd, ffn_wl, ffn_rt}, {streams_out},
         &cfg_.max_forget, sizeof(float));
    return streams_out;
}

Recipe& Mistral5::gdp_block_recipe(uint32_t T, M5FfnKind ffn, bool save_snaps, bool emit_moe_pre) {
    const bool use_wy = !save_snaps && (T >= 32) && ((T % 16) == 0);
    const std::string key = "m5_gdp_" + std::string(ffn_tag(ffn)) + (fp8_dense_ ? "_f8" : "_bf")
                          + (use_wy ? "_wy" : "") + (save_snaps ? "_sn" : "")
                          + (emit_moe_pre ? "_mp" : "") + "_T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width();
    const uint64_t C_CONV = cfg_.gdp_conv_dim();  // 16896
    const uint64_t O_DIM = cfg_.gdp_out_dim();    // 1536
    const uint64_t QKVG = C_CONV + O_DIM;         // 18432
    const uint64_t DB = cfg_.gdp_heads * (1 + cfg_.gdp_householder);  // 96
    const uint64_t NH = cfg_.gdp_heads, DK = cfg_.gdp_k_dim, DV = cfg_.gdp_v_dim;

    const auto s_in = g.input("streams_in", DType::BF16, {T, SW});
    const auto a_rl = g.input("attn.read_logit", DType::F32, {3});
    const auto a_wl = g.input("attn.write_logit", DType::F32, {3});
    const auto a_rt = g.input("attn.ret_logit", DType::F32, {3});
    const auto a_nw = g.input("attn_norm.weight", DType::BF16, {H});

    const auto wdb = g.input("gdp.wdb", DType::BF16, {DB, H});
    const auto conv_w = g.input("gdp.conv", DType::BF16, {cfg_.gdp_conv_kernel, C_CONV});
    const auto a_log = g.input("gdp.a_log", DType::F32, {NH});
    const auto dt_bias = g.input("gdp.dt_bias", DType::F32, {NH});
    const auto o_norm = g.input("gdp.o_norm", DType::BF16, {O_DIM});

    const auto conv_in = g.input("conv_in", DType::BF16, {cfg_.gdp_conv_kernel - 1, C_CONV});
    const auto ssm_in = g.input("ssm_in", DType::F32, {NH, DV, DK});

    const auto x_attn = o.temp("x_attn", DType::BF16, {T, H});
    TensorId x_attn_q = kNoTensor, x_attn_s = kNoTensor;
    if (fp8_dense_) {
        x_attn_q = o.temp("x_attn_q", DType::F8, {T, H});
        x_attn_s = o.temp("x_attn_s", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_in, a_rl, a_nw}, {x_attn, x_attn_q, x_attn_s},
             &cfg_.rms_norm_eps, sizeof(float));
    } else {
        g.op("custom_m5_wide_read_norm_gaudi2", {s_in, a_rl, a_nw}, {x_attn}, &cfg_.rms_norm_eps, sizeof(float));
    }

    TensorId x_sc = kNoTensor, x_sc_q = kNoTensor, x_sc_s = kNoTensor;
    if (ffn == M5FfnKind::MoE || emit_moe_pre) {
        const auto sc_rl = g.input("sc.read_logit", DType::F32, {3});
        const auto sc_nw = g.input("sc_norm.weight", DType::BF16, {H});
        x_sc = o.temp("x_sc", DType::BF16, {T, H});
        if (fp8_dense_) {
            x_sc_q = o.temp("x_sc_q", DType::F8, {T, H});
            x_sc_s = o.temp("x_sc_s", DType::F32, {T, 1});
            g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc, x_sc_q, x_sc_s},
                 &cfg_.rms_norm_eps, sizeof(float));
        } else {
            g.op("custom_m5_wide_read_norm_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc}, &cfg_.rms_norm_eps, sizeof(float));
        }
    }
    if (emit_moe_pre) {
        const uint64_t E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent;
        const auto lat = fp8_dense_
            ? emit_fp8_gemm(o, x_sc_q, x_sc_s, "moe.down", T, L, H, "moe_down")
            : o.linear_bf16(x_sc, g.input("moe.down", DType::BF16, {L, H}), "moe_down");
        bind_output(g, "lat_out", lat);

        const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
        g.gemm(o.cast(x_sc, DType::F32, "x_sc_f32"), g.input("moe.gate", DType::F32, {E, H}), r_logits, false, true);
        const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
        const auto top_rw  = o.temp("top_rw",  DType::F32, {T, J});
        g.op("custom_m5_route512_gaudi2", {r_logits, g.input("moe.bias", DType::F32, {E})},
             {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));
        bind_output(g, "idx_out", top_idx);
        bind_output(g, "rw_out", top_rw);
    }

    const auto qkvg = fp8_dense_ ? emit_fp8_gemm(o, x_attn_q, x_attn_s, "gdp.wqkvg", T, QKVG, H, "qkvg")
                                 : o.linear_bf16(x_attn, g.input("gdp.wqkvg", DType::BF16, {QKVG, H}), "qkvg");
    const auto db = o.linear_bf16(x_attn, wdb, "db");

    const auto qkv_c = o.temp("qkv_c", DType::BF16, {T, C_CONV});
    const auto conv_out = save_snaps
        ? g.input("conv_out", DType::BF16, {T, cfg_.gdp_conv_kernel - 1, C_CONV})
        : g.input("conv_out", DType::BF16, {cfg_.gdp_conv_kernel - 1, C_CONV});
    g.op("custom_m5_gdp_conv_silu_gaudi2", {qkvg, conv_in, conv_w}, {qkv_c, conv_out});

    const auto ssm_out = save_snaps
        ? g.input("ssm_out", DType::F32, {T, NH, DV, DK})
        : g.input("ssm_out", DType::F32, {NH, DV, DK});
    TensorId y_f32 = kNoTensor;

    if (use_wy) {
        // Exact Chunk-16 WY MME GDP Prefill with 2-level Schur-complement merge (2.8x faster at T=512, cos=0.99999)
        const uint64_t NC = T / 16, B = NC * NH;
        const auto q_n = o.temp("qn", DType::BF16, {B, 16, DK}), q_dec = o.temp("qd", DType::BF16, {B, 16, DK});
        const auto k_n = o.temp("kn", DType::BF16, {B, 64, DK}), k_dec = o.temp("kd", DType::BF16, {B, 64, DK});
        const auto k_bw = o.temp("kbw", DType::BF16, {B, 64, DK}), v_b = o.temp("vb", DType::BF16, {B, 64, DV});
        const auto g_st = o.temp("gst", DType::F32, {B, 64}), beta_o = o.temp("bo", DType::F32, {B, 64});
        const auto gl = o.temp("gl", DType::F32, {B, 1, 1});
        g.op("custom_m5_gdp_chunk16_prep_gaudi2", {qkv_c, db, a_log, dt_bias},
             {q_n, q_dec, k_n, k_dec, k_bw, v_b, g_st, beta_o, gl});
        const auto gkk = o.batch_gemm(k_n, k_n, "gkk", false, true, DType::F32);
        const auto gqk = o.batch_gemm(q_n, k_n, "gqk", false, true, DType::F32);
        const auto minv = o.temp("minv", DType::BF16, {B, 64, 64}), pintra = o.temp("pi", DType::BF16, {B, 16, 64});
        g.op("custom_m5_gdp_chunk16_wy_gaudi2", {gkk, gqk, g_st, beta_o}, {minv, pintra});
        const auto w0 = o.batch_gemm(minv, k_bw, "w0", false, false, DType::BF16);
        const auto u0 = o.batch_gemm(minv, v_b, "u0", false, false, DType::BF16);

        struct MFrame { uint64_t n2, cq, ck; TensorId dq; };
        std::vector<MFrame> frames;
        uint64_t n_cur = NC, cq = 16, ck = 64;
        TensorId w_cur = w0, u_cur = u0, kd_cur = k_dec, qd_cur = q_dec, gl_cur = gl;
        auto split_eo = [&](TensorId t, uint64_t n2, uint64_t r, uint64_t d0, const std::string& nm) {
            auto sp = o.split(o.reshape(t, {n2, 2, NH, r, d0}, nm + "_r"), 1, {1, 1}, nm + "_s");
            return std::pair<TensorId, TensorId>{o.reshape(sp[0], {n2 * NH, r, d0}, nm + "_a"),
                                                 o.reshape(sp[1], {n2 * NH, r, d0}, nm + "_b")};
        };
        for (int lv = 0; lv < 2 && n_cur >= 2 && (n_cur & 1ull) == 0; ++lv) {
            const uint64_t n2 = n_cur / 2;
            const std::string ls = "m" + std::to_string(lv) + "_";
            auto [wa, wb] = split_eo(w_cur, n2, ck, DK, ls + "w");
            auto [ua, ub] = split_eo(u_cur, n2, ck, DV, ls + "u");
            auto [kda, kdb] = split_eo(kd_cur, n2, ck, DK, ls + "kd");
            auto [qda, qdb] = split_eo(qd_cur, n2, cq, DK, ls + "qd");
            auto [gla, glb] = split_eo(gl_cur, n2, 1, 1, ls + "gl");
            auto glab = o.cast(gla, DType::BF16, ls + "gab"), glbb = o.cast(glb, DType::BF16, ls + "gbb");
            auto cba = o.batch_gemm(wb, kda, ls + "c", false, true, DType::BF16);
            auto dq = o.batch_gemm(qdb, kda, ls + "dq", false, true, DType::BF16);
            auto ubp = o.sub(ub, o.batch_gemm(cba, ua, ls + "cu", false, false, DType::BF16), ls + "ubp");
            auto wbp = o.sub(o.mul(wb, glab, ls + "wbg"), o.batch_gemm(cba, wa, ls + "cw", false, false, DType::BF16), ls + "wbp");
            w_cur = o.concat({wa, wbp}, 1, ls + "W");
            u_cur = o.concat({ua, ubp}, 1, ls + "U");
            kd_cur = o.concat({o.mul(kda, glbb, ls + "kdg"), kdb}, 1, ls + "KD");
            qd_cur = o.concat({qda, o.mul(qdb, glab, ls + "qdg")}, 1, ls + "QD");
            gl_cur = o.mul(gla, glb, ls + "GL");
            frames.push_back({n2, cq, ck, dq});
            n_cur = n2; cq *= 2; ck *= 2;
        }
        const std::vector<uint64_t> per(n_cur, NH);
        auto us = n_cur == 1 ? std::vector<TensorId>{u_cur} : o.split(u_cur, 0, per, "us");
        auto ws = n_cur == 1 ? std::vector<TensorId>{w_cur} : o.split(w_cur, 0, per, "ws");
        auto kds = n_cur == 1 ? std::vector<TensorId>{kd_cur} : o.split(kd_cur, 0, per, "kds");
        auto gls = n_cur == 1 ? std::vector<TensorId>{gl_cur} : o.split(gl_cur, 0, per, "gls");
        TensorId S = ssm_in;
        std::vector<TensorId> sbs, deltas;
        for (uint64_t i = 0; i < n_cur; ++i) {
            auto is = "s" + std::to_string(i);
            auto Sb = o.cast(S, DType::BF16, is + "sb");
            sbs.push_back(Sb);
            auto db_i = o.sub(us[i], o.batch_gemm(ws[i], Sb, is + "ws", false, true, DType::BF16), is + "db");
            deltas.push_back(db_i);
            auto ds_i = o.batch_gemm(db_i, kds[i], is + "ds", true, false, DType::F32);
            S = o.add(o.mul(S, gls[i], is + "sg"), ds_i, is + "sn");
        }
        g.op("identity", {S}, {ssm_out});
        auto sb_all = n_cur == 1 ? sbs[0] : o.concat(sbs, 0, "sball");
        auto d_cur = n_cur == 1 ? deltas[0] : o.concat(deltas, 0, "dall");
        auto o_cur = o.batch_gemm(qd_cur, sb_all, "oi", false, true, DType::BF16);
        for (int lv = int(frames.size()) - 1; lv >= 0; --lv) {
            const auto& fr = frames[lv];
            const std::string ls = "u" + std::to_string(lv) + "_";
            auto osp = o.split(o_cur, 1, {fr.cq, fr.cq}, ls + "os");
            auto dsp = o.split(d_cur, 1, {fr.ck, fr.ck}, ls + "ds");
            auto ob_new = o.add(osp[1], o.batch_gemm(fr.dq, dsp[0], ls + "dqd", false, false, DType::BF16), ls + "ob");
            o_cur = o.reshape(o.concat({o.reshape(osp[0], {fr.n2, 1, NH, fr.cq, DV}, ls + "oa5"),
                                        o.reshape(ob_new, {fr.n2, 1, NH, fr.cq, DV}, ls + "ob5")}, 1, ls + "oc"),
                              {fr.n2 * 2 * NH, fr.cq, DV}, ls + "of");
            d_cur = o.reshape(o.concat({o.reshape(dsp[0], {fr.n2, 1, NH, fr.ck, DV}, ls + "da5"),
                                        o.reshape(dsp[1], {fr.n2, 1, NH, fr.ck, DV}, ls + "db5")}, 1, ls + "dc"),
                              {fr.n2 * 2 * NH, fr.ck, DV}, ls + "df");
        }
        auto o_fin = o.add(o_cur, o.batch_gemm(pintra, d_cur, "ointra", false, false, DType::BF16), "ofin");
        y_f32 = o.cast(o.reshape(o.transpose(o.reshape(o_fin, {NC, NH, 16, DV}, "o4"), {0, 2, 1, 3}, "ot"),
                                 {T, NH, DV}, "y3"), DType::F32, "gdp_y");
    } else {
        y_f32 = o.temp("gdp_y", DType::F32, {T, NH, DV});
        g.op("custom_m5_gdp_recur_f32_gaudi2", {ssm_in, qkv_c, db, a_log, dt_bias}, {ssm_out, y_f32});
    }

    const auto o_gated = o.temp("gdp_og", DType::BF16, {T, O_DIM});
    g.op("custom_m5_gdp_onorm_gaudi2", {y_f32, qkvg, o_norm}, {o_gated}, &cfg_.rms_norm_eps, sizeof(float));

    const auto attn_out = emit_lin_from_bf16(o, o_gated, "gdp.wo", T, H, O_DIM, "gdp_wo", fp8_dense_);
    const auto s_mid = o.temp("streams_mid", DType::BF16, {T, SW});
    g.op("custom_m5_wide_write_gaudi2", {s_in, attn_out, a_wl, a_rt}, {s_mid}, &cfg_.max_forget, sizeof(float));

    const auto s_final = build_ffn(o, s_mid, x_sc, x_sc_q, x_sc_s, T, ffn, fp8_dense_);
    bind_output(g, "streams_out", s_final);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mqa_pre_recipe(uint32_t T, bool need_iq, bool emit_moe_pre) {
    const std::string key = "m5_mqa_pre_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T)
                          + "_C" + std::to_string(cap_) + (need_iq ? "_iq" : "")
                          + (emit_moe_pre ? "_mp" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width();
    const uint64_t QKV_D = cfg_.heads * cfg_.head_dim + 2 * cfg_.kv_heads * cfg_.head_dim;  // 4608
    const uint64_t ID = cfg_.index_head_dim, INH = cfg_.index_heads;

    const auto s_in = g.input("streams_in", DType::BF16, {T, SW});
    const auto a_rl = g.input("attn.read_logit", DType::F32, {3});
    const auto a_nw = g.input("attn_norm.weight", DType::BF16, {H});
    const auto sc_rl = g.input("sc.read_logit", DType::F32, {3});
    const auto sc_nw = g.input("sc_norm.weight", DType::BF16, {H});
    const auto iwkw = g.input("idx.wkw", DType::BF16, {ID + INH, H});
    const auto ik_nw = g.input("idx.k_norm_w", DType::BF16, {ID});
    const auto ik_nb = g.input("idx.k_norm_b", DType::BF16, {ID});
    const auto rows = g.input("rows", DType::I32, {T});

    const auto x_attn = o.temp("x_attn", DType::BF16, {T, H});
    TensorId x_attn_q = kNoTensor, x_attn_s = kNoTensor;
    if (fp8_dense_) {
        x_attn_q = o.temp("x_attn_q", DType::F8, {T, H});
        x_attn_s = o.temp("x_attn_s", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_in, a_rl, a_nw}, {x_attn, x_attn_q, x_attn_s},
             &cfg_.rms_norm_eps, sizeof(float));
    } else {
        g.op("custom_m5_wide_read_norm_gaudi2", {s_in, a_rl, a_nw}, {x_attn}, &cfg_.rms_norm_eps, sizeof(float));
    }

    const auto x_sc = emit_moe_pre ? o.temp("x_sc", DType::BF16, {T, H})
                                   : g.input("x_sc_out", DType::BF16, {T, H});
    TensorId x_sc_q = kNoTensor, x_sc_s = kNoTensor;
    if (fp8_dense_) {
        x_sc_q = emit_moe_pre ? o.temp("x_sc_q", DType::F8, {T, H})
                              : g.input("x_sc_q_out", DType::F8, {T, H});
        x_sc_s = emit_moe_pre ? o.temp("x_sc_s", DType::F32, {T, 1})
                              : g.input("x_sc_s_out", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc, x_sc_q, x_sc_s},
             &cfg_.rms_norm_eps, sizeof(float));
    } else {
        g.op("custom_m5_wide_read_norm_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc}, &cfg_.rms_norm_eps, sizeof(float));
    }
    if (emit_moe_pre) {
        const uint64_t E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent;
        const auto lat = fp8_dense_
            ? emit_fp8_gemm(o, x_sc_q, x_sc_s, "moe.down", T, L, H, "moe_down")
            : o.linear_bf16(x_sc, g.input("moe.down", DType::BF16, {L, H}), "moe_down");
        bind_output(g, "lat_out", lat);

        const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
        g.gemm(o.cast(x_sc, DType::F32, "x_sc_f32"), g.input("moe.gate", DType::F32, {E, H}), r_logits, false, true);
        const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
        const auto top_rw  = o.temp("top_rw",  DType::F32, {T, J});
        g.op("custom_m5_route512_gaudi2", {r_logits, g.input("moe.bias", DType::F32, {E})},
             {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));
        bind_output(g, "idx_out", top_idx);
        bind_output(g, "rw_out", top_rw);
    }

    const auto qkv = fp8_dense_ ? emit_fp8_gemm(o, x_attn_q, x_attn_s, "mqa.wqkv", T, QKV_D, H, "mqa_qkv")
                                : o.linear_bf16(x_attn, g.input("mqa.wqkv", DType::BF16, {QKV_D, H}), "mqa_qkv");
    bind_output(g, "qkv_out", qkv);

    const auto ikw = o.linear_bf16(x_attn, iwkw, "idx_kw");
    bind_output(g, "ikw_out", ikw);

    const auto ik = o.temp("idx_k", DType::BF16, {T, ID});
    g.op("custom_m5_layernorm_gaudi2", {ikw, ik_nw, ik_nb}, {ik}, &cfg_.indexer_norm_eps, sizeof(float));

    const auto kc = g.input("k_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto vc = g.input("v_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto ikc = g.input("ik_cache", DType::BF16, {cap_, ID});
    g.op("custom_m5_kv_commit_gaudi2", {qkv, ik, rows}, {kc, vc, ikc});

    if (need_iq) {
        const auto iq_nw = g.input("idx.q_norm_w", DType::BF16, {H});
        const auto iq_nb = g.input("idx.q_norm_b", DType::BF16, {H});
        const auto iwq = g.input("idx.wq", DType::BF16, {INH * ID, H});
        const auto q_in = o.temp("idx_qin", DType::BF16, {T, H});
        g.op("custom_m5_layernorm_gaudi2", {x_attn, iq_nw, iq_nb}, {q_in}, &cfg_.indexer_norm_eps, sizeof(float));
        const auto iq = o.linear_bf16(q_in, iwq, "idx_q");
        bind_output(g, "iq_out", o.reshape(iq, {T, INH, ID}, "iq3"));
    }

    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mqa_post_dense_recipe(uint32_t T, uint32_t Sb, M5FfnKind ffn) {
    const std::string key = "m5_mqa_dn_" + std::string(ffn_tag(ffn)) + (fp8_dense_ ? "_f8_" : "_bf_")
                          + "T" + std::to_string(T) + "_S" + std::to_string(Sb);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width(), NH = cfg_.heads, D = cfg_.head_dim;
    const uint64_t QKV_D = NH * D + 2 * D;

    const auto s_in = g.input("streams_in", DType::BF16, {T, SW});
    const auto x_sc = (ffn == M5FfnKind::MoE) ? g.input("x_sc_in", DType::BF16, {T, H}) : kNoTensor;
    const auto x_sc_q = (ffn == M5FfnKind::MoE && fp8_dense_) ? g.input("x_sc_q_in", DType::F8, {T, H}) : kNoTensor;
    const auto x_sc_s = (ffn == M5FfnKind::MoE && fp8_dense_) ? g.input("x_sc_s_in", DType::F32, {T, 1}) : kNoTensor;
    const auto qkv = g.input("qkv_in", DType::BF16, {T, QKV_D});
    const auto kc = g.input("k_cache", DType::BF16, {Sb, D});
    const auto vc = g.input("v_cache", DType::BF16, {Sb, D});
    const auto pos0 = g.input("pos0", DType::I32, {1});
    const auto dummy_top = g.input("dummy_top", DType::I32, {T, 1});
    const auto a_wl = g.input("attn.write_logit", DType::F32, {3});
    const auto a_rt = g.input("attn.ret_logit", DType::F32, {3});

    const auto q_flat = o.split(qkv, 1, {NH * D, 2 * D}, "qsp")[0];
    const auto q4 = o.reshape(o.transpose(o.reshape(q_flat, {T, NH, D}, "q3"), {1, 0, 2}, "qt"), {1, NH, T, D}, "q4");
    const auto k4 = o.reshape(kc, {1, 1, Sb, D}, "k4");
    const auto v4 = o.reshape(vc, {1, 1, Sb, D}, "v4");

    const auto mask2 = o.temp("mask2", DType::BF16, {T, Sb});
    const int32_t use_topk = 0;
    g.op("custom_m5_mqa_mask_gaudi2", {dummy_top, pos0}, {mask2}, &use_topk, sizeof(int32_t));
    const auto mask4 = o.reshape(mask2, {1, 1, T, Sb}, "mask4");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    const auto oh = o.temp("sdpa_o", DType::BF16, {1, NH, T, D});
    std::vector<TensorId> ins = {q4, k4, v4, mask4, kNoTensor};
    for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
    g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));

    const auto att = o.reshape(o.transpose(o.reshape(oh, {NH, T, D}, "o3"), {1, 0, 2}, "ot"), {T, NH * D}, "att");
    const auto attn_out = emit_lin_from_bf16(o, att, "mqa.wo", T, H, NH * D, "mqa_wo", fp8_dense_);
    const auto s_mid = o.temp("streams_mid", DType::BF16, {T, SW});
    g.op("custom_m5_wide_write_gaudi2", {s_in, attn_out, a_wl, a_rt}, {s_mid}, &cfg_.max_forget, sizeof(float));

    const auto s_final = build_ffn(o, s_mid, x_sc, x_sc_q, x_sc_s, T, ffn, fp8_dense_);
    bind_output(g, "streams_out", s_final);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mqa_post_sparse_decode_recipe(uint32_t Sb, M5FfnKind ffn) {
    const std::string key = "m5_mqa_spdec_" + std::string(ffn_tag(ffn)) + (fp8_dense_ ? "_f8_" : "_bf_")
                          + "S" + std::to_string(Sb) + "_C" + std::to_string(cap_);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width(), NH = cfg_.heads, D = cfg_.head_dim;
    const uint64_t QKV_D = NH * D + 2 * D, ID = cfg_.index_head_dim, INH = cfg_.index_heads;
    const uint32_t KTOP = cfg_.index_topk;

    const auto s_in = g.input("streams_in", DType::BF16, {1, SW});
    const auto x_sc = g.input("x_sc_in", DType::BF16, {1, H});
    const auto x_sc_q = fp8_dense_ ? g.input("x_sc_q_in", DType::F8, {1, H}) : kNoTensor;
    const auto x_sc_s = fp8_dense_ ? g.input("x_sc_s_in", DType::F32, {1, 1}) : kNoTensor;
    const auto qkv = g.input("qkv_in", DType::BF16, {1, QKV_D});
    const auto ikw = g.input("ikw_in", DType::BF16, {1, ID + INH});
    const auto iq = g.input("iq_in", DType::BF16, {1, INH, ID});
    const auto ikc = g.input("ik_cache", DType::BF16, {Sb, ID});
    const auto kc_all = g.input("k_cache", DType::BF16, {cap_, D});
    const auto vc_all = g.input("v_cache", DType::BF16, {cap_, D});
    const auto pos0 = g.input("pos0", DType::I32, {1});
    const auto a_wl = g.input("attn.write_logit", DType::F32, {3});
    const auto a_rt = g.input("attn.ret_logit", DType::F32, {3});

    const auto sc4 = o.reshape(o.linear_bf16(o.reshape(iq, {INH, ID}, "iq2"), ikc, "isc", DType::F32),
                               {1, INH, Sb}, "sc4");
    const auto isc = o.temp("isc_f32", DType::F32, {1, Sb});
    const float w_scale = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));
    g.op("custom_m5_idx_score_gaudi2", {sc4, ikw, pos0}, {isc}, &w_scale, sizeof(float));

    const auto [top_v, top_i2] = o.topk(isc, KTOP, "itopk");
    (void)top_v;
    const auto top_i = o.reshape(top_i2, {KTOP}, "topi1");

    const auto k_sel = o.temp("k_sel", DType::BF16, {KTOP, D});
    const auto v_sel = o.temp("v_sel", DType::BF16, {KTOP, D});
    g.op("custom_m5_mqa_gather_kv_gaudi2", {top_i, kc_all, vc_all}, {k_sel, v_sel});

    const auto q_flat = o.split(qkv, 1, {NH * D, 2 * D}, "qsp")[0];
    const auto q4 = o.reshape(o.transpose(o.reshape(q_flat, {1, NH, D}, "q3"), {1, 0, 2}, "qt"), {1, NH, 1, D}, "q4");
    const auto k4 = o.reshape(k_sel, {1, 1, KTOP, D}, "k4");
    const auto v4 = o.reshape(v_sel, {1, 1, KTOP, D}, "v4");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    const auto oh = o.temp("sdpa_o", DType::BF16, {1, NH, 1, D});
    std::vector<TensorId> ins = {q4, k4, v4, kNoTensor, kNoTensor};
    for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
    g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));

    const auto att = o.reshape(o.transpose(o.reshape(oh, {NH, 1, D}, "o3"), {1, 0, 2}, "ot"), {1, NH * D}, "att");
    const auto attn_out = emit_lin_from_bf16(o, att, "mqa.wo", 1, H, NH * D, "mqa_wo", fp8_dense_);
    const auto s_mid = o.temp("streams_mid", DType::BF16, {1, SW});
    g.op("custom_m5_wide_write_gaudi2", {s_in, attn_out, a_wl, a_rt}, {s_mid}, &cfg_.max_forget, sizeof(float));

    const auto s_final = build_ffn(o, s_mid, x_sc, x_sc_q, x_sc_s, 1, ffn, fp8_dense_);
    bind_output(g, "streams_out", s_final);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mqa_post_sparse_prefill_recipe(uint32_t T, uint32_t Sb, M5FfnKind ffn) {
    const std::string key = "m5_mqa_sppf2_" + std::string(ffn_tag(ffn)) + (fp8_dense_ ? "_f8_" : "_bf_")
                          + "T" + std::to_string(T) + "_S" + std::to_string(Sb);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width(), NH = cfg_.heads, D = cfg_.head_dim;
    const uint64_t QKV_D = NH * D + 2 * D, ID = cfg_.index_head_dim, INH = cfg_.index_heads;
    const uint32_t KTOP = cfg_.index_topk;

    const auto s_in = g.input("streams_in", DType::BF16, {T, SW});
    const auto x_sc = (ffn == M5FfnKind::MoE) ? g.input("x_sc_in", DType::BF16, {T, H}) : kNoTensor;
    const auto x_sc_q = (ffn == M5FfnKind::MoE && fp8_dense_) ? g.input("x_sc_q_in", DType::F8, {T, H}) : kNoTensor;
    const auto x_sc_s = (ffn == M5FfnKind::MoE && fp8_dense_) ? g.input("x_sc_s_in", DType::F32, {T, 1}) : kNoTensor;
    const auto qkv = g.input("qkv_in", DType::BF16, {T, QKV_D});
    const auto ikw = g.input("ikw_in", DType::BF16, {T, ID + INH});
    const auto iq = g.input("iq_in", DType::BF16, {T, INH, ID});
    const auto ikc = g.input("ik_cache", DType::BF16, {Sb, ID});
    const auto kc = g.input("k_cache", DType::BF16, {Sb, D});
    const auto vc = g.input("v_cache", DType::BF16, {Sb, D});
    const auto pos0 = g.input("pos0", DType::I32, {1});
    const auto a_wl = g.input("attn.write_logit", DType::F32, {3});
    const auto a_rt = g.input("attn.ret_logit", DType::F32, {3});

    const auto sc4 = o.reshape(o.linear_bf16(o.reshape(iq, {T * INH, ID}, "iq2"), ikc, "isc", DType::F32),
                               {T, INH, Sb}, "sc4");
    const auto isc = o.temp("isc_f32", DType::F32, {T, Sb});
    const float w_scale = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));
    g.op("custom_m5_idx_score_gaudi2", {sc4, ikw, pos0}, {isc}, &w_scale, sizeof(float));

    const auto mask2 = o.temp("mask2", DType::BF16, {T, Sb});
    const int32_t ktop_i32 = int32_t(KTOP);
    g.op("custom_m5_mqa_sparse_mask_gaudi2", {isc, pos0}, {mask2}, &ktop_i32, sizeof(int32_t));
    const auto mask4 = o.reshape(mask2, {1, 1, T, Sb}, "mask4");

    const auto q_flat = o.split(qkv, 1, {NH * D, 2 * D}, "qsp")[0];
    const auto q4 = o.reshape(o.transpose(o.reshape(q_flat, {T, NH, D}, "q3"), {1, 0, 2}, "qt"), {1, NH, T, D}, "q4");
    const auto k4 = o.reshape(kc, {1, 1, Sb, D}, "k4");
    const auto v4 = o.reshape(vc, {1, 1, Sb, D}, "v4");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    const auto oh = o.temp("sdpa_o", DType::BF16, {1, NH, T, D});
    std::vector<TensorId> ins = {q4, k4, v4, mask4, kNoTensor};
    for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
    g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));

    const auto att = o.reshape(o.transpose(o.reshape(oh, {NH, T, D}, "o3"), {1, 0, 2}, "ot"), {T, NH * D}, "att");
    const auto attn_out = emit_lin_from_bf16(o, att, "mqa.wo", T, H, NH * D, "mqa_wo", fp8_dense_);
    const auto s_mid = o.temp("streams_mid", DType::BF16, {T, SW});
    g.op("custom_m5_wide_write_gaudi2", {s_in, attn_out, a_wl, a_rt}, {s_mid}, &cfg_.max_forget, sizeof(float));

    const auto s_final = build_ffn(o, s_mid, x_sc, x_sc_q, x_sc_s, T, ffn, fp8_dense_);
    bind_output(g, "streams_out", s_final);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::head_recipe(uint32_t T, bool argmax_only, bool export_h_final, bool all_rows) {
    const bool use_fp8_lm = fp8_lm_ && has_fp8("lm_head.weight");
    const std::string key = "m5_head_T" + std::to_string(T)
                          + (argmax_only ? "_am" : "_lg")
                          + (export_h_final ? "_hf" : "")
                          + (all_rows ? "_all" : "")
                          + (use_fp8_lm ? "_f8" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const auto s_in = g.input("streams_in", DType::BF16, {T, cfg_.streams_width()});
    const auto ro_rl = g.input("wide_readout.read_logit", DType::F32, {3});
    const auto norm_w = g.input("norm.weight", DType::BF16, {cfg_.hidden});

    const uint64_t R = all_rows ? uint64_t(T) : 1ull;
    const TensorId sel_s = (all_rows || T == 1) ? s_in : o.split(s_in, 0, {T - 1, 1}, "last_sp")[1];
    const auto h_final = o.temp("h_final", DType::BF16, {R, cfg_.hidden});
    g.op("custom_m5_wide_read_norm_gaudi2", {sel_s, ro_rl, norm_w}, {h_final}, &cfg_.rms_norm_eps, sizeof(float));
    if (export_h_final) bind_output(g, "h_final_out", h_final);

    if (all_rows && !argmax_only && T > kMaxSpecT) {
        // Prefill h_final-only readout (for MTP KV cache sync) + last-row logits
        const auto h_last = o.split(h_final, 0, {T - 1, 1}, "hlast_sp")[1];
        const auto logits = emit_lin_from_bf16(o, h_last, "lm_head.weight", 1, cfg_.vocab, cfg_.hidden,
                                               "lm_head", use_fp8_lm, DType::F32);
        bind_output(g, "logits_out", logits);
    } else if (all_rows && argmax_only && T > kMaxSpecT) {
        const auto h_last = o.split(h_final, 0, {T - 1, 1}, "hlast_sp")[1];
        const auto logits = emit_lin_from_bf16(o, h_last, "lm_head.weight", 1, cfg_.vocab, cfg_.hidden,
                                               "lm_head", use_fp8_lm, DType::F32);
        bind_output(g, "argmax_out", o.argmax(logits, "argmax"));
    } else {
        const auto logits = emit_lin_from_bf16(o, h_final, "lm_head.weight", R, cfg_.vocab, cfg_.hidden,
                                               "lm_head", use_fp8_lm, DType::F32);
        if (argmax_only) bind_output(g, "argmax_out", o.argmax(logits, "argmax"));
        else bind_output(g, "logits_out", logits);
    }
    return *(recipes_[key] = g.compile(key));
}

// ---- Split MoE Pre/Post Recipes for Direct Rolling-SRAM MXFP4 Prefill MoE (T >= 128) ----

Recipe& Mistral5::moe_pre_recipe(uint32_t T) {
    const std::string key = "m5_moe_pre_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width();
    const uint64_t E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent;

    const auto s_in  = g.input("streams_in", DType::BF16, {T, SW});
    const auto sc_rl = g.input("sc.read_logit", DType::F32, {3});
    const auto sc_nw = g.input("sc_norm.weight", DType::BF16, {H});
    const auto x_sc  = o.temp("x_sc", DType::BF16, {T, H});
    TensorId lat = kNoTensor;
    if (fp8_dense_) {
        const auto xq = o.temp("x_sc_q", DType::F8, {T, H});
        const auto xs = o.temp("x_sc_s", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc, xq, xs}, &cfg_.rms_norm_eps, sizeof(float));
        lat = emit_fp8_gemm(o, xq, xs, "moe.down", T, L, H, "moe_down");
    } else {
        g.op("custom_m5_wide_read_norm_gaudi2", {s_in, sc_rl, sc_nw}, {x_sc}, &cfg_.rms_norm_eps, sizeof(float));
        lat = o.linear_bf16(x_sc, g.input("moe.down", DType::BF16, {L, H}), "moe_down");
    }
    bind_output(g, "lat_out", lat);

    const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
    g.gemm(o.cast(x_sc, DType::F32, "x_sc_f32"), g.input("moe.gate", DType::F32, {E, H}), r_logits, false, true);
    const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
    const auto top_rw  = o.temp("top_rw",  DType::F32, {T, J});
    g.op("custom_m5_route512_gaudi2", {r_logits, g.input("moe.bias", DType::F32, {E})},
         {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));
    bind_output(g, "idx_out", top_idx);
    bind_output(g, "rw_out", top_rw);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::moe_post_recipe(uint32_t T) {
    const std::string key = "m5_moe_post_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, SW = cfg_.streams_width(), L = cfg_.moe_latent, SF = cfg_.shared_inter;

    const auto s_mid  = g.input("streams_in", DType::BF16, {T, SW});
    const auto comb   = g.input("comb_in", DType::BF16, {T, L});
    const auto ffn_rl = g.input("ffn.read_logit", DType::F32, {3});
    const auto ffn_wl = g.input("ffn.write_logit", DType::F32, {3});
    const auto ffn_rt = g.input("ffn.ret_logit", DType::F32, {3});
    const auto ffn_nw = g.input("ffn_norm.weight", DType::BF16, {H});

    const auto routed_out = emit_lin_from_bf16(o, comb, "moe.up", T, H, L, "moe_up", fp8_dense_);
    TensorId shared_out = kNoTensor;
    if (fp8_dense_) {
        const auto xf  = o.temp("x_ffn", DType::BF16, {T, H});
        const auto xfq = o.temp("x_ffn_q", DType::F8, {T, H});
        const auto xfs = o.temp("x_ffn_s", DType::F32, {T, 1});
        g.op("custom_m5_wide_read_norm_f8_gaudi2", {s_mid, ffn_rl, ffn_nw}, {xf, xfq, xfs}, &cfg_.rms_norm_eps, sizeof(float));
        const auto sh_h1 = emit_fp8_gemm(o, xfq, xfs, "sh.w1", T, SF, H, "sh_w1");
        const auto sh_aq = o.temp("sh_aq", DType::F8, {T, SF});
        const auto sh_as = o.temp("sh_as", DType::F32, {T, 1});
        g.op("custom_m5_clamped_relu2_f8_gaudi2", {sh_h1}, {sh_aq, sh_as}, &cfg_.clamp_scale, sizeof(float));
        shared_out = emit_fp8_gemm(o, sh_aq, sh_as, "sh.w2", T, H, SF, "sh_w2");
    } else {
        const auto xf = o.temp("x_ffn", DType::BF16, {T, H});
        g.op("custom_m5_wide_read_norm_gaudi2", {s_mid, ffn_rl, ffn_nw}, {xf}, &cfg_.rms_norm_eps, sizeof(float));
        const auto sh_h1  = o.linear_bf16(xf, g.input("sh.w1", DType::BF16, {SF, H}), "sh_w1");
        const auto sh_act = o.temp("sh_act", DType::BF16, {T, SF});
        g.op("custom_m5_clamped_relu2_gaudi2", {sh_h1}, {sh_act}, &cfg_.clamp_scale, sizeof(float));
        shared_out = o.linear_bf16(sh_act, g.input("sh.w2", DType::BF16, {H, SF}), "sh_w2");
    }
    const auto ffn_out = o.add(routed_out, shared_out, "moe_sum");
    const auto s_out   = o.temp("streams_out_t", DType::BF16, {T, SW});
    g.op("custom_m5_wide_write_gaudi2", {s_mid, ffn_out, ffn_wl, ffn_rt}, {s_out}, &cfg_.max_forget, sizeof(float));
    bind_output(g, "streams_out", s_out);
    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mtp_moe_pre_recipe(uint32_t T) {
    const std::string key = "m5_mtp_mpre_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent;
    const auto x_sc = g.input("x_sc_in", DType::BF16, {T, H});
    const auto lat  = emit_lin_from_bf16(o, x_sc, "MTP.L0.moe.down", T, L, H, "mtp_down", fp8_dense_);
    bind_output(g, "lat_out", lat);

    const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
    g.gemm(o.cast(x_sc, DType::F32, "x_sc_f32"), g.input("MTP.L0.moe.gate", DType::F32, {E, H}), r_logits, false, true);
    const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
    const auto top_rw  = o.temp("top_rw",  DType::F32, {T, J});
    g.op("custom_m5_route512_gaudi2", {r_logits, g.input("MTP.L0.moe.bias", DType::F32, {E})},
         {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));
    bind_output(g, "idx_out", top_idx);
    bind_output(g, "rw_out", top_rw);
    return *(recipes_[key] = g.compile(key));
}

// ---- Built-in 3-Step MTP Drafter Recipes (`mtp_layers.0`) ----

Recipe& Mistral5::mtp_pre_recipe(uint32_t T, bool need_iq) {
    const std::string key = "m5_mtp_pre_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T)
                          + "_C" + std::to_string(cap_) + (need_iq ? "_iq" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, QKV_D = cfg_.heads * cfg_.head_dim + 2 * cfg_.kv_heads * cfg_.head_dim;
    const uint64_t ID = cfg_.index_head_dim, INH = cfg_.index_heads;

    const auto tok = g.input("tokens", DType::I32, {T});
    const auto h_in = g.input("h_in", DType::BF16, {T, H});
    const auto emb = g.input("embed.weight", DType::BF16, {cfg_.vocab, H});
    const auto ne = g.input("MTP.norm_e", DType::BF16, {H});
    const auto nh = g.input("MTP.norm_h", DType::BF16, {H});
    const auto anw = g.input("MTP.L0.attn_norm.weight", DType::BF16, {H});
    const auto snw = g.input("MTP.L0.sc_norm.weight", DType::BF16, {H});
    const auto iwkw = g.input("MTP.L0.idx.wkw", DType::BF16, {ID + INH, H});
    const auto ik_nw = g.input("MTP.L0.idx.k_norm_w", DType::BF16, {ID});
    const auto ik_nb = g.input("MTP.L0.idx.k_norm_b", DType::BF16, {ID});
    const auto rows = g.input("rows", DType::I32, {T});

    // Megatron MTP input projection: cat(RMSNorm(embed, norm_e), RMSNorm(h, norm_h)) -> linear [H, 2*H]
    const auto e = o.gather_rows(emb, tok, "mtp_emb");
    const auto e_n = o.rms_norm(e, ne, cfg_.rms_norm_eps, false, "mtp_ne");
    const auto h_n = o.rms_norm(h_in, nh, cfg_.rms_norm_eps, false, "mtp_nh");
    const auto eh = o.concat({e_n, h_n}, 1, "mtp_eh");
    const auto x = emit_lin_from_bf16(o, eh, "MTP.linear", T, H, 2 * H, "mtp_lin", fp8_dense_);
    bind_output(g, "res_out", x);

    const auto x_attn = o.rms_norm(x, anw, cfg_.rms_norm_eps, false, "mtp_xa");
    const auto x_sc = o.rms_norm(x, snw, cfg_.rms_norm_eps, false, "mtp_xsc");
    bind_output(g, "x_sc_out", x_sc);

    const auto qkv = emit_lin_from_bf16(o, x_attn, "MTP.L0.mqa.wqkv", T, QKV_D, H, "mtp_qkv", fp8_dense_);
    bind_output(g, "qkv_out", qkv);

    const auto ikw = o.linear_bf16(x_attn, iwkw, "mtp_ikw");
    bind_output(g, "ikw_out", ikw);

    const auto ik = o.temp("mtp_ik", DType::BF16, {T, ID});
    g.op("custom_m5_layernorm_gaudi2", {ikw, ik_nw, ik_nb}, {ik}, &cfg_.indexer_norm_eps, sizeof(float));

    const auto kc = g.input("k_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto vc = g.input("v_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto ikc = g.input("ik_cache", DType::BF16, {cap_, ID});
    g.op("custom_m5_kv_commit_gaudi2", {qkv, ik, rows}, {kc, vc, ikc});

    if (need_iq) {
        const auto iq_nw = g.input("MTP.L0.idx.q_norm_w", DType::BF16, {H});
        const auto iq_nb = g.input("MTP.L0.idx.q_norm_b", DType::BF16, {H});
        const auto iwq = g.input("MTP.L0.idx.wq", DType::BF16, {INH * ID, H});
        const auto q_in = o.temp("mtp_iqin", DType::BF16, {T, H});
        g.op("custom_m5_layernorm_gaudi2", {x_attn, iq_nw, iq_nb}, {q_in}, &cfg_.indexer_norm_eps, sizeof(float));
        const auto iq = o.linear_bf16(q_in, iwq, "mtp_iq");
        bind_output(g, "iq_out", o.reshape(iq, {T, INH, ID}, "mtp_iq3"));
    }

    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mtp_kv_sync_recipe(uint32_t T) {
    // Lean KV-commit-only MTP recipe: skips MoE, MQA attention, shared FFN, and extra outputs!
    // Used by sync_mtp_after_prefill (1 single launch for full prefill chunk T with rows[T-1]=-1)
    // and any KV-only sync when h_out / logits are unused.
    const std::string key = "m5_mtp_kvsync_" + std::string(fp8_dense_ ? "f8_" : "bf_") + "T" + std::to_string(T)
                          + "_C" + std::to_string(cap_);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, QKV_D = cfg_.heads * cfg_.head_dim + 2 * cfg_.kv_heads * cfg_.head_dim;
    const uint64_t ID = cfg_.index_head_dim, INH = cfg_.index_heads;

    const auto tok = g.input("tokens", DType::I32, {T});
    const auto h_in = g.input("h_in", DType::BF16, {T, H});
    const auto emb = g.input("embed.weight", DType::BF16, {cfg_.vocab, H});
    const auto ne = g.input("MTP.norm_e", DType::BF16, {H});
    const auto nh = g.input("MTP.norm_h", DType::BF16, {H});
    const auto anw = g.input("MTP.L0.attn_norm.weight", DType::BF16, {H});
    const auto iwkw = g.input("MTP.L0.idx.wkw", DType::BF16, {ID + INH, H});
    const auto ik_nw = g.input("MTP.L0.idx.k_norm_w", DType::BF16, {ID});
    const auto ik_nb = g.input("MTP.L0.idx.k_norm_b", DType::BF16, {ID});
    const auto rows = g.input("rows", DType::I32, {T});

    const auto e = o.gather_rows(emb, tok, "mtp_emb");
    const auto e_n = o.rms_norm(e, ne, cfg_.rms_norm_eps, false, "mtp_ne");
    const auto h_n = o.rms_norm(h_in, nh, cfg_.rms_norm_eps, false, "mtp_nh");
    const auto eh = o.concat({e_n, h_n}, 1, "mtp_eh");
    const auto x = emit_lin_from_bf16(o, eh, "MTP.linear", T, H, 2 * H, "mtp_lin", fp8_dense_);

    const auto x_attn = o.rms_norm(x, anw, cfg_.rms_norm_eps, false, "mtp_xa");
    const auto qkv = emit_lin_from_bf16(o, x_attn, "MTP.L0.mqa.wqkv", T, QKV_D, H, "mtp_qkv", fp8_dense_);
    const auto ikw = o.linear_bf16(x_attn, iwkw, "mtp_ikw");
    const auto ik = o.temp("mtp_ik", DType::BF16, {T, ID});
    g.op("custom_m5_layernorm_gaudi2", {ikw, ik_nw, ik_nb}, {ik}, &cfg_.indexer_norm_eps, sizeof(float));

    const auto kc = g.input("k_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto vc = g.input("v_cache", DType::BF16, {cap_, cfg_.head_dim});
    const auto ikc = g.input("ik_cache", DType::BF16, {cap_, ID});
    g.op("custom_m5_kv_commit_gaudi2", {qkv, ik, rows}, {kc, vc, ikc});

    return *(recipes_[key] = g.compile(key));
}

Recipe& Mistral5::mtp_post_recipe(uint32_t T, uint32_t Sb, bool sparse, bool want_argmax, bool ext_moe) {
    const bool use_fp8_lm = has_fp8("lm_head.weight");  // Lossless for MTP drafter (verified by target BF16!)
    const std::string key = "m5_mtp_post2_" + std::string(fp8_dense_ ? "f8_" : "bf_")
                          + (sparse ? "sp_" : "dn_") + (want_argmax ? "am_" : "no_") + (ext_moe ? "ex_" : "")
                          + "T" + std::to_string(T) + "_S" + std::to_string(Sb) + "_C" + std::to_string(cap_);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;

    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, NH = cfg_.heads, D = cfg_.head_dim;
    const uint64_t QKV_D = NH * D + 2 * D, ID = cfg_.index_head_dim, INH = cfg_.index_heads;
    const uint64_t E = cfg_.experts, J = cfg_.topk, L = cfg_.moe_latent, F = cfg_.moe_inter;
    const uint64_t KS = (T <= 4) ? 4ull : 1ull;
    const uint32_t KTOP = cfg_.index_topk;

    const auto res_in = g.input("res_in", DType::BF16, {T, H});
    const auto x_sc = ext_moe ? kNoTensor : g.input("x_sc_in", DType::BF16, {T, H});
    const auto qkv = g.input("qkv_in", DType::BF16, {T, QKV_D});
    const auto pos0 = g.input("pos0", DType::I32, {1});

    const auto q_flat = o.split(qkv, 1, {NH * D, 2 * D}, "qsp")[0];
    const auto q4 = o.reshape(o.transpose(o.reshape(q_flat, {T, NH, D}, "q3"), {1, 0, 2}, "qt"), {1, NH, T, D}, "q4");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;
    const auto oh = o.temp("sdpa_o", DType::BF16, {1, NH, T, D});

    if (sparse && T == 1) {
        const auto ikw = g.input("ikw_in", DType::BF16, {1, ID + INH});
        const auto iq = g.input("iq_in", DType::BF16, {1, INH, ID});
        const auto ikc = g.input("ik_cache", DType::BF16, {Sb, ID});
        const auto kc_all = g.input("k_cache", DType::BF16, {cap_, D});
        const auto vc_all = g.input("v_cache", DType::BF16, {cap_, D});
        const auto sc4 = o.reshape(o.linear_bf16(o.reshape(iq, {INH, ID}, "iq2"), ikc, "isc", DType::F32),
                                   {1, INH, Sb}, "sc4");
        const auto isc = o.temp("isc_f32", DType::F32, {1, Sb});
        const float w_scale = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));
        g.op("custom_m5_idx_score_gaudi2", {sc4, ikw, pos0}, {isc}, &w_scale, sizeof(float));
        const auto [tv, ti2] = o.topk(isc, KTOP, "itopk"); (void)tv;
        const auto k_sel = o.temp("k_sel", DType::BF16, {KTOP, D});
        const auto v_sel = o.temp("v_sel", DType::BF16, {KTOP, D});
        g.op("custom_m5_mqa_gather_kv_gaudi2", {o.reshape(ti2, {KTOP}, "ti1"), kc_all, vc_all}, {k_sel, v_sel});
        std::vector<TensorId> ins = {q4, o.reshape(k_sel, {1, 1, KTOP, D}, "k4"), o.reshape(v_sel, {1, 1, KTOP, D}, "v4"), kNoTensor, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
    } else {
        const auto mask2 = o.temp("mask2", DType::BF16, {T, Sb});
        if (sparse) {
            const auto ikw = g.input("ikw_in", DType::BF16, {T, ID + INH});
            const auto iq = g.input("iq_in", DType::BF16, {T, INH, ID});
            const auto ikc = g.input("ik_cache", DType::BF16, {Sb, ID});
            const auto sc4 = o.reshape(o.linear_bf16(o.reshape(iq, {T * INH, ID}, "iq2"), ikc, "isc", DType::F32),
                                       {T, INH, Sb}, "sc4");
            const auto isc = o.temp("isc_f32", DType::F32, {T, Sb});
            const float w_scale = float(1.0 / (std::sqrt(double(ID)) * std::sqrt(double(INH))));
            g.op("custom_m5_idx_score_gaudi2", {sc4, ikw, pos0}, {isc}, &w_scale, sizeof(float));
            const int32_t ktop_i32 = int32_t(KTOP);
            g.op("custom_m5_mqa_sparse_mask_gaudi2", {isc, pos0}, {mask2}, &ktop_i32, sizeof(int32_t));
        } else {
            const auto dummy_top = g.input("dummy_top", DType::I32, {T, 1});
            const int32_t utk = 0;
            g.op("custom_m5_mqa_mask_gaudi2", {dummy_top, pos0}, {mask2}, &utk, sizeof(int32_t));
        }
        const auto kc = g.input("k_cache", DType::BF16, {Sb, D});
        const auto vc = g.input("v_cache", DType::BF16, {Sb, D});
        std::vector<TensorId> ins = {q4, o.reshape(kc, {1, 1, Sb, D}, "k4"), o.reshape(vc, {1, 1, Sb, D}, "v4"),
                                     o.reshape(mask2, {1, 1, T, Sb}, "m4"), kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
    }

    const auto att = o.reshape(o.transpose(o.reshape(oh, {NH, T, D}, "o3"), {1, 0, 2}, "ot"), {T, NH * D}, "att");
    const auto attn_out = emit_lin_from_bf16(o, att, "MTP.L0.mqa.wo", T, H, NH * D, "mtp_wo", fp8_dense_);
    const auto res_mid = o.add(res_in, attn_out, "mtp_res_mid");
    const auto x_ffn = o.rms_norm(res_mid, g.input("MTP.L0.ffn_norm.weight", DType::BF16, {H}),
                                  cfg_.rms_norm_eps, false, "mtp_xf");

    // Shortcut Latent MXFP4 MoE + Shared Expert
    TensorId comb = kNoTensor;
    if (ext_moe) {
        comb = g.input("comb_in", DType::BF16, {T, L});
    } else {
        const auto r_logits = o.temp("r_logits", DType::F32, {T, E});
        g.gemm(o.cast(x_sc, DType::F32, "x_sc_f32"), g.input("MTP.L0.moe.gate", DType::F32, {E, H}), r_logits, false, true);
        const auto top_idx = o.temp("top_idx", DType::I32, {T, J});
        const auto top_rw = o.temp("top_rw", DType::F32, {T, J});
        g.op("custom_m5_route512_gaudi2", {r_logits, g.input("MTP.L0.moe.bias", DType::F32, {E})},
             {top_idx, top_rw}, &cfg_.routed_scale, sizeof(float));

        const auto lat = emit_lin_from_bf16(o, x_sc, "MTP.L0.moe.down", T, L, H, "mtp_down", fp8_dense_);
        const auto act = o.temp("moe_act", DType::BF16, {T, J, F});
        g.op("custom_m5_moe_up_mxfp4_gaudi2",
             {lat, top_idx, g.input("MTP.L0.moe.w1.wq", DType::U8, {E, L / 2, F}),
              g.input("MTP.L0.moe.w1.bs", DType::U8, {E, L / 32, F})},
             {act}, &cfg_.clamp_scale, sizeof(float));
        const auto ys = o.temp("moe_ys", DType::BF16, {T, J * KS, L});
        g.op("custom_m5_moe_dn_mxfp4_gaudi2",
             {act, top_idx, g.input("MTP.L0.moe.w2.wq", DType::U8, {E, F / 2, L}),
              g.input("MTP.L0.moe.w2.bs", DType::U8, {E, F / 32, L})},
             {ys});
        comb = o.temp("moe_comb", DType::BF16, {T, L});
        g.op("custom_m5_moe_combine_norm_gaudi2",
             {ys, top_rw, g.input("MTP.L0.moe.norm", DType::BF16, {L})},
             {comb}, &cfg_.rms_norm_eps, sizeof(float));
    }
    const auto routed_out = emit_lin_from_bf16(o, comb, "MTP.L0.moe.up", T, H, L, "mtp_up", fp8_dense_);

    const auto sh_h1 = emit_lin_from_bf16(o, x_ffn, "MTP.L0.sh.w1", T, cfg_.shared_inter, H, "mtp_sh1", fp8_dense_);
    TensorId shared_out = kNoTensor;
    if (fp8_dense_) {
        const auto sh_aq = o.temp("sh_aq", DType::F8, {T, cfg_.shared_inter});
        const auto sh_as = o.temp("sh_as", DType::F32, {T, 1});
        g.op("custom_m5_clamped_relu2_f8_gaudi2", {sh_h1}, {sh_aq, sh_as}, &cfg_.clamp_scale, sizeof(float));
        shared_out = emit_fp8_gemm(o, sh_aq, sh_as, "MTP.L0.sh.w2", T, H, cfg_.shared_inter, "mtp_sh2");
    } else {
        const auto sh_act = o.temp("sh_act", DType::BF16, {T, cfg_.shared_inter});
        g.op("custom_m5_clamped_relu2_gaudi2", {sh_h1}, {sh_act}, &cfg_.clamp_scale, sizeof(float));
        shared_out = o.linear_bf16(sh_act, g.input("MTP.L0.sh.w2", DType::BF16, {H, cfg_.shared_inter}), "mtp_sh2");
    }

    const auto res_fin = o.add(res_mid, o.add(routed_out, shared_out, "mtp_fsum"), "mtp_res_fin");
    const auto h_out = o.rms_norm(res_fin, g.input("MTP.norm", DType::BF16, {H}), cfg_.rms_norm_eps, false, "mtp_norm");
    bind_output(g, "h_out", h_out);

    if (want_argmax) {
        const auto logits = emit_lin_from_bf16(o, h_out, "lm_head.weight", T, cfg_.vocab, H,
                                               "mtp_lm", use_fp8_lm, DType::F32);
        bind_output(g, "argmax_out", o.argmax(logits, "mtp_am"));
    }

    return *(recipes_[key] = g.compile(key));
}

// ---- Execution ----

void Mistral5::run_chunk(std::span<const int32_t> tokens, bool want_logits,
                         std::vector<float>* logits, int32_t* argmax_out,
                         bool save_snaps, bool all_logits,
                         M5TopKPart* topk_out) {
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0 || T > kMaxT) throw std::invalid_argument("Mistral5::run_chunk: bad T");
    const uint32_t avail = pos_ + T;
    if (avail > max_ctx_) throw std::runtime_error("Mistral5: sequence exceeds max_context");
    const uint32_t Sb = kv_bucket(avail);
    if (std::max(avail, Sb) > cap_) set_capacity(std::max(avail, Sb));

    // Build image injection groups for this chunk's positions [pos_, pos_ + T) when spans are registered.
    // Text-only path: img_spans_ is empty -> zero work and zero allocation.
    std::vector<M5DirectImgInject> img_inj;
    std::vector<std::pair<uint64_t, const DeviceBuffer*>> img_feats_buf;
    if (!img_spans_.empty() && !save_snaps) {
        const uint64_t row_bytes = uint64_t(cfg_.hidden) * 2ull;
        for (const auto& sp : img_spans_) {
            if (!sp.feats || sp.cols_tok == 0 || sp.tok_len == 0 || sp.n_feats == 0) continue;
            if (pos_ >= sp.tok_start + sp.tok_len || pos_ + T <= sp.tok_start) continue;
            const uint32_t stride = sp.cols_tok + 1u;
            const uint64_t base = sp.feats->address();
            const bool aligned = (sp.byte_offset % row_bytes) == 0;
            const uint64_t feats_addr = aligned ? base : (base + sp.byte_offset);
            const uint32_t base_row = aligned ? uint32_t(sp.byte_offset / row_bytes) : 0u;
            size_t gi = img_inj.size();
            if (aligned) {
                for (size_t i = 0; i < img_inj.size(); ++i) {
                    if (img_inj[i].feats_addr == feats_addr) { gi = i; break; }
                }
            }
            if (gi == img_inj.size()) {
                img_inj.push_back(M5DirectImgInject{});
                img_inj.back().feats_addr = feats_addr;
                img_feats_buf.emplace_back(feats_addr, sp.feats);
                gi = img_inj.size() - 1;
            }
            auto& grp = img_inj[gi];
            const uint32_t a0 = std::max(pos_, sp.tok_start);
            const uint32_t a1 = std::min(pos_ + T, sp.tok_start + sp.tok_len);
            for (uint32_t abs = a0; abs < a1; ++abs) {
                const uint32_t rel = abs - sp.tok_start;
                const uint32_t r = rel / stride;
                const uint32_t c = rel % stride;
                if (c >= sp.cols_tok) continue;
                const uint32_t t = abs - pos_;
                if (tokens[t] != cfg_.image_token_id)
                    throw std::runtime_error("Mistral5: image span token mismatch at position " + std::to_string(abs));
                const uint32_t feat_row = r * sp.cols_tok + c;
                if (feat_row >= sp.n_feats)
                    throw std::runtime_error("Mistral5: image span feature row out of range at position " + std::to_string(abs));
                grp.src_rows.push_back(int32_t(base_row + feat_row));
                grp.dst_rows.push_back(int32_t(t));
            }
        }
        img_inj.erase(std::remove_if(img_inj.begin(), img_inj.end(),
                                     [](const M5DirectImgInject& g) { return g.src_rows.empty(); }),
                      img_inj.end());
    }

    // Fast path 1: 100% Zero-Synapse Direct-SCAL Prefill (exact power-of-2 buckets {16..4096}, OR partial
    // chunks 5..4096 padded internally when exact F32 GDP recurrence is active, 0..1M context!)
    const bool is_exact_pf_T = (T == 16 || T == 32 || T == 64 || T == 128 || T == 256 ||
                                T == 512 || T == 1024 || T == 2048 || T == 4096);
    const bool is_direct_pf = !save_snaps && !all_logits && !topk_out && !dump_ && avail <= 1048576u &&
                              direct_ && direct_->prefill_ready() &&
                              (is_exact_pf_T || (T > 4 && T <= 4096 && direct_->prefill_supports_partial()));
    if (is_direct_pf) {
        const uint32_t req_cap = std::max(Mistral5Direct::prefill_kv_required_cap(avail),
                                          Mistral5Direct::decode_kv_required_cap(avail));
        if (req_cap > cap_) set_capacity(req_cap);
        const int next_st = state_side_ ^ 1;
        std::vector<uint64_t> kc(n_mqa_), vc(n_mqa_), ikc(n_mqa_), iks;
        if (fp8_ik_) iks.resize(n_mqa_);
        for (uint32_t i = 0; i < n_mqa_; ++i) {
            kc[i] = k_cache_[i].address();
            vc[i] = v_cache_[i].address();
            ikc[i] = ik_cache_[i].address();
            if (fp8_ik_) iks[i] = ik_scale_[i].address();
        }
        const uint64_t ssm_b = ssm_layer_bytes();
        const uint64_t conv_b = conv_layer_bytes();
        const uint64_t ssm_in_base  = gdp_ssm_pool_.address()  + ssm_slot_side_off(active_slot_, state_side_);
        const uint64_t conv_in_base = gdp_conv_pool_.address() + conv_slot_side_off(active_slot_, state_side_);
        const uint64_t ssm_ou_base  = gdp_ssm_pool_.address()  + ssm_slot_side_off(active_slot_, next_st);
        const uint64_t conv_ou_base = gdp_conv_pool_.address() + conv_slot_side_off(active_slot_, next_st);
        std::vector<uint64_t> si(n_gdp_), so(n_gdp_), ci(n_gdp_), co(n_gdp_);
        for (uint32_t i = 0; i < n_gdp_; ++i) {
            si[i] = ssm_in_base  + uint64_t(i) * ssm_b;
            ci[i] = conv_in_base + uint64_t(i) * conv_b;
            so[i] = ssm_ou_base  + uint64_t(i) * ssm_b;
            co[i] = conv_ou_base + uint64_t(i) * conv_b;
        }
        const bool need_h_for_mtp = mtp_active_;
        M5DirectStateView st{};
        st.pos = pos_;
        st.cap = cap_;
        st.state_side = state_side_;
        st.save_snaps = false;
        st.export_h_final = need_h_for_mtp;
        st.k_cache = &kc;
        st.v_cache = &vc;
        st.ik_cache = &ikc;
        st.ik_scale = fp8_ik_ ? &iks : nullptr;
        st.gdp_ssm_in = &si;
        st.gdp_ssm_out = &so;
        st.gdp_conv_in = &ci;
        st.gdp_conv_out = &co;
        st.h_final_dst = h_final_dev_.address();
        st.logits_dst = logits_dev_.address();

        if (synapse_dirty_) {
            stream_.synchronize();
            synapse_dirty_ = false;
        }
        if (direct_) direct_->restore_sram_constants();
        direct_->run_prefill(tokens, st, want_logits, logits, argmax_out, img_inj);

        const uint32_t old_pos = pos_;
        state_side_ = next_st;
        pos_ += T;
        if (need_h_for_mtp) {
            sync_mtp_after_prefill(tokens, old_pos);
            const uint64_t last_off = uint64_t(T - 1) * cfg_.hidden * 2ull;
            stream_.copy(h_final_dev_, last_off, last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
            stream_.synchronize();
            synapse_dirty_ = false;
            has_last_h_ = true;
        }
        return;
    }

    // Fast path 2: 100% Direct-SCAL T=1 Decode & T=2..4 MTP Verify (pads T=2..3 -> T=4 when save_snaps=true!)
    const bool pad_spec4 = save_snaps && (T == 2 || T == 3);
    const uint32_t T_run = pad_spec4 ? 4u : T;
    if ((T_run == 1 || T_run == 4) && !dump_ && (pos_ + T_run) <= 1048576u && direct_ && direct_->decode_ready()) {
        const uint32_t req_cap = Mistral5Direct::decode_kv_required_cap(pos_ + T_run);
        if (req_cap > cap_) set_capacity(req_cap);
        const int next_st = state_side_ ^ 1;
        std::vector<uint64_t> kc(n_mqa_), vc(n_mqa_), ikc(n_mqa_), iks;
        if (fp8_ik_) iks.resize(n_mqa_);
        for (uint32_t i = 0; i < n_mqa_; ++i) {
            kc[i] = k_cache_[i].address();
            vc[i] = v_cache_[i].address();
            ikc[i] = ik_cache_[i].address();
            if (fp8_ik_) iks[i] = ik_scale_[i].address();
        }
        const uint64_t ssm_b = ssm_layer_bytes();
        const uint64_t conv_b = conv_layer_bytes();
        const uint64_t ssm_in_base  = gdp_ssm_pool_.address()  + ssm_slot_side_off(active_slot_, state_side_);
        const uint64_t conv_in_base = gdp_conv_pool_.address() + conv_slot_side_off(active_slot_, state_side_);
        const uint64_t ssm_ou_base  = gdp_ssm_pool_.address()  + ssm_slot_side_off(active_slot_, next_st);
        const uint64_t conv_ou_base = gdp_conv_pool_.address() + conv_slot_side_off(active_slot_, next_st);
        std::vector<uint64_t> si(n_gdp_), so(n_gdp_), ci(n_gdp_), co(n_gdp_);
        for (uint32_t i = 0; i < n_gdp_; ++i) {
            si[i] = ssm_in_base  + uint64_t(i) * ssm_b;
            ci[i] = conv_in_base + uint64_t(i) * conv_b;
            so[i] = save_snaps ? (gdp_ssm_snap_.address()  + uint64_t(i) * kMaxSpecT * ssm_b)
                               : (ssm_ou_base  + uint64_t(i) * ssm_b);
            co[i] = save_snaps ? (gdp_conv_snap_.address() + uint64_t(i) * kMaxSpecT * conv_b)
                               : (conv_ou_base + uint64_t(i) * conv_b);
        }
        const bool need_h_for_mtp = mtp_active_;
        M5DirectStateView st{};
        st.pos = pos_;
        st.cap = cap_;
        st.state_side = state_side_;
        st.save_snaps = save_snaps;
        st.export_h_final = need_h_for_mtp;
        st.k_cache = &kc;
        st.v_cache = &vc;
        st.ik_cache = &ikc;
        st.ik_scale = fp8_ik_ ? &iks : nullptr;
        st.gdp_ssm_in = &si;
        st.gdp_ssm_out = &so;
        st.gdp_conv_in = &ci;
        st.gdp_conv_out = &co;
        st.h_final_dst = h_final_dev_.address();
        st.logits_dst = logits_dev_.address();

        if (synapse_dirty_) {
            stream_.synchronize();
            synapse_dirty_ = false;
        }
        if (direct_) direct_->restore_sram_constants();
        int32_t tok_pad[4] = {};
        for (uint32_t i = 0; i < T_run; ++i) tok_pad[i] = tokens[std::min(i, T - 1u)];
        const std::span<const int32_t> tok_sp(tok_pad, T_run);

        int32_t am_tmp[4] = {};
        M5TopKPart tk_tmp[4]{};
        int32_t* am_dst = argmax_out ? ((T_run > 1 && (!all_logits || pad_spec4)) ? am_tmp : argmax_out) : nullptr;
        M5TopKPart* tk_dst = topk_out ? (pad_spec4 ? tk_tmp : topk_out) : nullptr;
        direct_->run_decode(tok_sp, st, want_logits, logits, am_dst, tk_dst, img_inj);
        if (pad_spec4) {
            if (argmax_out) {
                for (uint32_t i = 0; i < T; ++i) argmax_out[i] = am_tmp[i];
            }
            if (topk_out) {
                for (uint32_t i = 0; i < T; ++i) topk_out[i] = tk_tmp[i];
            }
            if (want_logits && logits && logits->size() == size_t(T_run) * cfg_.vocab) {
                logits->resize(size_t(T) * cfg_.vocab);
            }
        } else if (T > 1 && !all_logits) {
            if (argmax_out) argmax_out[0] = am_tmp[T - 1];
            if (want_logits && logits && logits->size() == size_t(T) * cfg_.vocab) {
                std::memmove(logits->data(), logits->data() + size_t(T - 1) * cfg_.vocab, cfg_.vocab * sizeof(float));
                logits->resize(cfg_.vocab);
            }
        }

        const uint32_t old_pos = pos_;
        if (!save_snaps) {
            state_side_ = next_st;
            pos_ += T;
        } else {
            spec_old_pos_ = old_pos;
            spec_pending_T_ = T;
        }
        if (need_h_for_mtp && !save_snaps) {
            sync_mtp_after_prefill(tokens, old_pos);
            const uint64_t last_off = uint64_t(T - 1) * cfg_.hidden * 2ull;
            stream_.copy(h_final_dev_, last_off, last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
            stream_.synchronize();
            synapse_dirty_ = false;
            has_last_h_ = true;
        }
        return;
    }

    std::memcpy(tok_host_.as<int32_t>(), tokens.data(), T * sizeof(int32_t));
    for (uint32_t t = 0; t < T; ++t) rows_host_.as<int32_t>()[t] = int32_t(pos_ + t);
    pos0_host_.as<int32_t>()[0] = int32_t(pos_);

    stream_.upload(tok_host_, 0, tok_dev_, 0, T * sizeof(int32_t));
    stream_.upload(rows_host_, 0, rows_dev_, 0, T * sizeof(int32_t));
    stream_.upload(pos0_host_, 0, pos0_dev_, 0, sizeof(int32_t));

    // 1. Embed -> streams[0]
    enqueue(embed_recipe(T), {
        {"tokens", &tok_dev_, 0},
        w_.bind("embed.weight", "embed.weight"),
        {"streams_out", &streams_[0], 0},
    });

    // 1b. Wide-residual BF16 image feature injection right after Embed (all 3 streams).
    if (!img_inj.empty()) {
        if (direct_ && direct_->ready()) {
            stream_.synchronize();
            synapse_dirty_ = false;
            direct_->restore_sram_constants();
            direct_->run_img_inject(img_inj, streams_[0].address());
        } else {
            const uint64_t H = cfg_.hidden;
            const uint64_t sw = cfg_.streams_width();
            for (const auto& g : img_inj) {
                const DeviceBuffer* fb = nullptr;
                for (const auto& e : img_feats_buf) {
                    if (e.first == g.feats_addr) { fb = e.second; break; }
                }
                if (!fb) continue;
                const uint64_t key_off = g.feats_addr - fb->address();
                for (size_t k = 0; k < g.src_rows.size(); ++k) {
                    const uint64_t src_off = key_off + uint64_t(g.src_rows[k]) * H * 2ull;
                    const uint64_t dst_off = uint64_t(g.dst_rows[k]) * sw * 2ull;
                    stream_.copy(*fb, src_off, streams_[0], dst_off,             H * 2ull);
                    stream_.copy(*fb, src_off, streams_[0], dst_off + H * 2ull,   H * 2ull);
                    stream_.copy(*fb, src_off, streams_[0], dst_off + 2ull * H * 2ull, H * 2ull);
                }
            }
        }
    }

    int cur_s = 0;
    const int next_st = state_side_ ^ 1;
    const bool use_sparse = (avail > cfg_.index_topk);

    if (dump_) {
        dump_streams_.clear();
        dump_streams_.resize(cfg_.blocks);
    }

    auto add_ffn_bindings = [&](std::vector<Binding>& bs, const std::string& p, M5FfnKind fk) {
        if (fk == M5FfnKind::None) return;
        bs.push_back(w_.bind("ffn.read_logit", p + ".ffn.read_logit"));
        bs.push_back(w_.bind("ffn.write_logit", p + ".ffn.write_logit"));
        bs.push_back(w_.bind("ffn.ret_logit", p + ".ffn.ret_logit"));
        bs.push_back(w_.bind("ffn_norm.weight", p + ".ffn_norm.weight"));
        if (fk == M5FfnKind::Dense) {
            bind_lin(bs, "ffn.w1", p + ".ffn.w1");
            bind_lin(bs, "ffn.w2", p + ".ffn.w2");
        } else {
            bs.push_back(w_.bind("moe.gate", p + ".moe.gate"));
            bs.push_back(w_.bind("moe.bias", p + ".moe.bias"));
            bind_lin(bs, "moe.down", p + ".moe.down");
            bs.push_back(w_.bind("moe.norm", p + ".moe.norm"));
            bind_lin(bs, "moe.up", p + ".moe.up");
            bs.push_back(w_.bind("moe.w1.wq", p + ".moe.w1.wq"));
            bs.push_back(w_.bind("moe.w1.bs", p + ".moe.w1.bs"));
            bs.push_back(w_.bind("moe.w2.wq", p + ".moe.w2.wq"));
            bs.push_back(w_.bind("moe.w2.bs", p + ".moe.w2.bs"));
            bind_lin(bs, "sh.w1", p + ".sh.w1");
            bind_lin(bs, "sh.w2", p + ".sh.w2");
        }
    };

    const bool use_dprefill = (T >= 128 && !save_snaps && direct_ && direct_->ready());
    const uint64_t arena = w_.arena().address();

    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const std::string p = "B" + std::to_string(b);
        const auto mk = cfg_.mixer_types[b];
        const auto fk = cfg_.ffn_types[b];
        const bool split_moe = use_dprefill && (fk == M5FfnKind::MoE);
        const M5FfnKind mixer_fk = split_moe ? M5FfnKind::None : fk;
        const int nxt_s = cur_s ^ 1;

        if (mk == M5MixerKind::GDP) {
            const int gi = gdp_idx_[b];
            const uint64_t ssm_b = uint64_t(cfg_.gdp_heads) * cfg_.gdp_v_dim * cfg_.gdp_k_dim * sizeof(float);
            const uint64_t conv_b = uint64_t(cfg_.gdp_conv_kernel - 1) * cfg_.gdp_conv_dim() * 2ull;
            std::vector<Binding> bs = {
                {"streams_in", &streams_[cur_s], 0},
                {"streams_out", &streams_[nxt_s], 0},
                w_.bind("attn.read_logit", p + ".attn.read_logit"),
                w_.bind("attn.write_logit", p + ".attn.write_logit"),
                w_.bind("attn.ret_logit", p + ".attn.ret_logit"),
                w_.bind("attn_norm.weight", p + ".attn_norm.weight"),
                w_.bind("gdp.wdb", p + ".gdp.wdb"),
                w_.bind("gdp.conv", p + ".gdp.conv"),
                w_.bind("gdp.a_log", p + ".gdp.a_log"),
                w_.bind("gdp.dt_bias", p + ".gdp.dt_bias"),
                w_.bind("gdp.o_norm", p + ".gdp.o_norm"),
                {"conv_in", &gdp_conv_pool_, conv_slot_side_off(active_slot_, state_side_) + uint64_t(gi) * conv_b},
                {"conv_out", save_snaps ? &gdp_conv_snap_ : &gdp_conv_pool_,
                 save_snaps ? uint64_t(gi) * kMaxSpecT * conv_b : (conv_slot_side_off(active_slot_, next_st) + uint64_t(gi) * conv_b)},
                {"ssm_in", &gdp_ssm_pool_, ssm_slot_side_off(active_slot_, state_side_) + uint64_t(gi) * ssm_b},
                {"ssm_out", save_snaps ? &gdp_ssm_snap_ : &gdp_ssm_pool_,
                 save_snaps ? uint64_t(gi) * kMaxSpecT * ssm_b : (ssm_slot_side_off(active_slot_, next_st) + uint64_t(gi) * ssm_b)},
            };
            bind_lin(bs, "gdp.wqkvg", p + ".gdp.wqkvg");
            bind_lin(bs, "gdp.wo", p + ".gdp.wo");
            if (mixer_fk == M5FfnKind::MoE || split_moe) {
                bs.push_back(w_.bind("sc.read_logit", p + ".sc.read_logit"));
                bs.push_back(w_.bind("sc_norm.weight", p + ".sc_norm.weight"));
            }
            if (split_moe) {
                bs.push_back(w_.bind("moe.gate", p + ".moe.gate"));
                bs.push_back(w_.bind("moe.bias", p + ".moe.bias"));
                bind_lin(bs, "moe.down", p + ".moe.down");
                bs.push_back({"lat_out", &pf_lat_buf_, 0});
                bs.push_back({"idx_out", &pf_idx_buf_, 0});
                bs.push_back({"rw_out", &pf_rw_buf_, 0});
            }
            add_ffn_bindings(bs, p, mixer_fk);
            enqueue(gdp_block_recipe(T, mixer_fk, save_snaps, split_moe), bs);
        } else {
            const int mi = mqa_idx_[b];
            std::vector<Binding> pre_bs = {
                {"streams_in", &streams_[cur_s], 0},
                w_.bind("attn.read_logit", p + ".attn.read_logit"),
                w_.bind("attn_norm.weight", p + ".attn_norm.weight"),
                w_.bind("sc.read_logit", p + ".sc.read_logit"),
                w_.bind("sc_norm.weight", p + ".sc_norm.weight"),
                w_.bind("idx.wkw", p + ".idx.wkw"),
                w_.bind("idx.k_norm_w", p + ".idx.k_norm_w"),
                w_.bind("idx.k_norm_b", p + ".idx.k_norm_b"),
                {"rows", &rows_dev_, 0},
                {"qkv_out", &mqa_qkv_buf_, 0},
                {"ikw_out", &mqa_ikw_buf_, 0},
                {"k_cache", &k_cache_[mi], 0},
                {"v_cache", &v_cache_[mi], 0},
                {"ik_cache", &ik_cache_[mi], 0},
            };
            bind_lin(pre_bs, "mqa.wqkv", p + ".mqa.wqkv");
            if (split_moe) {
                pre_bs.push_back(w_.bind("moe.gate", p + ".moe.gate"));
                pre_bs.push_back(w_.bind("moe.bias", p + ".moe.bias"));
                bind_lin(pre_bs, "moe.down", p + ".moe.down");
                pre_bs.push_back({"lat_out", &pf_lat_buf_, 0});
                pre_bs.push_back({"idx_out", &pf_idx_buf_, 0});
                pre_bs.push_back({"rw_out", &pf_rw_buf_, 0});
            } else {
                pre_bs.push_back({"x_sc_out", &x_sc_buf_, 0});
                if (fp8_dense_) {
                    pre_bs.push_back({"x_sc_q_out", &x_sc_q_buf_, 0});
                    pre_bs.push_back({"x_sc_s_out", &x_sc_s_buf_, 0});
                }
            }
            if (use_sparse) {
                pre_bs.push_back(w_.bind("idx.q_norm_w", p + ".idx.q_norm_w"));
                pre_bs.push_back(w_.bind("idx.q_norm_b", p + ".idx.q_norm_b"));
                pre_bs.push_back(w_.bind("idx.wq", p + ".idx.wq"));
                pre_bs.push_back({"iq_out", &mqa_iq_buf_, 0});
            }
            enqueue(mqa_pre_recipe(T, use_sparse, split_moe), pre_bs);

            std::vector<Binding> post_bs = {
                {"streams_in", &streams_[cur_s], 0},
                {"streams_out", &streams_[nxt_s], 0},
                {"qkv_in", &mqa_qkv_buf_, 0},
                {"k_cache", &k_cache_[mi], 0},
                {"v_cache", &v_cache_[mi], 0},
                {"pos0", &pos0_dev_, 0},
                w_.bind("attn.write_logit", p + ".attn.write_logit"),
                w_.bind("attn.ret_logit", p + ".attn.ret_logit"),
            };
            bind_lin(post_bs, "mqa.wo", p + ".mqa.wo");
            if (mixer_fk == M5FfnKind::MoE) {
                post_bs.push_back({"x_sc_in", &x_sc_buf_, 0});
                if (fp8_dense_) {
                    post_bs.push_back({"x_sc_q_in", &x_sc_q_buf_, 0});
                    post_bs.push_back({"x_sc_s_in", &x_sc_s_buf_, 0});
                }
            }
            add_ffn_bindings(post_bs, p, mixer_fk);
            if (!use_sparse) {
                post_bs.push_back({"dummy_top", &dummy_top_dev_, 0});
                enqueue(mqa_post_dense_recipe(T, Sb, mixer_fk), post_bs);
            } else {
                post_bs.push_back({"ikw_in", &mqa_ikw_buf_, 0});
                post_bs.push_back({"iq_in", &mqa_iq_buf_, 0});
                post_bs.push_back({"ik_cache", &ik_cache_[mi], 0});
                if (T == 1) enqueue(mqa_post_sparse_decode_recipe(Sb, mixer_fk), post_bs);
                else enqueue(mqa_post_sparse_prefill_recipe(T, Sb, mixer_fk), post_bs);
            }
        }

        if (split_moe) {
            // 1. Shortcut router + latent down_proj were already fused into gdp_block_recipe / mqa_pre_recipe!
            stream_.synchronize();
            if (direct_) direct_->restore_sram_constants();

            // 2. Direct Rolling-SRAM Exact BF16 MXFP4 MoE (48 MiB SRAM ping-pong + 432 TFLOPS Dual-MME!)
            direct_->run_prefill_moe(
                T, pf_lat_buf_.address(), pf_idx_buf_.address(), pf_rw_buf_.address(),
                arena + w_.at(p + ".moe.w1.wq").offset, arena + w_.at(p + ".moe.w1.bs").offset,
                arena + w_.at(p + ".moe.w2.wq").offset, arena + w_.at(p + ".moe.w2.bs").offset,
                arena + w_.at(p + ".moe.norm").offset, pf_comb_buf_.address());

            // 3. Up-proj + Shared expert + WideResidual write (streams_[nxt_s] -> streams_[cur_s])
            std::vector<Binding> mpost_bs = {
                {"streams_in", &streams_[nxt_s], 0},
                {"comb_in", &pf_comb_buf_, 0},
                {"streams_out", &streams_[cur_s], 0},
                w_.bind("ffn.read_logit", p + ".ffn.read_logit"),
                w_.bind("ffn.write_logit", p + ".ffn.write_logit"),
                w_.bind("ffn.ret_logit", p + ".ffn.ret_logit"),
                w_.bind("ffn_norm.weight", p + ".ffn_norm.weight"),
            };
            bind_lin(mpost_bs, "moe.up", p + ".moe.up");
            bind_lin(mpost_bs, "sh.w1", p + ".sh.w1");
            bind_lin(mpost_bs, "sh.w2", p + ".sh.w2");
            enqueue(moe_post_recipe(T), mpost_bs);
            // Output is back in streams_[cur_s], so cur_s stays unchanged!
        } else {
            cur_s = nxt_s;
        }

        if (dump_) {
            const uint64_t bytes = uint64_t(T) * cfg_.streams_width() * 2ull;
            stream_.download(streams_[cur_s], 0, dump_host_, 0, bytes);
            stream_.synchronize();
            dump_streams_[b].resize(uint64_t(T) * cfg_.streams_width());
            std::memcpy(dump_streams_[b].data(), dump_host_.data(), bytes);
        }
    }

    const uint32_t old_pos = pos_;
    if (!save_snaps) {
        state_side_ = next_st;
        pos_ += T;
    } else {
        spec_old_pos_ = old_pos;
        spec_pending_T_ = T;
    }

    const bool need_h_for_mtp = mtp_active_ && !dump_;
    const bool export_hf = dump_ || need_h_for_mtp;
    const bool want_all_hf = need_h_for_mtp && (T > 1 || save_snaps);

    if (want_logits || argmax_out || need_h_for_mtp) {
        const bool am_only = (!want_logits && argmax_out != nullptr) || (!want_logits && !argmax_out);
        const bool use_fp8_lm = fp8_lm_ && has_fp8("lm_head.weight");
        std::vector<Binding> hbs = {
            {"streams_in", &streams_[cur_s], 0},
            w_.bind("wide_readout.read_logit", "wide_readout.read_logit"),
            w_.bind("norm.weight", "norm.weight"),
        };
        if (use_fp8_lm) bind_lin(hbs, "lm_head.weight", "lm_head.weight");
        else hbs.push_back(w_.bind("lm_head.weight", "lm_head.weight"));
        if (export_hf) hbs.push_back({"h_final_out", &h_final_dev_, 0});
        if (am_only) hbs.push_back({"argmax_out", &argmax_dev_, 0});
        else hbs.push_back({"logits_out", &logits_dev_, 0});

        const bool all_r = all_logits || want_all_hf;
        enqueue(head_recipe(T, am_only, export_hf, all_r), hbs);

        if (need_h_for_mtp && !save_snaps) {
            // Keep MTP KV synced across prefill/normal decode chunks!
            stream_.synchronize();
            sync_mtp_after_prefill(tokens, old_pos);
            const uint64_t last_off = all_r ? (uint64_t(T - 1) * cfg_.hidden * 2ull) : 0ull;
            stream_.copy(h_final_dev_, last_off, last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
            stream_.synchronize();
            synapse_dirty_ = false;
            has_last_h_ = true;
        }

        if (dump_) {
            stream_.download(h_final_dev_, 0, h_final_host_, 0, uint64_t(cfg_.hidden) * 2ull);
        }
        const uint32_t n_out = (all_logits && T <= kMaxSpecT) ? T : 1u;
        if (am_only && argmax_out) {
            stream_.download(argmax_dev_, 0, argmax_host_, 0, uint64_t(n_out) * sizeof(int32_t));
            stream_.synchronize();
            synapse_dirty_ = false;
            for (uint32_t i = 0; i < n_out; ++i) argmax_out[i] = argmax_host_.as<int32_t>()[i];
        } else if (want_logits || argmax_out) {
            stream_.download(logits_dev_, 0, logits_host_, 0, uint64_t(n_out) * cfg_.vocab * sizeof(float));
            stream_.synchronize();
            synapse_dirty_ = false;
            if (logits) {
                logits->assign(logits_host_.as<float>(), logits_host_.as<float>() + size_t(n_out) * cfg_.vocab);
            }
            if (argmax_out) {
                for (uint32_t i = 0; i < n_out; ++i) {
                    const float* lp = logits_host_.as<float>() + size_t(i) * cfg_.vocab;
                    argmax_out[i] = int32_t(std::max_element(lp, lp + cfg_.vocab) - lp);
                }
            }
        }
        if (dump_) {
            dump_h_final_.assign(h_final_host_.as<uint16_t>(), h_final_host_.as<uint16_t>() + cfg_.hidden);
        }
    }
}

void Mistral5::run_mtp_step(std::span<const int32_t> tokens, const DeviceBuffer& h_in, uint64_t h_off,
                            uint32_t mtp_pos, DeviceBuffer& h_out, int32_t* argmax_out) {
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0 || T > kMaxT) throw std::invalid_argument("Mistral5::run_mtp_step: bad T");
    const uint32_t avail = mtp_pos + T;
    const uint32_t Sb = kv_bucket(avail);
    if (std::max(avail, Sb) > cap_) set_capacity(std::max(avail, Sb));
    const bool use_sparse = (avail > cfg_.index_topk);

    const bool want_am = (argmax_out != nullptr);
    // Fast path: 100% Direct-SCAL single-plan MTP.L0 step (dense <= 2048 & O(1) Sparse-MQA up to 1M!)
    if (T == 1 && avail <= 1048576u && direct_ && direct_->mtp_direct_ready()) {
        if (want_am) {
            const uint32_t req_cap = Mistral5Direct::decode_kv_required_cap(avail);
            if (req_cap > cap_) set_capacity(req_cap);
        }
        if (synapse_dirty_) {
            stream_.synchronize();
            synapse_dirty_ = false;
        }
        if (direct_) direct_->restore_sram_constants();
        direct_->run_mtp_step(tokens[0], mtp_pos, cap_,
                              mtp_k_cache_.address(), mtp_v_cache_.address(), mtp_ik_cache_.address(),
                              h_in.address() + h_off, h_out.address(), logits_dev_.address(), argmax_out,
                              fp8_ik_ ? mtp_ik_scale_.address() : 0ull);
        return;
    }

    std::memcpy(tok_host_.as<int32_t>(), tokens.data(), T * sizeof(int32_t));
    for (uint32_t t = 0; t < T; ++t) rows_host_.as<int32_t>()[t] = int32_t(mtp_pos + t);
    pos0_host_.as<int32_t>()[0] = int32_t(mtp_pos);
    stream_.upload(tok_host_, 0, tok_dev_, 0, T * sizeof(int32_t));
    stream_.upload(rows_host_, 0, rows_dev_, 0, T * sizeof(int32_t));
    stream_.upload(pos0_host_, 0, pos0_dev_, 0, sizeof(int32_t));

    // KV-only sync (argmax_out == nullptr): h_out is never read, so skip MoE + attention + shared FFN!
    if (!want_am) {
        std::vector<Binding> sync_bs = {
            {"tokens", &tok_dev_, 0},
            {"h_in", &h_in, h_off},
            w_.bind("embed.weight", "embed.weight"),
            w_.bind("MTP.norm_e", "MTP.norm_e"),
            w_.bind("MTP.norm_h", "MTP.norm_h"),
            w_.bind("MTP.L0.attn_norm.weight", "MTP.L0.attn_norm.weight"),
            w_.bind("MTP.L0.idx.wkw", "MTP.L0.idx.wkw"),
            w_.bind("MTP.L0.idx.k_norm_w", "MTP.L0.idx.k_norm_w"),
            w_.bind("MTP.L0.idx.k_norm_b", "MTP.L0.idx.k_norm_b"),
            {"rows", &rows_dev_, 0},
            {"k_cache", &mtp_k_cache_, 0},
            {"v_cache", &mtp_v_cache_, 0},
            {"ik_cache", &mtp_ik_cache_, 0},
        };
        bind_lin(sync_bs, "MTP.linear", "MTP.linear");
        bind_lin(sync_bs, "MTP.L0.mqa.wqkv", "MTP.L0.mqa.wqkv");
        enqueue(mtp_kv_sync_recipe(T), sync_bs);
        return;
    }

    std::vector<Binding> pre_bs = {
        {"tokens", &tok_dev_, 0},
        {"h_in", &h_in, h_off},
        w_.bind("embed.weight", "embed.weight"),
        w_.bind("MTP.norm_e", "MTP.norm_e"),
        w_.bind("MTP.norm_h", "MTP.norm_h"),
        w_.bind("MTP.L0.attn_norm.weight", "MTP.L0.attn_norm.weight"),
        w_.bind("MTP.L0.sc_norm.weight", "MTP.L0.sc_norm.weight"),
        w_.bind("MTP.L0.idx.wkw", "MTP.L0.idx.wkw"),
        w_.bind("MTP.L0.idx.k_norm_w", "MTP.L0.idx.k_norm_w"),
        w_.bind("MTP.L0.idx.k_norm_b", "MTP.L0.idx.k_norm_b"),
        {"rows", &rows_dev_, 0},
        {"res_out", &mtp_res_buf_, 0},
        {"x_sc_out", &x_sc_buf_, 0},
        {"qkv_out", &mqa_qkv_buf_, 0},
        {"ikw_out", &mqa_ikw_buf_, 0},
        {"k_cache", &mtp_k_cache_, 0},
        {"v_cache", &mtp_v_cache_, 0},
        {"ik_cache", &mtp_ik_cache_, 0},
    };
    bind_lin(pre_bs, "MTP.linear", "MTP.linear");
    bind_lin(pre_bs, "MTP.L0.mqa.wqkv", "MTP.L0.mqa.wqkv");
    if (use_sparse) {
        pre_bs.push_back(w_.bind("MTP.L0.idx.q_norm_w", "MTP.L0.idx.q_norm_w"));
        pre_bs.push_back(w_.bind("MTP.L0.idx.q_norm_b", "MTP.L0.idx.q_norm_b"));
        pre_bs.push_back(w_.bind("MTP.L0.idx.wq", "MTP.L0.idx.wq"));
        pre_bs.push_back({"iq_out", &mqa_iq_buf_, 0});
    }
    enqueue(mtp_pre_recipe(T, use_sparse), pre_bs);

    const bool use_ext_moe = (T >= 128 && !want_am && direct_ && direct_->ready());
    if (use_ext_moe) {
        std::vector<Binding> mpre_bs = {
            {"x_sc_in", &x_sc_buf_, 0},
            w_.bind("MTP.L0.moe.gate", "MTP.L0.moe.gate"),
            w_.bind("MTP.L0.moe.bias", "MTP.L0.moe.bias"),
            {"lat_out", &pf_lat_buf_, 0},
            {"idx_out", &pf_idx_buf_, 0},
            {"rw_out", &pf_rw_buf_, 0},
        };
        bind_lin(mpre_bs, "MTP.L0.moe.down", "MTP.L0.moe.down");
        enqueue(mtp_moe_pre_recipe(T), mpre_bs);
        stream_.synchronize();
        if (direct_) direct_->restore_sram_constants();
        const uint64_t arena = w_.arena().address();
        direct_->run_prefill_moe(
            T, pf_lat_buf_.address(), pf_idx_buf_.address(), pf_rw_buf_.address(),
            arena + w_.at("MTP.L0.moe.w1.wq").offset, arena + w_.at("MTP.L0.moe.w1.bs").offset,
            arena + w_.at("MTP.L0.moe.w2.wq").offset, arena + w_.at("MTP.L0.moe.w2.bs").offset,
            arena + w_.at("MTP.L0.moe.norm").offset, pf_comb_buf_.address());
    }

    std::vector<Binding> post_bs = {
        {"res_in", &mtp_res_buf_, 0},
        {"qkv_in", &mqa_qkv_buf_, 0},
        {"pos0", &pos0_dev_, 0},
        {"k_cache", &mtp_k_cache_, 0},
        {"v_cache", &mtp_v_cache_, 0},
        w_.bind("MTP.L0.ffn_norm.weight", "MTP.L0.ffn_norm.weight"),
        w_.bind("MTP.norm", "MTP.norm"),
        {"h_out", &h_out, 0},
    };
    bind_lin(post_bs, "MTP.L0.mqa.wo", "MTP.L0.mqa.wo");
    bind_lin(post_bs, "MTP.L0.moe.up", "MTP.L0.moe.up");
    bind_lin(post_bs, "MTP.L0.sh.w1", "MTP.L0.sh.w1");
    bind_lin(post_bs, "MTP.L0.sh.w2", "MTP.L0.sh.w2");
    if (use_ext_moe) {
        post_bs.push_back({"comb_in", &pf_comb_buf_, 0});
    } else {
        post_bs.push_back({"x_sc_in", &x_sc_buf_, 0});
        post_bs.push_back(w_.bind("MTP.L0.moe.gate", "MTP.L0.moe.gate"));
        post_bs.push_back(w_.bind("MTP.L0.moe.bias", "MTP.L0.moe.bias"));
        post_bs.push_back(w_.bind("MTP.L0.moe.norm", "MTP.L0.moe.norm"));
        post_bs.push_back(w_.bind("MTP.L0.moe.w1.wq", "MTP.L0.moe.w1.wq"));
        post_bs.push_back(w_.bind("MTP.L0.moe.w1.bs", "MTP.L0.moe.w1.bs"));
        post_bs.push_back(w_.bind("MTP.L0.moe.w2.wq", "MTP.L0.moe.w2.wq"));
        post_bs.push_back(w_.bind("MTP.L0.moe.w2.bs", "MTP.L0.moe.w2.bs"));
        bind_lin(post_bs, "MTP.L0.moe.down", "MTP.L0.moe.down");
    }
    if (use_sparse) {
        post_bs.push_back({"ikw_in", &mqa_ikw_buf_, 0});
        post_bs.push_back({"iq_in", &mqa_iq_buf_, 0});
        post_bs.push_back({"ik_cache", &mtp_ik_cache_, 0});
    } else {
        post_bs.push_back({"dummy_top", &dummy_top_dev_, 0});
    }
    if (want_am) {
        bind_lin(post_bs, "lm_head.weight", "lm_head.weight");
        post_bs.push_back({"argmax_out", &argmax_dev_, 0});
    }
    enqueue(mtp_post_recipe(T, Sb, use_sparse, want_am, use_ext_moe), post_bs);
    if (want_am) {
        stream_.download(argmax_dev_, 0, argmax_host_, 0, sizeof(int32_t));
        stream_.synchronize();
        *argmax_out = argmax_host_.as<int32_t>()[0];
    }
}

void Mistral5::sync_mtp_after_prefill(std::span<const int32_t> chunk_tokens, uint32_t chunk_pos0) {
    if (!mtp_active_ || chunk_tokens.empty()) return;
    const uint32_t T = uint32_t(chunk_tokens.size());
    // MTP position i holds (token[i+1], h_final[i]).
    // 1. If we already have last_h_final_ from chunk_pos0 - 1, fill MTP position chunk_pos0 - 1 with (chunk_tokens[0], last_h_final_).
    if (has_last_h_ && chunk_pos0 > 0) {
        int32_t t0[1] = {chunk_tokens[0]};
        run_mtp_step(t0, last_h_final_pool_, last_h_slot_off(active_slot_), chunk_pos0 - 1, mtp_h_buf_[0], nullptr);
        mtp_pos_ = chunk_pos0;
    }
    // 2. If T > 1, fill MTP positions [chunk_pos0 .. chunk_pos0 + T - 2] using (chunk_tokens[1..T-1], h_final_dev_[0..T-2])
    if (T > 1) {
        const uint32_t avail = chunk_pos0 + T - 1;
        const uint32_t req_cap = std::max(kv_bucket(avail), Mistral5Direct::decode_kv_required_cap(avail));
        if (req_cap > cap_) set_capacity(req_cap);

        // Zero-Synapse Direct-SCAL MTP KV Sync (T<=4 via <=3x 49us Direct T=1; T>=16 via single Direct-SCAL plan!)
        if (T <= 4 && direct_ && direct_->mtp_direct_ready()) {
            for (uint32_t t = 0; t + 1 < T; ++t) {
                int32_t tk[1] = {chunk_tokens[1 + t]};
                run_mtp_step(tk, h_final_dev_, uint64_t(t) * cfg_.hidden * 2ull, chunk_pos0 + t, mtp_h_buf_[0], nullptr);
            }
            mtp_pos_ = chunk_pos0 + T - 1;
            return;
        }
        if (T > 4 && T <= 4096 && direct_ && direct_->prefill_ready() && direct_->mtp_direct_ready()) {
            const uint32_t T_pad = Mistral5Direct::prefill_pad_bucket(T);
            std::vector<int32_t> mt_tok(T_pad, 0), mt_row(T_pad, -1);
            for (uint32_t t = 0; t + 1 < T; ++t) {
                mt_tok[t] = chunk_tokens[1 + t];
                mt_row[t] = int32_t(chunk_pos0 + t);
            }
            if (synapse_dirty_) {
                stream_.synchronize();
                synapse_dirty_ = false;
            }
            if (direct_) direct_->restore_sram_constants();
            direct_->run_mtp_kv_sync(mt_tok, mt_row, h_final_dev_.address(), cap_,
                                     mtp_k_cache_.address(), mtp_v_cache_.address(), mtp_ik_cache_.address(),
                                     fp8_ik_ ? mtp_ik_scale_.address() : 0ull);
            mtp_pos_ = chunk_pos0 + T - 1;
            return;
        }

        int32_t* tp = tok_host_.as<int32_t>();
        int32_t* rp = rows_host_.as<int32_t>();
        for (uint32_t t = 0; t + 1 < T; ++t) {
            tp[t] = chunk_tokens[1 + t];
            rp[t] = int32_t(chunk_pos0 + t);
        }
        tp[T - 1] = 0;
        rp[T - 1] = -1;
        stream_.upload(tok_host_, 0, tok_dev_, 0, T * sizeof(int32_t));
        stream_.upload(rows_host_, 0, rows_dev_, 0, T * sizeof(int32_t));

        std::vector<Binding> sync_bs = {
            {"tokens", &tok_dev_, 0},
            {"h_in", &h_final_dev_, 0},
            w_.bind("embed.weight", "embed.weight"),
            w_.bind("MTP.norm_e", "MTP.norm_e"),
            w_.bind("MTP.norm_h", "MTP.norm_h"),
            w_.bind("MTP.L0.attn_norm.weight", "MTP.L0.attn_norm.weight"),
            w_.bind("MTP.L0.idx.wkw", "MTP.L0.idx.wkw"),
            w_.bind("MTP.L0.idx.k_norm_w", "MTP.L0.idx.k_norm_w"),
            w_.bind("MTP.L0.idx.k_norm_b", "MTP.L0.idx.k_norm_b"),
            {"rows", &rows_dev_, 0},
            {"k_cache", &mtp_k_cache_, 0},
            {"v_cache", &mtp_v_cache_, 0},
            {"ik_cache", &mtp_ik_cache_, 0},
        };
        bind_lin(sync_bs, "MTP.linear", "MTP.linear");
        bind_lin(sync_bs, "MTP.L0.mqa.wqkv", "MTP.L0.mqa.wqkv");
        enqueue(mtp_kv_sync_recipe(T), sync_bs);
        mtp_pos_ = chunk_pos0 + T - 1;
    }
}

std::vector<int32_t> Mistral5::mtp_draft(int32_t cur_tok, uint32_t depth) {
    if (!mtp_active_ || !has_last_h_ || pos_ == 0 || depth == 0) return {};
    depth = std::min<uint32_t>(depth, kMaxSpecT - 1);
    std::vector<int32_t> drafts;
    drafts.reserve(depth);
    int32_t tok = cur_tok;
    for (uint32_t d = 0; d < depth; ++d) {
        int32_t in_t[1] = {tok};
        int32_t pred = 0;
        const DeviceBuffer& hin = (d == 0) ? last_h_final_pool_ : mtp_h_buf_[(d - 1) & 1];
        const uint64_t hin_off  = (d == 0) ? last_h_slot_off(active_slot_) : 0ull;
        DeviceBuffer& hout = mtp_h_buf_[d & 1];
        run_mtp_step(in_t, hin, hin_off, pos_ - 1 + d, hout, &pred);
        drafts.push_back(pred);
        tok = pred;
    }
    return drafts;
}

std::vector<float> Mistral5::mtp_verify_logits(std::span<const int32_t> cand_tokens) {
    if (cand_tokens.empty() || cand_tokens.size() > kMaxSpecT)
        throw std::invalid_argument("Mistral5::mtp_verify_logits: T must be 1..4");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> all_lg;
    run_chunk(cand_tokens, true, &all_lg, nullptr, /*save_snaps=*/true, /*all_logits=*/true);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return all_lg;
}

std::vector<M5TopKPart> Mistral5::mtp_verify_topk(std::span<const int32_t> cand_tokens) {
    if (cand_tokens.empty() || cand_tokens.size() > kMaxSpecT)
        throw std::invalid_argument("Mistral5::mtp_verify_topk: T must be 1..4");
    if (!topk_enabled())
        throw std::logic_error("Mistral5::mtp_verify_topk: on-device TopK not ready");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<M5TopKPart> parts(cand_tokens.size());
    run_chunk(cand_tokens, false, nullptr, nullptr, /*save_snaps=*/true, /*all_logits=*/true, parts.data());
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return parts;
}

M5TopKPart Mistral5::forward_topk(std::span<const int32_t> tokens) {
    if (tokens.size() != 1u)
        throw std::invalid_argument("Mistral5::forward_topk: expects 1 token");
    if (!topk_enabled())
        throw std::logic_error("Mistral5::forward_topk: on-device TopK not ready");
    const auto t0 = std::chrono::steady_clock::now();
    M5TopKPart part{};
    run_chunk(tokens, false, nullptr, nullptr, /*save_snaps=*/false, /*all_logits=*/false, &part);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return part;
}

void Mistral5::download_verify_logits_row(uint32_t row, float row_xsc, std::vector<float>& out) {
    if (!direct_ || !direct_->decode_ready())
        throw std::logic_error("Mistral5::download_verify_logits_row: direct decode not ready");
    direct_->download_logits_row(logits_dev_.address(), row, out);
    if (direct_->use_fp8_lm() && lm_head_wsc_host_.size() == out.size()) {
        for (size_t v = 0; v < out.size(); ++v) {
            out[v] *= lm_head_wsc_host_[v] * row_xsc;
        }
    }
}

void Mistral5::mtp_commit_accepted(std::span<const int32_t> accepted_tokens) {
    const uint32_t k = uint32_t(accepted_tokens.size());
    if (k == 0 || k > spec_pending_T_)
        throw std::invalid_argument("Mistral5::mtp_commit_accepted: invalid k");
    const int next_st = state_side_ ^ 1;
    const bool use_direct_snap = mtp_active_ && direct_ && direct_->decode_ready() && !synapse_dirty_;

    // 1. Roll back all 32 GDP states to exact post-token-(k-1) snapshot (+ last_h_final on Direct fast path!)
    const uint64_t ssm_dst_off  = ssm_slot_side_off(active_slot_, next_st);
    const uint64_t conv_dst_off = conv_slot_side_off(active_slot_, next_st);
    if (use_direct_snap) {
        direct_->commit_snap(k - 1, n_gdp_,
                             gdp_ssm_snap_.address(), gdp_ssm_pool_.address() + ssm_dst_off,
                             gdp_conv_snap_.address(), gdp_conv_pool_.address() + conv_dst_off,
                             h_final_dev_.address(), last_h_final_pool_.address() + last_h_slot_off(active_slot_));
    } else {
        const uint64_t ssm_b = ssm_layer_bytes();
        const uint64_t conv_b = conv_layer_bytes();
        const uint64_t ssm_off = uint64_t(k - 1) * ssm_b;
        const uint64_t conv_off = uint64_t(k - 1) * conv_b;
        for (uint32_t gi = 0; gi < n_gdp_; ++gi) {
            stream_.copy(gdp_ssm_snap_, uint64_t(gi) * kMaxSpecT * ssm_b + ssm_off,
                         gdp_ssm_pool_, ssm_dst_off + uint64_t(gi) * ssm_b, ssm_b);
            stream_.copy(gdp_conv_snap_, uint64_t(gi) * kMaxSpecT * conv_b + conv_off,
                         gdp_conv_pool_, conv_dst_off + uint64_t(gi) * conv_b, conv_b);
        }
    }
    state_side_ = next_st;
    pos_ = spec_old_pos_ + k;
    spec_pending_T_ = 0;

    // 2. Sync MTP KV cache for accepted tokens 1..k-1 (row spec_old_pos_-1 was already filled by Draft 1 using exact last_h_final_!)
    if (mtp_active_) {
        if (k > 1) {
            if (direct_ && direct_->mtp_direct_ready()) {
                for (uint32_t i = 1; i < k; ++i) {
                    int32_t tk[1] = {accepted_tokens[i]};
                    run_mtp_step(tk, h_final_dev_, uint64_t(i - 1) * cfg_.hidden * 2ull,
                                 spec_old_pos_ + i - 1, mtp_h_buf_[0], nullptr);
                }
            } else {
                run_mtp_step(accepted_tokens.subspan(1, k - 1), h_final_dev_, 0, spec_old_pos_, mtp_h_buf_[0], nullptr);
            }
        }
        mtp_pos_ = pos_ - 1;
        if (!use_direct_snap) {
            stream_.copy(h_final_dev_, uint64_t(k - 1) * cfg_.hidden * 2ull,
                         last_h_final_pool_, last_h_slot_off(active_slot_), uint64_t(cfg_.hidden) * 2ull);
            stream_.synchronize();
            synapse_dirty_ = false;
        }
        has_last_h_ = true;
    }
}

std::vector<int32_t> Mistral5::mtp_verify_greedy(int32_t cur_tok, uint32_t depth) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!mtp_active_ || !has_last_h_ || pos_ == 0 || depth == 0) {
        int32_t in_t[1] = {cur_tok};
        int32_t nxt = forward_argmax(in_t);
        last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return {nxt};
    }
    depth = std::min<uint32_t>(depth, kMaxSpecT - 1);
    if (pos_ + depth + 1 > max_ctx_) {
        depth = max_ctx_ > pos_ + 1 ? max_ctx_ - pos_ - 1 : 0;
        if (depth == 0) {
            int32_t in_t[1] = {cur_tok};
            int32_t nxt = forward_argmax(in_t);
            last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return {nxt};
        }
    }

    auto drafts = mtp_draft(cur_tok, depth);
    std::vector<int32_t> cand;
    cand.reserve(1 + drafts.size());
    cand.push_back(cur_tok);
    for (int32_t d : drafts) cand.push_back(d);

    int32_t target_am[kMaxSpecT] = {};
    run_chunk(cand, false, nullptr, target_am, /*save_snaps=*/true, /*all_logits=*/true);

    // Greedy accept: target_am[i] predicts token after cand[i] (should match drafts[i] = cand[i+1])
    std::vector<int32_t> emitted;
    emitted.reserve(cand.size());
    uint32_t n_acc = 0;
    for (uint32_t i = 0; i < drafts.size(); ++i) {
        emitted.push_back(target_am[i]);
        if (target_am[i] != drafts[i]) break;
        ++n_acc;
    }
    if (n_acc == drafts.size()) {
        emitted.push_back(target_am[drafts.size()]);  // Bonus token!
    }
    mtp_dft_tot_ += drafts.size();
    mtp_acc_tot_ += n_acc;

    // Accepted input tokens that stay in target KV = cand[0 .. n_acc] (count = n_acc + 1 = emitted.size())
    mtp_commit_accepted(std::span<const int32_t>(cand.data(), n_acc + 1));
    if (synapse_dirty_) {
        stream_.synchronize();
        synapse_dirty_ = false;
    }
    if (direct_) direct_->restore_sram_constants();
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return emitted;
}

static uint32_t pick_direct_pf_chunk(size_t rem, bool allow_partial) {
    static constexpr uint32_t kChunksDir[] = {4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 4, 1};
    static const int partial_pct = [] {
        const char* e = std::getenv("G2E_M5_PF_PARTIAL");
        if (!e || !e[0]) return 75;
        const int v = std::atoi(e);
        return (v < 0) ? 0 : (v > 100 ? 100 : v);
    }();
    if (allow_partial && partial_pct > 0 && rem > 4 && rem < 4096) {
        const uint32_t pad = Mistral5Direct::prefill_pad_bucket(uint32_t(rem));
        if (rem == pad || (rem <= 15 && rem >= 5) ||
            (uint64_t(rem) * 100ull >= uint64_t(partial_pct) * uint64_t(pad))) {
            return uint32_t(rem);
        }
    }
    for (uint32_t c : kChunksDir) {
        if (c <= rem) return c;
    }
    return 1;
}

std::vector<float> Mistral5::forward(std::span<const int32_t> tokens, bool want_logits) {
    if (tokens.empty()) return {};
    const auto t0 = std::chrono::steady_clock::now();
    static constexpr uint32_t kChunksSyn[] = {2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 1};
    const bool use_dir = (direct_ && direct_->prefill_ready() && !dump_);
    const bool allow_partial = use_dir && direct_->prefill_supports_partial();
    std::vector<float> out;
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t rem = tokens.size() - off;
        uint32_t ch = 1;
        if (dump_ && rem <= kMaxT) {
            ch = uint32_t(rem);
        } else if (use_dir) {
            ch = pick_direct_pf_chunk(rem, allow_partial);
        } else {
            for (uint32_t c : kChunksSyn) {
                if (c <= rem) { ch = c; break; }
            }
        }
        const bool last = (off + ch == tokens.size());
        run_chunk(tokens.subspan(off, ch), last && want_logits, last && want_logits ? &out : nullptr, nullptr);
        off += ch;
    }
    if (!want_logits) stream_.synchronize();
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

int32_t Mistral5::forward_argmax(std::span<const int32_t> tokens) {
    if (tokens.empty()) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    static constexpr uint32_t kChunksSyn[] = {2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 1};
    const bool use_dir = (direct_ && direct_->prefill_ready());
    const bool allow_partial = use_dir && direct_->prefill_supports_partial();
    int32_t tok = -1;
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t rem = tokens.size() - off;
        uint32_t ch = 1;
        if (use_dir) {
            ch = pick_direct_pf_chunk(rem, allow_partial);
        } else {
            for (uint32_t c : kChunksSyn) {
                if (c <= rem) { ch = c; break; }
            }
        }
        const bool last = (off + ch == tokens.size());
        run_chunk(tokens.subspan(off, ch), false, nullptr, last ? &tok : nullptr);
        off += ch;
    }
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return tok;
}

// ---- Multi-Slot True Batched Decode & Batched MTP (B = 1..8 concurrent sequences) ----

void Mistral5::run_decode_batch_impl(std::span<const uint32_t> slots,
                                     std::span<const int32_t> tokens,
                                     uint32_t K_slot, bool save_snaps,
                                     bool want_logits, std::vector<float>* logits_out,
                                     int32_t* argmax_out, M5TopKPart* topk_out) {
    const uint32_t B = uint32_t(slots.size());
    if (!batch_decode_enabled() || B == 0 || B > 8u || (K_slot != 1u && K_slot != 4u))
        throw std::logic_error("Mistral5::run_decode_batch_impl: invalid batch params or not ready");
    if (tokens.size() != size_t(B) * K_slot)
        throw std::invalid_argument("Mistral5::run_decode_batch_impl: tokens size mismatch");

    // 1. Ensure every slot has enough KV capacity for pos + K_slot before syncing active_slot_
    const uint32_t saved_slot = active_slot_;
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t sid = slots[b];
        if (sid >= seqs_.size()) throw std::out_of_range("Mistral5::run_decode_batch_impl: bad slot");
        select_slot(sid);
        const uint32_t avail = pos_ + K_slot;
        if (avail > max_ctx_) throw std::runtime_error("Mistral5::run_decode_batch_impl: exceeds max_context");
        const uint32_t req_cap = std::max(kv_bucket(avail), Mistral5Direct::decode_kv_required_cap(avail));
        if (req_cap > cap_) set_capacity(req_cap);
    }
    select_slot(saved_slot);

    if (synapse_dirty_) {
        stream_.synchronize();
        synapse_dirty_ = false;
    }
    if (direct_) direct_->restore_sram_constants();

    // 2. Sync active_slot_ into seqs_[active_slot_] so all slots live uniformly in seqs_[]
    struct ScopedSeqSync {
        Mistral5& m;
        explicit ScopedSeqSync(Mistral5& self) : m(self) { m.swap_seq(m.seqs_[m.active_slot_]); }
        ~ScopedSeqSync() { m.swap_seq(m.seqs_[m.active_slot_]); }
    } guard(*this);

    std::array<std::vector<uint64_t>, 8> kc_a, vc_a, ikc_a, iks_a;
    M5DirectBatchView bv{};
    bv.B              = B;
    bv.K_slot         = K_slot;
    bv.max_slots      = max_slots_;
    bv.save_snaps     = save_snaps;
    bv.export_h_final = mtp_active_;
    bv.gdp_ssm_pool   = gdp_ssm_pool_.address();
    bv.gdp_conv_pool  = gdp_conv_pool_.address();
    bv.gdp_ssm_snap   = save_snaps ? gdp_ssm_snap_.address() : 0ull;
    bv.gdp_conv_snap  = save_snaps ? gdp_conv_snap_.address() : 0ull;
    bv.h_final_dst    = h_final_dev_.address();
    bv.logits_dst     = logits_dev_.address();

    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t sid = slots[b];
        const auto& sq = seqs_[sid];
        kc_a[b].resize(n_mqa_);
        vc_a[b].resize(n_mqa_);
        ikc_a[b].resize(n_mqa_);
        if (fp8_ik_) iks_a[b].resize(n_mqa_);
        for (uint32_t i = 0; i < n_mqa_; ++i) {
            kc_a[b][i]  = sq.k_cache[i].address();
            vc_a[b][i]  = sq.v_cache[i].address();
            ikc_a[b][i] = sq.ik_cache[i].address();
            if (fp8_ik_) iks_a[b][i] = sq.ik_scale[i].address();
        }
        auto& sl = bv.slots[b];
        sl.slot_id  = int32_t(sid);
        sl.in_side  = sq.state_side;
        sl.out_side = sq.state_side ^ 1;
        sl.pos      = sq.pos;
        sl.cap      = sq.cap;
        sl.kc       = kc_a[b].data();
        sl.vc       = vc_a[b].data();
        sl.ikc      = ikc_a[b].data();
        sl.iks      = fp8_ik_ ? iks_a[b].data() : nullptr;
    }

    direct_->run_decode_batch(tokens, bv, want_logits, logits_out, argmax_out, topk_out);

    if (!save_snaps) {
        bool copied_h = false;
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t sid = slots[b];
            auto& sq = seqs_[sid];
            const uint32_t old_pos = sq.pos;
            sq.state_side ^= 1;
            sq.pos += K_slot;
            if (mtp_active_) {
                if (sq.has_last_h && old_pos > 0 && direct_->mtp_direct_ready()) {
                    direct_->run_mtp_step(tokens[b * K_slot], old_pos - 1, sq.cap,
                                          sq.mtp_k_cache.address(), sq.mtp_v_cache.address(), sq.mtp_ik_cache.address(),
                                          last_h_final_pool_.address() + last_h_slot_off(sid),
                                          mtp_h_buf_[0].address(), logits_dev_.address(), nullptr,
                                          fp8_ik_ ? sq.mtp_ik_scale.address() : 0ull);
                }
                const uint64_t src_off = uint64_t(b * K_slot + (K_slot - 1u)) * cfg_.hidden * 2ull;
                stream_.copy(h_final_dev_, src_off, last_h_final_pool_, last_h_slot_off(sid), uint64_t(cfg_.hidden) * 2ull);
                copied_h = true;
                sq.mtp_pos = sq.pos - 1;
                sq.has_last_h = true;
            }
        }
        if (copied_h) {
            stream_.synchronize();
            synapse_dirty_ = false;
        }
    }
}

std::vector<int32_t> Mistral5::decode_batch_argmax(std::span<const uint32_t> slots,
                                                   std::span<const int32_t> tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> out(slots.size(), -1);
    run_decode_batch_impl(slots, tokens, 1u, false, false, nullptr, out.data(), nullptr);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<M5TopKPart> Mistral5::decode_batch_topk(std::span<const uint32_t> slots,
                                                    std::span<const int32_t> tokens) {
    if (!topk_enabled()) throw std::logic_error("Mistral5::decode_batch_topk: on-device TopK not ready");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<M5TopKPart> out(slots.size());
    run_decode_batch_impl(slots, tokens, 1u, false, false, nullptr, nullptr, out.data());
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<float> Mistral5::decode_batch_logits(std::span<const uint32_t> slots,
                                                 std::span<const int32_t> tokens) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out;
    run_decode_batch_impl(slots, tokens, 1u, false, true, &out, nullptr, nullptr);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<std::vector<int32_t>> Mistral5::mtp_draft_batch(std::span<const uint32_t> slots,
                                                            std::span<const int32_t> cur_toks,
                                                            uint32_t depth) {
    const uint32_t B = uint32_t(slots.size());
    if (!mtp_batch_enabled() || B == 0 || B > 8u || cur_toks.size() != B)
        throw std::logic_error("Mistral5::mtp_draft_batch: not ready or bad args");
    depth = std::min<uint32_t>(depth, kMaxSpecT - 1u);
    std::vector<std::vector<int32_t>> drafts(B);
    if (depth == 0) return drafts;

    // Ensure KV capacity covers pos - 1 + depth for every slot
    const uint32_t saved_slot = active_slot_;
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t sid = slots[b];
        if (sid >= seqs_.size()) throw std::out_of_range("Mistral5::mtp_draft_batch: bad slot");
        select_slot(sid);
        if (!has_last_h_ || pos_ == 0)
            throw std::logic_error("Mistral5::mtp_draft_batch: slot missing last_h_final");
        const uint32_t avail = pos_ + depth;
        const uint32_t req_cap = std::max(kv_bucket(avail), Mistral5Direct::decode_kv_required_cap(avail));
        if (req_cap > cap_) set_capacity(req_cap);
    }
    select_slot(saved_slot);

    if (synapse_dirty_) {
        stream_.synchronize();
        synapse_dirty_ = false;
    }
    if (direct_) direct_->restore_sram_constants();

    struct ScopedSeqSync {
        Mistral5& m;
        explicit ScopedSeqSync(Mistral5& self) : m(self) { m.swap_seq(m.seqs_[m.active_slot_]); }
        ~ScopedSeqSync() { m.swap_seq(m.seqs_[m.active_slot_]); }
    } guard(*this);

    std::vector<int32_t> in_toks(cur_toks.begin(), cur_toks.end());
    std::vector<int32_t> pred_toks(B, 0);
    std::vector<M5BatchMtpSlot> mslots(B);
    for (uint32_t b = 0; b < B; ++b) drafts[b].reserve(depth);

    for (uint32_t d = 0; d < depth; ++d) {
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t sid = slots[b];
            const auto& sq = seqs_[sid];
            mslots[b].slot_id = int32_t(sid);
            mslots[b].mtp_pos = sq.pos - 1u + d;
            mslots[b].cap     = sq.cap;
            mslots[b].kc      = sq.mtp_k_cache.address();
            mslots[b].vc      = sq.mtp_v_cache.address();
            mslots[b].ikc     = sq.mtp_ik_cache.address();
            mslots[b].iks     = fp8_ik_ ? sq.mtp_ik_scale.address() : 0ull;
        }
        const uint64_t h_in_addr  = (d == 0) ? last_h_final_pool_.address() : mtp_h_buf_[(d - 1u) & 1u].address();
        const uint64_t h_out_addr = mtp_h_buf_[d & 1u].address();
        direct_->run_mtp_draft_batch(B, in_toks, mslots, h_in_addr, (d == 0), h_out_addr,
                                     logits_dev_.address(), pred_toks.data());
        for (uint32_t b = 0; b < B; ++b) {
            drafts[b].push_back(pred_toks[b]);
            in_toks[b] = pred_toks[b];
        }
    }
    return drafts;
}

std::vector<int32_t> Mistral5::mtp_verify_batch_argmax(std::span<const uint32_t> slots,
                                                       std::span<const int32_t> cand_tokens_flat,
                                                       uint32_t K_slot) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> out(slots.size() * K_slot, -1);
    run_decode_batch_impl(slots, cand_tokens_flat, K_slot, /*save_snaps=*/true,
                          false, nullptr, out.data(), nullptr);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<M5TopKPart> Mistral5::mtp_verify_batch_topk(std::span<const uint32_t> slots,
                                                        std::span<const int32_t> cand_tokens_flat,
                                                        uint32_t K_slot) {
    if (!topk_enabled()) throw std::logic_error("Mistral5::mtp_verify_batch_topk: on-device TopK not ready");
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<M5TopKPart> out(slots.size() * K_slot);
    run_decode_batch_impl(slots, cand_tokens_flat, K_slot, /*save_snaps=*/true,
                          false, nullptr, nullptr, out.data());
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

std::vector<float> Mistral5::mtp_verify_batch_logits(std::span<const uint32_t> slots,
                                                     std::span<const int32_t> cand_tokens_flat,
                                                     uint32_t K_slot) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> out;
    run_decode_batch_impl(slots, cand_tokens_flat, K_slot, /*save_snaps=*/true,
                          true, &out, nullptr, nullptr);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

void Mistral5::mtp_commit_batch(std::span<const uint32_t> slots,
                                std::span<const uint32_t> acc_counts,
                                std::span<const int32_t> cand_tokens_flat,
                                uint32_t K_slot) {
    const uint32_t B = uint32_t(slots.size());
    if (!batch_decode_enabled() || B == 0 || B > 8u || acc_counts.size() != B ||
        cand_tokens_flat.size() != size_t(B) * K_slot || K_slot != 4u)
        throw std::invalid_argument("Mistral5::mtp_commit_batch: invalid args");

    struct ScopedSeqSync {
        Mistral5& m;
        explicit ScopedSeqSync(Mistral5& self) : m(self) { m.swap_seq(m.seqs_[m.active_slot_]); }
        ~ScopedSeqSync() { m.swap_seq(m.seqs_[m.active_slot_]); }
    } guard(*this);

    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t sid = slots[b];
        const uint32_t k = acc_counts[b];
        if (k == 0 || k > K_slot) throw std::invalid_argument("Mistral5::mtp_commit_batch: bad acc_count");
        auto& sq = seqs_[sid];
        const uint32_t old_pos = sq.pos;
        const int next_st = sq.state_side ^ 1;
        const uint64_t hf_slot_base = h_final_dev_.address() + uint64_t(b) * K_slot * cfg_.hidden * 2ull;

        direct_->commit_snap(k - 1u, n_gdp_,
                             gdp_ssm_snap_.address()  + ssm_snap_batch_off(b),
                             gdp_ssm_pool_.address()  + ssm_slot_side_off(sid, next_st),
                             gdp_conv_snap_.address() + conv_snap_batch_off(b),
                             gdp_conv_pool_.address() + conv_slot_side_off(sid, next_st),
                             hf_slot_base,
                             last_h_final_pool_.address() + last_h_slot_off(sid));
        sq.state_side = next_st;
        sq.pos = old_pos + k;
        if (mtp_active_) {
            if (k > 1u && direct_->mtp_direct_ready()) {
                for (uint32_t i = 1; i < k; ++i) {
                    direct_->run_mtp_step(cand_tokens_flat[b * K_slot + i], old_pos + i - 1u, sq.cap,
                                          sq.mtp_k_cache.address(), sq.mtp_v_cache.address(), sq.mtp_ik_cache.address(),
                                          hf_slot_base + uint64_t(i - 1u) * cfg_.hidden * 2ull,
                                          mtp_h_buf_[0].address(), logits_dev_.address(), nullptr,
                                          fp8_ik_ ? sq.mtp_ik_scale.address() : 0ull);
                }
            }
            sq.mtp_pos = sq.pos - 1u;
            sq.has_last_h = true;
        }
    }
}

}  // namespace g2e
