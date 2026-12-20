// Native Direct MME + TPC + SRAM DFlash2 speculative drafter (decoupled from any target model via DFlash2TargetView).
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace g2e {

namespace {

uint64_t al256(uint64_t x) { return (x + 255ull) & ~255ull; }
std::string DL(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }

DirectTpcTensor dtt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
    DirectTpcTensor t{};
    t.addr = addr;
    t.dtype = dt;
    t.dims = uint32_t(sizes.size());
    uint32_t i = 0;
    for (auto s : sizes) t.sizes[i++] = s;
    for (; i < 5; ++i) t.sizes[i] = 1;
    return t;
}

template <typename P>
std::vector<uint32_t> dsrf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

}  // namespace

Qwen4DFlash2Config Qwen4DFlash2Config::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    Qwen4DFlash2Config c;
    c.layers           = j.value("layers", 5u);
    c.hidden           = j.value("hidden", 2560u);
    c.intermediate     = j.value("intermediate", 7680u);
    c.heads            = j.value("heads", 32u);
    c.kv_heads         = j.value("kv_heads", 8u);
    c.head_dim         = j.value("head_dim", 128u);
    c.vocab            = j.value("vocab", 248320u);
    c.sliding_window   = j.value("sliding_window", 2048u);
    c.block_size       = j.value("block_size", 8u);
    c.conv_group_size  = j.value("conv_group_size", 16u);
    c.conv_kernel_size = j.value("conv_kernel_size", 2u);
    c.mask_token_id    = j.value("mask_token_id", 248077);
    c.selector_rank    = j.value("selector_rank", 256u);
    c.selector_top_k   = j.value("selector_top_k", 16u);
    c.eps              = j.value("rms_norm_eps", 1e-6f);
    c.rope_theta       = j.value("rope_theta", 10000.0f);
    if (j.contains("target_layer_ids") && j["target_layer_ids"].is_array()) {
        c.target_layer_ids.clear();
        for (const auto& x : j["target_layer_ids"]) c.target_layer_ids.push_back(x.get<uint32_t>());
    }
    return c;
}

Qwen4ExpDFlash2::Qwen4ExpDFlash2(const DFlash2TargetView& view, DirectRuntime& rt, const WeightPack& draft_pack, uint32_t max_slots)
    : view_(view), rt_(rt), w_(draft_pack), cfg_(Qwen4DFlash2Config::from_pack(draft_pack)) {
    const std::string& mme_dir = view_.mme_dir;
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);

    static const char* kKernels[] = {
        "q4e_df2_norm_bf16_gaudi2",
        "q4e_df2_gconv_bf16_gaudi2",
        "q4e_df2_ctx_kv_prep_bf16_gaudi2",
        "q4e_df2_qkv_prep_bf16_gaudi2",
        "q4e_df2_sm_bf16_gaudi2",
        "q4e_df2_attn_merge_bf16_gaudi2",
        "q4e_df2_swiglu_bf16_gaudi2",
        "q4e_df2_embed_bf16_gaudi2",
        "q4e_df2_top16_part_gaudi2",
        "q4e_df2_select_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4e_dflash2] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    static const char* kMmeReq[] = {
        "df2_fc_1", "df2_fc_8", "df2_fc_64",
        "df2_ctx_kv_1", "df2_ctx_kv_8", "df2_ctx_kv_64",
        "df2_conv_kp_8", "df2_qkv_8", "df2_o_8", "df2_gu_8", "df2_dn_8",
        "df2_hproj_7", "df2_lmhead_7",
        "df2_qk8_128", "df2_pv8_128",
        "df2_qk8_256", "df2_pv8_256",
        "df2_qk8_512", "df2_pv8_512",
        "df2_qk8_1024", "df2_pv8_1024",
        "df2_qk8_2048", "df2_pv8_2048",
    };
    for (const char* n : kMmeReq) {
        if (!std::filesystem::exists(mme_dir + "/" + n)) {
            std::fprintf(stderr, "[q4e_dflash2] disabled (missing MME template %s/%s)\n", mme_dir.c_str(), n);
            return;
        }
    }

    for (const char* k : kKernels) isa_[k] = rt_.load_tpc_elf(tpc_dir + "/" + k + ".o");
    for (const char* k : {
             "q4e_df2_vc_ctx_kv_raw_bf16_gaudi2",
             "q4e_df2_vc_ctx_kv_raw_f8s_bf16_gaudi2",
             "q4e_df2_vc_build_sel_gaudi2",
             "q4e_df2_vc_gather_rerope_gaudi2",
             "q4e_df2_vc_sm_topk_sel_gaudi2",
         }) {
        const std::string kp = tpc_dir + "/" + k + ".o";
        if (std::filesystem::exists(kp)) isa_[k] = rt_.load_tpc_elf(kp);
    }
    if (std::filesystem::exists(tpc_dir + "/q4e_df2_top16_part_f8s_gaudi2.o")) {
        isa_["q4e_df2_top16_part_f8s_gaudi2"] = rt_.load_tpc_elf(tpc_dir + "/q4e_df2_top16_part_f8s_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4e_df2_gconv_norm_bf16_gaudi2.o")) {
        isa_["q4e_df2_gconv_norm_bf16_gaudi2"] = rt_.load_tpc_elf(tpc_dir + "/q4e_df2_gconv_norm_bf16_gaudi2.o");
    }
    if (std::filesystem::exists(tpc_dir + "/q4e_df2_fuse_succ_gaudi2.o") &&
        std::filesystem::exists(tpc_dir + "/q4e_df2_tree16_gaudi2.o")) {
        isa_["q4e_df2_fuse_succ_gaudi2"] = rt_.load_tpc_elf(tpc_dir + "/q4e_df2_fuse_succ_gaudi2.o");
        isa_["q4e_df2_tree16_gaudi2"]    = rt_.load_tpc_elf(tpc_dir + "/q4e_df2_tree16_gaudi2.o");
        if (std::filesystem::exists(tpc_dir + "/q4e_df2_fuse_succ_dv_gaudi2.o")) {
            isa_["q4e_df2_fuse_succ_dv_gaudi2"] = rt_.load_tpc_elf(tpc_dir + "/q4e_df2_fuse_succ_dv_gaudi2.o");
        }
        has_tree16_ = true;
    }
    if (view_.dv_vocab > 0 && view_.dv_lm_head_f8_q && view_.dv_ids_dev) {
        const std::string suf = "_f8_n" + std::to_string(view_.dv_vocab);
        int loaded_dv = 0;
        for (const std::string& nm : {"df2_lmhead_7" + suf, "df2_lmhead_8" + suf, "v16_lmhead" + suf}) {
            if (!mme_.count(nm) && std::filesystem::exists(mme_dir + "/" + nm)) {
                mme_[nm] = MmeTemplate::load_dir(mme_dir + "/" + nm);
                ++loaded_dv;
            }
        }
        if (loaded_dv > 0 && isa_.count("q4e_df2_fuse_succ_dv_gaudi2") &&
            std::getenv("G2E_Q4E_DF2_DV") && std::string(std::getenv("G2E_Q4E_DF2_DV")) == "1") {
            std::fprintf(stderr, "[q4e_dflash2] pruned draft vocab active: %u/%u tokens (%d MME templates)\n",
                         view_.dv_vocab, cfg_.vocab, loaded_dv);
        }
    }
    for (const char* n : kMmeReq) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    if (std::filesystem::exists(mme_dir + "/df2_fc_512") &&
        std::filesystem::exists(mme_dir + "/df2_ctx_kv_512")) {
        mme_["df2_fc_512"] = MmeTemplate::load_dir(mme_dir + "/df2_fc_512");
        mme_["df2_ctx_kv_512"] = MmeTemplate::load_dir(mme_dir + "/df2_ctx_kv_512");
        has_ingest_512_ = true;
    }

    // Optional B=16 / S=8 MME templates for 2-step contextualized / tree draft16
    static const char* kMmeB16[] = {
        "df2_conv_kp_16", "df2_qkv_16", "df2_o_16", "df2_gu_16", "df2_dn_16",
        "df2_hproj_8", "df2_lmhead_8_f8",
        "df2_qk16_128", "df2_pv16_128",
        "df2_qk16_256", "df2_pv16_256",
        "df2_qk16_512", "df2_pv16_512",
        "df2_qk16_1024", "df2_pv16_1024",
        "df2_qk16_2048", "df2_pv16_2048",
    };
    bool ok_b16 = true;
    for (const char* n : kMmeB16) {
        if (!std::filesystem::exists(mme_dir + "/" + n)) { ok_b16 = false; break; }
    }
    if (ok_b16) {
        for (const char* n : kMmeB16) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
        has_b16_ = true;
    }

    // Precompute full-128 NeoX RoPE inv_freq + recurrence step (eliminates 131K std::cos/sin calls on T=2048!)
    inv_freq_.resize(cfg_.head_dim / 2);
    cos_step_.resize(cfg_.head_dim / 2);
    sin_step_.resize(cfg_.head_dim / 2);
    for (uint32_t i = 0; i < cfg_.head_dim / 2; ++i) {
        const double f = 1.0 / std::pow(double(cfg_.rope_theta), double(2 * i) / double(cfg_.head_dim));
        inv_freq_[i] = float(f);
        cos_step_[i] = std::cos(double(inv_freq_[i]));
        sin_step_[i] = std::sin(double(inv_freq_[i]));
    }

    // Stack L0..L4 k_norm [5, 128] BF16 into a single contiguous device buffer
    {
        const uint64_t bytes = uint64_t(cfg_.layers) * cfg_.head_dim * 2;
        std::vector<uint8_t> kn(bytes);
        for (uint32_t L = 0; L < cfg_.layers; ++L) {
            const auto raw = w_.read(DL(L, "k_norm"));
            std::memcpy(kn.data() + uint64_t(L) * cfg_.head_dim * 2, raw.data(), cfg_.head_dim * 2);
        }
        k_norms_all_ = DeviceBuffer(*view_.dev, al256(bytes));
        rt_.pdma_h2d_sync(kn.data(), k_norms_all_.address(), bytes);
    }

    // Allocate scratch at SRAM offset 16 MiB (sized for Bmax=16, Smax=8; ends at ~23.7 MiB << 46 MiB!)
    const uint64_t Bmax = std::max<uint64_t>(cfg_.block_size, has_b16_ ? 16ull : 8ull);
    const uint64_t Smax = std::max<uint64_t>(cfg_.block_size - 1, has_b16_ ? 8ull : 7ull);
    const uint64_t H = cfg_.hidden, F = cfg_.intermediate;
    const uint64_t C_coeff = 4ull * (H / cfg_.conv_group_size);
    const uint64_t K_fc = uint64_t(cfg_.target_layer_ids.size()) * H;
    const uint64_t NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim, W = cfg_.sliding_window;
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    s_.ctx_h   = take(64 * H * 2);
    s_.ctx_kv  = take(64 * cfg_.layers * 2 * KV * D * 2);
    s_.h0      = take(Bmax * H * 2);
    s_.h1      = take(Bmax * H * 2);
    s_.xn      = take(Bmax * H * 2);
    s_.xc      = take(Bmax * H * 2);
    s_.y       = take(Bmax * H * 2);
    s_.coeff   = take(Bmax * C_coeff * 2);
    s_.qkv     = take(Bmax * (NH + 2 * KV) * D * 2);
    s_.q_out   = take(KV * Bmax * (NH / KV) * D * 2);
    s_.k_blk   = take(KV * Bmax * D * 2);
    s_.v_blk   = take(KV * Bmax * D * 2);
    s_.sc_ctx  = take(KV * Bmax * (NH / KV) * W * 2);
    s_.pr_ctx  = take(KV * Bmax * (NH / KV) * W * 2);
    s_.o_ctx   = take(KV * Bmax * (NH / KV) * D * 2);
    s_.o_blk   = take(KV * Bmax * (NH / KV) * D * 2);
    s_.ao      = take(Bmax * NH * D * 2);
    s_.gu      = take(Bmax * 2 * F * 2);
    s_.act     = take(Bmax * F * 2);
    s_.h_proj  = take(Bmax * cfg_.selector_rank * 2);
    s_.t16_scr = take(Smax * 3 * 64 * 4);
    s_.t16_val = take(Smax * 3 * 64 * 4);  // 256B-aligned per (p, s) -> ZERO SRAM RMW races!
    s_.t16_idx = take(Smax * 3 * 64 * 4);  // 256B-aligned per (p, s) -> ZERO SRAM RMW races!
    s_.xq_f8   = take(std::max<uint64_t>(Bmax * F, 16ull * K_fc));  // F8 activation scratch
    s_.xq_sc   = take(std::max<uint64_t>(Bmax, 16ull) * 64 * 4);        // 256B-aligned F32 [64, 16] row scales -> ZERO SRAM RMW races!
    s_.tree_cands = take(15ull * 64 * 4);                        // 3.75 KiB i32 [64, 15]
    s_.tree_unary = take(15ull * 64 * 4);                        // 3.75 KiB f32 [64, 15]
    s_.fused_succ = take(15ull * 16 * cfg_.selector_rank * 2);   // 120 KiB bf16 [256, 16, 15]
    s_.tree_scr   = take(64 * 4);                                // 256 B f32 [64] VRF->SRF tag bridge

    const uint64_t sram_off = 16ull << 20;
    const bool use_sram = !(std::getenv("G2E_Q4E_DIRECT_SRAM") && std::string(std::getenv("G2E_Q4E_DIRECT_SRAM")) == "0");
    uint64_t base = 0;
    if (use_sram && sram_off + at <= rt_.sram_usable()) {
        base = al256(rt_.sram_base() + sram_off);
        sram_scratch_ = true;
    } else {
        scratch_hbm_ = DeviceBuffer(*view_.dev, at);
        base = scratch_hbm_.address();
    }
    for (uint64_t* f : {
             &s_.ctx_h, &s_.ctx_kv, &s_.h0, &s_.h1, &s_.xn, &s_.xc, &s_.y, &s_.coeff,
             &s_.qkv, &s_.q_out, &s_.k_blk, &s_.v_blk, &s_.sc_ctx, &s_.pr_ctx, &s_.o_ctx,
             &s_.o_blk, &s_.ao, &s_.gu, &s_.act, &s_.h_proj, &s_.t16_scr, &s_.t16_val, &s_.t16_idx,
             &s_.xq_f8, &s_.xq_sc, &s_.tree_cands, &s_.tree_unary, &s_.fused_succ, &s_.tree_scr}) {
        *f += base;
    }

    logits_dev_ = DeviceBuffer(*view_.dev, std::max<uint64_t>(Smax, has_b16_ ? 16ull : Smax) * cfg_.vocab * 4);
    ctrl_dev_   = DeviceBuffer(*view_.dev, al256(kCtrlBytes));
    ctrl_host_.assign(kCtrlBytes, 0);
    if (has_ingest_512_) {
        const uint64_t b_h   = al256(512ull * H * 2);
        const uint64_t b_kv  = al256(512ull * cfg_.layers * 2 * KV * D * 2);
        const uint64_t b_cs  = al256(2048ull * 256ull * 4);
        const uint64_t b_pos = 4ull * 256ull;
        const uint64_t b_xq  = al256(512ull * K_fc);
        const uint64_t b_xsc = al256(512ull * 64ull * 4ull);
        ctx512_hbm_  = DeviceBuffer(*view_.dev, b_h + b_kv + b_cs + b_pos + b_xq + b_xsc);
        ctx512_h_    = ctx512_hbm_.address();
        ctx512_kv_   = ctx512_h_ + b_h;
        ctx512_cs_   = ctx512_kv_ + b_kv;
        ctx2048_pos_ = ctx512_cs_ + b_cs;
        ctx512_xq_   = ctx2048_pos_ + b_pos;
        ctx512_xsc_  = ctx512_xq_ + b_xq;
        cs512_host_.resize(2048ull * 256ull);
    }

    init_fp8();
    if (!fp8_ready_) has_b16_ = false;  // df2_lmhead_8_f8 requires target FP8 lm_head
    for (uint32_t i = 0; i < std::max(1u, max_slots); ++i) add_slot();
    ready_ = true;
    std::fprintf(stderr, "[q4e_dflash2] ready (%uL, B=%u, b16=%d, tree16=%d, W=%u, fp8=%d, scratch=%.2f MiB in %s, %u slot(s) x %.1f MiB)\n",
                 cfg_.layers, cfg_.block_size, has_b16_ ? 1 : 0, has_tree16_ ? 1 : 0, cfg_.sliding_window, fp8_ready_ ? 1 : 0,
                 double(at) / double(1u << 20), sram_scratch_ ? "SRAM" : "HBM",
                 uint32_t(slots_.size()), double(state_bytes()) / double(1u << 20));
}

void Qwen4ExpDFlash2::init_fp8() {
    if (!view_.fp8_ready) return;
    const std::string& mme_dir = view_.mme_dir;
    // Only quantize large prefill context projections (fc, ctx_kv); keep 5 small draft transformer
    // layers in exact BF16 (faster at B=8 without quant+rescale overhead AND preserves maximum AL!),
    // while sharing target's FP8 lm_head via df2_lmhead_7_f8 (-260 us/draft!).
    static const char* kF8Mme[] = {"df2_lmhead_7_f8"};
    for (const char* n : kF8Mme) {
        if (!std::filesystem::exists(mme_dir + "/" + n)) return;
    }
    for (const char* n : kF8Mme) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    for (const char* n : {"df2_fc_512_f8", "df2_ctx_kv_512_f8", "v16_lmhead_f8"}) {
        if (std::filesystem::exists(mme_dir + "/" + n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    }
    isa_["q4e_row_quant_f8_gaudi2"] = view_.isa_row_quant_f8;
    isa_["q4e_fp8_rescale_bf16_gaudi2"] = view_.isa_fp8_rescale_bf16;
    isa_["q4e_fp8_rescale_f32_gaudi2"] = view_.isa_fp8_rescale_f32;

    // Optional fused 5-layer B=8 FP8 (opt-in via G2E_Q4E_DF2_LAYER_FP8=1).
    // Default OFF: exact BF16 5-layer drafter improves BOTH AL (4.41 -> 4.49) and net tok/s while saving +462 MiB HBM!
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    const bool want_layer_f8 = (std::getenv("G2E_Q4E_DF2_LAYER_FP8") && std::string(std::getenv("G2E_Q4E_DF2_LAYER_FP8")) == "1");
    static const char* kLayerF8Mme[] = {"df2_qkv_8_f8", "df2_o_8_f8", "df2_gu_8_f8", "df2_dn_8_f8"};
    static const char* kLayerF8Tpc[] = {
        "q4e_df2_gconv_q8_bf16_gaudi2",
        "q4e_df2_qkv_prep_f8s_bf16_gaudi2",
        "q4e_df2_attn_merge_q8_bf16_gaudi2",
        "q4e_df2_gconv_f8s_bf16_gaudi2",
        "q4e_df2_swiglu_f8s_q8_bf16_gaudi2",
    };
    bool ok_lf8 = want_layer_f8;
    for (const char* n : kLayerF8Mme) { if (!std::filesystem::exists(mme_dir + "/" + n)) ok_lf8 = false; }
    for (const char* k : kLayerF8Tpc) { if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) ok_lf8 = false; }
    if (ok_lf8) {
        for (const char* n : kLayerF8Mme) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
        for (const char* k : kLayerF8Tpc) isa_[k] = rt_.load_tpc_elf(tpc_dir + "/" + k + ".o");
        fp8_layer_fused_ = true;
    }

    // Zero-extra-launch fused FP8 ingest_context (T=1, 8, 16, 512): halves fc+ctx_kv traffic (118->59 MB, 236->59 MB on V16!)
    const bool want_ing_f8 = !(std::getenv("G2E_Q4E_DF2_INGEST_FP8") && std::string(std::getenv("G2E_Q4E_DF2_INGEST_FP8")) == "0");
    static const char* kIngestF8Mme[] = {
        "df2_fc_1_f8", "df2_ctx_kv_1_f8",
        "df2_fc_8_f8", "df2_ctx_kv_8_f8",
        "df2_fc_16_f8", "df2_ctx_kv_16_f8",
    };
    static const char* kIngestF8Tpc[] = {
        "q4e_df2_norm_f8s_q8_bf16_gaudi2",
        "q4e_df2_ctx_kv_prep_f8s_bf16_gaudi2",
    };
    bool ok_if8 = want_ing_f8;
    for (const char* n : kIngestF8Mme) { if (!std::filesystem::exists(mme_dir + "/" + n)) ok_if8 = false; }
    for (const char* k : kIngestF8Tpc) { if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) ok_if8 = false; }
    if (ok_if8) {
        for (const char* n : kIngestF8Mme) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
        for (const char* k : kIngestF8Tpc) isa_[k] = rt_.load_tpc_elf(tpc_dir + "/" + k + ".o");
        fp8_ingest_fused_ = true;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> names = {"fc", "ctx_kv"};
    if (fp8_layer_fused_) {
        for (uint32_t L = 0; L < cfg_.layers; ++L) {
            names.push_back(DL(L, "qkv"));
            names.push_back(DL(L, "o"));
            names.push_back(DL(L, "gu"));
            names.push_back(DL(L, "dn"));
        }
    }
    uint64_t q_bytes = 0, snat_bytes = 0, sint_bytes = 0;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<std::string>> by_shape;
    for (const auto& nm : names) {
        const auto& e = w_.at(nm);
        Fp8Weight fw{};
        fw.N = uint32_t(e.shape[0]);
        fw.K = uint32_t(e.shape[1]);
        fw.N_pad = (fw.N + 127u) & ~127u;
        fw.q_off = q_bytes;
        fw.snat_off = snat_bytes;
        fw.sint_off = sint_bytes;
        q_bytes = al256(q_bytes + uint64_t(fw.N) * fw.K);
        snat_bytes = al256(snat_bytes + uint64_t(fw.N) * 4ull);
        sint_bytes = al256(sint_bytes + uint64_t(fw.N_pad) * 4ull);
        fp8_w_.emplace(nm, fw);
        by_shape[{fw.K, fw.N}].push_back(nm);
    }
    fp8_w_q_ = DeviceBuffer(*view_.dev, q_bytes);
    fp8_w_snat_ = DeviceBuffer(*view_.dev, snat_bytes);
    fp8_w_sint_ = DeviceBuffer(*view_.dev, sint_bytes);

    const uint64_t arena = w_.arena().address();
    const uint64_t q_base = fp8_w_q_.address();
    const uint64_t sn_base = fp8_w_snat_.address();
    const uint64_t rq_isa = isa_.at("q4e_row_quant_f8_gaudi2");
    for (const auto& [kn, list] : by_shape) {
        const uint32_t K = kn.first, N = kn.second;
        DirectPlan P(rt_);
        const DirectTpcTensor t[] = {
            dtt(arena, DType::BF16, {K, N}),
            dtt(q_base, DType::F8, {K, N}),
            dtt(sn_base, DType::F32, {1, N}),
        };
        const int tags[] = {0, 1, 2};
        P.add_tpc_grid(rq_isa, t, {}, {N, 1, 1, 1, 1}, 0, std::min<uint32_t>(24u, N), -1, 0, -1, 0xf, tags);
        P.prepare();
        for (const auto& nm : list) {
            const auto& fw = fp8_w_.at(nm);
            P.patch_addr(0, arena + w_.at(nm).offset);
            P.patch_addr(1, q_base + fw.q_off);
            P.patch_addr(2, sn_base + fw.snat_off);
            P.run();
        }
    }
    HostBuffer h_nat(*view_.dev, snat_bytes);
    HostBuffer h_int(*view_.dev, sint_bytes);
    std::memset(h_int.data(), 0, sint_bytes);
    view_.stream->download(fp8_w_snat_, 0, h_nat, 0, snat_bytes);
    view_.stream->synchronize();
    const auto* nat_b = h_nat.as<const uint8_t>();
    auto* int_b = h_int.as<uint8_t>();
    std::vector<float> padded;
    for (const auto& [nm, fw] : fp8_w_) {
        padded.assign(fw.N_pad, 0.0f);
        std::memcpy(padded.data(), nat_b + fw.snat_off, size_t(fw.N) * sizeof(float));
        const auto inter = DirectRuntime::interleave_f32_scales(padded);
        std::memcpy(int_b + fw.sint_off, inter.data(), inter.size() * sizeof(float));
    }
    view_.stream->upload(h_int, 0, fp8_w_sint_, 0, sint_bytes);
    view_.stream->synchronize();
    fp8_ready_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[q4e_dflash2] FP8 quantized %zu weights (%.1f MiB) in %.1f ms\n",
                 fp8_w_.size(), double(q_bytes) / double(1u << 20), ms);
}

Qwen4ExpDFlash2::~Qwen4ExpDFlash2() = default;

std::string Qwen4ExpDFlash2::summary() const {
    if (!ready_) return "off";
    return "DFlash2-B" + std::to_string(cfg_.block_size) + " (" + std::to_string(cfg_.layers) +
           "L Direct " + (sram_scratch_ ? "SRAM" : "HBM") + (vc_enabled_ ? " + VeriCompact" : "") + ")";
}

uint32_t Qwen4ExpDFlash2::add_slot() {
    const uint64_t ring_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * cfg_.sliding_window * cfg_.head_dim * 2;
    SlotState st;
    st.ctx_k_ring = DeviceBuffer(*view_.dev, ring_bytes);
    st.ctx_v_ring = DeviceBuffer(*view_.dev, ring_bytes);
    view_.stream->zero(st.ctx_k_ring, 0, ring_bytes);
    view_.stream->zero(st.ctx_v_ring, 0, ring_bytes);
    if (vc_enabled_ && vc_cap_ > 0u) {
        const uint64_t raw_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * vc_cap_ * cfg_.head_dim * 2ull;
        st.ctx_k_raw = DeviceBuffer(*view_.dev, raw_bytes);
        st.ctx_v_raw = DeviceBuffer(*view_.dev, raw_bytes);
        view_.stream->zero(st.ctx_k_raw, 0, raw_bytes);
        view_.stream->zero(st.ctx_v_raw, 0, raw_bytes);
    }
    view_.stream->synchronize();
    st.ctx_pos = 0;
    st.vc_topb_valid = false;
    slots_.push_back(std::move(st));
    return uint32_t(slots_.size() - 1);
}

void Qwen4ExpDFlash2::select_slot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::out_of_range("qwen4_dflash2: bad slot");
    active_slot_ = slot;
}

void Qwen4ExpDFlash2::reset_slot(uint32_t slot) {
    if (slot >= slots_.size()) throw std::out_of_range("qwen4_dflash2: bad slot");
    const uint64_t ring_bytes = slots_[slot].ctx_k_ring.size();
    view_.stream->zero(slots_[slot].ctx_k_ring, 0, ring_bytes);
    view_.stream->zero(slots_[slot].ctx_v_ring, 0, ring_bytes);
    view_.stream->synchronize();
    slots_[slot].ctx_pos = 0;
    slots_[slot].vc_topb_valid = false;
}

void Qwen4ExpDFlash2::enable_vericompact(uint32_t max_ctx_cap, uint64_t topb_addr,
                                         uint64_t sc32_addr, uint32_t max_b32) {
    if (!topb_addr && !sc32_addr) {
        std::fprintf(stderr, "[q4e_dflash2] VeriCompact disabled: null topb_addr and sc32_addr\n");
        return;
    }
    static const char* kReq[] = {
        "q4e_df2_vc_ctx_kv_raw_bf16_gaudi2",
        "q4e_df2_vc_ctx_kv_raw_f8s_bf16_gaudi2",
        "q4e_df2_vc_build_sel_gaudi2",
        "q4e_df2_vc_gather_rerope_gaudi2",
    };
    for (const char* k : kReq) {
        if (!isa_.count(k)) {
            std::fprintf(stderr, "[q4e_dflash2] VeriCompact disabled: missing kernel %s\n", k);
            return;
        }
    }
    const auto env_u32 = [](const char* k, uint32_t def) {
        const char* v = std::getenv(k);
        return (v && *v) ? uint32_t(std::atoi(v)) : def;
    };
    const auto env_f32 = [](const char* k, float def) {
        const char* v = std::getenv(k);
        return (v && *v) ? float(std::atof(v)) : def;
    };
    vc_mode_ = env_u32("G2E_Q4E_DF2_VC_MODE", 2u);  // 0=pure QSA-2048, 1=hybrid QSA-topb, 2=3-layer softmax+exact Top-K
    vc_sink_ = (env_u32("G2E_Q4E_DF2_VC_SINK", 64u) / 32u) * 32u;
    vc_dist_ = (env_u32("G2E_Q4E_DF2_VC_DIST", 1024u) / 32u) * 32u;
    if (vc_dist_ == 0u || vc_dist_ > 62u * 32u) vc_dist_ = 1024u;
    if (vc_sink_ + vc_dist_ >= 2048u) { vc_sink_ = 64u; vc_dist_ = 1024u; }
    vc_local_ = 2048u - vc_sink_ - vc_dist_;
    vc_sm_scale_ = env_f32("G2E_Q4E_DF2_VC_SM_SCALE", 1.0f);
    if (vc_mode_ == 2u && (!sc32_addr || max_b32 == 0u || !isa_.count("q4e_df2_vc_sm_topk_sel_gaudi2"))) {
        std::fprintf(stderr, "[q4e_dflash2] VC mode=2 unavailable, falling back to mode=1\n");
        vc_mode_ = 1u;
    }
    const uint32_t cap_env = env_u32("G2E_Q4E_DF2_VC_CAP", 262144u);
    vc_cap_ = std::min<uint32_t>(std::max<uint32_t>(max_ctx_cap, 4096u), std::max<uint32_t>(4096u, cap_env));
    vc_topb_addr_ = topb_addr;
    vc_sc32_addr_ = sc32_addr;
    vc_max_b32_   = max_b32;

    const uint64_t raw_bytes = uint64_t(cfg_.layers) * cfg_.kv_heads * vc_cap_ * cfg_.head_dim * 2ull;
    for (auto& st : slots_) {
        st.ctx_k_raw = DeviceBuffer(*view_.dev, raw_bytes);
        st.ctx_v_raw = DeviceBuffer(*view_.dev, raw_bytes);
        view_.stream->zero(st.ctx_k_raw, 0, raw_bytes);
        view_.stream->zero(st.ctx_v_raw, 0, raw_bytes);
        st.vc_topb_valid = false;
    }
    vc_cs_compact_ = DeviceBuffer(*view_.dev, al256(2048ull * 4ull * 64ull * 4ull));
    std::vector<float> cs_h(2048ull * 256ull, 0.0f);
    fill_rope_128(0u, 2048u, cs_h.data());
    rt_.pdma_h2d_sync(cs_h.data(), vc_cs_compact_.address(), cs_h.size() * 4ull);
    vc_sel_pos_ = DeviceBuffer(*view_.dev, al256(2048ull * 4ull));
    vc_scr_     = DeviceBuffer(*view_.dev, 256ull);
    view_.stream->zero(vc_scr_, 0, 256ull);
    view_.stream->synchronize();

    ingest_plans_.clear();
    ingest_2048_plans_.clear();
    vc_plan_.reset();
    vc_plan3_.reset();
    vc_enabled_ = true;
    std::fprintf(stderr,
                 "[q4e_dflash2] VeriCompact enabled (mode=%u, sm_scale=%.2f, cap=%u, KV=%u, sink=%u dist=%u local=%u, theta=%.0f, kv=%.2f GiB)\n",
                 vc_mode_, vc_sm_scale_, vc_cap_, cfg_.kv_heads, vc_sink_, vc_dist_, vc_local_, cfg_.rope_theta,
                 double(raw_bytes * 2ull * slots_.size()) / double(1ull << 30));
}

uint32_t Qwen4ExpDFlash2::vc_prepare_ring() {
    auto& st = slots_[active_slot_];
    const uint32_t cpos = std::min<uint32_t>(st.ctx_pos, vc_cap_);
    const uint32_t n_valid = std::min<uint32_t>(cpos, 2048u);
    const uint32_t use_topb = (cpos > 2048u && st.vc_topb_valid) ? 1u : 0u;
    if (vc_mode_ == 2u) {
        if (!vc_plan3_) {
            auto P = std::make_unique<DirectPlan>(rt_);
            const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
            const uint32_t KV = cfg_.kv_heads;
            uint32_t sb_bits = 0;
            std::memcpy(&sb_bits, &vc_sm_scale_, 4);
            {
                const DirectTpcTensor t[] = {
                    dtt(vc_sc32_addr_, f32, {vc_max_b32_, 3}),
                    dtt(vc_sel_pos_.address(), i32, {2048}),
                    dtt(vc_scr_.address(), i32, {64}),
                };
                const uint32_t srfs[] = {cpos, vc_sink_, vc_dist_, vc_local_, vc_sink_ >> 5, 0u, sb_bits, 0u};
                const int stags[] = {10, 11, 12, 13, 14, 15, 16, 17};
                const int ttags[] = {4, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_df2_vc_sm_topk_sel_gaudi2"), t, srfs, {1, 1, 1, 1, 1}, 0, 1,
                                -1, 0, 0, 0xf, ttags, 0u, stags);
            }
            {
                const DirectTpcTensor t[] = {
                    dtt(st.ctx_k_raw.address(), bf, {cfg_.head_dim, vc_cap_, KV, cfg_.layers}),
                    dtt(st.ctx_v_raw.address(), bf, {cfg_.head_dim, vc_cap_, KV, cfg_.layers}),
                    dtt(vc_sel_pos_.address(), i32, {2048}),
                    dtt(vc_cs_compact_.address(), f32, {64, 4, 2048}),
                    dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, KV, cfg_.layers}),
                    dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, KV, cfg_.layers}),
                };
                const uint32_t srfs[] = {n_valid};
                const int stags[] = {18};
                const int ttags[] = {0, 1, -1, -1, 2, 3};
                P->add_tpc_grid(isa_.at("q4e_df2_vc_gather_rerope_gaudi2"), t, srfs,
                                {64u, cfg_.layers * KV, 1, 1, 1}, 0, 24, 0, 1, -1, 0xf, ttags, 0u, stags);
            }
            P->prepare();
            vc_plan3_ = std::move(P);
        }
        const uint32_t start_blk = vc_sink_ >> 5;
        const uint32_t local_lim = (cpos > vc_local_) ? (cpos - vc_local_) : 0u;
        const uint32_t end_blk = std::min<uint32_t>(local_lim >> 5, vc_max_b32_);
        uint32_t sb_bits = 0;
        std::memcpy(&sb_bits, &vc_sm_scale_, 4);
        vc_plan3_->patch_addr(0, st.ctx_k_raw.address());
        vc_plan3_->patch_addr(1, st.ctx_v_raw.address());
        vc_plan3_->patch_addr(2, st.ctx_k_ring.address());
        vc_plan3_->patch_addr(3, st.ctx_v_ring.address());
        vc_plan3_->patch_addr(4, vc_sc32_addr_);
        vc_plan3_->patch_srf(10, cpos);
        vc_plan3_->patch_srf(11, vc_sink_);
        vc_plan3_->patch_srf(12, vc_dist_);
        vc_plan3_->patch_srf(13, vc_local_);
        vc_plan3_->patch_srf(14, start_blk);
        vc_plan3_->patch_srf(15, end_blk);
        vc_plan3_->patch_srf(16, sb_bits);
        vc_plan3_->patch_srf(17, use_topb);
        vc_plan3_->patch_srf(18, n_valid);
        DirectPlan* chain[] = {vc_plan3_.get()};
        rt_.flush_patches(chain);
        rt_.run_chain(chain);
        return (cpos <= 2048u) ? cpos : 2048u;
    }
    if (!vc_plan_) {
        auto P = std::make_unique<DirectPlan>(rt_);
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const uint32_t KV = cfg_.kv_heads;
        {
            const DirectTpcTensor t[] = {
                dtt(vc_topb_addr_, i32, {512}),
                dtt(vc_sel_pos_.address(), i32, {2048}),
            };
            const uint32_t srfs[] = {cpos, vc_mode_, vc_sink_, vc_dist_, vc_local_, 0u};
            const int stags[] = {10, 11, 12, 13, 14, 15};
            const int ttags[] = {4, -1};
            P->add_tpc_grid(isa_.at("q4e_df2_vc_build_sel_gaudi2"), t, srfs, {1, 1, 1, 1, 1}, 0, 1, -1, 0, 0, 0xf, ttags, 0u, stags);
        }
        {
            const DirectTpcTensor t[] = {
                dtt(st.ctx_k_raw.address(), bf, {cfg_.head_dim, vc_cap_, KV, cfg_.layers}),
                dtt(st.ctx_v_raw.address(), bf, {cfg_.head_dim, vc_cap_, KV, cfg_.layers}),
                dtt(vc_sel_pos_.address(), i32, {2048}),
                dtt(vc_cs_compact_.address(), f32, {64, 4, 2048}),
                dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, KV, cfg_.layers}),
                dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, KV, cfg_.layers}),
            };
            const uint32_t srfs[] = {n_valid};
            const int stags[] = {16};
            const int ttags[] = {0, 1, -1, -1, 2, 3};
            P->add_tpc_grid(isa_.at("q4e_df2_vc_gather_rerope_gaudi2"), t, srfs,
                            {64u, cfg_.layers * KV, 1, 1, 1}, 0, 24, 0, 1, -1, 0xf, ttags, 0u, stags);
        }
        P->prepare();
        vc_plan_ = std::move(P);
    }
    vc_plan_->patch_addr(0, st.ctx_k_raw.address());
    vc_plan_->patch_addr(1, st.ctx_v_raw.address());
    vc_plan_->patch_addr(2, st.ctx_k_ring.address());
    vc_plan_->patch_addr(3, st.ctx_v_ring.address());
    vc_plan_->patch_addr(4, vc_topb_addr_);
    vc_plan_->patch_srf(10, cpos);
    vc_plan_->patch_srf(11, vc_mode_);
    vc_plan_->patch_srf(12, vc_sink_);
    vc_plan_->patch_srf(13, vc_dist_);
    vc_plan_->patch_srf(14, vc_local_);
    vc_plan_->patch_srf(15, use_topb);
    vc_plan_->patch_srf(16, n_valid);
    DirectPlan* chain[] = {vc_plan_.get()};
    rt_.flush_patches(chain);
    rt_.run_chain(chain);
    return (cpos <= 2048u) ? cpos : 2048u;
}

uint64_t Qwen4ExpDFlash2::state_bytes() const {
    return 2ull * cfg_.layers * cfg_.kv_heads * cfg_.sliding_window * cfg_.head_dim * 2;
}

void Qwen4ExpDFlash2::save_state(uint32_t slot, const HostBuffer& dst, uint64_t offset) const {
    save_state_raw(slot, dst.as<uint8_t>() + offset);
}

void Qwen4ExpDFlash2::load_state(uint32_t slot, const HostBuffer& src, uint64_t offset, uint32_t ctx_pos) {
    load_state_raw(slot, src.as<const uint8_t>() + offset, ctx_pos);
}

void Qwen4ExpDFlash2::save_state_raw(uint32_t slot, uint8_t* dst) const {
    const uint64_t half = state_bytes() / 2;
    rt_.pdma_d2h_sync(slots_[slot].ctx_k_ring.address(), dst, half);
    rt_.pdma_d2h_sync(slots_[slot].ctx_v_ring.address(), dst + half, half);
}

void Qwen4ExpDFlash2::load_state_raw(uint32_t slot, const uint8_t* src, uint32_t ctx_pos) {
    const uint64_t half = state_bytes() / 2;
    rt_.pdma_h2d_sync(src, slots_[slot].ctx_k_ring.address(), half);
    rt_.pdma_h2d_sync(src + half, slots_[slot].ctx_v_ring.address(), half);
    slots_[slot].ctx_pos = ctx_pos;
}

void Qwen4ExpDFlash2::fill_rope_128(uint32_t pos0, uint32_t count, float* dst) const {
    // Output layout per token t: 4 rows of 64 floats = [cos_e(64), cos_o(64), sin_e(64), sin_o(64)]
    // Uses double-precision angle-addition recurrence refreshed every 64 tokens (exact to <1e-7, ~40x faster than std::cos/sin!)
    double ce_cur[32], se_cur[32], co_cur[32], so_cur[32];
    for (uint32_t t = 0; t < count; ++t) {
        if ((t & 63u) == 0u) {
            const double p = double(pos0 + t);
            for (uint32_t i = 0; i < 32; ++i) {
                const double ae = p * double(inv_freq_[2 * i]);
                const double ao = p * double(inv_freq_[2 * i + 1]);
                ce_cur[i] = std::cos(ae); se_cur[i] = std::sin(ae);
                co_cur[i] = std::cos(ao); so_cur[i] = std::sin(ao);
            }
        }
        float* ce = dst + size_t(t) * 256;
        float* co = ce + 64;
        float* se = ce + 128;
        float* so = ce + 192;
        for (uint32_t i = 0; i < 32; ++i) {
            const float c_e = float(ce_cur[i]), s_e = float(se_cur[i]);
            const float c_o = float(co_cur[i]), s_o = float(so_cur[i]);
            ce[i] = c_e;  ce[i + 32] = c_e;
            co[i] = c_o;  co[i + 32] = c_o;
            se[i] = -s_e; se[i + 32] = +s_e;
            so[i] = -s_o; so[i + 32] = +s_o;
            const double dce = cos_step_[2 * i],     dse = sin_step_[2 * i];
            const double dco = cos_step_[2 * i + 1], dso = sin_step_[2 * i + 1];
            const double nce = ce_cur[i] * dce - se_cur[i] * dse;
            const double nse = se_cur[i] * dce + ce_cur[i] * dse;
            const double nco = co_cur[i] * dco - so_cur[i] * dso;
            const double nso = so_cur[i] * dco + co_cur[i] * dso;
            ce_cur[i] = nce; se_cur[i] = nse;
            co_cur[i] = nco; so_cur[i] = nso;
        }
    }
}

uint32_t Qwen4ExpDFlash2::ctx_bucket(uint32_t valid_ctx) const {
    for (uint32_t b : {128u, 256u, 512u, 1024u, 2048u})
        if (valid_ctx <= b) return b;
    return 2048u;
}

DirectPlan& Qwen4ExpDFlash2::get_ingest_plan(uint32_t slot, uint32_t T) {
    auto it = ingest_plans_.find(T);
    const auto& st = slots_[slot];
    if (it == ingest_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(rt_);
        P->set_lane(2);  // Lane 2: works standalone AND overlapped with lane-1 GDN commit via run_waves()!
        const uint64_t arena = w_.arena().address();
        auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const auto seps = dsrf(cfg_.eps);
        const std::string ts = std::to_string(T);

        const uint64_t buf_h  = (T == 512u) ? ctx512_h_  : s_.ctx_h;
        const uint64_t buf_kv = (T == 512u) ? ctx512_kv_ : s_.ctx_kv;
        const uint64_t buf_cs = (T == 512u) ? ctx512_cs_ : (ctrl_dev_.address() + kOffCsCtx);

        if (fp8_ingest_fused_ && (T == 1u || T == 8u || T == 16u)) {
            const uint32_t K_fc = uint32_t(cfg_.target_layer_ids.size()) * cfg_.hidden;
            const uint32_t N_kv = cfg_.layers * 2 * cfg_.kv_heads * cfg_.head_dim;
            const uint32_t q_tpcs = std::min<uint32_t>(24u, T);
            const auto& t_fc  = mme_.at("df2_fc_" + ts + "_f8");
            const auto& t_ckv = mme_.at("df2_ctx_kv_" + ts + "_f8");

            // Stage 0 (TPC): row_quant_f8 taps [12800, T] (patch tag 1!) -> s_.xq_f8, s_.xq_sc
            {
                const DirectTpcTensor t[] = {
                    dtt(buf_h, bf, {K_fc, T}),
                    dtt(s_.xq_f8, DType::F8, {K_fc, T}),
                    dtt(s_.xq_sc, f32, {64, T}),
                };
                const int qtags[] = {1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {T, 1, 1, 1, 1}, 0, q_tpcs,
                                -1, 0, 0, 0xf, qtags);
            }
            // Stage 1 (MME): FP8 df2_fc_{T}_f8 (32.8 MB FP8 instead of 65.5 MB BF16!)
            P->add_mme(t_fc, s_.xq_f8, fp8_q("fc"), buf_h, 0, 0, q_tpcs, 1);

            // Stage 2 (TPC): fused fp8_rescale(fc) + hidden_norm + row_quant_f8(ctx_h) -> s_.xq_f8, s_.xq_sc
            {
                const DirectTpcTensor t[] = {
                    dtt(buf_h, bf, {cfg_.hidden, T}),
                    dtt(s_.xq_sc, f32, {64, T}),
                    dtt(fp8_sint("fc"), f32, {cfg_.hidden}),
                    dtt(W("hidden_norm"), bf, {cfg_.hidden}),
                    dtt(s_.xq_f8, DType::F8, {cfg_.hidden, T}),
                    dtt(s_.xq_sc, f32, {64, T}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_norm_f8s_q8_bf16_gaudi2"), t, seps, {T, 1, 1, 1, 1}, 0, q_tpcs,
                                1, t_fc.signal_count, 2);
            }
            // Stage 3 (MME): FP8 df2_ctx_kv_{T}_f8 (26.2 MB FP8 instead of 52.4 MB BF16!)
            P->add_mme(t_ckv, s_.xq_f8, fp8_q("ctx_kv"), buf_kv, 0, 2, q_tpcs, 3);

            // Stage 4 (TPC): fused fp8_rescale(ctx_kv) + K/V prep + ring/raw commit (tags 2=k, 3=v)
            if (vc_enabled_) {
                const DirectTpcTensor t[] = {
                    dtt(buf_kv, bf, {N_kv, T}),
                    dtt(s_.xq_sc, f32, {64, T}),
                    dtt(fp8_sint("ctx_kv"), f32, {N_kv}),
                    dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                    dtt(ctrl_dev_.address() + kOffPos0, i32, {2}),
                    dtt(st.ctx_k_raw.address(), bf, {cfg_.head_dim, vc_cap_, cfg_.kv_heads, cfg_.layers}),
                    dtt(st.ctx_v_raw.address(), bf, {cfg_.head_dim, vc_cap_, cfg_.kv_heads, cfg_.layers}),
                };
                const int rtags[] = {-1, -1, -1, -1, -1, 2, 3};
                P->add_tpc_grid(isa_.at("q4e_df2_vc_ctx_kv_raw_f8s_bf16_gaudi2"), t, seps,
                                {cfg_.layers * cfg_.kv_heads, T, 1, 1, 1}, 0, 24, 3, t_ckv.signal_count, -1, 0xf, rtags);
            } else {
                const DirectTpcTensor t[] = {
                    dtt(buf_kv, bf, {N_kv, T}),
                    dtt(s_.xq_sc, f32, {64, T}),
                    dtt(fp8_sint("ctx_kv"), f32, {N_kv}),
                    dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                    dtt(buf_cs, f32, {64, 4, T}),
                    dtt(ctrl_dev_.address() + kOffPos0, i32, {2}),
                    dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                    dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                };
                const int rtags[] = {-1, -1, -1, -1, -1, -1, 2, 3};
                P->add_tpc_grid(isa_.at("q4e_df2_ctx_kv_prep_f8s_bf16_gaudi2"), t, seps,
                                {cfg_.layers * cfg_.kv_heads, T, 1, 1, 1}, 0, 24, 3, t_ckv.signal_count, -1, 0xf, rtags);
            }
        } else {
            // 1. MME df2_fc_{T}: taps [T, 12800] (patch tag 1 on A!) @ fc [2560, 12800]^T -> ctx_h [T, 2560]
            const auto& t_fc = mme_.at("df2_fc_" + ts);
            P->add_mme(t_fc, buf_h, W("fc"), buf_h, 0, -1, 0, 0, {1, -1, -1, -1});

            // 2. TPC q4e_df2_norm (hidden_norm): ctx_h -> ctx_h
            const uint32_t norm_tpcs = std::min<uint32_t>(24, T);
            {
                const DirectTpcTensor t[] = {
                    dtt(buf_h, bf, {cfg_.hidden, T}),
                    dtt(W("hidden_norm"), bf, {cfg_.hidden}),
                    dtt(buf_h, bf, {cfg_.hidden, T}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {T, 1, 1, 1, 1}, 0, norm_tpcs,
                                0, t_fc.signal_count, 1);
            }

            // 3. MME df2_ctx_kv_{T}: ctx_h [T, 2560] @ ctx_kv [10240, 2560]^T -> ctx_kv [T, 10240]
            const auto& t_ckv = mme_.at("df2_ctx_kv_" + ts);
            P->add_mme(t_ckv, buf_h, W("ctx_kv"), buf_kv, 0, 1, norm_tpcs, 2);

            // 4. TPC q4e_df2_ctx_kv_prep (or VC raw): tags 2=k, 3=v
            if (vc_enabled_) {
                const DirectTpcTensor t[] = {
                    dtt(buf_kv, bf, {cfg_.layers * 2 * cfg_.kv_heads * cfg_.head_dim, T}),
                    dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                    dtt(ctrl_dev_.address() + kOffPos0, i32, {2}),
                    dtt(st.ctx_k_raw.address(), bf, {cfg_.head_dim, vc_cap_, cfg_.kv_heads, cfg_.layers}),
                    dtt(st.ctx_v_raw.address(), bf, {cfg_.head_dim, vc_cap_, cfg_.kv_heads, cfg_.layers}),
                };
                const int rtags[] = {-1, -1, -1, 2, 3};
                const uint32_t sdim = (T >= 512u) ? 1u : 0u;
                P->add_tpc_grid(isa_.at("q4e_df2_vc_ctx_kv_raw_bf16_gaudi2"), t, seps,
                                {cfg_.layers * cfg_.kv_heads, T, 1, 1, 1}, sdim, 24, 2, t_ckv.signal_count, -1, 0xf, rtags);
            } else {
                const DirectTpcTensor t[] = {
                    dtt(buf_kv, bf, {cfg_.layers * 2 * cfg_.kv_heads * cfg_.head_dim, T}),
                    dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                    dtt(buf_cs, f32, {64, 4, T}),
                    dtt(ctrl_dev_.address() + kOffPos0, i32, {2}),
                    dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                    dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                };
                const int rtags[] = {-1, -1, -1, -1, 2, 3};
                const uint32_t sdim = (T >= 512u) ? 1u : 0u;
                P->add_tpc_grid(isa_.at("q4e_df2_ctx_kv_prep_bf16_gaudi2"), t, seps,
                                {cfg_.layers * cfg_.kv_heads, T, 1, 1, 1}, sdim, 24, 2, t_ckv.signal_count, -1, 0xf, rtags);
            }
        }

        P->prepare();
        it = ingest_plans_.emplace(T, std::move(P)).first;
    }
    it->second->patch_addr(2, vc_enabled_ ? st.ctx_k_raw.address() : st.ctx_k_ring.address());
    it->second->patch_addr(3, vc_enabled_ ? st.ctx_v_raw.address() : st.ctx_v_ring.address());
    return *it->second;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_embed_plan(uint32_t B) {
    if (auto it = draft_embed_plans_.find(B); it != draft_embed_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(rt_);
    P->set_lane(2);
    const uint64_t emb_addr = view_.weights->arena().address() + view_.weights->at("embed").offset;
    const uint32_t h_tpcs = std::min<uint32_t>(24u, cfg_.hidden / 128u);
    const DirectTpcTensor t[] = {
        dtt(emb_addr, DType::BF16, {cfg_.hidden, cfg_.vocab}),
        dtt(ctrl_dev_.address() + kOffBlkIds, DType::I32, {B}),
        dtt(s_.h0, DType::BF16, {cfg_.hidden, B}),
    };
    P->add_tpc_grid(isa_.at("q4e_df2_embed_bf16_gaudi2"), t, {}, {cfg_.hidden / 128, B, 1, 1, 1}, 0, h_tpcs, -1, 0, -1, 0xa);
    P->prepare();
    auto& ref = *P;
    draft_embed_plans_[B] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_layer_plan(uint32_t slot, uint32_t L, uint32_t S_ctx, uint32_t B) {
    const bool env_no_lf8 = (std::getenv("G2E_Q4E_DF2_LAYER_FP8") && std::string(std::getenv("G2E_Q4E_DF2_LAYER_FP8")) == "0");
    const bool layer_fp8 = (B == 8u) && fp8_layer_fused_ && !env_no_lf8;
    const auto key = std::make_tuple(B, L, S_ctx, layer_fp8);
    const auto& st = slots_[slot];
    const uint32_t H = cfg_.hidden, F = cfg_.intermediate;
    const uint32_t NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim, G = NH / KV;
    const uint64_t ring_kv_str = uint64_t(cfg_.sliding_window) * D * 2;
    const uint64_t ring_l_str  = uint64_t(KV) * ring_kv_str;
    const uint64_t kl_base = st.ctx_k_ring.address() + uint64_t(L) * ring_l_str;
    const uint64_t vl_base = st.ctx_v_ring.address() + uint64_t(L) * ring_l_str;

    auto it = draft_layer_plans_.find(key);
    if (it == draft_layer_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(rt_);
        P->set_lane(2);
        const uint64_t arena = w_.arena().address();
        auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const auto seps = dsrf(cfg_.eps);
        const uint32_t R_qk = B * G;
        const uint32_t C_coeff = 4u * (H / cfg_.conv_group_size);
        const uint32_t h_tpcs = std::min<uint32_t>(24u, H / 128u);
        const std::string bs = std::to_string(B);
        const auto& t_kp  = mme_.at("df2_conv_kp_" + bs);
        const auto& t_qkv = mme_.at("df2_qkv_" + bs);
        const auto& t_o   = mme_.at("df2_o_" + bs);
        const auto& t_gu  = mme_.at("df2_gu_" + bs);
        const auto& t_dn  = mme_.at("df2_dn_" + bs);
        const auto& t_qk  = mme_.at("df2_qk" + bs + "_" + std::to_string(S_ctx));
        const auto& t_pv  = mme_.at("df2_pv" + bs + "_" + std::to_string(S_ctx));
        const uint64_t q_stride    = uint64_t(R_qk) * D * 2;
        const uint64_t sc_stride   = uint64_t(R_qk) * S_ctx * 2;

        int nsob = 0;
        const int32_t m_prep = 0, m_fin = 1;

        // ---- Attention sub-layer ----
        const bool use_fused_gn = !layer_fp8 && isa_.count("q4e_df2_gconv_norm_bf16_gaudi2") != 0 &&
                                  !(std::getenv("G2E_Q4E_DF2_FUSED_GN") && std::string(std::getenv("G2E_Q4E_DF2_FUSED_GN")) == "0");
        const bool skip_in_norm = use_fused_gn && (L > 0u);
        int s_akp_wait = -1;
        uint32_t c_akp_wait = 0;
        if (!skip_in_norm) {
            const int s_n1 = nsob++;
            const DirectTpcTensor t[] = {dtt(s_.h0, bf, {H, B}), dtt(W(DL(L, "in_norm")), bf, {H}), dtt(s_.xn, bf, {H, B})};
            P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, -1, 0, s_n1, 0xa);
            s_akp_wait = s_n1;
            c_akp_wait = B;
        }
        const int s_akp = nsob++;
        P->add_mme(t_kp, s_.xn, W(DL(L, "aconv_kp")), s_.coeff, 0, s_akp_wait, c_akp_wait, s_akp);

        if (layer_fp8) {
            const int s_ac0 = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.xn, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                    dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}),
                    dtt(s_.xq_f8, DType::F8, {H, B}), dtt(s_.xq_sc, f32, {64, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_gconv_q8_bf16_gaudi2"), t, {}, {B, 1, 1, 1, 1}, 0, B,
                                s_akp, t_kp.signal_count, s_ac0, 0xa);
            }
            const int s_qkv = nsob++;
            const auto& t_qkv_f8 = mme_.at("df2_qkv_8_f8");
            P->add_mme(t_qkv_f8, s_.xq_f8, fp8_q(DL(L, "qkv")), s_.qkv, 0, s_ac0, B, s_qkv);
            const int s_qp = nsob++;
            {
                const uint32_t Nq = (NH + 2 * KV) * D;
                const DirectTpcTensor t[] = {
                    dtt(s_.qkv, bf, {Nq, B}), dtt(s_.xq_sc, f32, {64, B}), dtt(fp8_sint(DL(L, "qkv")), f32, {Nq}),
                    dtt(W(DL(L, "q_norm")), bf, {D}), dtt(W(DL(L, "k_norm")), bf, {D}),
                    dtt(ctrl_dev_.address() + kOffCsBlk, f32, {64, 4, B}),
                    dtt(s_.q_out, bf, {D, R_qk, KV}), dtt(s_.k_blk, bf, {D, B, KV}), dtt(s_.v_blk, bf, {D, B, KV}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_qkv_prep_f8s_bf16_gaudi2"), t, seps, {KV, B, 1, 1, 1}, 1, B,
                                s_qkv, t_qkv_f8.signal_count, s_qp, 0xa);
            }
            const int s_qk = nsob++;
            for (uint32_t kv = 0; kv < KV; ++kv) {
                P->add_mme(t_qk, s_.q_out + kv * q_stride, kl_base + kv * ring_kv_str, s_.sc_ctx + kv * sc_stride,
                           0, kv == 0 ? s_qp : -1, kv == 0 ? B : 0, s_qk, {-1, int(kv), -1, -1});
            }
            const int s_sm = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.sc_ctx, bf, {S_ctx, R_qk, KV}), dtt(s_.q_out, bf, {D, R_qk, KV}),
                    dtt(s_.k_blk, bf, {D, B, KV}), dtt(s_.v_blk, bf, {D, B, KV}),
                    dtt(ctrl_dev_.address() + kOffCtxLen, i32, {1}),
                    dtt(s_.pr_ctx, bf, {S_ctx, R_qk, KV}), dtt(s_.o_blk, bf, {D, R_qk, KV}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_sm_bf16_gaudi2"), t, {}, {KV * R_qk, 1, 1, 1, 1}, 0, 24,
                                s_qk, KV * t_qk.signal_count, s_sm, 0xa);
            }
            const int s_pv = nsob++;
            for (uint32_t kv = 0; kv < KV; ++kv) {
                P->add_mme(t_pv, s_.pr_ctx + kv * sc_stride, vl_base + kv * ring_kv_str, s_.o_ctx + kv * q_stride,
                           0, kv == 0 ? s_sm : -1, kv == 0 ? 24 : 0, s_pv, {-1, int(8 + kv), -1, -1});
            }
            const int s_mg = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.o_ctx, bf, {D, R_qk, KV}), dtt(s_.o_blk, bf, {D, R_qk, KV}),
                    dtt(s_.xq_f8, DType::F8, {NH * D, B}), dtt(s_.xq_sc, f32, {64, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_attn_merge_q8_bf16_gaudi2"), t, {}, {B, 1, 1, 1, 1}, 0, B,
                                s_pv, KV * t_pv.signal_count, s_mg, 0xa);
            }
            const int s_op = nsob++;
            const auto& t_o_f8 = mme_.at("df2_o_8_f8");
            P->add_mme(t_o_f8, s_.xq_f8, fp8_q(DL(L, "o")), s_.y, 0, s_mg, B, s_op);
            const int s_h1 = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.y, bf, {H, B}), dtt(s_.xq_sc, f32, {64, B}), dtt(fp8_sint(DL(L, "o")), f32, {H}),
                    dtt(s_.coeff, bf, {C_coeff, B}), dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}),
                    dtt(s_.h0, bf, {H, B}), dtt(s_.h1, bf, {H, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_gconv_f8s_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                                s_op, t_o_f8.signal_count, s_h1, 0xa);
            }
            // ---- MLP sub-layer (zero-extra-launch fused FP8!) ----
            const int s_n2 = nsob++;
            {
                const DirectTpcTensor t[] = {dtt(s_.h1, bf, {H, B}), dtt(W(DL(L, "post_norm")), bf, {H}), dtt(s_.xn, bf, {H, B})};
                P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, s_h1, h_tpcs, s_n2, 0xa);
            }
            const int s_mkp = nsob++;
            P->add_mme(t_kp, s_.xn, W(DL(L, "mconv_kp")), s_.coeff, 0, s_n2, B, s_mkp);
            const int s_mc0 = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.xn, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                    dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}),
                    dtt(s_.xq_f8, DType::F8, {H, B}), dtt(s_.xq_sc, f32, {64, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_gconv_q8_bf16_gaudi2"), t, {}, {B, 1, 1, 1, 1}, 0, B,
                                s_mkp, t_kp.signal_count, s_mc0, 0xa);
            }
            const int s_gu = nsob++;
            const auto& t_gu_f8 = mme_.at("df2_gu_8_f8");
            P->add_mme(t_gu_f8, s_.xq_f8, fp8_q(DL(L, "gu")), s_.gu, 0, s_mc0, B, s_gu);
            const int s_sw = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.gu, bf, {2 * F, B}), dtt(s_.xq_sc, f32, {64, B}), dtt(fp8_sint(DL(L, "gu")), f32, {2 * F}),
                    dtt(s_.xq_f8, DType::F8, {F, B}), dtt(s_.xq_sc, f32, {64, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_swiglu_f8s_q8_bf16_gaudi2"), t, {}, {B, 1, 1, 1, 1}, 0, B,
                                s_gu, t_gu_f8.signal_count, s_sw, 0xa);
            }
            const int s_dn = nsob++;
            const auto& t_dn_f8 = mme_.at("df2_dn_8_f8");
            P->add_mme(t_dn_f8, s_.xq_f8, fp8_q(DL(L, "dn")), s_.y, 0, s_sw, B, s_dn);
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.y, bf, {H, B}), dtt(s_.xq_sc, f32, {64, B}), dtt(fp8_sint(DL(L, "dn")), f32, {H}),
                    dtt(s_.coeff, bf, {C_coeff, B}), dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}),
                    dtt(s_.h1, bf, {H, B}), dtt(s_.h0, bf, {H, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_gconv_f8s_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                                s_dn, t_dn_f8.signal_count, -1, 0xa);
            }
            P->prepare();
            it = draft_layer_plans_.emplace(key, std::move(P)).first;
        } else {
        const int s_ac0 = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.xn, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}), dtt(s_.xn, bf, {H, B}), dtt(s_.xc, bf, {H, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_prep), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            s_akp, t_kp.signal_count, s_ac0);
        }
        const int s_qkv = nsob++;
        P->add_mme(t_qkv, s_.xc, W(DL(L, "qkv")), s_.qkv, 0, s_ac0, h_tpcs, s_qkv);
        const uint32_t qkv_cnt = t_qkv.signal_count;

        const int s_qp = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.qkv, bf, {(NH + 2 * KV) * D, B}),
                dtt(W(DL(L, "q_norm")), bf, {D}), dtt(W(DL(L, "k_norm")), bf, {D}),
                dtt(ctrl_dev_.address() + kOffCsBlk, f32, {64, 4, B}),
                dtt(s_.q_out, bf, {D, R_qk, KV}), dtt(s_.k_blk, bf, {D, B, KV}), dtt(s_.v_blk, bf, {D, B, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_qkv_prep_bf16_gaudi2"), t, seps, {KV, B, 1, 1, 1}, 1, B,
                            s_qkv, qkv_cnt, s_qp);
        }
        const int s_qk = nsob++;
        for (uint32_t kv = 0; kv < KV; ++kv) {
            P->add_mme(t_qk, s_.q_out + kv * q_stride, kl_base + kv * ring_kv_str, s_.sc_ctx + kv * sc_stride,
                       0, kv == 0 ? s_qp : -1, kv == 0 ? B : 0, s_qk, {-1, int(kv), -1, -1});
        }
        const int s_sm = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.sc_ctx, bf, {S_ctx, R_qk, KV}), dtt(s_.q_out, bf, {D, R_qk, KV}),
                dtt(s_.k_blk, bf, {D, B, KV}), dtt(s_.v_blk, bf, {D, B, KV}),
                dtt(ctrl_dev_.address() + kOffCtxLen, i32, {1}),
                dtt(s_.pr_ctx, bf, {S_ctx, R_qk, KV}), dtt(s_.o_blk, bf, {D, R_qk, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_sm_bf16_gaudi2"), t, {}, {KV * R_qk, 1, 1, 1, 1}, 0, 24,
                            s_qk, KV * t_qk.signal_count, s_sm);
        }
        const int s_pv = nsob++;
        for (uint32_t kv = 0; kv < KV; ++kv) {
            P->add_mme(t_pv, s_.pr_ctx + kv * sc_stride, vl_base + kv * ring_kv_str, s_.o_ctx + kv * q_stride,
                       0, kv == 0 ? s_sm : -1, kv == 0 ? 24 : 0, s_pv, {-1, int(8 + kv), -1, -1});
        }
        const int s_mg = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.o_ctx, bf, {D, R_qk, KV}), dtt(s_.o_blk, bf, {D, R_qk, KV}), dtt(s_.ao, bf, {NH * D, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_attn_merge_bf16_gaudi2"), t, {}, {NH * B, 1, 1, 1, 1}, 0, 24,
                            s_pv, KV * t_pv.signal_count, s_mg);
        }
        const int s_op = nsob++;
        P->add_mme(t_o, s_.ao, W(DL(L, "o")), s_.y, 0, s_mg, 24, s_op);
        const uint32_t op_cnt = t_o.signal_count;

        // ---- Attention finish + MLP sub-layer ----
        const int s_n2 = nsob++;
        if (use_fused_gn) {
            const DirectTpcTensor t[] = {
                dtt(s_.y, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}), dtt(s_.h0, bf, {H, B}),
                dtt(W(DL(L, "post_norm")), bf, {H}), dtt(s_.h1, bf, {H, B}), dtt(s_.xn, bf, {H, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B,
                            s_op, op_cnt, s_n2, 0xa);
        } else {
            const int s_h1 = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(s_.y, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                    dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}), dtt(s_.h0, bf, {H, B}), dtt(s_.h1, bf, {H, B}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_fin), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                                s_op, op_cnt, s_h1);
            }
            {
                const DirectTpcTensor t[] = {dtt(s_.h1, bf, {H, B}), dtt(W(DL(L, "post_norm")), bf, {H}), dtt(s_.xn, bf, {H, B})};
                P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, s_h1, h_tpcs, s_n2);
            }
        }
        const int s_mkp = nsob++;
        P->add_mme(t_kp, s_.xn, W(DL(L, "mconv_kp")), s_.coeff, 0, s_n2, B, s_mkp);

        const int s_mc0 = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.xn, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}), dtt(s_.xn, bf, {H, B}), dtt(s_.xc, bf, {H, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_prep), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            s_mkp, t_kp.signal_count, s_mc0);
        }
        const int s_gu = nsob++;
        P->add_mme(t_gu, s_.xc, W(DL(L, "gu")), s_.gu, 0, s_mc0, h_tpcs, s_gu);
        const uint32_t gu_cnt = t_gu.signal_count;

        const int s_sw = nsob++;
        {
            const DirectTpcTensor t[] = {dtt(s_.gu, bf, {2 * F, B}), dtt(s_.act, bf, {F, B})};
            P->add_tpc_grid(isa_.at("q4e_df2_swiglu_bf16_gaudi2"), t, {}, {F / 128, B, 1, 1, 1}, 0, 24,
                            s_gu, gu_cnt, s_sw);
        }
        const int s_dn = nsob++;
        P->add_mme(t_dn, s_.act, W(DL(L, "dn")), s_.y, 0, s_sw, 24, s_dn);
        const uint32_t dn_cnt = t_dn.signal_count;

        if (use_fused_gn) {
            const uint64_t next_nw = (L + 1u < cfg_.layers) ? W(DL(L + 1u, "in_norm")) : W("norm");
            const DirectTpcTensor t[] = {
                dtt(s_.y, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}), dtt(s_.h1, bf, {H, B}),
                dtt(next_nw, bf, {H}), dtt(s_.h0, bf, {H, B}), dtt(s_.xn, bf, {H, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B,
                            s_dn, dn_cnt, -1, 0xa);
        } else {
            const DirectTpcTensor t[] = {
                dtt(s_.y, bf, {H, B}), dtt(s_.coeff, bf, {C_coeff, B}),
                dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}), dtt(s_.h1, bf, {H, B}), dtt(s_.h0, bf, {H, B}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_fin), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            s_dn, dn_cnt, -1);
        }

        P->prepare();
        it = draft_layer_plans_.emplace(key, std::move(P)).first;
        }
    }
    for (uint32_t kv = 0; kv < KV; ++kv) {
        it->second->patch_addr(int(kv),     kl_base + kv * ring_kv_str);
        it->second->patch_addr(int(8 + kv), vl_base + kv * ring_kv_str);
    }
    return *it->second;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_head_plan(uint32_t B, uint32_t S_draft, uint32_t row_off) {
    const auto key = std::make_tuple(B, S_draft, row_off);
    if (auto it = draft_head_plans_.find(key); it != draft_head_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(rt_);
    const uint64_t arena = w_.arena().address();
    auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
    const uint64_t lm_addr = view_.weights->arena().address() + view_.weights->at("lm_head").offset;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = dsrf(cfg_.eps);
    const uint32_t H = cfg_.hidden;
    const std::string ss = std::to_string(S_draft);
    const auto& t_hp = mme_.at("df2_hproj_" + ss);

    int nsob = 0;
    const bool env_no_lf8 = (std::getenv("G2E_Q4E_DF2_LAYER_FP8") && std::string(std::getenv("G2E_Q4E_DF2_LAYER_FP8")) == "0");
    const bool layer_fp8_h = (B == 8u) && fp8_layer_fused_ && !env_no_lf8;
    const bool skip_fn = !layer_fp8_h && isa_.count("q4e_df2_gconv_norm_bf16_gaudi2") != 0 &&
                         !(std::getenv("G2E_Q4E_DF2_FUSED_GN") && std::string(std::getenv("G2E_Q4E_DF2_FUSED_GN")) == "0");
    int s_fn = -1;
    uint32_t c_fn = 0;
    if (!skip_fn) {
        s_fn = nsob++;
        const DirectTpcTensor t[] = {dtt(s_.h0, bf, {H, B}), dtt(W("norm"), bf, {H}), dtt(s_.xn, bf, {H, B})};
        P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, -1, 0, s_fn, 0xa);
        c_fn = B;
    }
    const uint64_t h_draft = s_.xn + uint64_t(row_off) * H * 2;
    const int s_head = nsob++;
    uint32_t head_cnt = 0;
    const std::string lm_f8_name = "df2_lmhead_" + ss + "_f8";
    const bool have_lm_f8 = fp8_ready_ && view_.fp8_ready && mme_.count(lm_f8_name);
    const bool use_f8s = have_lm_f8 && isa_.count("q4e_df2_top16_part_f8s_gaudi2") &&
                         !(std::getenv("G2E_Q4E_DF2_F8S") && std::string(std::getenv("G2E_Q4E_DF2_F8S")) == "0");
    if (have_lm_f8) {
        const int s_hq = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(h_draft, bf, {H, S_draft}), dtt(s_.xq_f8, DType::F8, {H, S_draft}), dtt(s_.xq_sc, f32, {64, S_draft}),
            };
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {S_draft, 1, 1, 1, 1}, 0, S_draft, s_fn, c_fn, s_hq, 0xa);
        }
        const auto& t_lm_f8 = mme_.at(lm_f8_name);
        P->add_mme(t_hp, h_draft, W("sel.hproj"), s_.h_proj, 0, s_fn, c_fn, s_head);
        if (use_f8s) {
            P->add_mme(t_lm_f8, s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, s_hq, S_draft, s_head);
            head_cnt = t_hp.signal_count + t_lm_f8.signal_count;
        } else {
            const int s_lm = nsob++;
            P->add_mme(t_lm_f8, s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, s_hq, S_draft, s_lm);
            {
                const DirectTpcTensor t[] = {
                    dtt(logits_dev_.address(), f32, {cfg_.vocab, S_draft}),
                    dtt(s_.xq_sc, f32, {64, S_draft}),
                    dtt(view_.lm_head_f8_snat, f32, {cfg_.vocab}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, S_draft, 1, 1, 1}, 0, 24,
                                s_lm, t_lm_f8.signal_count, s_head);
            }
            head_cnt = t_hp.signal_count + 24u;
        }
    } else {
        const auto& t_lm = mme_.at("df2_lmhead_" + ss);
        P->add_mme(t_hp, h_draft, W("sel.hproj"), s_.h_proj, 0, s_fn, c_fn, s_head);
        P->add_mme(t_lm, h_draft, lm_addr, logits_dev_.address(), 0, -1, 0, s_head);
        head_cnt = t_hp.signal_count + t_lm.signal_count;
    }

    const uint32_t t16_tpcs = 3u * S_draft;  // 21 for S=7, 24 (1 full wave!) for S=8
    const int s_t16 = nsob++;
    if (use_f8s) {
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), f32, {cfg_.vocab, S_draft}),
            dtt(view_.lm_head_f8_snat, f32, {cfg_.vocab}),
            dtt(s_.xq_sc, f32, {64, S_draft}),
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.t16_scr, i32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_top16_part_f8s_gaudi2"), t, {}, {t16_tpcs, 1, 1, 1, 1}, 0, t16_tpcs,
                        s_head, head_cnt, s_t16, 0xa);
    } else {
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), f32, {cfg_.vocab, S_draft}),
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.t16_scr, i32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_top16_part_gaudi2"), t, {}, {t16_tpcs, 1, 1, 1, 1}, 0, t16_tpcs,
                        s_head, head_cnt, s_t16, 0xa);
    }
    {
        const DirectTpcTensor t[] = {
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(W("sel.pred"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(W("sel.succ"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(s_.h_proj, bf, {cfg_.selector_rank, S_draft}),
            dtt(ctrl_dev_.address() + kOffAnchor, i32, {1}),
            dtt(ctrl_dev_.address() + kOffCandIds, i32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffEdgeSc, f32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffDraftToks, i32, {S_draft}),
            dtt(s_.t16_scr, f32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_select_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_t16, t16_tpcs, -1, 0xa);
    }
    P->prepare();
    auto& ref = *P;
    draft_head_plans_[key] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_tree_head_plan(uint32_t B, uint32_t S_draft, uint32_t row_off,
                                                      uint32_t depth_off, uint32_t s_tot,
                                                      bool run_tree, bool also_select, uint32_t n_nodes) {
    const auto key = std::make_tuple(B, S_draft, row_off, depth_off, s_tot, run_tree, also_select, n_nodes);
    if (auto it = draft_tree_head_plans_.find(key); it != draft_tree_head_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(rt_);
    P->set_lane(2);
    const uint64_t arena = w_.arena().address();
    auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
    const uint64_t lm_addr = view_.weights->arena().address() + view_.weights->at("lm_head").offset;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = dsrf(cfg_.eps);
    const uint32_t H = cfg_.hidden;
    const std::string ss = std::to_string(S_draft);
    const auto& t_hp = mme_.at("df2_hproj_" + ss);

    int nsob = 0;
    const bool env_no_lf8 = (std::getenv("G2E_Q4E_DF2_LAYER_FP8") && std::string(std::getenv("G2E_Q4E_DF2_LAYER_FP8")) == "0");
    const bool layer_fp8_h = (B == 8u) && fp8_layer_fused_ && !env_no_lf8;
    const bool skip_fn = !layer_fp8_h && isa_.count("q4e_df2_gconv_norm_bf16_gaudi2") != 0 &&
                         !(std::getenv("G2E_Q4E_DF2_FUSED_GN") && std::string(std::getenv("G2E_Q4E_DF2_FUSED_GN")) == "0");
    int s_fn = -1;
    uint32_t c_fn = 0;
    if (!skip_fn) {
        s_fn = nsob++;
        const DirectTpcTensor t[] = {dtt(s_.h0, bf, {H, B}), dtt(W("norm"), bf, {H}), dtt(s_.xn, bf, {H, B})};
        P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, -1, 0, s_fn, 0xa);
        c_fn = B;
    }
    const uint64_t h_draft = s_.xn + uint64_t(row_off) * H * 2;
    const int s_head = nsob++;
    uint32_t head_cnt = 0;
    const std::string lm_f8_name = "df2_lmhead_" + ss + "_f8";
    const bool have_lm_f8 = fp8_ready_ && view_.fp8_ready && mme_.count(lm_f8_name);
    const bool use_f8s = have_lm_f8 && isa_.count("q4e_df2_top16_part_f8s_gaudi2") &&
                         !(std::getenv("G2E_Q4E_DF2_F8S") && std::string(std::getenv("G2E_Q4E_DF2_F8S")) == "0");
    const std::string lm_dv_name = (view_.dv_vocab > 0) ? (lm_f8_name + "_n" + std::to_string(view_.dv_vocab)) : std::string();
    // DFlash2 head is overlapped behind commit_verify on Lane 2 (~0.10 ms delta vs full 248K), so keep full 248K by default
    // for maximum code/math/CJK acceptance; opt-in pruned DFlash2 head via G2E_Q4E_DF2_DV=1.
    const bool use_dv = use_f8s && !also_select && view_.dv_vocab > 0 && view_.dv_lm_head_f8_q && view_.dv_ids_dev &&
                        isa_.count("q4e_df2_fuse_succ_dv_gaudi2") && mme_.count(lm_dv_name) &&
                        (std::getenv("G2E_Q4E_DF2_DV") && std::string(std::getenv("G2E_Q4E_DF2_DV")) == "1");
    const uint32_t head_v = use_dv ? view_.dv_vocab : cfg_.vocab;
    const uint64_t head_q = use_dv ? view_.dv_lm_head_f8_q : view_.lm_head_f8_q;
    const uint64_t head_s = use_dv ? view_.dv_lm_head_f8_snat : view_.lm_head_f8_snat;
    if (have_lm_f8) {
        const int s_hq = nsob++;
        {
            const DirectTpcTensor t[] = {
                dtt(h_draft, bf, {H, S_draft}), dtt(s_.xq_f8, DType::F8, {H, S_draft}), dtt(s_.xq_sc, f32, {64, S_draft}),
            };
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {S_draft, 1, 1, 1, 1}, 0, S_draft, s_fn, c_fn, s_hq, 0xa);
        }
        const auto& t_lm_f8 = mme_.at(use_dv ? lm_dv_name : lm_f8_name);
        P->add_mme(t_hp, h_draft, W("sel.hproj"), s_.h_proj, 0, s_fn, c_fn, s_head);
        if (use_f8s) {
            P->add_mme(t_lm_f8, s_.xq_f8, head_q, logits_dev_.address(), 0, s_hq, S_draft, s_head);
            head_cnt = t_hp.signal_count + t_lm_f8.signal_count;
        } else {
            const int s_lm = nsob++;
            P->add_mme(t_lm_f8, s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, s_hq, S_draft, s_lm);
            {
                const DirectTpcTensor t[] = {
                    dtt(logits_dev_.address(), f32, {cfg_.vocab, S_draft}),
                    dtt(s_.xq_sc, f32, {64, S_draft}),
                    dtt(view_.lm_head_f8_snat, f32, {cfg_.vocab}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, S_draft, 1, 1, 1}, 0, 24,
                                s_lm, t_lm_f8.signal_count, s_head);
            }
            head_cnt = t_hp.signal_count + 24u;
        }
    } else {
        const auto& t_lm = mme_.at("df2_lmhead_" + ss);
        P->add_mme(t_hp, h_draft, W("sel.hproj"), s_.h_proj, 0, s_fn, c_fn, s_head);
        P->add_mme(t_lm, h_draft, lm_addr, logits_dev_.address(), 0, -1, 0, s_head);
        head_cnt = t_hp.signal_count + t_lm.signal_count;
    }

    const uint32_t t16_tpcs = 3u * S_draft;
    const int s_t16 = nsob++;
    if (use_f8s) {
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), f32, {head_v, S_draft}),
            dtt(head_s, f32, {head_v}),
            dtt(s_.xq_sc, f32, {64, S_draft}),
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.t16_scr, i32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_top16_part_f8s_gaudi2"), t, {}, {t16_tpcs, 1, 1, 1, 1}, 0, t16_tpcs,
                        s_head, head_cnt, s_t16, 0xa);
    } else {
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), f32, {cfg_.vocab, S_draft}),
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.t16_scr, i32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_top16_part_gaudi2"), t, {}, {t16_tpcs, 1, 1, 1, 1}, 0, t16_tpcs,
                        s_head, head_cnt, s_t16, 0xa);
    }

    // Step 1 of 0Tr-FGCB-Tree: parallel S-TPC top-16 merge (+ pruned->full remap if use_dv!) + fused_succ into SRAM
    const int s_fuse = run_tree ? nsob++ : -1;
    if (use_dv) {
        const int32_t doff = int32_t(depth_off);
        const DirectTpcTensor t[] = {
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.h_proj, bf, {cfg_.selector_rank, S_draft}),
            dtt(W("sel.succ"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(s_.tree_cands, i32, {64, s_tot}),
            dtt(s_.tree_unary, f32, {64, s_tot}),
            dtt(s_.fused_succ, bf, {cfg_.selector_rank, 16u, s_tot}),
            dtt(view_.dv_ids_dev, i32, {head_v}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_fuse_succ_dv_gaudi2"), t, dsrf(doff), {S_draft, 1, 1, 1, 1}, 0, S_draft,
                        s_t16, t16_tpcs, s_fuse, 0xa);
    } else {
        const int32_t doff = int32_t(depth_off);
        const DirectTpcTensor t[] = {
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(s_.h_proj, bf, {cfg_.selector_rank, S_draft}),
            dtt(W("sel.succ"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(s_.tree_cands, i32, {64, s_tot}),
            dtt(s_.tree_unary, f32, {64, s_tot}),
            dtt(s_.fused_succ, bf, {cfg_.selector_rank, 16u, s_tot}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_fuse_succ_gaudi2"), t, dsrf(doff), {S_draft, 1, 1, 1, 1}, 0, S_draft,
                        s_t16, t16_tpcs, s_fuse, 0xa);
    }
    if (also_select) {
        const DirectTpcTensor t[] = {
            dtt(s_.t16_val, f32, {64, 3, S_draft}),
            dtt(s_.t16_idx, i32, {64, 3, S_draft}),
            dtt(W("sel.pred"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(W("sel.succ"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(s_.h_proj, bf, {cfg_.selector_rank, S_draft}),
            dtt(ctrl_dev_.address() + kOffAnchor, i32, {1}),
            dtt(ctrl_dev_.address() + kOffCandIds, i32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffEdgeSc, f32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffDraftToks, i32, {S_draft}),
            dtt(s_.t16_scr, f32, {64, 3, S_draft}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_select_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1, 0xa);
    }
    if (run_tree) {
        const DirectTpcTensor t[] = {
            dtt(s_.tree_cands, i32, {64, s_tot}),
            dtt(s_.tree_unary, f32, {64, s_tot}),
            dtt(s_.fused_succ, bf, {cfg_.selector_rank, 16u, s_tot}),
            dtt(W("sel.pred"), bf, {cfg_.selector_rank, cfg_.vocab}),
            dtt(ctrl_dev_.address() + kOffAnchor, i32, {1}),
            dtt(ctrl_dev_.address() + kOffTreeCfg, f32, {4}),
            dtt(ctrl_dev_.address() + kOffRandU, f32, {64}),
            dtt(ctrl_dev_.address() + kOffTreeMeta, i32, {64}),
            dtt(ctrl_dev_.address() + kOffTreeQ, f32, {16, n_nodes}),
            dtt(ctrl_dev_.address() + kOffTreeCands, i32, {16, s_tot}),
            dtt(s_.tree_scr, f32, {64}),
        };
        P->add_tpc_grid(isa_.at("q4e_df2_tree16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_fuse, S_draft, -1, 0xa);
    }
    P->prepare();
    auto& ref = *P;
    draft_tree_head_plans_[key] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_2x8_layer_plan(uint32_t L, uint32_t slotA, uint32_t S_ctxA,
                                                      uint32_t slotB, uint32_t S_ctxB) {
    const uint32_t H = cfg_.hidden, F = cfg_.intermediate, NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t ring_kv_str = uint64_t(cfg_.sliding_window) * D * 2;
    const uint64_t klA = slots_[slotA].ctx_k_ring.address() + uint64_t(L) * KV * ring_kv_str;
    const uint64_t vlA = slots_[slotA].ctx_v_ring.address() + uint64_t(L) * KV * ring_kv_str;
    const uint64_t klB = slots_[slotB].ctx_k_ring.address() + uint64_t(L) * KV * ring_kv_str;
    const uint64_t vlB = slots_[slotB].ctx_v_ring.address() + uint64_t(L) * KV * ring_kv_str;

    const auto key = std::make_tuple(L, S_ctxA, S_ctxB);
    auto it = draft_2x8_layer_plans_.find(key);
    if (it == draft_2x8_layer_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(rt_);
        const uint64_t arena = w_.arena().address();
        auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const auto seps = dsrf(cfg_.eps);
        const int32_t m_prep = 0, m_fin = 1;
        const uint32_t B = 16u, G = NH / KV, R_qk = 8u * G;
        const auto& t_kp  = mme_.at("df2_conv_kp_16");
        const auto& t_qkv = mme_.at("df2_qkv_16");
        const auto& t_o   = mme_.at("df2_o_16");
        const auto& t_gu  = mme_.at("df2_gu_16");
        const auto& t_dn  = mme_.at("df2_dn_16");
        const MmeTemplate* t_qk[2] = {&mme_.at("df2_qk8_" + std::to_string(S_ctxA)), &mme_.at("df2_qk8_" + std::to_string(S_ctxB))};
        const MmeTemplate* t_pv[2] = {&mme_.at("df2_pv8_" + std::to_string(S_ctxA)), &mme_.at("df2_pv8_" + std::to_string(S_ctxB))};
        const uint32_t S_ctx[2] = {S_ctxA, S_ctxB};
        const uint64_t kl_h[2]  = {klA, klB};
        const uint64_t vl_h[2]  = {vlA, vlB};

        const uint64_t q_stride    = uint64_t(R_qk) * D * 2;
        const uint64_t q_half      = uint64_t(KV) * q_stride;
        const uint64_t kv_blk_half = uint64_t(KV) * 8ull * D * 2;
        const uint64_t sc_half     = uint64_t(KV) * R_qk * cfg_.sliding_window * 2;
        const uint32_t C_coeff     = 4u * (H / cfg_.conv_group_size);
        const uint32_t h_tpcs      = std::min<uint32_t>(24u, H / 128u);
        int nsob = 0;

        // ---- Attention sub-layer (shared B=16 projections, per-half gconv + ctx attention!) ----
        const int s_n1 = nsob++;
        {
            const DirectTpcTensor t[] = {dtt(s_.h0, bf, {H, B}), dtt(W(DL(L, "in_norm")), bf, {H}), dtt(s_.xn, bf, {H, B})};
            P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, -1, 0, s_n1);
        }
        const int s_akp = nsob++;
        P->add_mme(t_kp, s_.xn, W(DL(L, "aconv_kp")), s_.coeff, 0, s_n1, B, s_akp);

        const int s_ac0 = nsob++;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint64_t ho = uint64_t(h) * 8ull * H * 2;
            const uint64_t co = uint64_t(h) * 8ull * C_coeff * 2;
            const DirectTpcTensor t[] = {
                dtt(s_.xn + ho, bf, {H, 8}), dtt(s_.coeff + co, bf, {C_coeff, 8}),
                dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}), dtt(s_.xn + ho, bf, {H, 8}), dtt(s_.xc + ho, bf, {H, 8}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_prep), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            (h == 0) ? s_akp : -1, (h == 0) ? t_kp.signal_count : 0u, s_ac0);
        }
        const int s_qkv = nsob++;
        P->add_mme(t_qkv, s_.xc, W(DL(L, "qkv")), s_.qkv, 0, s_ac0, 2u * h_tpcs, s_qkv);

        const int s_qp[2] = {nsob++, nsob++};
        const int s_qk[2] = {nsob++, nsob++};
        const int s_sm[2] = {nsob++, nsob++};
        const int s_pv[2] = {nsob++, nsob++};
        const int s_mg    = nsob++;

        for (uint32_t h = 0; h < 2; ++h) {
            const DirectTpcTensor t[] = {
                dtt(s_.qkv + uint64_t(h) * 8ull * (NH + 2 * KV) * D * 2, bf, {(NH + 2 * KV) * D, 8}),
                dtt(W(DL(L, "q_norm")), bf, {D}), dtt(W(DL(L, "k_norm")), bf, {D}),
                dtt(ctrl_dev_.address() + kOffCsBlk + uint64_t(h) * 8ull * 1024ull, f32, {64, 4, 8}),
                dtt(s_.q_out + uint64_t(h) * q_half, bf, {D, R_qk, KV}),
                dtt(s_.k_blk + uint64_t(h) * kv_blk_half, bf, {D, 8, KV}),
                dtt(s_.v_blk + uint64_t(h) * kv_blk_half, bf, {D, 8, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_qkv_prep_bf16_gaudi2"), t, seps, {KV, 8, 1, 1, 1}, 1, 8,
                            (h == 0) ? s_qkv : -1, (h == 0) ? t_qkv.signal_count : 0u, s_qp[h]);
            const uint64_t sc_stride = uint64_t(R_qk) * S_ctx[h] * 2;
            for (uint32_t kv = 0; kv < KV; ++kv) {
                P->add_mme(*t_qk[h], s_.q_out + uint64_t(h) * q_half + kv * q_stride,
                           kl_h[h] + kv * ring_kv_str,
                           s_.sc_ctx + uint64_t(h) * sc_half + kv * sc_stride,
                           0, kv == 0 ? s_qp[h] : -1, kv == 0 ? 8u : 0u, s_qk[h],
                           {-1, int(h * 16u + kv), -1, -1});
            }
        }
        for (uint32_t h = 0; h < 2; ++h) {
            const uint64_t sc_stride = uint64_t(R_qk) * S_ctx[h] * 2;
            const DirectTpcTensor t[] = {
                dtt(s_.sc_ctx + uint64_t(h) * sc_half, bf, {S_ctx[h], R_qk, KV}),
                dtt(s_.q_out  + uint64_t(h) * q_half, bf, {D, R_qk, KV}),
                dtt(s_.k_blk  + uint64_t(h) * kv_blk_half, bf, {D, 8, KV}),
                dtt(s_.v_blk  + uint64_t(h) * kv_blk_half, bf, {D, 8, KV}),
                dtt(ctrl_dev_.address() + kOffCtxLen + uint64_t(h) * 64ull, i32, {1}),
                dtt(s_.pr_ctx + uint64_t(h) * sc_half, bf, {S_ctx[h], R_qk, KV}),
                dtt(s_.o_blk  + uint64_t(h) * q_half, bf, {D, R_qk, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_sm_bf16_gaudi2"), t, {}, {KV * R_qk, 1, 1, 1, 1}, 0, 24,
                            s_qk[h], KV * t_qk[h]->signal_count, s_sm[h]);
            for (uint32_t kv = 0; kv < KV; ++kv) {
                P->add_mme(*t_pv[h], s_.pr_ctx + uint64_t(h) * sc_half + kv * sc_stride,
                           vl_h[h] + kv * ring_kv_str,
                           s_.o_ctx + uint64_t(h) * q_half + kv * q_stride,
                           0, kv == 0 ? s_sm[h] : -1, kv == 0 ? 24u : 0u, s_pv[h],
                           {-1, int(h * 16u + 8u + kv), -1, -1});
            }
        }
        for (uint32_t h = 0; h < 2; ++h) {
            const DirectTpcTensor t[] = {
                dtt(s_.o_ctx + uint64_t(h) * q_half, bf, {D, R_qk, KV}),
                dtt(s_.o_blk + uint64_t(h) * q_half, bf, {D, R_qk, KV}),
                dtt(s_.ao    + uint64_t(h) * 8ull * NH * D * 2, bf, {NH * D, 8}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_attn_merge_bf16_gaudi2"), t, {}, {NH * 8, 1, 1, 1, 1}, 0, 24,
                            s_pv[h], KV * t_pv[h]->signal_count, s_mg);
        }

        const int s_op = nsob++;
        P->add_mme(t_o, s_.ao, W(DL(L, "o")), s_.y, 0, s_mg, 48, s_op);

        const int s_h1 = nsob++;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint64_t ho = uint64_t(h) * 8ull * H * 2;
            const uint64_t co = uint64_t(h) * 8ull * C_coeff * 2;
            const DirectTpcTensor t[] = {
                dtt(s_.y + ho, bf, {H, 8}), dtt(s_.coeff + co, bf, {C_coeff, 8}),
                dtt(W(DL(L, "aconv_bk")), bf, {H, 2, 2}), dtt(s_.h0 + ho, bf, {H, 8}), dtt(s_.h1 + ho, bf, {H, 8}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_fin), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            (h == 0) ? s_op : -1, (h == 0) ? t_o.signal_count : 0u, s_h1);
        }

        // ---- MLP sub-layer (shared B=16 projections, per-half gconv!) ----
        const int s_n2 = nsob++;
        {
            const DirectTpcTensor t[] = {dtt(s_.h1, bf, {H, B}), dtt(W(DL(L, "post_norm")), bf, {H}), dtt(s_.xn, bf, {H, B})};
            P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, s_h1, 2u * h_tpcs, s_n2);
        }
        const int s_mkp = nsob++;
        P->add_mme(t_kp, s_.xn, W(DL(L, "mconv_kp")), s_.coeff, 0, s_n2, B, s_mkp);

        const int s_mc0 = nsob++;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint64_t ho = uint64_t(h) * 8ull * H * 2;
            const uint64_t co = uint64_t(h) * 8ull * C_coeff * 2;
            const DirectTpcTensor t[] = {
                dtt(s_.xn + ho, bf, {H, 8}), dtt(s_.coeff + co, bf, {C_coeff, 8}),
                dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}), dtt(s_.xn + ho, bf, {H, 8}), dtt(s_.xc + ho, bf, {H, 8}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_prep), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            (h == 0) ? s_mkp : -1, (h == 0) ? t_kp.signal_count : 0u, s_mc0);
        }
        const int s_gu = nsob++;
        P->add_mme(t_gu, s_.xc, W(DL(L, "gu")), s_.gu, 0, s_mc0, 2u * h_tpcs, s_gu);

        const int s_sw = nsob++;
        {
            const DirectTpcTensor t[] = {dtt(s_.gu, bf, {2 * F, B}), dtt(s_.act, bf, {F, B})};
            P->add_tpc_grid(isa_.at("q4e_df2_swiglu_bf16_gaudi2"), t, {}, {F / 128, B, 1, 1, 1}, 0, 24,
                            s_gu, t_gu.signal_count, s_sw);
        }
        const int s_dn = nsob++;
        P->add_mme(t_dn, s_.act, W(DL(L, "dn")), s_.y, 0, s_sw, 24, s_dn);

        for (uint32_t h = 0; h < 2; ++h) {
            const uint64_t ho = uint64_t(h) * 8ull * H * 2;
            const uint64_t co = uint64_t(h) * 8ull * C_coeff * 2;
            const DirectTpcTensor t[] = {
                dtt(s_.y + ho, bf, {H, 8}), dtt(s_.coeff + co, bf, {C_coeff, 8}),
                dtt(W(DL(L, "mconv_bk")), bf, {H, 2, 2}), dtt(s_.h1 + ho, bf, {H, 8}), dtt(s_.h0 + ho, bf, {H, 8}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_gconv_bf16_gaudi2"), t, dsrf(m_fin), {H / 128, 1, 1, 1, 1}, 0, h_tpcs,
                            (h == 0) ? s_dn : -1, (h == 0) ? t_dn.signal_count : 0u, -1);
        }
        P->prepare();
        it = draft_2x8_layer_plans_.emplace(key, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    for (uint32_t kv = 0; kv < KV; ++kv) {
        ref.patch_addr(int(kv),       klA + kv * ring_kv_str);
        ref.patch_addr(int(8 + kv),   vlA + kv * ring_kv_str);
        ref.patch_addr(int(16 + kv),  klB + kv * ring_kv_str);
        ref.patch_addr(int(24 + kv),  vlB + kv * ring_kv_str);
    }
    return ref;
}

DirectPlan& Qwen4ExpDFlash2::get_draft_2x8_head_plan() {
    if (draft_2x8_head_plan_) return *draft_2x8_head_plan_;
    auto P = std::make_unique<DirectPlan>(rt_);
    const uint64_t arena = w_.arena().address();
    auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = dsrf(cfg_.eps);
    const uint32_t H = cfg_.hidden, B = 16u, S = 7u;
    const auto& t_hp = mme_.at("df2_hproj_8");
    const auto& t_lm = mme_.at("v16_lmhead_f8");
    const bool use_f8s = isa_.count("q4e_df2_top16_part_f8s_gaudi2") &&
                         !(std::getenv("G2E_Q4E_DF2_F8S") && std::string(std::getenv("G2E_Q4E_DF2_F8S")) == "0");
    int nsob = 0;

    const int s_fn = nsob++;
    {
        const DirectTpcTensor t[] = {dtt(s_.h0, bf, {H, B}), dtt(W("norm"), bf, {H}), dtt(s_.xn, bf, {H, B})};
        P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {B, 1, 1, 1, 1}, 0, B, -1, 0, s_fn);
    }
    const int s_hq = nsob++;
    {
        const DirectTpcTensor t[] = {dtt(s_.xn, bf, {H, B}), dtt(s_.xq_f8, DType::F8, {H, B}), dtt(s_.xq_sc, f32, {64, B})};
        P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {B, 1, 1, 1, 1}, 0, B, s_fn, B, s_hq);
    }
    const int s_head = nsob++;
    P->add_mme(t_hp, s_.xn,                  W("sel.hproj"), s_.h_proj,                          0, s_fn, B, s_head);
    P->add_mme(t_hp, s_.xn + 8ull * H * 2,   W("sel.hproj"), s_.h_proj + 8ull * cfg_.selector_rank * 2, 0, -1, 0, s_head);
    uint32_t head_cnt = 0;
    if (use_f8s) {
        P->add_mme(t_lm, s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, s_hq, B, s_head);
        head_cnt = 2u * t_hp.signal_count + t_lm.signal_count;
    } else {
        const int s_lm = nsob++;
        P->add_mme(t_lm, s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, s_hq, B, s_lm);
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), f32, {cfg_.vocab, B}),
            dtt(s_.xq_sc, f32, {64, B}),
            dtt(view_.lm_head_f8_snat, f32, {cfg_.vocab}),
        };
        P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, B, 1, 1, 1}, 0, 24,
                        s_lm, t_lm.signal_count, s_head);
        head_cnt = 2u * t_hp.signal_count + 24u;
    }

    int prev_sob = s_head;
    uint32_t prev_cnt = head_cnt;
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t row0 = (h == 0) ? 1u : 9u;
        const uint64_t lg_h = logits_dev_.address() + uint64_t(row0) * cfg_.vocab * 4;
        const uint64_t sc_h = s_.xq_sc              + uint64_t(row0) * 64ull * 4;
        const uint64_t hp_h = s_.h_proj             + uint64_t(row0) * cfg_.selector_rank * 2;
        const uint64_t anc_h  = ctrl_dev_.address() + kOffAnchor  + uint64_t(h) * 64ull;
        const uint64_t cfg_h  = ctrl_dev_.address() + kOffTreeCfg + uint64_t(h) * 64ull;
        const uint64_t rnd_h  = ctrl_dev_.address() + kOffRandU   + uint64_t(h) * 256ull;
        const uint64_t meta_h = ctrl_dev_.address() + (h == 0 ? kOffTreeMeta  : kOffTreeMetaB);
        const uint64_t q_h    = ctrl_dev_.address() + (h == 0 ? kOffTreeQ     : kOffTreeQB);
        const uint64_t cnd_h  = ctrl_dev_.address() + (h == 0 ? kOffTreeCands : kOffTreeCandsB);

        const int s_t16 = nsob++;
        if (use_f8s) {
            const DirectTpcTensor t[] = {
                dtt(lg_h, f32, {cfg_.vocab, S}),
                dtt(view_.lm_head_f8_snat, f32, {cfg_.vocab}),
                dtt(sc_h, f32, {64, S}),
                dtt(s_.t16_val, f32, {64, 3, S}),
                dtt(s_.t16_idx, i32, {64, 3, S}),
                dtt(s_.t16_scr, i32, {64, 3, S}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_top16_part_f8s_gaudi2"), t, {}, {3u * S, 1, 1, 1, 1}, 0, 3u * S,
                            prev_sob, prev_cnt, s_t16);
        } else {
            const DirectTpcTensor t[] = {
                dtt(lg_h, f32, {cfg_.vocab, S}),
                dtt(s_.t16_val, f32, {64, 3, S}),
                dtt(s_.t16_idx, i32, {64, 3, S}),
                dtt(s_.t16_scr, i32, {64, 3, S}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_top16_part_gaudi2"), t, {}, {3u * S, 1, 1, 1, 1}, 0, 3u * S,
                            prev_sob, prev_cnt, s_t16);
        }
        const int s_fs = nsob++;
        {
            const int32_t doff = 0;
            const DirectTpcTensor t[] = {
                dtt(s_.t16_val, f32, {64, 3, S}),
                dtt(s_.t16_idx, i32, {64, 3, S}),
                dtt(hp_h, bf, {cfg_.selector_rank, S}),
                dtt(W("sel.succ"), bf, {cfg_.selector_rank, cfg_.vocab}),
                dtt(s_.tree_cands, i32, {64, S}),
                dtt(s_.tree_unary, f32, {64, S}),
                dtt(s_.fused_succ, bf, {cfg_.selector_rank, 16u, S}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_fuse_succ_gaudi2"), t, dsrf(doff), {S, 1, 1, 1, 1}, 0, S,
                            s_t16, 3u * S, s_fs);
        }
        const int s_tr = (h == 0) ? nsob++ : -1;
        {
            const DirectTpcTensor t[] = {
                dtt(s_.tree_cands, i32, {64, S}),
                dtt(s_.tree_unary, f32, {64, S}),
                dtt(s_.fused_succ, bf, {cfg_.selector_rank, 16u, S}),
                dtt(W("sel.pred"), bf, {cfg_.selector_rank, cfg_.vocab}),
                dtt(anc_h, i32, {1}),
                dtt(cfg_h, f32, {4}),
                dtt(rnd_h, f32, {64}),
                dtt(meta_h, i32, {64}),
                dtt(q_h, f32, {16, 16}),
                dtt(cnd_h, i32, {16, S}),
                dtt(s_.tree_scr, f32, {64}),
            };
            P->add_tpc_grid(isa_.at("q4e_df2_tree16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_fs, S, s_tr);
        }
        prev_sob = s_tr;
        prev_cnt = 1u;
    }

    P->prepare();
    draft_2x8_head_plan_ = std::move(P);
    return *draft_2x8_head_plan_;
}

const std::vector<std::unique_ptr<DirectPlan>>& Qwen4ExpDFlash2::get_ingest_2048_plans(uint32_t slot, uint64_t taps_addr) {
    const auto& st = slots_[slot];
    auto it = ingest_2048_plans_.find(taps_addr);
    if (it == ingest_2048_plans_.end()) {
        const uint64_t arena = w_.arena().address();
        auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const auto seps = dsrf(cfg_.eps);
        const bool use_f8_ing = fp8_ready_ && mme_.count("df2_fc_512_f8") && mme_.count("df2_ctx_kv_512_f8");
        const auto& t_fc  = mme_.at(use_f8_ing ? "df2_fc_512_f8"     : "df2_fc_512");
        const auto& t_ckv = mme_.at(use_f8_ing ? "df2_ctx_kv_512_f8" : "df2_ctx_kv_512");
        const uint32_t K_fc = uint32_t(cfg_.target_layer_ids.size()) * cfg_.hidden;
        const uint32_t N_kv = cfg_.layers * 2 * cfg_.kv_heads * cfg_.head_dim;
        const uint64_t row_bytes = uint64_t(K_fc) * 2;

        std::vector<std::unique_ptr<DirectPlan>> plans;
        plans.reserve(4);
        for (uint32_t ci = 0; ci < 4u; ++ci) {
            auto P = std::make_unique<DirectPlan>(rt_);
            const uint64_t t_src  = taps_addr + uint64_t(ci) * 512ull * row_bytes;
            const uint64_t cs_src = ctx512_cs_ + uint64_t(ci) * 512ull * 256ull * 4ull;
            const uint64_t p_src  = ctx2048_pos_ + uint64_t(ci) * 256ull;
            int nsob = 0;

            if (use_f8_ing && fp8_ingest_fused_) {
                const int s_q1 = nsob++;
                {
                    const DirectTpcTensor t[] = {dtt(t_src, bf, {K_fc, 512u}), dtt(ctx512_xq_, DType::F8, {K_fc, 512u}), dtt(ctx512_xsc_, f32, {64, 512u})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {512u, 1, 1, 1, 1}, 0, 24, -1, 0, s_q1);
                }
                const int s_m1 = nsob++;
                P->add_mme(t_fc, ctx512_xq_, fp8_q("fc"), ctx512_h_, 0, s_q1, 24, s_m1);
                const int s_n2 = nsob++;
                {
                    const DirectTpcTensor t[] = {
                        dtt(ctx512_h_, bf, {cfg_.hidden, 512u}), dtt(ctx512_xsc_, f32, {64, 512u}),
                        dtt(fp8_sint("fc"), f32, {cfg_.hidden}), dtt(W("hidden_norm"), bf, {cfg_.hidden}),
                        dtt(ctx512_xq_, DType::F8, {cfg_.hidden, 512u}), dtt(ctx512_xsc_, f32, {64, 512u}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_df2_norm_f8s_q8_bf16_gaudi2"), t, seps, {512u, 1, 1, 1, 1}, 0, 24,
                                    s_m1, t_fc.signal_count, s_n2);
                }
                const int s_m2 = nsob++;
                P->add_mme(t_ckv, ctx512_xq_, fp8_q("ctx_kv"), ctx512_kv_, 0, s_n2, 24, s_m2);
                {
                    const DirectTpcTensor t[] = {
                        dtt(ctx512_kv_, bf, {N_kv, 512u}), dtt(ctx512_xsc_, f32, {64, 512u}),
                        dtt(fp8_sint("ctx_kv"), f32, {N_kv}), dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                        dtt(cs_src, f32, {64, 4, 512u}), dtt(p_src, i32, {2}),
                        dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                        dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                    };
                    const int rtags[] = {-1, -1, -1, -1, -1, -1, 2, 3};
                    P->add_tpc_grid(isa_.at("q4e_df2_ctx_kv_prep_f8s_bf16_gaudi2"), t, seps,
                                    {cfg_.layers * cfg_.kv_heads, 512u, 1, 1, 1}, 1, 24, s_m2, t_ckv.signal_count, -1, 0xf, rtags);
                }
            } else {
            const int s_fc = nsob++;
            uint32_t fc_cnt = 0;
            if (use_f8_ing) {
                const int s_q1 = nsob++;
                {
                    const DirectTpcTensor t[] = {dtt(t_src, bf, {K_fc, 512u}), dtt(ctx512_xq_, DType::F8, {K_fc, 512u}), dtt(ctx512_xsc_, f32, {64, 512u})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {512u, 1, 1, 1, 1}, 0, 24, -1, 0, s_q1);
                }
                const int s_m1 = nsob++;
                P->add_mme(t_fc, ctx512_xq_, fp8_q("fc"), ctx512_h_, 0, s_q1, 24, s_m1);
                {
                    const DirectTpcTensor t[] = {
                        dtt(ctx512_h_, bf, {cfg_.hidden, 512u}), dtt(ctx512_xsc_, f32, {64, 512u}),
                        dtt(fp8_sint("fc"), f32, {cfg_.hidden}), dtt(ctx512_h_, bf, {cfg_.hidden, 512u}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {cfg_.hidden / 128, 512u, 1, 1, 1}, 1, 24,
                                    s_m1, t_fc.signal_count, s_fc);
                }
                fc_cnt = 24u;
            } else {
                P->add_mme(t_fc, t_src, W("fc"), ctx512_h_, 0, -1, 0, s_fc);
                fc_cnt = t_fc.signal_count;
            }
            const int s_n = nsob++;
            {
                const DirectTpcTensor t[] = {
                    dtt(ctx512_h_, bf, {cfg_.hidden, 512u}),
                    dtt(W("hidden_norm"), bf, {cfg_.hidden}),
                    dtt(ctx512_h_, bf, {cfg_.hidden, 512u}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_norm_bf16_gaudi2"), t, seps, {512u, 1, 1, 1, 1}, 0, 24,
                                s_fc, fc_cnt, s_n);
            }
            const int s_kv = nsob++;
            uint32_t kv_cnt = 0;
            if (use_f8_ing) {
                const int s_q2 = nsob++;
                {
                    const DirectTpcTensor t[] = {dtt(ctx512_h_, bf, {cfg_.hidden, 512u}), dtt(ctx512_xq_, DType::F8, {cfg_.hidden, 512u}), dtt(ctx512_xsc_, f32, {64, 512u})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {512u, 1, 1, 1, 1}, 0, 24, s_n, 24, s_q2);
                }
                const int s_m2 = nsob++;
                P->add_mme(t_ckv, ctx512_xq_, fp8_q("ctx_kv"), ctx512_kv_, 0, s_q2, 24, s_m2);
                {
                    const DirectTpcTensor t[] = {
                        dtt(ctx512_kv_, bf, {N_kv, 512u}), dtt(ctx512_xsc_, f32, {64, 512u}),
                        dtt(fp8_sint("ctx_kv"), f32, {N_kv}), dtt(ctx512_kv_, bf, {N_kv, 512u}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {N_kv / 128, 512u, 1, 1, 1}, 1, 24,
                                    s_m2, t_ckv.signal_count, s_kv);
                }
                kv_cnt = 24u;
            } else {
                P->add_mme(t_ckv, ctx512_h_, W("ctx_kv"), ctx512_kv_, 0, s_n, 24, s_kv);
                kv_cnt = t_ckv.signal_count;
            }
            {
                const DirectTpcTensor t[] = {
                    dtt(ctx512_kv_, bf, {N_kv, 512u}),
                    dtt(k_norms_all_.address(), bf, {cfg_.head_dim, cfg_.layers}),
                    dtt(cs_src, f32, {64, 4, 512u}),
                    dtt(p_src, i32, {2}),
                    dtt(st.ctx_k_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                    dtt(st.ctx_v_ring.address(), bf, {cfg_.head_dim, cfg_.sliding_window, cfg_.kv_heads, cfg_.layers}),
                };
                const int rtags[] = {-1, -1, -1, -1, 2, 3};
                P->add_tpc_grid(isa_.at("q4e_df2_ctx_kv_prep_bf16_gaudi2"), t, seps,
                                {cfg_.layers * cfg_.kv_heads, 512u, 1, 1, 1}, 1, 24, s_kv, kv_cnt, -1, 0xf, rtags);
            }
            }
            P->prepare();
            plans.push_back(std::move(P));
        }
        it = ingest_2048_plans_.emplace(taps_addr, std::move(plans)).first;
    }
    for (auto& p : it->second) {
        p->patch_addr(2, st.ctx_k_ring.address());
        p->patch_addr(3, st.ctx_v_ring.address());
    }
    return it->second;
}

void Qwen4ExpDFlash2::ingest_context(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0) {
    if (!ready_ || T == 0) return;
    const uint64_t row_bytes = uint64_t(cfg_.target_layer_ids.size()) * cfg_.hidden * 2;  // 12800 * 2 = 25600 B
    if (vc_enabled_) {
        if (pos0 >= vc_cap_) return;
        if (pos0 + T > vc_cap_) T = vc_cap_ - pos0;
    } else if (T > cfg_.sliding_window) {
        const uint32_t skip = T - cfg_.sliding_window;
        taps_dev_addr += uint64_t(skip) * row_bytes;
        pos0 += skip;
        T = cfg_.sliding_window;
    }
    if (!vc_enabled_ && has_ingest_512_ && (T == 512u || T == 1024u || T == 2048u)) {
        const uint32_t nchunks = T / 512u;
        fill_rope_128(pos0, T, cs512_host_.data());
        alignas(64) uint8_t pos_buf[4 * 256] = {};
        for (uint32_t ci = 0; ci < nchunks; ++ci) {
            auto* p = reinterpret_cast<int32_t*>(pos_buf + ci * 256);
            p[0] = int32_t(pos0 + ci * 512u);
            p[1] = 512;
        }
        const DirectRuntime::PdmaH2D xfers[] = {
            {pos_buf,            ctx2048_pos_, nchunks * 256u},
            {cs512_host_.data(), ctx512_cs_,   uint32_t(T) * 256u * 4u},
        };
        rt_.pdma_h2d_scatter_sync(xfers);
        const auto& plans = get_ingest_2048_plans(active_slot_, taps_dev_addr);
        std::vector<DirectPlan*> chain;
        chain.reserve(nchunks);
        for (uint32_t ci = 0; ci < nchunks; ++ci) chain.push_back(plans[ci].get());
        rt_.flush_patches(chain);
        rt_.run_chain(chain);
        slots_[active_slot_].ctx_pos = pos0 + T;
        return;
    }
    uint32_t done = 0;
    while (done < T) {
        const uint32_t rem = T - done;
        const uint32_t chunk = (has_ingest_512_ && rem >= 512) ? 512u
                             : (rem >= 64) ? 64u
                             : (fp8_ingest_fused_ && rem > 8u) ? 16u
                             : (rem >= 2) ? 8u : 1u;
        const uint32_t take  = std::min(rem, chunk);
        auto* p0_pair = reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffPos0);
        p0_pair[0] = int32_t(pos0 + done);
        p0_pair[1] = int32_t(take);
        if (chunk == 512u) {
            fill_rope_128(pos0 + done, take, cs512_host_.data());
            const DirectRuntime::PdmaH2D xfers[] = {
                {ctrl_host_.data() + kOffPos0, ctrl_dev_.address() + kOffPos0, 8u},
                {cs512_host_.data(),           ctx512_cs_,                     uint32_t(take) * 256u * 4u},
            };
            rt_.pdma_h2d_scatter_sync(xfers);
        } else {
            fill_rope_128(pos0 + done, take, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsCtx));
            const DirectRuntime::PdmaH2D xfers[] = {
                {ctrl_host_.data() + kOffPos0,  ctrl_dev_.address() + kOffPos0,  8u},
                {ctrl_host_.data() + kOffCsCtx, ctrl_dev_.address() + kOffCsCtx, uint32_t(take) * 256u * 4u},
            };
            rt_.pdma_h2d_scatter_sync(xfers);
        }

        auto& plan = get_ingest_plan(active_slot_, chunk);
        plan.patch_addr(1, taps_dev_addr + uint64_t(done) * row_bytes);
        DirectPlan* pp = &plan;
        rt_.flush_patches(std::span<DirectPlan* const>(&pp, 1));
        plan.run();
        done += take;
    }
    slots_[active_slot_].ctx_pos = pos0 + T;
}

DirectPlan* Qwen4ExpDFlash2::prepare_ingest_wave_plan(uint64_t taps_dev_addr, uint32_t T, uint32_t pos0, bool& is_fp8_out,
                                                      std::vector<DirectRuntime::PdmaH2D>* h2d_out) {
    is_fp8_out = false;
    if (!ready_ || T == 0 || T > 16u || (T > 8u && !fp8_ingest_fused_)) return nullptr;
    const uint32_t chunk = (T <= 1u) ? 1u : (T <= 8u) ? 8u : 16u;
    is_fp8_out = fp8_ingest_fused_;
    auto* p0_pair = reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffPos0);
    p0_pair[0] = int32_t(pos0);
    p0_pair[1] = int32_t(T);
    fill_rope_128(pos0, T, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsCtx));
    const DirectRuntime::PdmaH2D xfers[] = {
        {ctrl_host_.data() + kOffPos0,  ctrl_dev_.address() + kOffPos0,  8u},
        {ctrl_host_.data() + kOffCsCtx, ctrl_dev_.address() + kOffCsCtx, uint32_t(T) * 256u * 4u},
    };
    if (h2d_out) {
        for (const auto& x : xfers) h2d_out->push_back(x);
    } else {
        rt_.pdma_h2d_scatter_sync(xfers);
    }
    auto& plan = get_ingest_plan(active_slot_, chunk);
    plan.patch_addr(1, taps_dev_addr);
    return &plan;
}

bool Qwen4ExpDFlash2::prepare_ingest_and_draft16_waves(uint64_t taps_dev_addr, uint32_t acc, uint32_t pos0,
                                                       int32_t next_anchor, float temp, const float* rand_u_64,
                                                       bool& ing_f8_out, uint32_t& pass1_nodes_out,
                                                       std::vector<DirectPlan*>& d_plans_out,
                                                       std::vector<DirectRuntime::PdmaH2D>* h2d_out,
                                                       std::vector<DirectRuntime::PdmaD2H>* d2h_out) {
    ing_f8_out = false;
    pass1_nodes_out = 0;
    d_plans_out.clear();
    if (vc_enabled_) return false;
    if (!ready_ || !has_tree16_ || acc == 0 || acc > 16u || (acc > 8u && !fp8_ingest_fused_)) return false;

    const int mode = [this]() {
        const char* e = std::getenv("G2E_Q4E_DRAFT16_MODE");
        if (!e || !*e) e = std::getenv("G2E_Q4E_DF2_TREE16_MODE");
        if (e && *e) return std::atoi(e);
        return has_tree16_ ? 7 : 2;
    }();
    if (mode != 3 && mode != 7 && mode != 8 && mode != 9 && mode != 10 && mode != 11 && mode != 12) return false;

    const uint32_t new_pos = pos0 + acc;
    const uint32_t n_nodes = (mode == 12) ? 6u
                           : (mode == 7)  ? 8u
                           : (mode == 9)  ? ((new_pos > 2048u) ? 16u : 8u)
                           : 16u;
    pass1_nodes_out = n_nodes;

    const float tree_temp = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_TREE_TEMP");
        return (e && *e) ? std::max(0.1f, float(std::atof(e))) : 1.0f;
    }();
    const float br_dec = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_BR_DEC");
        return (e && *e) ? float(std::atof(e)) : 0.85f;
    }();
    const float m_top_cfg = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_M_TOP");
        return (e && *e) ? float(std::clamp(std::atoi(e), 1, 4)) : 4.0f;
    }();
    const bool tree_1hot = (std::getenv("G2E_Q4E_DF2_TREE_1HOT") && std::string(std::getenv("G2E_Q4E_DF2_TREE_1HOT")) == "1");
    const bool is_sample = (temp > 1e-6f);
    const bool use_eq11_sample = is_sample && !tree_1hot;
    const float tcfg[4] = {is_sample ? (1.0f / temp) : (1.0f / tree_temp), br_dec, use_eq11_sample ? 1.0f : 0.0f, m_top_cfg};

    // 1. Populate ingest control region (kOffPos0, kOffCsCtx)
    const uint32_t chunk = (acc <= 1u) ? 1u : (acc <= 8u) ? 8u : 16u;
    ing_f8_out = fp8_ingest_fused_;
    auto* p0_pair = reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffPos0);
    p0_pair[0] = int32_t(pos0);
    p0_pair[1] = int32_t(acc);
    fill_rope_128(pos0, acc, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsCtx));

    // 2. Populate draft control region (disjoint offsets: kOffCtxLen..kOffCsBlk, kOffTreeCfg..kOffRandU)
    const uint32_t valid_ctx = std::min(new_pos, cfg_.sliding_window);
    const uint32_t S_ctx = ctx_bucket(valid_ctx);
    std::array<int32_t, 8> b1{};
    b1[0] = next_anchor;
    for (uint32_t i = 1; i < 8; ++i) b1[i] = cfg_.mask_token_id;
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffCtxLen) = int32_t(valid_ctx);
    std::memcpy(ctrl_host_.data() + kOffBlkIds, b1.data(), 8u * 4u);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffAnchor) = next_anchor;
    fill_rope_128(new_pos, 8u, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsBlk));
    std::memcpy(ctrl_host_.data() + kOffTreeCfg, tcfg, 16u);
    auto* ru = reinterpret_cast<float*>(ctrl_host_.data() + kOffRandU);
    if (rand_u_64) {
        std::memcpy(ru, rand_u_64, 64 * sizeof(float));
    } else if (use_eq11_sample) {
        uint64_t x = rng_state_;
        for (int i = 0; i < 64; ++i) {
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            const uint64_t r = x * 2685821657736338717ull;
            ru[i] = float((r >> 40) * (1.0 / 16777216.0));
        }
        rng_state_ = x;
    } else {
        std::memset(ru, 0, 64 * sizeof(float));
    }

    const uint32_t main_bytes = uint32_t((kOffCsBlk + 8ull * 1024ull) - kOffCtxLen);
    const DirectRuntime::PdmaH2D xfers[] = {
        {ctrl_host_.data() + kOffPos0,    ctrl_dev_.address() + kOffPos0,    8u},
        {ctrl_host_.data() + kOffCtxLen,  ctrl_dev_.address() + kOffCtxLen,  main_bytes},
        {ctrl_host_.data() + kOffCsCtx,   ctrl_dev_.address() + kOffCsCtx,   uint32_t(acc) * 256u * 4u},
        {ctrl_host_.data() + kOffTreeCfg, ctrl_dev_.address() + kOffTreeCfg, 512u},
    };
    if (h2d_out) {
        for (const auto& x : xfers) h2d_out->push_back(x);
    } else {
        rt_.pdma_h2d_scatter_sync(xfers);
    }
    if (d2h_out) {
        const uint32_t d2h_bytes = 256u + 1024u + 7u * 16u * 4u;
        d2h_out->push_back({ctrl_dev_.address() + kOffTreeOutStart, ctrl_host_.data() + kOffTreeOutStart, d2h_bytes});
    }

    d_plans_out.reserve(cfg_.layers + 3);
    auto& ing_plan = get_ingest_plan(active_slot_, chunk);
    ing_plan.patch_addr(1, taps_dev_addr);
    d_plans_out.push_back(&ing_plan);
    d_plans_out.push_back(&get_draft_embed_plan(8u));
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        d_plans_out.push_back(&get_draft_layer_plan(active_slot_, L, S_ctx, 8u));
    }
    d_plans_out.push_back(&get_draft_tree_head_plan(8u, 7u, 1u, 0u, 7u, true, false, n_nodes));
    return true;
}

void Qwen4ExpDFlash2::finalize_overlapped_draft16(uint32_t new_pos, int32_t next_anchor, float temp,
                                                  const float* rand_u_64, uint32_t pass1_nodes, Draft16Output& out,
                                                  bool d2h_already_done) {
    slots_[active_slot_].ctx_pos = new_pos;
    out = Draft16Output{};
    out.tokens[0] = next_anchor;
    out.par[0] = -1;
    out.depth[0] = 0;

    const uint32_t s_tot = 7u;
    const uint32_t d2h_bytes = 256u + 1024u + s_tot * 16u * 4u;
    if (!d2h_already_done) {
        rt_.pdma_d2h_sync(ctrl_dev_.address() + kOffTreeOutStart, ctrl_host_.data() + kOffTreeOutStart, d2h_bytes);
    }
    const auto* meta = reinterpret_cast<const int32_t*>(ctrl_host_.data() + kOffTreeMeta);
    bool any_branch = false;
    for (uint32_t i = 0; i < pass1_nodes; ++i) {
        out.tokens[i] = meta[i];
        out.par[i]    = meta[16u + i];
        out.depth[i]  = uint32_t(meta[32u + i]);
        out.rank[i]   = meta[48u + i];
        if (i > 0 && meta[16u + i] != int32_t(i) - 1) any_branch = true;
    }
    std::memcpy(out.node_q.data(), ctrl_host_.data() + kOffTreeQ, size_t(pass1_nodes) * 16u * sizeof(float));
    std::memcpy(out.cands.data(),  ctrl_host_.data() + kOffTreeCands, size_t(s_tot) * 16u * sizeof(int32_t));
    const bool tree_1hot_f = (std::getenv("G2E_Q4E_DF2_TREE_1HOT") && std::string(std::getenv("G2E_Q4E_DF2_TREE_1HOT")) == "1");
    out.s_max      = s_tot;
    out.has_eq11_q = !tree_1hot_f;
    out.count      = pass1_nodes;
    out.is_tree    = any_branch;

    const int mode = [this]() {
        const char* e = std::getenv("G2E_Q4E_DRAFT16_MODE");
        if (!e || !*e) e = std::getenv("G2E_Q4E_DF2_TREE16_MODE");
        if (e && *e) return std::atoi(e);
        return has_tree16_ ? 7 : 2;
    }();
    if ((mode == 8 || mode == 10 || mode == 11) && pass1_nodes == 16u) {
        std::array<float, 16> W{};
        W[0] = 1.0f;
        float E4 = 1.0f, E8 = 1.0f, E16 = 1.0f;
        for (int i = 1; i < 16; ++i) {
            const int p = out.par[size_t(i)];
            const int d = int(out.depth[size_t(i)]);
            float q_i = 0.0f;
            if (p >= 0 && p < i && d >= 1 && d <= 7) {
                const int32_t tok = out.tokens[size_t(i)];
                for (int k = 0; k < 16; ++k) {
                    if (out.cands[size_t(d - 1) * 16 + size_t(k)] == tok) {
                        q_i = out.node_q[size_t(p) * 16 + size_t(k)];
                        break;
                    }
                }
                const float eff_q = (temp > 1e-6f && out.has_eq11_q && out.rank[size_t(i)] == 0)
                                        ? std::min(0.92f, 0.15f + 0.85f * q_i)
                                        : q_i;
                W[size_t(i)] = W[size_t(p)] * eff_q;
            }
            if (i < 4) E4 += W[size_t(i)];
            if (i < 8) E8 += W[size_t(i)];
            E16 += W[size_t(i)];
        }
        const bool is_long_ctx = (new_pos > 2048u);
        const float eff_ratio = [](bool lc, bool is_m10) {
            const char* e = std::getenv("G2E_Q4E_DF2_RATIO_16_8");
            if (e && *e) return float(std::atof(e));
            if (is_m10) return lc ? 1.28f : 1.32f;
            return lc ? 1.30f : 1.40f;
        }(is_long_ctx, mode == 10 || mode == 11);
        if (mode == 10 || mode == 11) {
            uint32_t pick = 16u;
            if (mode == 11) {
                const float r84 = []() {
                    const char* e = std::getenv("G2E_Q4E_DF2_RATIO_8_4");
                    return (e && *e) ? float(std::atof(e)) : 1.18f;
                }();
                const float t4 = E4;
                const float t8 = E8 / r84;
                const float t16 = E16 / (r84 * eff_ratio);
                if (t4 >= t8 && t4 >= t16) pick = 4u;
                else if (t8 >= t16) pick = 8u;
                else pick = 16u;
            } else if (E16 < eff_ratio * E8) {
                pick = 8u;
            }
            if (pick < 16u) {
                out.count = pick;
                bool any_br = false;
                for (uint32_t i = 1; i < pick; ++i) {
                    if (out.par[i] != int32_t(i) - 1) { any_br = true; break; }
                }
                out.is_tree = any_br;
            }
            return;
        }
        std::array<int32_t, 7> trunk_d1{};
        int cur = 0, reached = 0;
        for (int d = 0; d < 7; ++d) {
            int nxt = -1;
            for (int n = 1; n < 16; ++n) {
                if (out.par[size_t(n)] == cur && out.rank[size_t(n)] == 0) { nxt = n; break; }
            }
            if (nxt < 0) break;
            trunk_d1[size_t(d)] = out.tokens[size_t(nxt)];
            cur = nxt;
            reached = d + 1;
        }
        const float cum_p7 = (reached == 7) ? W[size_t(cur)] : 0.0f;
        const float eff_p7 = [](bool lc) {
            const char* e = std::getenv("G2E_Q4E_DF2_ADAPT_P7");
            if (e && *e) return float(std::atof(e));
            return lc ? 0.55f : 0.70f;
        }(is_long_ctx);
        if (has_b16_ && reached == 7 && cum_p7 >= eff_p7) {
            const float tree_temp = []() {
                const char* e = std::getenv("G2E_Q4E_DF2_TREE_TEMP");
                return (e && *e) ? std::max(0.1f, float(std::atof(e))) : 1.0f;
            }();
            const float br_dec = []() {
                const char* e = std::getenv("G2E_Q4E_DF2_BR_DEC");
                return (e && *e) ? float(std::atof(e)) : 0.85f;
            }();
            const float m_top_cfg = []() {
                const char* e = std::getenv("G2E_Q4E_DF2_M_TOP");
                return (e && *e) ? float(std::clamp(std::atoi(e), 1, 4)) : 4.0f;
            }();
            const bool is_sample = (temp > 1e-6f);
            const bool use_eq11_sample = is_sample && !tree_1hot_f;
            const float tcfg[4] = {is_sample ? (1.0f / temp) : (1.0f / tree_temp), br_dec, use_eq11_sample ? 1.0f : 0.0f, m_top_cfg};
            std::array<int32_t, 16> b2{};
            b2[0] = next_anchor;
            for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = trunk_d1[i];
            for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
            run_tree_pass(16, 8, 8, 7, 15, true, false, b2.data(), next_anchor, new_pos, tcfg, rand_u_64, nullptr, &out, 16u);
        } else if (E16 < eff_ratio * E8) {
            out.count = 8u;
            bool any_br8 = false;
            for (uint32_t i = 1; i < 8; ++i) {
                if (out.par[i] != int32_t(i) - 1) { any_br8 = true; break; }
            }
            out.is_tree = any_br8;
        }
    }
}

void Qwen4ExpDFlash2::run_draft_pass(uint32_t B, uint32_t S_draft, uint32_t row_off,
                                     const int32_t* blk_ids, int32_t sel_anchor, uint32_t pos0,
                                     int32_t* cand_ids_out, float* edge_sc_out, int32_t* draft_toks_out) {
    uint32_t eff_pos0 = pos0;
    uint32_t valid_ctx = std::min(slots_[active_slot_].ctx_pos, cfg_.sliding_window);
    if (vc_enabled_ && slots_[active_slot_].ctx_pos > 0u) {
        eff_pos0 = vc_prepare_ring();
        valid_ctx = std::min(slots_[active_slot_].ctx_pos, 2048u);
    }
    const uint32_t S_ctx = ctx_bucket(valid_ctx);

    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffCtxLen) = int32_t(valid_ctx);
    std::memcpy(ctrl_host_.data() + kOffBlkIds, blk_ids, size_t(B) * 4);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffAnchor) = sel_anchor;
    fill_rope_128(eff_pos0, B, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsBlk));

    // Upload ctx_len .. cs_blk[0..B-1] in ONE contiguous PDMA
    rt_.pdma_h2d_sync(ctrl_host_.data() + kOffCtxLen, ctrl_dev_.address() + kOffCtxLen,
                      (kOffCsBlk + uint64_t(B) * 1024ull) - kOffCtxLen);

    std::vector<DirectPlan*> chain;
    chain.reserve(cfg_.layers + 2);
    chain.push_back(&get_draft_embed_plan(B));
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        chain.push_back(&get_draft_layer_plan(active_slot_, L, S_ctx, B));
    }
    chain.push_back(&get_draft_head_plan(B, S_draft, row_off));
    rt_.flush_patches(chain);
    rt_.run_chain(chain);

    // Download cand_ids, edge_scores, draft_tokens in ONE contiguous PDMA (1280 B)
    rt_.pdma_d2h_sync(ctrl_dev_.address() + kOffOutStart, ctrl_host_.data() + kOffOutStart, 1280u);
    if (cand_ids_out)   std::memcpy(cand_ids_out,   ctrl_host_.data() + kOffCandIds,   size_t(S_draft) * 16 * 4);
    if (edge_sc_out)    std::memcpy(edge_sc_out,    ctrl_host_.data() + kOffEdgeSc,    size_t(S_draft) * 16 * 4);
    if (draft_toks_out) std::memcpy(draft_toks_out, ctrl_host_.data() + kOffDraftToks, size_t(S_draft) * 4);
}

void Qwen4ExpDFlash2::run_tree_pass(uint32_t B, uint32_t S_draft, uint32_t row_off,
                                    uint32_t depth_off, uint32_t s_tot,
                                    bool run_tree, bool also_select,
                                    const int32_t* blk_ids, int32_t sel_anchor, uint32_t pos0,
                                    const float tree_cfg[4], const float* rand_u_64,
                                    int32_t* draft_toks_out, Draft16Output* tree_out, uint32_t n_nodes) {
    uint32_t eff_pos0 = pos0;
    uint32_t valid_ctx = std::min(slots_[active_slot_].ctx_pos, cfg_.sliding_window);
    if (vc_enabled_ && slots_[active_slot_].ctx_pos > 0u) {
        eff_pos0 = vc_prepare_ring();
        valid_ctx = std::min(slots_[active_slot_].ctx_pos, 2048u);
    }
    const uint32_t S_ctx = ctx_bucket(valid_ctx);

    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffCtxLen) = int32_t(valid_ctx);
    std::memcpy(ctrl_host_.data() + kOffBlkIds, blk_ids, size_t(B) * 4);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffAnchor) = sel_anchor;
    fill_rope_128(eff_pos0, B, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsBlk));

    const uint32_t main_bytes = uint32_t((kOffCsBlk + uint64_t(B) * 1024ull) - kOffCtxLen);
    if (run_tree && tree_cfg) {
        std::memcpy(ctrl_host_.data() + kOffTreeCfg, tree_cfg, 16);
        auto* ru = reinterpret_cast<float*>(ctrl_host_.data() + kOffRandU);
        if (rand_u_64) {
            std::memcpy(ru, rand_u_64, 64 * sizeof(float));
        } else if (tree_cfg[2] > 0.5f) {
            uint64_t x = rng_state_;
            for (int i = 0; i < 64; ++i) {
                x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                const uint64_t r = x * 2685821657736338717ull;
                ru[i] = float((r >> 40) * (1.0 / 16777216.0));
            }
            rng_state_ = x;
        } else {
            std::memset(ru, 0, 64 * sizeof(float));
        }
        const DirectRuntime::PdmaH2D xfers[] = {
            {ctrl_host_.data() + kOffCtxLen,  ctrl_dev_.address() + kOffCtxLen,  main_bytes},
            {ctrl_host_.data() + kOffTreeCfg, ctrl_dev_.address() + kOffTreeCfg, 512u},
        };
        rt_.pdma_h2d_scatter_sync(xfers);
    } else {
        rt_.pdma_h2d_sync(ctrl_host_.data() + kOffCtxLen, ctrl_dev_.address() + kOffCtxLen, main_bytes);
    }

    std::vector<DirectPlan*> chain;
    chain.reserve(cfg_.layers + 2);
    chain.push_back(&get_draft_embed_plan(B));
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        chain.push_back(&get_draft_layer_plan(active_slot_, L, S_ctx, B));
    }
    chain.push_back(&get_draft_tree_head_plan(B, S_draft, row_off, depth_off, s_tot, run_tree, also_select, n_nodes));
    rt_.flush_patches(chain);
    rt_.run_chain(chain);

    if (also_select && draft_toks_out) {
        rt_.pdma_d2h_sync(ctrl_dev_.address() + kOffDraftToks, ctrl_host_.data() + kOffDraftToks, 64u);
        std::memcpy(draft_toks_out, ctrl_host_.data() + kOffDraftToks, size_t(S_draft) * 4);
    }
    if (run_tree && tree_out) {
        const uint32_t d2h_bytes = 256u + 1024u + s_tot * 16u * 4u;
        rt_.pdma_d2h_sync(ctrl_dev_.address() + kOffTreeOutStart, ctrl_host_.data() + kOffTreeOutStart, d2h_bytes);
        const auto* meta = reinterpret_cast<const int32_t*>(ctrl_host_.data() + kOffTreeMeta);
        bool any_branch = false;
        for (uint32_t i = 0; i < n_nodes; ++i) {
            tree_out->tokens[i] = meta[i];
            tree_out->par[i]    = meta[16u + i];
            tree_out->depth[i]  = uint32_t(meta[32u + i]);
            tree_out->rank[i]   = meta[48u + i];
            if (i > 0 && meta[16u + i] != int32_t(i) - 1) any_branch = true;
        }
        std::memcpy(tree_out->node_q.data(), ctrl_host_.data() + kOffTreeQ, size_t(n_nodes) * 16u * sizeof(float));
        std::memcpy(tree_out->cands.data(),  ctrl_host_.data() + kOffTreeCands, size_t(s_tot) * 16u * sizeof(int32_t));
        const bool tree_1hot_rt = (std::getenv("G2E_Q4E_DF2_TREE_1HOT") && std::string(std::getenv("G2E_Q4E_DF2_TREE_1HOT")) == "1");
        tree_out->s_max      = s_tot;
        tree_out->has_eq11_q = !tree_1hot_rt;
        tree_out->count      = n_nodes;
        tree_out->is_tree    = any_branch;
    }
}

void Qwen4ExpDFlash2::draft(int32_t anchor_id, uint32_t pos, DraftOutput& out) {
    const auto t0 = std::chrono::steady_clock::now();
    std::array<int32_t, 8> bids{};
    bids[0] = anchor_id;
    for (uint32_t b = 1; b < cfg_.block_size; ++b) bids[b] = cfg_.mask_token_id;
    run_draft_pass(cfg_.block_size, cfg_.block_size - 1, 1, bids.data(), anchor_id, pos,
                   out.cand_ids.data(), out.edge_scores.data(), out.draft_tokens.data());
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4ExpDFlash2::draft16(int32_t anchor_id, uint32_t pos, bool allow_tree, Draft16Output& out,
                              float temp, const float* rand_u_64) {
    const auto t0 = std::chrono::steady_clock::now();
    out = Draft16Output{};
    out.tokens[0] = anchor_id;
    out.par[0] = -1;
    out.depth[0] = 0;

    const int mode = [this]() {
        const char* e = std::getenv("G2E_Q4E_DRAFT16_MODE");
        if (!e || !*e) e = std::getenv("G2E_Q4E_DF2_TREE16_MODE");
        if (e && *e) return std::atoi(e);
        if (has_tree16_) return 7;  // 1-pass N=8 0Tr-FGCB-Tree (wins +9%..+39% over V16 across all contexts & sampling!)
        return 2;
    }();
    const float tree_temp = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_TREE_TEMP");
        return (e && *e) ? std::max(0.1f, float(std::atof(e))) : 1.0f;
    }();
    const float br_dec = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_BR_DEC");
        return (e && *e) ? float(std::atof(e)) : 0.85f;  // Recommended N=16 0Tr-FGCB-Tree sweet spot
    }();
    const float m_top_cfg = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_M_TOP");
        return (e && *e) ? float(std::clamp(std::atoi(e), 1, 4)) : 4.0f;
    }();
    const float adapt_p7 = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_ADAPT_P7");
        return (e && *e) ? float(std::atof(e)) : 0.15f;
    }();
    const float fork_ratio = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_FORK_RATIO");
        return (e && *e) ? float(std::atof(e)) : 1.5f;
    }();
    const float adapt_min_p = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_ADAPT_MIN_P");
        return (e && *e) ? float(std::atof(e)) : 0.0f;
    }();
    const float ratio_16_8 = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_RATIO_16_8");
        return (e && *e) ? float(std::atof(e)) : 1.24f;
    }();

    // Modes 3 / 4 / 5 / 6 / 7 / 8: Zero-Training Path-Conditioned Adaptive 0Tr-FGCB-Tree (greedy & Eq.11 lossless T>0!)
    if (allow_tree && has_tree16_ && mode >= 3) {
        const bool tree_1hot_d16 = (std::getenv("G2E_Q4E_DF2_TREE_1HOT") && std::string(std::getenv("G2E_Q4E_DF2_TREE_1HOT")) == "1");
        const bool is_sample = (temp > 1e-6f);
        const bool use_eq11_sample = is_sample && !tree_1hot_d16;
        const float eff_inv_t = is_sample ? (1.0f / temp) : (1.0f / tree_temp);
        const float tcfg[4] = {eff_inv_t, br_dec, use_eq11_sample ? 1.0f : 0.0f, m_top_cfg};

        std::array<int32_t, 8> b1{};
        b1[0] = anchor_id;
        for (uint32_t i = 1; i < 8; ++i) b1[i] = cfg_.mask_token_id;

        if (mode == 10 || mode == 11) {
            // Mode 10 (V8/V16) & Mode 11 (V4/V8/V16): Zero-Overhead Pass-1 Dynamic Gate (NO slow Pass-2!)
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 16u);
            std::array<float, 16> W{};
            W[0] = 1.0f;
            float E4 = 1.0f, E8 = 1.0f, E16 = 1.0f;
            for (int i = 1; i < 16; ++i) {
                const int p = out.par[size_t(i)];
                const int d = int(out.depth[size_t(i)]);
                float q_i = 0.0f;
                if (p >= 0 && p < i && d >= 1 && d <= 7) {
                    const int32_t tok = out.tokens[size_t(i)];
                    for (int k = 0; k < 16; ++k) {
                        if (out.cands[size_t(d - 1) * 16 + size_t(k)] == tok) {
                            q_i = out.node_q[size_t(p) * 16 + size_t(k)];
                            break;
                        }
                    }
                    const float eff_q = (temp > 1e-6f && out.has_eq11_q && out.rank[size_t(i)] == 0)
                                            ? std::min(0.92f, 0.15f + 0.85f * q_i)
                                            : q_i;
                    W[size_t(i)] = W[size_t(p)] * eff_q;
                }
                if (i < 4) E4 += W[size_t(i)];
                if (i < 8) E8 += W[size_t(i)];
                E16 += W[size_t(i)];
            }
            const float eff_ratio = [](bool lc, float base) {
                const char* e = std::getenv("G2E_Q4E_DF2_RATIO_16_8");
                if (e && *e) return base;
                return lc ? 1.28f : 1.32f;
            }(pos > 2048u, ratio_16_8);
            uint32_t pick = 16u;
            if (mode == 11) {
                const float r84 = []() {
                    const char* e = std::getenv("G2E_Q4E_DF2_RATIO_8_4");
                    return (e && *e) ? float(std::atof(e)) : 1.18f;
                }();
                const float t4 = E4;
                const float t8 = E8 / r84;
                const float t16 = E16 / (r84 * eff_ratio);
                if (t4 >= t8 && t4 >= t16) pick = 4u;
                else if (t8 >= t16) pick = 8u;
                else pick = 16u;
            } else if (E16 < eff_ratio * E8) {
                pick = 8u;
            }
            if (pick < 16u) {
                out.count = pick;
                bool any_br = false;
                for (uint32_t i = 1; i < pick; ++i) {
                    if (out.par[i] != int32_t(i) - 1) { any_br = true; break; }
                }
                out.is_tree = any_br;
            }
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 9) {
            // Mode 9: Context-Aware Pure 1-Pass 0Tr-FGCB-Tree (ZERO wasted Pass-2 drafts!):
            //   - Short context (pos <= 2048): N=8 (V8-0Tr -> fastest Verify8, max single-stream TPS!)
            //   - Long context  (pos >  2048): N=16 (V16-0Tr1 -> amortizes O(1) sparse QSA across 16 nodes!)
            const uint32_t n_use = (pos > 2048u) ? 16u : 8u;
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, n_use);
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 8) {
            // Mode 8: 3-Way Expected-Throughput Adaptive 0Tr-FGCB-Tree (V8-0Tr / V16-0Tr1 / V16-Depth15)!
            // Runs ONE ~1.52 ms Pass 1 building N=16 nodes (nodes 0..7 are 100% identical to N=8 tree!).
            // Computes exact node arrival probabilities W[0..15] from out.node_q, expected yields E8 and E16,
            // and depth-7 trunk probability cum_p7:
            //   1) If has_b16_ && reached == 7 && cum_p7 >= adapt_p7 -> Pass 2 (B=16, Depth-15, N=16) -> Verify16!
            //   2) Else if E16 >= ratio_16_8 * E8                    -> Keep N=16 (0 extra draft pass) -> Verify16!
            //   3) Else                                              -> Truncate N=8 (0 extra draft pass) -> Verify8!
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 16u);
            std::array<float, 16> W{};
            W[0] = 1.0f;
            float E8 = 1.0f, E16 = 1.0f;
            for (int i = 1; i < 16; ++i) {
                const int p = out.par[size_t(i)];
                const int d = int(out.depth[size_t(i)]);
                float q_i = 0.0f;
                if (p >= 0 && p < i && d >= 1 && d <= 7) {
                    const int32_t tok = out.tokens[size_t(i)];
                    for (int k = 0; k < 16; ++k) {
                        if (out.cands[size_t(d - 1) * 16 + size_t(k)] == tok) {
                            q_i = out.node_q[size_t(p) * 16 + size_t(k)];
                            break;
                        }
                    }
                    const float eff_q = (temp > 1e-6f && out.has_eq11_q && out.rank[size_t(i)] == 0)
                                            ? std::min(0.92f, 0.15f + 0.85f * q_i)
                                            : q_i;
                    W[size_t(i)] = W[size_t(p)] * eff_q;
                }
                if (i < 8) E8 += W[size_t(i)];
                E16 += W[size_t(i)];
            }
            std::array<int32_t, 7> trunk_d1{};
            int cur = 0, reached = 0;
            for (int d = 0; d < 7; ++d) {
                int nxt = -1;
                for (int n = 1; n < 16; ++n) {
                    if (out.par[size_t(n)] == cur && out.rank[size_t(n)] == 0) { nxt = n; break; }
                }
                if (nxt < 0) break;
                trunk_d1[size_t(d)] = out.tokens[size_t(nxt)];
                cur = nxt;
                reached = d + 1;
            }
            const float cum_p7 = (reached == 7) ? W[size_t(cur)] : 0.0f;
            const bool is_long_ctx = (pos > 2048u);
            const float eff_p7 = [] (bool lc, float base) {
                const char* e = std::getenv("G2E_Q4E_DF2_ADAPT_P7");
                if (e && *e) return base;
                return lc ? 0.55f : 0.70f;
            }(is_long_ctx, adapt_p7);
            const float eff_ratio = [] (bool lc, float base) {
                const char* e = std::getenv("G2E_Q4E_DF2_RATIO_16_8");
                if (e && *e) return base;
                return lc ? 1.30f : 1.40f;
            }(is_long_ctx, ratio_16_8);
            if (has_b16_ && reached == 7 && cum_p7 >= eff_p7) {
                std::array<int32_t, 16> b2{};
                b2[0] = anchor_id;
                for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = trunk_d1[i];
                for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
                run_tree_pass(16, 8, 8, 7, 15, true, false, b2.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 16u);
            } else if (E16 < eff_ratio * E8) {
                out.count = 8u;
                bool any_br8 = false;
                for (uint32_t i = 1; i < 8; ++i) {
                    if (out.par[i] != int32_t(i) - 1) { any_br8 = true; break; }
                }
                out.is_tree = any_br8;
            }
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 12) {
            // Mode 12: Pure 1-Pass N=6 0Tr-FGCB-Tree (~1.52 ms draft + fast Verify6!)
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 6u);
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 7) {
            // Mode 7: Pure 1-Pass N=8 0Tr-FGCB-Tree (~1.52 ms draft + fast Verify8!)
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 8u);
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 6) {
            // Mode 6: Adaptive V8-0Tr (N=8) / V16-Depth15 (N=16)!
            // Pass 1 builds N=8 0Tr-FGCB-Tree (~1.52 ms); escalates to Pass 2 (B=16, Depth-15, N=16)
            // ONLY when trunk reaches depth 7 with cum_p >= adapt_p7!
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 8u);
            std::array<int32_t, 7> trunk_d1{};
            int cur = 0;
            float cum_p = 1.0f;
            int reached = 0;
            for (int d = 0; d < 7; ++d) {
                int nxt = -1;
                for (int n = 1; n < 8; ++n) {
                    if (out.par[size_t(n)] == cur && out.rank[size_t(n)] == 0) { nxt = n; break; }
                }
                if (nxt < 0) break;
                const int32_t tok = out.tokens[size_t(nxt)];
                trunk_d1[size_t(d)] = tok;
                float q_tok = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    if (out.cands[size_t(d) * 16 + size_t(k)] == tok) {
                        q_tok = out.node_q[size_t(cur) * 16 + size_t(k)];
                        break;
                    }
                }
                cum_p *= q_tok;
                cur = nxt;
                reached = d + 1;
            }
            if (has_b16_ && reached == 7 && cum_p >= adapt_p7) {
                std::array<int32_t, 16> b2{};
                b2[0] = anchor_id;
                for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = trunk_d1[i];
                for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
                run_tree_pass(16, 8, 8, 7, 15, true, false, b2.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out, 16u);
            }
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 3 || !has_b16_) {
            // Mode 3: Exact 1-Pass 0Tr-FGCB-Tree (S_MAX=7, ZERO extra backbone pass, ~1.55 ms!)
            run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out);
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        if (mode == 4) {
            // Mode 4: 2-Pass Depth-15 0Tr-FGCB-Tree (Pass 1 B=8 fuse_succ + select -> Pass 2 B=16 fuse_succ + tree16)
            std::array<int32_t, 7> d1{};
            run_tree_pass(8, 7, 1, 0, 15, false, true, b1.data(), anchor_id, pos, nullptr, nullptr, d1.data(), nullptr);
            std::array<int32_t, 16> b2{};
            b2[0] = anchor_id;
            for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = d1[i];
            for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
            run_tree_pass(16, 8, 8, 7, 15, true, false, b2.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out);
            out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        // Mode 5: Adaptive 1-Pass / 2-Pass 0Tr-FGCB-Tree!
        // Pass 1 builds the 1-pass S_MAX=7 tree directly; only pays Pass 2 (B=16) if trunk reaches depth 7 with cum_p >= adapt_p7!
        run_tree_pass(8, 7, 1, 0, 7, true, false, b1.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out);
        std::array<int32_t, 7> trunk_d1{};
        int cur = 0;
        float cum_p = 1.0f;
        int reached = 0;
        for (int d = 0; d < 7; ++d) {
            int nxt = -1;
            for (int n = 1; n < 16; ++n) {
                if (out.par[size_t(n)] == cur && out.rank[size_t(n)] == 0) { nxt = n; break; }
            }
            if (nxt < 0) break;
            const int32_t tok = out.tokens[size_t(nxt)];
            trunk_d1[size_t(d)] = tok;
            float q_tok = 0.0f;
            for (int k = 0; k < 16; ++k) {
                if (out.cands[size_t(d) * 16 + size_t(k)] == tok) {
                    q_tok = out.node_q[size_t(cur) * 16 + size_t(k)];
                    break;
                }
            }
            cum_p *= q_tok;
            cur = nxt;
            reached = d + 1;
        }
        if (reached == 7 && cum_p >= adapt_p7) {
            std::array<int32_t, 16> b2{};
            b2[0] = anchor_id;
            for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = trunk_d1[i];
            for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
            run_tree_pass(16, 8, 8, 7, 15, true, false, b2.data(), anchor_id, pos, tcfg, rand_u_64, nullptr, &out);
        }
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Pass 1: standard B=8 draft from anchor -> d1[0..6] + top-16 candidates & edge scores
    std::array<int32_t, 8> b1{};
    b1[0] = anchor_id;
    for (uint32_t i = 1; i < 8; ++i) b1[i] = cfg_.mask_token_id;
    std::array<int32_t, 7 * 16> c1{};
    std::array<float,   7 * 16> s1{};
    std::array<int32_t, 7> d1{};
    run_draft_pass(8, 7, 1, b1.data(), anchor_id, pos, c1.data(), s1.data(), d1.data());

    auto extract_top4 = [&](const int32_t* cid, const float* esc, int32_t main_tok,
                            std::array<int32_t, 4>& tok4, std::array<float, 4>& p4) {
        std::array<int, 16> ord{};
        for (int i = 0; i < 16; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            return esc[a] > esc[b] || (esc[a] == esc[b] && cid[a] < cid[b]);
        });
        const float mx = esc[ord[0]];
        float sum = 0.0f;
        float ex[16];
        for (int i = 0; i < 16; ++i) {
            ex[i] = std::exp((esc[ord[i]] - mx) / tree_temp);
            sum += ex[i];
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        // Place main_tok at slot 0 with its exact probability
        tok4[0] = main_tok;
        p4[0] = ex[0] * inv;
        for (int i = 0; i < 16; ++i) {
            if (cid[ord[i]] == main_tok) { p4[0] = ex[i] * inv; break; }
        }
        int n = 1;
        for (int i = 0; i < 16 && n < 4; ++i) {
            const int32_t tid = cid[ord[i]];
            bool dup = false;
            for (int k = 0; k < n; ++k) if (tok4[k] == tid) dup = true;
            if (dup) continue;
            tok4[n] = tid;
            p4[n] = ex[i] * inv;
            ++n;
        }
        while (n < 4) { tok4[n] = main_tok; p4[n] = 0.0f; ++n; }
    };

    // Mode 0 (or fallback when B=16 templates unavailable): chained B=8 + B=8
    if (mode == 0 || !has_b16_) {
        std::array<int32_t, 8> b2{};
        b2[0] = d1[6];
        for (uint32_t i = 1; i < 8; ++i) b2[i] = cfg_.mask_token_id;
        std::array<int32_t, 7> d2{};
        run_draft_pass(8, 7, 1, b2.data(), d1[6], pos + 7, nullptr, nullptr, d2.data());
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[1 + i] = d1[i];
            out.par[1 + i] = int32_t(i);
            out.depth[1 + i] = 1 + i;
        }
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[8 + i] = d2[i];
            out.par[8 + i] = int32_t(7 + i);
            out.depth[8 + i] = 8 + i;
        }
        if (allow_tree) {
            float best_g = -1.0f;
            int best_s = 0;
            int32_t best_alt = d1[0];
            float cp = 1.0f;
            for (int s = 0; s < 7; ++s) {
                std::array<int32_t, 4> t4{}; std::array<float, 4> p4{};
                extract_top4(c1.data() + s * 16, s1.data() + s * 16, d1[s], t4, p4);
                const float g = cp * p4[1];
                if (g > best_g) { best_g = g; best_s = s; best_alt = t4[1]; }
                cp *= p4[0];
            }
            out.tokens[15] = best_alt;
            out.par[15] = best_s;
            out.depth[15] = uint32_t(best_s + 1);
            out.is_tree = true;
        } else {
            out.tokens[15] = d2[6];
            out.par[15] = 14;
            out.depth[15] = 15;
            out.is_tree = false;
        }
        out.count = 16;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Mode 1 (or Mode 2 when !allow_tree, e.g. sparse QSA >2048): Contextualized B=16 Pass 2 pure depth-16 linear chain!
    if (mode == 1 || !allow_tree) {
        std::array<int32_t, 16> b2{};
        b2[0] = anchor_id;
        for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = d1[i];
        for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
        std::array<int32_t, 8> d2{};
        run_draft_pass(16, 8, 8, b2.data(), d1[6], pos, nullptr, nullptr, d2.data());
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[1 + i] = d1[i]; out.par[1 + i] = int32_t(i); out.depth[1 + i] = 1 + i;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            out.tokens[8 + i] = d2[i]; out.par[8 + i] = int32_t(7 + i); out.depth[8 + i] = 8 + i;
        }
        out.count = 16;
        out.is_tree = false;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Mode 2: Probability-Guided Hybrid 16-Node Tree (+ optional adaptive B=8 early exit & early fork!)
    std::array<std::array<int32_t, 4>, 15> top_tok{};
    std::array<std::array<float,   4>, 15> top_p{};
    std::array<float, 8> cum_p{};
    cum_p[0] = 1.0f;
    for (int s = 0; s < 7; ++s) {
        extract_top4(c1.data() + s * 16, s1.data() + s * 16, d1[s], top_tok[s], top_p[s]);
        cum_p[s + 1] = cum_p[s] * top_p[s][0];
    }

    // Optional adaptive Verify8 fallback when Pass 1 confidence collapses early
    if (adapt_min_p > 0.0f && cum_p[3] < adapt_min_p) {
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[1 + i] = d1[i]; out.par[1 + i] = int32_t(i); out.depth[1 + i] = 1 + i;
        }
        out.count = 8;
        out.is_tree = false;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Check if an early fork branch (fk in 0..4) beats extending depth 8..15
    int best_fk = 0;
    float best_fork_gain = -1.0f;
    for (int fk = 0; fk <= 4; ++fk) {
        const float g = cum_p[fk] * top_p[fk][1];
        if (g > best_fork_gain) { best_fork_gain = g; best_fk = fk; }
    }
    if (fork_ratio > 0.0f && best_fork_gain > fork_ratio * cum_p[7]) {
        const int32_t alt_root = top_tok[best_fk][1];
        std::array<int32_t, 8> bf{};
        bf[0] = alt_root;
        for (uint32_t i = 1; i < 8; ++i) bf[i] = cfg_.mask_token_id;
        std::array<int32_t, 7> df{};
        run_draft_pass(8, 7, 1, bf.data(), alt_root, pos + uint32_t(best_fk) + 1u, nullptr, nullptr, df.data());
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[1 + i] = d1[i]; out.par[1 + i] = int32_t(i); out.depth[1 + i] = 1 + i;
        }
        out.tokens[8] = alt_root;
        out.par[8] = best_fk;
        out.depth[8] = uint32_t(best_fk + 1);
        for (uint32_t i = 0; i < 7; ++i) {
            out.tokens[9 + i] = df[i];
            out.par[9 + i] = int32_t(8 + i);
            out.depth[9 + i] = uint32_t(best_fk + 2 + i);
        }
        out.count = 16;
        out.is_tree = true;
        out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return;
    }

    // Sub-case 2A: Contextualized B=16 Pass 2 on [anchor, d1[0..6], MASK*8] -> optimal greedy probability-best 16-node tree!
    std::array<int32_t, 16> b2{};
    b2[0] = anchor_id;
    for (uint32_t i = 0; i < 7; ++i) b2[1 + i] = d1[i];
    for (uint32_t i = 8; i < 16; ++i) b2[i] = cfg_.mask_token_id;
    std::array<int32_t, 8 * 16> c2{};
    std::array<float,   8 * 16> s2{};
    std::array<int32_t, 8> d2{};
    run_draft_pass(16, 8, 8, b2.data(), d1[6], pos, c2.data(), s2.data(), d2.data());
    for (int s = 0; s < 8; ++s) {
        extract_top4(c2.data() + s * 16, s2.data() + s * 16, d2[s], top_tok[7 + s], top_p[7 + s]);
    }

    struct Cand { float prob; int32_t tok; int32_t par; int32_t step; bool is_main; };
    std::vector<Cand> pool;
    pool.reserve(64);
    auto push_step = [&](int32_t par_node, float par_prob, int32_t step) {
        pool.push_back({par_prob * top_p[step][0], top_tok[step][0], par_node, step, true});
        for (int k = 1; k < 4; ++k) {
            if (top_p[step][k] > 1e-4f) {
                pool.push_back({par_prob * top_p[step][k], top_tok[step][k], par_node, step, false});
            }
        }
    };
    push_step(0, 1.0f, 0);

    bool any_branch = false;
    for (uint32_t n = 1; n < 16; ++n) {
        auto best = std::max_element(pool.begin(), pool.end(), [](const Cand& a, const Cand& b) {
            return a.prob < b.prob;
        });
        const Cand pick = *best;
        pool.erase(best);
        out.tokens[n] = pick.tok;
        out.par[n] = pick.par;
        out.depth[n] = out.depth[size_t(pick.par)] + 1u;
        if (pick.par != int32_t(n) - 1) any_branch = true;
        if (pick.is_main && pick.step + 1 < 15) {
            push_step(int32_t(n), pick.prob, pick.step + 1);
        }
    }
    out.count = 16;
    out.is_tree = any_branch;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4ExpDFlash2::draft_2x8(uint32_t slotA, int32_t anchorA, uint32_t posA,
                                uint32_t slotB, int32_t anchorB, uint32_t posB,
                                Draft16Output& outA, Draft16Output& outB,
                                float tempA, const float* randA,
                                float tempB, const float* randB) {
    if (!draft_2x8_ready()) {
        const uint32_t saved = active_slot_;
        select_slot(slotA); draft16(anchorA, posA, true, outA, tempA, randA);
        select_slot(slotB); draft16(anchorB, posB, true, outB, tempB, randB);
        select_slot(saved);
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    outA = Draft16Output{};
    outB = Draft16Output{};

    const uint32_t validA = std::min(slots_[slotA].ctx_pos, cfg_.sliding_window);
    const uint32_t validB = std::min(slots_[slotB].ctx_pos, cfg_.sliding_window);
    const uint32_t S_ctxA = ctx_bucket(validA);
    const uint32_t S_ctxB = ctx_bucket(validB);

    // Safe pre-chain eviction of stale (S_ctxA, S_ctxB) bucket plans (keeps <= 5 live plans!)
    if (draft_2x8_layer_plans_.size() >= 10) {
        for (auto eit = draft_2x8_layer_plans_.begin(); eit != draft_2x8_layer_plans_.end(); ) {
            if (std::get<1>(eit->first) != S_ctxA || std::get<2>(eit->first) != S_ctxB)
                eit = draft_2x8_layer_plans_.erase(eit);
            else ++eit;
        }
    }

    const float tree_temp = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_TREE_TEMP");
        return (e && *e) ? std::max(0.1f, float(std::atof(e))) : 1.0f;
    }();
    const float br_dec = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_BR_DEC");
        return (e && *e) ? float(std::atof(e)) : 0.80f;  // Optimal for N=8 V8-0Tr (strictly beats 0.85 across short & Long-4K)
    }();
    const float m_top_cfg = []() {
        const char* e = std::getenv("G2E_Q4E_DF2_M_TOP");
        return (e && *e) ? float(std::clamp(std::atoi(e), 1, 4)) : 4.0f;
    }();

    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffCtxLen)      = int32_t(validA);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffCtxLen + 64) = int32_t(validB);
    auto* bids = reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffBlkIds);
    bids[0] = anchorA;
    bids[8] = anchorB;
    for (uint32_t k = 1; k < 8; ++k) {
        bids[k]     = cfg_.mask_token_id;
        bids[8 + k] = cfg_.mask_token_id;
    }
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffAnchor)      = anchorA;
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffAnchor + 64) = anchorB;
    fill_rope_128(posA, 8, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsBlk));
    fill_rope_128(posB, 8, reinterpret_cast<float*>(ctrl_host_.data() + kOffCsBlk + 8ull * 1024ull));

    const bool tree_1hot_2x8 = (std::getenv("G2E_Q4E_DF2_TREE_1HOT") && std::string(std::getenv("G2E_Q4E_DF2_TREE_1HOT")) == "1");
    auto setup_cfg = [&](uint32_t h, float temp, const float* rand_u) {
        const bool is_s = (temp > 1e-6f);
        const bool use_eq11_s = is_s && !tree_1hot_2x8;
        const float tcfg[4] = {is_s ? (1.0f / temp) : (1.0f / tree_temp), br_dec, use_eq11_s ? 1.0f : 0.0f, m_top_cfg};
        std::memcpy(ctrl_host_.data() + kOffTreeCfg + uint64_t(h) * 64ull, tcfg, 16);
        auto* ru = reinterpret_cast<float*>(ctrl_host_.data() + kOffRandU + uint64_t(h) * 256ull);
        if (rand_u) {
            std::memcpy(ru, rand_u, 64 * sizeof(float));
        } else if (use_eq11_s) {
            uint64_t x = rng_state_;
            for (int i = 0; i < 64; ++i) {
                x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                const uint64_t r = x * 2685821657736338717ull;
                ru[i] = float((r >> 40) * (1.0 / 16777216.0));
            }
            rng_state_ = x;
        } else {
            std::memset(ru, 0, 64 * sizeof(float));
        }
    };
    setup_cfg(0, tempA, randA);
    setup_cfg(1, tempB, randB);

    const DirectRuntime::PdmaH2D xfers[] = {
        {ctrl_host_.data() + kOffCtxLen,  ctrl_dev_.address() + kOffCtxLen,  uint32_t((kOffCsBlk + 16ull * 1024ull) - kOffCtxLen)},
        {ctrl_host_.data() + kOffTreeCfg, ctrl_dev_.address() + kOffTreeCfg, 768u},
    };
    rt_.pdma_h2d_scatter_sync(xfers);

    std::vector<DirectPlan*> chain;
    chain.reserve(cfg_.layers + 2);
    chain.push_back(&get_draft_embed_plan(16));
    for (uint32_t L = 0; L < cfg_.layers; ++L) {
        chain.push_back(&get_draft_2x8_layer_plan(L, slotA, S_ctxA, slotB, S_ctxB));
    }
    chain.push_back(&get_draft_2x8_head_plan());
    rt_.flush_patches(chain);
    rt_.run_chain(chain);

    // Download BOTH slots' tree outputs in ONE contiguous PDMA (4608 B)!
    rt_.pdma_d2h_sync(ctrl_dev_.address() + kOffTreeOutStart, ctrl_host_.data() + kOffTreeOutStart, 4608u);
    auto unpack = [&](uint64_t off_meta, uint64_t off_q, uint64_t off_cands, Draft16Output& out) {
        const auto* meta = reinterpret_cast<const int32_t*>(ctrl_host_.data() + off_meta);
        bool any_br = false;
        for (int i = 0; i < 16; ++i) {
            out.tokens[size_t(i)] = meta[i];
            out.par[size_t(i)]    = meta[16 + i];
            out.depth[size_t(i)]  = uint32_t(meta[32 + i]);
            out.rank[size_t(i)]   = meta[48 + i];
            if (i > 0 && meta[16 + i] != i - 1) any_br = true;
        }
        std::memcpy(out.node_q.data(), ctrl_host_.data() + off_q, 16u * 16u * sizeof(float));
        std::memcpy(out.cands.data(),  ctrl_host_.data() + off_cands, 7u * 16u * sizeof(int32_t));
        out.s_max      = 7u;
        out.has_eq11_q = !tree_1hot_2x8;
        out.count      = 16u;
        out.is_tree    = any_br;
    };
    unpack(kOffTreeMeta,  kOffTreeQ,  kOffTreeCands,  outA);
    unpack(kOffTreeMetaB, kOffTreeQB, kOffTreeCandsB, outB);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    outA.ms = ms * 0.5;
    outB.ms = ms * 0.5;
}

std::vector<uint16_t> Qwen4ExpDFlash2::debug_download_hout() const {
    std::vector<uint16_t> buf(uint64_t(cfg_.block_size) * cfg_.hidden);
    rt_.pdma_d2h_sync(s_.xn, buf.data(), buf.size() * 2);
    return buf;
}

void Qwen4ExpDFlash2::profile_draft(int32_t anchor_id, uint32_t pos) {
    if (!ready_) return;
    DraftOutput tmp;
    draft(anchor_id, pos, tmp);
    const uint32_t valid_ctx = std::min(slots_[active_slot_].ctx_pos, cfg_.sliding_window);
    const uint32_t S_ctx = ctx_bucket(valid_ctx);
    auto bench = [&](const char* name, DirectPlan& p, int mult) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::fprintf(stderr, "[df2_prof] %-22s %7.1f us (x%d = %5.2f ms)\n", name, us, mult, us * mult * 1e-3);
    };
    bench("df2_embed", get_draft_embed_plan(), 1);
    bench("df2_layer0", get_draft_layer_plan(active_slot_, 0, S_ctx), int(cfg_.layers));
    bench("df2_head (full)", get_draft_head_plan(), 1);
    // Isolate head sub-ops (lmhead vs top16 vs select)
    const uint64_t arena = w_.arena().address();
    auto W = [&](const std::string& nm) { return arena + w_.at(nm).offset; };
    const uint64_t lm_addr = view_.weights->arena().address() + view_.weights->at("lm_head").offset;
    const uint32_t B = cfg_.block_size, H = cfg_.hidden, S_draft = B - 1;
    const uint64_t h_draft = s_.xn + uint64_t(H) * 2;
    {
        DirectPlan P(rt_);
        P.add_mme(mme_.at("df2_lmhead_7"), h_draft, lm_addr, logits_dev_.address(), 0, -1, 0, -1);
        P.prepare(); bench("  df2_lmhead_7 (MME)", P, 1);
    }
    {
        DirectPlan P(rt_);
        const DirectTpcTensor t[] = {
            dtt(logits_dev_.address(), DType::F32, {cfg_.vocab, S_draft}),
            dtt(s_.t16_val, DType::F32, {64, 3, S_draft}),
            dtt(s_.t16_idx, DType::I32, {64, 3, S_draft}),
            dtt(s_.t16_scr, DType::I32, {64, 3, S_draft}),
        };
        P.add_tpc_grid(isa_.at("q4e_df2_top16_part_gaudi2"), t, {}, {3 * S_draft, 1, 1, 1, 1}, 0, 21, -1, 0, -1);
        P.prepare(); bench("  df2_top16_part", P, 1);
    }
    {
        DirectPlan P(rt_);
        const DirectTpcTensor t[] = {
            dtt(s_.t16_val, DType::F32, {64, 3, S_draft}),
            dtt(s_.t16_idx, DType::I32, {64, 3, S_draft}),
            dtt(W("sel.pred"), DType::BF16, {cfg_.selector_rank, cfg_.vocab}),
            dtt(W("sel.succ"), DType::BF16, {cfg_.selector_rank, cfg_.vocab}),
            dtt(s_.h_proj, DType::BF16, {cfg_.selector_rank, S_draft}),
            dtt(ctrl_dev_.address() + kOffAnchor, DType::I32, {1}),
            dtt(ctrl_dev_.address() + kOffCandIds, DType::I32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffEdgeSc, DType::F32, {16, S_draft}),
            dtt(ctrl_dev_.address() + kOffDraftToks, DType::I32, {S_draft}),
            dtt(s_.t16_scr, DType::F32, {64, 3, S_draft}),
        };
        P.add_tpc_grid(isa_.at("q4e_df2_select_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1);
        P.prepare(); bench("  df2_select (1-TPC)", P, 1);
    }
    if (tree16_ready()) {
        bench("df2_tree_head (16)", get_draft_tree_head_plan(B, S_draft, 1, 0, S_draft, true, false, 16u), 1);
        if (fp8_ready_ && view_.fp8_ready && mme_.count("df2_lmhead_7_f8")) {
            DirectPlan P(rt_);
            P.add_mme(mme_.at("df2_lmhead_7_f8"), s_.xq_f8, view_.lm_head_f8_q, logits_dev_.address(), 0, -1, 0, -1);
            P.prepare(); bench("  df2_lmhead_7_f8", P, 1);
        }
        if (isa_.count("q4e_df2_top16_part_f8s_gaudi2")) {
            DirectPlan P(rt_);
            const DirectTpcTensor t[] = {
                dtt(logits_dev_.address(), DType::F32, {cfg_.vocab, S_draft}),
                dtt(view_.lm_head_f8_snat, DType::F32, {cfg_.vocab}),
                dtt(s_.xq_sc, DType::F32, {64, S_draft}),
                dtt(s_.t16_val, DType::F32, {64, 3, S_draft}),
                dtt(s_.t16_idx, DType::I32, {64, 3, S_draft}),
                dtt(s_.t16_scr, DType::I32, {64, 3, S_draft}),
            };
            P.add_tpc_grid(isa_.at("q4e_df2_top16_part_f8s_gaudi2"), t, {}, {3 * S_draft, 1, 1, 1, 1}, 0, 21, -1, 0, -1);
            P.prepare(); bench("  df2_top16_part_f8s", P, 1);
        }
        {
            DirectPlan P(rt_);
            const int32_t doff = 0;
            const DirectTpcTensor t[] = {
                dtt(s_.t16_val, DType::F32, {64, 3, S_draft}),
                dtt(s_.t16_idx, DType::I32, {64, 3, S_draft}),
                dtt(s_.h_proj, DType::BF16, {cfg_.selector_rank, S_draft}),
                dtt(W("sel.succ"), DType::BF16, {cfg_.selector_rank, cfg_.vocab}),
                dtt(s_.tree_cands, DType::I32, {64, S_draft}),
                dtt(s_.tree_unary, DType::F32, {64, S_draft}),
                dtt(s_.fused_succ, DType::BF16, {cfg_.selector_rank, 16u, S_draft}),
            };
            P.add_tpc_grid(isa_.at("q4e_df2_fuse_succ_gaudi2"), t, dsrf(doff), {S_draft, 1, 1, 1, 1}, 0, S_draft, -1, 0, -1);
            P.prepare(); bench("  df2_fuse_succ (7T)", P, 1);
        }
        {
            DirectPlan P(rt_);
            const DirectTpcTensor t[] = {
                dtt(s_.tree_cands, DType::I32, {64, S_draft}),
                dtt(s_.tree_unary, DType::F32, {64, S_draft}),
                dtt(s_.fused_succ, DType::BF16, {cfg_.selector_rank, 16u, S_draft}),
                dtt(W("sel.pred"), DType::BF16, {cfg_.selector_rank, cfg_.vocab}),
                dtt(ctrl_dev_.address() + kOffAnchor, DType::I32, {1}),
                dtt(ctrl_dev_.address() + kOffTreeCfg, DType::F32, {4}),
                dtt(ctrl_dev_.address() + kOffRandU, DType::F32, {64}),
                dtt(ctrl_dev_.address() + kOffTreeMeta, DType::I32, {64}),
                dtt(ctrl_dev_.address() + kOffTreeQ, DType::F32, {16, 16u}),
                dtt(ctrl_dev_.address() + kOffTreeCands, DType::I32, {16, S_draft}),
                dtt(s_.tree_scr, DType::F32, {64}),
            };
            P.add_tpc_grid(isa_.at("q4e_df2_tree16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1);
            P.prepare(); bench("  df2_tree16 (1-TPC)", P, 1);
        }
    }
}

}  // namespace g2e
