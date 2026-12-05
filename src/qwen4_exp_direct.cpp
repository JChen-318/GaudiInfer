// Direct MME + TPC + SRAM fast decode path (T = 1) for Qwen3.8-Flash-Next NVFP4 (Qwen4Exp).
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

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

std::string Lw(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor tt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> srf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

}  // namespace

Qwen4ExpDirect::Qwen4ExpDirect(Qwen4Exp& m) : m_(m) {
    if (const char* e = std::getenv("G2E_Q4E_DIRECT"); e && std::string(e) == "0") return;
    if (!std::getenv("SCAL_CFG_FILE_PATH") && !std::getenv("SCAL_CONFIG_FILE_PATH")) {
        std::fprintf(stderr, "[q4e_direct] disabled (SCAL_CONFIG_FILE_PATH not set; call DirectRuntime::ensure_scal_config())\n");
        return;
    }

    const char* dd = std::getenv("G2E_Q4E_MME_DIR");
    const std::string mme_dir = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4e";
    if (!std::filesystem::exists(mme_dir + "/d_hc_down")) {
        std::fprintf(stderr, "[q4e_direct] disabled (MME descriptors not found in %s)\n", mme_dir.c_str());
        return;
    }

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    static const char* kKernels[] = {
        "q4e_embed_hc_bf16_gaudi2",
        "q4e_hc_norm_bf16_gaudi2",
        "q4e_hc_silu_qtr_bf16_gaudi2",
        "q4e_hc_mix_bf16_gaudi2",
        "q4e_hc_inject_bf16_gaudi2",
        "q4e_ple_gate_bf16_gaudi2",
        "q4e_ple_conv_bf16_gaudi2",
        "q4e_gdn_conv_step_bf16_gaudi2",
        "q4e_gdn_ssm_sig_bf16_gaudi2",
        "attn_qkv_prep_bf16_gaudi2",
        "q4e_kv_commit_bf16_gaudi2",
        "q4e_qsa_idx_prep_bf16_gaudi2",
        "q4e_qsa_score_gaudi2",
        "q4e_qsa_topk512_gaudi2",
        "q4e_qsa_gather_kv_bf16_gaudi2",
        "q4e_qsa_sm_bf16_gaudi2",
        "q4e_qsa_gate_bf16_gaudi2",
        "q4e_route512_gaudi2",
        "q4e_sh_act_bf16_gaudi2",
        "q4e_moe_up_nvf4_gaudi2",
        "q4e_moe_dn_nvf4_gaudi2",
        "q4e_moe_combine_hc_bf16_gaudi2",
        "q4e_argmax_f32_gaudi2",
        "q4e_hc_down_silu_bf16_gaudi2",
        "q4e_hc_up_mix_bf16_gaudi2",
        "q4e_mlp_gsh_bf16_gaudi2",
        "q4e_hc_mean_bf16_gaudi2",
    };
    fast_t1_mask_ = 5u;  // default: q4e_hc_down_silu (1) + q4e_mlp_gsh (4), both 100% exact & faster than MME
    if (const char* ft = std::getenv("G2E_Q4E_FAST_T1"); ft && *ft) {
        fast_t1_mask_ = uint32_t(std::strtoul(ft, nullptr, 0));
    }
    for (const char* k : kKernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4e_direct] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    rt_ = std::make_unique<DirectRuntime>(m_.dev_);
    rt_->set_options({.spin_wait = true, .mme_diff = true, .pdma_patches = true});
    for (const char* k : kKernels) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    if (std::filesystem::exists(tpc_dir + "/q4e_img_scatter_bf16_gaudi2.o")) {
        isa_["q4e_img_scatter_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_img_scatter_bf16_gaudi2.o");
    }

    static const char* kMmeReq[] = {
        "d_hc_down", "d_hc_up", "d_hc_inj",
        "d_ple_key", "d_ple_val",
        "d_gdn_qkvz", "d_gdn_ba", "d_out_6144",
        "d_qsa_qkv_idx",
        "d_mlp_gsh", "d_mlp_shg", "d_mlp_shdn",
        "d_lmhead",
        "d_qk1_256", "d_pv1_256", "d_qk1_512", "d_pv1_512",
        "d_qk1_1024", "d_pv1_1024", "d_qk1_2048", "d_pv1_2048",
        "d_qk1_2176", "d_pv1_2176",
        "d_idx_1024", "d_idx_2048", "d_idx_4096", "d_idx_8192",
        "d_idx_16384", "d_idx_32768", "d_idx_65536",
    };
    for (const char* n : kMmeReq) {
        const std::string dir = mme_dir + "/" + n;
        if (!std::filesystem::exists(dir)) {
            std::fprintf(stderr, "[q4e_direct] disabled (missing MME template %s)\n", dir.c_str());
            rt_.reset();
            return;
        }
        mme_[n] = MmeTemplate::load_dir(dir);
    }

    // Allocate all activation scratch in on-chip SRAM (~6.0 MiB out of 48 MiB)
    const auto& c = m_.cfg_;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t F = c.moe_inter, J = c.topk, E = c.experts;
    const uint64_t SEL_S = 2176;
    const uint64_t MAX_NB = std::max<uint64_t>(1024, m_.max_ctx_ / c.indexer_compress);

    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = align256(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    s_.h0 = take(HC_H * 2);
    s_.h1 = take(HC_H * 2);
    s_.hn = take(HC_H * 2);
    s_.hc_d0 = take(R * 2);
    s_.hc_d1 = take(R * 2);
    s_.hc_u = take(HC_H * 2);
    s_.x_in = take(H * 2);
    s_.inj_raw = take(c.hc_count * 2);
    s_.ple_k = take(HC_H * 2);
    s_.ple_v = take(H * 2);
    s_.ple_kn = take(HC_H * 2);
    s_.ple_qn = take(HC_H * 2);
    s_.ple_gv = take(HC_H * 2);
    s_.ple_gvn = take(HC_H * 2);
    s_.gdn_qkvz = take((c.gdn_conv_channels() + c.lin_v_heads * c.lin_v_dim) * 2);
    s_.gdn_ba = take(2 * c.lin_v_heads * 2);
    s_.gdn_qkv_c = take(c.gdn_conv_channels() * 2);
    s_.attn_gated = take(NH * D * 2);
    s_.y_out = take(H * 2);
    s_.qsa_qkv_idx = take((NH * 2 * D + 2 * KV * D + (c.indexer_heads + 1) * c.indexer_dim) * 2);
    s_.qsa_q = take(NH * D * 2);
    s_.qsa_gate = take(NH * D * 2);
    s_.qsa_k_new = take(KV * D * 2);
    s_.qsa_v_new = take(KV * D * 2);
    s_.qsa_idx_q = take(c.indexer_heads * c.indexer_dim * 2);
    s_.qsa_topb = take(c.block_topk() * 4);
    s_.qsa_sel_k = take(KV * SEL_S * D * 2);
    s_.qsa_sel_v = take(KV * SEL_S * D * 2);
    s_.qsa_mask_tmp = take(SEL_S * 2);
    s_.qsa_sc = take(NH * SEL_S * 2);
    s_.qsa_probs = take(NH * SEL_S * 2);
    s_.qsa_pv = take(NH * D * 2);
    s_.mlp_gsh = take((E + 2 * F) * 2);
    s_.mlp_sh_gate = take(256);
    s_.mlp_sh_act = take(F * 2);
    s_.mlp_sh_dn = take(H * 2);
    s_.mlp_idx = take(256);
    s_.mlp_rw = take(256);
    s_.mlp_act = take(J * F * 2);
    s_.mlp_ys = take(J * H * 2);
    s_.xq_f8 = take(HC_H);  // 10 KiB F8 activation scratch (covers H=2560, 6144, HC_H=10240)
    s_.xq_sc = take(256);   // F32 [1, 1] row scale
    // Hard invariant: all fixed-size s_ buffers (including qsa_topb/sel_k/sel_v shared by Verify8/Verify16/b2x8)
    // MUST stay strictly below the 5.00 MiB v8_/v16_ SRAM base for ANY max_ctx (e.g. 256K)!
    // Variable-size T=1-only indexer score buffers (qsa_idx_sc/qsa_bsc) live AFTER 5 MiB (never touched by v8_/v16_).
    if (at > (5ull << 20)) {
        throw std::logic_error("q4e_direct: fixed SRAM scratch exceeded 5.00 MiB boundary");
    }
    s_.qsa_idx_sc = take(c.indexer_heads * MAX_NB * 4);
    s_.qsa_bsc = take(MAX_NB * 4);

    const bool use_sram = !(std::getenv("G2E_Q4E_DIRECT_SRAM") && std::string(std::getenv("G2E_Q4E_DIRECT_SRAM")) == "0");
    uint64_t base = 0;
    if (use_sram && at <= rt_->sram_usable()) {
        base = align256(rt_->sram_base());
        sram_scratch_ = true;
    } else {
        scratch_hbm_ = DeviceBuffer(m_.dev_, at);
        base = scratch_hbm_.address();
    }
    for (uint64_t* f : {
             &s_.h0, &s_.h1, &s_.hn, &s_.hc_d0, &s_.hc_d1, &s_.hc_u, &s_.x_in, &s_.inj_raw,
             &s_.ple_k, &s_.ple_v, &s_.ple_kn, &s_.ple_qn, &s_.ple_gv, &s_.ple_gvn,
             &s_.gdn_qkvz, &s_.gdn_ba, &s_.gdn_qkv_c, &s_.attn_gated, &s_.y_out,
             &s_.qsa_qkv_idx, &s_.qsa_q, &s_.qsa_gate, &s_.qsa_k_new, &s_.qsa_v_new,
             &s_.qsa_idx_q, &s_.qsa_idx_sc, &s_.qsa_bsc, &s_.qsa_topb,
             &s_.qsa_sel_k, &s_.qsa_sel_v, &s_.qsa_mask_tmp,
             &s_.qsa_sc, &s_.qsa_probs, &s_.qsa_pv,
             &s_.mlp_gsh, &s_.mlp_sh_gate, &s_.mlp_sh_act, &s_.mlp_sh_dn,
             &s_.mlp_idx, &s_.mlp_rw, &s_.mlp_act, &s_.mlp_ys,
             &s_.xq_f8, &s_.xq_sc}) {
        *f += base;
    }

    ctrl_dev_ = DeviceBuffer(m_.dev_, align256(kCtrlBytes));
    logits_dev_ = DeviceBuffer(m_.dev_, uint64_t(c.vocab) * 4);
    am_dev_ = DeviceBuffer(m_.dev_, 512);  // [0..95] am_val[24], [256..351] am_idx[24]
    ctrl_host_.assign(kCtrlBytes, 0);

    ready_ = true;
}

void Qwen4ExpDirect::finish_init() {
    if (!ready_) return;
    init_fp8_dense();
    init_v8();
    init_v16();
    init_pf();
    std::fprintf(stderr, "[q4e_direct] ready (scratch in %s, chain=%d, fp8_dense=%d, v8=%d, v16=%d, pf=%d, %zu MME templates, %zu TPC kernels)\n",
                 sram_scratch_ ? "SRAM" : "HBM", rt_->chain_enabled() ? 1 : 0,
                 fp8_dense_ready_ ? 1 : 0, v8_ready_ ? 1 : 0, v16_ready_ ? 1 : 0, pf_ready_ ? 1 : 0, mme_.size(), isa_.size());
}

const Qwen4ExpDirect::Fp8Weight* Qwen4ExpDirect::find_fp8_weight(const std::string& name) const {
    auto it = fp8_w_.find(name);
    return (it != fp8_w_.end()) ? &it->second : nullptr;
}

uint64_t Qwen4ExpDirect::fp8_q_addr(const std::string& name) const {
    return fp8_w_q_.address() + fp8_w_.at(name).q_off;
}

uint64_t Qwen4ExpDirect::fp8_snat_addr(const std::string& name) const {
    return fp8_w_snat_.address() + fp8_w_.at(name).snat_off;
}

uint64_t Qwen4ExpDirect::fp8_snat_bf16_addr(const std::string& name) const {
    return fp8_w_snat_bf16_.address() + fp8_w_.at(name).snat_bf16_off;
}

uint64_t Qwen4ExpDirect::fp8_sint_addr(const std::string& name) const {
    return fp8_w_sint_.address() + fp8_w_.at(name).sint_off;
}

void Qwen4ExpDirect::init_fp8_dense() {
    if (!ready_ || !rt_) return;
    if (const char* e = std::getenv("G2E_Q4E_DENSE_FP8"); e && std::string(e) == "0") return;

    const char* dd = std::getenv("G2E_Q4E_MME_DIR");
    const std::string mme_dir = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4e";
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);

    static const char* kF8Kernels[] = {
        "q4e_row_quant_f8_gaudi2",
        "q4e_fp8_rescale_bf16_gaudi2",
        "q4e_fp8_rescale_f32_gaudi2",
        "q4e_argmax_v8_f8s_gaudi2",
    };
    const bool has_nonres_fp8 = m_.w_.has("L0.gdn.qkvz") && !m_.w_.is_resident("L0.gdn.qkvz");
    for (const char* k : kF8Kernels) {
        if (!std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            if (has_nonres_fp8) {
                throw std::runtime_error("g2e q4e_fp8_dense: missing required kernel " + tpc_dir + "/" + k + ".o for compact FP8-only weights");
            }
            std::fprintf(stderr, "[q4e_fp8_dense] disabled (missing %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }

    const auto info = m_.dev_.info();
    if (info.free_bytes < (6ull << 30)) {
        if (has_nonres_fp8) {
            throw std::runtime_error("g2e q4e_fp8_dense: insufficient free HBM (< 6.0 GiB) for compact FP8-only weights");
        }
        std::fprintf(stderr, "[q4e_fp8_dense] disabled (free HBM %.2f GiB < 6.0 GiB)\n",
                     double(info.free_bytes) / double(1ull << 30));
        return;
    }

    for (const char* k : kF8Kernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    static const char* kOptMme[] = {
        "d_gdn_qkvz_f8", "d_out_6144_f8", "d_qsa_qkv_idx_f8", "d_lmhead_f8",
        "v8_hc_down_f8", "v8_hc_up_f8", "v8_ple_key_f8", "v8_ple_val_f8",
        "v8_gdn_qkvz_f8", "v8_out_6144_f8", "v8_qsa_qkv_idx_f8",
        "v8_mlp_gsh_f8", "v8_mlp_shdn_f8", "v8_lmhead_f8",
        "v16_hc_down_f8", "v16_hc_up_f8", "v16_ple_key_f8", "v16_ple_val_f8",
        "v16_gdn_qkvz_f8", "v16_out_6144_f8", "v16_qsa_qkv_idx_f8",
        "v16_mlp_gsh_f8", "v16_mlp_shdn_f8", "v16_lmhead_f8",
        "p_hc_down_128_f8", "p_hc_up_128_f8", "p_mlp_gsh_128_f8", "p_mlp_shdn_128_f8",
        "p_hc_down_512_f8", "p_hc_up_512_f8", "p_mlp_gsh_512_f8", "p_mlp_shdn_512_f8",
        "p_hc_down_1024_f8", "p_hc_up_1024_f8", "p_mlp_gsh_1024_f8", "p_mlp_shdn_1024_f8",
        "p_hc_down_2048_f8", "p_hc_up_2048_f8", "p_mlp_gsh_2048_f8", "p_mlp_shdn_2048_f8",
    };
    for (const char* n : kOptMme) {
        if (!mme_.count(n) && std::filesystem::exists(mme_dir + "/" + n)) {
            mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
        }
    }

    // Collect target dense BF16 linear weights [N, K] to quantize into FP8 on-device.
    // Skip dead unused FP8 copies (HC/MoE gate_sh/sh_dn stay lossless BF16 unless opted in -> saves ~0.81 GiB HBM!).
    // Non-resident weights (excluded by WeightPack::upload_compact -> saves ~5.02 GiB BF16 HBM!) are streamed
    // from the .g2w file through a single temporary ~80 MiB staging buffer directly into fp8_w_q_!
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const bool want_hc_f8 = (std::getenv("G2E_Q4E_HC_FP8") && std::string(std::getenv("G2E_Q4E_HC_FP8")) == "1");
    const bool want_gsh_f8 = (std::getenv("G2E_Q4E_PF_GSHF8") && std::string(std::getenv("G2E_Q4E_PF_GSHF8")) == "1");
    std::vector<std::string> names;
    names.reserve(400);
    bool any_nonres = false;
    uint64_t max_nonres_bytes = 0;
    auto add_if = [&](const std::string& nm) {
        if (!m_.w_.has(nm)) return;
        const auto& e = m_.w_.at(nm);
        if (e.dtype != DType::BF16 || e.shape.size() != 2 || (e.shape[1] % 64) != 0) return;
        if (!e.resident) {
            any_nonres = true;
            max_nonres_bytes = std::max(max_nonres_bytes, e.bytes);
        }
        names.push_back(nm);
    };
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (want_hc_f8) {
            add_if(Lw(L, "ahc.down"));
            add_if(Lw(L, "ahc.up"));
            add_if(Lw(L, "mhc.down"));
            add_if(Lw(L, "mhc.up"));
        }
        if (!c.is_qsa[L]) {
            add_if(Lw(L, "gdn.qkvz"));
            add_if(Lw(L, "gdn.out"));
        } else {
            add_if(Lw(L, "attn.qkv_idx"));
            add_if(Lw(L, "attn.o"));
        }
        if (want_gsh_f8) {
            add_if(Lw(L, "mlp.gate_sh"));
            add_if(Lw(L, "mlp.sh_dn"));
        }
        if (c.ple.enabled && L == c.ple.layer_idx) {
            add_if(Lw(L, "ple.key_proj"));
            add_if(Lw(L, "ple.value_proj"));
        }
    }
    if (want_hc_f8) {
        add_if("final_hc.down");
        add_if("final_hc.up");
    }
    add_if("lm_head");

    uint64_t q_bytes = 0, snat_bytes = 0, snat_bf16_bytes = 0, sint_bytes = 0;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<std::string>> by_shape;
    for (const auto& nm : names) {
        const auto& e = m_.w_.at(nm);
        Fp8Weight fw{};
        fw.N = uint32_t(e.shape[0]);
        fw.K = uint32_t(e.shape[1]);
        fw.N_pad = (fw.N + 127u) & ~127u;
        fw.q_off = q_bytes;
        fw.snat_off = snat_bytes;
        fw.snat_bf16_off = snat_bf16_bytes;
        fw.sint_off = sint_bytes;
        q_bytes = align256(q_bytes + uint64_t(fw.N) * fw.K);
        snat_bytes = align256(snat_bytes + uint64_t(fw.N) * 4ull);
        snat_bf16_bytes = align256(snat_bf16_bytes + uint64_t(fw.N_pad) * 2ull);
        sint_bytes = align256(sint_bytes + uint64_t(fw.N_pad) * 4ull);
        fp8_w_.emplace(nm, fw);
        by_shape[{fw.K, fw.N}].push_back(nm);
    }

    fp8_w_q_ = DeviceBuffer(m_.dev_, q_bytes);
    fp8_w_snat_ = DeviceBuffer(m_.dev_, snat_bytes);
    fp8_w_snat_bf16_ = DeviceBuffer(m_.dev_, snat_bf16_bytes);
    fp8_w_sint_ = DeviceBuffer(m_.dev_, sint_bytes);

    // Quantize all selected dense weights on HL-225 using 1 reusable DirectPlan per unique (K, N) shape.
    // Non-resident weights stream through one temporary staging buffer (freed immediately on scope exit!).
    const uint64_t arena = m_.w_.arena().address();
    const uint64_t q_base = fp8_w_q_.address();
    const uint64_t sn_base = fp8_w_snat_.address();
    const uint64_t rq_isa = isa_.at("q4e_row_quant_f8_gaudi2");
    {
        std::unique_ptr<HostBuffer> h_stage;
        std::unique_ptr<DeviceBuffer> d_stage;
        if (any_nonres && max_nonres_bytes > 0) {
            h_stage = std::make_unique<HostBuffer>(m_.dev_, max_nonres_bytes);
            d_stage = std::make_unique<DeviceBuffer>(m_.dev_, max_nonres_bytes);
        }
        for (auto& [kn, list] : by_shape) {
            std::sort(list.begin(), list.end(), [&](const std::string& a, const std::string& b) {
                return m_.w_.at(a).file_offset < m_.w_.at(b).file_offset;
            });
            const uint32_t K = kn.first, N = kn.second;
            DirectPlan P(*rt_);
            const DirectTpcTensor t[] = {
                tt(arena, DType::BF16, {K, N}),
                tt(q_base, DType::F8, {K, N}),
                tt(sn_base, DType::F32, {1, N}),
            };
            const int tags[] = {0, 1, 2};
            P.add_tpc_grid(rq_isa, t, {}, {N, 1, 1, 1, 1}, 0, std::min<uint32_t>(24u, N), -1, 0, -1, 0xf, tags);
            P.prepare();
            for (const auto& nm : list) {
                const auto& e = m_.w_.at(nm);
                const auto& fw = fp8_w_.at(nm);
                uint64_t src_addr = 0;
                if (e.resident) {
                    src_addr = arena + e.offset;
                } else {
                    m_.w_.read_into(nm, h_stage->data());
                    m_.stream_.upload(*h_stage, 0, *d_stage, 0, e.bytes);
                    m_.stream_.synchronize();
                    src_addr = d_stage->address();
                }
                P.patch_addr(0, src_addr);
                P.patch_addr(1, q_base + fw.q_off);
                P.patch_addr(2, sn_base + fw.snat_off);
                P.run();
            }
        }
    }
    fp8_only_dense_ = any_nonres;

    // Download natural F32 scales (~9.5 MiB), build 128-padded interleaved F32 + natural BF16 scales, upload back
    HostBuffer h_nat(m_.dev_, snat_bytes);
    HostBuffer h_bf16(m_.dev_, snat_bf16_bytes);
    HostBuffer h_int(m_.dev_, sint_bytes);
    std::memset(h_bf16.data(), 0, snat_bf16_bytes);
    std::memset(h_int.data(), 0, sint_bytes);
    m_.stream_.download(fp8_w_snat_, 0, h_nat, 0, snat_bytes);
    m_.stream_.synchronize();
    const auto* nat_b = h_nat.as<const uint8_t>();
    auto* bf16_b = h_bf16.as<uint8_t>();
    auto* int_b = h_int.as<uint8_t>();
    auto f32_to_bf16_rne = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return uint16_t(u >> 16);
    };
    std::vector<float> padded;
    for (const auto& [nm, fw] : fp8_w_) {
        padded.assign(fw.N_pad, 0.0f);
        std::memcpy(padded.data(), nat_b + fw.snat_off, size_t(fw.N) * sizeof(float));
        if (nm == "lm_head") lm_w_scale_host_.assign(padded.begin(), padded.begin() + fw.N);
        auto* dst_bf = reinterpret_cast<uint16_t*>(bf16_b + fw.snat_bf16_off);
        for (uint32_t i = 0; i < fw.N_pad; ++i) dst_bf[i] = f32_to_bf16_rne(padded[i]);
        const auto inter = DirectRuntime::interleave_f32_scales(padded);
        std::memcpy(int_b + fw.sint_off, inter.data(), inter.size() * sizeof(float));
    }
    m_.stream_.upload(h_bf16, 0, fp8_w_snat_bf16_, 0, snat_bf16_bytes);
    m_.stream_.upload(h_int, 0, fp8_w_sint_, 0, sint_bytes);
    m_.stream_.synchronize();

    fp8_dense_ready_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[q4e_fp8_dense] quantized %zu weights (%.2f GiB FP8 + %.1f MiB scales, fp8_only=%d) in %.1f ms\n",
                 fp8_w_.size(), double(q_bytes) / double(1ull << 30),
                 double(snat_bytes + snat_bf16_bytes + sint_bytes) / double(1ull << 20),
                 fp8_only_dense_ ? 1 : 0, ms);
}

Qwen4ExpDirect::~Qwen4ExpDirect() = default;

std::string Qwen4ExpDirect::summary() const {
    if (!ready_) return "off";
    return std::string("Direct MME+TPC+") + (sram_scratch_ ? "SRAM" : "HBM") +
           (rt_->chain_enabled() ? " (chained)" : "");
}

void Qwen4ExpDirect::on_slot_resized(uint32_t slot) {
    for (auto it = qsa_attn_plans_.begin(); it != qsa_attn_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = qsa_attn_plans_.erase(it);
        else ++it;
    }
    for (auto it = v8_qsa_attn_plans_.begin(); it != v8_qsa_attn_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = v8_qsa_attn_plans_.erase(it);
        else ++it;
    }
    v8_commit_kv_plans_.erase(slot);
    for (auto it = v8_commit_qsa_plans_.begin(); it != v8_commit_qsa_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = v8_commit_qsa_plans_.erase(it);
        else ++it;
    }
    for (auto it = v16_qsa_attn_plans_.begin(); it != v16_qsa_attn_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = v16_qsa_attn_plans_.erase(it);
        else ++it;
    }
    v16_commit_kv_plans_.erase(slot);
    for (auto it = v16_commit_qsa_plans_.begin(); it != v16_commit_qsa_plans_.end(); ) {
        if (std::get<0>(it->first) == slot) it = v16_commit_qsa_plans_.erase(it);
        else ++it;
    }
    b2x8_qsa_plans_.clear();
    b2x8_commit_kv_plans_.clear();
    b2x8_commit_qsa_plans_.clear();
}

void Qwen4ExpDirect::clear_layer_plans() {
    gdn_plans_.clear();
    qsa_attn_plans_.clear();
    qsa_moe_plans_.clear();
    head_plan_[0].reset();
    head_plan_[1].reset();
    v8_gdn_plans_.clear();
    v8_qsa_moe_plans_.clear();
    v8_commit_taps_plan_.reset();
    v16_gdn_plans_.clear();
    v16_qsa_moe_plans_.clear();
    v16_commit_taps_plan_.reset();
    b2x8_gdn_plans_.clear();
}

void Qwen4ExpDirect::set_fast_t1_mask(uint32_t mask) {
    if (fast_t1_mask_ == mask) return;
    fast_t1_mask_ = mask;
    clear_layer_plans();
}

uint32_t Qwen4ExpDirect::dense_bucket(uint32_t rows) const {
    for (uint32_t b : {256u, 512u, 1024u, 2048u})
        if (rows <= b) return b;
    return 2048u;
}

uint32_t Qwen4ExpDirect::block_bucket(uint32_t nb) const {
    for (uint32_t b : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u})
        if (nb <= b) return std::min(b, m_.cap_ / m_.cfg_.indexer_compress);
    return m_.cap_ / m_.cfg_.indexer_compress;
}

void Qwen4ExpDirect::append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                                    int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(w_pref + part).offset; };
    const uint32_t HC_H = c.hc_hidden(), R = c.hc_lowrank, H = c.hidden;
    const auto bf = DType::BF16;
    const auto seps = srf(c.eps);

    const int s_hn = nsob++;
    {
        const DirectTpcTensor t[] = {tt(h_in, bf, {HC_H, 1}), tt(W("norm"), bf, {HC_H}), tt(s_.hn, bf, {HC_H, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, wait_sob, wait_tgt, s_hn);
    }

    const int s_d1 = nsob++;
    uint32_t d1_cnt = 0;
    if (fast_t1_mask_ & 1u) {
        const int32_t wi = with_inj ? 1 : 0;
        const uint64_t w_inj_addr = with_inj ? W("inj") : W("down");
        const DirectTpcTensor t[] = {
            tt(s_.hn, bf, {HC_H, 1}), tt(W("down"), bf, {HC_H, R}), tt(w_inj_addr, bf, {HC_H, c.hc_count}),
            tt(s_.hc_d1, bf, {R, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_down_silu_bf16_gaudi2"), t, srf(wi), {80u + uint32_t(wi), 1, 1, 1, 1},
                       0, 24, s_hn, 4, s_d1);
        d1_cnt = 24;
    } else {
        const int s_d0 = nsob++;
        const auto& t_dn = mme_.at("d_hc_down");
        P.add_mme(t_dn, s_.hn, W("down"), s_.hc_d0, 0, s_hn, 4, s_d0);
        uint32_t d0_cnt = t_dn.signal_count;
        if (with_inj) {
            const auto& t_inj = mme_.at("d_hc_inj");
            P.add_mme(t_inj, s_.hn, W("inj"), s_.inj_raw, 0, -1, 0, s_d0);
            d0_cnt += t_inj.signal_count;
        }
        const DirectTpcTensor t[] = {tt(s_.hc_d0, bf, {R, 1}), tt(s_.hc_d1, bf, {R, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_bf16_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_d0, d0_cnt, s_d1);
        d1_cnt = 3;
    }

    if (fast_t1_mask_ & 2u) {
        const DirectTpcTensor t[] = {
            tt(s_.hc_d1, bf, {R, 1}), tt(W("up"), bf, {R, HC_H}), tt(s_.hn, bf, {HC_H, 1}), tt(s_.x_in, bf, {H, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_up_mix_bf16_gaudi2"), t, {}, {H / 16, 1, 1, 1, 1}, 0, 24, s_d1, d1_cnt, sig_x);
    } else {
        const int s_u = nsob++;
        const auto& t_up = mme_.at("d_hc_up");
        P.add_mme(t_up, s_.hc_d1, W("up"), s_.hc_u, 0, s_d1, d1_cnt, s_u);
        const DirectTpcTensor t[] = {tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}), tt(s_.x_in, bf, {H, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_mix_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, s_u, t_up.signal_count, sig_x);
    }
}

void Qwen4ExpDirect::append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                                int wait_sob, uint32_t wait_tgt, int final_sig) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw(L, part)).offset; };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;

    const int s_xm = nsob++;
    append_hc_read(P, nsob, h_mid, Lw(L, "mhc."), wait_sob, wait_tgt, s_xm, true);
    const uint32_t hc_sig = (fast_t1_mask_ & 2u) ? 24u : 20u;

    const int s_gsh = nsob++;
    uint32_t gsh_cnt = 0;
    if (fast_t1_mask_ & 4u) {
        const DirectTpcTensor t[] = {
            tt(s_.x_in, bf, {H, 1}), tt(W("mlp.gate_sh"), bf, {H, E + 2 * F}), tt(W("mlp.sh_gate"), bf, {H, 1}),
            tt(s_.mlp_gsh, bf, {E + 2 * F, 1}), tt(s_.mlp_sh_gate, bf, {1, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_mlp_gsh_bf16_gaudi2"), t, {}, {449, 1, 1, 1, 1}, 0, 24, s_xm, hc_sig, s_gsh);
        gsh_cnt = 24;
    } else {
        const auto& t_gsh = mme_.at("d_mlp_gsh");
        const auto& t_shg = mme_.at("d_mlp_shg");
        P.add_mme(t_gsh, s_.x_in, W("mlp.gate_sh"), s_.mlp_gsh, 0, s_xm, hc_sig, s_gsh);
        P.add_mme(t_shg, s_.x_in, W("mlp.sh_gate"), s_.mlp_sh_gate, 0, -1, 0, s_gsh);
        gsh_cnt = t_gsh.signal_count + t_shg.signal_count;
    }

    // Shared expert branch (sh_act -> MME sh_dn, overlaps with routed NVFP4 TPC kernels!)
    const int s_sha = nsob++;
    const int s_moe = nsob++;
    {
        const DirectTpcTensor t[] = {tt(s_.mlp_gsh, bf, {E + 2 * F, 1}), tt(s_.mlp_sh_act, bf, {F, 1})};
        P.add_tpc_grid(isa_.at("q4e_sh_act_bf16_gaudi2"), t, {}, {F / 128, 1, 1, 1, 1}, 0, 5, s_gsh, gsh_cnt, s_sha);
    }
    const auto& t_shdn = mme_.at("d_mlp_shdn");
    P.add_mme(t_shdn, s_.mlp_sh_act, W("mlp.sh_dn"), s_.mlp_sh_dn, 0, s_sha, 5, s_moe);

    // Routed NVFP4 branch (route512 -> moe_up -> moe_dn)
    const int s_rt = nsob++;
    {
        const DirectTpcTensor t[] = {tt(s_.mlp_gsh, bf, {E, 1}), tt(s_.mlp_idx, i32, {J, 1}), tt(s_.mlp_rw, f32, {J, 1})};
        P.add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_gsh, gsh_cnt, s_rt);
    }
    const int s_up = nsob++;
    {
        const DirectTpcTensor t[] = {
            tt(s_.x_in, bf, {H, 1}), tt(s_.mlp_idx, i32, {J, 1}),
            tt(W("w13.wq"), u8, {2 * F, H / 2, E}), tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
            tt(W("w13.g"), f32, {2, E}), tt(s_.mlp_act, bf, {F, J, 1}),
        };
        const uint32_t ng = (2 * F) / 256;
        P.add_tpc_grid(isa_.at("q4e_moe_up_nvf4_gaudi2"), t, {}, {ng * J, 1, 1, 1, 1}, 0, 24, s_rt, 1, s_up);
    }
    {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_act, bf, {F, J, 1}), tt(s_.mlp_idx, i32, {J, 1}),
            tt(W("w2.wq"), u8, {H, F / 2, E}), tt(W("w2.bs"), f8, {H, F / 16, E}),
            tt(W("w2.g"), f32, {E}), tt(s_.mlp_ys, bf, {H, J, 1}),
        };
        const uint32_t ng = H / 256;
        P.add_tpc_grid(isa_.at("q4e_moe_dn_nvf4_gaudi2"), t, {}, {ng * J, 1, 1, 1, 1}, 0, 24, s_up, 24, s_moe);
    }

    // Fused combine + shared gate + MLP HC inject -> h_out
    {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_ys, bf, {H, J, 1}), tt(s_.mlp_rw, f32, {J, 1}),
            tt(s_.mlp_sh_dn, bf, {H, 1}), tt(s_.mlp_sh_gate, bf, {1, 1}),
            tt(h_mid, bf, {HC_H, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}),
            tt(h_out, bf, {HC_H, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20,
                       s_moe, t_shdn.signal_count + 24, final_sig);
    }
}

DirectPlan& Qwen4ExpDirect::get_embed_plan() {
    if (embed_plan_) return *embed_plan_;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t emb_addr = m_.w_.arena().address() + m_.w_.at("embed").offset;
    const DirectTpcTensor t[] = {
        tt(emb_addr, DType::BF16, {c.hidden, c.vocab}),
        tt(ctrl_dev_.address() + kOffIds, DType::I32, {1}),
        tt(s_.h0, DType::BF16, {c.hc_hidden(), 1}),
    };
    P->add_tpc_grid(isa_.at("q4e_embed_hc_bf16_gaudi2"), t, {}, {c.hidden / 128, 1, 1, 1, 1}, 0, 20, -1, 0, -1);
    P->prepare();
    embed_plan_ = std::move(P);
    return *embed_plan_;
}

DirectPlan& Qwen4ExpDirect::get_ple_plan(uint32_t /*slot*/, int side) {
    if (!ple_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw(L, part)).offset; };
        const auto bf = DType::BF16;
        const auto seps = srf(c.eps);
        int nsob = 0;

        const int s_kv = nsob++;
        const auto& tk = mme_.at("d_ple_key");
        const auto& tv = mme_.at("d_ple_val");
        const uint64_t ple_addr = ctrl_dev_.address() + kOffPle;
        P->add_mme(tk, ple_addr, W("ple.key_proj"), s_.ple_k, 0, -1, 0, s_kv);
        P->add_mme(tv, ple_addr, W("ple.value_proj"), s_.ple_v, 0, -1, 0, s_kv);
        const uint32_t kv_cnt = tk.signal_count + tv.signal_count;

        // Query norm runs immediately in parallel with key/value MMEs
        const int s_nq = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.h0, bf, {HC_H, 1}), tt(W("ple.norm_query"), bf, {HC_H}), tt(s_.ple_qn, bf, {HC_H, 1})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, -1, 0, s_nq);
        }
        {
            const DirectTpcTensor t[] = {tt(s_.ple_k, bf, {HC_H, 1}), tt(W("ple.norm_key"), bf, {HC_H}), tt(s_.ple_kn, bf, {HC_H, 1})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, s_kv, kv_cnt, s_nq);
        }
        const int s_gv = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.ple_kn, bf, {HC_H, 1}), tt(s_.ple_qn, bf, {HC_H, 1}),
                                         tt(s_.ple_v, bf, {H, 1}), tt(s_.ple_gv, bf, {HC_H, 1})};
            P->add_tpc_grid(isa_.at("q4e_ple_gate_bf16_gaudi2"), t, {}, {4, 1, 1, 1, 1}, 0, 4, s_nq, 8, s_gv);
        }
        const int s_gvn = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.ple_gv, bf, {HC_H, 1}), tt(W("ple.norm_conv"), bf, {HC_H}), tt(s_.ple_gvn, bf, {HC_H, 1})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, s_gv, 4, s_gvn);
        }
        {
            const DirectTpcTensor t[] = {
                tt(s_.ple_gvn, bf, {HC_H, 1}), tt(s_.ple_gv, bf, {HC_H, 1}), tt(s_.h0, bf, {HC_H, 1}),
                tt(m_.ple_conv_[side].address(), bf, {HC_H, SL}), tt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                tt(s_.h0, bf, {HC_H, 1}), tt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, 1};
            P->add_tpc_grid(isa_.at("q4e_ple_conv_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, 4, -1, 0xf, tags);
        }
        P->prepare();
        ple_plan_ = std::move(P);
    }
    ple_plan_->patch_addr(0, m_.ple_conv_[side].address());
    ple_plan_->patch_addr(1, m_.ple_conv_[1 - side].address());
    return *ple_plan_;
}

DirectPlan& Qwen4ExpDirect::get_gdn_plan(uint32_t /*slot*/, uint32_t L, int side, int ssm_side) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    auto it = gdn_plans_.find(L);
    if (it == gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw(L, part)).offset; };
        const auto bf = DType::BF16, f32 = DType::F32;
        const auto seps = srf(c.eps);
        int nsob = 0;

        // 1. Attention HC read
        const int s_xa = nsob++;
        append_hc_read(*P, nsob, s_.h0, Lw(L, "ahc."), -1, 0, s_xa, true);

        // 2. GDN projections (use FP8 automatically when BF16 copies were excluded by compact upload!)
        const bool dec_f8 = fp8_only_dense_ || (std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "1");
        const int s_qkvz = nsob++;
        uint32_t qkvz_cnt = 0;
        const uint32_t xa_cnt = (fast_t1_mask_ & 2u) ? 24u : 20u;
        const auto& t_ba = mme_.at("d_gdn_ba");
        if (dec_f8 && fp8_dense_ready_ && mme_.count("d_gdn_qkvz_f8")) {
            const int s_xq = nsob++;
            {
                const DirectTpcTensor t[] = {tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, DType::F8, {H, 1}), tt(s_.xq_sc, f32, {1, 1})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xa, xa_cnt, s_xq);
            }
            const int s_qm = nsob++;
            const auto& t_qkvz = mme_.at("d_gdn_qkvz_f8");
            P->add_mme(t_ba,   s_.x_in,  W("gdn.ba"),                 s_.gdn_ba,   0, s_xa, xa_cnt, s_qkvz);
            P->add_mme(t_qkvz, s_.xq_f8, fp8_q_addr(Lw(L, "gdn.qkvz")), s_.gdn_qkvz, 0, s_xq, 1,      s_qm);
            {
                const uint32_t Nq = Cg + HV * DV;
                const DirectTpcTensor t[] = {
                    tt(s_.gdn_qkvz, bf, {Nq, 1}), tt(s_.xq_sc, f32, {1, 1}),
                    tt(fp8_sint_addr(Lw(L, "gdn.qkvz")), f32, {Nq}), tt(s_.gdn_qkvz, bf, {Nq, 1}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24, s_qm, t_qkvz.signal_count, s_qkvz);
            }
            qkvz_cnt = t_ba.signal_count + 24u;
        } else {
            const auto& t_qkvz = mme_.at("d_gdn_qkvz");
            P->add_mme(t_qkvz, s_.x_in, W("gdn.qkvz"), s_.gdn_qkvz, 0, s_xa, xa_cnt, s_qkvz);
            P->add_mme(t_ba, s_.x_in, W("gdn.ba"), s_.gdn_ba, 0, -1, 0, s_qkvz);
            qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
        }

        // 3. Causal conv1d + LUT-free SiLU + conv state shift (tags: 0=conv_in, 1=conv_out)
        const int s_conv = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}),
                tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                tt(W("gdn.conv"), bf, {Cg, KC}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
            };
            const int tags[] = {-1, 0, -1, -1, 1};
            P->add_tpc_grid(isa_.at("q4e_gdn_conv_step_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1}, 0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
        }

        // 4. Fused LUT-free GDN SSM step (in-place on gdn_ssm[ssm_side][gi], tag 2=ssm) + 1-centered RMSNorm + sigmoid(z)
        const int s_ssm = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                tt(s_.gdn_qkv_c, bf, {Cg, 1}),
                tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}),
                tt(s_.gdn_ba, bf, {2 * HV, 1}),
                tt(W("gdn.neg_a"), f32, {HV}),
                tt(W("gdn.dt_bias"), f32, {HV}),
                tt(W("gdn.norm"), bf, {DV}),
                tt(s_.attn_gated, bf, {HV * DV, 1}),
            };
            const int tags[] = {2, -1, -1, -1, -1, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_gdn_ssm_sig_bf16_gaudi2"), t, seps, {HV, 1, 1, 1, 1}, 0, 24, s_conv, 24, s_ssm, 0xf, tags);
        }

        // 5. GDN out_proj -> HC inject into s_.h1
        const int s_ya = nsob++;
        uint32_t ya_cnt = 0;
        if (dec_f8 && fp8_dense_ready_ && mme_.count("d_out_6144_f8")) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {tt(s_.attn_gated, bf, {HV * DV, 1}), tt(s_.xq_f8, DType::F8, {HV * DV, 1}), tt(s_.xq_sc, f32, {1, 1})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_ssm, 24, s_oq);
            }
            const int s_om = nsob++;
            const auto& t_out = mme_.at("d_out_6144_f8");
            P->add_mme(t_out, s_.xq_f8, fp8_q_addr(Lw(L, "gdn.out")), s_.y_out, 0, s_oq, 1, s_om);
            {
                const DirectTpcTensor t[] = {
                    tt(s_.y_out, bf, {H, 1}), tt(s_.xq_sc, f32, {1, 1}),
                    tt(fp8_sint_addr(Lw(L, "gdn.out")), f32, {H}), tt(s_.y_out, bf, {H, 1}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, s_om, t_out.signal_count, s_ya);
            }
            ya_cnt = 20u;
        } else {
            const auto& t_out = mme_.at("d_out_6144");
            P->add_mme(t_out, s_.attn_gated, W("gdn.out"), s_.y_out, 0, s_ssm, 24, s_ya);
            ya_cnt = t_out.signal_count;
        }

        const int s_hmid = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}),
                tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(s_.h1, bf, {HC_H, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, s_ya, ya_cnt, s_hmid);
        }

        // 6. MLP HC read + NVFP4 MoE + shared expert + MLP HC write back to s_.h0 (+ optional DFlash2 tap capture)
        const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
        if (tap_idx >= 0) {
            const int s_done = nsob++;
            append_moe(*P, nsob, L, s_.h1, s_.h0, s_hmid, 20, s_done);
            const int32_t ti = int32_t(tap_idx);
            const DirectTpcTensor t[] = {
                tt(s_.h0, bf, {HC_H, 1}),
                tt(m_.taps_dev_.address(), bf, {5 * H, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, srf(ti), {H / 128, 1, 1, 1, 1}, 0, 20, s_done, 20, -1);
        } else {
            append_moe(*P, nsob, L, s_.h1, s_.h0, s_hmid, 20, -1);
        }

        P->prepare();
        it = gdn_plans_.emplace(L, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, m_.gdn_conv_[side][gi].address());
    ref.patch_addr(1, m_.gdn_conv_[1 - side][gi].address());
    ref.patch_addr(2, m_.gdn_ssm_[ssm_side][gi].address());
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_qsa_attn_plan(uint32_t slot, uint32_t L, int side, uint32_t dense_S, uint32_t sparse_NB) {
    const auto key = std::make_tuple(slot, L, side, dense_S, sparse_NB);
    if (auto it = qsa_attn_plans_.find(key); it != qsa_attn_plans_.end()) return *it->second;
    if (qsa_attn_plans_.size() >= 72) {
        for (auto it = qsa_attn_plans_.begin(); it != qsa_attn_plans_.end(); ) {
            if (std::get<0>(it->first) != slot || std::get<3>(it->first) != dense_S || std::get<4>(it->first) != sparse_NB)
                it = qsa_attn_plans_.erase(it);
            else ++it;
        }
    }
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t G = NH / KV;  // 12
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_;
    const uint32_t cap_blk = cap / c.indexer_compress;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw(L, part)).offset; };
    const uint64_t c_rows = ctrl_dev_.address() + kOffRows;
    const uint64_t c_pos0 = ctrl_dev_.address() + kOffPos0;
    const uint64_t c_cos  = ctrl_dev_.address() + kOffCos;
    const uint64_t c_sin  = ctrl_dev_.address() + kOffSin;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = srf(c.eps);
    int nsob = 0;

    // 1. Attention HC read
    const int s_xa = nsob++;
    append_hc_read(*P, nsob, s_.h0, Lw(L, "ahc."), -1, 0, s_xa, true);

    // 2. QKV + Gate + Indexer Q/K projection (use FP8 automatically when BF16 copies were excluded!)
    const bool dec_f8 = fp8_only_dense_ || (std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "1");
    const int s_qkv = nsob++;
    uint32_t qkv_cnt = 0;
    const uint32_t xa_cnt = (fast_t1_mask_ & 2u) ? 24u : 20u;
    if (dec_f8 && fp8_dense_ready_ && mme_.count("d_qsa_qkv_idx_f8")) {
        const int s_xq = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.x_in, bf, {H, 1}), tt(s_.xq_f8, DType::F8, {H, 1}), tt(s_.xq_sc, f32, {1, 1})};
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xa, xa_cnt, s_xq);
        }
        const int s_qm = nsob++;
        const auto& t_qkv = mme_.at("d_qsa_qkv_idx_f8");
        P->add_mme(t_qkv, s_.xq_f8, fp8_q_addr(Lw(L, "attn.qkv_idx")), s_.qsa_qkv_idx, 0, s_xq, 1, s_qm);
        {
            const uint32_t Nq = QKV_W + IDX_W;
            const DirectTpcTensor t[] = {
                tt(s_.qsa_qkv_idx, bf, {Nq, 1}), tt(s_.xq_sc, f32, {1, 1}),
                tt(fp8_sint_addr(Lw(L, "attn.qkv_idx")), f32, {Nq}), tt(s_.qsa_qkv_idx, bf, {Nq, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {Nq / 128, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
        }
        qkv_cnt = 24u;
    } else {
        const auto& t_qkv = mme_.at("d_qsa_qkv_idx");
        P->add_mme(t_qkv, s_.x_in, W("attn.qkv_idx"), s_.qsa_qkv_idx, 0, s_xa, xa_cnt, s_qkv);
        qkv_cnt = t_qkv.signal_count;
    }

    // 3. Main QKV prep (Q/K RMSNorm + partial-64 RoPE) + Indexer Q/K prep & 4-token block commit
    const int s_prep = nsob++;
    {
        const DirectTpcTensor t[] = {
            tt(s_.qsa_qkv_idx, bf, {QKV_W, 1}),
            tt(W("attn.q_norm"), bf, {D}), tt(W("attn.k_norm"), bf, {D}),
            tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}),
            tt(s_.qsa_q, bf, {D, NH, 1}), tt(s_.qsa_gate, bf, {NH * D, 1}),
            tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
        };
        P->add_tpc_grid(isa_.at("attn_qkv_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, qkv_cnt, s_prep);
    }

    const int s_kv = nsob++;
    const int s_iprep = (sparse_NB > 0) ? nsob++ : s_kv;
    {
        const DirectTpcTensor t[] = {
            tt(s_.qsa_qkv_idx, bf, {QKV_W + IDX_W, 1}),
            tt(W("attn.idx_qn"), bf, {ID}), tt(W("attn.idx_kn"), bf, {ID}),
            tt(c_cos, f32, {32, 1}), tt(c_sin, f32, {32, 1}),
            tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
            tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
            tt(c_pos0, i32, {1}),
            tt(s_.qsa_idx_q, bf, {ID, INH, 1}),
            tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
            tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
            tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
        };
        P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, qkv_cnt, s_iprep);
    }

    const uint64_t kc_addr = m_.k_cache_[qi].address();
    const uint64_t vc_addr = m_.v_cache_[qi].address();
    {
        const DirectTpcTensor t[] = {
            tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
            tt(c_rows, i32, {1}),
            tt(kc_addr, bf, {D, cap, KV}), tt(vc_addr, bf, {D, cap, KV}),
        };
        P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, 2, s_prep, 1, s_kv);
    }

    int s_pv = -1;
    uint32_t pv_cnt = 0;
    if (sparse_NB == 0) {
        // Dense attention over S in {256, 512, 1024, 2048}
        const uint32_t S = dense_S;
        const auto& t_qk = mme_.at("d_qk1_" + std::to_string(S));
        const auto& t_pv = mme_.at("d_pv1_" + std::to_string(S));
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t q_stride = uint64_t(G) * D * 2;
        const uint64_t sc_stride = uint64_t(G) * S * 2;

        const int s_qk = nsob++;
        P->add_mme(t_qk, s_.qsa_q, kc_addr, s_.qsa_sc, 0, s_kv, 3, s_qk);
        P->add_mme(t_qk, s_.qsa_q + q_stride, kc_addr + kv_stride, s_.qsa_sc + sc_stride, 0, -1, 0, s_qk);

        const int s_sm = nsob++;
        {
            const int32_t use_mask = 0;
            const auto sm_srf = srf(use_mask);
            const DirectTpcTensor t[] = {
                tt(s_.qsa_sc, bf, {S, G, KV}), tt(c_pos0, i32, {1}), tt(s_.qsa_probs, bf, {S, G, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_bf16_gaudi2"), t, sm_srf, {NH, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
        }

        s_pv = nsob++;
        P->add_mme(t_pv, s_.qsa_probs, vc_addr, s_.qsa_pv, 0, s_sm, 24, s_pv);
        P->add_mme(t_pv, s_.qsa_probs + sc_stride, vc_addr + kv_stride, s_.qsa_pv + q_stride, 0, -1, 0, s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    } else {
        // O(1) Sparse QSA attention: indexer MME -> score -> topk512 -> gather 2176 KV -> QK/SM/PV
        const uint32_t NB = sparse_NB;
        const uint32_t S = 2176;
        const auto& t_idx = mme_.at("d_idx_" + std::to_string(NB));
        const int s_isc = nsob++;
        P->add_mme(t_idx, s_.qsa_idx_q, m_.idx_blk_k_[qi].address(), s_.qsa_idx_sc, 0, s_iprep, 1, s_isc);

        const int s_bsc = nsob++;
        const uint32_t nbg = NB / 64;
        const uint32_t bsc_tpcs = std::min<uint32_t>(24, nbg);
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_idx_sc, f32, {NB, INH, 1}), tt(c_pos0, i32, {1}), tt(s_.qsa_bsc, f32, {NB, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_score_gaudi2"), t, {}, {nbg, 1, 1, 1, 1}, 0, 24, s_isc, t_idx.signal_count, s_bsc);
        }
        {
            const DirectTpcTensor t[] = {tt(s_.qsa_bsc, f32, {NB, 1}), tt(s_.qsa_topb, i32, {c.block_topk()})};
            P->add_tpc_grid(isa_.at("q4e_qsa_topk512_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_bsc, bsc_tpcs, s_kv);
        }

        // Gather waits for BOTH kv_commit (2 signals) AND topk512 (1 signal) on s_kv
        const int s_gath = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(s_.qsa_topb, i32, {c.block_topk()}),
                tt(kc_addr, bf, {D, cap, KV}), tt(vc_addr, bf, {D, cap, KV}),
                tt(c_pos0, i32, {1}),
                tt(s_.qsa_sel_k, bf, {D, S, KV}), tt(s_.qsa_sel_v, bf, {D, S, KV}),
                tt(s_.qsa_mask_tmp, bf, {S}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), t, {}, {513, KV, 1, 1, 1}, 0, 24, s_kv, 3, s_gath);
        }

        const auto& t_qk = mme_.at("d_qk1_2176");
        const auto& t_pv = mme_.at("d_pv1_2176");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t q_stride = uint64_t(G) * D * 2;
        const uint64_t sc_stride = uint64_t(G) * S * 2;

        const int s_qk = nsob++;
        P->add_mme(t_qk, s_.qsa_q, s_.qsa_sel_k, s_.qsa_sc, 0, s_gath, 24, s_qk);
        P->add_mme(t_qk, s_.qsa_q + q_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc_stride, 0, -1, 0, s_qk);

        const int s_sm = nsob++;
        {
            const int32_t use_mask = 1;
            const auto sm_srf = srf(use_mask);
            const DirectTpcTensor t[] = {
                tt(s_.qsa_sc, bf, {S, G, KV}), tt(c_pos0, i32, {1}), tt(s_.qsa_probs, bf, {S, G, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_bf16_gaudi2"), t, sm_srf, {NH, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
        }

        s_pv = nsob++;
        P->add_mme(t_pv, s_.qsa_probs, s_.qsa_sel_v, s_.qsa_pv, 0, s_sm, 24, s_pv);
        P->add_mme(t_pv, s_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q_stride, 0, -1, 0, s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    }

    // 4. QSA sigmoid output gate -> o_proj -> HC inject into s_.h1
    const int s_gt = nsob++;
    {
        const DirectTpcTensor t[] = {
            tt(s_.qsa_pv, bf, {D, G, KV}), tt(s_.qsa_gate, bf, {NH * D, 1}), tt(s_.attn_gated, bf, {NH * D, 1}),
        };
        P->add_tpc_grid(isa_.at("q4e_qsa_gate_bf16_gaudi2"), t, {}, {NH * 2, 1, 1, 1, 1}, 0, 24, s_pv, pv_cnt, s_gt);
    }
    const int s_ya = nsob++;
    uint32_t ya_cnt = 0;
    if (dec_f8 && fp8_dense_ready_ && mme_.count("d_out_6144_f8")) {
        const int s_oq = nsob++;
        {
            const DirectTpcTensor t[] = {tt(s_.attn_gated, bf, {NH * D, 1}), tt(s_.xq_f8, DType::F8, {NH * D, 1}), tt(s_.xq_sc, f32, {1, 1})};
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_gt, 24, s_oq);
        }
        const int s_om = nsob++;
        const auto& t_out = mme_.at("d_out_6144_f8");
        P->add_mme(t_out, s_.xq_f8, fp8_q_addr(Lw(L, "attn.o")), s_.y_out, 0, s_oq, 1, s_om);
        {
            const DirectTpcTensor t[] = {
                tt(s_.y_out, bf, {H, 1}), tt(s_.xq_sc, f32, {1, 1}),
                tt(fp8_sint_addr(Lw(L, "attn.o")), f32, {H}), tt(s_.y_out, bf, {H, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, s_om, t_out.signal_count, s_ya);
        }
        ya_cnt = 20u;
    } else {
        const auto& t_out = mme_.at("d_out_6144");
        P->add_mme(t_out, s_.attn_gated, W("attn.o"), s_.y_out, 0, s_gt, 24, s_ya);
        ya_cnt = t_out.signal_count;
    }

    {
        const DirectTpcTensor t[] = {
            tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}),
            tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(s_.h1, bf, {HC_H, 1}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_inject_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, s_ya, ya_cnt, -1);
    }

    P->prepare();
    auto& ref = *P;
    qsa_attn_plans_[key] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_qsa_moe_plan(uint32_t L) {
    if (auto it = qsa_moe_plans_.find(L); it != qsa_moe_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
    if (tap_idx >= 0) {
        const int s_done = nsob++;
        append_moe(*P, nsob, L, s_.h1, s_.h0, -1, 0, s_done);
        const int32_t ti = int32_t(tap_idx);
        const auto& c = m_.cfg_;
        const DirectTpcTensor t[] = {
            tt(s_.h0, DType::BF16, {c.hc_hidden(), 1}),
            tt(m_.taps_dev_.address(), DType::BF16, {5 * c.hidden, 1}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, srf(ti), {c.hidden / 128, 1, 1, 1, 1}, 0, 20, s_done, 20, -1);
    } else {
        append_moe(*P, nsob, L, s_.h1, s_.h0, -1, 0, -1);
    }
    P->prepare();
    auto& ref = *P;
    qsa_moe_plans_[L] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_head_plan(bool argmax_only) {
    const int idx = argmax_only ? 1 : 0;
    if (head_plan_[idx]) return *head_plan_[idx];
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t lm_addr = m_.w_.arena().address() + m_.w_.at("lm_head").offset;
    int nsob = 0;

    const int s_xf = nsob++;
    append_hc_read(*P, nsob, s_.h0, "final_hc.", -1, 0, s_xf, false);
    const uint32_t xf_cnt = (fast_t1_mask_ & 2u) ? 24u : 20u;

    static const bool lm_f8 = std::getenv("G2E_Q4E_LMHEAD_FP8") && std::string(std::getenv("G2E_Q4E_LMHEAD_FP8")) == "1";
    if (lm_f8 && fp8_dense_ready_ && mme_.count("d_lmhead_f8")) {
        const int s_xq = nsob++;
        {
            const DirectTpcTensor t[] = {
                tt(s_.x_in, DType::BF16, {c.hidden, 1}), tt(s_.xq_f8, DType::F8, {c.hidden, 1}), tt(s_.xq_sc, DType::F32, {1, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xf, xf_cnt, s_xq);
        }
        const int s_lg = nsob++;
        const auto& t_lm = mme_.at("d_lmhead_f8");
        P->add_mme(t_lm, s_.xq_f8, fp8_q_addr("lm_head"), logits_dev_.address(), 0, s_xq, 1, s_lg);
        const int s_rs = argmax_only ? nsob++ : -1;
        {
            const DirectTpcTensor t[] = {
                tt(logits_dev_.address(), DType::F32, {c.vocab, 1}),
                tt(s_.xq_sc, DType::F32, {1, 1}),
                tt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_lg, t_lm.signal_count, s_rs);
        }
        if (argmax_only) {
            const DirectTpcTensor t[] = {
                tt(logits_dev_.address(), DType::F32, {c.vocab}),
                tt(am_dev_.address(), DType::F32, {24}),
                tt(am_dev_.address() + 256, DType::I32, {24}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_rs, 24, -1);
        }
    } else {
        const auto& t_lm = mme_.at("d_lmhead");
        if (!argmax_only) {
            P->add_mme(t_lm, s_.x_in, lm_addr, logits_dev_.address(), 0, s_xf, xf_cnt, -1);
        } else {
            const int s_lg = nsob++;
            P->add_mme(t_lm, s_.x_in, lm_addr, logits_dev_.address(), 0, s_xf, xf_cnt, s_lg);
            const DirectTpcTensor t[] = {
                tt(logits_dev_.address(), DType::F32, {c.vocab}),
                tt(am_dev_.address(), DType::F32, {24}),
                tt(am_dev_.address() + 256, DType::I32, {24}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_lg, t_lm.signal_count, -1);
        }
    }
    P->prepare();
    head_plan_[idx] = std::move(P);
    return *head_plan_[idx];
}

void Qwen4ExpDirect::step(int32_t tok, std::array<int32_t, 3> pos3d, bool want_logits,
                          std::vector<float>* logits, int32_t* argmax_out) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t pos = m_.pos_;
    if (pos + 1 > m_.max_ctx_) throw std::runtime_error("qwen4_exp direct: context length exceeded max_context");
    if (pos + 1 > m_.cap_) m_.set_capacity(m_.round_capacity(pos + 1));

    // Fill compact 6.4 KiB control block & upload in ONE PDMA
    std::memset(ctrl_host_.data(), 0, kOffPle);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffIds)  = tok;
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffRows) = int32_t(pos);
    *reinterpret_cast<int32_t*>(ctrl_host_.data() + kOffPos0) = int32_t(pos);
    const std::array<int32_t, 3> p1[1] = {pos3d};
    m_.build_rope_tables(p1, reinterpret_cast<float*>(ctrl_host_.data() + kOffCos),
                         reinterpret_cast<float*>(ctrl_host_.data() + kOffSin));
    const bool do_ple = (c.ple.enabled && m_.ple_.loaded());
    if (do_ple) {
        const int32_t t1[1] = {tok};
        m_.ple_.lookup(t1, m_.ple_ctx_, reinterpret_cast<uint16_t*>(ctrl_host_.data() + kOffPle));
    }
    rt_->pdma_h2d_sync(ctrl_host_.data(), ctrl_dev_.address(), do_ple ? kCtrlBytes : kOffPle);

    // Build plan chain for all layers
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;
    const uint32_t total_rows = pos + 1;
    const bool dense_qsa = (total_rows <= c.indexer_budget);
    const uint32_t d_S = dense_qsa ? dense_bucket(total_rows) : 0;
    const uint32_t s_NB = dense_qsa ? 0 : block_bucket(total_rows / c.indexer_compress);

    std::vector<DirectPlan*> chain;
    chain.reserve(c.layers + 16);
    chain.push_back(&get_embed_plan());
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (do_ple && L == c.ple.layer_idx) chain.push_back(&get_ple_plan(slot, side));
        if (!c.is_qsa[L]) {
            chain.push_back(&get_gdn_plan(slot, L, side, ssm_side));
        } else {
            chain.push_back(&get_qsa_attn_plan(slot, L, side, d_S, s_NB));
            chain.push_back(&get_qsa_moe_plan(L));
        }
    }
    if (want_logits || argmax_out) {
        chain.push_back(&get_head_plan(!want_logits && argmax_out != nullptr));
    }

    rt_->flush_patches(chain);
    rt_->run_chain(chain);
    if (m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
        m_.dflash2_->ingest_context(m_.taps_dev_.address(), 1, pos);
    }

    if (want_logits && logits) {
        logits->resize(c.vocab);
        rt_->pdma_d2h_sync(logits_dev_.address(), logits->data(), uint64_t(c.vocab) * 4);
        if (argmax_out) {
            const float* lp = logits->data();
            float best_v = lp[0];
            int32_t best_i = 0;
            for (uint32_t i = 1; i < c.vocab; ++i) {
                if (lp[i] > best_v) { best_v = lp[i]; best_i = int32_t(i); }
            }
            *argmax_out = best_i;
        }
    } else if (argmax_out) {
        alignas(64) uint8_t buf[512];
        rt_->pdma_d2h_sync(am_dev_.address(), buf, 512);
        const auto* vals = reinterpret_cast<const float*>(buf);
        const auto* idxs = reinterpret_cast<const int32_t*>(buf + 256);
        float best_v = -1e38f;
        int32_t best_i = 0;
        for (int k = 0; k < 24; ++k) {
            if (vals[k] > best_v || (vals[k] == best_v && idxs[k] < best_i)) {
                best_v = vals[k];
                best_i = idxs[k];
            }
        }
        *argmax_out = best_i;
    }

    m_.pos_ += 1;
    m_.state_side_ = 1 - side;
    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    static bool profiled = false;
    if (!profiled && std::getenv("G2E_Q4E_PROFILE") && std::string(std::getenv("G2E_Q4E_PROFILE")) == "1" && m_.pos_ >= 4) {
        profiled = true;
        profile_stages();
    }
}

void Qwen4ExpDirect::profile_stages() {
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t F = c.moe_inter, E = c.experts, J = c.topk;
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim, Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;
    const auto seps = srf(c.eps);

    auto bench = [&](const char* name, int mult, auto&& build) -> double {
        DirectPlan P(*rt_);
        build(P);
        P.prepare();
        P.run();  // warmup
        std::vector<double> us;
        for (int r = 0; r < 11; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            P.run();
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(us.begin(), us.end());
        const double med = us[5];
        std::fprintf(stderr, "  %-24s %7.1f us x %-3d = %6.2f ms\n", name, med, mult, med * mult * 1e-3);
        return med * mult * 1e-3;
    };
    auto bench_plan = [&](const char* name, int mult, DirectPlan& P) -> double {
        P.run();
        std::vector<double> us;
        for (int r = 0; r < 11; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            P.run();
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(us.begin(), us.end());
        const double med = us[5];
        std::fprintf(stderr, "  %-24s %7.1f us x %-3d = %6.2f ms\n", name, med, mult, med * mult * 1e-3);
        return med * mult * 1e-3;
    };

    std::fprintf(stderr, "\n=== Qwen4ExpDirect T=1 Stage Profile (pos=%u) ===\n", m_.pos_);
    // Note: runs on scratch / layer 0 & layer 3 weights (read-only except scratch & gdn_ssm[0][0])
    const uint32_t Lg = 0, Lq = 3;
    const uint32_t gi = uint32_t(m_.gdn_idx_[Lg]);
    double tot = 0.0;
    tot += bench("hc_norm", 97, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {tt(s_.h0, bf, {HC_H, 1}), tt(W(Lg, "ahc.norm"), bf, {HC_H}), tt(s_.hn, bf, {HC_H, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, 1, 1, 1, 1}, 0, 4, -1, 0, -1);
    });
    tot += bench("d_hc_down+inj", 97, [&](DirectPlan& P) {
        const auto& td = mme_.at("d_hc_down");
        const auto& ti = mme_.at("d_hc_inj");
        P.add_mme(td, s_.hn, W(Lg, "ahc.down"), s_.hc_d0, 0, -1, 0, 0);
        P.add_mme(ti, s_.hn, W(Lg, "ahc.inj"), s_.inj_raw, 0, -1, 0, 0);
        const DirectTpcTensor t[] = {tt(s_.hc_d0, bf, {R, 1}), tt(s_.hc_d1, bf, {R, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_bf16_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, 0, td.signal_count + ti.signal_count, -1);
    });
    tot += bench("d_hc_up+mix", 97, [&](DirectPlan& P) {
        const auto& tu = mme_.at("d_hc_up");
        P.add_mme(tu, s_.hc_d1, W(Lg, "ahc.up"), s_.hc_u, 0, -1, 0, 0);
        const DirectTpcTensor t[] = {tt(s_.hn, bf, {HC_H, 1}), tt(s_.hc_u, bf, {HC_H, 1}), tt(s_.x_in, bf, {H, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_mix_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, 0, tu.signal_count, -1);
    });
    tot += bench("d_gdn_qkvz+ba+conv", 36, [&](DirectPlan& P) {
        const auto& tq = mme_.at("d_gdn_qkvz");
        const auto& tb = mme_.at("d_gdn_ba");
        P.add_mme(tq, s_.x_in, W(Lg, "gdn.qkvz"), s_.gdn_qkvz, 0, -1, 0, 0);
        P.add_mme(tb, s_.x_in, W(Lg, "gdn.ba"), s_.gdn_ba, 0, -1, 0, 0);
        const DirectTpcTensor t[] = {
            tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(m_.gdn_conv_[0][gi].address(), bf, {Cg, KC - 1}),
            tt(W(Lg, "gdn.conv"), bf, {Cg, KC}), tt(s_.gdn_qkv_c, bf, {Cg, 1}), tt(m_.gdn_conv_[1][gi].address(), bf, {Cg, KC - 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_conv_step_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1}, 0, 24, 0, tq.signal_count + tb.signal_count, -1);
    });
    tot += bench("gdn_conv_step", 36, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {
            tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(m_.gdn_conv_[0][gi].address(), bf, {Cg, KC - 1}),
            tt(W(Lg, "gdn.conv"), bf, {Cg, KC}), tt(s_.gdn_qkv_c, bf, {Cg, 1}), tt(m_.gdn_conv_[1][gi].address(), bf, {Cg, KC - 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_conv_step_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
    });
    tot += bench("gdn_ssm_sig", 36, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {
            tt(m_.gdn_ssm_[0][gi].address(), f32, {DK, DV, HV}), tt(s_.gdn_qkv_c, bf, {Cg, 1}),
            tt(s_.gdn_qkvz, bf, {Cg + HV * DV, 1}), tt(s_.gdn_ba, bf, {2 * HV, 1}),
            tt(W(Lg, "gdn.neg_a"), f32, {HV}), tt(W(Lg, "gdn.dt_bias"), f32, {HV}),
            tt(W(Lg, "gdn.norm"), bf, {DV}), tt(s_.attn_gated, bf, {HV * DV, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_ssm_sig_bf16_gaudi2"), t, seps, {HV, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
    });
    tot += bench("d_out_6144+hc_inj", 48, [&](DirectPlan& P) {
        const auto& to = mme_.at("d_out_6144");
        P.add_mme(to, s_.attn_gated, W(Lg, "gdn.out"), s_.y_out, 0, -1, 0, 0);
        const DirectTpcTensor t[] = {tt(s_.h0, bf, {HC_H, 1}), tt(s_.y_out, bf, {H, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(s_.h1, bf, {HC_H, 1})};
        P.add_tpc_grid(isa_.at("q4e_hc_inject_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, 0, to.signal_count, -1);
    });
    tot += bench("d_qsa_qkv_idx+prep", 12, [&](DirectPlan& P) {
        const auto& tq = mme_.at("d_qsa_qkv_idx");
        P.add_mme(tq, s_.x_in, W(Lq, "attn.qkv_idx"), s_.qsa_qkv_idx, 0, -1, 0, 0);
        const uint32_t QKV_W = NH * 2 * D + 2 * KV * D;
        const DirectTpcTensor t[] = {
            tt(s_.qsa_qkv_idx, bf, {QKV_W, 1}), tt(W(Lq, "attn.q_norm"), bf, {D}), tt(W(Lq, "attn.k_norm"), bf, {D}),
            tt(ctrl_dev_.address() + kOffCos, f32, {64, 1}), tt(ctrl_dev_.address() + kOffSin, f32, {64, 1}),
            tt(s_.qsa_q, bf, {D, NH, 1}), tt(s_.qsa_gate, bf, {NH * D, 1}),
            tt(s_.qsa_k_new, bf, {D, 1, KV}), tt(s_.qsa_v_new, bf, {D, 1, KV}),
        };
        P.add_tpc_grid(isa_.at("attn_qkv_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, 0, tq.signal_count, -1);
    });
    tot += bench("d_mlp_gsh+shg+rt", 48, [&](DirectPlan& P) {
        const auto& tg = mme_.at("d_mlp_gsh");
        const auto& ts = mme_.at("d_mlp_shg");
        P.add_mme(tg, s_.x_in, W(Lg, "mlp.gate_sh"), s_.mlp_gsh, 0, -1, 0, 0);
        P.add_mme(ts, s_.x_in, W(Lg, "mlp.sh_gate"), s_.mlp_sh_gate, 0, -1, 0, 0);
        const DirectTpcTensor t[] = {tt(s_.mlp_gsh, bf, {E, 1}), tt(s_.mlp_idx, i32, {J, 1}), tt(s_.mlp_rw, f32, {J, 1})};
        P.add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, 0, tg.signal_count + ts.signal_count, -1);
    });
    tot += bench("moe_up_nvf4", 48, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {
            tt(s_.x_in, bf, {H, 1}), tt(s_.mlp_idx, i32, {J, 1}),
            tt(W(Lg, "w13.wq"), u8, {2 * F, H / 2, E}), tt(W(Lg, "w13.bs"), f8, {2 * F, H / 16, E}),
            tt(W(Lg, "w13.g"), f32, {2, E}), tt(s_.mlp_act, bf, {F, J, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_up_nvf4_gaudi2"), t, {}, {((2 * F) / 256) * J, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
    });
    tot += bench("moe_dn_nvf4", 48, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_act, bf, {F, J, 1}), tt(s_.mlp_idx, i32, {J, 1}),
            tt(W(Lg, "w2.wq"), u8, {H, F / 2, E}), tt(W(Lg, "w2.bs"), f8, {H, F / 16, E}),
            tt(W(Lg, "w2.g"), f32, {E}), tt(s_.mlp_ys, bf, {H, J, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_dn_nvf4_gaudi2"), t, {}, {(H / 256) * J, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
    });
    tot += bench("moe_combine_hc", 48, [&](DirectPlan& P) {
        const DirectTpcTensor t[] = {
            tt(s_.mlp_ys, bf, {H, J, 1}), tt(s_.mlp_rw, f32, {J, 1}),
            tt(s_.mlp_sh_dn, bf, {H, 1}), tt(s_.mlp_sh_gate, bf, {1, 1}),
            tt(s_.h1, bf, {HC_H, 1}), tt(s_.inj_raw, bf, {c.hc_count, 1}), tt(s_.h0, bf, {HC_H, 1}),
        };
        P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_bf16_gaudi2"), t, {}, {H / 128, 1, 1, 1, 1}, 0, 20, -1, 0, -1);
    });
    std::fprintf(stderr, "  --- Whole-plan measurements ---\n");
    bench_plan("FULL GDN layer", 36, get_gdn_plan(m_.active_slot_, Lg, 0, 0));
    bench_plan("FULL QSA attn (dense)", 12, get_qsa_attn_plan(m_.active_slot_, Lq, 0, 256, 0));
    bench_plan("FULL QSA moe", 12, get_qsa_moe_plan(Lq));
    bench_plan("FULL head (argmax)", 1, get_head_plan(true));
    std::fprintf(stderr, "  (sum of isolated stages incl. per-launch ~40us overhead: %.2f ms)\n\n", tot);
}

void Qwen4ExpDirect::scatter_image_features(uint64_t src_addr, uint64_t dst_addr, uint32_t n_tok) {
    if (!n_tok || !img_scatter_ready()) return;
    const uint32_t H = m_.cfg_.hidden, HC_H = m_.cfg_.hc_hidden();
    DirectPlan P(*rt_);
    const DirectTpcTensor t[] = {
        tt(src_addr, DType::BF16, {H, n_tok}),
        tt(dst_addr, DType::BF16, {HC_H, n_tok}),
    };
    const uint32_t tpcs = std::min<uint32_t>(n_tok, 24u);
    P.add_tpc_grid(isa_.at("q4e_img_scatter_bf16_gaudi2"), t, {}, {n_tok, 1, 1, 1, 1}, 0, tpcs, -1, 0, -1);
    P.prepare();
    P.run();
}

}  // namespace g2e
