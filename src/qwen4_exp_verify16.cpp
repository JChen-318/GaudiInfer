// Direct MME + TPC + SRAM batched T = 16 verify (linear chain OR arbitrary 16-node speculative tree!)
// + exact path commit for Qwen3.8-Flash-Next + DFlash2.
// Amortizes all shared dense weights 16x (in FP8 E4M3 by default!), deduplicates shared NVFP4 experts across
// all 16 tree nodes via O(1) 3-queue zero-spill MXFP8 TPC GEMV, evaluates exact tree causal conv1d + GDN
// chunkwise-16 + QSA dense tree softmax in a single hardware-chained submission, and commits any accepted
// root-to-node path of length acc in 1..16 cleanly with zero wasted state!
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/numeric.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace g2e {

namespace {

constexpr uint32_t kV16 = 16;
std::string Lw16(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
uint64_t al256_16(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor v16tt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> v16srf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

}  // namespace

void Qwen4ExpDirect::init_hyb_moe_sram() {
    if (hyb_sram_ready_ || !ready_ || !rt_ || !sram_scratch_) return;
    if ((46ull << 20) > rt_->sram_usable()) return;
    // Hybrid Heavy-MME SRAM layout (ONLY live during MoE, when T=1 s_ [0..4.89 MiB) AND v8_/v16_ Block B [8.25..15 MiB) are dead!):
    //   [0.00 ..  4.52 MiB): a, c, xsc, asc, h_exp, h_cnt, h_tok, h_slot (sized for HMAX <= 36, T <= 16)
    //   [8.50 .. 46.00 MiB): w0 (18.75 MiB = 6 w13) + w1 (18.75 MiB = 6 w13) = 37.50 MiB (= 24 w2 single-shot!)
    const uint64_t sb = al256_16(rt_->sram_base());
    v16_hyb_.a      = sb;                                               // 36 * 16 * 2560     = 1.406 MiB
    v16_hyb_.c      = al256_16(v16_hyb_.a + 36ull * 16 * 2560);         // 36 * 16 * 2560 * 2 = 2.813 MiB
    v16_hyb_.xsc    = al256_16(v16_hyb_.c + 36ull * 16 * 2560 * 2);     // 36 * 16 * 64 * 4   = 144 KiB
    v16_hyb_.asc    = al256_16(v16_hyb_.xsc + 36ull * 16 * 64 * 4);     // 36 * 16 * 64 * 4   = 144 KiB
    v16_hyb_.h_exp  = al256_16(v16_hyb_.asc + 36ull * 16 * 64 * 4);     // 4 KiB
    v16_hyb_.h_cnt  = v16_hyb_.h_exp + 4096;                            // 4 KiB
    v16_hyb_.h_tok  = v16_hyb_.h_cnt + 4096;                            // 4 KiB
    v16_hyb_.h_slot = v16_hyb_.h_tok + 4096;                            // 4 KiB -> ends at 4.52 MiB < 5.00 MiB!
    v16_hyb_.w0     = al256_16(sb + (8704ull << 10));                   // 8.50 MiB (past v16_ Block A [5.00..8.10 MiB)!)
    v16_hyb_.w1     = v16_hyb_.w0 + 6ull * 1280 * 2560;                 // 27.25 MiB -> ends at 46.00 MiB < 47.998 MiB!
    hyb_sram_ready_ = true;
}

void Qwen4ExpDirect::init_v16() {
    if (!ready_ || !rt_) return;
    if (std::getenv("G2E_Q4E_DISABLE_V16") && std::string(std::getenv("G2E_Q4E_DISABLE_V16")) == "1") return;
    init_hyb_moe_sram();
    const char* dd = std::getenv("G2E_Q4E_MME_DIR");
    const std::string mme_dir = (dd && *dd) ? dd : std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_q4e";
    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);

    static const char* kKernels[] = {
        "q4e_gdn_conv_v16_tree_bf16_gaudi2",
        "q4e_ple_conv_v16_tree_bf16_gaudi2",
        "q4e_conv_path_commit_bf16_gaudi2",
        "q4e_gdn_chunk16_prep_f32_gaudi2",
        "q4e_gdn_chunk16_solve_bf16_gaudi2",
        "q4e_gdn_rank16_commit_f32_gaudi2",
        "q4e_qsa_sm_v16_tree_bf16_gaudi2",
        "q4e_kv_compact_bf16_gaudi2",
        "q4e_taps_compact_bf16_gaudi2",
        "q4e_hc_inj_v8_bf16_gaudi2",
        "q4e_hc_inject_norm_bf16_gaudi2",
        "q4e_mlp_shg_bf16_gaudi2",
        "q4e_qsa_qpack_v8_bf16_gaudi2",
        "q4e_qsa_gate_v8_bf16_gaudi2",
        "q4e_argmax_v8_f32_gaudi2",
        "q4e_moe_plan3_gaudi2",
        "q4e_moe_up_u4_m1_gaudi2",
        "q4e_moe_up_u4_m2_gaudi2",
        "q4e_moe_up_u4_m4_gaudi2",
        "q4e_moe_dn_u4_m1_gaudi2",
        "q4e_moe_dn_u4_m2_gaudi2",
        "q4e_moe_dn_u4_m4_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4e_v16] disabled (missing TPC kernel %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    static const char* kMmeReq[] = {
        "v16_hc_down", "v16_hc_up",
        "v16_ple_key", "v16_ple_val",
        "v16_gdn_qkvz", "v16_gdn_ba", "v16_gdn_skq", "v16_out_6144",
        "v16_qsa_qkv_idx",
        "v16_mlp_gsh", "v16_mlp_shdn",
        "v16_lmhead",
        "v16_qk_256", "v16_pv_256", "v16_qk_512", "v16_pv_512",
        "v16_qk_1024", "v16_pv_1024", "v16_qk_2048", "v16_pv_2048",
        "v16_idx_1024", "v16_idx_2048", "v16_idx_4096", "v16_idx_8192",
        "v16_idx_16384", "v16_idx_32768", "v16_idx_65536",
    };
    for (const char* n : kMmeReq) {
        if (!mme_.count(n) && !std::filesystem::exists(mme_dir + "/" + n)) {
            std::fprintf(stderr, "[q4e_v16] disabled (missing MME template %s/%s)\n", mme_dir.c_str(), n);
            return;
        }
    }
    for (const char* k : kKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }
    for (const char* n : kMmeReq) {
        if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
    }

    const char* env_v16_f8 = std::getenv("G2E_Q4E_V16_MOE_F8");
    const char* env_v8_f8  = std::getenv("G2E_Q4E_V8_MOE_F8");
    bool want_moe_f8 = true;
    if (env_v16_f8 && *env_v16_f8) want_moe_f8 = (std::string(env_v16_f8) != "0");
    else if (env_v8_f8 && *env_v8_f8) want_moe_f8 = (std::string(env_v8_f8) != "0");

    static const char* kF8MoeKernels[] = {
        "q4e_moe_up_f8_m1_gaudi2", "q4e_moe_up_f8_m2_gaudi2", "q4e_moe_up_f8_m4_gaudi2",
        "q4e_moe_dn_f8_m1_gaudi2", "q4e_moe_dn_f8_m2_gaudi2", "q4e_moe_dn_f8_m4_gaudi2",
        "q4e_blk16_quant_f8_gaudi2",
    };
    bool has_f8_moe = want_moe_f8;
    for (const char* k : kF8MoeKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) has_f8_moe = false;
    }
    if (has_f8_moe) {
        for (const char* k : kF8MoeKernels) {
            if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
        }
        v16_moe_f8_ = true;
    }

    // Optional fused MoE combine + next-layer HC Group RMSNorm (eliminates 47 hc_norm launches -> -0.75 ms!)
    const bool want_cb_norm = !(std::getenv("G2E_Q4E_V16_CB_NORM") && std::string(std::getenv("G2E_Q4E_V16_CB_NORM")) == "0");
    if (want_cb_norm && (isa_.count("q4e_moe_combine_hc_norm_bf16_gaudi2") ||
                         std::filesystem::exists(tpc_dir + "/q4e_moe_combine_hc_norm_bf16_gaudi2.o"))) {
        if (!isa_.count("q4e_moe_combine_hc_norm_bf16_gaudi2"))
            isa_["q4e_moe_combine_hc_norm_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_moe_combine_hc_norm_bf16_gaudi2.o");
        v16_fuse_cb_norm_ = true;
    }

    // Optional fused HC mix + FP8 E4M3 row-quant (eliminates up to 97 row_quant_f8 launches + SOB barriers!)
    const bool want_hc_q8 = !(std::getenv("G2E_Q4E_V16_HC_Q8") && std::string(std::getenv("G2E_Q4E_V16_HC_Q8")) == "0");
    if (want_hc_q8 && (isa_.count("q4e_hc_mix_q8_bf16_gaudi2") ||
                       std::filesystem::exists(tpc_dir + "/q4e_hc_mix_q8_bf16_gaudi2.o"))) {
        if (!isa_.count("q4e_hc_mix_q8_bf16_gaudi2"))
            isa_["q4e_hc_mix_q8_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_hc_mix_q8_bf16_gaudi2.o");
        v16_fuse_hc_q8_ = true;
    }

    // Optional fused FP8 rescale + HC inject/norm + QSA gate-quant + GDN f8s (eliminates 96 launches/rd!)
    const bool want_f8s = !(std::getenv("G2E_Q4E_V16_F8S") && std::string(std::getenv("G2E_Q4E_V16_F8S")) == "0");
    static const char* kF8sKernels[] = {
        "q4e_hc_inject_norm_f8s_bf16_gaudi2",
        "q4e_qsa_gate_v8_q8_bf16_gaudi2",
        "q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2",
        "q4e_gdn_chunk16_solve_f8s_bf16_gaudi2",
    };
    if (want_f8s) {
        bool ok_f8s = true;
        for (const char* k : kF8sKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_f8s = false; break; }
        }
        if (ok_f8s) {
            for (const char* k : kF8sKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            v16_fuse_f8s_ = true;
        }
    }

    // Optional fast QSA indexer-K-only commit (5x faster Commit16, removes acc from commit plan cache key!)
    if (isa_.count("q4e_qsa_idx_commit_bf16_gaudi2") ||
        std::filesystem::exists(tpc_dir + "/q4e_qsa_idx_commit_bf16_gaudi2.o")) {
        if (!isa_.count("q4e_qsa_idx_commit_bf16_gaudi2"))
            isa_["q4e_qsa_idx_commit_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_qsa_idx_commit_bf16_gaudi2.o");
        v16_fast_qsa_commit_ = true;
    }
    if (!isa_.count("q4e_gdn_ba_v8_bf16_gaudi2") &&
        std::filesystem::exists(tpc_dir + "/q4e_gdn_ba_v8_bf16_gaudi2.o")) {
        isa_["q4e_gdn_ba_v8_bf16_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_gdn_ba_v8_bf16_gaudi2.o");
    }
    if (!isa_.count("q4e_gdn_conv_rank16_commit_f32_gaudi2") &&
        std::filesystem::exists(tpc_dir + "/q4e_gdn_conv_rank16_commit_f32_gaudi2.o")) {
        isa_["q4e_gdn_conv_rank16_commit_f32_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_gdn_conv_rank16_commit_f32_gaudi2.o");
    }

    // Optional O(1) Long-Context Sparse Tree QSA (enables full 16-node 0Tr-FGCB-Tree at pos > 2048 up to 64K+!)
    const bool want_stree = !(std::getenv("G2E_Q4E_V16_SPARSE_TREE") && std::string(std::getenv("G2E_Q4E_V16_SPARSE_TREE")) == "0");
    static const char* kSTreeKernels[] = {
        "q4e_qsa_idx_qonly_bf16_gaudi2",
        "q4e_qsa_score_v16_max_gaudi2",
        "q4e_qsa_union_topk_v16_gaudi2",
        "q4e_qsa_gather_kv_v16_tree_bf16_gaudi2",
        "q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2",
    };
    if (want_stree) {
        bool ok_st = true;
        for (const char* k : kSTreeKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_st = false; break; }
        }
        if (ok_st) {
            for (const char* k : kSTreeKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            v16_sparse_tree_ = true;
            const bool want_utk_par = !(std::getenv("G2E_Q4E_UTK_PAR") && std::string(std::getenv("G2E_Q4E_UTK_PAR")) == "0");
            static const char* kUtkPar[] = {
                "q4e_qsa_utk_hist_gaudi2",
                "q4e_qsa_utk_reduce_gaudi2",
                "q4e_qsa_utk_scatter_gaudi2",
                "q4e_qsa_utk_merge_gaudi2",
            };
            if (want_utk_par) {
                bool ok_up = true;
                for (const char* k : kUtkPar) {
                    if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_up = false; break; }
                }
                if (ok_up) {
                    for (const char* k : kUtkPar) {
                        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
                    }
                    if (!utk_scr_addr_) {
                        if (sram_scratch_ && (15ull << 20) + kUtkScrBytes <= (16ull << 20) &&
                            (15ull << 20) + kUtkScrBytes <= rt_->sram_usable()) {
                            utk_scr_addr_ = al256_16(rt_->sram_base() + (15ull << 20));
                        } else {
                            if (!utk_scr_.address()) utk_scr_ = DeviceBuffer(m_.dev_, kUtkScrBytes);
                            utk_scr_addr_ = utk_scr_.address();
                        }
                    }
                    utk_par_ready_ = true;
                }
            }
        }
    }

    // Optional Hybrid Heavy-MME (p_bgt16_f8b / p_bdt16_f8b with B13=6 ping-pong in [8.5..46.0 MiB) SRAM) + Unified LPT m12 Light-TPC MoE!
    const bool want_hyb = v16_moe_f8_ && hyb_sram_ready_ &&
                          !(std::getenv("G2E_Q4E_V16_HYB_MOE") && std::string(std::getenv("G2E_Q4E_V16_HYB_MOE")) == "0");
    static const char* kHybKernels[] = {
        "q4e_moe_plan_hyb_gaudi2",
        "q4e_pf_deq_sram_f8_gaudi2",
        "q4e_v16_hmoe_gather_f8_gaudi2",
        "q4e_v16_hmoe_swiglu_f8_gaudi2",
        "q4e_v16_hmoe_scatter_gaudi2",
        "q4e_moe_up_f8_m1_row_gaudi2",
        "q4e_moe_up_f8_m2_row_gaudi2",
        "q4e_moe_up_f8_m4_row_gaudi2",
        "q4e_row_quant_f8_gaudi2",
    };
    if (want_hyb) {
        bool ok_hyb = true;
        for (const char* k : kHybKernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_hyb = false; break; }
        }
        for (const char* n : {"p_bgt16_f8b", "p_bdt16_f8b"}) {
            if (!mme_.count(n) && !std::filesystem::exists(mme_dir + "/" + n)) { ok_hyb = false; break; }
        }
        if (ok_hyb) {
            for (const char* k : kHybKernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            for (const char* n : {"p_bgt16_f8b", "p_bdt16_f8b"}) {
                if (!mme_.count(n)) mme_[n] = MmeTemplate::load_dir(mme_dir + "/" + n);
            }
            v16_hyb_moe_ = true;
            const bool want_m12 = !(std::getenv("G2E_Q4E_V16_HYB_M12") && std::string(std::getenv("G2E_Q4E_V16_HYB_M12")) == "0");
            static const char* kM12Kernels[] = {
                "q4e_moe_plan_m12_gaudi2",
                "q4e_moe_up_f8_m12_row_gaudi2",
                "q4e_moe_dn_f8_m12_gaudi2",
            };
            bool ok_m12 = want_m12;
            for (const char* k : kM12Kernels) {
                if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_m12 = false; break; }
            }
            if (ok_m12) {
                for (const char* k : kM12Kernels) {
                    if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
                }
                v16_hyb_m12_ = true;
            }
        }
    }

    // Optional zero-extra-launch fused HC FP8 (opt-in via G2E_Q4E_HC_FP8=1; BF16 HC is faster & 100% lossless!)
    const bool dec_f8_on = !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
    const bool want_hc_f8 = dec_f8_on && fp8_dense_ready_ && v16_fuse_cb_norm_ && v16_fuse_hc_q8_ && v16_fuse_f8s_ &&
                            mme_.count("v16_hc_down_f8") && mme_.count("v16_hc_up_f8") &&
                            (std::getenv("G2E_Q4E_HC_FP8") && std::string(std::getenv("G2E_Q4E_HC_FP8")) == "1");
    if (want_hc_f8) {
        static const char* kHcF8Kernels[] = {
            "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
            "q4e_hc_mix_q8_f8s_bf16_gaudi2",
            "q4e_moe_combine_hc_norm_q8_bf16_gaudi2",
            "q4e_hc_inject_norm_f8s_q8_bf16_gaudi2",
        };
        bool ok_hcf8 = true;
        for (const char* k : kHcF8Kernels) {
            if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) { ok_hcf8 = false; break; }
        }
        if (ok_hcf8) {
            for (const char* k : kHcF8Kernels) {
                if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
            }
            v16_fuse_hc_f8_ = true;
        }
    }

    const auto& c = m_.cfg_;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t F = c.moe_inter, J = c.topk, E = c.experts;
    const uint64_t Cg = c.gdn_conv_channels();
    const uint64_t QKV_IDX_W = NH * 2 * D + 2 * KV * D + (c.indexer_heads + 1) * c.indexer_dim;
    const uint64_t MAX_NB = std::max<uint64_t>(1024, m_.max_ctx_ / c.indexer_compress);

    // Allocate ~9.70 MiB T=16 scratch at SRAM offset 5.00 MiB (past T=1 s_ [0..4.89 MiB) & v16_hyb_.a..h_slot [0..4.52 MiB)!):
    //   Block A [5.00 .. ~8.07 MiB): ALL tensors live across MoE (< 8.50 MiB where v16_hyb_.w0 starts -> ZERO overlap!)
    //   Block B [8.07 .. ~14.70 MiB): PLE / GDN / QSA Attention ONLY (100% dead during MoE; < 16 MiB DFlash2/b2x8 sel_k1!)
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256_16(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    // Block A: live across MoE (~3.07 MiB -> ends at ~8.07 MiB < 8.50 MiB!)
    v16_.h0          = take(kV16 * HC_H * 2);
    v16_.h1          = take(kV16 * HC_H * 2);
    v16_.hn          = take(kV16 * HC_H * 2);
    v16_.hc_d0       = take(kV16 * R * 2);
    v16_.hc_d1       = take(kV16 * R * 2);
    v16_.hc_u        = take(kV16 * HC_H * 2);
    v16_.x_in        = take(kV16 * H * 2);
    v16_.inj_raw     = take(kV16 * c.hc_count * 2);
    v16_.mlp_gsh     = take(kV16 * (E + 2 * F) * 2);
    v16_.mlp_sh_gate = take(kV16 * 2);
    v16_.mlp_sh_act  = take(kV16 * F * 2);
    v16_.mlp_sh_dn   = take(kV16 * H * 2);
    v16_.mlp_idx     = take(kV16 * J * 4);
    v16_.mlp_rw      = take(kV16 * J * 4);
    v16_.u_exp       = take(161 * 4);
    v16_.u_cnt       = take(160 * 4);
    v16_.u_tok       = take(16 * 160 * 4);
    v16_.u_slot      = take(16 * 160 * 4);
    v16_.u_m1        = take(161 * 4);
    v16_.u_m2        = take(161 * 4);
    v16_.u_mN        = take(161 * 4);
    v16_.mlp_act     = take(kV16 * J * F * 2);
    v16_.mlp_act_f8  = take(kV16 * J * (F / 128) * 256);
    v16_.mlp_act_sc  = take(kV16 * J * (F / 128) * 64 * 4);
    v16_.mlp_ys      = take(kV16 * J * H * 2);
    v16_.xq_f8       = take(kV16 * HC_H);
    v16_.xq_sc       = take(kV16 * 192 * 4);
    const uint64_t live_moe_bytes = at;
    // Block B: dead during MoE (~6.63 MiB -> ends at ~14.70 MiB < 16 MiB!)
    v16_.ple_k       = take(kV16 * HC_H * 2);
    v16_.ple_v       = take(kV16 * H * 2);
    v16_.ple_kn      = take(kV16 * HC_H * 2);
    v16_.ple_qn      = take(kV16 * HC_H * 2);
    v16_.ple_gv      = take(kV16 * HC_H * 2);
    v16_.gdn_qkvz    = take(kV16 * (Cg + c.lin_v_heads * c.lin_v_dim) * 2);
    v16_.gdn_pr      = take(c.lin_v_heads * 32 * c.lin_v_dim * 4);
    v16_.attn_gated  = take(kV16 * NH * D * 2);
    v16_.y_out       = take(kV16 * H * 2);
    v16_.qsa_q       = take(kV16 * NH * D * 2);
    v16_.qsa_qkv     = take(kV16 * NH * D * 2);
    v16_.qsa_gate    = take(kV16 * NH * D * 2);
    v16_.qsa_k_new   = take(kV16 * KV * D * 2);
    v16_.qsa_v_new   = take(kV16 * KV * D * 2);
    v16_.qsa_idx_q   = take(kV16 * c.indexer_heads * c.indexer_dim * 2);
    v16_.qsa_sc      = take(KV * kV16 * (NH / KV) * 2048 * 2);
    v16_.qsa_probs   = take(KV * kV16 * (NH / KV) * 2048 * 2);
    v16_.qsa_pv      = take(kV16 * NH * D * 2);

    const uint64_t sram_off = 5ull << 20;  // 5.00 MiB (past T=1's 4.89 MiB and v16_hyb_.a..h_slot's 4.52 MiB!)
    if (sram_off + live_moe_bytes > (8704ull << 10)) {
        v16_hyb_moe_ = false;
        v16_hyb_m12_ = false;
    }
    uint64_t base = 0;
    bool on_sram = false;
    if (sram_scratch_ && sram_off + at <= (16ull << 20) && sram_off + at <= rt_->sram_usable()) {
        base = al256_16(rt_->sram_base() + sram_off);
        on_sram = true;
    } else {
        v16_scratch_hbm_ = DeviceBuffer(m_.dev_, at);
        base = v16_scratch_hbm_.address();
    }
    for (uint64_t* f : {
             &v16_.h0, &v16_.h1, &v16_.hn, &v16_.hc_d0, &v16_.hc_d1, &v16_.hc_u, &v16_.x_in, &v16_.inj_raw,
             &v16_.ple_k, &v16_.ple_v, &v16_.ple_kn, &v16_.ple_qn, &v16_.ple_gv,
             &v16_.gdn_qkvz, &v16_.gdn_pr, &v16_.attn_gated, &v16_.y_out,
             &v16_.qsa_q, &v16_.qsa_qkv, &v16_.qsa_gate, &v16_.qsa_k_new, &v16_.qsa_v_new,
             &v16_.qsa_idx_q, &v16_.qsa_sc, &v16_.qsa_probs, &v16_.qsa_pv,
             &v16_.mlp_gsh, &v16_.mlp_sh_gate, &v16_.mlp_sh_act, &v16_.mlp_sh_dn,
             &v16_.mlp_idx, &v16_.mlp_rw, &v16_.u_exp, &v16_.u_cnt, &v16_.u_tok, &v16_.u_slot,
             &v16_.u_m1, &v16_.u_m2, &v16_.u_mN,
             &v16_.mlp_act, &v16_.mlp_act_f8, &v16_.mlp_act_sc, &v16_.mlp_ys, &v16_.xq_f8, &v16_.xq_sc}) {
        *f += base;
    }

    // Persistent HBM commit & output buffers (~48 MiB total)
    v16_ctrl_dev_    = DeviceBuffer(m_.dev_, al256_16(kV16CtrlBytes));
    v16_ple_gvn_     = DeviceBuffer(m_.dev_, kV16 * HC_H * 2);
    v16_gdn_qkv_c_   = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV16 * Cg * 2);
    v16_gdn_raw_     = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV16 * Cg * 2);
    v16_gdn_ba_      = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * kV16 * 2 * c.lin_v_heads * 2);
    v16_gdn_kq_      = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 32 * c.lin_k_dim * 4);
    v16_gdn_u_       = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 16 * c.lin_v_dim * 4);
    v16_gdn_meta_    = DeviceBuffer(m_.dev_, uint64_t(m_.n_gdn_) * c.lin_v_heads * 1152 * 4);
    v16_qsa_qkv_idx_ = DeviceBuffer(m_.dev_, uint64_t(m_.n_qsa_) * kV16 * QKV_IDX_W * 2);
    v16_idx_sc_      = DeviceBuffer(m_.dev_, kV16 * c.indexer_heads * MAX_NB * 4);
    v16_bsc_         = DeviceBuffer(m_.dev_, kV16 * MAX_NB * 4);
    v16_logits_dev_  = DeviceBuffer(m_.dev_, kV16 * c.vocab * 4);
    v16_am_dev_      = DeviceBuffer(m_.dev_, 1024);
    static const bool want_tk64 = !(std::getenv("G2E_Q4E_TOPK64") && std::string(std::getenv("G2E_Q4E_TOPK64")) == "0");
    static const bool lm_f8_en  = !(std::getenv("G2E_Q4E_LMHEAD_FP8") && std::string(std::getenv("G2E_Q4E_LMHEAD_FP8")) == "0");
    if (want_tk64 && lm_f8_en && fp8_dense_ready_ && mme_.count("v16_lmhead_f8") &&
        lm_w_scale_host_.size() == c.vocab &&
        (isa_.count("q4e_topk64_part_f8s_gaudi2") || std::filesystem::exists(tpc_dir + "/q4e_topk64_part_f8s_gaudi2.o"))) {
        if (!isa_.count("q4e_topk64_part_f8s_gaudi2"))
            isa_["q4e_topk64_part_f8s_gaudi2"] = rt_->load_tpc_elf(tpc_dir + "/q4e_topk64_part_f8s_gaudi2.o");
        v16_topk_dev_ = DeviceBuffer(m_.dev_, (256ull + 256ull + 64ull) * 3ull * kV16 * 4ull);
        v16_topk64_ready_ = true;
    }
    if (!(sram_scratch_ && (21ull << 20) <= rt_->sram_usable())) {
        b2x8_sel_kv_ = DeviceBuffer(m_.dev_, 2ull * 2 * 2048 * D * 2 + 4096);
    }
    v16_ctrl_host_.assign(kV16CtrlBytes, 0);

    v16_ready_ = true;
    std::fprintf(stderr, "[q4e_v16] ready (%s %.2f MiB, moe=%s, cb_norm=%d, hc_q8=%d, hc_f8=%d, f8s=%d, qcom=%d, stree=%d, fp8_dense=%d, tk64=%d)\n",
                 on_sram ? "SRAM" : "HBM", double(at) / double(1ull << 20),
                 v16_hyb_moe_ ? (v16_hyb_m12_ ? "hybrid-m12-b6" : "hybrid-mme+tpc") : (v16_moe_f8_ ? "mxfp8-3q" : "u4-3q"),
                 v16_fuse_cb_norm_ ? 1 : 0, v16_fuse_hc_q8_ ? 1 : 0, v16_fuse_hc_f8_ ? 1 : 0, v16_fuse_f8s_ ? 1 : 0,
                 v16_fast_qsa_commit_ ? 1 : 0, v16_sparse_tree_ ? 1 : 0, fp8_dense_ready_ ? 1 : 0, v16_topk64_ready_ ? 1 : 0);
}

uint32_t Qwen4ExpDirect::v16_append_hc_read(DirectPlan& P, int& nsob, uint64_t h_in, const std::string& w_pref,
                                            int wait_sob, uint32_t wait_tgt, int sig_x, bool with_inj,
                                            bool skip_norm, bool quant_f8, bool write_bf16) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(w_pref + part).offset; };
    const uint32_t HC_H = c.hc_hidden(), R = c.hc_lowrank, H = c.hidden;
    const auto bf = DType::BF16, f32 = DType::F32;
    const auto seps = v16srf(c.eps);

    if (v16_fuse_hc_f8_) {
        int dn_wait = wait_sob;
        uint32_t dn_tgt = wait_tgt;
        if (!skip_norm) {
            const int s_hn = nsob++;
            {
                const DirectTpcTensor t[] = {v16tt(h_in, bf, {HC_H, kV16}), v16tt(W("norm"), bf, {HC_H}), v16tt(v16_.hn, bf, {HC_H, kV16})};
                P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24, wait_sob, wait_tgt, s_hn);
            }
            const int s_hq = nsob++;
            {
                const DirectTpcTensor t[] = {v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_hn, 24, s_hq);
            }
            dn_wait = s_hq;
            dn_tgt  = kV16;
        }
        const int s_d0 = nsob++;
        const auto& t_dn = mme_.at("v16_hc_down_f8");
        P.add_mme(t_dn, v16_.xq_f8, fp8_q_addr(w_pref + "down"), v16_.hc_d0, 0, dn_wait, dn_tgt, s_d0);
        uint32_t d0_cnt = t_dn.signal_count;
        if (with_inj) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(W("inj"), bf, {HC_H, c.hc_count}), v16tt(v16_.inj_raw, bf, {c.hc_count * kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_inj_v8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, dn_wait, dn_tgt, s_d0);
            d0_cnt += 1;
        }
        const int s_d1 = nsob++;
        constexpr uint32_t kSiluTpcs = (kV16 + 3u) / 4u;
        {
            const uint32_t R_pad = (R + 127u) & ~127u;
            const DirectTpcTensor t[] = {
                v16tt(v16_.hc_d0, bf, {R, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(w_pref + "down"), f32, {R_pad}),
                v16tt(v16_.xq_f8, DType::F8, {R, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), t, {}, {kSiluTpcs, 1, 1, 1, 1}, 0, kSiluTpcs, s_d0, d0_cnt, s_d1);
        }
        const int s_u = nsob++;
        const auto& t_up = mme_.at("v16_hc_up_f8");
        P.add_mme(t_up, v16_.xq_f8, fp8_q_addr(w_pref + "up"), v16_.hc_u, 0, s_d1, kSiluTpcs, s_u);
        {
            const int32_t wb = (write_bf16 || !quant_f8) ? 1 : 0;
            const DirectTpcTensor t[] = {
                v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(v16_.hc_u, bf, {HC_H, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_snat_bf16_addr(w_pref + "up"), bf, {HC_H}),
                v16tt(v16_.x_in, bf, {H, kV16}),
                v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), t, v16srf(wb), {kV16, 1, 1, 1, 1}, 0, kV16,
                           s_u, t_up.signal_count, sig_x);
        }
        return kV16;
    }
    static const bool hc_f8 = false;

    int dn_wait = wait_sob;
    uint32_t dn_tgt = wait_tgt;
    if (!skip_norm) {
        const int s_hn = nsob++;
        const DirectTpcTensor t[] = {v16tt(h_in, bf, {HC_H, kV16}), v16tt(W("norm"), bf, {HC_H}), v16tt(v16_.hn, bf, {HC_H, kV16})};
        P.add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24, wait_sob, wait_tgt, s_hn);
        dn_wait = s_hn;
        dn_tgt = 24;
    }

    const int s_d0 = nsob++;
    uint32_t d0_cnt = 0;
    if (hc_f8 && fp8_dense_ready_ && mme_.count("v16_hc_down_f8")) {
        const int s_q = nsob++;
        {
            const DirectTpcTensor t[] = {v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, dn_wait, dn_tgt, s_q);
        }
        const int s_m = nsob++;
        const auto& t_dn = mme_.at("v16_hc_down_f8");
        P.add_mme(t_dn, v16_.xq_f8, fp8_q_addr(w_pref + "down"), v16_.hc_d0, 0, s_q, kV16, s_m);
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.hc_d0, bf, {R, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(w_pref + "down"), f32, {R}), v16tt(v16_.hc_d0, bf, {R, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {((R + 127) / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                           s_m, t_dn.signal_count, s_d0);
        }
        d0_cnt = 24;
    } else {
        const auto& t_dn = mme_.at("v16_hc_down");
        P.add_mme(t_dn, v16_.hn, W("down"), v16_.hc_d0, 0, dn_wait, dn_tgt, s_d0);
        d0_cnt = t_dn.signal_count;
    }
    if (with_inj) {
        // 1-TPC N=4 hc_inj (~5 us, single 128B store -> 0 RMW races!), 100% overlapped with v16_hc_down MME!
        const DirectTpcTensor t[] = {
            v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(W("inj"), bf, {HC_H, c.hc_count}), v16tt(v16_.inj_raw, bf, {c.hc_count * kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_inj_v8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, dn_wait, dn_tgt, s_d0);
        d0_cnt += 1;
    }

    const int s_d1 = nsob++;
    {
        const DirectTpcTensor t[] = {v16tt(v16_.hc_d0, bf, {R, kV16}), v16tt(v16_.hc_d1, bf, {R, kV16})};
        P.add_tpc_grid(isa_.at("q4e_hc_silu_qtr_bf16_gaudi2"), t, {}, {3 * kV16, 1, 1, 1, 1}, 0, 24, s_d0, d0_cnt, s_d1);
    }

    const int s_u = nsob++;
    uint32_t u_cnt = 0;
    if (hc_f8 && fp8_dense_ready_ && mme_.count("v16_hc_up_f8")) {
        const int s_q = nsob++;
        {
            const DirectTpcTensor t[] = {v16tt(v16_.hc_d1, bf, {R, kV16}), v16tt(v16_.xq_f8, DType::F8, {R, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_d1, 24, s_q);
        }
        const int s_m = nsob++;
        const auto& t_up = mme_.at("v16_hc_up_f8");
        P.add_mme(t_up, v16_.xq_f8, fp8_q_addr(w_pref + "up"), v16_.hc_u, 0, s_q, kV16, s_m);
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.hc_u, bf, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(w_pref + "up"), f32, {HC_H}), v16tt(v16_.hc_u, bf, {HC_H, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(HC_H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                           s_m, t_up.signal_count, s_u);
        }
        u_cnt = 24;
    } else {
        const auto& t_up = mme_.at("v16_hc_up");
        P.add_mme(t_up, v16_.hc_d1, W("up"), v16_.hc_u, 0, s_d1, 24, s_u);
        u_cnt = t_up.signal_count;
    }

    if (quant_f8 && v16_fuse_hc_q8_) {
        const int32_t wb = write_bf16 ? 1 : 0;
        const DirectTpcTensor t[] = {
            v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(v16_.hc_u, bf, {HC_H, kV16}),
            v16tt(v16_.x_in, bf, {H, kV16}),
            v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_hc_mix_q8_bf16_gaudi2"), t, v16srf(wb), {kV16, 1, 1, 1, 1}, 0, kV16,
                       s_u, u_cnt, sig_x);
        return kV16;
    }
    {
        const DirectTpcTensor t[] = {v16tt(v16_.hn, bf, {HC_H, kV16}), v16tt(v16_.hc_u, bf, {HC_H, kV16}), v16tt(v16_.x_in, bf, {H, kV16})};
        P.add_tpc_grid(isa_.at("q4e_hc_mix_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24, s_u, u_cnt, sig_x);
    }
    return 24u;
}

uint32_t Qwen4ExpDirect::v16_append_moe(DirectPlan& P, int& nsob, uint32_t L, uint64_t h_mid, uint64_t h_out,
                                        int wait_sob, uint32_t wait_tgt, int final_sig, bool norm_ready) {
    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), F = c.moe_inter, E = c.experts, J = c.topk;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;

    const int s_xm = nsob++;
    const bool fused_m_q8 = v16_hyb_moe_ && v16_fuse_hc_q8_;
    const uint32_t xm_cnt = v16_append_hc_read(P, nsob, h_mid, Lw16(L, "mhc."), wait_sob, wait_tgt, s_xm, true,
                                               norm_ready, fused_m_q8, true);

    // Keep mlp.gate_sh in exact BF16 for 100% lossless top-10 expert routing; overlap sh_gate (+ quant_f8 if unfused)!
    const int s_gsh = nsob++;
    const auto& t_gsh = mme_.at("v16_mlp_gsh");
    P.add_mme(t_gsh, v16_.x_in, W("mlp.gate_sh"), v16_.mlp_gsh, 0, s_xm, xm_cnt, s_gsh);
    {
        const DirectTpcTensor t[] = {
            v16tt(v16_.x_in, bf, {H, kV16}), v16tt(W("mlp.sh_gate"), bf, {H, 1}), v16tt(v16_.mlp_sh_gate, bf, {kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_mlp_shg_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_xm, xm_cnt, s_gsh);
    }
    uint32_t gsh_cnt = t_gsh.signal_count + 1;
    if (v16_hyb_moe_) {
        if (!fused_m_q8) {
            const DirectTpcTensor tq[] = {
                v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {kV16, 1, 1, 1, 1}, 0, kV16, -1, 0, s_gsh);
            gsh_cnt += kV16;
        }
    } else if (v16_moe_f8_) {
        const DirectTpcTensor tq[] = {
            v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {192, kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_blk16_quant_f8_gaudi2"), tq, {}, {kV16, 1, 1, 1, 1}, 0, kV16, -1, 0, s_gsh);
        gsh_cnt += kV16;
    }

    // Shared expert branch (overlapped with deduplicated NVFP4 routed branch on disjoint TPCs 0..7 vs 8..23!)
    const int s_sha = nsob++;
    const int s_moe = nsob++;
    {
        const DirectTpcTensor t[] = {v16tt(v16_.mlp_gsh, bf, {E + 2 * F, kV16}), v16tt(v16_.mlp_sh_act, bf, {F, kV16})};
        P.add_tpc_grid(isa_.at("q4e_sh_act_bf16_gaudi2"), t, {}, {F / 128, kV16, 1, 1, 1}, 1, 8u, s_gsh, gsh_cnt, s_sha);
    }
    const auto& t_shdn = mme_.at("v16_mlp_shdn");
    P.add_mme(t_shdn, v16_.mlp_sh_act, W("mlp.sh_dn"), v16_.mlp_sh_dn, 0, s_sha, 8u, s_moe);

    const int s_rt = nsob++;
    {
        const DirectTpcTensor t[] = {
            v16tt(v16_.mlp_gsh, bf, {E + 2 * F, kV16}), v16tt(v16_.mlp_idx, i32, {J, kV16}), v16tt(v16_.mlp_rw, f32, {J, kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_route512_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, -1, 0, s_rt,
                       0xf, {}, 0, {}, 8u);
    }

    uint32_t moe_wait_cnt = t_shdn.signal_count + 72;
    if (v16_hyb_moe_ && v16_hyb_m12_) {
        // Unified LPT Hybrid-MME (B13=6 ping-pong w13 + single-shot <=24 w2 in [8.5..46.0 MiB) SRAM)
        // + 1-launch LPT Light-TPC V2 (m2+m1), or PureTPC-m12 V2 when h_max == 0!
        static const uint32_t h_max = []() {
            const char* e = std::getenv("G2E_Q4E_V16_HYB_HMAX");
            int v = (e && *e) ? std::atoi(e) : 12;
            if (v <= 0) return 0u;
            v = std::clamp(v, 6, 36);
            return uint32_t(((v + 5) / 6) * 6);
        }();
        static const uint32_t h_min = []() {
            const char* e = std::getenv("G2E_Q4E_V16_HYB_HMIN");
            return uint32_t(std::clamp((e && *e) ? std::atoi(e) : 2, 1, 8));
        }();

        const int s_pl = nsob++;
        {
            const DirectTpcTensor tp[] = {
                v16tt(v16_.mlp_idx, i32, {J * kV16}),
                v16tt(v16_hyb_.h_exp, i32, {36}), v16tt(v16_hyb_.h_cnt, i32, {36}),
                v16tt(v16_hyb_.h_tok, i32, {16, 36}), v16tt(v16_hyb_.h_slot, i32, {16, 36}),
                v16tt(v16_.u_exp, i32, {161}), v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_m2, i32, {161}),
            };
            const std::vector<uint32_t> sp = {h_max, h_min};
            P.add_tpc_grid(isa_.at("q4e_moe_plan_m12_gaudi2"), tp, sp, {1, 1, 1, 1, 1}, 0, 1, s_rt, kV16, s_pl);
        }
        if (h_max == 0u) {
            const int s_up = nsob++;
            {
                const DirectTpcTensor tu[] = {
                    v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(W("w13.g"), f32, {2, E}),
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_up);
            }
            {
                const DirectTpcTensor td[] = {
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                    v16tt(v16_.u_m2, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                    v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, s_up, 24, s_moe);
            }
            moe_wait_cnt = t_shdn.signal_count + 24u;
        } else {
            constexpr uint32_t kB13 = 6u;
            const uint32_t nb_h = h_max / kB13;
            const auto& m_bgt16 = mme_.at("p_bgt16_f8b");
            const auto& m_bdt16 = mme_.at("p_bdt16_f8b");
            const uint64_t deq_isa = isa_.at("q4e_pf_deq_sram_f8_gaudi2");

            const int s_gat = nsob++;
            {
                const DirectTpcTensor tg[] = {
                    v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}), v16tt(v16_hyb_.h_tok, i32, {16, 36}),
                    v16tt(v16_hyb_.a, f8, {H, 16, 36}), v16tt(v16_hyb_.xsc, f32, {64, 16, 36}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_gather_f8_gaudi2"), tg, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_gat);
            }
            const std::vector<uint32_t> ks0 = {0u};
            const uint64_t wbuf[2] = {v16_hyb_.w0, v16_hyb_.w1};
            int d_sob[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            int m_sob[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
            for (uint32_t b = 0; b < nb_h; ++b) { d_sob[b] = nsob++; m_sob[b] = nsob++; }
            const int last_w13_msob = m_sob[nb_h - 1];
            const uint32_t last_w13_mcnt = kB13 * m_bgt16.signal_count;
            const uint32_t up_after_b = std::min<uint32_t>(1u, nb_h - 1u);
            for (uint32_t b = 0; b < nb_h; ++b) {
                const int ws = (b == 0) ? s_gat : (b >= 2 ? m_sob[b - 2] : -1);
                const uint32_t wt = (b == 0) ? 24u : (b >= 2 ? (kB13 * m_bgt16.signal_count) : 0u);
                const DirectTpcTensor td[] = {
                    v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(v16_hyb_.h_exp + uint64_t(b) * kB13 * 4, i32, {kB13}), v16tt(wbuf[b & 1], f8, {2 * F, H, kB13}),
                };
                P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, ws, wt, d_sob[b]);
                for (uint32_t i = 0; i < kB13; ++i) {
                    const uint32_t hi = b * kB13 + i;
                    P.add_mme(m_bgt16, v16_hyb_.a + uint64_t(hi) * 16 * H,
                              wbuf[b & 1] + uint64_t(i) * (2 * F) * H,
                              v16_hyb_.c + uint64_t(hi) * 16 * (2 * F) * 2, 0,
                              (i == 0) ? d_sob[b] : -1, (i == 0) ? 24 : 0, m_sob[b]);
                }
                if (b == up_after_b) {
                    // Launch 1-shot LPT up_m12 IMMEDIATELY after w0/w1 are filled so TPC overlaps MME[0..1]
                    // and completely hides ping-pong wait before b=2!
                    const DirectTpcTensor tu[] = {
                        v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                        v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                        v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                        v16tt(W("w13.g"), f32, {2, E}),
                        v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                    };
                    P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, last_w13_msob);
                }
            }
            const int s_hsw = nsob++;
            {
                const DirectTpcTensor ts[] = {
                    v16tt(v16_hyb_.c, bf, {2 * F, 16, 36}), v16tt(v16_hyb_.xsc, f32, {64, 16, 36}),
                    v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}),
                    v16tt(W("w13.g"), f32, {2, E}),
                    v16tt(v16_hyb_.a, f8, {F, 16, 36}), v16tt(v16_hyb_.asc, f32, {64, 16, 36}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_swiglu_f8_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24,
                               last_w13_msob, last_w13_mcnt + 24u, s_hsw);
            }
            const uint32_t w2_b = (h_max <= 24u) ? h_max : 12u;
            const uint32_t nb2  = (h_max + w2_b - 1u) / w2_b;
            int d2_sob[4] = {-1, -1, -1, -1}, m2_sob[4] = {-1, -1, -1, -1};
            uint32_t last_cnt2 = 0;
            for (uint32_t b = 0; b < nb2; ++b) {
                const uint32_t cnt_b = std::min(w2_b, h_max - b * w2_b);
                last_cnt2 = cnt_b;
                d2_sob[b] = nsob++;
                const int ws = (b == 0) ? s_hsw : (b >= 2 ? m2_sob[b - 2] : -1);
                const uint32_t wt = (b == 0) ? 24u : (b >= 2 ? (w2_b * m_bdt16.signal_count) : 0u);
                const DirectTpcTensor td[] = {
                    v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                    v16tt(v16_hyb_.h_exp + uint64_t(b) * w2_b * 4, i32, {cnt_b}), v16tt(wbuf[b & 1], f8, {H, F, cnt_b}),
                };
                P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, ws, wt, d2_sob[b]);
                m2_sob[b] = nsob++;
                for (uint32_t i = 0; i < cnt_b; ++i) {
                    const uint32_t hi = b * w2_b + i;
                    P.add_mme(m_bdt16, v16_hyb_.a + uint64_t(hi) * 16 * F,
                              wbuf[b & 1] + uint64_t(i) * H * F,
                              v16_hyb_.c + uint64_t(hi) * 16 * H * 2, 0,
                              (i == 0) ? d2_sob[b] : -1, (i == 0) ? 24 : 0, m2_sob[b]);
                }
            }
            {
                const DirectTpcTensor td[] = {
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                    v16tt(v16_.u_m2, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                    v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, s_moe);
            }
            {
                const DirectTpcTensor tsc[] = {
                    v16tt(v16_hyb_.c, bf, {H, 16, 36}), v16tt(v16_hyb_.asc, f32, {64, 16, 36}),
                    v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}),
                    v16tt(v16_hyb_.h_tok, i32, {16, 36}), v16tt(v16_hyb_.h_slot, i32, {16, 36}),
                    v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at("q4e_v16_hmoe_scatter_gaudi2"), tsc, {}, {24, 1, 1, 1, 1}, 0, 24,
                               m2_sob[nb2 - 1], last_cnt2 * m_bdt16.signal_count, s_moe);
            }
            moe_wait_cnt = t_shdn.signal_count + 48u;
        }
    } else if (v16_hyb_moe_) {
        // Fallback Hybrid Heavy-MME (B13=4) + Light-TPC (m2/m1) with 24-TPC balanced hmoe_*!
        static const uint32_t h_max = []() {
            const char* e = std::getenv("G2E_Q4E_V16_HYB_HMAX");
            int v = (e && *e) ? std::atoi(e) : 12;
            v = std::clamp(v, 4, 16);
            return uint32_t((v / 4) * 4);
        }();
        static const uint32_t h_min = []() {
            const char* e = std::getenv("G2E_Q4E_V16_HYB_HMIN");
            return uint32_t(std::clamp((e && *e) ? std::atoi(e) : 2, 2, 8));
        }();
        static const bool no_m4 = !(std::getenv("G2E_Q4E_V16_HYB_NOM4") && std::string(std::getenv("G2E_Q4E_V16_HYB_NOM4")) == "0");
        const bool single_be8 = (h_max == 8u);
        const uint32_t nb_h = h_max / 4;
        const auto& m_bgt16 = mme_.at("p_bgt16_f8b");
        const auto& m_bdt16 = mme_.at("p_bdt16_f8b");
        const uint64_t deq_isa = isa_.at("q4e_pf_deq_sram_f8_gaudi2");

        const int s_pl = nsob++;
        {
            const DirectTpcTensor tp[] = {
                v16tt(v16_.mlp_idx, i32, {J * kV16}),
                v16tt(v16_hyb_.h_exp, i32, {16}), v16tt(v16_hyb_.h_cnt, i32, {16}),
                v16tt(v16_hyb_.h_tok, i32, {16, 16}), v16tt(v16_hyb_.h_slot, i32, {16, 16}),
                v16tt(v16_.u_exp, i32, {161}), v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_m2, i32, {161}), v16tt(v16_.u_mN, i32, {161}),
            };
            const int32_t h_min_arg = no_m4 ? -int32_t(h_min) : int32_t(h_min);
            const std::vector<uint32_t> sp = {h_max, uint32_t(h_min_arg)};
            P.add_tpc_grid(isa_.at("q4e_moe_plan_hyb_gaudi2"), tp, sp, {1, 1, 1, 1, 1}, 0, 1, s_rt, kV16, s_pl);
        }
        const int s_gat = nsob++;
        {
            const DirectTpcTensor tg[] = {
                v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}), v16tt(v16_hyb_.h_tok, i32, {16, 16}),
                v16tt(v16_hyb_.a, f8, {H, 16, 16}), v16tt(v16_hyb_.xsc, f32, {64, 16, 16}),
            };
            P.add_tpc_grid(isa_.at("q4e_v16_hmoe_gather_f8_gaudi2"), tg, {}, {24, 1, 1, 1, 1}, 0, 24, s_pl, 1, s_gat);
        }
        const std::vector<uint32_t> ks0 = {0u};
        const uint64_t wbuf[2] = {v16_hyb_.w0, v16_hyb_.w1};
        int last_w13_msob = -1;
        uint32_t last_w13_mcnt = 0;
        if (single_be8) {
            const int d0 = nsob++;
            const DirectTpcTensor td[] = {
                v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                v16tt(v16_hyb_.h_exp, i32, {8}), v16tt(v16_hyb_.w0, f8, {2 * F, H, 8}),
            };
            P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, s_gat, 24, d0);
            last_w13_msob = nsob++;
            for (uint32_t i = 0; i < 8; ++i) {
                P.add_mme(m_bgt16, v16_hyb_.a + uint64_t(i) * 16 * H,
                          v16_hyb_.w0 + uint64_t(i) * (2 * F) * H,
                          v16_hyb_.c + uint64_t(i) * 16 * (2 * F) * 2, 0,
                          (i == 0) ? d0 : -1, (i == 0) ? 24 : 0, last_w13_msob);
            }
            last_w13_mcnt = 8u * m_bgt16.signal_count;
        } else {
            int d_sob[4] = {-1, -1, -1, -1}, m_sob[4] = {-1, -1, -1, -1};
            for (uint32_t b = 0; b < nb_h; ++b) {
                d_sob[b] = nsob++;
                const int ws = (b == 0) ? s_gat : (b >= 2 ? m_sob[b - 2] : -1);
                const uint32_t wt = (b == 0) ? 24u : (b >= 2 ? (4u * m_bgt16.signal_count) : 0u);
                const DirectTpcTensor td[] = {
                    v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(v16_hyb_.h_exp + uint64_t(b) * 16, i32, {4}), v16tt(wbuf[b & 1], f8, {2 * F, H, 4}),
                };
                P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, ws, wt, d_sob[b]);
                m_sob[b] = nsob++;
                for (uint32_t i = 0; i < 4; ++i) {
                    const uint32_t hi = b * 4 + i;
                    P.add_mme(m_bgt16, v16_hyb_.a + uint64_t(hi) * 16 * H,
                              wbuf[b & 1] + uint64_t(i) * (2 * F) * H,
                              v16_hyb_.c + uint64_t(hi) * 16 * (2 * F) * 2, 0,
                              (i == 0) ? d_sob[b] : -1, (i == 0) ? 24 : 0, m_sob[b]);
                }
            }
            last_w13_msob = m_sob[nb_h - 1];
            last_w13_mcnt = 4u * m_bgt16.signal_count;
        }
        auto add_lu = [&](uint64_t q_addr, const char* kname) {
            const DirectTpcTensor tu[] = {
                v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                v16tt(W("w13.g"), f32, {2, E}),
                v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
            };
            P.add_tpc_grid(isa_.at(kname), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, last_w13_msob);
        };
        if (!no_m4) add_lu(v16_.u_mN, "q4e_moe_up_f8_m4_row_gaudi2");
        add_lu(v16_.u_m2, "q4e_moe_up_f8_m2_row_gaudi2");
        add_lu(v16_.u_m1, "q4e_moe_up_f8_m1_row_gaudi2");
        const uint32_t lup_cnt = no_m4 ? 48u : 72u;

        const int s_hsw = nsob++;
        {
            const DirectTpcTensor ts[] = {
                v16tt(v16_hyb_.c, bf, {2 * F, 16, 16}), v16tt(v16_hyb_.xsc, f32, {64, 16, 16}),
                v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}),
                v16tt(W("w13.g"), f32, {2, E}),
                v16tt(v16_hyb_.a, f8, {F, 16, 16}), v16tt(v16_hyb_.asc, f32, {64, 16, 16}),
            };
            P.add_tpc_grid(isa_.at("q4e_v16_hmoe_swiglu_f8_gaudi2"), ts, {}, {24, 1, 1, 1, 1}, 0, 24,
                           last_w13_msob, last_w13_mcnt + lup_cnt, s_hsw);
        }
        const int s_dw2 = nsob++;
        {
            const DirectTpcTensor td[] = {
                v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.w0, f8, {H, F, h_max}),
            };
            P.add_tpc_grid(deq_isa, td, ks0, {24, 1, 1, 1, 1}, 0, 24, s_hsw, 24, s_dw2);
        }
        const int s_mw2 = nsob++;
        for (uint32_t i = 0; i < h_max; ++i) {
            P.add_mme(m_bdt16, v16_hyb_.a + uint64_t(i) * 16 * F,
                      v16_hyb_.w0 + uint64_t(i) * H * F,
                      v16_hyb_.c + uint64_t(i) * 16 * H * 2, 0,
                      (i == 0) ? s_dw2 : -1, (i == 0) ? 24 : 0, s_mw2);
        }
        auto add_ld = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
            const DirectTpcTensor td[] = {
                v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
            };
            P.add_tpc_grid(isa_.at(kname), td, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_moe);
        };
        if (!no_m4) {
            add_ld(v16_.u_mN, "q4e_moe_dn_f8_m4_gaudi2", -1, 0);
            add_ld(v16_.u_m2, "q4e_moe_dn_f8_m2_gaudi2", -1, 0);
            add_ld(v16_.u_m1, "q4e_moe_dn_f8_m1_gaudi2", -1, 0);
        } else {
            add_ld(v16_.u_m2, "q4e_moe_dn_f8_m2_gaudi2", -1, 0);
            add_ld(v16_.u_m1, "q4e_moe_dn_f8_m1_gaudi2", -1, 0);
        }
        {
            const DirectTpcTensor tsc[] = {
                v16tt(v16_hyb_.c, bf, {H, 16, 16}), v16tt(v16_hyb_.asc, f32, {64, 16, 16}),
                v16tt(v16_hyb_.h_exp, i32, {h_max}), v16tt(v16_hyb_.h_cnt, i32, {h_max}),
                v16tt(v16_hyb_.h_tok, i32, {16, 16}), v16tt(v16_hyb_.h_slot, i32, {16, 16}),
                v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_v16_hmoe_scatter_gaudi2"), tsc, {}, {24, 1, 1, 1, 1}, 0, 24,
                           s_mw2, h_max * m_bdt16.signal_count, s_moe);
        }
        moe_wait_cnt = t_shdn.signal_count + lup_cnt + 24u;
    } else {
        const int s_pl = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.mlp_idx, i32, {J * kV16}),
                v16tt(v16_.u_exp, i32, {161}),
                v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_m2, i32, {161}), v16tt(v16_.u_mN, i32, {161}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_plan3_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_rt, kV16, s_pl);
        }
        const int s_up = nsob++;
        if (v16_moe_f8_) {
            auto add_up = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor tu[] = {
                    v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {192, kV16}),
                    v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(W("w13.g"), f32, {2, E}),
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kname), tu, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_up);
            };
            add_up(v16_.u_mN, "q4e_moe_up_f8_m4_gaudi2", s_pl, 1);
            add_up(v16_.u_m2, "q4e_moe_up_f8_m2_gaudi2", -1,   0);
            add_up(v16_.u_m1, "q4e_moe_up_f8_m1_gaudi2", -1,   0);

            auto add_dn = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor td[] = {
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                    v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                    v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kname), td, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_moe);
            };
            add_dn(v16_.u_mN, "q4e_moe_dn_f8_m4_gaudi2", s_up, 72);
            add_dn(v16_.u_m2, "q4e_moe_dn_f8_m2_gaudi2", -1,   0);
            add_dn(v16_.u_m1, "q4e_moe_dn_f8_m1_gaudi2", -1,   0);
        } else {
            auto add_up = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor tu[] = {
                    v16tt(v16_.x_in, bf, {H, kV16}),
                    v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W("w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(W("w13.g"), f32, {2, E}), v16tt(v16_.mlp_act, bf, {F, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kname), tu, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_up);
            };
            add_up(v16_.u_mN, "q4e_moe_up_u4_m4_gaudi2", s_pl, 1);
            add_up(v16_.u_m2, "q4e_moe_up_u4_m2_gaudi2", -1,   0);
            add_up(v16_.u_m1, "q4e_moe_up_u4_m1_gaudi2", -1,   0);

            auto add_dn = [&](uint64_t q_addr, const char* kname, int ws, uint32_t wt) {
                const DirectTpcTensor td[] = {
                    v16tt(v16_.mlp_act, bf, {F, J, kV16}),
                    v16tt(q_addr, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W("w2.wq"), u8, {H, F / 2, E}), v16tt(W("w2.bs"), f8, {H, F / 16, E}),
                    v16tt(W("w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kname), td, {}, {24, 1, 1, 1, 1}, 0, 24, ws, wt, s_moe);
            };
            add_dn(v16_.u_mN, "q4e_moe_dn_u4_m4_gaudi2", s_up, 72);
            add_dn(v16_.u_m2, "q4e_moe_dn_u4_m2_gaudi2", -1,   0);
            add_dn(v16_.u_m1, "q4e_moe_dn_u4_m1_gaudi2", -1,   0);
        }
    }

    // Fused combine + shared gate + MLP HC inject (+ next-layer ahc.norm / final_hc.norm when not followed by PLE!)
    const bool next_is_ple = (c.ple.enabled && m_.ple_.loaded() && (L + 1 == c.ple.layer_idx));
    if (v16_fuse_cb_norm_ && !next_is_ple) {
        const std::string nw_name = (L + 1 < c.layers) ? Lw16(L + 1, "ahc.norm") : std::string("final_hc.norm");
        const uint64_t nw_addr = arena + m_.w_.at(nw_name).offset;
        if (v16_fuse_hc_f8_) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.mlp_ys, bf, {H, J, kV16}), v16tt(v16_.mlp_rw, f32, {J, kV16}),
                v16tt(v16_.mlp_sh_dn, bf, {H, kV16}), v16tt(v16_.mlp_sh_gate, bf, {1, kV16}),
                v16tt(h_mid, bf, {HC_H, kV16}), v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}),
                v16tt(nw_addr, bf, {HC_H}),
                v16tt(h_out, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                v16tt(v16_.xq_f8, f8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_q8_bf16_gaudi2"), t, v16srf(c.eps), {kV16, 1, 1, 1, 1}, 0, kV16,
                           s_moe, moe_wait_cnt, final_sig);
        } else {
            struct { float eps; int32_t split2; } cbp{c.eps, 0};
            const DirectTpcTensor t[] = {
                v16tt(v16_.mlp_ys, bf, {H, J, kV16}), v16tt(v16_.mlp_rw, f32, {J, kV16}),
                v16tt(v16_.mlp_sh_dn, bf, {H, kV16}), v16tt(v16_.mlp_sh_gate, bf, {1, kV16}),
                v16tt(h_mid, bf, {HC_H, kV16}), v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}),
                v16tt(nw_addr, bf, {HC_H}),
                v16tt(h_out, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_norm_bf16_gaudi2"), t, v16srf(cbp), {kV16, 1, 1, 1, 1}, 0, kV16,
                           s_moe, moe_wait_cnt, final_sig);
        }
        return kV16;
    }
    const DirectTpcTensor t[] = {
        v16tt(v16_.mlp_ys, bf, {H, J, kV16}), v16tt(v16_.mlp_rw, f32, {J, kV16}),
        v16tt(v16_.mlp_sh_dn, bf, {H, kV16}), v16tt(v16_.mlp_sh_gate, bf, {1, kV16}),
        v16tt(h_mid, bf, {HC_H, kV16}), v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}),
        v16tt(h_out, bf, {HC_H, kV16}),
    };
    P.add_tpc_grid(isa_.at("q4e_moe_combine_hc_bf16_gaudi2"), t, {}, {H / 128, kV16, 1, 1, 1}, 0, 20,
                   s_moe, moe_wait_cnt, final_sig);
    return 20u;
}

DirectPlan& Qwen4ExpDirect::get_v16_embed_plan() {
    if (v16_embed_plan_) return *v16_embed_plan_;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t emb_addr = m_.w_.arena().address() + m_.w_.at("embed").offset;
    const DirectTpcTensor t[] = {
        v16tt(emb_addr, DType::BF16, {c.hidden, c.vocab}),
        v16tt(v16_ctrl_dev_.address() + kV16OffIds, DType::I32, {kV16}),
        v16tt(v16_.h0, DType::BF16, {c.hc_hidden(), kV16}),
    };
    P->add_tpc_grid(isa_.at("q4e_embed_hc_bf16_gaudi2"), t, {}, {c.hidden / 128, kV16, 1, 1, 1}, 0, 20, -1, 0, -1);
    P->prepare();
    v16_embed_plan_ = std::move(P);
    return *v16_embed_plan_;
}

DirectPlan& Qwen4ExpDirect::get_v16_ple_plan(uint32_t /*slot*/, int side) {
    if (!v16_ple_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
        const auto bf = DType::BF16, i32 = DType::I32;
        const auto seps = v16srf(c.eps);
        int nsob = 0;

        const int s_kv = nsob++;
        const auto& tk = mme_.at("v16_ple_key");
        const auto& tv = mme_.at("v16_ple_val");
        const uint64_t ple_addr = v16_ctrl_dev_.address() + kV16OffPle;
        P->add_mme(tk, ple_addr, W("ple.key_proj"), v16_.ple_k, 0, -1, 0, s_kv);
        P->add_mme(tv, ple_addr, W("ple.value_proj"), v16_.ple_v, 0, -1, 0, s_kv);
        const uint32_t kv_cnt = tk.signal_count + tv.signal_count;

        const int s_nq = nsob++;
        {
            const DirectTpcTensor t[] = {v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(W("ple.norm_query"), bf, {HC_H}), v16tt(v16_.ple_qn, bf, {HC_H, kV16})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24, -1, 0, s_nq);
        }
        {
            const DirectTpcTensor t[] = {v16tt(v16_.ple_k, bf, {HC_H, kV16}), v16tt(W("ple.norm_key"), bf, {HC_H}), v16tt(v16_.ple_kn, bf, {HC_H, kV16})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24, s_kv, kv_cnt, s_nq);
        }
        const int s_gv = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.ple_kn, bf, {HC_H, kV16}), v16tt(v16_.ple_qn, bf, {HC_H, kV16}),
                v16tt(v16_.ple_v, bf, {H, kV16}), v16tt(v16_.ple_gv, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_ple_gate_bf16_gaudi2"), t, {}, {4, kV16, 1, 1, 1}, 1, kV16, s_nq, 48, s_gv);
        }
        // Write gvn directly into persistent HBM v16_ple_gvn_ so commit_verify16 commits the exact accepted path!
        const int s_gvn = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.ple_gv, bf, {HC_H, kV16}), v16tt(W("ple.norm_conv"), bf, {HC_H}), v16tt(v16_ple_gvn_.address(), bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24, s_gv, kV16, s_gvn);
        }
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_ple_gvn_.address(), bf, {HC_H, kV16}), v16tt(v16_.ple_gv, bf, {HC_H, kV16}), v16tt(v16_.h0, bf, {HC_H, kV16}),
                v16tt(m_.ple_conv_[side].address(), bf, {HC_H, SL}), v16tt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                v16tt(v16_ctrl_dev_.address() + kV16OffPar, i32, {kV16}),
                v16tt(v16_.h0, bf, {HC_H, kV16}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_ple_conv_v16_tree_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1}, 0, 24, s_gvn, 24, -1, 0xf, tags);
        }
        P->prepare();
        v16_ple_plan_ = std::move(P);
    }
    v16_ple_plan_->patch_addr(0, m_.ple_conv_[side].address());
    return *v16_ple_plan_;
}

DirectPlan& Qwen4ExpDirect::get_v16_gdn_plan(uint32_t /*slot*/, uint32_t L, int side, int ssm_side) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    auto it = v16_gdn_plans_.find(L);
    if (it == v16_gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const uint64_t qkv_c_addr = v16_gdn_qkv_c_.address() + uint64_t(gi) * kV16 * Cg * 2;
        const uint64_t raw_addr   = v16_gdn_raw_.address()   + uint64_t(gi) * kV16 * Cg * 2;
        const uint64_t ba_addr    = v16_gdn_ba_.address()    + uint64_t(gi) * kV16 * 2 * HV * 2;
        const uint64_t c_par      = v16_ctrl_dev_.address() + kV16OffPar;
        int nsob = 0;

        // 1. Attention HC read (skip ahc.norm when fused into previous layer's MoE combine; fuse row_quant_f8!)
        const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
        const bool gdn_qkvz_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v16_gdn_qkvz_f8");
        const bool skip_ahc_norm = v16_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
        const int s_xa = nsob++;
        const uint32_t xa_cnt = v16_append_hc_read(*P, nsob, v16_.h0, Lw16(L, "ahc."), -1, 0, s_xa, true,
                                                   skip_ahc_norm, gdn_qkvz_f8, true);

        // 2. GDN projections (FP8 dense default ON — fused f8s eliminates 36 rescale launches!)
        const int s_qkvz = nsob++;
        uint32_t qkvz_cnt = 0;
        const bool gdn_qkvz_f8s = gdn_qkvz_f8 && v16_fuse_f8s_;
        const auto& t_ba = mme_.at("v16_gdn_ba");
        if (gdn_qkvz_f8) {
            int q_sob = s_xa;
            uint32_t q_cnt = xa_cnt;
            if (!v16_fuse_hc_q8_) {
                const int s_xq = nsob++;
                const DirectTpcTensor t[] = {v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_xa, xa_cnt, s_xq);
                q_sob = s_xq;
                q_cnt = kV16;
            }
            const auto& t_qkvz = mme_.at("v16_gdn_qkvz_f8");
            static const bool want_ba_tpc = (std::getenv("G2E_Q4E_GDN_BA_TPC") &&
                                             std::string(std::getenv("G2E_Q4E_GDN_BA_TPC")) == "1");
            const bool use_ba_tpc = want_ba_tpc && isa_.count("q4e_gdn_ba_v8_bf16_gaudi2") != 0;
            if (gdn_qkvz_f8s) {
                P->add_mme(t_qkvz, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.qkvz")), v16_.gdn_qkvz, 0, q_sob, q_cnt, s_qkvz);
                if (use_ba_tpc) {
                    const DirectTpcTensor tb[] = {
                        v16tt(v16_.x_in, bf, {H, kV16}), v16tt(W("gdn.ba"), bf, {H, 2 * HV}), v16tt(ba_addr, bf, {2 * HV * kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_gdn_ba_v8_bf16_gaudi2"), tb, {}, {kV16 / 4, 1, 1, 1, 1}, 0, kV16 / 4,
                                    q_sob, q_cnt, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + (kV16 / 4);
                } else {
                    P->add_mme(t_ba, v16_.x_in, W("gdn.ba"), ba_addr, 0, -1, 0, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
                }
            } else {
                const int s_qm = nsob++;
                P->add_mme(t_qkvz, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.qkvz")), v16_.gdn_qkvz, 0, q_sob, q_cnt, s_qm);
                P->add_mme(t_ba,   v16_.x_in,  W("gdn.ba"),                    ba_addr,       0, -1,    0,     s_qkvz);
                {
                    const uint32_t Nq = Cg + HV * DV;
                    const DirectTpcTensor t[] = {
                        v16tt(v16_.gdn_qkvz, bf, {Nq, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Nq}), v16tt(v16_.gdn_qkvz, bf, {Nq, kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                    s_qm, t_qkvz.signal_count, s_qkvz);
                }
                qkvz_cnt = t_ba.signal_count + 24u;
            }
        } else {
            const auto& t_qkvz = mme_.at("v16_gdn_qkvz");
            P->add_mme(t_qkvz, v16_.x_in, W("gdn.qkvz"), v16_.gdn_qkvz, 0, s_xa, xa_cnt, s_qkvz);
            P->add_mme(t_ba,   v16_.x_in, W("gdn.ba"),   ba_addr,       0, -1,   0,      s_qkvz);
            qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
        }

        // 3. Tree/Linear Causal conv1d (T=16) + SiLU + save raw qkv for path commit (tag 0 = conv_in)
        const int s_conv = nsob++;
        if (gdn_qkvz_f8s) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.gdn_qkvz, bf, {Cg + HV * DV, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                v16tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                v16tt(W("gdn.conv"), bf, {Cg, KC}),
                v16tt(c_par, i32, {kV16}),
                v16tt(qkv_c_addr, bf, {Cg, kV16}),
                v16tt(raw_addr, bf, {Cg, kV16}),
            };
            const int tags[] = {-1, -1, -1, 0, -1, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                            0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_.gdn_qkvz, bf, {Cg + HV * DV, kV16}),
                v16tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                v16tt(W("gdn.conv"), bf, {Cg, KC}),
                v16tt(c_par, i32, {kV16}),
                v16tt(qkv_c_addr, bf, {Cg, kV16}),
                v16tt(raw_addr, bf, {Cg, kV16}),
            };
            const int tags[] = {-1, 0, -1, -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                            0, 24, s_qkvz, qkvz_cnt, s_conv, 0xf, tags);
        }

        // 4. MME FP32 Chunkwise-16 Tree/Linear GDN (tag 2 = gdn_ssm on operand B of v16_gdn_skq!)
        const uint64_t kq_addr   = v16_gdn_kq_.address()   + uint64_t(gi) * HV * 32 * DK * 4;
        const uint64_t u_addr    = v16_gdn_u_.address()    + uint64_t(gi) * HV * 16 * DV * 4;
        const uint64_t meta_addr = v16_gdn_meta_.address() + uint64_t(gi) * HV * 1152 * 4;

        const int s_c16p = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(qkv_c_addr, bf, {Cg, kV16}),
                v16tt(ba_addr, bf, {2 * HV, kV16}),
                v16tt(W("gdn.neg_a"), f32, {HV}),
                v16tt(W("gdn.dt_bias"), f32, {HV}),
                v16tt(c_par, i32, {kV16}),
                v16tt(kq_addr, f32, {DK, 32, HV}),
                v16tt(meta_addr, f32, {576, HV}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_prep_f32_gaudi2"), t, {}, {c.lin_k_heads, 1, 1, 1, 1},
                            0, c.lin_k_heads, s_conv, 24, s_c16p);
        }
        const int s_skq = nsob++;
        const auto& t_skq = mme_.at("v16_gdn_skq");
        P->add_mme(t_skq, kq_addr, m_.gdn_ssm_[ssm_side][gi].address(), v16_.gdn_pr, 0, s_c16p, c.lin_k_heads, s_skq, {-1, 2, -1, -1});

        const int s_ssm = nsob++;
        if (gdn_qkvz_f8s) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.gdn_pr, f32, {DV, 32, HV}),
                v16tt(qkv_c_addr, bf, {Cg, kV16}),
                v16tt(v16_.gdn_qkvz, bf, {Cg + HV * DV, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                v16tt(meta_addr, f32, {576, HV}),
                v16tt(W("gdn.norm"), bf, {DV}),
                v16tt(c_par, i32, {kV16}),
                v16tt(u_addr, f32, {DV, 16, HV}),
                v16tt(v16_.attn_gated, bf, {HV * DV, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, v16srf(c.eps), {HV, 1, 1, 1, 1},
                            0, 24, s_skq, t_skq.signal_count, s_ssm);
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_.gdn_pr, f32, {DV, 32, HV}),
                v16tt(qkv_c_addr, bf, {Cg, kV16}),
                v16tt(v16_.gdn_qkvz, bf, {Cg + HV * DV, kV16}),
                v16tt(meta_addr, f32, {576, HV}),
                v16tt(W("gdn.norm"), bf, {DV}),
                v16tt(c_par, i32, {kV16}),
                v16tt(u_addr, f32, {DV, 16, HV}),
                v16tt(v16_.attn_gated, bf, {HV * DV, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_bf16_gaudi2"), t, v16srf(c.eps), {HV, 1, 1, 1, 1},
                            0, 24, s_skq, t_skq.signal_count, s_ssm);
        }

        // 5. GDN out_proj -> fused FP8 rescale + HC inject + next mhc.norm into v16_.h1 & v16_.hn
        const int s_ya = nsob++;
        uint32_t ya_cnt = 0;
        const bool gdn_out_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8");
        const bool gdn_out_f8s = gdn_out_f8 && v16_fuse_f8s_;
        if (gdn_out_f8) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {HV * DV, kV16}), v16tt(v16_.xq_f8, DType::F8, {HV * DV, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_ssm, 24, s_oq);
            }
            const auto& t_out = mme_.at("v16_out_6144_f8");
            if (gdn_out_f8s) {
                P->add_mme(t_out, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.out")), v16_.y_out, 0, s_oq, kV16, s_ya);
                ya_cnt = t_out.signal_count;
            } else {
                const int s_om = nsob++;
                P->add_mme(t_out, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.out")), v16_.y_out, 0, s_oq, kV16, s_om);
                {
                    const DirectTpcTensor t[] = {
                        v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                    s_om, t_out.signal_count, s_ya);
                }
                ya_cnt = 24u;
            }
        } else {
            const auto& t_out = mme_.at("v16_out_6144");
            P->add_mme(t_out, v16_.attn_gated, W("gdn.out"), v16_.y_out, 0, s_ssm, 24, s_ya);
            ya_cnt = t_out.signal_count;
        }

        const int s_hmid = nsob++;
        uint32_t hmid_cnt = 24u;
        if (gdn_out_f8s && v16_fuse_hc_f8_) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, v16srf(c.eps), {kV16, 1, 1, 1, 1}, 0, kV16,
                            s_ya, ya_cnt, s_hmid);
            hmid_cnt = kV16;
        } else if (gdn_out_f8s) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, v16srf(c.eps), {4 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, v16srf(c.eps), {4 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        }

        // 6. MLP HC (norm already computed!) + 3-queue zero-spill MoE + optional DFlash2 tap capture
        const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
        if (tap_idx >= 0) {
            const int s_done = nsob++;
            const uint32_t done_cnt = v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, s_hmid, hmid_cnt, s_done, true);
            const int32_t ti = int32_t(tap_idx);
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}),
                v16tt(m_.taps_dev_.address(), bf, {5 * H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, v16srf(ti), {H / 128, kV16, 1, 1, 1}, 0, 20, s_done, done_cnt, -1);
        } else {
            v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, s_hmid, hmid_cnt, -1, true);
        }

        P->prepare();
        it = v16_gdn_plans_.emplace(L, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, m_.gdn_conv_[side][gi].address());
    ref.patch_addr(2, m_.gdn_ssm_[ssm_side][gi].address());
    return ref;
}

void Qwen4ExpDirect::append_v16_qsa_attn_plans(std::vector<DirectPlan*>& chain, uint32_t slot, uint32_t L, int side,
                                               uint32_t dense_S, uint32_t sparse_NB) {
    const auto key = std::make_tuple(slot, L, side, dense_S, sparse_NB);
    if (auto it = v16_qsa_attn_plans_.find(key); it != v16_qsa_attn_plans_.end()) {
        for (auto& p : it->second) chain.push_back(p.get());
        return;
    }
    if (v16_qsa_attn_plans_.size() >= 24) {
        for (auto it = v16_qsa_attn_plans_.begin(); it != v16_qsa_attn_plans_.end(); ) {
            if (std::get<0>(it->first) != slot || std::get<3>(it->first) != dense_S || std::get<4>(it->first) != sparse_NB)
                it = v16_qsa_attn_plans_.erase(it);
            else ++it;
        }
    }
    std::vector<std::unique_ptr<DirectPlan>> plans;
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
    auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
    const uint64_t qkv_idx_addr = v16_qsa_qkv_idx_.address() + uint64_t(qi) * kV16 * (QKV_W + IDX_W) * 2;
    const uint64_t c_rows     = v16_ctrl_dev_.address() + kV16OffRows;
    const uint64_t c_pos0     = v16_ctrl_dev_.address() + kV16OffPos0;
    const uint64_t c_anc_mask = v16_ctrl_dev_.address() + kV16OffAncMask;
    const uint64_t c_cos      = v16_ctrl_dev_.address() + kV16OffCos;
    const uint64_t c_sin      = v16_ctrl_dev_.address() + kV16OffSin;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = v16srf(c.eps);
    const auto& t_qkv = mme_.at("v16_qsa_qkv_idx");
    const auto& t_out = mme_.at("v16_out_6144");
    const uint64_t kc_addr = m_.k_cache_[qi].address();
    const uint64_t vc_addr = m_.v_cache_[qi].address();

    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
    const bool qsa_qkv_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v16_qsa_qkv_idx_f8");
    const bool skip_ahc_norm = v16_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
    const int x_xa = nsob++;
    const uint32_t xa_cnt = v16_append_hc_read(*P, nsob, v16_.h0, Lw16(L, "ahc."), -1, 0, x_xa, true,
                                               skip_ahc_norm, qsa_qkv_f8, !qsa_qkv_f8);

    const int x_qkv = nsob++;
    uint32_t qkv_cnt = 0;
    if (qsa_qkv_f8) {
        int q_sob = x_xa;
        uint32_t q_cnt = xa_cnt;
        if (!v16_fuse_hc_q8_) {
            const int x_xq = nsob++;
            const DirectTpcTensor t[] = {v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, x_xa, xa_cnt, x_xq);
            q_sob = x_xq;
            q_cnt = kV16;
        }
        const int x_qm = nsob++;
        const auto& t_qkv_f8 = mme_.at("v16_qsa_qkv_idx_f8");
        P->add_mme(t_qkv_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.qkv_idx")), qkv_idx_addr, 0, q_sob, q_cnt, x_qm);
        {
            const uint32_t Nq = QKV_W + IDX_W;
            const DirectTpcTensor t[] = {
                v16tt(qkv_idx_addr, bf, {Nq, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(fp8_sint_addr(Lw16(L, "attn.qkv_idx")), f32, {Nq}), v16tt(qkv_idx_addr, bf, {Nq, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                            x_qm, t_qkv_f8.signal_count, x_qkv);
        }
        qkv_cnt = 24u;
    } else {
        P->add_mme(t_qkv, v16_.x_in, W("attn.qkv_idx"), qkv_idx_addr, 0, x_xa, xa_cnt, x_qkv);
        qkv_cnt = t_qkv.signal_count;
    }

    int x_isc_st = -1;
    uint32_t isc_st_cnt = 0;
    const bool use_stree_overlap = (sparse_NB != 0 && v16_sparse_tree_);
    if (use_stree_overlap) {
        // Overlap MME v16_idx_NB with TPC attn_qkv_prep + kv_commit + qpack!
        const int x_iq = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV16}),
                v16tt(W("attn.idx_qn"), bf, {ID}),
                v16tt(c_cos, f32, {32, kV16}), v16tt(c_sin, f32, {32, kV16}),
                v16tt(v16_.qsa_idx_q, bf, {ID, INH, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_qonly_bf16_gaudi2"), t, seps, {kV16, 1, 1, 1, 1}, 0, 8u,
                            x_qkv, qkv_cnt, x_iq);
        }
        const auto& t_idx = mme_.at("v16_idx_" + std::to_string(sparse_NB));
        x_isc_st = nsob++;
        P->add_mme(t_idx, v16_.qsa_idx_q, m_.idx_blk_k_[qi].address(), v16_idx_sc_.address(), 0, x_iq, 8u, x_isc_st);
        isc_st_cnt = t_idx.signal_count;
    }

    const int x_prep = nsob++;
    {
        DirectTpcTensor t_str[9] = {
            v16tt(qkv_idx_addr, bf, {QKV_W, kV16}),
            v16tt(W("attn.q_norm"), bf, {D}), v16tt(W("attn.k_norm"), bf, {D}),
            v16tt(c_cos, f32, {32, kV16}), v16tt(c_sin, f32, {32, kV16}),
            v16tt(v16_.qsa_q, bf, {D, NH, kV16}), v16tt(v16_.qsa_gate, bf, {NH * D, kV16}),
            v16tt(v16_.qsa_k_new, bf, {D, kV16, KV}), v16tt(v16_.qsa_v_new, bf, {D, kV16, KV}),
        };
        t_str[0].strides[0] = 1;
        t_str[0].strides[1] = QKV_W + IDX_W;
        P->add_tpc_grid(isa_.at("attn_qkv_prep_bf16_gaudi2"), t_str, seps, {kV16, 1, 1, 1, 1}, 0, kV16,
                        use_stree_overlap ? -1 : x_qkv, use_stree_overlap ? 0u : qkv_cnt, x_prep,
                        0xf, {}, 0, {}, use_stree_overlap ? 8u : 0u);
    }

    if (sparse_NB == 0) {
        // Dense QSA (Tree & Linear): defer q4e_qsa_idx_prep to commit_verify16 so rejected tree branches
        // NEVER pollute idx_blk_k_ AND we save ~0.25 ms during verify!
        const int x_kv = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.qsa_k_new, bf, {D, kV16, KV}), v16tt(v16_.qsa_v_new, bf, {D, kV16, KV}),
                v16tt(c_rows, i32, {kV16}),
                v16tt(kc_addr, bf, {D, cap, KV}), v16tt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV16, 1, 1, 1}, 1, kV16, x_prep, kV16, x_kv);
        }
        const uint32_t S = dense_S;
        {
            const DirectTpcTensor t[] = {v16tt(v16_.qsa_q, bf, {D, NH, kV16}), v16tt(v16_.qsa_qkv, bf, {D, G * kV16, KV})};
            P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * kV16, 1, 1, 1, 1}, 0, 24,
                            -1, 0, x_kv);
        }
        const auto& t_qk = mme_.at("v16_qk_" + std::to_string(S));
        const auto& t_pv = mme_.at("v16_pv_" + std::to_string(S));
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t q_stride  = uint64_t(G * kV16) * D * 2;
        const uint64_t sc_stride = uint64_t(G * kV16) * S * 2;

        const int x_qk = nsob++;
        P->add_mme(t_qk, v16_.qsa_qkv, kc_addr, v16_.qsa_sc, 0, x_kv, kV16 + 24, x_qk);
        P->add_mme(t_qk, v16_.qsa_qkv + q_stride, kc_addr + kv_stride, v16_.qsa_sc + sc_stride, 0, -1, 0, x_qk);

        const int x_sm = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.qsa_sc, bf, {S, G * kV16, KV}), v16tt(c_pos0, i32, {1}),
                v16tt(c_anc_mask, i32, {kV16}), v16tt(v16_.qsa_probs, bf, {S, G * kV16, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_v16_tree_bf16_gaudi2"), t, {}, {NH * kV16, 1, 1, 1, 1}, 0, 24,
                            x_qk, 2 * t_qk.signal_count, x_sm);
        }
        const int x_pv = nsob++;
        P->add_mme(t_pv, v16_.qsa_probs, vc_addr, v16_.qsa_pv, 0, x_sm, 24, x_pv);
        P->add_mme(t_pv, v16_.qsa_probs + sc_stride, vc_addr + kv_stride, v16_.qsa_pv + q_stride, 0, -1, 0, x_pv);

        const bool qsa_out_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8");
        const bool qsa_out_f8s = qsa_out_f8 && v16_fuse_f8s_;
        if (qsa_out_f8s) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.qsa_pv, bf, {D, G * kV16, KV}), v16tt(v16_.qsa_gate, bf, {NH * D, kV16}),
                    v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16,
                                x_pv, 2 * t_pv.signal_count, s_oq);
            }
            const int x_ya = nsob++;
            const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
            P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, s_oq, kV16, x_ya);
            if (v16_fuse_hc_f8_) {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                    v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {kV16, 1, 1, 1, 1}, 0, kV16,
                                x_ya, t_out_f8.signal_count, -1);
            } else {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, t_out_f8.signal_count, -1);
            }
        } else {
            const int s_gt = nsob++;
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.qsa_pv, bf, {D, G * kV16, KV}), v16tt(v16_.qsa_gate, bf, {NH * D, kV16}), v16tt(v16_.attn_gated, bf, {NH * D, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_bf16_gaudi2"), t, {}, {NH * 2 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_pv, 2 * t_pv.signal_count, s_gt);
            }
            const int x_ya = nsob++;
            uint32_t ya_cnt = 0;
            if (qsa_out_f8) {
                const int x_oq = nsob++;
                {
                    const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {NH * D, kV16}), v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_gt, 24, x_oq);
                }
                const int x_om = nsob++;
                const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
                P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, x_oq, kV16, x_om);
                {
                    const DirectTpcTensor t[] = {
                        v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                    x_om, t_out_f8.signal_count, x_ya);
                }
                ya_cnt = 24u;
            } else {
                P->add_mme(t_out, v16_.attn_gated, W("attn.o"), v16_.y_out, 0, s_gt, 24, x_ya);
                ya_cnt = t_out.signal_count;
            }
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, ya_cnt, -1);
            }
        }
        P->prepare();
        plans.push_back(std::move(P));
    } else if (v16_sparse_tree_) {
        // O(1) Long-Context Batched Sparse Tree QSA (pos > 2048 up to 64K+, full 16-node 0Tr-FGCB-Tree!):
        // Single DirectPlan reusing ON-CHIP SRAM s_.qsa_sel_k/v & existing v16_qk_2048/v16_pv_2048 MMEs!
        // v16_idx_NB MME was already launched above and runs overlapped with attn_qkv_prep + kv_commit + qpack!
        const uint32_t NB = sparse_NB;
        const uint32_t S  = 2048u;
        const int x_kv_ready = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.qsa_k_new, bf, {D, kV16, KV}), v16tt(v16_.qsa_v_new, bf, {D, kV16, KV}),
                v16tt(c_rows, i32, {kV16}),
                v16tt(kc_addr, bf, {D, cap, KV}), v16tt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV16, 1, 1, 1}, 1, kV16,
                            x_prep, kV16, x_kv_ready);
        }
        {
            const DirectTpcTensor t[] = {v16tt(v16_.qsa_q, bf, {D, NH, kV16}), v16tt(v16_.qsa_qkv, bf, {D, G * kV16, KV})};
            P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * kV16, 1, 1, 1, 1}, 0, 24,
                            -1, 0, x_kv_ready);
        }

        const uint32_t nbg = NB / 64u;
        const uint32_t smax_tpcs = std::min<uint32_t>(24u, nbg);
        const int x_bmax = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_idx_sc_.address(), f32, {NB, INH, kV16}),
                v16tt(c_pos0, i32, {1}),
                v16tt(v16_bsc_.address(), f32, {NB, 1}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_score_v16_max_gaudi2"), t, {}, {nbg, 1, 1, 1, 1}, 0, smax_tpcs,
                            x_isc_st, isc_st_cnt, x_bmax);
        }
        if (vc_sc32_buf_.size() && isa_.count("q4e_df2_vc_bsc_pool_gaudi2") && NB >= 512u && (NB % 512u == 0u)) {
            const int vc_slot = (qi == 5u) ? 0 : ((qi == 7u) ? 1 : ((qi == 9u) ? 2 : -1));
            if (vc_slot >= 0) {
                struct { int32_t slot; int32_t pmode; } vc_prm{vc_slot, vc_pool_mode_};
                const DirectTpcTensor tvp[] = {
                    v16tt(v16_bsc_.address(), f32, {NB, 1}),
                    v16tt(vc_sc32_buf_.address(), f32, {vc_max_b32_, 3}),
                };
                P->add_tpc_grid(isa_.at("q4e_df2_vc_bsc_pool_gaudi2"), tvp, v16srf(vc_prm),
                                {NB / 512u, 1, 1, 1, 1}, 0, std::min<uint32_t>(24u, NB / 512u),
                                x_bmax, smax_tpcs, -1);
            }
        }
        const int x_utk = nsob++;
        static const uint32_t utk_par_min_nb = []() {
            const char* e = std::getenv("G2E_Q4E_UTK_PAR_MIN_NB");
            return (e && *e) ? uint32_t(std::max(1024, std::atoi(e))) : 4096u;
        }();
        if (utk_par_ready_ && NB >= utk_par_min_nb) {
            const uint64_t ub = utk_scr_addr_;
            const int x_uh = nsob++, x_ur = nsob++, x_us = nsob++;
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_bsc_.address(), f32, {NB, 1}),
                    v16tt(c_pos0, i32, {1}),
                    v16tt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                                x_bmax, smax_tpcs, x_uh);
            }
            {
                const int32_t nb_i32 = int32_t(NB);
                const DirectTpcTensor t[] = {
                    v16tt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                    v16tt(c_pos0, i32, {1}),
                    v16tt(ub + kUtkOffMeta, i32, {128}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_reduce_gaudi2"), t, v16srf(nb_i32), {1, 1, 1, 1, 1}, 0, 1,
                                x_uh, 24, x_ur);
            }
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_bsc_.address(), f32, {NB, 1}),
                    v16tt(ub + kUtkOffMeta, i32, {128}),
                    v16tt(ub + kUtkOffCandGt, i32, {2048}),
                    v16tt(ub + kUtkOffEqIdx, i32, {67584}),
                    v16tt(ub + kUtkOffEqOrd, i32, {67584}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                                x_ur, 1, x_us);
            }
            {
                const DirectTpcTensor t[] = {
                    v16tt(ub + kUtkOffMeta, i32, {128}),
                    v16tt(ub + kUtkOffCandGt, i32, {2048}),
                    v16tt(ub + kUtkOffEqIdx, i32, {67584}),
                    v16tt(ub + kUtkOffEqOrd, i32, {67584}),
                    v16tt(s_.qsa_topb, i32, {512}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_utk_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                                x_us, 24, x_utk);
            }
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_bsc_.address(), f32, {NB, 1}),
                v16tt(c_pos0, i32, {1}),
                v16tt(s_.qsa_topb, i32, {512}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_union_topk_v16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                            x_bmax, smax_tpcs, x_utk);
        }
        {
            const DirectTpcTensor t[] = {
                v16tt(s_.qsa_topb, i32, {512}),
                v16tt(kc_addr, bf, {D, cap, KV}), v16tt(vc_addr, bf, {D, cap, KV}),
                v16tt(v16_.qsa_k_new, bf, {D, kV16, KV}), v16tt(v16_.qsa_v_new, bf, {D, kV16, KV}),
                v16tt(c_pos0, i32, {1}),
                v16tt(s_.qsa_sel_k, bf, {D, S, KV}), v16tt(s_.qsa_sel_v, bf, {D, S, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_v16_tree_bf16_gaudi2"), t, {}, {512, KV, 1, 1, 1}, 0, 24,
                            x_utk, 1, x_kv_ready);
        }

        const auto& t_qk = mme_.at("v16_qk_2048");
        const auto& t_pv = mme_.at("v16_pv_2048");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t q_stride   = uint64_t(G * kV16) * D * 2;
        const uint64_t sc_stride  = uint64_t(G * kV16) * S * 2;

        const int x_qk = nsob++;
        P->add_mme(t_qk, v16_.qsa_qkv, s_.qsa_sel_k, v16_.qsa_sc, 0, x_kv_ready, kV16 + 24 + 24, x_qk);
        P->add_mme(t_qk, v16_.qsa_qkv + q_stride, s_.qsa_sel_k + sel_stride, v16_.qsa_sc + sc_stride, 0, -1, 0, x_qk);

        const int x_sm = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.qsa_sc, bf, {S, G * kV16, KV}), v16tt(c_pos0, i32, {1}),
                v16tt(c_anc_mask, i32, {kV16}), v16tt(v16_.qsa_probs, bf, {S, G * kV16, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2"), t, {}, {NH * kV16, 1, 1, 1, 1}, 0, 24,
                            x_qk, 2 * t_qk.signal_count, x_sm);
        }
        const int x_pv = nsob++;
        P->add_mme(t_pv, v16_.qsa_probs, s_.qsa_sel_v, v16_.qsa_pv, 0, x_sm, 24, x_pv);
        P->add_mme(t_pv, v16_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, v16_.qsa_pv + q_stride, 0, -1, 0, x_pv);

        const bool qsa_out_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8");
        const bool qsa_out_f8s = qsa_out_f8 && v16_fuse_f8s_;
        if (qsa_out_f8s) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.qsa_pv, bf, {D, G * kV16, KV}), v16tt(v16_.qsa_gate, bf, {NH * D, kV16}),
                    v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16,
                                x_pv, 2 * t_pv.signal_count, s_oq);
            }
            const int x_ya = nsob++;
            const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
            P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, s_oq, kV16, x_ya);
            if (v16_fuse_hc_f8_) {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                    v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {kV16, 1, 1, 1, 1}, 0, kV16,
                                x_ya, t_out_f8.signal_count, -1);
            } else {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, t_out_f8.signal_count, -1);
            }
        } else {
            const int s_gt = nsob++;
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.qsa_pv, bf, {D, G * kV16, KV}), v16tt(v16_.qsa_gate, bf, {NH * D, kV16}), v16tt(v16_.attn_gated, bf, {NH * D, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_bf16_gaudi2"), t, {}, {NH * 2 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_pv, 2 * t_pv.signal_count, s_gt);
            }
            const int x_ya = nsob++;
            uint32_t ya_cnt = 0;
            if (qsa_out_f8) {
                const int x_oq = nsob++;
                {
                    const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {NH * D, kV16}), v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_gt, 24, x_oq);
                }
                const int x_om = nsob++;
                const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
                P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, x_oq, kV16, x_om);
                {
                    const DirectTpcTensor t[] = {
                        v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                    x_om, t_out_f8.signal_count, x_ya);
                }
                ya_cnt = 24u;
            } else {
                P->add_mme(t_out, v16_.attn_gated, W("attn.o"), v16_.y_out, 0, s_gt, 24, x_ya);
                ya_cnt = t_out.signal_count;
            }
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, ya_cnt, -1);
            }
        }
        P->prepare();
        plans.push_back(std::move(P));
    } else {
        // O(1) Sparse QSA T=16 verify (linear chain) split across 6 hardware-chained plans (each <= 4 sparse rows):
        //   Plan 0: HC read + QKV_idx + qkv_prep + idx_prep + kv_commit + v16_idx_NB + q4e_qsa_score
        //   Plans 1..4: 4 chunks of 4 sparse rows each (t = q*4..q*4+3)
        //   Plan 5: v16_out_6144 + q4e_hc_inject_norm
        const uint32_t NB = sparse_NB;
        const uint32_t S = 2176;
        const int x_iprep = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV16}),
                v16tt(W("attn.idx_qn"), bf, {ID}), v16tt(W("attn.idx_kn"), bf, {ID}),
                v16tt(c_cos, f32, {32, kV16}), v16tt(c_sin, f32, {32, kV16}),
                v16tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                v16tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                v16tt(c_pos0, i32, {1}),
                v16tt(v16_.qsa_idx_q, bf, {ID, INH, kV16}),
                v16tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                v16tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                v16tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1,
                            x_qkv, qkv_cnt, x_iprep);
        }
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.qsa_k_new, bf, {D, kV16, KV}), v16tt(v16_.qsa_v_new, bf, {D, kV16, KV}),
                v16tt(c_rows, i32, {kV16}),
                v16tt(kc_addr, bf, {D, cap, KV}), v16tt(vc_addr, bf, {D, cap, KV}),
            };
            P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, kV16, 1, 1, 1}, 1, kV16, x_prep, kV16, -1);
        }
        const auto& t_idx = mme_.at("v16_idx_" + std::to_string(NB));
        const int x_isc = nsob++;
        P->add_mme(t_idx, v16_.qsa_idx_q, m_.idx_blk_k_[qi].address(), v16_idx_sc_.address(), 0, x_iprep, 1, x_isc);
        {
            const uint32_t nbg = NB / 64;
            const DirectTpcTensor t[] = {
                v16tt(v16_idx_sc_.address(), f32, {NB, INH, kV16}), v16tt(c_pos0, i32, {1}), v16tt(v16_bsc_.address(), f32, {NB, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_qsa_score_gaudi2"), t, {}, {nbg, kV16, 1, 1, 1}, 0, 24,
                            x_isc, t_idx.signal_count, -1);
        }
        P->prepare();
        plans.push_back(std::move(P));

        const auto& t_qk1 = mme_.at("d_qk1_2176");
        const auto& t_pv1 = mme_.at("d_pv1_2176");
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t q1_stride  = uint64_t(G) * D * 2;
        const uint64_t sc1_stride = uint64_t(G) * S * 2;

        for (uint32_t q = 0; q < 4; ++q) {
            auto Ph = std::make_unique<DirectPlan>(*rt_);
            int hsob = 0;
            int prev_sig = -1;
            uint32_t prev_cnt = 0;
            for (uint32_t t = q * 4; t < (q + 1) * 4; ++t) {
                const uint64_t bsc_t  = v16_bsc_.address() + uint64_t(t) * NB * 4;
                const uint64_t pos_t  = c_rows + uint64_t(t) * 4;
                const uint64_t q_t    = v16_.qsa_q + uint64_t(t) * NH * D * 2;
                const uint64_t gate_t = v16_.qsa_gate + uint64_t(t) * NH * D * 2;
                const uint64_t ag_t   = v16_.attn_gated + uint64_t(t) * NH * D * 2;

                const int s_tk = hsob++;
                {
                    const DirectTpcTensor ts[] = {v16tt(bsc_t, f32, {NB, 1}), v16tt(s_.qsa_topb, i32, {c.block_topk()})};
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_topk512_gaudi2"), ts, {}, {1, 1, 1, 1, 1}, 0, 1,
                                     prev_sig, prev_cnt, s_tk);
                }
                const int s_ga = hsob++;
                {
                    const DirectTpcTensor ts[] = {
                        v16tt(s_.qsa_topb, i32, {c.block_topk()}),
                        v16tt(kc_addr, bf, {D, cap, KV}), v16tt(vc_addr, bf, {D, cap, KV}),
                        v16tt(pos_t, i32, {1}),
                        v16tt(s_.qsa_sel_k, bf, {D, S, KV}), v16tt(s_.qsa_sel_v, bf, {D, S, KV}),
                        v16tt(s_.qsa_mask_tmp, bf, {S}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), ts, {}, {513, KV, 1, 1, 1}, 0, 24,
                                     s_tk, 1, s_ga);
                }
                const int s_qk = hsob++;
                Ph->add_mme(t_qk1, q_t, s_.qsa_sel_k, s_.qsa_sc, 0, s_ga, 24, s_qk);
                Ph->add_mme(t_qk1, q_t + q1_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc1_stride, 0, -1, 0, s_qk);

                const int s_sm = hsob++;
                {
                    const int32_t use_mask = 1;
                    const DirectTpcTensor ts[] = {
                        v16tt(s_.qsa_sc, bf, {S, G, KV}), v16tt(pos_t, i32, {1}), v16tt(s_.qsa_probs, bf, {S, G, KV}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_sm_bf16_gaudi2"), ts, v16srf(use_mask), {NH, 1, 1, 1, 1}, 0, 24,
                                     s_qk, 2 * t_qk1.signal_count, s_sm);
                }
                const int s_pv = hsob++;
                Ph->add_mme(t_pv1, s_.qsa_probs, s_.qsa_sel_v, s_.qsa_pv, 0, s_sm, 24, s_pv);
                Ph->add_mme(t_pv1, s_.qsa_probs + sc1_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q1_stride, 0, -1, 0, s_pv);

                const bool is_last = (t + 1 == (q + 1) * 4);
                const int s_g1 = is_last ? -1 : hsob++;
                {
                    const DirectTpcTensor ts[] = {
                        v16tt(s_.qsa_pv, bf, {D, G, KV}), v16tt(gate_t, bf, {NH * D, 1}), v16tt(ag_t, bf, {NH * D, 1}),
                    };
                    Ph->add_tpc_grid(isa_.at("q4e_qsa_gate_bf16_gaudi2"), ts, {}, {NH * 2, 1, 1, 1, 1}, 0, 24,
                                     s_pv, 2 * t_pv1.signal_count, s_g1);
                }
                prev_sig = s_g1;
                prev_cnt = 24;
            }
            Ph->prepare();
            plans.push_back(std::move(Ph));
        }

        auto Po = std::make_unique<DirectPlan>(*rt_);
        int osob = 0;
        const int x_ya = osob++;
        uint32_t ya_cnt = 0;
        if (dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8")) {
            const int x_oq = osob++;
            {
                const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {NH * D, kV16}), v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                Po->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, -1, 0, x_oq);
            }
            const int x_om = osob++;
            const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
            Po->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, x_oq, kV16, x_om);
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                };
                Po->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                 x_om, t_out_f8.signal_count, x_ya);
            }
            ya_cnt = 24u;
        } else {
            Po->add_mme(t_out, v16_.attn_gated, W("attn.o"), v16_.y_out, 0, -1, 0, x_ya);
            ya_cnt = t_out.signal_count;
        }
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            Po->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                             x_ya, ya_cnt, -1);
        }
        Po->prepare();
        plans.push_back(std::move(Po));
    }

    auto& vec = v16_qsa_attn_plans_[key];
    vec = std::move(plans);
    for (auto& p : vec) chain.push_back(p.get());
}

DirectPlan& Qwen4ExpDirect::get_v16_qsa_moe_plan(uint32_t L) {
    if (auto it = v16_qsa_moe_plans_.find(L); it != v16_qsa_moe_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    int nsob = 0;
    const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
    if (tap_idx >= 0) {
        const int s_done = nsob++;
        const uint32_t done_cnt = v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, -1, 0, s_done, true);
        const int32_t ti = int32_t(tap_idx);
        const auto& c = m_.cfg_;
        const DirectTpcTensor t[] = {
            v16tt(v16_.h0, DType::BF16, {c.hc_hidden(), kV16}),
            v16tt(m_.taps_dev_.address(), DType::BF16, {5 * c.hidden, kV16}),
        };
        P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, v16srf(ti), {c.hidden / 128, kV16, 1, 1, 1}, 0, 20, s_done, done_cnt, -1);
    } else {
        v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, -1, 0, -1, true);
    }
    P->prepare();
    auto& ref = *P;
    v16_qsa_moe_plans_[L] = std::move(P);
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_v16_head_plan(int mode) {
    const int idx = (mode == 2 && v16_topk64_ready_) ? 2 : (mode == 1 ? 1 : 0);
    if (v16_head_plan_[idx]) return *v16_head_plan_[idx];
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint64_t lm_addr = m_.w_.arena().address() + m_.w_.at("lm_head").offset;
    int nsob = 0;

    static const bool lm_f8 = !(std::getenv("G2E_Q4E_LMHEAD_FP8") && std::string(std::getenv("G2E_Q4E_LMHEAD_FP8")) == "0");
    const bool use_lm_f8 = lm_f8 && fp8_dense_ready_ && mme_.count("v16_lmhead_f8");
    const int s_xf = nsob++;
    const uint32_t xf_cnt = v16_append_hc_read(*P, nsob, v16_.h0, "final_hc.", -1, 0, s_xf, false,
                                               v16_fuse_cb_norm_, use_lm_f8, !use_lm_f8);

    if (use_lm_f8) {
        int q_sob = s_xf;
        uint32_t q_cnt = xf_cnt;
        if (!v16_fuse_hc_q8_) {
            const int s_xq = nsob++;
            const DirectTpcTensor t[] = {
                v16tt(v16_.x_in, DType::BF16, {c.hidden, kV16}),
                v16tt(v16_.xq_f8, DType::F8, {c.hidden, kV16}),
                v16tt(v16_.xq_sc, DType::F32, {64, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_xf, xf_cnt, s_xq);
            q_sob = s_xq;
            q_cnt = kV16;
        }
        const int s_lg = nsob++;
        const auto& t_lm = mme_.at("v16_lmhead_f8");
        P->add_mme(t_lm, v16_.xq_f8, fp8_q_addr("lm_head"), v16_logits_dev_.address(), 0, q_sob, q_cnt, s_lg);
        if (idx == 0) {
            const DirectTpcTensor t[] = {
                v16tt(v16_logits_dev_.address(), DType::F32, {c.vocab, kV16}),
                v16tt(v16_.xq_sc, DType::F32, {64, kV16}),
                v16tt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
            };
            P->add_tpc_grid(isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, kV16, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        } else if (idx == 2) {
            constexpr uint64_t kValBytes = 256ull * 3ull * kV16 * 4ull;
            const uint64_t base_tk = v16_topk_dev_.address();
            const DirectTpcTensor t[] = {
                v16tt(v16_logits_dev_.address(), DType::F32, {c.vocab, kV16}),
                v16tt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
                v16tt(v16_.xq_sc, DType::F32, {64, kV16}),
                v16tt(base_tk, DType::F32, {256, 3, kV16}),
                v16tt(base_tk + kValBytes, DType::I32, {256, 3, kV16}),
                v16tt(base_tk + 2 * kValBytes, DType::F32, {64, 3, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_logits_dev_.address(), DType::F32, {c.vocab, kV16}),
                v16tt(fp8_snat_addr("lm_head"), DType::F32, {c.vocab}),
                v16tt(v16_am_dev_.address(), DType::F32, {3, kV16}),
                v16tt(v16_am_dev_.address() + 512, DType::I32, {3, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        }
    } else {
        const auto& t_lm = mme_.at("v16_lmhead");
        if (idx != 1) {
            P->add_mme(t_lm, v16_.x_in, lm_addr, v16_logits_dev_.address(), 0, s_xf, 24, -1);
        } else {
            const int s_lg = nsob++;
            P->add_mme(t_lm, v16_.x_in, lm_addr, v16_logits_dev_.address(), 0, s_xf, 24, s_lg);
            const DirectTpcTensor t[] = {
                v16tt(v16_logits_dev_.address(), DType::F32, {c.vocab, kV16}),
                v16tt(v16_am_dev_.address(), DType::F32, {3, kV16}),
                v16tt(v16_am_dev_.address() + 512, DType::I32, {3, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_argmax_v8_f32_gaudi2"), t, {}, {3 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_lg, t_lm.signal_count, -1);
        }
    }
    P->prepare();
    v16_head_plan_[idx] = std::move(P);
    return *v16_head_plan_[idx];
}

void Qwen4ExpDirect::append_v16_commit_plans(std::vector<DirectPlan*>& chain, uint32_t slot, int side, int ssm_side,
                                             uint32_t acc, bool need_qsa_idx, bool need_compact) {
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t KV = c.kv_heads, D = c.head_dim;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = c.heads * 2 * D + 2 * KV * D;
    const uint32_t IDX_W = (INH + 1) * ID;
    const uint32_t cap = m_.cap_;
    const uint32_t cap_blk = cap / c.indexer_compress;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = v16srf(c.eps);
    const uint64_t c_pos0 = v16_ctrl_dev_.address() + kV16OffPos0;
    const uint64_t c_acc  = v16_ctrl_dev_.address() + kV16OffAcc;
    const uint64_t c_path = v16_ctrl_dev_.address() + kV16OffPath;
    const uint64_t c_cos  = v16_ctrl_dev_.address() + kV16OffCos;
    const uint64_t c_sin  = v16_ctrl_dev_.address() + kV16OffSin;

    // Part 1: Slot/side/ssm_side-independent PLE + 36-layer fused GDN conv+rank16 commit (1 plan total!)
    std::vector<uint32_t> gdn_layers;
    gdn_layers.reserve(m_.n_gdn_);
    for (uint32_t L = 0; L < c.layers; ++L)
        if (!c.is_qsa[L]) gdn_layers.push_back(L);
    const bool use_fused_cr16 = isa_.count("q4e_gdn_conv_rank16_commit_f32_gaudi2") != 0;
    std::vector<std::pair<size_t, size_t>> gdn_ranges;
    if (use_fused_cr16 && gdn_layers.size() >= 10u) {
        // 5 balanced chunks: chunk 0 (+PLE) pairs with ingest (~120 us); chunks 1..4 pair with draft_layer[0..3] (~210 us each)
        const size_t n = gdn_layers.size();
        const size_t c0 = std::max<size_t>(1u, n / 6u);  // 6 for 36 GDN layers
        gdn_ranges.push_back({0u, c0});
        const size_t rem = n - c0;
        size_t cur = c0;
        for (size_t k = 0; k < 4u; ++k) {
            const size_t sz = (rem + (3u - k)) / 4u;  // 8, 8, 7, 7 for rem=30
            if (cur < n && sz > 0) {
                gdn_ranges.push_back({cur, std::min(n, cur + sz)});
                cur += sz;
            }
        }
    } else {
        const size_t kChunk = use_fused_cr16 ? gdn_layers.size() : 18u;
        for (size_t b = 0; b < gdn_layers.size(); b += kChunk)
            gdn_ranges.push_back({b, std::min(b + kChunk, gdn_layers.size())});
    }

    if (v16_commit_gdn_plans_.empty()) {
        for (size_t pi = 0; pi < gdn_ranges.size(); ++pi) {
            const auto [b, e] = gdn_ranges[pi];
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);  // Lane 1: enables concurrent TPC/MME overlap with lane-2 DFlash2 ingest + draft!
            if (b == 0 && c.ple.enabled && m_.ple_.loaded()) {
                const DirectTpcTensor t[] = {
                    v16tt(m_.ple_conv_[side].address(), bf, {HC_H, SL}),
                    v16tt(v16_ple_gvn_.address(), bf, {HC_H, kV16}),
                    v16tt(c_acc, i32, {1}),
                    v16tt(c_path, i32, {kV16}),
                    v16tt(m_.ple_conv_[1 - side].address(), bf, {HC_H, SL}),
                };
                const int ptags[] = {0, -1, -1, -1, 1};
                P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1},
                                0, 24, -1, 0, -1, 0xf, ptags);
            }
            for (size_t idx = b; idx < e; ++idx) {
                const uint32_t L = gdn_layers[idx];
                const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
                const uint64_t raw_addr  = v16_gdn_raw_.address()  + uint64_t(gi) * kV16 * Cg * 2;
                const uint64_t kq_addr   = v16_gdn_kq_.address()   + uint64_t(gi) * HV * 32 * DK * 4;
                const uint64_t u_addr    = v16_gdn_u_.address()    + uint64_t(gi) * HV * 16 * DV * 4;
                const uint64_t meta_addr = v16_gdn_meta_.address() + uint64_t(gi) * HV * 1152 * 4;
                const int tb = 10 + int(gi) * 4;
                if (use_fused_cr16) {
                    const DirectTpcTensor t[] = {
                        v16tt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                        v16tt(kq_addr, f32, {DK, 32, HV}),
                        v16tt(u_addr, f32, {DV, 16, HV}),
                        v16tt(meta_addr, f32, {576, HV}),
                        v16tt(c_acc, i32, {1}),
                        v16tt(c_path, i32, {kV16}),
                        v16tt(m_.gdn_ssm_[1 - ssm_side][gi].address(), f32, {DK, DV, HV}),
                        v16tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                        v16tt(raw_addr, bf, {Cg, kV16}),
                        v16tt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                    };
                    const int ftags[] = {tb + 2, -1, -1, -1, -1, -1, tb + 3, tb + 0, -1, tb + 1};
                    P->add_tpc_grid(isa_.at("q4e_gdn_conv_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1, 0xf, ftags);
                } else {
                    {
                        const DirectTpcTensor t[] = {
                            v16tt(m_.gdn_conv_[side][gi].address(), bf, {Cg, KC - 1}),
                            v16tt(raw_addr, bf, {Cg, kV16}),
                            v16tt(c_acc, i32, {1}),
                            v16tt(c_path, i32, {kV16}),
                            v16tt(m_.gdn_conv_[1 - side][gi].address(), bf, {Cg, KC - 1}),
                        };
                        const int ctags[] = {tb + 0, -1, -1, -1, tb + 1};
                        P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                        0, 24, -1, 0, -1, 0xf, ctags);
                    }
                    {
                        const DirectTpcTensor t[] = {
                            v16tt(m_.gdn_ssm_[ssm_side][gi].address(), f32, {DK, DV, HV}),
                            v16tt(kq_addr, f32, {DK, 32, HV}),
                            v16tt(u_addr, f32, {DV, 16, HV}),
                            v16tt(meta_addr, f32, {576, HV}),
                            v16tt(c_acc, i32, {1}),
                            v16tt(c_path, i32, {kV16}),
                            v16tt(m_.gdn_ssm_[1 - ssm_side][gi].address(), f32, {DK, DV, HV}),
                        };
                        const int stags[] = {tb + 2, -1, -1, -1, -1, -1, tb + 3};
                        P->add_tpc_grid(isa_.at("q4e_gdn_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                                        0, 24, -1, 0, -1, 0xf, stags);
                    }
                }
            }
            P->prepare();
            v16_commit_gdn_plans_.push_back(std::move(P));
        }
    }
    for (size_t pi = 0; pi < v16_commit_gdn_plans_.size(); ++pi) {
        auto& P = *v16_commit_gdn_plans_[pi];
        if (pi == 0 && c.ple.enabled && m_.ple_.loaded()) {
            P.patch_addr(0, m_.ple_conv_[side].address());
            P.patch_addr(1, m_.ple_conv_[1 - side].address());
        }
        const auto [b, e] = gdn_ranges[pi];
        for (size_t idx = b; idx < e; ++idx) {
            const uint32_t gi = uint32_t(m_.gdn_idx_[gdn_layers[idx]]);
            const int tb = 10 + int(gi) * 4;
            P.patch_addr(tb + 0, m_.gdn_conv_[side][gi].address());
            P.patch_addr(tb + 1, m_.gdn_conv_[1 - side][gi].address());
            P.patch_addr(tb + 2, m_.gdn_ssm_[ssm_side][gi].address());
            P.patch_addr(tb + 3, m_.gdn_ssm_[1 - ssm_side][gi].address());
        }
        chain.push_back(&P);
    }

    // Part 2: Tree path compaction for QSA KV cache + indexer k + DFlash2 taps (only when path[k] != k!)
    if (need_compact) {
        auto kit = v16_commit_kv_plans_.find(slot);
        if (kit == v16_commit_kv_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_idx_addr = v16_qsa_qkv_idx_.address() + uint64_t(qi) * kV16 * (QKV_W + IDX_W) * 2;
                const DirectTpcTensor t[] = {
                    v16tt(m_.k_cache_[qi].address(), bf, {D, cap, KV}),
                    v16tt(m_.v_cache_[qi].address(), bf, {D, cap, KV}),
                    v16tt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV16}),
                    v16tt(c_pos0, i32, {1}),
                    v16tt(c_acc, i32, {1}),
                    v16tt(c_path, i32, {kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_kv_compact_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, KV, -1, 0, -1,
                                0xf, {}, 0, {}, qi * KV);
            }
            P->prepare();
            kit = v16_commit_kv_plans_.emplace(slot, std::move(P)).first;
        }
        chain.push_back(kit->second.get());

        if (m_.taps_dev_.address() != 0) {
            if (!v16_commit_taps_plan_) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                const DirectTpcTensor t[] = {
                    v16tt(m_.taps_dev_.address(), bf, {5 * H, kV16}),
                    v16tt(c_acc, i32, {1}),
                    v16tt(c_path, i32, {kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_taps_compact_bf16_gaudi2"), t, {}, {(5 * H) / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                P->prepare();
                v16_commit_taps_plan_ = std::move(P);
            }
            chain.push_back(v16_commit_taps_plan_.get());
        }
    }

    // Part 3: QSA indexer update/rollback (fast K-only commit reads c_acc dynamically -> 1 plan per (slot, side)!)
    if (need_qsa_idx) {
        const auto qkey = std::make_tuple(slot, side, v16_fast_qsa_commit_ ? 0u : acc);
        auto qit = v16_commit_qsa_plans_.find(qkey);
        if (qit == v16_commit_qsa_plans_.end()) {
            if (v16_commit_qsa_plans_.size() >= 32) {
                for (auto it = v16_commit_qsa_plans_.begin(); it != v16_commit_qsa_plans_.end(); ) {
                    if (std::get<0>(it->first) != slot) it = v16_commit_qsa_plans_.erase(it);
                    else ++it;
                }
            }
            auto P = std::make_unique<DirectPlan>(*rt_);
            P->set_lane(1);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_idx_addr = v16_qsa_qkv_idx_.address() + uint64_t(qi) * kV16 * (QKV_W + IDX_W) * 2;
                if (v16_fast_qsa_commit_) {
                    const DirectTpcTensor t[] = {
                        v16tt(qkv_idx_addr, bf, {QKV_W + IDX_W, kV16}),
                        v16tt(W(L, "attn.idx_kn"), bf, {ID}),
                        v16tt(c_cos, f32, {32, kV16}), v16tt(c_sin, f32, {32, kV16}),
                        v16tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                        v16tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                        v16tt(c_pos0, i32, {1}), v16tt(c_acc, i32, {1}),
                        v16tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                        v16tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                        v16tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1,
                                    0xf, {}, 0, {}, qi);
                } else {
                    const DirectTpcTensor t[] = {
                        v16tt(qkv_idx_addr, bf, {QKV_W + IDX_W, acc}),
                        v16tt(W(L, "attn.idx_qn"), bf, {ID}), v16tt(W(L, "attn.idx_kn"), bf, {ID}),
                        v16tt(c_cos, f32, {32, acc}), v16tt(c_sin, f32, {32, acc}),
                        v16tt(m_.idx_tail_k_[side][qi].address(), bf, {ID, 4}),
                        v16tt(m_.idx_tail_cs_[side][qi].address(), f32, {64, 2}),
                        v16tt(c_pos0, i32, {1}),
                        v16tt(v16_.qsa_idx_q, bf, {ID, INH, acc}),
                        v16tt(m_.idx_blk_k_[qi].address(), bf, {ID, cap_blk}),
                        v16tt(m_.idx_tail_k_[1 - side][qi].address(), bf, {ID, 4}),
                        v16tt(m_.idx_tail_cs_[1 - side][qi].address(), f32, {64, 2}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1);
                }
            }
            P->prepare();
            qit = v16_commit_qsa_plans_.emplace(qkey, std::move(P)).first;
        }
        chain.push_back(qit->second.get());
    }
}

void Qwen4ExpDirect::download_v16_logits_row(uint32_t row, float* dst) {
    if (row >= kV16) throw std::out_of_range("q4e_direct::download_v16_logits_row");
    const uint64_t rb = uint64_t(m_.cfg_.vocab) * 4ull;
    rt_->pdma_d2h_sync(v16_logits_dev_.address() + uint64_t(row) * rb, dst, rb);
}

void Qwen4ExpDirect::download_v16_raw_logits_rescaled(uint32_t row, float row_xsc, float* dst) {
    download_v16_logits_row(row, dst);
    const size_t V = m_.cfg_.vocab;
    const float* ws = lm_w_scale_host_.data();
    for (size_t i = 0; i < V; ++i) dst[i] *= (ws[i] * row_xsc);
}

void Qwen4ExpDirect::download_v16_topk64_all(TopK64Part out[16]) {
    constexpr uint64_t kValBytes  = 256ull * 3ull * kV16 * 4ull;
    constexpr uint64_t kMetaBytes = 64ull  * 3ull * kV16 * 4ull;
    alignas(64) uint8_t buf[2 * kValBytes + kMetaBytes];
    rt_->pdma_d2h_sync(v16_topk_dev_.address(), buf, sizeof(buf));
    const auto* meta = reinterpret_cast<const float*>(buf + 2 * kValBytes);
    for (uint32_t t = 0; t < kV16; ++t) {
        std::memcpy(out[t].val.data(), buf + uint64_t(t) * 768ull * 4ull, 768ull * 4ull);
        std::memcpy(out[t].idx.data(), buf + kValBytes + uint64_t(t) * 768ull * 4ull, 768ull * 4ull);
        const float* mt = meta + uint64_t(t) * 192ull;
        float mb = mt[0];
        for (uint32_t p = 1; p < 3; ++p) {
            const float mp = mt[p * 64u];
            if (std::isnan(mp) || mp > mb) mb = mp;
        }
        out[t].max_bound = mb;
        out[t].row_xsc = mt[1];
    }
}

void Qwen4ExpDirect::verify_block16(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                                    std::span<const int32_t> par, bool want_logits,
                                    std::vector<float>* logits_flat, std::array<int32_t, 16>* argmax_out,
                                    bool topk64) {
    if (!v16_ready_ || tokens.size() != kV16 || pos3d.size() != kV16 || par.size() != kV16)
        throw std::invalid_argument("q4e_direct::verify_block16: requires v16_ready and T==16");
    if (par[0] != -1)
        throw std::invalid_argument("q4e_direct::verify_block16: par[0] must be -1");
    bool is_linear = true;
    for (uint32_t t = 1; t < kV16; ++t) {
        if (par[t] < 0 || par[t] >= int32_t(t))
            throw std::invalid_argument("q4e_direct::verify_block16: par must be topologically ordered (0 <= par[t] < t)");
        if (par[t] != int32_t(t) - 1) is_linear = false;
    }
    if (m_.synapse_dirty_) {
        m_.stream_.synchronize();
        m_.synapse_dirty_ = false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t pos = m_.pos_;
    if (pos + kV16 > m_.max_ctx_) throw std::runtime_error("q4e_direct::verify_block16: context length exceeded max_context");
    if (pos + kV16 > m_.cap_) m_.set_capacity(m_.round_capacity(pos + kV16));

    const uint32_t total_rows = pos + kV16;
    const bool dense_qsa = (total_rows <= c.indexer_budget);
    if (!dense_qsa && !is_linear && !v16_sparse_tree_)
        throw std::invalid_argument("q4e_direct::verify_block16: sparse QSA (>2048 ctx) requires linear chain");

    v16_orig_pos_ = pos;
    v16_orig_ple_ctx_ = m_.ple_ctx_;
    v16_was_dense_qsa_ = dense_qsa;
    v16_pending_ = true;

    std::memset(v16_ctrl_host_.data(), 0, kV16OffPle);
    std::memcpy(v16_ctrl_host_.data() + kV16OffIds, tokens.data(), kV16 * 4);
    auto* rp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffRows);
    for (uint32_t t = 0; t < kV16; ++t) rp[t] = int32_t(pos + t);
    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPos0) = int32_t(pos);
    std::memcpy(v16_ctrl_host_.data() + kV16OffPar, par.data(), kV16 * 4);

    // Build 16-bit ancestor bitmask per node: bit j is 1 iff j is t or an ancestor of t
    auto* am = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAncMask);
    for (uint32_t t = 0; t < kV16; ++t) {
        int32_t mask = 0;
        for (int32_t j = int32_t(t); j >= 0; j = par[size_t(j)]) mask |= (1 << j);
        am[t] = mask;
    }

    m_.build_rope_tables(pos3d, reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffCos),
                         reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffSin));
    const bool do_ple = (c.ple.enabled && m_.ple_.loaded());
    if (do_ple) {
        m_.ple_.lookup_tree(tokens, par, m_.ple_ctx_, reinterpret_cast<uint16_t*>(v16_ctrl_host_.data() + kV16OffPle));
    }
    rt_->pdma_h2d_sync(v16_ctrl_host_.data(), v16_ctrl_dev_.address(), do_ple ? kV16CtrlBytes : kV16OffPle);

    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;
    const uint32_t d_S = dense_qsa ? dense_bucket(total_rows) : 0;
    const uint32_t s_NB = dense_qsa ? 0 : block_bucket(total_rows / c.indexer_compress);

    std::vector<DirectPlan*> chain;
    chain.reserve(c.layers + 80);
    chain.push_back(&get_v16_embed_plan());
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (do_ple && L == c.ple.layer_idx) chain.push_back(&get_v16_ple_plan(slot, side));
        if (!c.is_qsa[L]) {
            chain.push_back(&get_v16_gdn_plan(slot, L, side, ssm_side));
        } else {
            append_v16_qsa_attn_plans(chain, slot, L, side, d_S, s_NB);
            chain.push_back(&get_v16_qsa_moe_plan(L));
        }
    }
    if (want_logits || argmax_out) {
        const int hmode = (topk64 && v16_topk64_ready_ && !logits_flat) ? 2 : ((!want_logits && argmax_out != nullptr) ? 1 : 0);
        chain.push_back(&get_v16_head_plan(hmode));
    }

    rt_->flush_patches(chain);
    rt_->run_chain(chain);

    if (want_logits && logits_flat) {
        logits_flat->resize(uint64_t(kV16) * c.vocab);
        rt_->pdma_d2h_sync(v16_logits_dev_.address(), logits_flat->data(), uint64_t(kV16) * c.vocab * 4);
    }
    if (argmax_out) {
        if (!want_logits) {
            alignas(64) uint8_t buf[1024];
            rt_->pdma_d2h_sync(v16_am_dev_.address(), buf, 1024);
            const auto* vals = reinterpret_cast<const float*>(buf);
            const auto* idxs = reinterpret_cast<const int32_t*>(buf + 512);
            for (uint32_t t = 0; t < kV16; ++t) {
                float best_v = -3.402823466e+38f;
                int32_t best_i = 0;
                for (uint32_t p = 0; p < 3; ++p) {
                    const float v = vals[t * 3 + p];
                    const int32_t idx = idxs[t * 3 + p];
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
                (*argmax_out)[t] = best_i;
            }
        } else if (logits_flat) {
            for (uint32_t t = 0; t < kV16; ++t) {
                const float* row = logits_flat->data() + uint64_t(t) * c.vocab;
                (*argmax_out)[t] = int32_t(std::max_element(row, row + c.vocab) - row);
            }
        }
    }

    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4ExpDirect::commit_verify16(uint32_t acc, std::span<const int32_t> path,
                                     std::span<const int32_t> accepted_tokens, CommitNextDraft* next_draft) {
    if (!v16_pending_ || acc == 0 || acc > kV16 || path.size() < acc || accepted_tokens.size() < acc)
        throw std::invalid_argument("q4e_direct::commit_verify16: invalid acc/path");
    bool is_linear = true;
    for (uint32_t k = 0; k < acc; ++k) {
        if (path[k] < int32_t(k) || path[k] >= int32_t(kV16))
            throw std::invalid_argument("q4e_direct::commit_verify16: path must satisfy k <= path[k] < 16");
        if (k > 0 && path[k] <= path[k - 1])
            throw std::invalid_argument("q4e_direct::commit_verify16: path must be strictly increasing");
        if (path[k] != int32_t(k)) is_linear = false;
    }

    const int side = m_.state_side_;
    const int ssm_side = m_.ssm_side_;
    const bool need_compact = !is_linear;
    const bool need_qsa_idx = v16_was_dense_qsa_ || v16_sparse_tree_ || acc < kV16 || need_compact;

    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAcc) = int32_t(acc);
    auto* pp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPath);
    for (uint32_t k = 0; k < acc; ++k) pp[k] = path[k];
    for (uint32_t k = acc; k < kV16; ++k) pp[k] = 0;

    if (need_compact) {
        // Compact cos/sin rows in-place on host (hazard-free since path[k] >= k!) so q4e_qsa_idx_prep gets exact RoPE!
        auto* cos_p = reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffCos);
        auto* sin_p = reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffSin);
        for (uint32_t k = 0; k < acc; ++k) {
            const uint32_t src = uint32_t(path[k]);
            if (src != k) {
                std::memcpy(cos_p + size_t(k) * 32, cos_p + size_t(src) * 32, 32 * sizeof(float));
                std::memcpy(sin_p + size_t(k) * 32, sin_p + size_t(src) * 32, 32 * sizeof(float));
            }
        }
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffAcc, v16_ctrl_dev_.address() + kV16OffAcc,
                           (kV16OffSin + uint64_t(acc) * 32 * 4) - kV16OffAcc);
    } else {
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffAcc, v16_ctrl_dev_.address() + kV16OffAcc,
                           (kV16OffPath + kV16 * 4) - kV16OffAcc);
    }

    std::vector<DirectPlan*> chain;
    chain.reserve(10);
    append_v16_commit_plans(chain, m_.active_slot_, side, ssm_side, acc, need_qsa_idx, need_compact);

    static const bool want_overlap = !(std::getenv("G2E_Q4E_COMMIT_OVERLAP") &&
                                       std::string(std::getenv("G2E_Q4E_COMMIT_OVERLAP")) == "0");
    static const bool want_draft_overlap = !(std::getenv("G2E_Q4E_COMMIT_DRAFT_OVERLAP") &&
                                             std::string(std::getenv("G2E_Q4E_COMMIT_DRAFT_OVERLAP")) == "0");
    auto make_ing_ord = [](DirectPlan* a_tpc, bool ing_f8) {
        const size_t n_a = a_tpc->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + 6);
        if (ing_f8) {
            ord.push_back(0x8000u | 0u);
            ord.push_back(0x8000u | 1u);
            const size_t mid = std::min<size_t>(std::max<size_t>(1u, n_a / 2u), n_a);
            for (size_t k = 0; k < mid; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 2u);
            ord.push_back(0x8000u | 3u);
            for (size_t k = mid; k < n_a; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 4u);
        } else {
            ord.push_back(0x8000u | 0u);
            const size_t mid = std::min<size_t>(std::max<size_t>(1u, n_a / 2u), n_a);
            for (size_t k = 0; k < mid; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 1u);
            ord.push_back(0x8000u | 2u);
            for (size_t k = mid; k < n_a; ++k) ord.push_back(uint16_t(k));
            ord.push_back(0x8000u | 3u);
        }
        return ord;
    };
    auto interleave_tpc_mme = [](DirectPlan* a_tpc, DirectPlan* b_mme, size_t b_lead) {
        const size_t n_a = a_tpc->stage_count();
        const size_t n_b = b_mme->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + n_b);
        const size_t lead = std::min(b_lead, n_b);
        for (size_t k = 0; k < lead; ++k) ord.push_back(uint16_t(0x8000u | k));
        const size_t rem_b = n_b - lead;
        if (rem_b == 0) {
            for (size_t k = 0; k < n_a; ++k) ord.push_back(uint16_t(k));
            return ord;
        }
        size_t ai = 0;
        for (size_t bi = 0; bi < rem_b; ++bi) {
            const size_t target_a = std::min(n_a, ((bi + 1u) * n_a + rem_b - 1u) / rem_b);
            while (ai < target_a) ord.push_back(uint16_t(ai++));
            ord.push_back(uint16_t(0x8000u | (lead + bi)));
        }
        while (ai < n_a) ord.push_back(uint16_t(ai++));
        return ord;
    };
    auto burst_after_lead = [](DirectPlan* a_tpc, DirectPlan* b_mme, size_t b_lead) {
        const size_t n_a = a_tpc->stage_count();
        const size_t n_b = b_mme->stage_count();
        std::vector<uint16_t> ord;
        ord.reserve(n_a + n_b);
        const size_t lead = std::min(b_lead, n_b);
        for (size_t k = 0; k < lead; ++k) ord.push_back(uint16_t(0x8000u | k));
        for (size_t k = 0; k < n_a; ++k) ord.push_back(uint16_t(k));
        for (size_t k = lead; k < n_b; ++k) ord.push_back(uint16_t(0x8000u | k));
        return ord;
    };

    bool ingested = false;
    if (next_draft) next_draft->done = false;
    if (want_overlap && rt_->chain_enabled() && !chain.empty() &&
        m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
        DirectPlan* taps_p = (need_compact && v16_commit_taps_plan_) ? v16_commit_taps_plan_.get() : nullptr;
        DirectPlan* kv_p   = need_compact ? v16_commit_kv_plans_.at(m_.active_slot_).get() : nullptr;
        DirectPlan* qsa_p  = need_qsa_idx ? chain.back() : nullptr;
        const size_t n_gdn = v16_commit_gdn_plans_.size();

        if (want_draft_overlap && next_draft && next_draft->out) {
            bool ing_f8 = false;
            uint32_t pass1_nodes = 0;
            std::vector<DirectPlan*> d_plans;
            if (m_.dflash2_->prepare_ingest_and_draft16_waves(
                    m_.taps_dev_.address(), acc, v16_orig_pos_,
                    next_draft->next_anchor, next_draft->temp, next_draft->rand_u_64,
                    ing_f8, pass1_nodes, d_plans) &&
                d_plans.size() >= 3u) {
                const size_t n_dl = d_plans.size() - 3u;
                std::vector<DirectWave> waves;
                waves.reserve(d_plans.size() + 3u);
                if (taps_p) waves.push_back({taps_p, nullptr, {}});
                waves.push_back({chain[0], d_plans[0], make_ing_ord(chain[0], ing_f8)});
                waves.push_back({d_plans[1], nullptr, {}});
                size_t gdn_i = 1u;
                bool kv_done = (kv_p == nullptr);
                for (size_t L = 0; L < n_dl; ++L) {
                    DirectPlan* dl_p = d_plans[2u + L];
                    if (gdn_i < n_gdn && !(L + 1u == n_dl && !kv_done)) {
                        DirectPlan* gp = chain[gdn_i++];
                        waves.push_back({gp, dl_p, interleave_tpc_mme(gp, dl_p, 2u)});
                    } else if (!kv_done) {
                        waves.push_back({kv_p, dl_p, burst_after_lead(kv_p, dl_p, 4u)});
                        kv_done = true;
                    } else {
                        waves.push_back({dl_p, nullptr, {}});
                    }
                }
                if (!kv_done) waves.push_back({kv_p, nullptr, {}});
                DirectPlan* head_p = d_plans.back();
                bool qsa_done = (qsa_p == nullptr);
                if (!qsa_done && v16_fast_qsa_commit_) {
                    const size_t h_lead = (head_p->stage_count() >= 7u) ? 4u : 3u;
                    waves.push_back({qsa_p, head_p, burst_after_lead(qsa_p, head_p, h_lead)});
                    qsa_done = true;
                } else {
                    waves.push_back({head_p, nullptr, {}});
                }
                while (gdn_i < n_gdn) waves.push_back({chain[gdn_i++], nullptr, {}});
                if (!qsa_done) waves.push_back({qsa_p, nullptr, {}});

                rt_->run_waves(waves);
                m_.dflash2_->finalize_overlapped_draft16(
                    v16_orig_pos_ + acc, next_draft->next_anchor, next_draft->temp,
                    next_draft->rand_u_64, pass1_nodes, *next_draft->out);
                next_draft->done = true;
                ingested = true;
            }
        }
        if (!ingested) {
            bool ing_f8 = false;
            DirectPlan* ing_p = m_.dflash2_->prepare_ingest_wave_plan(m_.taps_dev_.address(), acc, v16_orig_pos_, ing_f8);
            if (ing_p) {
                std::vector<DirectWave> waves;
                waves.reserve(chain.size() + 1);
                if (taps_p) waves.push_back({taps_p, nullptr, {}});
                waves.push_back({chain[0], ing_p, make_ing_ord(chain[0], ing_f8)});
                for (size_t ci = 1; ci < chain.size(); ++ci) {
                    if (chain[ci] != taps_p) waves.push_back({chain[ci], nullptr, {}});
                }
                rt_->run_waves(waves);
                m_.dflash2_->advance_ctx_pos(v16_orig_pos_ + acc);
                ingested = true;
            }
        }
    }
    if (!ingested) {
        rt_->flush_patches(chain);
        rt_->run_chain(chain);
    }

    auto ctx = v16_orig_ple_ctx_;
    for (uint32_t i = 0; i < acc; ++i) {
        ctx[0] = ctx[1];
        ctx[1] = accepted_tokens[i];
    }
    m_.ple_ctx_ = ctx;
    m_.state_side_ = 1 - side;
    m_.ssm_side_ = 1 - ssm_side;
    m_.pos_ = v16_orig_pos_ + acc;
    v16_pending_ = false;

    if (!ingested && m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
        m_.dflash2_->ingest_context(m_.taps_dev_.address(), acc, v16_orig_pos_);
    }
}

void Qwen4ExpDirect::profile_v16() {
    if (!v16_ready_) return;
    auto bench = [&](const char* name, DirectPlan& p, int mult, int reps = 5) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(reps);
        std::fprintf(stderr, "[v16_prof] %-24s %7.1f us  (x%-2d = %6.2f ms)\n", name, us, mult, us * mult / 1000.0);
        return us;
    };
    const uint32_t slot = m_.active_slot_;
    const int side = m_.state_side_, ssm_side = m_.ssm_side_;
    bench("v16_embed", get_v16_embed_plan(), 1);
    if (m_.cfg_.ple.enabled && m_.ple_.loaded()) bench("v16_ple", get_v16_ple_plan(slot, side), 1);
    bench("v16_gdn_L0 (full)", get_v16_gdn_plan(slot, 0, side, ssm_side), 36);
    std::vector<DirectPlan*> qa;
    append_v16_qsa_attn_plans(qa, slot, 3, side, 256, 0);
    bench("v16_qsa_attn_L3 (S=256)", *qa[0], 12);
    if (v16_sparse_tree_) {
        std::vector<DirectPlan*> qas;
        append_v16_qsa_attn_plans(qas, slot, 3, side, 0, 2048);
        bench("v16_qsa_attn_L3 (Sp2048)", *qas[0], 12);
    }
    bench("v16_qsa_moe_L3 (full)", get_v16_qsa_moe_plan(3), 12);
    bench("v16_head_argmax", get_v16_head_plan(1), 1);
    if (v16_topk64_ready_) bench("v16_head_topk64", get_v16_head_plan(2), 1);

    // Commit cost benchmark (linear acc=12)
    {
        *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAcc) = 12;
        auto* pp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPath);
        for (uint32_t k = 0; k < 16; ++k) pp[k] = int32_t(k);
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffAcc, v16_ctrl_dev_.address() + kV16OffAcc,
                           (kV16OffPath + kV16 * 4) - kV16OffAcc);
        std::vector<DirectPlan*> cc;
        append_v16_commit_plans(cc, slot, side, ssm_side, 12, true, false);
        rt_->flush_patches(cc);
        rt_->run_chain(cc);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 5; ++r) rt_->run_chain(cc);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        std::fprintf(stderr, "[v16_prof] %-24s %7.1f us  (x1  = %6.2f ms)\n", "v16_commit (acc=12)", us, us / 1000.0);
    }

    const auto& c = m_.cfg_;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
    const uint32_t H = c.hidden, F = c.moe_inter, E = c.experts, J = c.topk;
    const uint32_t Cg = c.gdn_conv_channels(), HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, u8 = DType::U8, f8 = DType::F8;
    {
        DirectPlan P(*rt_); int nsob = 0;
        v16_append_hc_read(P, nsob, v16_.h0, Lw16(0, "ahc."), -1, 0, -1, true);
        P.prepare(); bench("  v16_hc_read", P, 97);
    }
    {
        DirectPlan P(*rt_);
        const auto& t_skq = mme_.at("v16_gdn_skq");
        int nsob = 0;
        const int s1 = nsob++, s2 = nsob++;
        const DirectTpcTensor tp[] = {
            v16tt(v16_gdn_qkv_c_.address(), bf, {Cg, kV16}), v16tt(v16_gdn_ba_.address(), bf, {2 * HV, kV16}),
            v16tt(W(0, "gdn.neg_a"), f32, {HV}), v16tt(W(0, "gdn.dt_bias"), f32, {HV}),
            v16tt(v16_ctrl_dev_.address() + kV16OffPar, i32, {kV16}),
            v16tt(v16_gdn_kq_.address(), f32, {DK, 32, HV}), v16tt(v16_gdn_meta_.address(), f32, {576, HV}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_chunk16_prep_f32_gaudi2"), tp, {}, {c.lin_k_heads, 1, 1, 1, 1}, 0, c.lin_k_heads, -1, 0, s1);
        P.add_mme(t_skq, v16_gdn_kq_.address(), m_.gdn_ssm_[ssm_side][0].address(), v16_.gdn_pr, 0, s1, c.lin_k_heads, s2);
        const DirectTpcTensor ts[] = {
            v16tt(v16_.gdn_pr, f32, {DV, 32, HV}), v16tt(v16_gdn_qkv_c_.address(), bf, {Cg, kV16}),
            v16tt(v16_.gdn_qkvz, bf, {Cg + HV * DV, kV16}), v16tt(v16_gdn_meta_.address(), f32, {576, HV}),
            v16tt(W(0, "gdn.norm"), bf, {DV}), v16tt(v16_ctrl_dev_.address() + kV16OffPar, i32, {kV16}),
            v16tt(v16_gdn_u_.address(), f32, {DV, 16, HV}),
            v16tt(v16_.attn_gated, bf, {HV * DV, kV16}),
        };
        P.add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_bf16_gaudi2"), ts, v16srf(c.eps), {HV, 1, 1, 1, 1}, 0, 24, s2, t_skq.signal_count, -1);
        P.prepare(); bench("  v16_gdn_c16 (MME+TPC)", P, 36);
    }
    if (v16_hyb_moe_ && v16_hyb_m12_) {
        {
            DirectPlan P(*rt_);
            const DirectTpcTensor tu[] = {
                v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                v16tt(v16_.u_m1, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(W(3, "w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W(3, "w13.bs"), f8, {2 * F, H / 16, E}),
                v16tt(W(3, "w13.g"), f32, {2, E}),
                v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_up_f8_m12_row_gaudi2"), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            P.prepare(); bench("  v16_moe_up_m12 (1q)", P, 48);
        }
        {
            DirectPlan P(*rt_);
            const DirectTpcTensor td[] = {
                v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                v16tt(v16_.u_m2, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                v16tt(W(3, "w2.wq"), u8, {H, F / 2, E}), v16tt(W(3, "w2.bs"), f8, {H, F / 16, E}),
                v16tt(W(3, "w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
            };
            P.add_tpc_grid(isa_.at("q4e_moe_dn_f8_m12_gaudi2"), td, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            P.prepare(); bench("  v16_moe_dn_m12 (1q)", P, 48);
        }
        int32_t ucnt = 0, cm12 = 0;
        rt_->pdma_d2h_sync(v16_.u_exp + 160 * 4, &ucnt, 4);
        rt_->pdma_d2h_sync(v16_.u_m1  + 160 * 4, &cm12, 4);
        std::fprintf(stderr, "[v16_prof] L3 light_U=%d m12_chunks=%d (remaining heavy on MME)\n", ucnt, cm12);
    } else if (v16_moe_f8_) {
        {
            DirectPlan P(*rt_);
            auto add_u = [&](uint64_t qa, const char* kn) {
                const DirectTpcTensor tu[] = {
                    v16tt(v16_.xq_f8, f8, {H, kV16}), v16tt(v16_.xq_sc, f32, {192, kV16}),
                    v16tt(qa, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W(3, "w13.wq"), u8, {2 * F, H / 2, E}), v16tt(W(3, "w13.bs"), f8, {2 * F, H / 16, E}),
                    v16tt(W(3, "w13.g"), f32, {2, E}),
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kn), tu, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            };
            add_u(v16_.u_mN, "q4e_moe_up_f8_m4_gaudi2");
            add_u(v16_.u_m2, "q4e_moe_up_f8_m2_gaudi2");
            add_u(v16_.u_m1, "q4e_moe_up_f8_m1_gaudi2");
            P.prepare(); bench("  v16_moe_up_f8 (3q TPC)", P, 48);
        }
        {
            DirectPlan P(*rt_);
            auto add_d = [&](uint64_t qa, const char* kn) {
                const DirectTpcTensor td[] = {
                    v16tt(v16_.mlp_act_f8, f8, {256, F / 128, J, kV16}), v16tt(v16_.mlp_act_sc, f32, {64, F / 128, J, kV16}),
                    v16tt(qa, i32, {161}), v16tt(v16_.u_exp, i32, {161}),
                    v16tt(v16_.u_tok, i32, {16, 160}), v16tt(v16_.u_slot, i32, {16, 160}),
                    v16tt(W(3, "w2.wq"), u8, {H, F / 2, E}), v16tt(W(3, "w2.bs"), f8, {H, F / 16, E}),
                    v16tt(W(3, "w2.g"), f32, {E}), v16tt(v16_.mlp_ys, bf, {H, J, kV16}),
                };
                P.add_tpc_grid(isa_.at(kn), td, {}, {24, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            };
            add_d(v16_.u_mN, "q4e_moe_dn_f8_m4_gaudi2");
            add_d(v16_.u_m2, "q4e_moe_dn_f8_m2_gaudi2");
            add_d(v16_.u_m1, "q4e_moe_dn_f8_m1_gaudi2");
            P.prepare(); bench("  v16_moe_dn_f8 (3q TPC)", P, 48);
        }
        int32_t ucnt = 0, c1 = 0, c2 = 0, c4 = 0;
        rt_->pdma_d2h_sync(v16_.u_exp + 160 * 4, &ucnt, 4);
        rt_->pdma_d2h_sync(v16_.u_m1  + 160 * 4, &c1,   4);
        rt_->pdma_d2h_sync(v16_.u_m2  + 160 * 4, &c2,   4);
        rt_->pdma_d2h_sync(v16_.u_mN  + 160 * 4, &c4,   4);
        std::fprintf(stderr, "[v16_prof] L3 unique experts U=%d / 160 (c4=%d c2=%d c1=%d)\n", ucnt, c4, c2, c1);
    }
}

// ============================================================================================================
// 2-Slot Batched Speculative Verify (2 x T=8 = 16 rows sharing ONE FP8 dense + Hybrid MoE + LM Head pass!)
// ============================================================================================================
DirectPlan& Qwen4ExpDirect::get_b2x8_ple_plan(uint32_t slotA, int sideA, uint32_t slotB, int sideB) {
    auto slot_ple = [&](uint32_t s, int sd) {
        return (s == m_.active_slot_) ? m_.ple_conv_[sd].address() : m_.seqs_[s].ple_conv[sd].address();
    };
    if (!b2x8_ple_plan_) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t L = c.ple.layer_idx;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
        const auto bf = DType::BF16;
        const auto seps = v16srf(c.eps);
        int nsob = 0;

        const int s_kv = nsob++;
        const auto& tk = mme_.at("v16_ple_key");
        const auto& tv = mme_.at("v16_ple_val");
        const uint64_t ple_addr = v16_ctrl_dev_.address() + kV16OffPle;
        P->add_mme(tk, ple_addr, W("ple.key_proj"), v16_.ple_k, 0, -1, 0, s_kv);
        P->add_mme(tv, ple_addr, W("ple.value_proj"), v16_.ple_v, 0, -1, 0, s_kv);
        const uint32_t kv_cnt = tk.signal_count + tv.signal_count;

        const int s_nq = nsob++;
        {
            const DirectTpcTensor t[] = {v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(W("ple.norm_query"), bf, {HC_H}), v16tt(v16_.ple_qn, bf, {HC_H, kV16})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, kV16, 1, 1, 1}, 1, kV16, -1, 0, s_nq);
        }
        {
            const DirectTpcTensor t[] = {v16tt(v16_.ple_k, bf, {HC_H, kV16}), v16tt(W("ple.norm_key"), bf, {HC_H}), v16tt(v16_.ple_kn, bf, {HC_H, kV16})};
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, kV16, 1, 1, 1}, 1, kV16, s_kv, kv_cnt, s_nq);
        }
        const int s_gv = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.ple_kn, bf, {HC_H, kV16}), v16tt(v16_.ple_qn, bf, {HC_H, kV16}),
                v16tt(v16_.ple_v, bf, {H, kV16}), v16tt(v16_.ple_gv, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_ple_gate_bf16_gaudi2"), t, {}, {4, kV16, 1, 1, 1}, 1, kV16, s_nq, 2 * kV16, s_gv);
        }
        const int s_gvn = nsob++;
        {
            const DirectTpcTensor t[] = {
                v16tt(v16_.ple_gv, bf, {HC_H, kV16}), v16tt(W("ple.norm_conv"), bf, {HC_H}), v16tt(v16_ple_gvn_.address(), bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_norm_bf16_gaudi2"), t, seps, {4, kV16, 1, 1, 1}, 1, kV16, s_gv, kV16, s_gvn);
        }
        const uint64_t half_h = 8ull * HC_H * 2;
        for (uint32_t half = 0; half < 2; ++half) {
            const uint64_t off   = half * half_h;
            const uint32_t sl    = (half == 0) ? slotA : slotB;
            const int sd         = (half == 0) ? sideA : sideB;
            const uint64_t par_h = v16_ctrl_dev_.address() + kV16OffPar + uint64_t(half) * 64ull;
            const DirectTpcTensor t[] = {
                v16tt(v16_ple_gvn_.address() + off, bf, {HC_H, 8}), v16tt(v16_.ple_gv + off, bf, {HC_H, 8}),
                v16tt(v16_.h0 + off, bf, {HC_H, 8}),
                v16tt(slot_ple(sl, sd), bf, {HC_H, SL}), v16tt(W("ple.conv_w"), bf, {HC_H, c.ple.conv_kernel}),
                v16tt(par_h, DType::I32, {8}), v16tt(v16_.h0 + off, bf, {HC_H, 8}),
            };
            const int tags[] = {-1, -1, -1, int(half), -1, -1, -1};
            P->add_tpc_grid(isa_.at("q4e_ple_conv_v16_tree_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1},
                            0, 24, (half == 0) ? s_gvn : -1, (half == 0) ? kV16 : 0u, -1, 0xf, tags);
        }
        P->prepare();
        b2x8_ple_plan_ = std::move(P);
    }
    b2x8_ple_plan_->patch_addr(0, slot_ple(slotA, sideA));
    b2x8_ple_plan_->patch_addr(1, slot_ple(slotB, sideB));
    return *b2x8_ple_plan_;
}

DirectPlan& Qwen4ExpDirect::get_b2x8_gdn_plan(uint32_t L, uint32_t slotA, int sideA, int ssmA,
                                              uint32_t slotB, int sideB, int ssmB) {
    const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
    auto slot_conv = [&](uint32_t s, int sd) {
        return (s == m_.active_slot_) ? m_.gdn_conv_[sd][gi].address() : m_.seqs_[s].gdn_conv[sd][gi].address();
    };
    auto slot_ssm = [&](uint32_t s, int sd) {
        return (s == m_.active_slot_) ? m_.gdn_ssm_[sd][gi].address() : m_.seqs_[s].gdn_ssm[sd][gi].address();
    };

    auto it = b2x8_gdn_plans_.find(L);
    if (it == b2x8_gdn_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const auto& c = m_.cfg_;
        const uint32_t H = c.hidden, HC_H = c.hc_hidden();
        const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
        const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const uint64_t qkv_c_base = v16_gdn_qkv_c_.address() + uint64_t(gi) * kV16 * Cg * 2;
        const uint64_t raw_base   = v16_gdn_raw_.address()   + uint64_t(gi) * kV16 * Cg * 2;
        const uint64_t ba_base    = v16_gdn_ba_.address()    + uint64_t(gi) * kV16 * 2 * HV * 2;
        const uint64_t kq_base    = v16_gdn_kq_.address()    + uint64_t(gi) * HV * 32 * DK * 4;
        const uint64_t u_base     = v16_gdn_u_.address()     + uint64_t(gi) * HV * 16 * DV * 4;
        const uint64_t meta_base  = v16_gdn_meta_.address()  + uint64_t(gi) * HV * 1152 * 4;
        int nsob = 0;

        const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
        const bool gdn_qkvz_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v16_gdn_qkvz_f8");
        const bool gdn_qkvz_f8s = gdn_qkvz_f8 && v16_fuse_f8s_;
        const bool skip_ahc_norm = v16_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
        const int s_xa = nsob++;
        const uint32_t xa_cnt = v16_append_hc_read(*P, nsob, v16_.h0, Lw16(L, "ahc."), -1, 0, s_xa, true,
                                                   skip_ahc_norm, gdn_qkvz_f8, true);

        const int s_qkvz = nsob++;
        uint32_t qkvz_cnt = 0;
        const auto& t_ba = mme_.at("v16_gdn_ba");
        if (gdn_qkvz_f8) {
            int q_sob = s_xa;
            uint32_t q_cnt = xa_cnt;
            if (!v16_fuse_hc_q8_) {
                const int s_xq = nsob++;
                const DirectTpcTensor t[] = {v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_xa, xa_cnt, s_xq);
                q_sob = s_xq; q_cnt = kV16;
            }
            const auto& t_qkvz = mme_.at("v16_gdn_qkvz_f8");
            static const bool want_ba_tpc = (std::getenv("G2E_Q4E_GDN_BA_TPC") &&
                                             std::string(std::getenv("G2E_Q4E_GDN_BA_TPC")) == "1");
            const bool use_ba_tpc = want_ba_tpc && isa_.count("q4e_gdn_ba_v8_bf16_gaudi2") != 0;
            if (gdn_qkvz_f8s) {
                P->add_mme(t_qkvz, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.qkvz")), v16_.gdn_qkvz, 0, q_sob, q_cnt, s_qkvz);
                if (use_ba_tpc) {
                    const DirectTpcTensor tb[] = {
                        v16tt(v16_.x_in, bf, {H, kV16}), v16tt(W("gdn.ba"), bf, {H, 2 * HV}), v16tt(ba_base, bf, {2 * HV * kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_gdn_ba_v8_bf16_gaudi2"), tb, {}, {kV16 / 4, 1, 1, 1, 1}, 0, kV16 / 4,
                                    q_sob, q_cnt, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + (kV16 / 4);
                } else {
                    P->add_mme(t_ba, v16_.x_in, W("gdn.ba"), ba_base, 0, -1, 0, s_qkvz);
                    qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
                }
            } else {
                const int s_qm = nsob++;
                P->add_mme(t_qkvz, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.qkvz")), v16_.gdn_qkvz, 0, q_sob, q_cnt, s_qm);
                P->add_mme(t_ba,   v16_.x_in,  W("gdn.ba"),                     ba_base,       0, -1,    0,     s_qkvz);
                {
                    const uint32_t Nq = Cg + HV * DV;
                    const DirectTpcTensor t[] = {
                        v16tt(v16_.gdn_qkvz, bf, {Nq, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                        v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Nq}), v16tt(v16_.gdn_qkvz, bf, {Nq, kV16}),
                    };
                    P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                    s_qm, t_qkvz.signal_count, s_qkvz);
                }
                qkvz_cnt = t_ba.signal_count + 24u;
            }
        } else {
            const auto& t_qkvz = mme_.at("v16_gdn_qkvz");
            P->add_mme(t_qkvz, v16_.x_in, W("gdn.qkvz"), v16_.gdn_qkvz, 0, s_xa, xa_cnt, s_qkvz);
            P->add_mme(t_ba,   v16_.x_in, W("gdn.ba"),   ba_base,       0, -1,   0,      s_qkvz);
            qkvz_cnt = t_qkvz.signal_count + t_ba.signal_count;
        }

        // Strictly FIFO race-free 2-slot overlapped Tree-8 GDN with fused f8s + HK-dedup chunk16_prep!
        //   conv0 (wait s_qkvz) -> conv1 (no fence) -> [s_conv==48]
        //   -> prep0 (wait s_conv, 16 TPCs) -> MME skq0
        //   -> prep1 (no fence, overlaps MME skq0!) -> MME skq1
        //   -> solve0 (wait s_skq0, overlaps MME skq1!) -> solve1 (wait s_skq1) -> [s_ssm==48].
        const int s_conv   = nsob++;
        const int s_c8p[2] = {nsob++, nsob++};
        const int s_skq[2] = {nsob++, nsob++};
        const int s_ssm    = nsob++;
        const auto& t_skq  = mme_.at("v8_gdn_skq");
        const uint32_t h_sl[2] = {slotA, slotB};
        const int h_sd[2]      = {sideA, sideB};
        const int h_ssd[2]     = {ssmA, ssmB};
        auto h_qkvz = [&](uint32_t h) { return v16_.gdn_qkvz   + uint64_t(h) * 8ull * (Cg + HV * DV) * 2; };
        auto h_xsc  = [&](uint32_t h) { return v16_.xq_sc      + uint64_t(h) * 8ull * 64ull * 4; };
        auto h_qkvc = [&](uint32_t h) { return qkv_c_base      + uint64_t(h) * 8ull * Cg * 2; };
        auto h_raw  = [&](uint32_t h) { return raw_base        + uint64_t(h) * 8ull * Cg * 2; };
        auto h_ba   = [&](uint32_t h) { return ba_base         + uint64_t(h) * 8ull * 2 * HV * 2; };
        auto h_kq   = [&](uint32_t h) { return kq_base         + uint64_t(h) * HV * 16 * DK * 4; };
        auto h_u    = [&](uint32_t h) { return u_base          + uint64_t(h) * HV * 8  * DV * 4; };
        auto h_meta = [&](uint32_t h) { return meta_base       + uint64_t(h) * HV * 576 * 4; };
        auto h_pr   = [&](uint32_t h) { return v16_.gdn_pr     + uint64_t(h) * HV * 16 * DV * 4; };
        auto h_ag   = [&](uint32_t h) { return v16_.attn_gated + uint64_t(h) * 8ull * HV * DV * 2; };
        auto h_par  = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffPar + uint64_t(h) * 64ull; };

        for (uint32_t half = 0; half < 2; ++half) {
            const int conv_tag = int(half * 2);
            if (gdn_qkvz_f8s) {
                const DirectTpcTensor t[] = {
                    v16tt(h_qkvz(half), bf, {Cg + HV * DV, 8}),
                    v16tt(h_xsc(half), f32, {64, 8}),
                    v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                    v16tt(slot_conv(h_sl[half], h_sd[half]), bf, {Cg, KC - 1}),
                    v16tt(W("gdn.conv"), bf, {Cg, KC}),
                    v16tt(h_par(half), i32, {8}),
                    v16tt(h_qkvc(half), bf, {Cg, 8}),
                    v16tt(h_raw(half), bf, {Cg, 8}),
                };
                const int tags[] = {-1, -1, -1, conv_tag, -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_f8s_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                0, 24, (half == 0) ? s_qkvz : -1, (half == 0) ? qkvz_cnt : 0u, s_conv, 0xf, tags);
            } else {
                const DirectTpcTensor t[] = {
                    v16tt(h_qkvz(half), bf, {Cg + HV * DV, 8}),
                    v16tt(slot_conv(h_sl[half], h_sd[half]), bf, {Cg, KC - 1}),
                    v16tt(W("gdn.conv"), bf, {Cg, KC}),
                    v16tt(h_par(half), i32, {8}),
                    v16tt(h_qkvc(half), bf, {Cg, 8}),
                    v16tt(h_raw(half), bf, {Cg, 8}),
                };
                const int tags[] = {-1, conv_tag, -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_gdn_conv_v16_tree_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                0, 24, (half == 0) ? s_qkvz : -1, (half == 0) ? qkvz_cnt : 0u, s_conv, 0xf, tags);
            }
        }
        for (uint32_t half = 0; half < 2; ++half) {
            const int ssm_tag = int(half * 2 + 1);
            const DirectTpcTensor t[] = {
                v16tt(h_qkvc(half), bf, {Cg, 8}),
                v16tt(h_ba(half), bf, {2 * HV, 8}),
                v16tt(W("gdn.neg_a"), f32, {HV}),
                v16tt(W("gdn.dt_bias"), f32, {HV}),
                v16tt(h_par(half), i32, {8}),
                v16tt(h_kq(half), f32, {DK, 16, HV}),
                v16tt(h_meta(half), f32, {576, HV}),
            };
            P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_prep_f32_gaudi2"), t, {}, {c.lin_k_heads, 1, 1, 1, 1},
                            0, c.lin_k_heads, (half == 0) ? s_conv : -1, (half == 0) ? 48u : 0u, s_c8p[half]);
            P->add_mme(t_skq, h_kq(half), slot_ssm(h_sl[half], h_ssd[half]), h_pr(half), 0,
                       s_c8p[half], c.lin_k_heads, s_skq[half], {-1, ssm_tag, -1, -1});
        }
        for (uint32_t half = 0; half < 2; ++half) {
            if (gdn_qkvz_f8s) {
                const DirectTpcTensor t[] = {
                    v16tt(h_pr(half), f32, {DV, 16, HV}),
                    v16tt(h_qkvc(half), bf, {Cg, 8}),
                    v16tt(h_qkvz(half), bf, {Cg + HV * DV, 8}),
                    v16tt(h_xsc(half), f32, {64, 8}),
                    v16tt(fp8_sint_addr(Lw16(L, "gdn.qkvz")), f32, {Cg + HV * DV}),
                    v16tt(h_meta(half), f32, {576, HV}),
                    v16tt(W("gdn.norm"), bf, {DV}),
                    v16tt(h_par(half), i32, {8}),
                    v16tt(h_u(half), f32, {DV, 8, HV}),
                    v16tt(h_ag(half), bf, {HV * DV, 8}),
                };
                P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_f8s_bf16_gaudi2"), t, v16srf(c.eps), {HV, 1, 1, 1, 1},
                                0, 24, s_skq[half], t_skq.signal_count, s_ssm);
            } else {
                const DirectTpcTensor t[] = {
                    v16tt(h_pr(half), f32, {DV, 16, HV}),
                    v16tt(h_qkvc(half), bf, {Cg, 8}),
                    v16tt(h_qkvz(half), bf, {Cg + HV * DV, 8}),
                    v16tt(h_meta(half), f32, {576, HV}),
                    v16tt(W("gdn.norm"), bf, {DV}),
                    v16tt(h_par(half), i32, {8}),
                    v16tt(h_u(half), f32, {DV, 8, HV}),
                    v16tt(h_ag(half), bf, {HV * DV, 8}),
                };
                P->add_tpc_grid(isa_.at("q4e_gdn_chunk16_solve_bf16_gaudi2"), t, v16srf(c.eps), {HV, 1, 1, 1, 1},
                                0, 24, s_skq[half], t_skq.signal_count, s_ssm);
            }
        }

        // Shared 16-row GDN out_proj + HC inject/norm + Hybrid MoE + DFlash2 tap capture!
        const int s_ya = nsob++;
        uint32_t ya_cnt = 0;
        const bool gdn_out_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8");
        const bool gdn_out_f8s = gdn_out_f8 && v16_fuse_f8s_;
        if (gdn_out_f8) {
            const int s_oq = nsob++;
            {
                const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {HV * DV, kV16}), v16tt(v16_.xq_f8, DType::F8, {HV * DV, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, s_ssm, 48, s_oq);
            }
            const auto& t_out = mme_.at("v16_out_6144_f8");
            if (gdn_out_f8s) {
                P->add_mme(t_out, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.out")), v16_.y_out, 0, s_oq, kV16, s_ya);
                ya_cnt = t_out.signal_count;
            } else {
                const int s_om = nsob++;
                P->add_mme(t_out, v16_.xq_f8, fp8_q_addr(Lw16(L, "gdn.out")), v16_.y_out, 0, s_oq, kV16, s_om);
                const DirectTpcTensor t[] = {
                    v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                s_om, t_out.signal_count, s_ya);
                ya_cnt = 24u;
            }
        } else {
            const auto& t_out = mme_.at("v16_out_6144");
            P->add_mme(t_out, v16_.attn_gated, W("gdn.out"), v16_.y_out, 0, s_ssm, 48, s_ya);
            ya_cnt = t_out.signal_count;
        }

        const int s_hmid = nsob++;
        uint32_t hmid_cnt = 24u;
        if (gdn_out_f8s && v16_fuse_hc_f8_) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, v16srf(c.eps), {kV16, 1, 1, 1, 1}, 0, kV16,
                            s_ya, ya_cnt, s_hmid);
            hmid_cnt = kV16;
        } else if (gdn_out_f8s) {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "gdn.out")), f32, {H}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, v16srf(c.eps), {4 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        } else {
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, v16srf(c.eps), {4 * kV16, 1, 1, 1, 1}, 0, 24,
                            s_ya, ya_cnt, s_hmid);
        }

        const int tap_idx = (L < m_.tap_idx_map_.size() && m_.taps_dev_.address() != 0) ? m_.tap_idx_map_[L] : -1;
        if (tap_idx >= 0) {
            const int s_done = nsob++;
            const uint32_t done_cnt = v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, s_hmid, hmid_cnt, s_done, true);
            const int32_t ti = int32_t(tap_idx);
            const DirectTpcTensor t[] = {
                v16tt(v16_.h0, bf, {HC_H, kV16}),
                v16tt(m_.taps_dev_.address(), bf, {5 * H, kV16}),
            };
            P->add_tpc_grid(isa_.at("q4e_hc_mean_bf16_gaudi2"), t, v16srf(ti), {H / 128, kV16, 1, 1, 1}, 0, 20, s_done, done_cnt, -1);
        } else {
            v16_append_moe(*P, nsob, L, v16_.h1, v16_.h0, s_hmid, hmid_cnt, -1, true);
        }

        P->prepare();
        it = b2x8_gdn_plans_.emplace(L, std::move(P)).first;
    }
    DirectPlan& ref = *it->second;
    ref.patch_addr(0, slot_conv(slotA, sideA));
    ref.patch_addr(1, slot_ssm(slotA, ssmA));
    ref.patch_addr(2, slot_conv(slotB, sideB));
    ref.patch_addr(3, slot_ssm(slotB, ssmB));
    return ref;
}

DirectPlan& Qwen4ExpDirect::get_b2x8_qsa_plan(uint32_t L, uint32_t slotA, uint32_t dense_S0, uint32_t sparse_NB0,
                                              uint32_t slotB, uint32_t dense_S1, uint32_t sparse_NB1) {
    const auto& c = m_.cfg_;
    const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), NH = c.heads, KV = c.kv_heads, G = NH / KV, D = c.head_dim;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID;
    const uint32_t slots[2] = {slotA, slotB};
    const uint32_t d_S[2]   = {dense_S0, dense_S1};
    const uint32_t s_NB[2]  = {sparse_NB0, sparse_NB1};
    uint32_t caps[2] = {0, 0};
    uint64_t kc_a[2] = {0, 0}, vc_a[2] = {0, 0}, bk_a[2] = {0, 0}, kv_str[2] = {0, 0};
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t sl = slots[h];
        caps[h]   = (sl == m_.active_slot_) ? m_.cap_                   : m_.seqs_[sl].cap;
        kc_a[h]   = (sl == m_.active_slot_) ? m_.k_cache_[qi].address() : m_.seqs_[sl].k_cache[qi].address();
        vc_a[h]   = (sl == m_.active_slot_) ? m_.v_cache_[qi].address() : m_.seqs_[sl].v_cache[qi].address();
        bk_a[h]   = (sl == m_.active_slot_) ? m_.idx_blk_k_[qi].address() : m_.seqs_[sl].idx_blk_k[qi].address();
        kv_str[h] = uint64_t(caps[h]) * D * 2;
    }

    const auto key = std::make_tuple(L, caps[0], d_S[0], s_NB[0], caps[1], d_S[1], s_NB[1]);
    auto it = b2x8_qsa_plans_.find(key);
    if (it == b2x8_qsa_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        const uint64_t arena = m_.w_.arena().address();
        auto W = [&](const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
        const uint64_t qkv_idx_base = v16_qsa_qkv_idx_.address() + uint64_t(qi) * kV16 * (QKV_W + IDX_W) * 2;
        const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
        const auto seps = v16srf(c.eps);
        const bool is_sp[2] = {s_NB[0] != 0u, s_NB[1] != 0u};
        const bool any_sp   = is_sp[0] || is_sp[1];
        const uint32_t max_nb_pair = std::max<uint32_t>(std::max(s_NB[0], s_NB[1]), 64u);
        const uint64_t sel_k1_addr = (sram_scratch_ && (21ull << 20) <= rt_->sram_usable())
                                         ? al256_16(rt_->sram_base() + (16ull << 20))
                                         : b2x8_sel_kv_.address();
        const uint64_t sel_v1_addr = sel_k1_addr + 2ull * 2048 * D * 2;
        const uint64_t topb1_addr  = sel_v1_addr + 2ull * 2048 * D * 2;
        const uint64_t sel_k_h[2]  = {s_.qsa_sel_k, sel_k1_addr};
        const uint64_t sel_v_h[2]  = {s_.qsa_sel_v, sel_v1_addr};
        const uint64_t topb_h[2]   = {s_.qsa_topb,  topb1_addr};
        const uint64_t q_stride    = uint64_t(G * 8) * D * 2;
        const uint64_t sel_stride  = 2048ull * D * 2;

        auto qkv_idx_h = [&](uint32_t h) { return qkv_idx_base + uint64_t(h) * 8ull * (QKV_W + IDX_W) * 2; };
        auto q_h       = [&](uint32_t h) { return v16_.qsa_q       + uint64_t(h) * 8ull * NH * D * 2; };
        auto qkv_h     = [&](uint32_t h) { return v16_.qsa_qkv     + uint64_t(h) * 8ull * NH * D * 2; };
        auto gate_h    = [&](uint32_t h) { return v16_.qsa_gate    + uint64_t(h) * 8ull * NH * D * 2; };
        auto kn_h      = [&](uint32_t h) { return v16_.qsa_k_new   + uint64_t(h) * KV * 8ull * D * 2; };
        auto vn_h      = [&](uint32_t h) { return v16_.qsa_v_new   + uint64_t(h) * KV * 8ull * D * 2; };
        auto idx_q_h   = [&](uint32_t h) { return v16_.qsa_idx_q   + uint64_t(h) * 8ull * INH * ID * 2; };
        auto isc_h     = [&](uint32_t h) { return v16_idx_sc_.address() + uint64_t(h) * 8ull * INH * max_nb_pair * 4; };
        auto bsc_h     = [&](uint32_t h) { return v16_bsc_.address()    + uint64_t(h) * max_nb_pair * 4; };
        auto sc_h      = [&](uint32_t h) { return v16_.qsa_sc      + uint64_t(h) * KV * G * 8ull * 2048 * 2; };
        auto pr_h      = [&](uint32_t h) { return v16_.qsa_probs   + uint64_t(h) * KV * G * 8ull * 2048 * 2; };
        auto pv_h      = [&](uint32_t h) { return v16_.qsa_pv      + uint64_t(h) * 8ull * NH * D * 2; };
        auto ag_h      = [&](uint32_t h) { return v16_.attn_gated  + uint64_t(h) * 8ull * NH * D * 2; };
        auto xqf8_h    = [&](uint32_t h) { return v16_.xq_f8       + uint64_t(h) * 8ull * NH * D; };
        auto xqsc_h    = [&](uint32_t h) { return v16_.xq_sc       + uint64_t(h) * 8ull * 64ull * 4; };
        auto c_rows_h  = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffRows    + uint64_t(h) * 8ull * 4; };
        auto c_pos0_h  = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffPos0    + uint64_t(h) * 64ull; };
        auto c_anc_h   = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffAncMask + uint64_t(h) * 64ull; };
        auto c_cos_h   = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffCos     + uint64_t(h) * 8ull * 32 * 4; };
        auto c_sin_h   = [&](uint32_t h) { return v16_ctrl_dev_.address() + kV16OffSin     + uint64_t(h) * 8ull * 32 * 4; };

        int nsob = 0;

        // 1. Shared T=16 HC Read + FP8 QKV_IDX projection
        const bool dec_f8 = fp8_only_dense_ || !(std::getenv("G2E_Q4E_DECODE_DENSE_FP8") && std::string(std::getenv("G2E_Q4E_DECODE_DENSE_FP8")) == "0");
        const bool qsa_qkv_f8 = dec_f8 && fp8_dense_ready_ && mme_.count("v16_qsa_qkv_idx_f8");
        const bool skip_ahc_norm = v16_fuse_cb_norm_ && (L > 0) && !(c.ple.enabled && m_.ple_.loaded() && L == c.ple.layer_idx);
        const int x_xa = nsob++;
        const uint32_t xa_cnt = v16_append_hc_read(*P, nsob, v16_.h0, Lw16(L, "ahc."), -1, 0, x_xa, true,
                                                   skip_ahc_norm, qsa_qkv_f8, !qsa_qkv_f8);

        const int x_qkv = nsob++;
        uint32_t qkv_cnt = 0;
        if (qsa_qkv_f8) {
            int q_sob = x_xa;
            uint32_t q_cnt = xa_cnt;
            if (!v16_fuse_hc_q8_) {
                const int x_xq = nsob++;
                const DirectTpcTensor t[] = {v16tt(v16_.x_in, bf, {H, kV16}), v16tt(v16_.xq_f8, DType::F8, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, x_xa, xa_cnt, x_xq);
                q_sob = x_xq; q_cnt = kV16;
            }
            const int x_qm = nsob++;
            const auto& t_qkv_f8 = mme_.at("v16_qsa_qkv_idx_f8");
            P->add_mme(t_qkv_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.qkv_idx")), qkv_idx_base, 0, q_sob, q_cnt, x_qm);
            {
                const uint32_t Nq = QKV_W + IDX_W;
                const DirectTpcTensor t[] = {
                    v16tt(qkv_idx_base, bf, {Nq, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(fp8_sint_addr(Lw16(L, "attn.qkv_idx")), f32, {Nq}), v16tt(qkv_idx_base, bf, {Nq, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(Nq / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                x_qm, t_qkv_f8.signal_count, x_qkv);
            }
            qkv_cnt = 24u;
        } else {
            const auto& t_qkv = mme_.at("v16_qsa_qkv_idx");
            P->add_mme(t_qkv, v16_.x_in, W("attn.qkv_idx"), qkv_idx_base, 0, x_xa, xa_cnt, x_qkv);
            qkv_cnt = t_qkv.signal_count;
        }

        // 2. Per-half attn_qkv_prep (both halves complete before qpack/kv_commit!)
        const int x_prep = nsob++;
        for (uint32_t h = 0; h < 2; ++h) {
            DirectTpcTensor t_str[9] = {
                v16tt(qkv_idx_h(h), bf, {QKV_W, 8}),
                v16tt(W("attn.q_norm"), bf, {D}), v16tt(W("attn.k_norm"), bf, {D}),
                v16tt(c_cos_h(h), f32, {32, 8}),  v16tt(c_sin_h(h), f32, {32, 8}),
                v16tt(q_h(h), bf, {D, NH, 8}),    v16tt(gate_h(h), bf, {NH * D, 8}),
                v16tt(kn_h(h), bf, {D, 8, KV}),   v16tt(vn_h(h), bf, {D, 8, KV}),
            };
            t_str[0].strides[0] = 1;
            t_str[0].strides[1] = QKV_W + IDX_W;
            P->add_tpc_grid(isa_.at("attn_qkv_prep_bf16_gaudi2"), t_str, seps, {8, 1, 1, 1, 1}, 0, 8,
                            (h == 0) ? x_qkv : -1, (h == 0) ? qkv_cnt : 0u, x_prep);
        }

        // 3. Strictly causal overlapped Dense / Sparse QK preparation + MME QK for BOTH halves!
        const int x_qk[2] = {nsob++, nsob++};
        const MmeTemplate* t_qk[2] = {nullptr, nullptr};
        const MmeTemplate* t_pv[2] = {nullptr, nullptr};
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t S = is_sp[h] ? 2048u : d_S[h];
            t_qk[h] = &mme_.at("v8_qk_" + std::to_string(S));
            t_pv[h] = &mme_.at("v8_pv_" + std::to_string(S));
        }

        if (!any_sp) {
            // Fast Dense+Dense overlapped path: qpack0+kv0 -> MME qk0 | qpack1+kv1 -> MME qk1!
            const int x_k[2] = {nsob++, nsob++};
            for (uint32_t h = 0; h < 2; ++h) {
                const int tb = int(h * 5u);
                {
                    const DirectTpcTensor t[] = {v16tt(q_h(h), bf, {D, NH, 8}), v16tt(qkv_h(h), bf, {D, G * 8, KV})};
                    P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * 8, 1, 1, 1, 1}, 0, 24,
                                    (h == 0) ? x_prep : -1, (h == 0) ? 16u : 0u, x_k[h]);
                }
                {
                    const DirectTpcTensor t[] = {
                        v16tt(kn_h(h), bf, {D, 8, KV}), v16tt(vn_h(h), bf, {D, 8, KV}), v16tt(c_rows_h(h), i32, {8}),
                        v16tt(kc_a[h], bf, {D, caps[h], KV}), v16tt(vc_a[h], bf, {D, caps[h], KV}),
                    };
                    const int ktags[] = {-1, -1, -1, tb + 0, tb + 1};
                    P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, 8, 1, 1, 1}, 1, 8,
                                    -1, 0, x_k[h], 0xf, ktags);
                }
                const uint64_t sc_str = uint64_t(G * 8) * d_S[h] * 2;
                P->add_mme(*t_qk[h], qkv_h(h),            kc_a[h],             sc_h(h),          0, x_k[h], 32, x_qk[h], {-1, tb + 0, -1, -1});
                P->add_mme(*t_qk[h], qkv_h(h) + q_stride, kc_a[h] + kv_str[h], sc_h(h) + sc_str, 0, -1,     0,  x_qk[h], {-1, tb + 2, -1, -1});
            }
        } else {
            // O(1) Overlapped Sparse (S+S, D+S, S+D) with 100% causal TPC/MME fences & dual-SRAM sel_k/sel_v!
            const int x_preqk = nsob++;
            for (uint32_t h = 0; h < 2; ++h) {
                const int tb = int(h * 5u);
                {
                    const DirectTpcTensor t[] = {v16tt(q_h(h), bf, {D, NH, 8}), v16tt(qkv_h(h), bf, {D, G * 8, KV})};
                    P->add_tpc_grid(isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), t, {}, {NH * 8, 1, 1, 1, 1}, 0, 24,
                                    (h == 0) ? x_prep : -1, (h == 0) ? 16u : 0u, x_preqk);
                }
                {
                    const DirectTpcTensor t[] = {
                        v16tt(kn_h(h), bf, {D, 8, KV}), v16tt(vn_h(h), bf, {D, 8, KV}), v16tt(c_rows_h(h), i32, {8}),
                        v16tt(kc_a[h], bf, {D, caps[h], KV}), v16tt(vc_a[h], bf, {D, caps[h], KV}),
                    };
                    const int ktags[] = {-1, -1, -1, tb + 0, tb + 1};
                    P->add_tpc_grid(isa_.at("q4e_kv_commit_bf16_gaudi2"), t, {}, {KV, 8, 1, 1, 1}, 1, 8,
                                    -1, 0, x_preqk, 0xf, ktags);
                }
            }
            int x_iq[2] = {-1, -1}, x_isc[2] = {-1, -1};
            uint32_t isc_cnt[2] = {0, 0};
            bool first_iq = true;
            for (uint32_t h = 0; h < 2; ++h) {
                if (!is_sp[h]) continue;
                const int tb = int(h * 5u);
                x_iq[h]  = nsob++;
                x_isc[h] = nsob++;
                const DirectTpcTensor t[] = {
                    v16tt(qkv_idx_h(h), bf, {QKV_W + IDX_W, 8}),
                    v16tt(W("attn.idx_qn"), bf, {ID}),
                    v16tt(c_cos_h(h), f32, {32, 8}), v16tt(c_sin_h(h), f32, {32, 8}),
                    v16tt(idx_q_h(h), bf, {ID, INH, 8}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_idx_qonly_bf16_gaudi2"), t, seps, {8, 1, 1, 1, 1}, 0, 8,
                                first_iq ? x_preqk : -1, first_iq ? 64u : 0u, x_iq[h]);
                first_iq = false;
                const auto& t_idx = mme_.at("v8_idx_" + std::to_string(s_NB[h]));
                P->add_mme(t_idx, idx_q_h(h), bk_a[h], isc_h(h), 0, x_iq[h], 8, x_isc[h], {-1, tb + 4, -1, -1});
                isc_cnt[h] = t_idx.signal_count;
            }
            const int x_sc = nsob++;
            uint32_t sc_tot = 0;
            for (uint32_t h = 0; h < 2; ++h) {
                if (!is_sp[h]) continue;
                const uint32_t nbg = s_NB[h] / 64u;
                const uint32_t smax_tpcs = std::min<uint32_t>(24u, nbg);
                const DirectTpcTensor t[] = {
                    v16tt(isc_h(h), f32, {s_NB[h], INH, 8}), v16tt(c_pos0_h(h), i32, {1}), v16tt(bsc_h(h), f32, {s_NB[h], 1}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_score_v16_max_gaudi2"), t, {}, {nbg, 1, 1, 1, 1}, 0, smax_tpcs,
                                x_isc[h], isc_cnt[h], x_sc);
                sc_tot += smax_tpcs;
            }
            const int x_tk = nsob++;
            uint32_t tk_tot = 0;
            bool first_tk = true;
            for (uint32_t h = 0; h < 2; ++h) {
                if (!is_sp[h]) continue;
                const DirectTpcTensor t[] = {
                    v16tt(bsc_h(h), f32, {s_NB[h], 1}), v16tt(c_pos0_h(h), i32, {1}), v16tt(topb_h[h], i32, {512}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_union_topk_v16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                                first_tk ? x_sc : -1, first_tk ? sc_tot : 0u, x_tk);
                first_tk = false;
                tk_tot += 1u;
            }
            // Overlapped gather0 -> MME qk0 | gather1 (wait -1, overlaps qk0!) -> MME qk1!
            bool first_ga = true;
            for (uint32_t h = 0; h < 2; ++h) {
                const int tb = int(h * 5u);
                if (is_sp[h]) {
                    const int x_ga = nsob++;
                    const DirectTpcTensor t[] = {
                        v16tt(topb_h[h], i32, {512}),
                        v16tt(kc_a[h], bf, {D, caps[h], KV}), v16tt(vc_a[h], bf, {D, caps[h], KV}),
                        v16tt(kn_h(h), bf, {D, 8, KV}), v16tt(vn_h(h), bf, {D, 8, KV}),
                        v16tt(c_pos0_h(h), i32, {1}),
                        v16tt(sel_k_h[h], bf, {D, 2048, KV}), v16tt(sel_v_h[h], bf, {D, 2048, KV}),
                    };
                    const int gtags[] = {-1, tb + 0, tb + 1, -1, -1, -1, -1, -1};
                    P->add_tpc_grid(isa_.at("q4e_qsa_gather_kv_v16_tree_bf16_gaudi2"), t, {}, {512, KV, 1, 1, 1}, 0, 24,
                                    first_ga ? x_tk : -1, first_ga ? tk_tot : 0u, x_ga, 0xf, gtags);
                    first_ga = false;
                    const uint64_t sc_str = uint64_t(G * 8) * 2048ull * 2;
                    P->add_mme(*t_qk[h], qkv_h(h),            sel_k_h[h],              sc_h(h),          0, x_ga, 24, x_qk[h]);
                    P->add_mme(*t_qk[h], qkv_h(h) + q_stride, sel_k_h[h] + sel_stride, sc_h(h) + sc_str, 0, -1,   0,  x_qk[h]);
                } else {
                    const uint64_t sc_str = uint64_t(G * 8) * d_S[h] * 2;
                    P->add_mme(*t_qk[h], qkv_h(h),            kc_a[h],             sc_h(h),          0, x_tk, tk_tot, x_qk[h], {-1, tb + 0, -1, -1});
                    P->add_mme(*t_qk[h], qkv_h(h) + q_stride, kc_a[h] + kv_str[h], sc_h(h) + sc_str, 0, -1,   0,      x_qk[h], {-1, tb + 2, -1, -1});
                }
            }
        }

        // 4. Overlapped Softmax0 -> MME pv0 | Softmax1 (overlaps pv0!) -> MME pv1!
        const int x_sm[2] = {nsob++, nsob++};
        const int x_pv[2] = {nsob++, nsob++};
        for (uint32_t h = 0; h < 2; ++h) {
            const int tb = int(h * 5u);
            const uint32_t S = is_sp[h] ? 2048u : d_S[h];
            const uint64_t sc_str = uint64_t(G * 8) * S * 2;
            {
                const DirectTpcTensor t[] = {
                    v16tt(sc_h(h), bf, {S, G * 8, KV}), v16tt(c_pos0_h(h), i32, {1}),
                    v16tt(c_anc_h(h), i32, {16}), v16tt(pr_h(h), bf, {S, G * 8, KV}),
                };
                P->add_tpc_grid(isa_.at(is_sp[h] ? "q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2" : "q4e_qsa_sm_v16_tree_bf16_gaudi2"),
                                t, {}, {NH * 8, 1, 1, 1, 1}, 0, 24, x_qk[h], 2u * t_qk[h]->signal_count, x_sm[h]);
            }
            if (is_sp[h]) {
                P->add_mme(*t_pv[h], pr_h(h),          sel_v_h[h],              pv_h(h),            0, x_sm[h], 24, x_pv[h]);
                P->add_mme(*t_pv[h], pr_h(h) + sc_str, sel_v_h[h] + sel_stride, pv_h(h) + q_stride, 0, -1,      0,  x_pv[h]);
            } else {
                P->add_mme(*t_pv[h], pr_h(h),          vc_a[h],             pv_h(h),            0, x_sm[h], 24, x_pv[h], {-1, tb + 1, -1, -1});
                P->add_mme(*t_pv[h], pr_h(h) + sc_str, vc_a[h] + kv_str[h], pv_h(h) + q_stride, 0, -1,      0,  x_pv[h], {-1, tb + 3, -1, -1});
            }
        }

        // 5. Fused gate_q8 (half0 overlaps MME pv1!) + Shared T=16 FP8 out_proj + HC inject/norm!
        const bool qsa_out_f8  = dec_f8 && fp8_dense_ready_ && mme_.count("v16_out_6144_f8");
        const bool qsa_out_f8s = qsa_out_f8 && v16_fuse_f8s_;
        if (qsa_out_f8s) {
            const int x_oq = nsob++;
            for (uint32_t h = 0; h < 2; ++h) {
                const DirectTpcTensor t[] = {
                    v16tt(pv_h(h), bf, {D, G * 8, KV}), v16tt(gate_h(h), bf, {NH * D, 8}),
                    v16tt(xqf8_h(h), DType::F8, {NH * D, 8}), v16tt(xqsc_h(h), f32, {64, 8}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {8, 1, 1, 1, 1}, 0, 8,
                                x_pv[h], 2u * t_pv[h]->signal_count, x_oq);
            }
            const int x_ya = nsob++;
            const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
            P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, x_oq, kV16, x_ya);
            if (v16_fuse_hc_f8_) {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                    v16tt(v16_.xq_f8, DType::F8, {HC_H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps, {kV16, 1, 1, 1, 1}, 0, kV16,
                                x_ya, t_out_f8.signal_count, -1);
            } else {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.xq_sc, f32, {64, kV16}), v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_f8s_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, t_out_f8.signal_count, -1);
            }
        } else {
            const int x_gt = nsob++;
            for (uint32_t h = 0; h < 2; ++h) {
                const DirectTpcTensor t[] = {
                    v16tt(pv_h(h), bf, {D, G * 8, KV}), v16tt(gate_h(h), bf, {NH * D, 8}), v16tt(ag_h(h), bf, {NH * D, 8}),
                };
                P->add_tpc_grid(isa_.at("q4e_qsa_gate_v8_bf16_gaudi2"), t, {}, {NH * 2 * 8, 1, 1, 1, 1}, 0, 24,
                                x_pv[h], 2u * t_pv[h]->signal_count, x_gt);
            }
            const int x_ya = nsob++;
            uint32_t ya_cnt = 0;
            if (qsa_out_f8) {
                const int x_oq = nsob++;
                {
                    const DirectTpcTensor t[] = {v16tt(v16_.attn_gated, bf, {NH * D, kV16}), v16tt(v16_.xq_f8, DType::F8, {NH * D, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16})};
                    P->add_tpc_grid(isa_.at("q4e_row_quant_f8_gaudi2"), t, {}, {kV16, 1, 1, 1, 1}, 0, kV16, x_gt, 48, x_oq);
                }
                const int x_om = nsob++;
                const auto& t_out_f8 = mme_.at("v16_out_6144_f8");
                P->add_mme(t_out_f8, v16_.xq_f8, fp8_q_addr(Lw16(L, "attn.o")), v16_.y_out, 0, x_oq, kV16, x_om);
                const DirectTpcTensor t[] = {
                    v16tt(v16_.y_out, bf, {H, kV16}), v16tt(v16_.xq_sc, f32, {64, kV16}),
                    v16tt(fp8_sint_addr(Lw16(L, "attn.o")), f32, {H}), v16tt(v16_.y_out, bf, {H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {}, {(H / 128) * kV16, 1, 1, 1, 1}, 0, 24,
                                x_om, t_out_f8.signal_count, x_ya);
                ya_cnt = 24u;
            } else {
                const auto& t_out = mme_.at("v16_out_6144");
                P->add_mme(t_out, v16_.attn_gated, W("attn.o"), v16_.y_out, 0, x_gt, 48, x_ya);
                ya_cnt = t_out.signal_count;
            }
            {
                const DirectTpcTensor t[] = {
                    v16tt(v16_.h0, bf, {HC_H, kV16}), v16tt(v16_.y_out, bf, {H, kV16}),
                    v16tt(v16_.inj_raw, bf, {c.hc_count, kV16}), v16tt(W("mhc.norm"), bf, {HC_H}),
                    v16tt(v16_.h1, bf, {HC_H, kV16}), v16tt(v16_.hn, bf, {HC_H, kV16}),
                };
                P->add_tpc_grid(isa_.at("q4e_hc_inject_norm_bf16_gaudi2"), t, seps, {4 * kV16, 1, 1, 1, 1}, 0, 24,
                                x_ya, ya_cnt, -1);
            }
        }
        P->prepare();
        it = b2x8_qsa_plans_.emplace(key, std::move(P)).first;
    }

    DirectPlan& ref = *it->second;
    for (uint32_t h = 0; h < 2; ++h) {
        const int tb = int(h * 5u);
        ref.patch_addr(tb + 0, kc_a[h]);
        ref.patch_addr(tb + 1, vc_a[h]);
        if (s_NB[h] == 0u) {
            ref.patch_addr(tb + 2, kc_a[h] + kv_str[h]);
            ref.patch_addr(tb + 3, vc_a[h] + kv_str[h]);
        } else {
            ref.patch_addr(tb + 4, bk_a[h]);
        }
    }
    return ref;
}

void Qwen4ExpDirect::append_b2x8_commit_half_plans(std::vector<DirectPlan*>& chain, uint32_t half, uint32_t slot,
                                                   int side, int ssm_side, uint32_t acc, bool need_compact) {
    (void)acc;
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), SL = c.ple_conv_state_len();
    const uint32_t HV = c.lin_v_heads, DK = c.lin_k_dim, DV = c.lin_v_dim;
    const uint32_t Cg = c.gdn_conv_channels(), KC = c.conv_kernel;
    const uint32_t D = c.head_dim, KV = c.kv_heads, ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = c.heads * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID;
    const uint32_t cap = (slot == m_.active_slot_) ? m_.cap_ : m_.seqs_[slot].cap;
    const uint32_t cap_blk = cap / c.indexer_compress;
    const uint64_t arena = m_.w_.arena().address();
    auto W = [&](uint32_t L, const char* part) { return arena + m_.w_.at(Lw16(L, part)).offset; };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32;
    const auto seps = v16srf(c.eps);
    const uint64_t c_pos0 = v16_ctrl_dev_.address() + kV16OffPos0 + uint64_t(half) * 64ull;
    const uint64_t c_acc  = v16_ctrl_dev_.address() + kV16OffAcc  + uint64_t(half) * 64ull;
    const uint64_t c_path = v16_ctrl_dev_.address() + kV16OffPath + uint64_t(half) * 64ull;
    const uint64_t c_cos  = v16_ctrl_dev_.address() + kV16OffCos  + uint64_t(half) * 8ull * 32 * 4;
    const uint64_t c_sin  = v16_ctrl_dev_.address() + kV16OffSin  + uint64_t(half) * 8ull * 32 * 4;

    auto slot_ple  = [&](int sd)              { return (slot == m_.active_slot_) ? m_.ple_conv_[sd].address()         : m_.seqs_[slot].ple_conv[sd].address(); };
    auto slot_conv = [&](int sd, uint32_t gi) { return (slot == m_.active_slot_) ? m_.gdn_conv_[sd][gi].address()     : m_.seqs_[slot].gdn_conv[sd][gi].address(); };
    auto slot_ssm  = [&](int sd, uint32_t gi) { return (slot == m_.active_slot_) ? m_.gdn_ssm_[sd][gi].address()      : m_.seqs_[slot].gdn_ssm[sd][gi].address(); };
    auto slot_kc   = [&](uint32_t qi)         { return (slot == m_.active_slot_) ? m_.k_cache_[qi].address()          : m_.seqs_[slot].k_cache[qi].address(); };
    auto slot_vc   = [&](uint32_t qi)         { return (slot == m_.active_slot_) ? m_.v_cache_[qi].address()          : m_.seqs_[slot].v_cache[qi].address(); };
    auto slot_blkk = [&](uint32_t qi)         { return (slot == m_.active_slot_) ? m_.idx_blk_k_[qi].address()        : m_.seqs_[slot].idx_blk_k[qi].address(); };
    auto slot_tk   = [&](int sd, uint32_t qi) { return (slot == m_.active_slot_) ? m_.idx_tail_k_[sd][qi].address()   : m_.seqs_[slot].idx_tail_k[sd][qi].address(); };
    auto slot_tcs  = [&](int sd, uint32_t qi) { return (slot == m_.active_slot_) ? m_.idx_tail_cs_[sd][qi].address()  : m_.seqs_[slot].idx_tail_cs[sd][qi].address(); };

    std::vector<uint32_t> gdn_layers;
    for (uint32_t L = 0; L < c.layers; ++L)
        if (!c.is_qsa[L]) gdn_layers.push_back(L);
    constexpr size_t kChunk = 18u;

    // 1. PLE + GDN path commit (slot/side/ssm_side/acc/tree-path independent via patch_addr!)
    auto git = b2x8_commit_gdn_plans_.find(half);
    if (git == b2x8_commit_gdn_plans_.end()) {
        std::vector<std::unique_ptr<DirectPlan>> plans;
        const uint64_t ple_gvn_h = v16_ple_gvn_.address() + uint64_t(half) * 8ull * HC_H * 2;
        for (size_t b = 0; b < gdn_layers.size(); b += kChunk) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            if (b == 0 && c.ple.enabled && m_.ple_.loaded()) {
                const DirectTpcTensor t[] = {
                    v16tt(slot_ple(side), bf, {HC_H, SL}),
                    v16tt(ple_gvn_h, bf, {HC_H, 8}),
                    v16tt(c_acc, i32, {1}), v16tt(c_path, i32, {8}),
                    v16tt(slot_ple(1 - side), bf, {HC_H, SL}),
                };
                const int ptags[] = {0, -1, -1, -1, 1};
                P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {HC_H / 128, 1, 1, 1, 1},
                                0, 24, -1, 0, -1, 0xf, ptags);
            }
            const size_t e = std::min(b + kChunk, gdn_layers.size());
            for (size_t idx = b; idx < e; ++idx) {
                const uint32_t L = gdn_layers[idx];
                const uint32_t gi = uint32_t(m_.gdn_idx_[L]);
                const uint64_t raw_h  = v16_gdn_raw_.address()  + (uint64_t(gi) * kV16 + uint64_t(half) * 8ull) * Cg * 2;
                const uint64_t kq_h   = v16_gdn_kq_.address()   + (uint64_t(gi) * 32ull + uint64_t(half) * 16ull) * HV * DK * 4;
                const uint64_t u_h    = v16_gdn_u_.address()    + (uint64_t(gi) * 16ull + uint64_t(half) * 8ull) * HV * DV * 4;
                const uint64_t meta_h = v16_gdn_meta_.address() + (uint64_t(gi) * 1152ull + uint64_t(half) * 576ull) * HV * 4;
                const int tb = 10 + int(gi) * 4;
                {
                    const DirectTpcTensor t[] = {
                        v16tt(slot_conv(side, gi), bf, {Cg, KC - 1}),
                        v16tt(raw_h, bf, {Cg, 8}),
                        v16tt(c_acc, i32, {1}), v16tt(c_path, i32, {8}),
                        v16tt(slot_conv(1 - side, gi), bf, {Cg, KC - 1}),
                    };
                    const int ctags[] = {tb + 0, -1, -1, -1, tb + 1};
                    P->add_tpc_grid(isa_.at("q4e_conv_path_commit_bf16_gaudi2"), t, {}, {Cg / 128, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1, 0xf, ctags);
                }
                {
                    const DirectTpcTensor t[] = {
                        v16tt(slot_ssm(ssm_side, gi), f32, {DK, DV, HV}),
                        v16tt(kq_h, f32, {DK, 16, HV}),
                        v16tt(u_h, f32, {DV, 8, HV}),
                        v16tt(meta_h, f32, {576, HV}),
                        v16tt(c_acc, i32, {1}), v16tt(c_path, i32, {8}),
                        v16tt(slot_ssm(1 - ssm_side, gi), f32, {DK, DV, HV}),
                    };
                    const int stags[] = {tb + 2, -1, -1, -1, -1, -1, tb + 3};
                    P->add_tpc_grid(isa_.at("q4e_gdn_rank16_commit_f32_gaudi2"), t, {}, {HV, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1, 0xf, stags);
                }
            }
            P->prepare();
            plans.push_back(std::move(P));
        }
        git = b2x8_commit_gdn_plans_.emplace(half, std::move(plans)).first;
    }
    for (size_t pi = 0; pi < git->second.size(); ++pi) {
        auto& P = *git->second[pi];
        if (pi == 0 && c.ple.enabled && m_.ple_.loaded()) {
            P.patch_addr(0, slot_ple(side));
            P.patch_addr(1, slot_ple(1 - side));
        }
        const size_t b = pi * kChunk;
        const size_t e = std::min(b + kChunk, gdn_layers.size());
        for (size_t idx = b; idx < e; ++idx) {
            const uint32_t gi = uint32_t(m_.gdn_idx_[gdn_layers[idx]]);
            const int tb = 10 + int(gi) * 4;
            P.patch_addr(tb + 0, slot_conv(side, gi));
            P.patch_addr(tb + 1, slot_conv(1 - side, gi));
            P.patch_addr(tb + 2, slot_ssm(ssm_side, gi));
            P.patch_addr(tb + 3, slot_ssm(1 - ssm_side, gi));
        }
        chain.push_back(&P);
    }

    // 2. Non-linear tree path compaction for QSA KV + qkv_idx + DFlash2 taps (skipped when linear!)
    const auto ck_key = std::make_pair(cap, half);
    if (need_compact) {
        auto kit = b2x8_commit_kv_plans_.find(ck_key);
        if (kit == b2x8_commit_kv_plans_.end()) {
            auto P = std::make_unique<DirectPlan>(*rt_);
            for (uint32_t L = 0; L < c.layers; ++L) {
                if (!c.is_qsa[L]) continue;
                const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
                const uint64_t qkv_idx_h = v16_qsa_qkv_idx_.address() + (uint64_t(qi) * kV16 + uint64_t(half) * 8ull) * (QKV_W + IDX_W) * 2;
                const DirectTpcTensor t[] = {
                    v16tt(slot_kc(qi), bf, {D, cap, KV}), v16tt(slot_vc(qi), bf, {D, cap, KV}),
                    v16tt(qkv_idx_h, bf, {QKV_W + IDX_W, 8}),
                    v16tt(c_pos0, i32, {1}), v16tt(c_acc, i32, {1}), v16tt(c_path, i32, {8}),
                };
                const int ktags[] = {int(qi * 2), int(qi * 2 + 1), -1, -1, -1, -1};
                P->add_tpc_grid(isa_.at("q4e_kv_compact_bf16_gaudi2"), t, {}, {KV, 1, 1, 1, 1}, 0, KV, -1, 0, -1, 0xf, ktags);
            }
            P->prepare();
            kit = b2x8_commit_kv_plans_.emplace(ck_key, std::move(P)).first;
        }
        auto& Pkv = *kit->second;
        for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
            Pkv.patch_addr(int(qi * 2),     slot_kc(qi));
            Pkv.patch_addr(int(qi * 2 + 1), slot_vc(qi));
        }
        chain.push_back(&Pkv);

        if (m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
            if (!b2x8_commit_taps_plan_[half]) {
                auto P = std::make_unique<DirectPlan>(*rt_);
                const uint64_t taps_h = m_.taps_dev_.address() + uint64_t(half) * 8ull * 5ull * H * 2;
                const DirectTpcTensor t[] = {
                    v16tt(taps_h, bf, {5 * H, 8}), v16tt(c_acc, i32, {1}), v16tt(c_path, i32, {8}),
                };
                P->add_tpc_grid(isa_.at("q4e_taps_compact_bf16_gaudi2"), t, {}, {(5 * H) / 128, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                P->prepare();
                b2x8_commit_taps_plan_[half] = std::move(P);
            }
            chain.push_back(b2x8_commit_taps_plan_[half].get());
        }
    }

    // 3. Fast dynamic-acc QSA indexer K commit (slot/side-independent via patch_addr -> ONLY 2 plans total!)
    auto qit = b2x8_commit_qsa_plans_.find(ck_key);
    if (qit == b2x8_commit_qsa_plans_.end()) {
        auto P = std::make_unique<DirectPlan>(*rt_);
        for (uint32_t L = 0; L < c.layers; ++L) {
            if (!c.is_qsa[L]) continue;
            const uint32_t qi = uint32_t(m_.qsa_idx_[L]);
            const uint64_t qkv_idx_h = v16_qsa_qkv_idx_.address() + (uint64_t(qi) * kV16 + uint64_t(half) * 8ull) * (QKV_W + IDX_W) * 2;
            const int tb = int(qi * 5);
            const DirectTpcTensor t[] = {
                v16tt(qkv_idx_h, bf, {QKV_W + IDX_W, 8}),
                v16tt(W(L, "attn.idx_kn"), bf, {ID}),
                v16tt(c_cos, f32, {32, 8}), v16tt(c_sin, f32, {32, 8}),
                v16tt(slot_tk(side, qi), bf, {ID, 4}), v16tt(slot_tcs(side, qi), f32, {64, 2}),
                v16tt(c_pos0, i32, {1}), v16tt(c_acc, i32, {1}),
                v16tt(slot_blkk(qi), bf, {ID, cap_blk}),
                v16tt(slot_tk(1 - side, qi), bf, {ID, 4}), v16tt(slot_tcs(1 - side, qi), f32, {64, 2}),
            };
            const int qtags[] = {-1, -1, -1, -1, tb + 0, tb + 1, -1, -1, tb + 2, tb + 3, tb + 4};
            P->add_tpc_grid(isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, -1, 0xf, qtags);
        }
        P->prepare();
        qit = b2x8_commit_qsa_plans_.emplace(ck_key, std::move(P)).first;
    }
    auto& Pq = *qit->second;
    for (uint32_t qi = 0; qi < m_.n_qsa_; ++qi) {
        const int tb = int(qi * 5);
        Pq.patch_addr(tb + 0, slot_tk(side, qi));
        Pq.patch_addr(tb + 1, slot_tcs(side, qi));
        Pq.patch_addr(tb + 2, slot_blkk(qi));
        Pq.patch_addr(tb + 3, slot_tk(1 - side, qi));
        Pq.patch_addr(tb + 4, slot_tcs(1 - side, qi));
    }
    chain.push_back(&Pq);
}

void Qwen4ExpDirect::verify_batch_2x8(uint32_t slotA, std::span<const int32_t> tokensA, std::span<const std::array<int32_t, 3>> pos3dA,
                                      uint32_t slotB, std::span<const int32_t> tokensB, std::span<const std::array<int32_t, 3>> pos3dB,
                                      bool want_logits,
                                      std::vector<float>* logitsA, std::array<int32_t, 8>* argmaxA,
                                      std::vector<float>* logitsB, std::array<int32_t, 8>* argmaxB,
                                      std::span<const int32_t> parA, std::span<const int32_t> parB,
                                      bool topk64) {
    if (!verify_batch_2x8_ready() || slotA == slotB || tokensA.size() != 8 || tokensB.size() != 8 ||
        pos3dA.size() != 8 || pos3dB.size() != 8)
        throw std::invalid_argument("q4e_direct::verify_batch_2x8: invalid args or distinct slots required");
    if (m_.synapse_dirty_) {
        m_.stream_.synchronize();
        m_.synapse_dirty_ = false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& c = m_.cfg_;
    const uint32_t saved_slot = m_.active_slot_;

    uint32_t slots[2] = {slotA, slotB};
    uint32_t d_S[2] = {0, 0}, s_NB[2] = {0, 0}, caps[2] = {0, 0};
    for (int h = 0; h < 2; ++h) {
        m_.select_slot(slots[h]);
        if (m_.pos_ + 8u > m_.max_ctx_) throw std::runtime_error("q4e_direct::verify_batch_2x8: exceeded max_context");
        if (m_.pos_ + 8u > m_.cap_) m_.set_capacity(m_.round_capacity(m_.pos_ + 8u));
        b2x8_slot_[h]         = slots[h];
        b2x8_orig_pos_[h]     = m_.pos_;
        b2x8_orig_ple_ctx_[h] = m_.ple_ctx_;
        b2x8_side_[h]         = m_.state_side_;
        b2x8_ssm_side_[h]     = m_.ssm_side_;
        caps[h]               = m_.cap_;
        const uint32_t tr = m_.pos_ + 8u;
        const bool dense = (tr <= c.indexer_budget);
        d_S[h]  = dense ? dense_bucket(tr) : 0u;
        s_NB[h] = dense ? 0u : block_bucket(tr / c.indexer_compress);
    }
    m_.select_slot(saved_slot);
    b2x8_pending_ = true;

    // Safe pre-chain eviction of stale fused QSA pair plans (keeps <= 12 live plans, zero dangling ptrs!)
    if (b2x8_qsa_plans_.size() >= 12) {
        for (auto eit = b2x8_qsa_plans_.begin(); eit != b2x8_qsa_plans_.end(); ) {
            const bool keep = std::get<1>(eit->first) == caps[0] &&
                              std::get<2>(eit->first) == d_S[0] &&
                              std::get<3>(eit->first) == s_NB[0] &&
                              std::get<4>(eit->first) == caps[1] &&
                              std::get<5>(eit->first) == d_S[1] &&
                              std::get<6>(eit->first) == s_NB[1];
            if (!keep) eit = b2x8_qsa_plans_.erase(eit);
            else ++eit;
        }
    }

    std::array<int32_t, 8> pA = {-1, 0, 1, 2, 3, 4, 5, 6}, pB = {-1, 0, 1, 2, 3, 4, 5, 6};
    if (parA.size() == 8) std::copy(parA.begin(), parA.end(), pA.begin());
    if (parB.size() == 8) std::copy(parB.begin(), parB.end(), pB.begin());

    std::memset(v16_ctrl_host_.data(), 0, kV16OffPle);
    std::memcpy(v16_ctrl_host_.data() + kV16OffIds,          tokensA.data(), 8 * 4);
    std::memcpy(v16_ctrl_host_.data() + kV16OffIds + 8 * 4,  tokensB.data(), 8 * 4);
    auto* rp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffRows);
    for (uint32_t t = 0; t < 8; ++t) {
        rp[t]     = int32_t(b2x8_orig_pos_[0] + t);
        rp[8 + t] = int32_t(b2x8_orig_pos_[1] + t);
    }
    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPos0)      = int32_t(b2x8_orig_pos_[0]);
    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPos0 + 64) = int32_t(b2x8_orig_pos_[1]);

    auto write_tree_meta = [&](uint32_t half, const std::array<int32_t, 8>& par) {
        auto* pp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPar     + uint64_t(half) * 64ull);
        auto* mp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAncMask + uint64_t(half) * 64ull);
        for (int t = 0; t < 8; ++t) {
            pp[t] = par[size_t(t)];
            int32_t mask = 0;
            for (int cur = t; cur >= 0; cur = par[size_t(cur)]) mask |= (1 << cur);
            mp[t] = mask;
        }
    };
    write_tree_meta(0, pA);
    write_tree_meta(1, pB);

    m_.build_rope_tables(pos3dA, reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffCos),
                         reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffSin));
    m_.build_rope_tables(pos3dB, reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffCos + 8 * 32 * 4),
                         reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffSin + 8 * 32 * 4));
    const bool do_ple = (c.ple.enabled && m_.ple_.loaded());
    if (do_ple) {
        m_.ple_.lookup_tree(tokensA, pA, b2x8_orig_ple_ctx_[0], reinterpret_cast<uint16_t*>(v16_ctrl_host_.data() + kV16OffPle));
        m_.ple_.lookup_tree(tokensB, pB, b2x8_orig_ple_ctx_[1], reinterpret_cast<uint16_t*>(v16_ctrl_host_.data() + kV16OffPle + 8ull * c.hidden * 2));
    }
    rt_->pdma_h2d_sync(v16_ctrl_host_.data(), v16_ctrl_dev_.address(), do_ple ? kV16CtrlBytes : kV16OffPle);

    std::vector<DirectPlan*> chain;
    chain.reserve(c.layers + 100);
    chain.push_back(&get_v16_embed_plan());
    for (uint32_t L = 0; L < c.layers; ++L) {
        if (do_ple && L == c.ple.layer_idx)
            chain.push_back(&get_b2x8_ple_plan(slotA, b2x8_side_[0], slotB, b2x8_side_[1]));
        if (!c.is_qsa[L]) {
            chain.push_back(&get_b2x8_gdn_plan(L, slotA, b2x8_side_[0], b2x8_ssm_side_[0],
                                               slotB, b2x8_side_[1], b2x8_ssm_side_[1]));
        } else {
            chain.push_back(&get_b2x8_qsa_plan(L, slotA, d_S[0], s_NB[0], slotB, d_S[1], s_NB[1]));
            chain.push_back(&get_v16_qsa_moe_plan(L));
        }
    }
    const bool am_only = !want_logits && (argmaxA != nullptr || argmaxB != nullptr);
    const int hmode = (topk64 && v16_topk64_ready_ && !logitsA && !logitsB) ? 2 : (am_only ? 1 : 0);
    chain.push_back(&get_v16_head_plan(hmode));

    rt_->flush_patches(chain);
    rt_->run_chain(chain);

    if (want_logits) {
        const uint64_t half_bytes = 8ull * c.vocab * 4;
        if (logitsA) {
            logitsA->resize(8ull * c.vocab);
            rt_->pdma_d2h_sync(v16_logits_dev_.address(), logitsA->data(), half_bytes);
        }
        if (logitsB) {
            logitsB->resize(8ull * c.vocab);
            rt_->pdma_d2h_sync(v16_logits_dev_.address() + half_bytes, logitsB->data(), half_bytes);
        }
    }
    if (argmaxA || argmaxB) {
        if (!want_logits) {
            alignas(64) uint8_t buf[1024];
            rt_->pdma_d2h_sync(v16_am_dev_.address(), buf, 1024);
            const auto* vals = reinterpret_cast<const float*>(buf);
            const auto* idxs = reinterpret_cast<const int32_t*>(buf + 512);
            auto decode_am = [&](uint32_t base_t, std::array<int32_t, 8>& out) {
                for (uint32_t t = 0; t < 8; ++t) {
                    float best_v = -3.402823466e+38f;
                    int32_t best_i = 0;
                    for (uint32_t p = 0; p < 3; ++p) {
                        const float v = vals[(base_t + t) * 3 + p];
                        const int32_t idx = idxs[(base_t + t) * 3 + p];
                        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
                    }
                    out[t] = best_i;
                }
            };
            if (argmaxA) decode_am(0, *argmaxA);
            if (argmaxB) decode_am(8, *argmaxB);
        } else {
            if (argmaxA && logitsA) {
                for (uint32_t t = 0; t < 8; ++t) {
                    const float* row = logitsA->data() + uint64_t(t) * c.vocab;
                    (*argmaxA)[t] = int32_t(std::max_element(row, row + c.vocab) - row);
                }
            }
            if (argmaxB && logitsB) {
                for (uint32_t t = 0; t < 8; ++t) {
                    const float* row = logitsB->data() + uint64_t(t) * c.vocab;
                    (*argmaxB)[t] = int32_t(std::max_element(row, row + c.vocab) - row);
                }
            }
        }
    }
    m_.last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4ExpDirect::commit_batch_2x8(uint32_t accA, std::span<const int32_t> acceptedA,
                                      uint32_t accB, std::span<const int32_t> acceptedB,
                                      std::span<const int32_t> pathA, std::span<const int32_t> pathB) {
    if (!b2x8_pending_ || accA == 0 || accA > 8 || accB == 0 || accB > 8 ||
        acceptedA.size() < accA || acceptedB.size() < accB)
        throw std::invalid_argument("q4e_direct::commit_batch_2x8: invalid acc");
    const uint32_t saved_slot = m_.active_slot_;

    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAcc)      = int32_t(accA);
    *reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffAcc + 64) = int32_t(accB);

    bool need_compact[2] = {false, false};
    auto setup_path = [&](uint32_t half, uint32_t acc, std::span<const int32_t> path_in) {
        auto* pp = reinterpret_cast<int32_t*>(v16_ctrl_host_.data() + kV16OffPath + uint64_t(half) * 64ull);
        std::array<int32_t, 8> p{};
        for (uint32_t k = 0; k < acc; ++k) {
            p[k] = (path_in.size() >= acc) ? path_in[k] : int32_t(k);
            pp[k] = p[k];
            if (p[k] != int32_t(k)) need_compact[half] = true;
        }
        if (need_compact[half]) {
            auto* cs_c = reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffCos + uint64_t(half) * 8ull * 32 * 4);
            auto* cs_s = reinterpret_cast<float*>(v16_ctrl_host_.data() + kV16OffSin + uint64_t(half) * 8ull * 32 * 4);
            for (uint32_t k = 0; k < acc; ++k) {
                const uint32_t src = uint32_t(p[k]);
                if (src == k) continue;
                std::memcpy(cs_c + k * 32, cs_c + src * 32, 32 * sizeof(float));
                std::memcpy(cs_s + k * 32, cs_s + src * 32, 32 * sizeof(float));
            }
        }
    };
    setup_path(0, accA, pathA);
    setup_path(1, accB, pathB);

    if (need_compact[0] || need_compact[1]) {
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffAcc, v16_ctrl_dev_.address() + kV16OffAcc, kV16OffPle - kV16OffAcc);
    } else {
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffAcc,  v16_ctrl_dev_.address() + kV16OffAcc,  128);
        rt_->pdma_h2d_sync(v16_ctrl_host_.data() + kV16OffPath, v16_ctrl_dev_.address() + kV16OffPath, 128);
    }

    std::vector<DirectPlan*> chain;
    chain.reserve(12);
    append_b2x8_commit_half_plans(chain, 0, b2x8_slot_[0], b2x8_side_[0], b2x8_ssm_side_[0], accA, need_compact[0]);
    append_b2x8_commit_half_plans(chain, 1, b2x8_slot_[1], b2x8_side_[1], b2x8_ssm_side_[1], accB, need_compact[1]);
    rt_->flush_patches(chain);
    rt_->run_chain(chain);

    const uint32_t accs[2] = {accA, accB};
    const std::span<const int32_t> toks[2] = {acceptedA, acceptedB};
    const uint64_t half_tap_bytes = 8ull * 5ull * m_.cfg_.hidden * 2;
    for (int h = 0; h < 2; ++h) {
        m_.select_slot(b2x8_slot_[h]);
        auto ctx = b2x8_orig_ple_ctx_[h];
        for (uint32_t i = 0; i < accs[h]; ++i) {
            ctx[0] = ctx[1];
            ctx[1] = toks[h][i];
        }
        m_.ple_ctx_    = ctx;
        m_.state_side_ = 1 - b2x8_side_[h];
        m_.ssm_side_   = 1 - b2x8_ssm_side_[h];
        m_.pos_        = b2x8_orig_pos_[h] + accs[h];
        if (m_.dflash2_ && m_.dflash2_->ready() && m_.taps_dev_.address() != 0) {
            m_.dflash2_->select_slot(b2x8_slot_[h]);
            m_.dflash2_->ingest_context(m_.taps_dev_.address() + uint64_t(h) * half_tap_bytes, accs[h], b2x8_orig_pos_[h]);
        }
    }
    m_.select_slot(saved_slot);
    if (m_.dflash2_ && m_.dflash2_->ready()) m_.dflash2_->select_slot(saved_slot);
    b2x8_pending_ = false;
}

}  // namespace g2e
