// Native 1-Layer QSA + MoE MTP Direct Engine for Qwen4-35B-A3B-FP8 (Qwen4Moe).
// Supports:
//   1. Exact zero-overhead KV-only prefill (populates mtp_k_cache / mtp_v_cache / mtp_idx_blk_k for 0..T-2 in <0.5 ms!)
//      — mathematically 100% bit-exact because MTP has only 1 layer, so non-frontier MoE outputs are never consumed!
//   2. Exact T=1 Direct MTP step (~0.28 ms/step, 100% FP8 dense + [128,128]-block FP8 MoE + FP8 lm_head)
//      with BOTH greedy argmax AND 1-pass Top-64 certificate (100% lossless T>0 rejection sampling!).
//   3. Multi-step K-draft recursion (`mtp_draft_from_last` & `mtp_commit_and_draft`) using dedicated speculative
//      indexer tail ping-pong buffers so real committed MTP indexer tail state is NEVER corrupted!
#include "g2e/qwen4_moe_direct.hpp"
#include "g2e/qwen4_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace g2e {

namespace {

uint64_t al256m(uint64_t x) { return (x + 255ull) & ~255ull; }

DirectTpcTensor mtt(uint64_t addr, DType dt, std::initializer_list<uint32_t> sizes) {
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
std::vector<uint32_t> msrf(const P& p) {
    std::vector<uint32_t> v(sizeof(P) / 4);
    std::memcpy(v.data(), &p, sizeof(P));
    return v;
}

uint32_t m_add_tpc(DirectPlan& P, uint64_t isa, std::span<const DirectTpcTensor> tensors,
                   std::span<const uint32_t> srfs, std::array<uint32_t, 5> grid, uint32_t sdim,
                   uint32_t tpcs, int wait_sob, uint32_t wait_tgt, int sig_sob,
                   uint32_t cmd = 0xa, std::span<const int> tags = {}, uint32_t tpc_start = 0) {
    const uint32_t act = std::min(tpcs, grid[sdim]);
    P.add_tpc_grid(isa, tensors, srfs, grid, sdim, act, wait_sob, wait_tgt, sig_sob, cmd, tags, 0, {}, tpc_start);
    return act;
}

// MTP control block layout (covers up to T=512 KV-only prefill chunks AND T=1 steps!)
constexpr uint64_t kMOffIds  = 0;                       // i32 [512]   = 2048 B
constexpr uint64_t kMOffRows = 2048;                    // i32 [512]   = 2048 B
constexpr uint64_t kMOffPos0 = 4096;                    // i32 [1]     = 256 B
constexpr uint64_t kMOffAcc  = 4352;                    // i32 [1]     = 256 B
constexpr uint64_t kMOffCos  = 4608;                    // f32 [32,512]= 65536 B
constexpr uint64_t kMOffSin  = 4608 + 65536;            // f32 [32,512]= 65536 B
constexpr uint64_t kMOffAnc  = 4608 + 2 * 65536;        // i32 [16]    = 256 B (tree anc_mask for V=4 MTP!)
// Compact contiguous 1280 B control block for hardware-chained run_chain_io in mtp_step_v4!
constexpr uint64_t kMOffV4Ids  = kMOffAnc + 256;        // i32 [8]     (32 B -> 64 B)
constexpr uint64_t kMOffV4Rows = kMOffV4Ids + 64;       // i32 [4]     (16 B -> 64 B)
constexpr uint64_t kMOffV4Pos0 = kMOffV4Rows + 64;      // i32 [1]     (4 B  -> 64 B)
constexpr uint64_t kMOffV4Anc  = kMOffV4Pos0 + 64;      // i32 [4]     (16 B -> 64 B)
constexpr uint64_t kMOffV4Cos  = kMOffV4Anc + 64;       // f32 [32, 4] = 512 B
constexpr uint64_t kMOffV4Sin  = kMOffV4Cos + 512;      // f32 [32, 4] = 512 B
constexpr uint64_t kMV4CtrlBytes = 1280;
constexpr uint64_t kMCtrlBytes = kMOffV4Ids + kMV4CtrlBytes;

// Offsets inside mtp_pf_hbm_ for batch KV-only ingest (Tmax = 512)
struct MtpPfOff {
    uint64_t ef8, esc, hf8, hsc, eraw, hraw;
    uint64_t h0, hn, hc_d0, hc_d1, hc_u, x_in, xq_f8, xq_sc;
    uint64_t qkv, q_tmp, g_tmp, k_new, v_new;
    uint64_t total;
};

MtpPfOff compute_mtp_pf_off(const Qwen4MoeConfig& c) {
    constexpr uint64_t Tm = 512;
    const uint64_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint64_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint64_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint64_t IDX_W = (c.indexer_heads + 1) * c.indexer_dim;
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t o = at;
        at = al256m(at + std::max<uint64_t>(bytes, 256));
        return o;
    };
    MtpPfOff o{};
    o.ef8   = take(Tm * H);
    o.esc   = take(Tm * 64 * 4);
    o.hf8   = take(4 * Tm * H);
    o.hsc   = take(4 * Tm * 64 * 4);
    o.eraw  = take(Tm * H * 2);
    o.hraw  = take(4 * Tm * H * 2);
    o.h0    = take(Tm * HC_H * 2);
    o.hn    = take(Tm * HC_H * 2);
    o.hc_d0 = take(Tm * R * 2);
    o.hc_d1 = take(Tm * R);
    o.hc_u  = take(Tm * HC_H * 2);
    o.x_in  = take(Tm * H * 2);
    o.xq_f8 = take(Tm * HC_H);
    o.xq_sc = take(Tm * 64 * 4);
    o.qkv   = take(Tm * (QKV_W + IDX_W) * 2);
    o.q_tmp = take(Tm * NH * D * 2);
    o.g_tmp = take(Tm * NH * D * 2);
    o.k_new = take(KV * Tm * D * 2);
    o.v_new = take(KV * Tm * D * 2);
    o.total = at;
    return o;
}

}  // namespace

void Qwen4MoeDirect::init_mtp() {
    if (!ready_ || !rt_ || !fp8_dense_ready_ || !m_.cfg_.has_mtp) return;
    if (std::getenv("G2E_Q4M_DISABLE_MTP") && std::string(std::getenv("G2E_Q4M_DISABLE_MTP")) == "1") return;

    const char* td = std::getenv("G2E_TPC_OBJ_DIR");
    const std::string tpc_dir = (td && *td) ? td : std::string(G2E_TPC_OBJ_DIR);
    static const char* kKernels[] = {
        "q4m_mtp_pre_norm_q8_gaudi2",
        "q4m_mtp_post_add_norm_q8_gaudi2",
        "q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2",
        "q4e_hc_mix_q8_f8s_bf16_gaudi2",
        "q4e_qsa_idx_commit_bf16_gaudi2",
    };
    for (const char* k : kKernels) {
        if (!isa_.count(k) && !std::filesystem::exists(tpc_dir + "/" + k + ".o")) {
            std::fprintf(stderr, "[q4m_mtp] disabled (missing %s/%s.o)\n", tpc_dir.c_str(), k);
            return;
        }
    }
    for (const char* k : kKernels) {
        if (!isa_.count(k)) isa_[k] = rt_->load_tpc_elf(tpc_dir + "/" + k + ".o");
    }

    static const char* kMmeReq[] = {
        "d_mtp_fc_emb_f8", "d_mtp_fc_hid_f8",
    };
    for (const char* n : kMmeReq) {
        if (!mme_.count(n)) {
            if (!std::filesystem::exists(mme_dir_ + "/" + n)) {
                std::fprintf(stderr, "[q4m_mtp] disabled (missing MME template %s/%s)\n", mme_dir_.c_str(), n);
                return;
            }
            mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
        }
    }
    // Load optional batch KV-only ingest templates (T in {4, 8, 128, 512})
    static const char* kMmeOpt[] = {
        "v4_mtp_fc_emb_f8", "v4_mtp_fc_hid_f8", "v4_hc_down_f8", "v4_hc_up_f8", "v4_qsa_qkv_idx_f8",
        "v8_mtp_fc_emb_f8", "v8_mtp_fc_hid_f8", "v8_hc_down_f8", "v8_hc_up_f8", "v8_qsa_qkv_idx_f8",
        "p_mtp_fc_emb_128_f8", "p_mtp_fc_hid_128_f8", "p_hc_down_128_f8", "p_hc_up_128_f8", "p_qsa_qkv_128_f8",
        "p_mtp_fc_emb_512_f8", "p_mtp_fc_hid_512_f8", "p_hc_down_512_f8", "p_hc_up_512_f8", "p_qsa_qkv_512_f8",
    };
    for (const char* n : kMmeOpt) {
        if (!mme_.count(n) && std::filesystem::exists(mme_dir_ + "/" + n)) {
            mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
        }
    }

    const auto& c = m_.cfg_;
    const MtpPfOff po = compute_mtp_pf_off(c);
    mtp_ctrl_dev_    = DeviceBuffer(m_.dev_, al256m(kMCtrlBytes));
    mtp_t1_ctrl_dev_ = DeviceBuffer(m_.dev_, al256m(kMT1CtrlBytes));
    // 20 rows [8192, 20] = 320 KiB HBM: row 0 = T=1 Step 0, rows 1..16 = batched V=4 MTP tree states (Steps 1..4)!
    mtp_h_cur_       = DeviceBuffer(m_.dev_, al256m(20ull * uint64_t(c.hc_hidden()) * 2ull));
    for (int s = 0; s < 2; ++s) {
        mtp_spec_tail_k_[s]  = DeviceBuffer(m_.dev_, al256m(4ull * c.indexer_dim * 2));
        mtp_spec_tail_cs_[s] = DeviceBuffer(m_.dev_, al256m(2ull * 64 * 4));
    }
    mtp_pf_hbm_     = DeviceBuffer(m_.dev_, po.total);
    mtp_logits_dev_ = DeviceBuffer(m_.dev_, al256m(uint64_t(c.vocab) * 4));
    mtp_am_dev_     = DeviceBuffer(m_.dev_, 512);
    mtp_topk_dev_   = DeviceBuffer(m_.dev_, al256m((256ull + 256ull + 64ull) * 3ull * 4ull));
    mtp_ctrl_host_.assign(kMCtrlBytes, 0);
    mtp_t1_ctrl_host_.assign(kMT1CtrlBytes, 0);
    mtp_topk_host_.assign(mtp_topk_dev_.size(), 0);
    rt_->pdma_h2d_sync(mtp_ctrl_host_.data(), mtp_ctrl_dev_.address(), kMCtrlBytes);
    mtp_ready_ = true;
    std::fprintf(stderr, "[q4m_mtp] ready (1L QSA+MoE Direct FP8, KV-only batch T<=512=%.1f MiB HBM)\n",
                 double(po.total) / double(1u << 20));
    init_draft_vocab();
}

// Pruned draft vocab for MTP & DFlash2 heads. The draft only proposes tokens; the target verifies every proposal
// against its full-vocab head, so restricting the draft to frequent multilingual tokens cannot change the output
// distribution (exact greedy at T=0, exact Eq.11 lossless rejection sampling at T>0). File: sorted little-endian
// int32 token ids, unique; N must have captured MME templates d_lmhead_f8_n<N> and v4_lmhead_f8_n<N>.
// G2E_Q4M_DRAFT_VOCAB=0 disables, =<path> overrides the default file tools/q4m_draft_vocab.i32.
void Qwen4MoeDirect::init_draft_vocab() {
    dv_n_ = 0;
    const char* e = std::getenv("G2E_Q4M_DRAFT_VOCAB");
    if (e && std::string(e) == "0") return;
    const std::string path = (e && *e) ? std::string(e)
                                       : (std::filesystem::path(mme_dir_).parent_path() / "q4m_draft_vocab.i32").string();
    if (!std::filesystem::exists(path)) return;
    const auto& c = m_.cfg_;
    const auto fit = fp8_w_.find("lm_head");
    if (fit == fp8_w_.end() || lm_w_scale_host_.size() != c.vocab) return;
    const auto& fw = fit->second;
    if (fw.K != c.hidden || fw.N != c.vocab) return;

    std::vector<int32_t> ids(std::filesystem::file_size(path) / 4);
    if (ids.empty()) return;
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return;
        const size_t got = std::fread(ids.data(), 4, ids.size(), f);
        std::fclose(f);
        if (got != ids.size()) return;
    }
    const uint32_t N = uint32_t(ids.size());
    std::vector<uint8_t> seen(c.vocab, 0);
    for (int32_t id : ids) {
        if (id < 0 || uint32_t(id) >= c.vocab || seen[size_t(id)]) {
            std::fprintf(stderr, "[q4m_mtp] draft vocab %s ignored (bad or duplicate id %d)\n", path.c_str(), id);
            return;
        }
        seen[size_t(id)] = 1;
    }
    const std::string n1 = "d_lmhead_f8_n" + std::to_string(N), n4 = "v4_lmhead_f8_n" + std::to_string(N);
    for (const auto& n : {n1, n4}) {
        if (mme_.count(n)) continue;
        if (!std::filesystem::exists(mme_dir_ + "/" + n)) {
            std::fprintf(stderr, "[q4m_mtp] draft vocab off (missing MME template %s/%s)\n", mme_dir_.c_str(), n.c_str());
            return;
        }
        mme_[n] = MmeTemplate::load_dir(mme_dir_ + "/" + n);
    }

    // Gather FP8 rows (row n = K contiguous bytes) in 64 MiB slabs; scales come from the host copy.
    const uint64_t K = fw.K, row_bytes = K;
    dv_lm_q_    = DeviceBuffer(m_.dev_, al256m(uint64_t(N) * row_bytes));
    dv_lm_s_    = DeviceBuffer(m_.dev_, al256m(uint64_t(N) * 4ull));
    dv_ids_dev_ = DeviceBuffer(m_.dev_, al256m(uint64_t(N) * 4ull));
    std::vector<std::pair<int32_t, uint32_t>> order(N);  // (token id, pruned row), sorted by id
    for (uint32_t i = 0; i < N; ++i) order[i] = {ids[i], i};
    std::sort(order.begin(), order.end());
    const uint64_t slab_rows = (64ull << 20) / row_bytes;
    HostBuffer h_src(m_.dev_, slab_rows * row_bytes);
    HostBuffer h_dst(m_.dev_, uint64_t(N) * row_bytes);
    HostBuffer h_sc(m_.dev_, al256m(uint64_t(N) * 4ull));
    HostBuffer h_ids(m_.dev_, al256m(uint64_t(N) * 4ull));
    auto* dst = h_dst.as<uint8_t>();
    auto* sc  = h_sc.as<float>();
    std::memcpy(h_ids.data(), ids.data(), uint64_t(N) * 4ull);
    size_t oi = 0;
    for (uint64_t r0 = 0; r0 < c.vocab && oi < order.size(); r0 += slab_rows) {
        const uint64_t nr = std::min<uint64_t>(slab_rows, c.vocab - r0);
        if (uint64_t(order[oi].first) >= r0 + nr) continue;
        m_.stream_.download(fp8_w_q_, fw.q_off + r0 * row_bytes, h_src, 0, nr * row_bytes);
        m_.stream_.synchronize();
        const auto* src = h_src.as<const uint8_t>();
        for (; oi < order.size() && uint64_t(order[oi].first) < r0 + nr; ++oi) {
            const auto [id, row] = order[oi];
            std::memcpy(dst + uint64_t(row) * row_bytes, src + (uint64_t(id) - r0) * row_bytes, row_bytes);
            sc[row] = lm_w_scale_host_[size_t(id)];
        }
    }
    m_.stream_.upload(h_dst, 0, dv_lm_q_,    0, uint64_t(N) * row_bytes);
    m_.stream_.upload(h_sc,  0, dv_lm_s_,    0, uint64_t(N) * 4ull);
    m_.stream_.upload(h_ids, 0, dv_ids_dev_, 0, uint64_t(N) * 4ull);
    m_.stream_.synchronize();
    dv_ids_ = std::move(ids);
    dv_n_ = N;
    std::fprintf(stderr, "[q4m_mtp] draft vocab: MTP/DFlash2 heads score %u of %u tokens (%s)\n", N, c.vocab, path.c_str());
}

void Qwen4MoeDirect::dv_map_topk(TopK64Part& tk) const {
    if (!dv_n_) return;
    for (auto& i : tk.idx) i = dv_map(i);
}

uint64_t Qwen4MoeDirect::dv_head_q() const { return dv_n_ ? dv_lm_q_.address() : fp8_q_addr("lm_head"); }
uint64_t Qwen4MoeDirect::dv_head_s() const { return dv_n_ ? dv_lm_s_.address() : fp8_snat_addr("lm_head"); }
uint32_t Qwen4MoeDirect::dv_head_n() const { return dv_n_ ? dv_n_ : m_.cfg_.vocab; }
const MmeTemplate& Qwen4MoeDirect::dv_head_mme(uint32_t M) const {
    const std::string base = (M == 1u) ? "d_lmhead_f8" : ("v" + std::to_string(M) + "_lmhead_f8");
    return mme_.at(dv_n_ ? base + "_n" + std::to_string(dv_n_) : base);
}

const std::vector<std::unique_ptr<DirectPlan>>& Qwen4MoeDirect::get_mtp_t1_plans(
    uint32_t slot, int side, uint32_t dense_S, uint32_t sparse_NB, int head_mode, int tail_mode, uint32_t lane) {
    const auto key = std::make_tuple(slot, side, dense_S, sparse_NB, head_mode, tail_mode, lane);
    if (auto it = mtp_t1_plans_.find(key); it != mtp_t1_plans_.end()) return it->second;
    if (mtp_t1_plans_.size() >= 24) mtp_t1_plans_.clear();

    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden();
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim, G = NH / KV;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID, Nq = QKV_W + IDX_W;
    const uint32_t cap = m_.cap_, cap_blk = m_.blk_cap(cap);
    const uint64_t kc_addr = m_.mtp_k_cache_.address(), vc_addr = m_.mtp_v_cache_.address();
    const uint64_t q_stride = uint64_t(G) * D * 2;
    auto W = [&](const std::string& nm) { return weight_addr(nm); };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = msrf(c.eps);
    const uint64_t c_ids  = mtp_t1_ctrl_dev_.address() + kMT1OffIds;
    const uint64_t c_rows = mtp_t1_ctrl_dev_.address() + kMT1OffRows;
    const uint64_t c_pos0 = mtp_t1_ctrl_dev_.address() + kMT1OffPos0;
    const uint64_t c_cos  = mtp_t1_ctrl_dev_.address() + kMT1OffCos;
    const uint64_t c_sin  = mtp_t1_ctrl_dev_.address() + kMT1OffSin;

    uint64_t tk_in = 0, tcs_in = 0, tk_out = 0, tcs_out = 0;
    if (tail_mode == 0) {
        tk_in  = m_.mtp_idx_tail_k_[side].address();      tcs_in  = m_.mtp_idx_tail_cs_[side].address();
        tk_out = m_.mtp_idx_tail_k_[1 - side].address();  tcs_out = m_.mtp_idx_tail_cs_[1 - side].address();
    } else if (tail_mode == 1) {
        tk_in  = m_.mtp_idx_tail_k_[side].address();      tcs_in  = m_.mtp_idx_tail_cs_[side].address();
        tk_out = mtp_spec_tail_k_[0].address();           tcs_out = mtp_spec_tail_cs_[0].address();
    } else if (tail_mode == 2) {
        tk_in  = mtp_spec_tail_k_[0].address();           tcs_in  = mtp_spec_tail_cs_[0].address();
        tk_out = mtp_spec_tail_k_[1].address();           tcs_out = mtp_spec_tail_cs_[1].address();
    } else {
        tk_in  = mtp_spec_tail_k_[1].address();           tcs_in  = mtp_spec_tail_cs_[1].address();
        tk_out = mtp_spec_tail_k_[0].address();           tcs_out = mtp_spec_tail_cs_[0].address();
    }

    // Lane-1 mode (overlapped with Lane-2 DFlash2 in commit_verify): packs MTP T=1 into 2 (dense) or 3 (sparse)
    // compact plans (m01/m0+m1s + m23) using Lane 1's 27-TPC-wait / 24-MME-wait pool for anti-phase MME/TPC overlap!
    // Lane-2 mode (standalone / Fast Path A): keeps 4 (dense) or 5 (sparse) compact sub-plans.
    std::vector<std::unique_ptr<DirectPlan>> subs;
    subs.reserve((lane == 1u) ? (sparse_NB ? 3 : 2) : (sparse_NB ? 5 : 4));
    auto make_sub = [&]() {
        auto P = std::make_unique<DirectPlan>(*rt_);
        P->set_lane(lane);
        return P;
    };

    if (lane == 1u) {
        auto emit_head_tail = [&](DirectPlan& P, int& nsob, int wait_sob, uint32_t wait_tgt) {
            const int s_fx = nsob++;
            const uint32_t c_fx = append_hc_read_t1(P, nsob, mtp_h_cur_.address(), "mtp.final_hc.", wait_sob, wait_tgt, s_fx, false, true, true);
            const int s_lm = nsob++;
            const bool dv = (head_mode != 0);  // full-logit mode keeps the full head
            const auto& t_lm = dv ? dv_head_mme(1) : mme_.at("d_lmhead_f8");
            const uint32_t hn = dv ? dv_head_n() : c.vocab;
            const uint64_t hs = dv ? dv_head_s() : fp8_snat_addr("lm_head");
            P.add_mme(t_lm, s_.xq_f8, dv ? dv_head_q() : fp8_q_addr("lm_head"), mtp_logits_dev_.address(), 0, s_fx, c_fx, s_lm);
            if (head_mode == 1) {
                const DirectTpcTensor t[] = {
                    mtt(mtp_logits_dev_.address(), f32, {hn, 1}),
                    mtt(hs, f32, {hn}),
                    mtt(mtp_am_dev_.address(), f32, {3, 1}),
                    mtt(mtp_am_dev_.address() + 256, i32, {3, 1}),
                };
                m_add_tpc(P, isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
            } else if (head_mode == 2) {
                const uint64_t pv_off = 0, pi_off = 256ull * 3ull * 4ull, pm_off = pi_off + 256ull * 3ull * 4ull;
                const DirectTpcTensor t[] = {
                    mtt(mtp_logits_dev_.address(), f32, {hn, 1}),
                    mtt(hs, f32, {hn}),
                    mtt(s_.xq_sc, f32, {64, 1}),
                    mtt(mtp_topk_dev_.address() + pv_off, f32, {256, 3, 1}),
                    mtt(mtp_topk_dev_.address() + pi_off, i32, {256, 3, 1}),
                    mtt(mtp_topk_dev_.address() + pm_off, f32, {64, 3, 1}),
                };
                m_add_tpc(P, isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
            } else {
                const DirectTpcTensor t[] = {
                    mtt(mtp_logits_dev_.address(), f32, {c.vocab, 1}),
                    mtt(s_.xq_sc, f32, {64, 1}),
                    mtt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
                };
                m_add_tpc(P, isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
            }
        };

        // Plan A (Dense: m01 = full FC + AHC + QSA Attn + Out + HC-inj; Sparse: m0 = FC + AHC + QKV + prep)
        {
            auto P = make_sub();
            int nsob = 0;
            const int s_pre = nsob++;
            {
                const DirectTpcTensor t[] = {
                    mtt(W("embed"), bf, {H, c.vocab}),
                    mtt(c_ids, i32, {1}),
                    mtt(m_.mtp_last_hc_.address(), bf, {HC_H, 1}),
                    mtt(W("mtp.pre_fc_norm_emb"), bf, {H}),
                    mtt(W("mtp.pre_fc_norm_hid"), bf, {HC_H}),
                    mtt(s_.mtp_ef8, f8, {H, 1}), mtt(s_.mtp_esc, f32, {64, 1}),
                    mtt(s_.mtp_hf8, f8, {H, 4}), mtt(s_.mtp_hsc, f32, {64, 4}),
                };
                const int tags[] = {-1, -1, 0, -1, -1, -1, -1, -1, -1};
                m_add_tpc(*P, isa_.at("q4m_mtp_pre_norm_q8_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, s_pre, 0xa, tags);
            }
            const int s_fc = nsob++;
            const auto& t_fe = mme_.at("d_mtp_fc_emb_f8");
            const auto& t_fh = mme_.at("d_mtp_fc_hid_f8");
            P->add_mme(t_fe, s_.mtp_ef8, fp8_q_addr("mtp.fc_emb"), s_.mtp_eraw, 0, s_pre, 1, s_fc);
            P->add_mme(t_fh, s_.mtp_hf8, fp8_q_addr("mtp.fc_hid"), s_.mtp_hraw, 0, -1,    0, s_fc);

            const int s_post = nsob++;
            {
                const DirectTpcTensor t[] = {
                    mtt(s_.mtp_eraw, bf, {H, 1}), mtt(s_.mtp_esc, f32, {64, 1}), mtt(fp8_sint_addr("mtp.fc_emb"), f32, {H}),
                    mtt(s_.mtp_hraw, bf, {H, 4}), mtt(s_.mtp_hsc, f32, {64, 4}), mtt(fp8_sint_addr("mtp.fc_hid"), f32, {H}),
                    mtt(W("mtp.L0.ahc.norm"), bf, {HC_H}),
                    mtt(s_.h0, bf, {HC_H, 1}), mtt(s_.hn, bf, {HC_H, 1}),
                    mtt(s_.xq_f8, f8, {HC_H, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                };
                m_add_tpc(*P, isa_.at("q4m_mtp_post_add_norm_q8_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1,
                          s_fc, t_fe.signal_count + t_fh.signal_count, s_post);
            }
            const int s_xa = nsob++;
            const uint32_t c_xa = append_hc_read_t1(*P, nsob, s_.h0, "mtp.L0.ahc.", s_post, 1, s_xa, true, true, true);

            const int s_qm = nsob++;
            const auto& t_qkv = mme_.at("d_qsa_qkv_idx_f8");
            P->add_mme(t_qkv, s_.xq_f8, fp8_q_addr("mtp.L0.attn.qkv_idx"), s_.qsa_qkv_idx, 0, s_xa, c_xa, s_qm);

            const int s_om = (sparse_NB == 0) ? nsob++ : -1;
            int s_qk_wait = -1;
            uint32_t c_qk_wait = 0;
            uint32_t c_ip_om = 0;
            if (qsa_prep_f8s_) {
                const int s_prep = nsob++;
                struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
                const DirectTpcTensor tp[] = {
                    mtt(s_.qsa_qkv_idx, bf, {Nq, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                    mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}),
                    mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                    mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}), mtt(c_rows, i32, {1}),
                    mtt(s_.qsa_q, bf, {D, G, KV}), mtt(s_.qsa_gate, bf, {NH * D, 1}),
                    mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                    mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                };
                const uint32_t c_prep = m_add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, msrf(qp_prm),
                                                  {(NH / 2) + 1, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_prep);
                const DirectTpcTensor ti[] = {
                    mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                    mtt(W("mtp.L0.attn.idx_qn"), bf, {ID}), mtt(W("mtp.L0.attn.idx_kn"), bf, {ID}),
                    mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                    mtt(tk_in, bf, {ID, 4}), mtt(tcs_in, f32, {64, 2}),
                    mtt(c_pos0, i32, {1}),
                    mtt(s_.qsa_idx_q, bf, {ID, INH, 1}),
                    mtt(m_.mtp_idx_blk_k_.address(), bf, {ID, cap_blk}),
                    mtt(tk_out, bf, {ID, 4}), mtt(tcs_out, f32, {64, 2}),
                };
                const int ip_sig = (sparse_NB == 0) ? s_om : -1;
                const uint32_t ip_tpc0 = (sparse_NB == 0) ? 23u : 0u;
                const uint32_t c_ip = m_add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), ti, seps,
                                                {1, 1, 1, 1, 1}, 0, 1, s_prep, c_prep, ip_sig, 0xa, {}, ip_tpc0);
                if (sparse_NB == 0) c_ip_om = c_ip;
                s_qk_wait = s_prep;
                c_qk_wait = c_prep;
            } else {
                const int s_qkv = nsob++;
                const DirectTpcTensor t[] = {
                    mtt(s_.qsa_qkv_idx, bf, {Nq, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                    mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}), mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                };
                const uint32_t c_qsc = m_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {},
                                                 {Nq / 128, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
                const int s_pr = (sparse_NB == 0) ? nsob++ : -1;
                const DirectTpcTensor tp[] = {
                    mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                    mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                    mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                    mtt(s_.qsa_q, bf, {D, NH, 1}), mtt(s_.qsa_gate, bf, {NH * D, 1}),
                    mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                };
                m_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qsc, s_pr);
                const DirectTpcTensor ti[] = {
                    mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                    mtt(W("mtp.L0.attn.idx_qn"), bf, {ID}), mtt(W("mtp.L0.attn.idx_kn"), bf, {ID}),
                    mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                    mtt(tk_in, bf, {ID, 4}), mtt(tcs_in, f32, {64, 2}),
                    mtt(c_pos0, i32, {1}),
                    mtt(s_.qsa_idx_q, bf, {ID, INH, 1}),
                    mtt(m_.mtp_idx_blk_k_.address(), bf, {ID, cap_blk}),
                    mtt(tk_out, bf, {ID, 4}), mtt(tcs_out, f32, {64, 2}),
                };
                const int ip_sig = (sparse_NB == 0) ? s_om : -1;
                const uint32_t c_ip = m_add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), ti, seps,
                                                {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qsc, ip_sig);
                if (sparse_NB == 0) {
                    c_ip_om = c_ip;
                    s_qk_wait = nsob++;
                    const DirectTpcTensor tkv[] = {
                        mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                        mtt(c_rows, i32, {1}),
                        mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                    };
                    c_qk_wait = m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, 1, 1, 1, 1}, 0, 2, s_pr, 1, s_qk_wait);
                }
            }

            if (sparse_NB == 0) {
                const uint32_t S = dense_S;
                const auto& t_qk = mme_.at("d_qk1_" + std::to_string(S));
                const auto& t_pv = mme_.at("d_pv1_" + std::to_string(S));
                const uint64_t kv_stride = uint64_t(cap) * D * 2;
                const uint64_t sc_stride = uint64_t(G) * S * 2;
                const int s_qk = nsob++;
                P->add_mme(t_qk, s_.qsa_q,            kc_addr,             s_.qsa_sc,             0, s_qk_wait, c_qk_wait, s_qk);
                P->add_mme(t_qk, s_.qsa_q + q_stride, kc_addr + kv_stride, s_.qsa_sc + sc_stride, 0, -1,        0,         s_qk);

                const int s_sm = nsob++;
                const int32_t use_mask = 0;
                const DirectTpcTensor tsm[] = {mtt(s_.qsa_sc, bf, {S, G, KV}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_probs, bf, {S, G, KV})};
                const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, msrf(use_mask), {NH, 1, 1, 1, 1},
                                                0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
                const int s_pv = nsob++;
                P->add_mme(t_pv, s_.qsa_probs,             vc_addr,             s_.qsa_pv,            0, s_sm, c_sm, s_pv);
                P->add_mme(t_pv, s_.qsa_probs + sc_stride, vc_addr + kv_stride, s_.qsa_pv + q_stride, 0, -1,   0,    s_pv);

                const int s_gq = nsob++;
                const DirectTpcTensor tgq[] = {
                    mtt(s_.qsa_pv, bf, {D, G, KV}),
                    mtt(s_.qsa_gate, bf, {NH * D, 1}), mtt(s_.xq_f8, f8, {NH * D, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                };
                m_add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), tgq, {}, {1, 1, 1, 1, 1}, 0, 1, s_pv, 2 * t_pv.signal_count, s_gq);

                const auto& t_out = mme_.at("d_out_4096_f8");
                P->add_mme(t_out, s_.xq_f8, fp8_q_addr("mtp.L0.attn.o"), s_.y_out, 0, s_gq, 1, s_om);
                const DirectTpcTensor tho[] = {
                    mtt(s_.h0, bf, {HC_H, 1}), mtt(s_.y_out, bf, {H, 1}),
                    mtt(s_.xq_sc, f32, {64, 1}), mtt(fp8_sint_addr("mtp.L0.attn.o"), f32, {H}),
                    mtt(s_.inj_raw, bf, {c.hc_count, 1}), mtt(W("mtp.L0.mhc.norm"), bf, {HC_H}),
                    mtt(s_.h1, bf, {HC_H, 1}), mtt(s_.hn, bf, {HC_H, 1}),
                    mtt(s_.xq_f8, f8, {HC_H, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                };
                m_add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), tho, seps,
                          {1, 1, 1, 1, 1}, 0, 1, s_om, t_out.signal_count + c_ip_om, -1);
            }
            prepare_plan(*P, 3);
            subs.push_back(std::move(P));
        }

        // Plan B (Sparse ONLY): idx + topk512 + gather_kv + QK + SM + PV + Gate+Q8 + Out + HC-inj (<= 14 TPC waits < 27!)
        if (sparse_NB != 0) {
            auto P = make_sub();
            int nsob = 0;
            const int s_tb = nsob++;
            uint32_t c_tb_extra = 0;
            if (!qsa_prep_f8s_) {
                const DirectTpcTensor tkv[] = {
                    mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                    mtt(c_rows, i32, {1}),
                    mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                };
                c_tb_extra = m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, 1, 1, 1, 1}, 0, 2, -1, 0, s_tb);
            }
            const uint32_t NB = sparse_NB;
            int last_bsc_sob = -1;
            uint32_t last_bsc_cnt = 0;
            if (NB <= 65536u) {
                const int s_isc = nsob++;
                const auto& t_idx = mme_.at("d_idx_" + std::to_string(NB));
                P->add_mme(t_idx, s_.qsa_idx_q, m_.mtp_idx_blk_k_.address(), s_.qsa_idx_sc, 0, -1, 0, s_isc);
                const int s_bsc = nsob++;
                const DirectTpcTensor tsc[] = {mtt(s_.qsa_idx_sc, f32, {NB, INH}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_bsc, f32, {NB})};
                last_bsc_cnt = m_add_tpc(*P, isa_.at("q4e_qsa_score_gaudi2"), tsc, {}, {NB / 64, 1, 1, 1, 1}, 0, 24,
                                         s_isc, t_idx.signal_count, s_bsc);
                last_bsc_sob = s_bsc;
            } else {
                const auto& t_idx = mme_.at("d_idx_65536");
                const uint32_t n_chunks = NB / 65536u;
                const uint64_t sc_stride_chk = 65536ull * INH * 4ull;
                std::vector<int> s_bsc_c(n_chunks);
                std::vector<uint32_t> c_bsc_c(n_chunks);
                for (uint32_t k = 0; k < n_chunks; ++k) {
                    const int s_isc = nsob++;
                    s_bsc_c[k] = nsob++;
                    const uint64_t dst_sc = s_.qsa_idx_sc + uint64_t(k & 1u) * sc_stride_chk;
                    const uint64_t src_bk = m_.mtp_idx_blk_k_.address() + uint64_t(k) * 65536ull * ID * 2ull;
                    const int mme_ws = (k < 2) ? -1 : s_bsc_c[k - 2];
                    const uint32_t mme_wt = (k < 2) ? 0u : c_bsc_c[k - 2];
                    P->add_mme(t_idx, s_.qsa_idx_q, src_bk, dst_sc, 0, mme_ws, mme_wt, s_isc);
                    struct { int32_t bo; int32_t iu; } prm{int32_t(k * 65536u), 0};
                    const DirectTpcTensor tsc[] = {
                        mtt(dst_sc, f32, {65536, INH, 1}), mtt(c_pos0, i32, {1}),
                        mtt(s_.qsa_bsc + uint64_t(k) * 65536ull * 4ull, f32, {65536, 1}),
                    };
                    c_bsc_c[k] = m_add_tpc(*P, isa_.at("q4m_qsa_score_off_gaudi2"), tsc, msrf(prm), {65536u / 64u, 1, 1, 1, 1},
                                           0, 24, s_isc, t_idx.signal_count, s_bsc_c[k]);
                }
                last_bsc_sob = s_bsc_c.back();
                last_bsc_cnt = c_bsc_c.back();
            }
            if (t1_tk_par_ready_ && NB >= 4096u && v_utk_scr_.address() != 0) {
                const uint64_t ub = v_utk_scr_.address();
                const int s_th = nsob++, s_tr = nsob++, s_ts = nsob++;
                {
                    const DirectTpcTensor t[] = {mtt(s_.qsa_bsc, f32, {NB, 1}), mtt(c_pos0, i32, {1}), mtt(ub + kUtkOffHist, i32, {kUtkHistW, 24})};
                    m_add_tpc(*P, isa_.at("q4m_qsa_tk512_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, last_bsc_sob, last_bsc_cnt, s_th);
                }
                {
                    const int32_t nb_i32 = int32_t(NB);
                    const DirectTpcTensor t[] = {mtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}), mtt(c_pos0, i32, {1}), mtt(ub + kUtkOffMeta, i32, {128})};
                    m_add_tpc(*P, isa_.at("q4m_qsa_tk512_reduce_gaudi2"), t, msrf(nb_i32), {1, 1, 1, 1, 1}, 0, 1, s_th, 24, s_tr);
                }
                {
                    const DirectTpcTensor t[] = {
                        mtt(s_.qsa_bsc, f32, {NB, 1}), mtt(ub + kUtkOffMeta, i32, {128}),
                        mtt(ub + kUtkOffCandGt, i32, {2048}), mtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}), mtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                    };
                    m_add_tpc(*P, isa_.at("q4m_qsa_tk512_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_tr, 1, s_ts);
                }
                {
                    const DirectTpcTensor t[] = {
                        mtt(ub + kUtkOffMeta, i32, {128}), mtt(ub + kUtkOffCandGt, i32, {2048}),
                        mtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}), mtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                        mtt(s_.qsa_topb, i32, {c.block_topk()}),
                    };
                    m_add_tpc(*P, isa_.at("q4m_qsa_tk512_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_ts, 24, s_tb);
                }
            } else {
                const DirectTpcTensor ttb[] = {mtt(s_.qsa_bsc, f32, {NB}), mtt(s_.qsa_topb, i32, {c.block_topk()})};
                m_add_tpc(*P, isa_.at("q4e_qsa_topk512_gaudi2"), ttb, {}, {1, 1, 1, 1, 1}, 0, 1, last_bsc_sob, last_bsc_cnt, s_tb);
            }

            const uint32_t S = 2176u;
            const int s_ga = nsob++;
            const DirectTpcTensor tga[] = {
                mtt(s_.qsa_topb, i32, {c.block_topk()}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                mtt(c_pos0, i32, {1}),
                mtt(s_.qsa_sel_k, bf, {D, S, KV}), mtt(s_.qsa_sel_v, bf, {D, S, KV}),
                mtt(s_.qsa_mask_tmp, bf, {S}),
            };
            const uint32_t c_ga = m_add_tpc(*P, isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), tga, {},
                                            {c.block_topk() + 1, KV, 1, 1, 1}, 0, 24, s_tb, 1u + c_tb_extra, s_ga);
            const auto& t_qk = mme_.at("d_qk1_2176");
            const auto& t_pv = mme_.at("d_pv1_2176");
            const uint64_t sel_stride = uint64_t(S) * D * 2;
            const uint64_t sc_stride  = uint64_t(G) * S * 2;
            const int s_qk = nsob++;
            P->add_mme(t_qk, s_.qsa_q,            s_.qsa_sel_k,              s_.qsa_sc,             0, s_ga, c_ga, s_qk);
            P->add_mme(t_qk, s_.qsa_q + q_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc_stride, 0, -1,   0,    s_qk);
            const int s_sm = nsob++;
            const int32_t use_mask = 1;
            const DirectTpcTensor tsm[] = {mtt(s_.qsa_sc, bf, {S, G, KV}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_probs, bf, {S, G, KV})};
            const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, msrf(use_mask), {NH, 1, 1, 1, 1},
                                            0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
            const int s_pv = nsob++;
            P->add_mme(t_pv, s_.qsa_probs,             s_.qsa_sel_v,              s_.qsa_pv,            0, s_sm, c_sm, s_pv);
            P->add_mme(t_pv, s_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q_stride, 0, -1,   0,    s_pv);
            const int s_gq = nsob++;
            const DirectTpcTensor tgq[] = {
                mtt(s_.qsa_pv, bf, {D, G, KV}),
                mtt(s_.qsa_gate, bf, {NH * D, 1}), mtt(s_.xq_f8, f8, {NH * D, 1}), mtt(s_.xq_sc, f32, {64, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), tgq, {}, {1, 1, 1, 1, 1}, 0, 1, s_pv, 2 * t_pv.signal_count, s_gq);
            const int s_om = nsob++;
            const auto& t_out = mme_.at("d_out_4096_f8");
            P->add_mme(t_out, s_.xq_f8, fp8_q_addr("mtp.L0.attn.o"), s_.y_out, 0, s_gq, 1, s_om);
            const DirectTpcTensor tho[] = {
                mtt(s_.h0, bf, {HC_H, 1}), mtt(s_.y_out, bf, {H, 1}),
                mtt(s_.xq_sc, f32, {64, 1}), mtt(fp8_sint_addr("mtp.L0.attn.o"), f32, {H}),
                mtt(s_.inj_raw, bf, {c.hc_count, 1}), mtt(W("mtp.L0.mhc.norm"), bf, {HC_H}),
                mtt(s_.h1, bf, {HC_H, 1}), mtt(s_.hn, bf, {HC_H, 1}),
                mtt(s_.xq_f8, f8, {HC_H, 1}), mtt(s_.xq_sc, f32, {64, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), tho, seps,
                      {1, 1, 1, 1, 1}, 0, 1, s_om, t_out.signal_count, -1);
            prepare_plan(*P, 3);
            subs.push_back(std::move(P));
        }

        // Plan C (m23): mtp.L0 MoE (TPC) -> mtp.final_hc -> d_lmhead_f8 (MME, stage N-2) -> topk64/argmax (TPC, stage N-1)!
        {
            auto P = make_sub();
            int nsob = 0;
            const int s_moe_done = nsob++;
            append_moe_t1(*P, nsob, "mtp.L0.", s_.h1, mtp_h_cur_.address(), -1, 0, s_moe_done, "mtp.final_hc.norm", 0);
            emit_head_tail(*P, nsob, s_moe_done, 1);
            prepare_plan(*P, 3);
            subs.push_back(std::move(P));
        }

        auto [it, _] = mtp_t1_plans_.emplace(key, std::move(subs));
        return it->second;
    }

    // Sub-plan 0: Pre-FC norm+q8 (tag 0 = hc_in) -> fc_emb+fc_hid -> post_add_norm -> ahc read -> qkv_idx + rescale -> qkv_prep + idx_prep (7 TPC waits)
    {
        auto P = make_sub();
        int nsob = 0;
        const int s_pre = nsob++;
        {
            const DirectTpcTensor t[] = {
                mtt(W("embed"), bf, {H, c.vocab}),
                mtt(c_ids, i32, {1}),
                mtt(m_.mtp_last_hc_.address(), bf, {HC_H, 1}),
                mtt(W("mtp.pre_fc_norm_emb"), bf, {H}),
                mtt(W("mtp.pre_fc_norm_hid"), bf, {HC_H}),
                mtt(s_.mtp_ef8, f8, {H, 1}), mtt(s_.mtp_esc, f32, {64, 1}),
                mtt(s_.mtp_hf8, f8, {H, 4}), mtt(s_.mtp_hsc, f32, {64, 4}),
            };
            const int tags[] = {-1, -1, 0, -1, -1, -1, -1, -1, -1};
            m_add_tpc(*P, isa_.at("q4m_mtp_pre_norm_q8_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1, -1, 0, s_pre, 0xa, tags);
        }
        const int s_fc = nsob++;
        const auto& t_fe = mme_.at("d_mtp_fc_emb_f8");
        const auto& t_fh = mme_.at("d_mtp_fc_hid_f8");
        P->add_mme(t_fe, s_.mtp_ef8, fp8_q_addr("mtp.fc_emb"), s_.mtp_eraw, 0, s_pre, 1, s_fc);
        P->add_mme(t_fh, s_.mtp_hf8, fp8_q_addr("mtp.fc_hid"), s_.mtp_hraw, 0, -1,    0, s_fc);

        const int s_post = nsob++;
        {
            const DirectTpcTensor t[] = {
                mtt(s_.mtp_eraw, bf, {H, 1}), mtt(s_.mtp_esc, f32, {64, 1}), mtt(fp8_sint_addr("mtp.fc_emb"), f32, {H}),
                mtt(s_.mtp_hraw, bf, {H, 4}), mtt(s_.mtp_hsc, f32, {64, 4}), mtt(fp8_sint_addr("mtp.fc_hid"), f32, {H}),
                mtt(W("mtp.L0.ahc.norm"), bf, {HC_H}),
                mtt(s_.h0, bf, {HC_H, 1}), mtt(s_.hn, bf, {HC_H, 1}),
                mtt(s_.xq_f8, f8, {HC_H, 1}), mtt(s_.xq_sc, f32, {64, 1}),
            };
            m_add_tpc(*P, isa_.at("q4m_mtp_post_add_norm_q8_gaudi2"), t, seps, {1, 1, 1, 1, 1}, 0, 1,
                      s_fc, t_fe.signal_count + t_fh.signal_count, s_post);
        }
        const int s_xa = nsob++;
        const uint32_t c_xa = append_hc_read_t1(*P, nsob, s_.h0, "mtp.L0.ahc.", s_post, 1, s_xa, true, true, true);

        const int s_qm = nsob++;
        const auto& t_qkv = mme_.at("d_qsa_qkv_idx_f8");
        P->add_mme(t_qkv, s_.xq_f8, fp8_q_addr("mtp.L0.attn.qkv_idx"), s_.qsa_qkv_idx, 0, s_xa, c_xa, s_qm);
        if (qsa_prep_f8s_) {
            const int s_prep = nsob++;
            struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
            const DirectTpcTensor tp[] = {
                mtt(s_.qsa_qkv_idx, bf, {Nq, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}), mtt(c_rows, i32, {1}),
                mtt(s_.qsa_q, bf, {D, G, KV}), mtt(s_.qsa_gate, bf, {NH * D, 1}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
            };
            const uint32_t c_prep = m_add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, msrf(qp_prm),
                                              {(NH / 2) + 1, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_prep);
            const DirectTpcTensor ti[] = {
                mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                mtt(W("mtp.L0.attn.idx_qn"), bf, {ID}), mtt(W("mtp.L0.attn.idx_kn"), bf, {ID}),
                mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                mtt(tk_in, bf, {ID, 4}), mtt(tcs_in, f32, {64, 2}),
                mtt(c_pos0, i32, {1}),
                mtt(s_.qsa_idx_q, bf, {ID, INH, 1}),
                mtt(m_.mtp_idx_blk_k_.address(), bf, {ID, cap_blk}),
                mtt(tk_out, bf, {ID, 4}), mtt(tcs_out, f32, {64, 2}),
            };
            m_add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), ti, seps, {1, 1, 1, 1, 1}, 0, 1, s_prep, c_prep, -1);
        } else {
            const int s_qkv = nsob++;
            const DirectTpcTensor t[] = {
                mtt(s_.qsa_qkv_idx, bf, {Nq, 1}), mtt(s_.xq_sc, f32, {64, 1}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}), mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
            };
            const uint32_t c_qsc = m_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {},
                                             {Nq / 128, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
            const DirectTpcTensor tp[] = {
                mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                mtt(s_.qsa_q, bf, {D, NH, 1}), mtt(s_.qsa_gate, bf, {NH * D, 1}),
                mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
            };
            m_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qsc, -1);

            const DirectTpcTensor ti[] = {
                mtt(s_.qsa_qkv_idx, bf, {Nq, 1}),
                mtt(W("mtp.L0.attn.idx_qn"), bf, {ID}), mtt(W("mtp.L0.attn.idx_kn"), bf, {ID}),
                mtt(c_cos, f32, {32, 1}), mtt(c_sin, f32, {32, 1}),
                mtt(tk_in, bf, {ID, 4}), mtt(tcs_in, f32, {64, 2}),
                mtt(c_pos0, i32, {1}),
                mtt(s_.qsa_idx_q, bf, {ID, INH, 1}),
                mtt(m_.mtp_idx_blk_k_.address(), bf, {ID, cap_blk}),
                mtt(tk_out, bf, {ID, 4}), mtt(tcs_out, f32, {64, 2}),
            };
            m_add_tpc(*P, isa_.at("q4e_qsa_idx_prep_bf16_gaudi2"), ti, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qsc, -1);
        }
        prepare_plan(*P, 3);
        subs.push_back(std::move(P));
    }

    // Sub-plan 1a (Sparse ONLY): kv_commit + idx score + topk512 (<= 8 TPC waits even at 1M NB=262144!)
    if (sparse_NB != 0) {
        auto P = make_sub();
        int nsob = 0;
        if (!qsa_prep_f8s_) {
            const DirectTpcTensor tkv[] = {
                mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                mtt(c_rows, i32, {1}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
            };
            m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, 1, 1, 1, 1}, 0, 2, -1, 0, -1);
        }
        const uint32_t NB = sparse_NB;
        int last_bsc_sob = -1;
        uint32_t last_bsc_cnt = 0;
        if (NB <= 65536u) {
            const int s_isc = nsob++;
            const auto& t_idx = mme_.at("d_idx_" + std::to_string(NB));
            P->add_mme(t_idx, s_.qsa_idx_q, m_.mtp_idx_blk_k_.address(), s_.qsa_idx_sc, 0, -1, 0, s_isc);

            const int s_bsc = nsob++;
            const DirectTpcTensor tsc[] = {mtt(s_.qsa_idx_sc, f32, {NB, INH}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_bsc, f32, {NB})};
            last_bsc_cnt = m_add_tpc(*P, isa_.at("q4e_qsa_score_gaudi2"), tsc, {}, {NB / 64, 1, 1, 1, 1}, 0, 24,
                                     s_isc, t_idx.signal_count, s_bsc);
            last_bsc_sob = s_bsc;
        } else {
            const auto& t_idx = mme_.at("d_idx_65536");
            const uint32_t n_chunks = NB / 65536u;
            const uint64_t sc_stride_chk = 65536ull * INH * 4ull;
            std::vector<int> s_bsc_c(n_chunks);
            std::vector<uint32_t> c_bsc_c(n_chunks);
            for (uint32_t k = 0; k < n_chunks; ++k) {
                const int s_isc = nsob++;
                s_bsc_c[k] = nsob++;
                const uint64_t dst_sc = s_.qsa_idx_sc + uint64_t(k & 1u) * sc_stride_chk;
                const uint64_t src_bk = m_.mtp_idx_blk_k_.address() + uint64_t(k) * 65536ull * ID * 2ull;
                const int mme_ws = (k < 2) ? -1 : s_bsc_c[k - 2];
                const uint32_t mme_wt = (k < 2) ? 0u : c_bsc_c[k - 2];
                P->add_mme(t_idx, s_.qsa_idx_q, src_bk, dst_sc, 0, mme_ws, mme_wt, s_isc);

                struct { int32_t bo; int32_t iu; } prm{int32_t(k * 65536u), 0};
                const DirectTpcTensor tsc[] = {
                    mtt(dst_sc, f32, {65536, INH, 1}), mtt(c_pos0, i32, {1}),
                    mtt(s_.qsa_bsc + uint64_t(k) * 65536ull * 4ull, f32, {65536, 1}),
                };
                c_bsc_c[k] = m_add_tpc(*P, isa_.at("q4m_qsa_score_off_gaudi2"), tsc, msrf(prm), {65536u / 64u, 1, 1, 1, 1},
                                       0, 24, s_isc, t_idx.signal_count, s_bsc_c[k]);
            }
            last_bsc_sob = s_bsc_c.back();
            last_bsc_cnt = c_bsc_c.back();
        }
        if (t1_tk_par_ready_ && NB >= 4096u && v_utk_scr_.address() != 0) {
            const uint64_t ub = v_utk_scr_.address();
            const int s_th = nsob++, s_tr = nsob++, s_ts = nsob++;
            {
                const DirectTpcTensor t[] = {
                    mtt(s_.qsa_bsc, f32, {NB, 1}),
                    mtt(c_pos0, i32, {1}),
                    mtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                };
                m_add_tpc(*P, isa_.at("q4m_qsa_tk512_hist_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                          last_bsc_sob, last_bsc_cnt, s_th);
            }
            {
                const int32_t nb_i32 = int32_t(NB);
                const DirectTpcTensor t[] = {
                    mtt(ub + kUtkOffHist, i32, {kUtkHistW, 24}),
                    mtt(c_pos0, i32, {1}),
                    mtt(ub + kUtkOffMeta, i32, {128}),
                };
                m_add_tpc(*P, isa_.at("q4m_qsa_tk512_reduce_gaudi2"), t, msrf(nb_i32), {1, 1, 1, 1, 1}, 0, 1,
                          s_th, 24, s_tr);
            }
            {
                const DirectTpcTensor t[] = {
                    mtt(s_.qsa_bsc, f32, {NB, 1}),
                    mtt(ub + kUtkOffMeta, i32, {128}),
                    mtt(ub + kUtkOffCandGt, i32, {2048}),
                    mtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    mtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                };
                m_add_tpc(*P, isa_.at("q4m_qsa_tk512_scatter_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24,
                          s_tr, 1, s_ts);
            }
            {
                const DirectTpcTensor t[] = {
                    mtt(ub + kUtkOffMeta, i32, {128}),
                    mtt(ub + kUtkOffCandGt, i32, {2048}),
                    mtt(ub + kUtkOffEqIdx, i32, {kUtkEqCap}),
                    mtt(ub + kUtkOffEqOrd, i32, {kUtkEqCap}),
                    mtt(s_.qsa_topb, i32, {c.block_topk()}),
                };
                m_add_tpc(*P, isa_.at("q4m_qsa_tk512_merge_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1,
                          s_ts, 24, -1);
            }
        } else {
            const DirectTpcTensor ttb[] = {mtt(s_.qsa_bsc, f32, {NB}), mtt(s_.qsa_topb, i32, {c.block_topk()})};
            m_add_tpc(*P, isa_.at("q4e_qsa_topk512_gaudi2"), ttb, {}, {1, 1, 1, 1, 1}, 0, 1, last_bsc_sob, last_bsc_cnt, -1);
        }
        prepare_plan(*P, 3);
        subs.push_back(std::move(P));
    }

    // Sub-plan 1: [Dense: kv_commit | Sparse: gather_kv] -> QK -> SM -> PV -> Gate+Q8 -> Out -> HC Inject+Norm+Q8 (3 TPC waits)
    {
        auto P = make_sub();
        int nsob = 0;
        const int s_kv = nsob++;
        int s_pv = -1;
        uint32_t pv_cnt = 0;
        if (sparse_NB == 0) {
            int qk_ws = -1;
            uint32_t qk_wt = 0;
            if (!qsa_prep_f8s_) {
                const DirectTpcTensor tkv[] = {
                    mtt(s_.qsa_k_new, bf, {D, 1, KV}), mtt(s_.qsa_v_new, bf, {D, 1, KV}),
                    mtt(c_rows, i32, {1}),
                    mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                };
                m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, 1, 1, 1, 1}, 0, 2, -1, 0, s_kv);
                qk_ws = s_kv;
                qk_wt = 2u;
            }

            const uint32_t S = dense_S;
            const auto& t_qk = mme_.at("d_qk1_" + std::to_string(S));
            const auto& t_pv = mme_.at("d_pv1_" + std::to_string(S));
            const uint64_t kv_stride = uint64_t(cap) * D * 2;
            const uint64_t sc_stride = uint64_t(G) * S * 2;
            const int s_qk = nsob++;
            P->add_mme(t_qk, s_.qsa_q,            kc_addr,             s_.qsa_sc,             0, qk_ws, qk_wt, s_qk);
            P->add_mme(t_qk, s_.qsa_q + q_stride, kc_addr + kv_stride, s_.qsa_sc + sc_stride, 0, -1,    0,     s_qk);

            const int s_sm = nsob++;
            const int32_t use_mask = 0;
            const DirectTpcTensor tsm[] = {mtt(s_.qsa_sc, bf, {S, G, KV}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_probs, bf, {S, G, KV})};
            const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, msrf(use_mask), {NH, 1, 1, 1, 1},
                                            0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
            s_pv = nsob++;
            P->add_mme(t_pv, s_.qsa_probs,             vc_addr,             s_.qsa_pv,            0, s_sm, c_sm, s_pv);
            P->add_mme(t_pv, s_.qsa_probs + sc_stride, vc_addr + kv_stride, s_.qsa_pv + q_stride, 0, -1,   0,    s_pv);
            pv_cnt = 2 * t_pv.signal_count;
        } else {
            const uint32_t S = 2176u;
            const DirectTpcTensor tga[] = {
                mtt(s_.qsa_topb, i32, {c.block_topk()}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                mtt(c_pos0, i32, {1}),
                mtt(s_.qsa_sel_k, bf, {D, S, KV}), mtt(s_.qsa_sel_v, bf, {D, S, KV}),
                mtt(s_.qsa_mask_tmp, bf, {S}),
            };
            const uint32_t c_ga = m_add_tpc(*P, isa_.at("q4e_qsa_gather_kv_bf16_gaudi2"), tga, {},
                                            {c.block_topk() + 1, KV, 1, 1, 1}, 0, 24, -1, 0, s_kv);

            const auto& t_qk = mme_.at("d_qk1_2176");
            const auto& t_pv = mme_.at("d_pv1_2176");
            const uint64_t sel_stride = uint64_t(S) * D * 2;
            const uint64_t sc_stride  = uint64_t(G) * S * 2;
            const int s_qk = nsob++;
            P->add_mme(t_qk, s_.qsa_q,            s_.qsa_sel_k,              s_.qsa_sc,             0, s_kv, c_ga, s_qk);
            P->add_mme(t_qk, s_.qsa_q + q_stride, s_.qsa_sel_k + sel_stride, s_.qsa_sc + sc_stride, 0, -1,   0,    s_qk);

            const int s_sm = nsob++;
            const int32_t use_mask = 1;
            const DirectTpcTensor tsm[] = {mtt(s_.qsa_sc, bf, {S, G, KV}), mtt(c_pos0, i32, {1}), mtt(s_.qsa_probs, bf, {S, G, KV})};
            const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_bf16_gaudi2"), tsm, msrf(use_mask), {NH, 1, 1, 1, 1},
                                            0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
            s_pv = nsob++;
            P->add_mme(t_pv, s_.qsa_probs,             s_.qsa_sel_v,              s_.qsa_pv,            0, s_sm, c_sm, s_pv);
            P->add_mme(t_pv, s_.qsa_probs + sc_stride, s_.qsa_sel_v + sel_stride, s_.qsa_pv + q_stride, 0, -1,   0,    s_pv);
            pv_cnt = 2 * t_pv.signal_count;
        }
        const int s_gq = nsob++;
        {
            const DirectTpcTensor t[] = {
                mtt(s_.qsa_pv, bf, {D, G, KV}),
                mtt(s_.qsa_gate, bf, {NH * D, 1}), mtt(s_.xq_f8, f8, {NH * D, 1}), mtt(s_.xq_sc, f32, {64, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), t, {}, {1, 1, 1, 1, 1}, 0, 1, s_pv, pv_cnt, s_gq);
        }
        const int s_om = nsob++;
        const auto& t_out = mme_.at("d_out_4096_f8");
        P->add_mme(t_out, s_.xq_f8, fp8_q_addr("mtp.L0.attn.o"), s_.y_out, 0, s_gq, 1, s_om);
        {
            const DirectTpcTensor t[] = {
                mtt(s_.h0, bf, {HC_H, 1}), mtt(s_.y_out, bf, {H, 1}),
                mtt(s_.xq_sc, f32, {64, 1}), mtt(fp8_sint_addr("mtp.L0.attn.o"), f32, {H}),
                mtt(s_.inj_raw, bf, {c.hc_count, 1}), mtt(W("mtp.L0.mhc.norm"), bf, {HC_H}),
                mtt(s_.h1, bf, {HC_H, 1}), mtt(s_.hn, bf, {HC_H, 1}),
                mtt(s_.xq_f8, f8, {HC_H, 1}), mtt(s_.xq_sc, f32, {64, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), t, seps,
                      {1, 1, 1, 1, 1}, 0, 1, s_om, t_out.signal_count, -1);
        }
        prepare_plan(*P, 3);
        subs.push_back(std::move(P));
    }

    // Sub-plan 2: mtp.L0 MoE -> writes pre-mixer HC into mtp_h_cur_ + fuses mtp.final_hc.norm + q8 (8 TPC waits)
    {
        auto P = make_sub();
        int nsob = 0;
        append_moe_t1(*P, nsob, "mtp.L0.", s_.h1, mtp_h_cur_.address(), -1, 0, -1, "mtp.final_hc.norm", 0);
        prepare_plan(*P, 3);
        subs.push_back(std::move(P));
    }

    // Sub-plan 3: mtp.final_hc read -> FP8 lm_head -> argmax / topk64 / full logits (3 TPC waits)
    {
        auto P = make_sub();
        int nsob = 0;
        const int s_fx = nsob++;
        const uint32_t c_fx = append_hc_read_t1(*P, nsob, mtp_h_cur_.address(), "mtp.final_hc.", -1, 0, s_fx, false, true, true);

        const int s_lm = nsob++;
        const bool dv = (head_mode != 0);  // full-logit mode keeps the full head
        const auto& t_lm = dv ? dv_head_mme(1) : mme_.at("d_lmhead_f8");
        const uint32_t hn = dv ? dv_head_n() : c.vocab;
        const uint64_t hs = dv ? dv_head_s() : fp8_snat_addr("lm_head");
        P->add_mme(t_lm, s_.xq_f8, dv ? dv_head_q() : fp8_q_addr("lm_head"), mtp_logits_dev_.address(), 0, s_fx, c_fx, s_lm);

        if (head_mode == 1) {
            const DirectTpcTensor t[] = {
                mtt(mtp_logits_dev_.address(), f32, {hn, 1}),
                mtt(hs, f32, {hn}),
                mtt(mtp_am_dev_.address(), f32, {3, 1}),
                mtt(mtp_am_dev_.address() + 256, i32, {3, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_argmax_v8_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
        } else if (head_mode == 2) {
            const uint64_t pv_off = 0, pi_off = 256ull * 3ull * 4ull, pm_off = pi_off + 256ull * 3ull * 4ull;
            const DirectTpcTensor t[] = {
                mtt(mtp_logits_dev_.address(), f32, {hn, 1}),
                mtt(hs, f32, {hn}),
                mtt(s_.xq_sc, f32, {64, 1}),
                mtt(mtp_topk_dev_.address() + pv_off, f32, {256, 3, 1}),
                mtt(mtp_topk_dev_.address() + pi_off, i32, {256, 3, 1}),
                mtt(mtp_topk_dev_.address() + pm_off, f32, {64, 3, 1}),
            };
            m_add_tpc(*P, isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3, 1, 1, 1, 1}, 0, 3, s_lm, t_lm.signal_count, -1);
        } else {
            const DirectTpcTensor t[] = {
                mtt(mtp_logits_dev_.address(), f32, {c.vocab, 1}),
                mtt(s_.xq_sc, f32, {64, 1}),
                mtt(fp8_snat_addr("lm_head"), f32, {c.vocab}),
            };
            m_add_tpc(*P, isa_.at("q4e_fp8_rescale_f32_gaudi2"), t, {}, {24, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
        }
        prepare_plan(*P, 3);
        subs.push_back(std::move(P));
    }

    auto [it, _] = mtp_t1_plans_.emplace(key, std::move(subs));
    return it->second;
}

DirectPlan& Qwen4MoeDirect::get_mtp_kv_only_plan(uint32_t T, uint32_t lane) {
    const auto key = std::make_tuple(T, m_.cap_, lane);
    auto it = mtp_kv_only_plans_.find(key);
    if (it != mtp_kv_only_plans_.end()) return *it->second;

    auto P = std::make_unique<DirectPlan>(*rt_);
    P->set_lane(lane);  // Lane 2 (overlapped w/ Lane-1 commit) OR Lane 1 (overlapped w/ Lane-2 DFlash2!)
    const auto& c = m_.cfg_;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden(), R = c.hc_lowrank;
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID, Nq = QKV_W + IDX_W;
    const uint32_t cap = m_.cap_, cap_blk = m_.blk_cap(cap);
    auto W = [&](const std::string& nm) { return weight_addr(nm); };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = msrf(c.eps);
    const MtpPfOff po = compute_mtp_pf_off(c);
    const uint64_t B = mtp_pf_hbm_.address();
    const uint64_t c_ids  = mtp_ctrl_dev_.address() + kMOffIds;
    const uint64_t c_rows = mtp_ctrl_dev_.address() + kMOffRows;
    const uint64_t c_pos0 = mtp_ctrl_dev_.address() + kMOffPos0;
    const uint64_t c_acc  = mtp_ctrl_dev_.address() + kMOffAcc;
    const uint64_t c_cos  = mtp_ctrl_dev_.address() + kMOffCos;
    const uint64_t c_sin  = mtp_ctrl_dev_.address() + kMOffSin;

    std::string fe_nm, fh_nm, hdn_nm, hup_nm, qkv_nm;
    if (T == 1) {
        fe_nm = "d_mtp_fc_emb_f8"; fh_nm = "d_mtp_fc_hid_f8";
        qkv_nm = "d_qsa_qkv_idx_f8";
    } else if (T == 4 || T == 8) {
        const std::string p = "v" + std::to_string(T) + "_";
        fe_nm = p + "mtp_fc_emb_f8"; fh_nm = p + "mtp_fc_hid_f8";
        hdn_nm = p + "hc_down_f8"; hup_nm = p + "hc_up_f8"; qkv_nm = p + "qsa_qkv_idx_f8";
    } else {
        const std::string ts = std::to_string(T);
        fe_nm = "p_mtp_fc_emb_" + ts + "_f8"; fh_nm = "p_mtp_fc_hid_" + ts + "_f8";
        hdn_nm = "p_hc_down_" + ts + "_f8"; hup_nm = "p_hc_up_" + ts + "_f8"; qkv_nm = "p_qsa_qkv_" + ts + "_f8";
    }

    int nsob = 0;

    // 1. Pre-FC norm + q8 (tag 0 = hc_in)
    const int s_pre = nsob++;
    uint32_t c_pre = 0;
    {
        const DirectTpcTensor t[] = {
            mtt(W("embed"), bf, {H, c.vocab}),
            mtt(c_ids, i32, {T}),
            mtt(m_.mtp_last_hc_.address(), bf, {HC_H, T}),
            mtt(W("mtp.pre_fc_norm_emb"), bf, {H}),
            mtt(W("mtp.pre_fc_norm_hid"), bf, {HC_H}),
            mtt(B + po.ef8, f8, {H, T}), mtt(B + po.esc, f32, {64, T}),
            mtt(B + po.hf8, f8, {H, 4 * T}), mtt(B + po.hsc, f32, {64, 4 * T}),
        };
        const int tags[] = {-1, -1, 0, -1, -1, -1, -1, -1, -1};
        c_pre = m_add_tpc(*P, isa_.at("q4m_mtp_pre_norm_q8_gaudi2"), t, seps, {T, 1, 1, 1, 1}, 0, 24, -1, 0, s_pre, 0xa, tags);
    }

    // 2. Parallel FP8 MME fc_emb + fc_hid
    const int s_fc = nsob++;
    const auto& t_fe = mme_.at(fe_nm);
    const auto& t_fh = mme_.at(fh_nm);
    P->add_mme(t_fe, B + po.ef8, fp8_q_addr("mtp.fc_emb"), B + po.eraw, 0, s_pre, c_pre, s_fc);
    P->add_mme(t_fh, B + po.hf8, fp8_q_addr("mtp.fc_hid"), B + po.hraw, 0, -1,    0,     s_fc);

    // 3. Post-FC add + mtp.L0.ahc.norm + q8
    const int s_post = nsob++;
    uint32_t c_post = 0;
    {
        const DirectTpcTensor t[] = {
            mtt(B + po.eraw, bf, {H, T}), mtt(B + po.esc, f32, {64, T}), mtt(fp8_sint_addr("mtp.fc_emb"), f32, {H}),
            mtt(B + po.hraw, bf, {H, 4 * T}), mtt(B + po.hsc, f32, {64, 4 * T}), mtt(fp8_sint_addr("mtp.fc_hid"), f32, {H}),
            mtt(W("mtp.L0.ahc.norm"), bf, {HC_H}),
            mtt(B + po.h0, bf, {HC_H, T}), mtt(B + po.hn, bf, {HC_H, T}),
            mtt(B + po.xq_f8, f8, {HC_H, T}), mtt(B + po.xq_sc, f32, {64, T}),
        };
        c_post = m_add_tpc(*P, isa_.at("q4m_mtp_post_add_norm_q8_gaudi2"), t, seps, {T, 1, 1, 1, 1}, 0, 24,
                           s_fc, t_fe.signal_count + t_fh.signal_count, s_post);
    }

    // 4. mtp.L0.ahc read (no inj needed!) -> xq_f8 [H, T], xq_sc [64, T]
    const int s_xa = nsob++;
    uint32_t c_xa = 0;
    if (T == 1) {
        const int s_d1 = nsob++, s_mix = nsob++;
        const int32_t wi = 0;
        const DirectTpcTensor td[] = {
            mtt(B + po.xq_f8, f8, {HC_H, 1}), mtt(B + po.xq_sc, f32, {64, 1}),
            mtt(fp8_q_addr("mtp.L0.ahc.down"), f8, {HC_H, R}), mtt(fp8_snat_addr("mtp.L0.ahc.down"), f32, {R}),
            mtt(B + po.hn, bf, {HC_H, 1}), mtt(W("mtp.L0.ahc.down"), bf, {HC_H, c.hc_count}),
            mtt(B + po.hc_d0, bf, {R, 1}), mtt(B + po.hc_d1, bf, {c.hc_count, 1}),
        };
        const uint32_t c_d1 = m_add_tpc(*P, isa_.at("q4m_hc_down_inj_f8_gaudi2"), td, msrf(wi), {24, 1, 1, 1, 1}, 0, 24, s_post, c_post, s_d1);
        const DirectTpcTensor tu[] = {
            mtt(B + po.hc_d0, bf, {R, 1}), mtt(fp8_q_addr("mtp.L0.ahc.up"), f8, {R, HC_H}),
            mtt(fp8_snat_bf16_addr("mtp.L0.ahc.up"), bf, {HC_H}), mtt(B + po.hn, bf, {HC_H, 1}),
            mtt(B + po.x_in, bf, {H, 1}),
        };
        const uint32_t c_up = m_add_tpc(*P, isa_.at("q4m_hc_up_mix_f8_gaudi2"), tu, {}, {H / 16, 1, 1, 1, 1}, 0, 24, s_d1, c_d1, s_mix);
        const DirectTpcTensor tq[] = {mtt(B + po.x_in, bf, {H, 1}), mtt(B + po.xq_f8, f8, {H, 1}), mtt(B + po.xq_sc, f32, {64, 1})};
        c_xa = m_add_tpc(*P, isa_.at("q4e_row_quant_f8_gaudi2"), tq, {}, {1, 1, 1, 1, 1}, 0, 1, s_mix, c_up, s_xa);
    } else {
        const int s_d0 = nsob++, s_d1 = nsob++, s_u = nsob++;
        const auto& t_dn = mme_.at(hdn_nm);
        const auto& t_up = mme_.at(hup_nm);
        P->add_mme(t_dn, B + po.xq_f8, fp8_q_addr("mtp.L0.ahc.down"), B + po.hc_d0, 0, s_post, c_post, s_d0);
        const DirectTpcTensor td1[] = {
            mtt(B + po.hc_d0, bf, {R, T}), mtt(B + po.xq_sc, f32, {64, T}),
            mtt(fp8_sint_addr("mtp.L0.ahc.down"), f32, {R}),
            mtt(B + po.hc_d1, f8, {R, T}), mtt(B + po.xq_sc, f32, {64, T}),
        };
        const uint32_t silu_g = (R == 256u) ? T : ((T + 3u) / 4u);
        const uint32_t c_d1 = m_add_tpc(*P, isa_.at("q4e_hc_silu_qtr_f8s_q8_bf16_gaudi2"), td1, {},
                                        {silu_g, 1, 1, 1, 1}, 0, 24, s_d0, t_dn.signal_count, s_d1);
        P->add_mme(t_up, B + po.hc_d1, fp8_q_addr("mtp.L0.ahc.up"), B + po.hc_u, 0, s_d1, c_d1, s_u);
        const int32_t wbf = 0;
        const DirectTpcTensor tm[] = {
            mtt(B + po.hn, bf, {HC_H, T}), mtt(B + po.hc_u, bf, {HC_H, T}),
            mtt(B + po.xq_sc, f32, {64, T}), mtt(fp8_snat_bf16_addr("mtp.L0.ahc.up"), bf, {HC_H}),
            mtt(B + po.x_in, bf, {H, T}), mtt(B + po.xq_f8, f8, {H, T}), mtt(B + po.xq_sc, f32, {64, T}),
        };
        c_xa = m_add_tpc(*P, isa_.at("q4e_hc_mix_q8_f8s_bf16_gaudi2"), tm, msrf(wbf), {T, 1, 1, 1, 1}, 0, 24, s_u, t_up.signal_count, s_xa);
    }

    // 5. FP8 MME qsa_qkv_idx + rescale -> attn_qkv_prep + kv_commit + q4e_qsa_idx_commit!
    const int s_qm = nsob++, s_qkv = nsob++, s_prep = nsob++;
    const auto& t_qkv = mme_.at(qkv_nm);
    P->add_mme(t_qkv, B + po.xq_f8, fp8_q_addr("mtp.L0.attn.qkv_idx"), B + po.qkv, 0, s_xa, c_xa, s_qm);
    const DirectTpcTensor tqsc[] = {
        mtt(B + po.qkv, bf, {Nq, T}), mtt(B + po.xq_sc, f32, {64, T}),
        mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}), mtt(B + po.qkv, bf, {Nq, T}),
    };
    const uint32_t c_qkv = m_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), tqsc, {},
                                     {(Nq / 128) * T, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
    const DirectTpcTensor tp[] = {
        mtt(B + po.qkv, bf, {Nq, T}),
        mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
        mtt(c_cos, f32, {32, T}), mtt(c_sin, f32, {32, T}),
        mtt(B + po.q_tmp, bf, {D, NH, T}), mtt(B + po.g_tmp, bf, {NH * D, T}),
        mtt(B + po.k_new, bf, {D, T, KV}), mtt(B + po.v_new, bf, {D, T, KV}),
    };
    const uint32_t c_prep = m_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {T, 1, 1, 1, 1}, 0, 24, s_qkv, c_qkv, s_prep);

    // Parallel: kv_commit (tags 1=kc, 2=vc) + q4e_qsa_idx_commit (tags 3..7=tail_in/blk/tail_out)
    {
        const DirectTpcTensor tkv[] = {
            mtt(B + po.k_new, bf, {D, T, KV}), mtt(B + po.v_new, bf, {D, T, KV}),
            mtt(c_rows, i32, {T}),
            mtt(m_.mtp_k_cache_.address(), bf, {D, cap, KV}),
            mtt(m_.mtp_v_cache_.address(), bf, {D, cap, KV}),
        };
        const int tags[] = {-1, -1, -1, 1, 2};
        m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, T, 1, 1, 1}, 1, 24, s_prep, c_prep, -1, 0xa, tags);
    }
    {
        const DirectTpcTensor tic[] = {
            mtt(B + po.qkv, bf, {Nq, T}),
            mtt(W("mtp.L0.attn.idx_kn"), bf, {ID}),
            mtt(c_cos, f32, {32, T}), mtt(c_sin, f32, {32, T}),
            mtt(m_.mtp_idx_tail_k_[0].address(), bf, {ID, 4}),
            mtt(m_.mtp_idx_tail_cs_[0].address(), f32, {64, 2}),
            mtt(c_pos0, i32, {1}), mtt(c_acc, i32, {1}),
            mtt(m_.mtp_idx_blk_k_.address(), bf, {ID, cap_blk}),
            mtt(m_.mtp_idx_tail_k_[1].address(), bf, {ID, 4}),
            mtt(m_.mtp_idx_tail_cs_[1].address(), f32, {64, 2}),
        };
        const int tags[] = {-1, -1, -1, -1, 3, 4, -1, -1, 5, 6, 7};
        m_add_tpc(*P, isa_.at("q4e_qsa_idx_commit_bf16_gaudi2"), tic, seps, {1, 1, 1, 1, 1}, 0, 1, s_qkv, c_qkv, -1, 0xa, tags);
    }

    prepare_plan(*P, 3);
    auto& ref = *P;
    mtp_kv_only_plans_.emplace(key, std::move(P));
    return ref;
}

void Qwen4MoeDirect::mtp_ingest_kv_only(std::span<const int32_t> next_tokens, uint64_t hc_dev, uint32_t pos0,
                                        std::span<const std::array<int32_t, 3>> pos3d) {
    if (!mtp_ready_ || next_tokens.empty()) return;
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    const uint32_t total = uint32_t(next_tokens.size());
    if (pos0 + total > m_.cap_) m_.set_capacity(m_.round_capacity(pos0 + total));

    uint32_t off = 0;
    while (off < total) {
        const uint32_t rem = total - off;
        uint32_t T = 1;
        if (rem > 128 && mme_.count("p_mtp_fc_emb_512_f8"))      T = 512;
        else if (rem > 8 && mme_.count("p_mtp_fc_emb_128_f8"))   T = 128;
        else if (rem > 4 && mme_.count("v8_mtp_fc_emb_f8"))      T = 8;
        else if (rem > 1 && mme_.count("v4_mtp_fc_emb_f8"))      T = 4;
        else                                                     T = 1;
        const uint32_t take = std::min(rem, T);
        const uint32_t p0 = pos0 + off;

        // Fill ids, rows (rows[t >= take] = -1 so kv_commit skips padded rows!), pos0, acc=take, cos, sin
        std::vector<int32_t> ids(T, next_tokens[off]);
        std::vector<int32_t> rows(T, -1);
        std::vector<std::array<int32_t, 3>> p3(T);
        for (uint32_t i = 0; i < take; ++i) {
            ids[i] = next_tokens[off + i];
            rows[i] = int32_t(p0 + i);
            if (!pos3d.empty()) {
                p3[i] = pos3d[off + i];
            } else {
                const int32_t mp = int32_t(p0 + i) + int32_t(m_.mrope_delta_);
                p3[i] = {mp, mp, mp};
            }
        }
        for (uint32_t i = take; i < T; ++i) p3[i] = p3[take - 1];

        const int32_t acc_i32 = int32_t(take);
        std::memcpy(mtp_ctrl_host_.data() + kMOffIds,  ids.data(),  T * 4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffRows, rows.data(), T * 4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &p0,         4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffAcc,  &acc_i32,    4);
        m_.build_rope_tables(p3, reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffCos),
                             reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffSin));

        // Upload compact ctrl slice (ids/rows/pos0/acc + cos/sin up to T)
        rt_->pdma_h2d_sync(mtp_ctrl_host_.data(), mtp_ctrl_dev_.address(), kMOffCos + uint64_t(T) * 32 * 4);
        rt_->pdma_h2d_sync(mtp_ctrl_host_.data() + kMOffSin, mtp_ctrl_dev_.address() + kMOffSin, uint64_t(T) * 32 * 4);

        const int side = m_.mtp_side_;
        DirectPlan& P = get_mtp_kv_only_plan(T);
        P.patch_addr(0, hc_dev + uint64_t(off) * c.hc_hidden() * 2);
        P.patch_addr(1, m_.mtp_k_cache_.address());
        P.patch_addr(2, m_.mtp_v_cache_.address());
        P.patch_addr(3, m_.mtp_idx_tail_k_[side].address());
        P.patch_addr(4, m_.mtp_idx_tail_cs_[side].address());
        P.patch_addr(5, m_.mtp_idx_blk_k_.address());
        P.patch_addr(6, m_.mtp_idx_tail_k_[1 - side].address());
        P.patch_addr(7, m_.mtp_idx_tail_cs_[1 - side].address());
        P.run();

        m_.mtp_side_ = 1 - side;
        m_.mtp_pos_  = p0 + take;
        off += take;
    }
}

void Qwen4MoeDirect::mtp_prefill(std::span<const int32_t> next_tokens, uint64_t hc_last_dev, uint32_t pos0,
                                 bool want_logits, std::vector<float>* last_logits_out, int32_t* first_draft_out) {
    if (!mtp_ready_ || next_tokens.empty()) return;
    const uint32_t n = uint32_t(next_tokens.size());
    if (!want_logits && !first_draft_out) {
        mtp_ingest_kv_only(next_tokens, hc_last_dev, pos0);
        return;
    }
    if (n > 1) {
        mtp_ingest_kv_only(next_tokens.subspan(0, n - 1), hc_last_dev, pos0);
    }
    const uint64_t last_hc = hc_last_dev + uint64_t(n - 1) * m_.cfg_.hc_hidden() * 2;
    const int32_t tok = mtp_step(next_tokens[n - 1], last_hc, pos0 + n - 1, true, want_logits, last_logits_out, nullptr);
    if (first_draft_out) *first_draft_out = tok;
}

int32_t Qwen4MoeDirect::mtp_step(int32_t next_tok, uint64_t hc_in_addr, uint32_t pos, bool commit_kv,
                                 bool want_logits, std::vector<float>* logits_out, TopK64Part* topk64_out) {
    if (!mtp_ready_) throw std::logic_error("q4m_mtp: mtp_step called when not ready");
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    if (pos + 1 > m_.cap_) m_.set_capacity(m_.round_capacity(pos + 1));

    const int32_t mp = int32_t(pos) + int32_t(m_.mrope_delta_);
    const std::array<int32_t, 3> p1[1] = {{mp, mp, mp}};
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffIds,  &next_tok, 4);
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffRows, &pos,      4);
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffPos0, &pos,      4);
    m_.build_rope_tables(p1, reinterpret_cast<float*>(mtp_t1_ctrl_host_.data() + kMT1OffCos),
                         reinterpret_cast<float*>(mtp_t1_ctrl_host_.data() + kMT1OffSin));

    const uint32_t cur_len = pos + 1;
    const bool use_sparse = (cur_len > c.indexer_budget);
    const uint32_t dense_S   = use_sparse ? 0u : dense_bucket(cur_len);
    const uint32_t sparse_NB = use_sparse ? block_bucket(cur_len / c.indexer_compress) : 0u;
    const int head_mode = topk64_out ? 2 : (want_logits ? 0 : 1);

    // tail_mode: 0=real commit, 1=first spec step from real tail, 2/3=spec ping-pong!
    int tail_mode = 0;
    if (!commit_kv) {
        const uint32_t spec_step = (pos >= m_.mtp_pos_) ? (pos - m_.mtp_pos_) : 0u;
        tail_mode = (spec_step == 0) ? 1 : (2 + int((spec_step - 1u) & 1u));
    }
    const int side = m_.mtp_side_;
    const auto& subs = get_mtp_t1_plans(m_.active_slot_, side, dense_S, sparse_NB, head_mode, tail_mode);
    subs[0]->patch_addr(0, hc_in_addr);
    std::array<DirectPlan*, 6> ch{};
    for (size_t i = 0; i < subs.size(); ++i) ch[i] = subs[i].get();

    uint64_t d2h_dev = 0;
    void* d2h_host = nullptr;
    size_t d2h_bytes = 0;
    if (head_mode == 0 && logits_out) {
        logits_out->resize(c.vocab);
        d2h_dev = mtp_logits_dev_.address();
        d2h_host = logits_out->data();
        d2h_bytes = uint64_t(c.vocab) * 4;
    } else if (head_mode == 2 && topk64_out) {
        if (mtp_topk_host_.size() != mtp_topk_dev_.size()) mtp_topk_host_.resize(mtp_topk_dev_.size());
        d2h_dev = mtp_topk_dev_.address();
        d2h_host = mtp_topk_host_.data();
        d2h_bytes = mtp_topk_host_.size();
    } else if (head_mode == 1) {
        d2h_dev = mtp_am_dev_.address();
        d2h_host = mtp_am_host_;
        d2h_bytes = 512;
    }
    rt_->run_chain_io(std::span<DirectPlan* const>(ch.data(), subs.size()),
                      mtp_t1_ctrl_host_.data(), mtp_t1_ctrl_dev_.address(), kMT1CtrlBytes,
                      d2h_dev, d2h_host, d2h_bytes);

    if (commit_kv) {
        m_.mtp_side_ = 1 - side;
        m_.mtp_pos_  = pos + 1;
    }

    if (head_mode == 0 && logits_out) {
        return int32_t(std::max_element(logits_out->begin(), logits_out->end()) - logits_out->begin());
    }
    return read_mtp_step0_result(head_mode == 2 && topk64_out != nullptr, topk64_out, /*d2h_already_done=*/d2h_bytes > 0);
}

void Qwen4MoeDirect::append_mtp_step0_d2h(bool topk64, std::vector<DirectRuntime::PdmaD2H>& d2h_out) {
    if (topk64) {
        if (mtp_topk_host_.size() != mtp_topk_dev_.size()) mtp_topk_host_.resize(mtp_topk_dev_.size());
        d2h_out.push_back({mtp_topk_dev_.address(), mtp_topk_host_.data(), uint32_t(mtp_topk_dev_.size())});
    } else {
        d2h_out.push_back({mtp_am_dev_.address(), mtp_am_host_, 512u});
    }
}

int32_t Qwen4MoeDirect::read_mtp_step0_result(bool topk64, TopK64Part* tk_out, bool d2h_already_done) {
    if (topk64 && tk_out) {
        const uint64_t pv_off = 0, pi_off = 256ull * 3ull * 4ull, pm_off = pi_off + 256ull * 3ull * 4ull;
        if (mtp_topk_host_.size() != mtp_topk_dev_.size()) mtp_topk_host_.resize(mtp_topk_dev_.size());
        if (!d2h_already_done) {
            rt_->pdma_d2h_sync(mtp_topk_dev_.address(), mtp_topk_host_.data(), mtp_topk_host_.size());
        }
        std::memcpy(tk_out->val.data(), mtp_topk_host_.data() + pv_off, 768 * sizeof(float));
        std::memcpy(tk_out->idx.data(), mtp_topk_host_.data() + pi_off, 768 * sizeof(int32_t));
        const auto* pm = reinterpret_cast<const float*>(mtp_topk_host_.data() + pm_off);
        tk_out->max_bound = std::max(pm[0], std::max(pm[64], pm[128]));
        tk_out->row_xsc   = pm[1];
        dv_map_topk(*tk_out);
        int best = 0;
        for (int i = 1; i < 768; ++i)
            if (tk_out->val[i] > tk_out->val[best]) best = i;
        return tk_out->idx[best];
    }
    if (!d2h_already_done) {
        rt_->pdma_d2h_sync(mtp_am_dev_.address(), mtp_am_host_, 512);
    }
    const auto* vals = reinterpret_cast<const float*>(mtp_am_host_);
    const auto* idxs = reinterpret_cast<const int32_t*>(mtp_am_host_ + 256);
    int best = 0;
    for (int i = 1; i < 3; ++i) if (vals[i] > vals[best]) best = i;
    return dv_map(idxs[best]);
}

bool Qwen4MoeDirect::prepare_mtp_wave_plans(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0,
                                            bool topk64, DirectPlan*& kv_plan_out, std::vector<DirectPlan*>& t1_plans_out,
                                            int& side_after_out, uint32_t kv_lane, uint32_t t1_lane,
                                            std::vector<DirectRuntime::PdmaH2D>* h2d_out) {
    kv_plan_out = nullptr;
    t1_plans_out.clear();
    if (!mtp_ready_ || acc == 0 || acc > 9u || next_tokens.size() < acc) return false;
    if (sram_w_dirty_) restore_sram_weights();
    const auto& c = m_.cfg_;
    if (pos0 + acc > m_.cap_) m_.set_capacity(m_.round_capacity(pos0 + acc));

    int side = m_.mtp_side_;
    if (acc > 1u) {
        const uint32_t take = acc - 1u;
        uint32_t T = 1u;
        if (take > 4u && mme_.count("v8_mtp_fc_emb_f8"))      T = 8u;
        else if (take > 1u && mme_.count("v4_mtp_fc_emb_f8")) T = 4u;
        else if (take > 1u) return false;

        std::array<int32_t, 8> ids{};
        std::array<int32_t, 8> rows{};
        std::array<std::array<int32_t, 3>, 8> p3{};
        for (uint32_t i = 0; i < T; ++i) {
            ids[i] = (i < take) ? next_tokens[i] : next_tokens[0];
            rows[i] = (i < take) ? int32_t(pos0 + i) : -1;
            const int32_t mp = int32_t(pos0 + std::min(i, take - 1u)) + int32_t(m_.mrope_delta_);
            p3[i] = {mp, mp, mp};
        }
        const int32_t acc_i32 = int32_t(take);
        std::memcpy(mtp_ctrl_host_.data() + kMOffIds,  ids.data(),  T * 4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffRows, rows.data(), T * 4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &pos0,       4);
        std::memcpy(mtp_ctrl_host_.data() + kMOffAcc,  &acc_i32,    4);
        m_.build_rope_tables(std::span<const std::array<int32_t, 3>>(p3.data(), T),
                             reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffCos),
                             reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffSin));
        const DirectRuntime::PdmaH2D xfers[] = {
            {mtp_ctrl_host_.data(),            mtp_ctrl_dev_.address(),            uint32_t(kMOffCos + uint64_t(T) * 32u * 4u)},
            {mtp_ctrl_host_.data() + kMOffSin, mtp_ctrl_dev_.address() + kMOffSin, uint32_t(uint64_t(T) * 32u * 4u)},
        };
        if (h2d_out) {
            for (const auto& x : xfers) h2d_out->push_back(x);
        } else {
            rt_->pdma_h2d_scatter_sync(xfers);
        }

        DirectPlan& pk = get_mtp_kv_only_plan(T, kv_lane);
        pk.patch_addr(0, v_hc_last_.address());
        pk.patch_addr(1, m_.mtp_k_cache_.address());
        pk.patch_addr(2, m_.mtp_v_cache_.address());
        pk.patch_addr(3, m_.mtp_idx_tail_k_[side].address());
        pk.patch_addr(4, m_.mtp_idx_tail_cs_[side].address());
        pk.patch_addr(5, m_.mtp_idx_blk_k_.address());
        pk.patch_addr(6, m_.mtp_idx_tail_k_[1 - side].address());
        pk.patch_addr(7, m_.mtp_idx_tail_cs_[1 - side].address());
        kv_plan_out = &pk;
        side = 1 - side;
    }

    const uint32_t pos_last = pos0 + acc - 1u;
    const int32_t tok_last = next_tokens[acc - 1u];
    const int32_t mp = int32_t(pos_last) + int32_t(m_.mrope_delta_);
    const std::array<int32_t, 3> p1[1] = {{mp, mp, mp}};
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffIds,  &tok_last, 4);
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffRows, &pos_last, 4);
    std::memcpy(mtp_t1_ctrl_host_.data() + kMT1OffPos0, &pos_last, 4);
    m_.build_rope_tables(p1, reinterpret_cast<float*>(mtp_t1_ctrl_host_.data() + kMT1OffCos),
                         reinterpret_cast<float*>(mtp_t1_ctrl_host_.data() + kMT1OffSin));
    if (h2d_out) {
        h2d_out->push_back({mtp_t1_ctrl_host_.data(), mtp_t1_ctrl_dev_.address(), uint32_t(kMT1CtrlBytes)});
    } else {
        rt_->pdma_h2d_sync(mtp_t1_ctrl_host_.data(), mtp_t1_ctrl_dev_.address(), kMT1CtrlBytes);
    }

    const uint32_t cur_len = pos_last + 1u;
    const bool use_sparse = (cur_len > c.indexer_budget);
    const uint32_t dense_S   = use_sparse ? 0u : dense_bucket(cur_len);
    const uint32_t sparse_NB = use_sparse ? block_bucket(cur_len / c.indexer_compress) : 0u;
    const int head_mode = topk64 ? 2 : 1;
    const auto& subs = get_mtp_t1_plans(m_.active_slot_, side, dense_S, sparse_NB, head_mode, 0, t1_lane);
    const uint64_t hc_stride = uint64_t(c.hc_hidden()) * 2ull;
    subs[0]->patch_addr(0, v_hc_last_.address() + uint64_t(acc - 1u) * hc_stride);
    t1_plans_out.reserve(subs.size());
    for (const auto& sp : subs) t1_plans_out.push_back(sp.get());
    side_after_out = 1 - side;
    return true;
}

DirectPlan* Qwen4MoeDirect::prepare_mtp_kv_only_wave_plan(uint32_t acc, std::span<const int32_t> next_tokens,
                                                          uint32_t pos0, uint32_t lane, int& side_after_out,
                                                          std::vector<DirectRuntime::PdmaH2D>* h2d_out) {
    if (!mtp_ready_ || acc == 0 || acc > 8u || next_tokens.size() < acc) return nullptr;
    if (sram_w_dirty_) restore_sram_weights();
    if (pos0 + acc > m_.cap_) m_.set_capacity(m_.round_capacity(pos0 + acc));

    uint32_t T = 1u;
    if (acc > 4u && mme_.count("v8_mtp_fc_emb_f8"))      T = 8u;
    else if (acc > 1u && mme_.count("v4_mtp_fc_emb_f8")) T = 4u;
    else if (acc > 1u) return nullptr;

    std::array<int32_t, 8> ids{};
    std::array<int32_t, 8> rows{};
    std::array<std::array<int32_t, 3>, 8> p3{};
    for (uint32_t i = 0; i < T; ++i) {
        ids[i]  = (i < acc) ? next_tokens[i] : next_tokens[0];
        rows[i] = (i < acc) ? int32_t(pos0 + i) : -1;
        const int32_t mp = int32_t(pos0 + std::min(i, acc - 1u)) + int32_t(m_.mrope_delta_);
        p3[i] = {mp, mp, mp};
    }
    const int32_t acc_i32 = int32_t(acc);
    std::memcpy(mtp_ctrl_host_.data() + kMOffIds,  ids.data(),  T * 4);
    std::memcpy(mtp_ctrl_host_.data() + kMOffRows, rows.data(), T * 4);
    std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &pos0,       4);
    std::memcpy(mtp_ctrl_host_.data() + kMOffAcc,  &acc_i32,    4);
    m_.build_rope_tables(std::span<const std::array<int32_t, 3>>(p3.data(), T),
                         reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffCos),
                         reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffSin));
    const DirectRuntime::PdmaH2D xfers[] = {
        {mtp_ctrl_host_.data(),            mtp_ctrl_dev_.address(),            uint32_t(kMOffCos + uint64_t(T) * 32u * 4u)},
        {mtp_ctrl_host_.data() + kMOffSin, mtp_ctrl_dev_.address() + kMOffSin, uint32_t(uint64_t(T) * 32u * 4u)},
    };
    if (h2d_out) {
        for (const auto& x : xfers) h2d_out->push_back(x);
    } else {
        rt_->pdma_h2d_scatter_sync(xfers);
    }

    const int side = m_.mtp_side_;
    DirectPlan& pk = get_mtp_kv_only_plan(T, lane);
    pk.patch_addr(0, v_hc_last_.address());
    pk.patch_addr(1, m_.mtp_k_cache_.address());
    pk.patch_addr(2, m_.mtp_v_cache_.address());
    pk.patch_addr(3, m_.mtp_idx_tail_k_[side].address());
    pk.patch_addr(4, m_.mtp_idx_tail_cs_[side].address());
    pk.patch_addr(5, m_.mtp_idx_blk_k_.address());
    pk.patch_addr(6, m_.mtp_idx_tail_k_[1 - side].address());
    pk.patch_addr(7, m_.mtp_idx_tail_cs_[1 - side].address());
    side_after_out = 1 - side;
    return &pk;
}

void Qwen4MoeDirect::mtp_finish_after_step0(
    uint32_t K, bool topk64, int32_t pred0, const TopK64Part* tk0, uint32_t pos_after_step0,
    MtpDraftOutput& out, const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler) {
    if (!mtp_ready_ || K == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    out.draft_tokens.resize(K);
    out.topk_parts.clear();
    if (topk64) out.topk_parts.resize(K);
    int32_t d = pred0;
    if (topk64 && tk0) {
        out.topk_parts[0] = *tk0;
        if (sampler) d = sampler(0, out.topk_parts[0]);
    }
    out.draft_tokens[0] = d;
    for (uint32_t k = 1; k < K; ++k) {
        d = mtp_step(out.draft_tokens[k - 1], mtp_h_cur_.address(), pos_after_step0 + k - 1u, false, false, nullptr,
                     topk64 ? &out.topk_parts[k] : nullptr);
        if (topk64 && sampler) d = sampler(k, out.topk_parts[k]);
        out.draft_tokens[k] = d;
    }
    out.ingest_ms = 0.0;
    out.draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4MoeDirect::mtp_compact_hc_from_verify(uint32_t acc, std::span<const int32_t> path) {
    if (!mtp_ready_ || acc == 0) return;
    bool need = false;
    for (uint32_t k = 0; k < acc && k < path.size(); ++k)
        if (path[k] != int32_t(k)) need = true;
    if (!need) return;
    // Note: commit_verify already compacted v_hc_last_ in place when c.has_mtp!
}

void Qwen4MoeDirect::mtp_commit_and_draft(
    uint32_t acc, std::span<const int32_t> /*path*/, std::span<const int32_t> next_tokens, uint32_t pos0,
    uint32_t K, bool topk64, MtpDraftOutput& out,
    const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler) {
    if (!mtp_ready_) throw std::logic_error("q4m_mtp: mtp_commit_and_draft called when not ready");
    if (acc == 0 || next_tokens.size() < acc || K == 0)
        throw std::invalid_argument("q4m_mtp: invalid acc/next_tokens/K");

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t hc_stride = uint64_t(m_.cfg_.hc_hidden()) * 2ull;
    // 1. Ingest the first (acc - 1) committed target pairs KV-only (0.04 ms total, 0 MoE/lm_head waste!)
    if (acc > 1) {
        mtp_ingest_kv_only(next_tokens.subspan(0, acc - 1), v_hc_last_.address(), pos0);
    }
    const auto t1 = std::chrono::steady_clock::now();

    // 2. Step 0: commit last accepted target pair (next_tokens[acc-1], v_hc_last_[acc-1]) at pos0 + acc - 1 -> draft_0!
    out.draft_tokens.resize(K);
    out.topk_parts.clear();
    if (topk64) out.topk_parts.resize(K);

    const uint64_t last_hc_addr = v_hc_last_.address() + uint64_t(acc - 1) * hc_stride;
    int32_t d = mtp_step(next_tokens[acc - 1], last_hc_addr, pos0 + acc - 1, true, false, nullptr,
                         topk64 ? &out.topk_parts[0] : nullptr);
    if (topk64 && sampler) d = sampler(0, out.topk_parts[0]);
    out.draft_tokens[0] = d;

    // 3. Steps 1..K-1: recursive speculative MTP steps using mtp_h_cur_ (commit_kv=false -> never corrupts real tail!)
    for (uint32_t k = 1; k < K; ++k) {
        d = mtp_step(out.draft_tokens[k - 1], mtp_h_cur_.address(), pos0 + acc - 1 + k, false, false, nullptr,
                     topk64 ? &out.topk_parts[k] : nullptr);
        if (topk64 && sampler) d = sampler(k, out.topk_parts[k]);
        out.draft_tokens[k] = d;
    }

    const auto t2 = std::chrono::steady_clock::now();
    out.ingest_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.draft_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
}

void Qwen4MoeDirect::mtp_draft_from_last(
    int32_t anchor_tok, uint32_t pos0, uint32_t K, bool topk64, MtpDraftOutput& out,
    const std::function<int32_t(uint32_t step, const TopK64Part& part)>& sampler) {
    if (!mtp_ready_ || K == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    out.draft_tokens.resize(K);
    out.topk_parts.clear();
    if (topk64) out.topk_parts.resize(K);

    // Step 0 commits (anchor_tok, mtp_last_hc_) at pos0 (where pos0 = target.pos - 1) -> draft_0!
    int32_t d = mtp_step(anchor_tok, m_.mtp_last_hc_.address(), pos0, true, false, nullptr,
                         topk64 ? &out.topk_parts[0] : nullptr);
    if (topk64 && sampler) d = sampler(0, out.topk_parts[0]);
    out.draft_tokens[0] = d;

    for (uint32_t k = 1; k < K; ++k) {
        d = mtp_step(out.draft_tokens[k - 1], mtp_h_cur_.address(), pos0 + k, false, false, nullptr,
                     topk64 ? &out.topk_parts[k] : nullptr);
        if (topk64 && sampler) d = sampler(k, out.topk_parts[k]);
        out.draft_tokens[k] = d;
    }
    const auto t1 = std::chrono::steady_clock::now();
    out.ingest_ms = 0.0;
    out.draft_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void Qwen4MoeDirect::mtp_sync_after_commit(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0) {
    if (!mtp_ready_ || acc == 0) return;
    const uint64_t hc_stride = uint64_t(m_.cfg_.hc_hidden()) * 2ull;
    if (acc > 1 && next_tokens.size() >= acc - 1) {
        mtp_ingest_kv_only(next_tokens.subspan(0, acc - 1), v_hc_last_.address(), pos0);
    }
    rt_->copy_sync(v_hc_last_.address() + uint64_t(acc - 1) * hc_stride, m_.mtp_last_hc_.address(), hc_stride);
}

void Qwen4MoeDirect::download_mtp_raw_logits_rescaled(float row_xsc, float* dst) {
    const uint64_t V = m_.cfg_.vocab;
    if (dv_n_) {  // pruned head: tokens outside the draft vocab have probability 0 under the draft
        std::vector<float> raw(dv_n_);
        rt_->pdma_d2h_sync(mtp_logits_dev_.address(), raw.data(), uint64_t(dv_n_) * sizeof(float));
        std::fill(dst, dst + V, -std::numeric_limits<float>::infinity());
        for (uint32_t r = 0; r < dv_n_; ++r) {
            const int32_t id = dv_ids_[r];
            dst[id] = raw[r] * lm_w_scale_host_[size_t(id)] * row_xsc;
        }
        return;
    }
    rt_->pdma_d2h_sync(mtp_logits_dev_.address(), dst, V * sizeof(float));
    for (uint64_t i = 0; i < V; ++i) dst[i] *= lm_w_scale_host_[i] * row_xsc;
}

// =========================================================================
// Batched V=4 Autoregressive Official Native 1L MTP Tree Drafter (Dense + 1M O(1) Sparse!)
// =========================================================================

DirectPlan& Qwen4MoeDirect::get_mtp_v4_gather_plan() {
    const uint32_t cap = m_.cap_;
    if (auto it = mtp_v4_gather_plans_.find(cap); it != mtp_v4_gather_plans_.end()) return *it->second;
    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    const uint32_t D = c.head_dim, KV = c.kv_heads;
    const auto bf = DType::BF16, i32 = DType::I32;
    const uint64_t c_pos0 = mtp_ctrl_dev_.address() + kMOffPos0;
    // Grid {508, KV}: gathers 507 selected committed blocks (0..2027) + prefix tail (2028..2031) into v_.qsa_sel_k/v!
    const DirectTpcTensor tga[] = {
        mtt(s_.qsa_topb, i32, {512}),
        mtt(m_.mtp_k_cache_.address(), bf, {D, cap, KV}),
        mtt(m_.mtp_v_cache_.address(), bf, {D, cap, KV}),
        mtt(v_.qsa_k_new, bf, {D, 4, KV}),
        mtt(v_.qsa_v_new, bf, {D, 4, KV}),
        mtt(c_pos0, i32, {1}),
        mtt(v_.qsa_sel_k, bf, {D, 2048, KV}),
        mtt(v_.qsa_sel_v, bf, {D, 2048, KV}),
    };
    const int tags[] = {-1, 0, 1, -1, -1, -1, -1, -1};
    m_add_tpc(*P, isa_.at("q4e_qsa_gather_kv_v16_tree_bf16_gaudi2"), tga, {},
              {508, KV, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, tags);
    prepare_plan(*P, 3);
    auto& ref = *P;
    mtp_v4_gather_plans_.emplace(cap, std::move(P));
    return ref;
}

DirectPlan& Qwen4MoeDirect::get_mtp_v4_plan(uint32_t dense_S) {
    const uint32_t cap = m_.cap_;
    const auto key = std::make_pair(dense_S, cap);
    if (auto it = mtp_v4_plans_.find(key); it != mtp_v4_plans_.end()) return *it->second;

    auto P = std::make_unique<DirectPlan>(*rt_);
    const auto& c = m_.cfg_;
    constexpr uint32_t V = 4;
    const uint32_t H = c.hidden, HC_H = c.hc_hidden();
    const uint32_t NH = c.heads, KV = c.kv_heads, D = c.head_dim, G = NH / KV;
    const uint32_t ID = c.indexer_dim, INH = c.indexer_heads;
    const uint32_t QKV_W = NH * 2 * D + 2 * KV * D, IDX_W = (INH + 1) * ID, Nq = QKV_W + IDX_W;
    auto W = [&](const std::string& nm) { return weight_addr(nm); };
    const auto bf = DType::BF16, f32 = DType::F32, i32 = DType::I32, f8 = DType::F8;
    const auto seps = msrf(c.eps);
    const uint64_t c_ids  = mtp_ctrl_dev_.address() + kMOffV4Ids;
    const uint64_t c_rows = mtp_ctrl_dev_.address() + kMOffV4Rows;
    const uint64_t c_pos0 = mtp_ctrl_dev_.address() + kMOffV4Pos0;
    const uint64_t c_cos  = mtp_ctrl_dev_.address() + kMOffV4Cos;
    const uint64_t c_sin  = mtp_ctrl_dev_.address() + kMOffV4Sin;
    const uint64_t c_anc  = mtp_ctrl_dev_.address() + kMOffV4Anc;
    const uint64_t qkv_l  = v_qsa_qkv_idx_.address();

    // Disjoint SRAM buffers inside v_ for pre-FC Stage 1..3 (all idle before Stage 4!):
    const uint64_t b_ef8  = v_.ple_v;       // 8 KiB  <= 64 KiB
    const uint64_t b_esc  = v_.inj_raw;     // 1 KiB  <= 4 KiB (consumed in Stage 3, freed before Stage 4 hc_inj!)
    const uint64_t b_hf8  = v_.x_in;        // 32 KiB <= 64 KiB
    const uint64_t b_hsc  = v_.mlp_sh_sc;   // 4 KiB  <= 4 KiB
    const uint64_t b_eraw = v_.y_out;       // 16 KiB <= 64 KiB
    const uint64_t b_hraw = v_.ple_k;       // 64 KiB <= 256 KiB

    int nsob = 0;

    // 1. Pre-FC GemmaRMSNorm(1+w) + indirect parent hid gather via ids[4, 2] -> FP8!
    const int s_pre = nsob++;
    {
        const DirectTpcTensor t[] = {
            mtt(W("embed"), bf, {H, c.vocab}),
            mtt(c_ids, i32, {V, 2}),
            mtt(mtp_h_cur_.address(), bf, {HC_H, 20}),
            mtt(W("mtp.pre_fc_norm_emb"), bf, {H}),
            mtt(W("mtp.pre_fc_norm_hid"), bf, {HC_H}),
            mtt(b_ef8, f8, {H, V}), mtt(b_esc, f32, {64, V}),
            mtt(b_hf8, f8, {H, 4 * V}), mtt(b_hsc, f32, {64, 4 * V}),
        };
        m_add_tpc(*P, isa_.at("q4m_mtp_pre_norm_q8_gaudi2"), t, seps, {V, 1, 1, 1, 1}, 0, V, -1, 0, s_pre);
    }

    // 2. Parallel FP8 MME v4_mtp_fc_emb_f8 + v4_mtp_fc_hid_f8
    const int s_fc = nsob++;
    const auto& t_fe = mme_.at("v4_mtp_fc_emb_f8");
    const auto& t_fh = mme_.at("v4_mtp_fc_hid_f8");
    P->add_mme(t_fe, b_ef8, fp8_q_addr("mtp.fc_emb"), b_eraw, 0, s_pre, V, s_fc);
    P->add_mme(t_fh, b_hf8, fp8_q_addr("mtp.fc_hid"), b_hraw, 0, -1,    0, s_fc);

    // 3. Post-FC add + mtp.L0.ahc.norm + q8 -> v_.h0, v_.hn, v_.xq_f8, v_.xq_sc
    const int s_post = nsob++;
    {
        const DirectTpcTensor t[] = {
            mtt(b_eraw, bf, {H, V}), mtt(b_esc, f32, {64, V}), mtt(fp8_sint_addr("mtp.fc_emb"), f32, {H}),
            mtt(b_hraw, bf, {H, 4 * V}), mtt(b_hsc, f32, {64, 4 * V}), mtt(fp8_sint_addr("mtp.fc_hid"), f32, {H}),
            mtt(W("mtp.L0.ahc.norm"), bf, {HC_H}),
            mtt(v_.h0, bf, {HC_H, V}), mtt(v_.hn, bf, {HC_H, V}),
            mtt(v_.xq_f8, f8, {HC_H, V}), mtt(v_.xq_sc, f32, {64, V}),
        };
        m_add_tpc(*P, isa_.at("q4m_mtp_post_add_norm_q8_gaudi2"), t, seps, {V, 1, 1, 1, 1}, 0, V,
                  s_fc, t_fe.signal_count + t_fh.signal_count, s_post);
    }

    // 4. mtp.L0.ahc read (hc_inj_mt decoupled onto s_om!)
    const int s_om = nsob++;
    const int s_xa = nsob++;
    uint32_t c_ainj = 0;
    const uint32_t c_xa = v_append_hc_read(*P, nsob, V, v_.h0, "mtp.L0.ahc.", s_post, V, s_xa, true, true, true, false, s_om, &c_ainj);

    // 5. QSA QKV + Fused FP8-Rescale+Prep+QPack+KV-Commit + Tree Attention (Dense OR O(1) Sparse S=2048!)
    const int s_qm = nsob++;
    const auto& t_qkv = mme_.at("v4_qsa_qkv_idx_f8");
    P->add_mme(t_qkv, v_.xq_f8, fp8_q_addr("mtp.L0.attn.qkv_idx"), qkv_l, 0, s_xa, c_xa, s_qm);

    const uint64_t q_stride = uint64_t(G * V) * D * 2;
    int s_pv = nsob++;
    uint32_t pv_cnt = 0;
    if (dense_S > 0) {
        const uint32_t S = dense_S;
        const uint64_t kc_addr = m_.mtp_k_cache_.address(), vc_addr = m_.mtp_v_cache_.address();
        const uint64_t kv_stride = uint64_t(cap) * D * 2;
        const uint64_t sc_stride = uint64_t(G * V) * S * 2;
        const int s_kv = nsob++;
        uint32_t kv_wait_cnt = 0;
        if (qsa_prep_f8s_) {
            struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
            const DirectTpcTensor tp[] = {
                mtt(qkv_l, bf, {Nq, V}), mtt(v_.xq_sc, f32, {64, V}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, V}), mtt(c_sin, f32, {32, V}), mtt(c_rows, i32, {V}),
                mtt(v_.attn_gated, bf, {D, G * V, KV}), mtt(v_.qsa_gate, bf, {NH * D, V}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
            };
            const int qp_tags[] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, -1, -1};
            kv_wait_cnt = m_add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, msrf(qp_prm),
                                    {((NH / 2) + 1) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_kv, 0xa, qp_tags);
        } else {
            const int s_qkv = nsob++;
            const DirectTpcTensor t[] = {
                mtt(qkv_l, bf, {Nq, V}), mtt(v_.xq_sc, f32, {64, V}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}), mtt(qkv_l, bf, {Nq, V}),
            };
            const uint32_t c_qkv = m_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {},
                                             {(Nq / 128) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
            const int s_prep = nsob++;
            const DirectTpcTensor tp[] = {
                mtt(qkv_l, bf, {Nq, V}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, V}), mtt(c_sin, f32, {32, V}),
                mtt(v_.qsa_q, bf, {D, NH, V}), mtt(v_.qsa_gate, bf, {NH * D, V}),
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
            };
            m_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {V, 1, 1, 1, 1}, 0, V, s_qkv, c_qkv, s_prep);
            const DirectTpcTensor tkv[] = {
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
                mtt(c_rows, i32, {V}),
                mtt(kc_addr, bf, {D, cap, KV}), mtt(vc_addr, bf, {D, cap, KV}),
            };
            const int kv_tags[] = {-1, -1, -1, 1, 2};
            m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, V, 1, 1, 1}, 1, V, s_prep, V, s_kv, 0xa, kv_tags);
            const DirectTpcTensor tqp[] = {mtt(v_.qsa_q, bf, {D, NH, V}), mtt(v_.attn_gated, bf, {D, G * V, KV})};
            const uint32_t c_qp = m_add_tpc(*P, isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), tqp, {}, {NH * V, 1, 1, 1, 1}, 0, 24, s_prep, V, s_kv);
            kv_wait_cnt = V + c_qp;
        }

        const auto& t_qk = mme_.at("v4_qk_" + std::to_string(S));
        const auto& t_pv = mme_.at("v4_pv_" + std::to_string(S));
        const int s_qk = nsob++;
        P->add_mme(t_qk, v_.attn_gated,            kc_addr,             v_.qsa_sc,             0, s_kv, kv_wait_cnt, s_qk, {-1, 1, -1, -1});
        P->add_mme(t_qk, v_.attn_gated + q_stride, kc_addr + kv_stride, v_.qsa_sc + sc_stride, 0, -1,   0,           s_qk, {-1, 3, -1, -1});

        const int s_sm = nsob++;
        const DirectTpcTensor tsm[] = {
            mtt(v_.qsa_sc, bf, {S, G * V, KV}), mtt(c_pos0, i32, {1}),
            mtt(c_anc, i32, {V}), mtt(v_.qsa_probs, bf, {S, G * V, KV}),
        };
        const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_v16_tree_bf16_gaudi2"), tsm, {},
                                        {NH * V, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
        P->add_mme(t_pv, v_.qsa_probs,             vc_addr,             v_.qsa_pv,            0, s_sm, c_sm, s_pv, {-1, 2, -1, -1});
        P->add_mme(t_pv, v_.qsa_probs + sc_stride, vc_addr + kv_stride, v_.qsa_pv + q_stride, 0, -1,   0,    s_pv, {-1, 4, -1, -1});
        pv_cnt = 2 * t_pv.signal_count;
    } else {
        // O(1) Sparse Tree Attention over S=2048 compact buffer (v_.qsa_sel_k/v pre-gathered from Step 0 top-507!)
        constexpr uint32_t S = 2048u;
        const uint64_t sel_stride = uint64_t(S) * D * 2;
        const uint64_t sc_stride  = uint64_t(G * V) * S * 2;
        const int s_kv = nsob++;
        uint32_t kv_wait_cnt = 0;
        if (qsa_prep_f8s_) {
            struct { float eps; int32_t write_kv_new; } qp_prm{c.eps, 0};
            const DirectTpcTensor tp[] = {
                mtt(qkv_l, bf, {Nq, V}), mtt(v_.xq_sc, f32, {64, V}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, V}), mtt(c_sin, f32, {32, V}), mtt(c_rows, i32, {V}),
                mtt(v_.attn_gated, bf, {D, G * V, KV}), mtt(v_.qsa_gate, bf, {NH * D, V}),
                mtt(v_.qsa_sel_k, bf, {D, S, KV}), mtt(v_.qsa_sel_v, bf, {D, S, KV}),
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
            };
            kv_wait_cnt = m_add_tpc(*P, isa_.at("q4m_qsa_qkv_prep_pack_commit_f8s_bf16_gaudi2"), tp, msrf(qp_prm),
                                    {((NH / 2) + 1) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_kv);
        } else {
            const int s_qkv = nsob++;
            const DirectTpcTensor t[] = {
                mtt(qkv_l, bf, {Nq, V}), mtt(v_.xq_sc, f32, {64, V}),
                mtt(fp8_sint_addr("mtp.L0.attn.qkv_idx"), f32, {Nq}), mtt(qkv_l, bf, {Nq, V}),
            };
            const uint32_t c_qkv = m_add_tpc(*P, isa_.at("q4e_fp8_rescale_bf16_gaudi2"), t, {},
                                             {(Nq / 128) * V, 1, 1, 1, 1}, 0, 24, s_qm, t_qkv.signal_count, s_qkv);
            const int s_prep = nsob++;
            const DirectTpcTensor tp[] = {
                mtt(qkv_l, bf, {Nq, V}),
                mtt(W("mtp.L0.attn.q_norm"), bf, {D}), mtt(W("mtp.L0.attn.k_norm"), bf, {D}),
                mtt(c_cos, f32, {32, V}), mtt(c_sin, f32, {32, V}),
                mtt(v_.qsa_q, bf, {D, NH, V}), mtt(v_.qsa_gate, bf, {NH * D, V}),
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
            };
            m_add_tpc(*P, isa_.at("attn_qkv_prep_bf16_gaudi2"), tp, seps, {V, 1, 1, 1, 1}, 0, V, s_qkv, c_qkv, s_prep);
            const DirectTpcTensor tkv[] = {
                mtt(v_.qsa_k_new, bf, {D, V, KV}), mtt(v_.qsa_v_new, bf, {D, V, KV}),
                mtt(c_rows, i32, {V}),
                mtt(v_.qsa_sel_k, bf, {D, S, KV}), mtt(v_.qsa_sel_v, bf, {D, S, KV}),
            };
            m_add_tpc(*P, isa_.at("q4e_kv_commit_bf16_gaudi2"), tkv, {}, {KV, V, 1, 1, 1}, 1, V, s_prep, V, s_kv);
            const DirectTpcTensor tqp[] = {mtt(v_.qsa_q, bf, {D, NH, V}), mtt(v_.attn_gated, bf, {D, G * V, KV})};
            const uint32_t c_qp = m_add_tpc(*P, isa_.at("q4e_qsa_qpack_v8_bf16_gaudi2"), tqp, {}, {NH * V, 1, 1, 1, 1}, 0, 24, s_prep, V, s_kv);
            kv_wait_cnt = V + c_qp;
        }

        const auto& t_qk = mme_.at("v4_qk_2048");
        const auto& t_pv = mme_.at("v4_pv_2048");
        const int s_qk = nsob++;
        P->add_mme(t_qk, v_.attn_gated,            v_.qsa_sel_k,              v_.qsa_sc,             0, s_kv, kv_wait_cnt, s_qk);
        P->add_mme(t_qk, v_.attn_gated + q_stride, v_.qsa_sel_k + sel_stride, v_.qsa_sc + sc_stride, 0, -1,   0,           s_qk);

        const int s_sm = nsob++;
        const DirectTpcTensor tsm[] = {
            mtt(v_.qsa_sc, bf, {S, G * V, KV}), mtt(c_pos0, i32, {1}),
            mtt(c_anc, i32, {V}), mtt(v_.qsa_probs, bf, {S, G * V, KV}),
        };
        const uint32_t c_sm = m_add_tpc(*P, isa_.at("q4e_qsa_sm_v16_tree_sparse_bf16_gaudi2"), tsm, {},
                                        {NH * V, 1, 1, 1, 1}, 0, 24, s_qk, 2 * t_qk.signal_count, s_sm);
        P->add_mme(t_pv, v_.qsa_probs,             v_.qsa_sel_v,              v_.qsa_pv,            0, s_sm, c_sm, s_pv);
        P->add_mme(t_pv, v_.qsa_probs + sc_stride, v_.qsa_sel_v + sel_stride, v_.qsa_pv + q_stride, 0, -1,   0,    s_pv);
        pv_cnt = 2 * t_pv.signal_count;
    }

    // 6. QSA Gate+Q8 -> v4_out_4096_f8 -> HC Inject + mtp.L0.mhc.norm + q8 -> MoE (patch tag 0 = h_out!)
    const int s_gq = nsob++;
    {
        const DirectTpcTensor tgq[] = {
            mtt(v_.qsa_pv, bf, {D, G * V, KV}), mtt(v_.qsa_gate, bf, {NH * D, V}),
            mtt(v_.xq_f8, f8, {NH * D, V}), mtt(v_.xq_sc, f32, {64, V}),
        };
        m_add_tpc(*P, isa_.at("q4e_qsa_gate_v8_q8_bf16_gaudi2"), tgq, {}, {V, 1, 1, 1, 1}, 0, V, s_pv, pv_cnt, s_gq);
    }
    const auto& t_out = mme_.at("v4_out_4096_f8");
    P->add_mme(t_out, v_.xq_f8, fp8_q_addr("mtp.L0.attn.o"), v_.y_out, 0, s_gq, V, s_om);

    const int s_hmid = nsob++;
    {
        const DirectTpcTensor thm[] = {
            mtt(v_.h0, bf, {HC_H, V}), mtt(v_.y_out, bf, {H, V}),
            mtt(v_.xq_sc, f32, {64, V}), mtt(fp8_sint_addr("mtp.L0.attn.o"), f32, {H}),
            mtt(v_.inj_raw, bf, {128, V}), mtt(W("mtp.L0.mhc.norm"), bf, {HC_H}),
            mtt(v_.h1, bf, {HC_H, V}), mtt(v_.hn, bf, {HC_H, V}),
            mtt(v_.xq_f8, f8, {HC_H, V}), mtt(v_.xq_sc, f32, {64, V}),
        };
        m_add_tpc(*P, isa_.at("q4e_hc_inject_norm_f8s_q8_bf16_gaudi2"), thm, seps,
                  {V, 1, 1, 1, 1}, 0, V, s_om, t_out.signal_count + c_ainj, s_hmid);
    }

    const int s_moe = nsob++;
    const uint32_t c_moe = v_append_moe(*P, nsob, V, V, "mtp.L0.", v_.h1, mtp_h_cur_.address(), s_hmid, V, s_moe,
                                        "mtp.final_hc.norm", 0, -1, false, /*h_out_tag=*/0);

    // 7. mtp.final_hc read -> v4_lmhead_f8 -> q4e_topk64_part_f8s (4 rows tightly packed -> 27,648 B!)
    const int s_fx = nsob++;
    const uint32_t c_fx = v_append_hc_read(*P, nsob, V, mtp_h_cur_.address(), "mtp.final_hc.", s_moe, c_moe, s_fx, false, true, true, false);
    const int s_lm = nsob++;
    const auto& t_lm = dv_head_mme(4);
    P->add_mme(t_lm, v_.xq_f8, dv_head_q(), v_logits_dev_.address(), 0, s_fx, c_fx, s_lm);
    {
        const uint64_t pv_off = 0;
        const uint64_t pi_off = 256ull * 3ull * uint64_t(V) * 4ull;
        const uint64_t pm_off = pi_off + 256ull * 3ull * uint64_t(V) * 4ull;
        const DirectTpcTensor t[] = {
            mtt(v_logits_dev_.address(), f32, {dv_head_n(), V}),
            mtt(dv_head_s(), f32, {dv_head_n()}),
            mtt(v_.xq_sc, f32, {64, V}),
            mtt(v_topk_dev_.address() + pv_off, f32, {256, 3, V}),
            mtt(v_topk_dev_.address() + pi_off, i32, {256, 3, V}),
            mtt(v_topk_dev_.address() + pm_off, f32, {64, 3, V}),
        };
        m_add_tpc(*P, isa_.at("q4e_topk64_part_f8s_gaudi2"), t, {}, {3 * V, 1, 1, 1, 1}, 0, 24, s_lm, t_lm.signal_count, -1);
    }

    prepare_plan(*P, 3);
    auto& ref = *P;
    mtp_v4_plans_.emplace(key, std::move(P));
    return ref;
}

void Qwen4MoeDirect::mtp_step_v4(const int32_t ids[4], const int32_t hidx[4], const int32_t anc_mask[4],
                                 uint32_t p0, uint32_t slot_base, uint32_t depth_pos, uint32_t out_h_row,
                                 bool is_sparse, uint32_t dense_S, TopK64Part out_tk[4]) {
    const auto& c = m_.cfg_;
    int32_t ids_hidx[8] = {ids[0], ids[1], ids[2], ids[3], hidx[0], hidx[1], hidx[2], hidx[3]};
    int32_t rows[4];
    const uint32_t row_base = (is_sparse ? 2032u : p0) + slot_base;
    for (uint32_t i = 0; i < 4; ++i) rows[i] = int32_t(row_base + i);
    const int32_t mp = int32_t(depth_pos) + int32_t(m_.mrope_delta_);
    const std::array<int32_t, 3> p4[4] = {{mp, mp, mp}, {mp, mp, mp}, {mp, mp, mp}, {mp, mp, mp}};

    std::memcpy(mtp_ctrl_host_.data() + kMOffV4Ids,  ids_hidx, 32);
    std::memcpy(mtp_ctrl_host_.data() + kMOffV4Rows, rows,     16);
    std::memcpy(mtp_ctrl_host_.data() + kMOffV4Pos0, &p0,       4);
    std::memcpy(mtp_ctrl_host_.data() + kMOffV4Anc,  anc_mask, 16);
    m_.build_rope_tables(p4, reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffV4Cos),
                         reinterpret_cast<float*>(mtp_ctrl_host_.data() + kMOffV4Sin));

    DirectPlan& P = get_mtp_v4_plan(is_sparse ? 0u : dense_S);
    P.patch_addr(0, mtp_h_cur_.address() + uint64_t(out_h_row) * uint64_t(c.hc_hidden()) * 2ull);
    if (!is_sparse) {
        const uint64_t kv_stride = uint64_t(m_.cap_) * c.head_dim * 2ull;
        const uint64_t kc = m_.mtp_k_cache_.address(), vc = m_.mtp_v_cache_.address();
        P.patch_addr(1, kc);
        P.patch_addr(2, vc);
        P.patch_addr(3, kc + kv_stride);
        P.patch_addr(4, vc + kv_stride);
    }
    constexpr uint64_t pv_off = 0;
    constexpr uint64_t pi_off = 256ull * 3ull * 4ull * 4ull;
    constexpr uint64_t pm_off = pi_off + 256ull * 3ull * 4ull * 4ull;
    constexpr uint64_t v4_tk_bytes = 4ull * (256ull + 256ull + 64ull) * 3ull * 4ull;  // 27,648 B
    if (v_topk_host_.size() < v4_tk_bytes) v_topk_host_.resize(v_topk_dev_.size());
    v_topk_cached_V_ = 0;
    DirectPlan* p1[1] = {&P};
    rt_->run_chain_io(p1,
                      mtp_ctrl_host_.data() + kMOffV4Ids, mtp_ctrl_dev_.address() + kMOffV4Ids, kMV4CtrlBytes,
                      v_topk_dev_.address(), v_topk_host_.data(), v4_tk_bytes);
    const auto* pv = reinterpret_cast<const float*>(v_topk_host_.data() + pv_off);
    const auto* pi = reinterpret_cast<const int32_t*>(v_topk_host_.data() + pi_off);
    const auto* pm = reinterpret_cast<const float*>(v_topk_host_.data() + pm_off);
    for (uint32_t r = 0; r < 4; ++r) {
        std::memcpy(out_tk[r].val.data(), pv + size_t(r) * 768, 768 * sizeof(float));
        std::memcpy(out_tk[r].idx.data(), pi + size_t(r) * 768, 768 * sizeof(int32_t));
        const float m0 = pm[(size_t(r) * 3 + 0) * 64 + 0];
        const float m1 = pm[(size_t(r) * 3 + 1) * 64 + 0];
        const float m2 = pm[(size_t(r) * 3 + 2) * 64 + 0];
        out_tk[r].max_bound = std::max(m0, std::max(m1, m2));
        out_tk[r].row_xsc   = pm[(size_t(r) * 3 + 0) * 64 + 1];
        dv_map_topk(out_tk[r]);
    }
}

void Qwen4MoeDirect::mtp_build_tree_after_step0(int32_t anchor_tok, uint32_t p0, const TopK64Part& step0_tk,
                                                float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode,
                                                const float* rand_u_64, int top_k, float top_p) {
    const auto t0 = std::chrono::steady_clock::now();
    out = Qwen4ExpDFlash2::Draft16Output{};
    out.tokens[0] = anchor_tok;
    out.par[0] = -1;
    out.depth[0] = 0;
    out.rank[0] = 0;
    out.root_alt_child = -1;

    if (p0 + 16u > m_.cap_) m_.set_capacity(m_.round_capacity(p0 + 16u));
    const bool is_sparse = (p0 + 16u > m_.cfg_.indexer_budget);
    const uint32_t dense_S = is_sparse ? 0u : dense_bucket(p0 + 16u);

    const bool is_sample = (temp > 1e-6f && rand_u_64 != nullptr);
    const float eff_temp = [&]() {
        if (temp > 1e-6f) return temp;
        const char* e = std::getenv("G2E_Q4M_MTP_TREE_TEMP");
        return (e && *e) ? std::max(0.15f, float(std::atof(e))) : 0.60f;
    }();
    const float inv_t = 1.0f / eff_temp;
    int ru_cursor = 0;
    auto next_u = [&]() -> float {
        if (!rand_u_64) return 0.0f;
        const float u = rand_u_64[ru_cursor & 63];
        ru_cursor++;
        return std::clamp(u, 0.0f, 0.999999f);
    };

    auto extract_dist16 = [&](const TopK64Part& tk, std::array<int32_t, 16>& ids16, std::array<float, 16>& q16) {
        std::array<std::pair<float, int32_t>, 24> cands;
        int nt = 0;
        float cut = -3.4e38f;
        for (int i = 0; i < 768; ++i) {
            const float v = tk.val[size_t(i)];
            if (nt == 24 && v <= cut) continue;
            const int32_t id = tk.idx[size_t(i)];
            int pos = nt;
            if (pos == 24) pos = 23; else ++nt;
            while (pos > 0 && v > cands[size_t(pos - 1)].first) {
                cands[size_t(pos)] = cands[size_t(pos - 1)];
                --pos;
            }
            cands[size_t(pos)] = {v, id};
            if (nt == 24) cut = cands[23].first;
        }
        const int keep_k = (is_sample && top_k > 0 && top_k < 16) ? top_k : 16;
        int n = 0;
        float lg[16]{};
        ids16.fill(nt > 0 ? cands[0].second : 0);
        q16.fill(0.0f);
        for (int i = 0; i < nt && n < keep_k; ++i) {
            const int32_t tid = cands[size_t(i)].second;
            bool dup = false;
            for (int k = 0; k < n; ++k) if (ids16[size_t(k)] == tid) { dup = true; break; }
            if (dup) continue;
            ids16[size_t(n)] = tid;
            lg[n] = cands[size_t(i)].first;
            ++n;
        }
        if (n == 0) { q16[0] = 1.0f; return; }
        const float mx = lg[0];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            q16[size_t(i)] = std::exp((lg[i] - mx) * inv_t);
            sum += q16[size_t(i)];
        }
        if (sum > 0.0f) for (int i = 0; i < n; ++i) q16[size_t(i)] /= sum;
        else q16[0] = 1.0f;
        if (is_sample && top_p < 1.0f && n > 1) {
            float acc = 0.0f;
            int keep = 0;
            for (; keep < n; ++keep) {
                acc += q16[size_t(keep)];
                if (acc >= top_p) { ++keep; break; }
            }
            keep = std::max(1, keep);
            for (int i = keep; i < 16; ++i) q16[size_t(i)] = 0.0f;
            float ren = 0.0f;
            for (int i = 0; i < keep; ++i) ren += q16[size_t(i)];
            if (ren > 0.0f) for (int i = 0; i < keep; ++i) q16[size_t(i)] /= ren;
        }
    };

    auto pick_top4_children = [&](const std::array<int32_t, 16>& ids16, const std::array<float, 16>& q16,
                                  float parent_w, std::array<int32_t, 4>& tok4, std::array<float, 4>& w4) {
        std::array<float, 16> rem = q16;
        float rem_sum = 1.0f;
        float prev_w = 1.0e9f;
        float p0_val = 0.0f;
        for (int r = 0; r < 4; ++r) {
            int idx = 0;
            if (is_sample && rem_sum > 1e-6f) {
                const float u = next_u() * rem_sum;
                float cdf = 0.0f;
                bool found = false;
                for (int k = 0; k < 16; ++k) {
                    if (rem[size_t(k)] <= 0.0f) continue;
                    cdf += rem[size_t(k)];
                    if (cdf >= u) { idx = k; found = true; break; }
                }
                if (!found) {
                    float bv = -1.0f;
                    for (int k = 0; k < 16; ++k) if (rem[size_t(k)] > bv) { bv = rem[size_t(k)]; idx = k; }
                }
            } else {
                float bv = -1.0f;
                for (int k = 0; k < 16; ++k) if (rem[size_t(k)] > bv) { bv = rem[size_t(k)]; idx = k; }
            }
            const float pr = rem[size_t(idx)];
            rem[size_t(idx)] = 0.0f;
            if (r == 0) p0_val = pr;
            const float denom = std::max(rem_sum, 1e-6f);
            rem_sum = std::max(0.0f, rem_sum - pr);
            tok4[size_t(r)] = ids16[size_t(idx)];
            float wr = 0.0f;
            if (pr > 0.0f) {
                if (is_sample) {
                    const float eff_p = (r == 0) ? (0.25f + 0.75f * pr)
                                                 : ((0.75f - 0.75f * p0_val) * (pr / denom));
                    wr = parent_w * eff_p;
                } else {
                    wr = parent_w * pr;
                }
                if (wr >= prev_w * 0.9999f) wr = prev_w * 0.9999f;
                prev_w = wr;
            }
            w4[size_t(r)] = wr;
        }
    };

    struct PoolNode {
        int32_t tok = 0;
        int32_t par = -1;
        uint32_t depth = 0;
        int32_t rank = 0;
        float W = 0.0f;
        int32_t h_row = -1;
        int32_t spec_slot = -1;
        int32_t anc_mask = 0;
        bool has_dist = false;
        std::array<int32_t, 16> cands16{};
        std::array<float, 16> q16{};
    };
    std::vector<PoolNode> pool;
    pool.reserve(80);
    pool.push_back(PoolNode{anchor_tok, -1, 0, 0, 1.0f, 0, -1, 0, false, {}, {}});

    // Depth-1 from Step 0 (4 nodes -> pool[1..4])
    extract_dist16(step0_tk, pool[0].cands16, pool[0].q16);
    pool[0].has_dist = true;
    std::array<int32_t, 4> d1_tok{};
    std::array<float, 4> d1_w{};
    pick_top4_children(pool[0].cands16, pool[0].q16, 1.0f, d1_tok, d1_w);

    // Hybrid Dynamic MTP Smart-3/4 (mode == -2):
    // - Low-confidence depth-1 (q1 < low_thr): ZERO extra MTP calls (0.00 ms draft!) -> tv=3 root-branch {anchor, d1[0], d1[1]}
    //   (8.00 ms/rd!) or tv=4 {anchor, d1[0], d1[1], d1[2]} (8.49 ms/rd) when d1[2] pays for +0.49 ms!
    // - High-confidence depth-1 (q1 >= gate1): adaptive depth-2..3 chain via ~0.27ms mtp_step + sibling pool,
    //   selecting tv in {3, 4} (or V=6 if G2E_Q4M_MTP_V6=1) maximizing E(tv)/T(tv)!
    // - Medium-confidence depth-1: 1x batched mtp_v4 (~0.29ms, 21 nodes) -> dynamic tv in {3, 4} maximizing E(tv)/T(tv)!
    const bool allow_tv3 = (std::getenv("G2E_Q4M_MTP_TV3") && std::string(std::getenv("G2E_Q4M_MTP_TV3")) == "1");
    const uint32_t max_tv_cap = []() -> uint32_t {
        const char* e = std::getenv("G2E_Q4M_MTP_MAX_TV");
        return (e && *e) ? uint32_t(std::max(2, std::atoi(e))) : 16u;
    }();
    const bool allow_v6 = verify_ready(6) && max_tv_cap >= 6u &&
                          (std::getenv("G2E_Q4M_MTP_V6") && std::string(std::getenv("G2E_Q4M_MTP_V6")) == "1");
    const bool allow_v8 = verify_ready(8) && max_tv_cap >= 8u &&
                          (std::getenv("G2E_Q4M_MTP_V8") && std::string(std::getenv("G2E_Q4M_MTP_V8")) == "1");
    const float mtp_cal = []() {
        const char* e = std::getenv("G2E_Q4M_MTP_CAL");
        return (e && *e) ? float(std::atof(e)) : 0.75f;
    }();
    const float d2_dec = []() {
        const char* e = std::getenv("G2E_Q4M_MTP_D2DEC");
        return (e && *e) ? float(std::atof(e)) : 1.0f;
    }();
    const float d3_dec = []() {
        const char* e = std::getenv("G2E_Q4M_MTP_D3DEC");
        return (e && *e) ? float(std::atof(e)) : 1.0f;
    }();
    bool skip_v4 = false;
    float draft_spent_ms = 0.0f;
    if (mode == -2) {
        const float low_thr = []() {
            const char* e = std::getenv("G2E_Q4M_MTP_LOW_THR");
            return (e && *e) ? float(std::atof(e)) : 0.40f;
        }();
        const float gate1 = []() {
            const char* e = std::getenv("G2E_Q4M_MTP_SMART_G1");
            return (e && *e) ? float(std::atof(e)) : 0.86f;
        }();
        const float gate2 = []() {
            const char* e = std::getenv("G2E_Q4M_MTP_SMART_G2");
            return (e && *e) ? float(std::atof(e)) : 0.72f;
        }();
        const float gate3 = []() {
            const char* e = std::getenv("G2E_Q4M_MTP_SMART_G3");
            return (e && *e) ? float(std::atof(e)) : 0.72f;
        }();
        if (allow_tv3 && pool[0].q16[0] < low_thr) {
            // Ultra-fast 0.00 ms draft! Root-branch directly from overlapped Step-0 top-k!
            skip_v4 = true;
            for (int r = 0; r < 4; ++r) {
                if (d1_w[size_t(r)] <= 0.0f) break;
                pool.push_back(PoolNode{d1_tok[size_t(r)], 0, 1u, r, d1_w[size_t(r)], -1, -1, 0, false, {}, {}});
            }
        } else if (pool[0].q16[0] >= gate1) {
            skip_v4 = true;
            // Add all depth-1 siblings from Step 0 (root's dist is already on pool[0])
            for (int r = 0; r < 4; ++r) {
                if (d1_w[size_t(r)] <= 0.0f) break;
                pool.push_back(PoolNode{d1_tok[size_t(r)], 0, 1u, r, d1_w[size_t(r)], -1, -1, 0, false, {}, {}});
            }
            int cur_idx = 1;  // pool[1] == d1_tok[0]
            const int max_steps = allow_v6 ? 4 : 2;  // up to depth 3 (V=4) or depth 5 (V=6)
            for (int st = 0; st < max_steps; ++st) {
                TopK64Part tk_st;
                mtp_step(pool[size_t(cur_idx)].tok, mtp_h_cur_.address(), p0 + uint32_t(st), false, false, nullptr, &tk_st);
                draft_spent_ms += 0.27f;
                extract_dist16(tk_st, pool[size_t(cur_idx)].cands16, pool[size_t(cur_idx)].q16);
                pool[size_t(cur_idx)].has_dist = true;
                std::array<int32_t, 4> ct{};
                std::array<float, 4> cw{};
                const uint32_t next_d = pool[size_t(cur_idx)].depth + 1u;
                const float d_dec = (next_d == 2u) ? d2_dec : d3_dec;
                pick_top4_children(pool[size_t(cur_idx)].cands16, pool[size_t(cur_idx)].q16,
                                   pool[size_t(cur_idx)].W * d_dec, ct, cw);
                int next_primary = -1;
                for (int r = 0; r < 4; ++r) {
                    if (cw[size_t(r)] <= 0.0f) break;
                    const int idx = int(pool.size());
                    pool.push_back(PoolNode{ct[size_t(r)], cur_idx, next_d, r, cw[size_t(r)], -1, -1, 0, false, {}, {}});
                    if (r == 0) next_primary = idx;
                }
                const float next_gate = (st == 0) ? gate2 : gate3;
                if (next_primary < 0 || pool[size_t(cur_idx)].q16[0] < next_gate) break;
                cur_idx = next_primary;
            }
        }
    }

    if (!skip_v4) {
    if (is_sparse) {
        if (p0 <= m_.cfg_.indexer_budget) {
            std::array<int32_t, 512> blks{};
            const int32_t nb_tot = int32_t(p0 >> 2);
            const int32_t b0 = std::max(0, nb_tot - 507);
            for (int i = 0; i < 512; ++i) blks[size_t(i)] = (i < 507 && b0 + i < nb_tot) ? (b0 + i) : -1;
            rt_->pdma_h2d_sync(blks.data(), s_.qsa_topb, 512 * sizeof(int32_t));
        }
        std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &p0, 4);
        rt_->pdma_h2d_sync(mtp_ctrl_host_.data() + kMOffPos0, mtp_ctrl_dev_.address() + kMOffPos0, 4);
        DirectPlan& pg = get_mtp_v4_gather_plan();
        pg.patch_addr(0, m_.mtp_k_cache_.address());
        pg.patch_addr(1, m_.mtp_v_cache_.address());
        pg.run();
    }
    int32_t s1_ids[4], s1_hidx[4] = {0, 0, 0, 0}, s1_anc[4] = {1, 2, 4, 8};
    for (int i = 0; i < 4; ++i) {
        s1_ids[i] = d1_tok[size_t(i)];
        pool.push_back(PoolNode{d1_tok[size_t(i)], 0, 1, i, d1_w[size_t(i)], 1 + i, i, 1 << i, false, {}, {}});
    }

    // Step 1 (Batched V=4): expand depth-1 nodes [1..4] -> 16 depth-2 candidates!
    TopK64Part tk1[4];
    mtp_step_v4(s1_ids, s1_hidx, s1_anc, p0, 0u, p0, 1u, is_sparse, dense_S, tk1);
    draft_spent_ms += 0.32f;

    auto expand_level = [&](const std::array<int32_t, 4>& par_pool_idx, const TopK64Part tk[4],
                            uint32_t next_depth, std::vector<int32_t>& next_top4) {
        std::vector<PoolNode> cands;
        cands.reserve(16);
        const float d_dec = (next_depth == 2u) ? d2_dec : d3_dec;
        for (int i = 0; i < 4; ++i) {
            const int32_t pidx = par_pool_idx[size_t(i)];
            extract_dist16(tk[i], pool[size_t(pidx)].cands16, pool[size_t(pidx)].q16);
            pool[size_t(pidx)].has_dist = true;
            std::array<int32_t, 4> ct{};
            std::array<float, 4> cw{};
            pick_top4_children(pool[size_t(pidx)].cands16, pool[size_t(pidx)].q16, pool[size_t(pidx)].W * d_dec, ct, cw);
            for (int r = 0; r < 4; ++r) {
                if (cw[size_t(r)] <= 0.0f) continue;
                cands.push_back(PoolNode{ct[size_t(r)], pidx, next_depth, r, cw[size_t(r)], -1, -1, 0, false, {}, {}});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const PoolNode& a, const PoolNode& b) { return a.W > b.W; });
        next_top4.clear();
        for (size_t i = 0; i < cands.size(); ++i) {
            const int32_t idx = int32_t(pool.size());
            pool.push_back(cands[i]);
            if (next_top4.size() < 4) next_top4.push_back(idx);
        }
    };

    std::vector<int32_t> d2_top4;
    expand_level({1, 2, 3, 4}, tk1, 2u, d2_top4);

    // Step 2 (Batched V=4): expand top-4 depth-2 nodes -> 16 depth-3 candidates!
    // Always runs for mode >= 0; conditionally runs for Smart-4/6/8 (mode == -2) when d2_top4[0].W >= d2_gate!
    const float d2_gate = []() {
        const char* e = std::getenv("G2E_Q4M_MTP_D2_GATE");
        return (e && *e) ? float(std::atof(e)) : 9.0f;
    }();
    const bool do_step2 = (d2_top4.size() == 4) &&
                          ((mode >= 0) || (mode == -2 && pool[size_t(d2_top4[0])].W >= d2_gate));
    if (do_step2) {
        int32_t s2_ids[4], s2_hidx[4], s2_anc[4];
        std::array<int32_t, 4> par_idx{};
        for (int i = 0; i < 4; ++i) {
            auto& nd = pool[size_t(d2_top4[size_t(i)])];
            nd.h_row = 5 + i;
            nd.spec_slot = 4 + i;
            nd.anc_mask = pool[size_t(nd.par)].anc_mask | (1 << nd.spec_slot);
            s2_ids[i] = nd.tok;
            s2_hidx[i] = pool[size_t(nd.par)].h_row;
            s2_anc[i] = nd.anc_mask;
            par_idx[size_t(i)] = d2_top4[size_t(i)];
        }
        TopK64Part tk2[4];
        mtp_step_v4(s2_ids, s2_hidx, s2_anc, p0, 4u, p0 + 1u, 5u, is_sparse, dense_S, tk2);
        draft_spent_ms += 0.32f;
        std::vector<int32_t> d3_top4;
        expand_level(par_idx, tk2, 3u, d3_top4);

        const float d3_gate = []() {
            const char* e = std::getenv("G2E_Q4M_MTP_D3_GATE");
            return (e && *e) ? float(std::atof(e)) : 0.12f;
        }();
        if (mode >= 2 && d3_top4.size() == 4 && pool[size_t(d3_top4[0])].W >= d3_gate) {
            int32_t s3_ids[4], s3_hidx[4], s3_anc[4];
            std::array<int32_t, 4> par3_idx{};
            for (int i = 0; i < 4; ++i) {
                auto& nd = pool[size_t(d3_top4[size_t(i)])];
                nd.h_row = 9 + i;
                nd.spec_slot = 8 + i;
                nd.anc_mask = pool[size_t(nd.par)].anc_mask | (1 << nd.spec_slot);
                s3_ids[i] = nd.tok;
                s3_hidx[i] = pool[size_t(nd.par)].h_row;
                s3_anc[i] = nd.anc_mask;
                par3_idx[size_t(i)] = d3_top4[size_t(i)];
            }
            TopK64Part tk3[4];
            mtp_step_v4(s3_ids, s3_hidx, s3_anc, p0, 8u, p0 + 2u, 9u, is_sparse, dense_S, tk3);
            std::vector<int32_t> d4_top4;
            expand_level(par3_idx, tk3, 4u, d4_top4);

            const float d4_gate = []() {
                const char* e = std::getenv("G2E_Q4M_MTP_D4_GATE");
                return (e && *e) ? float(std::atof(e)) : 0.25f;
            }();
            if (mode >= 3 && d4_top4.size() == 4 && pool[size_t(d4_top4[0])].W >= d4_gate) {
                int32_t s4_ids[4], s4_hidx[4], s4_anc[4];
                std::array<int32_t, 4> par4_idx{};
                for (int i = 0; i < 4; ++i) {
                    auto& nd = pool[size_t(d4_top4[size_t(i)])];
                    nd.h_row = 13 + i;
                    nd.spec_slot = 12 + i;
                    nd.anc_mask = pool[size_t(nd.par)].anc_mask | (1 << nd.spec_slot);
                    s4_ids[i] = nd.tok;
                    s4_hidx[i] = pool[size_t(nd.par)].h_row;
                    s4_anc[i] = nd.anc_mask;
                    par4_idx[size_t(i)] = d4_top4[size_t(i)];
                }
                TopK64Part tk4[4];
                mtp_step_v4(s4_ids, s4_hidx, s4_anc, p0, 12u, p0 + 3u, 13u, is_sparse, dense_S, tk4);
                std::vector<int32_t> d5_top4;
                expand_level(par4_idx, tk4, 5u, d5_top4);
            }
        }
    }
    }  // !skip_v4

    // Best-first topological tree selection
    const bool t4_dyn_v6 = (mode == -1) && allow_v6 &&
                           (std::getenv("G2E_Q4M_MTP_T4_V6") && std::string(std::getenv("G2E_Q4M_MTP_T4_V6")) == "1");
    const bool smart_dyn = (mode == -2) && (allow_tv3 || allow_v6 || allow_v8);
    const int max_n = smart_dyn ? ((!skip_v4 && allow_v8) ? 8 : (allow_v6 ? 6 : 4))
                                : (t4_dyn_v6 ? 6 : ((mode < 0) ? 4 : ((mode == 0) ? 8 : 16)));
    std::vector<int32_t> pool_to_out(pool.size(), -1);
    std::array<int32_t, 16> out_to_pool{};
    out_to_pool.fill(-1);
    pool_to_out[0] = 0;
    out_to_pool[0] = 0;
    float E3 = 1.0f, E4 = 1.0f, E6 = 1.0f, E8 = 1.0f, E16 = 1.0f;
    int selected = 1;
    while (selected < max_n) {
        int best_p = -1;
        float best_w = -1.0f;
        for (size_t i = 1; i < pool.size(); ++i) {
            if (pool_to_out[i] >= 0) continue;
            if (pool[i].par < 0 || pool_to_out[size_t(pool[i].par)] < 0) continue;
            // For Eq.11 sampling-without-replacement integrity, require earlier sibling rank (rank-1) already selected!
            if (is_sample && pool[i].rank > 0) {
                bool prev_ok = false;
                for (size_t j = 1; j < pool.size(); ++j) {
                    if (pool[j].par == pool[i].par && pool[j].rank == pool[i].rank - 1 && pool_to_out[j] >= 0) {
                        prev_ok = true;
                        break;
                    }
                }
                if (!prev_ok) continue;
            }
            if (pool[i].W > best_w) {
                best_w = pool[i].W;
                best_p = int(i);
            }
        }
        if (best_p < 0) break;
        const int out_i = selected++;
        pool_to_out[size_t(best_p)] = out_i;
        out_to_pool[size_t(out_i)] = best_p;
        out.tokens[size_t(out_i)] = pool[size_t(best_p)].tok;
        out.par[size_t(out_i)]    = pool_to_out[size_t(pool[size_t(best_p)].par)];
        out.depth[size_t(out_i)]  = pool[size_t(best_p)].depth;
        out.rank[size_t(out_i)]   = pool[size_t(best_p)].rank;
        const float cw = best_w * mtp_cal;
        if (out_i < 3) E3 += cw;
        if (out_i < 4) E4 += cw;
        if (out_i < 6) E6 += cw;
        if (out_i < 8) E8 += cw;
        E16 += cw;
    }
    const int real_selected = selected;
    while (selected < max_n) {
        const int out_i = selected++;
        out.tokens[size_t(out_i)] = anchor_tok;
        out.par[size_t(out_i)] = 0;
        out.depth[size_t(out_i)] = 1;
        out.rank[size_t(out_i)] = 100 + out_i;
    }

    uint32_t pick = uint32_t(max_n);
    if (smart_dyn || t4_dyn_v6) {
        const float sp_off = is_sparse ? 1.30f : 0.0f;
        const float T3 = 8.00f + sp_off + draft_spent_ms;
        const float T4 = 8.49f + sp_off + draft_spent_ms;
        const float T6 = 9.52f + sp_off + draft_spent_ms;
        const float T8 = 10.40f + sp_off + draft_spent_ms;
        if (allow_tv3 && mode == -2) {
            pick = 3u;
            float best_rate = E3 / T3;
            if (real_selected > 3) {
                const float r4 = E4 / T4;
                if (r4 > best_rate) { best_rate = r4; pick = 4u; }
            }
            if (allow_v6 && max_n >= 6 && real_selected > 4) {
                const float r6 = E6 / T6;
                if (r6 > best_rate) { best_rate = r6; pick = 6u; }
            }
            if (allow_v8 && max_n >= 8 && real_selected > 6) {
                const float r8 = E8 / T8;
                if (r8 > best_rate) { best_rate = r8; pick = 8u; }
            }
        } else {
            pick = 4u;
            float best_rate = E4 / T4;
            if (allow_v6 && max_n >= 6 && real_selected > 4) {
                const float r6 = E6 / T6;
                if (r6 > best_rate) { best_rate = r6; pick = 6u; }
            }
            if (allow_v8 && max_n >= 8 && real_selected > 6) {
                const float r8 = E8 / T8;
                if (r8 > best_rate) { best_rate = r8; pick = 8u; }
            }
        }
    } else if (mode >= 1) {
        const float ratio_16_8 = [&]() {
            const char* e = std::getenv("G2E_Q4M_MTP_RATIO_16_8");
            if (e && *e) return float(std::atof(e));
            return is_sparse ? 1.15f : 1.18f;
        }();
        if (E16 < ratio_16_8 * E8) pick = 8u;
    }
    if (mode == -2 && pick > max_tv_cap) pick = max_tv_cap;
    if (pick < 4u) {
        for (uint32_t i = pick; i < 4u; ++i) {
            out.tokens[i] = anchor_tok;
            out.par[i] = 0;
            out.depth[i] = 1;
            out.rank[i] = int32_t(100u + i);
        }
    }
    for (uint32_t i = 0; i < pick; ++i) {
        const int32_t pidx = out_to_pool[i];
        if (pidx >= 0 && pool[size_t(pidx)].has_dist) {
            std::memcpy(out.node_cands.data() + size_t(i) * 16, pool[size_t(pidx)].cands16.data(), 16 * sizeof(int32_t));
            std::memcpy(out.node_q.data()     + size_t(i) * 16, pool[size_t(pidx)].q16.data(),     16 * sizeof(float));
        }
    }
    bool any_br = false;
    for (uint32_t i = 1; i < pick; ++i) {
        if (out.par[i] != int32_t(i) - 1) { any_br = true; break; }
    }
    out.count = pick;
    out.is_tree = any_br;
    out.per_node_cands = true;
    out.has_eq11_q = is_sample;
    out.s_max = 0;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4MoeDirect::mtp_commit_and_draft_tree(uint32_t acc, std::span<const int32_t> /*path*/,
                                               std::span<const int32_t> next_tokens, uint32_t pos0,
                                               float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode,
                                               const float* rand_u_64, int top_k, float top_p) {
    if (!mtp_tree_ready()) throw std::logic_error("q4m_mtp: mtp_commit_and_draft_tree called when not ready");
    if (acc == 0 || next_tokens.size() < acc) throw std::invalid_argument("q4m_mtp: invalid acc/next_tokens");
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t hc_stride = uint64_t(m_.cfg_.hc_hidden()) * 2ull;
    if (acc > 1) {
        mtp_ingest_kv_only(next_tokens.subspan(0, acc - 1), v_hc_last_.address(), pos0);
    }
    TopK64Part step0_tk;
    const uint64_t last_hc_addr = v_hc_last_.address() + uint64_t(acc - 1) * hc_stride;
    mtp_step(next_tokens[acc - 1], last_hc_addr, pos0 + acc - 1, true, false, nullptr, &step0_tk);
    mtp_build_tree_after_step0(next_tokens[acc - 1], m_.mtp_pos_, step0_tk, temp, out, mode, rand_u_64, top_k, top_p);
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void Qwen4MoeDirect::mtp_draft_tree_from_last(int32_t anchor_tok, uint32_t pos0,
                                              float temp, Qwen4ExpDFlash2::Draft16Output& out, int mode,
                                              const float* rand_u_64, int top_k, float top_p) {
    if (!mtp_tree_ready()) throw std::logic_error("q4m_mtp: mtp_draft_tree_from_last called when not ready");
    const auto t0 = std::chrono::steady_clock::now();
    TopK64Part step0_tk;
    mtp_step(anchor_tok, m_.mtp_last_hc_.address(), pos0, true, false, nullptr, &step0_tk);
    mtp_build_tree_after_step0(anchor_tok, m_.mtp_pos_, step0_tk, temp, out, mode, rand_u_64, top_k, top_p);
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

float Qwen4MoeDirect::mtp_step0_top1_prob(const TopK64Part& step0_tk, float temp, int top_k, float top_p) {
    const bool is_sample = (temp > 1e-6f);
    const float inv_t = 1.0f / (is_sample ? temp : 0.75f);
    std::array<std::pair<float, int32_t>, 768> cands;
    for (int i = 0; i < 768; ++i) cands[size_t(i)] = {step0_tk.val[size_t(i)], step0_tk.idx[size_t(i)]};
    const int keep_k = (is_sample && top_k > 0 && top_k < 16) ? top_k : 16;
    std::partial_sort(cands.begin(), cands.begin() + 24, cands.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    int n = 0;
    int32_t ids[16]{};
    float lg[16]{};
    for (int i = 0; i < 24 && n < keep_k; ++i) {
        const int32_t tid = cands[size_t(i)].second;
        bool dup = false;
        for (int k = 0; k < n; ++k) if (ids[k] == tid) { dup = true; break; }
        if (dup) continue;
        ids[n] = tid;
        lg[n] = cands[size_t(i)].first;
        ++n;
    }
    if (n <= 0) return 1.0f;
    float q[16]{};
    const float mx = lg[0];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { q[i] = std::exp((lg[i] - mx) * inv_t); sum += q[i]; }
    if (sum > 0.0f) for (int i = 0; i < n; ++i) q[i] /= sum;
    else q[0] = 1.0f;
    if (is_sample && top_p < 1.0f && n > 1) {
        float acc = 0.0f; int keep = 0;
        for (; keep < n; ++keep) { acc += q[keep]; if (acc >= top_p) { ++keep; break; } }
        keep = std::max(1, keep);
        float ren = 0.0f;
        for (int i = 0; i < keep; ++i) ren += q[i];
        if (ren > 0.0f) return q[0] / ren;
    }
    return q[0];
}

void Qwen4MoeDirect::mtp_refine_df2_after_step0(int32_t anchor_tok, uint32_t p0, const TopK64Part& step0_tk,
                                                float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode,
                                                const float* rand_u_64, int top_k, float top_p) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool is_sample = (temp > 1e-6f && rand_u_64 != nullptr && df2_io.has_eq11_q);
    const float eff_temp = (temp > 1e-6f) ? temp : 0.75f;
    const float inv_t = 1.0f / eff_temp;
    int ru_cursor = 0;
    auto next_u = [&]() -> float {
        if (!rand_u_64) return 0.0f;
        const float u = rand_u_64[ru_cursor & 63];
        ru_cursor++;
        return std::clamp(u, 0.0f, 0.999999f);
    };

    auto extract_dist16 = [&](const TopK64Part& tk, std::array<int32_t, 16>& ids16, std::array<float, 16>& q16) {
        std::array<std::pair<float, int32_t>, 24> cands;
        int nt = 0;
        float cut = -3.4e38f;
        for (int i = 0; i < 768; ++i) {
            const float v = tk.val[size_t(i)];
            if (nt == 24 && v <= cut) continue;
            const int32_t id = tk.idx[size_t(i)];
            int pos = nt;
            if (pos == 24) pos = 23; else ++nt;
            while (pos > 0 && v > cands[size_t(pos - 1)].first) {
                cands[size_t(pos)] = cands[size_t(pos - 1)];
                --pos;
            }
            cands[size_t(pos)] = {v, id};
            if (nt == 24) cut = cands[23].first;
        }
        const int keep_k = (is_sample && top_k > 0 && top_k < 16) ? top_k : 16;
        int n = 0;
        float lg[16]{};
        ids16.fill(nt > 0 ? cands[0].second : 0);
        q16.fill(0.0f);
        for (int i = 0; i < nt && n < keep_k; ++i) {
            const int32_t tid = cands[size_t(i)].second;
            bool dup = false;
            for (int k = 0; k < n; ++k) if (ids16[size_t(k)] == tid) { dup = true; break; }
            if (dup) continue;
            ids16[size_t(n)] = tid;
            lg[n] = cands[size_t(i)].first;
            ++n;
        }
        const float mx = lg[0];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) { q16[size_t(i)] = std::exp((lg[i] - mx) * inv_t); sum += q16[size_t(i)]; }
        if (sum > 0.0f) for (int i = 0; i < n; ++i) q16[size_t(i)] /= sum;
        else q16[0] = 1.0f;
        if (is_sample && top_p < 1.0f && n > 1) {
            float acc = 0.0f; int keep = 0;
            for (; keep < n; ++keep) { acc += q16[size_t(keep)]; if (acc >= top_p) { ++keep; break; } }
            keep = std::max(1, keep);
            for (int i = keep; i < 16; ++i) q16[size_t(i)] = 0.0f;
            float ren = 0.0f;
            for (int i = 0; i < keep; ++i) ren += q16[size_t(i)];
            if (ren > 0.0f) for (int i = 0; i < keep; ++i) q16[size_t(i)] /= ren;
        }
    };

    auto draw4 = [&](const std::array<int32_t, 16>& ids16, const std::array<float, 16>& q16,
                     std::array<int32_t, 4>& tok4, std::array<float, 4>& pr4) {
        std::array<float, 16> rem = q16;
        float rem_sum = 1.0f;
        for (int r = 0; r < 4; ++r) {
            int idx = 0;
            if (is_sample && rem_sum > 1e-6f) {
                const float u = next_u() * rem_sum;
                float cdf = 0.0f; bool found = false;
                for (int k = 0; k < 16; ++k) {
                    if (rem[size_t(k)] <= 0.0f) continue;
                    cdf += rem[size_t(k)];
                    if (cdf >= u) { idx = k; found = true; break; }
                }
                if (!found) {
                    float bv = -1.0f;
                    for (int k = 0; k < 16; ++k) if (rem[size_t(k)] > bv) { bv = rem[size_t(k)]; idx = k; }
                }
            } else {
                float bv = -1.0f;
                for (int k = 0; k < 16; ++k) if (rem[size_t(k)] > bv) { bv = rem[size_t(k)]; idx = k; }
            }
            tok4[size_t(r)] = ids16[size_t(idx)];
            pr4[size_t(r)] = rem[size_t(idx)];
            rem_sum = std::max(0.0f, rem_sum - rem[size_t(idx)]);
            rem[size_t(idx)] = 0.0f;
        }
    };

    // Extract MTP depth-1 distribution & top-4 children
    std::array<int32_t, 16> mtp_ids{};
    std::array<float, 16> mtp_q{};
    extract_dist16(step0_tk, mtp_ids, mtp_q);
    std::array<int32_t, 4> m_tok{};
    std::array<float, 4> m_pr{};
    draw4(mtp_ids, mtp_q, m_tok, m_pr);

    // Find DFlash2's primary depth-1 child (rank 0 under root 0)
    const Qwen4ExpDFlash2::Draft16Output df2 = df2_io;
    int df_ch0 = -1;
    for (int i = 1; i < int(df2.count); ++i) {
        if (df2.par[size_t(i)] == 0 && (df_ch0 < 0 || df2.rank[size_t(i)] < df2.rank[size_t(df_ch0)])) df_ch0 = i;
    }
    const int32_t tok_df0 = (df_ch0 >= 0) ? df2.tokens[size_t(df_ch0)] : -1;

    // Hybrid-4/8 Optimal Joint Tree (joint_mode == 3):
    //   - Unified Best-First pool combining MTP root branches + DFlash2 long chain (0x mtp_v4 on agreement!)
    //   - Provably 100% lossless Eq.11 root_alt_child (exact conditional q_df2 with rejected MTP siblings zeroed!)
    //   - Dynamic V=4 vs V=8 selection maximizing E(V) / T(V) (saves -2.1 ms/rd whenever tail weight is low!)
    if (joint_mode == 3) {
        auto compute_w4 = [&](const std::array<float, 4>& pr4, float par_w, std::array<float, 4>& w4) {
            float rem_sum = 1.0f, prev_w = 1.0e9f, p0_v = pr4[0];
            for (int r = 0; r < 4; ++r) {
                const float pr = pr4[size_t(r)];
                const float denom = std::max(rem_sum, 1e-6f);
                rem_sum = std::max(0.0f, rem_sum - pr);
                float wr = 0.0f;
                if (pr > 0.0f) {
                    if (is_sample) {
                        const float eff = (r == 0) ? (0.25f + 0.75f * pr)
                                                   : ((0.75f - 0.75f * p0_v) * (pr / denom));
                        wr = par_w * eff;
                    } else {
                        wr = par_w * pr;
                    }
                    if (wr >= prev_w * 0.9999f) wr = prev_w * 0.9999f;
                    prev_w = wr;
                }
                w4[size_t(r)] = wr;
            }
        };
        auto df2_cond_prob = [&](int df_i) -> float {
            const int p = df2.par[size_t(df_i)];
            if (p < 0) return 0.0f;
            const int32_t tid = df2.tokens[size_t(df_i)];
            const uint32_t sp = df2.depth[size_t(p)];
            if (!df2.per_node_cands && sp >= df2.s_max) return 0.0f;
            const int32_t* cid = df2.per_node_cands ? (df2.node_cands.data() + size_t(p) * 16)
                                                    : (df2.cands.data() + size_t(sp) * 16);
            const float* cq = df2.node_q.data() + size_t(p) * 16;
            for (int k = 0; k < 16; ++k) if (cid[k] == tid) return std::clamp(cq[k], 0.0f, 1.0f);
            return 0.0f;
        };

        struct HNode {
            int32_t tok = 0;
            int32_t par = -1;
            uint32_t depth = 0;
            int32_t rank = 0;
            float W = 0.0f;
            bool is_root_alt = false;
            bool has_dist = false;
            std::array<int32_t, 16> cands16{};
            std::array<float, 16> q16{};
        };
        std::vector<HNode> pool;
        pool.reserve(48);
        HNode root{};
        root.tok = anchor_tok; root.par = -1; root.depth = 0; root.rank = 0; root.W = 1.0f;
        root.has_dist = true; root.cands16 = mtp_ids; root.q16 = mtp_q;
        pool.push_back(root);

        const float df_cal = []() {
            const char* e = std::getenv("G2E_Q4M_HYB_DFCAL");
            return (e && *e) ? float(std::atof(e)) : 0.95f;
        }();
        const float g_boost = []() {
            const char* e = std::getenv("G2E_Q4M_HYB_GBOOST");
            return (e && *e) ? float(std::atof(e)) : 0.75f;
        }();
        auto attach_df2_desc = [&](int df_src, int pool_dst) {
            std::array<int, 16> mp{};
            mp.fill(-1);
            mp[size_t(df_src)] = pool_dst;
            if (!pool[size_t(pool_dst)].has_dist) {
                const uint32_t s0 = df2.depth[size_t(df_src)];
                if (df2.per_node_cands || s0 < df2.s_max) {
                    const int32_t* cid = df2.per_node_cands ? (df2.node_cands.data() + size_t(df_src) * 16)
                                                            : (df2.cands.data() + size_t(s0) * 16);
                    std::memcpy(pool[size_t(pool_dst)].cands16.data(), cid, 16 * sizeof(int32_t));
                    std::memcpy(pool[size_t(pool_dst)].q16.data(), df2.node_q.data() + size_t(df_src) * 16, 16 * sizeof(float));
                    pool[size_t(pool_dst)].has_dist = true;
                }
            }
            for (int i = df_src + 1; i < int(df2.count); ++i) {
                if (df2.rank[size_t(i)] >= 100) continue;
                const int p = df2.par[size_t(i)];
                if (p < 0 || mp[size_t(p)] < 0) continue;
                const int pidx = mp[size_t(p)];
                const float pr = df2_cond_prob(i);
                const float g_eff = (df2.rank[size_t(i)] == 0) ? std::min(1.0f, pr + g_boost * pr * pr * (1.0f - pr)) : pr;
                const float eff = is_sample ? ((df2.rank[size_t(i)] == 0) ? (0.25f + 0.75f * pr) : pr) : g_eff;
                HNode nd{};
                nd.tok = df2.tokens[size_t(i)];
                nd.par = pidx;
                nd.depth = pool[size_t(pidx)].depth + 1u;
                nd.rank = df2.rank[size_t(i)];
                nd.W = pool[size_t(pidx)].W * eff * df_cal;
                const uint32_t si = df2.depth[size_t(i)];
                if (df2.per_node_cands || si < df2.s_max) {
                    const int32_t* cid = df2.per_node_cands ? (df2.node_cands.data() + size_t(i) * 16)
                                                            : (df2.cands.data() + size_t(si) * 16);
                    std::memcpy(nd.cands16.data(), cid, 16 * sizeof(int32_t));
                    std::memcpy(nd.q16.data(), df2.node_q.data() + size_t(i) * 16, 16 * sizeof(float));
                    nd.has_dist = true;
                }
                mp[size_t(i)] = int(pool.size());
                pool.push_back(nd);
            }
        };

        std::array<float, 4> m_w{};
        compute_w4(m_pr, 1.0f, m_w);
        std::array<int32_t, 16> alt_cands{};
        std::array<float, 16> alt_q{};
        bool have_alt = false;

        if (df_ch0 >= 0 && m_tok[0] == tok_df0) {
            // Fast pass-through when DFlash2 & MTP agree and DFlash2 is confident: preserve full V=8 DFlash2 chain!
            const float df_pass = []() {
                const char* e = std::getenv("G2E_Q4M_HYB_DF_PASS");
                return (e && *e) ? float(std::atof(e)) : 0.60f;
            }();
            if (df_pass <= 1.0f && df2_cond_prob(df_ch0) >= df_pass) {
                df2_io.ms = df2.ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return;
            }
            // Case A: MTP & DFlash2 AGREE on depth-1 -> 0 mtp_v4 calls, full DFlash2 long chain + MTP root backups!
            int m0_idx = -1;
            for (int r = 0; r < 4; ++r) {
                if (m_pr[size_t(r)] <= 0.0f) break;
                HNode nd{};
                nd.tok = m_tok[size_t(r)]; nd.par = 0; nd.depth = 1; nd.rank = r; nd.W = m_w[size_t(r)];
                const int idx = int(pool.size());
                pool.push_back(nd);
                if (r == 0) m0_idx = idx;
            }
            if (m0_idx >= 0) attach_df2_desc(df_ch0, m0_idx);
        } else {
            // Case B: MTP & DFlash2 DISAGREE -> smart-gated 1x mtp_v4 (0.51ms) + exact lossless root_alt_child DFlash2 chain!
            // Skip synchronous mtp_v4 when top-2 MTP mass is low (e.g. high-entropy chat_zh where depth-2 gain < 0.51 ms!)
            // or when DFlash2 already extends m_tok[1] and m_tok[0] mass is below threshold -> 100% lossless!
            const bool no_v4 = (std::getenv("G2E_Q4M_HYB_NO_V4") && std::string(std::getenv("G2E_Q4M_HYB_NO_V4")) == "1");
            const bool df_is_m1_pre = (df_ch0 >= 0 && m_pr[1] > 0.0f && tok_df0 == m_tok[1]);
            const float eff_v4_mass = df_is_m1_pre ? m_w[0] : (m_w[0] + 0.70f * m_w[1]);
            const float v4_thr = []() {
                const char* e = std::getenv("G2E_Q4M_HYB_V4THR");
                return (e && *e) ? float(std::atof(e)) : 0.25f;
            }();
            std::array<std::array<int32_t, 16>, 4> d2_ids{};
            std::array<std::array<float, 16>, 4> d2_q{};
            std::array<std::array<int32_t, 4>, 4> d2_tok{};
            std::array<std::array<float, 4>, 4> d2_pr{};
            std::array<std::array<float, 4>, 4> d2_w{};
            bool has_d2 = false;
            if (!no_v4 && eff_v4_mass >= v4_thr) {
                if (p0 + 16u > m_.cap_) m_.set_capacity(m_.round_capacity(p0 + 16u));
                const bool is_sparse = (p0 + 16u > m_.cfg_.indexer_budget);
                const uint32_t dense_S = is_sparse ? 0u : dense_bucket(p0 + 16u);
                if (is_sparse) {
                    if (p0 <= m_.cfg_.indexer_budget) {
                        std::array<int32_t, 512> blks{};
                        const int32_t nb_tot = int32_t(p0 >> 2);
                        const int32_t b0 = std::max(0, nb_tot - 507);
                        for (int i = 0; i < 512; ++i) blks[size_t(i)] = (i < 507 && b0 + i < nb_tot) ? (b0 + i) : -1;
                        rt_->pdma_h2d_sync(blks.data(), s_.qsa_topb, 512 * sizeof(int32_t));
                    }
                    std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &p0, 4);
                    rt_->pdma_h2d_sync(mtp_ctrl_host_.data() + kMOffPos0, mtp_ctrl_dev_.address() + kMOffPos0, 4);
                    DirectPlan& pg = get_mtp_v4_gather_plan();
                    pg.patch_addr(0, m_.mtp_k_cache_.address());
                    pg.patch_addr(1, m_.mtp_v_cache_.address());
                    pg.run();
                }
                int32_t s1_hidx[4] = {0, 0, 0, 0}, s1_anc[4] = {1, 2, 4, 8};
                TopK64Part tk1[4];
                mtp_step_v4(m_tok.data(), s1_hidx, s1_anc, p0, 0u, p0, 1u, is_sparse, dense_S, tk1);
                for (int i = 0; i < 4; ++i) {
                    extract_dist16(tk1[i], d2_ids[size_t(i)], d2_q[size_t(i)]);
                    draw4(d2_ids[size_t(i)], d2_q[size_t(i)], d2_tok[size_t(i)], d2_pr[size_t(i)]);
                    compute_w4(d2_pr[size_t(i)], m_w[size_t(i)], d2_w[size_t(i)]);
                }
                has_d2 = true;
            }

            auto add_mtp_d1_and_kids = [&](int r, int rank_out) -> int {
                if (m_pr[size_t(r)] <= 0.0f) return -1;
                HNode nd{};
                nd.tok = m_tok[size_t(r)]; nd.par = 0; nd.depth = 1; nd.rank = rank_out; nd.W = m_w[size_t(r)];
                if (has_d2) { nd.has_dist = true; nd.cands16 = d2_ids[size_t(r)]; nd.q16 = d2_q[size_t(r)]; }
                const int pidx = int(pool.size());
                pool.push_back(nd);
                if (has_d2) {
                    for (int k = 0; k < 4; ++k) {
                        if (d2_pr[size_t(r)][size_t(k)] <= 0.0f) break;
                        HNode kn{};
                        kn.tok = d2_tok[size_t(r)][size_t(k)]; kn.par = pidx; kn.depth = 2; kn.rank = k;
                        kn.W = d2_w[size_t(r)][size_t(k)];
                        pool.push_back(kn);
                    }
                }
                return pidx;
            };

            // Always test m_tok[0] (rank 0) and m_tok[1] (rank 1, if alive) BEFORE inspecting tok_df0!
            // This guarantees zero conditional-proposal bias at T>0 (provably exact SpecInfer Eq.11!).
            int n_pre = 0;
            int idx_m0 = add_mtp_d1_and_kids(0, 0);
            if (idx_m0 >= 0) n_pre = 1;
            int idx_m1 = (m_pr[1] > 0.0f) ? add_mtp_d1_and_kids(1, 1) : -1;
            if (idx_m1 >= 0) n_pre = 2;

            const bool df_is_m1 = (df_ch0 >= 0 && idx_m1 >= 0 && tok_df0 == m_tok[1]);
            int next_rank = n_pre;
            if (df_is_m1) {
                // tok_df0 IS m_tok[1]: if m_tok[1] has no MTP d2 (no_v4), attach DFlash2 d2..d6 directly!
                // If has_d2 and m_tok[1]'s top MTP d2 child matches DFlash2's primary d2 child, attach DFlash2 d3..d6!
                if (!has_d2) {
                    attach_df2_desc(df_ch0, idx_m1);
                } else {
                    int df_d2 = -1;
                    for (int i = df_ch0 + 1; i < int(df2.count); ++i) {
                        if (df2.par[size_t(i)] == df_ch0 && (df_d2 < 0 || df2.rank[size_t(i)] < df2.rank[size_t(df_d2)])) df_d2 = i;
                    }
                    if (df_d2 >= 0) {
                        for (size_t pi = size_t(idx_m1 + 1); pi < pool.size(); ++pi) {
                            if (pool[pi].par == idx_m1 && pool[pi].tok == df2.tokens[size_t(df_d2)]) {
                                attach_df2_desc(df_d2, int(pi));
                                break;
                            }
                        }
                    }
                }
            } else if (df_ch0 >= 0) {
                // Exact conditional root_alt_child: copy df2 root proposal and ZERO OUT m_tok[0..n_pre-1]!
                const int32_t* r_cid = df2.per_node_cands ? df2.node_cands.data() : df2.cands.data();
                std::memcpy(alt_cands.data(), r_cid, 16 * sizeof(int32_t));
                std::memcpy(alt_q.data(), df2.node_q.data(), 16 * sizeof(float));
                for (int k = 0; k < 16; ++k) {
                    for (int r = 0; r < n_pre; ++r) {
                        if (alt_cands[size_t(k)] == m_tok[size_t(r)]) alt_q[size_t(k)] = 0.0f;
                    }
                }
                float alt_sum = 0.0f, p_df0_raw = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    if (alt_q[size_t(k)] > 0.0f) {
                        alt_sum += alt_q[size_t(k)];
                        if (alt_cands[size_t(k)] == tok_df0) p_df0_raw = alt_q[size_t(k)];
                    }
                }
                if (alt_sum > 1e-6f && p_df0_raw > 0.0f) {
                    const float p_cond = p_df0_raw / alt_sum;
                    float pre_w = 0.0f;
                    for (int r = 0; r < n_pre; ++r) pre_w += m_w[size_t(r)];
                    const float rem_mass = std::max(0.0f, 1.0f - pre_w);
                    const float eff_a = is_sample ? (0.25f + 0.75f * p_cond) : p_cond;
                    HNode an{};
                    an.tok = tok_df0; an.par = 0; an.depth = 1; an.rank = next_rank++;
                    an.W = rem_mass * eff_a * 0.85f;
                    an.is_root_alt = true;
                    const int aidx = int(pool.size());
                    pool.push_back(an);
                    attach_df2_desc(df_ch0, aidx);
                    have_alt = true;
                }
            }
            for (int r = n_pre; r < 4; ++r) {
                if (m_pr[size_t(r)] <= 0.0f) break;
                if (!is_sample && have_alt && m_tok[size_t(r)] == tok_df0) continue;
                add_mtp_d1_and_kids(r, next_rank++);
            }
        }

        // Best-first topological selection with strict sibling-rank order (100% lossless Eq.11!)
        // Dynamic V in {4, 6, 8[, 16]} maximizing E(V) / T(V) using silicon-calibrated round times!
        const bool is_sparse = (p0 + 16u > m_.cfg_.indexer_budget);
        const bool allow_v6 = verify_ready(6) &&
                              !(std::getenv("G2E_Q4M_HYB_V6") && std::string(std::getenv("G2E_Q4M_HYB_V6")) == "0");
        const bool allow_v16 = verify_ready(16) &&
                               (std::getenv("G2E_Q4M_HYB_V16") && std::string(std::getenv("G2E_Q4M_HYB_V16")) == "1");
        const int max_sel = allow_v16 ? 16 : 8;
        std::vector<int32_t> p2o(pool.size(), -1);
        std::array<int32_t, 16> o2p{};
        o2p.fill(-1);
        p2o[0] = 0; o2p[0] = 0;
        Qwen4ExpDFlash2::Draft16Output out{};
        out.tokens[0] = anchor_tok; out.par[0] = -1; out.depth[0] = 0; out.rank[0] = 0; out.root_alt_child = -1;
        float E4 = 1.0f, E6 = 1.0f, E8 = 1.0f, E16 = 1.0f;
        int sel = 1;
        while (sel < max_sel) {
            int best_p = -1;
            float best_w = -1.0f;
            for (size_t i = 1; i < pool.size(); ++i) {
                if (p2o[i] >= 0) continue;
                if (pool[i].par < 0 || p2o[size_t(pool[i].par)] < 0) continue;
                if (pool[i].rank > 0) {
                    bool prev_ok = false;
                    for (size_t j = 1; j < pool.size(); ++j) {
                        if (pool[j].par == pool[i].par && pool[j].rank == pool[i].rank - 1 && p2o[j] >= 0) {
                            prev_ok = true; break;
                        }
                    }
                    if (!prev_ok) continue;
                }
                if (pool[i].W > best_w) { best_w = pool[i].W; best_p = int(i); }
            }
            if (best_p < 0) break;
            const int oi = sel++;
            p2o[size_t(best_p)] = oi;
            o2p[size_t(oi)] = best_p;
            out.tokens[size_t(oi)] = pool[size_t(best_p)].tok;
            out.par[size_t(oi)]    = p2o[size_t(pool[size_t(best_p)].par)];
            out.depth[size_t(oi)]  = pool[size_t(best_p)].depth;
            out.rank[size_t(oi)]   = pool[size_t(best_p)].rank;
            if (oi < 4) E4 += best_w;
            if (oi < 6) E6 += best_w;
            if (oi < 8) E8 += best_w;
            E16 += best_w;
        }
        // Silicon-calibrated total round times (post-MK + chained PDMA + pruned draft vocab):
        //   Dense:  V=4: 7.94+1.45=9.39 | V=6: 9.00+1.45=10.45 | V=8: 9.85+1.45=11.30 | V=16: 13.06+1.45=14.51
        //   Sparse: +1.30 ms fixed sparse QSA overhead across all V
        const float T4  = is_sparse ? 10.69f :  9.39f;
        const float T6  = is_sparse ? 11.75f : 10.45f;
        const float T8  = is_sparse ? 12.60f : 11.30f;
        const float T16 = is_sparse ? 15.81f : 14.51f;
        uint32_t pick = 4u;
        float best_rate = E4 / T4;
        if (allow_v6 && sel > 4) {
            const float r6 = E6 / T6;
            if (r6 > best_rate) { best_rate = r6; pick = 6u; }
        }
        if (sel > (allow_v6 ? 6 : 4)) {
            const float r8 = E8 / T8;
            if (r8 > best_rate) { best_rate = r8; pick = 8u; }
        }
        if (allow_v16 && sel > 8) {
            const float r16 = E16 / T16;
            if (r16 > best_rate) { best_rate = r16; pick = 16u; }
        }
        if (const char* e = std::getenv("G2E_Q4M_HYB_R84"); e && *e) {
            const float r84 = float(std::atof(e));
            pick = (sel > 4 && E8 >= r84 * E4) ? 8u : 4u;
        }
        const uint32_t used = std::min<uint32_t>(uint32_t(sel), pick);
        for (uint32_t i = 0; i < used; ++i) {
            const int32_t pidx = o2p[i];
            if (pidx >= 0) {
                if (pool[size_t(pidx)].is_root_alt && have_alt) {
                    out.root_alt_child = int32_t(i);
                    out.root_alt_cands = alt_cands;
                    out.root_alt_q     = alt_q;
                }
                if (pool[size_t(pidx)].has_dist) {
                    std::memcpy(out.node_cands.data() + size_t(i) * 16, pool[size_t(pidx)].cands16.data(), 16 * sizeof(int32_t));
                    std::memcpy(out.node_q.data()     + size_t(i) * 16, pool[size_t(pidx)].q16.data(),     16 * sizeof(float));
                }
            }
        }
        for (uint32_t i = used; i < pick; ++i) {
            out.tokens[i] = m_tok[0]; out.par[i] = 0; out.depth[i] = 1; out.rank[i] = int32_t(100u + i);
        }
        bool any_br = false;
        for (uint32_t i = 1; i < pick; ++i) if (out.par[i] != int32_t(i) - 1) { any_br = true; break; }
        out.count = pick;
        out.is_tree = any_br;
        out.per_node_cands = true;
        out.has_eq11_q = is_sample;
        out.s_max = 0;
        out.ms = df2.ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        df2_io = out;
        return;
    }

    // Helper: copy DFlash2 subtree rooted at `df_src` onto `dst_idx` inside `out`, up to `cap_nodes`
    auto copy_df2_subtree = [&](Qwen4ExpDFlash2::Draft16Output& out, int& sz, int cap_nodes, int df_src, int dst_idx) {
        std::array<int, 16> map_df{};
        map_df.fill(-1);
        map_df[size_t(df_src)] = dst_idx;
        // Copy df_src's own proposal dist into dst_idx
        const uint32_t s0 = df2.depth[size_t(df_src)];
        if (s0 < df2.s_max) {
            std::memcpy(out.node_cands.data() + size_t(dst_idx) * 16, df2.cands.data() + size_t(s0) * 16, 16 * sizeof(int32_t));
            std::memcpy(out.node_q.data()     + size_t(dst_idx) * 16, df2.node_q.data() + size_t(df_src) * 16, 16 * sizeof(float));
        }
        for (int i = df_src + 1; i < int(df2.count) && sz < cap_nodes; ++i) {
            const int p = df2.par[size_t(i)];
            if (p < 0 || map_df[size_t(p)] < 0) continue;
            const int ni = sz++;
            map_df[size_t(i)] = ni;
            out.tokens[size_t(ni)] = df2.tokens[size_t(i)];
            out.par[size_t(ni)]    = map_df[size_t(p)];
            out.depth[size_t(ni)]  = df2.depth[size_t(i)];
            out.rank[size_t(ni)]   = df2.rank[size_t(i)];
            const uint32_t si = df2.depth[size_t(i)];
            if (si < df2.s_max) {
                std::memcpy(out.node_cands.data() + size_t(ni) * 16, df2.cands.data() + size_t(si) * 16, 16 * sizeof(int32_t));
                std::memcpy(out.node_q.data()     + size_t(ni) * 16, df2.node_q.data() + size_t(i) * 16, 16 * sizeof(float));
            }
        }
    };

    const uint32_t target_V = (joint_mode == 0) ? 8u : ((df2.count >= 16u || joint_mode == 2) ? 16u : 8u);
    Qwen4ExpDFlash2::Draft16Output out{};
    out.tokens[0] = anchor_tok;
    out.par[0] = -1;
    out.depth[0] = 0;
    out.rank[0] = 0;
    out.root_alt_child = -1;
    std::memcpy(out.node_cands.data(), mtp_ids.data(), 16 * sizeof(int32_t));
    std::memcpy(out.node_q.data(),     mtp_q.data(),   16 * sizeof(float));

    int sz = 1;
    if (df_ch0 >= 0 && m_tok[0] == tok_df0) {
        // Case A: MTP agrees with DFlash2 depth-1! 0 extra mtp_v4 calls -> keep DFlash2 deep subtree + graft MTP backup d1!
        const int n1 = sz++;
        out.tokens[size_t(n1)] = m_tok[0];
        out.par[size_t(n1)] = 0;
        out.depth[size_t(n1)] = 1;
        out.rank[size_t(n1)] = 0;
        const int df_cap = std::max(2, int(target_V) - ((target_V == 8u) ? 2 : 3));
        copy_df2_subtree(out, sz, df_cap, df_ch0, n1);
        for (int r = 1; r < 4 && sz < int(target_V); ++r) {
            if (m_pr[size_t(r)] <= 0.0f) continue;
            const int ni = sz++;
            out.tokens[size_t(ni)] = m_tok[size_t(r)];
            out.par[size_t(ni)] = 0;
            out.depth[size_t(ni)] = 1;
            out.rank[size_t(ni)] = r;
        }
    } else {
        // Case B: MTP disagrees with DFlash2! Run 1x mtp_v4 (0.51 ms) on m_tok[0..3] and merge BOTH subtrees!
        if (p0 + 16u > m_.cap_) m_.set_capacity(m_.round_capacity(p0 + 16u));
        const bool is_sparse = (p0 + 16u > m_.cfg_.indexer_budget);
        const uint32_t dense_S = is_sparse ? 0u : dense_bucket(p0 + 16u);
        if (is_sparse) {
            if (p0 <= m_.cfg_.indexer_budget) {
                std::array<int32_t, 512> blks{};
                const int32_t nb_tot = int32_t(p0 >> 2);
                const int32_t b0 = std::max(0, nb_tot - 507);
                for (int i = 0; i < 512; ++i) blks[size_t(i)] = (i < 507 && b0 + i < nb_tot) ? (b0 + i) : -1;
                rt_->pdma_h2d_sync(blks.data(), s_.qsa_topb, 512 * sizeof(int32_t));
            }
            std::memcpy(mtp_ctrl_host_.data() + kMOffPos0, &p0, 4);
            rt_->pdma_h2d_sync(mtp_ctrl_host_.data() + kMOffPos0, mtp_ctrl_dev_.address() + kMOffPos0, 4);
            DirectPlan& pg = get_mtp_v4_gather_plan();
            pg.patch_addr(0, m_.mtp_k_cache_.address());
            pg.patch_addr(1, m_.mtp_v_cache_.address());
            pg.run();
        }
        int32_t s1_hidx[4] = {0, 0, 0, 0}, s1_anc[4] = {1, 2, 4, 8};
        TopK64Part tk1[4];
        mtp_step_v4(m_tok.data(), s1_hidx, s1_anc, p0, 0u, p0, 1u, is_sparse, dense_S, tk1);

        std::array<std::array<int32_t, 16>, 4> d2_ids{};
        std::array<std::array<float, 16>, 4> d2_q{};
        std::array<std::array<int32_t, 4>, 4> d2_tok{};
        std::array<std::array<float, 4>, 4> d2_pr{};
        for (int i = 0; i < 4; ++i) {
            extract_dist16(tk1[i], d2_ids[size_t(i)], d2_q[size_t(i)]);
            draw4(d2_ids[size_t(i)], d2_q[size_t(i)], d2_tok[size_t(i)], d2_pr[size_t(i)]);
        }

        // Check if tok_df0 appears among m_tok[1..2] (if so, attach DFlash2 subtree directly on that MTP node!)
        int df_in_mtp = -1;
        for (int r = 1; r < 3; ++r) if (m_pr[size_t(r)] > 0.0f && m_tok[size_t(r)] == tok_df0) { df_in_mtp = r; break; }

        // 1. MTP primary branch (rank 0) + its top depth-2 children
        const int n_m0 = sz++;
        out.tokens[size_t(n_m0)] = m_tok[0];
        out.par[size_t(n_m0)] = 0;
        out.depth[size_t(n_m0)] = 1;
        out.rank[size_t(n_m0)] = 0;
        std::memcpy(out.node_cands.data() + size_t(n_m0) * 16, d2_ids[0].data(), 16 * sizeof(int32_t));
        std::memcpy(out.node_q.data()     + size_t(n_m0) * 16, d2_q[0].data(),   16 * sizeof(float));
        const int m0_kids = (target_V == 8u) ? 2 : 3;
        for (int k = 0; k < m0_kids && sz < int(target_V); ++k) {
            if (d2_pr[0][size_t(k)] <= 0.0f) continue;
            const int ni = sz++;
            out.tokens[size_t(ni)] = d2_tok[0][size_t(k)];
            out.par[size_t(ni)] = n_m0;
            out.depth[size_t(ni)] = 2;
            out.rank[size_t(ni)] = k;
        }

        // 2. DFlash2 primary branch (deep chain!) as root_alt_child (rank 1) unless already in m_tok[1..2]
        if (df_ch0 >= 0 && df_in_mtp < 0 && sz < int(target_V)) {
            const int n_df = sz++;
            out.tokens[size_t(n_df)] = tok_df0;
            out.par[size_t(n_df)] = 0;
            out.depth[size_t(n_df)] = 1;
            out.rank[size_t(n_df)] = 1;  // tested right after m_tok[0] with independent root_alt_q = q_df2!
            out.root_alt_child = n_df;
            std::memcpy(out.root_alt_cands.data(), df2.cands.data(), 16 * sizeof(int32_t));
            std::memcpy(out.root_alt_q.data(),     df2.node_q.data(), 16 * sizeof(float));
            const int df_lim = std::min(int(target_V) - ((target_V == 8u) ? 2 : 4), sz + ((target_V == 8u) ? 2 : 5));
            copy_df2_subtree(out, sz, std::max(sz, df_lim), df_ch0, n_df);
        }

        // 3. MTP secondary branches m_tok[1..3] (shift rank by +1 if root_alt_child occupies rank 1!)
        const int r_shift = (out.root_alt_child >= 0) ? 1 : 0;
        for (int r = 1; r < 4 && sz < int(target_V); ++r) {
            if (m_pr[size_t(r)] <= 0.0f) continue;
            if (out.root_alt_child >= 0 && m_tok[size_t(r)] == tok_df0) continue;
            const int n_mr = sz++;
            out.tokens[size_t(n_mr)] = m_tok[size_t(r)];
            out.par[size_t(n_mr)] = 0;
            out.depth[size_t(n_mr)] = 1;
            out.rank[size_t(n_mr)] = r + r_shift;
            if (r == df_in_mtp && df_ch0 >= 0) {
                const int df_lim = std::min(int(target_V) - 1, sz + ((target_V == 8u) ? 2 : 4));
                copy_df2_subtree(out, sz, std::max(sz, df_lim), df_ch0, n_mr);
            } else if (sz < int(target_V) && d2_pr[size_t(r)][0] > 0.0f) {
                std::memcpy(out.node_cands.data() + size_t(n_mr) * 16, d2_ids[size_t(r)].data(), 16 * sizeof(int32_t));
                std::memcpy(out.node_q.data()     + size_t(n_mr) * 16, d2_q[size_t(r)].data(),   16 * sizeof(float));
                const int ni = sz++;
                out.tokens[size_t(ni)] = d2_tok[size_t(r)][0];
                out.par[size_t(ni)] = n_mr;
                out.depth[size_t(ni)] = 2;
                out.rank[size_t(ni)] = 0;
            }
        }
    }

    // Pad any unused slots safely under root with duplicate of m_tok[0] at high rank (never selected before real kids)
    while (sz < int(target_V)) {
        const int ni = sz++;
        out.tokens[size_t(ni)] = m_tok[0];
        out.par[size_t(ni)] = 0;
        out.depth[size_t(ni)] = 1;
        out.rank[size_t(ni)] = 100 + ni;
    }

    bool any_br = false;
    for (uint32_t i = 1; i < target_V; ++i) if (out.par[i] != int32_t(i) - 1) { any_br = true; break; }
    out.count = target_V;
    out.is_tree = any_br;
    out.per_node_cands = true;
    out.has_eq11_q = is_sample;
    out.s_max = 0;
    out.ms = df2.ms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    df2_io = out;
}

void Qwen4MoeDirect::mtp_commit_and_refine_df2(uint32_t acc, std::span<const int32_t> next_tokens, uint32_t pos0,
                                               float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode,
                                               const float* rand_u_64, int top_k, float top_p) {
    if (!mtp_tree_ready() || acc == 0 || next_tokens.size() < acc) return;
    const uint64_t hc_stride = uint64_t(m_.cfg_.hc_hidden()) * 2ull;
    const float conf_gate = []() {
        const char* e = std::getenv("G2E_Q4M_JOINT_CONF_GATE");
        return (e && *e) ? float(std::atof(e)) : 0.65f;
    }();
    float df2_top1 = 0.0f;
    for (int k = 0; k < 16; ++k) df2_top1 = std::max(df2_top1, df2_io.node_q[size_t(k)]);
    const bool force_mtp = (pos0 + acc > 2048u) || (df2_top1 < conf_gate);
    if (!force_mtp) {
        // High-confidence DFlash2 (e.g. math_think / boilerplate): keep MTP KV synced cheaply (0.04 ms) & skip Step 0!
        mtp_ingest_kv_only(next_tokens.subspan(0, acc), v_hc_last_.address(), pos0);
        return;
    }
    if (acc > 1) {
        mtp_ingest_kv_only(next_tokens.subspan(0, acc - 1), v_hc_last_.address(), pos0);
    }
    TopK64Part step0_tk;
    const uint64_t last_hc_addr = v_hc_last_.address() + uint64_t(acc - 1) * hc_stride;
    mtp_step(next_tokens[acc - 1], last_hc_addr, pos0 + acc - 1, true, false, nullptr, &step0_tk);
    mtp_refine_df2_after_step0(next_tokens[acc - 1], m_.mtp_pos_, step0_tk, temp, df2_io, joint_mode, rand_u_64, top_k, top_p);
}

void Qwen4MoeDirect::mtp_refine_df2_from_last(int32_t anchor_tok, uint32_t pos0,
                                              float temp, Qwen4ExpDFlash2::Draft16Output& df2_io, int joint_mode,
                                              const float* rand_u_64, int top_k, float top_p) {
    if (!mtp_tree_ready()) return;
    const float conf_gate = []() {
        const char* e = std::getenv("G2E_Q4M_JOINT_CONF_GATE");
        return (e && *e) ? float(std::atof(e)) : 0.65f;
    }();
    float df2_top1 = 0.0f;
    for (int k = 0; k < 16; ++k) df2_top1 = std::max(df2_top1, df2_io.node_q[size_t(k)]);
    if (pos0 <= 2048u && df2_top1 >= conf_gate) {
        mtp_ingest_kv_only(std::span<const int32_t>(&anchor_tok, 1), m_.mtp_last_hc_.address(), pos0);
        return;
    }
    TopK64Part step0_tk;
    mtp_step(anchor_tok, m_.mtp_last_hc_.address(), pos0, true, false, nullptr, &step0_tk);
    mtp_refine_df2_after_step0(anchor_tok, m_.mtp_pos_, step0_tk, temp, df2_io, joint_mode, rand_u_64, top_k, top_p);
}

void Qwen4MoeDirect::profile_mtp() {
    if (!mtp_ready_) return;
    const uint32_t slot = m_.active_slot_;
    const int side = m_.mtp_side_;
    auto bench = [&](const char* name, DirectPlan& p) {
        p.run();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) p.run();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::fprintf(stderr, "[q4m_mtp_prof] %-22s %7.1f us (%.3f ms)\n", name, us, us * 1e-3);
    };
    auto bench_chain = [&](const char* name, const std::vector<std::unique_ptr<DirectPlan>>& subs) {
        std::vector<DirectPlan*> ch;
        for (const auto& sp : subs) ch.push_back(sp.get());
        rt_->run_chain(ch);
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 10; ++r) rt_->run_chain(ch);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10.0;
        std::fprintf(stderr, "[q4m_mtp_prof] %-22s %7.1f us (%.3f ms)\n", name, us, us * 1e-3);
    };
    const auto& p_am = get_mtp_t1_plans(slot, side, 256, 0, 1, 1);
    p_am[0]->patch_addr(0, m_.mtp_last_hc_.address());
    bench_chain("mtp_t1_S256_argmax", p_am);
    const auto& p_tk = get_mtp_t1_plans(slot, side, 256, 0, 2, 1);
    p_tk[0]->patch_addr(0, m_.mtp_last_hc_.address());
    bench_chain("mtp_t1_S256_topk64", p_tk);
    if (mme_.count("v4_mtp_fc_emb_f8")) {
        DirectPlan& pk4 = get_mtp_kv_only_plan(4);
        pk4.patch_addr(0, v_hc_last_.address());
        pk4.patch_addr(1, m_.mtp_k_cache_.address());
        pk4.patch_addr(2, m_.mtp_v_cache_.address());
        pk4.patch_addr(3, m_.mtp_idx_tail_k_[side].address());
        pk4.patch_addr(4, m_.mtp_idx_tail_cs_[side].address());
        pk4.patch_addr(5, m_.mtp_idx_blk_k_.address());
        pk4.patch_addr(6, mtp_spec_tail_k_[0].address());
        pk4.patch_addr(7, mtp_spec_tail_cs_[0].address());
        bench("mtp_kv_only_T4", pk4);
        if (v_ready_) {
            DirectPlan& pv4 = get_mtp_v4_plan(256);
            const uint64_t kv_stride = uint64_t(m_.cap_) * m_.cfg_.head_dim * 2ull;
            pv4.patch_addr(0, mtp_h_cur_.address() + uint64_t(m_.cfg_.hc_hidden()) * 2ull);
            pv4.patch_addr(1, m_.mtp_k_cache_.address());
            pv4.patch_addr(2, m_.mtp_v_cache_.address());
            pv4.patch_addr(3, m_.mtp_k_cache_.address() + kv_stride);
            pv4.patch_addr(4, m_.mtp_v_cache_.address() + kv_stride);
            bench("mtp_v4_S256_topk64", pv4);
        }
    }
}

}  // namespace g2e
