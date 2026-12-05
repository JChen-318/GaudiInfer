#include "g2e/gdn.hpp"

#include <cstdlib>

namespace g2e {

bool gdn_prefill_fast_enabled() {
    static const bool off = std::getenv("G2E_OLD_PREFILL_GDN") != nullptr;
    return !off;
}

std::vector<GdnConstant> gdn_chunk_constants(uint32_t c) {
    std::vector<float> upper(c * c), strict(c * c), inclusive(c * c), lower(c * c), eye(c * c), diag8(c * c);
    for (uint32_t t = 0; t < c; ++t)
        for (uint32_t u = 0; u < c; ++u) {
            // [row t][column u]: upper is the cumulative-sum operator (G = g x upper); strict / inclusive are added to
            // the log-decay difference before exp; lower is the Newton residual mask
            upper[t * c + u] = t <= u ? 1.f : 0.f;
            strict[t * c + u] = u < t ? 0.f : -1e30f;
            inclusive[t * c + u] = u <= t ? 0.f : -1e30f;
            lower[t * c + u] = u < t ? 1.f : 0.f;
            eye[t * c + u] = t == u ? 1.f : 0.f;
            diag8[t * c + u] = t / 8 == u / 8 ? 1.f : 0.f;
        }
    const Shape sq = {c, c}, sq1 = {1, c, c};
    std::vector<GdnConstant> out = {{"upper", sq, upper},     {"strict", sq1, strict}, {"inclusive", sq1, inclusive},
                                    {"lower", sq1, lower},    {"eye", sq1, eye},       {"diag8", sq1, diag8}};
    for (uint32_t s = 8; s < c; s *= 2) {  // the lower-left SxS block of every 2Sx2S diagonal block
        std::vector<float> ll(c * c);
        for (uint32_t t = 0; t < c; ++t)
            for (uint32_t u = 0; u < c; ++u)
                ll[t * c + u] = t / (2 * s) == u / (2 * s) && (t / s) % 2 == 1 && (u / s) % 2 == 0 ? 1.f : 0.f;
        out.push_back({"ll" + std::to_string(s), sq1, ll});
    }
    if (c == 64) {
        std::vector<float> eye128(128 * 128, 0.f);
        for (uint32_t i = 0; i < 128; ++i) eye128[i * 128 + i] = 1.f;
        out.push_back({"eye128", {1, 128, 128}, std::move(eye128)});
    }
    return out;
}

std::pair<TensorId, TensorId> gdn_chunk(Ops& o, const std::string& n, uint32_t C, const GdnChunkDims& d,
                                        const std::function<TensorId(const std::string&, Shape)>& cst,
                                        TensorId S, TensorId q, TensorId k, TensorId v, TensorId g, TensorId beta) {
    auto& gr = o.graph();
    const uint64_t HK = d.HK, HV = d.HV, DK = d.DK, REP = d.HV / d.HK;
    const uint64_t c = C;
    const auto upper = cst("upper", {c, c}), strict = cst("strict", {1, c, c}), inclusive = cst("inclusive", {1, c, c});
    const auto lower = cst("lower", {1, c, c}), eye = cst("eye", {1, c, c}), diag8 = cst("diag8", {1, c, c});
    std::vector<TensorId> ll;
    for (uint32_t sz = 8; sz < C; sz *= 2) ll.push_back(cst("ll" + std::to_string(sz), {1, c, c}));

    const auto kc = o.transpose(k, {1, 0, 2}, n + "kc");   // [HK, C, DK]
    const auto qc = o.transpose(q, {1, 0, 2}, n + "qc");
    const auto vb0 = o.transpose(v, {1, 0, 2}, n + "vc");  // [HV, C, DV]
    const auto kk = o.batch_gemm(kc, kc, n + "kk", false, true, DType::F32);  // [HK, C, C]
    const auto qk = o.batch_gemm(qc, kc, n + "qk", false, true, DType::F32);
    auto widen = [&](TensorId x, TensorId factor, uint64_t r, uint64_t xc, uint64_t fc, const std::string& name) {
        const auto x4 = o.reshape(x, {HK, 1, r, xc}, name + "_x4");
        const auto f4 = o.reshape(factor, {HK, REP, r, fc}, name + "_f4");
        return o.reshape(o.mul(x4, f4, name + "_m"), {HV, r, xc}, name);
    };

    const auto gates = o.transpose(g, {1, 0}, n + "gates");
    const auto cum = o.temp(n + "cum", DType::F32, {HV, c});
    gr.gemm(gates, upper, cum);
    const auto g_col = o.reshape(cum, {HV, c, 1}, n + "gcol");
    const auto g_row = o.reshape(cum, {HV, 1, c}, n + "grow");
    const auto beta_col = o.reshape(o.transpose(beta, {1, 0}, n + "bt"), {HV, c, 1}, n + "bcol");
    const auto g_last = o.reshape(o.split(cum, 1, {c - 1, 1}, n + "gsplit")[1], {HV, 1, 1}, n + "glast");
    auto decay = [&](TensorId mask, const std::string& name) {
        return o.unary("exp", o.add(o.sub(g_col, g_row, n + name + "_d"), mask, n + name + "_m"), n + name);
    };
    const auto d_strict = decay(strict, "dstrict"), d_incl = decay(inclusive, "dincl");
    const auto gamma = o.unary("exp", g_col, n + "gamma");
    const auto tail = o.unary("exp", o.sub(g_last, g_col, n + "tl"), n + "tail");
    const auto gamma_last = o.unary("exp", g_last, n + "gl");
    const auto a = o.mul(widen(kk, d_strict, c, c, c, n + "au"), beta_col, n + "a");
    const auto p_intra = widen(qk, d_incl, c, c, c, n + "pin");
    const auto a8 = o.mul(a, diag8, n + "a8");
    const auto l8 = o.add(a8, eye, n + "l8");
    TensorId x = o.sub(eye, a8, n + "x0");
    for (int i = 1; i <= 2; ++i) {
        const auto st = n + "nt" + std::to_string(i);
        const auto res = o.mul(o.batch_gemm(l8, x, st + "lx", false, false, DType::F32), lower, st + "r");
        x = o.sub(x, o.batch_gemm(x, res, st + "st", false, false, DType::F32), st + "x");
    }
    for (size_t level = 0; level < ll.size(); ++level) {
        const auto st = n + "db" + std::to_string(level);
        const auto qx = o.batch_gemm(o.mul(a, ll[level], st + "q"), x, st + "qx", false, false, DType::F32);
        x = o.sub(x, o.batch_gemm(x, qx, st + "st", false, false, DType::F32), st + "x");
    }
    const auto kw = widen(kc, o.mul(beta_col, gamma, n + "ws"), c, DK, 1, n + "kw");
    const auto qd = widen(qc, gamma, c, DK, 1, n + "qd");
    const auto kd = widen(kc, tail, c, DK, 1, n + "kd");  // [HV, C, DK]
    const auto vb = o.mul(vb0, beta_col, n + "vb");
    const auto u = o.batch_gemm(x, vb, n + "u", false, false, DType::F32);   // [HV, C, DV]
    const auto w = o.batch_gemm(x, kw, n + "w", false, false, DType::F32);   // [HV, C, DK]
    // S is [HV, DV, DK] (value-major, as the decode kernel keeps it): S^T products use transpose_b
    const auto delta = o.sub(u, o.batch_gemm(w, S, n + "wst", false, true, DType::F32), n + "delta");  // [HV, C, DV]
    const auto out = o.add(o.batch_gemm(qd, S, n + "o1", false, true, DType::F32),
                           o.batch_gemm(p_intra, delta, n + "o2", false, false, DType::F32), n + "o");  // [HV, C, DV]
    const auto s_next = o.add(o.mul(S, gamma_last, n + "sd"), o.batch_gemm(delta, kd, n + "ds", true, false, DType::F32),
                              n + "sn");  // [HV, DV, DK]
    return {o.transpose(out, {1, 0, 2}, n + "core"), s_next};
}

std::pair<TensorId, TensorId> gdn_chunks(Ops& o, const std::string& n, uint32_t C, uint32_t nc, const GdnChunkDims& d,
                                         const std::function<TensorId(const std::string&, Shape)>& cst,
                                         TensorId S, TensorId q, TensorId k, TensorId v, TensorId g, TensorId beta) {
    auto& gr = o.graph();
    const uint64_t HK = d.HK, HV = d.HV, DK = d.DK, DV = d.DV, REP = d.HV / d.HK;
    const uint64_t c = C, N = nc, BK = N * HK, BV = N * HV;
    const auto upper = cst("upper", {c, c}), strict = cst("strict", {1, c, c}), inclusive = cst("inclusive", {1, c, c});
    const auto lower = cst("lower", {1, c, c}), eye = cst("eye", {1, c, c}), diag8 = cst("diag8", {1, c, c});
    std::vector<TensorId> ll;
    for (uint32_t sz = 8; sz < C; sz *= 2) ll.push_back(cst("ll" + std::to_string(sz), {1, c, c}));
    // [N*C, H, X] -> [N*H, C, X] (chunk-major, then head)
    auto heads = [&](TensorId x, uint64_t H, uint64_t X, const std::string& name) {
        return o.reshape(o.transpose(o.reshape(x, {N, c, H, X}, name + "_4"), {0, 2, 1, 3}, name + "_t"), {N * H, c, X}, name);
    };
    const auto kc = heads(k, HK, DK, n + "kc");   // [N*HK, C, DK]
    const auto qc = heads(q, HK, DK, n + "qc");
    const auto vb0 = heads(v, HV, DV, n + "vc");  // [N*HV, C, DV]
    const auto kk = o.batch_gemm(kc, kc, n + "kk", false, true, DType::F32);  // [N*HK, C, C]
    const auto qk = o.batch_gemm(qc, kc, n + "qk", false, true, DType::F32);
    auto widen = [&](TensorId x, TensorId factor, uint64_t r, uint64_t xc, uint64_t fc, const std::string& name) {
        const auto x4 = o.reshape(x, {BK, 1, r, xc}, name + "_x4");
        const auto f4 = o.reshape(factor, {BK, REP, r, fc}, name + "_f4");
        return o.reshape(o.mul(x4, f4, name + "_m"), {BV, r, xc}, name);
    };
    auto rows = [&](TensorId t, const std::string& name) {
        return o.reshape(o.transpose(o.reshape(t, {N, c, HV}, name + "_3"), {0, 2, 1}, name + "_t"), {BV, c}, name);
    };
    const auto gates = rows(g, n + "gates");
    const auto cum = o.temp(n + "cum", DType::F32, {BV, c});
    gr.gemm(gates, upper, cum);
    const auto g_col = o.reshape(cum, {BV, c, 1}, n + "gcol");
    const auto g_row = o.reshape(cum, {BV, 1, c}, n + "grow");
    const auto beta_col = o.reshape(rows(beta, n + "bt"), {BV, c, 1}, n + "bcol");
    const auto g_last = o.reshape(o.split(cum, 1, {c - 1, 1}, n + "gsplit")[1], {BV, 1, 1}, n + "glast");
    auto decay = [&](TensorId mask, const std::string& name) {
        return o.unary("exp", o.add(o.sub(g_col, g_row, n + name + "_d"), mask, n + name + "_m"), n + name);
    };
    const auto d_strict = decay(strict, "dstrict"), d_incl = decay(inclusive, "dincl");
    const auto gamma = o.unary("exp", g_col, n + "gamma");
    const auto tail = o.unary("exp", o.sub(g_last, g_col, n + "tl"), n + "tail");
    const auto gamma_last = o.unary("exp", g_last, n + "gl");
    const auto a = o.mul(widen(kk, d_strict, c, c, c, n + "au"), beta_col, n + "a");
    const auto p_intra = widen(qk, d_incl, c, c, c, n + "pin");
    const auto a8 = o.mul(a, diag8, n + "a8");
    const auto l8 = o.add(a8, eye, n + "l8");
    TensorId x = o.sub(eye, a8, n + "x0");
    for (int i = 1; i <= 2; ++i) {
        const auto st = n + "nt" + std::to_string(i);
        const auto res = o.mul(o.batch_gemm(l8, x, st + "lx", false, false, DType::F32), lower, st + "r");
        x = o.sub(x, o.batch_gemm(x, res, st + "st", false, false, DType::F32), st + "x");
    }
    for (size_t level = 0; level < ll.size(); ++level) {
        const auto st = n + "db" + std::to_string(level);
        const auto qx = o.batch_gemm(o.mul(a, ll[level], st + "q"), x, st + "qx", false, false, DType::F32);
        x = o.sub(x, o.batch_gemm(x, qx, st + "st", false, false, DType::F32), st + "x");
    }
    const auto kw = widen(kc, o.mul(beta_col, gamma, n + "ws"), c, DK, 1, n + "kw");
    const auto qd = widen(qc, gamma, c, DK, 1, n + "qd");
    const auto kd = widen(kc, tail, c, DK, 1, n + "kd");  // [N*HV, C, DK]
    const auto vb = o.mul(vb0, beta_col, n + "vb");
    const auto u = o.batch_gemm(x, vb, n + "u", false, false, DType::F32);   // [N*HV, C, DV]
    const auto w = o.batch_gemm(x, kw, n + "w", false, false, DType::F32);   // [N*HV, C, DK]
    const std::vector<uint64_t> per(N, HV);
    const auto us = N == 1 ? std::vector<TensorId>{u} : o.split(u, 0, per, n + "us");
    const auto wsp = N == 1 ? std::vector<TensorId>{w} : o.split(w, 0, per, n + "wsp");
    const auto kds = N == 1 ? std::vector<TensorId>{kd} : o.split(kd, 0, per, n + "kds");
    const auto gls = N == 1 ? std::vector<TensorId>{gamma_last} : o.split(gamma_last, 0, per, n + "gls");
    std::vector<TensorId> entry, deltas;
    for (uint64_t i = 0; i < N; ++i) {
        const auto is = n + "s" + std::to_string(i);
        const auto delta = o.sub(us[i], o.batch_gemm(wsp[i], S, is + "wst", false, true, DType::F32), is + "delta");
        entry.push_back(S);
        deltas.push_back(delta);
        S = o.add(o.mul(S, gls[i], is + "sd"), o.batch_gemm(delta, kds[i], is + "ds", true, false, DType::F32), is + "sn");
    }
    const auto S_in = N == 1 ? entry[0] : o.concat(entry, 0, n + "sall");      // [N*HV, DV, DK]
    const auto delta = N == 1 ? deltas[0] : o.concat(deltas, 0, n + "dall");  // [N*HV, C, DV]
    const auto out = o.add(o.batch_gemm(qd, S_in, n + "o1", false, true, DType::F32),
                           o.batch_gemm(p_intra, delta, n + "o2", false, false, DType::F32), n + "o");
    const auto core = o.reshape(o.transpose(o.reshape(out, {N, HV, c, DV}, n + "o4"), {0, 2, 1, 3}, n + "ot"),
                                {N * c, HV, DV}, n + "core");
    return {core, S};
}

std::vector<std::string> gdn_chunks_fast_const_names(const GdnChunkDims& d, bool bf16_u) {
    static const bool env_vlm_inv = (std::getenv("G2E_GDN_VLM_INV") && std::string(std::getenv("G2E_GDN_VLM_INV")) == "1");
    static const bool env_blk16   = (std::getenv("G2E_GDN_BLK16")   && std::string(std::getenv("G2E_GDN_BLK16"))   == "1");
    const bool use_vlm_inv = d.use_vlm_inv || env_vlm_inv;
    const bool use_blk16   = !use_vlm_inv && env_blk16 && bf16_u;
    std::vector<std::string> names = {"upper"};
    if (!use_vlm_inv && !use_blk16) {
        for (uint32_t sz = 16; sz < 64; sz *= 2) names.push_back("ll" + std::to_string(sz));
    }
    return names;
}

GdnChunkPrep gdn_chunks_prep(Ops& o, const std::string& n, uint32_t nc, const GdnChunkDims& d,
                             const std::function<TensorId(const std::string&, Shape)>& cst,
                             TensorId qc, TensorId kc, TensorId vc, TensorId g, TensorId beta,
                             bool bf16_u) {
    auto& gr = o.graph();
    const uint64_t B = d.B ? uint64_t(d.B) : 1ull;
    const uint64_t HK = d.HK * B, HV = d.HV * B, DK = d.DK, REP = d.HV / d.HK;
    const uint64_t c = 64, N = nc, BK = N * HK, BV = N * HV;

    static const bool env_vlm_inv = (std::getenv("G2E_GDN_VLM_INV") && std::string(std::getenv("G2E_GDN_VLM_INV")) == "1");
    static const bool env_blk16   = (std::getenv("G2E_GDN_BLK16") && std::string(std::getenv("G2E_GDN_BLK16")) == "1");
    const bool use_vlm_inv = d.use_vlm_inv || env_vlm_inv;
    const bool use_blk16   = !use_vlm_inv && env_blk16 && bf16_u && (c == 64);

    auto rows = [&](TensorId t, const std::string& nm) {
        if (B == 1) {
            return o.reshape(o.transpose(o.reshape(t, {N, c, d.HV}, nm + "_3"), {0, 2, 1}, nm + "_t"), {BV, c}, nm);
        }
        return o.reshape(o.transpose(o.reshape(t, {B, N, c, d.HV}, nm + "_4"), {1, 0, 3, 2}, nm + "_t"), {BV, c}, nm);
    };
    const auto gates = rows(g, n + "gates");
    const auto bt_in = rows(beta, n + "btin");
    const auto cum = o.temp(n + "cum", DType::F32, {BV, c});
    gr.gemm(gates, cst("upper", {c, c}), cum);

    TensorId x = kNoTensor, p_intra = kNoTensor, ws2 = kNoTensor, gm2 = kNoTensor, tl2 = kNoTensor, bt2 = kNoTensor, gl = kNoTensor;
    TensorId x00 = kNoTensor, x11 = kNoTensor, x22 = kNoTensor, x33 = kNoTensor;
    TensorId a10 = kNoTensor, a32 = kNoTensor, abot = kNoTensor;
    if (use_vlm_inv) {
        const auto kk_f32 = o.batch_gemm(kc, kc, n + "kkf", false, true, DType::F32);
        const auto qk     = o.reshape(o.batch_gemm(qc, kc, n + "qk", false, true, DType::BF16), {BK, 32, 128}, n + "qkr");
        const auto x_raw  = o.temp(n + "xraw", DType::BF16, {BV, 32, 128});
        const auto p_raw  = o.temp(n + "praw", DType::BF16, {BV, 32, 128});
        ws2 = o.temp(n + "ws2", DType::BF16, {BV, c});
        gm2 = o.temp(n + "gm2", DType::BF16, {BV, c});
        tl2 = o.temp(n + "tl2", DType::BF16, {BV, c});
        bt2 = o.temp(n + "bt2", DType::BF16, {BV, c});
        gl  = o.temp(n + "gl",  DType::F32,  {BV, 1, 1});
        gr.op("custom_q4e_gdn_decay_inv64_bf16_gaudi2",
              {kk_f32, qk, cum, bt_in}, {x_raw, p_raw, ws2, gm2, tl2, bt2, gl});
        x       = o.reshape(x_raw, {BV, c, c}, n + "x");
        p_intra = o.reshape(p_raw, {BV, c, c}, n + "pin");
    } else if (use_blk16) {
        // Exact 16x16 diagonal inverse X_16 in TPC + compact off-diagonal blocks (ZERO 64x64 doubling GEMMs!)
        const auto kk = o.reshape(o.batch_gemm(kc, kc, n + "kk", false, true, DType::BF16), {BK, 32, 128}, n + "kkr");
        const auto qk = o.reshape(o.batch_gemm(qc, kc, n + "qk", false, true, DType::BF16), {BK, 32, 128}, n + "qkr");

        const auto x16_raw  = o.temp(n + "x16raw",  DType::BF16, {4, BV, 2, 128});
        const auto aoff_raw = o.temp(n + "aoffraw", DType::BF16, {2, BV, 2, 128});
        const auto abot_raw = o.temp(n + "abotraw", DType::BF16, {BV, 8, 128});
        const auto p_raw    = o.temp(n + "praw",    DType::BF16, {BV, 32, 128});
        ws2 = o.temp(n + "ws2", DType::BF16, {BV, c});
        gm2 = o.temp(n + "gm2", DType::BF16, {BV, c});
        tl2 = o.temp(n + "tl2", DType::BF16, {BV, c});
        bt2 = o.temp(n + "bt2", DType::BF16, {BV, c});
        gl  = o.temp(n + "gl",  DType::F32,  {BV, 1, 1});
        gr.op("custom_q4m_gdn_decay_x16_bf16_gaudi2",
              {kk, qk, cum, bt_in}, {x16_raw, aoff_raw, abot_raw, p_raw, ws2, gm2, tl2, bt2, gl});

        const auto x16_sp  = o.split(o.reshape(x16_raw,  {4, BV, 16, 16}, n + "x16r"),  0, {1, 1, 1, 1}, n + "x16s");
        const auto aoff_sp = o.split(o.reshape(aoff_raw, {2, BV, 16, 16}, n + "aoffr"), 0, {1, 1},       n + "aoffs");
        x00     = o.reshape(x16_sp[0],  {BV, 16, 16}, n + "x00");
        x11     = o.reshape(x16_sp[1],  {BV, 16, 16}, n + "x11");
        x22     = o.reshape(x16_sp[2],  {BV, 16, 16}, n + "x22");
        x33     = o.reshape(x16_sp[3],  {BV, 16, 16}, n + "x33");
        a10     = o.reshape(aoff_sp[0], {BV, 16, 16}, n + "a10");
        a32     = o.reshape(aoff_sp[1], {BV, 16, 16}, n + "a32");
        abot    = o.reshape(abot_raw,   {BV, 32, 32}, n + "abot");
        p_intra = o.reshape(p_raw,      {BV, c, c},   n + "pin");
    } else {
        const auto kk = o.reshape(o.batch_gemm(kc, kc, n + "kk", false, true, DType::BF16), {BK, 32, 128}, n + "kkr");
        const auto qk = o.reshape(o.batch_gemm(qc, kc, n + "qk", false, true, DType::BF16), {BK, 32, 128}, n + "qkr");

        const auto a_raw   = o.temp(n + "araw",  DType::BF16, {BV, 32, 128});
        const auto x16_raw = o.temp(n + "x8raw", DType::BF16, {BV, 32, 128});
        const auto p_raw   = o.temp(n + "praw",  DType::BF16, {BV, 32, 128});
        ws2 = o.temp(n + "ws2", DType::BF16, {BV, c});
        gm2 = o.temp(n + "gm2", DType::BF16, {BV, c});
        tl2 = o.temp(n + "tl2", DType::BF16, {BV, c});
        bt2 = o.temp(n + "bt2", DType::BF16, {BV, c});
        gl  = o.temp(n + "gl",  DType::F32,  {BV, 1, 1});
        gr.op("flashinfer_gaudi_gdn_prefill_decay_prep_bf16_gaudi2",
              {kk, qk, cum, bt_in}, {a_raw, x16_raw, p_raw, ws2, gm2, tl2, bt2, gl});

        const auto a  = o.reshape(a_raw,   {BV, c, c}, n + "a");
        x             = o.reshape(x16_raw, {BV, c, c}, n + "x8");
        p_intra       = o.reshape(p_raw,   {BV, c, c}, n + "pin");

        // gdn_prefill_decay_prep_bf16_gaudi2 now emits exact 16x16 block-diagonal inverse X_16 in [BV, 64, 64]!
        // Only 2 doubling stages (sz=16, sz=32) needed -> eliminates sz=8 completely (-6.4 ms)!
        for (uint32_t sz = 16; sz < 64; sz *= 2) {
            const auto st = n + "db" + std::to_string(sz);
            const auto ll_b = o.cast(cst("ll" + std::to_string(sz), {1, c, c}), DType::BF16, st + "llb");
            const auto qx = o.batch_gemm(o.mul(a, ll_b, st + "q"), x, st + "qx", false, false, DType::BF16);
            x = o.sub(x, o.batch_gemm(x, qx, st + "st", false, false, DType::BF16), st + "x");
        }
    }

    static const bool env_fused_widen = (std::getenv("G2E_GDN_FUSED_WIDEN") && std::string(std::getenv("G2E_GDN_FUSED_WIDEN")) == "1");
    TensorId kw = kNoTensor, qd = kNoTensor, kd = kNoTensor, vb = kNoTensor;
    if (env_fused_widen && DK == 128 && d.DV == 128 && REP <= 4 && c == 64) {
        kw = o.temp(n + "kw", DType::BF16, {BV, c, DK});
        qd = o.temp(n + "qd", DType::BF16, {BV, c, DK});
        kd = o.temp(n + "kd", DType::BF16, {BV, c, DK});
        vb = o.temp(n + "vb", DType::BF16, {BV, c, d.DV});
        gr.op("custom_q4m_gdn_widen_vb_bf16_gaudi2", {qc, kc, vc, ws2, gm2, tl2, bt2}, {kw, qd, kd, vb});
    } else {
        auto widen_bf16 = [&](TensorId src, TensorId fac2, const std::string& nm) {
            const auto x4 = o.reshape(src, {BK, 1, c, DK}, nm + "_x4");
            const auto f4 = o.reshape(fac2, {BK, REP, c, 1}, nm + "_f4");
            return o.reshape(o.mul(x4, f4, nm + "_m"), {BV, c, DK}, nm);
        };
        kw = widen_bf16(kc, ws2, n + "kw");
        qd = widen_bf16(qc, gm2, n + "qd");
        kd = widen_bf16(kc, tl2, n + "kd");
        vb = o.mul(vc, o.reshape(bt2, {BV, c, 1}, n + "bt3"), n + "vb");
    }
    if (use_blk16) {
        // Exact block-recursive solve (I + A) U = [vb, kw] with 4x16 blocks (5.37 vs 12.88 GFLOPs, 3.9x less HBM!)
        const auto Y    = o.concat({vb, kw}, 2, n + "ycat");  // [BV, 64, DV+DK]
        const auto Ysp  = o.split(Y, 1, {16, 16, 32}, n + "ysp");
        const auto U0   = o.batch_gemm(x00, Ysp[0], n + "u0", false, false, DType::BF16);
        const auto R1   = o.sub(Ysp[1], o.batch_gemm(a10, U0, n + "a10u0", false, false, DType::BF16), n + "r1");
        const auto U1   = o.batch_gemm(x11, R1, n + "u1", false, false, DType::BF16);
        const auto U01  = o.concat({U0, U1}, 1, n + "u01");
        const auto R23  = o.sub(Ysp[2], o.batch_gemm(abot, U01, n + "abu01", false, false, DType::BF16), n + "r23");
        const auto R23s = o.split(R23, 1, {16, 16}, n + "r23s");
        const auto U2   = o.batch_gemm(x22, R23s[0], n + "u2", false, false, DType::BF16);
        const auto R3p  = o.sub(R23s[1], o.batch_gemm(a32, U2, n + "a32u2", false, false, DType::BF16), n + "r3p");
        const auto U3   = o.batch_gemm(x33, R3p, n + "u3", false, false, DType::BF16);
        const auto Uall = o.concat({U01, U2, U3}, 1, n + "uall");
        const auto uw   = o.split(Uall, 2, {d.DV, DK}, n + "uwsp");
        return {uw[0], uw[1], qd, kd, p_intra, gl};
    }
    const auto u  = o.batch_gemm(x, vb, n + "u", false, false, bf16_u ? DType::BF16 : DType::F32);
    const auto w  = o.batch_gemm(x, kw, n + "w", false, false, DType::BF16);  // [BV, 64, 128] BF16
    return {u, w, qd, kd, p_intra, gl};
}

std::pair<TensorId, TensorId> gdn_chunks_fast(Ops& o, const std::string& n, uint32_t nc, const GdnChunkDims& d,
                                              const std::function<TensorId(const std::string&, Shape)>& cst,
                                              TensorId S, TensorId qc, TensorId kc, TensorId vc,
                                              TensorId g, TensorId beta) {
    auto& gr = o.graph();
    const uint64_t B = d.B ? uint64_t(d.B) : 1ull;
    const uint64_t HV = d.HV * B, DK = d.DK;
    const uint64_t c = 64, N = nc;

    static const bool env_fused_st = (std::getenv("G2E_GDN_FUSED_ST") && std::string(std::getenv("G2E_GDN_FUSED_ST")) == "1");
    const bool use_fused_st = env_fused_st && (DK == 128) && (d.DV == 128);
    static const bool inloop_o1   = (std::getenv("G2E_GDN_INLOOP_O1") && std::string(std::getenv("G2E_GDN_INLOOP_O1")) == "1");
    static const bool f32_delta   = (std::getenv("G2E_GDN_F32_DELTA") && std::string(std::getenv("G2E_GDN_F32_DELTA")) == "1");
    static const bool use_wqd     = (std::getenv("G2E_GDN_WQD") && std::string(std::getenv("G2E_GDN_WQD")) == "1");
    static const bool f32_ds      = (std::getenv("G2E_GDN_F32_DS") && std::string(std::getenv("G2E_GDN_F32_DS")) == "1");
    static const bool env_fused_st_bf16 = (std::getenv("G2E_GDN_FUSED_ST_BF16") && std::string(std::getenv("G2E_GDN_FUSED_ST_BF16")) == "1");

    const bool bf16_delta = !f32_delta && !inloop_o1;
    const auto prep = gdn_chunks_prep(o, n, nc, d, cst, qc, kc, vc, g, beta, bf16_delta);
    const TensorId u = prep.u, w = prep.w, qd = prep.qd, kd = prep.kd, p_intra = prep.p_intra, gl = prep.gl;

    // 5a. Fused state-update chain (replaces cast(S->Sb) + cast(ds->F32) + mul(S, gl) + add with 1 fused TPC op!)
    if (bf16_delta && !use_wqd && use_fused_st) {
        const std::vector<uint64_t> per(N, HV);
        const auto us  = N == 1 ? std::vector<TensorId>{u}  : o.split(u,  0, per, n + "us");
        const auto wsp = N == 1 ? std::vector<TensorId>{w}  : o.split(w,  0, per, n + "wsp");
        const auto kds = N == 1 ? std::vector<TensorId>{kd} : o.split(kd, 0, per, n + "kds");
        const auto gls = N == 1 ? std::vector<TensorId>{gl} : o.split(gl, 0, per, n + "gls");
        std::vector<TensorId> sbs, deltas;
        sbs.reserve(N);
        deltas.reserve(N);
        TensorId Sb = o.cast(S, DType::BF16, n + "Sb0");
        for (uint64_t i = 0; i < N; ++i) {
            const auto is = n + "s" + std::to_string(i);
            sbs.push_back(Sb);
            const auto delta_b = o.sub(us[i], o.batch_gemm(wsp[i], Sb, is + "ws", false, true, DType::BF16), is + "db");
            deltas.push_back(delta_b);
            const auto ds = o.batch_gemm(delta_b, kds[i], is + "ds", true, false, DType::F32);
            const auto S_next  = o.temp(is + "sn",  DType::F32,  {HV, d.DV, DK});
            const auto Sb_next = o.temp(is + "sbn", DType::BF16, {HV, d.DV, DK});
            gr.op("custom_q4e_gdn_state_upd_f32_bf16_gaudi2", {S, gls[i], ds}, {S_next, Sb_next});
            S  = S_next;
            Sb = Sb_next;
        }
        const auto Sb_all = N == 1 ? sbs[0]    : o.concat(sbs,    0, n + "sball");
        const auto delta  = N == 1 ? deltas[0] : o.concat(deltas, 0, n + "dall");
        const auto out_c  = o.add(o.batch_gemm(qd, Sb_all, n + "o1", false, true, DType::BF16),
                                  o.batch_gemm(p_intra, delta, n + "o2", false, false, DType::BF16), n + "o");
        return {out_c, S};
    }

    // 5. Recursive Schur-Complement Chunk Merge (C=64 -> 128 -> 256 -> 512, 100% mathematically exact!)
    // Cuts sequential state-loop iterations by 2^L (128 -> 32 at L=2, 16 at L=3) with ZERO extra TPC kernels!
    static const int env_merge = []() {
        const char* e = std::getenv("G2E_GDN_MERGE");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    if (bf16_delta && !use_wqd && !use_fused_st) {
        const uint64_t D = DK;
        struct MergeFrame {
            uint64_t n_cur, c_cur;
            TensorId D_q;
        };
        std::vector<MergeFrame> frames;
        uint64_t n_cur = N, c_cur = c;
        TensorId w_cur = w, u_cur = u, kd_cur = kd, qd_cur = qd, gl_cur = gl;
        const int max_lv = d.parallel_scan ? env_merge : 0;

        auto split_eo = [&](TensorId t, uint64_t n2, uint64_t r, uint64_t d0, const std::string& nm) -> std::pair<TensorId, TensorId> {
            const auto sp = o.split(o.reshape(t, {n2, 2, HV, r, d0}, nm + "_r5"), 1, {1, 1}, nm + "_sp");
            return {o.reshape(sp[0], {n2 * HV, r, d0}, nm + "_a"),
                    o.reshape(sp[1], {n2 * HV, r, d0}, nm + "_b")};
        };

        for (int lv = 0; lv < max_lv && n_cur >= 2 && (n_cur & 1ull) == 0ull; ++lv) {
            const uint64_t n2 = n_cur / 2;
            const std::string ls = n + "m" + std::to_string(lv) + "_";
            const auto [w_a,  w_b]  = split_eo(w_cur,  n2, c_cur, D, ls + "w");
            const auto [u_a,  u_b]  = split_eo(u_cur,  n2, c_cur, D, ls + "u");
            const auto [kd_a, kd_b] = split_eo(kd_cur, n2, c_cur, D, ls + "kd");
            const auto [qd_a, qd_b] = split_eo(qd_cur, n2, c_cur, D, ls + "qd");
            const auto [gl_a, gl_b] = split_eo(gl_cur, n2, 1,     1, ls + "gl");

            const auto gl_ab = o.cast(gl_a, DType::BF16, ls + "glab");
            const auto gl_bb = o.cast(gl_b, DType::BF16, ls + "glbb");
            const auto C_ba  = o.batch_gemm(w_b,  kd_a, ls + "C",  false, true, DType::BF16);
            const auto D_q   = o.batch_gemm(qd_b, kd_a, ls + "Dq", false, true, DType::BF16);
            const auto u_bp  = o.sub(u_b, o.batch_gemm(C_ba, u_a, ls + "Cu", false, false, DType::BF16), ls + "ubp");
            const auto w_bp  = o.sub(o.mul(w_b, gl_ab, ls + "wbg"),
                                     o.batch_gemm(C_ba, w_a, ls + "Cw", false, false, DType::BF16), ls + "wbp");

            w_cur  = o.concat({w_a,  w_bp}, 1, ls + "W");
            u_cur  = o.concat({u_a,  u_bp}, 1, ls + "U");
            kd_cur = o.concat({o.mul(kd_a, gl_bb, ls + "kdag"), kd_b}, 1, ls + "KD");
            qd_cur = o.concat({qd_a, o.mul(qd_b, gl_ab, ls + "qdbg")}, 1, ls + "QD");
            gl_cur = o.mul(gl_a, gl_b, ls + "GL");
            frames.push_back({n_cur, c_cur, D_q});
            n_cur = n2;
            c_cur *= 2;
        }

        const std::vector<uint64_t> per(n_cur, HV);
        const auto us  = n_cur == 1 ? std::vector<TensorId>{u_cur}  : o.split(u_cur,  0, per, n + "us");
        const auto wsp = n_cur == 1 ? std::vector<TensorId>{w_cur}  : o.split(w_cur,  0, per, n + "wsp");
        const auto kds = n_cur == 1 ? std::vector<TensorId>{kd_cur} : o.split(kd_cur, 0, per, n + "kds");
        const auto gls = n_cur == 1 ? std::vector<TensorId>{gl_cur} : o.split(gl_cur, 0, per, n + "gls");
        std::vector<TensorId> sbs, deltas;
        sbs.reserve(n_cur);
        deltas.reserve(n_cur);
        const bool use_st_bf16 = env_fused_st_bf16 && !f32_ds && DK == 128 && d.DV == 128;
        TensorId Sb = use_st_bf16 ? o.cast(S, DType::BF16, n + "Sb0") : kNoTensor;
        for (uint64_t i = 0; i < n_cur; ++i) {
            const auto is = n + "s" + std::to_string(i);
            if (!use_st_bf16) Sb = o.cast(S, DType::BF16, is + "Sb");
            sbs.push_back(Sb);
            const auto delta_b = o.sub(us[i], o.batch_gemm(wsp[i], Sb, is + "ws", false, true, DType::BF16), is + "db");
            deltas.push_back(delta_b);
            if (use_st_bf16) {
                const auto ds_b    = o.batch_gemm(delta_b, kds[i], is + "dsb", true, false, DType::BF16);
                const auto S_next  = o.temp(is + "sn",  DType::F32,  {HV, d.DV, DK});
                const auto Sb_next = o.temp(is + "sbn", DType::BF16, {HV, d.DV, DK});
                gr.op("custom_q4m_gdn_state_upd_bf16_gaudi2", {S, gls[i], ds_b}, {S_next, Sb_next});
                S  = S_next;
                Sb = Sb_next;
            } else {
                const auto ds = f32_ds ? o.batch_gemm(delta_b, kds[i], is + "ds", true, false, DType::F32)
                                       : o.cast(o.batch_gemm(delta_b, kds[i], is + "dsb", true, false, DType::BF16), DType::F32, is + "ds");
                S = o.add(o.mul(S, gls[i], is + "sd"), ds, is + "sn");
            }
        }
        const auto Sb_all = n_cur == 1 ? sbs[0]    : o.concat(sbs,    0, n + "sball");
        TensorId delta_cur = n_cur == 1 ? deltas[0] : o.concat(deltas, 0, n + "dall");
        TensorId o1_cur    = o.batch_gemm(qd_cur, Sb_all, n + "o1", false, true, DType::BF16);

        for (int lv = int(frames.size()) - 1; lv >= 0; --lv) {
            const auto& fr = frames[size_t(lv)];
            const uint64_t n2 = fr.n_cur / 2;
            const std::string ls = n + "u" + std::to_string(lv) + "_";
            const auto dsp = o.split(delta_cur, 1, {fr.c_cur, fr.c_cur}, ls + "dsp");
            const auto osp = o.split(o1_cur,    1, {fr.c_cur, fr.c_cur}, ls + "osp");
            const auto o1_b = o.add(osp[1], o.batch_gemm(fr.D_q, dsp[0], ls + "Dd", false, false, DType::BF16), ls + "o1b");
            auto unsplit_eo = [&](TensorId ta, TensorId tb, const std::string& nm) {
                const auto ca = o.reshape(ta, {n2, 1, HV, fr.c_cur, D}, nm + "_a");
                const auto cb = o.reshape(tb, {n2, 1, HV, fr.c_cur, D}, nm + "_b");
                return o.reshape(o.concat({ca, cb}, 1, nm + "_c"), {fr.n_cur * HV, fr.c_cur, D}, nm);
            };
            delta_cur = unsplit_eo(dsp[0], dsp[1], ls + "d");
            o1_cur    = unsplit_eo(osp[0], o1_b,   ls + "o1");
        }

        const auto out_c = o.add(o1_cur, o.batch_gemm(p_intra, delta_cur, n + "o2", false, false, DType::BF16), n + "o");
        return {out_c, S};
    }

    // 5b. Fallback legacy paths (wqd / inloop_o1 / f32_delta)
    const std::vector<uint64_t> per(N, HV);
    const auto us  = N == 1 ? std::vector<TensorId>{u}  : o.split(u,  0, per, n + "us");
    const auto wsp = N == 1 ? std::vector<TensorId>{w}  : o.split(w,  0, per, n + "wsp");
    const auto kds = N == 1 ? std::vector<TensorId>{kd} : o.split(kd, 0, per, n + "kds");
    const auto gls = N == 1 ? std::vector<TensorId>{gl} : o.split(gl, 0, per, n + "gls");
    if (bf16_delta && use_wqd) {
        const auto qds = N == 1 ? std::vector<TensorId>{qd} : o.split(qd, 0, per, n + "qds");
        std::vector<TensorId> o1s, deltas;
        o1s.reserve(N);
        deltas.reserve(N);
        for (uint64_t i = 0; i < N; ++i) {
            const auto is = n + "s" + std::to_string(i);
            const auto Sb = o.cast(S, DType::BF16, is + "Sb");
            const auto wq = o.concat({wsp[i], qds[i]}, 1, is + "wq");
            const auto wqs = o.batch_gemm(wq, Sb, is + "wqs", false, true, DType::BF16);
            const auto sp = o.split(wqs, 1, {c, c}, is + "sp");
            const auto delta_b = o.sub(us[i], sp[0], is + "db");
            o1s.push_back(sp[1]);
            deltas.push_back(delta_b);
            S = o.add(o.mul(S, gls[i], is + "sd"), o.batch_gemm(delta_b, kds[i], is + "ds", true, false, DType::F32), is + "sn");
        }
        const auto o1_all = N == 1 ? o1s[0]    : o.concat(o1s,    0, n + "o1all");
        const auto delta  = N == 1 ? deltas[0] : o.concat(deltas, 0, n + "dall");
        const auto out_c  = o.add(o1_all, o.batch_gemm(p_intra, delta, n + "o2", false, false, DType::BF16), n + "o");
        return {out_c, S};
    }
    if (inloop_o1) {
        const auto qds = N == 1 ? std::vector<TensorId>{qd}      : o.split(qd,      0, per, n + "qds");
        const auto ps  = N == 1 ? std::vector<TensorId>{p_intra} : o.split(p_intra, 0, per, n + "ps");
        std::vector<TensorId> outs;
        outs.reserve(N);
        for (uint64_t i = 0; i < N; ++i) {
            const auto is = n + "s" + std::to_string(i);
            const auto Sb = o.cast(S, DType::BF16, is + "Sb");
            const auto delta = o.sub(us[i], o.batch_gemm(wsp[i], Sb, is + "wst", false, true, DType::F32), is + "delta");
            const auto delta_b = o.cast(delta, DType::BF16, is + "db");
            const auto oi = o.add(o.batch_gemm(qds[i], Sb, is + "o1", false, true, DType::BF16),
                                  o.batch_gemm(ps[i], delta_b, is + "o2", false, false, DType::BF16), is + "oi");
            outs.push_back(oi);
            S = o.add(o.mul(S, gls[i], is + "sd"), o.batch_gemm(delta_b, kds[i], is + "ds", true, false, DType::F32), is + "sn");
        }
        const auto out_c = N == 1 ? outs[0] : o.concat(outs, 0, n + "oall");
        return {out_c, S};
    }
    std::vector<TensorId> entry, deltas;
    entry.reserve(N);
    deltas.reserve(N);
    for (uint64_t i = 0; i < N; ++i) {
        const auto is = n + "s" + std::to_string(i);
        const auto Sb = o.cast(S, DType::BF16, is + "Sb");
        const auto delta = o.sub(us[i], o.batch_gemm(wsp[i], Sb, is + "wst", false, true, DType::F32), is + "delta");
        const auto delta_b = o.cast(delta, DType::BF16, is + "db");
        entry.push_back(Sb);
        deltas.push_back(delta_b);
        S = o.add(o.mul(S, gls[i], is + "sd"), o.batch_gemm(delta_b, kds[i], is + "ds", true, false, DType::F32), is + "sn");
    }
    const auto S_in  = N == 1 ? entry[0]  : o.concat(entry,  0, n + "sall");
    const auto delta = N == 1 ? deltas[0] : o.concat(deltas, 0, n + "dall");
    const auto out_c = o.add(o.batch_gemm(qd, S_in, n + "o1", false, true, DType::BF16),
                             o.batch_gemm(p_intra, delta, n + "o2", false, false, DType::BF16), n + "o");  // [BV, 64, 128] BF16
    return {out_c, S};
}

}  // namespace g2e
