// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5-30B + DFlash2-b16 MME descriptor capture, sparse LZSS bundle generation, and Gaudi2 verification.
//
// Usage:
//   muse15_mme_capture --capture --emit-bundle <header_path> [--filter <substr>]
//       Compiles one-node Synapse GEMM graphs for every unique required Muse15 target + DFlash2 geometry with
//       ENABLE_EXPERIMENTAL_FLAGS=true, PRINT_MME_DESCRIPTORS=1, G2E_RECIPE_CACHE unset and HABANA_LOGS=$OUT/mme_cap_tmp,
//       loads every descriptor dump through MmeTemplate::load_dir, and emits the sparse-word + LZSS compressed
//       include/g2e/muse15_mme_bundle.hpp.
//   muse15_mme_capture --verify
//       Verifies every embedded template name / LZSS stream, then hardware-verifies DirectPlan (add_mme and
//       mme_heads/add_mme_pair for both heads) against CPU GEMM references on Gaudi2.
#include "g2e/direct_mme.hpp"
#include "g2e/graph.hpp"
#include "g2e/muse15_mme_bundle.hpp"
#include "g2e/muse15_mme_templates.hpp"
#include "g2e/numeric.hpp"

#include <perf_lib_layer_params.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace g2e;
namespace fs = std::filesystem;

namespace {

struct GemmSpec {
    std::string name;
    uint64_t M = 0, K = 0, N = 0;
    DType a = DType::BF16;
    DType b = DType::BF16;
    DType out = DType::BF16;
    bool ta = false;
    bool tb = true;
    bool attention = false;
};

std::vector<GemmSpec> make_specs() {
    const auto BF = DType::BF16;
    const auto F8 = DType::F8;
    const auto F32 = DType::F32;
    std::vector<GemmSpec> v;

    auto add = [&](const std::string& name, uint64_t M, uint64_t K, uint64_t N, DType a, DType out, bool tb,
                   bool attention = false) {
        v.push_back({name, M, K, N, a, a, out, false, tb, attention});
    };

    // 1. Target dense linears (FP8 and BF16 weights) for all decode / prefill T buckets.
    const std::vector<std::pair<uint64_t, std::string>> target_t = {
        {1, "d1_"},       {4, "b4_"},       {8, "b8_"},       {16, "v16_"},    {16, "pf16_"},
        {32, "pf32_"},    {64, "pf64_"},    {128, "pf128_"},  {256, "pf256_"}, {512, "pf512_"},
        {1024, "pf1024_"}, {2048, "pf2048_"}, {4096, "pf4096_"},
    };
    for (const auto& [T, p] : target_t) {
        add(p + "qkvg_f8", T, 6656, 8704, F8, BF, true);
        add(p + "qkvg_bf16", T, 6656, 8704, BF, BF, true);
        add(p + "qg_f8", T, 6656, 8192, F8, BF, true);
        add(p + "kv_bf16", T, 6656, 512, BF, BF, true);
        add(p + "o_f8", T, 4096, 6656, F8, BF, true);
        add(p + "o_bf16", T, 4096, 6656, BF, BF, true);
        add(p + "gu_f8", T, 6656, 39936, F8, BF, true);
        add(p + "gu_bf16", T, 6656, 39936, BF, BF, true);
        add(p + "dn_f8", T, 19968, 6656, F8, BF, true);
        add(p + "dn_bf16", T, 19968, 6656, BF, BF, true);
    }

    // 2. Target + DFlash2 LM heads (BF16 -> F32, F8 -> F32).
    const std::vector<std::pair<uint64_t, std::string>> lm_t = {
        {1, "d1_"}, {4, "b4_"}, {8, "b8_"}, {16, "v16_"}, {15, "df2_15_"},
    };
    for (const auto& [T, p] : lm_t) {
        add(p + "lmhead_bf16", T, 6656, 202048, BF, F32, true);
        add(p + "lmhead_f8", T, 6656, 202048, F8, F32, true);
    }

    // 3. Target GQA 16:1 attention (BF16 and FP8->BF16), decode + long-context S up to 4096.
    const uint64_t gqa_S[] = {128, 256, 512, 1024, 2048, 4096};
    for (uint64_t T : {1ull, 4ull, 8ull, 16ull}) {
        const uint64_t M = 16ull * T;
        for (uint64_t S : gqa_S) {
            const std::string sT = std::to_string(T), sS = std::to_string(S);
            add("a" + sT + "_qk_" + sS, M, 128, S, BF, BF, true, true);
            add("a" + sT + "_pv_" + sS, M, S, 128, BF, BF, false, true);
            add("a" + sT + "_qk_" + sS + "_f8bf", M, 128, S, F8, BF, true, true);
            add("a" + sT + "_pv_" + sS + "_f8bf", M, S, 128, F8, BF, false, true);
        }
    }

    // 4. Target prefill tiled attention (QT=16..512, S=256..4096).
    const uint64_t pref_S[] = {256, 512, 1024, 2048, 4096};
    for (uint64_t QT : {16ull, 32ull, 64ull, 128ull, 256ull, 512ull}) {
        const uint64_t M = 16ull * QT;
        for (uint64_t S : pref_S) {
            const std::string sQT = std::to_string(QT), sS = std::to_string(S);
            add("pa" + sQT + "_qk_" + sS, M, 128, S, BF, BF, true, true);
            add("pa" + sQT + "_pv_" + sS, M, S, 128, BF, BF, false, true);
            add("pa" + sQT + "_qk_" + sS + "_f8bf", M, 128, S, F8, BF, true, true);
            add("pa" + sQT + "_pv_" + sS + "_f8bf", M, S, 128, F8, BF, false, true);
        }
    }

    // 5. DFlash2-b16 context ingest (fc + ctx_kv).
    for (uint64_t T : {1ull, 16ull, 64ull, 256ull, 512ull, 1024ull, 2048ull}) {
        const std::string sT = std::to_string(T);
        add("df2_fc_" + sT + "_bf16", T, 33280, 6656, BF, BF, true);
        add("df2_fc_" + sT + "_f8", T, 33280, 6656, F8, BF, true);
        add("df2_ctx_kv_" + sT + "_bf16", T, 6656, 10240, BF, BF, true);
        add("df2_ctx_kv_" + sT + "_f8", T, 6656, 10240, F8, BF, true);
    }

    // 6. DFlash2-b16 backbone B=16 + draft head S=15.
    add("df2_conv_kp_16", 16, 6656, 1664, BF, BF, true);
    add("df2_hproj_15", 15, 6656, 256, BF, BF, true);
    for (const auto& [nm, K, N] : std::vector<std::tuple<std::string, uint64_t, uint64_t>>{
             {"qkv", 6656, 6144}, {"o", 4096, 6656}, {"gu", 6656, 39936}, {"dn", 19968, 6656}}) {
        add("df2_" + nm + "_16_bf16", 16, K, N, BF, BF, true);
        add("df2_" + nm + "_16_f8", 16, K, N, F8, BF, true);
    }

    // 7. DFlash2-b16 attention (M=64 = 4*16, D=128), all S buckets.
    for (uint64_t S : {16ull, 128ull, 256ull, 512ull, 1024ull, 2048ull}) {
        const std::string sS = std::to_string(S);
        add("df2_qk16_" + sS, 64, 128, S, BF, BF, true, true);
        add("df2_pv16_" + sS, 64, S, 128, BF, BF, false, true);
    }
    return v;
}

bool is_batch2_template(const MmeTemplate& tmpl) {
    if (tmpl.descs.size() != 2 || tmpl.descs[0].engine != 0 || tmpl.descs[1].engine != 1) return false;
    const auto& w0 = tmpl.descs[0].words;
    const auto& w1 = tmpl.descs[1].words;
    const uint32_t out0_d2 = w0[(0x234u - 8u) / 4u];
    const uint32_t out1_d2 = w1[(0x234u - 8u) / 4u];
    const uint32_t st0_d0 = w0[(0x138u - 8u) / 4u];
    const uint32_t st1_d0 = w1[(0x138u - 8u) / 4u];
    return (out0_d2 != out1_d2) && (st0_d0 == st1_d0);
}

// add_mme_pair replicates the engine-0 descriptor onto both MME engines, each with its own C pointer. A
// batch_gemm(B=2) descriptor that folds both batches into master/slave AGU offsets (higher-dim AGU offsets != 0)
// would write past the single-head output buffer, so only accept batch2 templates whose engine-0 descriptor
// addresses one batch only.
bool single_batch_safe(const MmeDesc& d) {
    auto w = [&](uint32_t off) -> uint32_t { return d.words[(off - 8u) / 4u]; };
    for (uint32_t i = 0; i < 5; ++i) {
        for (uint32_t sl = 0; sl < 2; ++sl) {
            for (uint32_t j = 2; j < 5; ++j)
                if (w(0x15Cu + i * 40u + sl * 20u + j * 4u) != 0u) return false;
        }
    }
    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t sl = 0; sl < 2; ++sl) {
            for (uint32_t j = 2; j < 5; ++j)
                if (w(0x22Cu + i * 40u + sl * 20u + j * 4u) != 0u) return false;
        }
    }
    return true;
}

// tensorA validElements dim 1 is M*K and dim 2 is batch*M*K for the unpadded descriptors emitted by Synapse.
// A rank-2 gemm activation therefore has dim2 == dim1, while a batch_gemm(B=2) activation has dim2 > dim1.
bool activation_spans_multiple_batches(const MmeDesc& d) {
    const uint32_t dim1 = d.words[(0x44u - 8u) / 4u];
    const uint32_t dim2 = d.words[(0x48u - 8u) / 4u];
    return dim2 > dim1;
}

std::string capture_logs_dir() {
    const char* o = std::getenv("OUT");
    if (o && *o) return std::string(o) + "/mme_cap_tmp";
    return "mme_cap_tmp";
}

fs::path dump_dir() { return fs::path(capture_logs_dir()) / "mme_debug"; }

void setup_capture_env() {
    const std::string logs = capture_logs_dir();
    std::error_code ec;
    fs::create_directories(logs, ec);
    if (ec) throw std::runtime_error("muse15_mme_capture: cannot create HABANA_LOGS dir " + logs);
    setenv("HABANA_LOGS", logs.c_str(), 1);
    setenv("ENABLE_EXPERIMENTAL_FLAGS", "1", 1);
    setenv("PRINT_MME_DESCRIPTORS", "1", 1);
    setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
    setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
    setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
    setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
    setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
    setenv("LOG_LEVEL_ALL", "0", 1);
    setenv("LOG_LEVEL_MME_DESC_DUMP", "0", 1);
    setenv("LOG_LEVEL_MME", "0", 1);
    unsetenv("G2E_RECIPE_CACHE");
    set_recipe_cache_dir("");
}

void ensure_capture_launch_env(int argc, char** argv) {
    (void)argc;
    const char* done = std::getenv("G2E_MUSE15_CAPTURE_ENV");
    if (done && done[0] == '1') return;
    const std::string logs = capture_logs_dir();
    std::error_code ec;
    fs::remove_all(logs, ec);
    ec.clear();
    fs::create_directories(logs, ec);
    if (ec) throw std::runtime_error("muse15_mme_capture: cannot create HABANA_LOGS dir " + logs);
    setenv("HABANA_LOGS", logs.c_str(), 1);
    setenv("ENABLE_EXPERIMENTAL_FLAGS", "1", 1);
    setenv("PRINT_MME_DESCRIPTORS", "1", 1);
    setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
    setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
    setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
    setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
    setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
    setenv("LOG_LEVEL_ALL", "0", 1);
    setenv("LOG_LEVEL_MME_DESC_DUMP", "0", 1);
    setenv("LOG_LEVEL_MME", "0", 1);
    unsetenv("G2E_RECIPE_CACHE");
    setenv("G2E_MUSE15_CAPTURE_ENV", "1", 1);
    std::fflush(stdout);
    std::fflush(stderr);
    execv("/proc/self/exe", argv);
    throw std::runtime_error("muse15_mme_capture: execv self failed");
}

void clear_dir(const fs::path& dd) {
    std::error_code ec;
    if (!fs::exists(dd, ec)) return;
    for (const auto& entry : fs::directory_iterator(dd, ec)) {
        if (ec) break;
        std::error_code e2;
        fs::remove_all(entry.path(), e2);
    }
    if (ec) throw std::runtime_error("muse15_mme_capture: cannot clear " + dd.string());
}

std::unique_ptr<Recipe> build_recipe(Device& dev, const GemmSpec& s, bool batch2, const std::string& key) {
    GraphBuilder g(dev);
    if (batch2) {
        if (s.ta) throw std::runtime_error("muse15_mme_capture: batch2 transpose_a unsupported");
        const auto a = g.input("a", s.a, {2, s.M, s.K});
        const auto b = s.tb ? g.input("b", s.b, {2, s.N, s.K}) : g.input("b", s.b, {2, s.K, s.N});
        const auto c = g.input("c", s.out, {2, s.M, s.N});
        if (s.a == DType::F8) {
            if (s.b != DType::F8) throw std::runtime_error("muse15_mme_capture: FP8 batch expects F8 B");
            g.fp8_bias(a, 7, 1.0);
            g.fp8_bias(b, 7, 1.0);
            ns_Fp8Gemm::ParamsV2 p{};
            p.transpose_a = s.ta;
            p.transpose_b = s.tb;
            const char* guid = s.out == DType::F32 ? "fp8_gemm_f32" : "fp8_gemm_bf16";
            g.op(guid, {a, b, kNoTensor, kNoTensor, kNoTensor, kNoTensor, kNoTensor}, {c}, &p, sizeof(p));
        } else {
            if (s.out == DType::F8) throw std::runtime_error("muse15_mme_capture: unsupported BF16->F8 batch");
            g.batch_gemm(a, b, c, s.ta, s.tb);
        }
    } else {
        const auto a = g.input("a", s.a, {s.M, s.K});
        const auto b = s.tb ? g.input("b", s.b, {s.N, s.K}) : g.input("b", s.b, {s.K, s.N});
        const auto c = g.input("c", s.out, {s.M, s.N});
        if (s.a == DType::F8) {
            if (s.b != DType::F8) throw std::runtime_error("muse15_mme_capture: FP8 gemm expects F8 B");
            g.fp8_bias(a, 7, 1.0);
            g.fp8_bias(b, 7, 1.0);
            ns_Fp8Gemm::ParamsV2 p{};
            p.transpose_a = s.ta;
            p.transpose_b = s.tb;
            const char* guid = s.out == DType::F32 ? "fp8_gemm_f32" : "fp8_gemm_bf16";
            g.op(guid, {a, b, kNoTensor, kNoTensor, kNoTensor, kNoTensor, kNoTensor}, {c}, &p, sizeof(p));
        } else {
            if (s.out == DType::F8) throw std::runtime_error("muse15_mme_capture: unsupported BF16->F8 gemm");
            g.gemm(a, b, c, s.ta, s.tb);
        }
    }
    return g.compile(key);
}

void validate_template(const GemmSpec& s, const MmeTemplate& t, bool expect_batch2) {
    if (t.descs.empty()) throw std::runtime_error("muse15_mme_capture: empty descriptor template for " + s.name);
    if (expect_batch2) {
        if (t.descs.size() != 2 || t.descs[0].engine != 0 || t.descs[1].engine != 1 ||
            t.descs[0].act != 0 || t.descs[1].act != 0 || !is_batch2_template(t))
            throw std::runtime_error("muse15_mme_capture: batch_gemm(B=2) result is not a valid batch-2 template for " +
                                     s.name + " (descs=" + std::to_string(t.descs.size()) + ")");
        if (!single_batch_safe(t.descs[0]))
            throw std::runtime_error("muse15_mme_capture: batch_gemm(B=2) engine-0 descriptor spans both batches "
                                     "(unsafe for add_mme_pair) for " + s.name);
    } else if (is_batch2_template(t) && activation_spans_multiple_batches(t.descs[0]) &&
               !single_batch_safe(t.descs[0])) {
        throw std::runtime_error("muse15_mme_capture: unsafe batch-2 engine-0 descriptor in " + s.name);
    }
    for (size_t i = 0; i < t.descs.size(); ++i) {
        const MmeDesc& d = t.descs[i];
        if (d.act != uint32_t(i / 2) || d.engine != uint32_t(i % 2))
            throw std::runtime_error("muse15_mme_capture: unexpected descriptor order in " + s.name);
        if (s.a == DType::F8) {
            const uint32_t bias = d.words[(0x298u - 8u) / 4u];
            if ((bias & 0xfu) != 7u || ((bias >> 4) & 0xfu) != 7u)
                throw std::runtime_error("muse15_mme_capture: FP8 exponent bias != 7 in " + s.name);
        }
    }
}

struct CapturedGeom {
    std::shared_ptr<MmeTemplate> tmpl;
    bool batch2 = false;
    uint32_t descs = 0;
};

MmeTemplate capture_one(Device& dev, const GemmSpec& s, bool batch2, int geom_id) {
    const fs::path dd = dump_dir();
    clear_dir(dd);
    {
        auto recipe = build_recipe(dev, s, batch2, "muse15_cap_" + std::to_string(geom_id) + "_" + std::to_string(batch2));
        (void)recipe;
    }
    if (!fs::exists(dd)) throw std::runtime_error("muse15_mme_capture: Synapse wrote no mme_debug dir for " + s.name);
    MmeTemplate t = MmeTemplate::load_dir(dd.string());
    return t;
}

struct BaseGeomKey {
    DType a, b, out;
    uint64_t M, K, N;
    bool ta, tb;
    bool attention;
    bool operator<(const BaseGeomKey& o) const {
        return std::tie(a, b, out, M, K, N, ta, tb, attention) <
               std::tie(o.a, o.b, o.out, o.M, o.K, o.N, o.ta, o.tb, o.attention);
    }
};

struct GeomKey {
    DType a, b, out;
    uint64_t M, K, N;
    bool ta, tb;
    bool batch2;
    bool operator<(const GeomKey& o) const {
        return std::tie(a, b, out, M, K, N, ta, tb, batch2) <
               std::tie(o.a, o.b, o.out, o.M, o.K, o.N, o.ta, o.tb, o.batch2);
    }
};

GeomKey geom_key(const GemmSpec& s, bool batch2) {
    return {s.a, s.b, s.out, s.M, s.K, s.N, s.ta, s.tb, batch2};
}

struct CaptureResult {
    std::map<std::string, std::shared_ptr<MmeTemplate>> by_name;
    size_t compiled_geoms = 0;
    size_t reused_specs = 0;
    size_t batch2_attention = 0;
    size_t fallback_2d_attention = 0;
};

CaptureResult capture_all(Device& dev, const std::vector<GemmSpec>& specs, const std::string& filter) {
    std::map<BaseGeomKey, CapturedGeom> resolved;
    std::map<GeomKey, CapturedGeom> final_geoms;
    CaptureResult res;
    int geom_id = 0;
    size_t idx = 0;
    for (const auto& s : specs) {
        ++idx;
        if (!filter.empty() && s.name.find(filter) == std::string::npos) continue;
        const BaseGeomKey bk{s.a, s.b, s.out, s.M, s.K, s.N, s.ta, s.tb, s.attention};
        auto rit = resolved.find(bk);
        if (rit != resolved.end()) {
            res.by_name.emplace(s.name, rit->second.tmpl);
            ++res.reused_specs;
            continue;
        }
        CapturedGeom cg;
        if (s.attention) {
            std::string batch_err;
            bool got_batch2 = false;
            try {
                ++geom_id;
                MmeTemplate t = capture_one(dev, s, true, geom_id);
                validate_template(s, t, true);
                cg.tmpl = std::make_shared<MmeTemplate>(std::move(t));
                cg.batch2 = true;
                cg.descs = uint32_t(cg.tmpl->descs.size());
                got_batch2 = true;
            } catch (const std::exception& e) {
                batch_err = e.what();
                clear_dir(dump_dir());
            }
            if (!got_batch2) {
                ++geom_id;
                MmeTemplate t = capture_one(dev, s, false, geom_id);
                validate_template(s, t, false);
                cg.tmpl = std::make_shared<MmeTemplate>(std::move(t));
                cg.batch2 = is_batch2_template(*cg.tmpl);
                cg.descs = uint32_t(cg.tmpl->descs.size());
                ++res.fallback_2d_attention;
                std::printf("capture %-24s M=%5llu K=%5llu N=%5llu a=%-4s out=%-4s tb=%d: 2D fallback (%s) "
                            "descs=%u eng=0x%x sig=%u batch2=%d\n",
                            s.name.c_str(), (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)s.N, dtype_name(s.a), dtype_name(s.out), int(s.tb),
                            batch_err.c_str(), cg.descs, cg.tmpl->engine_mask, cg.tmpl->signal_count,
                            int(cg.batch2));
                std::fflush(stdout);
            } else {
                ++res.batch2_attention;
                std::printf("capture %-24s M=%5llu K=%5llu N=%5llu a=%-4s out=%-4s tb=%d: batch_gemm(B=2) "
                            "descs=%u eng=0x%x sig=%u\n",
                            s.name.c_str(), (unsigned long long)s.M, (unsigned long long)s.K,
                            (unsigned long long)s.N, dtype_name(s.a), dtype_name(s.out), int(s.tb),
                            cg.descs, cg.tmpl->engine_mask, cg.tmpl->signal_count);
                std::fflush(stdout);
            }
        } else {
            ++geom_id;
            MmeTemplate t = capture_one(dev, s, false, geom_id);
            validate_template(s, t, false);
            cg.tmpl = std::make_shared<MmeTemplate>(std::move(t));
            cg.batch2 = is_batch2_template(*cg.tmpl);
            cg.descs = uint32_t(cg.tmpl->descs.size());
            std::printf("capture %-24s M=%5llu K=%5llu N=%5llu a=%-4s out=%-4s tb=%d: descs=%u eng=0x%x sig=%u\n",
                        s.name.c_str(), (unsigned long long)s.M, (unsigned long long)s.K,
                        (unsigned long long)s.N, dtype_name(s.a), dtype_name(s.out), int(s.tb), cg.descs,
                        cg.tmpl->engine_mask, cg.tmpl->signal_count);
            std::fflush(stdout);
        }
        const GeomKey gk = geom_key(s, cg.batch2);
        auto fit = final_geoms.find(gk);
        if (fit != final_geoms.end()) {
            cg.tmpl = fit->second.tmpl;
            cg.descs = fit->second.descs;
            ++res.reused_specs;
        } else {
            final_geoms.emplace(gk, cg);
            ++res.compiled_geoms;
        }
        resolved.emplace(bk, cg);
        res.by_name.emplace(s.name, cg.tmpl);
    }
    (void)idx;
    return res;
}

struct EncodedStream {
    const char* name;
    std::string b64;
    size_t lzss_bytes = 0;
};

std::vector<uint8_t> lzss_compress_capture(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    const size_t n = data.size();
    std::unordered_map<uint32_t, std::vector<uint32_t>> head;
    auto key_at = [&](size_t i) -> uint32_t {
        return uint32_t(data[i]) | (uint32_t(data[i + 1]) << 8) | (uint32_t(data[i + 2]) << 16);
    };
    std::vector<uint8_t> lit;
    auto flush_lit = [&]() {
        size_t pos = 0;
        while (pos < lit.size()) {
            const size_t chunk = std::min<size_t>(128, lit.size() - pos);
            out.push_back(uint8_t(chunk - 1));
            out.insert(out.end(), lit.begin() + static_cast<std::ptrdiff_t>(pos),
                       lit.begin() + static_cast<std::ptrdiff_t>(pos + chunk));
            pos += chunk;
        }
        lit.clear();
    };
    size_t i = 0;
    while (i < n) {
        size_t best_len = 0, best_off = 0;
        if (i + 3 <= n) {
            const uint32_t key = key_at(i);
            const auto it = head.find(key);
            if (it != head.end()) {
                const auto& v = it->second;
                const size_t start = v.size() > 64 ? v.size() - 64 : 0;
                for (size_t k = v.size(); k > start; --k) {
                    const size_t j = v[k - 1];
                    if (i - j > 32768) continue;
                    size_t l = 0;
                    while (l < 130 && i + l < n && data[j + l] == data[i + l]) ++l;
                    if (l > best_len) {
                        best_len = l;
                        best_off = i - j;
                        if (l == 130) break;
                    }
                }
            }
        }
        if (best_len >= 3) {
            flush_lit();
            out.push_back(uint8_t(0x80u | uint8_t(best_len - 3)));
            out.push_back(uint8_t(best_off & 0xffu));
            out.push_back(uint8_t((best_off >> 8) & 0xffu));
            for (size_t k = i; k < i + best_len && k + 3 <= n; ++k) head[key_at(k)].push_back(uint32_t(k));
            i += best_len;
        } else {
            lit.push_back(data[i]);
            if (i + 3 <= n) head[key_at(i)].push_back(uint32_t(i));
            ++i;
            if (lit.size() >= 128) flush_lit();
        }
    }
    flush_lit();
    return out;
}

std::string b64_encode_capture(const std::vector<uint8_t>& data) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = i + 1 < data.size() ? data[i + 1] : 0;
        const uint32_t b2 = i + 2 < data.size() ? data[i + 2] : 0;
        const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(tbl[(v >> 18) & 63u]);
        out.push_back(tbl[(v >> 12) & 63u]);
        out.push_back(i + 1 < data.size() ? tbl[(v >> 6) & 63u] : '=');
        out.push_back(i + 2 < data.size() ? tbl[v & 63u] : '=');
    }
    return out;
}

EncodedStream encode_stream(const char* name, const std::vector<uint8_t>& raw) {
    const std::vector<uint8_t> packed = lzss_compress_capture(raw);
    return {name, b64_encode_capture(packed), packed.size()};
}

void emit_encoded_stream(std::ofstream& f, const EncodedStream& es) {
    f << "inline constexpr char " << es.name << "[] =\n";
    if (es.b64.empty()) {
        f << "    \"\"\n";
    } else {
        size_t pos = 0;
        while (pos < es.b64.size()) {
            const size_t chunk = std::min<size_t>(120, es.b64.size() - pos);
            f << "    \"";
            f.write(es.b64.data() + static_cast<std::ptrdiff_t>(pos), std::streamsize(chunk));
            f << "\"\n";
            pos += chunk;
        }
    }
    f << "    ;\n\n";
}

void write_bundle_header(const std::string& path, const std::vector<GemmSpec>& sp,
                         const std::map<std::string, std::shared_ptr<MmeTemplate>>& tmpls) {
    std::vector<std::vector<std::pair<uint8_t, uint32_t>>> patterns;
    std::map<std::vector<std::pair<uint8_t, uint32_t>>, uint16_t> pattern_ids;
    struct TmplSeq {
        std::string name;
        std::vector<uint16_t> seq;
    };
    std::vector<TmplSeq> tseqs;
    tseqs.reserve(sp.size());
    uint32_t total_descs = 0;

    for (const auto& s : sp) {
        const auto it = tmpls.find(s.name);
        if (it == tmpls.end() || !it->second) throw std::runtime_error("muse15_mme_capture: missing template " + s.name);
        const MmeTemplate& t = *it->second;
        if (t.descs.empty()) throw std::runtime_error("muse15_mme_capture: empty template " + s.name);
        std::array<uint32_t, 182> prev{};
        TmplSeq ts;
        ts.name = s.name;
        for (size_t i = 0; i < t.descs.size(); ++i) {
            const MmeDesc& d = t.descs[i];
            if (d.act != uint32_t(i / 2) || d.engine != uint32_t(i % 2))
                throw std::runtime_error("muse15_mme_capture: unexpected descriptor order in " + s.name);
            std::vector<std::pair<uint8_t, uint32_t>> wa;
            for (uint32_t j = 0; j < 182; ++j) {
                const uint32_t v = d.words[j];
                if (i == 0 ? (v != 0) : (v != prev[j])) wa.emplace_back(uint8_t(j), v);
            }
            auto pit = pattern_ids.find(wa);
            uint16_t pid = 0;
            if (pit == pattern_ids.end()) {
                if (patterns.size() >= 65535) throw std::runtime_error("muse15_mme_capture: too many patterns");
                pid = uint16_t(patterns.size());
                pattern_ids.emplace(wa, pid);
                patterns.push_back(std::move(wa));
            } else {
                pid = pit->second;
            }
            ts.seq.push_back(pid);
            prev = d.words;
        }
        if (ts.seq.size() > 65535) throw std::runtime_error("muse15_mme_capture: too many descriptors in " + s.name);
        total_descs += uint32_t(ts.seq.size());
        tseqs.push_back(std::move(ts));
    }

    struct SparsePair {
        uint8_t idx;
        uint32_t val;
    };
    std::map<std::pair<uint8_t, uint32_t>, uint16_t> pair_ids;
    for (const auto& pat : patterns)
        for (const auto& assign : pat) pair_ids.emplace(assign, 0);
    if (pair_ids.size() >= 32768) throw std::runtime_error("muse15_mme_capture: too many sparse pairs");
    std::vector<SparsePair> pairs;
    pairs.reserve(pair_ids.size());
    uint16_t next_pair_id = 0;
    for (auto& kv : pair_ids) {
        kv.second = next_pair_id++;
        pairs.push_back({kv.first.first, kv.first.second});
    }

    auto pattern_distance = [](const std::vector<std::pair<uint8_t, uint32_t>>& a,
                               const std::vector<std::pair<uint8_t, uint32_t>>& b) -> size_t {
        size_t i = 0, j = 0, d = 0;
        while (i < a.size() || j < b.size()) {
            if (j == b.size() || (i < a.size() && a[i].first < b[j].first)) {
                ++d;
                ++i;
            } else if (i == a.size() || b[j].first < a[i].first) {
                ++d;
                ++j;
            } else {
                if (a[i].second != b[j].second) ++d;
                ++i;
                ++j;
            }
        }
        return d;
    };

    // Order patterns as a nearest-neighbour chain so adjacent pattern deltas stay tiny.
    std::vector<uint16_t> pat_order;
    std::vector<uint8_t> used(patterns.size(), 0);
    if (!patterns.empty()) {
        size_t seed = 0;
        for (size_t i = 1; i < patterns.size(); ++i)
            if (patterns[i] < patterns[seed]) seed = i;
        pat_order.push_back(uint16_t(seed));
        used[seed] = 1;
        while (pat_order.size() < patterns.size()) {
            size_t best = patterns.size(), best_d = std::numeric_limits<size_t>::max();
            const auto& prev_pat = patterns[pat_order.back()];
            for (size_t i = 0; i < patterns.size(); ++i) {
                if (used[i]) continue;
                const size_t d = pattern_distance(prev_pat, patterns[i]);
                if (d < best_d) {
                    best_d = d;
                    best = i;
                }
            }
            pat_order.push_back(uint16_t(best));
            used[best] = 1;
        }
    }
    std::vector<uint16_t> pat_remap(patterns.size(), 0);
    for (size_t ni = 0; ni < pat_order.size(); ++ni) pat_remap[pat_order[ni]] = uint16_t(ni);

    std::vector<uint8_t> pat_len_lo, pat_len_hi, ent_lo, ent_hi;
    std::vector<std::vector<uint16_t>> pattern_entries(patterns.size());
    std::array<uint16_t, 182> prev_pid;
    prev_pid.fill(0xffffu);
    std::array<uint16_t, 182> replay_pid;
    replay_pid.fill(0xffffu);
    uint32_t total_entries = 0;
    for (size_t ni = 0; ni < pat_order.size(); ++ni) {
        const auto& pat = patterns[pat_order[ni]];
        std::array<uint16_t, 182> cur_pid;
        cur_pid.fill(0xffffu);
        for (const auto& assign : pat) {
            auto it = pair_ids.find(assign);
            if (it == pair_ids.end()) throw std::runtime_error("muse15_mme_capture: missing sparse pair");
            cur_pid[assign.first] = it->second;
        }
        std::vector<uint16_t> ops;
        for (uint8_t idx = 0; idx < 182; ++idx) {
            if (cur_pid[idx] == prev_pid[idx]) continue;
            if (cur_pid[idx] == 0xffffu) ops.push_back(uint16_t(prev_pid[idx] | 0x8000u));
            else ops.push_back(cur_pid[idx]);
        }
        if (ops.size() > 65535) throw std::runtime_error("muse15_mme_capture: pattern delta too long");
        const uint32_t len = uint32_t(ops.size());
        pat_len_lo.push_back(uint8_t(len & 0xffu));
        pat_len_hi.push_back(uint8_t((len >> 8) & 0xffu));
        for (uint16_t op : ops) {
            ent_lo.push_back(uint8_t(op & 0xffu));
            ent_hi.push_back(uint8_t((op >> 8) & 0xffu));
            const uint16_t pid = uint16_t(op & 0x7fffu);
            if (pid >= pairs.size()) throw std::runtime_error("muse15_mme_capture: bad delta pair id");
            const uint8_t idx = pairs[pid].idx;
            if (op & 0x8000u) replay_pid[idx] = 0xffffu;
            else replay_pid[idx] = pid;
            ++total_entries;
        }
        if (replay_pid != cur_pid) throw std::runtime_error("muse15_mme_capture: pattern delta replay mismatch");
        for (uint8_t idx = 0; idx < 182; ++idx)
            if (cur_pid[idx] != 0xffffu) pattern_entries[ni].push_back(cur_pid[idx]);
        prev_pid = cur_pid;
    }
    for (auto& ts : tseqs)
        for (auto& pid : ts.seq) pid = pat_remap[pid];

    // Exact base+delta sparse reconstruction check before emitting.
    for (size_t ti = 0; ti < sp.size(); ++ti) {
        const MmeTemplate& t = *tmpls.at(tseqs[ti].name);
        std::array<uint32_t, 182> words{};
        for (size_t di = 0; di < t.descs.size(); ++di) {
            for (uint16_t e : pattern_entries[tseqs[ti].seq[di]]) {
                const SparsePair& sw = pairs[e];
                words[sw.idx] = sw.val;
            }
            if (words != t.descs[di].words)
                throw std::runtime_error("muse15_mme_capture: pattern roundtrip mismatch in " + tseqs[ti].name);
        }
    }

    std::vector<uint8_t> pair_idx, pair_val0, pair_val1, pair_val2, pair_val3;
    pair_idx.reserve(pairs.size());
    pair_val0.reserve(pairs.size());
    pair_val1.reserve(pairs.size());
    pair_val2.reserve(pairs.size());
    pair_val3.reserve(pairs.size());
    for (const auto& p : pairs) {
        pair_idx.push_back(p.idx);
        pair_val0.push_back(uint8_t(p.val & 0xffu));
        pair_val1.push_back(uint8_t((p.val >> 8) & 0xffu));
        pair_val2.push_back(uint8_t((p.val >> 16) & 0xffu));
        pair_val3.push_back(uint8_t((p.val >> 24) & 0xffu));
    }
    std::vector<uint8_t> names_bytes;
    for (size_t i = 0; i < tseqs.size(); ++i) {
        if (i) names_bytes.push_back(uint8_t('\n'));
        names_bytes.insert(names_bytes.end(), tseqs[i].name.begin(), tseqs[i].name.end());
    }
    std::vector<uint8_t> count_lo, count_hi, seq_lo, seq_hi;
    for (const auto& ts : tseqs) {
        const uint32_t nd = uint32_t(ts.seq.size());
        count_lo.push_back(uint8_t(nd & 0xffu));
        count_hi.push_back(uint8_t((nd >> 8) & 0xffu));
        for (uint16_t pid : ts.seq) {
            seq_lo.push_back(uint8_t(pid & 0xffu));
            seq_hi.push_back(uint8_t((pid >> 8) & 0xffu));
        }
    }

    std::vector<EncodedStream> streams;
    streams.reserve(14);
    streams.push_back(encode_stream("kPairIdx", pair_idx));
    streams.push_back(encode_stream("kPairVal0", pair_val0));
    streams.push_back(encode_stream("kPairVal1", pair_val1));
    streams.push_back(encode_stream("kPairVal2", pair_val2));
    streams.push_back(encode_stream("kPairVal3", pair_val3));
    streams.push_back(encode_stream("kPatLenLo", pat_len_lo));
    streams.push_back(encode_stream("kPatLenHi", pat_len_hi));
    streams.push_back(encode_stream("kEntLo", ent_lo));
    streams.push_back(encode_stream("kEntHi", ent_hi));
    streams.push_back(encode_stream("kNames", names_bytes));
    streams.push_back(encode_stream("kCountLo", count_lo));
    streams.push_back(encode_stream("kCountHi", count_hi));
    streams.push_back(encode_stream("kSeqLo", seq_lo));
    streams.push_back(encode_stream("kSeqHi", seq_hi));
    uint64_t base64_bytes = 0, lzss_bytes = 0;
    for (const auto& es : streams) {
        base64_bytes += es.b64.size();
        lzss_bytes += es.lzss_bytes;
    }

    const fs::path out_path(path);
    std::error_code ec;
    if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path(), ec);
    std::ofstream f(path);
    if (!f) throw std::runtime_error("muse15_mme_capture: cannot open " + path + " for writing");
    f << "// SPDX-License-Identifier: Apache-2.0\n"
         "// Auto-generated by apps/muse15_mme_capture.cpp --capture --emit-bundle; do not edit by hand.\n"
         "// Built-in sparse MME descriptor bundle for Muse-Glimmer-1.5-30B target + DFlash2-b16 drafter.\n"
         "// Each MmeDesc reconstructs words[182] zero-initialized plus sparse non-zero (uint8_t idx, uint32_t val)\n"
         "// entries; the base/delta sparse pattern streams are stored LZSS-compressed (base64) to stay compact.\n"
         "#pragma once\n\n"
         "#include <cstdint>\n\n"
         "namespace g2e {\n"
         "namespace muse15_mme_bundle_detail {\n\n";
    f << "inline constexpr uint32_t kNumTemplates = " << tseqs.size() << ";\n";
    f << "inline constexpr uint32_t kNumPairs = " << pairs.size() << ";\n";
    f << "inline constexpr uint32_t kNumPatterns = " << patterns.size() << ";\n";
    f << "inline constexpr uint32_t kNumEntries = " << total_entries << ";\n";
    f << "inline constexpr uint32_t kNumDescs = " << total_descs << ";\n";
    f << "inline constexpr uint32_t kBase64Bytes = " << uint32_t(base64_bytes) << ";\n";
    f << "inline constexpr uint32_t kLzssBytes = " << uint32_t(lzss_bytes) << ";\n\n";
    for (const auto& es : streams) emit_encoded_stream(f, es);
    f << "}  // namespace muse15_mme_bundle_detail\n"
         "}  // namespace g2e\n";
    f.flush();
    if (!f) throw std::runtime_error("muse15_mme_capture: failed writing " + path);
    f.close();
    uint64_t file_bytes = 0;
    if (fs::exists(out_path, ec)) file_bytes = uint64_t(fs::file_size(out_path, ec));
    std::printf("wrote %s: %zu templates, %u descriptors, %zu sparse pairs, %zu sparse patterns "
                "(%u pattern entries); lzss_payload=%llu bytes base64=%llu bytes header_file=%llu bytes\n",
                path.c_str(), tseqs.size(), unsigned(total_descs), pairs.size(), patterns.size(),
                unsigned(total_entries), (unsigned long long)lzss_bytes, (unsigned long long)base64_bytes,
                (unsigned long long)file_bytes);
    std::fflush(stdout);
}

int capture_main(const std::string& out_path, const std::string& filter) {
    setup_capture_env();
    const auto specs = make_specs();
    std::set<std::string> uniq;
    for (const auto& s : specs) {
        if (!uniq.insert(s.name).second) throw std::runtime_error("muse15_mme_capture: duplicate spec name " + s.name);
    }
    if (filter.empty() && specs.size() != 406)
        throw std::runtime_error("muse15_mme_capture: expected 406 specs, got " + std::to_string(specs.size()));
    Device dev;
    CaptureResult cr = capture_all(dev, specs, filter);
    size_t expected = 0;
    for (const auto& s : specs)
        if (filter.empty() || s.name.find(filter) != std::string::npos) ++expected;
    if (cr.by_name.size() != expected)
        throw std::runtime_error("muse15_mme_capture: captured " + std::to_string(cr.by_name.size()) + "/" +
                                 std::to_string(expected) + " templates");
    std::vector<GemmSpec> out_specs;
    out_specs.reserve(cr.by_name.size());
    for (const auto& s : specs)
        if (filter.empty() || s.name.find(filter) != std::string::npos) out_specs.push_back(s);
    write_bundle_header(out_path, out_specs, cr.by_name);
    std::printf("capture summary: templates=%zu unique_compiled_geoms=%zu reused_specs=%zu "
                "batch2_attention=%zu fallback_2d_attention=%zu\n",
                cr.by_name.size(), cr.compiled_geoms, cr.reused_specs, cr.batch2_attention, cr.fallback_2d_attention);
    std::fflush(stdout);
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return s;
    }
    float next_f() {
        const int32_t v = int32_t((next() >> 40) & 0xffffffull) - 0x800000;
        return float(v) / 8388608.0f;
    }
};

std::vector<uint8_t> fp8_finite_lut() {
    std::vector<uint8_t> lut;
    for (int i = 0; i <= 4096; ++i) {
        const float v = -2.0f + 4.0f * float(i) / 4096.0f;
        const uint8_t c = to_fp8_143(v, 7);
        if ((c & 0x78u) == 0x78u) continue;
        if (std::find(lut.begin(), lut.end(), c) == lut.end()) lut.push_back(c);
    }
    if (lut.empty()) throw std::runtime_error("muse15_mme_capture: empty FP8 finite LUT");
    return lut;
}

struct PatternSource {
    DType dtype = DType::BF16;
    HostBuffer hb;
    uint64_t elems = 0;
    uint64_t bytes = 0;

    PatternSource(const Device& dev, DType dt, uint64_t chunk_elems, uint32_t role)
        : dtype(dt), hb(dev, chunk_elems * dtype_bytes(dt)), elems(chunk_elems),
          bytes(chunk_elems * dtype_bytes(dt)) {
        Rng rng(0x9e3779b97f4a7c15ull ^ (uint64_t(dt) * 0x100000001b3ull) ^
                ((uint64_t(role) + 1ull) * 0xd6e8feb86659fd93ull));
        if (dt == DType::BF16) {
            uint16_t* p = hb.as<uint16_t>();
            for (uint64_t i = 0; i < elems; ++i) p[i] = to_bf16(rng.next_f());
        } else if (dt == DType::F8) {
            const auto lut = fp8_finite_lut();
            uint8_t* p = hb.as<uint8_t>();
            const uint64_t nl = lut.size();
            for (uint64_t i = 0; i < elems; ++i) p[i] = lut[size_t(rng.next() % nl)];
        } else {
            throw std::runtime_error("muse15_mme_capture: unsupported input dtype for pattern");
        }
    }
    float value_at(uint64_t idx) const {
        const uint64_t k = idx % elems;
        if (dtype == DType::BF16) return from_bf16(hb.as<uint16_t>()[k]);
        return from_fp8_143(hb.as<uint8_t>()[k], 7);
    }
};

struct BufKey {
    DType dt;
    uint64_t elems;
    uint32_t role;
    bool operator<(const BufKey& o) const { return std::tie(dt, elems, role) < std::tie(o.dt, o.elems, o.role); }
};

DeviceBuffer& get_input_buffer(Device& dev, Stream& st, const PatternSource& pat,
                               std::map<BufKey, std::unique_ptr<DeviceBuffer>>& cache, uint64_t elems, uint32_t role) {
    const BufKey key{pat.dtype, elems, role};
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
    auto buf = std::make_unique<DeviceBuffer>(dev, elems * dtype_bytes(pat.dtype));
    const uint64_t total = elems * dtype_bytes(pat.dtype);
    uint64_t off = 0;
    int pending = 0;
    while (off < total) {
        const uint64_t chunk = std::min<uint64_t>(pat.bytes, total - off);
        st.upload(pat.hb, 0, *buf, off, chunk);
        off += chunk;
        if (++pending >= 16) {
            st.synchronize();
            pending = 0;
        }
    }
    if (pending) st.synchronize();
    DeviceBuffer& ref = *buf;
    cache.emplace(key, std::move(buf));
    return ref;
}

std::vector<uint64_t> spread_indices(uint64_t n, uint64_t want) {
    std::vector<uint64_t> out;
    if (n == 0 || want == 0) return out;
    want = std::min<uint64_t>(want, n);
    if (want == n) {
        for (uint64_t i = 0; i < n; ++i) out.push_back(i);
        return out;
    }
    if (want == 1) return {0};
    out.push_back(0);
    for (uint64_t k = 1; k + 1 < want; ++k) out.push_back((k * (n - 1)) / (want - 1));
    out.push_back(n - 1);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct SampleExpect {
    uint64_t idx = 0;
    double ref = 0.0;
};

std::vector<SampleExpect> make_cpu_samples(const GemmSpec& s, const PatternSource& pat_a,
                                           const PatternSource& pat_b, uint32_t role_a, uint32_t role_b) {
    (void)role_a;
    (void)role_b;
    const uint64_t total = s.M * s.N;
    const uint64_t want = s.K >= 16384 ? 32 : 64;
    std::vector<uint64_t> indices;
    if (total <= want) {
        indices = spread_indices(total, uint64_t(total));
    } else {
        const uint64_t nrows = std::min<uint64_t>(s.M, 8);
        const uint64_t ncols = std::max<uint64_t>(1, want / std::max<uint64_t>(1, nrows));
        const auto rows = spread_indices(s.M, nrows);
        const auto cols = spread_indices(s.N, std::min<uint64_t>(s.N, ncols));
        std::set<uint64_t> uniq;
        for (uint64_t r : rows)
            for (uint64_t c : cols) uniq.insert(r * s.N + c);
        uniq.insert(0);
        uniq.insert(total - 1);
        indices.assign(uniq.begin(), uniq.end());
    }
    std::vector<SampleExpect> out;
    out.reserve(indices.size());
    for (uint64_t idx : indices) {
        const uint64_t i = idx / s.N;
        const uint64_t j = idx % s.N;
        double sum = 0.0;
        for (uint64_t k = 0; k < s.K; ++k) {
            const double av = double(pat_a.value_at(i * s.K + k));
            const double bv = s.tb ? double(pat_b.value_at(j * s.K + k))
                                   : double(pat_b.value_at(k * s.N + j));
            sum += av * bv;
        }
        out.push_back({idx, sum});
    }
    return out;
}

bool verify_output(const DeviceBuffer& c_dev, const GemmSpec& s, const std::vector<SampleExpect>& samples,
                   Stream& st, HostBuffer& hb, std::string& err, double& max_abs, double& max_rel) {
    const uint64_t esz = dtype_bytes(s.out);
    const uint64_t total_elems = s.M * s.N;
    const uint64_t total_bytes = total_elems * esz;
    const uint64_t chunk_bytes = hb.size();
    const double abs_tol = (s.out == DType::F32) ? 0.05 : 0.25;
    const double rel_tol = (s.out == DType::F32) ? 0.003 : 0.025;
    std::vector<double> got(samples.size(), std::numeric_limits<double>::quiet_NaN());
    for (uint64_t done = 0; done < total_bytes; done += chunk_bytes) {
        const uint64_t n = std::min<uint64_t>(chunk_bytes, total_bytes - done);
        st.download(c_dev, done, hb, 0, n);
        st.synchronize();
        const uint64_t e0 = done / esz;
        const uint64_t e1 = (done + n) / esz;
        const uint8_t* p = hb.as<uint8_t>();
        for (size_t si = 0; si < samples.size(); ++si) {
            const uint64_t idx = samples[si].idx;
            if (idx < e0 || idx >= e1) continue;
            const uint64_t off = (idx - e0) * esz;
            if (s.out == DType::BF16) {
                uint16_t h = 0;
                std::memcpy(&h, p + off, 2);
                got[si] = double(from_bf16(h));
            } else {
                float v = 0.0f;
                std::memcpy(&v, p + off, 4);
                got[si] = double(v);
            }
            if (!std::isfinite(got[si])) {
                err = "non-finite output at element " + std::to_string(idx);
                return false;
            }
        }
    }
    max_abs = 0.0;
    max_rel = 0.0;
    for (size_t si = 0; si < samples.size(); ++si) {
        if (std::isnan(got[si])) {
            err = "sample not downloaded at element " + std::to_string(samples[si].idx);
            return false;
        }
        const double ref = samples[si].ref;
        const double diff = std::fabs(got[si] - ref);
        const double tol = abs_tol + rel_tol * std::fabs(ref);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs(ref)));
        if (diff > tol) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "element %llu got=%.6g ref=%.6g diff=%.6g tol=%.6g",
                          (unsigned long long)samples[si].idx, got[si], ref, diff, tol);
            err = buf;
            return false;
        }
    }
    return true;
}

bool check_embedded_name_resolution(const std::vector<GemmSpec>& specs, size_t& resolved, size_t& batch2_attn,
                                    size_t& attn_2d, std::string& err) {
    resolved = 0;
    batch2_attn = 0;
    attn_2d = 0;
    const size_t count = muse15_embedded_mme_count();
    if (count != specs.size()) {
        err = "embedded template count " + std::to_string(count) + " != expected " + std::to_string(specs.size());
        return false;
    }
    const auto names = muse15_embedded_mme_names();
    if (names.size() != specs.size()) {
        err = "embedded name list size mismatch";
        return false;
    }
    std::set<std::string> expected;
    for (const auto& s : specs) expected.insert(s.name);
    std::set<std::string> got_names(names.begin(), names.end());
    if (got_names.size() != names.size()) {
        err = "duplicate names in embedded bundle";
        return false;
    }
    if (got_names != expected) {
        for (const auto& s : specs)
            if (!got_names.count(s.name)) { err = "missing embedded template " + s.name; return false; }
        for (const auto& n : names)
            if (!expected.count(n)) { err = "unexpected embedded template " + n; return false; }
        err = "embedded name mismatch";
        return false;
    }
    for (const auto& s : specs) {
        if (!muse15_has_embedded_mme(s.name)) {
            err = "muse15_has_embedded_mme false for " + s.name;
            return false;
        }
        if (!muse15_has_mme_template(s.name)) {
            err = "muse15_has_mme_template false for " + s.name;
            return false;
        }
        try {
            const MmeTemplate t = muse15_load_mme_template(s.name);
            if (t.descs.empty() || t.engine_mask == 0 || t.signal_count == 0) {
                err = "empty/invalid template " + s.name;
                return false;
            }
            for (const auto& d : t.descs) {
                if (d.engine > 1 || d.act > 100000) { err = "invalid descriptor in " + s.name; return false; }
                if (s.a == DType::F8) {
                    const uint32_t bias = d.words[(0x298u - 8u) / 4u];
                    if ((bias & 0xfu) != 7u || ((bias >> 4) & 0xfu) != 7u) {
                        err = "FP8 bias != 7 in " + s.name;
                        return false;
                    }
                }
            }
            if (s.attention) {
                if (is_batch2_template(t)) {
                    if (t.descs.size() != 2 || t.descs[0].engine != 0 || t.descs[1].engine != 1) {
                        err = "invalid batch2 attention template " + s.name;
                        return false;
                    }
                    ++batch2_attn;
                } else {
                    ++attn_2d;
                }
            }
            ++resolved;
        } catch (const std::exception& e) {
            err = std::string("load ") + s.name + ": " + e.what();
            return false;
        }
    }
    return true;
}

int verify_main() {
    const auto specs = make_specs();
    std::printf("verify: embedded templates=%zu names=%zu lzss_payload=%u bytes base64=%u bytes\n",
                specs.size(), muse15_embedded_mme_count(),
                unsigned(muse15_mme_bundle_detail::kLzssBytes),
                unsigned(muse15_mme_bundle_detail::kBase64Bytes));
    std::string err;
    if (!muse15_verify_embedded_mme_bundle(&err)) {
        std::fprintf(stderr, "verify: LZSS/sparse bundle round-trip FAIL: %s\n", err.c_str());
        return 1;
    }
    std::printf("verify: LZSS/sparse bundle round-trip PASS\n");
    size_t resolved = 0, batch2_attn = 0, attn_2d = 0;
    if (!check_embedded_name_resolution(specs, resolved, batch2_attn, attn_2d, err)) {
        std::fprintf(stderr, "verify: embedded name resolution FAIL (%zu/%zu): %s\n", resolved, specs.size(),
                     err.c_str());
        return 1;
    }
    std::printf("verify: template name resolution PASS %zu/%zu (attention batch2=%zu, 2d=%zu)\n", resolved,
                specs.size(), batch2_attn, attn_2d);
    std::fflush(stdout);

    if (!DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "muse15_mme_capture --verify: DirectRuntime::ensure_scal_config() failed\n");
        return 2;
    }
    Device dev;
    Stream st(dev);
    {
        // Match the direct-engine constructor: one tiny Synapse graph launch primes the MME QMAN/MMU engines
        // before any raw descriptor is dispatched through SCAL.
        DeviceBuffer wb(dev, 1u << 20);
        st.zero(wb, 0, wb.size());
        st.synchronize();
        GraphBuilder g(dev);
        const auto a = g.input("a", DType::BF16, {16, 16});
        const auto b = g.input("b", DType::BF16, {16, 16});
        const auto m = g.temp("m", DType::BF16, {16, 16});
        const auto o = g.input("o", DType::BF16, {16, 16});
        g.gemm(a, b, m, false, true);
        g.op("silu_fwd_bf16", {m}, {o});
        auto r = g.compile("muse15_mme_verify_warmup");
        std::vector<Binding> bs = {{"a", &wb, 0}, {"b", &wb, 4096}, {"o", &wb, 8192}};
        r->enqueue(st, bs);
        st.synchronize();
    }
    DirectRuntime rt(dev);
    rt.set_options(DirectRuntime::Options{.spin_wait = true, .mme_diff = true, .pdma_patches = true});

    HostBuffer hb(dev, 32ull << 20);
    const uint64_t chunk_elems = 2ull << 20;  // 4 MiB for BF16, 2 MiB for F8
    std::map<std::pair<DType, uint32_t>, std::unique_ptr<PatternSource>> patterns;
    for (DType dt : {DType::BF16, DType::F8}) {
        for (uint32_t role = 0; role < 4; ++role) {
            const uint64_t elems = (dt == DType::BF16) ? chunk_elems : (chunk_elems * 2ull);
            patterns.emplace(std::make_pair(dt, role), std::make_unique<PatternSource>(dev, dt, elems, role));
        }
    }
    std::map<BufKey, std::unique_ptr<DeviceBuffer>> input_cache;
    int passed = 0, failed = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t si = 0; si < specs.size(); ++si) {
        const GemmSpec& s = specs[si];
        try {
            const MmeTemplate t = muse15_load_mme_template(s.name);
            const uint64_t a_elems = s.M * s.K;
            const uint64_t b_elems = s.tb ? s.N * s.K : s.K * s.N;
            const uint64_t c_elems = s.M * s.N;
            const uint64_t c_bytes = c_elems * dtype_bytes(s.out);
            const PatternSource& pat_a0 = *patterns.at({s.a, 0});
            const PatternSource& pat_b0 = *patterns.at({s.b, 1});
            const bool attn = s.attention;
            const bool use_pair = attn && is_batch2_template(t);

            if (!attn) {
                DeviceBuffer& da = get_input_buffer(dev, st, pat_a0, input_cache, a_elems, 0);
                DeviceBuffer& db = get_input_buffer(dev, st, pat_b0, input_cache, b_elems, 1);
                DeviceBuffer dc(dev, c_bytes);
                DirectPlan plan(rt);
                plan.add_mme(t, da.address(), db.address(), dc.address());
                plan.prepare();
                plan.run();
                std::string out_err;
                double max_abs = 0.0, max_rel = 0.0;
                const auto samples = make_cpu_samples(s, pat_a0, pat_b0, 0, 1);
                const bool ok = verify_output(dc, s, samples, st, hb, out_err, max_abs, max_rel);
                std::printf("[%s] %-26s desc=%zu mode=add_mme samples=%zu", ok ? "PASS" : "FAIL", s.name.c_str(),
                            t.descs.size(), samples.size());
                if (!ok) std::printf(" err=%s", out_err.c_str());
                std::printf("\n");
                std::fflush(stdout);
                if (ok) ++passed; else ++failed;
            } else {
                const PatternSource& pat_a1 = *patterns.at({s.a, 2});
                const PatternSource& pat_b1 = *patterns.at({s.b, 3});
                DeviceBuffer& da0 = get_input_buffer(dev, st, pat_a0, input_cache, a_elems, 0);
                DeviceBuffer& db0 = get_input_buffer(dev, st, pat_b0, input_cache, b_elems, 1);
                DeviceBuffer& da1 = get_input_buffer(dev, st, pat_a1, input_cache, a_elems, 2);
                DeviceBuffer& db1 = get_input_buffer(dev, st, pat_b1, input_cache, b_elems, 3);
                DeviceBuffer dc0(dev, c_bytes), dc1(dev, c_bytes);
                DirectPlan plan(rt);
                if (use_pair) {
                    plan.add_mme_pair(t, da0.address(), db0.address(), dc0.address(),
                                      da1.address(), db1.address(), dc1.address());
                } else {
                    plan.add_mme(t, da0.address(), db0.address(), dc0.address());
                    plan.add_mme(t, da1.address(), db1.address(), dc1.address());
                }
                plan.prepare();
                plan.run();
                std::string out_err;
                double ma0 = 0.0, mr0 = 0.0, ma1 = 0.0, mr1 = 0.0;
                const auto samples0 = make_cpu_samples(s, pat_a0, pat_b0, 0, 1);
                const auto samples1 = make_cpu_samples(s, pat_a1, pat_b1, 2, 3);
                const bool ok0 = verify_output(dc0, s, samples0, st, hb, out_err, ma0, mr0);
                std::string err1;
                const bool ok1 = ok0 && verify_output(dc1, s, samples1, st, hb, err1, ma1, mr1);
                if (!ok0) out_err = "head0: " + out_err;
                else if (!ok1) out_err = "head1: " + err1;
                const bool ok = ok0 && ok1;
                std::printf("[%s] %-26s desc=%zu mode=%s samples=%zu/%zu", ok ? "PASS" : "FAIL", s.name.c_str(),
                            t.descs.size(), use_pair ? "add_mme_pair" : "mme_heads(2xadd_mme)", samples0.size(),
                            samples1.size());
                if (!ok) std::printf(" err=%s", out_err.c_str());
                std::printf("\n");
                std::fflush(stdout);
                if (ok) ++passed; else ++failed;
            }
        } catch (const std::exception& e) {
            std::printf("[FAIL] %-26s exception: %s\n", s.name.c_str(), e.what());
            std::fflush(stdout);
            ++failed;
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("verify: live hardware PASS=%d/%zu FAIL=%d in %.1f s | templates=%zu lzss_roundtrip=PASS "
                "bundle_lzss=%u bytes bundle_base64=%u bytes\n",
                passed, specs.size(), failed, secs, specs.size(),
                unsigned(muse15_mme_bundle_detail::kLzssBytes),
                unsigned(muse15_mme_bundle_detail::kBase64Bytes));
    std::fflush(stdout);
    return failed == 0 && passed == int(specs.size()) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string emit;
        std::string filter;
        bool capture = false;
        bool verify = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--capture") capture = true;
            else if (a == "--verify") verify = true;
            else if (a == "--emit-bundle" && i + 1 < argc) emit = argv[++i];
            else if (a == "--capture-cpp" && i + 1 < argc) { capture = true; emit = argv[++i]; }
            else if (a == "--filter" && i + 1 < argc) filter = argv[++i];
            else if (a == "--help" || a == "-h") {
                std::printf("usage: %s --capture --emit-bundle <header_path> [--filter <substr>]\n"
                            "       %s --verify\n", argv[0], argv[0]);
                return 0;
            } else {
                std::fprintf(stderr, "muse15_mme_capture: unknown argument '%s'\n", a.c_str());
                return 2;
            }
        }
        if (verify) return verify_main();
        if (capture) {
            if (emit.empty()) {
                std::fprintf(stderr, "muse15_mme_capture: --capture requires --emit-bundle <header_path>\n");
                return 2;
            }
            ensure_capture_launch_env(argc, argv);
            return capture_main(emit, filter);
        }
        std::fprintf(stderr, "usage: %s --capture --emit-bundle <header_path> [--filter <substr>]\n"
                             "       %s --verify\n", argv[0], argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "muse15_mme_capture: exception: %s\n", e.what());
        return 2;
    }
}
