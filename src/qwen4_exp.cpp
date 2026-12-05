// Qwen3.8-Flash-Next NVFP4 (Qwen4ExpForConditionalGeneration) engine on Gaudi2.
#include "g2e/qwen4_exp.hpp"
#include "g2e/qwen4_exp_direct.hpp"
#include "g2e/qwen4_dflash2.hpp"
#include "g2e/gdn.hpp"
#include "g2e/numeric.hpp"

#include <perf_lib_layer_params.h>
#include <synapse_common_types.hpp>
#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>

namespace g2e {

namespace {

void output(GraphBuilder& g, const std::string& name, TensorId src) {
    const auto d = g.desc(src);
    const auto out = g.input(name, d.dtype, d.shape);
    g.op("identity", {src}, {out});
}

std::string Lw(uint32_t i, const char* part) { return "L" + std::to_string(i) + "." + part; }
constexpr float kMaskNeg = -1e30f;

float e4m3fn_to_f32(uint8_t v) {
    const uint32_t s = v >> 7;
    const uint32_t e = (v >> 3) & 15u;
    const uint32_t m = v & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    float x;
    if (e == 0u) x = (float(m) / 8.0f) * std::ldexp(1.0f, -6);
    else x = (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, int(e) - 7);
    return s ? -x : x;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------- Config
Qwen4ExpConfig Qwen4ExpConfig::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    if (j.value("model_type", std::string()) != "qwen4_exp")
        throw std::runtime_error("qwen4_exp: pack " + pack.path() + " is not a qwen4_exp pack");
    const auto& c = j.at("config");
    Qwen4ExpConfig k;
    k.layers = j.at("layers");
    k.hidden = c.at("hidden_size");
    k.hc_count = c.value("hc_count", 4u);
    k.hc_lowrank = c.value("hc_lowrank", 320u);
    k.vocab = c.at("vocab_size");
    k.heads = c.at("num_attention_heads");
    k.kv_heads = c.at("num_key_value_heads");
    k.head_dim = c.at("head_dim");
    const auto& rp = c.at("rope_parameters");
    k.rope_theta = rp.at("rope_theta");
    const double prf = rp.value("partial_rotary_factor", 0.25);
    k.rotary_dim = uint32_t(std::lround(k.head_dim * prf));
    if (rp.contains("mrope_section") && rp.at("mrope_section").is_array()) {
        k.mrope_section.clear();
        for (const auto& s : rp.at("mrope_section")) k.mrope_section.push_back(s.get<uint32_t>());
    }
    k.indexer_heads = c.value("indexer_n_heads", 4u);
    k.indexer_kv_heads = c.value("indexer_kv_heads", 1u);
    k.indexer_dim = c.value("indexer_head_dim", 128u);
    k.indexer_compress = c.value("indexer_compress_ratio", 4u);
    k.indexer_budget = c.value("indexer_budget", 2048u);
    k.lin_k_heads = c.at("linear_num_key_heads");
    k.lin_v_heads = c.at("linear_num_value_heads");
    k.lin_k_dim = c.at("linear_key_head_dim");
    k.lin_v_dim = c.at("linear_value_head_dim");
    k.conv_kernel = c.at("linear_conv_kernel_dim");
    k.experts = c.at("num_experts");
    k.topk = c.at("num_experts_per_tok");
    k.moe_inter = c.at("moe_intermediate_size");
    k.shared_inter = c.value("shared_expert_intermediate_size", k.moe_inter);
    k.eps = c.value("rms_norm_eps", 1e-6f);
    if (j.contains("eos_token_id")) {
        const auto& e = j.at("eos_token_id");
        if (e.is_array() && !e.empty()) k.eos_token_id = e[0].get<int32_t>();
        else if (e.is_number_integer()) k.eos_token_id = e.get<int32_t>();
    }
    k.image_token_id = j.value("image_token_id", 248056);
    k.vision_start_id = j.value("vision_start_token_id", 248053);
    k.vision_end_id = j.value("vision_end_token_id", 248054);

    for (const auto& lk : j.at("layer_kinds")) {
        const auto s = lk.get<std::string>();
        if (s == "full_attention" || s == "indexed_attention") k.is_qsa.push_back(true);
        else if (s == "linear_attention") k.is_qsa.push_back(false);
        else throw std::runtime_error("qwen4_exp: unsupported layer_kind '" + s + "'");
    }
    if (k.is_qsa.size() != k.layers) throw std::runtime_error("qwen4_exp: layer_kinds count mismatch");

    if (j.contains("ple") && !j.at("ple").is_null()) {
        const auto& p = j.at("ple");
        k.ple.enabled = true;
        k.ple.layer_idx = p.at("layer_idx");
        k.ple.shard_rows = p.at("shard_rows");
        k.ple.num_shards = p.at("num_shards");
        k.ple.head_dim = p.at("head_dim");
        k.ple.ngram_size = p.at("ngram_size");
        k.ple.heads_per_ngram = p.at("heads_per_ngram");
        k.ple.embed_dim = p.at("ple_embed_dim");
        k.ple.conv_kernel = p.at("ple_conv_kernel_size");
        k.ple.weight_scale = p.at("weight_scale");
        k.ple.eos_token_id = p.at("eos_token_id");
        for (const auto& x : p.at("layer_multipliers")) k.ple.multipliers.push_back(x.get<int64_t>());
        for (const auto& x : p.at("ngram_heads_offsets")) k.ple.head_offsets.push_back(x.get<int64_t>());
        for (const auto& x : p.at("ngram_heads_vocab_sizes")) k.ple.head_vocab_sizes.push_back(x.get<int64_t>());
        if (p.contains("shard_files") && p.at("shard_files").is_array()) {
            for (const auto& x : p.at("shard_files")) k.ple.shard_files.push_back(x.get<std::string>());
        }
    }
    if (k.hc_count != 4 || k.hidden != 2560 || k.head_dim != 256 || k.rotary_dim != 64 ||
        k.experts != 512 || k.topk != 10 || k.moe_inter != 640 || k.indexer_compress != 4)
        throw std::runtime_error("qwen4_exp: unexpected model geometry");
    return k;
}

// ------------------------------------------------------------------------------------------------------------- PleTable
PleTable::~PleTable() {
    for (auto& f : files_) {
        if (f.addr && f.addr != MAP_FAILED) ::munmap(f.addr, f.size);
        if (f.fd >= 0) ::close(f.fd);
    }
}

void PleTable::open(const std::string& model_dir, const Qwen4ExpConfig::PleConfig& cfg) {
    cfg_ = cfg;
    if (!cfg_.enabled) return;
    for (uint32_t v = 0; v < 256; ++v)
        lut_bf16_[v] = to_bf16(e4m3fn_to_f32(uint8_t(v)) * cfg_.weight_scale);

    shards_.assign(cfg_.num_shards, nullptr);
    namespace fs = std::filesystem;
    std::vector<std::string> ple_files;
    if (!cfg_.shard_files.empty()) {
        for (const auto& fn : cfg_.shard_files) {
            const auto full = (fs::path(model_dir) / fn).string();
            if (!fs::exists(full))
                throw std::runtime_error("ple: missing shard file " + full);
            ple_files.push_back(full);
        }
    } else {
        for (const auto& ent : fs::directory_iterator(model_dir)) {
            const auto fn = ent.path().filename().string();
            if (fn.rfind("model-plefp8-", 0) == 0 && fn.size() > 12 && fn.ends_with(".safetensors"))
                ple_files.push_back(ent.path().string());
        }
        std::sort(ple_files.begin(), ple_files.end());
    }
    if (ple_files.empty())
        throw std::runtime_error("ple: no PLE safetensors files found in " + model_dir);

    const bool preload = !(std::getenv("G2E_PLE_PRELOAD") && std::string(std::getenv("G2E_PLE_PRELOAD")) == "0");
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t mapped_bytes = 0;

    if (preload) {
        // Parse only the tiny safetensors headers first so we allocate & read ONLY the PLE n-gram shard bytes
        // into one hugepage-backed anonymous Host RAM buffer (zero wasted RAM on non-PLE tensors, zero SMB faults!).
        struct ShardJob { uint32_t sid; size_t fidx; uint64_t foff; uint64_t len; uint64_t dst_off; };
        std::vector<ShardJob> jobs;
        jobs.reserve(cfg_.num_shards);
        uint64_t total_ple_bytes = 0;
        for (size_t i = 0; i < ple_files.size(); ++i) {
            const int fd = ::open(ple_files[i].c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("ple: cannot open shard file " + ple_files[i]);
            uint64_t hlen = 0;
            if (::pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > (64ull << 20)) {
                ::close(fd);
                throw std::runtime_error("ple: bad safetensors header in " + ple_files[i]);
            }
            std::string hbuf(size_t(hlen), '\0');
            if (::pread(fd, hbuf.data(), size_t(hlen), 8) != ssize_t(hlen)) {
                ::close(fd);
                throw std::runtime_error("ple: failed reading header of " + ple_files[i]);
            }
            ::close(fd);
            const auto hdr = nlohmann::json::parse(hbuf);
            const uint64_t data0 = 8 + hlen;
            for (auto it = hdr.begin(); it != hdr.end(); ++it) {
                const auto& name = it.key();
                const auto pos = name.find(".shard_");
                if (pos == std::string::npos || !name.ends_with(".weight")) continue;
                const auto num_str = name.substr(pos + 7, name.size() - (pos + 7) - 7);
                const uint32_t sid = uint32_t(std::stoul(num_str));
                if (sid < shards_.size()) {
                    const uint64_t a = it.value().at("data_offsets").at(0).get<uint64_t>();
                    const uint64_t b = it.value().at("data_offsets").at(1).get<uint64_t>();
                    const uint64_t len = b - a;
                    const uint64_t dst_off = (total_ple_bytes + 63ull) & ~63ull;
                    jobs.push_back({sid, i, data0 + a, len, dst_off});
                    total_ple_bytes = dst_off + len;
                }
            }
        }
        const size_t alloc_sz = size_t((total_ple_bytes + 4095ull) & ~4095ull);
        void* ram_base = ::mmap(nullptr, alloc_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ram_base == MAP_FAILED)
            throw std::runtime_error("ple: anonymous Host RAM mmap failed (" +
                                     std::to_string(alloc_sz >> 20) + " MiB)");
#ifdef MADV_HUGEPAGE
        ::madvise(ram_base, alloc_sz, MADV_HUGEPAGE);
#endif
        files_.push_back({-1, ram_base, alloc_sz});
        mapped_bytes = alloc_sz;

        std::atomic<size_t> next_job{0};
        std::atomic<bool> failed{false};
        std::string err_msg;
        const size_t nthreads = std::min<size_t>(8, std::max<size_t>(1, jobs.size()));
        std::vector<std::thread> workers;
        for (size_t t = 0; t < nthreads; ++t) {
            workers.emplace_back([&]() {
                std::vector<int> fds(ple_files.size(), -1);
                while (!failed.load(std::memory_order_relaxed)) {
                    const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= jobs.size()) break;
                    const auto& j = jobs[ji];
                    int& fd = fds[j.fidx];
                    if (fd < 0) {
                        fd = ::open(ple_files[j.fidx].c_str(), O_RDONLY);
                        if (fd < 0) { failed = true; err_msg = "cannot open " + ple_files[j.fidx]; break; }
                    }
                    auto* dst = static_cast<uint8_t*>(ram_base) + j.dst_off;
                    uint64_t done = 0;
                    constexpr uint64_t kChunk = 16ull << 20;
                    while (done < j.len) {
                        const ssize_t n = ::pread(fd, dst + done, size_t(std::min(kChunk, j.len - done)),
                                                  off_t(j.foff + done));
                        if (n <= 0) { failed = true; err_msg = "pread failed on " + ple_files[j.fidx]; break; }
                        done += uint64_t(n);
                    }
                    if (!failed.load(std::memory_order_relaxed)) shards_[j.sid] = dst;
                }
                for (int fd : fds) if (fd >= 0) ::close(fd);
            });
        }
        for (auto& w : workers) w.join();
        if (failed) throw std::runtime_error("ple: Host RAM preload failed: " + err_msg);
    } else {
        for (const auto& path : ple_files) {
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("qwen4_exp: cannot open PLE shard " + path);
            struct stat st{};
            if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("qwen4_exp: fstat failed on " + path); }
            const size_t sz = size_t(st.st_size);
            void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
            if (addr == MAP_FAILED) { ::close(fd); throw std::runtime_error("qwen4_exp: mmap failed on " + path); }
            ::madvise(addr, sz, MADV_RANDOM);
            files_.push_back({fd, addr, sz});
            mapped_bytes += sz;

            const auto* base = static_cast<const uint8_t*>(addr);
            uint64_t hlen = 0;
            std::memcpy(&hlen, base, 8);
            const auto hdr = nlohmann::json::parse(reinterpret_cast<const char*>(base + 8),
                                                   reinterpret_cast<const char*>(base + 8 + hlen));
            const uint64_t data0 = 8 + hlen;
            for (auto it = hdr.begin(); it != hdr.end(); ++it) {
                const auto& name = it.key();
                const auto pos = name.find(".shard_");
                if (pos == std::string::npos || !name.ends_with(".weight")) continue;
                const auto num_str = name.substr(pos + 7, name.size() - (pos + 7) - 7);
                const uint32_t sid = uint32_t(std::stoul(num_str));
                if (sid < shards_.size()) {
                    const uint64_t off = it.value().at("data_offsets").at(0).get<uint64_t>();
                    shards_[sid] = base + data0 + off;
                }
            }
        }
    }
    for (uint32_t s = 0; s < cfg_.num_shards; ++s) {
        if (!shards_[s]) throw std::runtime_error("qwen4_exp: missing PLE shard_" + std::to_string(s));
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (preload) {
        std::fprintf(stderr, "[qwen4_exp] loaded %zu PLE FP8 files into Host RAM (%u shards, %.2f GiB in %.1f s, %.2f GiB/s)\n",
                     ple_files.size(), cfg_.num_shards, double(mapped_bytes) / double(1ull << 30),
                     secs, (double(mapped_bytes) / double(1ull << 30)) / std::max(secs, 0.01));
    } else {
        std::fprintf(stderr, "[qwen4_exp] mmap'd %zu PLE FP8 files (%u shards, %.2f GiB Host RAM, preload=0)\n",
                     ple_files.size(), cfg_.num_shards, double(mapped_bytes) / double(1ull << 30));
    }
}

void PleTable::lookup(std::span<const int32_t> tokens, std::array<int64_t, 2>& ctx, uint16_t* dst_bf16) const {
    const size_t T = tokens.size();
    const size_t H = T + 2;
    std::vector<int64_t> hist(H), s0(H), s1(H), s2(H);
    hist[0] = ctx[0];
    hist[1] = ctx[1];
    for (size_t t = 0; t < T; ++t) hist[2 + t] = int64_t(tokens[t]);
    ctx[0] = hist[T];
    ctx[1] = hist[T + 1];

    const int64_t eos = cfg_.eos_token_id;
    int64_t prev_eos = -1;
    for (size_t p = 0; p < H; ++p) {
        const int64_t seg_start = prev_eos + 1;
        const int64_t pos_in_seg = int64_t(p) - seg_start;
        s0[p] = hist[p];
        s1[p] = (pos_in_seg >= 1 && p >= 1) ? hist[p - 1] : eos;
        s2[p] = (pos_in_seg >= 2 && p >= 2) ? hist[p - 2] : eos;
        if (hist[p] == eos) prev_eos = int64_t(p);
    }

    const int64_t m0 = cfg_.multipliers[0], m1 = cfg_.multipliers[1], m2 = cfg_.multipliers[2];
    const uint64_t srows = cfg_.shard_rows;
    const uint32_t hdim = cfg_.head_dim;
    const uint32_t edim = cfg_.embed_dim;
    const uint32_t nheads = uint32_t(cfg_.head_vocab_sizes.size());

    const auto run_range = [&](size_t t_beg, size_t t_end) {
        for (size_t t = t_beg; t < t_end; ++t) {
            const size_t p = t + 2;
            const uint64_t v0 = uint64_t(s0[p]) * uint64_t(m0);
            const uint64_t v1 = uint64_t(s1[p]) * uint64_t(m1);
            const uint64_t v2 = uint64_t(s2[p]) * uint64_t(m2);
            const int64_t mix2 = static_cast<int64_t>(v0 ^ v1);
            const int64_t mix3 = static_cast<int64_t>((v0 ^ v1) ^ v2);
            uint16_t* row_out = dst_bf16 + t * edim;
            for (uint32_t h = 0; h < nheads; ++h) {
                const int64_t mix = (h < cfg_.heads_per_ngram) ? mix2 : mix3;
                const int64_t vsz = cfg_.head_vocab_sizes[h];
                int64_t rem = mix % vsz;
                if (rem < 0) rem += vsz;
                const uint64_t gid = uint64_t(rem + cfg_.head_offsets[h]);
                const uint64_t sh = gid / srows;
                const uint64_t r = gid % srows;
                const uint8_t* src = shards_[sh] + r * hdim;
                uint16_t* dst = row_out + h * hdim;
                for (uint32_t d = 0; d < hdim; ++d) dst[d] = lut_bf16_[src[d]];
            }
        }
    };

    if (T >= 128) {
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t nthr = std::min<size_t>(std::min<size_t>(16, hw), (T + 31) / 32);
        if (nthr > 1) {
            std::vector<std::thread> workers;
            workers.reserve(nthr - 1);
            const size_t chunk = (T + nthr - 1) / nthr;
            for (size_t w = 1; w < nthr; ++w) {
                const size_t tb = w * chunk;
                if (tb >= T) break;
                const size_t te = std::min(T, tb + chunk);
                workers.emplace_back(run_range, tb, te);
            }
            run_range(0, std::min(T, chunk));
            for (auto& w : workers) w.join();
            return;
        }
    }
    run_range(0, T);
}

void PleTable::lookup_tree(std::span<const int32_t> tokens, std::span<const int32_t> par,
                           const std::array<int64_t, 2>& ctx, uint16_t* dst_bf16) const {
    const size_t T = tokens.size();
    const int64_t eos = cfg_.eos_token_id;
    const int64_t m0 = cfg_.multipliers[0], m1 = cfg_.multipliers[1], m2 = cfg_.multipliers[2];
    const uint64_t srows = cfg_.shard_rows;
    const uint32_t hdim = cfg_.head_dim, edim = cfg_.embed_dim;
    const uint32_t nheads = uint32_t(cfg_.head_vocab_sizes.size());
    for (size_t t = 0; t < T; ++t) {
        const int64_t v0_tok = int64_t(tokens[t]);
        const int32_t p1 = par[t];
        const int64_t raw1 = (p1 >= 0) ? int64_t(tokens[size_t(p1)]) : ctx[1];
        const int32_t p2 = (p1 >= 0) ? par[size_t(p1)] : -2;
        const int64_t raw2 = (p2 >= 0) ? int64_t(tokens[size_t(p2)]) : (p2 == -1 ? ctx[1] : ctx[0]);
        const int64_t t0 = v0_tok;
        const int64_t t1 = (raw1 == eos) ? eos : raw1;
        const int64_t t2 = (raw1 == eos || raw2 == eos) ? eos : raw2;
        const uint64_t u0 = uint64_t(t0) * uint64_t(m0);
        const uint64_t u1 = uint64_t(t1) * uint64_t(m1);
        const uint64_t u2 = uint64_t(t2) * uint64_t(m2);
        const int64_t mix2 = static_cast<int64_t>(u0 ^ u1);
        const int64_t mix3 = static_cast<int64_t>((u0 ^ u1) ^ u2);
        uint16_t* row_out = dst_bf16 + t * edim;
        for (uint32_t h = 0; h < nheads; ++h) {
            const int64_t mix = (h < cfg_.heads_per_ngram) ? mix2 : mix3;
            const int64_t vsz = cfg_.head_vocab_sizes[h];
            int64_t rem = mix % vsz;
            if (rem < 0) rem += vsz;
            const uint64_t gid = uint64_t(rem + cfg_.head_offsets[h]);
            const uint64_t sh = gid / srows;
            const uint64_t r  = gid % srows;
            const uint8_t* src = shards_[sh] + r * hdim;
            uint16_t* dst = row_out + h * hdim;
            for (uint32_t d = 0; d < hdim; ++d) dst[d] = lut_bf16_[src[d]];
        }
    }
}

// ------------------------------------------------------------------------------------------------------------- Qwen4Exp
Qwen4Exp::Qwen4Exp(const Device& device, const Stream& stream, const WeightPack& weights,
                   const std::string& model_dir, uint32_t max_context, uint32_t max_slots, uint32_t init_cap)
    : dev_(device), stream_(stream), sync_ev_(device), w_(weights), cfg_(Qwen4ExpConfig::from_pack(weights)),
      max_ctx_(max_context), max_slots_(std::clamp(max_slots, 1u, 8u)), staging_(device, 64u << 20) {
    if (max_ctx_ % 256) throw std::invalid_argument("qwen4_exp: max_context must be a multiple of 256");
    cap_ = (init_cap == UINT32_MAX) ? max_ctx_ : std::min(init_cap, max_ctx_);
    if (cap_ % 256) throw std::invalid_argument("qwen4_exp: init_cap must be a multiple of 256");

    if (cfg_.ple.enabled && !model_dir.empty()) ple_.open(model_dir, cfg_.ple);

    gdn_idx_.assign(cfg_.layers, -1);
    qsa_idx_.assign(cfg_.layers, -1);
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.is_qsa[i]) qsa_idx_[i] = int(n_qsa_++);
        else gdn_idx_[i] = int(n_gdn_++);
    }

    // RoPE inverse frequencies (rotary_dim = 64 -> 32 freqs)
    const uint32_t r2 = cfg_.rotary_dim / 2;
    inv_freq_.resize(r2);
    for (uint32_t i = 0; i < r2; ++i)
        inv_freq_[i] = float(1.0 / std::pow(cfg_.rope_theta, double(2 * i) / double(cfg_.rotary_dim)));

    // Scratch buffers
    const uint64_t H = cfg_.hidden, HC = cfg_.hc_count, NH = cfg_.heads, D = cfg_.head_dim;
    for (int s = 0; s < 2; ++s) h_buf_[s] = DeviceBuffer(dev_, uint64_t(kMaxT) * HC * H * 2);
    ple_emb_ = DeviceBuffer(dev_, uint64_t(kMaxT) * H * 2);
    ids_ = DeviceBuffer(dev_, uint64_t(kMaxT) * 4);
    rows_ = DeviceBuffer(dev_, uint64_t(kMaxT) * 4);
    pos0_ = DeviceBuffer(dev_, 2048);  // up to 8 x 256B-aligned slot pos0 entries for prefill_batch
    cos_buf_ = DeviceBuffer(dev_, uint64_t(kMaxT) * r2 * 4);
    sin_buf_ = DeviceBuffer(dev_, uint64_t(kMaxT) * r2 * 4);
    mask_buf_ = DeviceBuffer(dev_, uint64_t(2048) * 2048 * 2);
    q_scr_ = DeviceBuffer(dev_, uint64_t(kMaxT) * NH * D * 2);
    gate_scr_ = DeviceBuffer(dev_, uint64_t(kMaxT) * NH * D * 2);
    idx_q_scr_ = DeviceBuffer(dev_, uint64_t(kMaxT) * cfg_.indexer_heads * cfg_.indexer_dim * 2);
    inj_scr_ = DeviceBuffer(dev_, uint64_t(kMaxT) * HC * 2);
    gdn_idx0_ = DeviceBuffer(dev_, 256);
    gdn_acc1_ = DeviceBuffer(dev_, 256);
    logits_ = DeviceBuffer(dev_, uint64_t(max_slots_) * cfg_.vocab * 4);
    argmax_buf_ = DeviceBuffer(dev_, 256);

    // Upload GDN single-token index constants (0, 1) and GDN chunk constants (C=8, 16, 32, 64)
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

    // Allocate active slot 0 states
    seqs_.resize(1);
    active_slot_ = 0;
    Seq s0;
    alloc_seq_states(s0, cap_);
    swap_seq(s0);
    reset();
    direct_ = std::make_unique<Qwen4ExpDirect>(*this);
    if (direct_->ready()) {
        // Trigger one tiny Synapse compute launch with BOTH TPC + MME (head_recipe on zeroed h_buf_[0],
        // zero KV/GDN/PLE state mutation) so Synapse initializes TPC & MME hardware contexts before
        // any cold-start T=1 Direct plan executes.
        stream_.zero(h_buf_[0], 0, uint64_t(cfg_.hc_hidden()) * 2);
        auto& rh = head_recipe(1, true);
        const std::vector<Binding> b = {
            {"h_in", &h_buf_[0], 0},
            w_.bind("final_hc.norm", "final_hc.norm"),
            w_.bind("final_hc.down", "final_hc.down"),
            w_.bind("final_hc.up",   "final_hc.up"),
            w_.bind("lm_head",       "lm_head"),
            {"logits_out", &logits_, 0},
            {"argmax_out", &argmax_buf_, 0},
        };
        enqueue(rh, b);
        stream_.synchronize();
        synapse_dirty_ = false;
        direct_->finish_init();
    }
}

Qwen4Exp::~Qwen4Exp() = default;
bool Qwen4Exp::direct_ready() const { return direct_ && direct_->ready(); }
bool Qwen4Exp::dflash2_ready() const { return dflash2_ && dflash2_->ready(); }

bool Qwen4Exp::is_fp8_only_dense_weight(const std::string& name) {
    auto ends_with = [&](const char* suf) {
        const size_t sl = std::strlen(suf);
        return name.size() >= sl && name.compare(name.size() - sl, sl, suf) == 0;
    };
    return ends_with(".gdn.qkvz") || ends_with(".gdn.out") ||
           ends_with(".attn.qkv_idx") || ends_with(".attn.o");
}

bool Qwen4Exp::attach_dflash2(const WeightPack& draft_pack) {
    if (!direct_ || !direct_->ready() || !direct_->runtime()) {
        std::fprintf(stderr, "[qwen4_exp] cannot attach DFlash2 (DirectRuntime not ready)\n");
        return false;
    }
    auto df = std::make_unique<Qwen4ExpDFlash2>(*this, *direct_->runtime(), draft_pack, uint32_t(seqs_.size()));
    if (!df->ready()) return false;
    const auto& tids = df->config().target_layer_ids;
    tap_idx_map_.assign(cfg_.layers, -1);
    for (size_t k = 0; k < tids.size(); ++k) {
        if (tids[k] < cfg_.layers) tap_idx_map_[tids[k]] = int(k);
    }
    if (!taps_dev_.address()) {
        taps_dev_ = DeviceBuffer(dev_, uint64_t(kMaxT + 8) * tids.size() * cfg_.hidden * 2);
    }
    dflash2_ = std::move(df);
    dflash2_->select_slot(active_slot_);
    direct_->clear_layer_plans();
    return true;
}

void Qwen4Exp::alloc_seq_states(Seq& s, uint32_t cap) {
    s.cap = cap;
    s.pos = 0;
    s.state_side = 0;
    s.ssm_side = 0;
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
            s.k_cache[qi] = DeviceBuffer(dev_, KV * cap * D * 2);
            s.v_cache[qi] = DeviceBuffer(dev_, KV * cap * D * 2);
            s.idx_blk_k[qi] = DeviceBuffer(dev_, uint64_t(cap / cfg_.indexer_compress) * ID * 2);
        }
        for (int side = 0; side < 2; ++side) {
            s.idx_tail_k[side][qi] = DeviceBuffer(dev_, uint64_t(cfg_.indexer_compress) * ID * 2);
            s.idx_tail_cs[side][qi] = DeviceBuffer(dev_, 2ull * 64 * 4);
        }
    }

    for (int side = 0; side < 2; ++side) {
        s.gdn_ssm[side].resize(n_gdn_);
        s.gdn_conv[side].resize(n_gdn_);
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        for (int side = 0; side < 2; ++side) {
            s.gdn_ssm[side][gi] = DeviceBuffer(dev_, HV * DV * DK * 4);
            s.gdn_conv[side][gi] = DeviceBuffer(dev_, (KC - 1) * Cg * 2);
        }
    }

    if (cfg_.ple.enabled) {
        for (int side = 0; side < 2; ++side)
            s.ple_conv[side] = DeviceBuffer(dev_, uint64_t(cfg_.ple_conv_state_len()) * HC_H * 2);
    }
}

void Qwen4Exp::swap_seq(Seq& s) {
    std::swap(k_cache_, s.k_cache);
    std::swap(v_cache_, s.v_cache);
    std::swap(idx_blk_k_, s.idx_blk_k);
    for (int side = 0; side < 2; ++side) {
        std::swap(idx_tail_k_[side], s.idx_tail_k[side]);
        std::swap(idx_tail_cs_[side], s.idx_tail_cs[side]);
        std::swap(gdn_ssm_[side], s.gdn_ssm[side]);
        std::swap(gdn_conv_[side], s.gdn_conv[side]);
        std::swap(ple_conv_[side], s.ple_conv[side]);
    }
    std::swap(ple_ctx_, s.ple_ctx);
    std::swap(pos_, s.pos);
    std::swap(cap_, s.cap);
    std::swap(state_side_, s.state_side);
    std::swap(ssm_side_, s.ssm_side);
    std::swap(mrope_delta_, s.mrope_delta);
}

void Qwen4Exp::reset() {
    pos_ = 0;
    state_side_ = 0;
    ssm_side_ = 0;
    mrope_delta_ = 0;
    ple_ctx_ = {cfg_.ple.eos_token_id, cfg_.ple.eos_token_id};
    for (int side = 0; side < 2; ++side) {
        for (auto& b : gdn_ssm_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : gdn_conv_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : idx_tail_k_[side]) stream_.zero(b, 0, b.size());
        for (auto& b : idx_tail_cs_[side]) stream_.zero(b, 0, b.size());
        if (ple_conv_[side].size()) stream_.zero(ple_conv_[side], 0, ple_conv_[side].size());
    }
    if (cap_ > 0) {
        for (auto& b : k_cache_) stream_.zero(b, 0, b.size());
        for (auto& b : v_cache_) stream_.zero(b, 0, b.size());
        for (auto& b : idx_blk_k_) stream_.zero(b, 0, b.size());
    }
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->reset_slot(active_slot_);
}

uint32_t Qwen4Exp::round_capacity(uint32_t rows) const {
    if (rows == 0) return 0;
    for (uint32_t c : {4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u})
        if (rows <= c) return std::min(c, max_ctx_);
    return max_ctx_;
}

uint64_t Qwen4Exp::kv_bytes_for(uint32_t capacity) const {
    const uint64_t kv = uint64_t(n_qsa_) * 2 * cfg_.kv_heads * capacity * cfg_.head_dim * 2;
    const uint64_t ik = uint64_t(n_qsa_) * (capacity / cfg_.indexer_compress) * cfg_.indexer_dim * 2;
    return kv + ik;
}

uint64_t Qwen4Exp::slot_kv(uint32_t slot) const {
    if (slot >= seqs_.size()) throw std::out_of_range("qwen4_exp: bad slot");
    return kv_bytes_for(slot == active_slot_ ? cap_ : seqs_[slot].cap);
}

uint64_t Qwen4Exp::kv_total() const {
    uint64_t tot = 0;
    for (uint32_t s = 0; s < seqs_.size(); ++s) tot += slot_kv(s);
    return tot;
}

uint32_t Qwen4Exp::slot_position(uint32_t slot) const {
    return slot == active_slot_ ? pos_ : seqs_.at(slot).pos;
}

uint32_t Qwen4Exp::slot_capacity(uint32_t slot) const {
    return slot == active_slot_ ? cap_ : seqs_.at(slot).cap;
}

uint32_t Qwen4Exp::add_slot(uint32_t capacity) {
    if (seqs_.size() >= max_slots_) throw std::runtime_error("qwen4_exp: max_slots reached");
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

void Qwen4Exp::select_slot(uint32_t slot) {
    if (slot >= seqs_.size()) throw std::out_of_range("qwen4_exp: bad slot");
    if (slot == active_slot_) return;
    swap_seq(seqs_[active_slot_]);
    active_slot_ = slot;
    swap_seq(seqs_[active_slot_]);
    if (dflash2_) dflash2_->select_slot(slot);
}

void Qwen4Exp::set_capacity(uint32_t capacity) {
    capacity = std::min(capacity, max_ctx_);
    if (capacity == cap_) return;
    if (capacity < pos_) throw std::invalid_argument("qwen4_exp: capacity < pos");
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (capacity == 0) {
            k_cache_[qi] = DeviceBuffer{};
            v_cache_[qi] = DeviceBuffer{};
            idx_blk_k_[qi] = DeviceBuffer{};
            continue;
        }
        DeviceBuffer nk(dev_, KV * capacity * D * 2);
        DeviceBuffer nv(dev_, KV * capacity * D * 2);
        DeviceBuffer ni(dev_, uint64_t(capacity / cfg_.indexer_compress) * ID * 2);
        stream_.zero(nk, 0, nk.size());
        stream_.zero(nv, 0, nv.size());
        stream_.zero(ni, 0, ni.size());
        if (pos_ > 0 && cap_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                stream_.copy(k_cache_[qi], h * cap_ * D * 2, nk, h * capacity * D * 2, uint64_t(pos_) * D * 2);
                stream_.copy(v_cache_[qi], h * cap_ * D * 2, nv, h * capacity * D * 2, uint64_t(pos_) * D * 2);
            }
            const uint64_t nb = pos_ / cfg_.indexer_compress;
            if (nb > 0) stream_.copy(idx_blk_k_[qi], 0, ni, 0, nb * ID * 2);
        }
        stream_.synchronize();
        k_cache_[qi] = std::move(nk);
        v_cache_[qi] = std::move(nv);
        idx_blk_k_[qi] = std::move(ni);
    }
    cap_ = capacity;
    if (cap_ == 0) pos_ = 0;
    if (direct_) direct_->on_slot_resized(active_slot_);
}

uint64_t Qwen4Exp::state_bytes(uint32_t pos) const {
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos / cfg_.indexer_compress;
    uint64_t tot = 0;
    tot += uint64_t(n_qsa_) * 2 * KV * pos * D * 2;            // K, V
    tot += uint64_t(n_qsa_) * nb * ID * 2;                     // idx_blk_k
    tot += uint64_t(n_qsa_) * (cfg_.indexer_compress * ID * 2 + 2ull * 64 * 4);  // idx_tail
    tot += uint64_t(n_gdn_) * (cfg_.lin_v_heads * cfg_.lin_v_dim * cfg_.lin_k_dim * 4 +
                               (cfg_.conv_kernel - 1) * cfg_.gdn_conv_channels() * 2);
    if (cfg_.ple.enabled) tot += uint64_t(cfg_.ple_conv_state_len()) * cfg_.hc_hidden() * 2;
    if (dflash2_) tot += dflash2_->state_bytes();
    return tot;
}

void Qwen4Exp::save_state(const HostBuffer& dst, uint64_t off, std::array<int64_t, 2>& ple_ctx_out,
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
        if (nb > 0) {
            const uint64_t bytes = nb * ID * 2;
            stream_.download(idx_blk_k_[qi], 0, dst, p, bytes); p += bytes;
        }
        stream_.download(idx_tail_k_[state_side_][qi], 0, dst, p, idx_tail_k_[state_side_][qi].size());
        p += idx_tail_k_[state_side_][qi].size();
        stream_.download(idx_tail_cs_[state_side_][qi], 0, dst, p, idx_tail_cs_[state_side_][qi].size());
        p += idx_tail_cs_[state_side_][qi].size();
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        stream_.download(gdn_ssm_[ssm_side_][gi], 0, dst, p, gdn_ssm_[ssm_side_][gi].size());
        p += gdn_ssm_[ssm_side_][gi].size();
        stream_.download(gdn_conv_[state_side_][gi], 0, dst, p, gdn_conv_[state_side_][gi].size());
        p += gdn_conv_[state_side_][gi].size();
    }
    if (cfg_.ple.enabled) {
        stream_.download(ple_conv_[state_side_], 0, dst, p, ple_conv_[state_side_].size());
        p += ple_conv_[state_side_].size();
    }
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->save_state(active_slot_, dst, p);
}

void Qwen4Exp::load_state(const HostBuffer& src, uint64_t off, uint32_t pos,
                          const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in) {
    if (pos > cap_) set_capacity(round_capacity(pos));
    pos_ = pos;
    state_side_ = 0;
    ssm_side_ = 0;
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
        if (nb > 0) {
            const uint64_t bytes = nb * ID * 2;
            stream_.upload(src, p, idx_blk_k_[qi], 0, bytes); p += bytes;
        }
        stream_.upload(src, p, idx_tail_k_[0][qi], 0, idx_tail_k_[0][qi].size());
        p += idx_tail_k_[0][qi].size();
        stream_.upload(src, p, idx_tail_cs_[0][qi], 0, idx_tail_cs_[0][qi].size());
        p += idx_tail_cs_[0][qi].size();
    }
    for (uint32_t gi = 0; gi < n_gdn_; ++gi) {
        stream_.upload(src, p, gdn_ssm_[0][gi], 0, gdn_ssm_[0][gi].size()); p += gdn_ssm_[0][gi].size();
        stream_.upload(src, p, gdn_conv_[0][gi], 0, gdn_conv_[0][gi].size());
        p += gdn_conv_[0][gi].size();
    }
    if (cfg_.ple.enabled) {
        stream_.upload(src, p, ple_conv_[0], 0, ple_conv_[0].size());
        p += ple_conv_[0].size();
    }
    stream_.synchronize();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->load_state(active_slot_, src, p, pos);
}

bool Qwen4Exp::save_state_host(uint8_t* dst, std::array<int64_t, 2>& ple_ctx_out,
                               int64_t& mrope_delta_out,
                               const std::function<bool()>& should_abort) const {
    ple_ctx_out = ple_ctx_;
    mrope_delta_out = mrope_delta_;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    const uint64_t half_cap = (staging_.size() / 2) & ~255ull;
    uint8_t* st_ptr = staging_.as<uint8_t>();
    struct CopySpan { uint64_t st_off, dst_off, bytes; };
    std::vector<CopySpan> spans;
    spans.reserve(128);
    std::thread copy_thr;
    struct Joiner {
        std::thread& t;
        ~Joiner() { if (t.joinable()) t.join(); }
    } joiner{copy_thr};

    int cur = 0;
    uint64_t cur_off = 0, p = 0;
    bool aborted = false;
    auto flush = [&]() -> bool {
        if (spans.empty()) return true;
        stream_.synchronize();
        if (copy_thr.joinable()) copy_thr.join();
        if (should_abort && should_abort()) {
            spans.clear();
            cur_off = 0;
            aborted = true;
            return false;
        }
        auto batch = std::move(spans);
        spans.clear();
        spans.reserve(128);
        copy_thr = std::thread([dst, st_ptr, b = std::move(batch)]() {
            for (const auto& sp : b) std::memcpy(dst + sp.dst_off, st_ptr + sp.st_off, sp.bytes);
        });
        cur = 1 - cur;
        cur_off = 0;
        return true;
    };
    auto pull = [&](const DeviceBuffer& src, uint64_t src_off, uint64_t bytes) -> bool {
        while (bytes > 0) {
            if (cur_off == half_cap) {
                if (!flush()) return false;
            }
            const uint64_t n = std::min(bytes, half_cap - cur_off);
            const uint64_t st_off = uint64_t(cur) * half_cap + cur_off;
            stream_.download(src, src_off, staging_, st_off, n);
            spans.push_back({st_off, p, n});
            cur_off += n;
            src_off += n;
            p += n;
            bytes -= n;
        }
        return true;
    };
    for (uint32_t qi = 0; qi < n_qsa_ && !aborted; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV && !aborted; ++h) {
                const uint64_t bytes = uint64_t(pos_) * D * 2;
                if (!pull(k_cache_[qi], h * cap_ * D * 2, bytes)) break;
                if (!pull(v_cache_[qi], h * cap_ * D * 2, bytes)) break;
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
    if (!aborted) flush();
    if (copy_thr.joinable()) copy_thr.join();
    synapse_dirty_ = false;
    if (aborted || (should_abort && should_abort())) return false;
    if (dflash2_) dflash2_->save_state_raw(active_slot_, dst + p);
    return true;
}

void Qwen4Exp::load_state_host(const uint8_t* src, uint32_t pos,
                               const std::array<int64_t, 2>& ple_ctx_in, int64_t mrope_delta_in) {
    if (pos > cap_) set_capacity(round_capacity(pos));
    pos_ = pos;
    state_side_ = 0;
    ssm_side_ = 0;
    ple_ctx_ = ple_ctx_in;
    mrope_delta_ = mrope_delta_in;
    const uint64_t KV = cfg_.kv_heads, D = cfg_.head_dim, ID = cfg_.indexer_dim;
    const uint64_t nb = pos_ / cfg_.indexer_compress;
    const uint64_t st_cap = staging_.size();
    uint8_t* st_ptr = staging_.as<uint8_t>();
    uint64_t st_off = 0, p = 0;
    auto flush = [&]() {
        if (st_off == 0) return;
        stream_.synchronize();
        st_off = 0;
    };
    auto push = [&](const DeviceBuffer& dst, uint64_t dst_off, uint64_t bytes) {
        while (bytes > 0) {
            if (st_off == st_cap) flush();
            const uint64_t n = std::min(bytes, st_cap - st_off);
            std::memcpy(st_ptr + st_off, src + p, n);
            stream_.upload(staging_, st_off, dst, dst_off, n);
            st_off += n;
            dst_off += n;
            p += n;
            bytes -= n;
        }
    };
    for (uint32_t qi = 0; qi < n_qsa_; ++qi) {
        if (pos_ > 0) {
            for (uint64_t h = 0; h < KV; ++h) {
                const uint64_t bytes = uint64_t(pos_) * D * 2;
                push(k_cache_[qi], h * cap_ * D * 2, bytes);
                push(v_cache_[qi], h * cap_ * D * 2, bytes);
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
    flush();
    synapse_dirty_ = false;
    if (dflash2_) dflash2_->load_state_raw(active_slot_, src + p, pos);
}

// ------------------------------------------------------------------------------------------------------------- Graph helpers
std::pair<TensorId, TensorId> Qwen4Exp::build_hc_read(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool fp8, bool hn_pre) {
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
        if (T >= 16) {
            d1 = o.temp(p + "d1", DType::BF16, {T, R});
            g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {d1});
        } else {
            d1 = o.silu(o.mul(d0, o.constant(0.25f, {1, 1}, p + "qtr", DType::BF16), p + "d4"), p + "d1");
        }
        u  = o.fp8_linear(d1, w_up, w_up_s, p + "u");
    } else {
        const auto w_down = g.input(p + "down", DType::BF16, {R, HC_H});
        const auto w_up   = g.input(p + "up",   DType::BF16, {HC_H, R});
        d0 = o.linear_bf16(hn, w_down, p + "d0");
        if (T >= 16) {
            d1 = o.temp(p + "d1", DType::BF16, {T, R});
            g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {d1});
        } else {
            d1 = o.silu(o.mul(d0, o.constant(0.25f, {1, 1}, p + "qtr", DType::BF16), p + "d4"), p + "d1");
        }
        u  = o.linear_bf16(d1, w_up, p + "u");
    }
    const auto x  = o.temp(p + "x", DType::BF16, {T, H});
    g.op("custom_q4e_hc_mix_bf16_gaudi2", {hn, u}, {x});

    TensorId inj = kNoTensor;
    if (with_inj) {
        const auto w_inj = g.input(p + "inj", DType::BF16, {HC, HC_H});
        inj = o.linear_bf16(hn, w_inj, p + "inj_raw");
    }
    return {x, inj};
}

Qwen4Exp::HcReadQ8 Qwen4Exp::build_hc_read_q8(Ops& o, const std::string& p, TensorId h, uint32_t T, bool with_inj, bool write_bf16, bool hn_pre) {
    auto& g = o.graph();
    const uint64_t HC_H = cfg_.hc_hidden(), R = cfg_.hc_lowrank, H = cfg_.hidden, HC = cfg_.hc_count;
    const auto w_down = g.input(p + "down", DType::BF16, {R, HC_H});
    const auto w_up   = g.input(p + "up",   DType::BF16, {HC_H, R});
    TensorId hn = kNoTensor;
    if (hn_pre) {
        hn = g.input("ahc_hn_in", DType::BF16, {T, HC_H});
    } else {
        const auto w_norm = g.input(p + "norm", DType::BF16, {HC_H});
        hn = o.temp(p + "hn", DType::BF16, {T, HC_H});
        const float eps = cfg_.eps;
        g.op("custom_q4e_hc_norm_bf16_gaudi2", {h, w_norm}, {hn}, &eps, sizeof(eps));
    }

    const auto d0 = o.linear_bf16(hn, w_down, p + "d0");
    const auto d1 = o.temp(p + "d1", DType::BF16, {T, R});
    g.op("custom_q4e_hc_silu_qtr_bf16_gaudi2", {d0}, {d1});
    const auto u = o.linear_bf16(d1, w_up, p + "u");

    const auto x    = o.temp(p + "x",    DType::BF16, {T, H});
    const auto x_f8 = o.temp(p + "x_f8", DType::F8,   {T, H});
    const auto x_sc = o.temp(p + "x_sc", DType::F32,  {T, 1});
    const int32_t wbf = write_bf16 ? 1 : 0;
    g.op("custom_q4e_hc_mix_q8_bf16_gaudi2", {hn, u}, {x, x_f8, x_sc}, &wbf, sizeof(wbf));

    TensorId inj = kNoTensor;
    if (with_inj) {
        const auto w_inj = g.input(p + "inj", DType::BF16, {HC, HC_H});
        inj = o.linear_bf16(hn, w_inj, p + "inj_raw");
    }
    return {x, x_f8, x_sc, inj};
}

TensorId Qwen4Exp::build_moe(Ops& o, const std::string& p, TensorId h, TensorId x, TensorId inj_raw, uint32_t T) {
    auto& g = o.graph();
    const uint64_t H = cfg_.hidden, F = cfg_.moe_inter, E = cfg_.experts, J = cfg_.topk, HC_H = cfg_.hc_hidden();

    const auto w_gate_sh = g.input(p + "gate_sh", DType::BF16, {E + 2 * F, H});
    const auto w_sh_gate = g.input(p + "sh_gate", DType::BF16, {1, H});
    const auto w_sh_dn   = g.input(p + "sh_dn",   DType::BF16, {H, F});
    const auto w13_wq    = g.input(p + "w13_wq",  DType::U8,   {E, H / 2, 2 * F});
    const auto w13_bs    = g.input(p + "w13_bs",  DType::F8,   {E, H / 16, 2 * F});
    const auto w13_g     = g.input(p + "w13_g",   DType::F32,  {E, 2});
    const auto w2_wq     = g.input(p + "w2_wq",   DType::U8,   {E, F / 2, H});
    const auto w2_bs     = g.input(p + "w2_bs",   DType::F8,   {E, F / 16, H});
    const auto w2_g      = g.input(p + "w2_g",    DType::F32,  {E});

    const auto gsh = o.linear_bf16(x, w_gate_sh, p + "gsh");
    const auto parts = o.split(gsh, 1, {E, F, F}, p + "gsh_sp");

    // Router: top-10 from 512 experts
    const auto idx = o.temp(p + "idx", DType::I32, {T, J});
    const auto rw  = o.temp(p + "rw",  DType::F32, {T, J});
    g.op("custom_q4e_route512_gaudi2", {parts[0]}, {idx, rw});

    // Routed NVFP4 experts
    const auto act = o.temp(p + "act", DType::BF16, {T, J, F});
    g.op("custom_q4e_moe_up_nvf4_gaudi2", {x, idx, w13_wq, w13_bs, w13_g}, {act});
    const auto ys  = o.temp(p + "ys",  DType::BF16, {T, J, H});
    g.op("custom_q4e_moe_dn_nvf4_gaudi2", {act, idx, w2_wq, w2_bs, w2_g}, {ys});

    // Shared expert
    const auto sh_act = o.mul(o.silu(parts[1], p + "sh_silu"), parts[2], p + "sh_mul");
    const auto sh_dn  = o.linear_bf16(sh_act, w_sh_dn, p + "sh_dn_out");
    const auto sh_g   = o.linear_bf16(x, w_sh_gate, p + "sh_g_raw");

    // Fused combine + shared gate + MLP HC injection
    const auto h_out = o.temp(p + "h_out", DType::BF16, {T, HC_H});
    g.op("custom_q4e_moe_combine_hc_bf16_gaudi2", {ys, rw, sh_dn, sh_g, h, inj_raw}, {h_out});
    return h_out;
}

// ------------------------------------------------------------------------------------------------------------- Recipes
Recipe& Qwen4Exp::embed_recipe(uint32_t T) {
    const std::string key = "q4e_embed_T" + std::to_string(T);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const auto emb = g.input("embed", DType::BF16, {cfg_.vocab, cfg_.hidden});
    const auto ids = g.input("ids", DType::I32, {T});
    const auto x0 = o.gather_rows(emb, ids, "x0");
    const auto h = o.concat({x0, x0, x0, x0}, 1, "h4");
    output(g, "h_out", h);
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::ple_recipe(uint32_t T, bool fp8) {
    const std::string key = "q4e_ple_T" + std::to_string(T) + (fp8 ? "_f8" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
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
        const auto key_w = g.input("ple.key_proj",   DType::F8,  {HC_H, H});
        const auto key_s = g.input("ple.key_proj.s", DType::F32, {HC_H});
        const auto val_w = g.input("ple.value_proj",   DType::F8,  {H, H});
        const auto val_s = g.input("ple.value_proj.s", DType::F32, {H});
        k_raw = o.fp8_linear(ple_emb, key_w, key_s, "pk");
        v     = o.fp8_linear(ple_emb, val_w, val_s, "pv");
    } else {
        const auto key_w = g.input("ple.key_proj",   DType::BF16, {HC_H, H});
        const auto val_w = g.input("ple.value_proj", DType::BF16, {H, H});
        k_raw = o.linear_bf16(ple_emb, key_w, "pk");
        v     = o.linear_bf16(ple_emb, val_w, "pv");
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

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::ple_batch_recipe(uint32_t B, uint32_t L_seq, bool fp8) {
    const std::string key = "q4e_ple_B" + std::to_string(B) + "x" + std::to_string(L_seq) + (fp8 ? "_f8" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t T_tot = uint64_t(B) * L_seq;
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), SL = cfg_.ple_conv_state_len();
    const auto h        = g.input("h_in", DType::BF16, {T_tot, HC_H});
    const auto ple_emb  = g.input("ple_emb", DType::BF16, {T_tot, H});
    const auto nk_w     = g.input("ple.norm_key", DType::BF16, {HC_H});
    const auto nq_w     = g.input("ple.norm_query", DType::BF16, {HC_H});
    const auto nc_w     = g.input("ple.norm_conv", DType::BF16, {HC_H});
    const auto conv_w   = g.input("ple.conv_w", DType::BF16, {cfg_.ple.conv_kernel, HC_H});

    const float eps = cfg_.eps;
    TensorId k_raw = kNoTensor, v = kNoTensor;
    if (fp8) {
        const auto key_w = g.input("ple.key_proj",   DType::F8,  {HC_H, H});
        const auto key_s = g.input("ple.key_proj.s", DType::F32, {HC_H});
        const auto val_w = g.input("ple.value_proj",   DType::F8,  {H, H});
        const auto val_s = g.input("ple.value_proj.s", DType::F32, {H});
        k_raw = o.fp8_linear(ple_emb, key_w, key_s, "pk");
        v     = o.fp8_linear(ple_emb, val_w, val_s, "pv");
    } else {
        const auto key_w = g.input("ple.key_proj",   DType::BF16, {HC_H, H});
        const auto val_w = g.input("ple.value_proj", DType::BF16, {H, H});
        k_raw = o.linear_bf16(ple_emb, key_w, "pk");
        v     = o.linear_bf16(ple_emb, val_w, "pv");
    }
    const auto kn = o.temp("pkn", DType::BF16, {T_tot, HC_H});
    const auto qn = o.temp("pqn", DType::BF16, {T_tot, HC_H});
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {k_raw, nk_w}, {kn}, &eps, sizeof(eps));
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {h, nq_w}, {qn}, &eps, sizeof(eps));

    const auto gv = o.temp("pgv", DType::BF16, {T_tot, HC_H});
    g.op("custom_q4e_ple_gate_bf16_gaudi2", {kn, qn, v}, {gv});

    const auto gvn = o.temp("pgvn", DType::BF16, {T_tot, HC_H});
    g.op("custom_q4e_hc_norm_bf16_gaudi2", {gv, nc_w}, {gvn}, &eps, sizeof(eps));

    const std::vector<uint64_t> spl(B, L_seq);
    const auto gvns = o.split(gvn, 0, spl, "pgvn_s");
    const auto gvs  = o.split(gv,  0, spl, "pgv_s");
    const auto hs   = o.split(h,   0, spl, "ph_s");
    std::vector<TensorId> hos;
    hos.reserve(B);
    for (uint32_t b = 0; b < B; ++b) {
        const std::string bs = std::to_string(b);
        const auto sin_b  = g.input("ple_state_in_"  + bs, DType::BF16, {SL, HC_H});
        const auto sout_b = g.input("ple_state_out_" + bs, DType::BF16, {SL, HC_H});
        const auto ho_b   = o.temp("pho_" + bs, DType::BF16, {L_seq, HC_H});
        g.op("custom_q4e_ple_conv_bf16_gaudi2", {gvns[b], gvs[b], hs[b], sin_b, conv_w}, {ho_b, sout_b});
        hos.push_back(ho_b);
    }
    output(g, "h_out", o.concat(hos, 0, "ph_cat"));
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::gdn_layer_recipe(uint32_t T, bool with_moe, bool fp8, bool hn_pre) {
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t HK = cfg_.lin_k_heads, HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t C = cfg_.gdn_conv_channels(), KC = cfg_.conv_kernel;
    const bool use_rocket = (T >= 64 && (T % 64) == 0 && KC == 4 && HV <= 64);
    const bool use_q8 = fp8 && use_rocket;
    static const bool f32_delta = (std::getenv("G2E_GDN_F32_DELTA") && std::string(std::getenv("G2E_GDN_F32_DELTA")) == "1");
    static const bool f32_ds    = (std::getenv("G2E_GDN_F32_DS") && std::string(std::getenv("G2E_GDN_F32_DS")) == "1");
    const std::string key = "q4e_gdn_T" + std::to_string(T) + (with_moe ? "" : "_nomoe_hn") + (fp8 ? "_f8" : "") +
                            (use_rocket ? (f32_delta ? "_r5f" : (f32_ds ? "_r5v4" : "_r5v5")) : "") +
                            (hn_pre ? "_ap" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);

    const auto h_in = g.input("h_in", DType::BF16, {T, HC_H});
    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor, inj_a = kNoTensor;
    if (use_q8) {
        const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T, true, true, hn_pre);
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

    TensorId qkvz = kNoTensor;
    if (use_q8) {
        const auto qkvz_w = g.input("gdn.qkvz",   DType::F8,  {C + HV * DV, H});
        const auto qkvz_s = g.input("gdn.qkvz.s", DType::F32, {C + HV * DV});
        qkvz = o.fp8_gemm(x_f8, x_sc, qkvz_w, qkvz_s, "qkvz");
    } else if (fp8) {
        const auto qkvz_w = g.input("gdn.qkvz",   DType::F8,  {C + HV * DV, H});
        const auto qkvz_s = g.input("gdn.qkvz.s", DType::F32, {C + HV * DV});
        qkvz = o.fp8_linear(x_a, qkvz_w, qkvz_s, "qkvz");
    } else {
        const auto qkvz_w = g.input("gdn.qkvz", DType::BF16, {C + HV * DV, H});
        qkvz = o.linear_bf16(x_a, qkvz_w, "qkvz");
    }
    const auto ba = o.linear_bf16(x_a, ba_w, "ba", DType::F32);
    TensorId gdec, beta;
    if (use_rocket) {
        gdec = o.temp("gdec", DType::F32, {T, HV});
        beta = o.temp("beta", DType::F32, {T, HV});
        g.op("custom_q4e_gdn_ba_prep_f32_gaudi2", {ba, dt_bias, neg_a}, {gdec, beta});
    } else {
        const auto bap = o.split(ba, 1, {HV, HV}, "ba_sp");
        const auto sp  = o.unary("softplus", o.add(bap[1], dt_bias, "adt"), "sp");
        gdec = o.mul(sp, neg_a, "gdec");
        beta = o.unary("sigmoid", bap[0], "beta");
    }

    TensorId y_a = kNoTensor, h_mid = kNoTensor;
    const float eps = cfg_.eps;
    if (use_rocket) {
        const auto conv_in  = g.input("conv_in",  DType::BF16, {KC - 1, C});
        const auto conv_out = g.input("conv_out", DType::BF16, {KC - 1, C});
        const auto ssm_in   = g.input("ssm_in",   DType::F32,  {HV, DV, DK});
        const uint32_t nc = T / 64;
        const auto qc = o.temp("fqc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
        const auto kc = o.temp("fkc", DType::BF16, {uint64_t(nc) * HK, 64, DK});
        const auto vc = o.temp("fvc", DType::BF16, {uint64_t(nc) * HV, 64, DV});
        g.op("custom_q4e_gdn_conv_qkvz_bf16_gaudi2", {qkvz, conv_in, conv_w}, {qc, kc, vc, conv_out});
        std::map<std::string, TensorId> csts;
        auto cst = [&](const std::string& nm, Shape sh) {
            const std::string k = "chunk64." + nm;
            if (auto it = csts.find(k); it != csts.end()) return it->second;
            return csts[k] = g.input(k, DType::F32, std::move(sh));
        };
        const auto [out_c, s_out] = g2e::gdn_chunks_fast(o, "fcks_", nc, {HK, HV, DK, DV, 1u},
                                                         cst, ssm_in, qc, kc, vc, gdec, beta);
        output(g, "ssm_out", s_out);
        if (fp8) {
            const auto gated_f8 = o.temp("gdn_gf8", DType::F8,  {T, HV * DV});
            const auto gated_sc = o.temp("gdn_gsc", DType::F32, {T, 1});
            struct { float eps; int32_t B; } np{eps, 1};
            g.op("custom_q4e_gdn_norm_sig_q8_gaudi2", {out_c, qkvz, norm_w}, {gated_f8, gated_sc}, &np, sizeof(np));
            const auto out_w = g.input("gdn.out",   DType::F8,  {H, HV * DV});
            const auto out_s = g.input("gdn.out.s", DType::F32, {H});
            y_a = o.fp8_gemm(gated_f8, gated_sc, out_w, out_s, "gdn_out");
        } else {
            const auto pz = o.split(qkvz, 1, {C, HV * DV}, "qkvz_sp");
            const auto core = o.reshape(o.transpose(o.reshape(out_c, {nc, HV, 64, DV}, "oc4"), {0, 2, 1, 3}, "oct"),
                                        {T, HV, DV}, "core");
            const auto gated = o.temp("gdn_gated", DType::BF16, {T, HV * DV});
            g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, pz[1], norm_w}, {gated}, &eps, sizeof(eps));
            const auto out_w = g.input("gdn.out", DType::BF16, {H, HV * DV});
            y_a = o.linear_bf16(gated, out_w, "gdn_out");
        }
    } else {
        const auto pz = o.split(qkvz, 1, {C, HV * DV}, "qkvz_sp");
        TensorId core;  // [T, HV, DV] BF16
        if (T == 1) {
            const auto decay = o.unary("exp", gdec, "decay");
            const auto conv_in  = g.input("conv_in",  DType::BF16, {1, KC - 1, C});
            const auto conv_out = g.input("conv_out", DType::BF16, {1, KC - 1, C});
            const auto idx0     = g.input("gdn_idx0", DType::I32,  {1});
            const auto acc1     = g.input("gdn_acc1", DType::I32,  {1});
            const auto ssm      = g.input("ssm_in",   DType::F32,  {1, HV, DV, DK});
            const auto yconv    = o.temp("yconv", DType::BF16, {1, C});
            g.op("flashinfer_gaudi_spec_conv_bf16_gaudi2", {pz[0], conv_in, conv_w, idx0, acc1}, {yconv, conv_out});
            core = o.temp("core", DType::BF16, {1, HV, DV});
            const auto beta_b = o.cast(beta, DType::BF16, "beta_b");
            g.op("flashinfer_gaudi_gdn_decode_packed_bf16_f32state_gaudi2", {ssm, yconv, decay, beta_b, idx0}, {core});
        } else {
            const auto conv_in = g.input("conv_in", DType::BF16, {KC - 1, C});
            const auto ssm_in  = g.input("ssm_in",  DType::F32,  {HV, DV, DK});
            const auto seq     = o.concat({conv_in, pz[0]}, 0, "cseq");
            output(g, "conv_out", o.split(seq, 0, {T, KC - 1}, "ctail")[1]);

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
            const auto q = o.mul(l2(qkv[0], HK, DK, "gq"),
                                 o.constant(float(1.0 / std::sqrt(double(DK))), {1}, "gqsc"), "gqs");
            const auto k = l2(qkv[1], HK, DK, "gk");
            const auto v = o.reshape(qkv[2], {T, HV, DV}, "gv");

            if (T >= 8 && (T & (T - 1)) == 0) {
                const uint32_t Cck = std::min<uint32_t>(T, 64u);
                std::map<std::string, TensorId> csts;
                auto cst = [&](const std::string& nm, Shape sh) {
                    const std::string key_c = "chunk" + std::to_string(Cck) + "." + nm;
                    if (auto it = csts.find(key_c); it != csts.end()) return it->second;
                    return csts[key_c] = g.input(key_c, DType::F32, std::move(sh));
                };
                const auto [core_f, s_out] = g2e::gdn_chunk(o, "ck_", Cck, {HK, HV, DK, DV},
                                                            cst, ssm_in, q, k, v, gdec, beta);
                output(g, "ssm_out", s_out);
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
                output(g, "ssm_out", S);
                core = o.cast(o.concat(outs, 0, "corecat"), DType::BF16, "core");
            }
        }
        const auto gated = o.temp("gdn_gated", DType::BF16, {T, HV * DV});
        g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, pz[1], norm_w}, {gated}, &eps, sizeof(eps));
        if (fp8) {
            const auto out_w = g.input("gdn.out",   DType::F8,  {H, HV * DV});
            const auto out_s = g.input("gdn.out.s", DType::F32, {H});
            y_a = o.fp8_linear(gated, out_w, out_s, "gdn_out");
        } else {
            const auto out_w = g.input("gdn.out", DType::BF16, {H, HV * DV});
            y_a = o.linear_bf16(gated, out_w, "gdn_out");
        }
    }
    // MLP HC read + NVFP4 MoE + MLP HC write (when !with_moe, fuse mhc.norm into hc_inject_norm -> pf_.hn!)
    if (with_moe) {
        if (h_mid == kNoTensor) {
            h_mid = o.temp("h_mid", DType::BF16, {T, HC_H});
            g.op("custom_q4e_hc_inject_bf16_gaudi2", {h_in, y_a, inj_a}, {h_mid});
        }
        const auto [x_m, inj_m] = build_hc_read(o, "mhc.", h_mid, T, true, false);
        const auto h_out = build_moe(o, "mlp.", h_mid, x_m, inj_m, T);
        output(g, "h_out", h_out);
    } else {
        const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
        h_mid = o.temp("h_mid", DType::BF16, {T, HC_H});
        const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
        output(g, "h_out", h_mid);
        output(g, "hn_out", hn_mid);
    }

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::gdn_layer_batch_recipe(uint32_t B, uint32_t L_seq, bool fp8, bool hn_pre) {
    const uint32_t T_tot = B * L_seq;
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t HK = cfg_.lin_k_heads, HV = cfg_.lin_v_heads, DK = cfg_.lin_k_dim, DV = cfg_.lin_v_dim;
    const uint64_t C = cfg_.gdn_conv_channels(), KC = cfg_.conv_kernel;
    const uint32_t nc = L_seq / 64u;
    static const bool f32_delta = (std::getenv("G2E_GDN_F32_DELTA") && std::string(std::getenv("G2E_GDN_F32_DELTA")) == "1");
    static const bool f32_ds    = (std::getenv("G2E_GDN_F32_DS") && std::string(std::getenv("G2E_GDN_F32_DS")) == "1");
    const std::string key = "q4e_gdnb_B" + std::to_string(B) + "_L" + std::to_string(L_seq) +
                            (fp8 ? "_f8" : "") + (f32_delta ? "_f2" : (f32_ds ? "_v4" : "_v5")) + "_hn" +
                            (hn_pre ? "_ap" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);

    const auto h_in = g.input("h_in", DType::BF16, {T_tot, HC_H});
    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor, inj_a = kNoTensor;
    if (fp8) {
        const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T_tot, true, true, hn_pre);
        x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
    } else {
        const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T_tot, true, false, hn_pre);
        x_a = xa; inj_a = ia;
    }

    const auto ba_w    = g.input("gdn.ba",      DType::BF16, {2 * HV, H});
    const auto conv_w  = g.input("gdn.conv",    DType::BF16, {KC, C});
    const auto neg_a   = g.input("gdn.neg_a",   DType::F32,  {HV});
    const auto dt_bias = g.input("gdn.dt_bias", DType::F32,  {HV});
    const auto norm_w  = g.input("gdn.norm",    DType::BF16, {DV});

    TensorId qkvz = kNoTensor;
    if (fp8) {
        const auto qkvz_w = g.input("gdn.qkvz",   DType::F8,  {C + HV * DV, H});
        const auto qkvz_s = g.input("gdn.qkvz.s", DType::F32, {C + HV * DV});
        qkvz = o.fp8_gemm(x_f8, x_sc, qkvz_w, qkvz_s, "qkvz");
    } else {
        const auto qkvz_w = g.input("gdn.qkvz", DType::BF16, {C + HV * DV, H});
        qkvz = o.linear_bf16(x_a, qkvz_w, "qkvz");
    }
    const auto ba   = o.linear_bf16(x_a, ba_w, "ba", DType::F32);
    const auto gdec = o.temp("gdec", DType::F32, {T_tot, HV});
    const auto beta = o.temp("beta", DType::F32, {T_tot, HV});
    g.op("custom_q4e_gdn_ba_prep_f32_gaudi2", {ba, dt_bias, neg_a}, {gdec, beta});

    std::vector<TensorId> cins, sins;
    cins.reserve(B); sins.reserve(B);
    for (uint32_t b = 0; b < B; ++b) {
        cins.push_back(g.input("conv_in_" + std::to_string(b), DType::BF16, {KC - 1, C}));
        sins.push_back(g.input("ssm_in_"  + std::to_string(b), DType::F32,  {HV, DV, DK}));
    }
    const auto conv_in  = o.concat(cins, 0, "cin_cat");
    const auto ssm_in   = o.concat(sins, 0, "sin_cat");
    const auto conv_out = o.temp("cout_cat", DType::BF16, {uint64_t(B) * (KC - 1), C});

    const auto qc = o.temp("fqc", DType::BF16, {uint64_t(nc) * B * HK, 64, DK});
    const auto kc = o.temp("fkc", DType::BF16, {uint64_t(nc) * B * HK, 64, DK});
    const auto vc = o.temp("fvc", DType::BF16, {uint64_t(nc) * B * HV, 64, DV});
    g.op("custom_q4e_gdn_conv_qkvz_bf16_gaudi2", {qkvz, conv_in, conv_w}, {qc, kc, vc, conv_out});

    const auto couts = o.split(conv_out, 0, std::vector<uint64_t>(B, KC - 1), "cout_sp");
    for (uint32_t b = 0; b < B; ++b) output(g, "conv_out_" + std::to_string(b), couts[b]);

    std::map<std::string, TensorId> csts;
    auto cst = [&](const std::string& nm, Shape sh) {
        const std::string k = "chunk64." + nm;
        if (auto it = csts.find(k); it != csts.end()) return it->second;
        return csts[k] = g.input(k, DType::F32, std::move(sh));
    };
    const auto [out_c, s_out] = g2e::gdn_chunks_fast(o, "fcks_", nc, {HK, HV, DK, DV, B},
                                                     cst, ssm_in, qc, kc, vc, gdec, beta);
    const auto souts = o.split(s_out, 0, std::vector<uint64_t>(B, HV), "sout_sp");
    for (uint32_t b = 0; b < B; ++b) output(g, "ssm_out_" + std::to_string(b), souts[b]);

    TensorId y_a = kNoTensor;
    const float eps = cfg_.eps;
    if (fp8) {
        const auto gated_f8 = o.temp("gdn_gf8", DType::F8,  {T_tot, HV * DV});
        const auto gated_sc = o.temp("gdn_gsc", DType::F32, {T_tot, 1});
        struct { float eps; int32_t B; } np{eps, int32_t(B)};
        g.op("custom_q4e_gdn_norm_sig_q8_gaudi2", {out_c, qkvz, norm_w}, {gated_f8, gated_sc}, &np, sizeof(np));
        const auto out_w = g.input("gdn.out",   DType::F8,  {H, HV * DV});
        const auto out_s = g.input("gdn.out.s", DType::F32, {H});
        y_a = o.fp8_gemm(gated_f8, gated_sc, out_w, out_s, "gdn_out");
    } else {
        const auto pz = o.split(qkvz, 1, {C, HV * DV}, "qkvz_sp");
        const auto core = o.reshape(o.transpose(o.reshape(out_c, {nc, B, HV, 64, DV}, "oc5"), {1, 0, 3, 2, 4}, "oct"),
                                    {T_tot, HV, DV}, "core");
        const auto gated = o.temp("gdn_gated", DType::BF16, {T_tot, HV * DV});
        g.op("custom_q4e_gdn_norm_sig_bf16_gaudi2", {core, pz[1], norm_w}, {gated}, &eps, sizeof(eps));
        const auto out_w = g.input("gdn.out", DType::BF16, {H, HV * DV});
        y_a = o.linear_bf16(gated, out_w, "gdn_out");
    }
    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T_tot, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T_tot, HC_H});
    g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
    output(g, "h_out", h_mid);
    output(g, "hn_out", hn_mid);

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_pre_recipe(uint32_t T, bool fp8, bool hn_pre, bool skip_q) {
    const bool use_q8 = fp8 && (T >= 512);
    const bool do_skip_q = skip_q && (T >= 16u) && ((T & 3u) == 0u);
    const std::string key = "q4e_qsa_pre_T" + std::to_string(T) + "_C" + std::to_string(cap_) +
                            (fp8 ? (use_q8 ? "_f8qn" : "_f8") : "") + (T >= 16 ? "_r3" : "") +
                            (hn_pre ? "_ap" : "") + (do_skip_q ? "_nq" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t ID = cfg_.indexer_dim, INH = cfg_.indexer_heads, R2 = cfg_.rotary_dim / 2;
    const uint64_t QKV_W = NH * 2 * D + 2 * KV * D;       // 13312
    const uint64_t IDX_W = (INH + 1) * ID;                // 640
    const uint64_t CAP_BLK = cap_ / cfg_.indexer_compress;

    const TensorId h_in = hn_pre ? kNoTensor : g.input("h_in", DType::BF16, {T, HC_H});
    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor, inj_a = kNoTensor;
    if (use_q8) {
        const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T, true, /*write_bf16=*/false, hn_pre);
        x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
    } else {
        const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T, true, false, hn_pre);
        x_a = xa; inj_a = ia;
    }
    output(g, "inj_out", inj_a);

    const auto q_norm    = g.input("attn.q_norm",  DType::BF16, {D});
    const auto k_norm    = g.input("attn.k_norm",  DType::BF16, {D});
    const auto idx_qn    = g.input("attn.idx_qn",  DType::BF16, {ID});
    const auto idx_kn    = g.input("attn.idx_kn",  DType::BF16, {ID});
    const auto cos_t     = g.input("cos",          DType::F32,  {T, R2});
    const auto sin_t     = g.input("sin",          DType::F32,  {T, R2});
    const auto rows      = g.input("rows",         DType::I32,  {T});
    const auto pos0      = g.input("pos0",         DType::I32,  {1});
    const auto tail_k_in = g.input("idx_tail_k_in",  DType::BF16, {4, ID});
    const auto tail_cs_in = g.input("idx_tail_cs_in", DType::F32, {2, 64});

    TensorId qkv_idx;
    if (use_q8) {
        const auto qkv_idx_w = g.input("attn.qkv_idx",   DType::F8,  {QKV_W + IDX_W, H});
        const auto qkv_idx_s = g.input("attn.qkv_idx.s", DType::F32, {QKV_W + IDX_W});
        qkv_idx = o.fp8_gemm(x_f8, x_sc, qkv_idx_w, qkv_idx_s, "qkv_idx");
    } else if (fp8) {
        const auto qkv_idx_w = g.input("attn.qkv_idx",   DType::F8,  {QKV_W + IDX_W, H});
        const auto qkv_idx_s = g.input("attn.qkv_idx.s", DType::F32, {QKV_W + IDX_W});
        qkv_idx = o.fp8_linear(x_a, qkv_idx_w, qkv_idx_s, "qkv_idx");
    } else {
        const auto qkv_idx_w = g.input("attn.qkv_idx", DType::BF16, {QKV_W + IDX_W, H});
        qkv_idx = o.linear_bf16(x_a, qkv_idx_w, "qkv_idx");
    }
    const auto qkv_main = o.split(qkv_idx, 1, {QKV_W, IDX_W}, "qkv_sp")[0];

    const auto q_out    = g.input("q_out",    DType::BF16, {T, NH, D});
    const auto gate_out = g.input("gate_out", DType::BF16, {T, NH * D});
    const auto k_new    = o.temp("k_new",     DType::BF16, {KV, T, D});
    const auto v_new    = o.temp("v_new",     DType::BF16, {KV, T, D});
    const float eps = cfg_.eps;
    g.op("flashinfer_gaudi_attn_qkv_prep_bf16_gaudi2",
         {qkv_main, q_norm, k_norm, cos_t, sin_t}, {q_out, gate_out, k_new, v_new}, &eps, sizeof(eps));

    // Write K_new, V_new into persistent KV caches at `rows`
    const auto kc_out = g.input("k_cache", DType::BF16, {KV, cap_, D});
    const auto vc_out = g.input("v_cache", DType::BF16, {KV, cap_, D});
    g.op("custom_q4e_kv_commit_bf16_gaudi2", {k_new, v_new, rows}, {kc_out, vc_out});

    // Indexer Q prep + 4-token block K pool/norm/RoPE commit (skip_q skips unused idx_q_out on dense QSA!)
    const auto idx_q_out   = do_skip_q ? o.temp("idx_q_unused", DType::BF16, {T, INH, ID})
                                       : g.input("idx_q_out",   DType::BF16, {T, INH, ID});
    const auto blk_k_out   = g.input("idx_blk_k",    DType::BF16, {CAP_BLK, ID});
    const auto tail_k_out  = g.input("idx_tail_k_out",  DType::BF16, {4, ID});
    const auto tail_cs_out = g.input("idx_tail_cs_out", DType::F32,  {2, 64});
    const float idx_eps = do_skip_q ? -eps : eps;
    g.op("custom_q4e_qsa_idx_prep_bf16_gaudi2",
         {qkv_idx, idx_qn, idx_kn, cos_t, sin_t, tail_k_in, tail_cs_in, pos0},
         {idx_q_out, blk_k_out, tail_k_out, tail_cs_out}, &idx_eps, sizeof(idx_eps));

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_pre_batch_recipe(uint32_t B, uint32_t L_seq, std::span<const uint32_t> caps, bool fp8, bool hn_pre) {
    const uint32_t T_tot = B * L_seq;
    std::string key = "q4e_qsa_preb_B" + std::to_string(B) + "_L" + std::to_string(L_seq);
    for (uint32_t b = 0; b < B; ++b) key += "_" + std::to_string(caps[b]);
    if (fp8) key += "_f8qn";
    if (hn_pre) key += "_ap";
    key += "_nq";
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t ID = cfg_.indexer_dim, INH = cfg_.indexer_heads, R2 = cfg_.rotary_dim / 2;
    const uint64_t QKV_W = NH * 2 * D + 2 * KV * D;
    const uint64_t IDX_W = (INH + 1) * ID;

    const TensorId h_in = hn_pre ? kNoTensor : g.input("h_in", DType::BF16, {T_tot, HC_H});
    TensorId x_a = kNoTensor, x_f8 = kNoTensor, x_sc = kNoTensor, inj_a = kNoTensor;
    if (fp8) {
        const auto hcr = build_hc_read_q8(o, "ahc.", h_in, T_tot, true, /*write_bf16=*/false, hn_pre);
        x_a = hcr.x; x_f8 = hcr.x_f8; x_sc = hcr.x_sc; inj_a = hcr.inj;
    } else {
        const auto [xa, ia] = build_hc_read(o, "ahc.", h_in, T_tot, true, false, hn_pre);
        x_a = xa; inj_a = ia;
    }
    output(g, "inj_out", inj_a);

    const auto q_norm = g.input("attn.q_norm", DType::BF16, {D});
    const auto k_norm = g.input("attn.k_norm", DType::BF16, {D});
    const auto idx_qn = g.input("attn.idx_qn", DType::BF16, {ID});
    const auto idx_kn = g.input("attn.idx_kn", DType::BF16, {ID});
    const auto cos_t  = g.input("cos",         DType::F32,  {T_tot, R2});
    const auto sin_t  = g.input("sin",         DType::F32,  {T_tot, R2});
    const auto rows   = g.input("rows",        DType::I32,  {T_tot});

    TensorId qkv_idx;
    if (fp8) {
        const auto qkv_idx_w = g.input("attn.qkv_idx",   DType::F8,  {QKV_W + IDX_W, H});
        const auto qkv_idx_s = g.input("attn.qkv_idx.s", DType::F32, {QKV_W + IDX_W});
        qkv_idx = o.fp8_gemm(x_f8, x_sc, qkv_idx_w, qkv_idx_s, "qkv_idx");
    } else {
        const auto qkv_idx_w = g.input("attn.qkv_idx", DType::BF16, {QKV_W + IDX_W, H});
        qkv_idx = o.linear_bf16(x_a, qkv_idx_w, "qkv_idx");
    }
    const auto qkv_main = o.split(qkv_idx, 1, {QKV_W, IDX_W}, "qkv_sp")[0];

    const auto q_out    = g.input("q_out",    DType::BF16, {T_tot, NH, D});
    const auto gate_out = g.input("gate_out", DType::BF16, {T_tot, NH * D});
    const auto k_new    = o.temp("k_new",     DType::BF16, {KV, T_tot, D});
    const auto v_new    = o.temp("v_new",     DType::BF16, {KV, T_tot, D});
    const float eps = cfg_.eps;
    g.op("flashinfer_gaudi_attn_qkv_prep_bf16_gaudi2",
         {qkv_main, q_norm, k_norm, cos_t, sin_t}, {q_out, gate_out, k_new, v_new}, &eps, sizeof(eps));

    const std::vector<uint64_t> per(B, L_seq);
    const auto ks_b   = o.split(k_new,   1, per, "kb_sp");
    const auto vs_b   = o.split(v_new,   1, per, "vb_sp");
    const auto qi_b   = o.split(qkv_idx, 0, per, "qib_sp");
    const auto cos_b  = o.split(cos_t,   0, per, "cosb_sp");
    const auto sin_b  = o.split(sin_t,   0, per, "sinb_sp");
    const auto rows_b = o.split(rows,    0, per, "rowsb_sp");

    const float neg_eps = -eps;
    for (uint32_t b = 0; b < B; ++b) {
        const std::string bs = std::to_string(b);
        const uint64_t cb = caps[b];
        const uint64_t cb_blk = cb / cfg_.indexer_compress;
        const auto kc_out = g.input("k_cache_" + bs, DType::BF16, {KV, cb, D});
        const auto vc_out = g.input("v_cache_" + bs, DType::BF16, {KV, cb, D});
        g.op("custom_q4e_kv_commit_bf16_gaudi2", {ks_b[b], vs_b[b], rows_b[b]}, {kc_out, vc_out});

        const auto p0_b   = g.input("pos0_" + bs, DType::I32, {1});
        const auto tk_in  = g.input("idx_tail_k_in_"  + bs, DType::BF16, {4, ID});
        const auto tcs_in = g.input("idx_tail_cs_in_" + bs, DType::F32,  {2, 64});
        const auto iq_b   = o.temp("iq_b_" + bs, DType::BF16, {L_seq, INH, ID});
        const auto blk_o  = g.input("idx_blk_k_" + bs, DType::BF16, {cb_blk, ID});
        const auto tk_o   = g.input("idx_tail_k_out_"  + bs, DType::BF16, {4, ID});
        const auto tcs_o  = g.input("idx_tail_cs_out_" + bs, DType::F32,  {2, 64});
        g.op("custom_q4e_qsa_idx_prep_bf16_gaudi2",
             {qi_b[b], idx_qn, idx_kn, cos_b[b], sin_b[b], tk_in, tcs_in, p0_b},
             {iq_b, blk_o, tk_o, tcs_o}, &neg_eps, sizeof(neg_eps));
    }

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_post_dense_recipe(uint32_t T, uint32_t Sb, bool with_moe, bool fp8, bool is_causal_zero) {
    const bool use_f8q = fp8 && (cfg_.kv_heads == 2 && cfg_.heads == 24 && cfg_.head_dim == 256) &&
                         !(std::getenv("G2E_Q4E_QSA_F8Q") && std::string(std::getenv("G2E_Q4E_QSA_F8Q")) == "0");
    const std::string key = "q4e_qsa_dense_T" + std::to_string(T) + "_S" + std::to_string(Sb) +
                            (with_moe ? "" : "_nomoe_hn") + (fp8 ? (use_f8q ? "_f8q2" : "_f8") : "") +
                            (is_causal_zero ? "_cz" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV;

    const auto h_in   = g.input("h_in",    DType::BF16, {T, HC_H});
    const auto q_in   = g.input("q_in",    DType::BF16, {T, NH, D});
    const auto gate   = g.input("gate_in", DType::BF16, {T, NH * D});
    const auto inj_a  = g.input("inj_in",  DType::BF16, {T, cfg_.hc_count});
    const TensorId mask = is_causal_zero ? kNoTensor : g.input("mask", DType::BF16, {1, 1, T, Sb});

    // Head-major KV prefix slices bound per KV head (each [1, 1, Sb, D])
    const auto qt = o.transpose(q_in, {1, 0, 2}, "qt");  // [NH, T, D]
    const auto qh = o.split(qt, 0, std::vector<uint64_t>(KV, G), "qsp");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = is_causal_zero;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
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
    TensorId y_a = kNoTensor;
    if (use_f8q) {
        const auto gated_f8 = o.temp("agf8", DType::F8,  {T, NH * D});
        const auto gated_sc = o.temp("agsc", DType::F32, {T, 1});
        g.op("custom_q4e_qsa_gate_q8_gaudi2", {outs[0], outs[1], gate}, {gated_f8, gated_sc});
        const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        y_a = o.fp8_gemm(gated_f8, gated_sc, o_w, o_s, "oproj");
    } else {
        const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {T, NH * D}, "att2");
        const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
        if (fp8) {
            const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
            const auto o_s = g.input("attn.o.s", DType::F32, {H});
            y_a = o.fp8_linear(gated, o_w, o_s, "oproj");
        } else {
            const auto o_w = g.input("attn.o", DType::BF16, {H, NH * D});
            y_a = o.linear_bf16(gated, o_w, "oproj");
        }
    }

    if (with_moe) {
        const auto h_mid = o.temp("h_mid", DType::BF16, {T, HC_H});
        g.op("custom_q4e_hc_inject_bf16_gaudi2", {h_in, y_a, inj_a}, {h_mid});
        const auto [x_m, inj_m] = build_hc_read(o, "mhc.", h_mid, T, true, false);
        const auto h_out = build_moe(o, "mlp.", h_mid, x_m, inj_m, T);
        output(g, "h_out", h_out);
    } else {
        const float eps = cfg_.eps;
        const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
        const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
        const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
        output(g, "h_out", h_mid);
        output(g, "hn_out", hn_mid);
    }

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_post_dense_batch_recipe(uint32_t B, uint32_t L_seq, uint32_t Sb, bool fp8, bool is_causal_zero) {
    const uint32_t T_tot = B * L_seq;
    const bool use_f8q = fp8 && (cfg_.kv_heads == 2 && cfg_.heads == 24 && cfg_.head_dim == 256);
    const std::string key = "q4e_qsa_denseb_B" + std::to_string(B) + "_L" + std::to_string(L_seq) +
                            "_S" + std::to_string(Sb) + (use_f8q ? "_f8q2" : (fp8 ? "_f8" : "")) +
                            (is_causal_zero ? "_cz" : "") + "_hn";
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV;

    const auto h_in  = g.input("h_in",    DType::BF16, {T_tot, HC_H});
    const auto q_in  = g.input("q_in",    DType::BF16, {T_tot, NH, D});
    const auto gate  = g.input("gate_in", DType::BF16, {T_tot, NH * D});
    const auto inj_a = g.input("inj_in",  DType::BF16, {T_tot, cfg_.hc_count});
    const TensorId mask = is_causal_zero ? kNoTensor : g.input("mask", DType::BF16, {B, 1, L_seq, Sb});

    // q_in [B*L_seq, NH, D] -> [B, NH, L_seq, D] -> split {G, G}
    const auto qt = o.transpose(o.reshape(q_in, {B, L_seq, NH, D}, "q4b"), {0, 2, 1, 3}, "qtb");
    const auto qh = o.split(qt, 1, std::vector<uint64_t>(KV, G), "qspb");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = is_causal_zero;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    std::vector<TensorId> outs;
    for (uint64_t h = 0; h < KV; ++h) {
        const auto hs = std::to_string(h);
        std::vector<TensorId> kcs, vcs;
        kcs.reserve(B); vcs.reserve(B);
        for (uint32_t b = 0; b < B; ++b) {
            kcs.push_back(g.input("kc" + hs + "_" + std::to_string(b), DType::BF16, {1, 1, Sb, D}));
            vcs.push_back(g.input("vc" + hs + "_" + std::to_string(b), DType::BF16, {1, 1, Sb, D}));
        }
        const auto kc = o.concat(kcs, 0, "kcat_" + hs);
        const auto vc = o.concat(vcs, 0, "vcat_" + hs);
        const auto oh = o.temp("oh_" + hs, DType::BF16, {B, G, L_seq, D});
        std::vector<TensorId> ins = {qh[h], kc, vc, mask, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
        // [B, G, L_seq, D] -> [G, B*L_seq, D] to feed q4e_qsa_gate_q8 directly!
        outs.push_back(o.reshape(o.transpose(oh, {1, 0, 2, 3}, "oht_" + hs), {G, T_tot, D}, "o3_" + hs));
    }
    TensorId y_a = kNoTensor;
    if (use_f8q) {
        const auto gated_f8 = o.temp("agf8", DType::F8,  {T_tot, NH * D});
        const auto gated_sc = o.temp("agsc", DType::F32, {T_tot, 1});
        g.op("custom_q4e_qsa_gate_q8_gaudi2", {outs[0], outs[1], gate}, {gated_f8, gated_sc});
        const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        y_a = o.fp8_gemm(gated_f8, gated_sc, o_w, o_s, "oproj");
    } else {
        const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {T_tot, NH * D}, "att2");
        const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
        const auto o_w = g.input("attn.o", DType::BF16, {H, NH * D});
        y_a = o.linear_bf16(gated, o_w, "oproj");
    }
    const float eps = cfg_.eps;
    const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
    const auto h_mid  = o.temp("h_mid",  DType::BF16, {T_tot, HC_H});
    const auto hn_mid = o.temp("hn_mid", DType::BF16, {T_tot, HC_H});
    g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
    output(g, "h_out", h_mid);
    output(g, "hn_out", hn_mid);

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_post_sparse_decode_recipe(uint32_t NB, bool fp8) {
    const std::string key = "q4e_qsa_spdec_B" + std::to_string(NB) + "_C" + std::to_string(cap_) + (fp8 ? "_f8" : "");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV, ID = cfg_.indexer_dim, INH = cfg_.indexer_heads;
    const uint32_t KTOP = cfg_.block_topk();  // 512
    const uint64_t SEL_S = 2176;              // 512 * 4 + 4 padded to 128-aligned (17 * 128)

    const auto h_in   = g.input("h_in",      DType::BF16, {1, HC_H});
    const auto q_in   = g.input("q_in",      DType::BF16, {1, NH, D});
    const auto gate   = g.input("gate_in",   DType::BF16, {1, NH * D});
    const auto inj_a  = g.input("inj_in",    DType::BF16, {1, cfg_.hc_count});
    const auto idx_q  = g.input("idx_q_in",  DType::BF16, {1, INH, ID});
    const auto blk_k  = g.input("idx_blk_k", DType::BF16, {NB, ID});
    const auto kc_all = g.input("k_cache",   DType::BF16, {KV, cap_, D});
    const auto vc_all = g.input("v_cache",   DType::BF16, {KV, cap_, D});
    const auto pos0   = g.input("pos0",      DType::I32,  {1});

    // 1. Indexer block scores: idx_q [4, 128] @ blk_k [NB, 128]^T -> F32 [1, 4, NB]
    const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {INH, ID}, "iq2"), blk_k, "isc", DType::F32),
                               {1, INH, NB}, "sc4");
    const auto bsc = o.temp("bsc", DType::F32, {1, NB});
    g.op("custom_q4e_qsa_score_gaudi2", {sc4, pos0}, {bsc});
    const auto [top_v, top_b_2d] = o.topk(bsc, KTOP, "itopk");
    (void)top_v;
    const auto top_b = o.reshape(top_b_2d, {KTOP}, "topb1");

    // 2. O(1) Gather <= 2051 selected K/V rows into compact [KV, 2052, D]
    const auto k_sel = o.temp("ksel", DType::BF16, {KV, SEL_S, D});
    const auto v_sel = o.temp("vsel", DType::BF16, {KV, SEL_S, D});
    const auto m_sel = o.temp("msel", DType::BF16, {SEL_S});
    g.op("custom_q4e_qsa_gather_kv_bf16_gaudi2", {top_b, kc_all, vc_all, pos0}, {k_sel, v_sel, m_sel});

    // 3. Fixed-size S=2052 attention (O(1) up to 262K!)
    const auto ksp = o.split(k_sel, 0, {1, 1}, "ksp");
    const auto vsp = o.split(v_sel, 0, {1, 1}, "vsp");
    const auto qh  = o.split(o.transpose(q_in, {1, 0, 2}, "qt"), 0, {G, G}, "qsp");
    const auto mask4 = o.reshape(m_sel, {1, 1, 1, SEL_S}, "m4");

    ns_Sdpa::ParamsV7 sp{};
    sp.scale = float(1.0 / std::sqrt(double(D)));
    sp.is_causal = false;
    sp.is_inference = true;
    sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
    sp.wl = sp.wr = -1;

    std::vector<TensorId> outs;
    for (uint64_t h = 0; h < KV; ++h) {
        const auto hs = std::to_string(h);
        const auto q4 = o.reshape(qh[h], {1, G, 1, D}, "q4_" + hs);
        const auto k4 = o.reshape(ksp[h], {1, 1, SEL_S, D}, "k4_" + hs);
        const auto v4 = o.reshape(vsp[h], {1, 1, SEL_S, D}, "v4_" + hs);
        const auto oh = o.temp("oh_" + hs, DType::BF16, {1, G, 1, D});
        std::vector<TensorId> ins = {q4, k4, v4, mask4, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
        outs.push_back(o.reshape(oh, {G, 1, D}, "o3_" + hs));
    }
    const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {1, NH * D}, "att2");
    const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
    TensorId y_a = kNoTensor;
    if (fp8) {
        const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        y_a = o.fp8_linear(gated, o_w, o_s, "oproj");
    } else {
        const auto o_w = g.input("attn.o", DType::BF16, {H, NH * D});
        y_a = o.linear_bf16(gated, o_w, "oproj");
    }
    const auto h_mid = o.temp("h_mid", DType::BF16, {1, HC_H});
    g.op("custom_q4e_hc_inject_bf16_gaudi2", {h_in, y_a, inj_a}, {h_mid});

    const auto [x_m, inj_m] = build_hc_read(o, "mhc.", h_mid, 1, true);
    const auto h_out = build_moe(o, "mlp.", h_mid, x_m, inj_m, 1);
    output(g, "h_out", h_out);

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::qsa_post_sparse_prefill_recipe(uint32_t T, uint32_t NB, uint32_t Sb, bool with_moe, bool fp8, bool from_zero) {
    const bool use_fused_mask = (NB <= 16384u && (NB & 63u) == 0u && (Sb & 255u) == 0u);
    static const bool allow_tile = !(std::getenv("G2E_Q4E_QSA_TILE") && std::string(std::getenv("G2E_Q4E_QSA_TILE")) == "0");
    static const uint32_t env_msel = []() {
        const char* e = std::getenv("G2E_Q4E_QSA_MSEL");
        const uint32_t v = (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 768u;
        return (v >= 512u && (v & 63u) == 0u) ? v : 768u;
    }();
    const bool use_tile = allow_tile && (NB <= 65536u && (NB & 63u) == 0u && (Sb & 255u) == 0u) &&
                          (Sb > 4096u) && ((T % 128u) == 0u);
    const bool split_4k = (from_zero && use_fused_mask && T == 4096u && Sb == 4096u);
    const bool split_8k = (from_zero && use_fused_mask && T == 8192u && Sb == 8192u);
    const bool eff_tile = use_tile && !split_4k && !split_8k;
    const bool uses_cap = eff_tile || (split_8k && use_tile);
    const bool use_f8q = fp8 && (cfg_.kv_heads == 2 && cfg_.heads == 24 && cfg_.head_dim == 256) &&
                         !(std::getenv("G2E_Q4E_QSA_F8Q") && std::string(std::getenv("G2E_Q4E_QSA_F8Q")) == "0");
    const std::string key = "q4e_qsa_sppre4_T" + std::to_string(T) + "_B" + std::to_string(NB) +
                            (uses_cap ? ("_C" + std::to_string(cap_) + "_tm" + std::to_string(env_msel)) : ("_S" + std::to_string(Sb))) +
                            (with_moe ? "" : "_nomoe_hn") + (fp8 ? (use_f8q ? "_f8q2" : "_f8") : "") +
                            (split_8k ? (use_tile ? "_s8kt" : "_s8k") : (split_4k ? "_s4k" : (eff_tile ? "" : (use_fused_mask ? "_fm" : ""))));
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden(), NH = cfg_.heads, KV = cfg_.kv_heads, D = cfg_.head_dim;
    const uint64_t G = NH / KV, ID = cfg_.indexer_dim, INH = cfg_.indexer_heads;
    const uint32_t KTOP = cfg_.block_topk();

    const auto h_in   = g.input("h_in",      DType::BF16, {T, HC_H});
    const auto q_in   = g.input("q_in",      DType::BF16, {T, NH, D});
    const auto gate   = g.input("gate_in",   DType::BF16, {T, NH * D});
    const auto inj_a  = g.input("inj_in",    DType::BF16, {T, cfg_.hc_count});
    const auto idx_q  = g.input("idx_q_in",  DType::BF16, {T, INH, ID});
    const auto blk_k  = g.input("idx_blk_k", DType::BF16, {NB, ID});
    const auto pos0   = g.input("pos0",      DType::I32,  {1});

    const auto qh = o.split(o.transpose(q_in, {1, 0, 2}, "qt"), 0, {G, G}, "qsp");
    std::vector<TensorId> outs;
    auto run_sdpa = [&](TensorId q4, TensorId k4, TensorId v4, TensorId m4, uint64_t bsz, uint64_t qt_len,
                        bool causal, const std::string& nm) {
        ns_Sdpa::ParamsV7 sp{};
        sp.scale = float(1.0 / std::sqrt(double(D)));
        sp.is_causal = causal;
        sp.is_inference = true;
        sp.softmax_mode = SdpaSoftmaxMode_t::SDPA_DEFAULT_SOFTMAX;
        sp.wl = sp.wr = -1;
        const auto oh = o.temp(nm, DType::BF16, {bsz, G, qt_len, D});
        std::vector<TensorId> ins = {q4, k4, v4, m4, kNoTensor};
        for (int i = 0; i < 7; ++i) ins.push_back(kNoTensor);
        g.op("sdpa_recomp_fwd_bf16", std::span<const TensorId>(ins), std::span<const TensorId>(&oh, 1), &sp, sizeof(sp));
        if (bsz == 1) return o.reshape(oh, {G, qt_len, D}, nm + "_3");
        return o.reshape(o.transpose(oh, {1, 0, 2, 3}, nm + "_tr"), {G, bsz * qt_len, D}, nm + "_3");
    };
    auto run_tiled_sparse = [&](TensorId tile_bsc, TensorId q0_sub, TensorId q1_sub, TensorId kc_all, TensorId vc_all,
                                int32_t row_off, uint32_t T_sub, uint32_t M_sel, const std::string& pfx)
                            -> std::pair<TensorId, TensorId> {
        const uint64_t Q_TILE = 128u;
        const uint64_t N_TILES = T_sub / Q_TILE;
        const uint64_t S_EFF = uint64_t(M_sel) * 4u;
        // 100% vectorized pooled-tile Top-M + pure-vector causal/tail mask (~0.4 ms/L total overhead, O(1) up to 256K!)
        const auto sel = o.temp(pfx + "sel", DType::I32, {N_TILES, M_sel});
        struct { int32_t row_off; int32_t q_tile; } tsp{row_off, int32_t(Q_TILE)};
        g.op("custom_q4e_qsa_tile_select_gaudi2", {tile_bsc, pos0}, {sel}, &tsp, sizeof(tsp));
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

    if (split_4k) {
        // 3-way split for P=4096 from pos0=0: 2048x2048 causal + 1024x3072 masked + 1024x4096 masked
        const auto idx_q_hi = o.split(idx_q, 0, {2048, 2048}, "iqsp")[1];
        const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {2048ull * INH, ID}, "iq2h"), blk_k, "isch", DType::F32),
                                      {2048, INH, NB}, "sc4h");
        const auto pos_hi = o.add(pos0, o.cast(o.constant(2048.0f, {1}, "c2048f"), DType::I32, "c2048"), "pos_hi");
        const auto bsc_hi = o.temp("bsch", DType::F32, {2048, NB});
        g.op("custom_q4e_qsa_score_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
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
            const auto kc_3k = o.split(kc,    2, {3072, 1024}, "k3k_" + hs)[0];
            const auto vc_3k = o.split(vc,    2, {3072, 1024}, "v3k_" + hs)[0];
            const auto kc_2k = o.split(kc_3k, 2, {2048, 1024}, "k2k_" + hs)[0];
            const auto vc_2k = o.split(vc_3k, 2, {2048, 1024}, "v2k_" + hs)[0];
            const auto q_sp  = o.split(qh[h], 1, {2048, 1024, 1024}, "q3w_" + hs);
            const auto o0 = run_sdpa(o.reshape(q_sp[0], {1, G, 2048, D}, "q0_" + hs), kc_2k, vc_2k, kNoTensor, 1, 2048, true,  "oh0_" + hs);
            const auto o1 = run_sdpa(o.reshape(q_sp[1], {1, G, 1024, D}, "q1_" + hs), kc_3k, vc_3k, m4_1,      1, 1024, false, "oh1_" + hs);
            const auto o2 = run_sdpa(o.reshape(q_sp[2], {1, G, 1024, D}, "q2_" + hs), kc,    vc,    m4_2,      1, 1024, false, "oh2_" + hs);
            outs.push_back(o.concat({o0, o1, o2}, 1, "o3_" + hs));
        }
    } else if (split_8k && use_tile) {
        // Hybrid O(1) P=8192 from pos0=0: exact 2k_2k_cz + 1k_3k_m + 1k_4k_m + Tile-Union O(1) 4k (4096..8191)!
        const auto idx_q_hi = o.split(idx_q, 0, {2048, 6144}, "iqsp")[1];
        const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {6144ull * INH, ID}, "iq2h"), blk_k, "isch", DType::F32),
                                      {6144, INH, NB}, "sc4h");
        const auto pos_hi = o.add(pos0, o.cast(o.constant(2048.0f, {1}, "c2048f"), DType::I32, "c2048"), "pos_hi");
        const auto bsc_hi = o.temp("bsch", DType::F32, {6144, NB});
        g.op("custom_q4e_qsa_score_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
        const auto bsc_sp = o.split(bsc_hi, 0, {1024, 1024, 4096}, "bscsp");

        const auto mask_m1 = o.temp("qmask_m1", DType::BF16, {1024, 3072});
        const auto mask_m2 = o.temp("qmask_m2", DType::BF16, {1024, 4096});
        const int32_t ro1 = 2048, ro2 = 3072;
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[0], pos0}, {mask_m1}, &ro1, sizeof(ro1));
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[1], pos0}, {mask_m2}, &ro2, sizeof(ro2));
        const auto m4_1 = o.reshape(mask_m1, {1, 1, 1024, 3072}, "m4_1");
        const auto m4_2 = o.reshape(mask_m2, {1, 1, 1024, 4096}, "m4_2");

        const auto kc_all = g.input("k_cache", DType::BF16, {KV, cap_, D});
        const auto vc_all = g.input("v_cache", DType::BF16, {KV, cap_, D});
        const auto q0_sp = o.split(qh[0], 1, {2048, 1024, 1024, 4096}, "q4w_0");
        const auto q1_sp = o.split(qh[1], 1, {2048, 1024, 1024, 4096}, "q4w_1");
        const auto tb_8k = o.reshape(o.reduce("max", o.reshape(bsc_sp[2], {4096u / 128u, 128u, NB}, "tu8_br"), 1, "tu8_rmax"),
                                     {4096u / 128u, NB}, "tu8_tbsc");
        const auto [ot0, ot1] = run_tiled_sparse(tb_8k, q0_sp[3], q1_sp[3], kc_all, vc_all, 4096, 4096u, env_msel, "tu8_");

        const TensorId ots[2] = {ot0, ot1};
        const std::vector<TensorId> qsp_all[2] = {q0_sp, q1_sp};
        const auto kc_hsp = o.split(kc_all, 0, {1, 1}, "kchsp");
        const auto vc_hsp = o.split(vc_all, 0, {1, 1}, "vchsp");
        for (uint64_t h = 0; h < KV; ++h) {
            const auto hs = std::to_string(h);
            const auto kc_4k = (cap_ == 4096u)
                ? o.reshape(kc_hsp[h], {1, 1, 4096, D}, "k4r_" + hs)
                : o.reshape(o.split(kc_hsp[h], 1, {4096, cap_ - 4096}, "k4k_" + hs)[0], {1, 1, 4096, D}, "k4r_" + hs);
            const auto vc_4k = (cap_ == 4096u)
                ? o.reshape(vc_hsp[h], {1, 1, 4096, D}, "v4r_" + hs)
                : o.reshape(o.split(vc_hsp[h], 1, {4096, cap_ - 4096}, "v4k_" + hs)[0], {1, 1, 4096, D}, "v4r_" + hs);
            const auto kc_3k = o.split(kc_4k, 2, {3072, 1024}, "k3k_" + hs)[0];
            const auto vc_3k = o.split(vc_4k, 2, {3072, 1024}, "v3k_" + hs)[0];
            const auto kc_2k = o.split(kc_3k, 2, {2048, 1024}, "k2k_" + hs)[0];
            const auto vc_2k = o.split(vc_3k, 2, {2048, 1024}, "v2k_" + hs)[0];
            const auto o0 = run_sdpa(o.reshape(qsp_all[h][0], {1, G, 2048, D}, "q0_" + hs), kc_2k, vc_2k, kNoTensor, 1, 2048, true,  "oh0_" + hs);
            const auto o1 = run_sdpa(o.reshape(qsp_all[h][1], {1, G, 1024, D}, "q1_" + hs), kc_3k, vc_3k, m4_1,      1, 1024, false, "oh1_" + hs);
            const auto o2 = run_sdpa(o.reshape(qsp_all[h][2], {1, G, 1024, D}, "q2_" + hs), kc_4k, vc_4k, m4_2,      1, 1024, false, "oh2_" + hs);
            outs.push_back(o.concat({o0, o1, o2, ots[h]}, 1, "o3_" + hs));
        }
    } else if (split_8k) {
        // Exact 5-way dense-masked split for P=8192 (reference / G2E_Q4E_QSA_TILE=0)
        const auto idx_q_hi = o.split(idx_q, 0, {2048, 6144}, "iqsp")[1];
        const auto sc4_hi = o.reshape(o.linear_bf16(o.reshape(idx_q_hi, {6144ull * INH, ID}, "iq2h"), blk_k, "isch", DType::F32),
                                      {6144, INH, NB}, "sc4h");
        const auto pos_hi = o.add(pos0, o.cast(o.constant(2048.0f, {1}, "c2048f"), DType::I32, "c2048"), "pos_hi");
        const auto bsc_hi = o.temp("bsch", DType::F32, {6144, NB});
        g.op("custom_q4e_qsa_score_gaudi2", {sc4_hi, pos_hi}, {bsc_hi});
        const auto bsc_sp = o.split(bsc_hi, 0, {1024, 1024, 2048, 2048}, "bscsp");

        const auto mask_m1 = o.temp("qmask_m1", DType::BF16, {1024, 3072});
        const auto mask_m2 = o.temp("qmask_m2", DType::BF16, {1024, 4096});
        const auto mask_m3 = o.temp("qmask_m3", DType::BF16, {2048, 6144});
        const auto mask_m4 = o.temp("qmask_m4", DType::BF16, {2048, 8192});
        const int32_t ro1 = 2048, ro2 = 3072, ro3 = 4096, ro4 = 6144;
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[0], pos0}, {mask_m1}, &ro1, sizeof(ro1));
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[1], pos0}, {mask_m2}, &ro2, sizeof(ro2));
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[2], pos0}, {mask_m3}, &ro3, sizeof(ro3));
        g.op("custom_q4e_qsa_bsc_to_mask_bf16_gaudi2", {bsc_sp[3], pos0}, {mask_m4}, &ro4, sizeof(ro4));
        const auto m4_1 = o.reshape(mask_m1, {1, 1, 1024, 3072}, "m4_1");
        const auto m4_2 = o.reshape(mask_m2, {1, 1, 1024, 4096}, "m4_2");
        const auto m4_3 = o.reshape(mask_m3, {1, 1, 2048, 6144}, "m4_3");
        const auto m4_4 = o.reshape(mask_m4, {1, 1, 2048, 8192}, "m4_4");

        for (uint64_t h = 0; h < KV; ++h) {
            const auto hs = std::to_string(h);
            const auto kc = g.input("kc" + hs, DType::BF16, {1, 1, Sb, D});
            const auto vc = g.input("vc" + hs, DType::BF16, {1, 1, Sb, D});
            const auto kc_6k = o.split(kc,    2, {6144, 2048}, "k6k_" + hs)[0];
            const auto vc_6k = o.split(vc,    2, {6144, 2048}, "v6k_" + hs)[0];
            const auto kc_4k = o.split(kc_6k, 2, {4096, 2048}, "k4k_" + hs)[0];
            const auto vc_4k = o.split(vc_6k, 2, {4096, 2048}, "v4k_" + hs)[0];
            const auto kc_3k = o.split(kc_4k, 2, {3072, 1024}, "k3k_" + hs)[0];
            const auto vc_3k = o.split(vc_4k, 2, {3072, 1024}, "v3k_" + hs)[0];
            const auto kc_2k = o.split(kc_3k, 2, {2048, 1024}, "k2k_" + hs)[0];
            const auto vc_2k = o.split(vc_3k, 2, {2048, 1024}, "v2k_" + hs)[0];
            const auto q_sp  = o.split(qh[h], 1, {2048, 1024, 1024, 2048, 2048}, "q5w_" + hs);
            const auto o0 = run_sdpa(o.reshape(q_sp[0], {1, G, 2048, D}, "q0_" + hs), kc_2k, vc_2k, kNoTensor, 1, 2048, true,  "oh0_" + hs);
            const auto o1 = run_sdpa(o.reshape(q_sp[1], {1, G, 1024, D}, "q1_" + hs), kc_3k, vc_3k, m4_1,      1, 1024, false, "oh1_" + hs);
            const auto o2 = run_sdpa(o.reshape(q_sp[2], {1, G, 1024, D}, "q2_" + hs), kc_4k, vc_4k, m4_2,      1, 1024, false, "oh2_" + hs);
            const auto o3 = run_sdpa(o.reshape(q_sp[3], {1, G, 2048, D}, "q3_" + hs), kc_6k, vc_6k, m4_3,      1, 2048, false, "oh3_" + hs);
            const auto o4 = run_sdpa(o.reshape(q_sp[4], {1, G, 2048, D}, "q4_" + hs), kc,    vc,    m4_4,      1, 2048, false, "oh4_" + hs);
            outs.push_back(o.concat({o0, o1, o2, o3, o4}, 1, "o3_" + hs));
        }
    } else if (use_tile) {
        // O(1) Long-Context Tile-Union Sparse Prefill (P=16384..262144 continuation chunks at full T=8192!)
        // When sc4 [T, 4, NB] F32 > 1 GiB (e.g., T=8192 at NB=32768/65536), tile idx_q into S_sub-row sub-chunks
        // (<= 512 MiB sc4 each), reduce each sub-chunk directly to [S_sub/128, NB] tile_bsc (2-4 MiB), and concat!
        const uint64_t sc4_bytes = uint64_t(T) * INH * NB * 4ull;
        TensorId tile_bsc = kNoTensor;
        if (sc4_bytes <= (1ull << 30)) {
            const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::F32),
                                       {T, INH, NB}, "sc4");
            const auto bsc = o.temp("bsc", DType::F32, {T, NB});
            g.op("custom_q4e_qsa_score_gaudi2", {sc4, pos0}, {bsc});
            tile_bsc = o.reshape(o.reduce("max", o.reshape(bsc, {T / 128u, 128u, NB}, "tu_br"), 1, "tu_rmax"),
                                 {T / 128u, NB}, "tu_tbsc");
        } else {
            uint32_t S_sub = T;
            while (S_sub > 128u && (uint64_t(S_sub) * INH * NB * 4ull > (512ull << 20))) S_sub >>= 1;
            const uint32_t n_sub = T / S_sub;
            const std::vector<uint64_t> splits(n_sub, S_sub);
            const auto iq_subs = o.split(idx_q, 0, splits, "iq_ts");
            std::vector<TensorId> tb_parts;
            tb_parts.reserve(n_sub);
            for (uint32_t k = 0; k < n_sub; ++k) {
                const std::string ks = "ts" + std::to_string(k) + "_";
                const auto sc4_k = o.reshape(
                    o.linear_bf16(o.reshape(iq_subs[k], {uint64_t(S_sub) * INH, ID}, ks + "iq"), blk_k, ks + "isc", DType::F32),
                    {S_sub, INH, NB}, ks + "sc4");
                const auto pos_k = (k == 0)
                    ? pos0
                    : o.add(pos0, o.cast(o.constant(float(k * S_sub), {1}, ks + "offf"), DType::I32, ks + "offi"), ks + "pos");
                const auto bsc_k = o.temp(ks + "bsc", DType::F32, {S_sub, NB});
                g.op("custom_q4e_qsa_score_gaudi2", {sc4_k, pos_k}, {bsc_k});
                tb_parts.push_back(o.reshape(
                    o.reduce("max", o.reshape(bsc_k, {S_sub / 128u, 128u, NB}, ks + "br"), 1, ks + "rmax"),
                    {S_sub / 128u, NB}, ks + "tb"));
            }
            tile_bsc = o.concat(tb_parts, 0, "tu_tbsc");
        }
        const auto kc_all = g.input("k_cache", DType::BF16, {KV, cap_, D});
        const auto vc_all = g.input("v_cache", DType::BF16, {KV, cap_, D});
        const auto [ot0, ot1] = run_tiled_sparse(tile_bsc, qh[0], qh[1], kc_all, vc_all, 0, T, env_msel, "tu_");
        outs.push_back(ot0);
        outs.push_back(ot1);
    } else {
        // 1. Indexer block scores [T, NB]
        const auto sc4 = o.reshape(o.linear_bf16(o.reshape(idx_q, {uint64_t(T) * INH, ID}, "iq2"), blk_k, "isc", DType::F32),
                                   {T, INH, NB}, "sc4");
        const auto bsc = o.temp("bsc", DType::F32, {T, NB});
        g.op("custom_q4e_qsa_score_gaudi2", {sc4, pos0}, {bsc});

        // 2. Build exact QSA sparse + causal mask [1, 1, T, Sb]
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
    TensorId y_a = kNoTensor;
    if (use_f8q) {
        const auto gated_f8 = o.temp("agf8", DType::F8,  {T, NH * D});
        const auto gated_sc = o.temp("agsc", DType::F32, {T, 1});
        g.op("custom_q4e_qsa_gate_q8_gaudi2", {outs[0], outs[1], gate}, {gated_f8, gated_sc});
        const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
        const auto o_s = g.input("attn.o.s", DType::F32, {H});
        y_a = o.fp8_gemm(gated_f8, gated_sc, o_w, o_s, "oproj");
    } else {
        const auto att = o.reshape(o.transpose(o.concat(outs, 0, "ocat"), {1, 0, 2}, "ot"), {T, NH * D}, "att2");
        const auto gated = o.mul(att, o.unary("sigmoid", gate, "gsig"), "agated");
        if (fp8) {
            const auto o_w = g.input("attn.o",   DType::F8,  {H, NH * D});
            const auto o_s = g.input("attn.o.s", DType::F32, {H});
            y_a = o.fp8_linear(gated, o_w, o_s, "oproj");
        } else {
            const auto o_w = g.input("attn.o", DType::BF16, {H, NH * D});
            y_a = o.linear_bf16(gated, o_w, "oproj");
        }
    }

    if (with_moe) {
        const auto h_mid = o.temp("h_mid", DType::BF16, {T, HC_H});
        g.op("custom_q4e_hc_inject_bf16_gaudi2", {h_in, y_a, inj_a}, {h_mid});
        const auto [x_m, inj_m] = build_hc_read(o, "mhc.", h_mid, T, true, false);
        const auto h_out = build_moe(o, "mlp.", h_mid, x_m, inj_m, T);
        output(g, "h_out", h_out);
    } else {
        const float eps = cfg_.eps;
        const auto mhc_nw = g.input("mhc.norm", DType::BF16, {HC_H});
        const auto h_mid  = o.temp("h_mid",  DType::BF16, {T, HC_H});
        const auto hn_mid = o.temp("hn_mid", DType::BF16, {T, HC_H});
        g.op("custom_q4e_hc_inject_norm_bf16_gaudi2", {h_in, y_a, inj_a, mhc_nw}, {h_mid, hn_mid}, &eps, sizeof(eps));
        output(g, "h_out", h_mid);
        output(g, "hn_out", hn_mid);
    }

    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::head_recipe(uint32_t T, bool argmax_only) {
    const std::string key = "q4e_head_T" + std::to_string(T) + (argmax_only ? "_am" : "_lg");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t HC_H = cfg_.hc_hidden(), H = cfg_.hidden, V = cfg_.vocab;
    const auto h_in = g.input("h_in", DType::BF16, {T, HC_H});
    // Slice last token row [1, HC_H]
    TensorId h_last = h_in;
    if (T > 1) h_last = o.split(h_in, 0, {T - 1, 1}, "hlast")[1];
    const auto [x_fin, _unused] = build_hc_read(o, "final_hc.", h_last, 1, false);
    (void)_unused;
    const auto lm_w = g.input("lm_head", DType::BF16, {V, H});
    const auto lg = o.linear_bf16(x_fin, lm_w, "logits", DType::F32);
    if (argmax_only) {
        const auto am = o.argmax(lg, "am");
        output(g, "argmax_out", am);
    } else {
        output(g, "logits_out", lg);
    }
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::head_batch_recipe(uint32_t B, uint32_t L_seq, bool argmax_only) {
    const std::string key = "q4e_head_B" + std::to_string(B) + "x" + std::to_string(L_seq) + (argmax_only ? "_am" : "_lg");
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    Ops o(g);
    const uint64_t T_tot = uint64_t(B) * L_seq;
    const uint64_t HC_H = cfg_.hc_hidden(), H = cfg_.hidden, V = cfg_.vocab;
    const auto h_in = g.input("h_in", DType::BF16, {T_tot, HC_H});
    TensorId h_last = h_in;
    if (L_seq > 1) {
        const auto h3 = o.reshape(h_in, {B, L_seq, HC_H}, "hb3");
        h_last = o.reshape(o.split(h3, 1, {L_seq - 1, 1}, "hlast")[1], {B, HC_H}, "hl2");
    }
    const auto [x_fin, _unused] = build_hc_read(o, "final_hc.", h_last, B, false);
    (void)_unused;
    const auto lm_w = g.input("lm_head", DType::BF16, {V, H});
    const auto lg = o.linear_bf16(x_fin, lm_w, "logits", DType::F32);
    if (argmax_only) {
        const auto am = o.argmax(lg, "am");
        output(g, "argmax_out", am);
    } else {
        output(g, "logits_out", lg);
    }
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

Recipe& Qwen4Exp::hc_mean_recipe(uint32_t T, int32_t tap_idx) {
    const std::string key = "q4e_hc_mean_T" + std::to_string(T) + "_k" + std::to_string(tap_idx);
    if (auto it = recipes_.find(key); it != recipes_.end()) return *it->second;
    GraphBuilder g(dev_);
    const auto h_in = g.input("h_in", DType::BF16, {T, cfg_.hc_hidden()});
    const auto taps = g.input("taps_out", DType::BF16, {T, 5 * cfg_.hidden});
    g.op("custom_q4e_hc_mean_bf16_gaudi2", {h_in}, {taps}, &tap_idx, sizeof(tap_idx));
    auto r = g.compile(key);
    return *(recipes_[key] = std::move(r));
}

// ------------------------------------------------------------------------------------------------------------- Execution
void Qwen4Exp::enqueue(Recipe& r, const std::vector<Binding>& all) {
    const auto rts = r.tensors();
    std::vector<Binding> used;
    used.reserve(rts.size());
    for (const auto& b : all) {
        for (const auto& td : rts) {
            if (td.name == b.name) {
                used.push_back(b);
                break;
            }
        }
    }
    r.enqueue(stream_, used);
}

uint32_t Qwen4Exp::dense_bucket(uint32_t rows) const {
    for (uint32_t b : {128u, 256u, 512u, 1024u, 2048u})
        if (rows <= b) return b;
    return 2048u;
}

uint32_t Qwen4Exp::block_bucket(uint32_t nb) const {
    for (uint32_t b : {1024u, 2048u, 4096u, 8192u, 16384u, 32768u, 65536u})
        if (nb <= b) return std::min(b, cap_ / cfg_.indexer_compress);
    return cap_ / cfg_.indexer_compress;
}

void Qwen4Exp::spin_sync_stream() const {
    sync_ev_.record(stream_);
    while (!sync_ev_.ready()) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
}

void Qwen4Exp::build_rope_tables(std::span<const std::array<int32_t, 3>> pos3d, float* cos_dst, float* sin_dst) const {
    const uint32_t r2 = cfg_.rotary_dim / 2;  // 32
    const uint32_t T = uint32_t(pos3d.size());
    if (T == 0) return;
    // Fast path for contiguous 1D text positions (pos3d[t] == {p0+t, p0+t, p0+t}):
    // 32 trig calls instead of 32 * T = 65,536..131,072 trig calls, re-anchored every 256 tokens (1e-15 accuracy).
    bool is_1d_seq = (pos3d[0][0] == pos3d[0][1] && pos3d[0][0] == pos3d[0][2]);
    const int32_t p0 = pos3d[0][0];
    if (is_1d_seq) {
        for (uint32_t t = 1; t < T; ++t) {
            const int32_t exp_p = p0 + int32_t(t);
            if (pos3d[t][0] != exp_p || pos3d[t][1] != exp_p || pos3d[t][2] != exp_p) {
                is_1d_seq = false;
                break;
            }
        }
    }
    if (is_1d_seq && T >= 16) {
        double dc[64], ds[64], cc[64], ss[64];
        for (uint32_t i = 0; i < r2; ++i) {
            const double f = double(inv_freq_[i]);
            dc[i] = std::cos(f);
            ds[i] = std::sin(f);
        }
        for (uint32_t t = 0; t < T; ++t) {
            if ((t & 255u) == 0u) {
                const double p = double(p0 + int32_t(t));
                for (uint32_t i = 0; i < r2; ++i) {
                    const double ang = p * double(inv_freq_[i]);
                    cc[i] = std::cos(ang);
                    ss[i] = std::sin(ang);
                }
            }
            float* cd = cos_dst + uint64_t(t) * r2;
            float* sd = sin_dst + uint64_t(t) * r2;
            for (uint32_t i = 0; i < r2; ++i) {
                cd[i] = from_bf16(to_bf16(float(cc[i])));
                sd[i] = from_bf16(to_bf16(float(ss[i])));
                const double nc = cc[i] * dc[i] - ss[i] * ds[i];
                const double ns = ss[i] * dc[i] + cc[i] * ds[i];
                cc[i] = nc;
                ss[i] = ns;
            }
        }
        return;
    }
    // Interleaved MRoPE matching Qwen4ExpTextRotaryEmbedding::recomposition_frequencies:
    // dim 0 (T) everywhere except offset 1,4,7,... (length sec[1]*3) -> H and offset 2,5,8,... (length sec[2]*3) -> W.
    const uint32_t h_lim = (cfg_.mrope_section.size() >= 2) ? cfg_.mrope_section[1] * 3 : 0;
    const uint32_t w_lim = (cfg_.mrope_section.size() >= 3) ? cfg_.mrope_section[2] * 3 : 0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < r2; ++i) {
            int dim = 0;
            if (i < h_lim && (i % 3) == 1) dim = 1;
            else if (i < w_lim && (i % 3) == 2) dim = 2;
            const double ang = double(pos3d[t][dim]) * double(inv_freq_[i]);
            // Note: PyTorch computes cos/sin in F32 then casts to BF16 before apply_rotary_pos_emb!
            cos_dst[t * r2 + i] = from_bf16(to_bf16(float(std::cos(ang))));
            sin_dst[t * r2 + i] = from_bf16(to_bf16(float(std::sin(ang))));
        }
    }
}

void Qwen4Exp::run_chunk(std::span<const int32_t> tokens, std::span<const std::array<int32_t, 3>> pos3d,
                         bool want_logits, std::vector<float>* logits, int32_t* argmax_out,
                         std::span<const ImageSpan> imgs, uint32_t chunk_tok_off, bool capture_df2) {
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0 || T > kMaxT) throw std::invalid_argument("qwen4_exp: bad chunk T");
    if (T == 1 && !dump_ && imgs.empty() && direct_enabled_ && direct_ && direct_->ready()) {
        if (synapse_dirty_) {
            stream_.synchronize();
            synapse_dirty_ = false;
        }
        direct_->step(tokens[0], pos3d[0], want_logits, logits, argmax_out);
        return;
    }
    synapse_dirty_ = true;
    if (pos_ + T > max_ctx_) throw std::runtime_error("qwen4_exp: context length exceeded max_context");
    if (pos_ + T > cap_) set_capacity(round_capacity(pos_ + T));

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t r2 = cfg_.rotary_dim / 2;
    const uint32_t total_rows = pos_ + T;
    const bool dense_qsa = (total_rows <= cfg_.indexer_budget);
    const uint32_t Sb = dense_qsa ? dense_bucket(total_rows)
                                  : std::min(cap_, ((total_rows + 1023u) / 1024u) * 1024u);

    // Prepare host staging: ids | rows | pos0 | cos | sin | mask (if dense) | ple_emb (if enabled)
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
    const bool direct_pf = (T == 128u || T == 512u || T == 1024u || T == 2048u || T == 4096u || T == 8192u) &&
                           direct_enabled_ && direct_ && direct_->prefill_ready() && T <= direct_->prefill_max_t();
    const bool overlap_ple = cfg_.ple.enabled && ple_.loaded() && cfg_.ple.layer_idx > 0 &&
                             !cfg_.is_qsa[0] && direct_pf && !dump_ && T >= 1024u;
    if (cfg_.ple.enabled && ple_.loaded() && !overlap_ple) {
        ple_.lookup(tokens, ple_ctx_, reinterpret_cast<uint16_t*>(base + o_ple));
    }

    stream_.upload(staging_, o_ids,  ids_,  0, T * 4);
    stream_.upload(staging_, o_rows, rows_, 0, T * 4);
    stream_.upload(staging_, o_pos0, pos0_, 0, 4);
    stream_.upload(staging_, o_cos,  cos_buf_, 0, uint64_t(T) * r2 * 4);
    stream_.upload(staging_, o_sin,  sin_buf_, 0, uint64_t(T) * r2 * 4);
    if (need_mask_upload) {
        stream_.upload(staging_, o_mask, mask_buf_, 0, uint64_t(T) * Sb * 2);
        mask_cached_pos_ = pos_;
        mask_cached_T_   = T;
        mask_cached_Sb_  = Sb;
    }
    if (cfg_.ple.enabled && ple_.loaded() && !overlap_ple) stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);

    // 1. Embedding -> h_buf_[0] (with optional vision feature overwrite into all 4 HC streams)
    int cur_h = 0;
    {
        auto& r = embed_recipe(T);
        const std::vector<Binding> b = {
            w_.bind("embed", "embed"),
            {"ids", &ids_, 0},
            {"h_out", &h_buf_[cur_h], 0},
        };
        enqueue(r, b);
    }
    if (!imgs.empty()) {
        // Overwrite image token embeddings across all 4 HC streams of h_buf_[cur_h]
        const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
        const bool fast_scatter = direct_enabled_ && direct_ && direct_->img_scatter_ready();
        if (fast_scatter) spin_sync_stream();
        for (const auto& img : imgs) {
            const uint32_t i0 = img.start, i1 = img.start + img.tokens();
            const uint32_t c0 = chunk_tok_off, c1 = chunk_tok_off + T;
            const uint32_t o0 = std::max(i0, c0), o1 = std::min(i1, c1);
            if (o0 >= o1) continue;
            if (fast_scatter) {
                const uint64_t src_addr = img.feats->address() + img.offset + uint64_t(o0 - i0) * H * 2;
                const uint64_t dst_addr = h_buf_[cur_h].address() + uint64_t(o0 - c0) * HC_H * 2;
                direct_->scatter_image_features(src_addr, dst_addr, o1 - o0);
            } else {
                for (uint32_t tok = o0; tok < o1; ++tok) {
                    const uint64_t src_off = img.offset + uint64_t(tok - i0) * H * 2;
                    const uint32_t row = tok - c0;
                    for (uint32_t s = 0; s < cfg_.hc_count; ++s) {
                        const uint64_t dst_off = (uint64_t(row) * HC_H + uint64_t(s) * H) * 2;
                        stream_.copy(*img.feats, src_off, h_buf_[cur_h], dst_off, H * 2);
                    }
                }
            }
        }
    }

    if (dump_) {
        dump_out_.clear();
        ple_dump_out_.clear();
    }
    const int next_side = 1 - state_side_;
    const int next_ssm = (T == 1) ? ssm_side_ : (1 - ssm_side_);
    const uint32_t nb_now = total_rows / cfg_.indexer_compress;
    const uint32_t NB = dense_qsa ? 0 : block_bucket(nb_now);
    const bool fp8_syn = direct_enabled_ && direct_ && direct_->fp8_dense_ready() &&
                         (T >= 512u || direct_->fp8_only_dense());
    auto push_lin = [&](std::vector<Binding>& b, const char* tname, const std::string& wname) {
        if (fp8_syn) {
            if (const auto* fw = direct_->find_fp8_weight(wname)) {
                b.push_back({tname, &direct_->fp8_w_q_buf(), fw->q_off});
                b.push_back({std::string(tname) + ".s", &direct_->fp8_w_snat_buf(), fw->snat_off});
                b.push_back({std::string(tname) + ".si", &direct_->fp8_w_sint_buf(), fw->sint_off});
                return;
            }
        }
        b.push_back(w_.bind(tname, wname));
    };
    static const bool prof_chunk = std::getenv("G2E_Q4E_PROF") != nullptr;
    const bool do_prof = prof_chunk && direct_pf && T >= 1024u;
    double pf_ms_pre = 0.0, pf_ms_ple = 0.0, pf_ms_gdn = 0.0, pf_ms_qsa = 0.0, pf_ms_moe = 0.0, pf_ms_head = 0.0, pf_ms_df2 = 0.0;
    auto ms_since = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    if (do_prof) {
        stream_.synchronize();
        pf_ms_pre = ms_since(t0);
    }

    // 2. All 48 decoder layers
    const bool can_cb_norm = direct_pf && direct_->prefill_fuse_cb_norm();
    bool ahc_hn_ready = false;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.ple.enabled && i == cfg_.ple.layer_idx && ple_.loaded()) {
            ahc_hn_ready = false;
            const auto tp_ple = std::chrono::steady_clock::now();
            const bool ple_f8 = fp8_syn && direct_->find_fp8_weight(Lw(i, "ple.key_proj")) &&
                                direct_->find_fp8_weight(Lw(i, "ple.value_proj"));
            auto& r = ple_recipe(T, ple_f8);
            std::vector<Binding> b = {
                {"h_in", &h_buf_[cur_h], 0},
                {"ple_emb", &ple_emb_, 0},
                w_.bind("ple.norm_key", Lw(i, "ple.norm_key")),
                w_.bind("ple.norm_query", Lw(i, "ple.norm_query")),
                w_.bind("ple.norm_conv", Lw(i, "ple.norm_conv")),
                w_.bind("ple.conv_w", Lw(i, "ple.conv_w")),
                {"ple_state_in", &ple_conv_[state_side_], 0},
                {"h_out", &h_buf_[1 - cur_h], 0},
                {"ple_state_out", &ple_conv_[next_side], 0},
            };
            push_lin(b, "ple.key_proj", Lw(i, "ple.key_proj"));
            push_lin(b, "ple.value_proj", Lw(i, "ple.value_proj"));
            enqueue(r, b);
            if (do_prof) { stream_.synchronize(); pf_ms_ple += ms_since(tp_ple); }
            cur_h = 1 - cur_h;
            if (dump_) {
                const uint64_t bytes = uint64_t(T) * cfg_.hc_hidden() * 2;
                ple_dump_out_.resize(bytes / 2);
                stream_.download(h_buf_[cur_h], 0, staging_, 0, bytes);
                stream_.synchronize();
                std::memcpy(ple_dump_out_.data(), staging_.data(), bytes);
            }
        }

        // Common bindings for Hyper-Connections & MoE (keep ahc/mhc down/up BF16: 2.3x faster than FP8 at R=256!)
        auto push_hc = [&](std::vector<Binding>& b, const char* dst_p, const char* src_p) {
            b.push_back(w_.bind(std::string(dst_p) + "norm", Lw(i, (std::string(src_p) + "norm").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "down", Lw(i, (std::string(src_p) + "down").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "up",   Lw(i, (std::string(src_p) + "up").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "inj",  Lw(i, (std::string(src_p) + "inj").c_str())));
        };
        auto push_moe = [&](std::vector<Binding>& b) {
            b.push_back(w_.bind("mlp.gate_sh", Lw(i, "mlp.gate_sh")));
            b.push_back(w_.bind("mlp.sh_gate", Lw(i, "mlp.sh_gate")));
            b.push_back(w_.bind("mlp.sh_dn",   Lw(i, "mlp.sh_dn")));
            b.push_back(w_.bind("mlp.w13_wq",  Lw(i, "w13.wq")));
            b.push_back(w_.bind("mlp.w13_bs",  Lw(i, "w13.bs")));
            b.push_back(w_.bind("mlp.w13_g",   Lw(i, "w13.g")));
            b.push_back(w_.bind("mlp.w2_wq",   Lw(i, "w2.wq")));
            b.push_back(w_.bind("mlp.w2_bs",   Lw(i, "w2.bs")));
            b.push_back(w_.bind("mlp.w2_g",    Lw(i, "w2.g")));
        };

        const bool next_ahc = can_cb_norm && (i + 1u < cfg_.layers) &&
                              !(cfg_.ple.enabled && ple_.loaded() && (i + 1u == cfg_.ple.layer_idx));
        if (!cfg_.is_qsa[i]) {
            const uint32_t gi = uint32_t(gdn_idx_[i]);
            auto& r = gdn_layer_recipe(T, !direct_pf, fp8_syn, ahc_hn_ready);
            std::vector<Binding> b = {
                {"h_in", &h_buf_[cur_h], 0},
                {"h_out", &h_buf_[1 - cur_h], 0},
                w_.bind("gdn.ba",      Lw(i, "gdn.ba")),
                w_.bind("gdn.conv",    Lw(i, "gdn.conv")),
                w_.bind("gdn.neg_a",   Lw(i, "gdn.neg_a")),
                w_.bind("gdn.dt_bias", Lw(i, "gdn.dt_bias")),
                w_.bind("gdn.norm",    Lw(i, "gdn.norm")),
                {"conv_in",     &gdn_conv_[state_side_][gi], 0},
                {"conv_out",    &gdn_conv_[next_side][gi], 0},
                {"ssm_in",      &gdn_ssm_[ssm_side_][gi], 0},
                {"ssm_out",     &gdn_ssm_[next_ssm][gi], 0},
                {"gdn_idx0",    &gdn_idx0_, 0},
                {"gdn_acc1",    &gdn_acc1_, 0},
            };
            if (ahc_hn_ready) b.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
            push_lin(b, "gdn.qkvz", Lw(i, "gdn.qkvz"));
            push_lin(b, "gdn.out",  Lw(i, "gdn.out"));
            push_hc(b, "ahc.", "ahc.");
            if (!direct_pf) {
                push_hc(b, "mhc.", "mhc.");
                push_moe(b);
            } else {
                b.push_back(w_.bind("mhc.norm", Lw(i, "mhc.norm")));
                b.push_back({"hn_out", &direct_->prefill_hn_buf(), 0});
            }
            for (const auto& [ck, cb] : chunk_consts_) b.push_back({ck, &cb, 0});
            const auto tp_g = std::chrono::steady_clock::now();
            enqueue(r, b);
            cur_h = 1 - cur_h;
            if (i == 0 && overlap_ple) {
                ple_.lookup(tokens, ple_ctx_, reinterpret_cast<uint16_t*>(base + o_ple));
                stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T) * cfg_.hidden * 2);
            }
            if (direct_pf) {
                spin_sync_stream();
                if (do_prof) pf_ms_gdn += ms_since(tp_g);
                const auto tp_m = std::chrono::steady_clock::now();
                direct_->prefill_moe_layer(i, T, T, h_buf_[cur_h].address(), h_buf_[1 - cur_h].address(), true, next_ahc);
                if (do_prof) pf_ms_moe += ms_since(tp_m);
                cur_h = 1 - cur_h;
                ahc_hn_ready = next_ahc;
            }
        } else {
            const uint32_t qi = uint32_t(qsa_idx_[i]);
            const auto tp_q = std::chrono::steady_clock::now();
            // Stage A: HC read + QKV/Idx projection + prep + KV commit + Indexer block pool
            {
                auto& rpre = qsa_pre_recipe(T, fp8_syn, ahc_hn_ready, dense_qsa && (pos_ & 3u) == 0u);
                std::vector<Binding> b = {
                    {"h_in",            &h_buf_[cur_h], 0},
                    {"inj_out",         &inj_scr_, 0},
                    w_.bind("attn.q_norm",  Lw(i, "attn.q_norm")),
                    w_.bind("attn.k_norm",  Lw(i, "attn.k_norm")),
                    w_.bind("attn.idx_qn",  Lw(i, "attn.idx_qn")),
                    w_.bind("attn.idx_kn",  Lw(i, "attn.idx_kn")),
                    {"cos",             &cos_buf_, 0},
                    {"sin",             &sin_buf_, 0},
                    {"rows",            &rows_, 0},
                    {"pos0",            &pos0_, 0},
                    {"idx_tail_k_in",   &idx_tail_k_[state_side_][qi], 0},
                    {"idx_tail_cs_in",  &idx_tail_cs_[state_side_][qi], 0},
                    {"q_out",           &q_scr_, 0},
                    {"gate_out",        &gate_scr_, 0},
                    {"k_cache",         &k_cache_[qi], 0},
                    {"v_cache",         &v_cache_[qi], 0},
                    {"idx_q_out",       &idx_q_scr_, 0},
                    {"idx_blk_k",       &idx_blk_k_[qi], 0},
                    {"idx_tail_k_out",  &idx_tail_k_[next_side][qi], 0},
                    {"idx_tail_cs_out", &idx_tail_cs_[next_side][qi], 0},
                };
                if (ahc_hn_ready) b.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
                push_lin(b, "attn.qkv_idx", Lw(i, "attn.qkv_idx"));
                push_hc(b, "ahc.", "ahc.");
                enqueue(rpre, b);
            }
            // Stage B: Attention (dense <= 2048, sparse O(1) decode > 2048, sparse prefill > 2048) + o_proj + HC + MoE
            {
                Recipe& rpost = dense_qsa ? qsa_post_dense_recipe(T, Sb, !direct_pf, fp8_syn, causal_zero)
                              : (T == 1)  ? qsa_post_sparse_decode_recipe(NB, fp8_syn)
                                          : qsa_post_sparse_prefill_recipe(T, NB, Sb, !direct_pf, fp8_syn, pos_ == 0);
                const uint64_t head_stride = uint64_t(cap_) * cfg_.head_dim * 2;
                std::vector<Binding> b = {
                    {"h_in",      &h_buf_[cur_h], 0},
                    {"h_out",     &h_buf_[1 - cur_h], 0},
                    {"q_in",      &q_scr_, 0},
                    {"gate_in",   &gate_scr_, 0},
                    {"inj_in",    &inj_scr_, 0},
                    {"idx_q_in",  &idx_q_scr_, 0},
                    {"idx_blk_k", &idx_blk_k_[qi], 0},
                    {"k_cache",   &k_cache_[qi], 0},
                    {"v_cache",   &v_cache_[qi], 0},
                    {"kc0",       &k_cache_[qi], 0},
                    {"kc1",       &k_cache_[qi], head_stride},
                    {"vc0",       &v_cache_[qi], 0},
                    {"vc1",       &v_cache_[qi], head_stride},
                    {"mask",      &mask_buf_, 0},
                    {"pos0",      &pos0_, 0},
                };
                push_lin(b, "attn.o", Lw(i, "attn.o"));
                if (!direct_pf) {
                    push_hc(b, "mhc.", "mhc.");
                    push_moe(b);
                } else {
                    b.push_back(w_.bind("mhc.norm", Lw(i, "mhc.norm")));
                    b.push_back({"hn_out", &direct_->prefill_hn_buf(), 0});
                }
                enqueue(rpost, b);
                cur_h = 1 - cur_h;
                if (direct_pf) {
                    spin_sync_stream();
                    if (do_prof) pf_ms_qsa += ms_since(tp_q);
                    const auto tp_m = std::chrono::steady_clock::now();
                    direct_->prefill_moe_layer(i, T, T, h_buf_[cur_h].address(), h_buf_[1 - cur_h].address(), true, next_ahc);
                    if (do_prof) pf_ms_moe += ms_since(tp_m);
                    cur_h = 1 - cur_h;
                    ahc_hn_ready = next_ahc;
                }
            }
        }

        if (capture_df2 && dflash2_ && i < tap_idx_map_.size() && tap_idx_map_[i] >= 0) {
            auto& rm = hc_mean_recipe(T, int32_t(tap_idx_map_[i]));
            const std::vector<Binding> bm = {
                {"h_in", &h_buf_[cur_h], 0},
                {"taps_out", &taps_dev_, 0},
            };
            enqueue(rm, bm);
        }

        if (dump_) {
            const uint64_t bytes = uint64_t(T) * cfg_.hc_hidden() * 2;
            std::vector<uint16_t> d(bytes / 2);
            stream_.download(h_buf_[cur_h], 0, staging_, 0, bytes);
            stream_.synchronize();
            std::memcpy(d.data(), staging_.data(), bytes);
            dump_out_.push_back(std::move(d));
        }
    }

    const uint32_t chunk_pos0 = pos_;
    state_side_ = next_side;
    ssm_side_ = next_ssm;
    pos_ += T;

    // 3. Final hyper_connection_mixer + lm_head (if requested)
    const auto tp_hd = std::chrono::steady_clock::now();
    if (want_logits || argmax_out) {
        const bool am_only = (argmax_out != nullptr && !want_logits);
        auto& rh = head_recipe(T, am_only);
        const std::vector<Binding> b = {
            {"h_in",          &h_buf_[cur_h], 0},
            w_.bind("final_hc.norm", "final_hc.norm"),
            w_.bind("final_hc.down", "final_hc.down"),
            w_.bind("final_hc.up",   "final_hc.up"),
            w_.bind("lm_head",       "lm_head"),
            {"logits_out",    &logits_, 0},
            {"argmax_out",    &argmax_buf_, 0},
        };
        enqueue(rh, b);
        if (am_only) {
            stream_.download(argmax_buf_, 0, staging_, 0, 4);
            stream_.synchronize();
            *argmax_out = *staging_.as<int32_t>();
        } else {
            const uint64_t bytes = uint64_t(cfg_.vocab) * 4;
            logits->resize(cfg_.vocab);
            stream_.download(logits_, 0, staging_, 0, bytes);
            stream_.synchronize();
            std::memcpy(logits->data(), staging_.data(), bytes);
            if (argmax_out) {
                *argmax_out = int32_t(std::max_element(logits->begin(), logits->end()) - logits->begin());
            }
        }
    } else {
        stream_.synchronize();
    }
    if (do_prof) pf_ms_head = ms_since(tp_hd);
    if (dflash2_ && dflash2_->ready() && taps_dev_.address() != 0) {
        if (capture_df2) {
            const auto tp_df = std::chrono::steady_clock::now();
            synapse_dirty_ = false;
            dflash2_->ingest_context(taps_dev_.address(), T, chunk_pos0);
            if (do_prof) pf_ms_df2 = ms_since(tp_df);
        } else {
            dflash2_->set_ctx_pos(active_slot_, chunk_pos0 + T);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    last_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (do_prof) {
        std::fprintf(stderr, "[q4e_pf_prof T=%u pos=%u %s] tot=%.1f ms (%.0f tok/s) | pre=%.1f ple=%.1f gdn36=%.1f (%.2f/L) qsa12=%.1f (%.2f/L) moe48=%.1f (%.2f/L) head=%.1f df2=%.1f\n",
                     T, chunk_pos0, dense_qsa ? "dense" : "sparse", last_ms_, double(T) * 1000.0 / last_ms_,
                     pf_ms_pre, pf_ms_ple, pf_ms_gdn, pf_ms_gdn / double(n_gdn_),
                     pf_ms_qsa, pf_ms_qsa / double(n_qsa_), pf_ms_moe, pf_ms_moe / double(cfg_.layers),
                     pf_ms_head, pf_ms_df2);
    }
}

void Qwen4Exp::run_tail_direct(std::span<const int32_t> tokens, bool want_logits,
                               std::vector<float>* logits, int32_t* argmax_out) {
    if (tokens.empty()) return;
    if (synapse_dirty_) {
        stream_.synchronize();
        synapse_dirty_ = false;
    }
    size_t done = 0;
    const bool has_v16 = direct_->verify16_ready();
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        if (rem >= 2u && has_v16 && pos_ + 16u <= max_ctx_) {
            const uint32_t acc = uint32_t(std::min<size_t>(rem, 16u));
            const bool last = (done + acc == tokens.size());
            std::array<int32_t, 16> blk{}, par{}, path{};
            std::array<std::array<int32_t, 3>, 16> pos3d{};
            for (uint32_t k = 0; k < 16u; ++k) {
                blk[k] = (k < acc) ? tokens[done + k] : tokens[done + acc - 1];
                par[k] = int32_t(k) - 1;
                path[k] = int32_t(k);
                const int32_t p = int32_t(int64_t(pos_ + k) + mrope_delta_);
                pos3d[k] = {p, p, p};
            }
            std::vector<float> vflat;
            std::array<int32_t, 16> vam{};
            const bool need_lg = last && want_logits && (logits != nullptr);
            const bool need_am = last && (argmax_out != nullptr) && !need_lg;
            direct_->verify_block16(blk, pos3d, par, need_lg, need_lg ? &vflat : nullptr,
                                    need_am ? &vam : nullptr);
            if (need_lg) {
                const float* row = vflat.data() + uint64_t(acc - 1u) * cfg_.vocab;
                logits->assign(row, row + cfg_.vocab);
                if (argmax_out) {
                    *argmax_out = int32_t(std::max_element(logits->begin(), logits->end()) - logits->begin());
                }
            } else if (need_am) {
                *argmax_out = vam[acc - 1u];
            }
            direct_->commit_verify16(acc, std::span<const int32_t>(path.data(), acc),
                                     tokens.subspan(done, acc));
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

std::vector<float> Qwen4Exp::forward(std::span<const int32_t> tokens, bool want_logits) {
    std::vector<float> out;
    if (tokens.empty()) return out;
    const bool use_dpf = direct_enabled_ && direct_ && direct_->prefill_ready();
    static const bool direct_tail = !(std::getenv("G2E_Q4E_DIRECT_TAIL") &&
                                      std::string(std::getenv("G2E_Q4E_DIRECT_TAIL")) == "0");
    static const uint32_t env_max_pf_t = []() {
        const char* e = std::getenv("G2E_Q4E_MAX_PF_T");
        return (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 8192u;
    }();
    const uint32_t dpf_max = use_dpf ? std::min(direct_->prefill_max_t(), env_max_pf_t) : 0u;
    size_t done = 0;
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        if (rem < 128u && direct_tail && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            run_tail_direct(tokens.subspan(done), want_logits, want_logits ? &out : nullptr, nullptr);
            break;
        }
        uint32_t T = 1;
        if (use_dpf) {
            static const bool allow_tile_pf = !(std::getenv("G2E_Q4E_QSA_TILE") && std::string(std::getenv("G2E_Q4E_QSA_TILE")) == "0");
            for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                // Tiled QSA sc4 keeps workspace <= 1.25 GiB at full T=8192 up to 256K; only cap if QSA_TILE=0!
                const uint32_t eff_max = allow_tile_pf ? dpf_max
                                       : ((pos_ + c > 131072u) ? std::min(dpf_max, 2048u)
                                          : (pos_ + c > 65536u) ? std::min(dpf_max, 4096u) : dpf_max);
                if (c <= eff_max && rem >= c) { T = c; break; }
            }
        } else {
            for (uint32_t c : {64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                if (rem >= c) { T = c; break; }
            }
        }
        std::vector<std::array<int32_t, 3>> pos3d(T);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t p = int32_t(int64_t(pos_ + t) + mrope_delta_);
            pos3d[t] = {p, p, p};
        }
        const bool last = (done + T == tokens.size());
        const bool need_df2 = !dflash2_ || (rem - T) < dflash2_->config().sliding_window;
        run_chunk(tokens.subspan(done, T), pos3d, last && want_logits, last && want_logits ? &out : nullptr, nullptr,
                  {}, 0, need_df2);
        done += T;
    }
    return out;
}

int32_t Qwen4Exp::forward_argmax(std::span<const int32_t> tokens) {
    if (tokens.empty()) return 0;
    int32_t ans = 0;
    const bool use_dpf = direct_enabled_ && direct_ && direct_->prefill_ready();
    static const bool direct_tail = !(std::getenv("G2E_Q4E_DIRECT_TAIL") &&
                                      std::string(std::getenv("G2E_Q4E_DIRECT_TAIL")) == "0");
    static const uint32_t env_max_pf_t = []() {
        const char* e = std::getenv("G2E_Q4E_MAX_PF_T");
        return (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 8192u;
    }();
    const uint32_t dpf_max = use_dpf ? std::min(direct_->prefill_max_t(), env_max_pf_t) : 0u;
    size_t done = 0;
    while (done < tokens.size()) {
        const size_t rem = tokens.size() - done;
        if (rem < 128u && direct_tail && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            run_tail_direct(tokens.subspan(done), false, nullptr, &ans);
            break;
        }
        uint32_t T = 1;
        if (use_dpf) {
            static const bool allow_tile_pf = !(std::getenv("G2E_Q4E_QSA_TILE") && std::string(std::getenv("G2E_Q4E_QSA_TILE")) == "0");
            for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                // Tiled QSA sc4 keeps workspace <= 1.25 GiB at full T=8192 up to 256K; only cap if QSA_TILE=0!
                const uint32_t eff_max = allow_tile_pf ? dpf_max
                                       : ((pos_ + c > 131072u) ? std::min(dpf_max, 2048u)
                                          : (pos_ + c > 65536u) ? std::min(dpf_max, 4096u) : dpf_max);
                if (c <= eff_max && rem >= c) { T = c; break; }
            }
        } else {
            for (uint32_t c : {64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                if (rem >= c) { T = c; break; }
            }
        }
        std::vector<std::array<int32_t, 3>> pos3d(T);
        for (uint32_t t = 0; t < T; ++t) {
            const int32_t p = int32_t(int64_t(pos_ + t) + mrope_delta_);
            pos3d[t] = {p, p, p};
        }
        const bool last = (done + T == tokens.size());
        const bool need_df2 = !dflash2_ || (rem - T) < dflash2_->config().sliding_window;
        run_chunk(tokens.subspan(done, T), pos3d, false, nullptr, last ? &ans : nullptr, {}, 0, need_df2);
        done += T;
    }
    return ans;
}

void Qwen4Exp::prefill_batch(std::span<const uint32_t> slots, std::span<const std::span<const int32_t>> chunks,
                             bool want_logits, std::vector<std::vector<float>>* logits_out,
                             std::vector<int32_t>* argmax_out, bool capture_df2) {
    const uint32_t B = uint32_t(slots.size());
    if (B == 0 || chunks.size() != B) throw std::invalid_argument("qwen4_exp: prefill_batch size mismatch");
    const uint32_t L_seq = uint32_t(chunks[0].size());
    const uint32_t T_tot = B * L_seq;
    static const bool allow_tile_pb = !(std::getenv("G2E_Q4E_QSA_TILE") && std::string(std::getenv("G2E_Q4E_QSA_TILE")) == "0");
    bool large_ctx_cap = false;
    if (!allow_tile_pb) {
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t tot_b = slot_position(slots[b]) + L_seq;
            if ((tot_b > 131072u && L_seq > 2048u) || (tot_b > 65536u && L_seq > 4096u)) {
                large_ctx_cap = true;
                break;
            }
        }
    }
    if (B == 1 || large_ctx_cap || !direct_enabled_ || !direct_ || !direct_->prefill_ready() || T_tot > direct_->prefill_max_t() ||
        T_tot > kMaxT || B > 8u || (L_seq % 64u) != 0u ||
        !(T_tot == 128u || T_tot == 512u || T_tot == 1024u || T_tot == 2048u || T_tot == 4096u || T_tot == 8192u)) {
        // Fallback: run each slot sequentially
        const uint32_t saved = active_slot_;
        if (logits_out) logits_out->resize(B);
        if (argmax_out) argmax_out->resize(B);
        for (uint32_t b = 0; b < B; ++b) {
            select_slot(slots[b]);
            if (want_logits && logits_out) {
                (*logits_out)[b] = forward(chunks[b], true);
                if (argmax_out) {
                    (*argmax_out)[b] = int32_t(std::max_element((*logits_out)[b].begin(), (*logits_out)[b].end()) - (*logits_out)[b].begin());
                }
            } else if (argmax_out) {
                (*argmax_out)[b] = forward_argmax(chunks[b]);
            } else {
                forward(chunks[b], false);
            }
        }
        select_slot(saved);
        return;
    }
    for (uint32_t b = 0; b < B; ++b) {
        if (chunks[b].size() != L_seq) throw std::invalid_argument("qwen4_exp: prefill_batch requires uniform chunk length");
        for (uint32_t b2 = b + 1; b2 < B; ++b2) {
            if (slots[b] == slots[b2]) throw std::invalid_argument("qwen4_exp: prefill_batch duplicate slot");
        }
    }

    const uint32_t saved_slot = active_slot_;
    synapse_dirty_ = true;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t r2 = cfg_.rotary_dim / 2;
    const uint64_t H = cfg_.hidden, HC_H = cfg_.hc_hidden();
    const uint64_t seq_h_bytes   = uint64_t(L_seq) * HC_H * 2;
    const uint64_t seq_ple_bytes = uint64_t(L_seq) * H * 2;
    const uint64_t seq_row_bytes = uint64_t(L_seq) * 4;
    const uint64_t seq_cs_bytes  = uint64_t(L_seq) * r2 * 4;

    struct SlotMeta {
        uint32_t pos0 = 0, total_rows = 0, Sb = 0, NB = 0;
        int state_side = 0, ssm_side = 0;
        bool dense_qsa = true, causal_zero = false;
        std::array<int64_t, 2> ple_ctx{};
    };
    std::vector<SlotMeta> meta(B);
    for (uint32_t b = 0; b < B; ++b) {
        select_slot(slots[b]);
        if (pos_ + L_seq > max_ctx_) throw std::runtime_error("qwen4_exp: prefill_batch exceeded max_context");
        if (pos_ + L_seq > cap_) set_capacity(round_capacity(pos_ + L_seq));
        auto& sm = meta[b];
        sm.pos0       = pos_;
        sm.total_rows = pos_ + L_seq;
        sm.state_side = state_side_;
        sm.ssm_side   = ssm_side_;
        sm.ple_ctx    = ple_ctx_;
        sm.dense_qsa  = (sm.total_rows <= cfg_.indexer_budget);
        sm.Sb         = sm.dense_qsa ? dense_bucket(sm.total_rows)
                                     : std::min(cap_, ((sm.total_rows + 1023u) / 1024u) * 1024u);
        sm.NB         = sm.dense_qsa ? 0u : block_bucket(sm.total_rows / cfg_.indexer_compress);
        sm.causal_zero = sm.dense_qsa && (sm.pos0 == 0 && L_seq == sm.Sb && L_seq > 1);
    }

    // Stage all B sequences into contiguous host staging & upload ONCE
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) { const uint64_t o = off; off = (off + bytes + 255) & ~255ull; return o; };
    const uint64_t o_ids  = take(uint64_t(T_tot) * 4);
    const uint64_t o_rows = take(uint64_t(T_tot) * 4);
    const uint64_t o_pos0 = take(uint64_t(B) * 256);
    const uint64_t o_cos  = take(uint64_t(T_tot) * r2 * 4);
    const uint64_t o_sin  = take(uint64_t(T_tot) * r2 * 4);
    const uint64_t o_ple  = (cfg_.ple.enabled && ple_.loaded()) ? take(uint64_t(T_tot) * H * 2) : 0;
    const bool overlap_ple = cfg_.ple.enabled && ple_.loaded() && cfg_.ple.layer_idx > 0 && !cfg_.is_qsa[0];

    auto* base = staging_.as<uint8_t>();
    std::vector<std::array<int32_t, 3>> pos3d(L_seq);
    for (uint32_t b = 0; b < B; ++b) {
        select_slot(slots[b]);
        std::memcpy(base + o_ids + uint64_t(b) * L_seq * 4, chunks[b].data(), L_seq * 4);
        auto* rp = reinterpret_cast<int32_t*>(base + o_rows + uint64_t(b) * seq_row_bytes);
        for (uint32_t t = 0; t < L_seq; ++t) {
            rp[t] = int32_t(meta[b].pos0 + t);
            const int32_t p = int32_t(int64_t(meta[b].pos0 + t) + mrope_delta_);
            pos3d[t] = {p, p, p};
        }
        *reinterpret_cast<int32_t*>(base + o_pos0 + uint64_t(b) * 256) = int32_t(meta[b].pos0);
        build_rope_tables(pos3d,
                          reinterpret_cast<float*>(base + o_cos + uint64_t(b) * seq_cs_bytes),
                          reinterpret_cast<float*>(base + o_sin + uint64_t(b) * seq_cs_bytes));
    }

    auto do_ple_lookup_all = [&]() {
        if (B >= 2) {
            std::vector<std::thread> workers;
            workers.reserve(B - 1);
            for (uint32_t b = 1; b < B; ++b) {
                workers.emplace_back([&, b]() {
                    ple_.lookup(chunks[b], meta[b].ple_ctx,
                                reinterpret_cast<uint16_t*>(base + o_ple + uint64_t(b) * seq_ple_bytes));
                });
            }
            ple_.lookup(chunks[0], meta[0].ple_ctx, reinterpret_cast<uint16_t*>(base + o_ple));
            for (auto& w : workers) w.join();
        } else {
            ple_.lookup(chunks[0], meta[0].ple_ctx, reinterpret_cast<uint16_t*>(base + o_ple));
        }
    };
    if (cfg_.ple.enabled && ple_.loaded() && !overlap_ple) {
        do_ple_lookup_all();
    }

    stream_.upload(staging_, o_ids,  ids_,     0, uint64_t(T_tot) * 4);
    stream_.upload(staging_, o_rows, rows_,    0, uint64_t(T_tot) * 4);
    stream_.upload(staging_, o_pos0, pos0_,    0, uint64_t(B) * 256);
    stream_.upload(staging_, o_cos,  cos_buf_, 0, uint64_t(T_tot) * r2 * 4);
    stream_.upload(staging_, o_sin,  sin_buf_, 0, uint64_t(T_tot) * r2 * 4);
    if (cfg_.ple.enabled && ple_.loaded() && !overlap_ple) {
        stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T_tot) * H * 2);
    }

    // 1. Batched embedding across all T_tot = B * L_seq tokens
    int cur_h = 0;
    {
        auto& r = embed_recipe(T_tot);
        const std::vector<Binding> b = {w_.bind("embed", "embed"), {"ids", &ids_, 0}, {"h_out", &h_buf_[cur_h], 0}};
        enqueue(r, b);
    }

    const bool fp8_syn = direct_->fp8_dense_ready() && (T_tot >= 512u || direct_->fp8_only_dense());
    auto push_lin = [&](std::vector<Binding>& b, const char* tname, const std::string& wname) {
        if (fp8_syn) {
            if (const auto* fw = direct_->find_fp8_weight(wname)) {
                b.push_back({tname, &direct_->fp8_w_q_buf(), fw->q_off});
                b.push_back({std::string(tname) + ".s", &direct_->fp8_w_snat_buf(), fw->snat_off});
                b.push_back({std::string(tname) + ".si", &direct_->fp8_w_sint_buf(), fw->sint_off});
                return;
            }
        }
        b.push_back(w_.bind(tname, wname));
    };

    // Keep active_slot_ stable across the 48-layer loop so DeviceBuffer* pointers across all B slots stay valid!
    select_slot(saved_slot);
    auto slot_gdn_conv   = [&](uint32_t s, int side, uint32_t gi) -> const DeviceBuffer* { return (s == active_slot_) ? &gdn_conv_[side][gi]   : &seqs_[s].gdn_conv[side][gi]; };
    auto slot_gdn_ssm    = [&](uint32_t s, int side, uint32_t gi) -> const DeviceBuffer* { return (s == active_slot_) ? &gdn_ssm_[side][gi]    : &seqs_[s].gdn_ssm[side][gi]; };
    auto slot_k_cache    = [&](uint32_t s, uint32_t qi)           -> const DeviceBuffer* { return (s == active_slot_) ? &k_cache_[qi]          : &seqs_[s].k_cache[qi]; };
    auto slot_v_cache    = [&](uint32_t s, uint32_t qi)           -> const DeviceBuffer* { return (s == active_slot_) ? &v_cache_[qi]          : &seqs_[s].v_cache[qi]; };
    auto slot_idx_blk_k  = [&](uint32_t s, uint32_t qi)           -> const DeviceBuffer* { return (s == active_slot_) ? &idx_blk_k_[qi]        : &seqs_[s].idx_blk_k[qi]; };
    auto slot_idx_tail_k = [&](uint32_t s, int side, uint32_t qi) -> const DeviceBuffer* { return (s == active_slot_) ? &idx_tail_k_[side][qi] : &seqs_[s].idx_tail_k[side][qi]; };
    auto slot_idx_tail_c = [&](uint32_t s, int side, uint32_t qi) -> const DeviceBuffer* { return (s == active_slot_) ? &idx_tail_cs_[side][qi]: &seqs_[s].idx_tail_cs[side][qi]; };
    auto slot_ple_conv   = [&](uint32_t s, int side)              -> const DeviceBuffer* { return (s == active_slot_) ? &ple_conv_[side]       : &seqs_[s].ple_conv[side]; };
    auto slot_cap_of     = [&](uint32_t s)                        -> uint32_t            { return (s == active_slot_) ? cap_                   : seqs_[s].cap; };

    bool uniform_qsa_batch = (L_seq >= 64u);
    std::vector<uint32_t> batch_caps(B);
    const uint32_t u_Sb = meta[0].Sb;
    for (uint32_t b = 0; b < B; ++b) {
        batch_caps[b] = slot_cap_of(slots[b]);
        if (!meta[b].dense_qsa || !meta[b].causal_zero || meta[b].Sb != u_Sb) {
            uniform_qsa_batch = false;
        }
    }

    static const bool prof_chunk = std::getenv("G2E_Q4E_PROF") != nullptr;
    double pf_ms_pre = 0.0, pf_ms_ple = 0.0, pf_ms_gdn = 0.0, pf_ms_qsa = 0.0, pf_ms_moe = 0.0, pf_ms_head = 0.0;
    auto ms_since = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    if (prof_chunk) pf_ms_pre = ms_since(t0);

    // 2. All 48 layers: TRUE B-batched PLE + GDN + QSA + SHARED 1x Direct Rolling-SRAM NVFP4 MoE!
    const bool can_cb_norm = direct_->prefill_fuse_cb_norm();
    bool ahc_hn_ready = false;
    for (uint32_t i = 0; i < cfg_.layers; ++i) {
        if (cfg_.ple.enabled && i == cfg_.ple.layer_idx && ple_.loaded()) {
            ahc_hn_ready = false;
            const auto tp_p = std::chrono::steady_clock::now();
            const bool ple_f8 = fp8_syn && direct_->find_fp8_weight(Lw(i, "ple.key_proj")) &&
                                direct_->find_fp8_weight(Lw(i, "ple.value_proj"));
            auto& r = ple_batch_recipe(B, L_seq, ple_f8);
            std::vector<Binding> bind = {
                {"h_in",    &h_buf_[cur_h],     0},
                {"h_out",   &h_buf_[1 - cur_h], 0},
                {"ple_emb", &ple_emb_,          0},
                w_.bind("ple.norm_key",   Lw(i, "ple.norm_key")),
                w_.bind("ple.norm_query", Lw(i, "ple.norm_query")),
                w_.bind("ple.norm_conv",  Lw(i, "ple.norm_conv")),
                w_.bind("ple.conv_w",     Lw(i, "ple.conv_w")),
            };
            push_lin(bind, "ple.key_proj",   Lw(i, "ple.key_proj"));
            push_lin(bind, "ple.value_proj", Lw(i, "ple.value_proj"));
            for (uint32_t b = 0; b < B; ++b) {
                const std::string bs = std::to_string(b);
                const int st = meta[b].state_side, nst = 1 - st;
                bind.push_back({"ple_state_in_"  + bs, slot_ple_conv(slots[b], st),  0});
                bind.push_back({"ple_state_out_" + bs, slot_ple_conv(slots[b], nst), 0});
            }
            enqueue(r, bind);
            if (prof_chunk) { spin_sync_stream(); pf_ms_ple += ms_since(tp_p); }
            cur_h = 1 - cur_h;
        }

        auto push_hc = [&](std::vector<Binding>& b, const char* dst_p, const char* src_p) {
            b.push_back(w_.bind(std::string(dst_p) + "norm", Lw(i, (std::string(src_p) + "norm").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "down", Lw(i, (std::string(src_p) + "down").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "up",   Lw(i, (std::string(src_p) + "up").c_str())));
            b.push_back(w_.bind(std::string(dst_p) + "inj",  Lw(i, (std::string(src_p) + "inj").c_str())));
        };

        const bool next_ahc = can_cb_norm && (i + 1u < cfg_.layers) &&
                              !(cfg_.ple.enabled && ple_.loaded() && (i + 1u == cfg_.ple.layer_idx));
        if (!cfg_.is_qsa[i]) {
            const uint32_t gi = uint32_t(gdn_idx_[i]);
            const auto tp_g = std::chrono::steady_clock::now();
            auto& r = gdn_layer_batch_recipe(B, L_seq, fp8_syn, ahc_hn_ready);
            std::vector<Binding> bind = {
                {"h_in",  &h_buf_[cur_h],     0},
                {"h_out", &h_buf_[1 - cur_h], 0},
                w_.bind("gdn.ba",      Lw(i, "gdn.ba")),
                w_.bind("gdn.conv",    Lw(i, "gdn.conv")),
                w_.bind("gdn.neg_a",   Lw(i, "gdn.neg_a")),
                w_.bind("gdn.dt_bias", Lw(i, "gdn.dt_bias")),
                w_.bind("gdn.norm",    Lw(i, "gdn.norm")),
            };
            if (ahc_hn_ready) bind.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
            for (uint32_t b = 0; b < B; ++b) {
                const std::string bs = std::to_string(b);
                const int st = meta[b].state_side, nst = 1 - st;
                const int ss = meta[b].ssm_side,   nss = 1 - ss;
                bind.push_back({"conv_in_"  + bs, slot_gdn_conv(slots[b], st, gi), 0});
                bind.push_back({"conv_out_" + bs, slot_gdn_conv(slots[b], nst, gi), 0});
                bind.push_back({"ssm_in_"   + bs, slot_gdn_ssm(slots[b], ss, gi), 0});
                bind.push_back({"ssm_out_"  + bs, slot_gdn_ssm(slots[b], nss, gi), 0});
            }
            push_lin(bind, "gdn.qkvz", Lw(i, "gdn.qkvz"));
            push_lin(bind, "gdn.out",  Lw(i, "gdn.out"));
            push_hc(bind, "ahc.", "ahc.");
            bind.push_back(w_.bind("mhc.norm", Lw(i, "mhc.norm")));
            bind.push_back({"hn_out", &direct_->prefill_hn_buf(), 0});
            for (const auto& [ck, cb] : chunk_consts_) bind.push_back({ck, &cb, 0});
            enqueue(r, bind);
            cur_h = 1 - cur_h;
            if (i == 0 && overlap_ple) {
                do_ple_lookup_all();
                stream_.upload(staging_, o_ple, ple_emb_, 0, uint64_t(T_tot) * H * 2);
            }
            spin_sync_stream();
            if (prof_chunk) pf_ms_gdn += ms_since(tp_g);
            const auto tp_m = std::chrono::steady_clock::now();
            direct_->prefill_moe_layer(i, T_tot, T_tot, h_buf_[cur_h].address(), h_buf_[1 - cur_h].address(), true, next_ahc);
            if (prof_chunk) pf_ms_moe += ms_since(tp_m);
            cur_h = 1 - cur_h;
            ahc_hn_ready = next_ahc;
        } else {
            const uint32_t qi = uint32_t(qsa_idx_[i]);
            const auto tp_q = std::chrono::steady_clock::now();
            if (uniform_qsa_batch) {
                // True B-batched QSA Stage A + Stage B (2xG12 B-batched SDPA!)
                {
                    auto& rpre = qsa_pre_batch_recipe(B, L_seq, batch_caps, fp8_syn, ahc_hn_ready);
                    std::vector<Binding> bind = {
                        {"h_in",      &h_buf_[cur_h], 0},
                        {"inj_out",   &inj_scr_,      0},
                        w_.bind("attn.q_norm", Lw(i, "attn.q_norm")),
                        w_.bind("attn.k_norm", Lw(i, "attn.k_norm")),
                        w_.bind("attn.idx_qn", Lw(i, "attn.idx_qn")),
                        w_.bind("attn.idx_kn", Lw(i, "attn.idx_kn")),
                        {"cos",       &cos_buf_,      0},
                        {"sin",       &sin_buf_,      0},
                        {"rows",      &rows_,         0},
                        {"q_out",     &q_scr_,        0},
                        {"gate_out",  &gate_scr_,     0},
                        {"idx_q_out", &idx_q_scr_,    0},
                    };
                    if (ahc_hn_ready) bind.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), 0});
                    for (uint32_t b = 0; b < B; ++b) {
                        const std::string bs = std::to_string(b);
                        const int st = meta[b].state_side, nst = 1 - st;
                        bind.push_back({"pos0_" + bs,            &pos0_, uint64_t(b) * 256});
                        bind.push_back({"k_cache_" + bs,         slot_k_cache(slots[b], qi), 0});
                        bind.push_back({"v_cache_" + bs,         slot_v_cache(slots[b], qi), 0});
                        bind.push_back({"idx_blk_k_" + bs,       slot_idx_blk_k(slots[b], qi), 0});
                        bind.push_back({"idx_tail_k_in_" + bs,   slot_idx_tail_k(slots[b], st, qi), 0});
                        bind.push_back({"idx_tail_cs_in_" + bs,  slot_idx_tail_c(slots[b], st, qi), 0});
                        bind.push_back({"idx_tail_k_out_" + bs,  slot_idx_tail_k(slots[b], nst, qi), 0});
                        bind.push_back({"idx_tail_cs_out_" + bs, slot_idx_tail_c(slots[b], nst, qi), 0});
                    }
                    push_lin(bind, "attn.qkv_idx", Lw(i, "attn.qkv_idx"));
                    push_hc(bind, "ahc.", "ahc.");
                    enqueue(rpre, bind);
                }
                {
                    auto& rpost = qsa_post_dense_batch_recipe(B, L_seq, u_Sb, fp8_syn, true);
                    std::vector<Binding> bind = {
                        {"h_in",    &h_buf_[cur_h],     0},
                        {"h_out",   &h_buf_[1 - cur_h], 0},
                        {"q_in",    &q_scr_,            0},
                        {"gate_in", &gate_scr_,         0},
                        {"inj_in",  &inj_scr_,          0},
                    };
                    for (uint32_t b = 0; b < B; ++b) {
                        const std::string bs = std::to_string(b);
                        const uint64_t head_stride = uint64_t(batch_caps[b]) * cfg_.head_dim * 2;
                        bind.push_back({"kc0_" + bs, slot_k_cache(slots[b], qi), 0});
                        bind.push_back({"kc1_" + bs, slot_k_cache(slots[b], qi), head_stride});
                        bind.push_back({"vc0_" + bs, slot_v_cache(slots[b], qi), 0});
                        bind.push_back({"vc1_" + bs, slot_v_cache(slots[b], qi), head_stride});
                    }
                    push_lin(bind, "attn.o", Lw(i, "attn.o"));
                    bind.push_back(w_.bind("mhc.norm", Lw(i, "mhc.norm")));
                    bind.push_back({"hn_out", &direct_->prefill_hn_buf(), 0});
                    enqueue(rpost, bind);
                }
            } else {
                for (uint32_t b = 0; b < B; ++b) {
                    select_slot(slots[b]);
                    const auto& sm = meta[b];
                    const int st = sm.state_side, nst = 1 - st;
                    {
                        auto& rpre = qsa_pre_recipe(L_seq, fp8_syn, ahc_hn_ready, sm.dense_qsa && (sm.pos0 & 3u) == 0u);
                        std::vector<Binding> bind = {
                            {"h_in",            &h_buf_[cur_h], uint64_t(b) * seq_h_bytes},
                            {"inj_out",         &inj_scr_, 0},
                            w_.bind("attn.q_norm",  Lw(i, "attn.q_norm")),
                            w_.bind("attn.k_norm",  Lw(i, "attn.k_norm")),
                            w_.bind("attn.idx_qn",  Lw(i, "attn.idx_qn")),
                            w_.bind("attn.idx_kn",  Lw(i, "attn.idx_kn")),
                            {"cos",             &cos_buf_, uint64_t(b) * seq_cs_bytes},
                            {"sin",             &sin_buf_, uint64_t(b) * seq_cs_bytes},
                            {"rows",            &rows_,    uint64_t(b) * seq_row_bytes},
                            {"pos0",            &pos0_,    uint64_t(b) * 256},
                            {"idx_tail_k_in",   &idx_tail_k_[st][qi], 0},
                            {"idx_tail_cs_in",  &idx_tail_cs_[st][qi], 0},
                            {"q_out",           &q_scr_, 0},
                            {"gate_out",        &gate_scr_, 0},
                            {"k_cache",         &k_cache_[qi], 0},
                            {"v_cache",         &v_cache_[qi], 0},
                            {"idx_q_out",       &idx_q_scr_, 0},
                            {"idx_blk_k",       &idx_blk_k_[qi], 0},
                            {"idx_tail_k_out",  &idx_tail_k_[nst][qi], 0},
                            {"idx_tail_cs_out", &idx_tail_cs_[nst][qi], 0},
                        };
                        if (ahc_hn_ready) bind.push_back({"ahc_hn_in", &direct_->prefill_ahc_hn_buf(), uint64_t(b) * seq_h_bytes});
                        push_lin(bind, "attn.qkv_idx", Lw(i, "attn.qkv_idx"));
                        push_hc(bind, "ahc.", "ahc.");
                        enqueue(rpre, bind);
                    }
                    if (sm.dense_qsa && !sm.causal_zero) {
                        auto* mp = staging_.as<uint16_t>();
                        const uint16_t z = to_bf16(0.0f), neg = to_bf16(kMaskNeg);
                        for (uint32_t t = 0; t < L_seq; ++t) {
                            const uint32_t lim = std::min(sm.pos0 + t + 1u, sm.Sb);
                            uint16_t* row = mp + uint64_t(t) * sm.Sb;
                            std::fill_n(row, lim, z);
                            std::fill_n(row + lim, sm.Sb - lim, neg);
                        }
                        stream_.upload(staging_, 0, mask_buf_, 0, uint64_t(L_seq) * sm.Sb * 2);
                        mask_cached_pos_ = ~0u;
                    }
                    {
                        Recipe& rpost = sm.dense_qsa ? qsa_post_dense_recipe(L_seq, sm.Sb, false, fp8_syn, sm.causal_zero)
                                                     : qsa_post_sparse_prefill_recipe(L_seq, sm.NB, sm.Sb, false, fp8_syn, sm.pos0 == 0);
                        const uint64_t head_stride = uint64_t(cap_) * cfg_.head_dim * 2;
                        std::vector<Binding> bind = {
                            {"h_in",      &h_buf_[cur_h],     uint64_t(b) * seq_h_bytes},
                            {"h_out",     &h_buf_[1 - cur_h], uint64_t(b) * seq_h_bytes},
                            {"q_in",      &q_scr_, 0},
                            {"gate_in",   &gate_scr_, 0},
                            {"inj_in",    &inj_scr_, 0},
                            {"idx_q_in",  &idx_q_scr_, 0},
                            {"idx_blk_k", &idx_blk_k_[qi], 0},
                            {"k_cache",   &k_cache_[qi], 0},
                            {"v_cache",   &v_cache_[qi], 0},
                            {"kc0",       &k_cache_[qi], 0},
                            {"kc1",       &k_cache_[qi], head_stride},
                            {"vc0",       &v_cache_[qi], 0},
                            {"vc1",       &v_cache_[qi], head_stride},
                            {"mask",      &mask_buf_, 0},
                            {"pos0",      &pos0_, uint64_t(b) * 256},
                        };
                        push_lin(bind, "attn.o", Lw(i, "attn.o"));
                        bind.push_back(w_.bind("mhc.norm", Lw(i, "mhc.norm")));
                        bind.push_back({"hn_out", &direct_->prefill_hn_buf(), uint64_t(b) * seq_h_bytes});
                        enqueue(rpost, bind);
                    }
                }
                select_slot(saved_slot);
            }
            cur_h = 1 - cur_h;
            spin_sync_stream();
            if (prof_chunk) pf_ms_qsa += ms_since(tp_q);
            const auto tp_m = std::chrono::steady_clock::now();
            direct_->prefill_moe_layer(i, T_tot, T_tot, h_buf_[cur_h].address(), h_buf_[1 - cur_h].address(), true, next_ahc);
            if (prof_chunk) pf_ms_moe += ms_since(tp_m);
            cur_h = 1 - cur_h;
            ahc_hn_ready = next_ahc;
        }

        if (capture_df2 && dflash2_ && i < tap_idx_map_.size() && tap_idx_map_[i] >= 0) {
            auto& rm = hc_mean_recipe(T_tot, int32_t(tap_idx_map_[i]));
            const std::vector<Binding> bm = {{"h_in", &h_buf_[cur_h], 0}, {"taps_out", &taps_dev_, 0}};
            enqueue(rm, bm);
        }
    }

    // Advance slot state metadata
    for (uint32_t b = 0; b < B; ++b) {
        select_slot(slots[b]);
        state_side_ = 1 - meta[b].state_side;
        ssm_side_   = 1 - meta[b].ssm_side;
        ple_ctx_    = meta[b].ple_ctx;
        pos_        = meta[b].pos0 + L_seq;
    }

    // 3. Final batched head across all B sequences in ONE lm_head read + ONE download!
    const auto tp_h = std::chrono::steady_clock::now();
    if (want_logits || argmax_out) {
        const bool am_only = (argmax_out != nullptr && !want_logits);
        if (want_logits && logits_out) logits_out->resize(B);
        if (argmax_out) argmax_out->resize(B);
        auto& rh = head_batch_recipe(B, L_seq, am_only);
        const std::vector<Binding> bind = {
            {"h_in",          &h_buf_[cur_h], 0},
            w_.bind("final_hc.norm", "final_hc.norm"),
            w_.bind("final_hc.down", "final_hc.down"),
            w_.bind("final_hc.up",   "final_hc.up"),
            w_.bind("lm_head",       "lm_head"),
            {"logits_out",    &logits_, 0},
            {"argmax_out",    &argmax_buf_, 0},
        };
        enqueue(rh, bind);
        if (am_only) {
            stream_.download(argmax_buf_, 0, staging_, 0, uint64_t(B) * 4);
            stream_.synchronize();
            const auto* ams = staging_.as<int32_t>();
            for (uint32_t b = 0; b < B; ++b) (*argmax_out)[b] = ams[b];
        } else {
            const uint64_t row_bytes = uint64_t(cfg_.vocab) * 4;
            const uint64_t tot_bytes = uint64_t(B) * row_bytes;
            stream_.download(logits_, 0, staging_, 0, tot_bytes);
            stream_.synchronize();
            const auto* lp = staging_.as<uint8_t>();
            for (uint32_t b = 0; b < B; ++b) (*logits_out)[b].resize(cfg_.vocab);
            auto copy_am = [&](uint32_t b) {
                std::memcpy((*logits_out)[b].data(), lp + uint64_t(b) * row_bytes, row_bytes);
                if (argmax_out) {
                    (*argmax_out)[b] = int32_t(std::max_element((*logits_out)[b].begin(), (*logits_out)[b].end()) - (*logits_out)[b].begin());
                }
            };
            if (B >= 2) {
                std::vector<std::thread> cw;
                cw.reserve(B - 1);
                for (uint32_t b = 1; b < B; ++b) cw.emplace_back(copy_am, b);
                copy_am(0);
                for (auto& w : cw) w.join();
            } else {
                copy_am(0);
            }
        }
    } else {
        stream_.synchronize();
    }
    if (prof_chunk) pf_ms_head = ms_since(tp_h);

    if (dflash2_ && dflash2_->ready() && taps_dev_.address() != 0) {
        synapse_dirty_ = false;
        const uint64_t seq_tap_bytes = uint64_t(L_seq) * 5ull * H * 2;
        for (uint32_t b = 0; b < B; ++b) {
            dflash2_->select_slot(slots[b]);
            if (capture_df2) {
                dflash2_->ingest_context(taps_dev_.address() + uint64_t(b) * seq_tap_bytes, L_seq, meta[b].pos0);
            } else {
                dflash2_->set_ctx_pos(slots[b], meta[b].pos0 + L_seq);
            }
        }
    }

    select_slot(saved_slot);
    last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prof_chunk) {
        std::fprintf(stderr, "[q4e_pf_batch B=%ux%u=%u] tot=%.1f ms (%.0f tok/s) | pre=%.1f ple=%.1f gdn36=%.1f qsa12=%.1f moe48=%.1f head=%.1f\n",
                     B, L_seq, T_tot, last_ms_, double(T_tot) * 1000.0 / last_ms_,
                     pf_ms_pre, pf_ms_ple, pf_ms_gdn, pf_ms_qsa, pf_ms_moe, pf_ms_head);
    }
}

std::vector<float> Qwen4Exp::prefill_images(std::span<const int32_t> tokens, std::span<const ImageSpan> images,
                                            bool want_logits) {
    if (images.empty()) return forward(tokens, want_logits);
    // Build full 3D MRoPE position_ids matching Qwen4ExpModel::get_rope_index
    const uint32_t N = uint32_t(tokens.size());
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
    const bool use_dpf = direct_enabled_ && direct_ && direct_->prefill_ready();
    static const bool direct_tail = !(std::getenv("G2E_Q4E_DIRECT_TAIL") &&
                                      std::string(std::getenv("G2E_Q4E_DIRECT_TAIL")) == "0");
    static const uint32_t env_max_pf_t = []() {
        const char* e = std::getenv("G2E_Q4E_MAX_PF_T");
        return (e && *e) ? uint32_t(std::strtoul(e, nullptr, 10)) : 8192u;
    }();
    const uint32_t dpf_max = use_dpf ? std::min(direct_->prefill_max_t(), env_max_pf_t) : 0u;
    size_t done = 0;
    while (done < N) {
        const size_t rem = N - done;
        if (done >= last_img_end && rem < 128u && direct_tail && !dump_ && direct_enabled_ && direct_ && direct_->ready()) {
            mrope_delta_ = final_mrope_delta;
            run_tail_direct(tokens.subspan(done), want_logits, want_logits ? &out : nullptr, nullptr);
            break;
        }
        uint32_t T = 1;
        if (use_dpf) {
            static const bool allow_tile_pf = !(std::getenv("G2E_Q4E_QSA_TILE") && std::string(std::getenv("G2E_Q4E_QSA_TILE")) == "0");
            for (uint32_t c : {8192u, 4096u, 2048u, 1024u, 512u, 128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                // Tiled QSA sc4 keeps workspace <= 1.25 GiB at full T=8192 up to 256K; only cap if QSA_TILE=0!
                const uint32_t eff_max = allow_tile_pf ? dpf_max
                                       : ((pos_ + c > 131072u) ? std::min(dpf_max, 2048u)
                                          : (pos_ + c > 65536u) ? std::min(dpf_max, 4096u) : dpf_max);
                if (c <= eff_max && rem >= c) { T = c; break; }
            }
        } else {
            for (uint32_t c : {64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                if (rem >= c) { T = c; break; }
            }
        }
        const bool last = (done + T == N);
        const bool need_df2 = !dflash2_ || (rem - T) < dflash2_->config().sliding_window;
        run_chunk(tokens.subspan(done, T), std::span<const std::array<int32_t, 3>>(all_pos).subspan(done, T),
                  last && want_logits, last && want_logits ? &out : nullptr, nullptr, images, uint32_t(done), need_df2);
        done += T;
    }
    mrope_delta_ = final_mrope_delta;
    return out;
}

std::string Qwen4Exp::engine_summary() const {
    return "Qwen4Exp NVFP4 (" + std::to_string(cfg_.layers) + "L: " + std::to_string(n_gdn_) + " GDN-sigmoid + " +
           std::to_string(n_qsa_) + " QSA-2048, 512E top-10 NVFP4, Host-RAM PLE FP8, decode=" +
           (direct_ ? direct_->summary() : "Synapse") +
           (dflash2_ ? (", spec=" + dflash2_->summary()) : "") + ")";
}

}  // namespace g2e
