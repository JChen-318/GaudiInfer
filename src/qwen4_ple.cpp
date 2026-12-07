// Shared Host-RAM PLE (Per-Layer Embedding) table for Qwen4-MoE and Qwen4-Exp.
#include "g2e/qwen4_exp.hpp"
#include "g2e/numeric.hpp"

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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <thread>

namespace g2e {

namespace {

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
            if (fd < 0) throw std::runtime_error("ple: cannot open PLE shard " + path);
            struct stat st{};
            if (::fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("ple: fstat failed on " + path); }
            const size_t sz = size_t(st.st_size);
            void* addr = ::mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
            if (addr == MAP_FAILED) { ::close(fd); throw std::runtime_error("ple: mmap failed on " + path); }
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
        if (!shards_[s]) throw std::runtime_error("ple: missing PLE shard_" + std::to_string(s));
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (preload) {
        std::fprintf(stderr, "[ple] loaded %zu PLE FP8 files into Host RAM (%u shards, %.2f GiB in %.1f s, %.2f GiB/s)\n",
                     ple_files.size(), cfg_.num_shards, double(mapped_bytes) / double(1ull << 30),
                     secs, (double(mapped_bytes) / double(1ull << 30)) / std::max(secs, 0.01));
    } else {
        std::fprintf(stderr, "[ple] mmap'd %zu PLE FP8 files (%u shards, %.2f GiB Host RAM, preload=0)\n",
                     ple_files.size(), cfg_.num_shards, double(mapped_bytes) / double(1ull << 30));
    }
}

void PleTable::lookup(std::span<const int32_t> tokens, std::array<int64_t, 2>& ctx, uint16_t* dst_bf16) const {
    const size_t T = tokens.size();
    const size_t H = T + 2;
    int64_t hist_s[66], s0_s[66], s1_s[66], s2_s[66];
    std::vector<int64_t> hist_v, s0_v, s1_v, s2_v;
    int64_t *hist = hist_s, *s0 = s0_s, *s1 = s1_s, *s2 = s2_s;
    if (H > 66) {
        hist_v.resize(H); s0_v.resize(H); s1_v.resize(H); s2_v.resize(H);
        hist = hist_v.data(); s0 = s0_v.data(); s1 = s1_v.data(); s2 = s2_v.data();
    }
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

}  // namespace g2e
