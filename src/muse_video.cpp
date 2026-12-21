// Muse-Glimmer-1.5-30B canonical video processor: sampling, framing-side timestamps, per-group
// hashes, patch preprocessing and isolated ffprobe/ffmpeg byte decoding.
#include "g2e/muse_video.hpp"

#include "g2e/muse_vision.hpp"
#include "g2e/numeric.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <fcntl.h>
#include <iomanip>
#include <limits>
#include <locale>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace g2e {
namespace {

constexpr uint64_t kDefaultMaxEncodedBytes = 100ull << 20;
constexpr uint32_t kDefaultMaxSourceFrames = 108000u;
// Guards against decode bombs while allowing 1-hour 720p30 / 23-min+ clips and 4K clips.
constexpr uint64_t kMaxSourceDecodePixels = 256ull << 30;
constexpr uint64_t kMaxDecodedRgbBytes = 2ull << 30;
constexpr uint32_t kMaxVideoDimension = 16384u;

bool is_regular_executable(const char* path) {
    if (!path || !*path) return false;
    struct stat st {};
    return ::stat(path, &st) == 0 && S_ISREG(st.st_mode) && ::access(path, X_OK) == 0;
}

bool is_disallowed_demuxer_format(const std::string& format_name) {
    static const char* const kDenied[] = {"hls", "applehttp", "concat", "rtp",
                                          "rtsp", "sdp",       "tty",    "dash"};
    size_t start = 0;
    while (start <= format_name.size()) {
        const size_t sep = format_name.find(',', start);
        const size_t end = sep == std::string::npos ? format_name.size() : sep;
        size_t b = start;
        size_t e = end;
        while (b < e && (format_name[b] == ' ' || format_name[b] == '\t')) ++b;
        while (e > b && (format_name[e - 1] == ' ' || format_name[e - 1] == '\t')) --e;
        std::string tok = format_name.substr(b, e - b);
        for (char& ch : tok)
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        for (const char* denied : kDenied)
            if (tok == denied) return true;
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return false;
}

uint32_t integer_sqrt_u32(uint32_t x) {
    uint32_t r = static_cast<uint32_t>(std::sqrt(static_cast<double>(x)));
    while (r > 0 && uint64_t(r) * uint64_t(r) > uint64_t(x)) --r;
    while (uint64_t(r + 1u) * uint64_t(r + 1u) <= uint64_t(x)) ++r;
    return r;
}

bool square_pool_factor(uint32_t video_compression_ratio, uint32_t& pool_factor) {
    if (video_compression_ratio == 0) return false;
    const uint32_t pf = integer_sqrt_u32(video_compression_ratio);
    if (pf == 0 || uint64_t(pf) * uint64_t(pf) != uint64_t(video_compression_ratio)) return false;
    pool_factor = pf;
    return true;
}

// RAII joiner: if thread creation throws mid-loop, already-spawned workers are joined cleanly instead
// of letting a joinable std::thread destruct and call std::terminate.
struct ThreadJoiner {
    std::vector<std::thread>& threads;
    ~ThreadJoiner() {
        for (auto& t : threads)
            if (t.joinable()) t.join();
    }
};

// ---------------------------------------------------------------------------------------------------
// Self-contained FIPS-180-4 SHA-256
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

class Sha256 {
public:
    Sha256()
        : h_{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu,
             0x5be0cd19u},
          buf_{}, buf_len_(0), total_len_(0) {}

    void update(const uint8_t* data, size_t len) {
        total_len_ += len;
        while (len > 0) {
            const size_t take = std::min<size_t>(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            data += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        const uint64_t bit_len = total_len_ * 8u;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
            compress(buf_);
            buf_len_ = 0;
        }
        std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) buf_[56 + i] = uint8_t(bit_len >> (56 - 8 * i));
        compress(buf_);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[size_t(i) * 4 + j] = uint8_t(h_[i] >> (24 - 8 * j));
        return out;
    }

private:
    void compress(const uint8_t* block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
                   (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }

    uint32_t h_[8];
    uint8_t buf_[64];
    size_t buf_len_;
    uint64_t total_len_;
};

void sha_update_u32le(Sha256& s, uint32_t v) {
    const uint8_t b[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    s.update(b, 4);
}

// ---------------------------------------------------------------------------------------------------
// Isolated child process execution (fork + execv, poll-drained pipes, deadline kill/reap)
// ---------------------------------------------------------------------------------------------------
struct ProcessResult {
    int exit_code = -1;
    bool timed_out = false;
    std::string out;
    std::string err;
};

int make_cloexec_pipe(int fds[2]) {
    int p[2] = {-1, -1};
    if (::pipe(p) != 0) return -1;
    for (int i = 0; i < 2; ++i) {
        if (p[i] <= 2) {
            const int nfd = ::fcntl(p[i], F_DUPFD_CLOEXEC, 3);
            if (nfd < 0) {
                const int e = errno;
                ::close(p[0]);
                ::close(p[1]);
                errno = e;
                return -1;
            }
            ::close(p[i]);
            p[i] = nfd;
        } else if (::fcntl(p[i], F_SETFD, FD_CLOEXEC) != 0) {
            const int e = errno;
            ::close(p[0]);
            ::close(p[1]);
            errno = e;
            return -1;
        }
    }
    fds[0] = p[0];
    fds[1] = p[1];
    return 0;
}

int open_cloexec_above2(const char* path, int flags) {
    int fd = ::open(path, flags);
    if (fd < 0) return -1;
    if (fd <= 2) {
        const int nfd = ::fcntl(fd, F_DUPFD_CLOEXEC, 3);
        const int e = errno;
        ::close(fd);
        if (nfd < 0) {
            errno = e;
            return -1;
        }
        return nfd;
    }
    if (::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        const int e = errno;
        ::close(fd);
        errno = e;
        return -1;
    }
    return fd;
}

std::string error_snippet(const std::string& s, size_t max_len = 600) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\n' || s[b] == '\r' || s[b] == '\t')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\n' || s[e - 1] == '\r' || s[e - 1] == '\t')) --e;
    if (e - b > max_len) b = e - max_len;
    std::string out = s.substr(b, e - b);
    for (char& ch : out)
        if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
    return out;
}

ProcessResult run_process(const std::string& binary, const std::vector<std::string>& args, int timeout_seconds,
                          size_t max_stdout_bytes, const std::atomic<bool>* cancel = nullptr) {
    if (timeout_seconds <= 0) throw std::invalid_argument("run_process: timeout_seconds must be positive");
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("video decode cancelled");

    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    int devnull = -1;
    auto close_if_open = [](int& fd) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    };

    if (make_cloexec_pipe(out_pipe) != 0)
        throw std::runtime_error(std::string("run_process: pipe failed: ") + std::strerror(errno));
    if (make_cloexec_pipe(err_pipe) != 0) {
        const int e = errno;
        close_if_open(out_pipe[0]);
        close_if_open(out_pipe[1]);
        throw std::runtime_error(std::string("run_process: pipe failed: ") + std::strerror(e));
    }
    devnull = open_cloexec_above2("/dev/null", O_RDONLY);
    if (devnull < 0) {
        const int e = errno;
        close_if_open(out_pipe[0]);
        close_if_open(out_pipe[1]);
        close_if_open(err_pipe[0]);
        close_if_open(err_pipe[1]);
        throw std::runtime_error(std::string("run_process: open /dev/null failed: ") + std::strerror(e));
    }

    // Prepare all command strings and argv pointers before fork; the child performs only
    // async-signal-safe operations.
    std::vector<std::string> words;
    words.reserve(args.size() + 1);
    words.push_back(binary);
    for (const auto& a : args) words.push_back(a);
    std::vector<char*> argv;
    argv.reserve(words.size() + 1);
    for (auto& w : words) argv.push_back(w.data());
    argv.push_back(nullptr);
    const char* bin_ptr = words[0].c_str();
    char* const* argv_ptr = argv.data();

    const pid_t pid = ::fork();
    if (pid < 0) {
        const int e = errno;
        close_if_open(out_pipe[0]);
        close_if_open(out_pipe[1]);
        close_if_open(err_pipe[0]);
        close_if_open(err_pipe[1]);
        close_if_open(devnull);
        throw std::runtime_error(std::string("run_process: fork failed: ") + std::strerror(e));
    }
    if (pid == 0) {
        (void)::setpgid(0, 0);
        if (::dup2(devnull, STDIN_FILENO) < 0) ::_exit(126);
        if (::dup2(out_pipe[1], STDOUT_FILENO) < 0) ::_exit(126);
        if (::dup2(err_pipe[1], STDERR_FILENO) < 0) ::_exit(126);
        ::close(devnull);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        ::close(err_pipe[0]);
        ::close(err_pipe[1]);
        ::execv(bin_ptr, argv_ptr);
        ::_exit(127);
    }

    // Parent: close child-side descriptors and configure nonblocking reads.
    (void)::setpgid(pid, pid);
    close_if_open(devnull);
    close_if_open(out_pipe[1]);
    close_if_open(err_pipe[1]);
    int out_fd = out_pipe[0];
    int err_fd = err_pipe[0];
    for (int fd : {out_fd, err_fd}) {
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::seconds(timeout_seconds);
    auto remaining_ms = [&]() -> int {
        const auto now = Clock::now();
        if (now >= deadline) return 0;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
        if (ns <= 0) return 0;
        const int64_t ms = (ns + 999999) / 1000000;
        if (ms > std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
        return static_cast<int>(ms);
    };

    ProcessResult res;
    bool out_open = true;
    bool err_open = true;
    bool timed_out = false;
    bool cancelled = false;
    bool io_error = false;
    bool overflow = false;
    std::string io_error_msg;
    char buf[65536];

    auto drain = [&](int& fd, bool& open, std::string& dst, size_t limit) {
        if (!open || fd < 0) return;
        for (;;) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                const size_t take = static_cast<size_t>(n);
                if (dst.size() > limit || take > limit - dst.size()) {
                    overflow = true;
                    return;
                }
                dst.append(buf, take);
                if (overflow) return;
                continue;
            }
            if (n == 0) {
                ::close(fd);
                fd = -1;
                open = false;
                return;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            io_error = true;
            io_error_msg = std::strerror(errno);
            return;
        }
    };

    while ((out_open || err_open) && !timed_out && !cancelled && !io_error && !overflow) {
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            cancelled = true;
            break;
        }
        const int rem = remaining_ms();
        if (rem <= 0) {
            timed_out = true;
            break;
        }
        struct pollfd pfds[2];
        nfds_t nfds = 0;
        int out_idx = -1, err_idx = -1;
        if (out_open) {
            out_idx = static_cast<int>(nfds);
            pfds[nfds].fd = out_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            ++nfds;
        }
        if (err_open) {
            err_idx = static_cast<int>(nfds);
            pfds[nfds].fd = err_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            ++nfds;
        }
        const int poll_ms = (cancel != nullptr) ? std::min(rem, 100) : rem;
        const int pr = ::poll(pfds, nfds, poll_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            io_error = true;
            io_error_msg = std::strerror(errno);
            break;
        }
        if (pr == 0) {
            if (remaining_ms() <= 0) {
                timed_out = true;
                break;
            }
            continue;
        }
        if (out_idx >= 0 && out_open) {
            const short rev = pfds[out_idx].revents;
            if (rev & POLLNVAL) {
                io_error = true;
                io_error_msg = "invalid stdout descriptor";
            } else if (rev & (POLLIN | POLLHUP | POLLERR)) {
                drain(out_fd, out_open, res.out, max_stdout_bytes);
            }
        }
        if (err_idx >= 0 && err_open && !io_error && !overflow) {
            const short rev = pfds[err_idx].revents;
            if (rev & POLLNVAL) {
                io_error = true;
                io_error_msg = "invalid stderr descriptor";
            } else if (rev & (POLLIN | POLLHUP | POLLERR)) {
                drain(err_fd, err_open, res.err, 4ull << 20);
            }
        }
    }

    auto kill_and_reap = [&]() {
        ::kill(-pid, SIGKILL);
        ::kill(pid, SIGKILL);
        close_if_open(out_fd);
        close_if_open(err_fd);
        int st = 0;
        for (;;) {
            const pid_t r = ::waitpid(pid, &st, 0);
            if (r == pid) break;
            if (r < 0 && errno == EINTR) continue;
            break;
        }
    };

    if (cancelled || timed_out || io_error || overflow) {
        kill_and_reap();
        if (cancelled) throw std::runtime_error("video decode cancelled");
        if (timed_out)
            throw std::runtime_error("run_process: " + binary + " timed out after " +
                                     std::to_string(timeout_seconds) + "s" +
                                     (res.err.empty() ? "" : " (" + error_snippet(res.err) + ")"));
        if (overflow) throw std::runtime_error("run_process: " + binary + " output exceeded size limit");
        throw std::runtime_error("run_process: " + binary + " I/O error: " + io_error_msg);
    }

    close_if_open(out_fd);
    close_if_open(err_fd);

    int status = 0;
    bool reaped = false;
    while (!reaped) {
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            cancelled = true;
            break;
        }
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            reaped = true;
            break;
        }
        if (r < 0) {
            if (errno == EINTR) continue;
            timed_out = true;
            break;
        }
        const int rem = remaining_ms();
        if (rem <= 0) {
            timed_out = true;
            break;
        }
        struct timespec ts;
        ts.tv_sec = 0;
        ts.tv_nsec = 1000000;
        (void)::nanosleep(&ts, nullptr);
    }
    if (!reaped) {
        kill_and_reap();
        if (cancelled) throw std::runtime_error("video decode cancelled");
        if (timed_out)
            throw std::runtime_error("run_process: " + binary + " timed out after " +
                                     std::to_string(timeout_seconds) + "s");
        throw std::runtime_error("run_process: waitpid failed for " + binary);
    }
    res.timed_out = false;
    if (WIFEXITED(status))
        res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status))
        res.exit_code = 128 + WTERMSIG(status);
    else
        res.exit_code = -1;
    return res;
}

std::string find_executable(const char* env_name, const char* name) {
    if (const char* env = std::getenv(env_name); env && *env) {
        if (is_regular_executable(env)) return std::string(env);
        throw std::runtime_error(std::string("decode_muse_video_bytes: ") + env_name +
                                 " is not executable: " + env);
    }
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env) {
        const std::string path(path_env);
        size_t start = 0;
        while (start <= path.size()) {
            const size_t sep = path.find(':', start);
            const size_t end = sep == std::string::npos ? path.size() : sep;
            if (end > start) {
                std::string cand = path.substr(start, end - start);
                if (!cand.empty() && cand.back() != '/') cand.push_back('/');
                cand += name;
                if (is_regular_executable(cand.c_str())) return cand;
            }
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
    }
    if (const char* home = std::getenv("HOME"); home && *home) {
        std::string fallback(home);
        if (!fallback.empty() && fallback.back() != '/') fallback.push_back('/');
        fallback += ".local/bin/";
        fallback += name;
        if (is_regular_executable(fallback.c_str())) return fallback;
    }
    throw std::runtime_error(std::string("decode_muse_video_bytes: could not find executable ") + name +
                             " (set " + env_name + " or PATH)");
}

uint64_t effective_max_encoded_bytes(uint64_t opt_max) {
    if (opt_max != kDefaultMaxEncodedBytes) return opt_max;
    const char* env = std::getenv("G2E_MUSE_MAX_VIDEO_MIB");
    if (!env || !*env) return kDefaultMaxEncodedBytes;
    const char* b = env;
    const char* e = env + std::strlen(env);
    while (b < e && (*b == ' ' || *b == '\t')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return kDefaultMaxEncodedBytes;
    uint64_t mib = 0;
    const auto parsed = std::from_chars(b, e, mib);
    if (parsed.ec != std::errc() || parsed.ptr != e || mib > (std::numeric_limits<uint64_t>::max() >> 20))
        throw std::runtime_error(std::string("decode_muse_video_bytes: invalid G2E_MUSE_MAX_VIDEO_MIB: ") + env);
    return mib << 20;
}

uint32_t effective_max_source_frames(uint32_t opt_max) {
    if (opt_max != kDefaultMaxSourceFrames) return opt_max;
    const char* env = std::getenv("G2E_MUSE_MAX_VIDEO_SOURCE_FRAMES");
    if (!env || !*env) return kDefaultMaxSourceFrames;
    const char* b = env;
    const char* e = env + std::strlen(env);
    while (b < e && (*b == ' ' || *b == '\t')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return kDefaultMaxSourceFrames;
    uint64_t frames = 0;
    const auto parsed = std::from_chars(b, e, frames);
    if (parsed.ec != std::errc() || parsed.ptr != e || frames == 0 ||
        frames > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error(std::string("decode_muse_video_bytes: invalid G2E_MUSE_MAX_VIDEO_SOURCE_FRAMES: ") +
                                 env);
    return static_cast<uint32_t>(frames);
}

bool parse_double_strict(const std::string& s, double& out) {
    const char* b = s.data();
    const char* e = b + s.size();
    while (b < e && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return false;
    double v = 0.0;
    const auto r = std::from_chars(b, e, v);
    if (r.ec != std::errc() || r.ptr != e) return false;
    out = v;
    return true;
}

bool parse_u64_strict(const std::string& s, uint64_t& out) {
    const char* b = s.data();
    const char* e = b + s.size();
    while (b < e && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return false;
    for (const char* p = b; p < e; ++p)
        if (*p < '0' || *p > '9') return false;
    uint64_t v = 0;
    const auto r = std::from_chars(b, e, v);
    if (r.ec != std::errc() || r.ptr != e) return false;
    out = v;
    return true;
}

bool json_to_double(const nlohmann::json& j, const char* key, double& out) {
    if (!j.is_object()) return false;
    const auto it = j.find(key);
    if (it == j.end()) return false;
    if (it->is_number()) {
        out = it->get<double>();
        return true;
    }
    if (it->is_string()) return parse_double_strict(it->get<std::string>(), out);
    return false;
}

bool json_value_to_double(const nlohmann::json& v, double& out) {
    if (v.is_number()) {
        out = v.get<double>();
        return true;
    }
    if (v.is_string()) return parse_double_strict(v.get<std::string>(), out);
    return false;
}

bool json_to_u64(const nlohmann::json& j, const char* key, uint64_t& out) {
    if (!j.is_object()) return false;
    const auto it = j.find(key);
    if (it == j.end()) return false;
    if (it->is_number_unsigned()) {
        out = it->get<uint64_t>();
        return true;
    }
    if (it->is_number_integer()) {
        const int64_t v = it->get<int64_t>();
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    if (it->is_string()) return parse_u64_strict(it->get<std::string>(), out);
    return false;
}

bool json_to_rational(const nlohmann::json& j, const char* key, double& out) {
    if (!j.is_object()) return false;
    const auto it = j.find(key);
    if (it == j.end()) return false;
    if (it->is_number()) {
        out = it->get<double>();
        return true;
    }
    if (!it->is_string()) return false;
    const std::string s = it->get<std::string>();
    const size_t slash = s.find('/');
    if (slash == std::string::npos) return parse_double_strict(s, out);
    double num = 0.0, den = 0.0;
    if (!parse_double_strict(s.substr(0, slash), num) || !parse_double_strict(s.substr(slash + 1), den) ||
        den == 0.0)
        return false;
    out = num / den;
    return true;
}

struct VideoProbe {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t disp_w = 0;
    uint32_t disp_h = 0;
    uint32_t frame_count = 0;
    double duration = 0.0;
};

uint64_t probe_packet_count(const std::string& ffprobe, const std::string& input_path, int timeout_seconds,
                            const std::atomic<bool>* cancel = nullptr) {
    const std::vector<std::string> args = {
        "-v", "error", "-protocol_whitelist", "file", "-print_format", "json", "-count_packets",
        "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", input_path};
    const ProcessResult pr = run_process(ffprobe, args, timeout_seconds, 16ull << 20, cancel);
    if (pr.exit_code != 0)
        throw std::runtime_error("decode_muse_video_bytes: ffprobe packet count failed (exit " +
                                 std::to_string(pr.exit_code) + "): " + error_snippet(pr.err));
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(pr.out);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("decode_muse_video_bytes: ffprobe packet count returned invalid JSON: ") +
                                 e.what());
    }
    if (!doc.is_object() || !doc.contains("streams") || !doc.at("streams").is_array() ||
        doc.at("streams").empty())
        throw std::runtime_error("decode_muse_video_bytes: no video stream (or corrupt container)");
    uint64_t packets = 0;
    if (!json_to_u64(doc.at("streams").at(0), "nb_read_packets", packets) || packets == 0)
        throw std::runtime_error("decode_muse_video_bytes: could not determine video frame count");
    return packets;
}

VideoProbe probe_video(const std::string& ffprobe, const std::string& input_path, int timeout_seconds,
                       const std::atomic<bool>* cancel = nullptr) {
    const std::vector<std::string> args = {
        "-v", "error", "-protocol_whitelist", "file", "-print_format", "json", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,duration,avg_frame_rate,r_frame_rate:stream_tags=rotate:"
        "stream_side_data=rotation:format=duration,format_name",
        input_path};
    const ProcessResult pr = run_process(ffprobe, args, timeout_seconds, 16ull << 20, cancel);
    if (pr.exit_code != 0)
        throw std::runtime_error("decode_muse_video_bytes: ffprobe failed (exit " +
                                 std::to_string(pr.exit_code) + "): " + error_snippet(pr.err));
    nlohmann::json doc;
    try {
        doc = nlohmann::json::parse(pr.out);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("decode_muse_video_bytes: ffprobe returned invalid JSON: ") + e.what());
    }
    if (doc.is_object() && doc.contains("format") && doc.at("format").is_object()) {
        const auto& fmt = doc.at("format");
        const auto it = fmt.find("format_name");
        if (it != fmt.end() && it->is_string() &&
            is_disallowed_demuxer_format(it->get<std::string>()))
            throw std::runtime_error("decode_muse_video_bytes: disallowed container format: " +
                                     error_snippet(it->get<std::string>(), 120));
    }
    if (!doc.is_object() || !doc.contains("streams") || !doc.at("streams").is_array() || doc.at("streams").empty())
        throw std::runtime_error("decode_muse_video_bytes: no video stream (audio-only or invalid container)");
    const auto& st = doc.at("streams").at(0);
    if (!st.is_object()) throw std::runtime_error("decode_muse_video_bytes: malformed video stream metadata");

    uint64_t w = 0, h = 0;
    if (!json_to_u64(st, "width", w) || !json_to_u64(st, "height", h) || w == 0 || h == 0 ||
        w > uint64_t(std::numeric_limits<uint32_t>::max()) || h > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("decode_muse_video_bytes: invalid video dimensions from ffprobe");
    if (w > uint64_t(std::numeric_limits<int>::max()) || h > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("decode_muse_video_bytes: video dimensions too large");
    if (w > kMaxVideoDimension || h > kMaxVideoDimension)
        throw std::runtime_error("decode_muse_video_bytes: video dimensions exceed " +
                                 std::to_string(kMaxVideoDimension) + "x" +
                                 std::to_string(kMaxVideoDimension) + " limit (" + std::to_string(w) + "x" +
                                 std::to_string(h) + ")");
    VideoProbe vp;
    vp.width = static_cast<uint32_t>(w);
    vp.height = static_cast<uint32_t>(h);

    uint64_t nb_frames = 0;
    if (!json_to_u64(st, "nb_frames", nb_frames) || nb_frames == 0)
        nb_frames = probe_packet_count(ffprobe, input_path, timeout_seconds, cancel);
    if (nb_frames == 0 || nb_frames > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("decode_muse_video_bytes: invalid video frame count");
    vp.frame_count = static_cast<uint32_t>(nb_frames);

    double duration = 0.0;
    bool have_duration = false;
    if (json_to_double(st, "duration", duration) && std::isfinite(duration) && duration > 0.0) {
        have_duration = true;
    } else if (doc.contains("format") && doc.at("format").is_object() &&
               json_to_double(doc.at("format"), "duration", duration) && std::isfinite(duration) &&
               duration > 0.0) {
        have_duration = true;
    } else {
        double fps = 0.0;
        if (!json_to_rational(st, "avg_frame_rate", fps) || !(std::isfinite(fps) && fps > 0.0))
            json_to_rational(st, "r_frame_rate", fps);
        if (std::isfinite(fps) && fps > 0.0) {
            duration = static_cast<double>(vp.frame_count) / fps;
            have_duration = std::isfinite(duration) && duration > 0.0;
        }
    }
    if (!have_duration)
        throw std::runtime_error("decode_muse_video_bytes: could not determine video duration");
    vp.duration = duration;

    double rotation = 0.0;
    bool have_rotation = false;
    if (st.contains("side_data_list") && st.at("side_data_list").is_array()) {
        for (const auto& sd : st.at("side_data_list")) {
            if (sd.is_object() && sd.contains("rotation") && json_value_to_double(sd.at("rotation"), rotation)) {
                have_rotation = true;
                break;
            }
        }
    }
    if (!have_rotation && st.contains("tags") && st.at("tags").is_object() &&
        st.at("tags").contains("rotate") && json_value_to_double(st.at("tags").at("rotate"), rotation)) {
        have_rotation = true;
    }
    bool swap_dims = false;
    if (have_rotation && std::isfinite(rotation)) {
        const double mod180 = std::fmod(std::fabs(rotation), 180.0);
        swap_dims = std::fabs(mod180 - 90.0) < 1.0;
    }
    vp.disp_w = swap_dims ? vp.height : vp.width;
    vp.disp_h = swap_dims ? vp.width : vp.height;
    if (vp.disp_w > kMaxVideoDimension || vp.disp_h > kMaxVideoDimension)
        throw std::runtime_error("decode_muse_video_bytes: displayed video dimensions exceed " +
                                 std::to_string(kMaxVideoDimension) + "x" +
                                 std::to_string(kMaxVideoDimension) + " limit (" +
                                 std::to_string(vp.disp_w) + "x" + std::to_string(vp.disp_h) + ")");
    return vp;
}

void validate_decode_options(const MuseVideoDecodeOptions& opt) {
    if (opt.patch_temporal != 2)
        throw std::invalid_argument("decode_muse_video_bytes: patch_temporal must be 2");
    if (opt.max_frames < opt.patch_temporal)
        throw std::invalid_argument("decode_muse_video_bytes: max_frames must be >= patch_temporal");
    if (!std::isfinite(opt.target_fps) || opt.target_fps <= 0.0)
        throw std::invalid_argument("decode_muse_video_bytes: target_fps must be finite and positive");
    if (opt.patch_size == 0 || opt.merge_size == 0 || opt.max_tokens == 0)
        throw std::invalid_argument("decode_muse_video_bytes: patch_size, merge_size and max_tokens must be positive");
    uint32_t pf = 0;
    if (!square_pool_factor(opt.video_compression_ratio, pf))
        throw std::invalid_argument("decode_muse_video_bytes: video_compression_ratio must be a positive square");
    (void)pf;
    if (opt.timeout_seconds <= 0)
        throw std::invalid_argument("decode_muse_video_bytes: timeout_seconds must be positive");
}

struct TempInputDir {
    std::string dir_path;
    std::string file_path;

    explicit TempInputDir(const uint8_t* data, size_t size) {
        char tmpl[] = "/tmp/g2e_vid_XXXXXX";
        char* made = ::mkdtemp(tmpl);
        if (!made) throw std::runtime_error(std::string("decode_muse_video_bytes: mkdtemp failed: ") +
                                            std::strerror(errno));
        dir_path = made;
        if (::chmod(dir_path.c_str(), 0700) != 0) {
            const int e = errno;
            ::rmdir(dir_path.c_str());
            dir_path.clear();
            throw std::runtime_error(std::string("decode_muse_video_bytes: chmod failed: ") + std::strerror(e));
        }
        file_path = dir_path + "/input.bin";
        int fd = ::open(file_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0) {
            const int e = errno;
            ::unlink(file_path.c_str());
            ::rmdir(dir_path.c_str());
            file_path.clear();
            dir_path.clear();
            throw std::runtime_error(std::string("decode_muse_video_bytes: cannot create temp input: ") +
                                     std::strerror(e));
        }
        size_t off = 0;
        while (off < size) {
            const size_t chunk = std::min<size_t>(size - off, 1u << 20);
            const ssize_t n = ::write(fd, data + off, chunk);
            if (n < 0) {
                if (errno == EINTR) continue;
                const int e = errno;
                ::close(fd);
                ::unlink(file_path.c_str());
                ::rmdir(dir_path.c_str());
                file_path.clear();
                dir_path.clear();
                throw std::runtime_error(std::string("decode_muse_video_bytes: write temp input failed: ") +
                                         std::strerror(e));
            }
            if (n == 0) {
                ::close(fd);
                ::unlink(file_path.c_str());
                ::rmdir(dir_path.c_str());
                file_path.clear();
                dir_path.clear();
                throw std::runtime_error("decode_muse_video_bytes: short write to temp input");
            }
            off += static_cast<size_t>(n);
        }
        if (::close(fd) != 0) {
            const int e = errno;
            ::unlink(file_path.c_str());
            ::rmdir(dir_path.c_str());
            file_path.clear();
            dir_path.clear();
            throw std::runtime_error(std::string("decode_muse_video_bytes: close temp input failed: ") +
                                     std::strerror(e));
        }
    }

    ~TempInputDir() {
        if (!file_path.empty()) ::unlink(file_path.c_str());
        if (!dir_path.empty()) ::rmdir(dir_path.c_str());
    }

    TempInputDir(const TempInputDir&) = delete;
    TempInputDir& operator=(const TempInputDir&) = delete;
};

}  // namespace

MuseVideoSamplePlan muse_sample_video_indices(uint32_t frame_count, double duration_s, double target_fps,
                                             uint32_t max_frames, uint32_t patch_temporal) {
    if (frame_count < 1u) throw std::invalid_argument("muse_sample_video_indices: frame_count must be >= 1");
    if (!std::isfinite(duration_s) || duration_s <= 0.0)
        throw std::invalid_argument("muse_sample_video_indices: duration_s must be finite and positive");
    if (!std::isfinite(target_fps) || target_fps <= 0.0)
        throw std::invalid_argument("muse_sample_video_indices: target_fps must be finite and positive");
    if (patch_temporal != 2u)
        throw std::invalid_argument("muse_sample_video_indices: patch_temporal must be 2");
    if (max_frames < patch_temporal)
        throw std::invalid_argument("muse_sample_video_indices: max_frames must be >= patch_temporal");

    const double raw_d = std::min<double>(
        {static_cast<double>(max_frames), static_cast<double>(frame_count), std::floor(duration_s * target_fps)});
    const uint32_t raw = raw_d > 0.0 ? static_cast<uint32_t>(raw_d) : 0u;
    const uint32_t n = std::max<uint32_t>(patch_temporal, (raw / patch_temporal) * patch_temporal);

    MuseVideoSamplePlan plan;
    plan.frame_indices.resize(n);
    if (frame_count == 1u) {
        for (uint32_t k = 0; k < n; ++k) plan.frame_indices[k] = 0u;
    } else {
        const uint64_t span = uint64_t(frame_count - 1u);
        const uint64_t denom = uint64_t(n - 1u);
        for (uint32_t k = 0; k < n; ++k)
            plan.frame_indices[k] = static_cast<uint32_t>((uint64_t(k) * span) / denom);
    }
    plan.pair_timestamps.resize(n / 2u);
    for (uint32_t g = 0; g < n / 2u; ++g) {
        const uint32_t first = plan.frame_indices[size_t(2u * g)];
        plan.pair_timestamps[g] = (static_cast<double>(first) * duration_s) / static_cast<double>(frame_count);
    }
    return plan;
}

std::string muse_format_video_timestamp(double ts_seconds) {
    // Avoid emitting "-0.0s" after 1-decimal rounding (covers -0.0 and tiny negatives).
    if (ts_seconds > -0.05 && ts_seconds <= 0.0) ts_seconds = 0.0;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss.setf(std::ios::fixed, std::ios::floatfield);
    oss.precision(1);
    oss << ts_seconds;
    return "Time: " + oss.str() + "s";
}

std::array<uint8_t, 32> sha256_muse_video_group(uint32_t grid_h, uint32_t grid_w, uint32_t resized_h,
                                                uint32_t resized_w, uint32_t tokens_per_group,
                                                const float* pair_patches, size_t pair_patch_floats, char tag) {
    if (!pair_patches && pair_patch_floats != 0)
        throw std::invalid_argument("sha256_muse_video_group: null pair_patches with non-zero length");
    Sha256 h;
    const uint8_t t = static_cast<uint8_t>(tag);
    h.update(&t, 1);
    sha_update_u32le(h, grid_h);
    sha_update_u32le(h, grid_w);
    sha_update_u32le(h, resized_h);
    sha_update_u32le(h, resized_w);
    sha_update_u32le(h, tokens_per_group);
    for (size_t i = 0; i < pair_patch_floats; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, pair_patches + i, sizeof(bits));
        if ((bits & 0x7fffffffu) == 0u) bits = 0u;
        sha_update_u32le(h, bits);
    }
    return h.finish();
}

MuseVideo preprocess_muse_video_frames(const std::vector<const uint8_t*>& rgb_frames, int width, int height,
                                       const std::vector<double>& pair_timestamps, uint32_t max_tokens,
                                       uint32_t patch_size, uint32_t merge_size, uint32_t patch_temporal,
                                       uint32_t video_compression_ratio, double default_fps,
                                       const std::atomic<bool>* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("video decode cancelled");
    if (rgb_frames.empty())
        throw std::invalid_argument("preprocess_muse_video_frames: rgb_frames must not be empty");
    for (const uint8_t* p : rgb_frames)
        if (!p) throw std::invalid_argument("preprocess_muse_video_frames: null frame pointer");
    if (width <= 0 || height <= 0)
        throw std::invalid_argument("preprocess_muse_video_frames: width and height must be positive");
    if (patch_temporal != 2u)
        throw std::invalid_argument("preprocess_muse_video_frames: patch_temporal must be 2");
    if (patch_size == 0 || merge_size == 0 || max_tokens == 0)
        throw std::invalid_argument("preprocess_muse_video_frames: patch_size, merge_size and max_tokens must be > 0");
    uint32_t pool_factor = 0;
    if (!square_pool_factor(video_compression_ratio, pool_factor))
        throw std::invalid_argument("preprocess_muse_video_frames: video_compression_ratio must be a positive square");

    const size_t n_in = rgb_frames.size();
    const size_t n_even = n_in + (n_in & 1u);
    if (n_even / 2u > size_t(std::numeric_limits<uint32_t>::max()))
        throw std::invalid_argument("preprocess_muse_video_frames: too many frames");
    const uint32_t grid_t = static_cast<uint32_t>(n_even / 2u);
    if (!pair_timestamps.empty() && pair_timestamps.size() != size_t(grid_t))
        throw std::invalid_argument("preprocess_muse_video_frames: pair_timestamps length must match grid_t");
    if (pair_timestamps.empty()) {
        if (!std::isfinite(default_fps) || default_fps <= 0.0)
            throw std::invalid_argument("preprocess_muse_video_frames: default_fps must be finite and positive");
    }

    const uint64_t mult64 = uint64_t(patch_size) * uint64_t(merge_size) * uint64_t(pool_factor);
    if (mult64 == 0 || mult64 > uint64_t(std::numeric_limits<uint32_t>::max()) ||
        mult64 > uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("preprocess_muse_video_frames: resize factor overflow");
    const auto resized = muse_smart_resize(height, width, static_cast<uint32_t>(mult64), max_tokens);
    const uint32_t resized_h = resized.first;
    const uint32_t resized_w = resized.second;
    if (resized_h == 0 || resized_w == 0 || resized_h > uint32_t(std::numeric_limits<int>::max()) ||
        resized_w > uint32_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("preprocess_muse_video_frames: invalid resized dimensions");
    if (resized_h % patch_size != 0 || resized_w % patch_size != 0)
        throw std::runtime_error("preprocess_muse_video_frames: resized dims not patch-aligned");
    const uint32_t grid_h = resized_h / patch_size;
    const uint32_t grid_w = resized_w / patch_size;
    const uint64_t stride64 = uint64_t(pool_factor) * uint64_t(merge_size);
    if (stride64 == 0 || grid_h % stride64 != 0 || grid_w % stride64 != 0)
        throw std::runtime_error("preprocess_muse_video_frames: patch grid not merge/pool aligned");
    const uint64_t tokens64 = uint64_t(grid_h / stride64) * uint64_t(grid_w / stride64);
    if (tokens64 == 0 || tokens64 > uint64_t(std::numeric_limits<uint32_t>::max()))
        throw std::runtime_error("preprocess_muse_video_frames: invalid tokens_per_group");
    const uint32_t tokens_per_group = static_cast<uint32_t>(tokens64);

    const uint64_t patch_dim = uint64_t(patch_temporal) * 3ull * uint64_t(patch_size) * uint64_t(patch_size);
    const uint64_t group_patches = uint64_t(grid_h) * uint64_t(grid_w);
    const uint64_t total_patches = uint64_t(grid_t) * group_patches;
    if (total_patches != 0 && total_patches > uint64_t(std::numeric_limits<size_t>::max()) / patch_dim)
        throw std::runtime_error("preprocess_muse_video_frames: patch tensor too large");

    MuseVideo out;
    out.grid_t = grid_t;
    out.grid_h = grid_h;
    out.grid_w = grid_w;
    out.resized_h = resized_h;
    out.resized_w = resized_w;
    out.tokens_per_group = tokens_per_group;
    out.patches.resize(static_cast<size_t>(total_patches * patch_dim));

    // Hoist the separable Lanczos kernel tables once for all frames and parallelize per-pair resize +
    // patch extraction across worker threads. Identity resize (decode already scaled in ffmpeg) reads
    // the decoded frames directly without a redundant copy.
    const MuseLanczosPlan lanczos_plan =
        muse_prepare_lanczos_plan(width, height, static_cast<int>(resized_w), static_cast<int>(resized_h));
    const bool identity_resize = lanczos_plan.identity();
    const size_t dst_frame_bytes = static_cast<size_t>(resized_w) * resized_h * 3u;
    unsigned hw_threads = std::thread::hardware_concurrency();
    if (hw_threads == 0) hw_threads = 1;
    size_t nworkers = 1;
    if (grid_t >= 2u) {
        nworkers = std::min<size_t>(16, std::max<unsigned>(1u, hw_threads));
        nworkers = std::min<size_t>(nworkers, grid_t);
    }
    struct VideoWorkerScratch {
        MuseLanczosWorkspace ws;
        std::vector<uint8_t> r0, r1;
    };
    std::vector<VideoWorkerScratch> scratch(nworkers);
    if (!identity_resize) {
        for (auto& s : scratch) {
            s.r0.resize(dst_frame_bytes);
            s.r1.resize(dst_frame_bytes);
        }
    }
    auto process_group = [&](uint32_t g, VideoWorkerScratch& sc) {
        const size_t f0 = size_t(2u * g);
        const size_t f1 = f0 + 1u;
        const uint8_t* src0 = rgb_frames[f0];
        const uint8_t* src1 = f1 < n_in ? rgb_frames[f1] : rgb_frames.back();
        const uint8_t* frames[2];
        if (identity_resize) {
            frames[0] = src0;
            frames[1] = src1;
        } else {
            muse_resize_rgb_lanczos_into(src0, lanczos_plan, sc.r0.data(), &sc.ws);
            const uint8_t* r1_ptr = sc.r0.data();
            if (src1 != src0) {
                muse_resize_rgb_lanczos_into(src1, lanczos_plan, sc.r1.data(), &sc.ws);
                r1_ptr = sc.r1.data();
            }
            frames[0] = sc.r0.data();
            frames[1] = r1_ptr;
        }
        for (uint32_t py = 0; py < grid_h; ++py) {
            for (uint32_t px = 0; px < grid_w; ++px) {
                const size_t tok = (size_t(g) * grid_h + py) * grid_w + px;
                float* dst = out.patches.data() + tok * static_cast<size_t>(patch_dim);
                for (uint32_t t = 0; t < patch_temporal; ++t) {
                    const uint8_t* fr = frames[t];
                    for (uint32_t c = 0; c < 3u; ++c) {
                        for (uint32_t dy = 0; dy < patch_size; ++dy) {
                            const uint8_t* row =
                                fr + ((size_t(py) * patch_size + dy) * size_t(resized_w) +
                                      size_t(px) * patch_size) *
                                         3u;
                            for (uint32_t dx = 0; dx < patch_size; ++dx) {
                                const float v =
                                    (static_cast<float>(row[dx * 3u + c]) / 255.0f - 0.5f) / 0.5f;
                                const size_t out_idx =
                                    ((size_t(t) * 3u + c) * patch_size + dy) * patch_size + dx;
                                dst[out_idx] = from_bf16(to_bf16(v));
                            }
                        }
                    }
                }
            }
        }
    };
    std::vector<std::exception_ptr> worker_errors(nworkers);
    auto run_worker = [&](size_t wi) {
        try {
            for (uint32_t g = static_cast<uint32_t>(wi); g < grid_t;
                 g += static_cast<uint32_t>(nworkers)) {
                if (cancel && cancel->load(std::memory_order_relaxed)) return;
                process_group(g, scratch[wi]);
            }
        } catch (...) {
            worker_errors[wi] = std::current_exception();
        }
    };
    if (nworkers == 1) {
        run_worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nworkers);
        ThreadJoiner joiner{threads};
        for (size_t wi = 0; wi < nworkers; ++wi) threads.emplace_back(run_worker, wi);
    }
    for (const auto& ep : worker_errors)
        if (ep) std::rethrow_exception(ep);
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("video decode cancelled");

    out.pair_timestamps.resize(grid_t);
    if (!pair_timestamps.empty()) {
        std::copy(pair_timestamps.begin(), pair_timestamps.end(), out.pair_timestamps.begin());
    } else {
        for (uint32_t g = 0; g < grid_t; ++g)
            out.pair_timestamps[g] = (2.0 * static_cast<double>(g)) / default_fps;
    }

    out.group_hashes.resize(grid_t);
    const size_t group_floats = static_cast<size_t>(group_patches * patch_dim);
    std::fill(worker_errors.begin(), worker_errors.end(), nullptr);
    auto hash_worker = [&](size_t wi) {
        try {
            for (uint32_t g = static_cast<uint32_t>(wi); g < grid_t;
                 g += static_cast<uint32_t>(nworkers)) {
                if (cancel && cancel->load(std::memory_order_relaxed)) return;
                const float* pp = out.patches.data() + size_t(g) * group_floats;
                out.group_hashes[g] =
                    sha256_muse_video_group(grid_h, grid_w, resized_h, resized_w, tokens_per_group, pp,
                                            group_floats, 'V');
            }
        } catch (...) {
            worker_errors[wi] = std::current_exception();
        }
    };
    if (nworkers == 1) {
        hash_worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(nworkers);
        ThreadJoiner joiner{threads};
        for (size_t wi = 0; wi < nworkers; ++wi) threads.emplace_back(hash_worker, wi);
    }
    for (const auto& ep : worker_errors)
        if (ep) std::rethrow_exception(ep);
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("video decode cancelled");
    return out;
}

MuseVideo decode_muse_video_bytes(const uint8_t* data, size_t size, const MuseVideoDecodeOptions& opt) {
    if (size == 0) throw std::invalid_argument("decode_muse_video_bytes: empty input buffer");
    if (!data) throw std::invalid_argument("decode_muse_video_bytes: null input buffer");
    validate_decode_options(opt);

    const uint64_t max_encoded = effective_max_encoded_bytes(opt.max_encoded_bytes);
    if (uint64_t(size) > max_encoded)
        throw std::runtime_error("decode_muse_video_bytes: encoded video too large (" + std::to_string(size) +
                                 " bytes > limit " + std::to_string(max_encoded) + " bytes)");

    const std::string ffprobe = find_executable("G2E_FFPROBE_BIN", "ffprobe");
    const std::string ffmpeg = find_executable("G2E_FFMPEG_BIN", "ffmpeg");

    if (opt.cancel && opt.cancel->load(std::memory_order_relaxed))
        throw std::runtime_error("video decode cancelled");
    TempInputDir tmp(data, size);
    const VideoProbe vp = probe_video(ffprobe, tmp.file_path, opt.timeout_seconds, opt.cancel);
    const uint32_t max_src_frames = effective_max_source_frames(opt.max_source_frames);
    if (vp.frame_count > max_src_frames)
        throw std::runtime_error("decode_muse_video_bytes: source frame count " + std::to_string(vp.frame_count) +
                                 " exceeds max_source_frames " + std::to_string(max_src_frames));
    const uint64_t frame_pixels = uint64_t(vp.disp_w) * uint64_t(vp.disp_h);
    if (frame_pixels > kMaxSourceDecodePixels / uint64_t(vp.frame_count))
        throw std::runtime_error("decode_muse_video_bytes: source decode pixels exceed " +
                                 std::to_string(kMaxSourceDecodePixels) + " pixels limit (dims " +
                                 std::to_string(vp.disp_w) + "x" + std::to_string(vp.disp_h) + ", frames " +
                                 std::to_string(vp.frame_count) + ")");

    // Compute the canonical smart-resize target before invoking ffmpeg so the decoder emits frames
    // already at the ViT input resolution (scaling only the selected <= max_frames output frames).
    uint32_t pool_factor = 0;
    if (!square_pool_factor(opt.video_compression_ratio, pool_factor))
        throw std::invalid_argument("decode_muse_video_bytes: video_compression_ratio must be a positive square");
    const uint64_t mult64 = uint64_t(opt.patch_size) * uint64_t(opt.merge_size) * uint64_t(pool_factor);
    if (mult64 == 0 || mult64 > uint64_t(std::numeric_limits<uint32_t>::max()) ||
        mult64 > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("decode_muse_video_bytes: resize factor overflow");
    const auto resized_dims =
        muse_smart_resize(static_cast<int>(vp.disp_h), static_cast<int>(vp.disp_w),
                          static_cast<uint32_t>(mult64), opt.max_tokens);
    const uint32_t resized_h = resized_dims.first;
    const uint32_t resized_w = resized_dims.second;
    if (resized_h == 0 || resized_w == 0 ||
        resized_h > uint32_t(std::numeric_limits<int>::max()) ||
        resized_w > uint32_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("decode_muse_video_bytes: invalid resized dimensions");
    const bool need_scale = (vp.disp_w != resized_w || vp.disp_h != resized_h);

    const MuseVideoSamplePlan plan = muse_sample_video_indices(vp.frame_count, vp.duration, opt.target_fps,
                                                                opt.max_frames, opt.patch_temporal);
    const size_t n = plan.frame_indices.size();
    const bool single_frame_source = vp.frame_count == 1u;
    const size_t decode_frames = single_frame_source ? 1u : n;
    const bool use_select = !single_frame_source && n < size_t(vp.frame_count);

    std::vector<std::string> args = {"-v", "error", "-protocol_whitelist", "file", "-i", tmp.file_path,
                                     "-an", "-sn", "-dn", "-pix_fmt", "rgb24", "-f", "rawvideo",
                                     "-fps_mode", "passthrough"};
    std::string vf;
    if (use_select) {
        const uint64_t A = uint64_t(vp.frame_count - 1u);
        const uint64_t B = uint64_t(n - 1u);
        vf = "select='lte(n," + std::to_string(A) + ")*eq(floor(floor((n*" + std::to_string(B) + "+(" +
             std::to_string(A) + "-1))/" + std::to_string(A) + ")*" + std::to_string(A) + "/" +
             std::to_string(B) + "),n)'";
    }
    if (need_scale) {
        if (!vf.empty()) vf += ",";
        vf += "scale=" + std::to_string(resized_w) + ":" + std::to_string(resized_h) + ":flags=lanczos";
    }
    if (!vf.empty()) {
        args.push_back("-vf");
        args.push_back(std::move(vf));
    }
    args.push_back("-frames:v");
    args.push_back(std::to_string(decode_frames));
    args.push_back("pipe:1");

    const uint64_t frame_bytes = uint64_t(resized_w) * uint64_t(resized_h) * 3ull;
    const uint64_t expected_bytes64 = uint64_t(decode_frames) * frame_bytes;
    if (expected_bytes64 > kMaxDecodedRgbBytes)
        throw std::runtime_error("decode_muse_video_bytes: decoded raw RGB output exceeds " +
                                 std::to_string(kMaxDecodedRgbBytes >> 30) + " GiB limit (dims " +
                                 std::to_string(resized_w) + "x" + std::to_string(resized_h) + " from " +
                                 std::to_string(vp.disp_w) + "x" + std::to_string(vp.disp_h) + ", frames " +
                                 std::to_string(decode_frames) + ", bytes " + std::to_string(expected_bytes64) +
                                 ")");
    if (expected_bytes64 > uint64_t(std::numeric_limits<size_t>::max()))
        throw std::runtime_error("decode_muse_video_bytes: decoded frame buffer too large");
    const size_t expected_bytes = static_cast<size_t>(expected_bytes64);

    const ProcessResult dec = run_process(ffmpeg, args, opt.timeout_seconds, expected_bytes, opt.cancel);
    if (dec.exit_code != 0)
        throw std::runtime_error("decode_muse_video_bytes: ffmpeg decode failed (exit " +
                                 std::to_string(dec.exit_code) + "): " + error_snippet(dec.err));
    if (dec.out.size() != expected_bytes)
        throw std::runtime_error("decode_muse_video_bytes: decoded output size mismatch (got " +
                                 std::to_string(dec.out.size()) + " bytes, expected " +
                                 std::to_string(expected_bytes) + ")");

    const uint8_t* base = reinterpret_cast<const uint8_t*>(dec.out.data());
    std::vector<const uint8_t*> frame_ptrs;
    if (single_frame_source) {
        frame_ptrs.push_back(base);
        frame_ptrs.push_back(base);  // duplicate the sole decoded frame in C++
    } else {
        frame_ptrs.reserve(decode_frames);
        for (size_t i = 0; i < decode_frames; ++i)
            frame_ptrs.push_back(base + i * static_cast<size_t>(frame_bytes));
    }

    return preprocess_muse_video_frames(frame_ptrs, static_cast<int>(resized_w), static_cast<int>(resized_h),
                                        plan.pair_timestamps, opt.max_tokens, opt.patch_size, opt.merge_size,
                                        opt.patch_temporal, opt.video_compression_ratio, opt.target_fps,
                                        opt.cancel);
}

}  // namespace g2e
