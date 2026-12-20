// Dedicated Private Qwen4-35B-A3B Direct-SCAL (Native FP8 / BF16) OpenAI-compatible HTTP server.
// Links ONLY g2e_srv_qwen4_direct + g2e_qwen4_direct + g2e_server_frontend (zero cross-model coupling).
#include "server/common.hpp"

#include <cstdlib>
#include <filesystem>
#include <string>

int main(int argc, char** argv) {
    // Point SCAL & Direct-SCAL asset lookup at third_party/qwen4_direct BEFORE frontend.cpp runs
    // g2e::DirectRuntime::ensure_scal_config(), keeping our SCAL JSON 100% isolated from g2e_qwen4_moe.
#ifdef G2E_QWEN4_DIRECT_ROOT
    if (!std::getenv("QWEN4_BF16_ROOT")) {
        setenv("QWEN4_BF16_ROOT", G2E_QWEN4_DIRECT_ROOT, 1);
    }
    if (!std::getenv("SCAL_CONFIG_FILE_PATH") && !std::getenv("SCAL_CFG_FILE_PATH")) {
        const std::string sc = std::string(G2E_QWEN4_DIRECT_ROOT) + "/runtime/scal-gaudi2-direct.json";
        if (std::filesystem::exists(sc)) {
            setenv("SCAL_CONFIG_FILE_PATH", sc.c_str(), 1);
            setenv("SCAL_CFG_FILE_PATH", sc.c_str(), 1);
        }
    }
#endif
    setenv("G2E_NO_DIRECT_MME", "1", 0);

    g2e::server::Options opt;
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
    return g2e::server::run_http_server(g2e::server::make_qwen4_direct_backend(std::move(opt)));
}
