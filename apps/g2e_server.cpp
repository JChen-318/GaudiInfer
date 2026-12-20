// g2e_server: Auto-dispatching OpenAI-compatible HTTP server wrapper.
// Probes --target-pack, selects that model family's isolated TPC kernel library (libg2e_tpc_<model>.so),
// and dispatches to the matching backend module.
// For full build & link isolation, use the dedicated per-model binaries:
//   g2e_mistral5_server, g2e_qwen35_server, g2e_qwen4_moe_server, g2e_qwen4_exp_server, g2e_inkling2_server
#include "server/common.hpp"
#include "g2e/runtime.hpp"
#include "g2e/weights.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    g2e::server::Options opt;
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
#ifdef G2E_HAVE_QWEN4_DIRECT
    {
        std::ifstream f(opt.target_pack, std::ios::binary);
        char magic[8]{};
        if (f.read(magic, 8) && std::memcmp(magic, "EP4W0001", 8) == 0) {
#ifdef G2E_QWEN4_DIRECT_ROOT
            if (!std::getenv("QWEN4_BF16_ROOT")) setenv("QWEN4_BF16_ROOT", G2E_QWEN4_DIRECT_ROOT, 1);
            if (!std::getenv("SCAL_CONFIG_FILE_PATH") && !std::getenv("SCAL_CFG_FILE_PATH")) {
                const std::string sc = std::string(G2E_QWEN4_DIRECT_ROOT) + "/runtime/scal-gaudi2-direct.json";
                if (std::filesystem::exists(sc)) {
                    setenv("SCAL_CONFIG_FILE_PATH", sc.c_str(), 1);
                    setenv("SCAL_CFG_FILE_PATH", sc.c_str(), 1);
                }
            }
#endif
            setenv("G2E_NO_DIRECT_MME", "1", 0);
            return g2e::server::run_http_server(g2e::server::make_qwen4_direct_backend(std::move(opt)));
        }
    }
#endif
    std::string header;
    try {
        g2e::WeightPack probe(opt.target_pack);
        header = probe.header_json();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[g2e] startup failed: %s\n", e.what());
        return 1;
    }
    if (header.find("\"inkling2_loop\"") != std::string::npos) {
#ifdef G2E_TPC_LIB_INKLING
        g2e::set_default_tpc_lib(G2E_TPC_LIB_INKLING);
#endif
        return g2e::server::run_http_server(g2e::server::make_inkling2_backend(std::move(opt)));
    }
    if (header.find("\"qwen4_exp\"") != std::string::npos) {
#ifdef G2E_TPC_LIB_QWEN4_EXP
        g2e::set_default_tpc_lib(G2E_TPC_LIB_QWEN4_EXP);
#endif
        return g2e::server::run_http_server(g2e::server::make_qwen4_exp_backend(std::move(opt)));
    }
    if (header.find("\"qwen4_moe\"") != std::string::npos) {
#ifdef G2E_TPC_LIB_QWEN4_MOE
        g2e::set_default_tpc_lib(G2E_TPC_LIB_QWEN4_MOE);
#endif
        return g2e::server::run_http_server(g2e::server::make_qwen4_moe_backend(std::move(opt)));
    }
    if (header.find("\"mistral5\"") != std::string::npos) {
#ifdef G2E_TPC_LIB_MISTRAL5
        g2e::set_default_tpc_lib(G2E_TPC_LIB_MISTRAL5);
#endif
        return g2e::server::run_http_server(g2e::server::make_mistral5_backend(std::move(opt)));
    }
#ifdef G2E_TPC_LIB_QWEN35
    g2e::set_default_tpc_lib(G2E_TPC_LIB_QWEN35);
#endif
    return g2e::server::run_http_server(g2e::server::make_qwen35_backend(std::move(opt)));
}
