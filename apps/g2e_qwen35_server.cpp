// Dedicated Qwen3.8-27B / Qwen3.5 OpenAI-compatible HTTP server.
// Links ONLY g2e_qwen35 + g2e_server_frontend + libg2e_tpc_qwen35.so.
#include "server/common.hpp"
#include "g2e/runtime.hpp"

int main(int argc, char** argv) {
#ifdef G2E_TPC_LIB
    g2e::set_default_tpc_lib(G2E_TPC_LIB);
#endif
    g2e::server::Options opt;
    opt.port = 8001;
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
    return g2e::server::run_http_server(g2e::server::make_qwen35_backend(std::move(opt)));
}
