// SPDX-License-Identifier: Apache-2.0
// Dedicated Mistral 5 Nano (NemoChonk-Nano-95B-A7B MXFP4) OpenAI-compatible HTTP server.
// Links ONLY g2e_mistral5 + g2e_server_frontend + libg2e_tpc_mistral5.so.
#include "server/common.hpp"
#include "g2e/runtime.hpp"

int main(int argc, char** argv) {
#ifdef G2E_TPC_LIB
    g2e::set_default_tpc_lib(G2E_TPC_LIB);
#endif
    g2e::server::Options opt;
    opt.port = 8006;
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
    return g2e::server::run_http_server(g2e::server::make_mistral5_backend(std::move(opt)));
}
