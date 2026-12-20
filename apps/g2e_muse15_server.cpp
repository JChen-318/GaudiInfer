// SPDX-License-Identifier: Apache-2.0
// Dedicated Muse-Glimmer-1.5-30B (+ DFlash2-b16) OpenAI-compatible HTTP server.
// Links ONLY g2e_muse15 + g2e_server_frontend.
#include "server/common.hpp"

int main(int argc, char** argv) {
    g2e::server::Options opt;
    opt.port = 8007;
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
    return g2e::server::run_http_server(g2e::server::make_muse15_backend(std::move(opt)));
}
