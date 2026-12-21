// SPDX-License-Identifier: Apache-2.0
// Embedded Muse-Glimmer-1.5-30B + DFlash2-b16 MME descriptor template loader.
#pragma once

#include "g2e/direct_mme.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace g2e {

// True when `name` exists in the compiled-in sparse/LZSS bundle.
bool muse15_has_embedded_mme(const std::string& name);

// True when `name` can be loaded from on-disk <override_dir>/<name> (when that directory has .txt descriptor
// dumps), or from the compiled-in bundle otherwise.
bool muse15_has_mme_template(const std::string& name, const std::string& override_dir = "");

// Load one template from on-disk <override_dir>/<name> if present with .txt dumps, otherwise from the embedded
// sparse/LZSS bundle. Throws std::runtime_error when the template is unknown or corrupt.
MmeTemplate muse15_load_mme_template(const std::string& name, const std::string& override_dir = "");

// Names stored in the embedded bundle, in bundle order.
std::vector<std::string> muse15_embedded_mme_names();

// Number of templates stored in the embedded bundle.
size_t muse15_embedded_mme_count();

// Verify that every embedded LZSS stream round-trips losslessly and every bundled template reconstructs.
bool muse15_verify_embedded_mme_bundle(std::string* error = nullptr);

}  // namespace g2e
