#pragma once

#include "build/build_disk_options.hpp"
#include <cstddef>
#include <vector>

namespace benchmark::disk_build {

struct BuildInputShape {
  size_t count{};
  size_t dim{};
};

// Shared by the report and executable paths. This reads only input geometry and
// file lengths, and rejects a short attribute file before any output is opened.
BuildInputShape ReadBuildInputShape(const DiskBuildOptions &options);

// Load and recheck attributes before constructing the writable index. Extra
// entries remain accepted; n_limit constrains the required prefix only.
std::vector<int> LoadBuildAttributes(const DiskBuildOptions &options, size_t count);

} // namespace benchmark::disk_build
