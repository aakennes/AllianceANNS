#pragma once
#include "core/types.hpp"
#include <cstddef>
#include <vector>
#include <string>

namespace alliance {

// Numeric method identifier recorded in shuffle diagnostics.
enum class ShuffleMethod { AffinityMargo = 6 };
inline const char *ShuffleMethodName(ShuffleMethod method) {
  switch (method) {
  case ShuffleMethod::AffinityMargo:
    return "AffinityMargo";
  }
  return "Unknown";
}

enum class ShuffleStorage { Memory, External, Auto };
inline const char *ShuffleStorageName(ShuffleStorage storage) {
  switch (storage) {
  case ShuffleStorage::Memory:
    return "memory";
  case ShuffleStorage::External:
    return "external";
  case ShuffleStorage::Auto:
    return "auto";
  }
  return "invalid";
}

struct MargoParams {
  size_t block_size{4096};
  int threads{1};
  size_t nlist{256};
  std::string cids;
  ShuffleStorage storage{ShuffleStorage::Memory};
  size_t memory_limit_bytes{
      0}; // Selection/admission budget; 0 is allowed only for explicit memory.
  std::string scratch_directory; // Set by the artifact session, not an arbitrary temp root.
};

struct MultiLevelConfig {
  // Each level owns k selected layers and stores up to m lower overlap layers.
  size_t level_k{2};
  size_t level_m{2};
  // Select a top-aligned layer grid with stride log2(shuffle_o).
  size_t shuffle_o{2};
  std::vector<MargoParams> per_level_params;
  // Optional diagnostics never participate in selecting the permutation.
  bool collect_diagnostics{false};
};

} // namespace alliance
