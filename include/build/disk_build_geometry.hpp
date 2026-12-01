#pragma once
#include "core/types.hpp"
#include "storage/page_constants.hpp"
#include <cstddef>
#include <string>
#include <stdexcept>
#include <limits>

namespace alliance::disk_build {

// Storage pages are powers of two; buffer alignment is independent of length.
inline auto BuildVectorPageBytes(size_t vector_bytes) -> size_t {
  if (!vector_bytes)
    throw std::invalid_argument("invalid build vector size");
  size_t page = kMinNodePageBytes;
  while (page < vector_bytes) {
    if (page > std::numeric_limits<size_t>::max() / 2)
      throw std::overflow_error("build vector page size overflow");
    page *= 2;
  }
  return page;
}

struct NodeStoragePlan {
  size_t record_bytes;
  size_t page_bytes;
};
inline auto PlanNodeStorage(size_t wp, size_t degree, size_t vector_bytes, size_t node_page_bytes)
    -> NodeStoragePlan {
  NodeStoragePlan result{};
  const size_t limit = std::numeric_limits<size_t>::max();
  if (degree > (limit - sizeof(tableint)) / (sizeof(tableint) + sizeof(dist_t)) || wp == limit)
    throw std::runtime_error("Node record geometry overflow");
  const size_t layer_bytes = (degree + 1) * sizeof(tableint) + degree * sizeof(dist_t);
  if (wp + 1 > (limit - vector_bytes) / layer_bytes)
    throw std::runtime_error("Node record geometry overflow");
  result.record_bytes =
      (wp + 1) * ((degree + 1) * sizeof(tableint) + degree * sizeof(dist_t)) + vector_bytes;

  // Pick the smallest page that still holds one whole record. The page size sets
  // the graph file size and, more importantly, how many records a fixed RAM
  // budget buys the WoW ring buffer, so rounding up to kDiskPageSize when the
  // record fits in kMinNodePageBytes would halve that capacity for nothing.
  if (node_page_bytes != 0) {
    result.page_bytes = node_page_bytes;
    if (result.page_bytes % kMinNodePageBytes != 0 ||
        (result.page_bytes & (result.page_bytes - 1)) != 0) {
      throw std::runtime_error("node_page_bytes (" + std::to_string(result.page_bytes) +
                               "B) must be a power of two and a multiple of " +
                               std::to_string(kMinNodePageBytes) + "B");
    }
  } else {
    result.page_bytes = kMinNodePageBytes;
    while (result.page_bytes < result.record_bytes) {
      if (result.page_bytes > limit / 2)
        throw std::runtime_error("Node page size overflow");
      result.page_bytes *= 2;
    }
  }
  if (result.record_bytes > result.page_bytes) {
    throw std::runtime_error("Node record (" + std::to_string(result.record_bytes) +
                             "B) exceeds page size (" + std::to_string(result.page_bytes) + "B)");
  }

  return result;
}
} // namespace alliance::disk_build
