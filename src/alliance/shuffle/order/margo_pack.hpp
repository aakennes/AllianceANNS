#pragma once
#include "core/types.hpp"
#include <cstdint>
#include <memory_resource>
#include <vector>

namespace alliance::shuffle_detail {
struct AffinityEdge {
  tableint node;
  uint64_t weight;
};
using AffinityRows = std::pmr::vector<std::pmr::vector<AffinityEdge>>;

// Rows contain directed affinities in ascending original-neighbor order.
// The second pass receives the union of all nodes left by the CID groups.
void PackMargoGroup(AffinityRows &rows, const std::vector<tableint> &members, size_t capacity,
                    bool residual, std::vector<tableint> &order, std::vector<size_t> &page_sizes,
                    std::vector<tableint> &leftovers);
} // namespace alliance::shuffle_detail
