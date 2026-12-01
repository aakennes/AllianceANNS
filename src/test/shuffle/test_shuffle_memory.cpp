#include "shuffle/order/margo_pack.hpp"
#include "shuffle/memory/spill_arena.hpp"
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

using namespace alliance;
using namespace alliance::shuffle_detail;

static void Check(std::pmr::memory_resource *mem) {
  std::vector<tableint> members{10, 11, 12, 13, 14, 15}, order, left;
  std::vector<size_t> sizes;
  AffinityRows rows(mem);
  rows.resize(6);
  rows[0].push_back({1, 4});
  rows[1].push_back({2, 1});
  rows[4].push_back({5, 1});
  PackMargoGroup(rows, members, 3, false, order, sizes, left);
  if (order != std::vector<tableint>{10, 11, 12} || left != std::vector<tableint>{13, 14, 15} ||
      sizes != std::vector<size_t>{3})
    throw std::runtime_error("CID full/partial page disagreement");
  AffinityRows residual(mem);
  residual.resize(left.size());
  PackMargoGroup(residual, left, 3, true, order, sizes, left);
  if (order != members || sizes != std::vector<size_t>{3, 3})
    throw std::runtime_error("residual coverage");
}

int main() {
  Check(std::pmr::new_delete_resource());
  // FileArena unlinks its files on creation. Use the test working directory
  // so the caller can put scratch on a disk-backed filesystem.
  spill::FileArena arena(std::filesystem::current_path());
  Check(&arena);
  if (!arena.reserved_bytes())
    throw std::runtime_error("SSD allocator unused");
}
