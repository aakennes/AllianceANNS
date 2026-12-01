#include "shuffle/order/margo.hpp"
#include "shuffle/order/margo_pack.hpp"
#include "shuffle/memory/runtime.hpp"
#include "shuffle/memory/spill_arena.hpp"
#include "index/index_disk.hpp"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <omp.h>

namespace alliance::shuffle_detail {
namespace {
using Ids = std::vector<tableint>;
using Rows = std::vector<std::vector<AffinityEdge>>;
using Index = AllianceIndexDisk<int, float>;
constexpr tableint missing = std::numeric_limits<tableint>::max();
constexpr size_t chunk = 128;

// Read only the owned ID/count slices; overlap replicas contribute no weight.
template <class Emit>
void Scan(Index &idx, const Ids &ids, LevelRange range, size_t stride, int threads, Emit emit) {
  const size_t layers = CountSelectedLayers(range.owner_begin, range.owner_end, stride);
  const size_t width = idx.M_ + 1;
  std::exception_ptr failure;
  std::mutex error_mutex;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
  for (size_t batch = 0; batch < (ids.size() + chunk - 1) / chunk; ++batch) {
    try {
      const size_t start = batch * chunk;
      const size_t count = std::min(chunk, ids.size() - start);
      std::vector<tableint> raw(count * layers * width);
      std::vector<AioSlice> slices;
      slices.reserve(count * layers);
      for (size_t j = 0; j < count; ++j) {
        const auto off = idx.graph_file_->node_offset(idx.DiskSlot(ids[start + j]));
        for (size_t l = 0; l < layers; ++l)
          slices.push_back({raw.data() + (j * layers + l) * width, idx.EdgeIdBytes(),
                            off + idx.EdgeOffsetInRecord(range.owner_begin + l * stride)});
      }
      idx.graph_file_->ReadSlices(slices.data(), slices.size());
      Ids edges;
      std::vector<AffinityEdge> row;
      for (size_t j = 0; j < count; ++j) {
        edges.clear();
        row.clear();
        for (size_t l = 0; l < layers; ++l) {
          const auto *p = raw.data() + (j * layers + l) * width;
          if (p[idx.M_] > idx.M_)
            throw std::runtime_error("invalid source degree");
          auto begin = edges.size();
          for (size_t k = 0; k < p[idx.M_]; ++k) {
            if (p[k] >= idx.curvec_num_)
              throw std::runtime_error("invalid source neighbor");
            if (p[k] != ids[start + j])
              edges.push_back(p[k]);
          }
          // Each logical layer contributes at most one vote for a neighbor.
          auto first = edges.begin() + begin;
          std::sort(first, edges.end());
          edges.erase(std::unique(first, edges.end()), edges.end());
        }
        std::sort(edges.begin(), edges.end());
        for (size_t i = 0; i < edges.size();) {
          size_t end = i + 1;
          while (end < edges.size() && edges[end] == edges[i])
            ++end;
          const uint64_t multiplicity = end - i;
          row.push_back({edges[i], multiplicity * multiplicity});
          i = end;
        }
        emit(start + j, row);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!failure)
        failure = std::current_exception();
    }
  }
  if (failure)
    std::rethrow_exception(failure);
}

std::vector<Ids> Groups(const Index &idx, const MargoParams &params) {
  const size_t n = idx.curvec_num_;
  std::vector<uint8_t> frozen;
  if (!params.cids.empty()) {
    std::ifstream input(params.cids, std::ios::binary);
    frozen.resize(n);
    for (auto &cid : frozen) {
      uint32_t record[2];
      if (!input.read(reinterpret_cast<char *>(record), sizeof(record)) || record[0] != 1 ||
          record[1] >= params.nlist)
        throw std::runtime_error("invalid frozen CID ivecs");
      cid = static_cast<uint8_t>(record[1]);
    }
    if (input.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("CID count exceeds node count");
  }
  const auto &cids = frozen.empty() ? idx.cids_ : frozen;
  if (params.nlist > 1 && cids.size() < n)
    throw std::invalid_argument(
        "MARGO needs frozen cluster IDs: supply --cids FILE or metadata with CIDs");
  std::vector<Ids> groups(params.nlist);
  std::vector<bool> seen(n, false);
  for (tableint u = 0; u < n; ++u) {
    const auto label = idx.labels_.at(u);
    if (label >= n || seen[label])
      throw std::runtime_error("invalid original-label permutation");
    seen[label] = true;
    const auto cid = params.nlist == 1 ? 0 : cids.at(label);
    if (cid >= params.nlist)
      throw std::runtime_error("CID exceeds nlist");
    groups[cid].push_back(u);
  }
  return groups;
}
} // namespace

void OrderMargo(Index &idx, const MargoParams &p, size_t stride, LevelShuffleResult &level) {
  const size_t n = idx.curvec_num_;
  if (!n)
    return;
  if (n >= missing || !p.nlist || p.nlist > 256 || p.threads < 1 || p.threads > 256)
    throw std::invalid_argument("invalid MARGO dimensions or thread count");
  const auto range = level.range;
  const size_t layers = CountSelectedLayers(range.owner_begin, range.owner_end, stride);
  const auto record = ComputeRecordSize(
      CountSelectedLayers(range.layer_begin, range.layer_end, stride), idx.M_, sizeof(int));
  const auto capacity = ComputeElementsPerBlock(p.block_size, record);
  if (capacity == 1) {
    level.order.resize(n);
    std::iota(level.order.begin(), level.order.end(), 0);
    return; // Every node already occupies a separate page.
  }
  const size_t limit = p.memory_limit_bytes;
  const size_t room = limit ? limit - ShuffleReserve(limit) : std::numeric_limits<size_t>::max();
  const long double fixed = ShuffleResidentBytes() + 32.L * n +
                            2.L * chunk * layers * (idx.M_ + 1) * sizeof(tableint) * p.threads;
  if (limit && fixed > room)
    throw std::runtime_error("MARGO fixed working set exceeds shuffle budget");
  const long double max_edges = static_cast<long double>(layers) * idx.M_;
  const bool streaming =
      p.storage == ShuffleStorage::External ||
      (p.storage == ShuffleStorage::Auto && fixed + n * (448 + 160 * max_edges) > room);
  if (!streaming && limit && fixed + n * (448 + 160 * max_edges) > room)
    throw std::runtime_error("MARGO memory mode exceeds shuffle budget; use auto or external");
  std::fprintf(stderr, "[margo] mode=%s nlist=%zu owner=[%d,%d] capacity=%zu\n",
               streaming ? "external" : "memory", p.nlist, range.owner_begin, range.owner_end,
               capacity);
  auto groups = Groups(idx, p);
  Rows cache;
  if (!streaming) {
    Ids ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    cache.resize(n);
    Scan(idx, ids, range, stride, p.threads, [&](size_t i, const auto &row) { cache[i] = row; });
  }
  Ids local(n, missing), leftovers;
  auto pack = [&](const Ids &members, bool residual) {
    if (members.empty())
      return;
    for (size_t i = 0; i < members.size(); ++i)
      local[members[i]] = i;
    auto scan = [&](auto consume) {
      if (streaming)
        Scan(idx, members, range, stride, 1, consume);
      else
        for (size_t i = 0; i < members.size(); ++i)
          consume(i, cache[members[i]]);
    };
    auto fits = [&](long double edges) {
      return ShuffleResidentBytes() + 448.L * members.size() + 160.L * edges <= room;
    };
    bool spill = false;
    if (streaming && !fits(max_edges * members.size())) {
      size_t edges = 0;
      scan([&](size_t, const auto &row) {
        for (const auto &e : row)
          edges += (local[e.node] != missing);
      });
      spill = !fits(edges);
    }
    std::unique_ptr<spill::FileArena> arena;
    if (spill) {
      if (p.scratch_directory.empty())
        throw std::runtime_error("SSD group needs scratch directory");
      arena = std::make_unique<spill::FileArena>(p.scratch_directory);
      std::fprintf(stderr, "[margo] SSD %s nodes=%zu\n", residual ? "residual" : "CID",
                   members.size());
    }
    std::pmr::unsynchronized_pool_resource pool(
        {1024, 4096}, arena ? static_cast<std::pmr::memory_resource *>(arena.get())
                            : std::pmr::new_delete_resource());
    AffinityRows rows(&pool);
    rows.resize(members.size());
    scan([&](size_t i, const auto &row) {
      for (const auto &edge : row)
        if (local[edge.node] != missing)
          rows[i].push_back({local[edge.node], edge.weight});
    });
    PackMargoGroup(rows, members, capacity, residual, level.order, level.page_sizes, leftovers);
    for (auto u : members)
      local[u] = missing;
  };
  for (auto &members : groups) {
    pack(members, false);
    Ids().swap(members);
  }
  pack(leftovers, true);
}
} // namespace alliance::shuffle_detail
