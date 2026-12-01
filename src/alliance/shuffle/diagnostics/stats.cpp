#include "shuffle/shuffle.hpp"
#include "index/index_disk.hpp"
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <stdexcept>
namespace alliance {

template <typename att_t, typename vec_t>
auto ComputeEdgeLocalityStats(AllianceIndexDisk<att_t, vec_t> *idx,
                              const std::vector<tableint> &order, layer_t layer_begin,
                              layer_t layer_end, size_t stride) -> ShuffleStats {
  const size_t n = idx->curvec_num_;
  std::vector<size_t> new_pos_of(n);
  for (size_t p = 0; p < n; ++p)
    new_pos_of[order[p]] = p;

  // Spans are integers in [0,n). An n-bucket histogram gives exact percentiles
  // without storing or sorting one entry per graph edge.
  std::vector<uint64_t> hist(n, 0);
  std::vector<tableint> buf(idx->M_ + 1);
  double sum = 0;
  size_t num_edges = 0;

  for (tableint u = 0; u < static_cast<tableint>(n); ++u) {
    for (layer_t layer = layer_begin; layer <= layer_end; layer += static_cast<layer_t>(stride)) {
      idx->ReadEdges(u, layer, buf.data());
      tableint sz = buf[idx->M_];
      for (tableint j = 0; j < sz; ++j) {
        tableint v = buf[j];
        if (v == u || v >= static_cast<tableint>(n))
          continue;
        const int64_t d = static_cast<int64_t>(new_pos_of[u]) - static_cast<int64_t>(new_pos_of[v]);
        const size_t span = static_cast<size_t>(d < 0 ? -d : d);
        ++hist[span];
        sum += static_cast<double>(span);
        ++num_edges;
      }
    }
  }

  ShuffleStats stats;
  stats.num_edges = num_edges;
  if (num_edges == 0)
    return stats;

  stats.avg_edge_span = sum / static_cast<double>(num_edges);

  // The maximum is the last occupied span. The 90th percentile is the first
  // span whose cumulative count exceeds floor(0.9 * (num_edges - 1)).
  const size_t p90_idx = static_cast<size_t>(0.9 * static_cast<double>(num_edges - 1));
  size_t cum = 0;
  bool p90_set = false;
  for (size_t s = 0; s < n; ++s) {
    if (hist[s] == 0)
      continue;
    if (!p90_set) {
      cum += hist[s];
      if (cum > p90_idx) {
        stats.p90_edge_span = static_cast<double>(s);
        p90_set = true;
      }
    }
    stats.max_edge_span = static_cast<double>(s); // last non-empty bucket wins
  }
  return stats;
}

template auto ComputeEdgeLocalityStats<int, float>(AllianceIndexDisk<int, float> *,
                                                   const std::vector<tableint> &, layer_t, layer_t,
                                                   size_t) -> ShuffleStats;

} // namespace alliance
