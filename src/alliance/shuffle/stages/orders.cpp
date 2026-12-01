#include "shuffle/shuffle.hpp"
#include "index/index_disk.hpp"
#include "shuffle/order/margo.hpp"
#include <numeric>
#include <cstdio>
#include <stdexcept>

namespace alliance {
using namespace shuffle_detail;
template <typename att_t, typename vec_t>
auto ComputeMultiLevelShuffleOrders(AllianceIndexDisk<att_t, vec_t> *idx,
                                    const MultiLevelConfig &config, ShuffleMethod method)
    -> std::vector<LevelShuffleResult> {
  auto levels = GenerateLevelRanges(static_cast<layer_t>(idx->cur_max_layer_), config);
  std::vector<LevelShuffleResult> results;
  results.reserve(levels.size());

  for (size_t li = 0; li < levels.size(); ++li) {
    MargoParams params;
    if (li < config.per_level_params.size()) {
      params = config.per_level_params[li];
    }

    const size_t stride = LayerStride(config.shuffle_o);
    LevelShuffleResult result{};
    result.range = levels[li];
    if (method == ShuffleMethod::AffinityMargo) {
      OrderMargo(*idx, params, stride, result);
    } else
      throw std::invalid_argument("unknown shuffle method");
    if (config.collect_diagnostics) {
      result.stats = ComputeEdgeLocalityStats(idx, result.order, result.range.owner_begin,
                                              result.range.owner_end, stride);
      result.stats_collected = true;
    }
    results.push_back(std::move(result));
  }
  return results;
}

template auto ComputeMultiLevelShuffleOrders<int, float>(AllianceIndexDisk<int, float> *,
                                                         const MultiLevelConfig &, ShuffleMethod)
    -> std::vector<LevelShuffleResult>;

} // namespace alliance
