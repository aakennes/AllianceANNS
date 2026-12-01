#include "shuffle/order/margo_pack.hpp"
#include <algorithm>
#include <unordered_map>
#include <stdexcept>

namespace alliance::shuffle_detail {
void PackMargoGroup(AffinityRows &rows, const std::vector<tableint> &members, size_t capacity,
                    bool residual, std::vector<tableint> &order, std::vector<size_t> &page_sizes,
                    std::vector<tableint> &leftovers) {
  if (!capacity || rows.size() != members.size())
    throw std::invalid_argument("invalid MARGO group geometry");
  if (members.empty())
    return;
  if (capacity == 1) {
    for (auto u : members) {
      order.push_back(u);
      page_sizes.push_back(1);
    }
    return;
  }
  auto *mem = rows.get_allocator().resource();
  // Merge reciprocal weights first. Append missing reverse edges in source
  // order: insertion order breaks ties in the greedy page frontier.
  {
    AffinityRows incoming(mem);
    incoming.resize(rows.size());
    for (tableint u = 0; u < rows.size(); ++u)
      for (const auto &edge : rows[u])
        incoming[edge.node].push_back({u, edge.weight});
    for (size_t u = 0; u < rows.size(); ++u) {
      const size_t original = rows[u].size();
      for (const auto &edge : incoming[u]) {
        auto end = rows[u].begin() + original;
        auto it = std::find_if(rows[u].begin(), end,
                               [&](const auto &other) { return other.node == edge.node; });
        if (it == end)
          rows[u].push_back(edge);
        else
          it->weight += edge.weight;
      }
    }
  }
  struct Seed {
    tableint from, to;
    uint64_t weight;
  };
  std::pmr::vector<Seed> seeds(mem);
  for (tableint u = 0; u < rows.size(); ++u)
    for (const auto &edge : rows[u])
      if (u < edge.node)
        seeds.push_back({u, edge.node, edge.weight});
  std::sort(seeds.begin(), seeds.end(),
            [](const auto &a, const auto &b) { return a.weight > b.weight; });
  std::pmr::vector<std::pmr::vector<tableint>> pages(mem);
  pages.resize((members.size() - 1) / capacity + 1);
  std::pmr::vector<uint8_t> used(members.size(), 0, mem);
  size_t next_page = 0;
  for (const auto &seed : seeds) {
    if (next_page == pages.size())
      break;
    if (used[seed.from] || used[seed.to])
      continue;
    auto &page = pages[next_page++];
    std::pmr::unordered_map<tableint, uint64_t> scores(mem);
    auto add = [&](tableint u) {
      used[u] = 1;
      page.push_back(u);
      for (const auto &edge : rows[u])
        if (!used[edge.node])
          scores[edge.node] += edge.weight;
    };
    used[seed.to] = 1;
    add(seed.from);
    add(seed.to);
    while (page.size() < capacity && !scores.empty()) {
      auto best = std::max_element(scores.begin(), scores.end(), [](const auto &a, const auto &b) {
        return a.second < b.second;
      });
      const auto u = best->first;
      scores.erase(best);
      add(u);
    }
  }
  if (residual) {
    size_t p = 0;
    for (tableint u = 0; u < members.size(); ++u)
      if (!used[u]) {
        while (pages[p].size() == capacity)
          ++p;
        pages[p].push_back(u);
      }
  }
  for (const auto &page : pages) {
    if (page.size() != capacity && !residual) {
      for (auto u : page)
        used[u] = 0;
      continue;
    }
    if (page.empty())
      throw std::logic_error("empty residual page");
    page_sizes.push_back(page.size());
    for (auto u : page)
      order.push_back(members[u]);
  }
  if (!residual)
    for (size_t i = 0; i < members.size(); ++i)
      if (!used[i])
        leftovers.push_back(members[i]);
}
} // namespace alliance::shuffle_detail
