#include "disk_build/cluster_wow/graph.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

static void Check(bool b, const char *text) {
  if (!b)
    throw std::runtime_error(text);
}
int main() {
  using namespace alliance::disk_build;
  // Staged vectors must produce the same seeds and graph as serial insertion.
  // Distance callbacks require the complete vector set.
  for(bool ip : {false,true}) {
    std::vector<uint32_t> ranks(137);std::iota(ranks.begin(),ranks.end(),0);
    bool ready=false;size_t calls=0;
    auto distance=[&](uint32_t a,uint32_t b){
      Check(ready,"staging read a vector before loading finished");++calls;
      return ip ? -float((a%13+1)*(b%13+1)) : float(1+std::abs(int(a)-int(b)));
    };
    ClusterWowGraph<decltype(distance)> immediate(ranks.data(),ranks.size(),8,{20,50,1000},distance,
        1.2f,false,{8,5,5});
    ClusterWowGraph<decltype(distance)> staged(ranks.data(),ranks.size(),8,{20,50,1000},distance,
        1.2f,false,{8,5,5});
    for(uint32_t u=0;u<ranks.size();++u)
      staged.StageSeed(u,{uint32_t((u+1)%137),uint32_t((u+7)%137),uint32_t((u+50)%137)});
    Check(calls==0,"staging invoked distance");ready=true;
    for(uint32_t u=0;u<ranks.size();++u) {
      immediate.Seed(u,{uint32_t((u+1)%137),uint32_t((u+7)%137),uint32_t((u+50)%137)});
      staged.FinishStagedSeed(u);
    }
    auto compare=[&] {
      for(uint32_t u=0;u<ranks.size();++u)for(size_t l=0;l<3;++l) {
        const auto a=immediate.Edges(u,l),b=staged.Edges(u,l);
        Check(a.size()==b.size(),"staged seed degree mismatch");
        for(size_t i=0;i<a.size();++i)
          Check(a[i].id_==b[i].id_ && a[i].dist_==b[i].dist_,"staged seed edge mismatch");
      }
    };
    compare();immediate.Build(32,1,1);staged.Build(32,1,1);compare();
  }
  // Vamana mode caps each target layer below storage capacity, including after
  // reverse insertion. The immutable seed layer may retain the full capacity.
  for (int threads : {1,4}) {
    std::vector<uint32_t> ranks(64);std::iota(ranks.begin(),ranks.end(),0);
    auto distance=[](uint32_t a,uint32_t b){return float(1+std::abs(int(a)-int(b)));};
    ClusterWowGraph<decltype(distance)> g(ranks.data(),ranks.size(),8,{100,200,400},distance,
        1.2f,false,{8,5,5});
    for(uint32_t u=0;u<ranks.size();++u)g.Seed(u,{});
    g.Build(32,1,threads);
    for(uint32_t u=0;u<ranks.size();++u)for(size_t l=1;l<3;++l)
      Check(g.Edges(u,l).size()<=5,"Vamana reverse updates exceeded per-cluster cap");
  }
  // Gaps distinguish global-rank windows from local slot windows. Identical
  // vectors exercise tie ordering; sparse intervals and the singleton are
  // valid.
  for (size_t n : {size_t(1), size_t(137)})
    for (int threads : {1, 4})
      for (bool full_carry : {false, true})
      for (bool ip : {false, true}) {
        std::vector<uint32_t> ranks(n);
        std::vector<float> data(n * 8);
        std::mt19937 gen(42);
        std::normal_distribution<float> normal;
        for (size_t u = 0; u < n; ++u) {
          ranks[u] = uint32_t(u * 7);
          for (size_t d = 0; d < 8; ++d)
            data[u * 8 + d] = normal(gen);
        }
        if (n > 2)
          std::copy(data.begin(), data.begin() + 8, data.begin() + 8);
        auto dist = [&](uint32_t u, uint32_t v) {
          float sum = 0;
          for (size_t d = 0; d < 8; ++d) {
            float a = data[u * 8 + d], b = data[v * 8 + d];
            sum += ip ? -a * b : (a - b) * (a - b);
          }
          return sum;
        };
        ClusterWowGraph<decltype(dist)> g(ranks.data(), n, 8, {8, 35, 10000},
                                          dist,1.2f,full_carry);
        for (size_t u = 0; u < n; ++u)
          g.Seed(u, {});
        g.Build(32, 2, threads);
        for (size_t u = 0; u < n; ++u)
          for (size_t l = 1; l <= 2; ++l) {
            auto edges = g.Edges(u, l);
            Check(edges.size() <= 8, "degree cap");
            std::set<uint32_t> seen;
            for (auto e : edges) {
              Check(e.id_ < n && e.id_ != u, "id/self");
              Check(seen.insert(e.id_).second, "duplicate");
              Check(g.Allowed(u, e.id_, l), "global rank window");
              Check(std::abs(e.dist_ - dist(u, e.id_)) < 1e-4,
                    "exact distance");
            }
            if (n > 1)
              Check(!edges.empty(), "lost all neighbors");
          }
      }
  // At M >= population the search and publication must retain every candidate;
  // neither bootstrap nor reverse insertion may silently lose a legal node.
  std::vector<uint32_t> r(12);
  for (size_t i = 0; i < r.size(); ++i)
    r[i] = i * 10;
  auto d = [](uint32_t a, uint32_t b) { return a == b ? 0.f : 1.f; };
  ClusterWowGraph<decltype(d)> exact(r.data(), r.size(), 16, {1000, 1000}, d);
  for (size_t u = 0; u < r.size(); ++u) {
    std::vector<uint32_t> ids;
    for (size_t v = 0; v < r.size(); ++v)
      if (u != v)
        ids.push_back(v);
    exact.Seed(u, ids);
  }
  exact.Build(32, 1, 1);
  Check(exact.Edges(0, 1).size() == r.size() - 1,
        "small candidate set lost neighbors");
  std::cout << "cluster WoW global windows, L2/IP, singleton, ties and "
               "parallel updates passed\n";
}
