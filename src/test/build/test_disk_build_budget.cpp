// Exercise budget decisions without allocating dataset-sized graph/vector arrays.
// The tiny backing index only provides a valid object lifetime. The planner reads
// explicitly configured metadata; CLI tests separately exercise actual builds.
#include "../support/window_fixture.hpp"
#include "index/index_disk.hpp"
#include "disk_build/memory/index_adapter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>

using Index = alliance::AllianceIndexDisk<int, float>;
static_assert(std::is_same_v<Index::Phase15Plan, alliance::disk_build::Phase15Plan>);
static_assert(std::is_same_v<Index::Phase2Plan, alliance::disk_build::Phase2Plan>);
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

static void Require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

static void Configure(Index &index, size_t n, size_t dim, size_t degree, int threads,
                      size_t variant, alliance::WindowAnchor anchor) {
  index.vec_d_ = dim;
  index.M_ = degree;
  index.o_ = variant % 2 ? 4 : 2;
  const size_t depths[] = {0, 3, 5};
  const size_t fixture_base = variant % 2 ? 2048 : 64;
  const auto depth = depths[variant % 3];
  const auto ladder = anchor == alliance::WindowAnchor::kTop
                          ? alliance::test::TopWindows(n, index.o_, depth, degree)
                          : alliance::test::BottomWindows(n, index.o_, depth, fixture_base);
  index.wp_ = ladder.wp;
  index.window_size_ = ladder.window_size;
  index.win_anchor_ = anchor;
  index.node_disk_bytes_ = 4096;
  while (index.node_disk_bytes_ < (index.wp_ + 1) * (degree * 8 + 4) + dim * 4)
    index.node_disk_bytes_ *= 2;
  index.build_config_.left_stream_build_ = true;
  index.build_config_.left_stream_batch_ = variant % 2 ? 1024 : 256;
  index.left_stream_complete_ = false;
  index.left_stream_max_ = 0;
  index.build_config_.merge_build_threads_ = threads;
  index.build_config_.wow_threshold_ = variant % 2 && index.wp_ ? index.window_size_[1] : 0;
  index.build_config_.cluster_balance_ = variant % 3 == 0 ? 1.8f : 1.15f;
  index.measured_base_bytes_ = 0;
  index.measured_prep_residue_bytes_ = 0;
}

// Compare serialized field values independently of struct padding.
static void Dump(std::ostream &out, size_t id, size_t n, const Index &index,
                 const Index::Phase15Plan &p15, const Index::Phase2Plan &p2) {
  out << std::hexfloat << id << ' ' << n << ' ' << index.vec_d_ << ' ' << index.M_ << ' '
      << index.o_ << ' ' << index.wp_ << ' ' << index.build_config_.merge_build_threads_ << ' '
      << index.build_config_.build_mem_gb_ << ' ' << index.node_disk_bytes_ << ' '
      << index.window_size_.front() << ' ' << index.build_config_.left_stream_batch_ << ' '
      << index.build_config_.wow_threshold_ << ' ' << index.build_config_.cluster_balance_ << ' '
      << index.build_config_.cluster_K_ << ' ' << index.cluster_K_file_ << ' '
      << index.measured_base_bytes_ << ' ' << index.measured_prep_residue_bytes_;
  for (size_t window : index.window_size_)
    out << ' ' << window;
  out << " |";
  out << ' ' << p15.base_bytes;
  out << ' ' << p15.avail_bytes;
  out << ' ' << p15.node_bytes;
  out << ' ' << p15.batch_size;
  out << ' ' << p15.derived_threshold;
  out << ' ' << p15.effective_threshold;
  out << ' ' << p15.wow_max;
  out << ' ' << p15.residency_bytes;
  out << ' ' << p15.thread_scratch_bytes;
  out << ' ' << p15.min_budget_gb_l1;
  out << ' ' << p15.user_over_budget;
  out << ' ' << p15.base_over_budget;
  out << ' ' << p2.base_bytes;
  out << ' ' << p2.avail_bytes;
  out << ' ' << p2.base_over_budget;
  out << ' ' << p2.rec_bytes;
  out << ' ' << p2.vec_bytes;
  out << ' ' << p2.np;
  out << ' ' << p2.cluster_layers;
  out << ' ' << p2.threads;
  out << ' ' << p2.thread_scratch_bytes;
  out << ' ' << p2.state_bytes;
  out << ' ' << p2.cap_slots;
  out << ' ' << p2.prep_bytes;
  out << ' ' << p2.pass_a_bytes;
  out << ' ' << p2.pass_b_bytes;
  for (size_t value : p2.table_K)
    out << ' ' << value;
  for (size_t value : p2.table_residency)
    out << ' ' << value;
  out << ' ' << p2.fixed_bytes;
  out << ' ' << p2.derived_K;
  out << ' ' << p2.requested_K;
  out << ' ' << p2.k_from_file;
  out << ' ' << p2.effective_K;
  out << ' ' << p2.residency_bytes;
  out << ' ' << p2.user_over_budget;
  out << ' ' << p2.spill_bytes;
  out << '\n';
}

static void CheckBoundaries(Index &index) {
  const size_t n = 8192;
  Configure(index, n, 128, 16, 1, 4, alliance::WindowAnchor::kBottom);
  index.wp_ = 3;
  index.window_size_ = {64, 128, 256, 512};
  index.build_config_.wow_threshold_ = 128;
  index.build_config_.build_mem_gb_ = 0;
  auto unlimited = index.PlanPhase15(n);
  Require(unlimited.derived_threshold == SIZE_MAX && unlimited.wow_max == 1,
          "unlimited explicit resident threshold");
  // Independent exact-byte LeftStream boundary: retain 2H plus batch, with
  // L0 totals beside records and separate per-batch/per-worker scratch.
  const size_t cap = 2 * size_t(64) + unlimited.batch_size;
  const size_t workers = size_t(index.build_config_.merge_build_threads_);
  const size_t fixed =
      workers * n * sizeof(alliance::vl_type) + n +
      unlimited.batch_size * (index.M_ * sizeof(alliance::dist_id_pair) + sizeof(uint32_t)) +
      workers * (64 * sizeof(alliance::dist_id_pair) +
                 64 * std::max(index.efc_, index.M_) + 128 * index.M_ + 4096) +
      65536;
  const size_t sides = cap * sizeof(uint32_t);
  const size_t exact = unlimited.base_bytes + fixed + cap * unlimited.node_bytes + sides;
  Require(unlimited.batch_size == index.build_config_.left_stream_batch_,
          "configured LeftStream batch");
  Require(unlimited.residency_bytes == cap * unlimited.node_bytes, "LeftStream 2H+batch capacity");
  Require(unlimited.thread_scratch_bytes == fixed + sides,
          "include L0 totals and bounded extent I/O");
  index.build_config_.build_mem_gb_ = exact / kGiB;
  Require(!index.PlanPhase15(n).user_over_budget, "exact LeftStream memory boundary must fit");
  index.build_config_.build_mem_gb_ = (exact - 1) / kGiB;
  Require(index.PlanPhase15(n).user_over_budget, "one byte below LeftStream boundary must fail");
  // Odd widths use floor(window/2); no floating-point capacity rounding.
  index.window_size_[1] = 129;
  index.build_config_.wow_threshold_ = 129;
  index.build_config_.build_mem_gb_ = exact / kGiB;
  Require(!index.PlanPhase15(n).user_over_budget, "odd width has the same half-window");
  index.window_size_[1] = 128;
  index.build_config_.wow_threshold_ = 128;
  const size_t all = unlimited.base_bytes + fixed + n * (unlimited.node_bytes + sizeof(uint32_t));
  index.build_config_.wow_threshold_ = SIZE_MAX;
  index.build_config_.build_mem_gb_ = all / kGiB;
  Require(!index.PlanPhase15(n).user_over_budget && index.PlanPhase15(n).wow_max == 3,
          "full n-record residency admits oversized explicit thresholds");
  index.build_config_.wow_threshold_ = 128;
  index.build_config_.build_mem_gb_ = unlimited.base_bytes / kGiB;
  Require(index.PlanPhase15(n).base_over_budget, "base boundary must be inclusive");
  index.build_config_.build_mem_gb_ = (unlimited.base_bytes + 1) / kGiB;
  Require(!index.PlanPhase15(n).base_over_budget, "one byte above base");
  index.build_config_.build_mem_gb_ = (unlimited.base_bytes + fixed) / kGiB;
  auto no_records = index.PlanPhase15(n);
  Require(!no_records.base_over_budget && no_records.avail_bytes == 0 &&
              no_records.derived_threshold == 0,
          "fixed scratch boundary leaves no record capacity");

  index.build_config_.build_mem_gb_ = 0;
  index.left_stream_complete_ = true;
  index.left_stream_max_ = 2;
  Require(index.PlanPhase15(n).wow_max == 2,
          "completed resident boundary must not follow changed tuning");
  index.left_stream_max_ = 0;
  auto locked_bottom = index.PlanPhase15(n);
  Require(locked_bottom.wow_max == 0 &&
              locked_bottom.residency_bytes ==
                  std::min(n, size_t(64) + unlimited.batch_size) * unlimited.node_bytes,
          "completed L0 remains a real resident layer");
  index.left_stream_max_ = index.wp_ + 1;
  bool rejected = false;
  try {
    (void)index.PlanPhase15(n);
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  Require(rejected, "out-of-ladder completed resident boundary must be rejected");
  index.left_stream_complete_ = false;
  index.left_stream_max_ = 0;

  index.build_config_.build_mem_gb_ = 0;
  index.build_config_.cluster_K_ = 7;
  index.cluster_K_file_ = 11;
  auto file = index.PlanPhase2(n);
  Require(file.k_from_file && file.requested_K == 11 && file.effective_K == 11,
          "external cluster K must override user K");
  index.cluster_K_file_ = 0;
  auto user = index.PlanPhase2(n);
  Require(!user.k_from_file && user.effective_K == 7, "explicit user K");
  index.measured_base_bytes_ = 64ull << 20;
  Require(index.PlanPhase2(n).base_bytes == index.measured_base_bytes_,
          "measured base overrides estimate");
  index.measured_base_bytes_ = 0;
  index.measured_prep_residue_bytes_ = 8ull << 20;
  auto residue = index.PlanPhase2(n);
  Require(residue.pass_a_bytes == user.pass_a_bytes + (8ull << 20) &&
              residue.pass_b_bytes == user.pass_b_bytes + (8ull << 20) &&
              residue.prep_bytes == user.prep_bytes + (8ull << 20),
          "Vamana input distribution and graph passes must inherit prep residue");
  index.measured_prep_residue_bytes_ = 0;
  index.build_config_.build_mem_gb_ = 0;
  index.build_config_.cluster_K_ = 0;
  Require(index.PlanPhase2(n).effective_K == 0,
          "unlimited fallback is deferred to the build stage");
}

static size_t Run(Index &index, std::ostream *dump) {
  CheckBoundaries(index);
  size_t id = 0;
  bool saw_base = false, saw_scratch_exhausted = false, saw_resident_over = false,
       saw_derived = false;
  bool saw_pinned_over = false, saw_fixed = false, saw_curve = false;
  for (size_t n : {size_t(1024), size_t(1000000), size_t(2000000)})
    for (size_t dim : {size_t(128), size_t(768), size_t(1536), size_t(2304), size_t(3200)})
      for (size_t degree : {size_t(8), size_t(32)})
        for (int threads : {1, 16, 32})
          for (auto anchor : {alliance::WindowAnchor::kBottom, alliance::WindowAnchor::kTop})
            for (size_t variant = 0; variant < 5; ++variant)
              for (int measured = 0; measured < 2; ++measured)
                for (int budget = 0; budget < 4; ++budget) {
                  Configure(index, n, dim, degree, threads, variant, anchor);
                  index.build_config_.cluster_K_ = variant == 1 || variant == 2 ? 7 : 0;
                  index.cluster_K_file_ = variant == 2 ? 11 : variant == 3 ? 64 : 0;
                  index.measured_base_bytes_ =
                      measured ? index.EstimateBaseBuildBytes(n) + (32ull << 20) : 0;
                  index.measured_prep_residue_bytes_ = measured ? (8ull << 20) : 0;
                  const size_t budgets[] = {0, index.EstimateBaseBuildBytes(n), 64ull << 20,
                                            1ull << 30};
                  index.build_config_.build_mem_gb_ = budgets[budget] / kGiB;
                  const auto p15 = index.PlanPhase15(n);
                  const auto p2 = index.PlanPhase2(n);
                  if (p2.effective_K >= 2 && p2.effective_K <= n) {
                    const auto selected =
                        alliance::disk_build::MemoryPlanner<int, float>::FromIndex(index)
                            .PlanPartition(n, p2.effective_K, index.build_config_.cluster_balance_);
                    Require(selected.base_bytes == p2.base_bytes &&
                                selected.cap_slots == p2.cap_slots &&
                                selected.prep_bytes == p2.prep_bytes &&
                                selected.pass_a_bytes == p2.pass_a_bytes &&
                                selected.pass_b_bytes == p2.pass_b_bytes &&
                                selected.residency_bytes == p2.residency_bytes,
                            "accepted partition model must match the reporting model");
                  }
                  Require(p2.base_bytes == (measured ? index.measured_base_bytes_
                                                     : index.EstimateBaseBuildBytes(n)),
                          "planner changed its base source");
                  Require(p2.residency_bytes ==
                              std::max({p2.prep_bytes, p2.pass_a_bytes, p2.pass_b_bytes}),
                          "phase residency must use peak overlap, not sum");
                  Require(p2.effective_K == (p2.requested_K ? p2.requested_K : p2.derived_K),
                          "K precedence");
                  Require(p2.k_from_file == (index.cluster_K_file_ != 0), "external K provenance");
                  if (p2.derived_K) {
                    const size_t user_k = index.build_config_.cluster_K_,
                                 file_k = index.cluster_K_file_;
                    index.cluster_K_file_ = 0;
                    index.build_config_.cluster_K_ = p2.derived_K;
                    Require(index.PlanPhase2(n).residency_bytes <= p2.avail_bytes,
                            "derived K must fit");
                    if (p2.derived_K > 2) {
                      index.build_config_.cluster_K_ = p2.derived_K - 1;
                      Require(index.PlanPhase2(n).residency_bytes > p2.avail_bytes,
                              "derived K must be smallest feasible K");
                    }
                    index.build_config_.cluster_K_ = user_k;
                    index.cluster_K_file_ = file_k;
                  }
                  saw_base |= p15.base_over_budget || p2.base_over_budget;
                  saw_scratch_exhausted |= index.build_config_.build_mem_gb_ > 0 &&
                                           !p15.base_over_budget && p15.avail_bytes == 0;
                  saw_resident_over |= p15.user_over_budget;
                  saw_derived |= p2.derived_K > 0;
                  saw_pinned_over |= p2.user_over_budget && p2.requested_K > 0;
                  saw_fixed |= index.build_config_.build_mem_gb_ > 0 && !p2.base_over_budget &&
                               p2.avail_bytes <= p2.fixed_bytes;
                  saw_curve |= index.build_config_.build_mem_gb_ > 0 && !p2.base_over_budget &&
                               p2.avail_bytes > p2.fixed_bytes && p2.derived_K == 0;
                  if (dump)
                    Dump(*dump, id, n, index, p15, p2);
                  // Exercise diagnostics with fixed measured floors, independent of this
                  // process's changing RSS. Only the field dump is a compatibility contract.
                  if (dump && id % 127 == 0) {
                    std::fprintf(stderr, "BUDGET_REPORT_CASE %zu\n", id);
                    index.ReportBuildMemoryBudget(n);
                  }
                  ++id;
                }
  Require(saw_base && saw_scratch_exhausted && saw_resident_over && saw_derived &&
              saw_pinned_over && saw_fixed && saw_curve,
          "grid must reach each budget failure/selection branch");
  return id;
}

static void CheckWindows() {
  using alliance::BuildWindowLadder;
  auto check = [](size_t n, std::vector<size_t> expected) {
    const auto ladder = BuildWindowLadder(n, 4, 32);
    Require(ladder.anchor == alliance::WindowAnchor::kTop, "top anchor");
    Require(ladder.wp + 1 == expected.size() && ladder.window_size == expected, "rank windows");
  };
  check(1, {1});
  check(4096, {4096});
  check(4097, {1025, 4097});
  check(16384, {4096, 16384});
  check(16385, {1025, 4100, 16385});
  check(2138591, {2089, 8356, 33424, 133696, 534784, 2138591});
  check(10000000, {2442, 9768, 39072, 156288, 625152, 2500608, 10000000});
  const auto large = BuildWindowLadder(100000000, 4, 48);
  Require(large.wp == 8 && large.window_size.front() == 1526 &&
              large.window_size.back() == 100000000,
          "100M geometry");
  for (auto args : {std::pair<size_t, size_t>{0, 4}, {4097, 1}, {4097, 0}}) {
    try {
      BuildWindowLadder(args.first, args.second, 32);
    } catch (const std::invalid_argument &) {
      continue;
    }
    throw std::runtime_error("invalid geometry accepted");
  }
}

int main(int argc, char **argv) {
  try {
    CheckWindows();
    const char *env = std::getenv("TEST_TMPDIR");
    std::string pattern = std::string(env ? env : "/tmp") + "/alliance_budget_XXXXXX";
    Require(::mkdtemp(pattern.data()) != nullptr, "temporary directory");
    struct Cleanup {
      std::string path;
      ~Cleanup() {
        std::filesystem::remove_all(path);
      }
    } cleanup{pattern};
    Index index(4, 128, 8, 24, "l2", pattern + "/graph", 2);
    std::ofstream dump;
    if (argc == 3 && std::string(argv[1]) == "--dump") {
      dump.open(argv[2]);
      Require(dump.is_open(), "open dump");
    } else
      Require(argc == 1, "usage: test_disk_build_budget [--dump FILE]");
    size_t cases = Run(index, dump.is_open() ? &dump : nullptr);
    std::cout << "PASS: " << cases << " build budget configurations and boundary decisions\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
