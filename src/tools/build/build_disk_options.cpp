#include "build/build_disk_options.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <cmath>

namespace benchmark {

bool DiskBuildOptions::ParseAndValidate(int argc, char **argv)
{
  for (int i = 1; i < argc; ++i) {
    const char* option = argv[i];
    auto value = [&]() -> const char* {
      if (i + 1 >= argc || argv[i + 1][0] == '\0' || std::strncmp(argv[i + 1], "--", 2) == 0)
        throw std::runtime_error("missing value for " + std::string(option));
      return argv[++i];
    };
    if (strcmp(argv[i], "--m") == 0) {
      m = std::stoul(value());
    } else if (strcmp(argv[i], "--efc") == 0) {
      efc = std::stoul(value());
    } else if (strcmp(argv[i], "--basevec") == 0) {
      basevec = value();
    } else if (strcmp(argv[i], "--basevec_format") == 0) {
      basevec_format = value();
    } else if (strcmp(argv[i], "--baseatt") == 0) {
      baseatt = value();
    } else if (strcmp(argv[i], "--space") == 0) {
      space = value();
    } else if (strcmp(argv[i], "--threads") == 0) {
      threads = std::stoi(value());
    } else if (strcmp(argv[i], "--graph_file") == 0) {
      graph_file = value();
    } else if (strcmp(argv[i], "--meta_file") == 0) {
      meta_file = value();
    } else if (strcmp(argv[i], "--centroids") == 0) {
      centroids = value();
    } else if (strcmp(argv[i], "--cids") == 0) {
      cids = value();
    } else if (strcmp(argv[i], "--cluster_centroids") == 0) {
      cluster_centroids = value();
    } else if (strcmp(argv[i], "--cluster_cids") == 0) {
      cluster_cids = value();
    } else if (strcmp(argv[i], "--o") == 0) {
      o = std::stoul(value());
    } else if (strcmp(argv[i], "--wp") == 0) {
      wp = std::stoul(value());
      wp_explicit = true;
    } else if (strcmp(argv[i], "--n_limit") == 0) {
      n_limit = std::stoul(value());
    } else if (strcmp(argv[i], "--rabitq_build") == 0 ||
               strcmp(argv[i], "--cluster_sub_K") == 0 ||
               strcmp(argv[i], "--cluster_top_k_exact") == 0 ||
               strcmp(argv[i], "--cluster_np") == 0 ||
               strcmp(argv[i], "--cluster_balance") == 0 ||
               strcmp(argv[i], "--cluster_prep_dump_dir") == 0 ||
               strcmp(argv[i], "--leaf_budget") == 0 ||
               strcmp(argv[i], "--leaf_budget_top") == 0) {
      throw std::runtime_error(std::string(argv[i]) +
          " is retired; only LeftStream + ClusterWoW/Vamana is supported");
    } else if (strcmp(argv[i], "--vec_file") == 0) {
      vec_file = value();
    } else if (strcmp(argv[i], "--rawvec_export") == 0) {
      const std::string mode = value();
      if (mode != "on" && mode != "off")
        throw std::runtime_error("--rawvec_export must be on or off");
      rawvec_export = mode == "on";
    } else if (strcmp(argv[i], "--enum_thresh") == 0) {
      enum_thresh = std::stoul(value());
    } else if (strcmp(argv[i], "--resident_builder") == 0) {
      resident_builder = value();
    } else if (strcmp(argv[i], "--resident_batch") == 0) {
      resident_batch=std::stoul(value());
    } else if (strcmp(argv[i], "--wow_thresh") == 0) {
      wow_thresh = std::stoul(value());
    } else if (strcmp(argv[i], "--wow_efc") == 0) {
      wow_efc = std::stoul(value());
    } else if (strcmp(argv[i], "--wow_passes") == 0) {
      if (std::string(value()) != "1")
        throw std::runtime_error("resident refinement passes are retired; --wow_passes accepts only 1");
    } else if (strcmp(argv[i], "--build_mem_gb") == 0) {
      build_mem_gb = std::stod(value());
    } else if (strcmp(argv[i], "--build_mem_report") == 0) {
      build_mem_report = true;
    } else if (strcmp(argv[i], "--copy_top") == 0 || strcmp(argv[i], "--wow_online_compat") == 0) {
      throw std::runtime_error(std::string(argv[i]) + " is retired; use LeftStream and the cluster upper-layer builder");
    } else if (strcmp(argv[i], "--node_page_bytes") == 0) {
      node_page_bytes = std::stoul(value());
    } else if (strcmp(argv[i], "--cluster_builder") == 0) {
      cluster_builder = value();
    } else if (strcmp(argv[i], "--cluster_partition") == 0) {
      cluster_partition = value();
    } else if (strcmp(argv[i], "--cluster_wow_efc") == 0) {
      cluster_wow_efc = std::stoul(value());
    } else if (strcmp(argv[i], "--cluster_wow_passes") == 0) {
      cluster_wow_passes = std::stoul(value());
    } else if (strcmp(argv[i], "--cluster_K") == 0) {
      cluster_K = std::stoul(value());
    } else if (strcmp(argv[i], "--win_anchor") == 0) {
      win_anchor = value();
    } else if (strcmp(argv[i], "--rabitq_bits") == 0) {
      rabitq_bits = std::stoul(value());
    } else if (strcmp(argv[i], "--checkpoint_meta") == 0) {
      checkpoint_meta = value();
    } else if (strcmp(argv[i], "--resume") == 0) {
      resume = true;
    } else {
      throw std::runtime_error("unknown argument: " + std::string(argv[i]));
    }
  }

  if (basevec_format != "fvecs" && basevec_format != "bin")
    throw std::runtime_error("--basevec_format must be fvecs or bin");
  if (cluster_partition != "vamana")
    throw std::runtime_error("cluster partition is retired or unknown; only vamana is supported");
  if (cluster_builder != "wow")
    throw std::runtime_error("cluster builder is retired or unknown; only wow is supported");
  if (resident_builder != "left_stream")
    throw std::runtime_error("resident builder is retired or unknown; only left_stream is supported");
  if (!resident_batch)
    throw std::runtime_error("left_stream requires resident_batch>0");
  if (m < 2 || cluster_K == 1 || (cluster_centroids.empty() != cluster_cids.empty()))
    throw std::runtime_error("Vamana partition requires M>=2, K=0 or K>=2, and paired external cluster inputs");
  if (cluster_wow_efc < m || cluster_wow_passes == 0)
    throw std::runtime_error("Vamana WoW requires efc>=M and passes>0");
  if (o < 2 || threads <= 0 || !std::isfinite(build_mem_gb) || build_mem_gb < 0)
    throw std::runtime_error("require o >= 2, threads > 0 and finite nonnegative build_mem_gb");

  if ((!resume && basevec.empty()) || graph_file.empty() || meta_file.empty()) {
    std::cerr << "Usage: alliance_build_disk --basevec <path> --baseatt <path>\n"
              << "  --graph_file <path> --meta_file <path>\n"
              << "  [--centroids <path> --cids <path>]   (search-side RaBitQ quantization, baked into meta)\n"
              << "  [--cluster_centroids <path> --cluster_cids <path>]   (optional Vamana partition; exactly two memberships per vector)\n"
              << "  [--vec_file <path>]\n"
              << "  [--rawvec_export on|off]     default on; off stores no raw-vector capability\n"
              << "  [--basevec_format fvecs|bin]  bin: uint32 N,D then row-major float32\n"
              << "  [--m 32] [--efc 256] [--o 2] [--wp 0]\n"
              << "  [--threads 1] [--space l2]\n"
              << "  [--n_limit 0]\n"
              << "  [--enum_thresh 0] [--wow_thresh 0] [--wow_efc 64]\n"
              << "  [--win_anchor bottom]        rank-window ladder anchor: bottom pins L0 at --enum_thresh and lets\n"
              << "                               the top land on o^wp; top pins L_wp at n and derives L0 = ceil(n/o^wp).\n"
              << "                               Without --wp both anchors solve for wp themselves (top: the largest wp\n"
              << "                               whose L0 still clears --enum_thresh). Baked into the graph (meta stores\n"
              << "                               the ladder) -- cannot be switched on --resume.\n"
              << "  [--rabitq_bits 1]            search-side RaBitQ total bits/dim (1/2/3/4/8); higher = better recall, larger codes\n"
              << "  [--resident_builder left_stream] [--resident_batch 256]\n"
              << "  [--build_mem_gb 0]           total build RAM budget in GB (0 = unlimited)\n"
              << "  [--build_mem_report]         read-only budget report; creates no output files\n"
              << "  [--node_page_bytes 0]        power-of-two node bytes, e.g. 8192/16384 (0 = auto)\n"
              << "  [--checkpoint_meta <path>]   write a resumable checkpoint at build phase boundaries\n"
              << "  [--cluster_builder wow]       only ClusterWoW/Vamana is supported; memberships=2\n"
              << "  [--cluster_wow_efc 256] [--cluster_wow_passes 1]\n"
              << "  [--cluster_K 0]              Phase 2 first-level clusters (0 = reverse-solve from budget)\n"
              << "  [--cluster_partition vamana]\n"
              << "  [--resume]                   resume from --checkpoint_meta (needs --graph_file"
              << " pointing at the surviving graph file; --basevec/--baseatt are not read)\n";
    return false;
  }

  if (resume && checkpoint_meta.empty()) {
    std::cerr << "--resume requires --checkpoint_meta <path>\n";
    return false;
  }

  if (vec_file.empty()) {
    vec_file = graph_file + ".rawvecs";
  }

  return true;
}

void DiskBuildOptions::Print() const
{
  std::cout << "basevec_format=" << basevec_format << "\n";
  std::cout << "=== AllianceIndexDisk Build (Pure Disk) ===\n"
            << "  resume: " << resume << "\n"
            << "  basevec: " << basevec << "\n"
            << "  baseatt: " << baseatt << "\n"
            << "  graph_file: " << graph_file << "\n"
            << "  meta_file: " << meta_file << "\n"
            << "  rawvec_export: " << (rawvec_export ? "on" : "off") << "\n"
            << "  checkpoint_meta: " << checkpoint_meta << "\n"
            << "  M=" << m << " efc=" << efc << " o=" << o << " wp=" << wp << "\n"
            << "  threads=" << threads << " space=" << space << "\n"
            << "  n_limit=" << n_limit << "\n"
            << "  build_mem_gb=" << build_mem_gb << " node_page_bytes=" << node_page_bytes
            << (node_page_bytes == 0 ? " (auto)" : "") << "\n"
            << "  win_anchor=" << win_anchor << "\n"
            << "  rabitq_bits=" << rabitq_bits << "\n"
            << "  cluster_partition=" << cluster_partition << "\n"
            << "  cluster_builder=" << cluster_builder << " cluster_wow_efc=" << cluster_wow_efc
            << " cluster_wow_passes=" << cluster_wow_passes << "\n"
            << "  resident_builder=" << resident_builder << " resident_batch=" << resident_batch << "\n";
  if (!centroids.empty()) {
    std::cout << "  centroids (search-side RaBitQ): " << centroids << "\n"
              << "  cids: " << cids << "\n";
  }
  // Optional Vamana partition inputs never fall back to search quantization inputs.
  const std::string cluster_centroids_eff = ClusterCentroids();
  const std::string cluster_cids_eff = ClusterIds();
  if (!cluster_centroids_eff.empty()) {
    std::cout << "  cluster_centroids (Phase 2 only): " << cluster_centroids_eff << "\n"
              << "  cluster_cids: " << cluster_cids_eff << "\n";
  }

}

}  // namespace benchmark
