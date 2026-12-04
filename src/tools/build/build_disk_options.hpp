#pragma once
#include <cstddef>
#include <string>

namespace benchmark {

// CLI defaults intentionally differ from the dataset wrapper presets.
struct DiskBuildOptions {
  size_t m = 32, efc = 256, o = 2, n_limit = 0;
  std::string resident_builder = "left_stream";
  size_t resident_batch = 256;
  size_t wow_thresh = 0;
  std::string basevec, baseatt, space = "l2";
  std::string basevec_format = "fvecs";
  std::string graph_file, meta_file, vec_file;
  bool efc_explicit = false;
  bool rawvec_export = false;
  std::string centroids, cids;                    // search-side RaBitQ (baked into meta)
  std::string cluster_centroids, cluster_cids;    // Vamana partition inputs; independent of search quantization
  int threads = 1;
  bool resume = false;
  double build_mem_gb = 0.0;
  bool build_mem_report = false;
  size_t node_page_bytes = 0;
  std::string checkpoint_meta;
  std::string cluster_builder = "wow";
  std::string cluster_partition = "vamana";
  size_t cluster_K = 0;
  size_t rabitq_bits = 1;   // search-side RaBitQ total bits per dim (1/2/3/4/8)

  bool ParseAndValidate(int argc, char **argv);
  void Print() const;
  const std::string &ClusterCentroids() const {
    return cluster_centroids;
  }
  const std::string &ClusterIds() const {
    return cluster_cids;
  }
};

int RunDiskBuild(const DiskBuildOptions &options);
int ReportDiskBuildMemory(const DiskBuildOptions &options);

}  // namespace benchmark
