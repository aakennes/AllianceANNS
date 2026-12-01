#include "support/disk_build_test_peer.hpp"
#include "disk_build/partition/membership.hpp"
#include "disk_build/memory/index_adapter.hpp"
#include "build/build_disk_config.hpp"
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <unistd.h>

using Index = alliance::AllianceIndexDisk<int, float>;
using State = alliance::disk_build::BuildState<int, float>;
using Session = alliance::disk_build::BuildSession<int, float>;
namespace fs = std::filesystem;

static void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Scratch {
  fs::path path;
  Scratch() {
    const char* root = std::getenv("TEST_TMPDIR");
    auto name = ((root ? fs::path(root) : fs::current_path()) / "build-session-XXXXXX").string();
    std::vector<char> buf(name.begin(), name.end()); buf.push_back(0);
    Require(mkdtemp(buf.data()) != nullptr, "mkdtemp failed"); path = buf.data();
  }
  ~Scratch() { std::error_code error; fs::remove_all(path, error); }
};

static void SessionOwnership(const fs::path& dir) {
  static_assert(!std::is_copy_constructible<State>::value, "state has one owner");
  static_assert(!std::is_copy_constructible<Session>::value, "session has one owner");
  Index index(32, 8, 4, 16, "l2", (dir/"graph.bin").string(), 2, 0, false);
  Require(!alliance::DiskBuildTestPeer::HasWorkspace(index), "index construction allocated a build workspace");
  Require(!index.ClusterScratch(),
          "read-only build diagnostics allocated state");
  Require(!alliance::DiskBuildTestPeer::HasWorkspace(index), "diagnostics must not allocate state");

  const auto vector_path = dir/"graph.bin.buildvecs";
  { std::ofstream out(vector_path, std::ios::binary); out << "resume-vector-fixture"; }
  const auto bytes = fs::file_size(vector_path);
  try {
    Session session(index.BuildWorkspace());
    index.BuildWorkspace().cluster = std::make_unique<Index::DiskClusterBuildState>();
    index.ClusterScratch()->cluster_ranks_.resize(8192, 17);
    throw std::runtime_error("injected stage failure");
  } catch (const std::runtime_error& error) {
    Require(std::string(error.what()) == "injected stage failure", "unexpected session failure");
  }
  Require(!index.ClusterScratch(),
          "session failure retained scratch");
  Require(fs::file_size(vector_path) == bytes, "session cleanup changed resume artifact");

  // A reused workspace is cleared on entry as well as on early return.
  index.BuildWorkspace().cluster = std::make_unique<Index::DiskClusterBuildState>();
  auto early_return = [&] {
    Session session(index.BuildWorkspace());
    Require(!index.ClusterScratch(), "session retained stale entry scratch");
    index.BuildWorkspace().cluster = std::make_unique<Index::DiskClusterBuildState>();
    index.ClusterScratch()->cluster_ranks_.resize(128, 7);
  };
  early_return();
  Require(!index.ClusterScratch(), "early return leaked resources");
  Require(fs::file_size(vector_path) == bytes, "retry removed resume artifact");
}

static void SharedConfiguration(const fs::path& dir) {
  benchmark::DiskBuildOptions options;
  options.resident_builder = "left_stream";
  options.resident_batch = 37;
  options.threads = 3;
  options.wow_efc = 96;
  options.build_mem_gb = 1.25;
  options.cluster_K = 7;
  options.cluster_wow_efc = 128;
  auto config = benchmark::ResolveBuildConfig(options);
  Require(config.left_stream_build_ && config.left_stream_batch_ == 37,
          "fresh resident policy changed");

  Index index(32, 8, 4, 16, "l2", (dir/"configured.bin").string(), 2, 0, false);
  index.build_config_ = config;
  index.left_stream_complete_ = true; index.left_stream_max_ = 2;
  auto plan = alliance::disk_build::MemoryPlanner<int, float>::FromIndex(index);
  Require(plan.left_stream_locked_max_ == 2 && plan.left_stream_batch_ == 37,
          "planner lost persisted progress");
  Require(plan.build_mem_gb_ == config.build_mem_gb_ && plan.cluster_K_ == 7 &&
          plan.merge_build_threads_ == 3 && plan.cluster_wow_efc_ == 128,
          "planner policy differs from executable policy");

  options.resume = true;
  options.resident_batch = 999;
  auto resume = benchmark::ResolveBuildConfig(options, &config);
  Require(resume.left_stream_build_ && resume.left_stream_batch_ == 37,
          "resume changed resident checkpoint geometry");
  auto legacy_config = config;
  legacy_config.left_stream_build_ = false;
  bool mismatch = false;
  try { (void)benchmark::ResolveBuildConfig(options, &legacy_config); }
  catch (const std::runtime_error& error) {
    mismatch = std::string(error.what()).find("non-LeftStream checkpoint") != std::string::npos;
  }
  Require(mismatch, "resume accepted a retired resident checkpoint");
  Require(!legacy_config.left_stream_build_, "resume relabeled legacy checkpoint as LeftStream");
}

int main() {
  try {
    Scratch scratch;
    SessionOwnership(scratch.path);
    SharedConfiguration(scratch.path);
    std::cout << "PASS: build session ownership, resume artifacts and shared policy\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n'; return 1;
  }
}
