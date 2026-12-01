// Real I/O contracts for rank mapping, page layout and bounded gather staging.
#include "index/index_disk.hpp"
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unistd.h>

using Index = alliance::AllianceIndexDisk<int, float>;
namespace fs = std::filesystem;
static thread_local bool track_stage = false;
static thread_local size_t stage_allocations = 0;
static thread_local void *stage_address = nullptr;
static thread_local size_t stage_request_bytes = 1024 * 1024;
extern "C" void *__real_aligned_alloc(size_t, size_t);
extern "C" void *__wrap_aligned_alloc(size_t alignment, size_t size) {
  void *p = __real_aligned_alloc(alignment, size);
  if (track_stage && alignment == 4096 && size == stage_request_bytes && p) {
    ++stage_allocations;
    stage_address = p;
  }
  return p;
}
static void Require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
struct Scratch {
  fs::path path;
  Scratch() {
    const char *base = std::getenv("TEST_TMPDIR");
    std::string name =
        ((base ? fs::path(base) : fs::current_path()) / "build-input-XXXXXX").string();
    std::vector<char> buffer(name.begin(), name.end());
    buffer.push_back(0);
    Require(mkdtemp(buffer.data()) != nullptr, "mkdtemp failed");
    path = buffer.data();
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};
static std::vector<char> Read(const fs::path &path) {
  std::ifstream f(path, std::ios::binary);
  Require(bool(f), "open fixture failed");
  return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}
static uint64_t Digest(const std::vector<char> &bytes) {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : bytes) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}
static void WriteFvecs(const fs::path &path, const std::vector<float> &base, size_t n, int d) {
  std::ofstream f(path, std::ios::binary);
  for (size_t i = 0; i < n; ++i) {
    f.write(reinterpret_cast<const char *>(&d), sizeof(d));
    f.write(reinterpret_cast<const char *>(base.data() + i * d), d * sizeof(float));
  }
  Require(bool(f), "write fixture failed");
}
template <class F> static void Throws(F operation, const char *message) {
  try {
    operation();
  } catch (const std::runtime_error &e) {
    if (std::string(e.what()).find(message) == std::string::npos)
      throw std::runtime_error(std::string("expected error containing ") + message +
                               ", got: " + e.what());
    return;
  }
  throw std::runtime_error("expected error was not raised");
}
static void GatherCheck(const Index &index, const std::vector<float> &base,
                        const std::vector<uint32_t> &ranks, const std::vector<uint32_t> *perm,
                        bool by_slot) {
  alliance::IOHandler io(64);
  io.Open(index.build_vec_file_path_);
  std::vector<float> out(ranks.size() * index.vec_d_, -1);
  index.GatherVecsByRank(io, ranks.data(), perm ? perm->data() : nullptr, ranks.size(), out.data(),
                         by_slot);
  for (size_t k = 0; k < ranks.size(); ++k) {
    size_t slot = perm ? (*perm)[k] : k;
    size_t id = index.sorted_ids_[ranks[slot]];
    Require(std::memcmp(out.data() + (by_slot ? slot : k) * index.vec_d_,
                        base.data() + id * index.vec_d_, index.vec_d_ * sizeof(float)) == 0,
            "gather output mapping mismatch");
  }
}
static void RunCase(const fs::path &dir, size_t n, size_t d, std::ostream &dump) {
  std::vector<float> base(n * d);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j)
      base[i * d + j] = float(i * 2048 + j) * 0.125f;
  std::vector<int> attrs(n);
  for (size_t i = 0; i < n; ++i)
    attrs[i] = int((n - i) * 7 % 31); // repeated, unsorted attributes
  std::vector<alliance::tableint> expected_ids(n);
  std::iota(expected_ids.begin(), expected_ids.end(), 0);
  std::sort(expected_ids.begin(), expected_ids.end(), [&](auto a, auto b) {
    return std::make_pair(attrs[a], a) < std::make_pair(attrs[b], b);
  });
  fs::path input = dir / "base.fvecs";
  WriteFvecs(input, base, n, int(d));
  Index ram(n, d, 8, 24, "l2", (dir / "ram.graph").string(), 2, 0, false);
  Index stream(n, d, 8, 24, "l2", (dir / "stream.graph").string(), 2, 0, false);
  // Exactly 257 ranks/window: multiple input passes including a short last pass.
  stream.build_config_.build_mem_gb_ =
      double(2 * 257 * d * sizeof(float)) / (1024.0 * 1024.0 * 1024.0);
  ram.PopulateElements(base.data(), attrs.data(), n);
  stream.PopulateElements(input.string(), attrs.data(), n);
  const size_t page_bytes = Index::BuildVectorPageBytes(d * sizeof(float));
  const size_t per_page = page_bytes / (d * sizeof(float));
  std::vector<char> expected(((n + per_page - 1) / per_page) * page_bytes, 0);
  for (size_t rank = 0; rank < n; ++rank)
    std::memcpy(expected.data() + (rank / per_page) * page_bytes +
                    (rank % per_page) * d * sizeof(float),
                base.data() + expected_ids[rank] * d, d * sizeof(float));
  for (Index *index : {&ram, &stream}) {
    Require(index->sorted_ids_ == expected_ids, "attribute/label rank mapping mismatch");
    Require(index->curvec_num_ == n && index->vecs_per_page_ == per_page,
            "input geometry mismatch");
    std::vector<float> vector(d);
    std::vector<alliance::tableint> edges(9);
    for (size_t id = 0; id < n; ++id) {
      Require(index->labels_[id] == id && index->atts_[id] == attrs[id], "input identity mismatch");
      Require(expected_ids[index->position_by_id_[id]] == id, "inverse rank mapping mismatch");
      index->ReadVec(id, vector.data());
      Require(std::memcmp(vector.data(), base.data() + id * d, d * sizeof(float)) == 0,
              "node vector mismatch");
      index->ReadEdges(id, 0, edges.data());
      Require(std::all_of(edges.begin(), edges.end(), [](auto x) { return x == 0; }),
              "initial edges not zero");
    }
    Require(Read(index->build_vec_file_path_) == expected, "build page bytes/padding mismatch");
    index->WriteBuildVecFileFromGraph(n);
    Require(Read(index->build_vec_file_path_) == expected, "graph-source writer differs");
  }
  std::vector<uint32_t> ascending(n), scattered(n), perm(n);
  std::iota(ascending.begin(), ascending.end(), 0);
  for (size_t k = 0; k < n; ++k)
    scattered[k] = (k * 131) % n;
  std::iota(perm.begin(), perm.end(), 0);
  std::sort(perm.begin(), perm.end(), [&](auto a, auto b) { return scattered[a] < scattered[b]; });
  std::vector<uint32_t> duplicates{0, 0, uint32_t(n - 1), 0, uint32_t(n - 1), uint32_t(n - 1), 1};
  const size_t expected_allocations =
      stage_allocations + ((!stage_address || stage_request_bytes != 256 * page_bytes) ? 1 : 0);
  stage_request_bytes = 256 * page_bytes;
  track_stage = true;
  for (Index *index : {&ram, &stream}) {
    GatherCheck(*index, base, ascending, nullptr, true);  // >256 contiguous pages for two cases
    GatherCheck(*index, base, scattered, nullptr, false); // >64 extents
    GatherCheck(*index, base, scattered, &perm, true);
    GatherCheck(*index, base, scattered, &perm, false);
    GatherCheck(*index, base, duplicates, nullptr, true);
  }
  Require(stage_allocations == expected_allocations,
          "main-thread staging must be reused across calls/indices");
  track_stage = false;
  std::atomic<int> ready{0};
  std::vector<std::thread> workers;
  std::vector<void *> addresses(4);
  std::vector<std::exception_ptr> errors(4);
  for (size_t t = 0; t < 4; ++t)
    workers.emplace_back([&, t] {
      stage_request_bytes = 256 * page_bytes;
      track_stage = true;
      try {
        GatherCheck(ram, base, scattered, &perm, true);
        addresses[t] = stage_address;
      } catch (...) {
        errors[t] = std::current_exception();
      }
      ++ready;
      while (ready.load() != 4)
        std::this_thread::yield();
      try {
        if (!errors[t]) {
          GatherCheck(stream, base, ascending, nullptr, false);
          Require(stage_allocations == 1, "worker staging not reused across indices");
        }
      } catch (...) {
        errors[t] = std::current_exception();
      }
    });
  for (auto &worker : workers)
    worker.join();
  for (auto error : errors)
    if (error)
      std::rethrow_exception(error);
  for (size_t a = 0; a < 4; ++a)
    for (size_t b = a + 1; b < 4; ++b)
      Require(addresses[a] != addresses[b], "workers share staging");
  alliance::IOHandler unopened(64);
  ram.GatherVecsByRank(unopened, nullptr, nullptr, 0, nullptr); // no fd or data needed
  // Real EOF, not a fake completed request; the first extent spans the truncated file.
  fs::resize_file(ram.build_vec_file_path_, 4096);
  Throws([&] { GatherCheck(ram, base, ascending, nullptr, false); }, "GatherVecsByRank: read of");
  // Existing TLS bytes from successful calls must not hide a short read.
  ram.WriteBuildVecFile(base.data(), n);
  GatherCheck(ram, base, duplicates, nullptr, true);
  WriteFvecs(dir / "short.fvecs", base, n - 1, int(d));
  Index bad(n, d, 8, 24, "l2", (dir / "bad.graph").string(), 2, 0, false);
  Throws([&] { bad.PopulateElements((dir / "short.fvecs").string(), attrs.data(), n); },
         "premature EOF");
  dump << n << ' ' << d << ' ' << expected.size() << ' ' << Digest(expected)
       << " mapping writers padding gather threads tls eof PASS\n";
}
int main(int argc, char **argv) {
  try {
    Scratch scratch;
    std::ofstream file;
    if (argc == 3 && std::string(argv[1]) == "--dump")
      file.open(argv[2]);
    else
      Require(argc == 1, "usage: test_disk_build_input [--dump path]");
    if (argc == 3)
      Require(bool(file), "cannot open dump");
    std::ostream &dump = argc == 3 ? file : std::cout;
    for (auto shape : {std::make_pair(2201ul, 128ul), std::make_pair(79ul, 130ul),
                       std::make_pair(267ul, 768ul), std::make_pair(83ul, 1536ul)}) {
      fs::path dir = scratch.path / std::to_string(shape.second);
      fs::create_directory(dir);
      RunCase(dir, shape.first, shape.second, dump);
    }
    std::cout << "PASS: input/vector storage contracts\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
