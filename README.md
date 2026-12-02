# AllianceANN

Range-filtering approximate nearest neighbor search (RFANNS) retrieves the vectors closest to a query among those whose attribute values fall within a specified range. We present AllianceANN, an SSD-based RFANNS system that operates within a given memory budget while maintaining high query throughput.

AllianceANN comprises three key components. First, memory-budgeted graph construction builds hierarchical window graphs subject to a specified memory constraint. Second, an SSD layout exploits the observation that a search typically accesses only a few consecutive layers at each vertex, grouping neighbor lists from consecutive layers into SSD records. Third, range-aware record reordering identifies neighbor connections that recur across ranges within each layer group and uses them to reorganize vertex records on SSD pages, thereby improving I/O locality.

[Paper appendix](docs/appendix.pdf) · [Dataset usage](docs/usage.md) · [Benchmarking](docs/benchmark.md) · [Repository layout](docs/repository-layout.md)

## Build

On Linux, install a C++20 compiler, CMake 3.20 or later, Git, OpenMP, BLAS, libaio and the Boost.Interprocess headers. The example uses Python 3, NumPy, `taskset`, GNU time and a user systemd manager with memory-controller delegation. Its fixture driver uses CPU affinity 1–32. Use a filesystem that supports direct I/O.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j 6
```

CMake fetches the pinned RaBitQ dependency. To use a local checkout of that revision, pass `-DALLIANCE_RABITQ_SOURCE_DIR=/path/to/checkout` at configure time.

## Run a small example

Run from the repository root in Bash. The fixture generator creates vectors, attributes, queries and exact ground truth. It builds and shuffles two 4,096-node graphs and verifies the exported layouts. Choose a fresh output directory.

```bash
bin="$PWD/build/bin"
run="$PWD/runs/quick-start"
python3 scripts/examples/build_shuffle_smoke.py --bin "$bin" --output "$run" --no-raw
```

Use the 384-dimensional fixture for a single-threaded inner-product search. Prepare its navigation graph once, then search the shuffled layout.

```bash
d="$run/arxiv2m"
index=(--graph_file "$d/graph.bin" --meta_file "$d/meta.bin"
       --ml_graph_file "$d/ml_graph.bin" --ml_meta_file "$d/ml_graph.bin.layout" --space ip)

"$bin/alliance_prepare_navigation" "${index[@]}" --output "$d/navigation.bin" \
    --nodes 48,96,192 --degree 8 --efc 32 --threads 1

"$bin/alliance_search_disk" "${index[@]}" --navigation_file "$d/navigation.bin" \
    --entry_sampling navigation --query_vec "$d/query.fvecs" --query_rng "$d/ranges.bin" \
    --gt_file "$d/gt.ivecs" --k 10 --efs_list 10,20,30,50,100 --pipeline 1 \
    --filter_mode graph --threads 1 --beam_width 8 --rerank_beam_width 8 \
    --rabitq_bits 3 --rabitq_centroids "$d/centroids.fvecs" --rabitq_cids "$d/cids.ivecs"
```

The search prints recall, QPS and I/O for each EF. To run the layout regression tests, use `ctest --test-dir build -L layout --output-on-failure`. Some formal benchmark protocol tests require local dataset profiles. See the [benchmark guide](docs/benchmark.md) before comparing throughput or memory across runs.
