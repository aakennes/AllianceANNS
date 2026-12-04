# AllianceANN

Range-filtering approximate nearest neighbor search (RFANNS) retrieves the vectors closest to a query among those whose attribute values fall within a specified range. We present AllianceANN, an SSD-based RFANNS system that operates within a given memory budget while maintaining high query throughput.

AllianceANN comprises three key components. First, memory-budgeted graph construction builds hierarchical window graphs subject to a specified memory constraint. Second, an SSD layout exploits the observation that a search typically accesses only a few consecutive layers at each vertex, grouping neighbor lists from consecutive layers into SSD records. Third, range-aware record reordering identifies neighbor connections that recur across ranges within each layer group and uses them to reorganize vertex records on SSD pages, thereby improving I/O locality.

[Paper appendix](docs/appendix.pdf) · [Dataset usage](docs/usage.md) · [Benchmarking](docs/benchmark.md) · [Repository layout](docs/repository-layout.md) · [Apache-2.0 license](LICENSE)

## Requirements

### System

Build on the target x86-64 Linux machine. The default build enables AVX2 and uses native CPU optimizations. It requires a C++20 compiler with OpenMP, CMake 3.20 or later, Git, BLAS, libaio and the Boost.Interprocess headers.

On Debian or Ubuntu, install the build dependencies and example tools with

```bash
sudo apt update
sudo apt install build-essential cmake git libopenblas-dev libaio-dev libboost-dev \
    python3 python3-venv python3-pip time util-linux
```

Run the SSD examples on a filesystem that supports direct I/O. The quick start uses Bash, GNU time, `taskset` and a systemd user manager with the cgroup v2 memory controller delegated. Its build driver requests CPU IDs 1–32.

### Python

The quick start uses NumPy. Training centroids and assigning cluster IDs with `scripts/prepare/train_centroids.py` also requires CPU Faiss. Install both from [requirements.txt](requirements.txt) in a virtual environment.

```bash
git clone https://github.com/aakennes/AllianceANNS.git
cd AllianceANNS
python3 -m venv "$HOME/.venvs/allianceann"
source "$HOME/.venvs/allianceann/bin/activate"
python -m pip install -r requirements.txt
```

## Build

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
python3 scripts/examples/build_shuffle_smoke.py --bin "$bin" --output "$run"
```

Use the 384-dimensional fixture for a single-threaded inner-product search. The example overrides the cutoff at 256 matches to exercise graph search on this small fixture. Prepare its navigation graph once, then search the shuffled layout.

```bash
d="$run/arxiv2m"
index=(--graph_file "$d/graph.bin" --meta_file "$d/meta.bin"
       --ml_graph_file "$d/ml_graph.bin" --ml_meta_file "$d/ml_graph.bin.layout" --space ip)

"$bin/alliance_prepare_navigation" "${index[@]}" --output "$d/navigation.bin" \
    --nodes 192 --degree 8 --efc 32 --threads 1

"$bin/alliance_search_disk" "${index[@]}" --navigation_file "$d/navigation.bin" \
    --entry_sampling navigation --query_vec "$d/query.fvecs" --query_rng "$d/ranges.bin" \
    --gt_file "$d/gt.ivecs" --k 10 --efs_list 10,20,30,50,100 --pipeline 1 \
    --filter_mode auto --prefilter_threshold 256 --threads 1 --beam_width 8 --rerank_beam_width 8 \
    --rabitq_bits 3 --rabitq_centroids "$d/centroids.fvecs" --rabitq_cids "$d/cids.ivecs"
```

After build and shuffle, `$run/completion.json` reports `"status": "passed"`. Search prints Recall@10, QPS and I/O for EF 10, 20, 30, 50 and 100, followed by `search done`. Each EF should report `queries=32`, `duplicate_results=0` and `short_results=0`.

## Run on your own dataset

Start with the [Arxiv2M configuration templates](scripts/configs/models/README.md) and bind your vectors, attributes, query ranges and ground truth. Run `scripts/build.sh` to construct the graph and `scripts/shuffle.sh` to export its SSD layout. Prepare navigation for that layout with `alliance_prepare_navigation`. For the configuration-driven search, export the RaBitQ checkpoint with `alliance_prepare_quantization`, bind its fingerprint, then run `scripts/search.sh`. The [dataset guide](docs/usage.md) lists the inputs and stage commands.

For layout regression tests, run `ctest --test-dir build -L layout --output-on-failure`. For formal measurements with pinned inputs, use `scripts/benchmark.py` and the [benchmark guide](docs/benchmark.md).
