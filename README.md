# AllianceANN

AllianceANN answers vector nearest-neighbor queries with an attribute range predicate.
It builds a layered graph on disk with LeftStream, Vamana partitioning and ClusterWoW.
The affinityMARGO shuffle groups neighbor records into SSD pages. Graph search uses RAM navigation for
entry selection, RaBitQ codes for candidate scoring and full-precision vectors for
final reranking. See the [paper appendix](docs/appendix.pdf) for additional details.

## Build the tools

On Linux, install CMake 3.20+, a C++20 compiler, OpenMP, BLAS, libaio, Git and
Python 3. The disk-backed shuffle allocator also needs Boost.Interprocess headers. The dataset scripts use `taskset`, `/usr/bin/time` and a user systemd
manager with memory-controller delegation. Input verification also uses NumPy.

```sh
cmake -S . -B build -DBUILD_TESTING=OFF
cmake --build build -j 6
```

Executables are written to `build/bin/`. CMake fetches the pinned RaBitQ dependency. For an existing checkout at that revision, set `-DALLIANCE_RABITQ_SOURCE_DIR=/path/to/checkout`.
To compile the test targets, enable `BUILD_TESTING`. See the [test guide](src/test/README.md).

## Quick start: build, shuffle and search

Run the commands from the repository root in Bash. The Arxiv2M example needs base
vectors and attributes, quantization assets, and Origin query vectors, ranges and
Top-10 ground truth. Use a host-specific configuration directory containing
`defaults.json` and an `arxiv2m/` subdirectory. If your checkout includes
`scripts/configs/models/`, you can initialize it from those templates.

```sh
CFG="$HOME/alliance-runs/arxiv-config"
RUN="$HOME/alliance-runs/arxiv-origin-01"
if [ ! -e "$CFG" ] && [ -d scripts/configs/models/arxiv2m ]; then
  mkdir -p "$CFG"
  cp -R scripts/configs/models/arxiv2m scripts/configs/models/defaults.json "$CFG/"
fi
sha256sum build/bin/alliance_{build,shuffle,search}_disk
```

In your configuration files, fill in input paths, the quantization fingerprint and
the host's CPU and memory settings. In `defaults.json`, set each stage's `binary`
and `sha256` to the executable and digest from your build. The command above prints the hashes for this check. Point `verifier_binary`,
`collect_binary` and `cache_binary` to the corresponding helpers in `build/bin/`.
The [dataset workflow](docs/workflows/dataset_workflow.md) describes the configuration files.

| Stage | Entry point | Output |
| --- | --- | --- |
| Build | `scripts/build.sh` | Disk graph, metadata and `index.json` |
| Shuffle | `scripts/shuffle.sh` | Multi-level layout, workload cache and `index.json` |
| Search | `scripts/search.sh` | Per-run logs and an EF summary |
| Formal benchmark | `scripts/benchmark.py` | Measurements under a pinned profile and runtime bindings |

```sh
args=(arxiv2m --config-dir "$CFG/arxiv2m" --defaults "$CFG/defaults.json")
bash scripts/build.sh "${args[@]}" --out-dir "$RUN/build" --dry-run
bash scripts/build.sh "${args[@]}" --out-dir "$RUN/build"
bash scripts/shuffle.sh "${args[@]}" --index-dir "$RUN/build" \
  --workload origin --out-dir "$RUN/shuffle"
```

Each stage writes to a new output directory. Before searching, supply the matching
quantization checkpoint and a RAM navigation graph for the selected index. Bind
`navigation_file` in the shuffle manifest or put `navigation.bin` beside the
raw graph file (or the multi-level graph for an ML-only index without a raw graph). Build and shuffle do not generate the navigation graph.

```sh
bash scripts/search.sh "${args[@]}" --index-dir "$RUN/shuffle" --workload origin \
  --k 10 --efs 10,20,30,50,100 --repeats 1 --out-dir "$RUN/search"
```

## Configure a run

| Setting | Where to change it |
| --- | --- |
| Dataset, index paths and process memory cap | `dataset.json` |
| Graph degree, construction width, windows and build memory budget | `build.json` (`m`, `efc`, `wp`, `build_mem_gb`) |
| Page geometry, ordering, shuffle memory and workload cache budget | `shuffle.json` and shared shuffle defaults |
| Entry policy, search beam and rerank beam | `search.json` (`entry_sampling`, `beam_width`, `rerank_beam_width`) |
| Workload vectors, ranges and ground truth | `queries.json` |
| Search widths and repetitions | `efs.json` and the search protocol, or override with `--efs` and `--repeats` |

Use `--dry-run` on a stage to check its configured paths and preview the command.
For a formal benchmark, supply a profile and runtime bindings to
`scripts/benchmark.py`. Use `--plan` to inspect the commands, `--validate` to check
the bound assets and `--run --job DIR` to collect measurements. The profile defines
the timing and aggregation protocol. See the [formal benchmark guide](docs/formal_benchmark.md).

[Build stages](src/alliance/disk_build/README.md) | [Shuffle stages](src/alliance/shuffle/README.md) | [Search implementation](docs/workflows/search_structure.md)
