# Repository layout

| Directory | Responsibility |
| --- | --- |
| `include/` | Public C++ interfaces grouped by function, including index, build, shuffle, search, storage and I/O |
| `src/alliance/disk_build/` | Disk graph construction, partitioning, build budgets and durable checkpoints |
| `src/alliance/shuffle/` | affinityMARGO ordering, SSD layout export and readback verification |
| `src/alliance/layout/`, `src/alliance/search/` | Layout loading, cache preparation, query traversal and exact reranking |
| `src/alliance/quantization/` | RaBitQ integration and search codes |
| `src/tools/` | Command-line tools for build, layout, search, benchmarking and validation |
| `scripts/` | Dataset drivers, configuration loading, benchmark orchestration and examples |
| `src/test/`, `scripts/tests/` | Native, integration and workflow regression tests |

## Start reading at an executable

| Executable | Source |
| --- | --- |
| `alliance_prepare_quantization` | [Frozen search checkpoint export](../src/tools/dataset/prepare_quantization.cpp) |
| `alliance_build_disk` | [Disk build entry](../src/tools/build/build_disk.cpp) |
| `alliance_shuffle_disk` | [Shuffle entry](../src/tools/layout/shuffle_disk.cpp) |
| `alliance_prepare_navigation` | [Navigation preparation](../src/tools/layout/prepare_navigation.cpp) |
| `alliance_search_disk` | [Search entry](../src/tools/search/search_disk.cpp) |
| `alliance_benchmark` | [Formal benchmark entry](../src/tools/benchmark/benchmark.cpp) |

[Usage](usage.md) · [Benchmark protocol](benchmark.md)
