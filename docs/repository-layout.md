# Repository layout

For commands and configuration, see the [dataset guide](usage.md) and [benchmark protocol](benchmark.md).

## Directory structure

| Directory | Responsibility |
| --- | --- |
| `include/` | C++ interfaces and shared types grouped by function |
| `src/alliance/disk_build/` | Graph construction, partitioning, memory budgets and checkpoints |
| `src/alliance/shuffle/` | affinityMARGO ordering, SSD layout export and verification |
| `src/alliance/layout/` | Layout loading, static cache preparation and page updates |
| `src/alliance/search/` | Entry selection, traversal and exact reranking |
| `src/alliance/quantization/` | RaBitQ encoding and scoring support |
| `src/alliance/io/`, `src/alliance/storage/` | Disk resource management, metadata and index persistence |
| `src/tools/` | Native command-line entry points |
| `scripts/`, `scripts/benchlib/` | Dataset drivers and formal benchmark orchestration |
| `src/test/`, `scripts/tests/` | Native, integration and workflow tests |

## Main entry points

| Task | Driver | Native entry |
| --- | --- | --- |
| Build | [build.sh](../scripts/build.sh) | [alliance_build_disk](../src/tools/build/build_disk.cpp) |
| Shuffle | [shuffle.sh](../scripts/shuffle.sh) | [alliance_shuffle_disk](../src/tools/layout/shuffle_disk.cpp) |
| Search | [search.sh](../scripts/search.sh) | [alliance_search_disk](../src/tools/search/search_disk.cpp) |
| Benchmark | [benchmark.py](../scripts/benchmark.py) | [alliance_benchmark](../src/tools/benchmark/benchmark.cpp) |

Standalone preparation tools generate the [navigation graph](../src/tools/layout/prepare_navigation.cpp), [RaBitQ checkpoint](../src/tools/dataset/prepare_quantization.cpp) and [static cache files](../src/tools/layout/prepare_static_cache.cpp).

## Algorithm implementations

- **Build.** Follow the [stage sequence](../src/alliance/disk_build/stages/execute.cpp) into [LeftStream](../src/alliance/disk_build/left_stream/executor.cpp), [Vamana partitioning](../src/alliance/disk_build/partition/vamana.cpp) and [ClusterWoW](../src/alliance/disk_build/cluster_wow/build.cpp).
- **Shuffle.** Start at the [shuffle runner](../src/tools/layout/shuffle/runner.cpp), then follow [affinityMARGO ordering](../src/alliance/shuffle/order/margo.cpp) and [layout export](../src/alliance/shuffle/stages/export.cpp).
- **Search.** The [batch runner](../src/tools/search/search_disk_runner.cpp) coordinates queries and [shared cache page updates](../src/alliance/layout/adaptive_pages.cpp). See [graph traversal](../src/alliance/search/multilevel_traversal.cpp) and [exact reranking](../src/alliance/search/multilevel_rerank.cpp) for the query path.
