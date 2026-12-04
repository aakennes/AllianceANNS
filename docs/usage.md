# Running AllianceANN on a dataset

Follow the [build instructions](../README.md#build), then run the commands below in the same Bash session from the repository root. This example uses Arxiv2M Origin, inner product (`ip`) and Top-10 search. The [quick start](../README.md#run-a-small-example) generates a small synthetic dataset if you want to try the binaries first.

## Input Data

Set `data` to the directory containing the prepared inputs. The filenames match the [Arxiv2M templates](../scripts/configs/models/README.md).

```bash
data="$HOME/data/arxiv2m/inputs"
bin="$PWD/build/bin"
```

| File | Binary format | Contents |
| --- | --- | --- |
| `base.fvecs` | fvecs | One 384-dimensional base vector per row |
| `base.attribute.ibin` | Headerless int32 | One attribute per base vector |
| `query.fvecs` | fvecs | Query vectors with the same dimension as the base |
| `origin.ranges.ibin` | Headerless int32 pairs | Inclusive lower and upper attribute bounds for each query |
| `origin.k10.gt.ivecs` | ivecs | Exact Top-10 base IDs satisfying each query range |

Use little-endian values. Each fvecs or ivecs row starts with an int32 element count followed by that many float32 values or int32 IDs, respectively. Attribute and range files contain only their values. The build tool also accepts an FP32 binary matrix with a two-int32 header (row count, dimension) when `build.json` sets `parameters.basevec_format` to `bin`. The preparation commands below use fvecs.

Base IDs are zero-based row numbers. Keep base vectors and attributes in the same order. Building requires only these two files. Prepare the query files for evaluation. Check that query, range and ground-truth counts match and that row *j* in all three files refers to the same query.

### Prepare ranges and ground truth

Use the original attributes and query ranges for Origin. For synthetic workloads, `scripts/prepare/gen_att.py` assigns a seeded permutation of integer ranks and `scripts/prepare/gen_range.cc` generates mixed or fixed-width intervals. On nonuniform attributes, measure selectivity by counting matching rows.

If you need ground truth, check the query and range counts before running the exact search. The generator processes the shorter input when their counts differ. Recompute ground truth when changing the vectors, attributes, metric or ranges.

```bash
"$bin/alliance_gengt" --basevec "$data/base.fvecs" \
    --att_file "$data/base.attribute.ibin" --queryvec "$data/query.fvecs" \
    --query_rng "$data/origin.ranges.ibin" --space ip --k 10 \
    --gt_file "$data/origin.k10.gt.ivecs"
```

## Configuration

Copy the templates into a fresh run directory. Edit the copies using absolute paths on your machine. For a new dataset, match the name passed to the stage scripts to the `dataset` field in `dataset.json`.

```bash
out="$HOME/alliance-runs/arxiv-origin"
cfg="$out/config"
mkdir -p "$cfg"
cp scripts/defaults.json "$cfg/defaults.json"
cp -R scripts/configs/models/arxiv2m "$cfg/"
args=(arxiv2m --config-dir "$cfg/arxiv2m" --defaults "$cfg/defaults.json")
sha256sum "$bin"/alliance_{build,shuffle,search}_disk
```

| File | What to set |
| --- | --- |
| `defaults.json` | Set `paths.result_root` to a fresh results directory for this run. Set the other output roots, the three stage executable paths and their printed SHA-256 digests. Set `build.verifier_binary`, `shuffle.collect_binary` and `shuffle.cache_binary` to the matching tools in `build/bin`. |
| `arxiv2m/dataset.json` | Set the dataset name, index run root and process memory limit in bytes. The `index` paths support runs against existing artifacts. |
| `arxiv2m/build.json` | Set `parameters.basevec` and `parameters.baseatt`. Check the metric, build budget and node page size. |
| `arxiv2m/shuffle.json` | Set the [SSD layout, packing budget and static cache size](#shuffle). The driver takes center IDs from `search.json` unless shuffle supplies its own `cids`. |
| `arxiv2m/queries.json` | Set `defaults.query_vec`, `workloads.origin.query_rng` and `workloads.origin.gt["10"]`. Each workload needs matching ranges and ground truth. |
| `arxiv2m/search.json` | Set `parameters.rabitq_centroids` and `parameters.rabitq_cids` to the generated files in the RaBitQ step below. Bind the checkpoint and its fingerprint after export. |
| `arxiv2m/efs.json` | Set the EF sequence for each workload and k. |

Stage settings override shared defaults. With `--index-dir`, the driver reads the previous stage's `index.json` for index paths and uses the shuffled manifest's layout and cache paths for search. Explicit `--efs` and `--repeats` override the configured sweep. The shared defaults use 16 search threads. For a single-thread run, set `protocol.threads` to `1` in the dataset's `search.json`.

Keep the RaBitQ shared library available when moving binaries. The observer and runtime binding templates are for [formal benchmarking](benchmark.md).

## Building

The build reads the base vectors and one attribute per row. Query ranges, ground truth and RaBitQ files can be prepared later.

Set the following fields under `parameters` in `build.json` to override the shared defaults. The values shown are for the Arxiv2M example.

| Field | Example | Meaning |
| --- | --- | --- |
| `space` | `ip` | Distance metric. Use the same `ip` or `l2` setting throughout the run. |
| `m` | 32 | Maximum number of neighbors per node per layer. |
| `o` | 4 | Growth factor between rank windows. The builder derives the layers from the base count and covers the full dataset at the top. |
| `efc` | 256 | Candidate width shared by LeftStream and ClusterWoW. |
| `threads` | 32 | Build worker count. |
| `build_mem_gb` | 1 | Planning budget in GiB for resident layers and partitioning. Set `memory_max_bytes` separately in `dataset.json` for the process limit. |
| `node_page_bytes` | 4096 | Bytes per raw node page. Use zero to select a page that fits the vector and all layer records. |

Preview the command and then build in a fresh directory.

```bash
bash scripts/build.sh "${args[@]}" --out-dir "$out/build" --dry-run
bash scripts/build.sh "${args[@]}" --out-dir "$out/build"
```

Check `status.json` for `"state": "completed"` and inspect `build_alliance.log` for the actual rank windows. LeftStream builds the layers that fit the resident budget. When upper layers remain, Vamana partitions the vectors and ClusterWoW builds those layers. A resumed build keeps the windows stored in its checkpoint.

Keep `graph.bin`, `meta.bin` and `index.json` together for shuffle. With the supplied `finalize_on_success` setting, the driver verifies the graph, closes the resume window and releases `graph.bin.buildvecs`. To retain that file for recovery, set `build.finalize_on_success` to `false` in the run's `defaults.json` before building. Keep `checkpoint.bin` with the matching graph and build vectors for native resume.

## Prepare RaBitQ centers

Choose the number of centers when training the quantizer. The example uses 256 centers and 3 bits per dimension. These settings are independent. The loader reads the center count from the file. Choose at most 256 centers because each center ID occupies one byte. Vamana uses separate partition memberships during graph construction.

Reuse matching files or run the Faiss helper, which loads the full base matrix into memory.

```bash
centers=256
centroids="$data/centroids${centers}.fvecs"
cids="$data/cids${centers}.ivecs"
python3 scripts/prepare/train_centroids.py "$data/base.fvecs" "$centers" "$centroids" "$cids" ip
```

Set `parameters.rabitq_centroids` and `parameters.rabitq_cids` in `search.json` to the resulting absolute paths. The first file holds one vector per center. Row *i* of the second file holds a single zero-based center ID for base row *i*. Prepare these files before shuffle because the example reuses the assignments for page packing. If you change the assignments, regenerate the layouts and quantization checkpoint that depend on them.

## Shuffle

Shuffle places the existing graph on SSD. It preserves logical node IDs and edges. The dataset driver runs three commands in order.

1. Pack neighbor lists with affinityMARGO and export the full-precision vectors in a separate region. Verify the layout completion record.
2. Read the selected workload's ranges and count where graph queries enter the index. Prefiltered queries contribute no landings.
3. Rank neighbor pages within each group and write the page files and search manifest.

### Layout and cache settings

Override individual fields in `shuffle.json`. The example inherits the layout from `defaults.json` and the memory limit from `dataset.json`.

```json
{
  "parameters": {
    "space": "ip",
    "level_k": 2,
    "level_m": 2,
    "block_size": 4096,
    "shuffle_threads": 32
  },
  "cache_format": "pages",
  "static_budget_bytes": 268435456
}
```

| Field under `parameters` | Meaning |
| --- | --- |
| `space` | Match the build and search metric. |
| `level_k` | Number of consecutive layers assigned to each SSD group, starting at the top. The final group takes the remaining layers. |
| `level_m` | Number of additional lower layers copied into each group's records. Zero disables overlap. More overlap can save reads but increases record size. |
| `block_size` | Neighbor page size in bytes. Each page must fit at least one node's lists for the group, including overlap. |
| `vector_block_size` | Vector page size in bytes. Omit it to use `block_size`. Both sizes must be powers of two from 512 bytes to 1 MiB and support direct I/O on the target device. For 1,536-dimensional FP32 vectors, use 8192 with 4096-byte neighbor pages. |
| `shuffle_threads` | Packing workers, from 1 to 256. Reduce this count if worker buffers consume too much memory. |

For Arxiv2M, the example packs six layers into three groups. Group 1 owns L5–L4 and copies L3–L2. Group 2 owns L3–L2 and copies L1–L0. Group 3 owns L1–L0. Only owned layers contribute to the group's ordering. RAM navigation requires every layer. Leave `shuffle_o` at its native default of 2.

When both center paths are configured in `search.json`, the driver reuses the assignments and infers `nlist` from the number of centroid rows unless you override the partition settings. This includes centers with no assigned vectors. To pack with a separate partition, set both `parameters.cids` (one int32 ID per ivecs row in base order) and `parameters.nlist` (1–256). Use IDs in `[0, nlist)`. For a single group of vectors, set `nlist` to 1 and omit `cids`. The memory budget does not change the partition count.

Set `static_budget_bytes` at the top level of `shuffle.json`. The example limits resident page data and its lookup arrays to 256 MiB. The offline exporter sums incoming edges to all nodes on each page, counting only the group's owned layers. It sorts by descending weight, breaking ties by physical page number. Each group can supply up to the full budget, so three groups can require up to 768 MiB of extra disk space plus maps.

Use `cache_format: "pages"` for ranked pages. The driver also accepts `"nodes"` (the default when omitted) to produce a fixed, workload-specific node layout. Keep that layout with its original workload. Omit `page_cache` in `search.json` for node layouts.

### Memory and temporary space

`memory_max_bytes` limits the stage's systemd scope, including charged file cache. `parameters.shuffle_memory_mib` guides packing and export. The driver derives this budget by rounding the limit down to whole MiB. With the Arxiv2M template the budget is 1024 MiB. Set it explicitly to plan for less memory. On cgroup v2, the tool caps a requested budget at the smallest visible memory limit. Check the requested and effective byte counts in `shuffle.log`.

| `parameters.shuffle_storage` | Ordering behavior |
| --- | --- |
| `auto` | With a budget, the driver defaults to this mode. Each group uses memory if the estimate fits and switches to external processing otherwise. |
| `memory` | Keep the ordering work in memory. A supplied budget can reject a group that does not fit. |
| `external` | Process partitions separately and spill oversized working sets to temporary files. |

Both `auto` and `external` require a positive budget. Even external processing needs room for the resident index state. Export can buffer a region or write it in buckets according to available memory. Leave space on the output filesystem for temporary files and the final layout.

For an uncapped shuffle scope, set `memory_max_bytes` to `null` in `shuffle.json` and supply a positive `cache_memory_max_bytes` for histogram and cache preparation. Without a planning budget the driver defaults to `memory`. When calling `alliance_shuffle_disk` directly, the default is always `memory`. Pass both `--shuffle_storage auto` and `--shuffle_memory_mib 1024` to request automatic selection.

### Run and verify

Use a fresh output directory. Check the resolved paths and budget in the preview. The native tool selects the actual packing path during execution.

```bash
bash scripts/shuffle.sh "${args[@]}" --index-dir "$out/build" --workload origin \
    --out-dir "$out/shuffle" --dry-run
bash scripts/shuffle.sh "${args[@]}" --index-dir "$out/build" --workload origin \
    --out-dir "$out/shuffle"
```

Check `status.json` for `"state": "completed"`. Inspect `shuffle.log` for the packing mode and `shuffle.metrics.json` for memory measurements.

| Output in `$out/shuffle` | Use |
| --- | --- |
| `ml_graph.bin`, `ml_graph.bin.layout`, `ml_meta.bin` | Packed data, page map and metadata. Keep them together. |
| `ml_graph.bin.completion.json` | Native export record checked before cache preparation. |
| `landing.bin`, `landing.json` | Workload histogram and summary. |
| `pages/` | Ranked page prefixes, original block IDs, checksums and the completion manifest. The manifest binds these files to the local graph. |
| `index.json` | Layout, cache budget, workload and paths passed to search via `--index-dir`. |

To prepare pages for an existing shuffled graph, use a fresh directory. Regenerate the page files if the source graph is replaced or copied to a different device.

```bash
"$bin/alliance_prepare_static_cache" --space ip \
    --graph_file "$out/build/graph.bin" --meta_file "$out/build/meta.bin" \
    --ml_graph_file "$out/shuffle/ml_graph.bin" --ml_meta_file "$out/shuffle/ml_graph.bin.layout" \
    --out_pages "$out/other-pages" --budgets 268435456
```

This standalone command leaves `index.json` unchanged. For direct search, pass the plain page map to `--ml_meta_file` and set `--static_cache_pages` and `--static_cache_budget_bytes`.

## Prepare search

### Navigation

Use the raw metadata and the exported page map. Supply one representative count per SSD group from top to bottom. Each count must fit the dataset and be an integer multiple of the preceding count. Adjust the list if the number of groups changes. The example uses three groups.

```bash
nav=(--graph_file "$out/build/graph.bin" --meta_file "$out/build/meta.bin"
     --ml_graph_file "$out/shuffle/ml_graph.bin"
     --ml_meta_file "$out/shuffle/ml_graph.bin.layout" --space ip
     --output "$out/build/navigation.bin")
"$bin/alliance_prepare_navigation" "${nav[@]}" \
    --nodes 16384,32768,65536 --degree 16 --efc 256 --threads 16
"$bin/alliance_prepare_navigation" "${nav[@]}" --validate_only
```

With `--index-dir`, search looks for `navigation_file` in the shuffled `index.json`. Relative paths resolve against that directory. If omitted, search looks for `navigation.bin` beside the raw graph, or beside the shuffled graph when only that graph is available. The example uses the raw graph directory. Without `--index-dir`, you can set `parameters.navigation_file` in `search.json`.

### Quantization checkpoint

The checkpoint stores RaBitQ codes, four factors per vector and quantizer metadata. It avoids encoding the base again on each search. Keep the center and assignment files. The loader checks a fingerprint over the codes, factors, transformed centers and assignments. Exact reranking reads full-precision vectors from the shuffled graph.

Generate the checkpoint once for each index, metric, partition and bit width. The tool re-encodes the vectors and verifies the saved bytes with the search loader before publishing the output. Use a fresh filename on a filesystem supporting hard links.

```bash
"$bin/alliance_prepare_quantization" "$out/build/graph.bin" "$out/build/meta.bin" \
    ip 3 "$centroids" "$cids" "$out/quantization.bin"
```

In the dataset's `search.json`, set `quant_checkpoint` to the absolute output path and `fingerprint` to the printed decimal value as a JSON string. Use the index metric and match the export bit width to `search.json` field `parameters.rabitq_bits` (3 in the shared defaults).

## Search

Use a fresh stage directory for logs. The driver writes a separate summary CSV under `paths.result_root` and refuses to overwrite it. When repeating this example, choose a new result root as well as a new run directory.

```bash
bash scripts/search.sh "${args[@]}" --index-dir "$out/shuffle" --workload origin \
    --k 10 --efs 10,20,30,50,100 --repeats 1 --out-dir "$out/search"
```

### Search settings

The dataset driver uses the shuffled pipeline, packed RaBitQ scoring and error-bound reranking with full-precision refinement. Set the following fields in `search.json`. Dataset settings override `defaults.json`.

| Field | Meaning |
| --- | --- |
| `protocol.threads` | Use 1 or 16 search workers. The shared default is 16. |
| `parameters.space` | Use the build metric. |
| `parameters.rabitq_bits` | Match the checkpoint. The example uses 3 bits per dimension. |
| `parameters.entry_sampling` | The default `navigation` uses the prepared RAM graph. |
| `parameters.beam_width` | Concurrent neighbor reads per worker, 8 in the example. |
| `parameters.rerank_beam_width` | Concurrent full-vector reads per worker, 64 in the example. |
| `parameters.top_layer_postfilter` | Allow postfiltering on the top-layer graph route (1) or disable it (0). |
| `parameters.ml_cache_total_bytes` | Dynamic cache budget shared across workers. The default 8 MiB gives each of 16 workers 512 KiB. This is separate from the shared static pages. |

For a single-thread run add `"protocol": {"threads": 1}`. Use `--efs` to supply increasing positive widths, including values below k. Otherwise the driver uses the workload profile in `efs.json`, then the shared Top-10 fallback. Each repeat runs the entire sequence. The example runs each width once.

Search automatically chooses between prefiltering and graph search based on how many records match the query range. If you change the ranges or routing settings, regenerate the landing histogram before using Landing initialization.

### Shared static pages

Set `"page_cache": {"init": "equal", "batch": 512}` at the top level of `search.json`. Initialization and refresh frequency are independent.

- `equal` divides the initial space evenly across groups. The same page files can serve different workloads.
- `landing` uses the workload's offline landing histogram. Supply the matching workload when using `--index-dir`. With no graph landings the initial split is equal.
- `batch` counts completed queries between updates. Use 0 to keep the initial split fixed. Each EF starts with a fresh split and an empty histogram.

At a batch boundary, workers finish their queries before any page moves. The coordinator allocates whole pages from cumulative graph landings, redistributes excess capacity and reads only newly admitted prefixes. Empty and prefiltered queries contribute no landings. The last batch needs no refresh.

The native switches are `--static_cache_init`, `--static_cache_batch` and, for Landing, `--static_cache_landing FILE`. Leave the page options unset when loading a fixed node layout.

### Results

Search logs include validation counts, peak RSS and the resident page and map sizes. Allow room for the index, codes, navigation, worker state and file cache when setting the process limit. The static budget covers the shared page pool and lookup arrays only.

The summary CSV reports Recall, QPS and query reads per EF. QPS includes batch synchronization and cache maintenance. Initial page loading occurs before timing. Individual query latency excludes the refresh between batches. `graph_io` and `rerank_io` count query reads per query. For ranked pages, `cache_reads`, `cache_bytes` and `cache_ms` report maintenance totals over the EF run, separately from query reads. Divide `cache_reads` by the query count before adding it to reads per query. These are logical page reads. Repeated runs report the median of each metric independently.
