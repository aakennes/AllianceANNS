# Running AllianceANN on a dataset

The [quick start](../README.md) runs without a dataset profile. For a configured Arxiv2M run, invoke the stage scripts from the repository root. They read a shared defaults file and a dataset-specific configuration directory.

The stable stage commands are `scripts/build.sh`, `scripts/shuffle.sh` and `scripts/search.sh`. For formal measurements use `scripts/benchmark.py`. Pass your dataset name and a matching configuration directory. Format converters and range generators live in `scripts/prepare/`; older dataset-specific launchers live in `scripts/legacy/`.

## Prepare the inputs

| Input | Arxiv2M example |
| --- | --- |
| Base and attributes | 384-dimensional FP32 vectors in fvecs format, one signed int32 attribute per base row. Preserve original row order. |
| Search workload | Query fvecs, inclusive low/high int32 pairs and matching Top-10 GT ivecs. Keep the same query order across the three files. |
| Quantization | Centroids, a CID for each original base row, and the matching checkpoint when using checkpoint-based search. Use the same distance metric throughout. |
| Navigation | Generate the navigation artifact for this index and owner-group geometry. Bind it in the manifest or place it beside the selected graph as `navigation.bin`. |

For existing fvecs inputs, train centers and write one cluster ID per base row with Faiss and NumPy:

```bash
python3 scripts/prepare/train_centroids.py base.fvecs 128 centroids.fvecs cids.ivecs l2
```

Use the same metric as the index. This helper reads the base vectors into memory.

## Configure the stages

Point `--defaults` at a host-local copy of the shared settings. Bind each stage's `binary` and `sha256` to your build. From the repository root, `sha256sum build/bin/alliance_{build,shuffle,search}_disk` prints the three hashes. Also set the paths for verification, landing collection and cache preparation.

| File in the dataset configuration | Settings |
| --- | --- |
| `dataset.json` | Dataset name, index paths, output roots, process memory limit |
| `build.json` | Base/attribute paths and format, metric, degree `m`, construction width `efc`, windows `wp`, build budget |
| `shuffle.json` | Cluster IDs, level geometry, page sizes, packing budget and workload cache budget |
| `queries.json` | Query vectors, ranges, layout and GT for each workload and k |
| `search.json` | Quantization and navigation assets, threads, search and rerank beams, cache policy |
| `efs.json` | Search widths for each workload and k |

Stage settings override shared stage defaults. `--index-dir` selects the artifacts recorded in that directory's `index.json`.

Copy the Arxiv2M templates once per run, then bind the paths to this host:

```bash
cfg="$HOME/alliance-runs/config"
mkdir -p "$cfg"
cp scripts/defaults.json "$cfg/defaults.json"
cp -R scripts/configs/models/arxiv2m "$cfg/"
```

Set the output directories, executable paths and actual executable SHA-256 digests in the copied defaults. Bind the dataset files and graph-specific assets in the [Arxiv2M templates](../scripts/configs/models/README.md). Keep the build's RaBitQ shared library available to its executables when deploying them on another host. The [synthetic example](../README.md#run-a-small-example) generates its own inputs.

```bash
out="$HOME/alliance-runs/arxiv-origin"
args=(arxiv2m --config-dir "$cfg/arxiv2m" --defaults "$cfg/defaults.json")

bash scripts/build.sh "${args[@]}" --out-dir "$out/build"
bash scripts/shuffle.sh "${args[@]}" --index-dir "$out/build" --workload origin --out-dir "$out/shuffle"
# Prepare navigation with alliance_prepare_navigation. Set navigation_file in the
# shuffle index.json to its absolute path before running search.
```

For checkpoint-based search, generate the checkpoint once from the completed raw graph and its matching metadata, before running search. The tool re-encodes the vectors and verifies the saved bytes with the search loader before publishing the output. Use a fresh filename on a filesystem supporting hard links.

```bash
build/bin/alliance_prepare_quantization "$out/build/graph.bin" "$out/build/meta.bin" \
    ip 3 "$centroids" "$cids" "$out/quantization.bin"
```

Set `centroids` and `cids` to the same files configured for search. In the dataset's `search.json`, set `quant_checkpoint` to the absolute output path and `fingerprint` to the printed decimal value as a JSON string. Use the index metric and the same bit width for preparation and search.

Run the configured search:

```bash
bash scripts/search.sh "${args[@]}" --index-dir "$out/shuffle" --workload origin \
    --k 10 --efs 10,20,30,50,100 --repeats 1 --out-dir "$out/search"
```

Each stage takes a fresh output directory. Add `--dry-run` to validate the paths and inspect commands. The ordinary search driver accepts 1 or 16 threads; set the stage and protocol thread counts consistently.

## Storage and reuse

* **Build.** Keep the raw graph, metadata and resume artifacts together until verification succeeds. Close the resume window through `scripts/finalize_build.py` before removing the build-vector file.
* **Shuffle.** affinityMARGO packs each level using its owned layers and frozen cluster IDs. Set `shuffle_storage` to `memory`, `external` or `auto`. The latter two require a positive planning budget in MiB. The dataset driver uses the stage memory limit for automatic planning unless explicitly configured. A cgroup sets the hard process limit. Place spill files on disk-backed storage.
* **Page sizes.** `block_size` controls neighbor pages; `vector_block_size` controls vector pages and defaults to the neighbor page size. Use supported power-of-two sizes that fit each record. For example, a 1,536-dimensional FP32 vector fits in an 8 KiB vector page alongside a layout with 4 KiB neighbor pages.
* **Search.** Keep the graph, page map and metadata from the same completed shuffle. A landing cache is workload-specific. Reuse a navigation or quantization artifact only when it matches the selected index.
