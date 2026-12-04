# Arxiv2M configuration examples

Copy these templates into a run-specific directory and bind the local paths and hashes. See the [repository quick start](../../../README.md).

| File | Fields to fill |
| --- | --- |
| defaults.json | Shared binary paths, binary SHA-256 values and output roots |
| arxiv2m/dataset.json | Existing graph, metadata and shuffled layout paths, plus the default memory cap |
| arxiv2m/build.json | Base vectors and attributes, build memory budget and graph parameters |
| arxiv2m/shuffle.json | Page layout, cache format and resident static budget |
| arxiv2m/search.json | Quantization files, checkpoint fingerprint, beam widths and page cache policy |
| arxiv2m/queries.json | Origin and P4 query vectors, closed ranges and Top-10 ground truth |
| arxiv2m/efs.json | EF sequence for each workload and k |
| arxiv2m/arxiv2m_observer.json | Single-thread formal benchmark protocol |
| arxiv2m/arxiv2m_runtime.example.json | Formal asset paths and digests, EF lists and checkpoint fingerprint |

Replace /absolute/path/to paths and example values before validation. Preview
each ordinary stage with --dry-run. When using --index-dir, shuffle and search
take the compatible index and cache paths from the previous stage's index.json.
Navigation search requires a navigation asset generated for the selected graph
and layout. See [Shuffle](../../../docs/usage.md#shuffle) for the layout fields,
packing budget and output files, and [Navigation](../../../docs/usage.md#navigation)
for the preparation and validation commands.

For formal measurement, set each asset SHA-256 and the actual checkpoint
fingerprint. Recompute profile_sha256 if the observer profile changes. Set
lock_paths to absolute paths shared by benchmark jobs on the same host.
Use --plan to preview the command and --validate to check the assets before
--run. The example EF grid illustrates the JSON format.

Set index_shape.wp and index_shape.max_layer from the bound index metadata.
