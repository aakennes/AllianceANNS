# Benchmarking

Use [search.sh](../scripts/search.sh) for dataset sweeps, multithreaded search or batch updates to ranked cache pages. Use [benchmark.py](../scripts/benchmark.py) for single-threaded measurements with pinned inputs, an AIO observer and independent result verification.

## Configuration

Copy the [Arxiv2M profile](../scripts/configs/models/arxiv2m/arxiv2m_observer.json) and [runtime binding](../scripts/configs/models/arxiv2m/arxiv2m_runtime.example.json). The profile defines the workload protocol, memory limits, warmup and repetitions. The binding pins the profile, binary and input files by SHA-256 and supplies the EF list and quantization fingerprint for each curve. Replace the example paths and hashes.

For a formal curve with static caching, bind `ml_meta` to a fixed node layout prepared for the curve's workload, cache policy and budget. The [Shuffle guide](usage.md#shuffle) describes `cache_format: "nodes"`. The formal runner does not consume the ranked page files produced by the ordinary Arxiv2M example.

## Run a benchmark

From the repository root, set `PROFILE` and `BINDINGS` to your edited files and `JOB` to a new directory path.

```bash
bench=(python3 scripts/benchmark.py --config "$PROFILE" --bindings "$BINDINGS")
"${bench[@]}" --plan
"${bench[@]}" --validate
"${bench[@]}" --run --job "$JOB"
```

Planning previews the commands. Validation checks the input hashes without issuing queries. After an interruption, use `"${bench[@]}" --resume --job "$JOB"` with the original configuration. It can verify or export saved measurements and start unsent curves. It never repeats a curve already sent for execution.

## Measurement protocol

| Metric | Interpretation |
| --- | --- |
| Recall@k | Compare unique result IDs with ground truth for the same query and range. Check duplicates, range violations and short results. |
| QPS and latency | QPS divides query count by batch time, including the AIO observer. Validation, result writes and replay run outside the timer. Latency percentiles use per-query times. |
| I/O per query | Record expansion and rerank requests separately. For 4 KiB equivalents, divide requested bytes by 4096. One 8 KiB request counts as two equivalents. |
| Memory | Report loading peak, search RSS, cache budgets and the scope of the limit. A cgroup peak includes charged file cache. |

The example validates five repeats per EF, ranks them by QPS and averages every metric over the same middle three. Its P95 is the mean of those three batch P95s. Keep navigation, beams, query order, warmup and cache clearing fixed when comparing layouts.

## Results

In `$JOB/aggregate_export/`, `summary.csv` contains one row per point and `allianceann_raw.csv` records each measured repeat. Use `trim_decisions.json` to identify retained repeats, `verification.json` to check validation and `export_manifest.json` to verify file hashes.
