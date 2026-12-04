# Benchmarking

Use `scripts/search.sh` for an ordinary dataset sweep and `scripts/benchmark.py` for a reproducible measurement with pinned inputs, a runtime binding and independent result verification.

## Run a formal profile

All datasets use the same schema-v3 AllianceANN profile and runtime binding. Start with the [example configuration](../scripts/configs/models/README.md). Set the dataset name, input formats and geometry in the profile, then pin its SHA-256 in the binding.

Supply a local profile and runtime binding containing the binary and input identities, workload, index, quantization source, memory and cache settings, EF grid and repetition policy. Use a new job directory. The planner accepts AllianceANN profiles only. Archived schema-v2 command manifests cannot be used as new profiles.

```bash
python3 scripts/benchmark.py --config "$PROFILE" --bindings "$BINDINGS" --plan
python3 scripts/benchmark.py --config "$PROFILE" --bindings "$BINDINGS" --validate
python3 scripts/benchmark.py --config "$PROFILE" --bindings "$BINDINGS" --run --job "$JOB"
```

The native formal runner is single-threaded. Its batch timer includes the accepted-AIO observer. Result validation, raw-result writes and independent replay occur outside the timed batch. Preserve the profile, hashes, raw evidence and verified summary together.

## Compare results

| Measurement | What to record |
| --- | --- |
| Recall@k | Compare unique returned IDs against GT for the same queries, range predicates, metric and k. Check range violations, duplicates and short results. |
| QPS and latency | Batch QPS is query count divided by elapsed batch time. Report thread count, repetitions and aggregation. Derive latency percentiles from query times. |
| I/O per query | Report expansion and rerank requests separately alongside their sum. A 4 KiB equivalent is requested bytes divided by 4096. With 4 KiB neighbor and 8 KiB vector pages, one vector request contributes two equivalents. |
| Memory | Report search RSS, loading peak, static and dynamic cache budgets and the scope of any hard limit. A cgroup peak includes charged file cache. |

Hold navigation, beams, workload order, cache clearing and warmup policy fixed for a layout comparison. Ordinary repeated sweeps aggregate metrics by median. For a formal profile that ranks repeats by QPS, aggregate all paired metrics over the same retained repeats. With one run per point, report the individual value.

For a deterministic shuffle comparison, hash all three outputs: the shuffled graph, its layout sidecar and the index metadata. Matching hashes establish layout equivalence for those inputs. Use the same search binary and EF grid on both layouts to compare measured performance.

[Dataset configuration](usage.md) · [Benchmark entry points](repository-layout.md)
