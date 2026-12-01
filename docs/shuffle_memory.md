# Shuffle memory and I/O

`--shuffle_storage memory` retains the level's directed affinities in memory.
`auto` selects the same route when its conservative upper bound fits. Otherwise
the raw reader gathers each CID group's owned neighbor slices in batches through
libaio, then gathers the residual subgraph. With `external`, this group path
is selected explicitly. Set a positive planning budget with
`--shuffle_memory_mib` for either `auto` or `external`. CID membership and the
two packing passes are the same for all three modes.

If the per-group upper bound exceeds the available budget, the reader counts
actual induced edges. Groups that still exceed the budget use file-backed PMR
storage for adjacency, edge sorting, page frontiers and page lists. Scratch must
be on a disk-backed filesystem. Temporary segments are preallocated and unlinked,
then released when the group finishes. Node maps, the result permutation and
batched input buffers remain in RAM. An infeasible fixed working set fails
before packing. Layout export gathers bounded batches and streams destination pages.

For a hard limit use a cgroup v2 scope with `MemoryMax` and `MemorySwapMax=0`.
The cgroup accounts for charged file cache as well as process memory.
Report the requested budget, peak RSS, cgroup peak and memory events separately.
See the [shuffle implementation](../src/alliance/shuffle/README.md).
