# SSD shuffle

`alliance_shuffle_disk` reads a completed raw graph and its metadata. It packs
each physical neighbor level with affinityMARGO. Edge votes come from that
level's owned logical layers. Each distinct neighbor receives the square of
the number of layers in which it occurs. Overlap replicas are exported in full.

The packer uses frozen original-label CIDs from `--cids FILE` (one scalar
ivecs record per label) or from quantized index metadata. The default
`--nlist 256` is independent of memory. Within each CID, greedy pages grow
from weighted edge seeds. Leftover nodes from all CIDs share one final packing
pass. Vectors are stored compactly in top-level order. The search layout keeps
the existing v2/v3 header, mapping and record formats.

* `stages/orders.cpp` selects the owned layers; `order/margo.cpp` reads the
  affinities and selects the working storage for each group.
* `order/margo_pack.cpp` applies the same deterministic greedy policy in both
  storage modes. `--shuffle_threads` controls the parallel in-memory input scan.
* `format/write.cpp` gathers raw records in bounded batches, preserving page
  boundaries including trailing empty slots. `stages/verify.cpp` reads back
  every stored neighbor list, attribute, vector and mapping before publication.

With `--shuffle_storage memory` the level's affinities stay resident. With
`external`, the reader streams the CID members and then the global residual
from the raw graph. Over-budget groups allocate their working graph and page
frontiers in disk-backed scratch. `auto` selects between these routes using
`--shuffle_memory_mib`; the packer never changes cluster count to fit memory.
Set a cgroup memory cap and swap policy separately when a hard limit is required.
Use a new output directory. Scratch is scoped to the export transaction.
