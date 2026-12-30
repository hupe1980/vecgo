+++
title = "Configure a vector index"
description = "Choose a dimension and metric when you create the index. Configure optional text indexing, validation, caching and compaction each time you open it."
path = "guides/configuration"
weight = 60

[extra]
nav = "Index settings"
group = "Operate"
+++

## At open

| Option | Behavior |
| --- | --- |
| `Create(dim, metric)` | Supply the shape of a new index. Existing shape must match. |
| `WithSchema(schema)` | Check types of declared metadata keys when present. Declare it again on reopen. |
| `WithLexicalIndex(index, field)` | Use a fresh text index for the named string field. |
| `WithVerification()` | Read and check every segment and payload in the selected version before returning. |
| `ReadOnly()` | Reject inserts, deletes, commit, compaction and vacuum. |
| `WithCacheDir(path)` | Put disposable remote cache subdirectories under this root. |
| `WithMemoryLimit(bytes)` | Limit managed allocations. The default is 1 GiB. Zero disables the limit. |
| `WithFlushConfig(cfg)` | Set the automatic flush threshold in bytes. Zero selects 64 MiB. |
| `WithCompactionThreshold(n)` | Tune the size-tiered compaction policy. |
| `WithDiskANNThreshold(n)` | Minimum compacted L2 rows for a graph. Zero selects 10,000. |
| `WithCompactionConfig(cfg)` | Set a graph threshold and tune `DiskANNOptions`. R limits neighbors, L controls construction breadth and Alpha controls pruning. |
| `WithQuantization(kind)` | Choose an encoding for compaction. SQ8 uses flat segments. PQ, INT4 and SignNorm target L2 graphs. |

Newly flushed segments store full vectors. A quantized segment keeps full vectors for reranking. PQ needs at least as many rows as centroids. Choose at most 256 centroids and a subvector count that divides the dimension. Zero values select defaults. Verify each segment's encoding using `WithStats`. Quantization can change recall, build cost and space usage.

`QuantizationTypeSignNorm` stores coordinate signs and the vector norm. Vectors in the same orthant with equal norms have identical codes. Test recall with your embeddings. Reranking can only recover candidates that reached the pool.

## How much memory does a write need?

Shards allocate vector and graph capacity on demand. A first insert can require more space than later inserts. The managed budget excludes some allocations, including payloads, so allow headroom for process memory. The automatic flush estimate includes payload bytes.

If an insert returns `ErrBackpressure`, commit pending rows before retrying. For an ordered batch, [resume at the first unfinished operation](@/deployment.md#how-do-i-resume-a-partial-write). If even an empty table cannot admit a row, reopen with a larger budget.

## When does remote storage read payloads?

A segment without payloads has no payload file. Otherwise, a normal open reads a directory of 12 bytes per physical row in a single range. Metadata-only scans skip bodies. Requesting a body can bring neighboring bytes into the cache. Vecgo checks the selected body before returning it.

Flat files stream into memory once per open. Graph reads use the block cache. [Verifying a backup](@/deployment.md#verify-a-backup) also reads the entire graph and all payloads. Budget for those reads separately.

## On each query

Use a positive k and finite coordinates. `WithNProbes` tunes the number of flat partitions or graph search breadth. `WithRefineFactor` widens the candidate pool before reranking. Start at 1 and compare [quality and latency](@/tuning.md). For filtered searches, eligibility is evaluated before scoring and the search uses full vectors.
