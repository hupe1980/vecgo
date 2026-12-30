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
| `WithLexicalIndex(index, field)` | Enable [keyword and hybrid search](@/hybrid.md) with a fresh index for the named string field. |
| `WithVerification()` | Check all data on open and read back new files before publication. |
| `ReadOnly()` | Open the latest publication and reject writes, compaction and vacuum. |
| `WithVersion(id)` or `WithTimestamp(t)` | Select a [retained version](@/deployment.md#read-an-earlier-version) for reading. Choose one selector. |
| `WithRetentionPolicy(policy)` | Set the writer’s [vacuum rules](@/deployment.md). The default keeps all versions. |
| `WithCacheDir(path)` | Choose the parent directory for each remote handle’s temporary disk cache. |
| `WithBlockCacheSize(bytes)` | Remote memory cache. Defaults to 256 MiB. Zero disables it. |
| `WithDiskCacheSize(bytes)` | Remote disk cache. Defaults to 10 GiB. Zero skips the cache directory. |
| `WithCacheBlockSize(bytes)` | Remote read block size for both tiers. Zero selects 4 MiB. |
| `WithMemoryLimit(bytes)` | Limit managed allocations. The default is 1 GiB. Zero disables the limit. |
| `WithFlushConfig(cfg)` | Set the automatic flush threshold in bytes. Zero selects 64 MiB. |
| `WithCompactionThreshold(n)` | Consider a size tier for automatic compaction at n segments. The default is four. |
| `WithDiskANNThreshold(n)` | Minimum compacted L2 rows for a graph. Zero selects 10,000. |
| `WithCompactionConfig(cfg)` | Set a graph threshold and tune `DiskANNOptions`. R limits neighbors, L controls construction breadth and Alpha controls pruning. |
| `WithQuantization(kind)` | Choose an encoding for compaction. SQ8 uses flat segments. PQ, INT4 and SignNorm target L2 graphs. |

Automatic compaction selects at least two segments in the same size tier with at most 2 GiB of combined segment data. A large segment can remain separate even after a tier reaches its threshold.

Newly flushed segments store full vectors. A quantized segment keeps full vectors for reranking. PQ needs at least as many rows as centroids. Choose at most 256 centroids and a subvector count that divides the dimension. Zero values select defaults. Verify each segment's encoding using `WithStats`. Quantization can change recall, build cost and space usage.

`QuantizationTypeSignNorm` stores coordinate signs and the vector norm. Vectors in the same orthant with equal norms have identical codes. Test recall with your embeddings. Reranking can only recover candidates that reached the pool.

## How much memory does a write need?

Shards allocate vector and graph capacity on demand. A first insert can require more space than later inserts. The managed budget excludes some allocations, including payloads, so allow headroom for process memory. The automatic flush estimate includes payload bytes.

If an insert returns `ErrBackpressure`, commit pending rows before retrying. For an ordered batch, [resume at the first unfinished operation](@/deployment.md#how-do-i-resume-a-partial-write). If even an empty table cannot admit a row, reopen with a larger budget.

## When does remote storage read payloads?

A segment with payloads has a separate file. A normal open reads its directory in a single range, 12 bytes per physical row. Metadata-only scans skip bodies. Requesting a body can bring neighboring bytes into the cache. Vecgo checks the selected body before returning it.

## Can I run without a local cache directory?

Yes. Pass `vecgo.WithDiskCacheSize(0)` when opening a remote store. Add `vecgo.WithBlockCacheSize(0)` to read directly from the store. A remote open still loads flat segments into memory.

For sparse graph or payload reads, try smaller blocks and compare requests and bytes at the storage adapter. Disk hits check the block length and CRC32C. A damaged block triggers a fresh read. [Full verification](@/deployment.md#verify-a-backup) reads every graph and payload in the selected version.

## On each query

Use a positive k and finite coordinates. `WithNProbes` sets graph breadth or the initial number of flat partitions. Vecgo visits more partitions if needed to fill the candidate pool. `WithRefineFactor` widens each segment’s candidate pool. Vecgo rescores approximate candidates with full vectors before merging the segments. Wider pools can increase remote reads. Start at 1 and compare [quality and latency](@/tuning.md). For filtered searches, eligibility is evaluated before scoring and the search uses full vectors.
