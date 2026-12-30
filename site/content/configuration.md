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
| `ReadOnly()` | Reject inserts, deletes, commit, compaction and vacuum. |
| `WithCacheDir(path)` | Put disposable remote cache subdirectories under this root. |
| `WithFlushConfig(cfg)` | Set MaxMemTableSize in bytes. Zero selects 64 MiB. |
| `WithCompactionThreshold(n)` | Tune the size-tiered compaction policy. |
| `WithDiskANNThreshold(n)` | Minimum compacted L2 rows for a graph. Zero selects 10,000. |
| `WithQuantization(kind)` | Choose an encoding for compaction. SQ8 uses flat segments. PQ, INT4 and RaBitQ target L2 graphs. |

Newly flushed segments store full vectors. A quantized segment keeps full vectors for reranking. PQ requires enough rows for its codebook. Verify each segment's encoding using `WithStats`. Quantization can change recall, build cost and space usage.

## On each query

Use a positive k and finite coordinates. `WithNProbes` tunes the number of flat partitions or graph search breadth. `WithRefineFactor` widens the candidate pool before reranking. Start at 1 and compare [quality and latency](@/tuning.md). For filtered searches, eligibility is evaluated before scoring and the search uses full vectors.
