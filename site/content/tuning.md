+++
title = "Measure recall and latency"
description = "Compare a query with an exhaustive ranking on the same records. QueryStats shows the chosen search path, its cost and why Vecgo used an exact scan."
path = "guides/tuning"
weight = 50

[extra]
nav = "Recall and latency"
group = "Search"
+++

## Start with a reference

Use the same query, filter, k and database version for both calls. Compare the returned IDs to an exhaustive search with `WithExact()`. Count a hit once and divide by the number of eligible reference results. Track empty-reference queries separately. Score ties at the cutoff can change which IDs are selected.

```go
var stats vecgo.QueryStats
hits, err := db.Search(ctx, query, 10, vecgo.WithStats(&stats), vecgo.WithoutData())
```

After a successful call, inspect `stats.Explain()` and `stats.SegmentStats`. Each segment lists its search path and stored encoding. For exact scans, `SegmentStats[i].Reason` explains the choice. Distance counts cover instrumented work. Time is reported in microseconds. Use a separate stats destination per concurrent call.

## Why did Vecgo scan the vectors?

| Reason | What it means |
| --- | --- |
| Requested by caller | The query included `WithExact()` |
| Metadata filter | Only eligible records contribute to the ranking |
| Deleted rows | The search must skip physical rows that are no longer live |
| Deferred inserts | The active table includes records without graph links |
| Graph budget covers average shard | A scan avoids graph overhead on a small table |

Run `go run ./examples/explain` in the checkout to compare active and committed rows.

## Reproduce the comparison

```sh
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem -count=5
```

The fixture has 2,048 vectors, 32 dimensions and 32 queries. It compares active and committed rows, exact retrieval, graph breadth, scalar equality, a numeric range and two simultaneous bounds. The benchmark reports eligible records and recall at ten. Small active tables use a scan when the default graph budget covers the average shard. A positive `WithNProbes` overrides that heuristic on eligible graph searches. Flat segments can use postings for scalar equality and sorted columns for numeric ranges. For a conjunction, the smallest indexed set limits which documents need checking. Bounds on the same numeric column can narrow its sorted slice directly. Integers and floats stay separate to preserve precision.

## Tune the workload

- Compare representative queries across sparse, common and clustered metadata values.
- Increase graph breadth or partition probes until recall meets your target. Reranking helps when a coarse encoding misorders candidates.
- Compare `WithoutData()` with the columns your application actually needs.
- Measure write latency during commit, reopen time and cache misses separately. Include concurrent writes if your application serves them.

[See benchmark details](https://github.com/hupe1980/vecgo/tree/main/benchmark_test).
