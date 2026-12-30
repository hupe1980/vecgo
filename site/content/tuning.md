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

Use the same query, filter, k and database version for both calls. Compare the returned IDs to an exhaustive search with `WithExact()`. Count a hit once and divide by the number of eligible reference results. Track empty-reference queries separately. Exact ranking breaks equal scores by ascending ID before the cutoff. Approximate retrieval can miss a member of a tied group.

```go
var stats vecgo.QueryStats
hits, err := db.Search(ctx, query, 10, vecgo.WithStats(&stats), vecgo.WithoutData())
```

After a successful call, inspect `stats.Explain()` and `stats.SegmentStats`. Each segment lists its search path and stored encoding. For exact scans, `SegmentStats[i].Reason` explains the choice. Distance counts include graph entry points and reranking. Threshold searches report the number of hits that passed the cutoff. Time is reported in microseconds. Use a separate stats destination per concurrent call.

## How hard is a filter?

Two predicates can each match 10% of a collection while returning very different neighbors. For each query, find the unfiltered rank of its tenth eligible result. A high rank shows how far a search that filters after ranking would have to look. If fewer than ten records match, report that case separately. Compare this rank with actual visits, p95 latency and storage reads in the [filter workload](https://github.com/hupe1980/vecgo/tree/main/benchmark_test).

## Why did Vecgo scan the vectors?

| Reason | What it means |
| --- | --- |
| Requested by caller | The query included `WithExact()` |
| Metadata filter | Only eligible records contribute to the ranking |
| Deleted rows | The search must skip physical rows that are no longer live |
| Deferred inserts | The active table includes records without graph links |
| Graph budget covers average shard | A scan avoids graph overhead on a small table |
| Graph returned too few candidates | The traversal ended early, so Vecgo retries the segment exactly |

Run `go run ./examples/explain` in the checkout to compare active and committed rows.

## Reproduce the comparison

```sh
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem -count=5
```

The fixture uses 2,048 vectors, 32 dimensions and 32 queries. It reports eligible counts and recall at ten across active and committed rows. A positive `WithNProbes` overrides the small-table scan heuristic for eligible graph searches.

## How are filtered queries planned?

Vecgo scores all eligible vectors at full precision. Flat segments can use postings for scalar equality and sorted columns for numeric ranges. For multiple predicates, Vecgo starts with the smallest indexed set. Bounds on one column narrow the same sorted slice. Separate integer and float columns preserve precision.

## Check CPU dispatch

Run `go test -count=1 -v ./internal/simd -run TestKernelTails` from the repository. Look for the active instruction set. Compare the same benchmark with `-tags noasm` to isolate the portable implementation. Vector reductions can round differently across CPUs.

## Tune the workload

- Compare representative queries across sparse, common and clustered metadata values.
- Increase graph breadth or partition probes until recall meets your target. Reranking helps when a coarse encoding misorders candidates.
- Compare `WithoutData()` with the columns your application actually needs.
- Measure write latency during commit, reopen time and cache misses separately. Include concurrent writes if your application serves them.

[See benchmark details](https://github.com/hupe1980/vecgo/tree/main/benchmark_test).
