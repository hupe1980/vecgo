+++
title = "Measure vector search recall and latency"
description = "Compare a query with an exhaustive ranking on the same records. QueryStats shows the chosen search path, its cost and why Vecgo used an exact scan."
path = "guides/tuning"
weight = 50

[extra]
nav = "Recall and latency"
group = "Search"
+++

## Start with a reference

Run the same query, filter and k against one retained version. Use `WithExact()` for the reference. Recall@k is the fraction of reference IDs present in the result. Count each ID once and report empty references separately. If only eight records qualify and six appear, recall@10 is 6/8, or 75%.

```go
var stats vecgo.QueryStats
hits, err := db.Search(ctx, query, 10, vecgo.WithStats(&stats), vecgo.WithoutData())
```

Inspect `stats.Explain()` after success. Each entry in `stats.SegmentStats` reports the search path and encoding. `Reason` explains a scan. Distance counts include graph entry points and reranking. Times are in microseconds. A failed search clears the report. Give concurrent requests separate stats destinations.

For `SearchIDs`, `NodesVisited` counts distinct live IDs before metadata filtering. `DistanceComputations` counts the rows that passed. For example, if 100 live IDs include 12 matching products, expect 100 visits and 12 distances even when you request just five hits.

`BatchSearch` runs queries in parallel. Its statistics describe the last query in input order. For a latency distribution, time each request separately.

[`SearchIDs`](@/search.md#how-do-i-rank-a-list-of-ids) reports strategy `ids` and one distance per distinct eligible ID. Probe and refinement settings do not affect that ranking. For remote data, compare storage reads as well as distance counts. Nearby rows can share a block.

## Why did a deletion change search time?

A search skips fully deleted segments. They disappear from `SegmentsSearched` even while `db.Stats().TombstoneCount` still includes their rows. A partially deleted segment scans eligible rows exactly. Compaction removes published deletions from the rewritten segments. [Vacuum](@/deployment.md) reclaims obsolete files according to retention.

## How hard is a filter?

Even at the same match rate, eligible records can cluster near or far from a query. Find the unfiltered rank of the tenth eligible result. Report queries with fewer than ten matches separately. Compare rank, p95 latency and storage reads in the [filter workload](https://github.com/hupe1980/vecgo/tree/main/benchmark_test).

## Why did Vecgo scan the vectors?

| Reason | What it means |
| --- | --- |
| Requested by caller | The query included `WithExact()` |
| Metadata filter | Only eligible records contribute to the ranking |
| Deleted rows | A deletion or replacement can force an exact scan of the affected segment until compaction |
| Supplied IDs | SearchIDs scores the eligible shortlist directly |
| Deferred inserts | The active table includes records without graph links |
| Active dot product | A direct scan handles vectors of widely different lengths |
| Candidate pool covers active table | The query already needs every active row |
| Graph returned too few candidates in an active shard | Vecgo rescans that shard and reports a mixed path |
| Graph budget covers at least a quarter of an average shard | A scan avoids queue and neighbor traversal costs on small tables |
| Graph returned too few candidates | The disk graph traversal ended early, so Vecgo retries the segment exactly |

Run `go run ./examples/explain` from the repository root to compare active and committed rows.

## Reproduce the comparison

```sh
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem -count=5
```

The fixture uses 2,048 vectors, 32 dimensions and 32 queries. It reports eligible counts and recall at ten across active and committed rows. A positive `WithNProbes` overrides the small-table scan heuristic for eligible graph searches.

## How are filtered queries planned?

Vecgo scores all eligible vectors at full precision. Flat segments can use postings for scalar equality and membership lists, plus sorted columns for numeric ranges. For multiple predicates, Vecgo starts with the smallest indexed set. Bounds on one column narrow the same sorted slice. Separate integer and float columns preserve precision.

## Check CPU dispatch

Run `go test -count=1 -v ./internal/simd -run TestKernelTails` from the repository. Look for the active instruction set. Compare the same benchmark with `-tags noasm` to isolate the portable implementation. Vector reductions can round differently across CPUs.

## Tune the workload

- Compare representative queries across sparse, common and clustered metadata values.
- Increase graph breadth or partition probes until recall meets your target. Reranking helps when a coarse encoding misorders candidates.
- Compare `WithoutData()` with the columns your application actually needs.
- Measure from Open to the first result and repeat on a warm handle. Compare adjacent IDs with a random sample. Consecutive IDs can occupy different storage blocks.
- Count requests and bytes at the storage adapter. `CacheStats` counts lookups across both cache tiers. Concurrent partial reads can share one fetch.
- Measure write latency during commit. Include concurrent writes if your application serves them.

[See benchmark details](https://github.com/hupe1980/vecgo/tree/main/benchmark_test).
