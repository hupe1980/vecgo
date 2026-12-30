# Vecgo benchmarks

Use the same machine, Go version, CPU settings, dataset, predicate and projection for each comparison. Record the commit and any local changes. Check what each timed loop includes. For end-to-end measurements, count open and materialization costs.

## Run without fixtures

```sh
go test ./benchmark_test -run '^TestRecallDenominator$'
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem -count=5
go test ./benchmark_test -run '^$' -bench '^BenchmarkHybridSearch$' -benchmem
go test ./benchmark_test -run '^$' -bench '^BenchmarkScanFields$' -benchmem -count=5
```

ScanFields reads a committed flat segment of 4,096 eight-dimensional records with 1 KiB payloads. Compare all records, 128 full matches and the same 128 IDs. The benchmark checks the result count each iteration.

SearchPaths generates 2,048 float32 vectors of dimension 32 with seed 42. The same 32 queries ask for ten IDs and scores on the active table and a single committed flat segment. It reports allocations, eligible rows and recall against an independent exhaustive top-k calculation. Equality selects bucket 2 and the range selects bucket 0. The conjunction selects bucket 2 using two bounds. The small active table uses an exact scan by default. Explicit probe counts exercise the graph.

Recall counts each correct ID once and divides by the full number of eligible reference results up to k. The test treats an empty reference as zero. Report empty-reference cases separately. A short response cannot earn full credit by returning only the best match. ID-based evaluation is sensitive to ties at the cutoff.

HybridSearch compares vector recall and one-based reciprocal rank fusion. Its reference uses exhaustive vector scores and the same BM25 ranking. The lexical-only measurement uses the public TextSearch path and reports hit count.

To isolate BM25 scoring, run `go test ./lexical/bm25 -run '^$' -bench '^BenchmarkQueries$' -benchmem -count=5`. The 4,096-document fixture compares a common keyword, 64 repetitions, four distinct terms, sparse matches and an absent term.

## Generate persistent fixtures

```sh
go test -tags=genfixtures -run '^TestGenerateFixture$/^uniform_128d_(10k|50k)$' -timeout=10m ./benchmark_test
go test -run '^$' -bench '^BenchmarkRecallQPSTradeoff$' -benchmem ./benchmark_test
go test -tags=genfixtures -run '^TestListFixtures$' -v ./benchmark_test
```

Fixtures live under ignored `testdata/fixtures-v6/`. Generating a named fixture replaces that fixture. Benchmark readers open it read-only. The tradeoff benchmark uses k of 1, 5 and 10 and applies the same 1% bucket threshold as the stored top-ten reference. It reports the observed match fraction. Use `-short` to select the 10k fixture. Missing fixtures skip dependent benchmarks.

These fixtures exercise flat storage. For graph quality, use active graph measurements or compact explicitly, check the per-segment path and encoding, then compare against `WithExact()`. Separate page-cache state, result materialization and predicate selectivity when reporting results.

## Compare runs

Save the output of the same benchmark command before and after the change. Use `benchstat before.txt after.txt` to inspect variation. The Justfile provides `bench-baseline`, `bench-current` and `bench-compare` for broader runs. Results are local to the workload.

## Filtered hybrid search

```sh
GOMAXPROCS=2 go test ./benchmark_test -run '^$' -bench '^BenchmarkFilteredHybrid$' -benchmem -count=5
```

All 10,000 records match one keyword. A range filter admits 1% or 50% of rows, either spread through insertion order or clustered at the end. Each case requests ten IDs and scores from 32-dimensional vectors, first in the active table and then after commit. Compare allocations as well as time. Check ranking equivalence separately with `go test ./lexical/bm25 -run TestFilteredRanking`.

## Read a cached block

```sh
go test ./blobstore -run '^$' -bench '^BenchmarkCacheHit$' -benchmem -count=5
go test -race ./blobstore -run '^TestShared'
```

The benchmark reads 128 bytes from a warm memory block. The concurrency tests pause the first fetch and count reads below the cache. Use provider measurements for network latency.

## Read a page by ID

```sh
go test ./benchmark_test -run '^$' -bench '^Benchmark(ReadPage|GetManyRepeated)$' -benchmem -count=5
```

Measure key lookups and partition construction separately.

```sh
GOMAXPROCS=2 go test ./internal/engine ./internal/segment/flat -p 1 -run '^$' -bench '^Benchmark(Membership|PartitionBuild)$' -benchmem -count=5 -benchtime=200ms
```

`BenchmarkMembership` times one ID, 256 IDs and a scan of 4,096 committed keys. `BenchmarkPartitionBuild` writes 16,384 collinear dot-product vectors to two partitions using a discard sink. It excludes disk and network costs.

`BenchmarkReadPage` reads 32 committed records with 384 coordinates, one metadata field and a 1 KiB payload. Compare repeated Get calls with a full GetMany, then check the cost of selecting metadata alone. The fixture uses a warm local index.

`BenchmarkGetManyRepeated` requests the same 128 KiB payload 257 times. Compare bytes allocated per operation with the 33,685,504 bytes of independently writable output. Throughput counts bytes returned to the caller.

## Measure the first remote lookup

```sh
GOMAXPROCS=4 go test ./benchmark_test -run '^$' -bench '^BenchmarkRemoteFirstRead$' -benchtime=10x -count=5
```

Each iteration opens a fresh remote reader, calls GetMany for 1 KiB bodies, closes the reader and checks the results. Time and allocations cover the whole iteration. The read and byte counters isolate GetMany. The store runs in memory.

The flat segment holds 6,144 rows at 384 dimensions. Stride 0 reads one ID. The other cases read 64 IDs. Stride 96 stays in one insertion shard and 95 crosses all 16. Consecutive IDs can occupy different blocks. The 64 KiB case changes both cache tiers inside the benchmark.

## Replay a filtered workload

From a checkout, run one layout at a time on an idle machine. Use a fresh destination for each report.

```sh
GOMAXPROCS=2 go test ./benchmark_test -run '^TestFilterWorkload$' -count=1 -timeout 30m \
    -args -filter-report "$PWD/flat.json" -filter-layout flat \
    -filter-rows 10000 -filter-dim 384 -filter-queries 1000
```

The test compares every ordered ID and squared distance with an independent scalar scan. Seed 42 fixes the vectors, labels and queries. Small integer coordinates keep float32 sums exact. Labels select the nearest side of the first axis, a random subset or the far side. Each group matches 1%, 10% or 50%. Two more filters match zero or five rows.

Choose `active` for deferred inserts, `flat` for a flush, `graph` for a compacted L2 graph or `remote` for the same graph reopened over a metered memory store. Remote counters measure backend ReadAt and ReadRange requests and bytes consumed. Open has separate counters and can warm some blocks. The fixture has no network latency.

Schema 1 reports five rotated runs. Each cell has p50, p95 and p99 in nanoseconds and a separate allocation sample for the first query. Each observation records the rank of the tenth eligible row before filtering, recall, fill and mean positive excess squared distance. Undefined values are null. A near tie is a nonzero cutoff gap within `1e-6 * max(1, score)`. Match settings, cell, run and query number before pairing reports. Compare the spread across runs as well as the median.
