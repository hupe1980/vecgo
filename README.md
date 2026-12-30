# Vecgo

Vecgo is an embedded vector database for Go. Run vector, BM25 and hybrid search in your application. Filter by typed metadata, rank a shortlist of IDs and store versioned data on disk, S3 or MinIO.

[Quickstart](https://hupe1980.github.io/vecgo/getting-started/) · [Guides](https://hupe1980.github.io/vecgo/guides/) · [Examples](examples/) · [Benchmarks](benchmark_test/) · [API](https://pkg.go.dev/github.com/hupe1980/vecgo) · [Changelog](CHANGELOG.md)

## Try it

Use Go 1.26 or newer. Run `go run ./examples/basic` from the repository root, or install Vecgo in your module and save the program below as `main.go`.

```sh
go get github.com/hupe1980/vecgo@latest
```

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	dir, err := os.MkdirTemp("", "vecgo-basic-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer db.Close()

	red := metadata.String("red")
	id, err := db.Insert(ctx, []float32{1, 0}, metadata.Document{"color": red}, []byte("shoe"))
	if err != nil {
		return err
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}

	filter := metadata.NewFilterSet(metadata.Filter{Key: "color", Operator: metadata.OpEqual, Value: red})
	hits, err := db.Search(ctx, []float32{1, 0}, 1, vecgo.WithFilter(filter))
	if err != nil {
		return err
	}
	for _, hit := range hits {
		fmt.Printf("original=%t score=%.2f payload=%s\n", id == hit.ID, hit.Score, hit.Payload)
	}

	return nil
}
```

The example uses a temporary directory and prints `original=true score=0.00 payload=shoe`. Give each index its own persistent directory. Reopen it with `vecgo.Open(ctx, vecgo.Local(dir))`. Relative paths resolve when you open the index.

## Search and read records

| Goal | API |
| --- | --- |
| Find nearby embeddings | `db.Search(ctx, vector, k)` |
| Rank an existing shortlist | `db.SearchIDs(ctx, vector, ids, k)` scores distinct live IDs exactly. Empty input returns no matches. |
| Rank every eligible vector | Add `vecgo.WithExact()` |
| Restrict both vector and text matches | Add `vecgo.WithFilter(filter)` |
| Match keywords without a query vector | `db.TextSearch(ctx, text, k)` |
| Combine semantic and keyword ranks | `db.HybridSearch(ctx, vector, text, k, 60)` |
| Return IDs and scores only | Add `vecgo.WithoutData()` |
| Read just the payload | `db.Get(ctx, id, vecgo.PayloadField)` |
| Check which IDs exist | `db.GetMany(ctx, ids, vecgo.IDField)` uses the in-memory key index |
| Fetch metadata by ID | `db.GetMany(ctx, ids, vecgo.MetadataField)` keeps request order and leaves missing slots nil |
| List matching IDs | `db.Scan(ctx, vecgo.WithScanFilter(filter), vecgo.WithScanFields(vecgo.IDField))` |
| Fetch the vector as well | Add `vecgo.WithVector()` |
| Inspect execution | Pass `vecgo.WithStats(&stats)` and call [stats.Explain()](examples/explain/) after success |

`metadata.NewFilterSet` copies its inputs. Reuse a set across searches and scans. Combine lists and ranges in any order. For a list of allowed field values, use `metadata.OpIn` with an array such as `metadata.Strings([]string{"red", "blue"})`.

For [keyword and hybrid search](examples/rag/), pass `vecgo.WithLexicalIndex(bm25.New(), "text")` at each open. Vecgo rebuilds the index from live string values in that field.

`MetricL2` returns squared Euclidean distance. Lower scores rank first. `MetricDot` and `MetricCosine` return similarities. Higher scores rank first. Cosine vectors must be nonzero. Exact searches break ties by ascending ID before applying k. Search returns metadata and payload by default. Callers own the returned data.

Get, GetMany and [Scan](examples/modern/) return full records by default. Scan captures one view at iteration start and yields records in ascending ID order.

## Store and reopen

Use one writer per directory or bucket prefix. Writes are immediately visible on that handle. Automatic flushes can publish pending changes. **Check the error from `Commit` before acknowledging a write.** Close discards unpublished changes.

- Edit a record with `next, err := db.Replace(ctx, id, vector, doc, payload)`. Keep the fresh ID on success. A stale ID returns `ErrNotFound`. Supply the whole record, including fields you want to keep.
- Capture the published ID with `db.CommitVersion(ctx)`. Use `db.ListVersions(ctx, 3)` to find the newest three retained versions. [Reopen one by ID](examples/time_travel/).
- Deletes take effect immediately on the writer. Searches skip fully deleted segments. A partially deleted segment uses exact scoring until it is rewritten.
- Coordinate [retention and vacuum](https://hupe1980.github.io/vecgo/guides/deployment/) with other readers. Old versions can still contain deleted records. [Vacuum does not guarantee physical erasure](https://hupe1980.github.io/vecgo/guides/deployment/#does-vacuum-erase-the-data).
- On `ErrPublicationUnknown`, wait for writes to settle, reopen and inspect published IDs before replaying work. [Resume a partial batch](examples/modern/) from its first unfinished operation.
- [Remote storage](examples/cloud_tiered/) defaults to memory and disk caching. Use `vecgo.WithDiskCacheSize(0)` to run without a cache directory. Choose an [S3](blobstore/s3/) or [MinIO](blobstore/minio/) adapter and a dedicated prefix.

Vecgo uses storage format 6. [Rebuild older formats](CHANGELOG.md#rebuilding-for-format-6) in a fresh location. Add `vecgo.WithVerification()` to check all data on open and verify new files before publication.

## Develop

```sh
go test ./...
go test -race -p 2 -timeout 10m ./...
go vet ./...
golangci-lint run
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem
```

The [benchmark guide](benchmark_test/README.md) includes replayable filtered workloads and a scalar reference. After changing a [SIMD kernel](internal/simd/), regenerate with LLVM 18 and run `just simd-check`.

Run `just site-serve` to preview the [documentation site](site/). The [observability example](examples/observability/) has its own Go module.

[Apache License 2.0](LICENSE)
