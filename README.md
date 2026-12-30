# Vecgo

An embedded vector database for Go. Store float32 embeddings alongside typed metadata and byte payloads. Search by vector, combine a query with BM25 text rankings, or reopen a published version.

[Quickstart](https://hupe1980.github.io/vecgo/getting-started/) · [Guides](https://hupe1980.github.io/vecgo/guides/) · [Examples](examples/) · [Benchmarks](benchmark_test/) · [API](https://pkg.go.dev/github.com/hupe1980/vecgo) · [Changelog](CHANGELOG.md)

**Upgrading from v0.0.x?** Rebuild the index from your original records. See the [rebuild instructions](CHANGELOG.md#breaking-changes) before switching readers.

## Try it

Use Go 1.26 or newer. Run `go run ./examples/basic` from a checkout or install Vecgo in your module and save the program below as `main.go`.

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

The example uses a temporary directory and prints `original=true score=0.00 payload=shoe`. Use a persistent directory for an application. Reopen it with `vecgo.Open(ctx, vecgo.Local(dir))`.

## Choose a search

| Goal | API |
| --- | --- |
| Find nearby embeddings | `db.Search(ctx, vector, k)` |
| Verify recall against every eligible vector | Add `vecgo.WithExact()` |
| Restrict both vector and text matches | Add `vecgo.WithFilter(filter)` |
| Combine semantic and keyword ranks | Configure `WithLexicalIndex(bm25.New(), "text")` and call [HybridSearch](examples/rag/) |
| Return IDs and scores only | Add `vecgo.WithoutData()` |
| Fetch the vector as well | Add `vecgo.WithVector()` |
| Inspect execution | Pass `vecgo.WithStats(&stats)` and call [stats.Explain()](examples/explain/) |

`MetricL2` returns squared Euclidean distance. Lower scores rank first. `MetricDot` and `MetricCosine` return similarities. Higher scores rank first. Cosine vectors must be nonzero. Search returns metadata and payload by default. Callers own the returned data.

## Store and reopen

- Use one writer per directory or blob prefix. Insert and delete operations update its live view. A size-triggered flush can publish pending work. **Call Commit and check its error before acknowledging durability.** Close releases resources and discards unpublished changes. On `ErrPublicationUnknown`, reopen and check the published state before replaying writes.
- A changed commit publishes a new version. Compaction may publish another. Use `db.Stats().ManifestID` to identify a published version. [Historical handles](examples/time_travel/) are read-only.
- Versions are retained by default. Set `WithRetentionPolicy` and explicitly call `Vacuum` to remove expired versions. Coordinate cleanup with other readers. Retaining a version retains its records, including rows deleted later.
- [Remote storage](examples/cloud_tiered/) accepts a BlobStore. The repository includes [S3](blobstore/s3/) and [MinIO](blobstore/minio/) adapters. Readers see the version selected when they open. Remote handles use disposable local cache directories.
- For bulk imports, [BatchInsertDeferred](examples/bulk_load/) skips graph construction. Filtered searches and deferred active tables use exhaustive scoring. Unfiltered graph and partition searches can be approximate.

## Develop

```sh
go test ./...
go test -race -p 2 -timeout 10m ./...
go vet ./...
golangci-lint run
go test ./benchmark_test -run '^$' -bench '^BenchmarkSearchPaths$' -benchmem
```

Run `just site-serve` to preview the [documentation site](site/). The [observability example](examples/observability/) has its own Go module. See the [benchmark methodology](benchmark_test/README.md) for corpus, selectivity and recall checks.

[Apache License 2.0](LICENSE)
