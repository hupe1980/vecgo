# Vecgo

An embedded vector database for Go. Store float32 embeddings alongside typed metadata and byte payloads. Search by vector, combine a query with BM25 text rankings, or reopen a published version.

[Quickstart](https://hupe1980.github.io/vecgo/getting-started/) · [Guides](https://hupe1980.github.io/vecgo/guides/) · [Examples](examples/) · [Benchmarks](benchmark_test/) · [API](https://pkg.go.dev/github.com/hupe1980/vecgo) · [Changelog](CHANGELOG.md)

**Storage format 6.** [Rebuild older indexes in a fresh directory or bucket prefix](CHANGELOG.md#rebuilding-for-format-6).

## Try it

Use Go 1.26 or newer. Run `go run ./examples/basic` from this checkout. To try the latest release, install it in your module and save the program below as `main.go`.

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

## Search and read records

| Goal | API |
| --- | --- |
| Find nearby embeddings | `db.Search(ctx, vector, k)` |
| Verify recall against every eligible vector | Add `vecgo.WithExact()` |
| Restrict both vector and text matches | Add `vecgo.WithFilter(filter)` |
| Combine semantic and keyword ranks | Configure `WithLexicalIndex(bm25.New(), "text")` and call [HybridSearch](examples/rag/) |
| Return IDs and scores only | Add `vecgo.WithoutData()` |
| Read just the payload | `db.Get(ctx, id, vecgo.PayloadField)` |
| Fetch a page of records | `db.GetMany(ctx, ids, vecgo.MetadataField)` keeps request order and leaves missing slots nil |
| List matching IDs | `db.Scan(ctx, vecgo.WithScanFilter(filter), vecgo.WithScanFields(vecgo.IDField))` |
| Fetch the vector as well | Add `vecgo.WithVector()` |
| Inspect execution | Pass `vecgo.WithStats(&stats)` and call [stats.Explain()](examples/explain/) |

`MetricL2` returns squared Euclidean distance. Lower scores rank first. `MetricDot` and `MetricCosine` return similarities. Higher scores rank first. Cosine vectors must be nonzero. Exact searches break ties by ascending ID before applying k. Search returns metadata and payload by default. Callers own the returned data.

Get, GetMany and Scan return full records by default. GetMany returns independent copies for repeated IDs. [Scan](examples/modern/) captures one view when iteration starts and yields records in ascending ID order.

## Store and reopen

Use one writer per directory or bucket prefix. Writes are immediately visible on that handle. A size-triggered flush can publish pending work. **Check the error from `Commit` before acknowledging durability.** Closing discards unpublished changes.

- On `ErrPublicationUnknown`, let outstanding writes settle, then reopen and check published IDs before replaying writes.
- Changed commits and compaction can publish versions. Read the current ID with `db.Stats().ManifestID`. [Historical handles](examples/time_travel/) are read-only.
- Add `vecgo.WithVerification()` to Open to check a restored version, including every vector and payload. This reads all referenced objects. [Example](examples/time_travel/).
- Versions persist by default, including records deleted later. [Preview retention and coordinate vacuum with readers](https://hupe1980.github.io/vecgo/guides/deployment/).
- [Remote storage](examples/cloud_tiered/) supports [S3](blobstore/s3/) and [MinIO](blobstore/minio/). Each handle uses a disposable local cache.
- `ApplyBatch` returns one ID per completed operation, zero for deletes. After a partial write on the same handle, use `batch.DiscardPrefix(len(ids))` before retrying. `BatchDelete` returns the completed count.
- [BatchInsertDeferred](examples/bulk_load/) skips graph construction for imports. Searches scan deferred tables until flush.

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
