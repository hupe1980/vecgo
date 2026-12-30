# Vecgo examples

Run these commands from the repository root with Go 1.26 or newer. The examples use temporary storage and need no credentials.

| Command | What it demonstrates |
| --- | --- |
| `go run ./examples/basic` | Store a product, commit and find it with typed metadata. |
| `go run ./examples/modern` | Retry a partial batch, fetch a payload and list matching IDs. |
| `go run ./examples/bulk_load` | Import 10,000 rows without building an active graph. |
| `go run ./examples/time_travel` | List the last two versions and read a record deleted in the newer one. |
| `go run ./examples/explain` | Compare query statistics before and after commit. |
| [go run ./examples/rag](rag/) | Compare keyword and hybrid results within one collection. |
| [go run ./examples/cloud_tiered](cloud_tiered/) | Publish to a BlobStore and open a separate reader. |

The [Prometheus demo](observability/) has a separate Go module. Run it from its directory.

For persistent storage, use one writer per directory or prefix and [commit before acknowledging writes](https://hupe1980.github.io/vecgo/guides/deployment/).
