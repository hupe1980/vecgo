# Vecgo examples

Run these from the repository root with Go 1.26.0 or newer. Each example uses temporary storage. The remote example uses an in-memory object store.

| Command | What it demonstrates |
| --- | --- |
| `go run ./examples/basic` | Store a product, commit and find it with typed metadata. |
| `go run ./examples/modern` | Retry a partial batch, fetch a payload and list matching IDs. |
| `go run ./examples/bulk_load` | Import 10,000 rows without building an active graph. |
| `go run ./examples/time_travel` | Verify an earlier version and read a record deleted later. |
| `go run ./examples/explain` | Compare query statistics before and after commit. |
| [go run ./examples/rag](rag/) | Fuse vector and keyword ranks within a collection. |
| [go run ./examples/cloud_tiered](cloud_tiered/) | Publish to a BlobStore and open a separate reader. |

The [Prometheus demo](observability/) has a separate Go module. Run it from its directory.

For persistent applications use a directory or prefix dedicated to one index. Commit before acknowledging writes and coordinate a single writer. Close every handle, including historical readers.
