+++
title = "Go API reference"
description = "Open a Vecgo index, insert records, run vector and hybrid searches, and handle storage errors in Go."
path = "reference"
weight = 80

[extra]
nav = "API reference"
group = "Reference"
+++

Import `github.com/hupe1980/vecgo`. The examples use a Go context named `ctx`. See the [package reference](https://pkg.go.dev/github.com/hupe1980/vecgo) for complete signatures.

## Open an index

```go
db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(384, vecgo.MetricCosine))
```

Check `err` before calling `defer db.Close()`. For an existing index, omit `Create` to load its dimension and metric. Use `vecgo.Remote(store)` to supply a BlobStore.

## Write

| Method | Use |
| --- | --- |
| `Insert(ctx, vector, metadata, payload)` | Assign an ID and update the live graph. |
| `BatchInsert(ctx, vectors, documents, payloads)` | Insert a group. Supply nil or a matching length for each optional column. |
| `BatchInsertDeferred(...)` | Skip graph construction for imports. Searches scan the active table until publication. |
| `NewWriteBatch()` and `ApplyBatch(ctx, batch)` | Group inserts and deletes. Validate first. Runtime failures may leave an applied prefix. |
| `Delete(ctx, id)`, `BatchDelete(ctx, ids)` | Hide records in the writer. Commit to publish the changes. |
| `Commit(ctx)` | Publish changes and retain prior versions. |
| `Close()` | Release the handle. Pending changes are discarded. |

## Read

| Method | Use |
| --- | --- |
| `Get(ctx, id)` | Read a caller-owned record. |
| `Scan(ctx, opts...)` | Iterate record and error pairs. Use WithScanFilter for a single predicate. |
| `Search(ctx, vector, k, opts...)` | Return best-first candidates. |
| `SearchIter(...)` | Iterate the ranked result after the search completes. |
| `BatchSearch(ctx, queries, k, opts...)` | Return groups in query order. WithStats describes the last query. |
| `SearchThreshold(ctx, vector, threshold, maxResults, opts...)` | Inclusive maximum squared distance or minimum similarity. |
| `HybridSearch(ctx, vector, text, k, rrfK, opts...)` | Fuse eligible vector and keyword ranks with a nonnegative rank constant. |

## Handle errors

Use `errors.Is` with `vecgo.ErrNotFound` for missing record IDs, `vecgo.ErrInvalidArgument` for invalid query arguments, `vecgo.ErrReadOnly` for prohibited writes, and `vecgo.ErrClosed` for a closed handle. For `vecgo.ErrPublicationUnknown`, reopen and inspect published records before retrying. Check context cancellation and propagate storage failures.

[Configuration](@/configuration.md) · [Storage lifecycle](@/deployment.md)
