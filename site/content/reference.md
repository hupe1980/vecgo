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
| `NewWriteBatch()` and `ApplyBatch(ctx, batch)` | AddInsert copies its inputs. ApplyBatch validates before writing. Runtime failures may leave an applied prefix. |
| `Delete(ctx, id)`, `BatchDelete(ctx, ids)` | Hide records in the writer. Commit to publish the changes. |
| `Commit(ctx)` | Publish changes and retain prior versions. |
| `Vacuum(ctx)` | Recompute retention and remove expired versions and unreferenced files. |
| `Close()` | Release the handle. Pending changes are discarded. |

## Read

| Method | Use |
| --- | --- |
| `PreviewVacuum(ctx, policy)` | Inspect retained versions, active scan pins and reclaimable files without writing. |
| `Get(ctx, id)` | Read a caller-owned record. |
| `GetMany(ctx, ids, fields...)` | Read one view in request order. Missing or deleted IDs have nil slots. |
| `Scan(ctx, opts...)` | Iterate record and error pairs. Pass `WithScanFilter(filter)` with a `*metadata.FilterSet`. |
| `Search(ctx, vector, k, opts...)` | Return best-first candidates. |
| `SearchIter(...)` | Iterate the ranked result after the search completes. |
| `BatchSearch(ctx, queries, k, opts...)` | Return groups in query order. WithStats describes the last query. |
| `SearchThreshold(ctx, vector, threshold, maxResults, opts...)` | Inclusive maximum squared distance or minimum similarity. |
| `HybridSearch(ctx, vector, text, k, rrfK, opts...)` | Fuse eligible vector and keyword ranks with a nonnegative rank constant. |

## How do I fetch just the fields I need?

```go
rows, err := db.GetMany(ctx, ids, vecgo.MetadataField, vecgo.PayloadField)
if err != nil {
    return err
}
for i, row := range rows {
    if row != nil {
        fmt.Println(ids[i], row.Metadata)
    }
}
```

Omit the field arguments for full records. Use `VectorField` for embeddings. A present record always has its ID, even if a selected column is empty. Duplicate IDs produce independent copies. A failed call returns no partial page.

## Handle errors

Match errors with `errors.Is`. Propagate cancellation and storage errors to the caller.

| Error | What to do |
| --- | --- |
| `vecgo.ErrNotFound` | Check the record ID or historical version. |
| `vecgo.ErrInvalidArgument` | Check vector dimensions, values, fields and options. |
| `vecgo.ErrReadOnly` | Use the designated writer for mutations. |
| `vecgo.ErrClosed` | Open a new handle. |
| `vecgo.ErrBackpressure` | Commit pending rows or increase the managed memory budget. |
| `vecgo.ErrPublicationUnknown` | Wait for writes to settle, reopen and inspect published IDs before retrying. |
| `vecgo.ErrCorrupt` | Preserve the files and verify a backup before recovery. |
| `vecgo.ErrIncompatibleFormat` | Rebuild from source records in a fresh location. |

[Configuration](@/configuration.md) · [Storage lifecycle](@/deployment.md)
