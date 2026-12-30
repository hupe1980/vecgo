+++
title = "Go API reference"
description = "Open a Vecgo index, write records, search by vector or keyword, read a saved version and handle errors with the Go API."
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

Use `ReadOnly()` for the latest publication or `WithVersion(id)` for a retained one. Add `WithVerification()` to [check every referenced file](@/deployment.md#verify-a-backup) before using the handle. Writers with this option also verify newly written data before publication.

## Write

| Method | Use |
| --- | --- |
| `Insert(ctx, vector, metadata, payload)` | Assign an ID and make the record visible to the writer. |
| `Replace(ctx, id, vector, metadata, payload)` | [Replace one live record](@/records.md#how-do-i-update-a-record) and return its new ID. Commit separately. |
| `BatchInsert(ctx, vectors, documents, payloads)` | Make the group visible together. Supply nil or a matching length for each optional column. |
| `BatchInsertDeferred(...)` | Skip graph construction for imports. Searches scan the active table until publication. |
| `NewWriteBatch()` and `ApplyBatch(ctx, batch)` | AddInsert copies its inputs. ApplyBatch returns one ID per completed operation and zero for each deletion. |
| `batch.Clear()` | Drop all queued operations for reuse. Applied writes remain visible. Buffer contents are not securely wiped. |
| `batch.DiscardPrefix(n)` | Remove n completed operations before [retrying](@/deployment.md#how-do-i-resume-a-partial-write). |
| `Delete(ctx, id)` | Hide the record in the writer. Commit to publish the change. |
| `BatchDelete(ctx, ids)` | Return the completed count and an error. Missing IDs count as complete. |
| `Commit(ctx)` | Publish pending changes. |
| `CommitVersion(ctx)` | Publish and return the [version ID](@/deployment.md#read-an-earlier-version). An unchanged commit returns the current ID. |
| `Vacuum(ctx)` | Remove expired versions and unreferenced files under the [retention policy](@/deployment.md#reclaim-space). |
| `CompactWithContext(ctx, ids, level)` | Merge published segments by segment ID. Use `SegmentInfo()` to list them. |
| `Close()` | Release the handle. Pending changes are discarded. |

## Read

| Method | Use |
| --- | --- |
| `Stats()` | Read live row counts and the handle’s current manifest ID. |
| `ListVersions(ctx, limit)` | Read [retained versions](@/deployment.md#read-an-earlier-version) newest first. Zero lists all. A negative limit returns `ErrInvalidArgument`. |
| `PreviewVacuum(ctx, policy)` | Inspect retained versions, files held by active reads and reclaimable files without writing. |
| `Get(ctx, id, fields...)` | Read an owned record or return `ErrNotFound`. |
| `GetMany(ctx, ids, fields...)` | Read one view in request order. Missing or deleted IDs have nil slots. |
| `Scan(ctx, opts...)` | Iterate in ascending ID order. Combine `WithScanFilter(filter)` and `WithScanFields(fields...)`. |
| `Search(ctx, vector, k, opts...)` | Return best-first candidates. |
| `SearchIDs(ctx, vector, ids, k, opts...)` | [Rank a shortlist](@/search.md#how-do-i-rank-a-list-of-ids) exactly. An empty list returns no results. |
| `SearchIter(...)` | Iterate the ranked result after the search completes. |
| `BatchSearch(ctx, queries, k, opts...)` | Return groups in query order. `WithStats` describes the final input on success and clears on failure or empty input. |
| `SearchThreshold(ctx, vector, threshold, maxResults, opts...)` | Inclusive maximum squared distance or minimum similarity. |
| `TextSearch(ctx, text, k, opts...)` | Rank [keyword matches](@/hybrid.md) without a query vector. Requires `WithLexicalIndex`. |
| `HybridSearch(ctx, vector, text, k, rrfK, opts...)` | Fuse eligible vector and keyword ranks with a nonnegative rank constant. |

## How do I fetch just the fields I need?

```go
item, err := db.Get(ctx, id, vecgo.PayloadField)
if err != nil {
    return err
}
fmt.Printf("%s\n", item.Payload)

rows, err := db.GetMany(ctx, ids, vecgo.MetadataField)
if err != nil {
    return err
}
for i, row := range rows {
    if row != nil {
        fmt.Println(ids[i], row.Metadata)
    }
}
```

GetMany fetches each distinct record at most once. Duplicate IDs receive independent copies. On error it returns no partial page.

Get, GetMany and Scan return full records by default. Choose any combination of `VectorField`, `MetadataField` and `PayloadField`. IDs are always included. Pass `IDField` alone to list keys. Repeated field selections combine. Omitted columns are nil.

```go
for record, err := range db.Scan(ctx, vecgo.WithScanFilter(filter), vecgo.WithScanFields(vecgo.IDField)) {
    if err != nil {
        return err
    }
    fmt.Println(record.ID)
}
```

When decoding JSON into a `metadata.FilterSet`, supply a `Filters` array. Use `{"Filters":[]}` to match all records. A missing or null array returns an error and leaves the previous set unchanged.

A scan captures the live view at the start of iteration. It checks metadata before fetching matching records. Earlier results remain valid if a later read fails. Break out of the loop to release the view.

## Handle errors

Match errors with `errors.Is`. Propagate cancellation and storage errors to the caller.

| Error | What to do |
| --- | --- |
| `vecgo.ErrNotFound` | Check the record ID or historical version. A concurrent edit may have retired the ID. |
| `vecgo.ErrInvalidArgument` | Check vector dimensions, values, fields and options. |
| `vecgo.ErrReadOnly` | Use the designated writer for mutations. |
| `vecgo.ErrClosed` | Open a new handle. |
| `vecgo.ErrLexicalUnavailable` | Check the write result. Commit accepted changes and reopen with a fresh text index. |
| `vecgo.ErrBackpressure` | Commit pending rows or increase the managed memory budget. |
| `vecgo.ErrIDExhausted` | An edit or compaction would exhaust a record, segment, version or sequence counter needed for publication. Existing data stays readable. Rebuild in a fresh location to reset counters. |
| `vecgo.ErrPublicationUnknown` | Wait for writes to settle, reopen and inspect published IDs before retrying. |
| `vecgo.ErrCorrupt` | A read found inconsistent stored data, such as a malformed metadata entry, a mismatched ID or an invalid projected vector. Preserve the files and verify a backup before recovery. |
| `vecgo.ErrIncompatibleFormat` | Rebuild from source records in a fresh location. |

[Configuration](@/configuration.md) · [Storage lifecycle](@/deployment.md)
