+++
title = "Versioned storage, backups and recovery"
description = "Use one writer per Vecgo index. Commit changes, reopen a saved version, verify backups and reclaim unused files with Vacuum."
path = "guides/deployment"
weight = 70

[extra]
nav = "Storage and recovery"
group = "Operate"
+++

## Coordinate storage

Use a dedicated directory or bucket prefix. Your application coordinates one writer, readers and cleanup across processes. Use trusted storage. Checksums detect accidental damage.

| Backend | Requirements |
| --- | --- |
| `vecgo.Local(dir)` | Give each index its own persistent directory. Open resolves relative paths once. Keep the directory in place while the handle is open. |
| `vecgo.Remote(store)` | Atomic object replacement, immediate read-after-write visibility, immutable data files and complete listings. Allow local cache space or [disable the disk cache](@/configuration.md#can-i-run-without-a-local-cache-directory). |

For [S3](https://github.com/hupe1980/vecgo/tree/main/blobstore/s3) and [MinIO](https://github.com/hupe1980/vecgo/tree/main/blobstore/minio), set request deadlines. Preserve `Content-Range`, ETags and version headers through proxies. Both adapters send `If-Match` when the endpoint supplies an ETag. Retry a read-only open if a concurrent commit changed `CURRENT`.

Test pagination before enabling vacuum. The MinIO iterator hides page counts and tokens. Set a deadline to stop stalled listings. [Run the in-memory remote example](https://github.com/hupe1980/vecgo/tree/main/examples/cloud_tiered).

## Publish a version

Check every write error. Call `db.Commit(ctx)` before reporting success. Close discards pending writes. A size-triggered flush can publish them earlier.

| Outcome | Recovery |
| --- | --- |
| Confirmed failure before publication | Retry Commit on the same writer. Repeating Insert can create duplicates. |
| `ErrPublicationUnknown` | Close the blocked writer. Wait for all writes to settle, reopen and inspect published IDs before replaying missing work. |
| Missing `CURRENT` alongside index files | Open returns `ErrCorrupt`. Preserve the files and restore a verified backup or rebuild in a fresh location. |

## How do I resume a partial write?

`ids, err := db.ApplyBatch(ctx, batch)` returns one ID per completed operation, zero for deletes. Validation errors leave the batch unapplied. A runtime error can leave a completed prefix visible.

1. Save the returned IDs. On the same writer, check the error from `batch.DiscardPrefix(len(ids))`. For `n, err := db.BatchDelete(ctx, keys)`, keep `keys[n:]`.
2. Fix the cause. For memory pressure, commit pending rows. If an empty table cannot fit a row, increase the budget.
3. Retry the suffix and commit. After a crash or uncertain publication, reconcile with stored records first. [Run the example](https://github.com/hupe1980/vecgo/tree/main/examples/modern).

Use [`Replace`](@/records.md#how-do-i-update-a-record) to edit one record without a partially applied delete and insert. Use `BatchInsert` or `BatchInsertDeferred` for a group that must become visible together. A failed group can consume IDs.

## Read an earlier version

`db.ListVersions(ctx, 3)` returns up to three retained versions, newest first. Each has an ID, creation time, live row count and segment count. Zero lists all. A historical reader lists from the current storage head while keeping its own read view.

A limit of one skips listing older manifests. Older requests list names and read the requested manifests. Neither operation reads vectors or payloads.

For replay, capture the ID at commit and reopen with `WithVersion`. The [time travel example](https://github.com/hupe1980/vecgo/tree/main/examples/time_travel) reads a record deleted by a later commit.

```go
version, err := db.CommitVersion(ctx)
if err != nil {
    return err
}
if version == 0 {
    return fmt.Errorf("no version has been published")
}

reader, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(version))
if err != nil {
    return err
}
defer reader.Close()
record, err := reader.Get(ctx, id)
```

An unchanged commit returns the current ID, or zero before the first publication. Saving an ID does not prevent vacuum from removing that version.

`WithTimestamp(t)` opens the highest retained ID created at or before t. Creation precedes storage acknowledgement. Clocks can move backward. Both selectors open read-only handles and return `ErrNotFound` if no version qualifies.

## Verify a backup

Pause writes and maintenance, commit, save the version ID and close the writer. Copy the entire directory or prefix. Verify each version you need on the copy.

```go
reader, err := vecgo.Open(ctx, vecgo.Local(backupDir),
    vecgo.WithVersion(version), vecgo.WithVerification())
if err != nil {
    return err
}
defer reader.Close()
```

Use `ReadOnly()` to verify the latest publication. Compare `Stats().ManifestID` with the saved ID to catch an intact older backup.

Every open checks the pointer, manifest, segment headers, flat data, graph IDs and payload directories. Normally, graph reads are lazy and payloads are checked on demand. `WithVerification()` reads every referenced byte, including deleted rows. On a writer, it also checks newly stored segments and payloads before publishing them. Budget for the extra reads on commit and compaction. On `ErrCorrupt`, preserve the damaged copy and restore a known good one.

## Reclaim space

Configure `WithRetentionPolicy` on the writer. The zero policy keeps all history. A count of three keeps the latest three publications, including compactions. If you also set a duration, either rule can keep a version. The current version always survives.

### What would vacuum remove?

```go
policy := vecgo.RetentionPolicy{KeepVersions: 3}
plan, err := db.PreviewVacuum(ctx, policy)
if err != nil {
    return err
}
for _, v := range plan.Versions {
    if v.Reclaimable() {
        fmt.Println("expire version", v.ID)
    }
}
for _, file := range plan.Files {
    if file.Reclaimable() {
        fmt.Println("remove", file.Name)
    }
}
```

Preview checks file references and deletion history without reading segment bodies. For a gap in version numbers, Vecgo checks the first and last missing IDs directly. An unexpected manifest stops cleanup. These checks cannot detect every omitted version, so the store must return complete listings.

`db.Vacuum(ctx)` recomputes the plan using the writer’s policy. If deletion stops, fix the storage error and rerun vacuum.

Vacuum protects in-flight reads on its own handle. Close other readers and let their reads finish before removing versions they need. Reclaiming deleted data can require compaction followed by vacuum.

### Does vacuum erase the data?

**Vecgo does not guarantee physical erasure.** Vacuum removes unreferenced files or object keys. Retained versions, snapshots and backups may still contain the original bytes.

On [versioned S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/DeletingObjectVersions.html), deleting a key adds a delete marker. Older object versions can remain readable by S3 version ID. Configure their lifecycle separately from Vecgo retention.
