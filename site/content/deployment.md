+++
title = "Publish and retain data"
description = "Commit publishes inserts and deletions as a version. Use one writer per directory or bucket prefix. Retain versions for historical reads and reclaim space with Vacuum."
path = "guides/deployment"
weight = 70

[extra]
nav = "Storage and recovery"
group = "Operate"
+++

## Coordinate storage

Use a dedicated local directory or bucket prefix. Give it one writer. The application must coordinate writers, readers and cleanup across processes. A BlobStore needs atomic replacement of individual objects, read-after-write visibility and complete listings. A failed write must be finished before its object name can be reused. Use a trusted store. Checksums only detect accidental damage.

A remote handle accepts a BlobStore such as the [S3 adapter](https://github.com/hupe1980/vecgo/tree/main/blobstore/s3) or [MinIO adapter](https://github.com/hupe1980/vecgo/tree/main/blobstore/minio). Allow local scratch space for its per-open cache, including on read-only deployments. Close the handle to release that cache. See [the in-memory remote demo](https://github.com/hupe1980/vecgo/tree/main/examples/cloud_tiered).

## Publish a version

Check the error from every write. Call `db.Commit(ctx)` before reporting success. For a confirmed failure before replacing `CURRENT`, the handle retains pending rows. Retry Commit on that handle. Repeating Insert can create duplicates.

If `errors.Is(err, vecgo.ErrPublicationUnknown)` is true, a write may still be in flight. The handle blocks further changes. Close it and wait until all writes have settled. Reopen and check the published version and record IDs before replaying missing work. Close does not flush. A crash can lose unpublished data.

If `CURRENT` is missing alongside index files, opening returns `ErrCorrupt`. Preserve the directory or prefix. Restore a verified backup, or rebuild from source records in a fresh location. An interrupted first publication can leave staging files that look like lost history.

Reopen a read-only handle to select a newer publication. `WithVersion(id)` selects a published ID. `WithTimestamp(t)` selects the latest retained version published at or before t. The [time travel example](https://github.com/hupe1980/vecgo/tree/main/examples/time_travel) reads a record deleted by a later commit.

## Read an earlier version

Save `db.Stats().ManifestID` after a successful commit to identify a published version. Compaction can also advance that number.

```go
reader, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(version))
if err != nil {
    return err
}
defer reader.Close()
record, err := reader.Get(ctx, id)
```

Historical handles reject writes, compaction and vacuum. A later deletion leaves the record visible in the retained version.

## Reclaim space

Configure retention on the writer and call `db.Vacuum(ctx)` during a coordinated maintenance window. For example, `vecgo.WithRetentionPolicy(vecgo.RetentionPolicy{KeepVersions: 3})` retains the newest three publications, including the current one. Compaction publications count. With a duration as well, a version survives if either rule keeps it. The zero policy keeps all history.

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

Preview reads the latest published inventory even on a historical handle. It checks manifest structure and file listings. It does not read every vector or verify every payload. `Vacuum` recomputes the plan using the writer’s policy. If deletion is interrupted, resolve the storage error and rerun vacuum.

A scan keeps its input segments alive across compaction and vacuum on the same handle. Another vacuum can reclaim them after iteration ends. Close independent readers before removing their versions. Physical removal may require compaction followed by vacuum. Keep independent backups. For a consistent copy, quiesce maintenance and writes, commit, close the writer, copy the complete storage prefix and verify the copy by opening it read-only.
