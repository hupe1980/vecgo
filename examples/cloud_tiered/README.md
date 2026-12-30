# Remote storage

Run `go run ./examples/cloud_tiered` from the repository root. The program writes a record to an in-memory BlobStore, commits it and opens a second read-only handle. It prints the published payload and version. No bucket credentials are required.

For a real bucket, pass a configured [S3](../../blobstore/s3/) or [MinIO](../../blobstore/minio/) store to `vecgo.Remote`. Give the index a dedicated prefix and one writer. Remote reads use a per-open cache under a temporary directory. `WithCacheDir` selects its parent. Close releases this scratch space.

A reader selects a publication on open. Reopen to observe a later commit. Coordinate [retention and vacuum](https://hupe1980.github.io/vecgo/guides/deployment/) with other readers.
