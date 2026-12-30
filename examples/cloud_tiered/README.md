# Remote storage

Run `go run ./examples/cloud_tiered` from the repository root. The program writes a record to an in-memory BlobStore, commits it and opens a second read-only handle. It prints the published payload and version. No bucket credentials are required.

For a real bucket, pass a configured [S3](../../blobstore/s3/) or [MinIO](../../blobstore/minio/) store to `vecgo.Remote`. Give the index a dedicated prefix and one writer.

By default each handle has a memory cache and a private disk cache. `WithCacheDir` selects the parent. Vecgo removes its private directory after Close and the last in-flight read. Use `WithDiskCacheSize(0)` to run with memory alone. Add `WithBlockCacheSize(0)` for direct storage reads.

Use `ListVersions` to find retained IDs. Reopen the reader to see a later commit. Coordinate [retention and vacuum](https://hupe1980.github.io/vecgo/guides/deployment/) with other readers.
