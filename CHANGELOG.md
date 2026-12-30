# Changelog

## [0.1.0](https://github.com/hupe1980/vecgo/compare/v0.0.15...v0.1.0) · 2026-12-30

### Breaking changes

- Go 1.26 or newer is required.
- Storage uses manifest format 4 and DiskANN format 3. **Rebuild older indexes from the original records in a new directory or bucket prefix.** Verify record counts, payloads and representative searches before switching readers.
- Use one writer per index. The DynamoDB commit adapter was removed because it could not protect writes to shared segment names. S3 uploads use the AWS SDK transfer manager and no longer expose `LeavePartsOnError`.
- Use `metadata.FromAny` for values and `metadata.FromMap` for documents. They replace `NewValue` and `DocumentFromAny`. Unsigned inputs must fit in an int64.
- Replace `WithPreFilter` and `WithSelectivityCutoff` with `WithFilter`. The engine selects the execution path. Filtered retrieval scores eligible vectors at full precision.
- Removed the unsupported BQ and OPQ configuration options. Inspect `QueryStats.SegmentStats` for actual search paths and encodings. Previous selectivity estimates and unused timing fields were removed.

### Added

- `WithExact()` for exhaustive vector scoring and per-segment reasons in `QueryStats`.
- Public `NewWriteBatch` and `WithScanFilter` helpers.
- `ErrNotFound` for missing records and `ErrPublicationUnknown` for an uncertain commit. If publication is uncertain, close the handle, reopen and inspect published IDs before replaying writes.
- A searchable Zola documentation site, an interactive nearest-neighbor example and a tested Go quickstart.

### Fixed

- Commits preserve deletion-only changes. Failed staging writes can be retried without reinserting records. Reopening and compaction preserve record IDs, payload alignment and historical visibility.
- Local, cached and memory-backed blob reads handle invalid ranges and cancellation consistently. DiskANN checksum verification also covers streamed reads.
- Read-only handles reject batch changes and maintenance. Vacuum protects retained versions and can retry interrupted cleanup.
- Dot and cosine searches now rank larger similarities first on the active graph. Hybrid queries apply filters and deletions before fusion and break equal scores by ID.
- Mixed numeric predicates preserve integer precision. Multiple conditions on one key work across active, flat and graph layouts. Returned records own their data.

### Performance

- Small active tables avoid graph traversal when the default budget covers the average shard. Flat segments use sorted numeric ranges and discrete postings to limit scoring.
- Filtered hybrid queries test stored metadata directly. BM25 skips eligibility checks when the score and ID cannot enter the top results.
- Graph construction samples initial neighbors without shuffling the entire corpus per row. Batch search uses bounded concurrency.

## [0.0.15](https://github.com/hupe1980/vecgo/tree/v0.0.15) · 2026-01-19

- Added batch fetching into reusable buffers, revised memory acquisition and extended multipart upload support in the S3 adapter.

[Earlier tags](https://github.com/hupe1980/vecgo/tags)
