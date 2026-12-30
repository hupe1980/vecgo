# Changelog

## [0.5.0](https://github.com/hupe1980/vecgo/compare/v0.4.0...v0.5.0) · 2026-12-30

Existing v0.4.0 indexes use the same storage format and open directly.

### Breaking changes

- `metadata.NewFilterSet` copies its inputs. Replace access to `Filters` with `Len()` and `At(i)`. Build a new set to change a condition. JSON decoding requires a `Filters` array. Use `{"Filters":[]}` to clear it.
- `WithBlockCacheSize(0)` disables the remote memory cache. Omit it for 256 MiB.
- Local blob keys must be canonical slash-separated relative paths. The `.vecgo-tmp-` prefix is reserved for pending writes.

### Added

- `Replace` swaps a live record for a complete revision with a fresh ID. A failed edit leaves the original visible.
- `SearchIDs` ranks a supplied set of IDs exactly, with optional metadata filters and field selection.
- `WithDiskCacheSize(0)` skips local cache files. `WithCacheBlockSize(n)` controls the block size for both tiers.
- `WithVerification()` also reads back new graphs and payloads before publication.

### Performance and fixes

- Flat segments compare posting counts for lists, ranges and equalities. `ScalarChoices(i)` exposes prepared choices without copying the list.
- Searches skip fully deleted segments and share deletion checks across readers. Failed searches clear statistics. Reads reject incomplete batches and invalid projected vectors or scores.
- Failed inserts leave active rows unchanged. Compaction preserves publication capacity for pending edits and groups adjacent reads of remote graph rows.
- Disk hits check length and CRC32C before reuse. Cancellation between publication writes stays retryable.
- Local stores keep their original path across working-directory changes and list nested objects. Vacuum checks for omitted manifests at the boundaries of gaps in version history.

## [0.4.0](https://github.com/hupe1980/vecgo/compare/v0.3.0...v0.4.0) · 2026-12-30

**Indexes created with v0.3.0 keep working.** Both releases use storage format 6.

### Search

- `TextSearch` ranks keywords without a query vector. Custom indexes can implement `lexical.FilteredIndex` to apply filters before the cutoff.
- BM25 splits on Unicode whitespace, ignores blank documents and scores repeated terms once with their combined weight.
- Approximate search rescores each segment’s candidates with full vectors before merging. Active dot-product searches scan directly. Fixed graph traversal, reciprocal pruning and short candidate lists.
- Text indexing snapshots batch inputs. After a failed deletion or rollback, keyword and hybrid queries return `ErrLexicalUnavailable`. Reopen with a fresh index to recover.

### Versions and recovery

- `CommitVersion` returns the ID confirmed by the commit. `ListVersions` reports retained IDs, creation times, live rows and segment counts. Timestamp lookups stop at the newest eligible version.
- Fixed a commit that could omit accepted rows after an allocation failure. Flush and compaction reject unexpected row counts. Ambiguous publication failures block further writes.
- Vacuum checks shared segment references and deletion history before removal. New flat and graph headers record whether a payload file is required.
- S3 and MinIO check byte ranges and any object validators supplied at open. Transfer errors survive the final read and close. Both adapters reject malformed listing entries.

### Performance

- Concurrent partial reads can share one cold block fetch. Cache entries are isolated by open object. Publishing metadata skips cache invalidation.
- ID-only lookups and unfiltered ID scans skip data files. `BatchSearch` keeps parallel workers with `WithStats`.
- Fixed arm64 graph prefetch hints and reduced scratch and adjacency allocations during graph traversal and construction.

## [0.3.0](https://github.com/hupe1980/vecgo/compare/v0.2.0...v0.3.0) · 2026-12-30

### Breaking changes

- **Storage format 6 requires a rebuild in a fresh directory or bucket prefix.** Keep the original index until you have verified the new copy.
- `BatchDelete` returns the completed count and an error. `ApplyBatch` returns one ID per completed operation, zero for deletes. Use `batch.DiscardPrefix(len(ids))` before retrying the suffix on the same handle.
- `Get(ctx, id, fields...)` accepts optional fields. Two-argument calls still work. Update interfaces and method values to accept `...vecgo.Field`.

### Reads and recovery

- Select fields with `Get`, `GetMany` and `WithScanFields`. Use `IDField` for keys alone. Scans yield ascending IDs and evaluate filters before fetching payloads.
- Lookups and searches release the engine read lock before fetching selected fields. `GetMany` fetches each distinct row once and returns independent copies. Vacuum protects files in use by reads on the same handle.
- Scans share unchanged location pages. Compaction releases obsolete locations. Remote flat segments open in one stream. Segments without payloads omit the payload file.
- Open checks the publication pointer, segment headers, graph IDs, flat data and payload directories. Reads check individual payloads. Use `WithVerification()` to check all referenced data on open. Compaction checks inputs before rewriting them.
- Fixed extreme ID lookups, counter exhaustion, partial remote reads and cancellation during reads and bulk writes.

### Rebuilding for format 6

1. Keep the existing index and its matching binary. Stop writes and commit. Use the original records or export the desired version with the previous release’s `Scan`.
2. Create a fresh directory or bucket prefix with the same dimension and metric. Import and commit. IDs are assigned again, so update external references using an application key.
3. Reopen with `ReadOnly()` and `WithVerification()`. Compare counts, payloads and representative searches before switching. Keep the old copy for historical versions.

## [0.2.0](https://github.com/hupe1980/vecgo/compare/v0.1.0...v0.2.0) · 2026-12-30

### Breaking changes

- **Manifest format 5 removes unused field statistics. Rebuild older indexes from original records in a fresh directory or bucket prefix.** Verify record counts, payloads and representative searches before switching readers.
- Select encodings with `WithQuantization`. Use `QuantizationTypeSignNorm` for the sign-and-norm encoding previously labeled RaBitQ. Removed duplicate graph options, `SegmentInfo.Stats` and `VacuumStats`.
- `DB` exposes its methods directly. Use public aliases such as `vecgo.SegmentID` and `vecgo.CompactionTask` for policies.
- `WithScanFilter` takes a `*metadata.FilterSet`. Repeated filters combine with AND. Range filters require numbers and substring filters require strings.
- Writes reject invalid metadata, nonfinite floats, arrays nested beyond 64 levels and unsafe L2 or dot magnitudes. Empty payloads read back as nil.
- Custom lexical indexes must accept deletion of absent IDs, including cleanup after a failed addition.

### Added

- `GetMany` reads records from one view in request order with optional vector, metadata and payload projections.
- `PreviewVacuum` shows version decisions, retained files and active scan pins.
- A replayable filtered-search workload measures recall, latency, allocations and backend reads. `just simd-check` verifies assembly and Go declarations against their C sources.

### Performance

- Active shards allocate graph and vector capacity on demand. The flush estimate includes payload bytes.
- Graph construction reuses a bounded candidate list. Remote traversal reuses read buffers and PQ lookup tables. Text index recovery reads live metadata without requesting payloads.

### Fixed

- A small memory budget could admit an insert but prevent every subsequent commit. Close cancels stalled automatic flushes on context-aware stores.
- Hybrid search freezes predicates across both rankings. BM25 and rank fusion select winners before rounding. Exact top-k ties use ascending IDs.
- PQ scoring handles fewer than 256 centroids. Short graph traversals retry the segment exactly. SQ8 preserves narrow ranges through reopen.
- Flat search intersects numeric bounds in any order. Array keys are length-prefixed. Decoding clears stale metadata keys. Batches, records and scan predicates own their inputs.
- Vacuum validates listings and the current publication before deletion and respects local scan pins. Missing pointers prevent implicit reinitialization. Uncertain publication blocks further writes.
- Large documents survive commit and reopen. Open rejects inconsistent payload tables and distinguishes a missing version from a broken head. Failed compaction cannot redirect a deletion through a stale cached ID.
- Threshold statistics count returned hits. Hybrid search reports strategy independently of detailed statistics. SIMD dispatch checks instruction requirements and argument widths.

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
