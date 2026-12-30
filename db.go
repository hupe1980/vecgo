package vecgo

import (
	"context"
	"iter"

	"github.com/hupe1980/vecgo/internal/engine"
	"github.com/hupe1980/vecgo/metadata"
)

// Scan yields owned records in ascending ID order from one view taken at
// iteration start. Callbacks can write, commit, vacuum or close the handle.
// An active scan retains its view until iteration stops.
func (db *DB) Scan(ctx context.Context, opts ...ScanOption) iter.Seq2[*Record, error] {
	return db.engine.Scan(ctx, opts...)
}

// Get returns an owned record or ErrNotFound for an absent ID. With no
// fields it returns every column. IDField alone checks membership in the
// current view without reading a segment.
func (db *DB) Get(ctx context.Context, id ID, fields ...Field) (rec *Record, err error) {
	return db.engine.Get(ctx, id, fields...)
}

// VersionInfo describes a retained publication. CreatedAt is assigned
// while staging the manifest, before storage acknowledges the commit.
type VersionInfo = engine.VersionInfo

// ListVersions returns retained publications newest first. Zero lists all.
// Negative limits return ErrInvalidArgument. Errors return no partial results.
// Even on a historical handle it starts at the current storage head.
// A limit of one skips listing older manifests. No data files are read.
// Coordinate vacuum before reopening a result with WithVersion.
func (db *DB) ListVersions(ctx context.Context, limit int) ([]VersionInfo, error) {
	return db.engine.ListVersions(ctx, limit)
}

// Stats reports the current state of this handle.
func (db *DB) Stats() EngineStats {
	return db.engine.Stats()
}

// Close stops new requests without committing pending writes. In-flight
// reads keep their storage alive until they finish.
func (db *DB) Close() error {
	return db.engine.Close()
}

// CacheStats returns combined memory and disk cache hits and misses.
func (db *DB) CacheStats() (hits, misses int64) {
	return db.engine.CacheStats()
}

// SegmentInfo returns the published segment inventory.
func (db *DB) SegmentInfo() []SegmentInfo {
	return db.engine.SegmentInfo()
}

// DebugInfo returns a diagnostic summary for this handle.
func (db *DB) DebugInfo() string {
	return db.engine.DebugInfo()
}

// Compact merges the selected published segments into a new version.
func (db *DB) Compact(ids []SegmentID, level int) error {
	return db.engine.Compact(ids, level)
}

// CompactWithContext merges selected segments and supports cancellation.
func (db *DB) CompactWithContext(ctx context.Context, ids []SegmentID, level int) (err error) {
	return db.engine.CompactWithContext(ctx, ids, level)
}

// Search returns up to k owned candidates, best first. WithExact ranks all eligible records.
func (db *DB) Search(ctx context.Context, q []float32, k int, opts ...SearchOption) ([]Candidate, error) {
	return db.engine.Search(ctx, q, k, opts...)
}

// SearchIDs ranks only the supplied live IDs using full vectors. A filter
// narrows the selection further. Zero, missing and repeated IDs are ignored.
// An empty list returns no results. Equal scores sort by ascending ID.
func (db *DB) SearchIDs(ctx context.Context, q []float32, ids []ID, k int, opts ...SearchOption) ([]Candidate, error) {
	return db.engine.SearchIDs(ctx, q, ids, k, opts...)
}

// SearchIter iterates over a completed search. Breaking early stops delivery.
func (db *DB) SearchIter(ctx context.Context, q []float32, k int, opts ...SearchOption) iter.Seq2[Candidate, error] {
	return db.engine.SearchIter(ctx, q, k, opts...)
}

// BatchSearch returns one result slice per query in input order. WithStats
// reports the final input on success and is cleared on failure or empty input.
func (db *DB) BatchSearch(ctx context.Context, queries [][]float32, k int, opts ...SearchOption) ([][]Candidate, error) {
	return db.engine.BatchSearch(ctx, queries, k, opts...)
}

// SearchThreshold returns up to maxResults matches. The inclusive cutoff
// is a minimum similarity for dot and cosine or a maximum squared L2 distance.
func (db *DB) SearchThreshold(ctx context.Context, q []float32, threshold float32, maxResults int, opts ...SearchOption) ([]Candidate, error) {
	return db.engine.SearchThreshold(ctx, q, threshold, maxResults, opts...)
}

// TextSearch returns up to k keyword matches in index order with the index's
// scores. Configure WithLexicalIndex at open. Filters and projections work
// as in Search. No query vector is required.
func (db *DB) TextSearch(ctx context.Context, text string, k int, opts ...SearchOption) ([]Candidate, error) {
	return db.engine.TextSearch(ctx, text, k, opts...)
}

// HybridSearch combines keyword and vector rankings by reciprocal rank fusion.
// Higher scores rank first. Use a nonnegative rrfK, typically 60.
// Configure [WithLexicalIndex] at open.
func (db *DB) HybridSearch(ctx context.Context, q []float32, text string, k, rrfK int, opts ...SearchOption) (rows []Candidate, err error) {
	return db.engine.HybridSearch(ctx, q, text, k, rrfK, opts...)
}

// ApplyBatch validates the entire batch, then runs it in order. It returns
// one slot per completed operation, including zero for each deletion. On
// error, len(ids) is the completed prefix on this handle. A background
// flush can publish that prefix. The batch itself is unchanged.
func (db *DB) ApplyBatch(ctx context.Context, batch *WriteBatch) ([]ID, error) {
	if batch == nil {
		return nil, ErrInvalidArgument
	}
	return db.engine.ApplyBatch(ctx, batch.ops)
}

// Commit publishes pending writes. After [ErrPublicationUnknown], wait for
// outstanding writes to settle, reopen and check which changes were published.
func (db *DB) Commit(ctx context.Context) error {
	return db.engine.Commit(ctx)
}

// CommitVersion commits pending changes and returns the published version.
// With no pending changes it returns the current version, or zero if nothing
// has been published. Any error returns zero. The ID does not pin history.
// Coordinate retention before reopening with WithVersion.
func (db *DB) CommitVersion(ctx context.Context) (uint64, error) {
	return db.engine.CommitVersion(ctx)
}

// Insert adds a vector and optional metadata and payload. Commit to persist the assigned ID.
func (db *DB) Insert(ctx context.Context, vec []float32, doc metadata.Document, payload []byte) (id ID, err error) {
	return db.engine.Insert(ctx, vec, doc, payload)
}

// Replace atomically retires old and inserts a complete record with a fresh ID.
// It returns ErrNotFound if old is no longer live. Nil metadata or payload
// leaves that field empty in the new record. Earlier versions keep their data.
// A failed edit leaves the live set unchanged. Commit to publish the change.
func (db *DB) Replace(ctx context.Context, old ID, vec []float32, doc metadata.Document, payload []byte) (ID, error) {
	return db.engine.Replace(ctx, old, vec, doc, payload)
}

// BatchInsert makes the group visible together and returns IDs in input
// order. On error no new record is visible, though IDs may be consumed.
// Optional metadata and payload slices must match the vector count.
func (db *DB) BatchInsert(ctx context.Context, vectors [][]float32, mds []metadata.Document, payloads [][]byte) ([]ID, error) {
	return db.engine.BatchInsert(ctx, vectors, mds, payloads)
}

// BatchInsertDeferred skips graph construction during import. Queries scan active rows until they are flushed.
func (db *DB) BatchInsertDeferred(ctx context.Context, vectors [][]float32, mds []metadata.Document, payloads [][]byte) ([]ID, error) {
	return db.engine.BatchInsertDeferred(ctx, vectors, mds, payloads)
}

// Delete hides an ID from the live view. Commit to publish the deletion.
// Retained versions can still contain the record.
func (db *DB) Delete(ctx context.Context, id ID) (err error) {
	return db.engine.Delete(ctx, id)
}

// BatchDelete returns the number of completed requests, including misses.
// On error, ids[n:] is the unfinished suffix. Commit to publish deletions.
func (db *DB) BatchDelete(ctx context.Context, ids []ID) (int, error) {
	return db.engine.BatchDelete(ctx, ids)
}

// GetMany reads one view in input order. Missing IDs have nil slots. Each
// occurrence owns its data. Omit fields for full records or pass the fields
// to copy. On failure it returns no partial results.
func (db *DB) GetMany(ctx context.Context, ids []ID, fields ...Field) ([]*Record, error) {
	return db.engine.GetMany(ctx, ids, fields...)
}
