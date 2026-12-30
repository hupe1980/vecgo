package vecgo

import (
	"context"
	"fmt"
	"log/slog"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/engine"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// DB is an open vector index. Close it when all readers and writers are done.
type DB struct {
	engine *engine.Engine
}

// Backend selects [Local] files or a [Remote] blob store.
type Backend interface {
	open(ctx context.Context, opts ...Option) (*engine.Engine, error)
}

// localBackend is a local filesystem backend.
type localBackend string

func (b localBackend) open(ctx context.Context, opts ...Option) (*engine.Engine, error) {
	return engine.OpenLocal(ctx, string(b), opts...)
}

// remoteBackend is a remote BlobStore backend (S3, MinIO or a custom BlobStore).
type remoteBackend struct {
	store blobstore.BlobStore
}

func (b remoteBackend) open(ctx context.Context, opts ...Option) (*engine.Engine, error) {
	return engine.OpenRemote(ctx, b.store, opts...)
}

// Local selects a directory dedicated to one index. Open resolves relative
// paths once. Keep the directory in place while the handle is in use.
func Local(path string) Backend {
	return localBackend(path)
}

// Remote uses a blob store with optional memory and disk caches.
func Remote(store blobstore.BlobStore) Backend {
	return remoteBackend{store: store}
}

// Open opens a database. Supply Create for a new index. Existing indexes
// load their dimension and metric from storage. Use one writer per index
// and check Commit before acknowledging writes.
func Open(ctx context.Context, backend Backend, opts ...Option) (*DB, error) {
	if backend == nil {
		return nil, fmt.Errorf("%w: missing backend", ErrInvalidArgument)
	}
	e, err := backend.open(ctx, opts...)
	if err != nil {
		return nil, err
	}
	return &DB{engine: e}, nil
}

// InsertRecord ignores rec.ID and returns the newly assigned ID.
func (db *DB) InsertRecord(ctx context.Context, rec Record) (ID, error) {
	return db.Insert(ctx, rec.Vector, rec.Metadata, rec.Payload)
}

// BatchInsertRecords ignores input IDs and returns new IDs in input order.
func (db *DB) BatchInsertRecords(ctx context.Context, records []Record) ([]ID, error) {
	vectors := make([][]float32, len(records))
	mds := make([]metadata.Document, len(records))
	payloads := make([][]byte, len(records))

	for i, rec := range records {
		vectors[i] = rec.Vector
		mds[i] = rec.Metadata
		payloads[i] = rec.Payload
	}

	return db.BatchInsert(ctx, vectors, mds, payloads)
}

// Vacuum removes expired versions and unreferenced segments. Coordinate
// cleanup with readers that may still use those versions. Vacuum does
// not guarantee physical erasure.
func (db *DB) Vacuum(ctx context.Context) error {
	return db.engine.Vacuum(ctx)
}

// SegmentID identifies a physical segment. Compaction replaces segment IDs.
type SegmentID = model.SegmentID

// SegmentInfo describes a published segment.
type SegmentInfo = manifest.SegmentInfo

// EngineStats summarizes a handle's current state.
type EngineStats = engine.EngineStats

// SegmentStats is the input to a compaction policy.
type SegmentStats = engine.SegmentStats

// CompactionTask describes a set of input segments and an output level.
type CompactionTask = engine.CompactionTask

// NoopMetricsObserver can be embedded to implement selected metric callbacks.
type NoopMetricsObserver = engine.NoopMetricsObserver

// DiskANNOptions configures graph construction during compaction.
type DiskANNOptions = engine.DiskANNOptions

// DefaultDiskANNOptions returns the graph builder defaults.
func DefaultDiskANNOptions() DiskANNOptions { return engine.DefaultDiskANNOptions() }

// Option configures the engine.
type Option = engine.Option

// ID is the unique identifier for a vector.
type ID = model.ID

// Candidate holds a match ID, score and any requested record fields.
type Candidate = model.Candidate

// Record holds an ID, vector, metadata and payload. Projected reads omit unrequested fields.
type Record = model.Record

// ScanOption configures a record scan.
type ScanOption = engine.ScanOption

// WithScanFilter adds predicates to the scan. Repeated filters are ANDed.
func WithScanFilter(f *metadata.FilterSet) ScanOption { return engine.WithScanFilter(f) }

// Metric defines the distance comparison type.
type Metric = distance.Metric

// QuantizationType defines the vector quantization method.
type QuantizationType = quantization.Type

// Public error taxonomy (re-exported from engine).
var (
	// ErrPublicationUnknown requires reopening and checking the selected version before retrying.
	ErrPublicationUnknown = engine.ErrPublicationUnknown
	// ErrLexicalUnavailable means a text mutation could not be confirmed.
	// Reopen with a fresh index to restore keyword and hybrid searches.
	ErrLexicalUnavailable = engine.ErrLexicalUnavailable
	ErrNotFound           = engine.ErrNotFound
	ErrIDExhausted        = engine.ErrIDExhausted
	ErrClosed             = engine.ErrClosed
	ErrInvalidArgument    = engine.ErrInvalidArgument
	ErrCorrupt            = engine.ErrCorrupt
	ErrIncompatibleFormat = engine.ErrIncompatibleFormat
	ErrBackpressure       = engine.ErrBackpressure
	ErrReadOnly           = engine.ErrReadOnly
)

// WithDiskANNThreshold sets the minimum eligible row count for L2 graph compaction.
func WithDiskANNThreshold(rows int) Option { return engine.WithDiskANNThreshold(rows) }

// WithCompactionThreshold sets the number of segments in one size tier
// that triggers automatic selection. The default is four.
func WithCompactionThreshold(count int) Option { return engine.WithCompactionThreshold(count) }

// WithQuantization selects an encoding for compacted segments.
func WithQuantization(kind QuantizationType) Option { return engine.WithQuantization(kind) }

const (
	MetricL2     = distance.MetricL2
	MetricCosine = distance.MetricCosine
	MetricDot    = distance.MetricDot

	QuantizationTypeNone     = quantization.TypeNone
	QuantizationTypePQ       = quantization.TypePQ
	QuantizationTypeSQ8      = quantization.TypeSQ8
	QuantizationTypeSignNorm = quantization.TypeSignNorm
	QuantizationTypeINT4     = quantization.TypeINT4
)

// Create sets the dimension and metric for a new index.
func Create(dim int, metric Metric) Option {
	return func(e *engine.Engine) {
		engine.WithDimension(dim)(e)
		engine.WithMetric(metric)(e)
	}
}

// WithCacheDir sets the parent for a remote handle’s private disk cache.
// It defaults to the system temporary directory. WithDiskCacheSize(0) skips it.
func WithCacheDir(dir string) Option {
	return engine.WithCacheDir(dir)
}

// WithVerification checks every segment and payload in the selected version
// before Open returns. It reads entire remote objects, including deleted rows.
// Writers also verify new segments and payloads before publishing them.
// Use it to validate a backup in trusted storage.
func WithVerification() Option { return engine.WithVerification() }

// ReadOnly rejects writes and maintenance. Remote reads may use local scratch space.
func ReadOnly() Option {
	return engine.ReadOnly()
}

// WithLogger sets the logger for the engine.
func WithLogger(l *slog.Logger) Option {
	return engine.WithLogger(l)
}

// WithSchema sets the metadata schema for the engine.
func WithSchema(schema metadata.Schema) Option {
	return engine.WithSchema(schema)
}

// SearchOption configures a search query.
type SearchOption = func(*model.SearchOptions)

// WithRefineFactor widens each segment’s candidate pool before reranking.
// Use a finite value of at least one. Larger values increase search work.
func WithRefineFactor(factor float32) SearchOption {
	return engine.WithRefineFactor(factor)
}

// WithFilter adds a metadata filter. Every supplied filter must match.
func WithFilter(filter *metadata.FilterSet) SearchOption {
	return engine.WithFilter(filter)
}

// WithExact scores every eligible vector at full precision.
func WithExact() SearchOption {
	return func(o *model.SearchOptions) { o.Exact = true }
}

// WithoutData requests IDs and scores. Add WithVector, WithMetadata or
// WithPayload after it to select individual fields.
func WithoutData() SearchOption {
	return func(o *model.SearchOptions) {
		o.IncludeMetadata = false
		o.IncludePayload = false
		o.IncludeVector = false
	}
}

// WithStats records query work on success and clears stats on error.
// Give each concurrent query its own destination. Call stats.Explain for a summary.
func WithStats(stats *QueryStats) SearchOption {
	return func(o *model.SearchOptions) {
		o.Stats = (*model.QueryStats)(stats)
	}
}

// QueryStats provides detailed execution statistics for a search query.
// Use WithStats to collect these during a search.
type QueryStats model.QueryStats

// Explain summarizes the search strategy, work and latency.
func (s *QueryStats) Explain() string { return (*model.QueryStats)(s).Explain() }

// SegmentQueryStats contains execution statistics for a single segment.
type SegmentQueryStats = model.SegmentQueryStats

// WithVector includes the vector in each result. Vectors are omitted by default.
func WithVector() SearchOption {
	return engine.WithVector()
}

// WithMetadata includes metadata in results. Enabled by default.
func WithMetadata() SearchOption {
	return engine.WithMetadata()
}

// WithPayload includes payloads in results. Enabled by default.
func WithPayload() SearchOption {
	return engine.WithPayload()
}

// MetricsObserver receives operation timings and resource measurements.
type MetricsObserver = engine.MetricsObserver

// CompactionConfig configures compaction.
type CompactionConfig = engine.CompactionConfig

// FlushConfig configures MemTable flushing.
type FlushConfig = engine.FlushConfig

// CompactionPolicy determines when to compact segments.
type CompactionPolicy = engine.CompactionPolicy

// RetentionPolicy selects versions to keep by count, age or both.
type RetentionPolicy = engine.RetentionPolicy

// VacuumPreview describes version and file retention at one instant.
type VacuumPreview = engine.VacuumPreview

// VersionRetention explains which rules keep a published version.
type VersionRetention = engine.VersionRetention

// FileRetention counts references from retained versions and active reads.
type FileRetention = engine.FileRetention

// PreviewVacuum evaluates a proposed policy against the current publication,
// including on read-only and historical handles. Vacuum always recomputes
// using the writer's configured policy. Coordinate other readers separately.
func (db *DB) PreviewVacuum(ctx context.Context, policy RetentionPolicy) (VacuumPreview, error) {
	return db.engine.PreviewVacuum(ctx, policy)
}

// WithRetentionPolicy configures which versions Vacuum keeps.
// The zero policy retains all published versions.
func WithRetentionPolicy(p RetentionPolicy) Option {
	return engine.WithRetentionPolicy(p)
}

// WithFlushConfig sets the flush configuration.
func WithFlushConfig(cfg FlushConfig) Option {
	return engine.WithFlushConfig(cfg)
}

// WithCompactionConfig sets the compaction configuration.
func WithCompactionConfig(cfg CompactionConfig) Option {
	return engine.WithCompactionConfig(cfg)
}

// WithLexicalIndex indexes a string field for [DB.TextSearch] and [DB.HybridSearch].
// Supply a fresh index per handle. Open rebuilds it from live records.
func WithLexicalIndex(idx lexical.Index, field string) Option {
	return engine.WithLexicalIndex(idx, field)
}

// WithCompactionPolicy sets the compaction policy.
func WithCompactionPolicy(policy CompactionPolicy) Option {
	return engine.WithCompactionPolicy(policy)
}

// WithMetricsObserver sets the metrics observer for the engine.
func WithMetricsObserver(observer MetricsObserver) Option {
	return engine.WithMetricsObserver(observer)
}

// WithBlockCacheSize sets the remote in-memory block cache size in bytes.
// The default is 256 MiB. Zero disables the memory tier.
func WithBlockCacheSize(size int64) Option {
	return engine.WithBlockCacheSize(size)
}

// WithDiskCacheSize sets the remote disk cache capacity in bytes.
// The default is 10 GiB. Zero disables disk caching and directory creation.
func WithDiskCacheSize(size int64) Option {
	return engine.WithDiskCacheSize(size)
}

// WithCacheBlockSize sets the read block size for both remote caches in bytes.
// Zero selects the default of 4 MiB. Smaller blocks reduce overfetch on sparse reads.
func WithCacheBlockSize(size int64) Option {
	return engine.WithCacheBlockSize(size)
}

// WithMemoryLimit sets the managed memory budget in bytes. The default is
// 1 GiB. Zero disables the budget. Total process memory can be higher.
func WithMemoryLimit(bytes int64) Option {
	return engine.WithMemoryLimit(bytes)
}

// WithNProbes sets graph breadth or the initial number of flat partitions.
// A flat search can visit more partitions to fill its candidate pool.
// Zero uses the engine default. Exact scans ignore this option.
func WithNProbes(n int) SearchOption {
	return engine.WithNProbes(n)
}

// WithDimension sets the vector dimension.
func WithDimension(dim int) Option {
	return engine.WithDimension(dim)
}

// WithMetric sets the distance metric.
func WithMetric(m Metric) Option {
	return engine.WithMetric(m)
}

// WithTimestamp opens the highest retained version ID with CreatedAt <= t.
// Creation precedes the storage acknowledgement. Use WithVersion for replay.
// A zero time is invalid. No matching publication returns ErrNotFound.
func WithTimestamp(t time.Time) Option {
	return engine.WithTimestamp(t)
}

// WithVersion opens a retained publication for reading. Use a positive ID
// from CommitVersion, ListVersions or Stats on the same database.
func WithVersion(v uint64) Option {
	return engine.WithVersion(v)
}

// WithScanFields selects fields to copy. Repeated selections combine.
// Use IDField alone for IDs. Omitting fields returns full records.
func WithScanFields(fields ...Field) ScanOption { return engine.WithScanFields(fields...) }

// Field selects a column for Get, GetMany or Scan. Every returned record includes its ID.
type Field = engine.Field

const (
	IDField       = engine.IDField
	VectorField   = engine.VectorField
	MetadataField = engine.MetadataField
	PayloadField  = engine.PayloadField
)
