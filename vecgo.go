package vecgo

import (
	"context"
	"fmt"
	"log/slog"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/engine"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// DB is an open vector index. Close it when all readers and writers are done.
type DB struct {
	*engine.Engine
}

// Backend represents a storage backend for the vector database.
// Use Local() for filesystem storage or Remote() for cloud storage.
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

// Local opens storage under path. Use a separate directory for each index.
func Local(path string) Backend {
	return localBackend(path)
}

// Remote uses a blob store and a disposable local cache.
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
	return &DB{Engine: e}, nil
}

// InsertRecord inserts a record and returns its assigned ID.
func (db *DB) InsertRecord(ctx context.Context, rec Record) (ID, error) {
	return db.Insert(ctx, rec.Vector, rec.Metadata, rec.Payload)
}

// BatchInsertRecords inserts records in input order.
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
// cleanup with readers that may still use those versions.
func (db *DB) Vacuum(ctx context.Context) error {
	return db.Engine.Vacuum(ctx)
}

// NewRecord creates a new RecordBuilder for fluent record construction.
var NewRecord = model.NewRecord

// Option configures the engine.
type Option = engine.Option

// ID is the unique identifier for a vector.
type ID = model.ID

// Candidate represents a search result.
type Candidate = model.Candidate

// Record represents a single item to be inserted.
type Record = model.Record

// WriteBatch groups inserts and deletes for ApplyBatch.
type WriteBatch = engine.WriteBatch

// NewWriteBatch creates an empty batch.
func NewWriteBatch() *WriteBatch { return engine.NewWriteBatch() }

// ScanOption configures a record scan.
type ScanOption = engine.ScanOption

// WithScanFilter restricts a scan to records satisfying f.
func WithScanFilter(f *metadata.Filter) ScanOption { return engine.WithScanFilter(f) }

// Metric defines the distance comparison type.
type Metric = distance.Metric

// QuantizationType defines the vector quantization method.
type QuantizationType = quantization.Type

// Public error taxonomy (re-exported from engine).
var (
	// ErrPublicationUnknown requires reopening and checking the selected version before retrying.
	ErrPublicationUnknown = engine.ErrPublicationUnknown
	ErrNotFound           = engine.ErrNotFound
	ErrClosed             = engine.ErrClosed
	ErrInvalidArgument    = engine.ErrInvalidArgument
	ErrCorrupt            = engine.ErrCorrupt
	ErrIncompatibleFormat = engine.ErrIncompatibleFormat
	ErrBackpressure       = engine.ErrBackpressure
	ErrReadOnly           = engine.ErrReadOnly
)

var (
	WithDiskANNThreshold    = engine.WithDiskANNThreshold
	WithCompactionThreshold = engine.WithCompactionThreshold
	WithQuantization        = engine.WithQuantization
)

const (
	MetricL2     = distance.MetricL2
	MetricCosine = distance.MetricCosine
	MetricDot    = distance.MetricDot

	QuantizationTypeNone   = quantization.TypeNone
	QuantizationTypePQ     = quantization.TypePQ
	QuantizationTypeSQ8    = quantization.TypeSQ8
	QuantizationTypeRaBitQ = quantization.TypeRaBitQ
	QuantizationTypeINT4   = quantization.TypeINT4
)

// Create sets the dimension and metric for a new index.
func Create(dim int, metric Metric) Option {
	return func(e *engine.Engine) {
		engine.WithDimension(dim)(e)
		engine.WithMetric(metric)(e)
	}
}

// WithCacheDir sets the parent directory for a remote handle’s temporary cache.
func WithCacheDir(dir string) Option {
	return engine.WithCacheDir(dir)
}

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

// WithRefineFactor multiplies the candidate count before reranking.
// Use a finite value of at least one. Larger values increase search work.
func WithRefineFactor(factor float32) SearchOption {
	return engine.WithRefineFactor(factor)
}

// WithFilter sets a typed metadata filter for the search.
func WithFilter(filter *metadata.FilterSet) SearchOption {
	return engine.WithFilter(filter)
}

// WithExact scores every eligible vector at full precision.
func WithExact() SearchOption {
	return func(o *model.SearchOptions) { o.Exact = true }
}

// WithoutData omits metadata and payload. Add WithMetadata or WithPayload
// after it to include only the selected column.
func WithoutData() SearchOption {
	return func(o *model.SearchOptions) {
		o.IncludeMetadata = false
		o.IncludePayload = false
		o.IncludeVector = false
	}
}

// WithStats writes execution details to stats. Give each concurrent query
// its own destination. Use QueryStats.Explain for a readable summary.
func WithStats(stats *QueryStats) SearchOption {
	return func(o *model.SearchOptions) {
		o.Stats = stats
	}
}

// QueryStats provides detailed execution statistics for a search query.
// Use WithStats to collect these during a search.
type QueryStats = model.QueryStats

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

// MetricsObserver interfaces for observing engine metrics.
type MetricsObserver = engine.MetricsObserver

// CompactionConfig configures compaction.
type CompactionConfig = engine.CompactionConfig

// FlushConfig configures MemTable flushing.
type FlushConfig = engine.FlushConfig

// CompactionPolicy determines when to compact segments.
type CompactionPolicy = engine.CompactionPolicy

// RetentionPolicy defines rules for retaining old versions.
// Used with Vacuum() to control time-travel storage overhead.
type RetentionPolicy = engine.RetentionPolicy

// VacuumStats holds results of the vacuum operation.
type VacuumStats = engine.VacuumStats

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

// WithLexicalIndex indexes a string field for HybridSearch. Supply a fresh
// index per handle. Open rebuilds it from live records.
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

// WithBlockCacheSize sets the size of the block cache in bytes.
func WithBlockCacheSize(size int64) Option {
	return engine.WithBlockCacheSize(size)
}

// WithMemoryLimit sets the managed memory budget in bytes. The default is
// 1 GiB. Zero disables the budget. Total process memory can be higher.
func WithMemoryLimit(bytes int64) Option {
	return engine.WithMemoryLimit(bytes)
}

// WithNProbes sets the search budget for graph or partition searches.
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

// WithTimestamp opens the latest retained version at or before t for reading.
// Open fails if there is no such version.
func WithTimestamp(t time.Time) Option {
	return engine.WithTimestamp(t)
}

// WithVersion opens a retained manifest for reading. Use Stats().ManifestID
// to identify the published version of an open handle.
func WithVersion(v uint64) Option {
	return engine.WithVersion(v)
}
