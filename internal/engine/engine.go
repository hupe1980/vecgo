package engine

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"maps"
	"math"
	"os"
	"reflect"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/hupe1980/vecgo/internal/fs"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/pk"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/resource"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/internal/segment/memtable"
	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// RetentionPolicy defines rules for retaining old versions.
type RetentionPolicy struct {
	// KeepVersions is the minimum number of recent versions to keep.
	KeepVersions int
	// KeepDuration is the minimum duration of history to keep.
	KeepDuration time.Duration
}

// Engine is the main entry point for the vector database.
type Engine struct {
	maintenance  chan struct{} // Serializes manifest publication, vacuum and shutdown.
	cacheRoot    string
	dirtyDeletes bool

	mu               sync.RWMutex
	dir              string
	store            blobstore.BlobStore
	dim              int
	metric           distance.Metric
	quantizationType quantization.Type

	manifest *manifest.Manifest
	pkIndex  *pk.Index
	lsn      atomic.Uint64
	// nextID is the next auto-increment ID to assign.
	nextID atomic.Uint64

	current  atomic.Pointer[Snapshot]
	scanPins map[*Snapshot]int

	invalidSelector bool
	optionError     error
	targetVersion   uint64    // If > 0, engine is read-only at this version
	targetTimestamp time.Time // Latest retained version at or before this time
	retentionPolicy RetentionPolicy

	tombstones map[model.SegmentID]*VersionedTombstones

	policy        CompactionPolicy
	compactionCh  chan struct{}
	closeCh       chan struct{}
	cancelWorkers context.CancelFunc
	wg            sync.WaitGroup

	metrics MetricsObserver

	resourceController *resource.Controller
	blockCache         cache.BlockCache
	blockCacheSize     int64
	// blockCacheBlockSize is the size of blocks in the block cache.
	// Larger blocks (e.g. 1MB) are better for high-latency stores like S3.
	blockCacheBlockSize int64

	diskCache          cache.BlockCache
	diskCacheDir       string
	diskCacheSize      int64
	diskCacheBlockSize int64

	compactionConfig   CompactionConfig
	flushConfig        FlushConfig
	flushCh            chan struct{}
	closed             atomic.Bool
	publicationUnknown atomic.Bool

	lexicalIndex lexical.Index
	lexicalField string

	isCloud   bool
	readOnly  bool // Reject mutations and maintenance
	dimSet    bool
	metricSet bool

	schema metadata.Schema

	fs     fs.FileSystem
	logger *slog.Logger
}

// FlushConfig holds configuration for automatic flushing.
type FlushConfig struct {
	// MaxMemTableSize is the maximum size of the MemTable in bytes before a flush is triggered.
	// If 0, defaults to 64MB.
	MaxMemTableSize int64
}

// CompactionConfig holds configuration for compaction.
type CompactionConfig struct {
	// DiskANNThreshold is the number of rows at which L2 compaction can build a graph.
	// If 0, defaults to 10000.
	DiskANNThreshold int

	DiskANNOptions DiskANNOptions
}

// DiskANNOptions controls graph construction. Zero values select defaults.
// Select the encoding with WithQuantization.
type DiskANNOptions struct {
	R            int     // Maximum neighbors per vertex.
	L            int     // Candidate list size during construction.
	Alpha        float32 // Pruning multiplier, at least one.
	PQSubvectors int     // Must divide the vector dimension.
	PQCentroids  int     // At most 256 for byte codes.
}

// DefaultDiskANNOptions returns graph construction defaults.
func DefaultDiskANNOptions() DiskANNOptions {
	o := diskann.DefaultOptions()
	return DiskANNOptions{R: o.R, L: o.L, Alpha: o.Alpha, PQCentroids: o.PQCentroids}
}

// Option defines a configuration option for the Engine.
type Option func(*Engine)

// WithLogger sets the logger for the engine.
func WithLogger(l *slog.Logger) Option {
	return func(e *Engine) {
		e.logger = l
	}
}

// WithResourceController sets the resource controller for the engine.
func WithResourceController(rc *resource.Controller) Option {
	return func(e *Engine) {
		e.resourceController = rc
	}
}

// WithMemoryLimit sets the memory limit for the engine in bytes.
// If set to 0, memory is unlimited.
func WithMemoryLimit(bytes int64) Option {
	return func(e *Engine) {
		if bytes < 0 {
			e.optionError = fmt.Errorf("%w: negative limit", ErrInvalidArgument)
			return
		}
		e.resourceController = resource.NewController(resource.Config{
			MemoryLimitBytes: bytes,
		})
	}
}

// WithMetricsObserver sets the metrics observer for the engine.
func WithMetricsObserver(observer MetricsObserver) Option {
	return func(e *Engine) {
		if !nilInterface(observer) {
			e.metrics = observer
		}
	}
}

// WithCompactionPolicy sets the compaction policy used by the background loop.
// If unset, the engine uses a default size-tiered policy.
func WithCompactionPolicy(policy CompactionPolicy) Option {
	return func(e *Engine) {
		if !nilInterface(policy) {
			e.policy = policy
		}
	}
}

// WithCompactionThreshold sets the segment-count threshold for the default
// size-tiered compaction policy.
func WithCompactionThreshold(threshold int) Option {
	return func(e *Engine) {
		if threshold < 0 {
			e.optionError = fmt.Errorf("%w: negative limit", ErrInvalidArgument)
			return
		}
		if threshold > 0 {
			e.policy = &BoundedSizeTieredPolicy{Threshold: threshold}
		}
	}
}

// WithDiskANNThreshold sets the number of vectors required to build a DiskANN segment.
// Segments smaller than this will use a Flat (IVF) index.
func WithDiskANNThreshold(threshold int) Option {
	return func(e *Engine) {
		e.compactionConfig.DiskANNThreshold = threshold
	}
}

// Public options can carry a typed nil through a non-nil interface.
func nilInterface(value any) bool {
	v := reflect.ValueOf(value)
	switch v.Kind() {
	case reflect.Invalid:
		return true
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return v.IsNil()
	}
	return false
}

// WithLexicalIndex sets the lexical index and the metadata field to index.
func WithLexicalIndex(idx lexical.Index, field string) Option {
	return func(e *Engine) {
		if nilInterface(idx) || field == "" || e.lexicalIndex != nil {
			e.optionError = fmt.Errorf("%w: expected one lexical index and a nonempty field", ErrInvalidArgument)
			return
		}
		e.lexicalIndex = idx
		e.lexicalField = field
	}
}

// WithSchema sets the metadata schema for the engine.
func WithSchema(schema metadata.Schema) Option {
	return func(e *Engine) {
		e.schema = maps.Clone(schema)
	}
}

// WithCompactionConfig sets the compaction configuration.
func WithCompactionConfig(cfg CompactionConfig) Option {
	return func(e *Engine) {
		e.compactionConfig = cfg
	}
}

// WithFlushConfig sets the flush configuration.
func WithFlushConfig(cfg FlushConfig) Option {
	return func(e *Engine) {
		e.flushConfig = cfg
	}
}

// WithFileSystem sets the file system for the engine.
// This is primarily used for testing and fault injection.
func WithFileSystem(fs fs.FileSystem) Option {
	return func(e *Engine) {
		e.fs = fs
	}
}

// WithBlockCacheSize sets the size of the block cache in bytes.
// If 0, defaults to 256MB.
func WithBlockCacheSize(size int64) Option {
	return func(e *Engine) {
		e.blockCacheSize = size
	}
}

// WithBlockCacheBlockSize sets the size of blocks in the block cache.
// Defaults to 4KB (4096 bytes). For S3/Cloud stores, use 1MB+.
func WithBlockCacheBlockSize(size int64) Option {
	return func(e *Engine) {
		e.blockCacheBlockSize = size
	}
}

// WithDiskCache enables a secondary disk-based cache.
// dir: directory to store cache files.
// size: maximum size in bytes.
// blockSize: size of blocks on disk (e.g. 1MB or 4MB).
func WithDiskCache(dir string, size, blockSize int64) Option {
	return func(e *Engine) {
		e.diskCacheDir = dir
		e.diskCacheSize = size
		e.diskCacheBlockSize = blockSize
	}
}

// WithCacheDir sets the local directory for caching remote data.
// Only applicable when opening a remote store.
func WithCacheDir(dir string) Option {
	return func(e *Engine) {
		if e.isCloud {
			e.dir = dir
		}
	}
}

// WithVersion opens the database at a specific version ID (Time Travel).
// The engine will be in Read-Only mode.
func WithVersion(v uint64) Option {
	return func(e *Engine) {
		e.invalidSelector = e.invalidSelector || v == 0
		e.targetVersion = v
		e.readOnly = true
	}
}

// WithQuantization selects an encoding for compaction. SQ8 uses flat segments.
// PQ, INT4 and SignNorm apply to L2 graph segments.
func WithQuantization(t quantization.Type) Option {
	return func(e *Engine) {
		e.quantizationType = t
	}
}

// WithTimestamp selects the latest retained version at or before t for reading.
func WithTimestamp(t time.Time) Option {
	return func(e *Engine) {
		e.invalidSelector = e.invalidSelector || t.IsZero()
		e.targetTimestamp = t
		e.readOnly = true
	}
}

// WithRetentionPolicy sets the retention policy for vacuuming/compaction.
func WithRetentionPolicy(p RetentionPolicy) Option {
	return func(e *Engine) {
		e.retentionPolicy = p
	}
}

// ReadOnly rejects writes and maintenance. Remote reads may use local scratch space.
func ReadOnly() Option {
	return func(e *Engine) {
		e.readOnly = true
	}
}

// WithDimension sets the vector dimension for the engine.
// Required when creating a new index.
func WithDimension(dim int) Option {
	return func(e *Engine) {
		e.dim = dim
		e.dimSet = true
	}
}

// WithMetric sets the distance metric for the engine.
// Required when creating a new index.
func WithMetric(m distance.Metric) Option {
	return func(e *Engine) {
		e.metric = m
		e.metricSet = true
	}
}

// OpenLocal opens or creates an Engine using local storage.
// If dim/metric are not provided via options, they are loaded from an existing manifest.
// The ctx parameter is used for initialization I/O (loading manifest, segments, etc.).
func OpenLocal(ctx context.Context, dir string, opts ...Option) (*Engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dir == "" {
		return nil, fmt.Errorf("%w: missing storage", ErrInvalidArgument)
	}
	e := &Engine{
		dir:          dir,
		policy:       &BoundedSizeTieredPolicy{Threshold: 4},
		compactionCh: make(chan struct{}, 1),
		flushCh:      make(chan struct{}, 1),
		closeCh:      make(chan struct{}),
		metrics:      &NoopMetricsObserver{},
	}

	for _, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("%w: nil option", ErrInvalidArgument)
		}
		opt(e)
		if e.optionError != nil {
			return nil, e.optionError
		}
	}

	// Local mode: use local store if not overridden
	if e.store == nil {
		e.store = blobstore.NewLocalStore(e.dir)
	}

	return e.init(ctx)
}

// OpenRemote opens a handle backed by a blob store. Each handle gets
// a disposable cache directory. Only one writer may use a prefix.
func OpenRemote(ctx context.Context, store blobstore.BlobStore, opts ...Option) (*Engine, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if nilInterface(store) {
		return nil, fmt.Errorf("%w: missing storage", ErrInvalidArgument)
	}
	e := &Engine{
		policy:       &BoundedSizeTieredPolicy{Threshold: 4},
		compactionCh: make(chan struct{}, 1),
		flushCh:      make(chan struct{}, 1),
		closeCh:      make(chan struct{}),
		metrics:      &NoopMetricsObserver{},
		isCloud:      true,
		store:        store,
	}

	for _, opt := range opts {
		if opt == nil {
			return nil, fmt.Errorf("%w: nil option", ErrInvalidArgument)
		}
		opt(e)
		if e.optionError != nil {
			return nil, e.optionError
		}
	}

	// Cache keys are local to a single open. Two stores can use identical blob names.
	if e.dir != "" {
		if err := os.MkdirAll(e.dir, 0700); err != nil {
			return nil, err
		}
	}
	dir, err := os.MkdirTemp(e.dir, "vecgo-cache-*")
	if err != nil {
		return nil, err
	}
	e.dir = dir
	e.cacheRoot = dir
	db, err := e.init(ctx)
	if err != nil {
		e.closeCache()
	}
	return db, err
}

func manifestError(err error) error {
	switch {
	case errors.Is(err, manifest.ErrNotFound):
		return fmt.Errorf("%w: %w", ErrNotFound, err)
	case errors.Is(err, manifest.ErrInvalidManifest):
		return fmt.Errorf("%w: %w", ErrCorrupt, err)
	}
	return err
}

func (e *Engine) init(ctx context.Context) (*Engine, error) {
	e.maintenance = make(chan struct{}, 1)
	if e.blockCacheSize < 0 || e.blockCacheBlockSize < 0 || e.diskCacheSize < 0 || e.diskCacheBlockSize < 0 {
		return nil, fmt.Errorf("%w: negative cache size", ErrInvalidArgument)
	}
	if e.isCloud {
		// Cloud Mode Defaults
		if e.blockCacheBlockSize == 0 {
			e.blockCacheBlockSize = 4 * 1024 * 1024 // 4MB for Cloud
		}

		// Auto-configure Disk Cache at 'dir' if not explicitly set
		if e.diskCacheSize == 0 {
			e.diskCacheSize = 10 * 1024 * 1024 * 1024 // 10GB default
		}
		e.diskCacheDir = e.dir
		if e.diskCacheBlockSize == 0 {
			e.diskCacheBlockSize = e.blockCacheBlockSize // Match fetch size
		}
	} else {
		// Local Mode Defaults
		if e.blockCacheBlockSize == 0 {
			e.blockCacheBlockSize = 4 * 1024 // 4KB for Local
		}
	}

	if e.resourceController == nil {
		e.resourceController = resource.NewController(resource.Config{
			MemoryLimitBytes: 1 << 30, // 1GB default
		})
	}
	if e.blockCacheSize == 0 {
		e.blockCacheSize = 256 << 20 // 256MB default
	}

	if e.diskCacheDir != "" && e.diskCacheSize > 0 {
		dcConf := cache.DiskCacheConfig{
			RootDir:      e.diskCacheDir,
			MaxSizeBytes: e.diskCacheSize,
		}
		dc, err := cache.NewDiskBlockCache(dcConf)
		if err != nil {
			return nil, fmt.Errorf("failed to create disk cache: %w", err)
		}
		e.diskCache = dc
		if e.isCloud {
			e.store = blobstore.NewCachingStore(e.store, dc, e.diskCacheBlockSize)
		}
	}

	// Use sharded LRU for ~6x better performance under concurrent load
	e.blockCache = cache.NewShardedLRUBlockCache(e.blockCacheSize, e.resourceController)
	if e.isCloud {
		e.store = blobstore.NewCachingStore(e.store, e.blockCache, e.blockCacheBlockSize)
	}

	if e.flushConfig.MaxMemTableSize == 0 {
		e.flushConfig.MaxMemTableSize = 64 * 1024 * 1024 // 64MB
	}

	if e.fs == nil {
		e.fs = fs.LocalFS{}
	}

	// Ensure dir exists (only needed if we have a local directory)
	if e.dir != "" && !e.readOnly {
		if err := e.fs.MkdirAll(e.dir, 0755); err != nil {
			return nil, err
		}
	}

	if e.invalidSelector || e.targetVersion > 0 && !e.targetTimestamp.IsZero() {
		return nil, fmt.Errorf("%w: choose one positive version or nonzero timestamp", ErrInvalidArgument)
	}

	mStore := manifest.NewStore(e.store)
	var m *manifest.Manifest
	var err error

	if e.targetVersion > 0 {
		m, err = mStore.LoadVersion(ctx, e.targetVersion)
		if err != nil {
			return nil, fmt.Errorf("failed to load version %d: %w", e.targetVersion, manifestError(err))
		}
	} else if !e.targetTimestamp.IsZero() {
		// Time Travel by Timestamp
		versions, lErr := mStore.ListVersions(ctx)
		if lErr != nil {
			return nil, fmt.Errorf("failed to list versions for timestamp lookup: %w", manifestError(lErr))
		}
		if e.logger != nil {
			e.logger.Info("TimeTravel resolving version", "target", e.targetTimestamp.Format(time.RFC3339Nano), "candidates", len(versions))
		}

		var best *manifest.Manifest
		for _, v := range versions {
			// Find the first (newest) version that is created at or before target timestamp
			if !v.CreatedAt.After(e.targetTimestamp) {
				best = v
				break
			}
		}
		if best == nil {
			return nil, fmt.Errorf("%w: no version found at or before %v", ErrNotFound, e.targetTimestamp)
		}
		m = best
		if e.logger != nil {
			e.logger.Info("TimeTravel selected version", "id", m.ID, "created", m.CreatedAt.Format(time.RFC3339Nano), "segments", len(m.Segments))
		}
	} else {
		m, err = mStore.Load(ctx)
	}

	if err != nil {
		if errors.Is(err, manifest.ErrNotFound) && !e.readOnly {
			// Initialize new Manifest
			if !e.dimSet || !e.metricSet {
				return nil, fmt.Errorf("%w: creating new index requires WithDimension and WithMetric options", ErrInvalidArgument)
			}
			m = manifest.New(e.dim, e.metric.String())
		} else {
			return nil, fmt.Errorf("failed to load manifest: %w", manifestError(err))
		}
	} else {
		// Loaded existing manifest, use its properties
		if !e.dimSet {
			e.dim = m.Dim
		} else if e.dim != m.Dim {
			return nil, fmt.Errorf("%w: dimension mismatch: requested %d, found %d", ErrInvalidArgument, e.dim, m.Dim)
		}

		metrics := map[string]distance.Metric{"L2": distance.MetricL2, "Dot": distance.MetricDot, "Cosine": distance.MetricCosine}
		metric, ok := metrics[m.Metric]
		if !ok {
			return nil, fmt.Errorf("%w: unknown metric %q", ErrCorrupt, m.Metric)
		}
		if e.metricSet && e.metric != metric {
			return nil, fmt.Errorf("%w: metric mismatch", ErrInvalidArgument)
		}
		e.metric = metric
	}
	switch e.quantizationType {
	case quantization.TypeNone, quantization.TypeSQ8:
	case quantization.TypePQ, quantization.TypeINT4, quantization.TypeSignNorm:
		if e.metric != distance.MetricL2 {
			return nil, fmt.Errorf("%w: graph encoding requires L2", ErrInvalidArgument)
		}
	default:
		return nil, fmt.Errorf("%w: unsupported encoding %v", ErrInvalidArgument, e.quantizationType)
	}
	cfg := e.compactionConfig
	g := cfg.DiskANNOptions
	if cfg.DiskANNThreshold < 0 || g.R < 0 || g.L < 0 || uint64(g.R) > math.MaxUint32 || uint64(g.L) > math.MaxUint32 || e.flushConfig.MaxMemTableSize < 0 {
		return nil, fmt.Errorf("%w: invalid maintenance configuration", ErrInvalidArgument)
	}
	if g.Alpha != 0 && !(g.Alpha >= 1 && g.Alpha <= math.MaxFloat32) {
		return nil, fmt.Errorf("%w: graph alpha must be finite and at least one", ErrInvalidArgument)
	}
	if g.PQSubvectors < 0 || g.PQSubvectors > math.MaxUint16 || g.PQSubvectors > 0 && e.dim%g.PQSubvectors != 0 || g.PQCentroids < 0 || g.PQCentroids > 256 {
		return nil, fmt.Errorf("%w: PQ requires a subvector count dividing the dimension and up to 256 centroids", ErrInvalidArgument)
	}
	if e.dim <= 0 || uint64(e.dim) > math.MaxUint32 {
		return nil, fmt.Errorf("%w: dimension must be a positive uint32", ErrInvalidArgument)
	}
	if _, err := distance.Provider(e.metric); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidArgument, err)
	}

	if e.retentionPolicy.KeepVersions < 0 || e.retentionPolicy.KeepDuration < 0 {
		return nil, fmt.Errorf("%w: negative retention", ErrInvalidArgument)
	}
	e.pkIndex = pk.New()
	e.tombstones = make(map[model.SegmentID]*VersionedTombstones)
	segments := make(map[model.SegmentID]*RefCountedSegment, len(m.Segments))
	defer func() {
		if e.current.Load() == nil {
			if e.lexicalIndex != nil {
				_ = e.lexicalIndex.Close()
			}
			for _, seg := range segments {
				seg.DecRef()
			}
		}
	}()
	for _, info := range m.Segments {
		if info.ID == 0 || info.ID >= m.NextSegmentID || segments[info.ID] != nil || info.Path != fmt.Sprintf("segment_%d.bin", info.ID) {
			return nil, ErrCorrupt
		}
		seg, err := e.openStored(ctx, info)
		if err != nil {
			return nil, fmt.Errorf("open segment %d: %w", info.ID, err)
		}
		segments[info.ID] = NewRefCountedSegment(seg)
		vt := NewVersionedTombstones(0)
		e.tombstones[info.ID] = vt
		for _, r := range info.Deleted {
			vt.MarkDeleted(r, m.MaxLSN)
		}
		err = walkIDs(ctx, seg, func(row uint32, id model.ID) error {
			if id == 0 || uint64(id) > m.MaxID {
				return ErrCorrupt
			}
			if vt.IsDeleted(row, m.MaxLSN) {
				return nil
			}
			if _, exists := e.pkIndex.Upsert(id, model.Location{SegmentID: info.ID, RowID: model.RowID(row)}, m.MaxLSN); exists {
				return ErrCorrupt
			}
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("recover keys: %w", err)
		}
		if e.lexicalIndex != nil {
			err = e.rebuildText(ctx, seg, vt, m.MaxLSN)
			if err != nil {
				return nil, fmt.Errorf("recover lexical index: %w", err)
			}
		}
	}
	mt, err := memtable.New(ctx, m.NextSegmentID, e.dim, e.metric, e.resourceController)
	if err != nil {
		return nil, err
	}
	e.tombstones[mt.ID()] = NewVersionedTombstones(0)
	if !e.readOnly {
		m.NextSegmentID++
	}
	// 5. Initial Snapshot

	e.manifest = m
	e.lsn.Store(m.MaxLSN)
	if e.logger != nil {
		e.logger.Info("Init loaded segments", "count", len(segments), "manifest_len", len(m.Segments), "manifest_id", m.ID)
	}

	snap := NewSnapshot(mt)
	snap.segments = segments
	snap.RebuildSorted()

	e.current.Store(snap)

	if !e.readOnly {
		e.nextID.Store(m.MaxID)
		e.wg.Add(2)
		workers, cancel := context.WithCancel(context.Background())
		e.cancelWorkers = cancel
		GoSafe(func() { e.runFlushLoop(workers) })
		GoSafe(func() { e.runCompactionLoop(workers) })
	}

	return e, nil
}

func (e *Engine) validateVector(vec []float32) error {
	if len(vec) != e.dim {
		return fmt.Errorf("%w: dimension mismatch: expected %d, got %d", ErrInvalidArgument, e.dim, len(vec))
	}
	var norm2 float64
	for i, v := range vec {
		norm2 += float64(v) * float64(v)
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return fmt.Errorf("%w: vector contains NaN or Inf at index %d", ErrInvalidArgument, i)
		}
	}
	// Squared L2 can reach four times the larger squared norm. Keep
	// headroom for float32 accumulation. Cosine normalizes before scoring.
	if e.metric != distance.MetricCosine && norm2 > math.MaxFloat32/8 {
		return fmt.Errorf("%w: vector norm too large for float32 scoring", ErrInvalidArgument)
	}
	if e.metric == distance.MetricCosine && norm2 == 0 {
		return fmt.Errorf("%w: zero cosine vector", ErrInvalidArgument)
	}
	return nil
}

// ScanOption configures a record scan.
type ScanOption func(*ScanConfig)
type ScanConfig struct{ Filter *metadata.FilterSet }

func WithScanFilter(f *metadata.FilterSet) ScanOption {
	return func(c *ScanConfig) { c.Filter = combineFilters(c.Filter, f) }
}

// Scan pins the selected segments and the primary-key sequence at iteration start.
// Caller code runs without engine locks and may commit or mutate the database.
func (e *Engine) Scan(ctx context.Context, opts ...ScanOption) iter.Seq2[*model.Record, error] {
	return func(yield func(*model.Record, error) bool) {
		var cfg ScanConfig
		for _, opt := range opts {
			if opt == nil {
				yield(nil, ErrInvalidArgument)
				return
			}
			opt(&cfg)
		}
		if err := cfg.Filter.Validate(); err != nil {
			yield(nil, fmt.Errorf("%w: %w", ErrInvalidArgument, err))
			return
		}
		if err := ctx.Err(); err != nil {
			yield(nil, err)
			return
		}
		cfg.Filter = cfg.Filter.Clone()
		e.mu.Lock()
		if e.closed.Load() {
			e.mu.Unlock()
			yield(nil, ErrClosed)
			return
		}
		snap := e.current.Load()
		snap.IncRef()
		if e.scanPins == nil {
			e.scanPins = make(map[*Snapshot]int)
		}
		e.scanPins[snap]++
		lsn := e.lsn.Load()
		e.mu.Unlock()
		defer func() {
			e.mu.Lock()
			e.scanPins[snap]--
			if e.scanPins[snap] == 0 {
				delete(e.scanPins, snap)
			}
			e.mu.Unlock()
			snap.DecRef()
		}()
		for id, loc := range e.pkIndex.Scan(lsn) {
			rec, err := snap.readRecord(ctx, id, loc)
			if err != nil {
				yield(nil, err)
				return
			}
			if cfg.Filter != nil && !cfg.Filter.Matches(rec.Metadata) {
				continue
			}
			if !yield(rec, nil) {
				return
			}
		}
	}
}

// Get returns an owned copy of one visible record.
func (e *Engine) Get(ctx context.Context, id model.ID) (rec *model.Record, err error) {
	start := time.Now()
	defer func() { e.metrics.OnGet(time.Since(start), err) }()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, ErrClosed
	}
	loc, ok := e.pkIndex.Get(id, e.lsn.Load())
	if !ok {
		return nil, fmt.Errorf("%w: id %d", ErrNotFound, id)
	}
	return e.current.Load().readRecord(ctx, id, loc)
}

func (snap *Snapshot) readRecord(ctx context.Context, id model.ID, loc model.Location) (*model.Record, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	seg := snap.segment(loc.SegmentID)
	if seg == nil {
		return nil, fmt.Errorf("%w: segment %d missing", ErrCorrupt, loc.SegmentID)
	}
	batch, err := seg.Fetch(ctx, []uint32{uint32(loc.RowID)}, []string{"vector", "metadata", "payload"})
	if err != nil {
		return nil, err
	}
	if batch.ID(0) != id {
		return nil, fmt.Errorf("%w: wrong key at %v", ErrCorrupt, loc)
	}
	return copyRecord(batch, 0), nil
}

// EngineStats contains runtime statistics for the engine.
type EngineStats struct {
	ManifestID       uint64 // Current manifest version (for time-travel)
	SegmentCount     int
	RowCount         int
	TombstoneCount   int
	DiskUsageBytes   int64
	MemoryUsageBytes int64 // Estimated active table bytes, including payloads. Excludes metadata content and mapped segments.
}

// Stats returns the current engine statistics.
func (e *Engine) Stats() EngineStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return EngineStats{}
	}
	snap := e.current.Load()
	stats := EngineStats{ManifestID: e.manifest.ID, SegmentCount: len(snap.segments), RowCount: e.pkIndex.Count(), MemoryUsageBytes: snap.active.Size()}
	for _, seg := range e.manifest.Segments {
		stats.DiskUsageBytes += seg.Size
	}
	for _, vt := range e.tombstones {
		stats.TombstoneCount += vt.Count(e.lsn.Load())
	}
	return stats
}

// rebuildText fetches only metadata for live rows. Projecting in bounded
// batches avoids reading payloads and full vectors on a remote reopen.
func (e *Engine) rebuildText(ctx context.Context, seg segment.Segment, deleted *VersionedTombstones, seq uint64) error {
	arena := segment.GetFetchArena()
	defer segment.PutFetchArena(arena)
	rows := make([]uint32, 0, 256)
	for start := uint32(0); start < seg.RowCount(); {
		if err := ctx.Err(); err != nil {
			return err
		}
		rows = rows[:0]
		end := start + min(seg.RowCount()-start, uint32(cap(rows)))
		for ; start < end; start++ {
			if !deleted.IsDeleted(start, seq) {
				rows = append(rows, start)
			}
		}
		if len(rows) == 0 {
			continue
		}
		batch, err := seg.FetchInto(ctx, rows, []string{"metadata"}, arena)
		if err != nil {
			return err
		}
		for i, row := range rows {
			id := batch.ID(i)
			loc, ok := e.pkIndex.Get(id, seq)
			if !ok || loc.SegmentID != seg.ID() || uint32(loc.RowID) != row {
				return ErrCorrupt
			}
			if err := e.indexText(id, batch.Metadata(i)); err != nil {
				return err
			}
		}
	}
	return ctx.Err()
}

// Close releases resources. Commit pending writes explicitly before closing.
func (e *Engine) Close() error {
	if !e.closed.CompareAndSwap(false, true) {
		return ErrClosed
	}
	close(e.closeCh)
	if e.cancelWorkers != nil {
		e.cancelWorkers()
	}
	e.wg.Wait()
	e.maintenance <- struct{}{}
	defer e.endMaintenance()
	e.mu.Lock()
	defer e.mu.Unlock()
	e.current.Load().DecRef()
	e.closeCache()
	if e.lexicalIndex != nil {
		return e.lexicalIndex.Close()
	}
	return nil
}

func (e *Engine) closeCache() {
	if e.diskCache != nil {
		_ = e.diskCache.Close()
	}
	if e.cacheRoot != "" {
		_ = os.RemoveAll(e.cacheRoot)
	}
}

// CacheStats returns the combined statistics of the block caches.
func (e *Engine) CacheStats() (hits, misses int64) {
	if e.blockCache != nil {
		h, m := e.blockCache.Stats()
		hits += h
		misses += m
	}
	if e.diskCache != nil {
		h, m := e.diskCache.Stats()
		hits += h
		misses += m
	}
	return
}

// SegmentInfo returns information about all segments in the engine.
func (e *Engine) SegmentInfo() []manifest.SegmentInfo {
	e.mu.RLock()
	defer e.mu.RUnlock()
	// Return a copy to avoid races if manifest changes
	infos := make([]manifest.SegmentInfo, len(e.manifest.Segments))
	copy(infos, e.manifest.Segments)
	for i := range infos {
		infos[i].Deleted = slices.Clone(infos[i].Deleted)
	}
	return infos
}

// DebugInfo returns a detailed string representation of the engine state.
func (e *Engine) DebugInfo() string {
	stats := e.Stats()
	return fmt.Sprintf(
		"Engine State:\n"+
			"  Segments:       %d\n"+
			"  Rows:           %d\n"+
			"  Tombstones:     %d\n"+
			"  MemTable Usage: %d bytes\n"+
			"  Disk Usage:     %d bytes\n",
		stats.SegmentCount,
		stats.RowCount,
		stats.TombstoneCount,
		stats.MemoryUsageBytes,
		stats.DiskUsageBytes,
	)
}

func (e *Engine) runFlushLoop(ctx context.Context) {
	defer e.wg.Done()
	for {
		select {
		case <-e.closeCh:
			return
		case <-e.flushCh:
			if err := e.Commit(ctx); err != nil {
				if e.logger != nil {
					e.logger.Error("Background flush failed", "error", err)
				}
			}
		}
	}
}

func (e *Engine) runCompactionLoop(ctx context.Context) {
	defer e.wg.Done()
	for {
		select {
		case <-e.closeCh:
			return
		case <-e.compactionCh:
			e.metrics.OnQueueDepth("compaction_queue", len(e.compactionCh))
			e.checkCompaction(ctx)
		}
	}
}

func (e *Engine) checkCompaction(ctx context.Context) {
	e.mu.RLock()
	// Capture copy of manifest segments for policy decision
	manifestSegments := make([]manifest.SegmentInfo, len(e.manifest.Segments))
	copy(manifestSegments, e.manifest.Segments)
	e.mu.RUnlock()

	// Gather candidate segments
	candidates := make([]SegmentStats, len(manifestSegments))
	for i, seg := range manifestSegments {
		candidates[i] = SegmentStats{
			ID:    seg.ID,
			Size:  seg.Size,
			Level: seg.Level,
			MinID: seg.MinID,
			MaxID: seg.MaxID,
		}
	}

	task := e.policy.Pick(candidates)
	if task != nil && len(task.Segments) > 0 {
		if e.logger != nil {
			e.logger.Info("Compaction started", "segments", len(task.Segments), "target_level", task.TargetLevel)
		}
		if err := e.CompactWithContext(ctx, task.Segments, task.TargetLevel); err != nil {
			if e.logger != nil {
				e.logger.Error("Compaction failed", "error", err)
			}
		} else {
			if e.logger != nil {
				e.logger.Info("Compaction completed", "segments", len(task.Segments))
			}
		}
	}
}
