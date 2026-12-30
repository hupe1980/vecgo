package memtable

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
	"unique"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/arena"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"golang.org/x/sync/errgroup"
)

const (
	shardBits  = 4
	shardCount = 1 << shardBits // 16
	shardMask  = shardCount - 1
	rowIdMask  = (1 << (32 - shardBits)) - 1 // 28 bits
)

// fetchReq represents a fetch request with the original index and shard-local row ID.
type fetchReq struct {
	origIdx int
	rowID   uint32
}

// fetchReqSlices is used for sync.Pool to avoid SA6002 allocation issue.
type fetchReqSlices [][]fetchReq

// Pool for rerank shard dispatch slices to reduce allocations in hot path
var rerankByShardPool = sync.Pool{
	New: func() any {
		// Pre-allocate slice of slices
		s := make([][]model.Candidate, shardCount)
		return &s
	},
}

// Pool for fetch shard request dispatch slices
var fetchShardReqPool = sync.Pool{
	New: func() any {
		s := make(fetchReqSlices, shardCount)
		return &s
	},
}

type MemTable struct {
	deferred atomic.Bool
	id       model.SegmentID // This L0 segment ID
	shards   []*shard
	refs     int64
}

// Close releases resources held by the memtable.
func (m *MemTable) Close() error {
	var errs []error
	for _, s := range m.shards {
		if err := s.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if len(errs) > 0 {
		return fmt.Errorf("memtable close errors: %v", errs)
	}
	return nil
}

func New(ctx context.Context, id model.SegmentID, dim int, metric distance.Metric, acquirer arena.MemoryAcquirer) (*MemTable, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if dim <= 0 {
		return nil, fmt.Errorf("invalid dimension %d", dim)
	}
	if _, err := distance.Provider(metric); err != nil {
		return nil, err
	}
	shards := make([]*shard, shardCount)
	for i := range shardCount {
		s, err := newShard(ctx, id, uint8(i), dim, metric, acquirer)
		if err != nil {
			// Cleanup already created shards
			for j := 0; j < i; j++ {
				shards[j].Close()
			}
			return nil, err
		}
		shards[i] = s
	}
	return &MemTable{
		id:     id,
		shards: shards,
		refs:   1,
	}, nil
}

func (m *MemTable) IncRef() {
	atomic.AddInt64(&m.refs, 1)
}

func (m *MemTable) DecRef() {
	if atomic.AddInt64(&m.refs, -1) == 0 {
		m.Close()
	}
}

func (m *MemTable) ID() model.SegmentID {
	return m.id
}

func (m *MemTable) RowCount() uint32 {
	var count uint32
	for _, s := range m.shards {
		count += s.RowCount()
	}
	return count
}

func (m *MemTable) Metric() distance.Metric {
	if len(m.shards) > 0 {
		return m.shards[0].Metric()
	}
	return distance.MetricL2
}

func (m *MemTable) Size() int64 {
	var size int64
	for _, s := range m.shards {
		size += s.Size()
	}
	return size
}

// Advise is a no-op
func (m *MemTable) Advise(pattern segment.AccessPattern) error {
	return nil
}

// Write/Update Ops

func (m *MemTable) Insert(ctx context.Context, id model.ID, vec []float32) (model.RowID, error) {
	return m.InsertWithPayload(ctx, id, vec, nil, nil)
}

func (m *MemTable) InsertWithPayload(ctx context.Context, id model.ID, vec []float32, md metadata.Document, payload []byte) (model.RowID, error) {
	shardIdx := int(id & shardMask) // e.g. id % 16
	s := m.shards[shardIdx]

	localRowID, err := s.InsertWithPayload(ctx, id, vec, md, payload)
	if err != nil {
		return 0, err
	}

	// Encode Global RowID
	if localRowID > rowIdMask {
		return 0, fmt.Errorf("local rowID overflow")
	}

	return (model.RowID(shardIdx) << 28) | localRowID, nil
}

// BatchInsertWithPayload inserts multiple vectors efficiently by partitioning by shard
// and processing each shard in parallel. This minimizes lock contention and amortizes
// overhead compared to individual inserts.
func (m *MemTable) BatchInsertWithPayload(ctx context.Context, ids []model.ID, vectors [][]float32, mds []metadata.Document, payloads [][]byte) ([]model.RowID, error) {
	return m.InsertBatch(ctx, ids, vectors, mds, payloads, false)
}

// InsertBatch returns completed row locations even on failure, so the engine
// can hide rows already inserted by other shards.
func (m *MemTable) InsertBatch(ctx context.Context, ids []model.ID, vectors [][]float32, mds []metadata.Document, payloads [][]byte, deferred bool) ([]model.RowID, error) {
	if deferred {
		m.deferred.Store(true)
	}
	var batches [shardCount][]int
	for i, id := range ids {
		shard := int(id & shardMask)
		if batches[shard] == nil {
			batches[shard] = make([]int, 0, len(ids)/shardCount+1)
		}
		batches[shard] = append(batches[shard], i)
	}
	rows := make([]model.RowID, len(ids))
	var g errgroup.Group
	for shardIdx, batch := range batches {
		if len(batch) == 0 {
			continue
		}
		g.Go(func() error {
			s := m.shards[shardIdx]
			s.mu.Lock()
			defer s.mu.Unlock()
			if err := s.ensureGraph(); err != nil {
				return err
			}
			for _, i := range batch {
				if err := ctx.Err(); err != nil {
					return err
				}
				var row model.RowID
				var err error
				if deferred {
					row, err = s.idx.InsertDeferred(vectors[i])
				} else {
					row, err = s.idx.Insert(vectors[i])
				}
				if err != nil {
					return err
				}
				if row > rowIdMask {
					return fmt.Errorf("local rowID overflow")
				}
				var doc metadata.Document
				if mds != nil {
					doc = mds[i]
				}
				var payload []byte
				if payloads != nil {
					payload = payloads[i]
				}
				if _, err = s.commitInsert(row, ids[i], doc, payload); err != nil {
					return err
				}
				rows[i] = model.RowID(shardIdx)<<28 | row
			}
			return nil
		})
	}
	return rows, g.Wait()
}

func (m *MemTable) InsertDeferred(ctx context.Context, id model.ID, vec []float32, md metadata.Document, payload []byte) (model.RowID, error) {
	m.deferred.Store(true)
	shardIdx := int(id & shardMask)
	s := m.shards[shardIdx]

	localRowID, err := s.InsertDeferred(ctx, id, vec, md, payload)
	if err != nil {
		return 0, err
	}

	if localRowID > rowIdMask {
		return 0, fmt.Errorf("local rowID overflow")
	}

	return (model.RowID(shardIdx) << 28) | localRowID, nil
}

func (m *MemTable) Delete(rowID model.RowID) {
	shardIdx := int(rowID >> 28)
	localRowID := rowID & rowIdMask

	if shardIdx < len(m.shards) {
		m.shards[shardIdx].Delete(localRowID)
	}
}

// Read Ops

func (m *MemTable) GetID(ctx context.Context, rowID uint32) (model.ID, bool) {
	shardIdx := int(rowID >> 28)
	localRowID := rowID & rowIdMask

	if shardIdx < len(m.shards) {
		return m.shards[shardIdx].GetID(ctx, localRowID)
	}
	return 0, false
}

func (m *MemTable) MatchesMetadata(_ context.Context, row uint32, filter *metadata.FilterSet) (bool, error) {
	doc, ok := m.shards[row>>28].metadata.Get(row & rowIdMask)
	if !ok {
		return false, fmt.Errorf("missing active metadata at row %d", row)
	}
	return filter.MatchesInterned(doc), nil
}

// HasDeferred reports whether some rows lack graph links.
func (m *MemTable) HasDeferred() bool { return m.deferred.Load() }

func (m *MemTable) Search(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, searcherCtx *searcher.Searcher) error {
	if searcherCtx == nil {
		searcherCtx = searcher.Get()
		defer searcher.Put(searcherCtx)
		searcherCtx.Heap.Reset(m.Metric() != distance.MetricL2)
	}
	opts.Exact = opts.Exact || m.HasDeferred() || filter != nil || opts.Filter != nil
	if opts.Exact {
		searcherCtx.FilterGateStats.BruteForceSegments++
	} else {
		searcherCtx.FilterGateStats.HNSWSegments++
	}
	searchStart := time.Now()
	defer func() { searcherCtx.FilterGateStats.SearchTimeNanos += time.Since(searchStart).Nanoseconds() }()

	// Resolve metadata keys once per query, outside the row loop.
	var scratch [4]unique.Handle[string]
	keys := scratch[:0]
	if opts.Filter != nil {
		for _, f := range opts.Filter.Filters {
			keys = append(keys, unique.Make(f.Key))
		}
	}
	for _, s := range m.shards {
		if err := s.search(ctx, q, k, filter, opts, keys, searcherCtx); err != nil {
			return err
		}
	}
	return nil
}

func (m *MemTable) Rerank(ctx context.Context, q []float32, cands []model.Candidate, dst []model.Candidate) ([]model.Candidate, error) {
	// Get pooled slice of slices
	byShardPtr := rerankByShardPool.Get().(*[][]model.Candidate)
	byShard := *byShardPtr

	// Clear previous contents
	for i := range byShard {
		byShard[i] = byShard[i][:0]
	}

	for _, c := range cands {
		shardIdx := int(c.Loc.RowID >> 28)
		if shardIdx < shardCount {
			localC := c
			localC.Loc.RowID = c.Loc.RowID & rowIdMask
			byShard[shardIdx] = append(byShard[shardIdx], localC)
		}
	}

	startIdx := len(dst)
	for i, s := range m.shards {
		if len(byShard[i]) > 0 {
			var err error
			dst, err = s.Rerank(ctx, q, byShard[i], dst)
			if err != nil {
				rerankByShardPool.Put(byShardPtr)
				return nil, err
			}
			// Fixup the newly added candidates
			for k := startIdx; k < len(dst); k++ {
				// dst[k] has Local RowID.
				// Restore Global.
				dst[k].Loc.RowID = (model.RowID(i) << 28) | dst[k].Loc.RowID
			}
			startIdx = len(dst)
		}
	}

	rerankByShardPool.Put(byShardPtr)
	return dst, nil
}

func (m *MemTable) Fetch(ctx context.Context, rows []uint32, cols []string) (segment.RecordBatch, error) {
	total := len(rows)

	// Detect columns
	fetchVectors := cols == nil
	fetchMetadata := cols == nil
	fetchPayload := cols == nil
	if cols != nil {
		fetchVectors = false
		for _, c := range cols {
			switch c {
			case segment.ColVector:
				fetchVectors = true
			case segment.ColMetadata:
				fetchMetadata = true
			case segment.ColPayload:
				fetchPayload = true
			}
		}
	}

	// Allocate the result batch once - shards write directly into it
	resBatch := &segment.SimpleRecordBatch{
		IDs: make([]model.ID, total),
	}
	if fetchVectors {
		resBatch.Vectors = make([][]float32, total)
	}
	if fetchMetadata {
		resBatch.Metadatas = make([]metadata.Document, total)
	}
	if fetchPayload {
		resBatch.Payloads = make([][]byte, total)
	}

	// Get pooled shard request slices
	shardReqsPtr := fetchShardReqPool.Get().(*fetchReqSlices)
	shardReqs := *shardReqsPtr

	// Dispatch rows to shards
	for i, r := range rows {
		sIdx := r >> 28
		if int(sIdx) >= shardCount {
			// Reset and return to pool before returning error
			for j := range shardReqs {
				shardReqs[j] = shardReqs[j][:0]
			}
			fetchShardReqPool.Put(shardReqsPtr)
			return nil, fmt.Errorf("invalid rowID %d", r)
		}
		shardReqs[sIdx] = append(shardReqs[sIdx], fetchReq{i, r & uint32(rowIdMask)})
	}

	// Process each shard's requests
	for sIdx, reqs := range shardReqs {
		if len(reqs) == 0 {
			continue
		}

		// Use FetchInto to write directly into resBatch, avoiding intermediate allocation
		if err := m.shards[sIdx].FetchIntoReqs(ctx, reqs, resBatch); err != nil {
			// Reset and return to pool before returning error
			for j := range shardReqs {
				shardReqs[j] = shardReqs[j][:0]
			}
			fetchShardReqPool.Put(shardReqsPtr)
			return nil, err
		}
	}

	// Reset slices and return to pool
	for j := range shardReqs {
		shardReqs[j] = shardReqs[j][:0]
	}
	fetchShardReqPool.Put(shardReqsPtr)

	return resBatch, nil
}

// FetchInto resolves RowIDs to payload columns using a pre-allocated arena.
// For MemTable, this dispatches to shards and uses the arena's pooled resources.
func (m *MemTable) FetchInto(ctx context.Context, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	total := len(rows)

	// Detect columns
	fetchVectors := cols == nil
	fetchMetadata := cols == nil
	fetchPayload := cols == nil
	if cols != nil {
		fetchVectors = false
		for _, c := range cols {
			switch c {
			case segment.ColVector:
				fetchVectors = true
			case segment.ColMetadata:
				fetchMetadata = true
			case segment.ColPayload:
				fetchPayload = true
			}
		}
	}

	// Get dimension from first shard
	dim := m.shards[0].dim

	// Ensure arena has capacity and reset
	arena.Prepare(total, dim, fetchVectors)

	// Pre-size slices
	arena.IDs = arena.IDs[:total]
	if fetchVectors {
		arena.Vectors = arena.Vectors[:total]
	}
	if fetchMetadata {
		arena.Metadatas = arena.Metadatas[:total]
	}
	if fetchPayload {
		arena.Payloads = arena.Payloads[:total]
	}

	// For MemTable, we need to iterate rows directly since shard dispatch is complex.
	// This is still more efficient than regular Fetch because we reuse arena memory.
	for i, r := range rows {
		sIdx := r >> 28
		if int(sIdx) >= shardCount {
			return nil, fmt.Errorf("invalid rowID %d", r)
		}
		localRowID := r & uint32(rowIdMask)

		shard := m.shards[sIdx]
		shard.mu.RLock()

		if shard.idx == nil {
			shard.mu.RUnlock()
			return nil, fmt.Errorf("memtable is closed")
		}

		// Fetch ID
		if id, ok := shard.ids.Get(localRowID); ok {
			arena.IDs[i] = id
		} else {
			shard.mu.RUnlock()
			return nil, fmt.Errorf("rowID %d out of bounds", r)
		}

		// Fetch Vector (zero-copy from memtable storage)
		if fetchVectors {
			vec, ok := shard.vectors.GetVector(model.RowID(localRowID))
			if !ok {
				shard.mu.RUnlock()
				return nil, fmt.Errorf("vector not found for rowID %d", r)
			}
			arena.Vectors[i] = vec
		}

		// Fetch Metadata using arena's pooled map
		if fetchMetadata {
			if interned, ok := shard.metadata.Get(localRowID); ok && interned != nil {
				md := arena.AcquireMetadata(i)
				for k, v := range interned {
					(*md)[k.Value()] = v
				}
				arena.Metadatas[i] = *md
			}
		}

		// Fetch Payload (zero-copy from memtable storage)
		if fetchPayload {
			if pl, ok := shard.payloads.Get(localRowID); ok {
				arena.Payloads[i] = pl
			}
		}

		shard.mu.RUnlock()
	}

	return arena.BuildRecordBatch(fetchVectors, fetchMetadata, fetchPayload), nil
}

func (m *MemTable) FetchIDs(ctx context.Context, rows []uint32, dst []model.ID) error {
	if len(dst) != len(rows) {
		return fmt.Errorf("dst length must match rows length")
	}

	// Fast path: directly call GetID for each row (avoids allocations)
	for i, r := range rows {
		sIdx := r >> 28
		if int(sIdx) >= shardCount {
			return fmt.Errorf("invalid rowID")
		}
		localRowID := r & uint32(rowIdMask)
		if id, ok := m.shards[sIdx].GetID(ctx, localRowID); ok {
			dst[i] = id
		} else {
			dst[i] = 0 // Invalid/deleted ID
		}
	}
	return nil
}

// FetchVectorsInto copies vectors for the given rows into dst.
// dst must have len >= len(rows)*dim.
// Returns validMask indicating which rows have valid vectors (nil if all valid).
func (m *MemTable) FetchVectorsInto(_ context.Context, rows []uint32, dim int, dst []float32) ([]bool, error) {
	if len(dst) < len(rows)*dim {
		return nil, fmt.Errorf("dst too small: need %d, got %d", len(rows)*dim, len(dst))
	}

	var hasInvalid bool
	var validMask []bool

	for i, r := range rows {
		sIdx := r >> 28
		if int(sIdx) >= shardCount {
			return nil, fmt.Errorf("invalid rowID")
		}
		localRowID := r & uint32(rowIdMask)

		// Directly get vector from shard
		m.shards[sIdx].mu.RLock()
		if m.shards[sIdx].idx == nil {
			m.shards[sIdx].mu.RUnlock()
			if !hasInvalid {
				hasInvalid = true
				validMask = make([]bool, len(rows))
				for j := 0; j < i; j++ {
					validMask[j] = true
				}
			}
			continue
		}
		vec, ok := m.shards[sIdx].vectors.GetVector(model.RowID(localRowID))
		if !ok || vec == nil {
			m.shards[sIdx].mu.RUnlock()
			if !hasInvalid {
				hasInvalid = true
				validMask = make([]bool, len(rows))
				for j := 0; j < i; j++ {
					validMask[j] = true
				}
			}
			continue
		}

		// Copy into caller's buffer
		dstSlice := dst[i*dim : (i+1)*dim]
		copy(dstSlice, vec)
		m.shards[sIdx].mu.RUnlock()

		if hasInvalid {
			validMask[i] = true
		}
	}

	return validMask, nil
}

// FetchVectorDirect is not supported for MemTable due to locking requirements.
// Returns nil. Use FetchVectorsInto instead.
func (m *MemTable) FetchVectorDirect(rowID uint32) []float32 {
	return nil // Not supported for MemTable
}

func (m *MemTable) Iterate(ctx context.Context, fn func(rowID uint32, id model.ID, vec []float32, md metadata.Document, payload []byte) error) error {
	// Iterate all shards
	for sIdx, s := range m.shards {
		// Check context between shards
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}

		// We need to yield Global RowIDs
		// shard.Iterate yields Local RowIds.
		base := uint32(sIdx) << 28

		err := s.Iterate(ctx, func(rid uint32, id model.ID, v []float32, md metadata.Document, p []byte) error {
			globalRID := base | rid
			return fn(globalRID, id, v, md, p)
		})
		if err != nil {
			return err
		}
	}
	return nil
}
