package memtable

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"unique"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/arena"
	idxhnsw "github.com/hupe1980/vecgo/internal/hnsw"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/vectorstore"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// shard is a mutable in-memory segment partition backed by HNSW.
type shard struct {
	mu       sync.RWMutex
	refs     int64
	id       model.SegmentID // Virtual ID (same as MemTable ID)? Or derived?
	shardIdx uint8           // Index of this shard (0-15)
	dim      int
	metric   distance.Metric
	idx      *idxhnsw.HNSW
	vectors  vectorstore.VectorStore
	ids      *PagedIDStore
	metadata *PagedMetaStore
	payloads *PagedPayloadStore
}

// Close releases resources held by the shard.
func (s *shard) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	var errs []error

	if s.idx != nil {
		if err := s.idx.Close(); err != nil {
			errs = append(errs, err)
		}
		s.idx = nil
	}

	if s.vectors != nil {
		if err := s.vectors.Close(); err != nil {
			errs = append(errs, err)
		}
		s.vectors = nil
	}

	if len(errs) > 0 {
		return fmt.Errorf("shard close errors: %v", errs)
	}
	return nil
}

// newShard creates a new shard.
func newShard(_ context.Context, id model.SegmentID, shardIdx uint8, dim int, metric distance.Metric, acquirer arena.MemoryAcquirer) (*shard, error) {
	store, err := vectorstore.New(dim, acquirer)
	if err != nil {
		return nil, err
	}

	// Preallocate memory (fail-fast if limit exceeded)
	if err := store.Preallocate(); err != nil {
		return nil, err
	}

	// Configure HNSW for L0:
	// - M=32, EF=300 (tuned for higher recall)
	// - Use the shared vector store
	opts := idxhnsw.DefaultOptions
	opts.M = 32
	opts.EF = 300
	opts.Dimension = dim
	opts.DistanceType = metric
	opts.Vectors = store
	opts.MemoryAcquirer = acquirer
	opts.InitialArenaSize = 256 * 1024 // 256KB initial chunk size (16 shards = 4MB total)

	h, err := idxhnsw.New(func(o *idxhnsw.Options) {
		*o = opts
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create memtable hnsw: %w", err)
	}

	m := &shard{
		refs:     1,
		id:       id,
		shardIdx: shardIdx,
		dim:      dim,
		metric:   metric,
		idx:      h,
		vectors:  store,
		ids:      NewPagedIDStore(),
		metadata: NewPagedMetaStore(),
		payloads: NewPagedPayloadStore(),
	}

	return m, nil
}

// IncRef increments the reference count.
func (s *shard) IncRef() {
	atomic.AddInt64(&s.refs, 1)
}

// DecRef decrements the reference count and closes the memtable if it reaches zero.
func (s *shard) DecRef() {
	if atomic.AddInt64(&s.refs, -1) == 0 {
		s.Close()
	}
}

// Insert adds a vector to the memtable.
// Returns the assigned RowID.
func (s *shard) Insert(ctx context.Context, id model.ID, vec []float32) (model.RowID, error) {
	return s.InsertWithPayload(ctx, id, vec, nil, nil)
}

// InsertDeferred adds a vector without building the HNSW graph (Bulk Load).
// NOTE: Context is checked at shard boundary only. HNSW operations are context-free.
func (s *shard) InsertDeferred(ctx context.Context, id model.ID, vec []float32, md metadata.Document, payload []byte) (model.RowID, error) {
	// Check context BEFORE acquiring lock - stratified cancellation principle
	if err := ctx.Err(); err != nil {
		return 0, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.idx == nil {
		return 0, fmt.Errorf("memtable is closed")
	}

	// Insert into HNSW (Deferred Mode) - context-free, must complete once started
	rowID, err := s.idx.InsertDeferred(vec)
	if err != nil {
		return 0, err
	}

	// Common metadata/payload/ID logic
	return s.commitInsert(rowID, id, md, payload)
}

// InsertWithPayload adds a vector and metadata to the memtable.
// NOTE: Context is checked at shard boundary only. HNSW operations are context-free.
func (s *shard) InsertWithPayload(ctx context.Context, id model.ID, vec []float32, md metadata.Document, payload []byte) (model.RowID, error) {
	// Check context BEFORE acquiring lock - stratified cancellation principle
	if err := ctx.Err(); err != nil {
		return 0, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.idx == nil {
		return 0, fmt.Errorf("memtable is closed")
	}

	// Insert into HNSW - context-free, must complete once started
	rowID, err := s.idx.Insert(vec)
	if err != nil {
		return 0, err
	}

	return s.commitInsert(rowID, id, md, payload)
}

// commitInsert completes an insert by storing metadata and payload.
// Must be called under s.mu lock.
func (s *shard) commitInsert(rowID model.RowID, id model.ID, md metadata.Document, payload []byte) (model.RowID, error) {
	// Intern metadata
	var interned metadata.InternedDocument
	if md != nil {
		interned = metadata.Intern(md)
	}

	// Check sequence alignment with HNSW
	idx := int(rowID)
	expected := s.ids.Count()

	if uint64(idx) > expected {
		// HNSW advanced ahead of us (likely due to failed inserts burning IDs).
		// We catch up by filling the gap with placeholders.
		gap := uint64(idx) - expected
		for i := range gap {
			// Mark the skipped ID as deleted in HNSW to ensure it's treated as a tombstone.
			// Context-free - cleanup must complete.
			_ = s.idx.Delete(model.RowID(expected + i))

			s.ids.Append(0) // Placeholder ID
			s.metadata.Append(metadata.InternedDocument{})
			s.payloads.Append(nil)
		}
	} else if uint64(idx) < expected {
		// This implies HNSW reused an ID we already have committed. Critical failure.
		return 0, fmt.Errorf("memtable rowID out of sync: expected %d, got %d", expected, idx)
	}

	// Append to Paged Stores (O(1))
	s.ids.Append(id)
	s.metadata.Append(interned)
	s.payloads.Append(slices.Clone(payload))

	return rowID, nil
}

// GetID returns the external ID for a given internal row ID.
// Safe for concurrent use without locking.
func (s *shard) GetID(_ context.Context, rowID uint32) (model.ID, bool) {
	return s.ids.Get(rowID)
}

// Delete marks a RowID as deleted.
// NOTE: Context-free - deletion is atomic and must complete.
func (s *shard) Delete(rowID model.RowID) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.idx == nil {
		return
	}

	// HNSW handles tombstones - context-free by design
	_ = s.idx.Delete(rowID)
}

// Segment Interface Implementation

func (s *shard) ID() model.SegmentID {
	return s.id
}

func (s *shard) RowCount() uint32 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.idx == nil {
		return 0
	}
	return uint32(s.idx.VectorCount())
}

func (s *shard) Metric() distance.Metric {
	return s.metric
}

func (s *shard) search(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, keys []unique.Handle[string], searcherCtx *searcher.Searcher) error {
	// Check context BEFORE acquiring lock - stratified cancellation principle
	if err := ctx.Err(); err != nil {
		return err
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return fmt.Errorf("memtable is closed")
	}

	// The HNSW filter receives shard-local row numbers. Exact scans apply
	// eligibility to the packed segment row before bounding the result set.
	if opts.Exact || opts.Filter != nil || filter != nil {
		score, err := distance.Provider(s.metric)
		if err != nil {
			return err
		}
	rows:
		for row := range uint32(s.ids.Count()) {
			if row&255 == 0 && ctx.Err() != nil {
				return ctx.Err()
			}
			global := uint32(s.shardIdx)<<28 | row
			if id, ok := s.ids.Get(row); !ok || id == 0 || !s.idx.ContainsID(uint64(row)) {
				continue
			}
			srStats := &searcherCtx.FilterGateStats
			srStats.NodesVisited++
			if filter != nil && !filter.Matches(global) {
				continue
			}
			if len(keys) > 0 {
				doc, _ := s.metadata.Get(row)
				for i, key := range keys {
					if value, ok := doc[key]; !ok || !opts.Filter.Filters[i].MatchesValue(value) {
						continue rows
					}
				}
			}
			vec, ok := s.vectors.GetVector(model.RowID(row))
			if !ok {
				return fmt.Errorf("missing active vector at row %d", global)
			}
			srStats.NodesPassedFilter++
			srStats.CandidatesEvaluated++
			srStats.DistanceComputations++
			searcherCtx.Heap.TryPushBounded(searcher.InternalCandidate{SegmentID: uint32(s.id), RowID: global, Score: score(q, vec)}, k)
		}
		return nil
	}

	hnswOpts := &idxhnsw.SearchOptions{
		EFSearch: opts.NProbes,
	}
	if hnswOpts.EFSearch == 0 {
		hnswOpts.EFSearch = defaultSearchBreadth(k)
	}

	var sr *searcher.Searcher
	if searcherCtx != nil {
		sr = searcherCtx
	} else {
		sr = searcher.Get()
		defer searcher.Put(sr)
		// If we created a local searcher, we need to init the heap
		sr.Heap.Reset(s.metric != distance.MetricL2)
	}

	if err := s.idx.KNNSearchWithContext(ctx, sr, q, k, hnswOpts); err != nil {
		return err
	}

	// Extract results from s.Candidates (HNSW results) and push to s.Heap (Global results)
	// s.Candidates is a MaxHeap (worst at top) of size EF.
	// We want to take the best K from it and push to s.Heap.
	// Actually, s.Candidates contains the best EF candidates found.
	// We should push ALL of them (or at least the best K) to s.Heap.
	// s.Heap will handle the global top-K logic.

	results := sr.Candidates
	// Pop everything from results
	for results.Len() > 0 {
		item, _ := results.PopItem()
		// Encode Local RowID to Global RowID
		// RowID = (ShardIdx << 28) | LocalRowID
		globalRowID := (uint32(s.shardIdx) << 28) | uint32(item.Node)

		// Track candidates evaluated
		sr.FilterGateStats.CandidatesEvaluated++

		score := item.Distance
		switch s.metric {
		case distance.MetricDot:
			score = -score
		case distance.MetricCosine:
			score = 1 - score
		}
		sr.Heap.TryPushBounded(searcher.InternalCandidate{
			SegmentID: uint32(s.id),
			RowID:     globalRowID,
			Score:     score,
			Approx:    true,
		}, k)
	}

	return nil
}

func (s *shard) Rerank(ctx context.Context, q []float32, cands []model.Candidate, dst []model.Candidate) ([]model.Candidate, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return nil, fmt.Errorf("memtable is closed")
	}

	distFunc, err := distance.Provider(s.metric)
	if err != nil {
		return nil, err
	}

	for _, c := range cands {
		if c.Loc.SegmentID != s.id {
			continue
		}

		rowID := uint32(c.Loc.RowID)
		vec, ok := s.vectors.GetVector(model.RowID(rowID))
		if !ok {
			continue
		}

		dist := distFunc(q, vec)

		c.Score = dist
		c.Approx = false
		dst = append(dst, c)
	}

	return dst, nil
}

func (s *shard) Fetch(ctx context.Context, rows []uint32, cols []string) (segment.RecordBatch, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return nil, fmt.Errorf("memtable is closed")
	}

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

	batch := &segment.SimpleRecordBatch{
		IDs: make([]model.ID, len(rows)),
	}
	if fetchVectors {
		batch.Vectors = make([][]float32, len(rows))
	}
	if fetchMetadata {
		batch.Metadatas = make([]metadata.Document, len(rows))
	}
	if fetchPayload {
		batch.Payloads = make([][]byte, len(rows))
	}

	for i, rowID := range rows {
		if id, ok := s.ids.Get(rowID); ok {
			batch.IDs[i] = id
		} else {
			return nil, fmt.Errorf("rowID %d out of bounds (count=%d, shard=%d)", rowID, uint32(s.ids.Count()), s.shardIdx)
		}

		if fetchVectors {
			vec, ok := s.vectors.GetVector(model.RowID(rowID))
			if !ok {
				return nil, fmt.Errorf("vector not found for rowID %d", rowID)
			}

			// Vectors are immutable in LSM (Update = Delete + Insert), so we can return
			// the slice directly without copying. The underlying storage (ColumnarStore)
			// uses copy-on-write for growth, so old slices remain valid.
			batch.Vectors[i] = vec
		}

		if fetchMetadata {
			if interned, ok := s.metadata.Get(rowID); ok && interned != nil {
				batch.Metadatas[i] = metadata.Unintern(interned)
			}
		}

		if fetchPayload {
			if pl, ok := s.payloads.Get(rowID); ok {
				batch.Payloads[i] = pl
			}
		}
	}

	return batch, nil
}

// FetchInto resolves RowIDs to payload columns using a pre-allocated arena.
// For memtable, this is similar to Fetch since the data is already in-memory.
// The arena is used for consistency with the interface but memtable benefits less
// from arena pooling since vectors are already zero-copy from columnar storage.
func (s *shard) FetchInto(ctx context.Context, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return nil, fmt.Errorf("memtable is closed")
	}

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

	batchSize := len(rows)

	// Ensure arena has capacity
	arena.EnsureCapacity(batchSize, s.dim)
	arena.Reset(batchSize)
	arena.SetDimension(s.dim)

	// Pre-size slices
	arena.IDs = arena.IDs[:batchSize]
	if fetchVectors {
		arena.Vectors = arena.Vectors[:batchSize]
	}
	if fetchMetadata {
		arena.Metadatas = arena.Metadatas[:batchSize]
	}
	if fetchPayload {
		arena.Payloads = arena.Payloads[:batchSize]
	}

	for i, rowID := range rows {
		if id, ok := s.ids.Get(rowID); ok {
			arena.IDs[i] = id
		} else {
			return nil, fmt.Errorf("rowID %d out of bounds (count=%d, shard=%d)", rowID, uint32(s.ids.Count()), s.shardIdx)
		}

		if fetchVectors {
			vec, ok := s.vectors.GetVector(model.RowID(rowID))
			if !ok {
				return nil, fmt.Errorf("vector not found for rowID %d", rowID)
			}
			// Memtable vectors are already zero-copy, no need to use arena backing
			arena.Vectors[i] = vec
		}

		if fetchMetadata {
			if interned, ok := s.metadata.Get(rowID); ok && interned != nil {
				// Use arena's pooled metadata map
				md := arena.AcquireMetadata(i)
				for k, v := range interned {
					(*md)[k.Value()] = v
				}
				arena.Metadatas[i] = *md
			}
		}

		if fetchPayload {
			if pl, ok := s.payloads.Get(rowID); ok {
				arena.Payloads[i] = pl
			}
		}
	}

	return arena.BuildRecordBatch(fetchVectors, fetchMetadata, fetchPayload), nil
}

// FetchIntoReqs fetches data for the given fetch requests and writes directly into the provided batch.
// This is an optimized path that avoids allocating intermediate batches and separate rowIDs/indices slices.
func (s *shard) FetchIntoReqs(ctx context.Context, reqs []fetchReq, batch *segment.SimpleRecordBatch) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return fmt.Errorf("memtable is closed")
	}

	fetchVectors := batch.Vectors != nil
	fetchMetadata := batch.Metadatas != nil
	fetchPayload := batch.Payloads != nil

	for _, r := range reqs {
		rowID := r.rowID
		dstIdx := r.origIdx

		if id, ok := s.ids.Get(rowID); ok {
			batch.IDs[dstIdx] = id
		} else {
			return fmt.Errorf("rowID %d out of bounds (count=%d, shard=%d)", rowID, uint32(s.ids.Count()), s.shardIdx)
		}

		if fetchVectors {
			vec, ok := s.vectors.GetVector(model.RowID(rowID))
			if !ok {
				return fmt.Errorf("vector not found for rowID %d", rowID)
			}
			batch.Vectors[dstIdx] = vec
		}

		if fetchMetadata {
			if interned, ok := s.metadata.Get(rowID); ok && interned != nil {
				batch.Metadatas[dstIdx] = metadata.Unintern(interned)
			}
		}

		if fetchPayload {
			if pl, ok := s.payloads.Get(rowID); ok {
				batch.Payloads[dstIdx] = pl
			}
		}
	}

	return nil
}

func (s *shard) FetchIDs(ctx context.Context, rows []uint32, dst []model.ID) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return fmt.Errorf("memtable is closed")
	}

	if len(dst) != len(rows) {
		return fmt.Errorf("dst length mismatch")
	}

	for i, rowID := range rows {
		// If rowID is out of bounds (race between HNSW index and s.ids update/fill),
		// we treat it as an invalid/deleted ID (0).
		if id, ok := s.ids.Get(rowID); ok {
			dst[i] = id
		} else {
			// This happens if HNSW allocated an ID but the transaction failed (timeout)
			// and we haven't "filled the gap" yet in s.ids.
			// Return 0 (invalid ID) instead of failing the whole batch.
			dst[i] = 0
		}
	}
	return nil
}

// Iterate iterates over all valid (non-deleted) vectors in the memtable.
// The context is used for cancellation during long iterations.
func (s *shard) Iterate(ctx context.Context, fn func(rowID uint32, id model.ID, vec []float32, md metadata.Document, payload []byte) error) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return fmt.Errorf("memtable is closed")
	}

	total := uint32(s.ids.Count())

	// Iterate 0..Count
	for i := range total {
		// Periodic context check (every 256 rows)
		if i&255 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		rowID := i

		// Check if deleted in HNSW
		if !s.idx.ContainsID(uint64(rowID)) {
			continue
		}

		id, ok := s.ids.Get(rowID)
		if !ok {
			// Should not happen if count is correct
			continue
		}

		vec, ok := s.vectors.GetVector(model.RowID(rowID))
		if !ok {
			continue
		}

		var md metadata.Document
		if interned, ok := s.metadata.Get(rowID); ok && interned != nil {
			md = make(metadata.Document, len(interned))
			for k, v := range interned {
				md[k.Value()] = v
			}
		}

		var payload []byte
		if pl, ok := s.payloads.Get(rowID); ok {
			payload = pl
		}

		if err := fn(rowID, id, vec, md, payload); err != nil {
			return err
		}
	}
	return nil
}

// Size returns the estimated memory usage in bytes.
func (s *shard) Size() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.idx == nil {
		return 0
	}

	size := int64(0)
	// HNSW size
	size += s.idx.Size()

	// Vectors size
	if v, ok := s.vectors.(interface{ Size() int64 }); ok {
		size += v.Size()
	}

	// IDs size (approx)
	size += int64(uint32(s.ids.Count())) * 8
	// Metadata pointers size? (approx)
	size += int64(s.metadata.Count()) * 8 // Pointers
	// Payloads pointers (slice headers)
	size += int64(s.payloads.Count()) * 24

	return size
}

// Advise is a no-op for MemTable.
func (s *shard) Advise(pattern segment.AccessPattern) error {
	return nil
}

func defaultSearchBreadth(k int) int { return max(k+100, 200) }

// PreferScan avoids graph traversal when the default search budget covers
// at least the average number of rows per shard.
func PreferScan(rows uint32, k int) bool {
	return uint64(rows) <= shardCount*uint64(defaultSearchBreadth(k))
}
