package memtable

import (
	"context"
	"fmt"
	"slices"
	"sync"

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
	mu           sync.RWMutex
	acquirer     arena.MemoryAcquirer
	payloadBytes int64
	id           model.SegmentID
	rowLimit     uint32
	shardIdx     uint8 // Index of this shard (0-15)
	dim          int
	metric       distance.Metric
	idx          *idxhnsw.HNSW
	vectors      vectorstore.VectorStore
	ids          column[model.ID]
	metadata     column[metadata.InternedDocument]
	payloads     column[[]byte]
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

	// Reserve the last packed row so the table count also fits in uint32.
	limit := uint32(rowIdMask + 1)
	if shardIdx == shardMask {
		limit--
	}
	return &shard{
		id: id, shardIdx: shardIdx, rowLimit: limit, dim: dim, metric: metric, acquirer: acquirer, vectors: store,
	}, nil
}

// ensureGraph runs under the shard write lock. Empty tables, including the
// replacement needed during commit, hold no graph pages or vector capacity.
func (s *shard) ensureGraph() error {
	if s.idx != nil {
		return nil
	}
	if s.vectors == nil {
		return fmt.Errorf("memtable is closed")
	}
	h, err := idxhnsw.New(func(o *idxhnsw.Options) {
		o.Exclusive = true
		o.M = 32
		o.EF = 300
		o.Dimension = s.dim
		o.DistanceType = s.metric
		o.Vectors = s.vectors
		o.MemoryAcquirer = s.acquirer
		o.InitialArenaSize = 256 << 10
	})
	if err != nil {
		return fmt.Errorf("create active graph: %w", err)
	}
	s.idx = h
	return nil
}

// insertLocked runs under mu after ensureGraph. Check capacity before
// allocating a graph node, even when earlier inserts left gaps.
func (s *shard) insertLocked(id model.ID, vec []float32, md metadata.Document, payload []byte, deferred bool) (model.RowID, error) {
	if s.idx.NextOrdinal() >= s.rowLimit {
		return 0, fmt.Errorf("active shard %d is full: commit before inserting more rows", s.shardIdx)
	}
	var rowID model.RowID
	var err error
	if deferred || s.metric == distance.MetricDot {
		rowID, err = s.idx.InsertDeferred(vec)
	} else {
		rowID, err = s.idx.Insert(vec)
	}
	if err != nil {
		return 0, err
	}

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
		for range gap {
			s.ids.Append(0) // Placeholder ID
			s.metadata.Append(nil)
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
	s.payloadBytes += int64(len(payload))

	return model.RowID(s.shardIdx)<<28 | rowID, nil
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

func (s *shard) search(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, searcherCtx *searcher.Searcher) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.vectors == nil {
		return fmt.Errorf("memtable is closed")
	}
	if s.idx == nil {
		return nil
	}

	// The HNSW filter receives shard-local row numbers. Exact scans apply
	// eligibility to the packed segment row before bounding the result set.
	if opts.Exact {
		return s.scanLocked(ctx, q, k, filter, opts, searcherCtx)
	}

	hnswOpts := &idxhnsw.SearchOptions{
		EFSearch: opts.NProbes,
	}
	if hnswOpts.EFSearch == 0 {
		hnswOpts.EFSearch = defaultSearchBreadth(k)
	}

	sr := searcherCtx
	if err := s.idx.KNNSearchWithContext(ctx, sr, q, k, hnswOpts); err != nil {
		return err
	}

	// A disconnected neighborhood can exhaust the frontier early. Discard
	// the partial set before scanning so no key competes twice.
	if sr.Candidates.Len() < min(k, s.idx.VectorCount()) {
		sr.Candidates.Reset()
		sr.FilterGateStats.GraphFallbacks++
		return s.scanLocked(ctx, q, k, filter, opts, sr)
	}

	// Merge local candidates into the global heap using packed row IDs.
	results := sr.Candidates
	for results.Len() > 0 {
		item, _ := results.PopItem()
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
		id, ok := s.ids.Get(uint32(item.Node))
		if !ok {
			return fmt.Errorf("missing key for graph row %d", item.Node)
		}
		sr.Heap.TryPushBounded(searcher.InternalCandidate{ID: id,
			SegmentID: s.id,
			RowID:     globalRowID,
			Score:     score,
			Approx:    true,
		}, k)
	}

	return nil
}

func (s *shard) scanLocked(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, searcherCtx *searcher.Searcher) error {
	score, err := distance.Provider(s.metric)
	if err != nil {
		return err
	}
	for row := range uint32(s.ids.Count()) {
		if row&255 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		global := uint32(s.shardIdx)<<28 | row
		id, ok := s.ids.Get(row)
		if !ok || id == 0 || !s.idx.ContainsID(uint64(row)) {
			continue
		}
		srStats := &searcherCtx.FilterGateStats
		srStats.NodesVisited++
		if filter != nil && !filter.Matches(global) {
			continue
		}
		if opts.Filter != nil {
			doc, ok := s.metadata.Get(row)
			if !ok {
				return segment.ErrCorrupt
			}
			if !opts.Filter.MatchesInterned(doc) {
				continue
			}
		}
		vec, ok := s.vectors.GetVector(model.RowID(row))
		if !ok {
			return fmt.Errorf("missing active vector at row %d", global)
		}
		srStats.NodesPassedFilter++
		srStats.CandidatesEvaluated++
		srStats.DistanceComputations++
		d := score(q, vec)
		if searcherCtx.Heap.Competitive(d, k) {
			searcherCtx.Heap.TryPushBounded(searcher.InternalCandidate{ID: id, SegmentID: s.id, RowID: global, Score: d}, k)
		}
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

// Iterate iterates over all valid (non-deleted) vectors in the memtable.
// The context is used for cancellation during long iterations.
func (s *shard) Iterate(ctx context.Context, fn func(rowID uint32, id model.ID, vec []float32, md metadata.Document, payload []byte) error) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.vectors == nil {
		return fmt.Errorf("memtable is closed")
	}
	if s.idx == nil {
		return nil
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

	// Account for allocated ID, metadata and payload slots.
	size := s.idx.Size() + s.payloadBytes + int64((s.ids.Count()+pageSize-1)/pageSize)*pageSize*40
	if v, ok := s.vectors.(interface{ Size() int64 }); ok {
		size += v.Size()
	}
	return size
}

// Advise is a no-op for MemTable.
func (s *shard) Advise(pattern segment.AccessPattern) error {
	return nil
}

func defaultSearchBreadth(k int) int { return max(k+100, 200) }

// PreferScan favors sequential scoring when the default frontier alone
// covers a quarter of an average shard. Graph traversal also scores the
// neighbors of expanded rows and pays for queue maintenance.
func PreferScan(rows uint32, k int) bool {
	return uint64(rows) <= 4*shardCount*uint64(defaultSearchBreadth(k))
}
