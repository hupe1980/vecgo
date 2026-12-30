package engine

import (
	"cmp"
	"context"
	"fmt"
	"iter"
	"math"
	"runtime"
	"slices"
	"sync/atomic"
	"time"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/diskann"
	"github.com/hupe1980/vecgo/internal/segment/memtable"
	"github.com/hupe1980/vecgo/model"
	"golang.org/x/sync/errgroup"
)

func searchOptions(k int, opts []func(*model.SearchOptions)) (model.SearchOptions, error) {
	o := model.SearchOptions{K: k, RefineFactor: 1, IncludeMetadata: true, IncludePayload: true}
	invalid := false
	for _, opt := range opts {
		if opt == nil {
			invalid = true
			continue
		}
		opt(&o)
	}
	if o.Stats != nil {
		*o.Stats = model.QueryStats{}
	}
	if invalid {
		return o, ErrInvalidArgument
	}
	if k <= 0 || o.NProbes < 0 || o.RefineFactor < 1 || math.IsNaN(float64(o.RefineFactor)) || math.IsInf(float64(o.RefineFactor), 0) {
		return o, fmt.Errorf("%w: expected positive k, nonnegative probes and a finite refine factor >= 1", ErrInvalidArgument)
	}
	if err := o.Filter.Validate(); err != nil {
		return o, fmt.Errorf("%w: %w", ErrInvalidArgument, err)
	}
	o.K = k
	if o.Filter != nil && len(o.Filter.Filters) == 0 {
		o.Filter = nil
	}
	return o, nil
}

// Search returns owned candidates in best-first order.
func (e *Engine) Search(ctx context.Context, q []float32, k int, opts ...func(*model.SearchOptions)) ([]model.Candidate, error) {
	o, err := searchOptions(k, opts)
	if err != nil {
		return nil, err
	}
	return e.search(ctx, q, o, nil)
}

func (e *Engine) search(ctx context.Context, q []float32, o model.SearchOptions, threshold *float32) (out []model.Candidate, err error) {
	start := time.Now()
	strategy := ""
	defer func() {
		if o.Stats != nil {
			o.Stats.TotalDurationMicros = time.Since(start).Microseconds()
			o.Stats.CandidatesReturned = len(out)
			o.Stats.Strategy = strategy
		}
		e.metrics.OnSearch(time.Since(start), strategy, o.K, len(out), err)
	}()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, ErrClosed
	}
	return e.searchLocked(ctx, q, o, threshold, &strategy)
}

// SearchIter releases the engine read lock before invoking caller code.
func (e *Engine) SearchIter(ctx context.Context, q []float32, k int, opts ...func(*model.SearchOptions)) iter.Seq2[model.Candidate, error] {
	return func(yield func(model.Candidate, error) bool) {
		rows, err := e.Search(ctx, q, k, opts...)
		if err != nil {
			yield(model.Candidate{}, err)
			return
		}
		for _, row := range rows {
			if err := ctx.Err(); err != nil {
				yield(model.Candidate{}, err)
				return
			}
			if !yield(row, nil) {
				return
			}
		}
	}
}

// searchLocked uses one visibility boundary and one bounded heap across segments.
func (e *Engine) searchLocked(ctx context.Context, q []float32, o model.SearchOptions, threshold *float32, strategy *string) ([]model.Candidate, error) {
	if err := e.validateVector(q); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	live := e.pkIndex.Count()
	k := min(live, o.K)
	if k == 0 {
		*strategy = "empty"
		return nil, nil
	}
	if e.metric == distance.MetricCosine {
		q = slices.Clone(q)
		if !distance.NormalizeL2InPlace(q) {
			return nil, fmt.Errorf("%w: zero cosine query", ErrInvalidArgument)
		}
	}
	o.NProbes = min(o.NProbes, live)
	pool := int(min(float64(live), math.Ceil(float64(k)*float64(o.RefineFactor))))
	// The engine has already accounted for refinement. Avoid a second multiplier in the graph.
	o.RefineFactor = 1
	if o.Exact || o.Filter != nil {
		pool = k
	}
	snap := e.current.Load()
	s := searcher.Get()
	defer searcher.Put(s)
	descending := e.metric != distance.MetricL2
	s.Heap.Reset(descending)
	start := time.Now()
	visit := func(seg segment.Segment) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		rows := seg.RowCount()
		if rows == 0 {
			return nil
		}
		var filter segment.Filter
		if t := e.tombstones[seg.ID()]; t != nil {
			filter = e.acquireTombstoneFilter(t, e.lsn.Load())
		}
		local := o
		kind, reason := "flat", ""
		switch {
		case o.Exact:
			reason = "requested by caller"
		case o.Filter != nil:
			reason = "metadata filter"
		case filter != nil:
			reason = "deleted rows"
		default:
			switch x := seg.(type) {
			case *memtable.MemTable:
				kind = "hnsw"
				if x.HasDeferred() {
					reason = "deferred inserts"
				} else if o.NProbes == 0 && memtable.PreferScan(rows, pool) {
					reason = "graph budget covers average shard"
				}
			case *diskann.Segment:
				kind = "diskann"
				if e.metric != distance.MetricL2 {
					reason = "graph requires L2"
				}
			}
		}
		local.Exact = reason != ""
		if local.Exact {
			kind = "exact"
		}
		before := s.FilterGateStats
		var t time.Time
		if o.Stats != nil {
			t = time.Now()
		}
		err := seg.Search(ctx, q, pool, filter, local, s)
		if kind == "diskann" && s.FilterGateStats.BruteForceSegments > before.BruteForceSegments {
			kind, reason = "exact", "graph returned too few candidates"
		}
		if *strategy == "" {
			*strategy = kind
		} else if *strategy != kind {
			*strategy = "mixed"
		}
		if err != nil || o.Stats == nil {
			return err
		}
		encoding := "None"
		if enc, ok := seg.(interface{ Encoding() string }); ok {
			encoding = enc.Encoding()
		}
		stats := o.Stats
		stats.SegmentsSearched++
		stats.SegmentStats = append(stats.SegmentStats, model.SegmentQueryStats{
			SegmentID: seg.ID(), IndexType: kind, Reason: reason, Encoding: encoding, DurationMicros: time.Since(t).Microseconds(),
			DistanceComputations: int64(s.FilterGateStats.DistanceComputations - before.DistanceComputations),
			NodesVisited:         int64(s.FilterGateStats.NodesVisited - before.NodesVisited),
			CandidatesFound:      s.FilterGateStats.CandidatesEvaluated - before.CandidatesEvaluated,
		})
		return nil
	}
	if snap.active != nil {
		if err := visit(snap.active); err != nil {
			return nil, err
		}
	}
	for _, seg := range snap.sortedSegments {
		if err := visit(seg.Segment); err != nil {
			return nil, err
		}
	}
	if o.Stats != nil {
		o.Stats.SearchTimeMicros = time.Since(start).Microseconds()
	}
	merge := time.Now()
	if err := rerank(ctx, snap, q, k, s); err != nil {
		return nil, err
	}
	for _, r := range s.Results {
		if math.IsInf(float64(r.Score), 0) || math.IsNaN(float64(r.Score)) {
			return nil, fmt.Errorf("%w: nonfinite score", ErrCorrupt)
		}
	}
	if threshold != nil {
		s.Results = slices.DeleteFunc(s.Results, func(r model.Candidate) bool {
			if descending {
				return r.Score < *threshold
			}
			return r.Score > *threshold
		})
	}
	if err := e.materialize(ctx, snap, s.Results, o, s); err != nil {
		return nil, err
	}
	slices.SortFunc(s.Results, func(a, b model.Candidate) int {
		if c := cmp.Compare(a.Score, b.Score); c != 0 {
			if descending {
				return -c
			}
			return c
		}
		return cmp.Compare(a.ID, b.ID)
	})
	if o.Stats != nil {
		st := &s.FilterGateStats
		o.Stats.MergeTimeMicros = time.Since(merge).Microseconds()
		o.Stats.DistanceComputations = int64(st.DistanceComputations)
		o.Stats.DistanceShortCircuits = int64(st.DistanceShortCircuits)
		o.Stats.NodesVisited = int64(st.NodesVisited)
		o.Stats.CandidatesEvaluated = int64(st.CandidatesEvaluated)
		o.Stats.BruteForceSegments = st.BruteForceSegments
		o.Stats.HNSWSegments = st.HNSWSegments
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return slices.Clone(s.Results), nil
}

func (snap *Snapshot) segment(id model.SegmentID) segment.Segment {
	if snap.active != nil && snap.active.ID() == id {
		return snap.active
	}
	if r := snap.segments[id]; r != nil {
		return r.Segment
	}
	return nil
}

// rerank only recomputes approximate scores. Exact scans need no second pass.
func rerank(ctx context.Context, snap *Snapshot, q []float32, k int, s *searcher.Searcher) error {
	for _, c := range s.Heap.Candidates {
		if c.Approx {
			s.ModelScratch = append(s.ModelScratch, c.ToModel())
		}
	}
	if len(s.ModelScratch) > 0 {
		slices.SortFunc(s.ModelScratch, bySegment)
		for rest := s.ModelScratch; len(rest) > 0; {
			id := rest[0].Loc.SegmentID
			n := 1
			for n < len(rest) && rest[n].Loc.SegmentID == id {
				n++
			}
			var err error
			s.Results, err = snap.segment(id).Rerank(ctx, q, rest[:n], s.Results)
			if err != nil {
				return err
			}
			s.FilterGateStats.DistanceComputations += n
			rest = rest[n:]
		}
		for _, c := range s.Heap.Candidates {
			if !c.Approx {
				s.Results = append(s.Results, c.ToModel())
			}
		}
		s.Heap.Reset(s.Heap.Descending())
		for _, c := range s.Results {
			s.Heap.TryPushBounded(searcher.FromModel(c), k)
		}
		s.Results = s.Results[:0]
	}
	for s.Heap.Len() > k {
		s.Heap.Pop()
	}
	for _, c := range s.Heap.Candidates {
		s.Results = append(s.Results, c.ToModel())
	}
	return nil
}

func bySegment(a, b model.Candidate) int { return cmp.Compare(a.Loc.SegmentID, b.Loc.SegmentID) }

// materialize fetches only requested columns and copies all data out of pooled and mapped memory.
func (e *Engine) materialize(ctx context.Context, snap *Snapshot, results []model.Candidate, o model.SearchOptions, s *searcher.Searcher) error {
	cols := s.ScratchCols[:0]
	if o.IncludeVector {
		cols = append(cols, "vector")
	}
	if o.IncludeMetadata {
		cols = append(cols, "metadata")
	}
	if o.IncludePayload {
		cols = append(cols, "payload")
	}
	if len(cols) == 0 {
		return e.checkLocations(results)
	}
	slices.SortFunc(results, bySegment)
	for len(results) > 0 {
		id := results[0].Loc.SegmentID
		seg := snap.segment(id)
		n := 1
		for n < len(results) && results[n].Loc.SegmentID == id {
			n++
		}
		rows := results[:n]
		results = results[n:]
		s.ScratchIDs = s.ScratchIDs[:0]
		for _, row := range rows {
			s.ScratchIDs = append(s.ScratchIDs, uint32(row.Loc.RowID))
		}
		arena := segment.GetFetchArena()
		batch, err := seg.FetchInto(ctx, s.ScratchIDs, cols, arena)
		if err != nil {
			segment.PutFetchArena(arena)
			return err
		}
		for i := range rows {
			if rows[i].ID != batch.ID(i) {
				segment.PutFetchArena(arena)
				return fmt.Errorf("%w: inconsistent row key", ErrCorrupt)
			}
			if o.IncludeVector {
				rows[i].Vector = slices.Clone(batch.Vector(i))
			}
			if o.IncludeMetadata {
				rows[i].Metadata = batch.Metadata(i).Clone()
			}
			if o.IncludePayload {
				rows[i].Payload = copyPayload(batch.Payload(i))
			}
		}
		segment.PutFetchArena(arena)
		if err := e.checkLocations(rows); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) checkLocations(rows []model.Candidate) error {
	lsn := e.lsn.Load()
	for _, row := range rows {
		loc, ok := e.pkIndex.Get(row.ID, lsn)
		if !ok || loc != row.Loc {
			return fmt.Errorf("%w: inconsistent record %d", ErrCorrupt, row.ID)
		}
	}
	return nil
}

// BatchSearch bounds worker count and preserves input order. WithStats describes the last query.
func (e *Engine) BatchSearch(ctx context.Context, queries [][]float32, k int, opts ...func(*model.SearchOptions)) ([][]model.Candidate, error) {
	o, err := searchOptions(k, opts)
	if err != nil {
		return nil, err
	}
	if e.closed.Load() {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	workers := min(len(queries), runtime.GOMAXPROCS(0))
	if o.Stats != nil && workers > 1 {
		workers = 1
	}
	out := make([][]model.Candidate, len(queries))
	var next atomic.Int64
	g, workerCtx := errgroup.WithContext(ctx)
	for range workers {
		g.Go(func() error {
			for {
				i := int(next.Add(1) - 1)
				if i >= len(queries) {
					return nil
				}
				if o.Stats != nil {
					*o.Stats = model.QueryStats{}
				}
				rows, err := e.search(workerCtx, queries[i], o, nil)
				if err != nil {
					return fmt.Errorf("query %d: %w", i, err)
				}
				out[i] = rows
			}
		})
	}
	if err := g.Wait(); err != nil {
		return nil, err
	}
	return out, nil
}

// SearchThreshold includes scores at the cutoff. L2 uses a maximum squared distance.
func (e *Engine) SearchThreshold(ctx context.Context, q []float32, threshold float32, maxResults int, opts ...func(*model.SearchOptions)) ([]model.Candidate, error) {
	o, err := searchOptions(maxResults, opts)
	if err != nil {
		return nil, err
	}
	if math.IsNaN(float64(threshold)) {
		return nil, fmt.Errorf("%w: NaN threshold", ErrInvalidArgument)
	}
	return e.search(ctx, q, o, &threshold)
}
