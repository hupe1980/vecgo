package engine

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/model"
)

// SearchIDs performs exact ranking on the live intersection of ids and the filter.
func (e *Engine) SearchIDs(ctx context.Context, q []float32, ids []model.ID, k int, opts ...func(*model.SearchOptions)) (out []model.Candidate, err error) {
	o, err := searchOptions(k, opts)
	if err != nil {
		return nil, err
	}
	start := time.Now()
	defer func() { e.reportSearch(start, o, "ids", len(out), err) }()
	view, err := e.beginRead(ctx)
	if err != nil {
		return nil, err
	}
	defer view.release()
	q, err = e.prepareQuery(ctx, q)
	if err != nil {
		return nil, err
	}
	requests, err := view.resolve(ctx, ids)
	if err != nil || len(requests) == 0 {
		return nil, err
	}
	requests, err = distinctRows(ctx, requests, ids)
	if err != nil {
		return nil, err
	}
	score, err := distance.Provider(e.metric)
	if err != nil {
		return nil, err
	}
	s := searcher.Get()
	defer searcher.Put(s)
	s.Heap.Reset(e.metric != distance.MetricL2)
	arena := segment.GetFetchArena()
	defer segment.PutFetchArena(arena)
	o.K = min(k, len(requests))
	for len(requests) > 0 {
		sid := requests[0].loc.SegmentID
		seg := view.snap.segment(sid)
		if seg == nil {
			return nil, fmt.Errorf("%w: missing segment %d", ErrCorrupt, sid)
		}
		end := 1
		for end < len(requests) && requests[end].loc.SegmentID == sid {
			end++
		}
		if err := scoreIDs(ctx, seg, requests[:end], ids, q, score, o, s, arena); err != nil {
			return nil, err
		}
		requests = requests[end:]
	}
	var merge time.Time
	if o.Stats != nil {
		merge = time.Now()
		o.Stats.SearchTimeMicros = merge.Sub(start).Microseconds()
	}
	rows := make([]model.Candidate, len(s.Heap.Candidates))
	for i, c := range s.Heap.Candidates {
		rows[i] = c.ToModel()
	}
	if err := view.project(ctx, rows, o, s); err != nil {
		return nil, err
	}
	sortScores(rows, s.Heap.Descending())
	if o.Stats != nil {
		o.Stats.MergeTimeMicros = time.Since(merge).Microseconds()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

func distinctRows(ctx context.Context, requests []lookup, ids []model.ID) ([]lookup, error) {
	// Collapse runs before chunking so a duplicate cannot straddle two fetches.
	n := 0
	for i, r := range requests {
		if i%256 == 0 && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if n > 0 && requests[n-1].loc == r.loc {
			if ids[requests[n-1].slot] != ids[r.slot] {
				return nil, fmt.Errorf("%w: conflicting keys at %v", ErrCorrupt, r.loc)
			}
			continue
		}
		requests[n] = r
		n++
	}
	return requests[:n], nil
}

func scoreIDs(ctx context.Context, seg segment.Segment, reqs []lookup, ids []model.ID,
	q []float32, score distance.Func, o model.SearchOptions, s *searcher.Searcher, arena *segment.FetchArena,
) error {
	var start time.Time
	if o.Stats != nil {
		start = time.Now()
	}
	count := 0
	s.ScratchCols[0] = segment.ColVector
	for chunk := range slices.Chunk(reqs, vectorBatchSize(len(q))) {
		if err := ctx.Err(); err != nil {
			return err
		}
		rows := s.ScratchIDs[:0]
		for _, r := range chunk {
			rows = append(rows, uint32(r.loc.RowID))
		}
		if o.Filter != nil {
			// Check even the keys that the predicate will exclude.
			arena.PrepareColumns(len(rows), 0, []string{})
			keys := arena.IDs
			clear(keys)
			if err := seg.FetchIDs(ctx, rows, keys); err != nil {
				return err
			}
			kept := 0
			for i, row := range rows {
				if err := ctx.Err(); err != nil {
					return err
				}
				if keys[i] != ids[chunk[i].slot] {
					return fmt.Errorf("%w: inconsistent row key", ErrCorrupt)
				}
				match, err := seg.MatchesMetadata(ctx, row, o.Filter)
				if err != nil {
					return err
				}
				if match {
					chunk[kept] = chunk[i]
					rows[kept] = row
					kept++
				}
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			rows = rows[:kept]
			if kept == 0 {
				continue
			}
		}
		b, err := fetchRows(ctx, seg, rows, s.ScratchCols[:1], arena)
		if err != nil {
			return err
		}
		for i, row := range rows {
			id := ids[chunk[i].slot]
			if b.ID(i) != id || len(b.Vector(i)) != len(q) {
				return fmt.Errorf("%w: inconsistent vector row", ErrCorrupt)
			}
			d := score(q, b.Vector(i))
			if !segment.ValidScore(d) {
				return fmt.Errorf("%w: nonfinite score", ErrCorrupt)
			}
			s.Heap.TryPushBounded(searcher.InternalCandidate{ID: id, RowID: row, SegmentID: seg.ID(), Score: d}, o.K)
		}
		count += len(rows)
	}
	if st := o.Stats; st != nil {
		st.SegmentsSearched++
		st.BruteForceSegments++
		st.NodesVisited += int64(len(reqs))
		st.DistanceComputations += int64(count)
		st.CandidatesEvaluated += int64(count)
		st.SegmentStats = append(st.SegmentStats, model.SegmentQueryStats{
			SegmentID: seg.ID(), IndexType: "exact", Reason: "supplied IDs", Encoding: segmentEncoding(seg),
			DurationMicros: time.Since(start).Microseconds(),
			NodesVisited:   int64(len(reqs)), DistanceComputations: int64(count), CandidatesFound: count,
		})
	}
	return nil
}
