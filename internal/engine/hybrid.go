package engine

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/model"
)

// A selector-aware index can discard ineligible lexical matches before top-k.
type filteredIndex interface {
	SearchFiltered(context.Context, string, int, func(model.ID) (bool, error)) ([]model.Candidate, error)
}

// HybridSearch combines one-based ranks from eligible vector and text results.
// Both rankings and the final projection use the same read view.
func (e *Engine) HybridSearch(ctx context.Context, q []float32, text string, k, rrfK int, opts ...func(*model.SearchOptions)) (rows []model.Candidate, err error) {
	start := time.Now()
	o, err := searchOptions(k, opts)
	if err != nil {
		return nil, err
	}
	if rrfK < 0 {
		return nil, fmt.Errorf("%w: negative rank constant", ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() {
		return nil, ErrClosed
	}
	if e.lexicalIndex == nil {
		return nil, fmt.Errorf("%w: lexical index not configured", ErrInvalidArgument)
	}
	if o.Stats != nil {
		defer func() {
			o.Stats.TotalDurationMicros = time.Since(start).Microseconds()
			o.Stats.CandidatesReturned = len(rows)
			o.Stats.Strategy = "hybrid"
		}()
	}
	live := e.pkIndex.Count()
	k = min(k, live)
	window := min(live, max(50, k+min(k, live-k)))
	vector := o
	vector.K = window
	vector.IncludeVector, vector.IncludeMetadata, vector.IncludePayload = false, false, false
	vec, err := e.searchLocked(ctx, q, vector)
	if err != nil || k == 0 {
		return nil, err
	}
	lsn := e.lsn.Load()
	snap := e.current.Load()
	eligible := func(id model.ID) (bool, error) {
		loc, ok := e.pkIndex.Get(id, lsn)
		if !ok || o.Filter == nil {
			return ok, nil
		}
		seg := snap.segment(loc.SegmentID)
		if seg == nil {
			return false, ErrCorrupt
		}
		row := uint32(loc.RowID)
		if stored, ok := seg.GetID(ctx, row); !ok || stored != id {
			return false, ErrCorrupt
		}
		return seg.MatchesMetadata(ctx, row, o.Filter)
	}
	var lex []model.Candidate
	idx, filtered := e.lexicalIndex.(filteredIndex)
	if filtered {
		lex, err = idx.SearchFiltered(ctx, text, window, eligible)
	} else {
		// Plug-ins without selector support must expose the full ranking for a filter.
		limit := window
		if o.Filter != nil {
			limit = live
		}
		lex, err = e.lexicalIndex.Search(ctx, text, limit)
	}
	if err != nil {
		return nil, fmt.Errorf("lexical search: %w", err)
	}
	scores := make(map[model.ID]float64, len(vec))
	for rank, row := range vec {
		scores[row.ID] = 1 / (float64(rrfK) + float64(rank+1))
	}
	seen := make(map[model.ID]struct{}, min(window, len(lex)))
	for _, row := range lex {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if _, ok := seen[row.ID]; ok {
			continue
		}
		// Verify third-party results even when a plug-in implements SearchFiltered.
		if ok, err := eligible(row.ID); err != nil {
			return nil, err
		} else if !ok {
			continue
		}
		seen[row.ID] = struct{}{}
		scores[row.ID] += 1 / (float64(rrfK) + float64(len(seen)))
		if len(seen) == window {
			break
		}
	}
	rows = make([]model.Candidate, 0, len(scores))
	for id, score := range scores {
		loc, ok := e.pkIndex.Get(id, lsn)
		if ok {
			rows = append(rows, model.Candidate{ID: id, Loc: loc, Score: float32(score)})
		}
	}
	slices.SortFunc(rows, compareFused)
	rows = rows[:min(len(rows), k)]
	s := searcher.Get()
	defer searcher.Put(s)
	if err := e.materialize(ctx, snap, rows, o, s); err != nil {
		return nil, err
	}
	slices.SortFunc(rows, compareFused)
	return rows, nil
}

func compareFused(a, b model.Candidate) int {
	if a.Score != b.Score {
		return cmp.Compare(b.Score, a.Score)
	}
	return cmp.Compare(a.ID, b.ID)
}
