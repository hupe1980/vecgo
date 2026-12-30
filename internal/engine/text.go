package engine

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

func (e *Engine) checkText() error {
	if e.lexicalIndex == nil {
		return fmt.Errorf("%w: configure text search with WithLexicalIndex", ErrInvalidArgument)
	}
	return e.lexicalErr
}

// TextSearch returns owned keyword matches in index order.
func (e *Engine) TextSearch(ctx context.Context, text string, k int, opts ...func(*model.SearchOptions)) (rows []model.Candidate, err error) {
	start := time.Now()
	o, err := searchOptions(k, opts)
	if err != nil {
		return nil, err
	}
	defer func() {
		elapsed := time.Since(start)
		if o.Stats != nil {
			o.Stats.TotalDurationMicros = elapsed.Microseconds()
			o.Stats.CandidatesReturned = len(rows)
			o.Stats.Strategy = "text"
		}
		e.metrics.OnSearch(elapsed, "text", k, len(rows), err)
	}()
	view, err := e.beginRead(ctx)
	if err != nil {
		return nil, err
	}
	defer view.release()
	if err = e.checkText(); err != nil {
		return nil, err
	}
	rows, positions, err := view.rankText(ctx, text, min(k, e.pkIndex.Count()), o.Filter.Clone())
	if err != nil || len(rows) == 0 {
		return nil, err
	}
	if o.IncludeMetadata || o.IncludeVector || o.IncludePayload {
		s := searcher.Get()
		defer searcher.Put(s)
		if err := view.materialize(ctx, rows, o, s); err != nil {
			return nil, err
		}
		// Fetch groups rows by segment. Restore the original order in linear
		// time even when distinct index scores round to the same float32.
		for i := range rows {
			for positions[rows[i].ID] != i {
				j := positions[rows[i].ID]
				rows[i], rows[j] = rows[j], rows[i]
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

// rankText keeps index order but takes identity and location from the read view.
func (view *readView) rankText(ctx context.Context, text string, limit int, filter *metadata.FilterSet) ([]model.Candidate, map[model.ID]int, error) {
	if limit == 0 {
		return nil, nil, ctx.Err()
	}
	e := view.engine
	eligible := func(id model.ID) (bool, error) {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		loc, ok := e.pkIndex.Get(id)
		if !ok || filter == nil {
			return ok, nil
		}
		seg := view.snap.segment(loc.SegmentID)
		if seg == nil {
			return false, ErrCorrupt
		}
		row := uint32(loc.RowID)
		var keys [1]model.ID
		if err := seg.FetchIDs(ctx, []uint32{row}, keys[:]); err != nil {
			return false, err
		}
		if keys[0] != id {
			return false, ErrCorrupt
		}
		return seg.MatchesMetadata(ctx, row, filter)
	}
	var hits []model.Candidate
	var err error
	if idx, ok := e.lexicalIndex.(lexical.FilteredIndex); ok {
		hits, err = idx.SearchFiltered(ctx, text, limit, eligible)
	} else {
		// A filtered query may need the last match from a plain index.
		n := limit
		if filter != nil {
			n = e.pkIndex.Count()
		}
		hits, err = e.lexicalIndex.Search(ctx, text, n)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("lexical search: %w", err)
	}
	n := min(len(hits), limit)
	rows := make([]model.Candidate, 0, n)
	positions := make(map[model.ID]int, n)
	for _, hit := range hits {
		if _, seen := positions[hit.ID]; seen {
			continue
		}
		// Also recheck plug-ins that claim to have applied the predicate.
		if ok, err := eligible(hit.ID); err != nil {
			return nil, nil, err
		} else if !ok {
			continue
		}
		if math.IsNaN(float64(hit.Score)) || math.IsInf(float64(hit.Score), 0) {
			return nil, nil, fmt.Errorf("%w: nonfinite lexical score for %d", ErrInvalidArgument, hit.ID)
		}
		loc, _ := e.pkIndex.Get(hit.ID)
		positions[hit.ID] = len(rows)
		rows = append(rows, model.Candidate{ID: hit.ID, Loc: loc, Score: hit.Score})
		if len(rows) == limit {
			break
		}
	}
	return rows, positions, ctx.Err()
}
