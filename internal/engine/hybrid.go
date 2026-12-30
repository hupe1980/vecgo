package engine

import (
	"cmp"
	"context"
	"fmt"
	"math/big"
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
	defer func() { e.metrics.OnSearch(time.Since(start), "hybrid", o.K, len(rows), err) }()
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
	// A plug-in can reuse the caller's filter during the lexical search.
	o.Filter = o.Filter.Clone()
	live := e.pkIndex.Count()
	k = min(k, live)
	window := min(live, max(50, k+min(k, live-k)))
	vector := o
	vector.K = window
	vector.IncludeVector, vector.IncludeMetadata, vector.IncludePayload = false, false, false
	var strategy string
	vec, err := e.searchLocked(ctx, q, vector, nil, &strategy)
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
		var keys [1]model.ID
		if err := seg.FetchIDs(ctx, []uint32{row}, keys[:]); err != nil {
			return false, err
		}
		if keys[0] != id {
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
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	scores := make(map[model.ID]fusionRanks, len(vec))
	for rank, row := range vec {
		scores[row.ID] = fusionRanks{first: uint64(rank + 1)}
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
		r := scores[row.ID]
		r.second = uint64(len(seen))
		if r.first == 0 || r.first > r.second {
			r.first, r.second = r.second, r.first
		}
		scores[row.ID] = r
		if len(seen) == window {
			break
		}
	}
	rows = make([]model.Candidate, 0, len(scores))
	for id, score := range scores {
		loc, ok := e.pkIndex.Get(id, lsn)
		if ok {
			rows = append(rows, model.Candidate{ID: id, Loc: loc, Score: score.value(uint64(rrfK))})
		}
	}
	compareFused := func(a, b model.Candidate) int {
		if c := scores[a.ID].compare(scores[b.ID], uint64(rrfK)); c != 0 {
			return c
		}
		return cmp.Compare(a.ID, b.ID)
	}
	slices.SortFunc(rows, compareFused)
	rows = rows[:min(len(rows), k)]
	s := searcher.Get()
	defer searcher.Put(s)
	if err := e.materialize(ctx, snap, rows, o, s); err != nil {
		return nil, err
	}
	slices.SortFunc(rows, compareFused)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return rows, nil
}

// fusionRanks stores the smaller rank first. A zero second rank means
// the record occurred in only one of the source lists.
type fusionRanks struct{ first, second uint64 }

func (r fusionRanks) value(k uint64) float32 {
	score := 1 / float64(k+r.first)
	if r.second != 0 {
		score += 1 / float64(k+r.second)
	}
	return float32(score)
}

// compare orders exact reciprocal sums. Two denominators below 2^21
// give cross products below 2^64, including the sum of two numerators.
func (r fusionRanks) compare(s fusionRanks, k uint64) int {
	if r == s {
		return 0
	}
	if r.second == 0 && s.second == 0 {
		return cmp.Compare(r.first, s.first)
	}
	if k+max(r.first, r.second, s.first, s.second) < 1<<21 {
		a, b := r.fraction(k)
		c, d := s.fraction(k)
		return cmp.Compare(c*b, a*d)
	}
	return s.rational(k).Cmp(r.rational(k))
}

func (r fusionRanks) fraction(k uint64) (uint64, uint64) {
	a := k + r.first
	if r.second == 0 {
		return 1, a
	}
	b := k + r.second
	return a + b, a * b
}

// For unusually large rank constants even adjacent ranks can round to
// the same float64. Form denominators before division without signed overflow.
func (r fusionRanks) rational(k uint64) *big.Rat {
	reciprocal := func(rank uint64) *big.Rat {
		return new(big.Rat).SetFrac(big.NewInt(1), new(big.Int).SetUint64(k+rank))
	}
	v := reciprocal(r.first)
	if r.second != 0 {
		v.Add(v, reciprocal(r.second))
	}
	return v
}
