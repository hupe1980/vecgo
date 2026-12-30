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
	view, err := e.beginRead(ctx)
	if err != nil {
		return nil, err
	}
	defer view.release()
	if err := e.checkText(); err != nil {
		return nil, err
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
	vec, err := view.rank(ctx, q, vector, nil, &strategy)
	if err != nil || k == 0 {
		return nil, err
	}
	lex, _, err := view.rankText(ctx, text, window, o.Filter)
	if err != nil {
		return nil, err
	}
	scores := make(map[model.ID]fusionRanks, len(vec))
	for rank, row := range vec {
		scores[row.ID] = fusionRanks{first: uint64(rank + 1)}
	}
	for i, row := range lex {
		r := scores[row.ID]
		r.second = uint64(i + 1)
		if r.first == 0 || r.first > r.second {
			r.first, r.second = r.second, r.first
		}
		scores[row.ID] = r
	}
	rows = make([]model.Candidate, 0, len(scores))
	for id, score := range scores {
		loc, ok := e.pkIndex.Get(id)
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
	if o.IncludeVector || o.IncludeMetadata || o.IncludePayload {
		s := searcher.Get()
		defer searcher.Put(s)
		if err := view.materialize(ctx, rows, o, s); err != nil {
			return nil, err
		}
		slices.SortFunc(rows, compareFused)
	}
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
