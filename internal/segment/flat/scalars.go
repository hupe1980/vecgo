package flat

import (
	"cmp"
	"context"
	"math"
	"slices"
	"sort"
	"unique"

	"github.com/hupe1980/vecgo/metadata"
)

// Each immutable column contains disjoint postings. Keeping integers and
// floats separate preserves all int64 values, including those above 2^53.
type scalarIndex map[string]*column

type column struct {
	discrete map[discreteKey][]uint32
	ints     []entry[int64]
	floats   []entry[float64]
}

// Keep interned strings as handles. A type prefix built with string
// concatenation would allocate on each lookup of a long string.
type discreteKey struct {
	text unique.Handle[string]
	kind metadata.Kind
	flag bool
}

func discrete(v metadata.Value) discreteKey {
	h, _ := v.StringHandle()
	return discreteKey{h, v.Kind, v.B}
}

type entry[T int64 | float64] struct {
	value T
	row   uint32
}

func (idx scalarIndex) add(row uint32, doc metadata.Document) {
	for key, v := range doc {
		c := idx[key]
		if c == nil {
			c = &column{}
			idx[key] = c
		}
		switch v.Kind {
		case metadata.KindInt:
			c.ints = append(c.ints, entry[int64]{v.I64, row})
		case metadata.KindFloat:
			if !math.IsNaN(v.F64) {
				c.floats = append(c.floats, entry[float64]{v.F64, row})
			}
		case metadata.KindNull, metadata.KindString, metadata.KindBool:
			if c.discrete == nil {
				c.discrete = make(map[discreteKey][]uint32)
			}
			k := discrete(v)
			c.discrete[k] = append(c.discrete[k], row)
		}
	}
}

func (idx scalarIndex) seal() {
	for _, c := range idx {
		slices.SortFunc(c.ints, compareEntry[int64])
		slices.SortFunc(c.floats, compareEntry[float64])
	}
}

func compareEntry[T int64 | float64](a, b entry[T]) int {
	return cmp.Compare(a.value, b.value)
}

// Use the public predicate for boundary comparisons so mixed numeric types
// have exactly the same ordering as document evaluation.
func matching[T int64 | float64](rows []entry[T], f metadata.Filter, wrap func(T) metadata.Value) []entry[T] {
	bound := func(op metadata.Operator) int {
		test := metadata.Filter{Operator: op, Value: f.Value}
		return sort.Search(len(rows), func(i int) bool { return test.MatchesValue(wrap(rows[i].value)) })
	}
	switch f.Operator {
	case metadata.OpLessThan:
		return rows[:bound(metadata.OpGreaterEqual)]
	case metadata.OpLessEqual:
		return rows[:bound(metadata.OpGreaterThan)]
	case metadata.OpGreaterEqual:
		return rows[bound(metadata.OpGreaterEqual):]
	case metadata.OpGreaterThan:
		return rows[bound(metadata.OpGreaterThan):]
	default: // equality
		if len(rows) == 0 {
			return nil
		}
		// Lists often include values wholly outside this segment's domain.
		above := metadata.Filter{Operator: metadata.OpGreaterThan, Value: f.Value}
		below := metadata.Filter{Operator: metadata.OpLessThan, Value: f.Value}
		if above.MatchesValue(wrap(rows[0].value)) || below.MatchesValue(wrap(rows[len(rows)-1].value)) {
			return nil
		}
		lo := bound(metadata.OpGreaterEqual)
		if lo == len(rows) || !f.MatchesValue(wrap(rows[lo].value)) {
			return nil
		}
		return rows[lo:bound(metadata.OpGreaterThan)]
	}
}

type selection struct {
	rows   []uint32
	ints   []entry[int64]
	floats []entry[float64]
}

func (s selection) count() int { return len(s.rows) + len(s.ints) + len(s.floats) }

func (s selection) numeric(f metadata.Filter) (selection, bool) {
	if f.Value.Kind != metadata.KindInt && f.Value.Kind != metadata.KindFloat {
		return selection{}, false
	}
	switch f.Operator {
	case metadata.OpEqual, metadata.OpLessThan, metadata.OpLessEqual, metadata.OpGreaterThan, metadata.OpGreaterEqual:
		if f.Value.Kind == metadata.KindFloat && math.IsNaN(f.Value.F64) {
			return selection{}, true
		}
		return selection{ints: matching(s.ints, f, metadata.Int), floats: matching(s.floats, f, metadata.Float)}, true
	}
	return selection{}, false
}

func (idx scalarIndex) selectRows(f metadata.Filter) (selection, bool) {
	c := idx[f.Key]
	if c == nil {
		return selection{}, true
	}
	switch f.Value.Kind {
	case metadata.KindString, metadata.KindBool, metadata.KindNull:
		if f.Operator == metadata.OpEqual {
			return selection{rows: c.discrete[discrete(f.Value)]}, true
		}
	}
	return selection{ints: c.ints, floats: c.floats}.numeric(f)
}

// A scalar field has one value per row. Distinct equality postings for
// that field are disjoint. Count up to the current best bound with nil
// scratch, then gather rows only if the winning list spans several postings.
func (idx scalarIndex) choices(ctx context.Context, list metadata.ScalarList, limit int, scratch []uint32) (selection, int, error) {
	var first selection
	count := 0
	for i := range list.Len() {
		if i%256 == 0 && ctx.Err() != nil {
			return selection{}, 0, ctx.Err()
		}
		part, _ := idx.selectRows(metadata.Filter{Key: list.Key, Operator: metadata.OpEqual, Value: list.At(i)})
		if count == 0 {
			first = part
		}
		count += part.count()
		if scratch != nil {
			for j := range part.count() {
				if len(scratch)%256 == 0 && ctx.Err() != nil {
					return selection{}, 0, ctx.Err()
				}
				scratch = append(scratch, part.row(j))
			}
		}
		if count >= limit {
			break
		}
	}
	if scratch != nil {
		return selection{rows: scratch}, count, nil
	}
	return first, count, nil
}

// Intersect numeric bounds by column. Estimate list costs only after
// finding the narrowest range. Recheck all residuals against the document.
func (idx scalarIndex) narrowest(ctx context.Context, filters *metadata.FilterSet, scratch []uint32) (selection, bool, bool, error) {
	type span struct {
		selection
		bounds int
	}
	ranges := make(map[string]span)
	var best selection
	limit := math.MaxInt
	complete := false
	hasList := false
	for i := range filters.Len() {
		if i%256 == 0 && ctx.Err() != nil {
			return selection{}, false, false, ctx.Err()
		}
		if _, ok := filters.ScalarChoices(i); ok {
			hasList = true
			continue
		}
		f := filters.At(i)
		var s selection
		var ok bool
		covered := 1
		if prev, found := ranges[f.Key]; found {
			s, ok = prev.numeric(f)
			if ok {
				covered += prev.bounds
			}
		}
		if !ok {
			s, ok = idx.selectRows(f)
		}
		if !ok {
			continue
		}
		if s.count() == 0 {
			return s, true, true, nil
		}
		if s.count() < limit || covered == filters.Len() {
			best, limit, complete = s, s.count(), covered == filters.Len()
		}
		if filters.Len() > 1 && len(s.ints)+len(s.floats) > 0 {
			ranges[f.Key] = span{s, covered}
		}
	}
	if !hasList {
		return best, limit != math.MaxInt, complete, nil
	}
	var winner metadata.ScalarList
	for i := range filters.Len() {
		if i%256 == 0 && ctx.Err() != nil {
			return selection{}, false, false, ctx.Err()
		}
		list, ok := filters.ScalarChoices(i)
		if !ok {
			continue
		}
		first, n, err := idx.choices(ctx, list, limit, nil)
		if err != nil {
			return selection{}, false, false, err
		}
		if n == 0 {
			return selection{}, true, true, nil
		}
		if n < limit {
			best, limit, winner = first, n, list
		}
	}
	if best.count() < limit {
		var err error
		best, _, err = idx.choices(ctx, winner, limit, slices.Grow(scratch[:0], limit))
		if err != nil {
			return selection{}, false, false, err
		}
	}
	return best, true, filters.Len() == 1, nil
}

func (s selection) row(i int) uint32 {
	if i < len(s.rows) {
		return s.rows[i]
	}
	i -= len(s.rows)
	if i < len(s.ints) {
		return s.ints[i].row
	}
	return s.floats[i-len(s.ints)].row
}
