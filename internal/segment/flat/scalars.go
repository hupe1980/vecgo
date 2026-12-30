package flat

import (
	"cmp"
	"math"
	"slices"
	"sort"

	"github.com/hupe1980/vecgo/metadata"
)

// Each immutable column contains disjoint postings. Keeping integers and
// floats separate preserves all int64 values, including those above 2^53.
type scalarIndex map[string]*column

type column struct {
	discrete map[string][]uint32
	ints     []entry[int64]
	floats   []entry[float64]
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
				c.discrete = make(map[string][]uint32)
			}
			k := v.Key()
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
		return rows[bound(metadata.OpGreaterEqual):bound(metadata.OpGreaterThan)]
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
			return selection{rows: c.discrete[f.Value.Key()]}, true
		}
	}
	return selection{ints: c.ints, floats: c.floats}.numeric(f)
}

// Intersect numeric bounds by column before picking the smallest posting.
// Predicates on other columns still require a document check.
func (idx scalarIndex) narrowest(filters []metadata.Filter) (best selection, indexed, complete bool) {
	if len(filters) == 1 {
		s, ok := idx.selectRows(filters[0])
		return s, ok, ok
	}
	type span struct {
		selection
		bounds int
	}
	ranges := make(map[string]span)
	for _, f := range filters {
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
			return s, true, true
		}
		if !indexed || s.count() < best.count() || covered == len(filters) {
			best, indexed, complete = s, true, covered == len(filters)
		}
		if len(s.ints)+len(s.floats) > 0 {
			ranges[f.Key] = span{s, covered}
		}
	}
	return best, indexed, complete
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
