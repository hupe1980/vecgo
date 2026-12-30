package flat

import (
	"context"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

func TestScalarIndexMatchesDocuments(t *testing.T) {
	values := []metadata.Value{
		metadata.Int(math.MaxInt64), metadata.Float(1 << 63), metadata.Int(math.MinInt64),
		metadata.Int(1<<53 + 1), metadata.Float(1 << 53), metadata.Int(-1), metadata.Float(-1.5),
		metadata.Float(math.NaN()), metadata.Float(math.Inf(1)), metadata.Float(math.Inf(-1)),
		metadata.Int(0), metadata.Float(0), metadata.Float(math.Copysign(0, -1)),
		metadata.String("0"), metadata.Bool(false), metadata.Null(), metadata.Ints([]int{0}),
	}
	idx := make(scalarIndex)
	docs := []metadata.Document{nil}
	for _, v := range values {
		doc := metadata.Document{"x": v}
		idx.add(uint32(len(docs)), doc)
		docs = append(docs, doc)
	}
	idx.seal()
	for _, op := range []metadata.Operator{metadata.OpEqual, metadata.OpNotEqual, metadata.OpGreaterEqual, metadata.OpLessEqual, metadata.OpGreaterThan, metadata.OpLessThan, metadata.OpContains} {
		for _, v := range values {
			f := metadata.Filter{Key: "x", Operator: op, Value: v}
			rows, ok := idx.selectRows(f)
			if !ok {
				require.False(t, (v.Kind == metadata.KindInt || v.Kind == metadata.KindFloat) && op != metadata.OpNotEqual && op != metadata.OpContains)
				continue
			}
			var want, got []uint32
			for i, doc := range docs {
				if f.Matches(doc) {
					want = append(want, uint32(i))
				}
			}
			for i := range rows.count() {
				got = append(got, rows.row(i))
			}
			slices.Sort(got)
			require.Equal(t, want, got, "filter %v", f)
		}
	}
}

func TestScalarConjunction(t *testing.T) {
	idx := make(scalarIndex)
	docs := []metadata.Document{
		nil, {"x": metadata.String("a")}, {"x": metadata.Float(2)}, {"x": metadata.Int(3)}, {"x": metadata.Int(1<<53 + 1)},
	}
	for i, doc := range docs {
		idx.add(uint32(i), doc)
	}
	idx.seal()
	clauses := []metadata.Filter{
		{Key: "x", Operator: metadata.OpGreaterEqual, Value: metadata.Int(2)},
		{Key: "x", Operator: metadata.OpLessThan, Value: metadata.Float(3)},
		{Key: "x", Operator: metadata.OpEqual, Value: metadata.String("a")},
		{Key: "x", Operator: metadata.OpEqual, Value: metadata.Float(3)},
		{Key: "x", Operator: metadata.OpNotEqual, Value: metadata.Int(3)},
		{Key: "missing", Operator: metadata.OpEqual, Value: metadata.Int(0)},
	}
	for _, first := range clauses {
		for _, second := range clauses {
			fs := metadata.NewFilterSet(first, second)
			rows, indexed, complete := plannedRows(t, idx, fs, nil)
			for i, doc := range docs {
				found := !indexed
				for j := range rows.count() {
					if int(rows.row(j)) == i {
						found = true
					}
				}
				require.Equal(t, fs.Matches(doc), found && (complete || fs.Matches(doc)), "row %d, filters %v", i, fs)
			}
		}
	}
}

func TestInterleavedBounds(t *testing.T) {
	idx := make(scalarIndex)
	for i := range 10000 {
		idx.add(uint32(i), metadata.Document{"x": metadata.Int(int64(i)), "y": metadata.Bool(i%3 == 0)})
	}
	idx.seal()
	f := []metadata.Filter{{Key: "x", Operator: metadata.OpGreaterEqual, Value: metadata.Int(4990)}, {Key: "y", Operator: metadata.OpEqual, Value: metadata.Bool(true)}, {Key: "x", Operator: metadata.OpLessThan, Value: metadata.Int(5010)}}
	for i := range 3 {
		for j := range 3 {
			if i == j {
				continue
			}
			span, indexed, complete := plannedRows(t, idx, metadata.NewFilterSet(f[i], f[j], f[3-i-j]), nil)
			require.True(t, indexed)
			require.False(t, complete)
			require.Equal(t, 20, span.count())
		}
	}
}

func TestSelectionPostings(t *testing.T) {
	idx := make(scalarIndex)
	for i, v := range []metadata.Value{metadata.Int(1), metadata.Float(1), metadata.Float(1.5), metadata.Null(), metadata.String("1"), metadata.Ints([]int{1})} {
		idx.add(uint32(i), metadata.Document{"x": v})
	}
	idx.seal()
	list := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array([]metadata.Value{metadata.Null(), metadata.Int(1), metadata.Float(1), metadata.Null()})}
	fs := metadata.NewFilterSet(list)
	sel, indexed, complete := plannedRows(t, idx, fs, nil)
	require.True(t, indexed && complete)
	var rows []uint32
	for i := range sel.count() {
		rows = append(rows, sel.row(i))
	}
	require.ElementsMatch(t, []uint32{0, 1, 3}, rows)
	list.Value = metadata.Array([]metadata.Value{metadata.Ints([]int{1}), metadata.Int(1)})
	_, indexed, _ = plannedRows(t, idx, metadata.NewFilterSet(list), nil)
	require.False(t, indexed)
	list.Value = metadata.Array(nil)
	sel, indexed, complete = plannedRows(t, idx, metadata.NewFilterSet(list), nil)
	require.True(t, indexed && complete)
	require.Zero(t, sel.count())
}

func plannedRows(t *testing.T, idx scalarIndex, fs *metadata.FilterSet, scratch []uint32) (selection, bool, bool) {
	t.Helper()
	s, ok, complete, err := idx.narrowest(t.Context(), fs, scratch)
	require.NoError(t, err)
	return s, ok, complete
}

type cancelOnPoll struct {
	context.Context
	cancel context.CancelFunc
	left   int
}

func (c *cancelOnPoll) Err() error {
	c.left--
	if c.left == 0 {
		c.cancel()
	}
	return c.Context.Err()
}

func TestPlanningCancellation(t *testing.T) {
	idx := make(scalarIndex)
	for i := range 2048 {
		idx.add(uint32(i), metadata.Document{"x": metadata.Int(int64(i % 2))})
	}
	idx.seal()
	missing := make([]int, 2048)
	for i := range missing {
		missing[i] = i + 2
	}
	for _, choices := range [][]int{missing, {0, 1}} {
		fs := metadata.NewFilterSet(metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Ints(choices)})
		ctx, cancel := context.WithCancel(t.Context())
		// The fifth poll is inside the missing choices or the two-list union.
		c := &cancelOnPoll{Context: ctx, cancel: cancel, left: 5}
		rows, indexed, complete, err := idx.narrowest(c, fs, nil)
		cancel()
		require.ErrorIs(t, err, context.Canceled)
		require.Zero(t, rows.count())
		require.False(t, indexed || complete)
	}
}

func TestPlanningAllocation(t *testing.T) {
	idx := make(scalarIndex)
	prefix := strings.Repeat("x", 100)
	idx.add(0, metadata.Document{"x": metadata.String(prefix)})
	idx.seal()
	for _, n := range []int{4, 512} {
		values := make([]metadata.Value, n)
		for i := range values {
			values[i] = metadata.String(prefix + strconv.Itoa(i))
		}
		values[n-1] = metadata.String(prefix)
		fs := metadata.NewFilterSet(metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array(values)})
		ctx := t.Context()
		allocs := testing.AllocsPerRun(25, func() {
			rows, ok, complete, err := idx.narrowest(ctx, fs, nil)
			if err != nil || !ok || !complete || rows.count() != 1 || rows.row(0) != 0 {
				t.Fatal("wrong selection")
			}
		})
		require.Zero(t, allocs)
	}
}

func TestPlanningUnion(t *testing.T) {
	idx := make(scalarIndex)
	docs := []metadata.Document{
		{"x": metadata.Float(2)}, {"x": metadata.Int(3)}, {"x": metadata.Int(2)}, {"x": metadata.Null()},
		{"x": metadata.Int(1)}, {"x": metadata.Int(5)}, {"x": metadata.Int(9)}, {"x": metadata.Ints([]int{2})}, nil,
	}
	for i, doc := range docs {
		idx.add(uint32(i), doc)
	}
	idx.seal()
	a := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array([]metadata.Value{metadata.Int(2), metadata.Float(2), metadata.Null()})}
	b := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Ints([]int{3, 5, 9, 2})}
	c := metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array([]metadata.Value{metadata.Ints([]int{2}), metadata.Int(2)})}
	d := metadata.Filter{Key: "x", Operator: metadata.OpGreaterEqual, Value: metadata.Float(1)}
	for _, terms := range [][]metadata.Filter{{a, b}, {b, a}, {d, a, b}, {a, d, b}, {c, a}, {a, c}} {
		fs := metadata.NewFilterSet(terms...)
		s, ok, complete := plannedRows(t, idx, fs, make([]uint32, 8))
		require.True(t, ok)
		require.False(t, complete)
		require.Equal(t, 3, s.count())
		var found []uint32
		for i := range s.count() {
			id := s.row(i)
			if fs.Matches(docs[id]) {
				found = append(found, id)
			}
		}
		require.ElementsMatch(t, []uint32{0, 2}, found)
	}
}
