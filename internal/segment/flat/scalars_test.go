package flat

import (
	"math"
	"slices"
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
			rows, indexed, complete := idx.narrowest(fs.Filters)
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
			span, indexed, complete := idx.narrowest([]metadata.Filter{f[i], f[j], f[3-i-j]})
			require.True(t, indexed)
			require.False(t, complete)
			require.Equal(t, 20, span.count())
		}
	}
}
