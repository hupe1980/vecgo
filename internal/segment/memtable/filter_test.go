package memtable

import (
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

type mockFilter struct {
	allowed map[uint32]bool
}

func (m *mockFilter) Matches(id uint32) bool {
	return m.allowed[id]
}

func (m *mockFilter) MatchesBatch(ids []uint32, out []bool) {
	for i, id := range ids {
		out[i] = m.allowed[id]
	}
}

func (m *mockFilter) AsBitmap() segment.Bitmap                              { return nil }
func (m *mockFilter) MatchesBlock(stats map[string]segment.FieldStats) bool { return true }

// The parent selector uses packed segment rows, including the shard prefix.
func TestSearchCombinesRowAndDocumentFilters(t *testing.T) {
	ctx := t.Context()
	m, err := New(ctx, 1, 2, distance.MetricL2, nil)
	require.NoError(t, err)
	defer m.DecRef()
	allowed := &mockFilter{allowed: map[uint32]bool{}}
	docs := []metadata.Document{
		{"price": metadata.Int(10), "color": metadata.String("red")},
		{"price": metadata.Int(20), "color": metadata.String("red")},
		{"price": metadata.Int(30), "color": metadata.String("blue")},
		nil,
	}
	var expected uint32
	for i, doc := range docs {
		row, err := m.InsertWithPayload(ctx, model.ID(i+1), []float32{float32(i), 1}, doc, nil)
		require.NoError(t, err)
		if i > 0 {
			allowed.allowed[uint32(row)] = true
		}
		if i == 1 {
			expected = uint32(row)
		}
	}
	sr := searcher.Get()
	defer searcher.Put(sr)
	for _, f := range []metadata.Filter{
		{Key: "color", Operator: metadata.OpEqual, Value: metadata.String("red")},
		{Key: "color", Operator: metadata.OpNotEqual, Value: metadata.String("blue")},
		{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Float(25)},
		{Key: "price", Operator: metadata.OpIn, Value: metadata.Ints([]int{10, 20})},
	} {
		sr.Heap.Reset(false)
		err = m.Search(ctx, []float32{0, 1}, 10, allowed, model.SearchOptions{Filter: metadata.NewFilterSet(f)}, sr)
		require.NoError(t, err)
		require.Equal(t, 1, sr.Heap.Len())
		require.Equal(t, expected, sr.Heap.Pop().RowID)
	}
}
