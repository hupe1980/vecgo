package pk

import (
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestPageLifetime(t *testing.T) {
	idx := New()
	for _, id := range []model.ID{1, 2, pageSize - 1, pageSize, math.MaxUint64} {
		require.False(t, idx.Upsert(id, model.Location{SegmentID: 1}))
	}
	require.Len(t, idx.pages, 3)
	first := idx.Pin()
	for n := range 100 {
		require.True(t, idx.Upsert(1, model.Location{SegmentID: model.SegmentID(n + 2)}))
	}
	second := idx.Pin()
	idx.Delete(2)
	idx.Delete(2)
	require.Equal(t, 4, idx.Count())
	var ids []model.ID
	for id, loc := range first.All() {
		ids = append(ids, id)
		require.Equal(t, model.SegmentID(1), loc.SegmentID)
		idx.Delete(id)
	}
	require.Equal(t, []model.ID{1, 2, pageSize - 1, pageSize, math.MaxUint64}, ids)
	require.Equal(t, model.SegmentID(101), maps.Collect(second.All())[1].SegmentID)
	require.Empty(t, idx.pages)
	require.Zero(t, idx.Count())
	first.Release()
	second.Release()
	for _, p := range first {
		require.Zero(t, p.pins)
	}
	for _, p := range second {
		require.Zero(t, p.pins)
	}
}
func TestLiveMap(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 8))
	idx := New()
	want := map[model.ID]model.Location{}
	for i := range 10000 {
		id := model.ID(1 + rng.IntN(5120))
		if i%4 == 0 {
			idx.Delete(id)
			delete(want, id)
		} else {
			loc := model.Location{SegmentID: 1, RowID: model.RowID(i)}
			_, exists := want[id]
			require.Equal(t, exists, idx.Upsert(id, loc))
			want[id] = loc
		}
		require.Equal(t, len(want), idx.Count())
		got, exists := idx.Get(id)
		require.Equal(t, want[id], got)
		require.Equal(t, i%4 != 0, exists)
	}
	v := idx.Pin()
	defer v.Release()
	require.Equal(t, want, maps.Collect(v.All()))
	sorted := slices.Sorted(maps.Keys(want))
	for id := range v.All() {
		require.Equal(t, sorted[0], id)
		break
	}
}
