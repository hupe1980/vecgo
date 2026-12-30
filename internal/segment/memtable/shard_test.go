package memtable

import (
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestRowLimit(t *testing.T) {
	ctx := t.Context()
	m, err := New(ctx, 1, 1, distance.MetricL2, nil)
	require.NoError(t, err)
	defer m.DecRef()
	var capacity uint64
	for _, s := range m.shards {
		require.LessOrEqual(t, s.rowLimit, uint32(rowIdMask+1))
		capacity += uint64(s.rowLimit)
	}
	require.Equal(t, uint64(1<<32-1), capacity)
	last := m.shards[0]
	last.rowLimit = 1
	_, err = m.Insert(ctx, 16, []float32{2})
	require.NoError(t, err)
	_, err = m.Insert(ctx, 32, []float32{2})
	require.ErrorContains(t, err, "shard 0")
	require.EqualValues(t, 1, last.idx.NextOrdinal())
	s := m.shards[1]
	s.rowLimit = 2
	row, err := m.Insert(ctx, 1, []float32{1})
	require.NoError(t, err)
	// A failed allocation can consume an ordinal without adding a live row.
	require.EqualValues(t, 1, s.idx.AllocateID())
	_, err = m.InsertWithPayload(ctx, 17, []float32{2}, nil, nil)
	require.ErrorContains(t, err, "shard 1")
	_, err = m.InsertDeferred(ctx, 17, []float32{2}, nil, nil)
	require.ErrorContains(t, err, "shard 1")
	for _, deferGraph := range []bool{false, true} {
		_, err = m.InsertBatch(ctx, []model.ID{17}, [][]float32{{2}}, nil, nil, deferGraph)
		require.ErrorContains(t, err, "shard 1")
	}
	require.EqualValues(t, 2, s.idx.NextOrdinal())
	require.EqualValues(t, 2, m.RowCount())
	id, ok := m.GetID(ctx, uint32(row))
	require.True(t, ok)
	require.EqualValues(t, 1, id)
}
