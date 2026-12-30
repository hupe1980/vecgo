package memtable

import (
	"context"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMemTable_InsertWithPayload_Coverage(t *testing.T) {
	m, err := New(context.Background(), 1, 2, distance.MetricL2, nil)
	require.NoError(t, err)
	defer m.DecRef()

	// 1. Normal Append
	id1In := model.ID(1)
	vec1 := []float32{1.0, 1.0}
	payload1 := []byte("payload1")
	rowID1, err := m.InsertWithPayload(context.Background(), id1In, vec1, nil, payload1)
	require.NoError(t, err)
	// Shard 1 (1 mod 16 = 1) -> RowID starts with 1<<28
	expectedRowID := model.RowID(1) << 28
	assert.Equal(t, expectedRowID, rowID1)

	// Verify payload
	batch, err := m.FetchInto(context.Background(), []uint32{uint32(rowID1)}, []string{"payload"}, segment.NewFetchArena())
	require.NoError(t, err)
	require.Equal(t, 1, batch.RowCount())
	assert.Equal(t, payload1, batch.Payload(0))
	batch.Payload(0)[0] = 'X'
	again, err := m.FetchInto(t.Context(), []uint32{uint32(rowID1)}, nil, segment.NewFetchArena())
	require.NoError(t, err)
	require.Equal(t, []byte("payload1"), again.Payload(0))

	assert.Greater(t, m.Size(), int64(0))

	// Test Advise
	assert.NoError(t, m.Advise(segment.AccessRandom))
}

func TestMemTable_EdgeCases(t *testing.T) {
	// Closed memtable
	m, err := New(context.Background(), 1, 2, distance.MetricL2, nil)
	require.NoError(t, err)
	m.DecRef() // Close it

	_, err = m.Insert(context.Background(), model.ID(1), []float32{1, 1})
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "memtable is closed")

	// InsertWithPayload on closed
	_, err = m.InsertWithPayload(context.Background(), model.ID(1), []float32{1, 1}, nil, nil)
	assert.Error(t, err)
}

func TestMemTable_Growth(t *testing.T) {
	m, err := New(context.Background(), 1, 2, distance.MetricL2, nil)
	require.NoError(t, err)
	defer m.DecRef()

	count := 2000 // > 1024
	for i := 0; i < count; i++ {
		_, err := m.Insert(context.Background(), model.ID(uint64(i)), []float32{0.1, 0.1})
		require.NoError(t, err)
	}
	assert.Equal(t, uint32(count), m.RowCount())
}
