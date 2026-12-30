package integration_test

import (
	"context"
	"math"

	"github.com/hupe1980/vecgo/model"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/stretchr/testify/require"
)

func TestINT4Quantization(t *testing.T) {
	dir := t.TempDir()

	// Create DB with INT4 quantization
	db, err := vecgo.Open(context.Background(), vecgo.Local(dir),
		vecgo.Create(128, vecgo.MetricL2),
		vecgo.WithQuantization(vecgo.QuantizationTypeINT4),
		vecgo.WithCompactionThreshold(math.MaxInt),
		vecgo.WithDiskANNThreshold(1), // Force DiskANN
	)
	require.NoError(t, err)
	defer db.Close()

	// Vector 1: All 0.2
	vec1 := make([]float32, 128)
	for i := 0; i < 128; i++ {
		vec1[i] = 0.2
	}
	id1, err := db.Insert(context.Background(), vec1, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(context.Background())) // Segment 1

	// Vector 2: All 0.8
	vec2 := make([]float32, 128)
	for i := 0; i < 128; i++ {
		vec2[i] = 0.8
	}
	id2, err := db.Insert(context.Background(), vec2, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(context.Background())) // Segment 2

	require.NoError(t, db.Compact([]model.SegmentID{1, 2}, 1))

	// Search for Vec1
	// Should find ID 1. Score 0 (Exact match as 0.2 is 2/10 -> representable or min-aligned)
	res1, err := db.Search(context.Background(), vec1, 10)
	require.NoError(t, err)

	require.Equal(t, id1, res1[0].ID)
	// 0.2 and 0.8 are min/max, so they are exact boundaries
	require.InDelta(t, 0.0, res1[0].Score, 0.01)

	// Search for Vec2
	res2, err := db.Search(context.Background(), vec2, 10)
	require.NoError(t, err)
	require.Equal(t, id2, res2[0].ID)
	require.InDelta(t, 0.0, res2[0].Score, 0.01)
}
