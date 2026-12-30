package kmeans

import (
	"context"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/stretchr/testify/require"
)

func TestTraining(t *testing.T) {
	ctx := t.Context()
	xs := []float32{0, 0, 0, 1, 1, 0, 10, 10, 10, 11, 11, 10}
	centers, rows, err := Train(ctx, xs, 2, 2, distance.MetricL2, 20)
	require.NoError(t, err)
	require.Len(t, centers, 4)
	require.NotEqual(t, rows[0], rows[3])
	for i, p := range rows {
		require.Equal(t, rows[3*(i/3)], p)
	}
	again, repeat, err := Train(ctx, xs, 2, 2, distance.MetricL2, 20)
	require.NoError(t, err)
	require.Equal(t, centers, again)
	require.Equal(t, rows, repeat)
	// Even if all assignments start at zero, update the center once.
	one, _, err := Train(ctx, []float32{1, 5}, 1, 1, distance.MetricL2, 1)
	require.NoError(t, err)
	require.Equal(t, []float32{3}, one)
	for _, metric := range []distance.Metric{distance.MetricDot, distance.MetricCosine} {
		centers, _, err := Train(ctx, []float32{3, 4, 6, 8}, 2, 1, metric, 2)
		require.NoError(t, err)
		require.InDeltaSlice(t, []float32{0.6, 0.8}, centers, 1e-6)
	}
}
func TestTrainingErrors(t *testing.T) {
	for _, tc := range []struct {
		dim, k int
		metric distance.Metric
	}{{0, 1, 0}, {2, 2, 0}, {3, 1, 0}, {1, 0, 0}, {2, 1, 999}} {
		_, _, err := Train(t.Context(), []float32{1, 2}, tc.dim, tc.k, tc.metric, 1)
		require.Error(t, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, _, err := Train(ctx, []float32{1, 2}, 1, 1, 0, 1)
	require.ErrorIs(t, err, context.Canceled)
}
func TestPartitionCoverage(t *testing.T) {
	centers := []float32{0, 10, 20, 30}
	offsets := []uint32{0, 0, 2, 9, 10}
	for _, tc := range []struct {
		probes, pool int
		want         []int
	}{
		{1, 1, []int{0, 1}}, {1, 3, []int{0, 1, 2}}, {4, 1, []int{0, 1, 2, 3}}, {1, 20, []int{0, 1, 2, 3}},
	} {
		require.Equal(t, tc.want, Select([]float32{0}, centers, offsets, distance.MetricL2, tc.probes, tc.pool))
	}
	require.Equal(t, []int{3, 2}, Select([]float32{1}, centers, offsets, distance.MetricDot, 1, 2))
	require.Equal(t, []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, Select([]float32{0}, make([]float32, 10), make([]uint32, 11), distance.MetricL2, 1, 5))
}
