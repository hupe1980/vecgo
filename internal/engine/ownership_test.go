package engine

import (
	"math"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestScanFilterOwnership(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	for i := range 2 {
		_, err = db.Insert(ctx, []float32{1, 1}, metadata.Document{"x": metadata.Int(int64(i))}, nil)
		require.NoError(t, err)
	}
	fs := metadata.NewFilterSet(metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array([]metadata.Value{metadata.Int(0), metadata.Int(1)})})
	// Change eligibility for every remaining item, independent of iteration order.
	var n int
	for _, err := range db.Scan(ctx, WithScanFilter(fs)) {
		require.NoError(t, err)
		n++
		*fs = *metadata.NewFilterSet(metadata.Filter{Key: "x", Operator: metadata.OpIn, Value: metadata.Array(nil)})
	}
	require.Equal(t, 2, n)
}

type strategyObserver struct {
	NoopMetricsObserver
	calls []string
}

func (s *strategyObserver) OnSearch(_ time.Duration, strategy string, _, _ int, _ error) {
	s.calls = append(s.calls, strategy)
}

func TestFusionPrecision(t *testing.T) {
	ctx := t.Context()
	m := new(strategyObserver)
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2), WithMetricsObserver(m), WithLexicalIndex(bm25.New(), "text"))
	require.NoError(t, err)
	defer db.Close()
	q := []float32{1, 1}
	_, err = db.BatchInsert(ctx, [][]float32{{0, 1}, q}, nil, nil)
	require.NoError(t, err)
	for _, k := range []int{60, 1_000_000_000, math.MaxInt} {
		r, err := db.HybridSearch(ctx, q, "absent", 1, k)
		require.NoError(t, err)
		require.Equal(t, model.ID(2), r[0].ID)
	}
	_, err = db.Search(ctx, q, 1)
	require.NoError(t, err)
	var stats model.QueryStats
	_, err = db.Search(ctx, q, 1, func(o *model.SearchOptions) { o.Stats = &stats })
	require.NoError(t, err)
	require.Equal(t, []string{"hybrid", "hybrid", "hybrid", stats.Strategy, stats.Strategy}, m.calls)
}
