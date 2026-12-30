package benchmark_test

import (
	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestFilteredMetrics(t *testing.T) {
	c := cell{"near", 3}
	docs := []metadata.Document{{"near": metadata.Int(0)}, {"near": metadata.Int(1)}, {"near": metadata.Int(2)}, nil}
	r := reference{best: []neighbor{{1, 1}, {2, 2}}}
	for _, ids := range [][]vecgo.ID{{1}, {1, 1}, {1, 4}} {
		var hits []vecgo.Candidate
		for _, id := range ids {
			hits = append(hits, vecgo.Candidate{ID: id, Score: 1})
		}
		m := r.evaluate(hits, c, docs)
		require.Equal(t, 0.5, *m.Recall)
		require.Equal(t, 0.5, *m.Fill)
	}
	m := r.evaluate([]vecgo.Candidate{{ID: 1, Score: 1}, {ID: 3, Score: 6}}, c, docs)
	require.Equal(t, 1.0, *m.Fill)
	require.Equal(t, 0.5, *m.Recall)
	require.Equal(t, 2.0, *m.Excess)
	empty := reference{}.evaluate(nil, c, docs)
	require.Nil(t, empty.Recall)
	require.Nil(t, empty.Fill)
	require.Nil(t, empty.Excess)
}

func TestFilteredLimits(t *testing.T) {
	r := filterRun{Layout: "flat", Rows: 10000, Dim: 384, Queries: 1000}
	require.True(t, r.valid())
	for _, modify := range []func(*filterRun){
		func(v *filterRun) { v.Rows = -1 }, func(v *filterRun) { v.Rows = 100100 }, func(v *filterRun) { v.Queries = 1001 }, func(v *filterRun) { v.Dim = 1537 }, func(v *filterRun) { v.Layout = "custom" },
	} {
		v := r
		modify(&v)
		require.False(t, v.valid())
	}
}
