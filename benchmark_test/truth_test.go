package benchmark_test

import (
	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
	"testing"
)

func TestFilteredTruth(t *testing.T) {
	data := [][]float32{{1}, {-1}, {0}, {-1}, {2}, {0}, {3}, {4}}
	docs := make([]metadata.Document, len(data))
	for i := range docs {
		docs[i] = metadata.Document{"near": metadata.Int(int64(i))}
	}
	docs[5] = nil
	order := scalarOrder(data, []float32{0}, map[vecgo.ID]bool{3: true})
	r := cell{"near", 5}.truth(order, docs)
	require.Equal(t, []neighbor{{1, 1}, {2, 1}, {4, 1}, {5, 4}}, r.best)
	require.Nil(t, r.rank)
	require.Empty(t, cell{"near", 0}.truth(order, docs).best)
	run := filterRun{Rows: 100, Dim: 32, Queries: 3, Seed: 42}
	a, b, q := run.inputs()
	x, y, z := run.inputs()
	require.Equal(t, a, x)
	require.Equal(t, b, y)
	require.Equal(t, q, z)
	for i, query := range q {
		ranked := scalarOrder(a, query, nil)
		replay := scalarOrder(x, z[i], nil)
		near, far := cell{"near", 10}, cell{"far", 10}
		ref := near.truth(ranked, b)
		require.Equal(t, ref, near.truth(replay, y))
		require.Equal(t, 10, *ref.rank)
		require.Equal(t, 100, *far.truth(ranked, b).rank)
	}
}
