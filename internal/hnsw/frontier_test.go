package hnsw

import (
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func wiredGraph(t *testing.T, xs ...float32) (*HNSW, *graph) {
	t.Helper()
	h, err := New(func(o *Options) { o.M = 2; o.Dimension = 1; o.DistanceType = distance.MetricL2; o.Heuristic = false })
	require.NoError(t, err)
	t.Cleanup(func() { h.Close() })
	for i, x := range xs {
		id, err := h.InsertDeferred([]float32{x})
		require.NoError(t, err)
		require.EqualValues(t, i, id)
	}
	g := h.currentGraph.Load()
	g.entryPointAtomic.Store(0)
	g.maxLevelAtomic.Store(0)
	return h, g
}

func TestFrontierOrder(t *testing.T) {
	h, g := wiredGraph(t, 5, 4, 3, 2, 0)
	require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 1}, {ID: 2}, {ID: 3}}))
	require.NoError(t, h.setConnections(g, 3, 0, []Neighbor{{ID: 4}}))
	hits, err := h.KNNSearch(t.Context(), []float32{0}, 1, &SearchOptions{EFSearch: 1})
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.EqualValues(t, 4, hits[0].ID)
}

func TestReciprocalPruning(t *testing.T) {
	h, g := wiredGraph(t, 0, 1, 4, 5, 6)
	require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 1, Dist: 1}, {ID: 2, Dist: 16}, {ID: 3, Dist: 25}, {ID: 4, Dist: 36}}))
	id, err := h.insert(g, []float32{-2}, 0, 0, false)
	require.NoError(t, err)
	for from := model.RowID(0); from <= id; from++ {
		for _, edge := range h.getConnections(g, from, 0) {
			require.NotEqual(t, from, edge.ID)
		}
	}
	require.Contains(t, h.getConnections(g, 1, 0), Neighbor{ID: id, Dist: 9})
}

func TestMissingGraphRow(t *testing.T) {
	h, _ := wiredGraph(t, 0)
	require.NoError(t, h.Delete(1))
	require.Equal(t, 1, h.VectorCount())
}

func TestFilteredBridge(t *testing.T) {
	h, g := wiredGraph(t, 5, 1, 0)
	require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 1, Dist: 16}}))
	require.NoError(t, h.setConnections(g, 1, 0, []Neighbor{{ID: 2, Dist: 1}}))
	allowed := mockFilter(func(id model.RowID) bool { return id != 1 })
	hits, err := h.KNNSearch(t.Context(), []float32{0}, 1, &SearchOptions{EFSearch: 1, Filter: allowed})
	require.NoError(t, err)
	require.Len(t, hits, 1)
	require.EqualValues(t, 2, hits[0].ID)
}

func TestTraversalScratch(t *testing.T) {
	h, g := wiredGraph(t, 3, 1, 0)
	require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 1}, {ID: 2}}))
	ctx := t.Context()
	s := searcher.NewSearcher(3, 3)
	query := []float32{0}
	opts := &SearchOptions{EFSearch: 2}
	// The engine calls this path once per active shard. Account only for
	// traversal, with an existing search context and enough queue space.
	allocs := testing.AllocsPerRun(100, func() {
		if err := h.KNNSearchWithContext(ctx, s, query, 2, opts); err != nil {
			t.Fatal(err)
		}
	})
	require.Equal(t, 2, s.Candidates.Len())
	require.Zero(t, allocs)
}

func TestAdjacencyLifetime(t *testing.T) {
	for _, exclusive := range []bool{false, true} {
		h, err := New(func(o *Options) {
			o.M = 2
			o.Dimension = 1
			o.DistanceType = distance.MetricL2
			o.Exclusive = exclusive
		})
		require.NoError(t, err)
		defer h.Close()
		ids := []model.RowID{0, 1, 2, 3, 4, 5, 6, 7}
		vectors := make([][]float32, len(ids))
		for i := range ids {
			vectors[i] = []float32{float32(i + 1)}
		}
		require.NoError(t, h.ApplyBatchInsert(ids, vectors))
		g := h.currentGraph.Load()
		node := h.getNode(g, 0)
		require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 1}, {ID: 2}}))
		ptr := node.GetConnectionListPtr(g.arena, 0)
		old := node.GetConnectionsRaw(g.arena, 0, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
		require.NoError(t, h.setConnections(g, 0, 0, []Neighbor{{ID: 3}}))
		require.Equal(t, exclusive, ptr == node.GetConnectionListPtr(g.arena, 0))
		if !exclusive {
			require.Len(t, old, 2)
			require.EqualValues(t, 1, NeighborFromUint64(old[0]).ID)
		}
		require.Equal(t, []Neighbor{{ID: 3}}, h.getConnections(g, 0, 0))
	}
}
