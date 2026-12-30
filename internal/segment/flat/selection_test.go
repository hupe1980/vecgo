package flat

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestScalarSelection(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	f, err := os.Create(filepath.Join(dir, "flat"))
	require.NoError(t, err)
	w := NewWriter(f, nil, 1, 3, distance.MetricL2, 0, QuantizationSQ8)
	for i := range 2049 {
		require.NoError(t, w.Add(model.ID(i+1), []float32{float32(i), 2, 3}, metadata.Document{"price": metadata.Int(int64(i))}, nil))
	}
	require.NoError(t, w.Flush(ctx))
	require.NoError(t, f.Close())
	b, err := blobstore.NewLocalStore(dir).Open(ctx, "flat")
	require.NoError(t, err)
	seg, err := Open(ctx, b, WithMetadataIndex(true), WithVerifyChecksum(true))
	require.NoError(t, err)
	defer seg.Close()
	require.Zero(t, seg.header.VectorOffset%4)
	require.Zero(t, seg.header.PKOffset%8)
	filter := metadata.NewFilterSet(metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(2045)})
	s := searcher.Get()
	defer searcher.Put(s)
	s.Heap.Reset(false)
	require.NoError(t, seg.Search(ctx, []float32{0, 2, 3}, 10, nil, model.SearchOptions{Filter: filter}, s))
	require.EqualValues(t, 4, s.FilterGateStats.NodesVisited)
	require.Equal(t, 4, s.Heap.Len())
	for i := 2048; i >= 2045; i-- {
		require.EqualValues(t, i, s.Heap.Pop().RowID)
	}
}
