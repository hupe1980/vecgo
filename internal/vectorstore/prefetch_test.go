package vectorstore

import (
	"testing"

	"github.com/hupe1980/vecgo/model"
)

func TestPrefetch(t *testing.T) {
	var empty VectorSnapshot
	empty.Prefetch([]model.RowID{0})
	for _, dim := range []int{1, 16, 17, 128} {
		snap := VectorSnapshot{data: make([]float32, 3*dim), dim: dim}
		snap.Prefetch(nil)
		snap.Prefetch([]model.RowID{0, 2, 1})
		snap.Prefetch([]model.RowID{0, 3, 2})
		snap.Prefetch([]model.RowID{^model.RowID(0)})
	}
}

func BenchmarkPrefetch(b *testing.B) {
	store, _ := New(768, nil)
	defer store.Close()

	// Add 10K vectors
	for i := range 10000 {
		vec := make([]float32, 768)
		for j := range vec {
			vec[j] = float32(i*768 + j)
		}
		store.Append(vec)
	}

	// Create typical HNSW neighbor batch (32 neighbors)
	ids := make([]model.RowID, 32)
	for i := range ids {
		ids[i] = model.RowID(i * 100)
	}

	snap := store.Snapshot()
	b.ReportAllocs()

	for b.Loop() {
		snap.Prefetch(ids)
	}
}
