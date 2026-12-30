package segment_test

import (
	"testing"

	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// BenchmarkFetchArena_Reuse benchmarks the FetchArena with pooling
func BenchmarkFetchArena_Reuse(b *testing.B) {
	batchSizes := []int{10, 50, 100}

	for _, batchSize := range batchSizes {
		b.Run(testName("BatchSize", batchSize), func(b *testing.B) {
			dim := 128

			// Pre-warm the pool
			arena := segment.NewFetchArenaWithCapacity(batchSize, dim)

			b.ResetTimer()
			b.ReportAllocs()

			for i := 0; i < b.N; i++ {
				// Simulate batch fetch
				arena.EnsureCapacity(batchSize, dim)
				arena.Reset(batchSize)
				arena.SetDimension(dim)

				// Allocate slices
				arena.IDs = arena.IDs[:batchSize]
				arena.Vectors = arena.Vectors[:batchSize]
				arena.Metadatas = arena.Metadatas[:batchSize]

				for j := 0; j < batchSize; j++ {
					arena.IDs[j] = model.ID(j)
					arena.Vectors[j] = arena.AllocVectorSlice(j)
					md := arena.AcquireMetadata(j)
					(*md)["key"] = metadata.Int(int64(j))
					arena.Metadatas[j] = *md
				}

				// Build batch (simulates return to caller, but batch is only valid until Reset)
				_ = arena.BuildRecordBatch(true, true, false)
			}
		})
	}
}

// BenchmarkFetchArena_NoReuse benchmarks allocating fresh slices each time (baseline)
func BenchmarkFetchArena_NoReuse(b *testing.B) {
	batchSizes := []int{10, 50, 100}

	for _, batchSize := range batchSizes {
		b.Run(testName("BatchSize", batchSize), func(b *testing.B) {
			dim := 128

			b.ResetTimer()
			b.ReportAllocs()

			for i := 0; i < b.N; i++ {
				// Simulate batch fetch without arena (current approach)
				ids := make([]model.ID, batchSize)
				vectors := make([][]float32, batchSize)
				metadatas := make([]metadata.Document, batchSize)
				vectorBacking := make([]float32, batchSize*dim)

				for j := 0; j < batchSize; j++ {
					ids[j] = model.ID(j)
					vectors[j] = vectorBacking[j*dim : (j+1)*dim]
					md := make(metadata.Document, 1)
					md["key"] = metadata.Int(int64(j))
					metadatas[j] = md
				}

				// Build batch
				_ = &segment.SimpleRecordBatch{
					IDs:       ids,
					Vectors:   vectors,
					Metadatas: metadatas,
				}
			}
		})
	}
}

// BenchmarkFetchArenaPool benchmarks Get/Put from pool
func BenchmarkFetchArenaPool(b *testing.B) {
	b.ReportAllocs()

	for i := 0; i < b.N; i++ {
		arena := segment.GetFetchArena()
		arena.EnsureCapacity(100, 128)
		arena.Reset(100)
		segment.PutFetchArena(arena)
	}
}

func testName(prefix string, value int) string {
	return prefix + "=" + itoa(value)
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	s := ""
	for i > 0 {
		s = string(rune('0'+i%10)) + s
		i /= 10
	}
	return s
}

func TestArenaReuse(t *testing.T) {
	a := segment.NewFetchArena()
	a.Prepare(2, 32, true)
	m := a.AcquireMetadata(1)
	(*m)["large"] = metadata.String("previous")
	a.Payloads = append(a.Payloads, make([]byte, 2<<20))
	a.Reset(0)
	if len(*m) != 0 || a.Payloads[:1][0] != nil {
		t.Fatal("retained large batch")
	}
	a.Prepare(1, 1, false)
	if len(a.Payloads) != 0 {
		t.Fatal("inherited payloads")
	}
}
