package benchmark_test

import (
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
)

func BenchmarkScanFields(b *testing.B) {
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(8, vecgo.MetricL2))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	const count = 4096
	vectors := make([][]float32, count)
	docs := make([]metadata.Document, count)
	bodies := make([][]byte, count)
	for i := range vectors {
		vectors[i] = make([]float32, 8)
		docs[i] = metadata.Document{"key": metadata.Int(int64(i % 32))}
		bodies[i] = make([]byte, 1024)
	}
	if _, err = db.BatchInsertDeferred(ctx, vectors, docs, bodies); err != nil {
		b.Fatal(err)
	}
	if err = db.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	filter := vecgo.WithScanFilter(metadata.NewFilterSet(metadata.Filter{Key: "key", Operator: metadata.OpEqual, Value: metadata.Int(0)}))
	for _, tc := range []struct {
		name string
		opts []vecgo.ScanOption
		want int
	}{
		{"full", nil, count},
		{"filtered", []vecgo.ScanOption{filter}, count / 32},
		{"ids", []vecgo.ScanOption{filter, vecgo.WithScanFields(vecgo.IDField)}, count / 32},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				n := 0
				for _, err := range db.Scan(ctx, tc.opts...) {
					if err != nil {
						b.Fatal(err)
					}
					n++
				}
				if n != tc.want {
					b.Fatalf("got %d rows, want %d", n, tc.want)
				}
			}
		})
	}
}

// Cross the fetch batch boundary with a single repeated key. Each result
// still needs its own writable copy of the payload.
func BenchmarkGetManyRepeated(b *testing.B) {
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(8, vecgo.MetricL2))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	const size = 128 << 10
	id, err := db.Insert(ctx, make([]float32, 8), nil, make([]byte, size))
	if err != nil {
		b.Fatal(err)
	}
	if err := db.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	ids := make([]vecgo.ID, 257)
	for i := range ids {
		ids[i] = id
	}
	b.SetBytes(int64(size * len(ids)))
	b.ReportAllocs()
	for b.Loop() {
		rows, err := db.GetMany(ctx, ids, vecgo.PayloadField)
		if err != nil {
			b.Fatal(err)
		}
		if len(rows) != len(ids) || len(rows[len(rows)-1].Payload) != size {
			b.Fatal("missing repeated payload")
		}
	}
}
