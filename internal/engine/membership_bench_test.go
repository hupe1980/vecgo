package engine

import (
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/model"
)

func BenchmarkMembership(b *testing.B) {
	ctx := b.Context()
	db, err := OpenLocal(ctx, b.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	xs := make([][]float32, 4096)
	for i := range xs {
		xs[i] = []float32{float32(i + 1), 1}
	}
	ids, err := db.BatchInsertDeferred(ctx, xs, nil, nil)
	if err != nil {
		b.Fatal(err)
	}
	if err = db.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	keys := make([]model.ID, 256)
	for i := range keys {
		keys[i] = ids[(i*859)%len(ids)]
	}
	b.Run("Point", func(b *testing.B) {
		for b.Loop() {
			r, err := db.Get(ctx, 1, IDField)
			if err != nil || r.ID != 1 {
				b.Fatal(err)
			}
		}
	})
	b.Run("Batch", func(b *testing.B) {
		for b.Loop() {
			rs, err := db.GetMany(ctx, keys, IDField)
			if err != nil || len(rs) != len(keys) {
				b.Fatal(err)
			}
		}
	})
	b.Run("Scan", func(b *testing.B) {
		for b.Loop() {
			n := 0
			for _, err := range db.Scan(ctx, WithScanFields(IDField)) {
				if err != nil {
					b.Fatal(err)
				}
				n++
			}
			if n != len(ids) {
				b.Fatal(n)
			}
		}
	})
}
