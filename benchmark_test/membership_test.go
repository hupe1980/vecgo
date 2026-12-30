package benchmark_test

import (
	"fmt"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

// Include predicate construction. Exactly one category occurs in each list.
func BenchmarkMembership(b *testing.B) {
	const n = 4096
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(2, vecgo.MetricL2), vecgo.WithDiskANNThreshold(1))
	require.NoError(b, err)
	defer db.Close()
	x := make([][]float32, n)
	docs := make([]metadata.Document, n)
	for i := range x {
		x[i] = []float32{float32(i), 2}
		docs[i] = metadata.Document{"category": metadata.Int(int64(i % 256))}
	}
	_, err = db.BatchInsertDeferred(ctx, x, docs, nil)
	require.NoError(b, err)
	for _, layout := range []string{"active", "flat", "graph"} {
		if layout == "flat" {
			require.NoError(b, db.Commit(ctx))
		}
		if layout == "graph" {
			require.NoError(b, db.Compact([]vecgo.SegmentID{1}, 1))
		}
		for _, size := range []int{4, 32, 256} {
			values := make([]metadata.Value, size)
			for i := range values {
				values[i] = metadata.Int(int64(i - size + 1))
			}
			b.Run(fmt.Sprintf("%s/%d", layout, size), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					fs := metadata.NewFilterSet(metadata.Filter{Key: "category", Operator: metadata.OpIn, Value: metadata.Array(values)})
					hits, err := db.Search(ctx, x[0], 10, vecgo.WithFilter(fs), vecgo.WithoutData())
					if err != nil || len(hits) != 10 || hits[9].ID != 1+9*256 {
						b.Fatalf("unexpected result %v, %v", hits, err)
					}
				}
			})
		}
	}
}

// A wide range should not displace a rare category as the starting point.
func BenchmarkCombinedFilters(b *testing.B) {
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(2, vecgo.MetricL2))
	require.NoError(b, err)
	defer db.Close()
	x := make([][]float32, 4096)
	docs := make([]metadata.Document, len(x))
	for i := range x {
		x[i] = []float32{float32(i), 2}
		docs[i] = metadata.Document{"category": metadata.Int(int64(i % 256)), "price": metadata.Int(int64(i))}
	}
	_, err = db.BatchInsertDeferred(ctx, x, docs, nil)
	require.NoError(b, err)
	require.NoError(b, db.Commit(ctx))
	for _, n := range []int{4, 256} {
		values := make([]metadata.Value, n)
		for i := range values {
			values[i] = metadata.Int(int64(i - n + 1))
		}
		build := func() *metadata.FilterSet {
			return metadata.NewFilterSet(metadata.Filter{Key: "category", Operator: metadata.OpIn, Value: metadata.Array(values)}, metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(0)})
		}
		for _, reuse := range []bool{false, true} {
			b.Run(fmt.Sprintf("choices=%d/reuse=%v", n, reuse), func(b *testing.B) {
				fs := build()
				b.ReportAllocs()
				for b.Loop() {
					if !reuse {
						fs = build()
					}
					hits, err := db.Search(ctx, x[0], 10, vecgo.WithFilter(fs), vecgo.WithoutData())
					if err != nil || len(hits) != 10 || hits[9].ID != 1+9*256 {
						b.Fatalf("unexpected result %v, %v", hits, err)
					}
				}
			})
		}
	}
	b.Run("reject-all", func(b *testing.B) {
		fs := metadata.NewFilterSet(metadata.Filter{Key: "category", Operator: metadata.OpEqual, Value: metadata.Int(-1)})
		b.ReportAllocs()
		for b.Loop() {
			for row, err := range db.Scan(ctx, vecgo.WithScanFilter(fs), vecgo.WithScanFields(vecgo.IDField)) {
				b.Fatalf("unexpected result %v, %v", row, err)
			}
		}
	})
}
