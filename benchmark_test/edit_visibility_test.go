package benchmark_test

import (
	"fmt"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/stretchr/testify/require"
)

// Isolate deletion checks on a single, warm flat segment.
func BenchmarkEditedSearch(b *testing.B) {
	const n, dim = 16384, 16
	x := costVectors(n, 817)
	for i := range x {
		x[i] = x[i][:dim]
	}
	for _, step := range []int{n, 8, 2} {
		b.Run(fmt.Sprintf("deleted=%d", n/step), func(b *testing.B) {
			ctx := b.Context()
			db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(dim, vecgo.MetricL2), vecgo.WithDiskANNThreshold(n+1))
			require.NoError(b, err)
			defer db.Close()
			ids, err := db.BatchInsertDeferred(ctx, x, nil, nil)
			require.NoError(b, err)
			require.NoError(b, db.Commit(ctx))
			for i := 0; i < n; i += step {
				require.NoError(b, db.Delete(ctx, ids[i]))
			}
			opts := []vecgo.SearchOption{vecgo.WithExact(), vecgo.WithoutData()}
			hits, err := db.Search(ctx, x[1], 10, opts...)
			require.NoError(b, err)
			require.Len(b, hits, 10)
			require.Equal(b, ids[1], hits[0].ID)
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					got, err := db.Search(ctx, x[1], 10, opts...)
					if err != nil || len(got) != 10 || got[0].ID != ids[1] {
						b.Errorf("unexpected result %v, %v", got, err)
						return
					}
				}
			})
			b.StopTimer()
		})
	}
}
