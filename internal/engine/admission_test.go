package engine

import (
	"fmt"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/resource"
	"github.com/stretchr/testify/require"
)

func TestAdmissionGap(t *testing.T) {
	for _, deferred := range []bool{false, true} {
		t.Run(fmt.Sprint(deferred), func(t *testing.T) {
			ctx := t.Context()
			rc := resource.NewController(resource.Config{MemoryLimitBytes: 1 << 20})
			dir := t.TempDir()
			e, err := OpenLocal(ctx, dir, WithDimension(2), WithMetric(distance.MetricL2), WithResourceController(rc))
			require.NoError(t, err)
			defer e.Close()
			// Leave room for a graph page, but no vector chunk. The next 15 IDs
			// visit the other shards before returning to the first failed slot.
			require.NoError(t, rc.AcquireMemory(768<<10))
			for range 16 {
				_, err = e.Insert(ctx, []float32{1, 2}, nil, nil)
				require.Error(t, err)
			}
			rc.ReleaseMemory(768 << 10)
			var id uint64
			if deferred {
				ids, err := e.BatchInsertDeferred(ctx, [][]float32{{3, 4}}, nil, nil)
				require.NoError(t, err)
				id = uint64(ids[0])
			} else {
				key, err := e.Insert(ctx, []float32{3, 4}, nil, nil)
				require.NoError(t, err)
				id = uint64(key)
			}
			require.EqualValues(t, 17, id)
			v, err := e.CommitVersion(ctx)
			require.NoError(t, err)
			require.EqualValues(t, 1, v)
			require.NoError(t, e.Close())
			reader, err := OpenLocal(ctx, dir, ReadOnly())
			require.NoError(t, err)
			defer reader.Close()
			got, err := reader.Search(ctx, []float32{3, 4}, 10)
			require.NoError(t, err)
			require.Len(t, got, 1)
			require.EqualValues(t, id, got[0].ID)
		})
	}
}
