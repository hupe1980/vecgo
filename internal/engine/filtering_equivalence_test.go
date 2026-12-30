package engine

import (
	"cmp"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

// Derive the oracle from the input integers. It uses neither the metadata
// matcher nor the vector distance implementation being tested.
func TestFilteringEquivalence(t *testing.T) {
	ctx, dir := t.Context(), t.TempDir()
	text := func() Option { return WithLexicalIndex(bm25.New(), "text") }
	db, err := OpenLocal(ctx, dir, WithDimension(1), WithMetric(distance.MetricL2), WithCompactionThreshold(100), WithDiskANNThreshold(1), text())
	require.NoError(t, err)
	defer db.Close()
	const n = 513
	ids := make([]model.ID, n)
	for i := range ids {
		doc := metadata.Document{"text": metadata.String("book"), "price": metadata.Int(int64(i % 13))}
		if i%7 != 0 {
			doc["group"] = metadata.Int(int64(i % 9))
		}
		if i%11 == 0 {
			doc["group"] = metadata.Null()
		}
		ids[i], err = db.Insert(ctx, []float32{float32(i % 17)}, doc, nil)
		require.NoError(t, err)
	}
	check := func(rd *Engine, deleted bool) {
		t.Helper()
		for _, size := range []int{0, 1, 4, 16, 256} {
			values := make([]metadata.Value, size)
			for i := range values {
				values[i] = metadata.Int(int64(20 + i))
			}
			if size > 0 {
				values[0] = metadata.Int(3)
			}
			if size >= 4 {
				values[1] = metadata.Float(3)
				values[2] = metadata.Int(5)
				values[3] = metadata.Null()
			}
			group := metadata.NewFilterSet(metadata.Filter{Key: "group", Operator: metadata.OpIn, Value: metadata.Array(values)})
			price := metadata.NewFilterSet(metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(5)})
			for _, bounded := range []bool{false, true} {
				var want []model.ID
				for i, id := range ids {
					if deleted && i%5 == 0 || bounded && i%13 < 5 {
						continue
					}
					member := i%7 != 0 && (size > 0 && i%9 == 3 || size >= 4 && i%9 == 5)
					if i%11 == 0 {
						member = size >= 4
					}
					if member {
						want = append(want, id)
					}
				}
				fs := group
				if bounded {
					fs = fs.And(price)
				}
				var scan []model.ID
				for row, err := range rd.Scan(ctx, WithScanFilter(fs), WithScanFields(IDField)) {
					require.NoError(t, err)
					scan = append(scan, row.ID)
				}
				require.Equal(t, want, scan)
				score := func(id model.ID) int { d := int(id-1)%17 - 8; return d * d }
				slices.SortFunc(want, func(a, b model.ID) int { return cmp.Or(cmp.Compare(score(a), score(b)), cmp.Compare(a, b)) })
				q := []float32{8}
				const k = 17
				checkOrder := func(got []model.Candidate, err error) {
					t.Helper()
					require.NoError(t, err)
					require.Len(t, got, min(k, len(want)))
					for i, h := range got {
						require.Equal(t, want[i], h.ID)
						require.Equal(t, float32(score(h.ID)), h.Score)
						require.Equal(t, "book", h.Metadata["text"].StringValue())
					}
				}
				var st model.QueryStats
				checkOrder(rd.Search(ctx, q, k, WithFilter(fs), func(o *model.SearchOptions) { o.Stats = &st }))
				require.EqualValues(t, len(want), st.DistanceComputations)
				if !bounded && rd.Stats().SegmentCount == 1 && !rd.SegmentInfo()[0].Graph && !deleted {
					require.EqualValues(t, len(want), st.NodesVisited)
				}
				checkOrder(rd.SearchIDs(ctx, q, append(slices.Clone(ids), ids[0], 0, n+1), k, WithFilter(fs)))
				if bounded {
					checkOrder(rd.Search(ctx, q, k, WithFilter(price), WithFilter(group)))
					checkOrder(rd.Search(ctx, q, k, WithFilter(group), WithFilter(price)))
				}
				ranked, err := rd.TextSearch(ctx, "book", n, WithFilter(fs))
				require.NoError(t, err)
				got := make([]model.ID, len(ranked))
				for i, h := range ranked {
					got[i] = h.ID
				}
				require.ElementsMatch(t, want, got)
			}
		}
	}
	check(db, false)
	require.NoError(t, db.Commit(ctx))
	check(db, false)
	for i, id := range ids {
		if i%5 == 0 {
			require.NoError(t, db.Delete(ctx, id))
		}
	}
	check(db, true)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
	check(db, true)
	rd, err := OpenLocal(ctx, dir, ReadOnly(), WithVerification(), text())
	require.NoError(t, err)
	defer rd.Close()
	check(rd, true)
}
