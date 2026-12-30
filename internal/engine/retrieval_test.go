package engine

import (
	"context"
	"math"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestRetrievalLimits(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricCosine))
	require.NoError(t, err)
	q := []float32{1, 0}
	for _, k := range []int{-1, 0} {
		_, err = db.Search(ctx, q, k)
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = db.BatchSearch(ctx, nil, k)
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = db.HybridSearch(ctx, q, "word", k, 60)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	for _, bad := range [][]float32{{1}, {0, 0}, {1, float32(math.NaN())}, {float32(math.Inf(1)), 0}} {
		_, err = db.Search(ctx, bad, 1)
		require.ErrorIs(t, err, ErrInvalidArgument)
		_, err = db.Insert(ctx, bad, nil, nil)
		require.ErrorIs(t, err, ErrInvalidArgument)
	}
	_, err = db.Insert(ctx, q, nil, nil)
	require.NoError(t, err)
	hits, err := db.Search(ctx, q, math.MaxInt, WithRefineFactor(math.MaxFloat32))
	require.NoError(t, err)
	require.Len(t, hits, 1)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	_, err = db.Search(cancelled, q, 1)
	require.ErrorIs(t, err, context.Canceled)
	require.NoError(t, db.Close())
	_, err = db.Search(ctx, q, 1)
	require.ErrorIs(t, err, ErrClosed)
}

func TestMetricOrdering(t *testing.T) {
	for _, m := range []distance.Metric{distance.MetricDot, distance.MetricCosine, distance.MetricL2} {
		t.Run(m.String(), func(t *testing.T) {
			ctx := t.Context()
			db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(m))
			require.NoError(t, err)
			defer db.Close()
			q := []float32{2, 0}
			ids, err := db.BatchInsert(ctx, [][]float32{q, {-2, 0}, {0, 1}}, nil, nil)
			require.NoError(t, err)
			for range 2 {
				for _, exact := range []bool{false, true} {
					got, err := db.Search(ctx, q, 1, WithNProbes(16), func(o *model.SearchOptions) { o.Exact = exact })
					require.NoError(t, err)
					require.Len(t, got, 1)
					require.Equal(t, ids[0], got[0].ID)
					require.InDelta(t, map[distance.Metric]float32{distance.MetricCosine: 1, distance.MetricDot: 4}[m], got[0].Score, 1e-5)
				}
				require.NoError(t, db.Commit(ctx))
			}
			require.Equal(t, []float32{2, 0}, q)
			require.NoError(t, db.Delete(ctx, ids[0]))
			got, err := db.Search(ctx, q, 1)
			require.NoError(t, err)
			require.Len(t, got, 1)
			require.Equal(t, ids[2], got[0].ID)
		})
	}
}

func TestHybridEligibility(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	db, err := OpenLocal(ctx, dir, WithDimension(2), WithMetric(distance.MetricL2), WithLexicalIndex(bm25.New(), "text"))
	require.NoError(t, err)
	add := func(x int, color, text string) model.ID {
		id, err := db.Insert(ctx, []float32{float32(x), 0}, metadata.Document{"color": metadata.String(color), "text": metadata.String(text)}, []byte(color))
		require.NoError(t, err)
		return id
	}
	for range 60 {
		add(0, "blue", "word")
	}
	first := add(0, "red", "other")
	for i := range 50 {
		add(i+1, "red", "other")
	}
	last := add(100, "red", "word")
	filter := WithFilter(metadata.NewFilterSet(metadata.Filter{Key: "color", Operator: metadata.OpEqual, Value: metadata.String("red")}))
	check := func() {
		// The lexical winner is below the unfiltered text window and outside the vector window.
		got, err := db.HybridSearch(ctx, []float32{0, 0}, "word", 2, 60, filter, WithVector())
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.Equal(t, first, got[0].ID)
		require.Equal(t, last, got[1].ID)
		for _, row := range got {
			require.Equal(t, "red", row.Metadata["color"].StringValue())
			require.Equal(t, "red", string(row.Payload))
			require.Len(t, row.Vector, 2)
		}
		got, err = db.HybridSearch(ctx, []float32{0, 0}, "word", 2, 60, filter, func(o *model.SearchOptions) { o.IncludePayload = false; o.IncludeMetadata = false })
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.Nil(t, got[1].Payload)
		require.Nil(t, got[1].Metadata)
	}
	check()
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Close())
	db, err = OpenLocal(ctx, dir, WithLexicalIndex(bm25.New(), "text"))
	require.NoError(t, err)
	defer db.Close()
	check()
	require.NoError(t, db.Delete(ctx, last))
	got, err := db.HybridSearch(ctx, []float32{0, 0}, "word", 100, 60, filter)
	require.NoError(t, err)
	require.Len(t, got, 51)
	for _, r := range got {
		require.NotEqual(t, last, r.ID)
		require.Equal(t, "red", string(r.Payload))
	}
}

func TestOwnedRetrieval(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	md := metadata.Document{"array": metadata.Ints([]int{5})}
	payload := []byte("ab")
	q := []float32{1, 0}
	key, err := db.Insert(ctx, q, md, payload)
	require.NoError(t, err)
	md["array"].A[0] = metadata.Int(99)
	payload[0] = 'x'
	for range 2 {
		rec, err := db.Get(ctx, key)
		require.NoError(t, err)
		rec.Vector[0] = 100
		rec.Payload[0] = 'y'
		rec.Metadata["array"].A[0] = metadata.Int(8)
		for row, err := range db.Scan(ctx) {
			require.NoError(t, err)
			require.Equal(t, q, row.Vector)
			require.Equal(t, "ab", string(row.Payload))
			require.EqualValues(t, 5, row.Metadata["array"].A[0].I64)
			row.Vector[0] = 100
			row.Payload[0] = 'z'
		}
		hits, err := db.Search(ctx, q, 1, WithVector())
		require.NoError(t, err)
		require.Len(t, hits, 1)
		require.Equal(t, q, hits[0].Vector)
		require.Equal(t, "ab", string(hits[0].Payload))
		require.NoError(t, db.Commit(ctx))
	}
}

func TestExactEligibility(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2), WithDiskANNThreshold(1))
	require.NoError(t, err)
	defer db.Close()
	docs := []metadata.Document{{"x": metadata.Int(0)}, {"x": metadata.Float(math.Copysign(0, -1))}, {"x": metadata.Float(0)}, {"x": metadata.Int(1)}, {"x": metadata.Ints([]int{1})}, nil, {"x": metadata.Float(1)}, {"x": metadata.String("red")}}
	docs[0]["large"] = metadata.Int(1 << 53)
	docs[1]["large"] = metadata.Int(1<<53 + 1)
	docs[2]["optional"] = metadata.Float(-math.SmallestNonzeroFloat64)
	docs[3]["optional"] = metadata.Float(3)
	vectors := make([][]float32, len(docs))
	for i := range docs {
		vectors[i] = []float32{float32(i + 1), 0}
	}
	ids, err := db.BatchInsertDeferred(ctx, vectors, docs, nil)
	require.NoError(t, err)
	for stage := range 3 {
		if stage == 1 {
			require.NoError(t, db.Commit(ctx))
		}
		if stage == 2 {
			require.NoError(t, db.Compact([]model.SegmentID{1}, 1))
		}
		for _, f := range []metadata.Filter{
			{Key: "x", Operator: metadata.OpEqual, Value: metadata.Int(0)},
			{Key: "x", Operator: metadata.OpEqual, Value: metadata.Float(1)},
			{Key: "x", Operator: metadata.OpNotEqual, Value: metadata.Int(0)},
			{Key: "x", Operator: metadata.OpLessThan, Value: metadata.Float(1)},
			{Key: "x", Operator: metadata.OpLessEqual, Value: metadata.Int(0)},
			{Key: "x", Operator: metadata.OpGreaterEqual, Value: metadata.Int(1)},
			{Key: "x", Operator: metadata.OpGreaterThan, Value: metadata.Float(0)},
			{Key: "large", Operator: metadata.OpGreaterThan, Value: metadata.Int(1 << 53)},
			{Key: "large", Operator: metadata.OpLessThan, Value: metadata.Int(1<<53 + 1)},
			{Key: "optional", Operator: metadata.OpGreaterThan, Value: metadata.Int(0)},
			{Key: "x", Operator: metadata.OpContains, Value: metadata.String("ed")},
			{Key: "x", Operator: metadata.OpEqual, Value: metadata.Ints([]int{1})},
		} {
			hits, err := db.Search(ctx, []float32{0, 0}, 50, WithFilter(metadata.NewFilterSet(f)))
			require.NoError(t, err)
			var expected, actual []model.ID
			for i, doc := range docs {
				if f.Matches(doc) {
					expected = append(expected, ids[i])
				}
			}
			for _, hit := range hits {
				actual = append(actual, hit.ID)
			}
			require.Equal(t, expected, actual, "stage %d, filter %v", stage, f)
		}
	}
}

type failingText struct{ *bm25.MemoryIndex }

func (f failingText) Add(id model.ID, text string) error {
	if text == "bad" {
		return context.Canceled
	}
	return f.MemoryIndex.Add(id, text)
}

func TestFailedTextWriteInvisible(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2), WithLexicalIndex(failingText{bm25.New()}, "name"))
	require.NoError(t, err)
	defer db.Close()
	q := []float32{1, 0}
	valid, err := db.Insert(ctx, q, metadata.Document{"name": metadata.String("ok")}, nil)
	require.NoError(t, err)
	_, err = db.BatchInsert(ctx, [][]float32{q, q}, []metadata.Document{{"name": metadata.String("ok")}, {"name": metadata.String("bad")}}, nil)
	require.ErrorIs(t, err, context.Canceled)
	for range 2 {
		results, err := db.HybridSearch(ctx, q, "ok", 3, 60)
		require.NoError(t, err)
		require.Len(t, results, 1)
		require.Equal(t, valid, results[0].ID)
		require.NoError(t, db.Commit(ctx))
	}
}

func TestStatsAndBatchOrder(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	queries := [][]float32{{1, 0}, {0, 1}, {5, 0}}
	ids, err := db.BatchInsert(ctx, queries, nil, nil)
	require.NoError(t, err)
	var st model.QueryStats
	collect := func(o *model.SearchOptions) { o.Stats = &st }
	_, err = db.Search(ctx, queries[0], 1, collect)
	require.NoError(t, err)
	require.Equal(t, "exact", st.Strategy)
	require.Contains(t, st.Explain(), "graph budget covers average shard")
	_, err = db.Search(ctx, queries[0], 1, WithNProbes(16), collect)
	require.NoError(t, err)
	require.Equal(t, "hnsw", st.Strategy)
	require.NoError(t, db.Commit(ctx))
	for _, opts := range [][]func(*model.SearchOptions){nil, {collect}} {
		batches, err := db.BatchSearch(ctx, queries, 1, opts...)
		require.NoError(t, err)
		for i, hits := range batches {
			require.Len(t, hits, 1)
			require.Equal(t, ids[i], hits[0].ID)
		}
	}
	require.Len(t, st.SegmentStats, 1)
	require.Equal(t, "flat", st.Strategy)
	require.Equal(t, 0, st.HNSWSegments)
	require.EqualValues(t, 3, st.DistanceComputations)
}

func TestCompoundFilter(t *testing.T) {
	ctx := t.Context()
	db, err := OpenLocal(ctx, t.TempDir(), WithDimension(2), WithMetric(distance.MetricL2))
	require.NoError(t, err)
	defer db.Close()
	for i := range 100 {
		_, err = db.Insert(ctx, []float32{float32(i), 0}, metadata.Document{"label": metadata.String("new"), "n": metadata.Int(int64(i))}, nil)
		require.NoError(t, err)
	}
	require.NoError(t, db.Commit(ctx))
	wide := metadata.Filter{Key: "n", Operator: metadata.OpGreaterEqual, Value: metadata.Int(1)}
	narrow := metadata.Filter{Key: "n", Operator: metadata.OpLessThan, Value: metadata.Int(3)}
	contains := metadata.Filter{Key: "label", Operator: metadata.OpContains, Value: metadata.String("ne")}
	for _, filters := range [][]metadata.Filter{{contains, wide, narrow}, {narrow, wide, contains}, {narrow, wide}, {wide, narrow}} {
		var stats model.QueryStats
		got, err := db.Search(ctx, []float32{0, 0}, 10, WithFilter(metadata.NewFilterSet(filters...)), func(o *model.SearchOptions) { o.Stats = &stats })
		require.NoError(t, err)
		require.Len(t, got, 2)
		require.EqualValues(t, 2, got[0].ID)
		require.EqualValues(t, 3, got[1].ID)
		require.EqualValues(t, 2, stats.NodesVisited)
		require.EqualValues(t, 2, stats.DistanceComputations)
		require.Equal(t, "metadata filter", stats.SegmentStats[0].Reason)
	}
}
