package benchmark_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/hupe1980/vecgo/testutil"
)

func TestRecallDenominator(t *testing.T) {
	for _, tc := range []struct {
		ids  []model.ID
		want float64
	}{
		{nil, 0}, {[]model.ID{1}, 0.5}, {[]model.ID{1, 1}, 0.5}, {[]model.ID{2, 1}, 1}, {[]model.ID{3, 4}, 0},
	} {
		var hits []model.Candidate
		for _, id := range tc.ids {
			hits = append(hits, model.Candidate{ID: id})
		}
		if got := recallAtK(hits, []model.ID{1, 2}); got != tc.want {
			t.Fatalf("%v: got %g, want %g", tc.ids, got, tc.want)
		}
	}
}

// BenchmarkSearchPaths is self-contained and uses the same queries and IDs
// for the graph, exhaustive search, and the committed flat segment.
func BenchmarkSearchPaths(b *testing.B) {
	const n, dim, k = 2048, 32, 10
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(dim, vecgo.MetricL2), vecgo.WithCompactionThreshold(math.MaxInt))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	rng := testutil.NewRNG(42)
	vectors := make([][]float32, n)
	docs := make([]metadata.Document, n)
	for i := range vectors {
		vectors[i] = make([]float32, dim)
		rng.FillUniform(vectors[i])
		docs[i] = metadata.Document{"bucket": metadata.Int(int64(i % 10))}
	}
	ids, err := db.BatchInsert(ctx, vectors, docs, nil)
	if err != nil {
		b.Fatal(err)
	}
	queries := make([][]float32, 32)
	for i := range queries {
		queries[i] = make([]float32, dim)
		rng.FillUniform(queries[i])
	}
	for _, stage := range []string{"active", "flat"} {
		if stage == "flat" {
			if err := db.Commit(ctx); err != nil {
				b.Fatal(err)
			}
		}
		for _, tc := range []struct {
			name   string
			filter *metadata.FilterSet
			tuning vecgo.SearchOption
		}{
			{"default", nil, nil},
			{"exact", nil, vecgo.WithExact()},
			{"eq10pct", metadata.NewFilterSet(metadata.Filter{Key: "bucket", Operator: metadata.OpEqual, Value: metadata.Int(2)}), nil},
			{"range10pct", metadata.NewFilterSet(metadata.Filter{Key: "bucket", Operator: metadata.OpLessThan, Value: metadata.Int(1)}), nil},
			{"combined", metadata.NewFilterSet(
				metadata.Filter{Key: "bucket", Operator: metadata.OpGreaterEqual, Value: metadata.Int(2)},
				metadata.Filter{Key: "bucket", Operator: metadata.OpLessThan, Value: metadata.Int(3)},
			), nil},
			{"probes32", nil, vecgo.WithNProbes(32)},
			{"probes128", nil, vecgo.WithNProbes(128)},
		} {
			if stage == "flat" && tc.tuning != nil && tc.name != "exact" {
				continue
			}
			b.Run(fmt.Sprintf("%s/%s", stage, tc.name), func(b *testing.B) {
				opts := []vecgo.SearchOption{vecgo.WithoutData(), vecgo.WithFilter(tc.filter)}
				if tc.tuning != nil {
					opts = append(opts, tc.tuning)
				}
				var legal [][]float32
				var keys []model.ID
				for i, doc := range docs {
					if tc.filter == nil || tc.filter.Matches(doc) {
						legal = append(legal, vectors[i])
						keys = append(keys, ids[i])
					}
				}
				var total float64
				for _, q := range queries {
					hits, err := db.Search(ctx, q, k, opts...)
					if err != nil {
						b.Fatal(err)
					}
					for _, h := range hits {
						if tc.filter != nil && !tc.filter.Matches(docs[h.ID-1]) {
							b.Fatalf("ineligible ID %d", h.ID)
						}
					}
					total += recallAtK(hits, exactTopK_L2_WithIDs(legal, keys, q, k))
				}
				recall := total / float64(len(queries))
				if (tc.filter != nil || tc.name == "exact" || stage == "flat") && recall != 1 {
					b.Fatalf("exhaustive recall %g", recall)
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := range b.N {
					_, err := db.Search(ctx, queries[i%len(queries)], k, opts...)
					if err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				b.ReportMetric(recall, "recall@10")
				b.ReportMetric(float64(len(legal)), "eligible")
			})
		}
	}
}
