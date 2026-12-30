package benchmark_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/engine"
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

func BenchmarkReadPage(b *testing.B) {
	ctx := b.Context()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(384, vecgo.MetricL2))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	ids := make([]vecgo.ID, 32)
	for i := range ids {
		ids[i], err = db.Insert(ctx, make([]float32, 384), metadata.Document{"i": metadata.Int(int64(i))}, make([]byte, 1024))
		if err != nil {
			b.Fatal(err)
		}
	}
	if err = db.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	b.Run("Get", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			for _, id := range ids {
				if _, err := db.Get(ctx, id); err != nil {
					b.Fatal(err)
				}
			}
		}
	})
	for _, test := range []struct {
		name   string
		fields []vecgo.Field
	}{{"GetMany", nil}, {"Metadata", []vecgo.Field{vecgo.MetadataField}}} {
		b.Run(test.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				rows, err := db.GetMany(ctx, ids, test.fields...)
				if err != nil || len(rows) != len(ids) {
					b.Fatalf("read page: %d rows, %v", len(rows), err)
				}
			}
		})
	}
}

// Different ID strides can touch very different numbers of physical blocks.
func BenchmarkRemoteFirstRead(b *testing.B) {
	const count = 6144
	ctx := b.Context()
	store := &readMeter{BlobStore: blobstore.NewMemoryStore()}
	db, err := vecgo.Open(ctx, vecgo.Remote(store), vecgo.Create(384, vecgo.MetricL2))
	if err != nil {
		b.Fatal(err)
	}
	vectors, bodies := make([][]float32, count), make([][]byte, count)
	for i := range vectors {
		vectors[i] = make([]float32, 384)
		vectors[i][0] = float32(i)
		bodies[i] = make([]byte, 1024)
		binary.LittleEndian.PutUint32(bodies[i], uint32(i))
	}
	ids, err := db.BatchInsertDeferred(ctx, vectors, nil, bodies)
	if err != nil {
		b.Fatal(err)
	}
	if err := db.Commit(ctx); err != nil {
		b.Fatal(err)
	}
	if err := db.Close(); err != nil {
		b.Fatal(err)
	}
	for _, size := range []int64{0, 64 << 10} {
		opts := []vecgo.Option{vecgo.ReadOnly()}
		label := "default"
		if size > 0 {
			label = "64KiB"
			opts = append(opts, engine.WithBlockCacheBlockSize(size))
		}
		for _, step := range []int{0, 1, 95, 96} {
			b.Run(fmt.Sprintf("%s/stride%d", label, step), func(b *testing.B) {
				keys := make([]vecgo.ID, 64)
				if step == 0 {
					keys = keys[:1]
				}
				for i := range keys {
					keys[i] = ids[1+i*step]
				}
				var calls, bytes int64
				b.ReportAllocs()
				for b.Loop() {
					reader, err := vecgo.Open(ctx, vecgo.Remote(store), opts...)
					if err != nil {
						b.Fatal(err)
					}
					store.requests.Store(0)
					store.bytes.Store(0)
					rows, err := reader.GetMany(ctx, keys, vecgo.PayloadField)
					calls += store.requests.Load()
					bytes += store.bytes.Load()
					if closeErr := reader.Close(); closeErr != nil {
						b.Fatal(closeErr)
					}
					if err != nil || len(rows) != len(keys) {
						b.Fatalf("read %d rows: %v", len(rows), err)
					}
					for i, row := range rows {
						if row == nil || row.ID != keys[i] || len(row.Payload) != 1024 ||
							binary.LittleEndian.Uint32(row.Payload) != uint32(1+i*step) {
							b.Fatalf("incorrect row for ID %d", keys[i])
						}
					}
				}
				b.ReportMetric(float64(calls)/float64(b.N), "reads/lookup")
				b.ReportMetric(float64(bytes)/float64(b.N), "bytes/lookup")
			})
		}
	}
}
