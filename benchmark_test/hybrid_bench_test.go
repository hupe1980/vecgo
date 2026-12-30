package benchmark_test

import (
	"context"
	"fmt"
	"sort"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/lexical"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/hupe1980/vecgo/testutil"
)

func BenchmarkHybridSearch(b *testing.B) {
	dim := 128
	numVecs := 10000
	vocab := []string{"apple", "banana", "cherry", "date", "elderberry", "fig", "grape", "honeydew"}

	dir := b.TempDir()
	lexIdx := bm25.New()
	e, err := vecgo.Open(context.Background(), vecgo.Local(dir), vecgo.Create(dim, vecgo.MetricL2), vecgo.WithLexicalIndex(lexIdx, "text"))
	if err != nil {
		b.Fatal(err)
	}
	defer e.Close()

	rng := testutil.NewRNG(1)
	data := make([][]float32, numVecs)
	pks := make([]model.ID, numVecs)
	for i := range numVecs {
		vec := make([]float32, dim)
		rng.FillUniform(vec)
		data[i] = vec
		// Pick 2 random words
		w1 := vocab[rng.Intn(len(vocab))]
		w2 := vocab[rng.Intn(len(vocab))]
		text := fmt.Sprintf("%s %s", w1, w2)

		id, err := e.Insert(context.Background(), vec, metadata.Document{"text": metadata.String(text)}, nil)
		if err != nil {
			b.Fatal(err)
		}
		pks[i] = id
	}

	ctx := context.Background()
	qVec := make([]float32, dim)
	rng.FillUniform(qVec)
	qText := "apple banana"

	b.ResetTimer()

	b.Run("VectorOnly", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := e.Search(ctx, qVec, 10); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		truth := exactTopK_L2_WithIDs(data, pks, qVec, 10)
		res, err := e.Search(ctx, qVec, 10)
		if err != nil {
			b.Fatal(err)
		}
		b.ReportMetric(recallAtK(res, truth), "recall@10")
	})

	b.Run("Hybrid", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := e.HybridSearch(ctx, qVec, qText, 10, 60); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()
		truth := naiveHybridSearch(b, ctx, data, pks, lexIdx, qVec, qText, 10, 60)
		res, err := e.HybridSearch(ctx, qVec, qText, 10, 60)
		if err != nil {
			b.Fatal(err)
		}
		b.ReportMetric(recallAtK(res, truth), "recall@10")
	})

	b.Run("LexicalOnly", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, err := lexIdx.Search(ctx, qText, 10); err != nil {
				b.Fatal(err)
			}
		}
		b.StopTimer()

		res, err := lexIdx.Search(ctx, qText, 10)
		if err != nil {
			b.Fatal(err)
		}
		b.ReportMetric(float64(len(res)), "hits")
	})
}

func naiveHybridSearch(b *testing.B, ctx context.Context, data [][]float32, pks []model.ID, lexIdx lexical.Index, qVec []float32, qText string, k int, rrfK int) []model.ID {
	// 1. Exact Vector Search
	vectorK := max(k*2, 50)
	// exactTopK_L2 returns PKs sorted by distance (best first)
	vecPKs := exactTopK_L2_WithIDs(data, pks, qVec, vectorK)

	// 2. Lexical Search
	lexResults, err := lexIdx.Search(ctx, qText, vectorK)
	if err != nil {
		b.Fatal(err)
	}

	// 3. RRF Fusion
	finalScores := make(map[model.ID]float64)

	// Vector Ranks
	for rank, pk := range vecPKs {
		score := 1.0 / float64(rrfK+rank+1)
		finalScores[pk] = score
	}

	// Lexical Ranks
	for rank, c := range lexResults {
		score := 1.0 / float64(rrfK+rank+1)
		finalScores[c.ID] += score
	}

	// 4. Sort Final
	type candidate struct {
		pk    model.ID
		score float32
	}
	candidates := make([]candidate, 0, len(finalScores))
	for pk, score := range finalScores {
		candidates = append(candidates, candidate{pk: pk, score: float32(score)})
	}
	sort.Slice(candidates, func(i, j int) bool {
		if candidates[i].score == candidates[j].score {
			return candidates[i].pk < candidates[j].pk
		}
		return candidates[i].score > candidates[j].score
	})

	// Top K
	out := make([]model.ID, 0, k)
	for i := 0; i < k && i < len(candidates); i++ {
		out = append(out, candidates[i].pk)
	}
	return out
}

// BenchmarkFilteredHybrid varies both selectivity and correlation with insertion
// order. Every record matches the term, including those outside the filter.
func BenchmarkFilteredHybrid(b *testing.B) {
	const n, dim = 10000, 32
	ctx := context.Background()
	db, err := vecgo.Open(ctx, vecgo.Local(b.TempDir()), vecgo.Create(dim, vecgo.MetricL2), vecgo.WithLexicalIndex(bm25.New(), "text"))
	if err != nil {
		b.Fatal(err)
	}
	defer db.Close()
	rng := testutil.NewRNG(42)
	vectors := make([][]float32, n)
	docs := make([]metadata.Document, n)
	for i := range n {
		vectors[i] = make([]float32, dim)
		rng.FillUniform(vectors[i])
		text := "search"
		if i%3 == 0 {
			text = "search search"
		}
		docs[i] = metadata.Document{"text": metadata.String(text), "clustered": metadata.Int(int64(i / 100)), "spread": metadata.Int(int64(i % 100))}
	}
	ids, err := db.BatchInsertDeferred(ctx, vectors, docs, nil)
	if err != nil {
		b.Fatal(err)
	}
	for _, state := range []string{"active", "committed"} {
		if state == "committed" {
			if err := db.Commit(ctx); err != nil {
				b.Fatal(err)
			}
		}
		for _, key := range []string{"clustered", "spread"} {
			for _, percent := range []int{1, 50} {
				b.Run(fmt.Sprintf("%s/%s/%dpct", state, key, percent), func(b *testing.B) {
					filter := metadata.NewFilterSet(metadata.Filter{Key: key, Operator: metadata.OpGreaterEqual, Value: metadata.Int(int64(100 - percent))})
					var hits []model.Candidate
					b.ReportAllocs()
					for b.Loop() {
						hits, err = db.HybridSearch(ctx, vectors[0], "search", 10, 60, vecgo.WithFilter(filter), vecgo.WithoutData())
						if err != nil || len(hits) != 10 {
							b.Fatalf("got %d hits, err %v", len(hits), err)
						}
					}
					for _, hit := range hits {
						i := sort.Search(len(ids), func(i int) bool { return ids[i] >= hit.ID })
						if i == n || ids[i] != hit.ID || !filter.Matches(docs[i]) {
							b.Fatalf("ineligible ID %d", hit.ID)
						}
					}
				})
			}
		}
	}
}
