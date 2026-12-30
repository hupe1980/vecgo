package benchmark_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

func TestReplaceCosts(t *testing.T) {
	if !*pairedCosts {
		t.Skip("enable -paired-costs on an idle host")
	}
	ctx := t.Context()
	const n = 1000
	x := costVectors(4096, 42)
	payloads := make([][]byte, len(x))
	docs := make([]metadata.Document, len(x))
	for i := range x {
		payloads[i] = make([]byte, 256)
		docs[i] = metadata.Document{"text": metadata.String("original words")}
	}
	body := slices.Repeat([]byte{1}, 256)
	doc := metadata.Document{"text": metadata.String("edited words")}
	batch := func(i int) *vecgo.WriteBatch {
		b := vecgo.NewWriteBatch()
		b.AddDelete(vecgo.ID(i + 1))
		b.AddInsert(x[i+1], doc, body)
		return b
	}
	batches := make([]*vecgo.WriteBatch, n)
	for i := range batches {
		batches[i] = batch(i)
	}
	for _, text := range []bool{false, true} {
		for _, prepare := range []bool{false, true} {
			compareCosts(t, fmt.Sprintf("text=%t prepare=%t", text, prepare), func(edit bool) costSample {
				opts := []vecgo.Option{vecgo.Create(128, vecgo.MetricL2), vecgo.WithCompactionThreshold(100)}
				if text {
					opts = append(opts, vecgo.WithLexicalIndex(bm25.New(), "text"))
				}
				db, err := vecgo.Open(ctx, vecgo.Local(t.TempDir()), opts...)
				require.NoError(t, err)
				defer db.Close()
				ids, err := db.BatchInsertDeferred(ctx, x, docs, payloads)
				require.NoError(t, err)
				require.NoError(t, db.Commit(ctx))
				fresh := make([]vecgo.ID, n)
				sample := sampleCost(n, func(i int) {
					if edit {
						fresh[i], err = db.Replace(ctx, ids[i], x[i+1], doc, body)
					} else {
						b := batches[i]
						if prepare {
							b = batch(i)
						}
						var result []vecgo.ID
						result, err = db.ApplyBatch(ctx, b)
						if err == nil {
							fresh[i] = result[1]
						}
					}
					if err != nil {
						t.Fatal(err)
					}
				})
				require.Equal(t, len(x), db.Stats().RowCount)
				rows, err := db.GetMany(ctx, fresh)
				require.NoError(t, err)
				for i, r := range rows {
					if r == nil || !slices.Equal(r.Payload, body) || !slices.Equal(r.Vector, x[i+1]) || r.Metadata["text"].StringValue() != doc["text"].StringValue() {
						t.Fatalf("wrong replacement %d", i)
					}
				}
				return sample
			})
		}
	}
}
