// Run with go run ./examples/rag
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	dir, err := os.MkdirTemp("", "vecgo-rag-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricCosine), vecgo.WithLexicalIndex(bm25.New(), "text"))
	if err != nil {
		return err
	}
	defer db.Close()
	// These tiny, hand-written vectors make the example deterministic.
	// In an application use the same embedding model for documents and queries.
	for _, doc := range []struct {
		text, collection string
		vector           []float32
	}{
		{"Apollo 11 landed on the Moon in July 1969.", "history", []float32{0.6, 0.4}},
		{"The first crewed orbit of Earth was in 1961.", "history", []float32{1, 0}},
		{"Moon phases repeat about every 29.5 days.", "astronomy", []float32{1, 0.1}},
	} {
		fields := metadata.Document{"text": metadata.String(doc.text), "collection": metadata.String(doc.collection)}
		if _, err := db.Insert(ctx, doc.vector, fields, nil); err != nil {
			return err
		}
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}

	history := metadata.NewFilterSet(metadata.Filter{Key: "collection", Operator: metadata.OpEqual, Value: metadata.String("history")})
	// Match a keyword without embedding the query.
	keywords, err := db.TextSearch(ctx, "Moon", 1, vecgo.WithFilter(history))
	if err != nil {
		return err
	}
	for _, hit := range keywords {
		fmt.Printf("Keyword [%d] %s\n", hit.ID, hit.Metadata["text"].StringValue())
	}

	// Combine topic similarity with the same keyword ranking.
	hits, err := db.HybridSearch(ctx, []float32{1, 0}, "Moon", 2, 60, vecgo.WithFilter(history))
	if err != nil {
		return err
	}
	for _, hit := range hits {
		fmt.Printf("Hybrid [%d] %s\n", hit.ID, hit.Metadata["text"].StringValue())
	}

	return nil
}
