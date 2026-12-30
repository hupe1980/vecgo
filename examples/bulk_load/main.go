// Run with go run ./examples/bulk_load
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/hupe1980/vecgo"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	dir, err := os.MkdirTemp("", "vecgo-bulk_load-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	const dim = 32
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(dim, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer db.Close()
	// Deferred insertion skips graph construction. Commit before serving the workload.
	const batchSize = 500
	vectors := make([][]float32, batchSize)
	for i := range vectors {
		vectors[i] = make([]float32, dim)
	}
	for start := 0; start < 10000; start += batchSize {
		for i, v := range vectors {
			v[0] = float32(start + i)
		}
		if _, err := db.BatchInsertDeferred(ctx, vectors, nil, nil); err != nil {
			return err
		}
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}
	hits, err := db.Search(ctx, vectors[0], 1, vecgo.WithoutData())
	if err != nil {
		return err
	}
	for _, hit := range hits {
		fmt.Printf("Loaded %d records. Nearest ID %d, score %.2f\n", db.Stats().RowCount, hit.ID, hit.Score)
	}

	return nil
}
