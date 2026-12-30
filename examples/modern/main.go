// Run with go run ./examples/modern
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	dir, err := os.MkdirTemp("", "vecgo-modern-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	schema := metadata.Schema{"category": metadata.FieldTypeString, "price": metadata.FieldTypeFloat}
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2), vecgo.WithSchema(schema))
	if err != nil {
		return err
	}
	defer db.Close()
	batch := vecgo.NewWriteBatch()
	batch.AddInsert([]float32{1, 0}, metadata.Document{"category": metadata.String("books"), "price": metadata.Float(12.50)}, []byte("Field notes"))
	batch.AddInsert([]float32{0, 1}, metadata.Document{"category": metadata.String("tools"), "price": metadata.Float(30)}, []byte("Compass"))
	if _, err := db.ApplyBatch(ctx, batch); err != nil {
		return err
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}

	affordable := metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Float(20)}
	for record, err := range db.Scan(ctx, vecgo.WithScanFilter(metadata.NewFilterSet(affordable))) {
		if err != nil {
			return err
		}
		fmt.Printf("%d %s\n", record.ID, record.Payload)
	}

	return nil
}
