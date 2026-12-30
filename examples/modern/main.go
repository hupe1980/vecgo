// Run with go run ./examples/modern
package main

import (
	"context"
	"errors"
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
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2), vecgo.WithSchema(schema),
		// A small budget makes a partial write easy to reproduce.
		vecgo.WithMemoryLimit(400<<10))
	if err != nil {
		return err
	}
	defer db.Close()
	batch := vecgo.NewWriteBatch()
	batch.AddInsert([]float32{1, 0}, metadata.Document{"category": metadata.String("books"), "price": metadata.Float(12.50)}, []byte("Field notes"))
	batch.AddInsert([]float32{0, 1}, metadata.Document{"category": metadata.String("tools"), "price": metadata.Float(30)}, []byte("Compass"))
	var ids []vecgo.ID
	for batch.Len() > 0 {
		done, err := db.ApplyBatch(ctx, batch)
		if err != nil && (!errors.Is(err, vecgo.ErrBackpressure) || len(done) == 0) {
			return err
		}
		ids = append(ids, done...)
		if err := batch.DiscardPrefix(len(done)); err != nil {
			return err
		}
		// Publishing frees the active table before retrying the suffix.
		if err := db.Commit(ctx); err != nil {
			return err
		}
	}

	item, err := db.Get(ctx, ids[0], vecgo.PayloadField)
	if err != nil {
		return err
	}
	fmt.Printf("First item: %s\n", item.Payload)

	affordable := metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Float(20)}
	for record, err := range db.Scan(ctx, vecgo.WithScanFilter(metadata.NewFilterSet(affordable)), vecgo.WithScanFields(vecgo.IDField)) {
		if err != nil {
			return err
		}
		fmt.Printf("Under $20: %d\n", record.ID)
	}

	return nil
}
