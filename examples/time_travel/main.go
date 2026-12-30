// Run with go run ./examples/time_travel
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
	dir, err := os.MkdirTemp("", "vecgo-time_travel-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer db.Close()
	key, err := db.Insert(ctx, []float32{1, 2}, nil, []byte("first edition"))
	if err != nil {
		return err
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}
	version := db.Stats().ManifestID
	if err := db.Delete(ctx, key); err != nil {
		return err
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}

	old, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(version), vecgo.WithVerification())
	if err != nil {
		return err
	}
	defer old.Close()
	record, err := old.Get(ctx, key)
	if err != nil {
		return err
	}
	fmt.Printf("Version %d contains %q. Version %d has %d records.\n", version, record.Payload, db.Stats().ManifestID, db.Stats().RowCount)

	return nil
}
