// Run with go run ./examples/cloud_tiered
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/blobstore"
)

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	// Substitute an S3 or MinIO BlobStore to use a real bucket.
	store := blobstore.NewMemoryStore()
	writer, err := vecgo.Open(ctx, vecgo.Remote(store), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer writer.Close()
	key, err := writer.Insert(ctx, []float32{1, 0}, nil, []byte("published"))
	if err != nil {
		return err
	}
	if err := writer.Commit(ctx); err != nil {
		return err
	}

	reader, err := vecgo.Open(ctx, vecgo.Remote(store), vecgo.ReadOnly())
	if err != nil {
		return err
	}
	defer reader.Close()
	record, err := reader.Get(ctx, key)
	if err != nil {
		return err
	}
	fmt.Printf("Read %q from version %d\n", record.Payload, reader.Stats().ManifestID)

	return nil
}
