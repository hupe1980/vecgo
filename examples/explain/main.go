// Run with go run ./examples/explain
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
	dir, err := os.MkdirTemp("", "vecgo-explain-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer db.Close()
	for i := range 256 {
		_, err := db.Insert(ctx, []float32{float32(i), 1}, metadata.Document{"group": metadata.Int(int64(i % 8))}, nil)
		if err != nil {
			return err
		}
	}
	filter := metadata.NewFilterSet(metadata.Filter{Key: "group", Operator: metadata.OpEqual, Value: metadata.Int(3)})
	var stats vecgo.QueryStats
	for _, stage := range []string{"active", "committed"} {
		if stage == "committed" {
			if err := db.Commit(ctx); err != nil {
				return err
			}
		}
		for _, f := range []*metadata.FilterSet{nil, filter} {
			_, err := db.Search(ctx, []float32{35, 1}, 5, vecgo.WithNProbes(32), vecgo.WithFilter(f), vecgo.WithStats(&stats), vecgo.WithoutData())
			if err != nil {
				return err
			}
			fmt.Printf("%s, filtered=%t. %s\n", stage, f != nil, stats.Explain())
		}
	}

	return nil
}
