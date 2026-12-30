+++
title = "Build a local vector search in Go"
description = "Store an embedding, commit it to disk and search by color and similarity. This Go 1.26 example runs locally without a server or API key."
path = "getting-started"
weight = 10
aliases = ["docs"]

[extra]
nav = "Quickstart"
group = "Start here"
+++

## Run the local example

```sh
git clone https://github.com/hupe1980/vecgo.git
cd vecgo
go run ./examples/basic
```

The example uses a temporary directory and prints the matching record.

```text
original=true score=0.00 payload=shoe
```

The ID matches the inserted record. The squared distance is zero because the two vectors are identical.

## Use it in your project

Start in an empty directory. In an existing Go module, run only the `go get` command.

```sh
mkdir vecgo-demo && cd vecgo-demo
go mod init example.com/vecgo-demo
go get github.com/hupe1980/vecgo@latest
```

Save the following as `main.go` and run `go run .`. The two coordinates stand in for an embedding from your application.

```go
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
	dir, err := os.MkdirTemp("", "vecgo-basic-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)

	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(2, vecgo.MetricL2))
	if err != nil {
		return err
	}
	defer db.Close()

	red := metadata.String("red")
	id, err := db.Insert(ctx, []float32{1, 0}, metadata.Document{"color": red}, []byte("shoe"))
	if err != nil {
		return err
	}
	if err := db.Commit(ctx); err != nil {
		return err
	}

	filter := metadata.NewFilterSet(metadata.Filter{Key: "color", Operator: metadata.OpEqual, Value: red})
	hits, err := db.Search(ctx, []float32{1, 0}, 1, vecgo.WithFilter(filter))
	if err != nil {
		return err
	}
	for _, hit := range hits {
		fmt.Printf("original=%t score=%.2f payload=%s\n", id == hit.ID, hit.Score, hit.Payload)
	}

	return nil
}
```

## Keep your index

Use a persistent directory and remove the cleanup call. Reopen with `vecgo.Open(ctx, vecgo.Local(dir))` to load the stored dimension and metric. [Commit before closing](@/deployment.md#publish-a-version) to keep pending writes.
