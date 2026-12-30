+++
title = "Combine vector search with BM25"
description = "HybridSearch combines semantic similarity with keyword relevance. Vecgo filters both rankings before reciprocal rank fusion, so an excluded keyword hit cannot take a result slot."
path = "guides/hybrid"
weight = 40

[extra]
nav = "Hybrid search"
group = "Search"
+++

## Index a text field

Configure the index when opening the database. Import `github.com/hupe1980/vecgo/lexical/bm25` and supply a fresh BM25 instance per handle. Store the searchable text in the configured string field. On reopen, Vecgo rebuilds the text index from live metadata. It skips fetching vectors and payloads for this step.

```go
db, err := vecgo.Open(ctx, vecgo.Local(dir),
    vecgo.Create(2, vecgo.MetricCosine),
    vecgo.WithLexicalIndex(bm25.New(), "text"),
)
```

Check the open error before writing. Insert records with a nonempty `text` string and a `collection` value, then query with a two-dimensional embedding.

```go
collection := metadata.NewFilterSet(metadata.Filter{
    Key: "collection", Operator: metadata.OpEqual, Value: metadata.String("history"),
})
query := []float32{1, 0}
hits, err := db.HybridSearch(ctx, query, "moon", 10, 60, vecgo.WithFilter(collection))
```

## How does fusion score a hit?

Vecgo snapshots the filter once for both rankings. Each source contributes up to `max(50, 2*k)` eligible records. BM25 lowercases text and splits it on whitespace. Punctuation stays attached.

Reciprocal rank fusion adds `1 / (rrfK + rank)` for each list containing the record. Ranks start at 1. The example sets `rrfK` to 60. Higher sums win, with exact ties broken by ascending ID before rounding the displayed score.

A record ranked second by vector similarity and first by BM25 gets `1/62 + 1/61`, about 0.0325. A record ranked first in only one list gets about 0.0164. A fused score has no cosine or distance units.

## Can I supply a text index?

Supply a fresh [lexical.Index](https://pkg.go.dev/github.com/hupe1980/vecgo/lexical#Index) per handle. Support concurrent searches and make deletion of missing IDs succeed. Vecgo calls `Delete` to clean up failed additions. Avoid calling the same database from an index callback.

Run [the complete retrieval example](https://github.com/hupe1980/vecgo/tree/main/examples/rag). It uses hand-written vectors so the output is reproducible.
