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

Configure the index when opening the database. Import `github.com/hupe1980/vecgo/lexical/bm25` and supply a fresh BM25 instance per handle. Store the searchable text in the configured string field. Opening a published version rebuilds the text index from its live records.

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

Each source ranks eligible records. Reciprocal rank fusion adds `1 / (60 + rank)` for each list containing the record, starting at rank 1. Higher scores win. Tied scores use ascending IDs. Each list considers up to the larger of 50 and twice the requested count. Text tokenization uses whitespace and lowercase. Punctuation stays attached.

A record ranked second by vector similarity and first by BM25 gets `1/62 + 1/61`, about 0.0325. A record ranked first in only one list gets about 0.0164. A fused score has no cosine or distance units.

Run [the complete retrieval example](https://github.com/hupe1980/vecgo/tree/main/examples/rag). It uses hand-written vectors so the output is reproducible.
