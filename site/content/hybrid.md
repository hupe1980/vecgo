+++
title = "Keyword and hybrid search with BM25 in Go"
description = "Use TextSearch for BM25 keyword matches or HybridSearch for keywords and embeddings. Both support metadata filters before ranking."
path = "guides/hybrid"
weight = 40

[extra]
nav = "Text and hybrid"
group = "Search"
+++

## Can I search without a query embedding?

Yes. `TextSearch` takes a string. Each stored record still needs a vector.

| Method | Query input | Result order |
| --- | --- | --- |
| `Search` | Vector | [Index metric](@/records.md) |
| `TextSearch` | Text | Highest keyword score first |
| `HybridSearch` | Vector and text | Highest fused rank score first |

Import `github.com/hupe1980/vecgo/lexical/bm25` and select a string field at open. Supply a fresh index for each handle. Opening a published version rebuilds BM25 from its live metadata.

```go
db, err := vecgo.Open(ctx, vecgo.Local(dir),
    vecgo.Create(2, vecgo.MetricCosine),
    vecgo.WithLexicalIndex(bm25.New(), "text"),
)
if err != nil {
    return err
}
defer db.Close()
```

With records containing `text` and `collection`, restrict both searches to the same collection.

```go
history := metadata.NewFilterSet(metadata.Filter{
    Key: "collection", Operator: metadata.OpEqual, Value: metadata.String("history"),
})
keywords, err := db.TextSearch(ctx, "moon", 10, vecgo.WithFilter(history))
if err != nil {
    return err
}
combined, err := db.HybridSearch(ctx, []float32{1, 0}, "moon", 10, 60, vecgo.WithFilter(history))
if err != nil {
    return err
}
fmt.Println(len(keywords), len(combined))
```

Run `go run ./examples/rag` from the repository root for the [complete example](https://github.com/hupe1980/vecgo/tree/main/examples/rag).

## What matches a keyword?

BM25 lowercases tokens and splits on Unicode whitespace. Punctuation stays attached. `SKU-42` matches `sku-42` but misses `sku-42,`. Any matching token can qualify. Repeating a query term increases its weight. Blank fields contribute no terms or length.

Higher BM25 scores rank first. The filter controls eligibility. Term statistics still cover the whole indexed corpus. Use a metadata equality filter for an exact field value.

## How does fusion score a hit?

Each source contributes up to `max(50, 2*k)` eligible results. A record can appear on either list. Reciprocal rank fusion adds `1 / (rrfK + rank)` for each appearance. Ranks start at 1. With `rrfK = 60`, a record ranked second by vector and first by BM25 gets `1/62 + 1/61`, about 0.0325. A first place in only one list earns about 0.0164.

Higher sums win. Exact ties use ascending ID before rounding the displayed score. `WithExact()` makes the vector ranking exhaustive and leaves the fusion window unchanged.

## How do I use a custom text index?

Implement [lexical.Index](https://pkg.go.dev/github.com/hupe1980/vecgo/lexical#Index). Support concurrent reads and return unique IDs in rank order with finite scores. The optional `lexical.FilteredIndex` checks eligibility during selection. Otherwise a filtered query can request the entire ranking.

Keep callbacks inside the index. Calling the same database from a callback can deadlock. Make deletion of a missing ID succeed so Vecgo can undo a failed addition.

If deletion or rollback fails, keyword and hybrid queries return `ErrLexicalUnavailable`. Vector queries remain available. Check which writes succeeded, commit the changes you want to keep and reopen with a fresh index.
