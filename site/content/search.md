+++
title = "Vector search with metadata filters"
description = "Use WithFilter to rank only records that match every condition. Combine numeric ranges, exact values and a vector score threshold in Go."
path = "guides"
weight = 30

[extra]
nav = "Vector search"
group = "Search"
+++

## Filter a catalog

This query ranks products priced from 20 up to, but excluding, 50. It returns up to ten IDs and scores.

```go
price := metadata.NewFilterSet(
    metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(20)},
    metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Int(50)},
)
hits, err := db.Search(ctx, query, 10, vecgo.WithFilter(price), vecgo.WithoutData())
```

## How do predicates work?

| Operator | Match |
| --- | --- |
| `OpEqual` and `OpNotEqual` | Compare a present value for equality or inequality |
| `OpLessThan` and `OpLessEqual` | Apply an upper bound |
| `OpGreaterThan` and `OpGreaterEqual` | Apply a lower bound |
| `OpIn` | Check membership in the supplied array |
| `OpContains` | Search for a substring in a string |

A missing key fails every predicate, including inequality. Use `metadata.Null()` for an explicit null. Numeric bounds accept integers and floats. Multiple conditions and repeated `WithFilter` options combine with AND.

To inspect the matching records without ranking them, use `db.Scan(ctx, vecgo.WithScanFilter(price))`. Add [`vecgo.WithScanFields(vecgo.IDField)`](@/reference.md#how-do-i-fetch-just-the-fields-i-need) for keys alone.

## Apply a score threshold

For a squared L2 index, the following query returns at most ten neighbors within a Euclidean distance of five.

```go
hits, err := db.SearchThreshold(ctx, query, 25, 10, vecgo.WithFilter(price))
```

For cosine or dot product, the threshold is a minimum similarity. Equality passes in both directions. Use `vecgo.WithExact()` when you need an exhaustive reference.

## Which fields does Search return?

Search returns the ID, score, metadata and payload by default. Add `WithVector()` for the embedding. For IDs and scores alone, use `WithoutData()`. Add `WithPayload()` or `WithMetadata()` after it to request just that column.
