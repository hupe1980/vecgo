+++
title = "Filter vector searches"
description = "Pass a FilterSet to Search to rank only matching records. Combine conditions with AND, request the fields you need, or use a score threshold."
path = "guides"
weight = 30

[extra]
nav = "Vector search"
group = "Search"
+++

## Filter a catalog

A FilterSet combines all conditions with AND. Missing fields fail a condition, including inequality. Range bounds require integers or floats. Flat segments combine bounds on the same key before choosing the smallest indexed range, regardless of filter order.

```go
price := metadata.NewFilterSet(
    metadata.Filter{Key: "price", Operator: metadata.OpGreaterEqual, Value: metadata.Int(20)},
    metadata.Filter{Key: "price", Operator: metadata.OpLessThan, Value: metadata.Int(50)},
)
hits, err := db.Search(ctx, query, 10, vecgo.WithFilter(price), vecgo.WithoutData())
```

This returns IDs and scores. To include only payloads with them, add `vecgo.WithPayload()` after `WithoutData()`. Use `WithVector()` to retrieve embeddings. Handle errors before using the result and expect fewer than ten matches if the filter is selective.

## How do predicates work?

| Operator | Match |
| --- | --- |
| `OpEqual` and `OpNotEqual` | Compare a present value for equality or inequality |
| `OpLessThan` and `OpLessEqual` | Apply an upper bound |
| `OpGreaterThan` and `OpGreaterEqual` | Apply a lower bound |
| `OpIn` | Check membership in the supplied array |
| `OpContains` | Search for a substring in a string |

A missing key fails every predicate. Use `metadata.Null()` for an explicit null. The filter above includes 20 and excludes 50. Both conditions apply even though they share a key. Repeated `WithFilter` options also combine with AND. Pass the same filter set to `db.Scan(ctx, vecgo.WithScanFilter(filter))` to inspect matching records. A scan copies its predicates when iteration begins. To list only the matching IDs, add [`vecgo.WithScanFields(vecgo.IDField)`](@/reference.md#how-do-i-fetch-just-the-fields-i-need).

## Apply a score threshold

For a squared L2 index, the following query returns at most ten neighbors within a Euclidean distance of five.

```go
hits, err := db.SearchThreshold(ctx, query, 25, 10, vecgo.WithFilter(price))
```

For cosine or dot product, the threshold is a minimum similarity. Equality passes in both directions. Use `vecgo.WithExact()` when you need an exhaustive reference.

## Choose a projection

The default includes metadata and payload. `WithVector()` opts into the embedding. For a list of IDs, add `WithoutData()`. To fetch a single column, place its option after `WithoutData()`. This avoids reading unnecessary payloads from remote storage.
