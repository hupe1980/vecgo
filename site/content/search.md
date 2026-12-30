+++
title = "Vector search by ID list or metadata filter"
description = "Use SearchIDs to rank a shortlist in Go. Combine metadata filters, price ranges and exact vector scores in Vecgo."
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

## How do I rank a list of IDs?

Use `SearchIDs` when a catalog or another retriever has already selected records. Supply IDs from this database. The query scores every distinct live match before taking the best ten. Filtering a global top ten afterwards can miss all the products on your list.

```go
matches, err := db.SearchIDs(ctx, query, productIDs, 10,
    vecgo.WithFilter(price), vecgo.WithoutData(), vecgo.WithPayload())
```

This returns IDs, scores and payloads for products in the price range. Nil and empty lists return no matches. Zero, missing, deleted and repeated IDs are ignored. Ties use ascending ID. Validate access in your application.

Use [a retained version](@/deployment.md#read-an-earlier-version) if candidate selection and scoring must read the same published data.

## How do predicates work?

| Operator | Match |
| --- | --- |
| `OpEqual` and `OpNotEqual` | Compare a present value for equality or inequality |
| `OpLessThan` and `OpLessEqual` | Apply an upper bound |
| `OpGreaterThan` and `OpGreaterEqual` | Apply a lower bound |
| `OpIn` | Match the whole field against any value in an array |
| `OpContains` | Search for a substring in a string |

A missing key fails every predicate, including inequality. Use `metadata.Null()` for an explicit null. Numeric bounds accept integers and floats. Multiple conditions and repeated `WithFilter` options combine with AND.

For example, use `metadata.Filter{Key: "color", Operator: metadata.OpIn, Value: metadata.Strings([]string{"red", "blue"})}` to select either color. An empty list matches nothing. An array field matches only an equal array in the list.

`metadata.NewFilterSet` copies nested values and prepares scalar membership once. Reuse a set across queries or combine two with `a.And(b)`. Use `At(i)` for a copy or `ScalarChoices(i)` for a read-only view of a scalar list. Build a new set to change a condition.

Conditions can appear in any order. [How Vecgo plans a filtered query](@/tuning.md#how-are-filtered-queries-planned) explains when an index can reduce the work.

To inspect the matching records without ranking them, use `db.Scan(ctx, vecgo.WithScanFilter(price))`. Add [`vecgo.WithScanFields(vecgo.IDField)`](@/reference.md#how-do-i-fetch-just-the-fields-i-need) for keys alone.

## Apply a score threshold

For a squared L2 index, the following query returns at most ten neighbors within a Euclidean distance of five.

```go
hits, err := db.SearchThreshold(ctx, query, 25, 10, vecgo.WithFilter(price))
```

For cosine or dot product, the threshold is a minimum similarity. Equality passes in both directions. Use `vecgo.WithExact()` when you need an exhaustive reference.

## Which fields does Search return?

Search and SearchIDs return the ID, score, metadata and payload by default. Add `WithVector()` for the embedding. For IDs and scores alone, use `WithoutData()`. Add `WithPayload()` or `WithMetadata()` after it to request just that column.
