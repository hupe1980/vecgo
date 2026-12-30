+++
title = "Records, scores and versions"
description = "Store and replace records in Vecgo, interpret L2, dot product and cosine scores, and see when edits become visible to other readers."
path = "getting-started/records"
weight = 20
aliases = ["getting-started/concepts"]

[extra]
nav = "Records and scores"
group = "Start here"
+++

## What belongs in a record?

| Field | Example | How it is used |
| --- | --- | --- |
| ID | `42` | Generated key for Get, Replace and Delete within this database |
| Vector | `[]float32{1, 0}` | Coordinates compared to the query |
| Metadata | color, price, text | Typed fields for filtering or BM25 |
| Payload | encoded product details | Bytes returned with a matching record |

Use the same embedding model and dimension for indexed records and queries. Keep an application identifier in metadata if you must preserve identity across a rebuild. Callers own the data returned by Get, GetMany, Scan and Search.

## How do I check which IDs exist?

`db.GetMany(ctx, ids, vecgo.IDField)` returns one slot per input. A nil slot means the ID is absent in that view. With only `IDField`, Get, GetMany and unfiltered Scan use the in-memory key index. To check the underlying files, [open with verification](@/deployment.md).

## How do I update a record?

Call `Replace` with the current ID and the full new record. The edit becomes visible in one step. Keep the returned ID. Pass nil for metadata or payload to leave that field empty in the new record.

```go
next, err := db.Replace(ctx, id, vector, doc, payload)
if err != nil {
    return err
}
if err := db.Commit(ctx); err != nil {
    return err
}
```

If two edits target the same ID, one can succeed. The other returns `ErrNotFound`. Reload the current revision before retrying. Zero is an invalid ID.

Keep a stable product key in your application and include it in each revision. If publication fails, [resolve the commit outcome](@/deployment.md) before saving the association with `next`. A retained earlier version still has the [original data](@/deployment.md#does-vacuum-erase-the-data).

## How do I encode metadata?

Use `metadata.FromMap` to convert a `map[string]any` or `metadata.FromAny` for one value. Integers must fit in an `int64`. Keep large numeric IDs as integers to avoid rounding them through a float. A JSON number decoded into a `float64` remains a float, even for `42.0`. Use a typed Go field when your schema requires an integer.

A zero-value `metadata.Value` is invalid. For an explicit null, use `metadata.Null()`. Metadata floats must be finite and arrays can nest up to 64 levels.

`RecordBuilder.Build` and `WriteBatch.AddInsert` copy their inputs. Reuse buffers after those calls return. A missing or zero-length payload reads back as nil.

## Is a higher vector score better?

| Metric | Value returned | Better match |
| --- | --- | --- |
| `MetricL2` | Sum of squared coordinate differences | Smaller |
| `MetricDot` | Inner product | Larger |
| `MetricCosine` | Dot product after unit normalization | Larger |

All coordinates must be finite. For L2 and dot product, the squared vector norm must be at most `math.MaxFloat32 / 8` to leave room for score arithmetic. Cosine input must be nonzero. Retrieved cosine vectors are normalized. Active dot-product rows use a full scan because unequal vector lengths can distort graph navigation. Compacted partitions can still return approximate results. Use `WithExact()` for an exhaustive reference.

For example, the squared L2 distance from `[1, 2]` to `[4, 6]` is `3² + 4² = 25`. A Euclidean radius of five therefore corresponds to a threshold of 25.

## What can a reader see?

1. Insert, Replace and Delete change the writer’s live view. A size-triggered flush may publish pending changes.
2. Commit publishes changes, including a deletion with no new rows. An empty commit leaves the version unchanged. Use [CommitVersion](@/deployment.md#read-an-earlier-version) to save the ID.
3. A separate reader opens a published version and keeps that view. Compaction may publish a new version while retaining old ones.
4. A lookup or search keeps its selected rows even if a concurrent write deletes them. A scan keeps its view until iteration ends.
5. Close stops new requests. In-flight reads can finish after Close returns. Commit first to preserve pending changes.

See [publishing and retention](@/deployment.md) for retry behavior and storage cleanup.
