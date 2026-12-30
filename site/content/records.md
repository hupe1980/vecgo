+++
title = "Records, scores and versions"
description = "Vecgo stores a vector, optional metadata and an optional byte payload under a numeric ID. The metric determines how to read a search score."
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
| ID | `42` | Generated key for Get and Delete within this database |
| Vector | `[]float32{1, 0}` | Coordinates compared to the query |
| Metadata | color, price, text | Typed fields for filtering or BM25 |
| Payload | encoded product details | Bytes returned with a matching record |

Use the same embedding model and dimension for indexed records and queries. Keep an application identifier in metadata if you must preserve identity across a rebuild. Callers own the data returned by Get and Search.

Use `metadata.FromMap` to convert a `map[string]any` or `metadata.FromAny` for one value. Integers must fit in an `int64`. Keep large numeric IDs as integers to avoid rounding them through a float.

## Which direction is better?

| Metric | Value returned | Better match |
| --- | --- | --- |
| `MetricL2` | Sum of squared coordinate differences | Smaller |
| `MetricDot` | Inner product | Larger |
| `MetricCosine` | Dot product after unit normalization | Larger |

Cosine input must be nonzero. Retrieved cosine vectors are normalized. Ordinary search can be approximate. Use `WithExact()` for an exhaustive reference.


For example, the squared L2 distance from `[1, 2]` to `[4, 6]` is `3² + 4² = 25`. A Euclidean radius of five therefore corresponds to a threshold of 25.

## What can a reader see?

1. Insert and Delete change the writer’s live view. A size-triggered flush may publish pending changes.
2. Commit publishes changes, including a deletion with no new rows. An empty commit leaves the version unchanged.
3. A separate reader opens a published version and keeps that view. Compaction may publish a new version while retaining old ones.
4. Close frees the handle. Call Commit before closing to preserve pending work.

See [publishing and retention](@/deployment.md) for retry behavior and storage cleanup.
