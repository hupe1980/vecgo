+++
title = "Embedded vector search FAQ"
description = "Vecgo runs inside your Go application. You supply embeddings and choose local or object storage. Each index needs one writer."
path = "faq"
weight = 90

[extra]
nav = "FAQ"
group = "Reference"
+++

## Does Vecgo need a separate server?

No. Use `vecgo.Local(dir)` for files or `vecgo.Remote(store)` for [S3, MinIO or a custom BlobStore](@/deployment.md#coordinate-storage). Your application manages storage credentials.

## Does Vecgo generate embeddings?

No. Supply finite float32 vectors from your embedding model. Use the same model and dimension for queries. A cosine index also requires nonzero vectors. The [quickstart](@/quickstart.md) uses two coordinates to keep the example reproducible.

## Can I search by keyword alone?

Yes. Configure a string field with `WithLexicalIndex`. Use `TextSearch` for keywords or `HybridSearch` to include semantic neighbors. [See the scoring example](@/hybrid.md).

## Is vector search exact?

Use `vecgo.WithExact()` to rank every eligible vector. A metadata filter also uses full-precision scoring for all matching records. [SearchIDs](@/search.md#how-do-i-rank-a-list-of-ids) scores only eligible IDs from your list. Unfiltered searches can use approximate graph or partition traversal. [Measure recall](@/tuning.md) on your own queries.

## Do I need to commit before closing?

Yes, if you want to keep pending changes. Call `db.Commit(ctx)` and check the returned error. Close releases resources. When publication is uncertain, [inspect the stored version](@/deployment.md) before replaying writes.

## How do I repeat a search against the same data?

Save the positive ID returned by a successful `CommitVersion`. Reopen it with `WithVersion` while it is retained. Keep the query, embedding model and settings fixed. [Read an earlier version](@/deployment.md#read-an-earlier-version).

## Can I still read a deleted record?

Yes, if a retained version contains it. `Delete` hides the record from the writer. Commit publishes that change. Earlier readers keep their view. See [retention and physical erasure](@/deployment.md#does-vacuum-erase-the-data).

## Can I use S3 without local disk space?

Yes. Open the remote store with `vecgo.WithDiskCacheSize(0)`. The memory cache stays enabled. [Choose cache settings](@/configuration.md#can-i-run-without-a-local-cache-directory) for your workload.

## Can reads block writes?

Yes. Resolving live IDs and ranking search results can delay a writer. SearchIDs releases the lock as soon as it resolves the IDs. For other searches, once Vecgo has chosen the rows, it releases the read lock before fetching the requested fields. Use `WithoutData()` for scores and IDs alone, or [select fields](@/reference.md#how-do-i-fetch-just-the-fields-i-need) by ID.

## Why are there fewer than k results?

Fewer live records may satisfy the predicate. A threshold can also exclude matches. Compare the same vector, filter and version with `WithExact()`, then [inspect the execution statistics](@/tuning.md) to separate eligibility from approximate recall.

## Why does an old index fail to open?

Vecgo uses storage format 6. `ErrIncompatibleFormat` means the index needs a different reader. Export records with the matching release or rebuild from source data in a fresh directory or prefix. Remap generated IDs, [verify the new copy](@/deployment.md#verify-a-backup) and compare sample queries before switching readers.
