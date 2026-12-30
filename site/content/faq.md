+++
title = "Common questions about Vecgo"
description = "Find out when to use Vecgo, how to supply embeddings, what survives a restart and how to diagnose surprising search results."
path = "faq"
weight = 90

[extra]
nav = "FAQ"
group = "Reference"
+++

## Does Vecgo need a separate server?

No. Vecgo runs inside your Go application. Open a local directory for files or supply a BlobStore for object storage. The host application manages authentication and coordinates one writer per index.

## Does Vecgo generate embeddings?

No. Supply finite float32 vectors from your embedding model. Use the same model and dimension for queries. A cosine index also requires nonzero vectors. The [quickstart](@/quickstart.md) uses two coordinates to keep the example reproducible.

## Can I combine keyword and vector search?

Yes. Configure a text field with `WithLexicalIndex` and call `HybridSearch`. An exact product code can receive a good keyword rank even when a paraphrase has a better vector rank. [See the scoring example](@/hybrid.md).

## Do I need to commit before closing?

Yes, if you want to keep pending changes. Call `db.Commit(ctx)` and check the returned error. Close releases resources. When publication is uncertain, [inspect the stored version](@/deployment.md) before replaying writes.

## Can reads block writes?

Yes. Resolving live IDs and ranking search results can delay a writer. Once Vecgo has chosen the rows, it releases the read lock before fetching the requested fields. Use `WithoutData()` for scores and IDs alone, or [select fields](@/reference.md#how-do-i-fetch-just-the-fields-i-need) by ID.

## Why are there fewer than k results?

Fewer live records may satisfy the predicate. A threshold can also exclude matches. Compare the same vector, filter and version with `WithExact()`, then [inspect the execution statistics](@/tuning.md) to separate eligibility from approximate recall.

## Why does an old index fail to open?

Vecgo uses storage format 6. `ErrIncompatibleFormat` means the index needs a different reader. Export records with the matching release or rebuild from source data in a fresh directory or prefix. Remap generated IDs, [verify the new copy](@/deployment.md#verify-a-backup) and compare sample queries before switching readers.
