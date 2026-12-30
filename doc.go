// Package vecgo embeds a versioned vector index in a Go application.
//
// Open a [Local] directory or [Remote] blob store. [Create] supplies the
// dimension and metric for a new index. Keep one writer per storage prefix.
// [DB.Replace] edits a complete record and returns a fresh ID.
// Call [DB.Commit] before acknowledging writes. [DB.CommitVersion] also
// returns the publication ID. [DB.Close] discards unpublished changes.
//
// [DB.Search] returns squared distance for MetricL2 and similarity for
// MetricDot and MetricCosine. [WithExact] scores every eligible vector.
// [DB.SearchIDs] ranks a supplied shortlist exactly. [WithLexicalIndex]
// enables [DB.TextSearch] for keywords and [DB.HybridSearch] for reciprocal
// rank fusion. [WithFilter] applies before ranking. Callers own the results.
//
// [DB.ListVersions] reports retained publications. Use [WithVersion] or
// [WithTimestamp] for historical reads. Coordinate [DB.Vacuum] with other readers.
package vecgo
