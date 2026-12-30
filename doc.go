// Package vecgo embeds a versioned vector index in a Go application.
//
// Open a Local directory or Remote blob store. Create supplies the vector
// dimension and metric for a new index. Keep one writer per storage prefix.
// Call DB.Commit to publish pending inserts and deletes before acknowledging
// them. DB.CommitVersion also returns the publication ID for WithVersion.
// DB.Close releases resources without publishing outstanding work.
//
// Search returns squared distance for MetricL2 and similarity for MetricDot
// and MetricCosine. WithExact scores every eligible vector. WithLexicalIndex
// enables TextSearch for keywords and HybridSearch for reciprocal rank fusion.
// WithFilter applies before ranking. Returned data belongs to the caller.
//
// DB.ListVersions reports retained publications. Use WithVersion or
// WithTimestamp for historical reads. Coordinate Vacuum with other readers.
package vecgo
