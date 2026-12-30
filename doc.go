// Package vecgo embeds a versioned vector index in a Go application.
//
// Open a Local directory or Remote blob store. Create supplies the vector
// dimension and metric for a new index. Keep one writer per storage prefix.
// Call DB.Commit to publish pending inserts and deletes before acknowledging
// them. DB.Close releases resources without publishing outstanding work.
//
// Search returns squared distance for MetricL2 and similarity for MetricDot
// and MetricCosine. WithExact scores every eligible row. WithFilter applies
// to both rankings in HybridSearch. Returned data belongs to the caller.
//
// Use WithVersion or WithTimestamp for historical reads. Coordinate Vacuum
// with all readers that may still use expired versions.
package vecgo
