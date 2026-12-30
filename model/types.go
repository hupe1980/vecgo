package model

import (
	"fmt"

	"github.com/hupe1980/vecgo/metadata"
)

// ID is the globally unique, auto-incrementing primary key.
type ID uint64

// SegmentID is the unique identifier for a segment within a shard/engine.
type SegmentID uint64

// RowID is a dense, segment-local identifier for a record.
// It is transient and may change during compaction.
type RowID uint32

// Location identifies a specific version of a record in the engine.
type Location struct {
	SegmentID SegmentID
	RowID     RowID
}

// String returns a string representation of the Location.
func (l Location) String() string {
	return fmt.Sprintf("Loc(%d:%d)", l.SegmentID, l.RowID)
}

// Candidate represents a search result candidate.
type Candidate struct {
	ID     ID
	Loc    Location
	Score  float32
	Approx bool

	// Materialized data (optional)
	Vector   []float32
	Metadata metadata.Document
	Payload  []byte
}

// Record represents a full data record.
type Record struct {
	ID       ID
	Vector   []float32
	Metadata metadata.Document
	Payload  []byte
}

// SearchOptions controls the execution of a search query.
type SearchOptions struct {
	// K is the number of nearest neighbors to return.
	K int

	// RefineFactor is the multiplier for each segment’s candidate pool before reranking.
	// e.g., if K=10 and RefineFactor=2.0, we search for 20 candidates and rerank.
	RefineFactor float32

	// Exact scores every eligible row using the original float vectors.
	Exact bool

	// Filter is the metadata filter to apply.
	Filter *metadata.FilterSet

	// NProbes sets graph breadth or the initial partition count.
	// If 0, a default is used.
	NProbes int

	// Materialization options
	IncludeVector   bool
	IncludeMetadata bool
	IncludePayload  bool

	// Stats receives detailed query execution statistics when non-nil.
	// Use this for query debugging, performance analysis, and cost estimation.
	Stats *QueryStats
}

// QueryStats records successful work. A failed query clears it. Search time
// includes predicate evaluation and reranking. Merge time covers the final
// threshold, projection and result order.
type QueryStats struct {
	TotalDurationMicros   int64
	SearchTimeMicros      int64
	MergeTimeMicros       int64
	SegmentsSearched      int
	SegmentStats          []SegmentQueryStats
	DistanceComputations  int64
	DistanceShortCircuits int64
	NodesVisited          int64
	CandidatesEvaluated   int64
	CandidatesReturned    int
	Strategy              string // "ids" means exact scoring within caller-supplied IDs.
	BruteForceSegments    int
	HNSWSegments          int
}

// SegmentQueryStats contains execution statistics for a single segment.
type SegmentQueryStats struct {
	// SegmentID is the unique identifier of the segment.
	SegmentID SegmentID

	// IndexType is the search path ("exact", "hnsw", "diskann", "flat" or "mixed").
	IndexType string

	// Reason explains why some or all of this segment used exhaustive scoring.
	Reason string

	// Encoding is the stored vector encoding, independent of the query strategy.
	Encoding string

	// DurationMicros is the time spent searching this segment in microseconds.
	DurationMicros int64

	// DistanceComputations is the number of distance calculations in this segment.
	DistanceComputations int64

	// NodesVisited counts graph visits or rows examined before filtering.
	// SearchIDs counts distinct live IDs in this segment.
	NodesVisited int64

	// CandidatesFound is the number of candidates found from this segment.
	CandidatesFound int
}

// Explain summarizes measured query work, including vector candidate selection.
func (s *QueryStats) Explain() string {
	if s == nil {
		return "no stats collected"
	}
	if s.Strategy == "text" {
		return fmt.Sprintf("text search took %d µs, %d results", s.TotalDurationMicros, s.CandidatesReturned)
	}
	path := s.Strategy
	unit := "segments"
	if s.SegmentsSearched == 1 {
		unit = "segment"
		if path == "exact" && len(s.SegmentStats) == 1 && s.SegmentStats[0].Reason != "" {
			path += " (" + s.SegmentStats[0].Reason + ")"
		}
	}
	return fmt.Sprintf("%s search took %d µs across %d %s, %d distances, %d candidates, %d results", path, s.TotalDurationMicros, s.SegmentsSearched, unit, s.DistanceComputations, s.CandidatesEvaluated, s.CandidatesReturned)
}
