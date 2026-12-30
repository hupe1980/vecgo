package searcher

import (
	"sync"

	"github.com/hupe1980/vecgo/model"
)

// Searcher is a reusable execution context for vector search operations.
// It owns scratch buffers used throughout one query.
//
// Searcher is NOT thread-safe. It is intended to be owned by a single goroutine
// during a search operation.
type Searcher struct {
	// Visited tracks visited nodes during graph traversal.
	Visited *VisitedSet

	// Candidates keeps the worst retained graph distance at the root.
	Candidates *PriorityQueue

	// ScratchCandidates visits the closest pending vertex first.
	ScratchCandidates *PriorityQueue

	// ScratchVec is a reusable buffer for vector operations (e.g. decompression).
	ScratchVec []float32

	// IOBuffer is a reusable buffer for disk I/O (DiskANN).
	IOBuffer []byte

	// Heap collects winners. Shortlist isolates estimates from a single segment.
	Heap      *CandidateHeap
	Shortlist CandidateHeap

	// Scores holds an SQ8 batch or a PQ distance table.
	Scores []float32

	// Results is a reusable buffer for collecting final results before returning.
	Results []model.Candidate

	// ModelScratch is a reusable buffer for converting InternalCandidates to model.Candidates (e.g. for Rerank).
	ModelScratch []model.Candidate

	// ScratchIDs holds graph neighbors during traversal and row IDs during fetch.
	ScratchIDs []uint32

	// ScratchCols is a reusable buffer for column names during fetch (max 3: vector, metadata, payload).
	ScratchCols [3]string

	// OpsPerformed tracks the number of distance calculations or node visits.
	OpsPerformed int

	// FilterGateStats tracks work on this searcher.
	FilterGateStats FilterGateStats
}

// FilterGateStats tracks filter effectiveness during HNSW traversal.
type FilterGateStats struct {
	// NodesVisited is the total number of graph nodes visited.
	NodesVisited int
	// NodesPassedFilter is the count of nodes that passed the filter.
	NodesPassedFilter int
	// NodesRejectedByFilter is the count rejected by filter.
	NodesRejectedByFilter int
	// DistanceComputations is the number of distance computations performed.
	DistanceComputations int
	// DistanceShortCircuits is the count of distance computations short-circuited.
	DistanceShortCircuits int
	// CandidatesEvaluated is the number of candidates evaluated (pushed to heap).
	CandidatesEvaluated int
	// BruteForceSegments is the number of segments searched with brute-force.
	BruteForceSegments int
	GraphFallbacks     int
	// HNSWSegments is the number of segments searched with HNSW.
	HNSWSegments int
	// FilterTimeNanos is the cumulative time spent on filter evaluation.
	FilterTimeNanos int64
	// SearchTimeNanos is the cumulative time spent on search (distance computation + heap operations).
	SearchTimeNanos int64
}

var searcherPool = sync.Pool{
	New: func() any {
		return NewSearcher(1024, 128) // Default initial capacity
	},
}

// NewSearcher creates a new searcher with the given initial capacities.
func NewSearcher(visitedCap, queueCap int) *Searcher {
	// Pre-allocate all scratch buffers to avoid allocations in hot path.
	// Default capacity covers typical k=10..100 searches.
	//
	// PriorityQueue capacity: Default EF is 300, so pre-allocate for that.
	// This eliminates growslice allocations which dominate mid-selectivity search CPU.
	pqCap := max(queueCap, 512) // At least 512 to cover EF=300 + headroom
	return &Searcher{
		Visited:           NewVisitedSet(visitedCap),
		Candidates:        NewPriorityQueueWithCapacity(true, pqCap),  // MaxHeap for results
		ScratchCandidates: NewPriorityQueueWithCapacity(false, pqCap), // MinHeap for exploration
		Heap:              NewCandidateHeap(queueCap, false),
		Scores:            make([]float32, 256),
		// IOBuffer for DiskANN PQ/INT4/SignNorm code reads (256 bytes covers most quantization formats)
		IOBuffer: make([]byte, 256),
		// Pre-allocate result/scratch buffers to reduce allocations
		Results:      make([]model.Candidate, 0, queueCap),
		ModelScratch: make([]model.Candidate, 0, queueCap),
		ScratchIDs:   make([]uint32, 0, 1024), // Larger default for filtered search
	}
}

// Get returns a Searcher from the pool.
func Get() *Searcher {
	return searcherPool.Get().(*Searcher)
}

// Put returns a Searcher to the pool.
func Put(s *Searcher) {
	s.Reset()
	searcherPool.Put(s)
}

// Reset clears the searcher state for reuse.
func (s *Searcher) Reset() {
	s.Visited.Reset()
	s.Candidates.Reset()
	s.ScratchCandidates.Reset()
	s.Heap.Reset(false)
	s.Shortlist.Reset(false)

	// Reset all slice buffers to zero length (preserving capacity)
	clear(s.Results)
	s.Results = s.Results[:0]
	clear(s.ModelScratch)
	s.ModelScratch = s.ModelScratch[:0]
	s.ScratchIDs = s.ScratchIDs[:0]

	s.OpsPerformed = 0
	s.FilterGateStats = FilterGateStats{}
}
