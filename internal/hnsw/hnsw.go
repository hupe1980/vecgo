package hnsw

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/arena"
	"github.com/hupe1980/vecgo/internal/bitset"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/vectorstore"
	"github.com/hupe1980/vecgo/model"
)

const (
	// layerNormalizationBase is the base constant for exponential layer probability distribution.
	layerNormalizationBase = 1.0

	// mmax0Multiplier is the multiplier for calculating maximum connections at layer 0.
	mmax0Multiplier = 2

	// minimumM is the minimum valid value for M.
	minimumM = 2

	// DefaultM is the default number of bidirectional links.
	DefaultM = 32

	// DefaultEF is the default size of the dynamic candidate list.
	DefaultEF = 300

	// nodeSegmentSize is the size of each node segment (65536).
	// Using segments avoids copying the entire node array during growth.
	nodeSegmentBits = 16
	nodeSegmentSize = 1 << nodeSegmentBits
	nodeSegmentMask = nodeSegmentSize - 1
)

// OffsetSegment is a fixed-size array of node offsets.
type OffsetSegment [nodeSegmentSize]atomic.Uint64

// NodeSegment is a fixed-size array of node pointers.
type NodeSegment [nodeSegmentSize]atomic.Uint64

// Options represents the options for configuring HNSW.
type Options struct {
	Dimension        int
	M                int
	EF               int
	Heuristic        bool
	DistanceType     distance.Metric
	NormalizeVectors bool
	Vectors          vectorstore.VectorStore
	InitialArenaSize int
	RandomSeed       *int64
	MemoryAcquirer   arena.MemoryAcquirer
}

// DefaultOptions contains the default options for HNSW.
var DefaultOptions = Options{
	Dimension:        0,
	M:                DefaultM,
	EF:               DefaultEF,
	Heuristic:        true,
	DistanceType:     distance.MetricL2,
	InitialArenaSize: 1024 * 1024 * 1024, // 1GB
}

// graph holds the mutable state of the HNSW index.
type graph struct {
	// Hot path: Atomic fields
	entryPointAtomic atomic.Uint32
	maxLevelAtomic   atomic.Int32
	nextIDAtomic     atomic.Uint32
	countAtomic      atomic.Int64 // Track live count

	// Node storage: Segmented array of nodes
	nodes   atomic.Pointer[[]*NodeSegment]
	nodesMu sync.Mutex // Protects nodes growth

	// Memory Arena
	arena *arena.Arena

	// Sharded locks for node updates
	shardedLocks []sync.RWMutex

	// State
	tombstones *bitset.BitSet
}

func (g *graph) Size() int64 {
	if g.arena == nil {
		return 0
	}
	return int64(g.arena.Stats().BytesReserved)
}

// HNSW represents the Hierarchical Navigable Small World graph.
type HNSW struct {
	// Graph state (RCU-style)
	currentGraph atomic.Pointer[graph]

	// Components
	dimensionAtomic atomic.Int32
	distanceFunc    distance.Func
	vectors         vectorstore.VectorStore
	distOp          func(model.RowID, []float32) float32 // Optimized distance calc
	rngSeed         atomic.Uint64                        // Lock-free RNG seed

	// Prefetch hint (optional, type-asserted from vectors)
	// Non-nil if VectorStore implements PrefetchHint interface
	vectorPrefetch vectorstore.PrefetchHint

	// Configuration
	maxConnectionsPerLayer int
	maxConnectionsLayer0   int
	layerMultiplier        float64
	opts                   Options

	// Sharding
	shardID   int
	numShards int

	// Resources
	scratchPool *sync.Pool
}

// Close releases resources associated with the HNSW index.
func (h *HNSW) Close() error {
	g := h.currentGraph.Load()
	if g != nil && g.arena != nil {
		g.arena.Free()
	}
	return nil
}

// DistFunc computes the distance from a query/source vector to a target node ID.
type DistFunc func(id model.RowID) float32

// BoundedDistFunc computes distance with early exit when exceeding bound.
// Returns (distance, exceeded) where exceeded=true means distance > bound.
// Used for distance short-circuiting optimization in HNSW search.
type BoundedDistFunc func(id model.RowID, bound float32) (dist float32, exceeded bool)

type scratch struct {
	floats  []float32
	results []SearchResult

	// Heuristic scratch buffers
	heuristicCandidates []searcher.PriorityQueueItem
	heuristicResult     []searcher.PriorityQueueItem
	heuristicResultVecs [][]float32

	// Connection scratch buffer
	connections []Neighbor
}

// Name returns the name of the index.
func (*HNSW) Name() string { return "HNSW" }

// Reset clears the HNSW index for reuse.
func (h *HNSW) Reset() error {
	g, err := newGraph(h.opts)
	if err != nil {
		return err
	}
	h.currentGraph.Store(g)

	// Reset vectors if supported
	if reseter, ok := h.vectors.(interface{ Reset() }); ok {
		reseter.Reset()
	}
	return nil
}

// New creates a new HNSW instance.
func New(optFns ...func(o *Options)) (*HNSW, error) {
	opts := DefaultOptions
	for _, fn := range optFns {
		fn(&opts)
	}

	if opts.Dimension <= 0 {
		return nil, &ErrInvalidDimension{Dimension: opts.Dimension}
	}

	if opts.DistanceType == distance.MetricCosine {
		opts.NormalizeVectors = true
	}

	if opts.M < minimumM {
		opts.M = minimumM
	}

	if opts.InitialArenaSize == 0 {
		opts.InitialArenaSize = 1024 * 1024 * 1024 // 1GB
	}

	var rngSeed uint64
	if opts.RandomSeed != nil {
		rngSeed = uint64(*opts.RandomSeed)
	} else {
		rngSeed = uint64(time.Now().UnixNano())
	}

	distFunc, err := newDistanceFunc(opts.DistanceType)
	if err != nil {
		return nil, err
	}

	h := &HNSW{
		maxConnectionsPerLayer: opts.M,
		maxConnectionsLayer0:   mmax0Multiplier * opts.M,
		layerMultiplier:        layerNormalizationBase / math.Log(float64(opts.M)),
		distanceFunc:           distFunc,
		opts:                   opts,
		vectors:                opts.Vectors,
		shardID:                0,
		numShards:              1,
	}
	h.rngSeed.Store(rngSeed)
	g, err := newGraph(opts)
	if err != nil {
		return nil, err
	}
	h.currentGraph.Store(g)

	h.initPools()

	// Dimension is validated to be > 0 above, and realistic dimensions fit in int32
	h.dimensionAtomic.Store(int32(opts.Dimension))
	if h.vectors == nil {
		var err error
		h.vectors, err = vectorstore.New(opts.Dimension, opts.MemoryAcquirer)
		if err != nil {
			return nil, err
		}
	}

	// Set up vector prefetching if supported by the vector store
	// This enables hiding memory latency by prefetching neighbor vectors
	// into CPU cache before they're needed for distance computation
	if ph, ok := h.vectors.(vectorstore.PrefetchHint); ok {
		h.vectorPrefetch = ph
	}

	// Optimize distance calculation
	if cs, ok := h.vectors.(interface {
		OptimizedDistanceComputer(distance.Metric) (func(model.RowID, []float32) float32, bool)
	}); ok {
		if fn, ok := cs.OptimizedDistanceComputer(opts.DistanceType); ok {
			h.distOp = fn
		}
	}
	if h.distOp == nil {
		h.distOp = func(id model.RowID, q []float32) float32 {
			d, ok := h.vectors.ComputeDistance(id, q, opts.DistanceType)
			if !ok {
				return math.MaxFloat32
			}
			return d
		}
	}

	return h, nil
}

func newGraph(opts Options) (*graph, error) {
	var arenaOpts []arena.Option
	if opts.MemoryAcquirer != nil {
		arenaOpts = append(arenaOpts, arena.WithMemoryAcquirer(opts.MemoryAcquirer))
	}
	a, err := arena.New(opts.InitialArenaSize, arenaOpts...)
	if err != nil {
		return nil, err
	}

	g := &graph{
		shardedLocks: make([]sync.RWMutex, 1024),
		tombstones:   bitset.New(1024),
		arena:        a,
	}
	g.maxLevelAtomic.Store(-1)
	// Initialize first segment
	nodes := make([]*NodeSegment, 1)
	nodes[0] = new(NodeSegment)
	g.nodes.Store(&nodes)
	return g, nil
}

func (h *HNSW) newNode(g *graph, level int) (Node, error) {
	n, err := AllocNode(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
	if err != nil {
		return Node{}, err
	}
	return n, nil
}

func (h *HNSW) initPools() {
	// Pre-calculate max possible connections to size scratch buffers correctly
	maxConns := max(h.maxConnectionsLayer0, h.maxConnectionsPerLayer)

	h.scratchPool = &sync.Pool{
		New: func() any {
			return &scratch{
				floats:              make([]float32, h.opts.Dimension),
				results:             make([]SearchResult, 0, h.opts.EF),
				heuristicCandidates: make([]searcher.PriorityQueueItem, 0, h.opts.EF),
				heuristicResult:     make([]searcher.PriorityQueueItem, 0, maxConns),
				heuristicResultVecs: make([][]float32, 0, maxConns),
				connections:         make([]Neighbor, 0, maxConns),
			}
		},
	}
}

// getNode returns the node for the given ID.
// Returns a zero Node if not found (check using node.IsZero()).
// This returns a value type to avoid heap allocation.
func (h *HNSW) getNode(g *graph, id model.RowID) Node {
	nodes := g.nodes.Load()
	if nodes == nil {
		return Node{}
	}

	segmentIdx := int(id >> nodeSegmentBits)
	if segmentIdx >= len(*nodes) {
		return Node{}
	}

	segment := (*nodes)[segmentIdx]
	if segment == nil {
		return Node{}
	}

	val := segment[id&nodeSegmentMask].Load()
	return Node{ref: nodeRef(val)}
}

// setNode sets the node for the given ID.
func (h *HNSW) setNode(g *graph, id model.RowID, node Node) {
	h.growNodes(g, id)

	nodes := g.nodes.Load()
	segmentIdx := int(id >> nodeSegmentBits)
	segment := (*nodes)[segmentIdx]

	segment[id&nodeSegmentMask].Store(uint64(node.ref))
}

// growNodes ensures capacity for the given ID.
func (h *HNSW) growNodes(g *graph, id model.RowID) {
	segmentIdx := int(id >> nodeSegmentBits)

	// Fast path: check if segment exists
	nodes := g.nodes.Load()
	if nodes != nil && segmentIdx < len(*nodes) && (*nodes)[segmentIdx] != nil {
		return
	}

	// Slow path: grow using lock
	g.nodesMu.Lock()
	defer g.nodesMu.Unlock()

	// Reload under lock
	nodes = g.nodes.Load()
	var currentNodes []*NodeSegment
	if nodes != nil {
		currentNodes = *nodes
	}

	// Check again
	if segmentIdx < len(currentNodes) && currentNodes[segmentIdx] != nil {
		return
	}

	// Grow slice if needed
	newNodes := currentNodes
	for len(newNodes) <= segmentIdx {
		newNodes = append(newNodes, new(NodeSegment))
	}

	// Store updated slice
	// Note: We are replacing the slice pointer, but the underlying array might be reallocated by append.
	// Readers loading the old pointer are safe because we only append.
	// However, to be fully safe with concurrent readers who might be iterating,
	// we should ensure we don't invalidate the old backing array if they are using it.
	// But here we are just storing a slice of pointers to segments.
	// The segments themselves are stable.
	g.nodes.Store(&newNodes)
}

// Helper methods for node access

func (h *HNSW) getConnectionsBuf(g *graph, id model.RowID, layer int, buf []Neighbor) []Neighbor {
	node := h.getNode(g, id)
	if node.IsZero() {
		return buf[:0]
	}

	count := node.GetCount(g.arena, layer, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
	if cap(buf) < count {
		// If buffer is too small, allocate a new one.
		// We don't want to grow the scratch buffer permanently if we hit a very dense node,
		// but for HNSW max connections are bounded by M/M0.
		// So this allocation should be rare if scratch is sized correctly.
		buf = make([]Neighbor, count)
	}
	buf = buf[:count]
	for i := 0; i < count; i++ {
		buf[i] = node.GetConnection(g.arena, layer, i, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
	}
	return buf
}

func (h *HNSW) getConnections(g *graph, id model.RowID, layer int) []Neighbor {
	return h.getConnectionsBuf(g, id, layer, nil)
}

// visitConnections iterates over the connections of a node without allocating a slice.
// It returns true if the iteration completed, or false if the callback stopped it.
func (h *HNSW) visitConnections(g *graph, id model.RowID, layer int, callback func(Neighbor) bool) {
	node := h.getNode(g, id)
	if node.IsZero() {
		return
	}

	raw := node.GetConnectionsRaw(g.arena, layer, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
	for i := 0; i < len(raw); i++ {
		v := atomic.LoadUint64(&raw[i])
		n := NeighborFromUint64(v)
		if !callback(n) {
			return
		}
	}
}

func (h *HNSW) setConnections(g *graph, id model.RowID, layer int, conns []Neighbor) error {
	node := h.getNode(g, id)
	if node.IsZero() {
		return nil
	}

	// Use COW replacement to ensure atomic visibility
	return node.ReplaceConnections(g.arena, layer, conns, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
}

func (h *HNSW) addConnection(s *searcher.Searcher, scratch *scratch, g *graph, sourceID, targetID model.RowID, level int, dist float32) error {
	g.shardedLocks[uint64(sourceID)%uint64(len(g.shardedLocks))].Lock()
	defer g.shardedLocks[uint64(sourceID)%uint64(len(g.shardedLocks))].Unlock()

	node := h.getNode(g, sourceID)
	if node.IsZero() {
		return nil
	}

	if level > node.Level(g.arena) {
		return nil // Should not happen
	}

	conns := h.getConnectionsBuf(g, sourceID, level, scratch.connections)

	// Check if already connected using binary search (conns is sorted)
	// We assume conns is sorted. If not, we should sort it or use linear scan.
	// For now, let's use linear scan but optimized.
	// Actually, let's enforce sorting on insert.

	// Linear scan is fine for small M (8-32).
	// slices.Contains is optimized in Go 1.21+.
	// Optimization: Use manual loop to avoid generic overhead
	found := false
	for _, c := range conns {
		if c.ID == targetID {
			found = true
			break
		}
	}
	if found {
		return nil
	}

	maxM := h.maxConnectionsPerLayer
	if level == 0 {
		maxM = h.maxConnectionsLayer0
	}

	if len(conns) < maxM {
		return h.addConnectionSimple(g, sourceID, level, conns, targetID, dist)
	}

	return h.addConnectionPrune(s, scratch, g, sourceID, level, conns, targetID, dist, maxM)
}

func (h *HNSW) addConnectionSimple(g *graph, sourceID model.RowID, level int, conns []Neighbor, targetID model.RowID, dist float32) error {
	// Use COW to add the new connection
	// With monotonic arena, old connection list memory remains valid but is logically dead
	node := h.getNode(g, sourceID)
	if node.IsZero() {
		return nil
	}

	var newConns []Neighbor
	if cap(conns) >= len(conns)+1 {
		newConns = conns[:len(conns)+1]
	} else {
		newConns = make([]Neighbor, len(conns)+1)
		copy(newConns, conns)
	}
	newConns[len(conns)] = Neighbor{ID: targetID, Dist: dist}
	return h.setConnections(g, sourceID, level, newConns)
}

func (h *HNSW) addConnectionPrune(s *searcher.Searcher, scratch *scratch, g *graph, sourceID model.RowID, level int, conns []Neighbor, targetID model.RowID, dist float32, maxM int) error {
	// Prune
	candidates := s.Candidates
	candidates.Reset()

	// Add existing - use cached distances!
	for _, c := range conns {
		candidates.PushItem(searcher.PriorityQueueItem{Node: c.ID, Distance: c.Dist})
	}
	// Add new
	candidates.PushItem(searcher.PriorityQueueItem{Node: targetID, Distance: dist})

	// Use scratch for selectNeighbors
	neighbors := h.selectNeighbors(candidates, maxM, scratch)

	// Reuse scratch.connections for finalConns if possible, or allocate if needed.
	// But wait, setConnections copies data. So we can use scratch.connections!
	// We need to be careful not to overwrite what we are reading if we were reading from scratch.connections.
	// In this block, 'conns' (the input) is backed by scratch.connections.
	// 'neighbors' is backed by scratch.heuristicResult.
	// So we can safely reuse scratch.connections for the output to setConnections,
	// effectively overwriting the input 'conns' which we don't need anymore.

	// Ensure scratch.connections has enough capacity (it should, maxM)
	if cap(scratch.connections) < len(neighbors) {
		scratch.connections = make([]Neighbor, len(neighbors), maxM)
	}
	finalConns := scratch.connections[:len(neighbors)]

	for i, n := range neighbors {
		finalConns[i] = Neighbor{ID: n.Node, Dist: n.Distance}
	}

	return h.setConnections(g, sourceID, level, finalConns)
}

// AllocateID returns a new ID.
func (h *HNSW) AllocateID() model.RowID {
	return h.allocateID(h.currentGraph.Load())
}

func (h *HNSW) allocateID(g *graph) model.RowID {
	return model.RowID(g.nextIDAtomic.Add(1) - 1)
}

// ReleaseID releases an ID.
func (h *HNSW) ReleaseID(id model.RowID) {
	// No-op: IDs are never reused to ensure stability.
}

func (h *HNSW) releaseID(g *graph, id model.RowID) {
	// No-op: IDs are never reused to ensure stability.
}

// Insert inserts a vector.
// NOTE: This method is context-free by design. Cancellation must be checked
// by the caller BEFORE calling Insert. Once an insert begins, it must complete
// to maintain graph consistency (ID allocation, node creation, vector storage
// are non-idempotent operations).
func (h *HNSW) Insert(v []float32) (model.RowID, error) {
	g := h.currentGraph.Load()
	g.arena.IncRef()
	defer g.arena.DecRef()
	return h.insert(g, v, 0, -1, false)
}

// InsertDeferred inserts a vector without building the graph connections (Bulk Load).
// This is significantly faster (~10x) but the inserted vector will NOT be found in search results
// until the MemTable is flushed and compacted. The Flush operation (which creates a Flat segment)
// works correctly because it iterates vectors by ID, which are preserved.
// NOTE: Context-free by design - caller must check cancellation before calling.
func (h *HNSW) InsertDeferred(v []float32) (model.RowID, error) {
	g := h.currentGraph.Load()
	g.arena.IncRef()
	defer g.arena.DecRef()

	vec, err := h.prepareVector(v)
	if err != nil {
		return 0, err
	}

	// Always allocate new ID
	id := h.allocateID(g)

	// Force layer 0 for minimal memory usage since we discard graph on Flush
	layer := 0

	node, err := h.newNode(g, layer)
	if err != nil {
		h.releaseID(g, id)
		return 0, err
	}

	// SetVector is non-cancelable by design - once we've allocated ID and node,
	// we must complete. Memory acquisition blocking is acceptable; partial state is not.
	if err := h.vectors.SetVector(id, vec); err != nil {
		h.releaseID(g, id)
		return 0, err
	}

	// Publish node so it is visible to iteration (Flush) and ContainsID
	h.setNode(g, id, node)
	g.countAtomic.Add(1)

	return id, nil
}

// ApplyInsert inserts a vector with a specific ID (for WAL replay).
// NOTE: Context-free - WAL replay must complete to maintain consistency.
func (h *HNSW) ApplyInsert(id model.RowID, v []float32) error {
	g := h.currentGraph.Load()
	g.arena.IncRef()
	defer g.arena.DecRef()
	_, err := h.insert(g, v, id, -1, true)
	return err
}

// ApplyBatchInsert inserts multiple vectors with specific IDs concurrently.
// NOTE: Context-free - batch replay must complete to maintain consistency.
func (h *HNSW) ApplyBatchInsert(ids []model.RowID, vectors [][]float32) error {
	if len(ids) != len(vectors) {
		return fmt.Errorf("ids and vectors length mismatch")
	}

	g := h.currentGraph.Load()
	g.arena.IncRef()
	defer g.arena.DecRef()

	var wg sync.WaitGroup

	// Limit concurrency to avoid overwhelming the system
	concurrency := runtime.GOMAXPROCS(0)
	if len(vectors) < concurrency {
		concurrency = len(vectors)
	}

	var firstErr error
	var errMu sync.Mutex
	var idx atomic.Int64

	wg.Add(concurrency)
	for i := 0; i < concurrency; i++ {
		go func() {
			defer wg.Done()
			for {
				i := int(idx.Add(1) - 1)
				if i >= len(vectors) {
					return
				}

				if _, err := h.insert(g, vectors[i], ids[i], -1, true); err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = err
					}
					errMu.Unlock()
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}

// ApplyDelete deletes a node with a specific ID (for WAL replay).
// NOTE: Context-free - WAL replay must complete.
func (h *HNSW) ApplyDelete(id model.RowID) error {
	return h.Delete(id)
}

// ApplyUpdate updates a node with a specific ID (for WAL replay).
// NOTE: Context-free - WAL replay must complete.
func (h *HNSW) ApplyUpdate(id model.RowID, v []float32) error {
	return h.Update(id, v)
}

// BatchInsert inserts multiple vectors.
// NOTE: Context-free - caller should check cancellation before calling.
func (h *HNSW) BatchInsert(vectors [][]float32) BatchInsertResult {
	result := BatchInsertResult{
		IDs:    make([]model.RowID, len(vectors)),
		Errors: make([]error, len(vectors)),
	}
	for i, v := range vectors {
		id, err := h.Insert(v)
		result.IDs[i] = id
		result.Errors[i] = err
	}
	return result
}

// insert is the unified insertion logic.
// NOTE: Context-free by design - once called, insertion must complete.
func (h *HNSW) insert(g *graph, v []float32, id model.RowID, layer int, useProvidedID bool) (model.RowID, error) {
	vec, err := h.prepareVector(v)
	if err != nil {
		return 0, err
	}

	id = h.allocateOrValidateID(g, id, useProvidedID)

	if useProvidedID {
		// Ensure any previous tombstone is cleared (e.g. during Update or WAL replay)
		g.tombstones.Unset(uint32(id))
	}

	layer = h.determineLayer(id, layer, useProvidedID)

	node, err := h.newNode(g, layer)
	if err != nil {
		if !useProvidedID {
			h.releaseID(g, id)
		}
		return 0, err
	}

	// If updating an existing node, preserve its connections to maintain graph connectivity
	// during the update. The new node will start with the old connections, which effectively
	// serves as finding the "entry point" for the insertion search from the node's previous location.
	if useProvidedID {
		if oldNode := h.getNode(g, id); !oldNode.IsZero() {
			oldLevel := oldNode.Level(g.arena)
			minLevel := layer
			if oldLevel < minLevel {
				minLevel = oldLevel
			}

			// Copy connections from old node to new node
			for l := 0; l <= minLevel; l++ {
				conns := h.getConnections(g, id, l)
				node.SetCount(g.arena, l, len(conns), h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
				for i, c := range conns {
					node.SetConnection(g.arena, l, i, c, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
				}
			}
		}
	}

	// SetVector is non-cancelable by design - once we've allocated ID and node,
	// we must complete. Memory acquisition blocking is acceptable; partial state is not.
	if err := h.vectors.SetVector(id, vec); err != nil {
		if !useProvidedID {
			h.releaseID(g, id)
		}
		return 0, err
	}

	// Publish node so it can be found
	h.setNode(g, id, node)

	// Create distFunc for insertion traversal
	var distFunc DistFunc
	if snapshottable, ok := h.vectors.(interface {
		Snapshot() vectorstore.VectorSnapshot
	}); ok {
		snap := snapshottable.Snapshot()
		distFunc = func(nid model.RowID) float32 {
			d, _ := snap.ComputeDistance(nid, vec, h.opts.DistanceType)
			return d
		}
	} else {
		distFunc = func(nid model.RowID) float32 {
			return h.dist(vec, nid)
		}
	}

	wasFirst, err := h.performInsertion(g, id, vec, layer, distFunc)
	if err != nil {
		return 0, err
	}

	if !wasFirst {
		g.countAtomic.Add(1)
		h.updateEntryPoint(g, id, layer)
	}

	return id, nil
}

func (h *HNSW) prepareVector(v []float32) ([]float32, error) {
	if len(v) == 0 {
		return nil, ErrEmptyVector
	}
	dim := int(h.dimensionAtomic.Load())
	if len(v) != dim {
		return nil, &ErrDimensionMismatch{Expected: dim, Actual: len(v)}
	}

	// Normalize if needed
	if h.opts.NormalizeVectors {
		vec := make([]float32, len(v))
		copy(vec, v)
		if !distance.NormalizeL2InPlace(vec) {
			return nil, fmt.Errorf("hnsw: cannot normalize zero vector")
		}
		return vec, nil
	}
	return v, nil // Zero-copy if not normalizing
}

func (h *HNSW) allocateOrValidateID(g *graph, id model.RowID, useProvidedID bool) model.RowID {
	if useProvidedID {
		// Ensure nextID > id
		for {
			cur := g.nextIDAtomic.Load()
			if cur > uint32(id) {
				break
			}
			if g.nextIDAtomic.CompareAndSwap(cur, uint32(id)+1) {
				break
			}
		}
		return id
	}
	return h.allocateID(g)
}

func (h *HNSW) determineLayer(id model.RowID, layer int, useProvidedID bool) int {
	if layer >= 0 {
		return layer
	}
	if useProvidedID {
		return h.layerForApplyInsert(uint64(id))
	}
	// Lock-free RNG using xorshift64* algorithm
	// This is much faster than mutex-protected rand.Rand
	seed := h.rngSeed.Add(0x9E3779B97F4A7C15) // Golden ratio prime
	seed ^= seed >> 12
	seed ^= seed << 25
	seed ^= seed >> 27
	r := float64(seed*0x2545F4914F6CDD1D>>11) / float64(1<<53) // Convert to [0, 1)
	return int(math.Floor(-math.Log(r) * h.layerMultiplier))
}

func (h *HNSW) performInsertion(g *graph, id model.RowID, vec []float32, layer int, distFunc DistFunc) (bool, error) {
	retries := 0
	for {
		// Handle First Node
		if g.countAtomic.Load() == 0 {
			if g.countAtomic.CompareAndSwap(0, 1) {
				g.entryPointAtomic.Store(uint32(id))
				g.maxLevelAtomic.Store(int32(layer))
				return true, nil
			}
			// Lost race, continue
		}

		// Insert into Graph
		err := h.insertNode(g, id, vec, layer, distFunc)
		if errors.Is(err, ErrEntryPointDeleted) {
			retries++
			if retries > 10 {
				h.recoverEntryPoint(g)
				retries = 0
			}
			runtime.Gosched()
			continue
		}
		if err != nil {
			return false, err
		}
		return false, nil
	}
}

func (h *HNSW) updateEntryPoint(g *graph, id model.RowID, layer int) {
	maxLevel := int(g.maxLevelAtomic.Load())
	if layer > maxLevel {
		for {
			oldMax := g.maxLevelAtomic.Load()
			if layer <= int(oldMax) {
				break
			}
			if g.maxLevelAtomic.CompareAndSwap(oldMax, int32(layer)) {
				g.entryPointAtomic.Store(uint32(id))
				break
			}
		}
	}
}

// insertNode performs the graph traversal and linking.
func (h *HNSW) insertNode(g *graph, id model.RowID, vec []float32, layer int, distFunc DistFunc) error {
	epID := g.entryPointAtomic.Load()

	// Handle case where entry point was deleted concurrently
	if h.getNode(g, model.RowID(epID)).IsZero() {
		return ErrEntryPointDeleted
	}

	currID := model.RowID(epID)
	currDist := distFunc(currID)

	// Acquire Searcher
	s := searcher.Get()
	defer searcher.Put(s)

	// 1. Greedy search from top to node.Layer + 1
	maxLevel := int(g.maxLevelAtomic.Load())
	for level := maxLevel; level > layer; level-- {
		changed := true
		for changed {
			changed = false
			h.visitConnections(g, currID, level, func(next Neighbor) bool {
				nextDist := distFunc(next.ID)
				if nextDist < currDist {
					currID = next.ID
					currDist = nextDist
					changed = true
				}
				return true
			})
		}
	}

	// 2. Search and link from node.Layer down to 0
	scratch := h.scratchPool.Get().(*scratch)
	defer h.scratchPool.Put(scratch)

	for level := min(layer, maxLevel); level >= 0; level-- {
		// Search layer (no filtering during insertion)
		h.searchLayer(s, g, vec, currID, currDist, level, h.opts.EF, nil, 0, distFunc)
		candidates := s.Candidates

		// Update entry point for next level
		if best, ok := candidates.MinItem(); ok {
			currID = best.Node
			currDist = best.Distance
		}

		// Select neighbors
		maxConns := h.maxConnectionsPerLayer
		if level == 0 {
			maxConns = h.maxConnectionsLayer0
		}

		neighbors := h.selectNeighbors(candidates, maxConns, scratch)

		// Extract IDs for setConnections - reuse scratch.connections to avoid allocation
		if cap(scratch.connections) < len(neighbors) {
			scratch.connections = make([]Neighbor, len(neighbors), maxConns)
		}
		neighborConns := scratch.connections[:len(neighbors)]
		for i, n := range neighbors {
			neighborConns[i] = Neighbor{ID: n.Node, Dist: n.Distance}
		}

		// Add bidirectional connections
		g.shardedLocks[uint64(id)%uint64(len(g.shardedLocks))].Lock()
		err := h.setConnections(g, id, level, neighborConns)
		g.shardedLocks[uint64(id)%uint64(len(g.shardedLocks))].Unlock()
		if err != nil {
			return err
		}

		for _, neighbor := range neighbors {
			if err := h.addConnection(s, scratch, g, neighbor.Node, id, level, neighbor.Distance); err != nil {
				return err
			}
		}
	}

	return nil
}

// selectNeighbors selects the best neighbors from candidates.
func (h *HNSW) selectNeighbors(candidates *searcher.PriorityQueue, m int, scratch *scratch) []searcher.PriorityQueueItem {
	if h.opts.Heuristic {
		return h.selectNeighborsHeuristic(candidates, m, scratch)
	}
	return h.selectNeighborsSimple(candidates, m, scratch)
}

func (h *HNSW) selectNeighborsSimple(candidates *searcher.PriorityQueue, m int, scratch *scratch) []searcher.PriorityQueueItem {
	// Simple selection (keep top M)
	for candidates.Len() > m {
		_, _ = candidates.PopItem()
	}

	res := scratch.heuristicResult[:0]
	for candidates.Len() > 0 {
		item, _ := candidates.PopItem()
		res = append(res, item)
	}
	// Reverse to have best first
	for i, j := 0, len(res)-1; i < j; i, j = i+1, j-1 {
		res[i], res[j] = res[j], res[i]
	}
	return res
}

func (h *HNSW) selectNeighborsHeuristic(candidates *searcher.PriorityQueue, m int, scratch *scratch) []searcher.PriorityQueueItem {
	if candidates.Len() <= m {
		return h.selectNeighborsSimple(candidates, m, scratch) // Fallback to simple if few candidates
	}

	temp := h.extractSortedCandidates(candidates, scratch)
	result := h.applyHeuristic(temp, m, scratch)

	if len(result) < m {
		result = h.fillUpNeighbors(result, temp, m)
	}

	return result
}

func (h *HNSW) extractSortedCandidates(candidates *searcher.PriorityQueue, scratch *scratch) []searcher.PriorityQueueItem {
	// Extract all candidates to a slice sorted by distance (nearest first)
	// candidates is a MaxHeap (stores worst at top), so popping gives worst-to-best.
	// We want best-to-worst for the heuristic.

	// Use scratch buffer for candidates
	temp := scratch.heuristicCandidates[:0]
	for candidates.Len() > 0 {
		item, _ := candidates.PopItem()
		temp = append(temp, item)
	}
	// Reverse to get nearest first
	for i, j := 0, len(temp)-1; i < j; i, j = i+1, j-1 {
		temp[i], temp[j] = temp[j], temp[i]
	}

	// Update scratch buffer
	scratch.heuristicCandidates = temp

	return temp
}

func (h *HNSW) applyHeuristic(candidates []searcher.PriorityQueueItem, m int, scratch *scratch) []searcher.PriorityQueueItem {
	// Use scratch buffers for results
	result := scratch.heuristicResult[:0]
	resultVecs := scratch.heuristicResultVecs[:0]

	for _, cand := range candidates {
		if len(result) >= m {
			break
		}

		// Check if this candidate is closer to any already selected neighbor
		// than to the source node. (Relative Neighborhood Graph property)
		good := true
		candVec, ok := h.vectors.GetVector(cand.Node)
		if !ok {
			continue
		}

		for _, resVec := range resultVecs {
			dist := h.distanceFunc(candVec, resVec)
			if dist < cand.Distance {
				good = false
				break
			}
		}

		if good {
			result = append(result, cand)
			resultVecs = append(resultVecs, candVec)
		}
	}

	// Update scratch buffers to reflect the new length
	scratch.heuristicResult = result
	scratch.heuristicResultVecs = resultVecs

	return result
}

func (h *HNSW) fillUpNeighbors(result []searcher.PriorityQueueItem, candidates []searcher.PriorityQueueItem, m int) []searcher.PriorityQueueItem {
	// Fill up if needed
	for _, cand := range candidates {
		if len(result) >= m {
			break
		}
		// Check if already added
		found := false
		for _, r := range result {
			if r.Node == cand.Node {
				found = true
				break
			}
		}
		if !found {
			result = append(result, cand)
		}
	}
	return result
}

// highSelectivityThreshold is the filter pass rate above which predicate-aware
// traversal becomes a pessimization. Based on empirical profiling:
// - At >30% selectivity, predicate-aware traversal dominates with heap operations
// - The filter overhead (~15%) is dwarfed by PQ churn (~40%) and visited set (~12%)
// - Unfiltered + post-filter avoids per-node filter checks in tight loops
//
// Industry practice (Snowflake, FAISS, Milvus):
// - <5-10%:   predicate-aware (filter prunes aggressively)
// - 10-30%:   hybrid (early filter → fallback)
// - >30-40%:  unfiltered + post-filter (most nodes pass anyway)
const highSelectivityThreshold = 0.3

func (h *HNSW) searchLayer(s *searcher.Searcher, g *graph, query []float32, epID model.RowID, epDist float32, level int, ef int, filter segment.Filter, selectivity float64, distFunc DistFunc) {
	// Strategy selection based on filter selectivity:
	// - No filter: unfiltered path (fastest)
	// - High selectivity (>30%): unfiltered + post-filter (avoid per-node filter checks)
	// - Low selectivity (<30%): predicate-aware (filter-first traversal)
	//
	// Key insight from profiling: at high selectivity, predicate-aware traversal
	// causes ~40% CPU in heap operations (siftDown/siftUp) + ~12% in visited set.
	// Switching to unfiltered search eliminates this overhead.
	if filter == nil {
		h.searchLayerUnfiltered(s, g, query, epID, epDist, level, ef, distFunc)
		return
	}

	// If selectivity hint provided and high (>30%), use unfiltered + post-filter.
	// This avoids per-candidate filter checks when most candidates pass anyway.
	// At 70% selectivity, this saves ~2x latency compared to predicate-aware.
	if selectivity > highSelectivityThreshold {
		h.searchLayerWithPostFilter(s, g, query, epID, epDist, level, ef, filter, selectivity, distFunc)
		return
	}

	// Low selectivity or unknown: use predicate-aware for aggressive pruning.
	// Predicate-aware excels when <10% of nodes pass the filter.
	h.searchLayerPredicateAware(s, g, epID, epDist, level, ef, filter, distFunc)
}

// searchLayerWithPostFilter runs unfiltered search, then filters results.
// Optimal for high selectivity (>30%) where most nodes pass the filter.
// Avoids per-candidate filter checks in the tight traversal loop.
//
// EF strategy at high selectivity:
// - At 30% selectivity: ~3.3x candidates needed → ef * 1.5 is safe
// - At 50% selectivity: ~2x candidates needed → ef * 1.2 is safe
// - At 70-90%: most pass anyway → ef * 1.1 is safe
//
// Key insight: DON'T expand ef aggressively at high selectivity.
// The original 2x expansion caused PQ churn to dominate (~40% CPU).
// Instead, use a modest expansion inversely proportional to selectivity.
func (h *HNSW) searchLayerWithPostFilter(s *searcher.Searcher, g *graph, query []float32, epID model.RowID, epDist float32, level int, ef int, filter segment.Filter, selectivity float64, distFunc DistFunc) {
	// Calculate adaptive EF based on selectivity.
	// At high selectivity, we need minimal expansion since most nodes pass.
	// Formula: expandedEF = ef * (1 + (1-selectivity)*0.5)
	// - At 30% selectivity: ef * 1.35
	// - At 50% selectivity: ef * 1.25
	// - At 90% selectivity: ef * 1.05
	var expandedEF int
	if selectivity > 0 {
		expansionFactor := 1.0 + (1.0-selectivity)*0.5
		expandedEF = int(float64(ef) * expansionFactor)
	} else {
		// Unknown selectivity - use conservative 1.5x
		expandedEF = ef + ef/2
	}

	// Cap to avoid excessive exploration, but lower cap than before
	if expandedEF > ef*2 {
		expandedEF = ef * 2
	}
	if expandedEF > 500 {
		expandedEF = 500 // Tighter cap to avoid PQ explosion
	}

	h.searchLayerUnfiltered(s, g, query, epID, epDist, level, expandedEF, distFunc)

	// Post-filter: keep only candidates that pass the filter
	results := s.Candidates
	n := results.Len()
	if n == 0 {
		return
	}

	// Extract all candidates, filter, rebuild heap
	// Use ScratchResults as temporary storage
	s.ScratchResults = s.ScratchResults[:0]
	for results.Len() > 0 {
		item, _ := results.PopItem()
		// Check filter + tombstone
		if filter.Matches(uint32(item.Node)) && !g.tombstones.Test(uint32(item.Node)) {
			s.ScratchResults = append(s.ScratchResults, item)
		}
	}

	// Rebuild results heap with filtered candidates (capped at ef)
	for i := range s.ScratchResults {
		if results.Len() < ef {
			results.PushItem(s.ScratchResults[i])
		} else {
			results.PushItemBounded(s.ScratchResults[i], ef)
		}
	}
}

// searchLayerUnfiltered is the optimized path for queries without filters.
// This avoids the overhead of filter checks in the tight inner loop.
// Uses distance short-circuiting for 10-20% latency reduction when ef candidates are found.
// Uses bounded exploration heap to cap candidate queue at efSearch.
// Uses CheckAndVisitWithEpoch with hoisted epoch for ~8-10% speedup on visited checks.
// Uses vector prefetching to hide memory latency for neighbor distance computation.
// Uses frozen-mode plain loads when arena is frozen for 15-25% QPS improvement.
func (h *HNSW) searchLayerUnfiltered(s *searcher.Searcher, g *graph, query []float32, epID model.RowID, epDist float32, level int, ef int, distFunc DistFunc) {
	h.initializeSearch(s, epID)
	h.processEntryPointUnfiltered(s, g, epID, epDist)

	candidates := s.ScratchCandidates
	results := s.Candidates
	visited := s.Visited
	stats := &s.FilterGateStats // Track search statistics

	// Check if bounded distance is available (L2 metric only)
	useShortCircuit := h.opts.DistanceType == distance.MetricL2

	// Exploration heap cap: limit to 2*ef to avoid queue explosion
	// FAISS/DiskANN use bounded exploration to reduce heap churn
	explorationCap := ef * 2

	// Hoist epoch and capacity check for maximum performance in inner loop
	// This eliminates field loads and bounds checks per visited check
	visitedCapacity := visited.Capacity()
	graphSize := int(g.countAtomic.Load())
	canUseUnsafe := visitedCapacity >= graphSize
	epoch := visited.Epoch() // Hoist epoch once per search

	// Vector prefetching: hoist interface check outside loop
	// Prefetch hints neighbor vectors into CPU cache before distance computation
	prefetcher := h.vectorPrefetch

	// FROZEN-MODE OPTIMIZATION: Check once at search entry.
	// After Freeze(), arena is read-only and we can use plain loads
	// instead of atomics for 15-25% QPS improvement.
	isFrozen := g.arena.IsFrozen()

	// Adaptive ef tracking: shrink exploration cap when distances plateau
	// This reduces heap churn when frontier is dense.
	// Very conservative to avoid precision loss:
	// - Only trigger after 8 stagnant iterations
	// - Only shrink by small increments (ef/8)
	// - Never shrink below 1.75x ef
	stagnantIterations := 0
	var lastBestDist float32 = math.MaxFloat32
	const stagnantThreshold = 8
	minExplorationCap := ef + ef*3/4 // Don't shrink below 1.75x ef

	// Reusable prefetch buffer to avoid allocations
	// Size 32 is typical max neighbors in HNSW (M0 = 2*M where M=16 is common)
	var prefetchBuf [32]model.RowID
	var prefetchCount int

	for candidates.Len() > 0 {
		curr, _ := candidates.PopItem()

		// Termination condition: only check if we have valid results
		if results.Len() > 0 {
			worst, _ := results.TopItem()
			if curr.Distance > worst.Distance && results.Len() >= ef {
				break
			}

			// Adaptive ef: track if best distance is improving
			if worst.Distance < lastBestDist*0.999 { // 0.1% improvement threshold
				lastBestDist = worst.Distance
				stagnantIterations = 0
			} else if results.Len() >= ef {
				stagnantIterations++
				// Shrink exploration cap when distances plateau
				if stagnantIterations >= stagnantThreshold && explorationCap > minExplorationCap {
					explorationCap -= ef / 8 // Shrink by 12.5% of ef
					if explorationCap < minExplorationCap {
						explorationCap = minExplorationCap
					}
					stagnantIterations = 0
				}
			}
		}

		node := h.getNode(g, curr.Node)
		if !node.IsZero() {
			// Use frozen-mode plain loads when arena is read-only
			var raw []uint64
			if isFrozen {
				raw = node.GetConnectionsRawFrozen(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
			} else {
				raw = node.GetConnectionsRaw(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
			}

			// PREFETCH OPTIMIZATION: Issue prefetch hints for all neighbor vectors
			// before processing them. This hides memory latency by loading vectors
			// into CPU cache while we do visited checks and other bookkeeping.
			// The prefetch happens asynchronously and doesn't block.
			if prefetcher != nil && len(raw) > 0 {
				prefetchCount = 0
				for i := 0; i < len(raw) && prefetchCount < len(prefetchBuf); i++ {
					// Use plain load - safe because we already loaded raw slice
					next := NeighborFromUint64(raw[i])
					prefetchBuf[prefetchCount] = next.ID
					prefetchCount++
				}
				if prefetchCount > 0 {
					prefetcher.Prefetch(prefetchBuf[:prefetchCount])
				}
			}

			// Get current worst distance for short-circuiting
			// When we have ef results, use bounded distance to skip hopeless candidates early
			hasBound := results.Len() >= ef
			var bound float32
			if hasBound {
				worst, _ := results.TopItem()
				bound = worst.Distance
			}

			for i := 0; i < len(raw); i++ {
				// Use plain load - raw slice already acquired (frozen or atomic)
				next := NeighborFromUint64(raw[i])

				// Combined check+visit: returns true if already visited
				// Use fully optimized version with hoisted epoch when capacity is guaranteed
				var alreadyVisited bool
				if canUseUnsafe && int(next.ID) < visitedCapacity {
					alreadyVisited = visited.CheckAndVisitWithEpoch(next.ID, epoch)
				} else {
					alreadyVisited = visited.CheckAndVisit(next.ID)
				}
				if alreadyVisited {
					continue
				}
				stats.NodesVisited++

				// Distance short-circuiting: when we have enough results and L2 metric,
				// use bounded distance to exit early if partial sum exceeds worst result.
				// This saves 10-20% compute for high-dimensional vectors.
				// Note: vectors should now be in L2 cache due to prefetching above.
				var nextDist float32
				if useShortCircuit && hasBound {
					vec, ok := h.vectors.GetVector(next.ID)
					if ok {
						var exceeded bool
						nextDist, exceeded = distance.SquaredL2Bounded(query, vec, bound)
						stats.DistanceComputations++
						if exceeded {
							// Skip this candidate - partial distance already exceeds bound
							stats.DistanceShortCircuits++
							continue
						}
					} else {
						nextDist = math.MaxFloat32
					}
				} else {
					nextDist = distFunc(next.ID)
					stats.DistanceComputations++
				}

				shouldExplore := true
				if hasBound && nextDist > bound {
					shouldExplore = false
				}

				if shouldExplore {
					// Bounded exploration: cap queue size to avoid heap explosion
					candidates.TryPushBounded(searcher.PriorityQueueItem{Node: next.ID, Distance: nextDist}, explorationCap)

					// Only check tombstones (no filter)
					if !g.tombstones.Test(uint32(next.ID)) {
						results.PushItemBounded(searcher.PriorityQueueItem{Node: next.ID, Distance: nextDist}, ef)
						// Update bound for next iteration
						if results.Len() >= ef {
							worst, _ := results.TopItem()
							bound = worst.Distance
							hasBound = true
						}
					}
				}
			}
		}
	}
}

// searchLayerPredicateAware implements ACORN-style predicate-aware graph traversal.
// Key optimizations for 20-40% speedup on high-selectivity (50-90%) filters:
// 1. Check predicate BEFORE distance computation (cheap O(1) bitmap vs expensive O(d) SIMD)
// 2. Use cached edge distances for navigation through filtered-out nodes
// 3. Adaptive termination that doesn't quit early when results are sparse
// 4. Two-queue separation: navigation candidates vs result candidates
// 5. Filter gate tracking for query feedback and adaptive traversal
// 6. Vector prefetching to hide memory latency for distance computation
// 7. Frozen-mode plain loads when arena is frozen for 15-25% QPS improvement
func (h *HNSW) searchLayerPredicateAware(s *searcher.Searcher, g *graph, epID model.RowID, epDist float32, level int, ef int, filter segment.Filter, distFunc DistFunc) {
	h.initializeSearch(s, epID)
	h.processEntryPoint(s, g, epID, epDist, filter)

	candidates := s.ScratchCandidates // Navigation candidates (explore graph)
	results := s.Candidates           // Result candidates (pass filter)
	visited := s.Visited
	stats := &s.FilterGateStats // Track filter effectiveness

	// Vector prefetching: hoist interface check outside loop
	prefetcher := h.vectorPrefetch

	// FROZEN-MODE OPTIMIZATION: Check once at search entry
	isFrozen := g.arena.IsFrozen()

	// Adaptive filter gating threshold:
	// As we accumulate more results, we can afford to be more aggressive about
	// skipping filtered-out nodes. This adapts to the actual filter selectivity.
	consecutiveFilterMisses := 0
	const filterMissGateThreshold = 10 // After N consecutive misses, tighten gating

	// Reusable prefetch buffer to avoid allocations
	var prefetchBuf [32]model.RowID
	var prefetchCount int

	for candidates.Len() > 0 {
		curr, _ := candidates.PopItem()

		// Adaptive termination for filtered search:
		// Don't terminate early if we haven't found enough results, even if
		// navigation candidates look worse. Filtered-out nodes may lead to
		// nodes that pass the filter.
		if results.Len() >= ef {
			worst, _ := results.TopItem()
			if curr.Distance > worst.Distance {
				break
			}
		}

		node := h.getNode(g, curr.Node)
		if !node.IsZero() {
			// Use frozen-mode plain loads when arena is read-only
			var raw []uint64
			if isFrozen {
				raw = node.GetConnectionsRawFrozen(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
			} else {
				raw = node.GetConnectionsRaw(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
			}

			// PREFETCH OPTIMIZATION: For predicate-aware search, we prefetch vectors
			// for ALL neighbors since we don't know which will pass the filter yet.
			// Even filtered-out nodes may need distance computation for navigation.
			// The prefetch happens asynchronously while we do filter checks.
			if prefetcher != nil && len(raw) > 0 {
				prefetchCount = 0
				for i := 0; i < len(raw) && prefetchCount < len(prefetchBuf); i++ {
					// Use plain load - raw slice already acquired
					next := NeighborFromUint64(raw[i])
					prefetchBuf[prefetchCount] = next.ID
					prefetchCount++
				}
				if prefetchCount > 0 {
					prefetcher.Prefetch(prefetchBuf[:prefetchCount])
				}
			}

			for i := 0; i < len(raw); i++ {
				// Use plain load - raw slice already acquired
				next := NeighborFromUint64(raw[i])

				// Combined check+visit: returns true if already visited
				if visited.CheckAndVisit(next.ID) {
					continue
				}
				stats.NodesVisited++

				// PREDICATE-FIRST EVALUATION (ACORN optimization)
				// Check filter BEFORE computing distance - O(1) bitmap lookup vs O(d) SIMD
				passesFilter := filter.Matches(uint32(next.ID))
				isDeleted := g.tombstones.Test(uint32(next.ID))

				// Track filter effectiveness for query feedback
				if passesFilter {
					stats.NodesPassedFilter++
					consecutiveFilterMisses = 0
				} else {
					stats.NodesRejectedByFilter++
					consecutiveFilterMisses++
				}

				// Deferred distance computation decision with adaptive gating
				// Note: vectors should now be in L2 cache due to prefetching above.
				var nextDist float32
				if passesFilter && !isDeleted {
					// Node passes filter - MUST compute distance for results
					nextDist = distFunc(next.ID)
					stats.DistanceComputations++
				} else if results.Len() < ef/2 {
					// Haven't found enough results yet - explore more aggressively
					// Use cached edge distance if available, otherwise compute
					if next.Dist > 0 {
						nextDist = next.Dist // Use pre-computed edge distance
					} else {
						nextDist = distFunc(next.ID)
						stats.DistanceComputations++
					}
				} else if results.Len() < ef {
					// Have some results but not full - be selective about exploration
					// Adaptive gating: if we've had many consecutive filter misses,
					// the filter is highly selective - skip more aggressively
					if consecutiveFilterMisses > filterMissGateThreshold {
						stats.ExpansionsSkipped++
						continue // Skip - filter is highly selective
					}
					// Only compute distance if edge suggests this is a good candidate
					if next.Dist > 0 && results.Len() > 0 {
						worst, _ := results.TopItem()
						if next.Dist > worst.Distance*1.5 {
							stats.ExpansionsSkipped++
							continue // Skip obviously bad navigation candidates
						}
					}
					nextDist = distFunc(next.ID)
					stats.DistanceComputations++
				} else {
					// Have enough results - skip filtered nodes entirely
					stats.ExpansionsSkipped++
					continue
				}

				// Pruning check with adaptive threshold
				shouldExplore := true
				if results.Len() >= ef {
					worst, _ := results.TopItem()
					if nextDist > worst.Distance {
						shouldExplore = false
					}
				}

				if shouldExplore {
					// Always add to navigation candidates for traversal
					candidates.PushItem(searcher.PriorityQueueItem{Node: next.ID, Distance: nextDist})

					// Only add to results if passes filter AND not deleted
					if passesFilter && !isDeleted {
						results.PushItemBounded(searcher.PriorityQueueItem{Node: next.ID, Distance: nextDist}, ef)
					}
				}
			}
		}
	}
}

// processEntryPointUnfiltered handles entry point for unfiltered search.
func (h *HNSW) processEntryPointUnfiltered(s *searcher.Searcher, g *graph, epID model.RowID, epDist float32) {
	s.ScratchCandidates.PushItem(searcher.PriorityQueueItem{Node: epID, Distance: epDist})
	if !g.tombstones.Test(uint32(epID)) {
		s.Candidates.PushItem(searcher.PriorityQueueItem{Node: epID, Distance: epDist})
	}
}

func (h *HNSW) initializeSearch(s *searcher.Searcher, epID model.RowID) {
	s.Visited.Reset()
	s.ScratchCandidates.Reset()
	s.Candidates.Reset()
	s.Visited.Visit(epID)
}

func (h *HNSW) processEntryPoint(s *searcher.Searcher, g *graph, epID model.RowID, epDist float32, filter segment.Filter) {
	// CRITICAL: Always add entry point to candidates for navigation (even if filtered)
	// This ensures we have a starting point for graph traversal
	s.ScratchCandidates.PushItem(searcher.PriorityQueueItem{Node: epID, Distance: epDist})

	// Only add to results if it passes the filter AND is not deleted
	if (filter == nil || filter.Matches(uint32(epID))) && !g.tombstones.Test(uint32(epID)) {
		s.Candidates.PushItem(searcher.PriorityQueueItem{Node: epID, Distance: epDist})
	}
}

// dist computes distance between vector and node ID.
func (h *HNSW) dist(v []float32, id model.RowID) float32 {
	if h.distOp != nil {
		return h.distOp(id, v)
	}
	d, ok := h.vectors.ComputeDistance(id, v, h.opts.DistanceType)
	if !ok {
		return math.MaxFloat32
	}
	return d
}

// Delete marks a node as deleted (logical delete).
// This is O(1) and avoids graph instability.
// NOTE: Context-free by design - deletion is an atomic tombstone operation
// that must complete to maintain consistency.
func (h *HNSW) Delete(id model.RowID) error {
	g := h.currentGraph.Load()
	g.arena.IncRef()
	defer g.arena.DecRef()

	// Use lock to protect tombstones
	g.shardedLocks[uint64(id)%uint64(len(g.shardedLocks))].Lock()
	defer g.shardedLocks[uint64(id)%uint64(len(g.shardedLocks))].Unlock()

	// Ensure bitset capacity
	g.tombstones.Grow(uint32(id) + 1)
	if g.tombstones.Test(uint32(id)) {
		return nil
	}
	g.tombstones.Set(uint32(id))

	// We do NOT remove from graph or release ID.
	// This preserves graph connectivity and avoids O(N) entry point scans.
	// The node remains in the graph but is ignored during searcher.

	// We can optionally delete the vector data to save memory,
	// but keeping it might be safer for concurrent readers.
	// For now, we keep it.

	g.countAtomic.Add(-1)
	return nil
}

// Update updates a vector.
// NOTE: Context-free by design - update = delete + insert, both must complete.
func (h *HNSW) Update(id model.RowID, v []float32) error {
	g := h.currentGraph.Load()
	node := h.getNode(g, id)
	if node.IsZero() {
		return &ErrNodeNotFound{ID: id}
	}
	layer := node.Level(g.arena)

	if err := h.Delete(id); err != nil {
		return err
	}

	_, err := h.insert(g, v, id, layer, true)
	return err
}

// KNNSearch performs K-nearest neighbor search.
// NOTE: Context is checked at entry only. Graph traversal is bounded by EF
// and does not check context to avoid hot-path overhead.
func (h *HNSW) KNNSearch(ctx context.Context, q []float32, k int, opts *SearchOptions) ([]SearchResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	res := make([]SearchResult, 0, k)
	if err := h.knnSearchInternal(q, k, opts, &res); err != nil {
		return nil, err
	}
	return res, nil
}

// KNNSearchWithBuffer performs a K-nearest neighbor search and appends results to the provided buffer.
// This avoids allocating a new slice for results, which is critical for high-throughput scenarios.
// NOTE: Context is checked at entry only.
func (h *HNSW) KNNSearchWithBuffer(ctx context.Context, q []float32, k int, opts *SearchOptions, buf *[]SearchResult) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return h.knnSearchInternal(q, k, opts, buf)
}

// knnSearchInternal is the context-free search implementation.
func (h *HNSW) knnSearchInternal(q []float32, k int, opts *SearchOptions, buf *[]SearchResult) error {
	s := searcher.Get()
	defer searcher.Put(s)

	// Prepare query (normalize if needed)
	q, err := h.prepareQuery(s, q)
	if err != nil {
		return err
	}

	var distFunc DistFunc
	if snapshottable, ok := h.vectors.(interface {
		Snapshot() vectorstore.VectorSnapshot
	}); ok {
		snap := snapshottable.Snapshot()
		distFunc = func(id model.RowID) float32 {
			d, _ := snap.ComputeDistance(id, q, h.opts.DistanceType)
			return d
		}
	} else if h.distOp != nil {
		distFunc = func(id model.RowID) float32 {
			return h.distOp(id, q)
		}
	} else {
		distFunc = func(id model.RowID) float32 {
			return h.dist(q, id)
		}
	}

	// Optimization: Hybrid Filtered Search
	// If the filter exposes a bitmap and selectivity is low, scan the bitmap directly.
	if opts != nil && opts.Filter != nil {
		if bm, ok := opts.Filter.(segment.Bitmap); ok {
			g := h.currentGraph.Load()
			if g != nil {
				total := g.countAtomic.Load()
				card := bm.Cardinality()

				// Heuristic: If match count is small (< 2% or < 2000), brute force the bitmap.
				// Traversing HNSW for very sparse targets is wasteful.
				const (
					selectivityThreshold = 0.02
					absoluteThreshold    = 2000
				)

				if total > 0 && (float64(card) < float64(total)*selectivityThreshold || card < absoluteThreshold) {
					if err := h.searchBitmap(s, k, bm, distFunc); err != nil {
						return err
					}
					goto extractResults
				}
			}
		}
	}

	if err := h.searchExecute(s, q, k, opts, distFunc); err != nil {
		return err
	}

extractResults:
	// Extract results from s.Candidates to buf
	results := s.Candidates
	// MaxHeap pops worst first, so we need to pop (Len-k) items first
	for results.Len() > k {
		_, _ = results.PopItem()
	}

	startIdx := len(*buf)
	for results.Len() > 0 {
		item, _ := results.PopItem()
		*buf = append(*buf, SearchResult{ID: uint32(item.Node), Distance: item.Distance})
	}

	// Reverse
	endIdx := len(*buf) - 1
	for i := 0; i < (endIdx-startIdx+1)/2; i++ {
		(*buf)[startIdx+i], (*buf)[endIdx-i] = (*buf)[endIdx-i], (*buf)[startIdx+i]
	}
	return nil
}

// KNNSearchWithContext performs a K-nearest neighbor search using the provided Searcher context.
// NOTE: Context is checked at entry only. Graph traversal is bounded by EF and context-free.
func (h *HNSW) KNNSearchWithContext(ctx context.Context, s *searcher.Searcher, q []float32, k int, opts *SearchOptions) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	// Prepare query (normalize if needed)
	q, err := h.prepareQuery(s, q)
	if err != nil {
		return err
	}

	var distFunc DistFunc
	// Try to get a snapshot for lock-free distance calculation
	if snapshottable, ok := h.vectors.(interface {
		Snapshot() vectorstore.VectorSnapshot
	}); ok {
		snap := snapshottable.Snapshot()
		distFunc = func(id model.RowID) float32 {
			d, _ := snap.ComputeDistance(id, q, h.opts.DistanceType)
			return d
		}
	} else if h.distOp != nil {
		distFunc = func(id model.RowID) float32 {
			return h.distOp(id, q)
		}
	} else {
		distFunc = func(id model.RowID) float32 {
			return h.dist(q, id)
		}
	}

	return h.searchExecute(s, q, k, opts, distFunc)
}

// searchExecute is the context-free core search implementation.
// Bounded by EF, no context checks during traversal.
func (h *HNSW) searchExecute(s *searcher.Searcher, q []float32, k int, opts *SearchOptions, distFunc DistFunc) error {
	g := h.currentGraph.Load()
	if g == nil {
		return fmt.Errorf("hnsw graph is nil")
	}
	if g.arena == nil {
		return fmt.Errorf("hnsw graph arena is nil")
	}
	g.arena.IncRef()
	defer g.arena.DecRef()

	epID := g.entryPointAtomic.Load()
	if h.getNode(g, model.RowID(epID)).IsZero() {
		return nil
	}

	// Pre-size VisitedSet to avoid allocations during traversal
	// Use graph size as hint; actual visits are typically 2-5% of graph
	graphSize := int(g.countAtomic.Load())
	if graphSize > 0 {
		s.Visited.EnsureCapacity(graphSize)
	}

	ef := h.determineEF(k, opts, g.countAtomic.Load())

	// Pre-size PriorityQueues to EF to avoid growslice in hot path.
	// This is critical - pprof shows growslice at ~20% CPU for mid-selectivity searches.
	// Candidates (results) needs ef capacity, ScratchCandidates (exploration) needs 2*ef.
	s.Candidates.EnsureCapacity(ef)
	s.ScratchCandidates.EnsureCapacity(ef * 2)

	currID, currDist := h.greedySearch(s, g, model.RowID(epID), distFunc)

	// 2. Search layer 0 with pre-filtering
	var filter segment.Filter
	var selectivity float64
	if opts != nil {
		filter = opts.Filter
		selectivity = opts.Selectivity
	}

	h.searchLayer(s, g, q, currID, currDist, 0, ef, filter, selectivity, distFunc)
	return nil
}

func (h *HNSW) prepareQuery(s *searcher.Searcher, q []float32) ([]float32, error) {
	// Safety check: Dimension mismatch
	// This is critical because internal distance functions (SIMD) do not check bounds.
	dim := int(h.dimensionAtomic.Load())
	if dim > 0 && len(q) != dim {
		return nil, &ErrDimensionMismatch{Expected: dim, Actual: len(q)}
	}

	// Normalize
	if h.opts.NormalizeVectors {
		if cap(s.ScratchVec) < len(q) {
			s.ScratchVec = make([]float32, len(q))
		}
		s.ScratchVec = s.ScratchVec[:len(q)]
		copy(s.ScratchVec, q)
		if !distance.NormalizeL2InPlace(s.ScratchVec) {
			return nil, fmt.Errorf("hnsw: zero query vector")
		}
		return s.ScratchVec, nil
	}
	return q, nil
}

func (h *HNSW) determineEF(k int, opts *SearchOptions, totalCount int64) int {
	ef := h.opts.EF
	if opts != nil && opts.EFSearch > 0 {
		ef = opts.EFSearch
	}

	// Dynamic EF expansion for filtered search.
	// We expand ef inversely proportional to selectivity to ensure we find enough matching candidates.
	// ef' = ef / p, where p = card/total.
	// But we rely on brute-force fallback for p < 0.02, so p >= 0.02.
	// Max expansion factor is 50x.
	if opts != nil && opts.Filter != nil {
		if bm, ok := opts.Filter.(segment.Bitmap); ok && totalCount > 0 {
			card := bm.Cardinality()
			if card > 0 && card < uint64(totalCount) {
				// Use floating point math for precision
				selectivity := float64(card) / float64(totalCount)
				if selectivity > 0 {
					expanded := float64(ef) / selectivity

					// Clamp to avoid excessive expansion that could hurt latency/memory
					// Just in case selectivity is extremely low but somehow we didn't take the brute-force path.
					// (The brute-force path threshold is defined in KNNSearchWithBuffer, but KNNSearchStream relies on this too)
					const maxExpansion = 20000
					if expanded > maxExpansion {
						expanded = maxExpansion
					}
					ef = int(expanded)
				}
			}
		}
	}

	if ef < k {
		ef = k
	}
	return ef
}

func (h *HNSW) greedySearch(s *searcher.Searcher, g *graph, epID model.RowID, distFunc DistFunc) (model.RowID, float32) {
	// 1. Greedy to layer 0
	currID := epID
	s.FilterGateStats.NodesVisited++
	s.FilterGateStats.DistanceComputations++
	currDist := distFunc(currID)
	maxLevel := int(g.maxLevelAtomic.Load())

	// FROZEN-MODE OPTIMIZATION: Check once at entry
	isFrozen := g.arena.IsFrozen()

	for level := maxLevel; level > 0; level-- {
		changed := true
		for changed {
			changed = false
			node := h.getNode(g, currID)
			if !node.IsZero() {
				// Use frozen-mode plain loads when arena is read-only
				var raw []uint64
				if isFrozen {
					raw = node.GetConnectionsRawFrozen(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
				} else {
					raw = node.GetConnectionsRaw(g.arena, level, h.maxConnectionsPerLayer, h.maxConnectionsLayer0)
				}
				for i := 0; i < len(raw); i++ {
					// Use plain load - raw slice already acquired
					next := NeighborFromUint64(raw[i])
					s.FilterGateStats.NodesVisited++
					s.FilterGateStats.DistanceComputations++
					nextDist := distFunc(next.ID)
					if nextDist < currDist {
						currID = next.ID
						currDist = nextDist
						changed = true
					}
				}
			}
		}
	}
	return currID, currDist
}

// KNNSearchStream implements streaming searcher.
func (h *HNSW) KNNSearchStream(ctx context.Context, q []float32, k int, opts *SearchOptions) iter.Seq2[SearchResult, error] {
	return func(yield func(SearchResult, error) bool) {
		if err := ctx.Err(); err != nil {
			yield(SearchResult{}, err)
			return
		}
		g := h.currentGraph.Load()
		g.arena.IncRef()
		defer g.arena.DecRef()

		// Acquire Searcher
		s := searcher.Get()
		defer searcher.Put(s)

		q, err := h.prepareQuery(s, q)
		if err != nil {
			yield(SearchResult{}, err)
			return
		}

		// Create distFunc
		var distFunc DistFunc
		if snapshottable, ok := h.vectors.(interface {
			Snapshot() vectorstore.VectorSnapshot
		}); ok {
			snap := snapshottable.Snapshot()
			distFunc = func(nid model.RowID) float32 {
				d, _ := snap.ComputeDistance(nid, q, h.opts.DistanceType)
				return d
			}
		} else if h.distOp != nil {
			distFunc = func(nid model.RowID) float32 {
				return h.distOp(nid, q)
			}
		} else {
			distFunc = func(nid model.RowID) float32 {
				return h.dist(q, nid)
			}
		}

		epID := g.entryPointAtomic.Load()
		if h.getNode(g, model.RowID(epID)).IsZero() {
			return
		}

		ef := h.determineEF(k, opts, g.countAtomic.Load())

		currID, currDist := h.greedySearch(s, g, model.RowID(epID), distFunc)

		// 2. Search layer 0 with pre-filtering
		var filter segment.Filter
		var selectivity float64
		if opts != nil {
			filter = opts.Filter
			selectivity = opts.Selectivity
		}

		h.searchLayer(s, g, q, currID, currDist, 0, ef, filter, selectivity, distFunc)
		h.yieldResults(s.Candidates, k, yield)
	}
}

func (h *HNSW) yieldResults(results *searcher.PriorityQueue, k int, yield func(SearchResult, error) bool) {
	// Extract K
	// MaxHeap pops worst first, so we need to pop (Len-k) items first
	for results.Len() > k {
		_, _ = results.PopItem()
	}

	// Collect results in reverse order (nearest first)
	tempResults := make([]SearchResult, 0, k)
	for results.Len() > 0 {
		item, _ := results.PopItem()
		tempResults = append(tempResults, SearchResult{ID: uint32(item.Node), Distance: item.Distance})
	}

	// Yield in reverse (since we popped worst first, the last item in tempResults is the best)
	for i := len(tempResults) - 1; i >= 0; i-- {
		if !yield(tempResults[i], nil) {
			return
		}
	}
}

// BruteSearch implements brute force searcher.
func (h *HNSW) BruteSearch(ctx context.Context, query []float32, k int, filter func(id model.RowID) bool) ([]SearchResult, error) {
	g := h.currentGraph.Load()
	// Simple scan
	pq := searcher.NewPriorityQueue(true)

	// Acquire Searcher just for scratch vector (for normalization)
	s := searcher.Get()
	defer searcher.Put(s)

	q, err := h.prepareQuery(s, query)
	if err != nil {
		return nil, err
	}

	// Create distFunc
	var distFunc DistFunc
	if snapshottable, ok := h.vectors.(interface {
		Snapshot() vectorstore.VectorSnapshot
	}); ok {
		snap := snapshottable.Snapshot()
		distFunc = func(nid model.RowID) float32 {
			d, _ := snap.ComputeDistance(nid, q, h.opts.DistanceType)
			return d
		}
	} else if h.distOp != nil {
		distFunc = func(nid model.RowID) float32 {
			return h.distOp(nid, q)
		}
	} else {
		distFunc = func(nid model.RowID) float32 {
			return h.dist(q, nid)
		}
	}

	nodes := g.nodes.Load()
	if nodes != nil {
		for i, seg := range *nodes {
			if seg == nil {
				continue
			}
			if err := h.scanSegment(seg, i, k, filter, pq, distFunc); err != nil {
				return nil, err
			}
		}
	}

	res := make([]SearchResult, pq.Len())
	for i := pq.Len() - 1; i >= 0; i-- {
		item, _ := pq.PopItem()
		res[i] = SearchResult{ID: uint32(item.Node), Distance: item.Distance}
	}
	return res, nil
}

func (h *HNSW) scanSegment(seg *NodeSegment, segIdx int, k int, filter func(id model.RowID) bool, pq *searcher.PriorityQueue, distFunc DistFunc) error {
	baseID := uint32(segIdx) * nodeSegmentSize
	for j := range seg {
		val := seg[j].Load()
		node := Node{ref: nodeRef(val)}
		if node.IsZero() {
			continue
		}
		id := model.RowID(baseID + uint32(j))
		if filter != nil && !filter(id) {
			continue
		}

		d := distFunc(id)
		if pq.Len() < k {
			pq.PushItem(searcher.PriorityQueueItem{Node: id, Distance: d})
		} else {
			top, _ := pq.TopItem()
			if d < top.Distance {
				_, _ = pq.PopItem()
				pq.PushItem(searcher.PriorityQueueItem{Node: id, Distance: d})
			}
		}
	}
	return nil
}

// Helper for layer generation
func (h *HNSW) layerForApplyInsert(id uint64) int {
	x := id + 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x ^= x >> 31
	const inv = 1.0 / (1 << 53)
	u := x >> 11
	r := float64(u) * inv
	if r == 0 {
		r = inv
	}
	return int(math.Floor(-math.Log(r) * h.layerMultiplier))
}

// VectorCount returns the number of vectors in the index.
func (h *HNSW) VectorCount() int {
	c := h.currentGraph.Load().countAtomic.Load()
	if c > int64(math.MaxInt) {
		return math.MaxInt
	}
	return int(c)
}

// Size returns the estimated memory usage in bytes.
func (h *HNSW) Size() int64 {
	return h.currentGraph.Load().Size()
}

// ContainsID checks if an ID exists in the index.
func (h *HNSW) ContainsID(id uint64) bool {
	g := h.currentGraph.Load()
	// Node IDs are uint32 internally, so truncate is safe (high bits unused)
	idU32 := uint32(id)
	if g.tombstones.Test(idU32) {
		return false
	}
	return !h.getNode(g, model.RowID(idU32)).IsZero()
}

// ShardID returns the shard ID.
func (h *HNSW) ShardID() int { return 0 }

// NumShards returns the number of shards.
func (h *HNSW) NumShards() int { return 1 }

// NewSharded creates a new sharded HNSW index (stub).
func NewSharded(shardID, numShards int, optFns ...func(o *Options)) (*HNSW, error) {
	return New(optFns...)
}

// VectorByID returns vector.
func (h *HNSW) VectorByID(ctx context.Context, id model.RowID) ([]float32, error) {
	vec, ok := h.vectors.GetVector(id)
	if !ok {
		return nil, &ErrNodeNotFound{ID: id}
	}
	return vec, nil
}

func (h *HNSW) recoverEntryPoint(g *graph) {
	// Double check
	epID := g.entryPointAtomic.Load()
	if !h.getNode(g, model.RowID(epID)).IsZero() {
		return
	}

	// Scan for valid node
	nodes := g.nodes.Load()
	if nodes == nil {
		g.countAtomic.Store(0)
		return
	}

	for i, segment := range *nodes {
		if segment == nil {
			continue
		}
		for j := 0; j < nodeSegmentSize; j++ {
			val := segment[j].Load()
			node := Node{ref: nodeRef(val)}
			if g.checkAndSetEntryPoint(node, i, j) {
				return
			}
		}
	}

	// If no nodes found, reset count
	g.countAtomic.Store(0)
}

// Dimension returns the dimensionality of the vectors in the index.
func (h *HNSW) Dimension() int {
	return int(h.dimensionAtomic.Load())
}

// Metric returns the equivalent public distance metric for this index.
func (h *HNSW) Metric() distance.Metric {
	return h.opts.DistanceType
}

func (g *graph) checkAndSetEntryPoint(node Node, i, j int) bool {
	if node.IsZero() {
		return false
	}
	// i and j are segment/offset indices, always positive and fit in uint32
	id := uint32(i)*nodeSegmentSize + uint32(j)

	if !g.tombstones.Test(id) {
		g.entryPointAtomic.Store(id)
		g.maxLevelAtomic.Store(int32(node.Level(g.arena)))
		return true
	}
	return false
}

func newDistanceFunc(metric distance.Metric) (distance.Func, error) {
	switch metric {
	case distance.MetricL2:
		return distance.SquaredL2, nil
	case distance.MetricCosine:
		// For normalized vectors, Cosine Distance = 1 - Dot Product.
		// We use 0.5 * SquaredL2 which is monotonic with Cosine Distance for unit vectors.
		return func(a, b []float32) float32 {
			return 0.5 * distance.SquaredL2(a, b)
		}, nil
	case distance.MetricDot:
		// Convert dot product similarity (higher is better) into a distance (lower is better).
		return func(a, b []float32) float32 {
			return -distance.Dot(a, b)
		}, nil
	default:
		return nil, fmt.Errorf("unsupported metric: %v", metric)
	}
}

// searchBitmap performs a brute-force search over the IDs in the bitmap.
// This is used for highly selective filters where graph traversal is inefficient.
func (h *HNSW) searchBitmap(s *searcher.Searcher, k int, bm segment.Bitmap, distFunc DistFunc) error {
	s.Candidates.Reset()

	g := h.currentGraph.Load()
	if g == nil {
		return fmt.Errorf("hnsw graph is nil")
	}

	bm.ForEach(func(idU32 uint32) bool {
		// Check tombstones (must check if deleted)
		if g.tombstones.Test(idU32) {
			return true
		}

		id := model.RowID(idU32)
		dist := distFunc(id)

		// Use TryPushBounded for O(log k) bounded push
		s.Candidates.TryPushBounded(searcher.PriorityQueueItem{Node: id, Distance: dist}, k)
		return true
	})

	return nil
}
