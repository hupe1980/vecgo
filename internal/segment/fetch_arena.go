package segment

import (
	"slices"
	"sync"

	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// DefaultFetchArenaCap is the default capacity for FetchArena slices.
// Sized for typical batch sizes (64-128 rows).
const DefaultFetchArenaCap = 128

// FetchArena provides pre-allocated scratch space for Fetch operations.
// Vectors, metadata maps and slice headers can be reused across queries.
//
// FetchArena is NOT thread-safe. It should be owned by a single goroutine
// (typically acquired from pool per query) and Reset() between uses.
type FetchArena struct {
	// Slice headers for RecordBatch
	IDs       []model.ID
	Vectors   [][]float32
	Metadatas []metadata.Document
	Payloads  [][]byte

	// Backing arrays to avoid per-row allocations
	VectorsBacking []float32 // Flat array: row i's vector is VectorsBacking[i*dim:(i+1)*dim]

	// Pooled metadata documents for reuse
	metadataPool []metadata.Metadata

	// Pooled batch to avoid allocation in BuildRecordBatch
	batch SimpleRecordBatch

	// Scratch vector width for this batch
	dim int

	// Number of metadata maps to clear on reset
	batchSize int
}

// NewFetchArena creates a FetchArena with default capacity.
func NewFetchArena() *FetchArena {
	return NewFetchArenaWithCapacity(DefaultFetchArenaCap, 0)
}

// NewFetchArenaWithCapacity creates a FetchArena with the specified capacity.
// dim can be 0 if unknown; it will be set on first use.
func NewFetchArenaWithCapacity(capacity, dim int) *FetchArena {
	a := &FetchArena{
		IDs:          make([]model.ID, 0, capacity),
		Vectors:      make([][]float32, 0, capacity),
		Metadatas:    make([]metadata.Document, 0, capacity),
		Payloads:     make([][]byte, 0, capacity),
		metadataPool: make([]metadata.Metadata, capacity),
		dim:          dim,
	}

	// Pre-allocate backing arrays if dimension is known
	if dim > 0 {
		a.VectorsBacking = make([]float32, 0, capacity*dim)
	}

	return a
}

// Reset prepares the arena for a new batch of the given size.
// Returning an arena to the pool drops oversized scratch buffers.
func (a *FetchArena) Reset(batchSize int) {
	previous := a.batchSize
	a.batchSize = batchSize
	a.batch = SimpleRecordBatch{}

	// Absent columns must never inherit values from the previous request.
	clear(a.Metadatas)
	clear(a.Payloads)
	clear(a.Vectors)
	a.IDs = a.IDs[:0]
	a.Vectors = a.Vectors[:0]
	a.Metadatas = a.Metadatas[:0]
	a.Payloads = a.Payloads[:0]
	a.VectorsBacking = a.VectorsBacking[:0]

	// Release references even when the next batch requests fewer rows.
	for i := 0; i < len(a.metadataPool) && i < previous; i++ {
		if len(a.metadataPool[i]) > 256 {
			a.metadataPool[i] = nil
		} else {
			clear(a.metadataPool[i])
		}
	}
	if batchSize == 0 {
		// A single large export should not permanently size the pool.
		if cap(a.VectorsBacking) > 1<<20 {
			a.VectorsBacking = nil
		}
	}
}

// SelectedColumns treats nil as all fields and an empty selection as IDs only.
func SelectedColumns(cols []string) (vectors, metadata, payloads bool) {
	if cols == nil {
		return true, true, true
	}
	return slices.Contains(cols, ColVector), slices.Contains(cols, ColMetadata), slices.Contains(cols, ColPayload)
}

// PrepareColumns makes room for the selected fields. A zero dimension lets
// segments lend their vectors while the caller holds the snapshot.
func (a *FetchArena) PrepareColumns(n, dim int, cols []string) (vectors, metadata, payloads bool) {
	vectors, metadata, payloads = SelectedColumns(cols)
	a.Prepare(n, dim, vectors)
	a.IDs = a.IDs[:n]
	if vectors {
		a.Vectors = a.Vectors[:n]
	}
	if metadata {
		a.Metadatas = a.Metadatas[:n]
	}
	if payloads {
		a.Payloads = a.Payloads[:n]
	}
	return vectors, metadata, payloads
}

// Prepare clears the previous result. A projection without vectors needs
// no batchSize * dimension scratch space.
func (a *FetchArena) Prepare(batchSize, dim int, vectors bool) {
	if !vectors {
		dim = 0
	}
	a.EnsureCapacity(batchSize, dim)
	a.Reset(batchSize)
	a.SetDimension(dim)
}

// EnsureCapacity grows the arena if needed to handle batchSize rows.
// Returns true if reallocation occurred.
func (a *FetchArena) EnsureCapacity(batchSize, dim int) bool {
	reallocated := false

	// Update dimension if not set
	if a.dim == 0 && dim > 0 {
		a.dim = dim
	}

	// Grow ID slice
	if cap(a.IDs) < batchSize {
		a.IDs = make([]model.ID, 0, batchSize)
		reallocated = true
	}

	// Grow Vectors slice headers
	if cap(a.Vectors) < batchSize {
		a.Vectors = make([][]float32, 0, batchSize)
		reallocated = true
	}

	// Grow VectorsBacking
	if dim > 0 && cap(a.VectorsBacking) < batchSize*dim {
		a.VectorsBacking = make([]float32, 0, batchSize*dim)
		reallocated = true
	}

	// Grow Metadatas slice
	if cap(a.Metadatas) < batchSize {
		a.Metadatas = make([]metadata.Document, 0, batchSize)
		reallocated = true
	}

	// Only materialize maps for rows whose metadata is actually requested.
	if len(a.metadataPool) < batchSize {
		a.metadataPool = append(a.metadataPool, make([]metadata.Metadata, batchSize-len(a.metadataPool))...)
		reallocated = true
	}

	// Grow Payloads slice
	if cap(a.Payloads) < batchSize {
		a.Payloads = make([][]byte, 0, batchSize)
		reallocated = true
	}

	return reallocated
}

// AcquireMetadata returns a pooled Metadata map for row i.
// The map is cleared but retains its capacity.
// Caller must NOT retain the returned map beyond the current batch.
func (a *FetchArena) AcquireMetadata(i int) *metadata.Metadata {
	if a.metadataPool[i] == nil {
		a.metadataPool[i] = make(metadata.Metadata, 4)
	}
	return &a.metadataPool[i]
}

// AllocVectorSlice returns a slice from VectorsBacking for row i.
// The slice points into the backing array (zero-copy within batch).
func (a *FetchArena) AllocVectorSlice(i int) []float32 {
	if a.dim == 0 {
		return nil
	}
	start := i * a.dim
	end := start + a.dim

	// Ensure backing has capacity
	if cap(a.VectorsBacking) < end {
		// Grow backing array
		newCap := end * 2
		newBacking := make([]float32, len(a.VectorsBacking), newCap)
		copy(newBacking, a.VectorsBacking)
		a.VectorsBacking = newBacking
	}

	// Extend length if needed
	if len(a.VectorsBacking) < end {
		a.VectorsBacking = a.VectorsBacking[:end]
	}

	return a.VectorsBacking[start:end]
}

// SetDimension sets the vector dimension (must be called before AllocVectorSlice).
func (a *FetchArena) SetDimension(dim int) {
	a.dim = dim
}

// BuildRecordBatch configures and returns the arena's pooled SimpleRecordBatch.
// The returned batch shares memory with the arena - it's only valid until Reset().
//
// Zero allocations: the batch struct itself is pooled within the arena.
func (a *FetchArena) BuildRecordBatch(fetchVectors, fetchMetadata, fetchPayloads bool) *SimpleRecordBatch {
	a.batch.IDs = a.IDs
	a.batch.Vectors = nil
	a.batch.Metadatas = nil
	a.batch.Payloads = nil

	if fetchVectors {
		a.batch.Vectors = a.Vectors
	}
	if fetchMetadata {
		a.batch.Metadatas = a.Metadatas
	}
	if fetchPayloads {
		a.batch.Payloads = a.Payloads
	}
	return &a.batch
}

// fetchArenaPool provides pooled FetchArenas.
var fetchArenaPool = sync.Pool{
	New: func() any {
		return NewFetchArena()
	},
}

// GetFetchArena returns a FetchArena from the pool.
func GetFetchArena() *FetchArena {
	return fetchArenaPool.Get().(*FetchArena)
}

// PutFetchArena returns a FetchArena to the pool.
func PutFetchArena(a *FetchArena) {
	a.Reset(0)
	if cap(a.IDs) <= 4096 {
		fetchArenaPool.Put(a)
	}
}
