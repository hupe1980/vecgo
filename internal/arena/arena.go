package arena

import (
	"errors"
	"fmt"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/hupe1980/vecgo/internal/conv"
	"github.com/hupe1980/vecgo/internal/mmap"
)

// ArenaState represents the lifecycle state of an arena.
type ArenaState int32

const (
	// Building means the arena accepts allocations and writes.
	Building ArenaState = iota
	// Frozen means the arena is read-only. No more allocations or writes.
	// This is the state during query phase for maximum performance.
	Frozen
)

// MemoryAcquirer reserves mapped bytes without blocking.
type MemoryAcquirer interface {
	AcquireMemory(amount int64) error
	ReleaseMemory(amount int64)
}

var (
	// ErrMaxChunksExceeded is returned when the arena exceeds the maximum number of chunks.
	ErrMaxChunksExceeded = errors.New("arena: max chunks exceeded")
	// ErrAllocationFailed is returned when an allocation fails.
	ErrAllocationFailed = errors.New("arena: allocation failed")
)

const (
	// DefaultChunkSize is the mapping size for an unconfigured arena.
	DefaultChunkSize = 4 * 1024 * 1024
	// DefaultAlignment is the default memory alignment (8 bytes).
	DefaultAlignment = 8
	// MaxChunks limits the number of chunks to prevent excessive memory usage.
	// Limit to 256GB addressable space with 4MB chunks.
	MaxChunks = 65536
)

// Stats separates mapped bytes, requests and alignment padding.
type Stats struct {
	ChunksAllocated uint64 // Historical: total chunks ever created
	BytesReserved   uint64 // Current: total memory reserved (replaces BytesAllocated)
	BytesUsed       uint64 // Current: actual bytes used
	BytesWasted     uint64 // Current: alignment padding
	ActiveChunks    uint64 // Current: active chunk count
	TotalAllocs     uint64 // Historical: total allocations
}

type atomicStats struct {
	ChunksAllocated atomic.Uint64
	BytesReserved   atomic.Uint64
	BytesUsed       atomic.Uint64
	BytesWasted     atomic.Uint64
	ActiveChunks    atomic.Uint64
	TotalAllocs     atomic.Uint64
}

type chunk struct {
	data    []byte
	mapping *mmap.Mapping // Holds the off-heap mapping (if applicable)
	offset  atomic.Int64  // MUST be atomic - accessed concurrently without locks
	index   uint32        // Index of this chunk in the arena
}

// Arena allocates append-only chunks. An offset stays valid until Free.
type Arena struct {
	chunkSize int
	chunkBits int    // Power of 2 exponent for chunk size
	chunkMask uint64 // Mask for offset within chunk
	alignment int
	chunks    atomic.Pointer[[]*chunk] // Published prefixes are immutable.
	current   atomic.Pointer[chunk]
	mu        sync.Mutex
	stats     atomicStats
	refs      atomic.Int64 // Reference count for safety
	state     atomic.Int32 // ArenaState: Building or Frozen
	acquirer  MemoryAcquirer
}

// Option is a configuration option for Arena.
type Option func(*Arena)

// WithMemoryAcquirer sets the memory acquirer for the arena.
func WithMemoryAcquirer(acquirer MemoryAcquirer) Option {
	return func(a *Arena) {
		a.acquirer = acquirer
	}
}

// New creates a new Arena with the given chunk size.
func New(chunkSize int, opts ...Option) (*Arena, error) {
	if chunkSize <= 0 {
		chunkSize = DefaultChunkSize
	}

	chunkSize = max(chunkSize, DefaultAlignment)
	chunkBits := bits.Len(uint(chunkSize - 1))
	// Leave space for the chunk index and keep the rounded size in int.
	if chunkBits >= bits.UintSize-1 || chunkBits+bits.Len(MaxChunks-1) >= 64 {
		return nil, fmt.Errorf("arena: chunk size %d exceeds offset capacity", chunkSize)
	}
	chunkSize = 1 << chunkBits
	chunkMask, err := conv.IntToUint64(chunkSize - 1)
	if err != nil {
		return nil, err
	}

	a := &Arena{
		chunkSize: chunkSize,
		chunkBits: chunkBits,
		chunkMask: chunkMask,
		alignment: DefaultAlignment,
	}

	for _, opt := range opts {
		opt(a)
	}

	// Arena starts in Building state
	a.state.Store(int32(Building))

	if err := a.allocateChunk(); err != nil {
		return nil, err
	}
	// Reserve offset 0 as null
	if _, _, err := a.Alloc(1); err != nil {
		return nil, err
	}
	return a, nil
}

// IncRef increments the reference count.
// Call this when starting a long-running operation that uses the arena.
func (a *Arena) IncRef() {
	a.refs.Add(1)
}

// DecRef decrements the reference count.
// Call this when finished with the arena.
func (a *Arena) DecRef() {
	a.refs.Add(-1)
}

// State returns the current state of the arena.
func (a *Arena) State() ArenaState {
	return ArenaState(a.state.Load())
}

// Freeze prevents new allocations.
func (a *Arena) Freeze() {
	a.state.Store(int32(Frozen))
}

// IsFrozen returns true if the arena is in read-only state.
func (a *Arena) IsFrozen() bool {
	return ArenaState(a.state.Load()) == Frozen
}

func (a *Arena) allocateChunk() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.allocateChunkLocked()
}

func (a *Arena) allocateChunkLocked() error {
	var chunks []*chunk
	if dir := a.chunks.Load(); dir != nil {
		chunks = *dir
	}
	if len(chunks) >= MaxChunks {
		return ErrMaxChunksExceeded
	}

	// Acquire memory if acquirer is set (non-blocking, fail-fast)
	if a.acquirer != nil {
		chunkSize64 := int64(a.chunkSize)
		if err := a.acquirer.AcquireMemory(chunkSize64); err != nil {
			return err
		}
	}

	mapping, err := mmap.MapAnon(a.chunkSize)
	if err != nil {
		if a.acquirer != nil {
			a.acquirer.ReleaseMemory(int64(a.chunkSize))
		}
		return fmt.Errorf("failed to allocate arena chunk (%d bytes): %w (hint: ensure HNSW.Close() is called to release memory)", a.chunkSize, err)
	}

	newChunk := &chunk{
		data:    mapping.Bytes(),
		mapping: mapping,
		index:   uint32(len(chunks)),
	}

	// Make Get work before any allocator can return an offset in this chunk.
	chunks = append(chunks, newChunk)
	a.chunks.Store(&chunks)
	a.stats.ChunksAllocated.Add(1)
	a.stats.BytesReserved.Add(uint64(a.chunkSize))
	a.stats.ActiveChunks.Add(1)

	a.current.Store(newChunk)
	return nil
}

// Alloc allocates memory and returns the global offset and the byte slice.
// The global offset can be used with Get() to retrieve the pointer later.
//
// Returns error if the arena is frozen (read-only state).
func (a *Arena) Alloc(size int) (uint64, []byte, error) {
	if size <= 0 {
		return 0, nil, nil
	}

	if size > a.chunkSize {
		return 0, nil, ErrAllocationFailed
	}
	if ArenaState(a.state.Load()) == Frozen {
		return 0, nil, errors.New("arena is frozen (read-only)")
	}

	mask := a.alignment - 1
	alignedSize := (size + mask) & ^mask

	for {
		curr := a.current.Load()
		if curr == nil {
			return 0, nil, errors.New("arena is closed")
		}

		offset, data, ok := a.tryAllocInChunk(curr, size, alignedSize)
		if ok {
			return offset, data, nil
		}

		// Current chunk is full. Try to allocate a new one.
		if a.current.Load() != curr {
			continue
		}

		a.mu.Lock()
		if a.current.Load() != curr {
			a.mu.Unlock()
			continue
		}

		if err := a.allocateChunkLocked(); err != nil {
			a.mu.Unlock()
			return 0, nil, err
		}
		a.mu.Unlock()
	}
}

// tryAllocInChunk is the fast path for allocation.
func (a *Arena) tryAllocInChunk(curr *chunk, size, alignedSize int) (uint64, []byte, bool) {
	var oldOffset, newOffset int64
	for {
		oldOffset = curr.offset.Load()
		newOffset = oldOffset + int64(alignedSize)
		if newOffset > int64(len(curr.data)) {
			return 0, nil, false
		}
		// A competing allocation may have left room in this chunk.
		if curr.offset.CompareAndSwap(oldOffset, newOffset) {
			break
		}
	}
	// Update stats (atomic, lock-free)
	a.stats.BytesUsed.Add(uint64(size))
	a.stats.BytesWasted.Add(uint64(alignedSize - size))
	a.stats.TotalAllocs.Add(1)

	// Calculate global offset
	globalOffset := (uint64(curr.index) << a.chunkBits) | uint64(oldOffset)
	data := curr.data[oldOffset:newOffset:newOffset]

	return globalOffset, data, true
}

// Get resolves an allocated offset while the arena is live.
func (a *Arena) Get(offset uint64) unsafe.Pointer {
	chunkIdx := offset >> a.chunkBits
	chunkOffset := offset & a.chunkMask

	dir := a.chunks.Load()
	if dir == nil || chunkIdx >= uint64(len(*dir)) {
		return nil
	}
	c := (*dir)[chunkIdx]
	return unsafe.Add(unsafe.Pointer(&c.data[0]), chunkOffset)
}

// AllocPointer allocates memory for a struct of the given size.
// The returned pointer is aligned to DefaultAlignment (8 bytes).
func (a *Arena) AllocPointer(size int) (unsafe.Pointer, error) {
	if size <= 0 {
		return nil, nil
	}
	_, bytes, err := a.Alloc(size)
	if err != nil {
		return nil, err
	}
	return unsafe.Pointer(&bytes[0]), nil
}

// AllocBytes allocates a byte slice of the given size.
func (a *Arena) AllocBytes(size int) ([]byte, error) {
	_, bytes, err := a.Alloc(size)
	return bytes, err
}

// AllocUint32Slice allocates a uint32 slice of the given capacity.
func (a *Arena) AllocUint32Slice(capacity int) ([]uint32, error) {
	if capacity <= 0 {
		return nil, nil
	}

	if capacity > a.chunkSize/4 {
		return nil, ErrAllocationFailed
	}
	size := capacity * int(unsafe.Sizeof(uint32(0)))
	_, bytes, err := a.Alloc(size)
	if err != nil {
		return nil, err
	}

	return unsafe.Slice((*uint32)(unsafe.Pointer(&bytes[0])), capacity)[:0:capacity], nil
}

// AllocFloat32Slice allocates a float32 slice of the given capacity.
func (a *Arena) AllocFloat32Slice(capacity int) ([]float32, error) {
	if capacity <= 0 {
		return nil, nil
	}

	if capacity > a.chunkSize/4 {
		return nil, ErrAllocationFailed
	}
	size := capacity * int(unsafe.Sizeof(float32(0)))
	_, bytes, err := a.Alloc(size)
	if err != nil {
		return nil, err
	}

	return unsafe.Slice((*float32)(unsafe.Pointer(&bytes[0])), capacity)[:0:capacity], nil
}

// Stats returns the current arena statistics.
func (a *Arena) Stats() Stats {
	return Stats{
		ChunksAllocated: a.stats.ChunksAllocated.Load(),
		BytesReserved:   a.stats.BytesReserved.Load(),
		BytesUsed:       a.stats.BytesUsed.Load(),
		BytesWasted:     a.stats.BytesWasted.Load(),
		ActiveChunks:    a.stats.ActiveChunks.Load(),
		TotalAllocs:     a.stats.TotalAllocs.Load(),
	}
}

// Free unmaps every chunk. Stop allocating and reading before calling it.
func (a *Arena) Free() {
	// Wait for references to drop
	for a.refs.Load() > 0 {
		runtime.Gosched()
	}

	a.mu.Lock()
	defer a.mu.Unlock()

	// Release memory if acquirer is set
	if a.acquirer != nil {
		bytesReserved := a.stats.BytesReserved.Load()
		if bytesReserved > 0 {
			bytesReserved64 := int64(bytesReserved)
			a.acquirer.ReleaseMemory(bytesReserved64)
		}
	}

	// Mark arena as freed
	a.state.Store(int32(Frozen))

	if dir := a.chunks.Swap(nil); dir != nil {
		for _, c := range *dir {
			_ = c.mapping.Close()
		}
	}
	a.current.Store(nil)

	// Update stats to reflect freed state
	a.stats.ActiveChunks.Store(0)
	a.stats.BytesReserved.Store(0)
	a.stats.BytesUsed.Store(0)
	a.stats.BytesWasted.Store(0)
}

// Usage returns the memory usage percentage.
func (a *Arena) Usage() float64 {
	stats := a.Stats()
	if stats.BytesReserved == 0 {
		return 0
	}
	return float64(stats.BytesUsed) / float64(stats.BytesReserved) * 100
}

func (a *Arena) String() string {
	stats := a.Stats()
	return fmt.Sprintf(
		"Arena{chunks: %d, reserved: %.2f MB, used: %.2f MB, wasted: %.2f KB, usage: %.1f%%, allocs: %d}",
		stats.ActiveChunks,
		float64(stats.BytesReserved)/(1024*1024),
		float64(stats.BytesUsed)/(1024*1024),
		float64(stats.BytesWasted)/1024,
		a.Usage(),
		stats.TotalAllocs,
	)
}
