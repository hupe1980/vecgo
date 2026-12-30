package cache

import "context"

// CacheKey belongs to one open blob. Path supports invalidation on storage
// changes. Handle keeps late fills isolated even if a name is reused.
type CacheKey struct {
	Handle uint64
	Offset uint64
	Path   string
}

// BlockCache is a byte-oriented cache for immutable blocks.
// Returned slices must be treated as read-only.
// Note: ctx is reserved for future cancellation support (e.g., disk/network caches).
type BlockCache interface {
	// Contains is a hint for read coalescing. It performs no I/O or promotion.
	Contains(key CacheKey) bool
	// Get returns a cached block. ok=false if missing.
	Get(ctx context.Context, key CacheKey) (b []byte, ok bool)
	// Set caches a block. Implementations may copy or retain; caller must treat b as immutable.
	Set(ctx context.Context, key CacheKey, b []byte)
	// Invalidate removes entries matching the predicate.
	Invalidate(predicate func(key CacheKey) bool)
	// Close releases any resources (e.g. background workers).
	Close() error
	// Stats returns cache statistics.
	Stats() (hits, misses int64)
}
