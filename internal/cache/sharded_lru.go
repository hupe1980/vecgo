package cache

import (
	"context"
	"hash/maphash"

	"github.com/hupe1980/vecgo/internal/resource"
)

// ShardedLRUBlockCache divides a byte budget across independent LRU lists.
type ShardedLRUBlockCache struct {
	seed   maphash.Seed
	shards []*LRUBlockCache
}

// Keep room for several blocks per shard, even when remote blocks are
// large. Otherwise two hot blocks mapping to a shard evict each other.
func NewShardedLRUBlockCache(capacity, blockSize int64, rc *resource.Controller) *ShardedLRUBlockCache {
	n := min(int64(64), max(int64(1), capacity/max(1, blockSize)/8))
	s := &ShardedLRUBlockCache{seed: maphash.MakeSeed(), shards: make([]*LRUBlockCache, n)}
	for i := range s.shards {
		s.shards[i] = NewLRUBlockCache(capacity/n, rc)
	}
	return s
}

func (s *ShardedLRUBlockCache) shard(key CacheKey) *LRUBlockCache {
	// Generic blobs share zero segment and manifest IDs. The path is part
	// of the identity even for the first block of every object.
	return s.shards[maphash.Comparable(s.seed, key)%uint64(len(s.shards))]
}

func (s *ShardedLRUBlockCache) Get(ctx context.Context, key CacheKey) ([]byte, bool) {
	return s.shard(key).Get(ctx, key)
}
func (s *ShardedLRUBlockCache) Set(ctx context.Context, key CacheKey, b []byte) {
	s.shard(key).Set(ctx, key, b)
}

func (s *ShardedLRUBlockCache) Invalidate(predicate func(CacheKey) bool) {
	for _, shard := range s.shards {
		shard.Invalidate(predicate)
	}
}

func (s *ShardedLRUBlockCache) Close() error {
	for _, shard := range s.shards {
		if err := shard.Close(); err != nil {
			return err
		}
	}
	return nil
}
func (s *ShardedLRUBlockCache) Stats() (hits, misses int64) {
	for _, shard := range s.shards {
		h, m := shard.Stats()
		hits += h
		misses += m
	}
	return hits, misses
}
func (s *ShardedLRUBlockCache) Size() int64 {
	var total int64
	for _, shard := range s.shards {
		total += shard.Size()
	}
	return total
}
