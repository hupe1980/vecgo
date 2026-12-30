package cache

import (
	"container/list"
	"context"
	"io"
	"os"
	"sync"
	"sync/atomic"

	"github.com/hupe1980/vecgo/internal/hash"
	"golang.org/x/sync/semaphore"
)

// DiskCacheConfig holds configuration for the disk cache.
type DiskCacheConfig struct {
	// RootDir is the directory where cache files are stored.
	RootDir string
	// MaxSizeBytes is the maximum size of the cache in bytes.
	MaxSizeBytes int64
	// MaxConcurrentWrites limits background disk writes to prevent unbounded goroutines.
	// Defaults to 16 if <= 0.
	MaxConcurrentWrites int64
}

// DiskBlockCache implements BlockCache backed by the local filesystem.
// It maintains an in-memory LRU index of the files on disk.
type DiskBlockCache struct {
	mu                   sync.Mutex
	rootDir              string
	maxSize, currentSize int64
	items                map[CacheKey]*list.Element
	lru                  list.List
	pending              map[CacheKey]*diskBlock
	writeSem             *semaphore.Weighted
	wg                   sync.WaitGroup
	closed               bool
	hits, misses         atomic.Int64
}

type diskBlock struct {
	key  CacheKey
	path string
	size int64
	crc  uint32
}

// Trust the length recorded at admission, never an allocation size from disk.
func (b diskBlock) read() ([]byte, bool) {
	f, err := os.Open(b.path)
	if err != nil {
		return nil, false
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() != b.size {
		return nil, false
	}
	data := make([]byte, b.size)
	if _, err := io.ReadFull(f, data); err != nil || hash.CRC32C(data) != b.crc {
		return nil, false
	}
	return data, true
}

// NewDiskBlockCache creates a new disk-backed block cache.
// The engine owns a disposable directory and removes it after Close.
// An earlier handle’s scratch files never participate in a new index.
func NewDiskBlockCache(config DiskCacheConfig) (*DiskBlockCache, error) {
	if err := os.MkdirAll(config.RootDir, 0755); err != nil {
		return nil, err
	}

	maxWrites := config.MaxConcurrentWrites
	if maxWrites <= 0 {
		maxWrites = 16
	}

	c := &DiskBlockCache{
		rootDir:  config.RootDir,
		maxSize:  config.MaxSizeBytes,
		items:    make(map[CacheKey]*list.Element),
		pending:  make(map[CacheKey]*diskBlock),
		writeSem: semaphore.NewWeighted(maxWrites),
	}

	return c, nil
}

func (c *DiskBlockCache) Contains(key CacheKey) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.items[key] != nil
}

func (c *DiskBlockCache) Get(_ context.Context, key CacheKey) ([]byte, bool) {
	c.mu.Lock()
	el := c.items[key]
	if el == nil {
		c.mu.Unlock()
		c.misses.Add(1)
		return nil, false
	}
	c.lru.MoveToFront(el)
	block := el.Value.(diskBlock)
	c.mu.Unlock()

	// Eviction can race with the read. Require the same entry even if a
	// later temporary file happens to reuse the removed file's name.
	data, valid := block.read()
	c.mu.Lock()
	current := c.items[key] == el
	if current && !valid {
		c.remove(el)
	}
	c.mu.Unlock()
	if !current || !valid {
		if current {
			_ = os.Remove(block.path)
		}
		c.misses.Add(1)
		return nil, false
	}
	c.hits.Add(1)
	return data, true
}

func (c *DiskBlockCache) Set(_ context.Context, key CacheKey, b []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || len(b) == 0 || int64(len(b)) > c.maxSize || c.pending[key] != nil {
		return
	}
	if el := c.items[key]; el != nil {
		c.lru.MoveToFront(el)
		return
	}
	if !c.writeSem.TryAcquire(1) {
		return
	}
	w := &diskBlock{key: key, size: int64(len(b))}
	c.pending[key] = w
	c.wg.Go(func() {
		defer c.writeSem.Release(1)
		w.crc = hash.CRC32C(b)
		path, err := writeBlock(c.rootDir, b)
		c.mu.Lock()
		// Invalidation can retire a pending write and allow a new one.
		if c.pending[key] != w {
			c.mu.Unlock()
			if err == nil {
				_ = os.Remove(path)
			}
			return
		}
		delete(c.pending, key)
		if err != nil {
			c.mu.Unlock()
			return
		}
		var retired []string
		w.path = path
		for c.currentSize > c.maxSize-w.size {
			retired = append(retired, c.remove(c.lru.Back()))
		}
		c.items[key] = c.lru.PushFront(*w)
		c.currentSize += w.size
		c.mu.Unlock()
		removeFiles(retired)
	})
}

// The in-memory index publishes a file only after the write and close succeed.
func writeBlock(dir string, data []byte) (string, error) {
	f, err := os.CreateTemp(dir, "block-*")
	if err != nil {
		return "", err
	}
	_, err = f.Write(data)
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		_ = os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

// Retire the entry under the lock and unlink its private file after unlocking.
func (c *DiskBlockCache) remove(el *list.Element) string {
	block := c.lru.Remove(el).(diskBlock)
	delete(c.items, block.key)
	c.currentSize -= block.size
	return block.path
}

func removeFiles(paths []string) {
	for _, path := range paths {
		_ = os.Remove(path)
	}
}

func (c *DiskBlockCache) Invalidate(predicate func(CacheKey) bool) {
	var retired []string
	c.mu.Lock()
	for key := range c.pending {
		if predicate(key) {
			delete(c.pending, key)
		}
	}
	for key, el := range c.items {
		if predicate(key) {
			retired = append(retired, c.remove(el))
		}
	}
	c.mu.Unlock()
	removeFiles(retired)
}

// Close waits for all background writes to complete.
func (c *DiskBlockCache) Close() error {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()
	c.wg.Wait()
	return nil
}

func (c *DiskBlockCache) Stats() (hits, misses int64) {
	return c.hits.Load(), c.misses.Load()
}
