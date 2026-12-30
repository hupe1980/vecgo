package blobstore

import (
	"context"
	"errors"
	"io"
	"slices"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/hupe1980/vecgo/internal/streamio"
)

// CachingStore wraps a BlobStore and adds block-level caching.
type CachingStore struct {
	inner     BlobStore
	cache     cache.BlockCache
	blockSize int64
}

// NewCachingStore creates a new CachingStore.
// A nonpositive blockSize selects 4 KiB.
func NewCachingStore(inner BlobStore, cache cache.BlockCache, blockSize int64) *CachingStore {
	if blockSize <= 0 {
		blockSize = 4096
	}
	return &CachingStore{
		inner:     inner,
		cache:     cache,
		blockSize: blockSize,
	}
}

func controlObject(name string) bool {
	return name == "CURRENT" || strings.HasPrefix(name, "MANIFEST-")
}

func (s *CachingStore) Open(ctx context.Context, name string) (Blob, error) {
	b, err := s.inner.Open(ctx, name)
	if err != nil {
		return nil, err
	}
	// Publication metadata must reflect storage even on a warm handle.
	if controlObject(name) {
		return b, nil
	}
	return &CachingBlob{
		inner:     b,
		cache:     s.cache,
		name:      name,
		handle:    nextHandle.Add(1),
		blockSize: s.blockSize,
	}, nil
}

func (s *CachingStore) Create(ctx context.Context, name string) (WritableBlob, error) {
	w, err := s.inner.Create(ctx, name)
	if err != nil || controlObject(name) {
		return w, err
	}
	return &invalidatingWriter{WritableBlob: w, store: s, name: name}, nil
}

type invalidatingWriter struct {
	WritableBlob
	store *CachingStore
	name  string
}

func (w *invalidatingWriter) Close() error {
	err := w.WritableBlob.Close()
	w.store.invalidate(w.name)
	return err
}

func (s *CachingStore) invalidate(name string) {
	if controlObject(name) {
		return
	}
	s.cache.Invalidate(func(key cache.CacheKey) bool { return key.Path == name })
}

func (s *CachingStore) Put(ctx context.Context, name string, data []byte) error {
	defer s.invalidate(name)
	return s.inner.Put(ctx, name, data)
}

func (s *CachingStore) Delete(ctx context.Context, name string) error {
	defer s.invalidate(name)
	return s.inner.Delete(ctx, name)
}

func (s *CachingStore) List(ctx context.Context, prefix string) ([]string, error) {
	return s.inner.List(ctx, prefix)
}

// Cache directories and their indices are process-local. A new handle
// never trusts bytes fetched through an earlier open of the same name.
var nextHandle atomic.Uint64

// CachingBlob wraps a Blob and uses the block cache for reads.
type CachingBlob struct {
	fills     atomic.Uint64
	handle    uint64
	mu        sync.Mutex
	pending   map[uint64]*blockRead
	inner     Blob
	cache     cache.BlockCache
	name      string
	blockSize int64
}

func (b *CachingBlob) Close() error {
	return b.inner.Close()
}

func (b *CachingBlob) Size() int64 {
	return b.inner.Size()
}

func (b *CachingBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	length, err := rangeLength(ctx, b.Size(), off, int64(len(p)))
	if err != nil || length == 0 {
		return 0, err
	}
	short := length < int64(len(p))
	p = p[:length]
	// Copy each block before moving on. A cache miss or eviction during a
	// large read must not force a second fetch for the same range.
	size := b.Size()
	total := 0
	for total < len(p) {
		if err := ctx.Err(); err != nil {
			return total, err
		}
		pos := off + int64(total)
		key := cache.CacheKey{Handle: b.handle, Path: b.name, Offset: uint64(pos / b.blockSize)}
		start := pos % b.blockSize
		blockLen := min(b.blockSize, size-(pos-start))
		observed := b.fills.Load()
		if data, ok := b.cache.Get(ctx, key); ok && int64(len(data)) == blockLen {
			if err := ctx.Err(); err != nil {
				return total, err
			}
			total += copy(p[total:], data[start:])
			continue
		}
		// Coalesce consecutive complete blocks directly into the caller's
		// buffer. Cache independent copies so a small hit cannot pin the run.
		if start == 0 && int64(len(p)-total) >= b.blockSize {
			run := b.blockSize
			next := key
			for int64(len(p)-total)-run >= b.blockSize {
				next.Offset++
				if err := ctx.Err(); err != nil {
					return total, err
				}
				if b.cache.Contains(next) {
					break
				}
				run += b.blockSize
			}
			dst := p[total : total+int(run)]
			if n, err := b.readFull(ctx, dst, pos); err != nil {
				return total + n, err
			}
			for len(dst) > 0 {
				b.cache.Set(ctx, key, slices.Clone(dst[:b.blockSize]))
				dst = dst[b.blockSize:]
				key.Offset++
			}
			total += int(run)
			continue
		}
		data, err := b.loadBlock(ctx, key, blockLen, pos-start, observed)
		if err != nil {
			return total, err
		}
		if err := ctx.Err(); err != nil {
			return total, err
		}
		total += copy(p[total:], data[start:])
	}
	if short {
		return total, io.EOF
	}
	return total, nil
}

type blockRead struct {
	done  chan struct{}
	data  []byte
	err   error
	retry bool
}

// Partial reads share a cold block. The initiating reader performs the I/O
// synchronously so a detached worker cannot outlive the backing blob.
func (b *CachingBlob) loadBlock(ctx context.Context, key cache.CacheKey, size, off int64, observed uint64) ([]byte, error) {
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		b.mu.Lock()
		if read := b.pending[key.Offset]; read != nil {
			b.mu.Unlock()
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-read.done:
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if read.retry {
				continue
			}
			return read.data, read.err
		}
		if b.pending == nil {
			b.pending = make(map[uint64]*blockRead)
		}
		read := &blockRead{done: make(chan struct{})}
		b.pending[key.Offset] = read
		b.mu.Unlock()

		// A racing fill can finish between the first miss and election.
		// Recheck only in that case, so a cold read counts one miss.
		if b.fills.Load() != observed {
			if data, ok := b.cache.Get(ctx, key); ok && int64(len(data)) == size {
				read.data = data
			}
		}
		if read.data == nil {
			read.data = make([]byte, size)
			if _, read.err = b.readFull(ctx, read.data, off); read.err == nil {
				b.cache.Set(ctx, key, read.data)
				b.fills.Add(1)
			}
		}
		// An independent transport timeout is terminal for this attempt.
		read.retry = ctx.Err() != nil && errors.Is(read.err, ctx.Err())
		b.mu.Lock()
		delete(b.pending, key.Offset)
		close(read.done)
		b.mu.Unlock()
		return read.data, read.err
	}
}

func (b *CachingBlob) readFull(ctx context.Context, p []byte, off int64) (int, error) {
	n, err := b.inner.ReadAt(ctx, p, off)
	if err = streamio.Check(n, len(p), err); err != nil {
		return n, err
	}
	return n, ctx.Err()
}

// ReadRange forwards a one-pass stream without expanding it to cache blocks.
// ReadAt uses the cache for repeated random access.
func (b *CachingBlob) ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error) {
	n, err := rangeLength(ctx, b.Size(), off, length)
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return readBytesRange(ctx, nil, 0, 0)
	}
	return b.inner.ReadRange(ctx, off, n)
}
