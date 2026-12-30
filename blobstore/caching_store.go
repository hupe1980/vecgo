package blobstore

import (
	"context"
	"errors"
	"io"
	"slices"
	"strings"

	"github.com/hupe1980/vecgo/internal/cache"
)

// CachingStore wraps a BlobStore and adds block-level caching.
type CachingStore struct {
	inner     BlobStore
	cache     cache.BlockCache
	blockSize int64
}

// NewCachingStore creates a new CachingStore.
// blockSize defaults to 4KB if <= 0.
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

func (s *CachingStore) Open(ctx context.Context, name string) (Blob, error) {
	b, err := s.inner.Open(ctx, name)
	if err != nil {
		return nil, err
	}
	// Publication metadata must reflect storage even on a warm handle.
	if name == "CURRENT" || strings.HasPrefix(name, "MANIFEST-") {
		return b, nil
	}
	return &CachingBlob{
		inner:     b,
		cache:     s.cache,
		name:      name,
		blockSize: s.blockSize,
	}, nil
}

func (s *CachingStore) Create(ctx context.Context, name string) (WritableBlob, error) {
	w, err := s.inner.Create(ctx, name)
	if err != nil {
		return nil, err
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
	s.cache.Invalidate(func(key cache.CacheKey) bool { return key.Kind == cache.CacheKindBlob && key.Path == name })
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

// CachingBlob wraps a Blob and uses the block cache for reads.
type CachingBlob struct {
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
		key := cache.CacheKey{Kind: cache.CacheKindBlob, Path: b.name, Offset: uint64(pos / b.blockSize)}
		start := pos % b.blockSize
		blockLen := min(b.blockSize, size-(pos-start))
		if data, ok := b.cache.Get(ctx, key); ok && int64(len(data)) == blockLen {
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
				if _, ok := b.cache.Get(ctx, next); ok {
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
		data := make([]byte, blockLen)
		if _, err := b.readFull(ctx, data, pos-start); err != nil {
			return total, err
		}
		b.cache.Set(ctx, key, data)
		total += copy(p[total:], data[start:])
	}
	if short {
		return total, io.EOF
	}
	return total, nil
}

func (b *CachingBlob) readFull(ctx context.Context, p []byte, off int64) (int, error) {
	n, err := b.inner.ReadAt(ctx, p, off)
	if err != nil && !errors.Is(err, io.EOF) {
		return n, err
	}
	if n != len(p) {
		return n, io.ErrUnexpectedEOF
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
