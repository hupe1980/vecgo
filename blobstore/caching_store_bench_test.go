package blobstore

import (
	"context"
	"io"
	"testing"

	"github.com/hupe1980/vecgo/internal/cache"
)

type mockCountingStore struct {
	readCount int
}

func (m *mockCountingStore) Open(ctx context.Context, name string) (Blob, error) {
	return &mockCountingBlob{store: m, size: 1024 * 1024}, nil
}
func (m *mockCountingStore) Create(ctx context.Context, name string) (WritableBlob, error) {
	return nil, nil
}
func (m *mockCountingStore) Put(ctx context.Context, name string, data []byte) error { return nil }
func (m *mockCountingStore) Delete(ctx context.Context, name string) error           { return nil }
func (m *mockCountingStore) List(ctx context.Context, prefix string) ([]string, error) {
	return nil, nil
}

type mockCountingBlob struct {
	store *mockCountingStore
	size  int64
}

func (b *mockCountingBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	b.store.readCount++
	// Simulate reading zeros
	for i := range p {
		p[i] = 0
	}
	return len(p), nil
}
func (b *mockCountingBlob) ReadRange(ctx context.Context, off, len int64) (io.ReadCloser, error) {
	return nil, nil
}
func (b *mockCountingBlob) Size() int64  { return b.size }
func (b *mockCountingBlob) Close() error { return nil }

func TestCachingStore_Coalescing(t *testing.T) {
	inner := &mockCountingStore{}
	// 1KB blocks
	cachingStore := NewCachingStore(inner, cache.NewLRUBlockCache(1024*1024, nil), 1024)

	ctx := context.Background()
	blob, err := cachingStore.Open(ctx, "test")
	if err != nil {
		t.Fatal(err)
	}
	defer blob.Close()
	buf := make([]byte, 10*1024)
	if n, err := blob.ReadAt(ctx, buf, 0); err != nil || n != len(buf) || inner.readCount != 1 {
		t.Fatalf("ten adjacent blocks: %d bytes in %d reads, err %v", n, inner.readCount, err)
	}
}

func BenchmarkCacheHit(b *testing.B) {
	ctx := b.Context()
	c := cache.NewShardedLRUBlockCache(32<<20, 4<<20, nil)
	defer c.Close()
	blob, err := NewCachingStore(&mockCountingStore{}, c, 4<<20).Open(ctx, "segment_1.bin")
	if err != nil {
		b.Fatal(err)
	}
	defer blob.Close()
	buf := make([]byte, 128)
	if _, err = blob.ReadAt(ctx, buf, 0); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := blob.ReadAt(ctx, buf, 0); err != nil {
			b.Fatal(err)
		}
	}
}
