package blobstore

import (
	"bytes"
	"context"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type mockBlob struct {
	data      []byte
	reads     int
	readBytes int
}

func (m *mockBlob) Close() error { return nil }
func (m *mockBlob) Size() int64  { return int64(len(m.data)) }
func (m *mockBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	m.reads++
	if off >= int64(len(m.data)) {
		return 0, io.EOF
	}
	n := copy(p, m.data[off:])
	m.readBytes += n
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}
func (m *mockBlob) ReadRange(ctx context.Context, off, len int64) (io.ReadCloser, error) {
	return io.NopCloser(bytes.NewReader(m.data[off : off+len])), nil
}

type mockStore struct {
	blobs map[string]*mockBlob
	opens int
}

func (m *mockStore) Open(ctx context.Context, name string) (Blob, error) {
	m.opens++
	if b, ok := m.blobs[name]; ok {
		return b, nil
	}
	return nil, ErrNotFound
}
func (m *mockStore) Create(ctx context.Context, name string) (WritableBlob, error) { return nil, nil }
func (m *mockStore) Put(ctx context.Context, name string, data []byte) error {
	if m.blobs == nil {
		m.blobs = make(map[string]*mockBlob)
	}
	m.blobs[name] = &mockBlob{data: data}
	return nil
}
func (m *mockStore) Delete(ctx context.Context, name string) error             { return nil }
func (m *mockStore) List(ctx context.Context, prefix string) ([]string, error) { return nil, nil }

func TestCachingStore_ReadAt(t *testing.T) {
	// Setup
	data := make([]byte, 1024) // 1KB
	for i := range data {
		data[i] = byte(i % 255)
	}

	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"test": {data: data},
		},
	}

	c := cache.NewLRUBlockCache(1024*1024, nil) // 1MB cache
	store := NewCachingStore(inner, c, 256)     // 256 bytes block size

	ctx := context.Background()

	// Open
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)

	// 1. Read first block (bytes 0-100)
	buf := make([]byte, 100)
	n, err := blob.ReadAt(ctx, buf, 0)
	require.NoError(t, err)
	assert.Equal(t, 100, n)
	assert.Equal(t, data[:100], buf)

	// Inner blob should have been read (Block 0)
	mBlob := inner.blobs["test"]
	assert.Equal(t, 1, mBlob.reads)
	assert.Equal(t, 256, mBlob.readBytes) // Read full block 0 (256 bytes)

	// 2. Read same range again -> Should hit cache
	n, err = blob.ReadAt(ctx, buf, 0)
	require.NoError(t, err)
	assert.Equal(t, 100, n)
	assert.Equal(t, 1, mBlob.reads) // Reads count unchanged

	// 3. Read spanning two blocks (bytes 200-300). Block 0 (0-255) and Block 1 (256-511)
	// Block 0 is cached. Block 1 is not.
	buf2 := make([]byte, 100)
	n, err = blob.ReadAt(ctx, buf2, 200)
	require.NoError(t, err)
	assert.Equal(t, 100, n)
	assert.Equal(t, data[200:300], buf2)

	// Inner blob should have been read once more (for Block 1)
	assert.Equal(t, 2, mBlob.reads)
	assert.Equal(t, 256+256, mBlob.readBytes) // +256 for Block 1

	// 4. Read Block 1 again -> cache hit
	_, err = blob.ReadAt(ctx, buf2, 260)
	require.NoError(t, err)
	assert.Equal(t, 2, mBlob.reads)
}

func TestCachingStore_SmallFile(t *testing.T) {
	data := []byte("hello")
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"small": {data: data},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()
	blob, err := store.Open(ctx, "small")
	require.NoError(t, err)

	buf := make([]byte, 10)
	n, err := blob.ReadAt(ctx, buf, 0)
	require.ErrorIs(t, err, io.EOF)
	assert.Equal(t, 5, n)
	r, err := blob.ReadRange(ctx, 1, 100)
	require.NoError(t, err)
	defer r.Close()
	got, err := io.ReadAll(r)
	require.NoError(t, err)
	require.Equal(t, data[1:], got)
	_, err = blob.ReadAt(ctx, buf, -1)
	require.ErrorIs(t, err, os.ErrInvalid)
	assert.Equal(t, data, buf[:n])
}

func TestCachingStore_Create(t *testing.T) {
	store := NewCachingStore(NewLocalStore(t.TempDir()), cache.NewLRUBlockCache(1024, nil), 256)
	ctx := t.Context()
	require.NoError(t, store.Put(ctx, "file", []byte("old")))
	for _, want := range []string{"old", "new"} {
		if want == "new" {
			w, err := store.Create(ctx, "file")
			require.NoError(t, err)
			_, err = w.Write([]byte(want))
			require.NoError(t, err)
			require.NoError(t, w.Close())
		}
		blob, err := store.Open(ctx, "file")
		require.NoError(t, err)
		buf := make([]byte, 3)
		_, err = blob.ReadAt(ctx, buf, 0)
		require.NoError(t, err)
		require.Equal(t, want, string(buf))
		require.NoError(t, blob.Close())
	}
}

func TestCachingStore_Put(t *testing.T) {
	inner := &mockStore{blobs: make(map[string]*mockBlob)}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()

	// Put data
	err := store.Put(ctx, "test", []byte("data"))
	require.NoError(t, err)

	// Verify data was stored
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)
	assert.Equal(t, int64(4), blob.Size())

	// Read the data
	buf := make([]byte, 10)
	n, _ := blob.ReadAt(ctx, buf, 0)
	assert.Equal(t, 4, n)
	assert.Equal(t, []byte("data"), buf[:n])
}

func TestCachingStore_Delete(t *testing.T) {
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"test": {data: []byte("hello")},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()

	// Open and read to populate cache
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)
	buf := make([]byte, 5)
	_, err = blob.ReadAt(ctx, buf, 0)
	require.NoError(t, err)
	blob.Close()

	// Delete the file
	err = store.Delete(ctx, "test")
	require.NoError(t, err)
}

func TestCachingStore_List(t *testing.T) {
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"file1": {data: []byte("a")},
			"file2": {data: []byte("b")},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()

	// List delegates to inner (mock returns nil)
	files, err := store.List(ctx, "")
	assert.NoError(t, err)
	assert.Nil(t, files)
}

func TestCachingStore_NotFound(t *testing.T) {
	inner := &mockStore{blobs: make(map[string]*mockBlob)}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()

	_, err := store.Open(ctx, "notexist")
	assert.Equal(t, ErrNotFound, err)
}

func TestCachingBlob_Close(t *testing.T) {
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"test": {data: []byte("data")},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)

	// Close should not error
	err = blob.Close()
	assert.NoError(t, err)
}

func TestCachingStore_DefaultBlockSize(t *testing.T) {
	inner := &mockStore{blobs: make(map[string]*mockBlob)}
	c := cache.NewLRUBlockCache(1024, nil)

	// Zero block size should default to 4096
	store := NewCachingStore(inner, c, 0)
	assert.Equal(t, int64(4096), store.blockSize)

	// Negative block size should also default
	store2 := NewCachingStore(inner, c, -100)
	assert.Equal(t, int64(4096), store2.blockSize)
}

func TestCachingBlob_EmptyRead(t *testing.T) {
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"test": {data: []byte("data")},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)

	// Empty buffer should return 0, nil
	buf := make([]byte, 0)
	n, err := blob.ReadAt(ctx, buf, 0)
	assert.Equal(t, 0, n)
	assert.NoError(t, err)
}

func TestCachingStore_CacheInvalidationOnPut(t *testing.T) {
	data := []byte("original")
	inner := &mockStore{
		blobs: map[string]*mockBlob{
			"test": {data: data},
		},
	}
	c := cache.NewLRUBlockCache(1024, nil)
	store := NewCachingStore(inner, c, 256)

	ctx := context.Background()

	// Read to populate cache
	blob, err := store.Open(ctx, "test")
	require.NoError(t, err)
	buf := make([]byte, 10)
	n, _ := blob.ReadAt(ctx, buf, 0)
	assert.Equal(t, len(data), n)
	blob.Close()

	// Overwrite with new data
	newData := []byte("updated")
	err = store.Put(ctx, "test", newData)
	require.NoError(t, err)

	// Read again - should get new data (cache was invalidated)
	blob2, err := store.Open(ctx, "test")
	require.NoError(t, err)
	buf2 := make([]byte, 10)
	n2, _ := blob2.ReadAt(ctx, buf2, 0)
	assert.Equal(t, len(newData), n2)
	assert.Equal(t, newData, buf2[:n2])
}

func TestBlobReadBounds(t *testing.T) {
	for name, store := range map[string]BlobStore{
		"memory": NewMemoryStore(),
		"local":  NewLocalStore(t.TempDir()),
		"cache":  NewCachingStore(NewMemoryStore(), cache.NewLRUBlockCache(1024, nil), 2),
	} {
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			require.NoError(t, store.Put(ctx, "data", []byte("abc")))
			blob, err := store.Open(ctx, "data")
			require.NoError(t, err)
			defer blob.Close()
			for _, test := range []struct {
				off, length int64
				want        string
				err         error
			}{
				{-1, 1, "", os.ErrInvalid}, {0, -1, "", os.ErrInvalid}, {3, 0, "", nil},
				{math.MaxInt64, 0, "", nil}, {math.MaxInt64, 1, "", io.EOF}, {1, math.MaxInt64, "bc", nil},
			} {
				r, err := blob.ReadRange(ctx, test.off, test.length)
				require.ErrorIs(t, err, test.err)
				if err != nil {
					continue
				}
				got, err := io.ReadAll(r)
				require.NoError(t, r.Close())
				require.NoError(t, err)
				require.Equal(t, test.want, string(got))
			}
			_, err = blob.ReadAt(ctx, make([]byte, 1), -1)
			require.ErrorIs(t, err, os.ErrInvalid)
			cancelled, cancel := context.WithCancel(ctx)
			cancel()
			_, err = blob.ReadRange(cancelled, 0, 1)
			require.ErrorIs(t, err, context.Canceled)
			_, err = blob.ReadAt(cancelled, make([]byte, 1), 0)
			require.ErrorIs(t, err, context.Canceled)
		})
	}
}

type incompleteBlob struct {
	*mockBlob
	once bool
}

func (b *incompleteBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	if b.once {
		b.once = false
		return copy(p, b.data[:1]), io.EOF
	}
	return b.mockBlob.ReadAt(ctx, p, off)
}

func TestPartialCacheRead(t *testing.T) {
	for _, n := range []int{4, 8} {
		raw := &incompleteBlob{&mockBlob{data: []byte("abcdefgh")}, true}
		b := &CachingBlob{inner: raw, blockSize: 4, cache: cache.NewLRUBlockCache(16, nil), name: "rows"}
		p := make([]byte, n)
		got, err := b.ReadAt(t.Context(), p, 0)
		require.Equal(t, 1, got)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		_, err = b.ReadAt(t.Context(), p, 0)
		require.NoError(t, err)
		require.Equal(t, raw.data[:n], p)
	}
}

func TestReadLargerThanCache(t *testing.T) {
	raw := &mockBlob{data: []byte("abcdefghijkl")}
	b := &CachingBlob{inner: raw, blockSize: 4, cache: cache.NewLRUBlockCache(4, nil), name: "rows"}
	p := make([]byte, len(raw.data))
	n, err := b.ReadAt(t.Context(), p, 0)
	require.NoError(t, err)
	require.Equal(t, len(p), n)
	require.Equal(t, raw.data, p)
	clear(p)
	_, err = b.ReadAt(t.Context(), p[:4], 8)
	require.NoError(t, err)
	require.Equal(t, "ijkl", string(p[:4]))
	require.Equal(t, 1, raw.reads)
	require.Equal(t, len(raw.data), raw.readBytes)
}

type retryBlob struct {
	*mockBlob
	failure error
}

func (b *retryBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	if b.failure != nil {
		return 0, b.failure
	}
	return b.mockBlob.ReadAt(ctx, p, off)
}

func TestDiskFallback(t *testing.T) {
	dir := t.TempDir()
	c, err := cache.NewDiskBlockCache(cache.DiskCacheConfig{RootDir: dir, MaxSizeBytes: 8})
	require.NoError(t, err)
	defer c.Close()
	raw := &retryBlob{mockBlob: &mockBlob{data: []byte("original")}}
	b := &CachingBlob{inner: raw, cache: c, blockSize: 8}
	ctx := t.Context()
	readText(t, b, "orig")
	require.Eventually(t, func() bool {
		return c.Contains(cache.CacheKey{})
	}, 3*time.Second, time.Millisecond)
	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 1)
	require.NoError(t, os.WriteFile(filepath.Join(dir, files[0].Name()), []byte("tampered"), 0600))
	raw.failure = io.ErrClosedPipe
	dst := make([]byte, 4)
	n, err := b.ReadAt(ctx, dst, 0)
	require.ErrorIs(t, err, io.ErrClosedPipe)
	require.Zero(t, n)
	require.Equal(t, make([]byte, 4), dst)
	raw.failure = nil
	readText(t, b, "orig")
	require.Equal(t, 2, raw.reads)
}

func TestCacheLookahead(t *testing.T) {
	c := cache.NewLRUBlockCache(8, nil)
	defer c.Close()
	ctx := t.Context()
	c.Set(ctx, cache.CacheKey{Offset: 1}, []byte("efgh"))
	raw := &mockBlob{data: []byte("abcdefgh")}
	b := &CachingBlob{inner: raw, cache: c, blockSize: 4}
	readText(t, b, "abcdefgh")
	require.Equal(t, 4, raw.readBytes)
	hits, misses := c.Stats()
	require.EqualValues(t, 1, hits)
	require.EqualValues(t, 1, misses)
}
