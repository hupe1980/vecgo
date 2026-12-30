package blobstore

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/internal/cache"
	"github.com/stretchr/testify/require"
)

func readText(t *testing.T, b Blob, want string) {
	t.Helper()
	buf := make([]byte, len(want))
	n, err := b.ReadAt(t.Context(), buf, 0)
	require.NoError(t, err)
	require.Equal(t, len(buf), n)
	require.Equal(t, want, string(buf))
}

func TestCacheIdentity(t *testing.T) {
	for _, op := range []string{"put", "stream", "recreate"} {
		for _, oldFirst := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/oldFirst=%v", op, oldFirst), func(t *testing.T) {
				ctx := t.Context()
				raw := NewMemoryStore()
				c := cache.NewLRUBlockCache(1024, nil)
				defer c.Close()
				store := NewCachingStore(raw, c, 16)
				const name = "segment_7.bin"
				require.NoError(t, store.Put(ctx, name, []byte("original")))
				old, err := store.Open(ctx, name)
				require.NoError(t, err)
				defer old.Close()
				readText(t, old, "original")
				if op == "stream" {
					w, err := store.Create(ctx, name)
					require.NoError(t, err)
					_, err = w.Write([]byte("replaced"))
					require.NoError(t, err)
					require.NoError(t, w.Close())
				} else {
					if op == "recreate" {
						require.NoError(t, store.Delete(ctx, name))
					}
					require.NoError(t, store.Put(ctx, name, []byte("replaced")))
				}
				fresh, err := store.Open(ctx, name)
				require.NoError(t, err)
				defer fresh.Close()
				if oldFirst {
					readText(t, old, "original")
				}
				readText(t, fresh, "replaced")
				readText(t, old, "original")
				other := NewCachingStore(NewMemoryStore(), c, 16)
				require.NoError(t, other.inner.Put(ctx, name, []byte("separate")))
				another, err := other.Open(ctx, name)
				require.NoError(t, err)
				defer another.Close()
				readText(t, another, "separate")
			})
		}
	}
}

type failedReplacement struct{ BlobStore }

func (s failedReplacement) Put(context.Context, string, []byte) error {
	return io.ErrShortWrite
}

func TestCacheBypass(t *testing.T) {
	ctx := t.Context()
	raw := NewMemoryStore()
	c := cache.NewLRUBlockCache(64, nil)
	defer c.Close()
	s := NewCachingStore(failedReplacement{raw}, c, 8)
	for _, name := range []string{"CURRENT", "MANIFEST-1", "segment_1.bin"} {
		require.NoError(t, raw.Put(ctx, name, []byte("original")))
		b, err := s.Open(ctx, name)
		require.NoError(t, err)
		if name == "segment_1.bin" {
			r, err := b.ReadRange(ctx, 1, 2)
			require.NoError(t, err)
			data, err := io.ReadAll(r)
			require.NoError(t, err)
			require.NoError(t, r.Close())
			require.Equal(t, "ri", string(data))
		} else {
			readText(t, b, "original")
		}
		require.NoError(t, b.Close())
	}
	hits, misses := c.Stats()
	require.Zero(t, hits+misses)
	b, err := s.Open(ctx, "segment_1.bin")
	require.NoError(t, err)
	defer b.Close()
	readText(t, b, "original")
	require.ErrorIs(t, s.Put(ctx, "segment_1.bin", []byte("replaced")), io.ErrShortWrite)
	readText(t, b, "original")
	fresh, err := s.Open(ctx, "segment_1.bin")
	require.NoError(t, err)
	defer fresh.Close()
	readText(t, fresh, "original")
}

// The first backend read waits until canceled or explicitly released.
// Further reads return immediately so disjoint progress is observable.
type pausedBlob struct {
	Blob
	entered, release chan struct{}
	calls            atomic.Int32
	bytes            atomic.Int64
	fail             error
}

func (p *pausedBlob) ReadAt(ctx context.Context, dst []byte, off int64) (int, error) {
	if p.calls.Add(1) == 1 {
		close(p.entered)
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-p.release:
		}
		if p.fail != nil {
			return 0, p.fail
		}
	}
	n, err := p.Blob.ReadAt(ctx, dst, off)
	p.bytes.Add(int64(n))
	return n, err
}

func pause(b Blob) *pausedBlob {
	return &pausedBlob{Blob: b, entered: make(chan struct{}), release: make(chan struct{})}
}

type blockResult struct {
	data string
	err  error
}

func readAsync(ctx context.Context, b Blob, off int64) <-chan blockResult {
	result := make(chan blockResult, 1)
	go func() {
		p := make([]byte, 2)
		n, err := b.ReadAt(ctx, p, off)
		result <- blockResult{string(p[:n]), err}
	}()
	return result
}

func waitFor[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	select {
	case r := <-ch:
		return r
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for a block read")
		var zero T
		return zero
	}
}

func TestLateFill(t *testing.T) {
	ctx := t.Context()
	const name = "segment_1.bin"
	disk, err := cache.NewDiskBlockCache(cache.DiskCacheConfig{RootDir: t.TempDir(), MaxSizeBytes: 256})
	require.NoError(t, err)
	defer disk.Close()
	mem := cache.NewLRUBlockCache(8, nil)
	defer mem.Close()
	store := NewCachingStore(NewCachingStore(NewMemoryStore(), disk, 8), mem, 8)
	require.NoError(t, store.Put(ctx, name, []byte("original")))
	old, err := store.Open(ctx, name)
	require.NoError(t, err)
	defer old.Close()
	layer := old.(*CachingBlob).inner.(*CachingBlob)
	p := pause(layer.inner)
	layer.inner = p
	result := readAsync(ctx, old, 0)
	waitFor(t, p.entered)
	require.NoError(t, store.Put(ctx, name, []byte("replaced")))
	fresh, err := store.Open(ctx, name)
	require.NoError(t, err)
	defer fresh.Close()
	readText(t, fresh, "replaced")
	close(p.release)
	require.Equal(t, blockResult{"or", nil}, waitFor(t, result))
	require.NoError(t, disk.Close())
	readText(t, fresh, "replaced")
	readText(t, old, "original")
}

// Notify the test when a follower actually reaches its cancellation select.
type joiningContext struct {
	context.Context
	once    sync.Once
	waiting chan struct{}
}

func (c *joiningContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.waiting) })
	return c.Context.Done()
}

func join(t *testing.T, ctx context.Context, b Blob, off int64) <-chan blockResult {
	t.Helper()
	jc := &joiningContext{Context: ctx, waiting: make(chan struct{})}
	r := readAsync(jc, b, off)
	waitFor(t, jc.waiting)
	return r
}

func TestSharedMiss(t *testing.T) {
	const block = 4 << 20
	data := make([]byte, block+8)
	copy(data, "abcdefgh")
	copy(data[block:], "ijklmnop")
	for _, n := range []int{2, 12, 32} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			ctx := t.Context()
			p := pause(&memoryBlob{data: data})
			b := &CachingBlob{inner: p, cache: cache.NewLRUBlockCache(2*block, nil), blockSize: block}
			result := readAsync(ctx, b, 0)
			waitFor(t, p.entered)
			peers := make([]<-chan blockResult, n-1)
			for i := range peers {
				peers[i] = join(t, ctx, b, 3)
			}
			require.Equal(t, blockResult{"ij", nil}, waitFor(t, readAsync(ctx, b, block)))
			require.EqualValues(t, 8, p.bytes.Load())
			close(p.release)
			require.Equal(t, blockResult{"ab", nil}, waitFor(t, result))
			for _, peer := range peers {
				require.Equal(t, blockResult{"de", nil}, waitFor(t, peer))
			}
			for range 10 {
				readText(t, b, "abcdefgh")
			}
			require.EqualValues(t, 2, p.calls.Load())
			require.EqualValues(t, block+8, p.bytes.Load())
		})
	}
}

func TestSharedCancellation(t *testing.T) {
	ctx := t.Context()
	p := pause(&memoryBlob{data: []byte("abcdefgh")})
	b := &CachingBlob{inner: p, cache: cache.NewLRUBlockCache(8, nil), blockSize: 8}
	owner, stop := context.WithCancel(ctx)
	defer stop()
	leader := readAsync(owner, b, 0)
	waitFor(t, p.entered)
	slow, cancel := context.WithCancel(ctx)
	defer cancel()
	waiter := join(t, slow, b, 1)
	survivor := join(t, ctx, b, 3)
	cancel()
	require.ErrorIs(t, waitFor(t, waiter).err, context.Canceled)
	stop()
	require.ErrorIs(t, waitFor(t, leader).err, context.Canceled)
	require.Equal(t, blockResult{"de", nil}, waitFor(t, survivor))
	require.EqualValues(t, 2, p.calls.Load())
}

func TestSharedFailure(t *testing.T) {
	for _, err := range []error{context.DeadlineExceeded, io.ErrUnexpectedEOF, errors.Join(io.EOF, errors.New("close failed")), errors.New("store offline")} {
		ctx := t.Context()
		p := pause(&memoryBlob{data: []byte("abcdefgh")})
		p.fail = err
		b := &CachingBlob{inner: p, cache: cache.NewLRUBlockCache(8, nil), blockSize: 8}
		owner := readAsync(ctx, b, 0)
		waitFor(t, p.entered)
		waiter := join(t, ctx, b, 1)
		close(p.release)
		for _, c := range []<-chan blockResult{owner, waiter} {
			got := waitFor(t, c)
			require.ErrorIs(t, got.err, err)
			require.Empty(t, got.data)
		}
		require.EqualValues(t, 1, p.calls.Load())
		readText(t, b, "abcdefgh")
		require.EqualValues(t, 2, p.calls.Load())
	}
}

// Pause a reader after observing a miss, before it can register a fetch.
type delayedMiss struct {
	cache.BlockCache
	first            atomic.Bool
	entered, release chan struct{}
}

func (c *delayedMiss) Get(ctx context.Context, key cache.CacheKey) ([]byte, bool) {
	data, ok := c.BlockCache.Get(ctx, key)
	if !ok && c.first.CompareAndSwap(false, true) {
		close(c.entered)
		select {
		case <-c.release:
		case <-ctx.Done():
		}
	}
	return data, ok
}

func TestSharedElection(t *testing.T) {
	c := &delayedMiss{BlockCache: cache.NewLRUBlockCache(8, nil), entered: make(chan struct{}), release: make(chan struct{})}
	raw := &mockBlob{data: []byte("abcdefgh")}
	b := &CachingBlob{inner: raw, cache: c, blockSize: 8}
	slow := readAsync(t.Context(), b, 0)
	waitFor(t, c.entered)
	readText(t, b, "abcd")
	_, misses := c.Stats()
	require.EqualValues(t, 2, misses)
	close(c.release)
	require.Equal(t, blockResult{"ab", nil}, waitFor(t, slow))
	require.Equal(t, 1, raw.reads)
}

type invalidationCounter struct {
	cache.BlockCache
	calls int
}

func (c *invalidationCounter) Invalidate(match func(cache.CacheKey) bool) {
	c.calls++
	c.BlockCache.Invalidate(match)
}
func TestControlCache(t *testing.T) {
	ctx := t.Context()
	c := &invalidationCounter{BlockCache: cache.NewLRUBlockCache(1024, nil)}
	defer c.Close()
	store := NewCachingStore(NewMemoryStore(), c, 16)
	for _, key := range []string{"CURRENT", "MANIFEST-000001.bin", "segment_1.bin"} {
		require.NoError(t, store.Put(ctx, key, []byte("first")))
		writer, err := store.Create(ctx, key)
		require.NoError(t, err)
		_, err = writer.Write([]byte("next"))
		require.NoError(t, err)
		require.NoError(t, writer.Close())
		b, err := store.Open(ctx, key)
		require.NoError(t, err)
		readText(t, b, "next")
		require.NoError(t, b.Close())
		require.NoError(t, store.Delete(ctx, key))
		if key == "segment_1.bin" {
			require.Equal(t, 3, c.calls)
		} else {
			require.Zero(t, c.calls)
		}
	}
}
