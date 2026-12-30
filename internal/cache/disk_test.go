package cache

import (
	"os"
	"testing"

	"github.com/stretchr/testify/require"
)

func newDisk(t *testing.T, dir string) *DiskBlockCache {
	t.Helper()
	c, err := NewDiskBlockCache(DiskCacheConfig{RootDir: dir, MaxSizeBytes: 8})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, c.Close()) })
	return c
}

func TestDiskBlockCache(t *testing.T) {
	dir := t.TempDir()
	c := newDisk(t, dir)
	k1, k2, k3 := CacheKey{Handle: 1}, CacheKey{Handle: 1, Offset: 1}, CacheKey{Handle: 2}
	ctx := t.Context()
	c.Set(ctx, k1, []byte("aaaa"))
	c.Set(ctx, k2, []byte("bbbb"))
	c.wg.Wait()
	data, ok := c.Get(ctx, k1)
	require.True(t, ok)
	require.Equal(t, "aaaa", string(data))
	c.Set(ctx, k3, []byte("cccc"))
	c.wg.Wait()
	_, ok = c.Get(ctx, k2)
	require.False(t, ok)
	require.EqualValues(t, 8, c.currentSize)
	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 2)
	// A truncated cache file is a miss. The reader can fetch the original again.
	require.NoError(t, os.Truncate(c.items[k1].Value.(diskBlock).path, 1))
	_, ok = c.Get(ctx, k1)
	require.False(t, ok)
	require.EqualValues(t, 4, c.currentSize)
}

func TestDiskIsolation(t *testing.T) {
	dir := t.TempDir()
	c := newDisk(t, dir)
	ctx := t.Context()
	key := CacheKey{Handle: 1, Path: "nested/name"}
	c.Set(ctx, key, []byte("past"))
	require.NoError(t, c.Close())
	next := newDisk(t, dir)
	_, ok := next.Get(ctx, key)
	require.False(t, ok)
	next.Set(ctx, key, []byte("live"))
	require.NoError(t, next.Close())
	data, ok := next.Get(ctx, key)
	require.True(t, ok)
	require.Equal(t, "live", string(data))
	data, ok = c.Get(ctx, key)
	require.True(t, ok)
	require.Equal(t, "past", string(data))
	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 2)
	for _, file := range files {
		require.False(t, file.IsDir())
	}
}

func TestDiskCacheWriteLifetime(t *testing.T) {
	dir := t.TempDir()
	c := newDisk(t, dir)
	key := CacheKey{Path: "retried"}
	c.Set(t.Context(), key, []byte("old"))
	c.Invalidate(func(k CacheKey) bool { return k == key })
	c.Set(t.Context(), key, []byte("new"))
	require.NoError(t, c.Close())
	got, ok := c.Get(t.Context(), key)
	require.True(t, ok)
	require.Equal(t, "new", string(got))
	key.Path = "after-close"
	c.Set(t.Context(), key, []byte("stale"))
	require.NoError(t, c.Close())
	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Len(t, files, 1)
}

func TestDiskIntegrity(t *testing.T) {
	c := newDisk(t, t.TempDir())
	key := CacheKey{Handle: 1}
	for _, damage := range []string{"fake", "x", "longer"} {
		c.Set(t.Context(), key, []byte("real"))
		c.wg.Wait()
		path := c.items[key].Value.(diskBlock).path
		require.NoError(t, os.WriteFile(path, []byte(damage), 0600))
		got, ok := c.Get(t.Context(), key)
		require.False(t, ok)
		require.Nil(t, got)
		require.NoFileExists(t, path)
		require.Zero(t, c.currentSize)
	}
	c.Set(t.Context(), key, []byte("real"))
	c.wg.Wait()
	got, ok := c.Get(t.Context(), key)
	require.True(t, ok)
	require.Equal(t, "real", string(got))
}

func BenchmarkDiskHit(b *testing.B) {
	for _, tc := range []struct {
		name string
		size int
	}{{"64KiB", 64 << 10}, {"4MiB", 4 << 20}} {
		b.Run(tc.name, func(b *testing.B) {
			size := tc.size
			c, err := NewDiskBlockCache(DiskCacheConfig{RootDir: b.TempDir(), MaxSizeBytes: int64(size)})
			require.NoError(b, err)
			defer c.Close()
			key := CacheKey{Handle: 1}
			c.Set(b.Context(), key, make([]byte, size))
			c.wg.Wait()
			b.SetBytes(int64(size))
			b.ReportAllocs()
			for b.Loop() {
				if data, ok := c.Get(b.Context(), key); !ok || len(data) != size {
					b.Fatal("expected a full disk hit")
				}
			}
		})
	}
}
