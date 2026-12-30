package blobstore

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestLocalBlobStore_Lifecycle(t *testing.T) {
	tmpDir := t.TempDir()
	store := NewLocalStore(tmpDir)

	ctx := context.Background()

	// 1. Create a blob
	blobName := "data-001.bin"
	data := []byte("hello world, this is a test blob for vecgo")

	w, err := store.Create(ctx, blobName)
	require.NoError(t, err)

	n, err := w.Write(data)
	require.NoError(t, err)
	require.Equal(t, len(data), n)

	err = w.Close()
	require.NoError(t, err)

	// Verify file exists on disk
	expectedPath := filepath.Join(tmpDir, blobName)
	_, err = os.Stat(expectedPath)
	require.NoError(t, err)

	// 2. Open and ReadAt
	blob, err := store.Open(ctx, blobName)
	require.NoError(t, err)
	defer blob.Close()

	require.Equal(t, int64(len(data)), blob.Size())

	buf := make([]byte, 5)
	n, err = blob.ReadAt(ctx, buf, 6) // "world"
	require.NoError(t, err)
	require.Equal(t, 5, n)
	require.Equal(t, "world", string(buf))

	// 3. ReadRange
	// Read "this" (offset 13, length 4)
	rangeReader, err := blob.ReadRange(ctx, 13, 4)
	require.NoError(t, err)
	defer rangeReader.Close()

	rangeContent, err := io.ReadAll(rangeReader)
	require.NoError(t, err)
	require.Equal(t, "this", string(rangeContent))

	// 4. List
	// Create another file to test listing
	blobName2 := "data-002.bin"
	w2, err := store.Create(ctx, blobName2)
	require.NoError(t, err)
	w2.Close()

	blobs, err := store.List(ctx, "")
	require.NoError(t, err)

	// Sort for deterministic assertion
	names := append([]string(nil), blobs...)
	sort.Strings(names)

	require.Equal(t, []string{blobName, blobName2}, names)

	// 5. Delete
	err = store.Delete(ctx, blobName)
	require.NoError(t, err)

	// Verify deletion
	blobsAfter, err := store.List(ctx, "")
	require.NoError(t, err)
	require.Equal(t, []string{blobName2}, blobsAfter)

	_, err = store.Open(ctx, blobName)
	require.Error(t, err) // Should fail now
}

func TestLocalBlobStore_ReadRange_Boundaries(t *testing.T) {
	tmpDir := t.TempDir()
	store := NewLocalStore(tmpDir)
	ctx := context.Background()

	blobName := "boundary.bin"
	data := []byte("0123456789")
	w, _ := store.Create(ctx, blobName)
	w.Write(data)
	w.Close()

	blob, err := store.Open(ctx, blobName)
	require.NoError(t, err)
	defer blob.Close()

	// Case 1: Read full range
	r, err := blob.ReadRange(ctx, 0, 10)
	require.NoError(t, err)
	content, _ := io.ReadAll(r)
	r.Close()
	require.True(t, bytes.Equal(data, content))

	// Case 2: Read past end
	r, err = blob.ReadRange(ctx, 8, 5) // Request 5 bytes starting at 8 (only 2 available: 8, 9)
	require.NoError(t, err)
	content, err = io.ReadAll(r)
	require.NoError(t, err)
	require.Equal(t, "89", string(content))
	r.Close()

	// Case 3: Offset past EOF
	r, err = blob.ReadRange(ctx, 20, 5)
	require.ErrorIs(t, err, io.EOF)
	if r != nil {
		r.Close()
	}
}

func TestLocalBlobStore_Put(t *testing.T) {
	tmpDir := t.TempDir()
	store := NewLocalStore(tmpDir)
	ctx := context.Background()

	// Put data directly
	blobName := "put-test.bin"
	data := []byte("direct put data")

	err := store.Put(ctx, blobName, data)
	require.NoError(t, err)

	// Verify by reading back
	blob, err := store.Open(ctx, blobName)
	require.NoError(t, err)
	defer blob.Close()

	require.Equal(t, int64(len(data)), blob.Size())

	buf := make([]byte, len(data))
	n, err := blob.ReadAt(ctx, buf, 0)
	require.NoError(t, err)
	require.Equal(t, len(data), n)
	require.Equal(t, data, buf)
}

func TestLocalBlobStore_Sync(t *testing.T) {
	tmpDir := t.TempDir()
	store := NewLocalStore(tmpDir)
	ctx := context.Background()

	blobName := "sync-test.bin"
	data := []byte("sync test data")

	w, err := store.Create(ctx, blobName)
	require.NoError(t, err)

	_, err = w.Write(data)
	require.NoError(t, err)

	// Sync should work without error
	err = w.Sync()
	require.NoError(t, err)

	err = w.Close()
	require.NoError(t, err)

	// Verify data persisted
	blob, err := store.Open(ctx, blobName)
	require.NoError(t, err)
	defer blob.Close()
	require.Equal(t, int64(len(data)), blob.Size())
}

func TestLocalBlobStore_CreateSubdir(t *testing.T) {
	tmpDir := t.TempDir()
	store := NewLocalStore(tmpDir)
	ctx := context.Background()

	// Create blob in nested directory
	blobName := "subdir/nested/file.bin"
	data := []byte("nested file")

	w, err := store.Create(ctx, blobName)
	require.NoError(t, err)

	_, err = w.Write(data)
	require.NoError(t, err)

	err = w.Close()
	require.NoError(t, err)

	// Verify file exists
	blob, err := store.Open(ctx, blobName)
	require.NoError(t, err)
	defer blob.Close()
	require.Equal(t, int64(len(data)), blob.Size())
}

func TestStableLocalWriter(t *testing.T) {
	ctx := t.Context()
	parent := t.TempDir()
	other := t.TempDir()
	t.Chdir(parent)
	s := NewLocalStore("data")
	w, err := s.Create(ctx, "note")
	require.NoError(t, err)
	_, err = w.Write([]byte("original"))
	require.NoError(t, err)
	t.Chdir(other)
	require.NoError(t, w.Close())
	require.NoError(t, s.Put(ctx, "dir/file", []byte("body")))
	b, err := s.Open(ctx, "note")
	require.NoError(t, err)
	readText(t, b, "original")
	require.NoError(t, b.Close())
	require.NoError(t, s.Delete(ctx, "note"))
	require.FileExists(t, filepath.Join(parent, "data", "dir", "file"))
	require.NoDirExists(t, filepath.Join(other, "data"))
}

func TestLocalNamespace(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	s := NewLocalStore(dir)
	for _, name := range []string{"a/key", "a/nested/item", "a.bin", "z", "a-key"} {
		require.NoError(t, s.Put(ctx, name, []byte(name)))
	}
	w, err := s.Create(ctx, "a/next")
	require.NoError(t, err)
	t.Cleanup(func() { _ = w.Close() })
	for prefix, want := range map[string][]string{
		"":    {"a-key", "a.bin", "a/key", "a/nested/item", "z"},
		"a/":  {"a/key", "a/nested/item"},
		"a/n": {"a/nested/item"},
		"z":   {"z"},
	} {
		names, err := s.List(ctx, prefix)
		require.NoError(t, err)
		require.Equal(t, want, names)
		for _, name := range names {
			b, err := s.Open(ctx, name)
			require.NoError(t, err)
			readText(t, b, name)
			require.NoError(t, b.Close())
		}
	}
	require.NoError(t, w.Close())
	names, err := s.List(ctx, "a/ne")
	require.NoError(t, err)
	require.Equal(t, []string{"a/nested/item", "a/next"}, names)
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	names, err = s.List(canceled, "")
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, names)
	for _, name := range []string{"", "..", ".", "a/../z", "a//key", "./z", "a/", "/z", ".vecgo-tmp-test", "a/.vecgo-tmp-key"} {
		require.Error(t, s.Put(ctx, name, []byte("other")), name)
		_, err = s.Open(ctx, name)
		require.Error(t, err, name)
		require.Error(t, s.Delete(ctx, name), name)
	}
	require.NoError(t, os.Mkdir(filepath.Join(dir, "empty"), 0700))
	require.Error(t, s.Delete(ctx, "empty"))
	require.DirExists(t, filepath.Join(dir, "empty"))
}

func TestLocalNamespaceLinks(t *testing.T) {
	dir, outside := t.TempDir(), t.TempDir()
	s := NewLocalStore(dir)
	ctx := t.Context()
	require.NoError(t, s.Put(ctx, "a", []byte("keep")))
	require.NoError(t, os.WriteFile(filepath.Join(outside, "key"), []byte("value"), 0600))
	if err := os.Symlink(outside, filepath.Join(dir, "z")); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	_, err := s.Open(ctx, "z/key")
	require.Error(t, err)
	require.Error(t, s.Put(ctx, "z/key", []byte("change")))
	require.Error(t, s.Delete(ctx, "z/key"))
	got, err := os.ReadFile(filepath.Join(outside, "key"))
	require.NoError(t, err)
	require.Equal(t, "value", string(got))
	names, err := s.List(ctx, "")
	require.Error(t, err)
	require.Nil(t, names)
	names, err = s.List(ctx, "a")
	require.NoError(t, err)
	require.Equal(t, []string{"a"}, names)
}
