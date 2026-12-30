package manifest

import (
	"context"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestManifestVersioning(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	store := NewStore(blobstore.NewLocalStore(dir))

	// 1. Save a manifest
	m := &Manifest{
		ID: 0,
	}
	err := store.Save(ctx, m)
	require.NoError(t, err)

	// 2. Load it
	loaded, err := store.Load(ctx)
	require.NoError(t, err)
	assert.Equal(t, CurrentVersion, loaded.Version)

	manifestPath := filepath.Join(dir, filename(loaded.ID))
	data, err := os.ReadFile(manifestPath)
	require.NoError(t, err)

	// Verify it's binary by checking magic
	require.Greater(t, len(data), 4)
	magic := binary.LittleEndian.Uint32(data[0:4])
	require.Equal(t, uint32(binaryMagic), magic)

	// Modify version (bytes 4-8) - Assuming header structure
	// Magic(4) + Version(4)
	binary.LittleEndian.PutUint32(data[4:8], 999)

	// Write back
	err = os.WriteFile(manifestPath, data, 0644)
	require.NoError(t, err)

	// 4. Load again - should fail
	_, err = store.Load(ctx)
	assert.Error(t, err)
	// Error comes from ReadBinary validation
	assert.Contains(t, err.Error(), "unsupported version")
}

func TestStore(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()

	store := NewStore(blobstore.NewLocalStore(dir))

	// 1. Load on empty -> ErrNotFound (no CURRENT file)
	_, err := store.Load(ctx)
	require.ErrorIs(t, err, ErrNotFound)

	// 2. Create and Save a manifest
	m := New(128, "L2")
	m.NextSegmentID = 100
	err = store.Save(ctx, m)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), m.ID) // Incremented

	// 3. Load updated
	m2, err := store.Load(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(1), m2.ID)
	assert.Equal(t, model.SegmentID(100), m2.NextSegmentID)

	// 4. Verify file structure
	matches, _ := filepath.Glob(filepath.Join(dir, "MANIFEST-*"))
	assert.GreaterOrEqual(t, len(matches), 1)

	// 5. Save another one
	err = store.Save(ctx, m)
	require.NoError(t, err)
	assert.Equal(t, uint64(2), m.ID)

	m3, err := store.Load(ctx)
	require.NoError(t, err)
	assert.Equal(t, uint64(2), m3.ID)
}

func TestStore_LoadErrors(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	store := NewStore(blobstore.NewLocalStore(dir))

	// Create a corrupted CURRENT file
	currentPath := filepath.Join(dir, "CURRENT")
	err := os.WriteFile(currentPath, []byte("MANIFEST-999999.json"), 0644)
	require.NoError(t, err)

	_, err = store.Load(ctx)
	assert.Error(t, err) // Should fail to read the manifest file
}

type MockBlobStore struct {
	PutFunc func(ctx context.Context, name string, data []byte) error
	blobstore.BlobStore
}

func (m MockBlobStore) Put(ctx context.Context, name string, data []byte) error {
	if m.PutFunc != nil {
		return m.PutFunc(ctx, name, data)
	}
	return nil
}

func (m MockBlobStore) Open(ctx context.Context, name string) (blobstore.Blob, error) {
	return nil, blobstore.ErrNotFound
}

func (m MockBlobStore) Create(ctx context.Context, name string) (blobstore.WritableBlob, error) {
	return nil, nil
}
func (m MockBlobStore) Delete(ctx context.Context, name string) error             { return nil }
func (m MockBlobStore) List(ctx context.Context, prefix string) ([]string, error) { return nil, nil }

func TestStore_SaveErrors(t *testing.T) {
	ctx := context.Background()
	// Test failure during Put
	mockStore := MockBlobStore{
		PutFunc: func(ctx context.Context, name string, data []byte) error {
			return errors.New("simulated put error")
		},
	}

	store := NewStore(mockStore)
	err := store.Save(ctx, &Manifest{})
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "simulated put error")
}

type gapStore struct {
	blobstore.BlobStore
	opened    []string
	cancel    context.CancelFunc
	failClose error
}
type gapBlob struct {
	blobstore.Blob
	failure error
}

func (b gapBlob) Close() error { return errors.Join(b.Blob.Close(), b.failure) }
func (s *gapStore) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	s.opened = append(s.opened, key)
	if s.cancel != nil {
		s.cancel()
	}
	b, err := s.BlobStore.Open(ctx, key)
	if err != nil {
		return nil, err
	}
	return gapBlob{b, s.failClose}, nil
}

func TestGapBounds(t *testing.T) {
	ctx := t.Context()
	s := &gapStore{BlobStore: blobstore.NewMemoryStore()}
	store := NewStore(s)
	for _, tc := range []struct {
		newer, older uint64
		want         []string
	}{
		{1, 0, nil}, {4, 3, nil}, {3, 1, []string{filename(2)}},
		{6, 1, []string{filename(5), filename(2)}},
		{^uint64(0), 0, []string{filename(^uint64(0) - 1), filename(1)}},
	} {
		s.opened = nil
		require.NoError(t, store.CheckGap(ctx, tc.newer, tc.older))
		require.Equal(t, tc.want, s.opened)
	}
	for _, id := range []uint64{2, 5} {
		s.failClose = errors.New("close failed")
		require.NoError(t, s.Put(ctx, filename(id), []byte("present")))
		err := store.CheckGap(ctx, 6, 1)
		require.ErrorIs(t, err, ErrInvalidManifest)
		require.ErrorIs(t, err, s.failClose)
		require.NoError(t, s.Delete(ctx, filename(id)))
	}
	canceled, cancel := context.WithCancel(ctx)
	defer cancel()
	s.opened = nil
	s.cancel = cancel
	require.ErrorIs(t, store.CheckGap(canceled, 6, 1), context.Canceled)
	require.Len(t, s.opened, 1)
}
