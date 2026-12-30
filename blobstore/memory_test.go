package blobstore

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMemoryStorePinnedBytes(t *testing.T) {
	ctx := t.Context()
	s := NewMemoryStore()
	src := []byte("teal")
	require.NoError(t, s.Put(ctx, "key", src))
	a, err := s.Open(ctx, "key")
	require.NoError(t, err)
	defer a.Close()
	src[3] = 'm'
	w, err := s.Create(ctx, "key")
	require.NoError(t, err)
	_, err = w.Write(src)
	require.NoError(t, err)
	require.NoError(t, w.Close())
	b, err := s.Open(ctx, "key")
	require.NoError(t, err)
	defer b.Close()
	require.NoError(t, s.Delete(ctx, "key"))
	for want, reader := range map[string]Blob{"teal": a, "team": b} {
		out := make([]byte, 4)
		_, err = reader.ReadAt(ctx, out, 0)
		require.NoError(t, err)
		require.Equal(t, want, string(out))
	}
}
