package diskann

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func TestChecksum(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "checksum.bin")
	st := blobstore.NewLocalStore(dir)

	f, err := os.Create(path)
	require.NoError(t, err)

	opts := DefaultOptions()
	w := NewWriter(f, nil, 1, 2, distance.MetricL2, opts)
	err = w.Add(model.ID(1), []float32{1.0, 0.0}, nil, nil)
	require.NoError(t, err)

	// We don't need to build the graph for this test, just flush vectors.
	err = w.Flush()
	require.NoError(t, err)
	f.Close()

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	remote := blobstore.NewMemoryStore()
	ctx := t.Context()
	for _, damaged := range []bool{false, true} {
		if damaged {
			data[HeaderSize+1] ^= 0xff
			require.NoError(t, os.WriteFile(path, data, 0600))
		}
		require.NoError(t, remote.Put(ctx, "checksum.bin", data))
		for _, store := range []blobstore.BlobStore{st, remote} {
			blob, err := store.Open(ctx, "checksum.bin")
			require.NoError(t, err)
			seg, err := Open(ctx, blob, WithVerifyChecksum(true))
			if damaged {
				require.ErrorContains(t, err, "checksum mismatch")
			} else {
				require.NoError(t, err)
				require.NoError(t, seg.Close())
			}
		}
	}

	// Verification is optional.
	blob, err := st.Open(context.Background(), "checksum.bin")
	require.NoError(t, err)
	seg2, err := Open(context.Background(), blob, WithVerifyChecksum(false))
	require.NoError(t, err)
	seg2.Close()
}
