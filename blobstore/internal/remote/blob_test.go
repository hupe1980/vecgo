package remote

import (
	"context"
	"errors"
	"io"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestRemoteBounds(t *testing.T) {
	ctx := t.Context()
	calls := 0
	b := Blob{Length: 3, Fetch: func(_ context.Context, start, end int64) (io.ReadCloser, error) {
		calls++
		require.EqualValues(t, 1, start)
		require.EqualValues(t, 2, end)
		return io.NopCloser(strings.NewReader("bc")), nil
	}}
	p := make([]byte, 4)
	n, err := b.ReadAt(ctx, p, 1)
	require.ErrorIs(t, err, io.EOF)
	require.Equal(t, "bc", string(p[:n]))
	_, err = b.ReadAt(ctx, p, 3)
	require.ErrorIs(t, err, io.EOF)
	_, err = b.ReadAt(ctx, nil, 3)
	require.NoError(t, err)
	_, err = b.ReadAt(ctx, p, -1)
	require.ErrorIs(t, err, os.ErrInvalid)
	_, err = b.ReadRange(ctx, 0, -1)
	require.ErrorIs(t, err, os.ErrInvalid)
	r, err := b.ReadRange(ctx, 1, math.MaxInt64)
	require.NoError(t, err)
	require.NoError(t, r.Close())
	require.Equal(t, 2, calls)
}

func TestUploadCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	finished := make(chan struct{})
	w, err := Upload(ctx, func(r io.Reader) error {
		defer close(finished)
		_, err := io.Copy(io.Discard, r)
		return err
	})
	require.NoError(t, err)
	cancel()
	select {
	case <-finished:
	case <-time.After(5 * time.Second):
		t.Fatal("canceled upload still waiting for input")
	}
	require.ErrorIs(t, w.Close(), context.Canceled)
	require.ErrorIs(t, w.Close(), context.Canceled)
}

func TestUploadFailure(t *testing.T) {
	failure := errors.New("store failed")
	w, err := Upload(t.Context(), func(io.Reader) error { return failure })
	require.NoError(t, err)
	_, err = w.Write([]byte("row"))
	require.ErrorIs(t, err, failure)
	require.ErrorIs(t, w.Close(), failure)
}
