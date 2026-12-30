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

type failedClose struct {
	io.Reader
	closed int
}

func (r *failedClose) Close() error { r.closed++; return io.ErrClosedPipe }

func TestRemoteReadClose(t *testing.T) {
	for _, body := range []string{"abc", "ab"} {
		r := &failedClose{Reader: strings.NewReader(body)}
		b := Blob{Length: 3, Fetch: func(context.Context, int64, int64) (io.ReadCloser, error) { return r, nil }}
		n, err := b.ReadAt(t.Context(), make([]byte, 3), 0)
		require.Equal(t, len(body), n)
		require.Equal(t, 1, r.closed)
		require.ErrorIs(t, err, io.ErrClosedPipe)
		if n < 3 {
			require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		}
	}
}

type terminalReader struct {
	data []byte
	err  error
	late bool
}

func (r *terminalReader) Read(p []byte) (int, error) {
	n := copy(p, r.data)
	r.data = r.data[n:]
	if len(r.data) > 0 || n > 0 && r.late {
		return n, nil
	}
	return n, r.err
}

func TestRangeCompletion(t *testing.T) {
	for _, late := range []bool{false, true} {
		r := &failedClose{Reader: &terminalReader{[]byte("abc"), context.DeadlineExceeded, late}}
		b := Blob{Length: 3, Fetch: func(context.Context, int64, int64) (io.ReadCloser, error) { return r, nil }}
		n, err := b.ReadAt(t.Context(), make([]byte, 3), 0)
		require.Equal(t, 3, n)
		require.ErrorIs(t, err, context.DeadlineExceeded)
		require.ErrorIs(t, err, io.ErrClosedPipe)
		require.Equal(t, 1, r.closed)
	}
}

func TestResponseBounds(t *testing.T) {
	for _, tc := range []struct {
		header string
		length int64
	}{{"", 10}, {"bytes 2-6/11", 5}, {"bytes 0-4/10", 5}, {"bytes 2-6/10", 4}} {
		r := &failedClose{Reader: strings.NewReader("wrong")}
		body, err := (Identity{}).CheckRange(r, Identity{}, tc.header, tc.length, 2, 6, 10)
		require.Nil(t, body)
		require.ErrorIs(t, err, io.ErrClosedPipe)
		require.Equal(t, 1, r.closed)
	}
	for _, header := range []string{"", "bytes 0-9/10"} {
		r := io.NopCloser(strings.NewReader("0123456789"))
		body, err := (Identity{}).CheckRange(r, Identity{}, header, 10, 0, 9, 10)
		require.NoError(t, err)
		require.NoError(t, body.Close())
	}
}
