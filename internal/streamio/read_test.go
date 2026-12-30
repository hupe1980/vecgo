package streamio

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

type stalled struct{}

func (stalled) Read([]byte) (int, error) { return 0, nil }

func TestBoundaries(t *testing.T) {
	ctx := t.Context()
	_, err := ReadFull(ctx, stalled{}, make([]byte, 1))
	require.ErrorIs(t, err, io.ErrNoProgress)
	require.NoError(t, Check(5, 5, io.EOF))
	require.ErrorIs(t, Check(5, 5, errors.Join(io.EOF, io.ErrClosedPipe)), io.ErrClosedPipe)
	require.ErrorIs(t, Check(4, 5, io.EOF), io.ErrUnexpectedEOF)
	stop, cancel := context.WithCancel(ctx)
	cancel()
	_, err = ReadFull(stop, stalled{}, make([]byte, 1))
	require.ErrorIs(t, err, context.Canceled)
	r := io.NopCloser(strings.NewReader("too long"))
	_, err = ReadFull(ctx, r, make([]byte, 3))
	require.NoError(t, err)
	require.Error(t, CloseRange(ctx, r, err))
}
