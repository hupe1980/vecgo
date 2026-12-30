package segment

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"testing"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/stretchr/testify/require"
)

type offsetBlob struct {
	blobstore.Blob
	data                         []byte
	size                         int64
	closeErr                     error
	cancel                       context.CancelFunc
	reads, closed, streams, ends int
	length                       int64
}

func (b *offsetBlob) Size() int64 { return b.size }
func (b *offsetBlob) ReadRange(_ context.Context, off, n int64) (io.ReadCloser, error) {
	if off != 0 || n > b.size {
		return nil, errors.New("unexpected range")
	}
	b.streams++
	b.length = n
	return &offsetStream{bytes.NewReader(b.data[:min(n, int64(len(b.data)))]), b}, nil
}
func (b *offsetBlob) ReadAt(_ context.Context, p []byte, off int64) (int, error) {
	b.reads++
	return bytes.NewReader(b.data).ReadAt(p, off)
}
func (b *offsetBlob) Close() error { b.closed++; return nil }

type offsetStream struct {
	*bytes.Reader
	b *offsetBlob
}

func (r *offsetStream) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if r.Len() == 0 && r.b.cancel != nil {
		r.b.cancel()
	}
	return n, err
}
func (r *offsetStream) Close() error { r.b.ends++; return r.b.closeErr }

func TestOffsetStream(t *testing.T) {
	ctx := t.Context()
	var buf bytes.Buffer
	require.NoError(t, WritePayloads(&buf, [][]byte{nil, {}, nil}))
	require.Empty(t, buf.Bytes())
	require.NoError(t, WritePayloads(&buf, [][]byte{nil, []byte("teal"), []byte("whale")}))
	data := buf.Bytes()
	const directory = 3 * PayloadEntrySize
	crc := hash.CRC32C(data[:directory])
	makeBlob := func() *offsetBlob { return &offsetBlob{data: data, size: int64(len(data))} }
	checkFailure := func(ctx context.Context, b *offsetBlob, want error) {
		t.Helper()
		p, err := OpenPayload(ctx, b, 3, crc, true)
		require.ErrorIs(t, err, want)
		require.Nil(t, p)
		require.Equal(t, 1, b.closed)
		require.Equal(t, 1, b.streams)
		require.Equal(t, 1, b.ends)
	}
	for n := range len(data) {
		b := makeBlob()
		b.data = data[:n]
		checkFailure(ctx, b, ErrCorrupt)
	}
	b := makeBlob()
	b.closeErr = errors.New("failed close")
	checkFailure(ctx, b, b.closeErr)
	b = makeBlob()
	stopped, cancel := context.WithCancel(ctx)
	defer cancel()
	b.cancel = cancel
	checkFailure(stopped, b, context.Canceled)
	for _, verify := range []bool{false, true} {
		b := makeBlob()
		p, err := OpenPayload(ctx, b, 3, crc, verify)
		require.NoError(t, err)
		require.Equal(t, 1, b.ends)
		require.Zero(t, b.closed)
		want := int64(directory)
		if verify {
			want = b.size
		}
		require.Equal(t, want, b.length)
		empty, err := p.Read(ctx, 0)
		require.NoError(t, err)
		require.Nil(t, empty)
		require.Zero(t, b.reads)
		body, err := p.Read(ctx, 1)
		require.NoError(t, err)
		require.Equal(t, "teal", string(body))
		b.data = data[:len(data)-1]
		_, err = p.Read(ctx, 2)
		require.ErrorIs(t, err, ErrCorrupt)
		require.NoError(t, p.Close())
		require.Equal(t, 1, b.closed)
	}
	for _, end := range []uint64{2, 5, 10, ^uint64(0)} {
		b := makeBlob()
		b.data = bytes.Clone(data)
		binary.LittleEndian.PutUint64(b.data[2*PayloadEntrySize:], end)
		_, err := OpenPayload(ctx, b, 3, hash.CRC32C(b.data[:directory]), false)
		require.ErrorIs(t, err, ErrCorrupt)
		require.Equal(t, 1, b.closed)
	}
}

func TestPayloadBoundaries(t *testing.T) {
	var buf bytes.Buffer
	body := bytes.Repeat([]byte{0xfa}, (128<<10)+1)
	require.NoError(t, WritePayloads(&buf, [][]byte{body, nil, []byte("last")}))
	b := &offsetBlob{data: buf.Bytes(), size: int64(buf.Len())}
	crc := hash.CRC32C(b.data[:3*PayloadEntrySize])
	p, err := OpenPayload(t.Context(), b, 3, crc, true)
	require.NoError(t, err)
	defer p.Close()
	got, err := p.Read(t.Context(), 0)
	require.NoError(t, err)
	require.Equal(t, body, got)
	got[0] ^= 1
	got, err = p.Read(t.Context(), 0)
	require.NoError(t, err)
	require.Equal(t, body, got)
}

type failedRange struct{ *offsetBlob }
type finalError struct{ io.ReadCloser }

func (r finalError) Read(p []byte) (int, error) {
	n, _ := r.ReadCloser.Read(p)
	return n, io.ErrClosedPipe
}

func (b failedRange) ReadRange(ctx context.Context, off, n int64) (io.ReadCloser, error) {
	r, err := b.offsetBlob.ReadRange(ctx, off, n)
	return finalError{r}, err
}

func (b failedRange) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	n, _ := b.offsetBlob.ReadAt(ctx, p, off)
	return n, errors.Join(io.EOF, io.ErrClosedPipe)
}

func TestTransferFailure(t *testing.T) {
	var buf bytes.Buffer
	require.NoError(t, WritePayloads(&buf, [][]byte{[]byte("test")}))
	b := failedRange{&offsetBlob{data: buf.Bytes(), size: int64(buf.Len())}}
	dir := b.data[:PayloadEntrySize]
	p, err := OpenPayload(t.Context(), b, 1, hash.CRC32C(dir), false)
	require.ErrorIs(t, err, io.ErrClosedPipe)
	require.Nil(t, p)
	require.Equal(t, 1, b.closed)
	require.Equal(t, 1, b.ends)
	p = &Payload{blob: b, directory: dir}
	data, err := p.Read(t.Context(), 0)
	require.ErrorIs(t, err, io.ErrClosedPipe)
	require.Nil(t, data)

	// A correct body checksum must not hide either transfer failure.
	closeErr := errors.New("close failed")
	body := failedRange{&offsetBlob{data: b.data, size: b.size, closeErr: closeErr}}
	err = VerifyBody(t.Context(), body, nil, 0, hash.CRC32C(body.data))
	require.ErrorIs(t, err, io.ErrClosedPipe)
	require.ErrorIs(t, err, closeErr)
	require.Equal(t, 1, body.ends)
}
