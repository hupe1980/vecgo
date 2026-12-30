// Package remote adapts ranged object reads and streaming uploads to blobstore.
package remote

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"

	"github.com/hupe1980/vecgo/internal/streamio"
)

// Prefix keeps listing and cleanup within a single directory, even when
// another database uses a longer prefix with the same leading characters.
func Prefix(root string) string {
	if root = strings.TrimRight(root, "/"); root != "" {
		return root + "/"
	}
	return ""
}

// Blob calls Fetch with the inclusive byte range understood by S3 and MinIO.
type Blob struct {
	Length int64
	Fetch  func(ctx context.Context, start, end int64) (io.ReadCloser, error)
}

func (b *Blob) Size() int64  { return b.Length }
func (b *Blob) Close() error { return nil }

func (b *Blob) ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if off < 0 || length < 0 {
		return nil, os.ErrInvalid
	}
	if length == 0 {
		return io.NopCloser(bytes.NewReader(nil)), nil
	}
	if off >= b.Length {
		return nil, io.EOF
	}
	return b.Fetch(ctx, off, off+min(length, b.Length-off)-1)
}

func (b *Blob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	r, err := b.ReadRange(ctx, off, int64(len(p)))
	if err != nil {
		return 0, err
	}
	size := min(int64(len(p)), max(0, b.Length-off))
	n, err := streamio.ReadFull(ctx, r, p[:size])
	if err = streamio.CloseRange(ctx, r, err); err == nil && n < len(p) {
		err = io.EOF
	}
	return n, err
}

// Identity holds the validators observed when opening an object. S3's
// literal "null" version ID can be overwritten and cannot pin a version.
type Identity struct {
	ETag    string
	Version string
}

// CheckRange guards against servers that ignore Range and send the object's
// prefix instead. A complete object response can omit Content-Range.
func (id Identity) CheckRange(body io.ReadCloser, actual Identity, interval string, length, start, end, size int64) (io.ReadCloser, error) {
	if body == nil {
		return nil, errors.New("missing object response body")
	}
	if (id.ETag != "" && actual.ETag != id.ETag) ||
		(id.Version != "" && id.Version != "null" && actual.Version != id.Version) {
		return nil, errors.Join(errors.New("object validator changed or missing during ranged read"), body.Close())
	}
	want := fmt.Sprintf("bytes %d-%d/%d", start, end, size)
	full := start == 0 && end == size-1
	matches := strings.EqualFold(interval, want) || full && interval == ""
	if length >= 0 && length != end-start+1 || !matches {
		return nil, errors.Join(fmt.Errorf("expected %s, received Content-Range %q and length %d", want, interval, length), body.Close())
	}
	return body, nil
}

type writer struct {
	*io.PipeWriter
	wait func() error
}

// Upload closes both ends on failure, including when a canceled upload is
// waiting for the producer. Close waits for the store's final acknowledgement.
func Upload(ctx context.Context, put func(io.Reader) error) (*writer, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	r, w := io.Pipe()
	done := make(chan error, 1)
	stop := context.AfterFunc(ctx, func() { _ = w.CloseWithError(ctx.Err()) })
	go func() {
		err := put(r)
		stop()
		_ = r.CloseWithError(err)
		done <- err
	}()
	return &writer{w, sync.OnceValue(func() error {
		_ = w.Close()
		return <-done
	})}, nil
}

func (w *writer) Close() error { return w.wait() }
func (w *writer) Sync() error  { return nil }
