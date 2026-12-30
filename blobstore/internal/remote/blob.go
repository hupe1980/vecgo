// Package remote adapts ranged object reads and streaming uploads to blobstore.
package remote

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"strings"
	"sync"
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
	n, err := io.ReadFull(r, p)
	if errors.Is(err, io.ErrUnexpectedEOF) && int64(n) == b.Length-off {
		err = io.EOF
	}
	if closeErr := r.Close(); closeErr != nil {
		return n, errors.Join(err, closeErr)
	}
	if err == nil {
		err = ctx.Err()
	}
	return n, err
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
