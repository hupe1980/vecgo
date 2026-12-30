package blobstore

import (
	"bytes"
	"context"
	"io"
	"os"
)

// ErrNotFound is returned when a blob does not exist.
//
// Implementations should return an error that satisfies `errors.Is(err, ErrNotFound)`.
// The default maps to `os.ErrNotExist`.
var ErrNotFound = os.ErrNotExist

// ReadCloser is an io.ReadCloser alias for clarity.
type ReadCloser = io.ReadCloser

// NopReadCloser wraps an io.Reader with a no-op Close method.
func NopReadCloser(r io.Reader) ReadCloser {
	return io.NopCloser(r)
}

// WritableBlob is a write-only handle to a data blob.
type WritableBlob interface {
	io.Writer
	io.Closer
	// Sync ensures the data is persisted to stable storage.
	Sync() error
}

// BlobStore is an abstraction for accessing immutable data blobs (segments).
// It supports both local file systems and remote object stores (S3, GCS).
type BlobStore interface {
	// Open opens a blob for reading.
	Open(ctx context.Context, name string) (Blob, error)
	// Create creates a new blob for writing.
	Create(ctx context.Context, name string) (WritableBlob, error)
	// Put replaces an object atomically. Report ambiguous completion with a timeout
	// or cancellation error. Other failures must leave no writes in flight.
	Put(ctx context.Context, name string, data []byte) error
	// Delete deletes a blob.
	Delete(ctx context.Context, name string) error
	// List returns every matching key once or an error. Never report a partial listing as complete.
	List(ctx context.Context, prefix string) ([]string, error)
}

// Blob is a read-only handle to a data blob.
type Blob interface {
	// ReadAt reads len(p) bytes starting at offset off.
	// Return any transfer error even when the final read fills p.
	ReadAt(ctx context.Context, p []byte, off int64) (n int, err error)
	io.Closer
	// Size returns the size of the blob in bytes.
	Size() int64
	// ReadRange returns length bytes from off, clipped at the end of the blob.
	// Negative arguments are invalid. An empty range succeeds. A nonempty
	// range starting at or past the end returns io.EOF. Read the response
	// through EOF and check Close for delayed errors.
	ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error)
}

// Mappable is an optional interface for Blobs that support memory mapping.
type Mappable interface {
	// Bytes returns the underlying byte slice.
	// The slice is valid until the Blob is closed.
	// This is a zero-copy operation if supported.
	Bytes() ([]byte, error)
}

// ReaderAt returns an io.ReaderAt that wraps the given Blob.
// The returned reader uses context.Background() for each read.
// For context-aware reads, use Blob.ReadAt directly.
func ReaderAt(b Blob) io.ReaderAt {
	return &blobReaderAt{blob: b}
}

type blobReaderAt struct {
	blob Blob
}

func (r *blobReaderAt) ReadAt(p []byte, off int64) (int, error) {
	return r.blob.ReadAt(context.Background(), p, off)
}

// Clamp before adding off and length so even a MaxInt64 request is safe.
func rangeLength(ctx context.Context, size, off, length int64) (int64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if off < 0 || length < 0 {
		return 0, os.ErrInvalid
	}
	if length == 0 {
		return 0, nil
	}
	if off >= size {
		return 0, io.EOF
	}
	return min(length, size-off), nil
}

func readBytesAt(ctx context.Context, data, p []byte, off int64) (int, error) {
	size, err := rangeLength(ctx, int64(len(data)), off, int64(len(p)))
	if err != nil || size == 0 {
		return 0, err
	}
	n := copy(p, data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func readBytesRange(ctx context.Context, data []byte, off, length int64) (io.ReadCloser, error) {
	n, err := rangeLength(ctx, int64(len(data)), off, length)
	if err != nil {
		return nil, err
	}
	if n == 0 {
		return io.NopCloser(bytes.NewReader(nil)), nil
	}
	return io.NopCloser(bytes.NewReader(data[off : off+n])), nil
}
