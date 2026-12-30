package blobstore

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/hupe1980/vecgo/internal/mmap"
)

// LocalStore implements BlobStore using the local file system.
type LocalStore struct {
	root string
}

// NewLocalStore creates a new LocalStore rooted at the given directory.
func NewLocalStore(root string) *LocalStore {
	return &LocalStore{root: root}
}

// Open opens a blob for reading.
func (s *LocalStore) Open(ctx context.Context, name string) (Blob, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !filepath.IsLocal(name) || filepath.Clean(name) == "." {
		return nil, os.ErrInvalid
	}
	path := filepath.Join(s.root, name)
	// We use mmap by default for local files as it's the most efficient
	// for random access patterns in vector search.
	m, err := mmap.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("%w: %w", ErrNotFound, err)
		}
		return nil, err
	}
	return &localBlob{m: m}, nil
}

// Put writes a blob atomically.
func (s *LocalStore) Put(ctx context.Context, name string, data []byte) error {
	w, err := s.Create(ctx, name)
	if err != nil {
		return err
	}
	if _, err := w.Write(data); err != nil {
		_ = w.Close() // Best effort cleanup
		return err
	}
	return w.Close()
}

// Create creates a new blob for writing.
// It ensures atomicity by writing to a temporary file and renaming on Close.
func (s *LocalStore) Create(ctx context.Context, name string) (WritableBlob, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !filepath.IsLocal(name) || filepath.Clean(name) == "." {
		return nil, os.ErrInvalid
	}
	path := filepath.Join(s.root, name)
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return nil, err
	}

	// Create a temp file in the same directory to ensure atomic rename works
	tmp, err := os.CreateTemp(dir, "tmp-"+filepath.Base(name)+"-*")
	if err != nil {
		return nil, err
	}

	return &atomicFileWriter{
		f:    tmp,
		path: path,
	}, nil
}

type atomicFileWriter struct {
	f    *os.File
	path string
	done bool
	err  error
}

func (w *atomicFileWriter) Write(p []byte) (int, error) {
	if w.err != nil {
		return 0, w.err
	}
	n, err := w.f.Write(p)
	w.err = err
	return n, err
}

func (w *atomicFileWriter) Sync() error {
	if w.err == nil {
		w.err = w.f.Sync()
	}
	return w.err
}

func (w *atomicFileWriter) Close() error {
	if w.done {
		return w.f.Close()
	}
	w.done = true

	// Sync to ensure data is on disk before rename
	if err := w.Sync(); err != nil {
		_ = w.f.Close()           // Intentionally ignore: cleanup path
		_ = os.Remove(w.f.Name()) // Intentionally ignore: best-effort cleanup
		return err
	}

	if err := w.f.Close(); err != nil {
		_ = os.Remove(w.f.Name()) // Intentionally ignore: best-effort cleanup
		return err
	}

	// Atomic rename
	if err := os.Rename(w.f.Name(), w.path); err != nil {
		_ = os.Remove(w.f.Name())
		return err
	}
	return syncParent(w.path)
}

func syncParent(path string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	dir, err := os.Open(filepath.Dir(path))
	if err != nil {
		return err
	}
	defer dir.Close()
	return dir.Sync()
}

// Delete deletes a blob.
func (s *LocalStore) Delete(ctx context.Context, name string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if !filepath.IsLocal(name) || filepath.Clean(name) == "." {
		return os.ErrInvalid
	}
	path := filepath.Join(s.root, name)
	if err := os.Remove(path); err != nil {
		return err
	}
	// Reclamation removes expired manifests before their data files. Make
	// each unlink durable before reporting that the next one is safe.
	return syncParent(path)
}

// List returns all blobs matching the prefix.
func (s *LocalStore) List(ctx context.Context, prefix string) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	entries, err := os.ReadDir(s.root)
	if err != nil {
		return nil, err
	}
	var matches []string
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !entry.IsDir() && strings.HasPrefix(entry.Name(), prefix) {
			matches = append(matches, entry.Name())
		}
	}
	return matches, nil
}

type localBlob struct {
	m *mmap.Mapping
}

func (b *localBlob) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	return readBytesAt(ctx, b.m.Bytes(), p, off)
}

func (b *localBlob) ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error) {
	return readBytesRange(ctx, b.m.Bytes(), off, length)
}

func (b *localBlob) Close() error {
	return b.m.Close()
}

func (b *localBlob) Size() int64 {
	return int64(len(b.m.Bytes()))
}

func (b *localBlob) Bytes() ([]byte, error) {
	return b.m.Bytes(), nil
}
