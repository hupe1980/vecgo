package blobstore

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"

	"github.com/hupe1980/vecgo/internal/mmap"
)

// LocalStore implements BlobStore using the local file system.
type LocalStore struct {
	root    string
	rootErr error
}

// NewLocalStore binds the directory at construction. The host must keep the
// root location stable. Names are slash-separated relative paths.
func NewLocalStore(root string) *LocalStore {
	if root == "" {
		return &LocalStore{rootErr: os.ErrInvalid}
	}
	path, err := filepath.Abs(root)
	return &LocalStore{root: path, rootErr: err}
}

const stagingPrefix = ".vecgo-tmp-"

func (s *LocalStore) localName(ctx context.Context, name string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if s.rootErr != nil {
		return "", s.rootErr
	}
	if name == "." || strings.HasPrefix(name, stagingPrefix) || strings.Contains(name, "/"+stagingPrefix) {
		return "", os.ErrInvalid
	}
	return filepath.Localize(name)
}

// Open maps the descriptor opened within the selected directory.
func (s *LocalStore) Open(ctx context.Context, name string) (Blob, error) {
	path, err := s.localName(ctx, name)
	if err != nil {
		return nil, err
	}
	f, err := os.OpenInRoot(s.root, path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	m, err := mmap.OpenFile(f)
	if err != nil {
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

// Create stages a private file next to the destination until Close.
func (s *LocalStore) Create(ctx context.Context, name string) (WritableBlob, error) {
	path, err := s.localName(ctx, name)
	if err != nil {
		return nil, err
	}
	if err = os.MkdirAll(s.root, 0755); err != nil {
		return nil, err
	}
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(path)
	if dir != "." {
		if err := root.MkdirAll(dir, 0755); err != nil {
			_ = root.Close()
			return nil, err
		}
	}
	temp := filepath.Join(dir, stagingPrefix+rand.Text())
	f, err := root.OpenFile(temp, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		_ = root.Close()
		return nil, err
	}
	return &atomicFileWriter{root: root, f: f, temp: temp, path: path}, nil
}

type atomicFileWriter struct {
	root *os.Root
	temp string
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
	defer w.root.Close()

	// Sync to ensure data is on disk before rename
	if err := w.Sync(); err != nil {
		_ = w.f.Close()           // Intentionally ignore: cleanup path
		_ = w.root.Remove(w.temp) // Intentionally ignore: best-effort cleanup
		return err
	}

	if err := w.f.Close(); err != nil {
		_ = w.root.Remove(w.temp) // Intentionally ignore: best-effort cleanup
		return err
	}

	// Atomic rename
	if err := w.root.Rename(w.temp, w.path); err != nil {
		_ = w.root.Remove(w.temp)
		return err
	}
	return syncParent(w.root, w.path)
}

func syncParent(root *os.Root, path string) error {
	if runtime.GOOS == "windows" {
		return nil
	}
	dir, err := root.Open(filepath.Dir(path))
	if err != nil {
		return err
	}
	defer dir.Close()
	return dir.Sync()
}

// Delete removes a single object and syncs its directory before returning.
func (s *LocalStore) Delete(ctx context.Context, name string) error {
	path, err := s.localName(ctx, name)
	if err != nil {
		return err
	}
	root, err := os.OpenRoot(s.root)
	if err != nil {
		return err
	}
	defer root.Close()
	info, err := root.Lstat(path)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return os.ErrInvalid
	}
	if err := root.Remove(path); err != nil {
		return err
	}
	return syncParent(root, path)
}

// List returns published object names in lexical order, including nested keys.
func (s *LocalStore) List(ctx context.Context, prefix string) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if s.rootErr != nil {
		return nil, s.rootErr
	}
	root, err := os.OpenRoot(s.root)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer root.Close()
	var matches []string
	err = fs.WalkDir(root.FS(), ".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if path == "." {
			return nil
		}
		match := strings.HasPrefix(path, prefix)
		if d.IsDir() {
			if !match && !strings.HasPrefix(prefix, path+"/") {
				return fs.SkipDir
			}
			return nil
		}
		if strings.HasPrefix(d.Name(), stagingPrefix) {
			return nil
		}
		if !d.Type().IsRegular() && (match || strings.HasPrefix(prefix, path+"/")) {
			return fmt.Errorf("local store: unsupported entry %q: %w", path, os.ErrInvalid)
		}
		if match {
			if _, err := s.localName(ctx, path); err != nil {
				return err
			}
			matches = append(matches, path)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	slices.Sort(matches)
	if err := ctx.Err(); err != nil {
		return nil, err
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
