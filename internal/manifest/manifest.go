package manifest

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/model"
)

const (
	ManifestFileName = "MANIFEST"
	CurrentFileName  = "CURRENT"
	CurrentVersion   = 5
)

// Manifest describes the state of the engine at a specific point in time.
type Manifest struct {
	Version       int             `json:"version"`
	ID            uint64          `json:"id"`
	CreatedAt     time.Time       `json:"created_at"` // Timestamp of creation
	Dim           int             `json:"dim"`
	Metric        string          `json:"metric"`
	NextSegmentID model.SegmentID `json:"next_segment_id"`
	Segments      []SegmentInfo   `json:"segments"`
	MaxID         uint64          `json:"max_id"`
	MaxLSN        uint64          `json:"max_lsn"`
}

// New creates a new empty manifest.
func New(dim int, metric string) *Manifest {
	return &Manifest{
		Version:       CurrentVersion,
		ID:            0,
		CreatedAt:     time.Now(),
		Dim:           dim,
		Metric:        metric,
		NextSegmentID: 1, // Start segment IDs at 1
	}
}

// SegmentInfo describes a single segment.
type SegmentInfo struct {
	HasPayload bool
	Deleted    []uint32 // Sorted physical row numbers in this version.

	ID       model.SegmentID `json:"id"`
	Level    int             `json:"level"`
	RowCount uint32          `json:"row_count"`
	Path     string          `json:"path"` // Relative to data dir
	Size     int64           `json:"size"` // Size in bytes
	// MinID and MaxID track the range of primary keys in this segment.
	// Used for calculating overlaps in leveled compaction.
	MinID model.ID `json:"min_id"`
	MaxID model.ID `json:"max_id"`
}

// Store manages the manifest file and atomic updates.
type Store struct {
	store blobstore.BlobStore
	mu    sync.Mutex
}

// NewStore creates a new manifest store.
func NewStore(store blobstore.BlobStore) *Store {
	return &Store{store: store}
}

// Load loads the current manifest.
func (s *Store) Load(ctx context.Context) (*Manifest, error) {
	return s.LoadVersion(ctx, 0)
}

// Only versions at or below CURRENT have been published. A failed pointer
// update can leave a perfectly readable higher-numbered staging file.
func (s *Store) current(ctx context.Context) (uint64, error) {
	b, err := s.store.Open(ctx, CurrentFileName)
	if errors.Is(err, os.ErrNotExist) {
		return 0, ErrNotFound
	}
	if err != nil {
		return 0, err
	}
	defer b.Close()
	if b.Size() < 1 || b.Size() > 64 {
		return 0, ErrInvalidManifest
	}
	raw := make([]byte, b.Size())
	if n, err := b.ReadAt(ctx, raw, 0); err != nil {
		return 0, err
	} else if n != len(raw) {
		return 0, ErrInvalidManifest
	}
	return versionID(string(raw))
}

func filename(id uint64) string { return fmt.Sprintf("%s-%06d.bin", ManifestFileName, id) }
func versionID(name string) (uint64, error) {
	id, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimPrefix(name, ManifestFileName+"-"), ".bin"), 10, 64)
	if err != nil || id == 0 || name != filename(id) {
		return 0, ErrInvalidManifest
	}
	return id, nil
}

func (s *Store) read(ctx context.Context, id uint64) (*Manifest, error) {
	b, err := s.store.Open(ctx, filename(id))
	if err != nil {
		return nil, fmt.Errorf("open manifest %d: %w", id, err)
	}
	defer b.Close()
	if b.Size() < 16 || b.Size() > maxPayloadSize+16 {
		return nil, ErrInvalidManifest
	}
	raw := make([]byte, b.Size())
	n, err := b.ReadAt(ctx, raw, 0)
	if err != nil {
		return nil, err
	}
	if n != len(raw) {
		return nil, ErrInvalidManifest
	}
	m, err := decodeBinary(raw)
	if err != nil {
		return nil, err
	}
	if m.ID != id {
		return nil, ErrInvalidManifest
	}
	return m, nil
}

// Head refuses to initialize over a lost pointer or an interrupted first publication.
func (s *Store) Head(ctx context.Context) (uint64, error) {
	head, err := s.current(ctx)
	if !errors.Is(err, ErrNotFound) {
		return head, err
	}
	for _, prefix := range []string{ManifestFileName + "-", "segment_"} {
		names, listErr := s.store.List(ctx, prefix)
		if listErr != nil {
			return 0, listErr
		}
		if len(names) > 0 {
			return 0, fmt.Errorf("%w: CURRENT missing alongside %s files", ErrInvalidManifest, prefix)
		}
	}
	return 0, ErrNotFound
}

func (s *Store) LoadVersion(ctx context.Context, id uint64) (*Manifest, error) {
	head, err := s.Head(ctx)
	if err != nil {
		return nil, err
	}
	if id == 0 {
		id = head
	}
	if id > head {
		return nil, ErrNotFound
	}
	m, err := s.read(ctx, id)
	if errors.Is(err, blobstore.ErrNotFound) {
		if id == head {
			return nil, fmt.Errorf("%w: CURRENT references missing version %d", ErrInvalidManifest, id)
		}
		return nil, ErrNotFound
	}
	return m, err
}

// ListVersions fails closed. Vacuum cannot infer reachability from a partial inventory.
func (s *Store) ListVersions(ctx context.Context) ([]*Manifest, error) {
	head, err := s.Head(ctx)
	if err != nil {
		return nil, err
	}
	files, err := s.store.List(ctx, ManifestFileName+"-")
	if err != nil {
		return nil, err
	}
	out := make([]*Manifest, 0, len(files))
	seen := make(map[uint64]bool, len(files))
	for _, name := range files {
		id, err := versionID(name)
		if err != nil || seen[id] {
			return nil, fmt.Errorf("%w: unexpected or duplicate manifest %q", ErrInvalidManifest, name)
		}
		seen[id] = true
		if id > head {
			continue
		}
		m, err := s.read(ctx, id)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	if !seen[head] {
		return nil, ErrInvalidManifest
	}
	slices.SortFunc(out, func(a, b *Manifest) int { return cmp.Compare(b.ID, a.ID) })
	return out, nil
}

// WriteUncertain reports errors that can leave a remote write in flight.
func WriteUncertain(err error) bool {
	if err == nil {
		return false
	}
	var timeout interface{ Timeout() bool }
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &timeout) && timeout.Timeout())
}

// Save atomically saves a new manifest.
func (s *Store) Save(ctx context.Context, m *Manifest) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	next := *m
	next.Version = CurrentVersion
	next.ID++
	next.CreatedAt = time.Now()

	filename := filename(next.ID)

	var buf bytes.Buffer
	if err := next.WriteBinary(&buf); err != nil {
		return err
	}

	// Atomic Write of Manifest Blob
	if err := s.store.Put(ctx, filename, buf.Bytes()); err != nil {
		if WriteUncertain(err) {
			return errors.Join(ErrPublicationUnknown, err)
		}
		return err
	}

	// Atomic Update of CURRENT
	// S3: Strong consistency on overwrites
	// Local: Atomic rename in Create/Put
	if err := s.store.Put(ctx, CurrentFileName, []byte(filename)); err != nil {
		// A timeout may leave a remote write in flight even if a probe sees the old head.
		if WriteUncertain(err) {
			return errors.Join(ErrPublicationUnknown, err)
		}
		// A reply can be lost or directory sync can fail after replacement.
		// Reusing staging names is safe only while the prior head is intact.
		probe, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		head, probeErr := s.current(probe)
		if (probeErr == nil && head == m.ID) || (m.ID == 0 && errors.Is(probeErr, ErrNotFound)) {
			return err
		}
		return errors.Join(ErrPublicationUnknown, err, probeErr)
	}
	*m = next
	return nil
}

// DeleteVersion deletes the manifest file for the given version.
func (s *Store) DeleteVersion(ctx context.Context, versionID uint64) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	// Only binary format is written by Save(), so only delete .bin
	return s.store.Delete(ctx, filename(versionID))
}
