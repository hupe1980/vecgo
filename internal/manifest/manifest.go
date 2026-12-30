package manifest

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/streamio"
	"github.com/hupe1980/vecgo/model"
)

const (
	ManifestFileName = "MANIFEST"
	CurrentFileName  = "CURRENT"
	CurrentVersion   = 6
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
	Graph        bool
	HeaderCRC    uint32
	KeysCRC      uint32 // Physical graph key order, checked even on a lazy open.
	DirectoryCRC uint32
	HasPayload   bool
	Deleted      []uint32 // Sorted physical row numbers in this version.

	ID       model.SegmentID `json:"id"`
	Level    int             `json:"level"`
	RowCount uint32          `json:"row_count"`
	Path     string          `json:"path"` // Relative to data dir
	Size     int64           `json:"size"` // Size in bytes
	// MinID and MaxID track the range of primary keys in this segment.
	// Reopen checks both bounds against stored keys.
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

// A single damaged digit in an unchecked filename could silently select
// another valid publication. Cover the entire pointer before following it.
func encodeHead(id uint64) []byte {
	buf := make([]byte, 16)
	binary.LittleEndian.PutUint32(buf, binaryMagic)
	binary.LittleEndian.PutUint64(buf[4:], id)
	binary.LittleEndian.PutUint32(buf[12:], hash.CRC32C(buf[:12]))
	return buf
}

// A failed read or close after Open cannot establish absence.
func (s *Store) readControl(ctx context.Context, name string, limit int64) (data []byte, err error) {
	b, err := s.store.Open(ctx, name)
	if err != nil {
		if streamio.Only(err, func(cause error) bool { return errors.Is(cause, blobstore.ErrNotFound) }) {
			return nil, ErrNotFound
		}
		return nil, err
	}
	defer func() {
		if closeErr := b.Close(); closeErr != nil {
			err = errors.Join(err, closeErr)
			data = nil
		}
	}()
	if b.Size() < 1 || b.Size() > limit {
		return nil, ErrInvalidManifest
	}
	data = make([]byte, b.Size())
	n, err := b.ReadAt(ctx, data, 0)
	if err = streamio.Check(n, len(data), err); err != nil {
		if n != len(data) {
			err = errors.Join(ErrInvalidManifest, err)
		}
		return nil, err
	}
	return data, ctx.Err()
}

// A failed pointer update can leave a complete higher-numbered staging file.
func (s *Store) current(ctx context.Context) (uint64, error) {
	raw, err := s.readControl(ctx, CurrentFileName, 64)
	if err != nil {
		return 0, err
	}
	if len(raw) != 16 {
		// Format 5 and earlier used a bare manifest name.
		if _, err := versionID(string(raw)); err == nil {
			return 0, ErrIncompatibleFormat
		}
		return 0, ErrInvalidManifest
	}
	id := binary.LittleEndian.Uint64(raw[4:])
	if id == 0 || binary.LittleEndian.Uint32(raw) != binaryMagic || binary.LittleEndian.Uint32(raw[12:]) != hash.CRC32C(raw[:12]) {
		return 0, ErrInvalidManifest
	}
	return id, nil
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
	raw, err := s.readControl(ctx, filename(id), maxPayloadSize+16)
	if err != nil {
		return nil, fmt.Errorf("read manifest %d: %w", id, err)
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
	if errors.Is(err, ErrNotFound) {
		if id == head {
			return nil, fmt.Errorf("%w: CURRENT references missing version %d", ErrInvalidManifest, id)
		}
		return nil, ErrNotFound
	}
	return m, err
}

// Versions visits committed manifests newest first. A caller stopping at
// the head avoids a listing. Never infer retained IDs by subtracting one.
func (s *Store) Versions(ctx context.Context) iter.Seq2[*Manifest, error] {
	return func(yield func(*Manifest, error) bool) {
		latest, err := s.Load(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		head := latest.ID
		if !yield(latest, nil) {
			return
		}
		ids, err := s.olderIDs(ctx, head)
		if err != nil {
			yield(nil, err)
			return
		}
		for _, id := range ids {
			if err := ctx.Err(); err != nil {
				yield(nil, err)
				return
			}
			m, err := s.read(ctx, id)
			if errors.Is(err, ErrNotFound) {
				err = fmt.Errorf("%w: listed manifest %d is missing", ErrInvalidManifest, id)
			}
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(m, nil) {
				return
			}
		}
	}
}

func (s *Store) olderIDs(ctx context.Context, head uint64) ([]uint64, error) {
	files, err := s.store.List(ctx, ManifestFileName+"-")
	if err != nil {
		return nil, err
	}
	ids := make([]uint64, 0, len(files))
	for _, name := range files {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		id, err := versionID(name)
		if err != nil {
			return nil, fmt.Errorf("%w: unexpected manifest %q", ErrInvalidManifest, name)
		}
		if id <= head {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	slices.Reverse(ids)
	if len(ids) == 0 || ids[0] != head {
		return nil, fmt.Errorf("%w: head missing from listing", ErrInvalidManifest)
	}
	for i, id := range ids[1:] {
		if id == ids[i] {
			return nil, fmt.Errorf("%w: duplicate manifest %d", ErrInvalidManifest, id)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return ids[1:], nil
}

// At selects by publication ID. Clock adjustments can make timestamps nonmonotone.
func (s *Store) At(ctx context.Context, when time.Time) (*Manifest, error) {
	for m, err := range s.Versions(ctx) {
		if err != nil {
			return nil, err
		}
		if !m.CreatedAt.After(when) {
			return m, nil
		}
	}
	return nil, ErrNotFound
}

// WriteUncertain checks every cause. A non-timeout in a joined error
// cannot establish that the other requests have finished.
func WriteUncertain(err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	return hasTimeout(err)
}

func hasTimeout(err error) bool {
	for err != nil {
		if timeout, ok := err.(interface{ Timeout() bool }); ok && timeout.Timeout() {
			return true
		}
		if joined, ok := err.(interface{ Unwrap() []error }); ok {
			return slices.ContainsFunc(joined.Unwrap(), hasTimeout)
		}
		err = errors.Unwrap(err)
	}
	return false
}

// Save atomically saves a new manifest.
func (s *Store) Save(ctx context.Context, m *Manifest) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if m.ID == ^uint64(0) {
		return fmt.Errorf("%w: publication number exhausted", ErrInvalidManifest)
	}
	next := *m
	next.Version = CurrentVersion
	next.ID++
	next.CreatedAt = time.Now()

	filename := filename(next.ID)

	var buf bytes.Buffer
	if err := next.WriteBinary(&buf); err != nil {
		return err
	}

	if err := ctx.Err(); err != nil {
		return err
	}
	if err := s.store.Put(ctx, filename, buf.Bytes()); err != nil {
		if WriteUncertain(err) {
			return errors.Join(ErrPublicationUnknown, err)
		}
		return err
	}

	// Only an attempted write can leave publication uncertain.
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := s.store.Put(ctx, CurrentFileName, encodeHead(next.ID)); err != nil {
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

// CheckGap cross-checks the endpoints of a missing range in a retention
// inventory. A full history can contain millions of expired IDs. These
// probes catch contradictions but still require a complete store listing.
func (s *Store) CheckGap(ctx context.Context, newer, older uint64) error {
	if newer <= older {
		return ErrInvalidManifest
	}
	if newer-older == 1 {
		return ctx.Err()
	}
	if err := s.checkAbsent(ctx, newer-1); err != nil {
		return err
	}
	if newer-older > 2 {
		return s.checkAbsent(ctx, older+1)
	}
	return ctx.Err()
}

func (s *Store) checkAbsent(ctx context.Context, id uint64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	b, err := s.store.Open(ctx, filename(id))
	if err == nil {
		return errors.Join(fmt.Errorf("%w: listing omitted version %d", ErrInvalidManifest, id), b.Close())
	}
	if streamio.Only(err, func(cause error) bool { return errors.Is(cause, blobstore.ErrNotFound) }) {
		return ctx.Err()
	}
	return fmt.Errorf("check missing version %d: %w", id, err)
}
