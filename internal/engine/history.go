package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/model"
)

// VersionInfo describes committed rows and physical segments in one manifest.
type VersionInfo struct {
	ID           uint64
	CreatedAt    time.Time
	RowCount     int
	SegmentCount int
}

// ListVersions serializes with publication and cleanup without blocking inserts.
func (e *Engine) ListVersions(ctx context.Context, limit int) ([]VersionInfo, error) {
	if limit < 0 {
		return nil, fmt.Errorf("%w: negative version limit", ErrInvalidArgument)
	}
	if err := e.lockMaintenance(ctx); err != nil {
		return nil, err
	}
	defer e.endMaintenance()
	var versions []VersionInfo
	err := e.visitHistory(ctx, func(_ *manifest.Manifest, info VersionInfo) (bool, error) {
		versions = append(versions, info)
		return len(versions) != limit, nil
	})
	if err != nil {
		return nil, err
	}
	return versions, nil
}

// visitHistory holds the maintenance slot. The most recent pair of manifests
// suffices to check a shared segment's identity and deletion history.
func (e *Engine) visitHistory(ctx context.Context, visit func(*manifest.Manifest, VersionInfo) (bool, error)) error {
	if e.closed.Load() {
		return ErrClosed
	}
	if e.publicationUnknown.Load() {
		return ErrPublicationUnknown
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	var newer *manifest.Manifest
	type occurrence struct {
		version uint64
		slot    int
	}
	seen := make(map[model.SegmentID]occurrence)
	for m, err := range manifest.NewStore(e.store).Versions(ctx) {
		if errors.Is(err, manifest.ErrNotFound) {
			if e.manifest.ID == 0 {
				return ctx.Err()
			}
			return fmt.Errorf("%w: CURRENT disappeared", ErrCorrupt)
		}
		if err != nil {
			return manifestError(err)
		}
		if m.Dim != e.dim || m.Metric != e.metric.String() || m.NextSegmentID == 0 {
			return ErrCorrupt
		}
		if newer == nil {
			if !e.readOnly && !samePublication(e.manifest, m) {
				return fmt.Errorf("%w: writer and published head disagree", ErrCorrupt)
			}
		} else if m.NextSegmentID > newer.NextSegmentID || m.MaxID > newer.MaxID || m.MaxLSN > newer.MaxLSN {
			return fmt.Errorf("%w: publication watermarks regressed", ErrCorrupt)
		}
		info := VersionInfo{ID: m.ID, CreatedAt: m.CreatedAt, SegmentCount: len(m.Segments)}
		for i, seg := range m.Segments {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !validDescriptor(m, seg) {
				return fmt.Errorf("%w: invalid segment %d in version %d", ErrCorrupt, seg.ID, m.ID)
			}
			if last, ok := seen[seg.ID]; ok {
				if newer == nil || last.version != newer.ID || last.version == m.ID {
					return fmt.Errorf("%w: repeated or reintroduced segment %d", ErrCorrupt, seg.ID)
				}
				next := newer.Segments[last.slot]
				if !sameSegment(seg, next) || !includesDeletes(next.Deleted, seg.Deleted) {
					return fmt.Errorf("%w: segment %d changed across publications", ErrCorrupt, seg.ID)
				}
			}
			seen[seg.ID] = occurrence{m.ID, i}
			live := int64(seg.RowCount) - int64(len(seg.Deleted))
			if live < 0 || live > int64(math.MaxInt-info.RowCount) {
				return ErrCorrupt
			}
			info.RowCount += int(live)
		}
		if uint64(info.RowCount) > m.MaxID {
			return ErrCorrupt
		}
		more, err := visit(m, info)
		if err != nil {
			return err
		}
		if !more {
			break
		}
		newer = m
	}
	return ctx.Err()
}

// A segment may be flushed after a newer ID was used for compaction.
func validDescriptor(m *manifest.Manifest, seg manifest.SegmentInfo) bool {
	return seg.ID > 0 && seg.ID < m.NextSegmentID && seg.Path == fmt.Sprintf("segment_%d.bin", seg.ID) &&
		seg.RowCount > 0 && seg.Size > 0 && seg.MinID > 0 && seg.MinID <= seg.MaxID && uint64(seg.MaxID) <= m.MaxID &&
		(seg.HasPayload || seg.DirectoryCRC == 0) && (seg.Graph || seg.KeysCRC == 0)
}

func sameSegment(a, b manifest.SegmentInfo) bool {
	return a.ID == b.ID && a.Path == b.Path && a.Level == b.Level && a.Size == b.Size &&
		a.RowCount == b.RowCount && a.MinID == b.MinID && a.MaxID == b.MaxID &&
		a.HasPayload == b.HasPayload && a.Graph == b.Graph && a.HeaderCRC == b.HeaderCRC &&
		a.DirectoryCRC == b.DirectoryCRC && a.KeysCRC == b.KeysCRC
}

func samePublication(a, b *manifest.Manifest) bool {
	return a.ID == b.ID && a.CreatedAt.Equal(b.CreatedAt) && a.MaxID == b.MaxID &&
		a.MaxLSN == b.MaxLSN && a.NextSegmentID == b.NextSegmentID &&
		slices.EqualFunc(a.Segments, b.Segments, func(x, y manifest.SegmentInfo) bool {
			return sameSegment(x, y) && slices.Equal(x.Deleted, y.Deleted)
		})
}

// Both deletion sets are sorted and unique. Rows can only disappear.
func includesDeletes(newer, older []uint32) bool {
	for _, row := range older {
		for len(newer) > 0 && newer[0] < row {
			newer = newer[1:]
		}
		if len(newer) == 0 || newer[0] != row {
			return false
		}
		newer = newer[1:]
	}
	return true
}
