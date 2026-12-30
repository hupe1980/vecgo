package engine

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/internal/segment/memtable"
	"github.com/hupe1980/vecgo/model"
)

func (e *Engine) writable(ctx context.Context) error {
	if e.closed.Load() {
		return ErrClosed
	}
	if e.readOnly {
		return ErrReadOnly
	}
	if e.publicationUnknown.Load() {
		return ErrPublicationUnknown
	}
	return ctx.Err()
}

func (e *Engine) beginMaintenance(ctx context.Context) error {
	if err := e.writable(ctx); err != nil {
		return err
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-e.closeCh:
		return ErrClosed
	case e.maintenance <- struct{}{}:
		return nil
	}
}
func (e *Engine) endMaintenance() { <-e.maintenance }

// publish runs under the maintenance and writer locks.
func (e *Engine) publish(ctx context.Context, next *manifest.Manifest) error {
	err := manifest.NewStore(e.store).Save(ctx, next)
	if errors.Is(err, ErrPublicationUnknown) {
		e.publicationUnknown.Store(true)
	}
	return err
}

// Commit keeps the active table intact until all writes, including CURRENT,
// succeed. Retry failures before publication on this handle. If the result
// is ErrPublicationUnknown, reopen and inspect the published state first.
func (e *Engine) Commit(ctx context.Context) (err error) {
	start := time.Now()
	var count int
	var size uint64
	defer func() { e.metrics.OnFlush(time.Since(start), count, size, err) }()
	if err := e.beginMaintenance(ctx); err != nil {
		return err
	}
	defer e.endMaintenance()
	e.mu.Lock()
	defer e.mu.Unlock()
	if err = e.writable(ctx); err != nil {
		return err
	}
	snap := e.current.Load()
	active := snap.active
	count = int(active.RowCount())
	if count == 0 && !e.dirtyDeletes {
		return nil
	}
	if e.logger != nil {
		e.logger.Info("Flush started", "segmentID", active.ID(), "rowCount", count)
	}

	next := *e.manifest
	next.Segments = slices.Clone(next.Segments)
	next.MaxID = e.nextID.Load()
	next.MaxLSN = e.lsn.Load() + 1
	if e.dirtyDeletes {
		for i, info := range next.Segments {
			next.Segments[i].Deleted = e.tombstones[info.ID].rows(next.MaxLSN)
		}
	}
	var out *stagedSegment
	var fresh *memtable.MemTable
	if count > 0 {
		// Build before allocating the next table to avoid rotating on a failed write.
		out, err = e.buildSegment(ctx, active.ID(), 0, []segment.Segment{active}, nil)
		if err != nil {
			return err
		}
		if out != nil {
			defer out.release()
			size = uint64(out.info.Size)
			next.Segments = append(next.Segments, out.info)
		}
		fresh, err = memtable.New(ctx, next.NextSegmentID, e.dim, e.metric, e.resourceController)
		if err != nil {
			return err
		}
		next.NextSegmentID++
	}
	if err = e.publish(ctx, &next); err != nil {
		if fresh != nil {
			fresh.DecRef()
		}
		return err
	}
	e.dirtyDeletes = false
	e.install(&next, out, fresh, nil)
	if e.logger != nil {
		e.logger.Info("Flush completed", "segmentID", active.ID(), "rowCount", count)
	}
	if out != nil {
		select {
		case e.compactionCh <- struct{}{}:
		default:
		}
	}
	return nil
}

// install runs under mu after durable publication. All fallible I/O has finished.
func (e *Engine) install(next *manifest.Manifest, out *stagedSegment, fresh *memtable.MemTable, retired []model.SegmentID) {
	prev := e.current.Load()
	snap := prev.Clone()
	lsn := e.lsn.Add(1)
	if fresh != nil {
		delete(e.tombstones, snap.active.ID())
		snap.active.DecRef()
		snap.active = fresh
		e.tombstones[fresh.ID()] = NewVersionedTombstones(0)
	}
	for _, id := range retired {
		snap.segments[id].DecRef()
		delete(snap.segments, id)
		delete(e.tombstones, id)
	}
	if out != nil {
		sid := out.info.ID
		snap.segments[sid] = NewRefCountedSegment(out.seg)
		out.seg = nil // ownership transferred to the snapshot
		vt := NewVersionedTombstones(0)
		for row, id := range out.ids {
			// A delete during compaction belongs to the live view only until commit.
			if _, ok := e.pkIndex.Get(id, lsn); !ok {
				vt.MarkDeleted(uint32(row), lsn)
				continue
			}
			e.pkIndex.Upsert(id, model.Location{SegmentID: sid, RowID: model.RowID(row)}, lsn)
		}
		e.tombstones[sid] = vt
	}
	snap.RebuildSorted()
	e.manifest = next
	e.current.Store(snap)
	prev.DecRef()
}

// Vacuum is the only collector. The host coordinates it with external readers.
// Remove expired manifests before deleting any of the objects they reference.
func (e *Engine) Vacuum(ctx context.Context) error {
	if err := e.beginMaintenance(ctx); err != nil {
		return err
	}
	defer e.endMaintenance()
	if err := e.writable(ctx); err != nil {
		return err
	}
	p := e.retentionPolicy
	if p == (RetentionPolicy{}) || e.manifest.ID == 0 {
		return nil
	}
	store := manifest.NewStore(e.store)
	versions, err := store.ListVersions(ctx)
	if err != nil {
		return err
	}
	slices.SortFunc(versions, func(a, b *manifest.Manifest) int { return cmp.Compare(b.ID, a.ID) })
	if len(versions) == 0 || versions[0].ID != e.manifest.ID {
		return fmt.Errorf("%w: current version changed", ErrCorrupt)
	}
	cutoff := time.Now().Add(-p.KeepDuration)
	kept := make(map[model.SegmentID]bool)
	for i, m := range versions {
		if i == 0 || i < p.KeepVersions || (p.KeepDuration > 0 && !m.CreatedAt.Before(cutoff)) {
			for _, seg := range m.Segments {
				kept[seg.ID] = true
			}
			continue
		}
		if err := store.DeleteVersion(ctx, m.ID); err != nil {
			return err
		}
	}
	// A failed object deletion can outlive the expired manifest. Recompute
	// reachability on retry. Only collect canonical names allocated by this index.
	names, err := e.store.List(ctx, "segment_")
	if err != nil {
		return err
	}
	for _, name := range names {
		body, ok := strings.CutPrefix(name, "segment_")
		if !ok {
			continue
		}
		digits, ext, ok := strings.Cut(body, ".")
		if !ok || (ext != "bin" && ext != "payload") {
			continue
		}
		n, err := strconv.ParseUint(digits, 10, 32)
		if err != nil || n == 0 || n >= uint64(e.manifest.NextSegmentID) || strconv.FormatUint(n, 10) != digits || kept[model.SegmentID(n)] {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := e.store.Delete(ctx, name); err != nil && !errors.Is(err, blobstore.ErrNotFound) {
			return err
		}
	}
	return nil
}
