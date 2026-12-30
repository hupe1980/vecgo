package engine

import (
	"context"
	"errors"
	"math"
	"slices"
	"time"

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
	return e.lockMaintenance(ctx)
}

func (e *Engine) lockMaintenance(ctx context.Context) error {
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

// On reopen the active table starts at the persisted cursor. A rotation
// or a new compacted segment must skip that slot and leave a successor.
func (e *Engine) nextSegmentID() model.SegmentID {
	id := e.manifest.NextSegmentID
	if id == e.current.Load().active.ID() && id < math.MaxUint64 {
		id++
	}
	return id
}

// Commit keeps the active table intact until all writes, including CURRENT,
// succeed. Retry failures before publication on this handle. If the result
// is ErrPublicationUnknown, reopen and inspect the published state first.
func (e *Engine) Commit(ctx context.Context) error {
	_, err := e.CommitVersion(ctx)
	return err
}

// CommitVersion captures the head while publication is serialized. A
// concurrent writer can advance it before the flush callback returns.
func (e *Engine) CommitVersion(ctx context.Context) (version uint64, err error) {
	start := time.Now()
	var count int
	var size uint64
	defer func() { e.metrics.OnFlush(time.Since(start), count, size, err) }()
	if err := e.beginMaintenance(ctx); err != nil {
		return 0, err
	}
	defer e.endMaintenance()
	e.mu.Lock()
	defer e.mu.Unlock()
	if err = e.writable(ctx); err != nil {
		return 0, err
	}
	snap := e.current.Load()
	active := snap.active
	count = int(active.RowCount())
	if count == 0 && !e.dirtyDeletes {
		return e.manifest.ID, nil
	}
	if e.logger != nil {
		e.logger.Info("Flush started", "segmentID", active.ID(), "rowCount", count)
	}

	next := *e.manifest
	if count > 0 {
		next.NextSegmentID = e.nextSegmentID()
	}
	if next.ID == math.MaxUint64 || e.lsn.Load() == math.MaxUint64 || count > 0 && next.NextSegmentID == math.MaxUint64 {
		return 0, ErrIDExhausted
	}
	next.Segments = slices.Clone(next.Segments)
	next.MaxID = e.lastID
	next.MaxLSN = e.lsn.Load() + 1
	if e.dirtyDeletes {
		for i, info := range next.Segments {
			next.Segments[i].Deleted = e.tombstones[info.ID].rows()
		}
	}
	var out *stagedSegment
	var fresh *memtable.MemTable
	if count > 0 {
		// Admit the replacement before creating any staging objects.
		fresh, err = memtable.New(ctx, next.NextSegmentID, e.dim, e.metric, e.resourceController)
		if err != nil {
			return 0, err
		}
		out, err = e.buildSegment(ctx, active.ID(), 0, []segment.Segment{active}, nil)
		if err != nil {
			fresh.DecRef()
			return 0, err
		}
		if out != nil {
			defer out.release()
			size = uint64(out.info.Size)
			next.Segments = append(next.Segments, out.info)
		}
		next.NextSegmentID++
	}
	if err = e.publish(ctx, &next); err != nil {
		if fresh != nil {
			fresh.DecRef()
		}
		return 0, err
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
	return next.ID, nil
}

// install runs under mu after durable publication. All fallible I/O has finished.
func (e *Engine) install(next *manifest.Manifest, out *stagedSegment, fresh *memtable.MemTable, retired []model.SegmentID) {
	prev := e.current.Load()
	snap := prev.Clone()
	e.lsn.Add(1)
	if fresh != nil {
		delete(e.tombstones, snap.active.ID())
		snap.active.DecRef()
		snap.active = fresh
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
		for row, id := range out.ids {
			// A delete during compaction belongs to the live view only until commit.
			if _, ok := e.pkIndex.Get(id); !ok {
				e.markDeleted(sid, uint32(row))
				continue
			}
			e.pkIndex.Upsert(id, model.Location{SegmentID: sid, RowID: model.RowID(row)})
		}
	}
	snap.RebuildSorted()
	e.manifest = next
	e.current.Store(snap)
	prev.DecRef()
}
