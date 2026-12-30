package engine

import (
	"context"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hupe1980/vecgo/internal/manifest"
	"github.com/hupe1980/vecgo/model"
)

// VacuumPreview describes the latest publication and the files below its
// allocation watermark. It owns its results and cannot be submitted for execution.
type VacuumPreview struct {
	GeneratedAt time.Time
	Head        uint64
	Versions    []VersionRetention // Newest first.
	Files       []FileRetention    // Segment and payload objects, ordered by name.
}

// VersionRetention records all applicable retention rules.
type VersionRetention struct {
	ID                               uint64
	CreatedAt                        time.Time
	Current, ByCount, ByAge, KeepAll bool
}

// Reclaimable reports whether the manifest would be removed.
func (v VersionRetention) Reclaimable() bool {
	return !v.Current && !v.ByCount && !v.ByAge && !v.KeepAll
}

// FileRetention counts references from retained versions and active reads on this handle.
type FileRetention struct {
	Name       string
	References int
	Pins       int
	KeepAll    bool
}

// Reclaimable reports whether this file would be removed.
func (f FileRetention) Reclaimable() bool { return !f.KeepAll && f.References == 0 && f.Pins == 0 }

// PreviewVacuum serializes with publication and shutdown, including on read-only handles.
func (e *Engine) PreviewVacuum(ctx context.Context, p RetentionPolicy) (VacuumPreview, error) {
	if p.KeepVersions < 0 || p.KeepDuration < 0 {
		return VacuumPreview{}, ErrInvalidArgument
	}
	if err := e.lockMaintenance(ctx); err != nil {
		return VacuumPreview{}, err
	}
	defer e.endMaintenance()
	return e.planVacuum(ctx, p, time.Now())
}

// Vacuum plans before deleting and always removes expired manifests first.
// A later run also sees objects left behind after an interrupted deletion.
func (e *Engine) Vacuum(ctx context.Context) error {
	if err := e.beginMaintenance(ctx); err != nil {
		return err
	}
	defer e.endMaintenance()
	if err := e.writable(ctx); err != nil {
		return err
	}
	if e.retentionPolicy == (RetentionPolicy{}) {
		return nil
	}
	plan, err := e.planVacuum(ctx, e.retentionPolicy, time.Now())
	if err != nil {
		return err
	}
	store := manifest.NewStore(e.store)
	for _, v := range plan.Versions {
		if !v.Reclaimable() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := store.DeleteVersion(ctx, v.ID); err != nil {
			return err
		}
	}
	for _, f := range plan.Files {
		if !f.Reclaimable() {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := e.store.Delete(ctx, f.Name); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) planVacuum(ctx context.Context, p RetentionPolicy, now time.Time) (VacuumPreview, error) {
	var empty VacuumPreview
	plan := VacuumPreview{GeneratedAt: now}
	cutoff := now.Add(-p.KeepDuration)
	keepAll := p == (RetentionPolicy{})
	store := manifest.NewStore(e.store)
	var files map[string]int
	err := e.visitHistory(ctx, func(m *manifest.Manifest, info VersionInfo) (bool, error) {
		if plan.Head == 0 {
			plan.Head = m.ID
			var err error
			files, err = e.vacuumFiles(ctx, &plan, m.NextSegmentID, keepAll)
			if err != nil {
				return false, err
			}
		}
		i := len(plan.Versions)
		if i > 0 {
			if err := store.CheckGap(ctx, plan.Versions[i-1].ID, info.ID); err != nil {
				return false, manifestError(err)
			}
		}
		v := VersionRetention{
			ID: info.ID, CreatedAt: info.CreatedAt, Current: i == 0, KeepAll: keepAll,
			ByCount: i < p.KeepVersions, ByAge: p.KeepDuration > 0 && !info.CreatedAt.Before(cutoff),
		}
		plan.Versions = append(plan.Versions, v)
		for _, seg := range m.Segments {
			if err := plan.reference(files, seg.Path, !v.Reclaimable()); err != nil {
				return false, err
			}
			if seg.HasPayload {
				if err := plan.reference(files, fmt.Sprintf("segment_%d.payload", seg.ID), !v.Reclaimable()); err != nil {
					return false, err
				}
			}
		}
		return true, nil
	})
	if err != nil {
		return empty, err
	}
	if plan.Head == 0 {
		return plan, nil
	}
	if err := store.CheckGap(ctx, plan.Versions[len(plan.Versions)-1].ID, 0); err != nil {
		return empty, manifestError(err)
	}
	id, err := store.Head(ctx)
	if err != nil {
		return empty, manifestError(err)
	}
	if id != plan.Head {
		return empty, fmt.Errorf("%w: CURRENT changed during listing", ErrCorrupt)
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	return plan, nil
}

func (e *Engine) vacuumFiles(ctx context.Context, plan *VacuumPreview, watermark model.SegmentID, keepAll bool) (map[string]int, error) {
	names, err := e.store.List(ctx, "segment_")
	if err != nil {
		return nil, err
	}
	slices.Sort(names)
	pins := make(map[model.SegmentID]int)
	e.pinsMu.Lock()
	for snap, count := range e.readPins {
		for id := range snap.segments {
			pins[id] += count
		}
	}
	e.pinsMu.Unlock()

	files := make(map[string]int, len(names))
	for _, name := range names {
		id, ok := segmentFileID(name)
		if !ok || id >= watermark {
			continue
		}
		if _, exists := files[name]; exists {
			return nil, fmt.Errorf("%w: duplicate object %s", ErrCorrupt, name)
		}
		files[name] = len(plan.Files)
		plan.Files = append(plan.Files, FileRetention{Name: name, Pins: pins[id], KeepAll: keepAll})
	}

	return files, nil
}

func (p *VacuumPreview) reference(files map[string]int, name string, retained bool) error {
	i, ok := files[name]
	if !ok {
		return fmt.Errorf("%w: missing %s", ErrCorrupt, name)
	}
	if retained {
		p.Files[i].References++
	}
	return nil
}

func segmentFileID(name string) (model.SegmentID, bool) {
	body, ok := strings.CutPrefix(name, "segment_")
	digits, ext, _ := strings.Cut(body, ".")
	if !ok || (ext != "bin" && ext != "payload") {
		return 0, false
	}
	n, err := strconv.ParseUint(digits, 10, 64)
	return model.SegmentID(n), err == nil && n != 0 && strconv.FormatUint(n, 10) == digits
}
