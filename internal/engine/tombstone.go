package engine

import (
	"slices"
	"sync"

	"github.com/hupe1980/vecgo/internal/segment"
)

// VersionedTombstones stores the earliest deletion sequence per physical row.
// Active row numbers pack a shard into the high bits, so use sparse storage.
type VersionedTombstones struct {
	mu      sync.RWMutex
	deleted map[uint32]uint64
}

func NewVersionedTombstones(_ int) *VersionedTombstones { return &VersionedTombstones{} }

func (v *VersionedTombstones) MarkDeleted(row uint32, lsn uint64) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.deleted == nil {
		v.deleted = make(map[uint32]uint64)
	}
	if prev, ok := v.deleted[row]; !ok || lsn < prev {
		v.deleted[row] = lsn
	}
}

func (v *VersionedTombstones) IsDeleted(row uint32, lsn uint64) bool {
	v.mu.RLock()
	at, ok := v.deleted[row]
	v.mu.RUnlock()
	return ok && at <= lsn
}

func (v *VersionedTombstones) rows(lsn uint64) []uint32 {
	v.mu.RLock()
	defer v.mu.RUnlock()
	out := make([]uint32, 0, len(v.deleted))
	for row, at := range v.deleted {
		if at <= lsn {
			out = append(out, row)
		}
	}
	slices.Sort(out)
	return out
}

func (v *VersionedTombstones) Count(lsn uint64) int {
	v.mu.RLock()
	defer v.mu.RUnlock()
	n := 0
	for _, at := range v.deleted {
		if at <= lsn {
			n++
		}
	}
	return n
}

type TombstoneFilter struct {
	vt  *VersionedTombstones
	lsn uint64
}

func (tf *TombstoneFilter) Matches(row uint32) bool { return !tf.vt.IsDeleted(row, tf.lsn) }
func (tf *TombstoneFilter) MatchesBatch(ids []uint32, out []bool) {
	for i, row := range ids {
		out[i] = tf.Matches(row)
	}
}
func (tf *TombstoneFilter) MatchesBlock(map[string]segment.FieldStats) bool { return true }
func (tf *TombstoneFilter) AsBitmap() segment.Bitmap                        { return nil }
func (e *Engine) acquireTombstoneFilter(v *VersionedTombstones, lsn uint64) segment.Filter {
	v.mu.RLock()
	empty := len(v.deleted) == 0
	v.mu.RUnlock()
	if empty {
		return nil
	}
	return &TombstoneFilter{v, lsn}
}
