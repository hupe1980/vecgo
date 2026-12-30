package engine

import (
	"math/bits"
	"slices"

	"github.com/hupe1980/vecgo/model"
)

// Active row IDs include a shard prefix. Only allocate occupied words.
// Ranking holds the engine read lock through eligibility checks. Each
// historical handle reconstructs its own set from the published rows.
type deletedRows struct {
	words map[uint32]uint64
	count int
}

func (d *deletedRows) Matches(row uint32) bool {
	return d == nil || d.words[row>>6]&(1<<(row&63)) == 0
}

func (d *deletedRows) size() int {
	if d == nil {
		return 0
	}
	return d.count
}

func (d *deletedRows) rows() []uint32 {
	if d == nil {
		return nil
	}
	out := make([]uint32, 0, d.count)
	for word, mask := range d.words {
		for mask != 0 {
			out = append(out, word<<6|uint32(bits.TrailingZeros64(mask)))
			mask &= mask - 1
		}
	}
	slices.Sort(out)
	return out
}

// Called during recovery or under the writer lock.
func (e *Engine) markDeleted(id model.SegmentID, row uint32) {
	d := e.tombstones[id]
	if d == nil {
		d = &deletedRows{words: make(map[uint32]uint64)}
		e.tombstones[id] = d
	}
	word, bit := row>>6, uint64(1)<<(row&63)
	if old := d.words[word]; old&bit == 0 {
		d.words[word] = old | bit
		d.count++
	}
}
