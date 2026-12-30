package bitset

import "sync/atomic"

const blockBits = 1 << 16

type block [blockBits / 64]atomic.Uint64

// BitSet supports concurrent growth and atomic changes to individual bits.
// The zero value is empty. Grow before writing a newly assigned ordinal.
type BitSet struct {
	blocks atomic.Pointer[[]*block]
	size   atomic.Uint32
}

func New(size uint32) *BitSet {
	b := new(BitSet)
	b.Grow(size)
	return b
}

// Grow publishes the complete directory before increasing the visible size.
func (b *BitSet) Grow(size uint32) {
	for current := b.size.Load(); current < size; current = b.size.Load() {
		need := int((size-1)/blockBits) + 1
		prev := b.blocks.Load()
		if prev == nil || len(*prev) < need {
			next := make([]*block, need)
			if prev != nil {
				copy(next, *prev)
			}
			for i := need - 1; i >= 0 && next[i] == nil; i-- {
				next[i] = new(block)
			}
			if !b.blocks.CompareAndSwap(prev, &next) {
				continue
			}
		}
		if b.size.CompareAndSwap(current, size) {
			return
		}
	}
}

func (b *BitSet) word(i uint32) (*atomic.Uint64, uint64) {
	if i >= b.size.Load() {
		return nil, 0
	}
	block := (*b.blocks.Load())[i/blockBits]
	return &block[i%blockBits/64], uint64(1) << (i % 64)
}

func (b *BitSet) Test(i uint32) bool {
	w, mask := b.word(i)
	return w != nil && w.Load()&mask != 0
}

func (b *BitSet) Set(i uint32) { b.TestAndSet(i) }

// TestAndSet returns the previous bit value. Out-of-range writes are ignored.
func (b *BitSet) TestAndSet(i uint32) bool {
	w, mask := b.word(i)
	return w != nil && w.Or(mask)&mask != 0
}

func (b *BitSet) Unset(i uint32) {
	if w, mask := b.word(i); w != nil {
		w.And(^mask)
	}
}
