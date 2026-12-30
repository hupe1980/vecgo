package bitset

import (
	"sync"
	"sync/atomic"
	"testing"
)

func TestBoundaries(t *testing.T) {
	b := New(0)
	positions := []uint32{0, 1, 63, 64, blockBits - 1, blockBits, 2*blockBits + 3}
	for _, i := range positions {
		b.Set(i)
		b.Grow(i + 1)
		if b.Test(i) || b.TestAndSet(i) || !b.TestAndSet(i) || !b.Test(i) {
			t.Fatalf("set %d", i)
		}
		b.Unset(i)
		if b.Test(i) {
			t.Fatalf("clear %d", i)
		}
		b.Set(i)
	}
	b.Grow(1)
	for _, i := range positions {
		if !b.Test(i) {
			t.Fatalf("lost %d after growth", i)
		}
	}
}

func TestConcurrentGrowth(t *testing.T) {
	var b BitSet
	b.Grow(129)
	var first atomic.Int32
	var wg sync.WaitGroup
	for i := range uint32(64) {
		wg.Go(func() {
			j := i + (i%8)*blockBits
			b.Grow(j + 1)
			b.Set(j)
			if !b.TestAndSet(128) {
				first.Add(1)
			}
			b.Set(i)
		})
	}
	wg.Wait()
	if first.Load() != 1 {
		t.Fatalf("first transitions %d", first.Load())
	}
	for i := range uint32(64) {
		if !b.Test(i) || !b.Test(i+(i%8)*blockBits) {
			t.Fatalf("lost bit for worker %d", i)
		}
	}
}
