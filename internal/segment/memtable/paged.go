package memtable

import "sync/atomic"

const pageSize = 256

// A shard has one writer under its mutex. Publish the element count last.
// Existing page pointers and published elements never change, so a scan
// can read the original rows while the writer appends more.
type column[T any] struct {
	pages atomic.Pointer[[]*[pageSize]T]
	count atomic.Uint64
}

func (c *column[T]) Count() uint64 { return c.count.Load() }

func (c *column[T]) Get(row uint32) (T, bool) {
	if uint64(row) >= c.count.Load() {
		var zero T
		return zero, false
	}
	return (*c.pages.Load())[row/pageSize][row%pageSize], true
}

func (c *column[T]) Append(value T) {
	n := c.count.Load()
	pages := c.pages.Load()
	if n%pageSize == 0 {
		var next []*[pageSize]T
		if pages != nil {
			next = *pages
		}
		next = append(next, new([pageSize]T))
		pages = &next
		c.pages.Store(pages)
	}
	(*pages)[n/pageSize][n%pageSize] = value
	c.count.Store(n + 1)
}
