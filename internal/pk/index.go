// Package pk maps live IDs to physical rows. The engine serializes mutations
// and pins pages for readers that outlive its lock.
package pk

import (
	"cmp"
	"iter"
	"slices"

	"github.com/hupe1980/vecgo/model"
)

const pageSize = 256

type page struct {
	base model.ID
	pins int
	live int
	rows [pageSize]model.Location
}

// Index is protected by the owning engine's lock. A zero segment ID means
// absent. Only occupied pages exist, including after a sparse recovery.
type Index struct {
	pages map[model.ID]*page
	count int
}

func New() *Index             { return &Index{pages: make(map[model.ID]*page)} }
func (idx *Index) Count() int { return idx.count }

func (idx *Index) Get(id model.ID) (model.Location, bool) {
	p := idx.pages[id/pageSize]
	if p == nil {
		return model.Location{}, false
	}
	loc := p.rows[id%pageSize]
	return loc, loc.SegmentID != 0
}

// writable copies each pinned page at most once between snapshots.
func (idx *Index) writable(key model.ID, p *page) *page {
	if p == nil {
		p = &page{base: key * pageSize}
		idx.pages[key] = p
	} else if p.pins > 0 {
		p = &page{base: p.base, live: p.live, rows: p.rows}
		idx.pages[key] = p
	}
	return p
}

// Upsert reports whether the ID already existed.
func (idx *Index) Upsert(id model.ID, loc model.Location) bool {
	if id == 0 || loc.SegmentID == 0 {
		panic("pk: reserved ID")
	}
	key := id / pageSize
	p := idx.writable(key, idx.pages[key])
	exists := p.rows[id%pageSize].SegmentID != 0
	if !exists {
		p.live++
		idx.count++
	}
	p.rows[id%pageSize] = loc
	return exists
}

func (idx *Index) Delete(id model.ID) {
	key := id / pageSize
	p := idx.pages[key]
	if p == nil || p.rows[id%pageSize].SegmentID == 0 {
		return
	}
	idx.count--
	if p.live == 1 {
		delete(idx.pages, key)
		return
	}
	p = idx.writable(key, p)
	p.live--
	p.rows[id%pageSize] = model.Location{}
}

// View owns the page pointers needed for one scan. Pin and Release require
// the engine write lock. Iteration reads only immutable bases and rows.
type View []*page

func (idx *Index) Pin() View {
	v := make(View, 0, len(idx.pages))
	for _, p := range idx.pages {
		p.pins++
		v = append(v, p)
	}
	return v
}
func (v View) Release() {
	for _, p := range v {
		p.pins--
	}
}

func (v View) All() iter.Seq2[model.ID, model.Location] {
	return func(yield func(model.ID, model.Location) bool) {
		slices.SortFunc(v, func(a, b *page) int { return cmp.Compare(a.base, b.base) })
		for _, p := range v {
			for i := range p.rows {
				loc := p.rows[i]
				if loc.SegmentID != 0 && !yield(p.base+model.ID(i), loc) {
					return
				}
			}
		}
	}
}
