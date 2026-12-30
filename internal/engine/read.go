package engine

import "context"

// A reader starts under mu to resolve live IDs and rank candidates. Once the
// physical rows are fixed it can keep just the snapshot for the final fetch.
type readView struct {
	engine *Engine
	snap   *Snapshot
	pinned bool
}

func (e *Engine) beginRead(ctx context.Context) (readView, error) {
	if err := ctx.Err(); err != nil {
		return readView{}, err
	}
	e.mu.RLock()
	if err := ctx.Err(); err != nil {
		e.mu.RUnlock()
		return readView{}, err
	}
	if e.closed.Load() {
		e.mu.RUnlock()
		return readView{}, ErrClosed
	}
	return readView{engine: e, snap: e.current.Load()}, nil
}

// After detach, use only captured locations and the retained snapshot.
func (v *readView) detach() {
	v.engine.pin(v.snap)
	v.pinned = true
	v.engine.mu.RUnlock()
}

func (v *readView) release() {
	if v.pinned {
		v.engine.unpin(v.snap)
	} else {
		v.engine.mu.RUnlock()
	}
}

// Caller holds mu for reading or writing. Register before allowing a
// publication to move the files out of the current manifest.
func (e *Engine) pin(snap *Snapshot) {
	snap.IncRef()
	e.pinsMu.Lock()
	if e.readPins == nil {
		e.readPins = make(map[*Snapshot]int)
	}
	e.readPins[snap]++
	e.pinsMu.Unlock()
}

func (e *Engine) unpin(snap *Snapshot) {
	// Closing a blob can call the storage adapter. Keep the files registered
	// through that call without holding either engine lock.
	snap.DecRef()
	e.pinsMu.Lock()
	defer e.pinsMu.Unlock()
	e.readPins[snap]--
	if e.readPins[snap] == 0 {
		delete(e.readPins, snap)
	}
	if len(e.readPins) == 0 && e.current.Load() == nil {
		e.closeCache()
	}
}
