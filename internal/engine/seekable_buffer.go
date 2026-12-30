package engine

import (
	"io"
	"slices"
)

// segmentBuffer builds an immutable object in memory. Writers seek back to
// replace the placeholder header once offsets and checksums are known.
type segmentBuffer struct {
	data []byte
	pos  int
}

func (b *segmentBuffer) Grow(n int) { b.data = slices.Grow(b.data, n) }

func (b *segmentBuffer) Write(p []byte) (int, error) {
	n := copy(b.data[b.pos:], p)
	b.data = append(b.data, p[n:]...)
	b.pos += len(p)
	return len(p), nil
}

func (b *segmentBuffer) Seek(off int64, whence int) (int64, error) {
	switch whence {
	case io.SeekStart:
	case io.SeekCurrent:
		off += int64(b.pos)
	case io.SeekEnd:
		off += int64(len(b.data))
	default:
		return 0, io.ErrUnexpectedEOF
	}
	if off < 0 || off > int64(len(b.data)) {
		return 0, io.ErrUnexpectedEOF
	}
	b.pos = int(off)
	return off, nil
}
