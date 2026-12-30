package segment

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/streamio"
)

// ErrCorrupt marks inconsistent bytes from an immutable object.
var ErrCorrupt = errors.New("data corruption detected")

// Each physical row records the cumulative end of its body and the CRC32C
// of that body. The version manifest covers the directory as a whole.
const PayloadEntrySize = 12

type Payload struct {
	blob      blobstore.Blob
	directory []byte
}

// PayloadMode records sidecar presence independently of the manifest.
// Older headers left this byte zero.
type PayloadMode byte

const (
	payloadUnknown PayloadMode = iota
	payloadAbsent
	payloadPresent
)

// PayloadModeFor describes what WritePayloads will emit.
func PayloadModeFor(w io.Writer, bodies [][]byte) PayloadMode {
	if w != nil {
		for _, body := range bodies {
			if len(body) > 0 {
				return payloadPresent
			}
		}
	}
	return payloadAbsent
}

// Matches rejects a missing or unexpected sidecar on a published segment.
func (m PayloadMode) Matches(p *Payload) bool {
	return m == payloadUnknown || (m == payloadAbsent && p == nil) || (m == payloadPresent && p != nil)
}

// WritePayloads omits the entire object if every body is empty.
func WritePayloads(w io.Writer, bodies [][]byte) error {
	if w == nil {
		return nil
	}
	var entries []byte
	var end uint64
	for i, p := range bodies {
		if len(p) == 0 && entries == nil {
			continue
		}
		if entries == nil {
			entries = make([]byte, len(bodies)*PayloadEntrySize)
		}
		end += uint64(len(p))
		entry := entries[i*PayloadEntrySize:]
		binary.LittleEndian.PutUint64(entry, end)
		binary.LittleEndian.PutUint32(entry[8:], hash.CRC32C(p))
	}
	if entries == nil {
		return nil
	}
	if b, ok := w.(interface{ Grow(int) }); ok && end <= uint64(math.MaxInt-len(entries)) {
		b.Grow(len(entries) + int(end))
	}
	if err := writeFull(w, entries); err != nil {
		return err
	}
	for _, p := range bodies {
		if len(p) > 0 {
			if err := writeFull(w, p); err != nil {
				return err
			}
		}
	}
	return nil
}

func writeFull(w io.Writer, p []byte) error {
	n, err := w.Write(p)
	if err == nil && n != len(p) {
		return io.ErrShortWrite
	}
	return err
}

// OpenPayload takes ownership of b, including on failure. An eager open
// consumes the directory and all bodies from a single sequential stream.
func OpenPayload(ctx context.Context, b blobstore.Blob, rows uint32, want uint32, verify bool) (out *Payload, err error) {
	defer func() {
		if err != nil {
			err = errors.Join(err, b.Close())
			out = nil
		}
	}()
	size := b.Size()
	n := int64(rows) * PayloadEntrySize
	if n == 0 || size <= n || int64(int(n)) != n {
		return nil, fmt.Errorf("%w: invalid payload size", ErrCorrupt)
	}
	length := n
	if verify {
		length = size
	}
	r, err := b.ReadRange(ctx, 0, length)
	if err != nil {
		return nil, err
	}
	defer func() { err = streamio.CloseRange(ctx, r, err) }()
	p := &Payload{blob: b, directory: make([]byte, n)}
	if err = ReadFull(ctx, r, p.directory); err != nil {
		return nil, err
	}
	if hash.CRC32C(p.directory) != want {
		return nil, fmt.Errorf("%w: payload directory checksum mismatch", ErrCorrupt)
	}
	var start uint64
	var buf []byte
	if verify {
		buf = make([]byte, min(64<<10, size-n))
	}
	for i := range rows {
		if i%256 == 0 {
			if err = ctx.Err(); err != nil {
				return nil, err
			}
		}
		end, crc := p.entry(i)
		if end < start || end > uint64(size-n) || (start == end && crc != 0) {
			return nil, fmt.Errorf("%w: payload row %d has invalid bounds", ErrCorrupt, i)
		}
		if verify && end > start {
			if err = checkStream(ctx, r, buf, int64(end-start), crc); err != nil {
				return nil, fmt.Errorf("payload row %d: %w", i, err)
			}
		}
		start = end
	}
	if start != uint64(size-n) {
		return nil, fmt.Errorf("%w: payload size mismatch", ErrCorrupt)
	}
	return p, ctx.Err()
}

func (p *Payload) entry(row uint32) (uint64, uint32) {
	data := p.directory[int(row)*PayloadEntrySize:]
	return binary.LittleEndian.Uint64(data), binary.LittleEndian.Uint32(data[8:])
}

// Read returns owned, checked bytes. An empty body needs no I/O.
func (p *Payload) Read(ctx context.Context, row uint32) ([]byte, error) {
	if p == nil {
		return nil, nil
	}
	if uint64(row) >= uint64(len(p.directory)/PayloadEntrySize) {
		return nil, fmt.Errorf("%w: payload row %d out of bounds", ErrCorrupt, row)
	}
	var start uint64
	if row > 0 {
		start, _ = p.entry(row - 1)
	}
	end, want := p.entry(row)
	if start == end {
		return nil, nil
	}
	n := int(end - start)
	if n < 0 || uint64(n) != end-start {
		return nil, ErrCorrupt
	}
	data := make([]byte, n)
	got, err := p.blob.ReadAt(ctx, data, int64(len(p.directory))+int64(start))
	if err = streamio.Check(got, n, err); err != nil {
		if errors.Is(err, io.ErrUnexpectedEOF) {
			err = errors.Join(ErrCorrupt, err)
		}
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if hash.CRC32C(data) != want {
		return nil, fmt.Errorf("%w: payload row %d checksum mismatch", ErrCorrupt, row)
	}
	return data, nil
}

func (p *Payload) Close() error {
	if p == nil {
		return nil
	}
	return p.blob.Close()
}
