package segment

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/hupe1980/vecgo/blobstore"
)

// ErrInvalidPayload marks a structurally inconsistent sidecar.
var ErrInvalidPayload = errors.New("invalid payload table")

// ReadPayloadOffsets validates the row count and every span before serving reads.
func ReadPayloadOffsets(ctx context.Context, b blobstore.Blob, rows uint32) ([]uint64, error) {
	size := b.Size()
	header := 4 + (int64(rows)+1)*8
	if size < header {
		return nil, ErrInvalidPayload
	}
	read := func(p []byte, off int64) error {
		n, err := b.ReadAt(ctx, p, off)
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if n != len(p) {
			return ErrInvalidPayload
		}
		return nil
	}
	var count [4]byte
	if err := read(count[:], 0); err != nil {
		return nil, err
	}
	if binary.LittleEndian.Uint32(count[:]) != rows {
		return nil, ErrInvalidPayload
	}
	offsets := make([]uint64, int64(rows)+1)
	dataSize := uint64(size - header)
	buf := make([]byte, min(header-4, 32<<10))
	for i := 0; i < len(offsets); {
		chunk := buf[:min(len(buf), (len(offsets)-i)*8)]
		if err := read(chunk, 4+int64(i)*8); err != nil {
			return nil, err
		}
		for len(chunk) > 0 {
			off := binary.LittleEndian.Uint64(chunk)
			if off > dataSize || i == 0 && off != 0 || i > 0 && off < offsets[i-1] {
				return nil, fmt.Errorf("%w: offset %d", ErrInvalidPayload, i)
			}
			offsets[i] = off
			i++
			chunk = chunk[8:]
		}
	}
	if offsets[rows] != dataSize {
		return nil, ErrInvalidPayload
	}
	return offsets, nil
}
