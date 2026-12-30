package segment

import (
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/streamio"
)

// ReadFull classifies a truncated segment record as corrupt.
func ReadFull(ctx context.Context, r io.Reader, data []byte) error {
	_, err := streamio.ReadFull(ctx, r, data)
	if errors.Is(err, io.ErrUnexpectedEOF) {
		return errors.Join(ErrCorrupt, err)
	}
	return err
}

// VerifyBody checks the existing body checksum, including when it is zero.
// A mapped file needs no staging buffer. Remote checks use one bounded stream.
func VerifyBody(ctx context.Context, b blobstore.Blob, data []byte, header int, want uint32) (err error) {
	n := b.Size() - int64(header)
	if n < 0 {
		return ErrCorrupt
	}
	if data != nil {
		if int64(len(data)) != b.Size() {
			return ErrCorrupt
		}
		var crc uint32
		for data = data[header:]; len(data) > 0; {
			if err := ctx.Err(); err != nil {
				return err
			}
			part := min(len(data), 1<<20)
			crc = hash.ExtendCRC32C(crc, data[:part])
			data = data[part:]
		}
		if crc != want {
			return fmt.Errorf("%w: segment checksum mismatch", ErrCorrupt)
		}
		return ctx.Err()
	}
	r, err := b.ReadRange(ctx, int64(header), n)
	if err != nil {
		return err
	}
	defer func() { err = streamio.CloseRange(ctx, r, err) }()
	return checkStream(ctx, r, make([]byte, min(n, 64<<10)), n, want)
}

func checkStream(ctx context.Context, r io.Reader, buf []byte, n int64, want uint32) error {
	var crc uint32
	for n > 0 {
		part := buf[:min(int64(len(buf)), n)]
		if err := ReadFull(ctx, r, part); err != nil {
			return err
		}
		crc = hash.ExtendCRC32C(crc, part)
		n -= int64(len(part))
	}
	if crc != want {
		return fmt.Errorf("%w: checksum mismatch", ErrCorrupt)
	}
	return ctx.Err()
}
