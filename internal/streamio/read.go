// Package streamio checks reads of fixed-length storage records and ranges.
package streamio

import (
	"context"
	"errors"
	"fmt"
	"io"
)

// Check accepts a bare EOF with the final bytes. A joined EOF can also
// include a failed checksum or close and must be preserved.
func Check(n, want int, err error) error {
	if err != nil && err != io.EOF { //nolint:errorlint // Only a bare EOF is successful.
		return err
	}
	if n != want {
		return io.ErrUnexpectedEOF
	}
	return nil
}

// read bounds the wait for readers which repeatedly make no progress.
func read(ctx context.Context, r io.Reader, p []byte) (int, error) {
	for range 100 {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n, err := r.Read(p)
		if n < 0 || n > len(p) {
			return 0, fmt.Errorf("invalid read count %d for %d bytes", n, len(p))
		}
		if n > 0 || err != nil {
			return n, err
		}
	}
	return 0, io.ErrNoProgress
}

// ReadFull preserves errors returned with the final bytes. It can be used
// repeatedly for consecutive records within one range.
func ReadFull(ctx context.Context, r io.Reader, p []byte) (int, error) {
	n := 0
	for n < len(p) {
		m, err := read(ctx, r, p[n:][:min(len(p)-n, 64<<10)])
		n += m
		if err != nil {
			if err = Check(n, len(p), err); err != nil {
				return n, err
			}
		}
	}
	return n, ctx.Err()
}

// CloseRange checks for a deferred transport error or an oversized response
// after the last record. On failure it closes without draining the body.
func CloseRange(ctx context.Context, r io.ReadCloser, err error) error {
	if err == nil {
		var tail [1]byte
		n, end := read(ctx, r, tail[:])
		if end == io.EOF { //nolint:errorlint // Only a bare EOF terminates a range.
			end = nil
		}
		if n > 0 {
			end = errors.Join(errors.New("response exceeds requested range"), end)
		}
		err = errors.Join(end, ctx.Err())
	}
	if closeErr := r.Close(); closeErr != nil {
		return errors.Join(err, closeErr)
	}
	return err
}

// Only reports whether every underlying failure matches the predicate.
// A joined error containing a transport failure cannot establish absence.
func Only(err error, matches func(error) bool) bool {
	for err != nil {
		if multi, ok := err.(interface{ Unwrap() []error }); ok {
			causes := multi.Unwrap()
			for _, cause := range causes {
				if !Only(cause, matches) {
					return false
				}
			}
			return len(causes) > 0
		}
		cause := errors.Unwrap(err)
		if cause == nil {
			return matches(err)
		}
		err = cause
	}
	return false
}
