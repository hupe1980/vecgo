package segment

import (
	"bufio"
	"encoding/binary"
	"io"
	"math"
)

// WriteFloats encodes directly into the buffered writer. A vector can span
// buffers and a preceding section can leave fewer than four bytes free.
func WriteFloats(w *bufio.Writer, values []float32) error {
	for len(values) > 0 {
		if w.Available() < 4 {
			if err := w.Flush(); err != nil {
				return err
			}
		}
		if w.Available() < 4 {
			return io.ErrShortBuffer
		}
		buf := w.AvailableBuffer()
		n := min(len(values), cap(buf)/4)
		for _, v := range values[:n] {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(v))
		}
		if _, err := w.Write(buf); err != nil {
			return err
		}
		values = values[n:]
	}
	return nil
}
