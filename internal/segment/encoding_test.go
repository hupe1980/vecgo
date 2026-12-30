package segment

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"io"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestWriteFloats(t *testing.T) {
	values := []float32{0, -1.25, 4, 8, -2, 7, 9}
	var expected bytes.Buffer
	expected.WriteByte(42)
	require.NoError(t, binary.Write(&expected, binary.LittleEndian, values))
	for size := 4; size < 40; size++ {
		var got bytes.Buffer
		w := bufio.NewWriterSize(&got, size)
		require.NoError(t, w.WriteByte(42))
		require.NoError(t, WriteFloats(w, values))
		require.NoError(t, w.Flush())
		require.Equal(t, expected.Bytes(), got.Bytes())
	}
	require.ErrorIs(t, WriteFloats(bufio.NewWriterSize(io.Discard, 3), values), io.ErrShortBuffer)
}
