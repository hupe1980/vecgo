package manifest

import (
	"bytes"
	"encoding/binary"
	"testing"
	"time"

	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBinaryRoundTrip(t *testing.T) {
	m := &Manifest{
		Version:       CurrentVersion,
		ID:            1,
		CreatedAt:     time.Now(),
		Dim:           2,
		Metric:        "L2",
		NextSegmentID: 2,
		MaxLSN:        123,
		Segments: []SegmentInfo{
			{
				ID:           1,
				Level:        0,
				RowCount:     10,
				Deleted:      []uint32{1, 8},
				HasPayload:   true,
				Graph:        true,
				HeaderCRC:    123,
				KeysCRC:      321,
				DirectoryCRC: 0xaabbccdd,
				Size:         1024,
				MinID:        1,
				MaxID:        10,
				Path:         "segment_1.bin",
			},
		},
		MaxID: 42,
	}

	var buf bytes.Buffer
	err := m.WriteBinary(&buf)
	require.NoError(t, err)
	t.Logf("Written %d bytes", buf.Len())

	m2, err := decodeBinary(buf.Bytes())
	require.NoError(t, err)

	assert.Equal(t, m.ID, m2.ID)
	assert.Equal(t, m.Dim, m2.Dim)
	assert.Equal(t, m.Metric, m2.Metric)
	assert.Equal(t, m.NextSegmentID, m2.NextSegmentID)
	assert.Equal(t, m.MaxLSN, m2.MaxLSN)
	require.Equal(t, m.Segments, m2.Segments)

	if len(m2.Segments) > 0 {
		s := m2.Segments[0]
		assert.Equal(t, model.SegmentID(1), s.ID)
		assert.Equal(t, 0, s.Level)
		assert.Equal(t, uint32(10), s.RowCount)
		assert.Equal(t, int64(1024), s.Size)
		assert.Equal(t, model.ID(1), s.MinID)
		assert.Equal(t, model.ID(10), s.MaxID)
		assert.Equal(t, "segment_1.bin", s.Path)
	}
	assert.Equal(t, m.MaxID, m2.MaxID)
	assert.Equal(t, m.Segments[0].Deleted, m2.Segments[0].Deleted)
	assert.True(t, m2.Segments[0].HasPayload)
	require.EqualValues(t, 6, binary.LittleEndian.Uint32(buf.Bytes()[4:]))
	binary.LittleEndian.PutUint32(buf.Bytes()[4:], 5)
	_, err = decodeBinary(buf.Bytes())
	require.ErrorIs(t, err, ErrIncompatibleFormat)
}
