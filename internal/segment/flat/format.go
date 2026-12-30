package flat

import (
	"encoding/binary"
	"errors"

	"github.com/hupe1980/vecgo/internal/segment"
)

const (
	MagicNumber = 0x56454331 // "VEC1"
	Version     = 2          // Aligned vectors and IDs, followed by metadata.
)

var (
	ErrInvalidMagic   = errors.New("invalid magic number")
	ErrInvalidVersion = errors.New("unsupported version")
)

const (
	QuantizationNone = 0
	QuantizationSQ8  = 1
)

// FileHeader describes the layout of a flat segment file.
// It is stored at the beginning of the file.
type FileHeader struct {
	Magic                 uint32
	Version               uint32
	SegmentID             uint64
	RowCount              uint32
	Dim                   uint32
	Metric                uint8
	_                     [3]byte // Padding
	NumPartitions         uint32
	QuantizationType      uint8
	_                     [7]byte // Padding to align offsets to 8 bytes
	CentroidOffset        uint64
	PartitionOffsetOffset uint64
	QuantizationOffset    uint64 // Offset to start of quantization metadata (mins/maxs)
	CodesOffset           uint64 // Offset to start of quantized codes
	VectorOffset          uint64 // Offset to start of vector data
	PKOffset              uint64 // Offset to start of PK data (uint64 array)
	MetadataOffset        uint64 // Offset to start of metadata (offsets + data)
	_                     uint64 // Reserved.
	Checksum              uint32 // CRC32C of the body (everything after header)
	PayloadMode           segment.PayloadMode
	_                     [19]byte // Reserved
}

// Size of the header in bytes.
const HeaderSize = 128

func (h *FileHeader) Encode() []byte {
	buf := make([]byte, HeaderSize)
	binary.LittleEndian.PutUint32(buf[0:], h.Magic)
	binary.LittleEndian.PutUint32(buf[4:], h.Version)
	binary.LittleEndian.PutUint64(buf[8:], h.SegmentID)
	binary.LittleEndian.PutUint32(buf[16:], h.RowCount)
	binary.LittleEndian.PutUint32(buf[20:], h.Dim)
	buf[24] = h.Metric
	binary.LittleEndian.PutUint32(buf[28:], h.NumPartitions)
	buf[32] = h.QuantizationType
	// Padding [33:40]
	binary.LittleEndian.PutUint64(buf[40:], h.CentroidOffset)
	binary.LittleEndian.PutUint64(buf[48:], h.PartitionOffsetOffset)
	binary.LittleEndian.PutUint64(buf[56:], h.QuantizationOffset)
	binary.LittleEndian.PutUint64(buf[64:], h.CodesOffset)
	binary.LittleEndian.PutUint64(buf[72:], h.VectorOffset)
	binary.LittleEndian.PutUint64(buf[80:], h.PKOffset)
	binary.LittleEndian.PutUint64(buf[88:], h.MetadataOffset)
	binary.LittleEndian.PutUint32(buf[104:], h.Checksum)
	buf[108] = byte(h.PayloadMode)
	return buf
}

func DecodeHeader(buf []byte) (*FileHeader, error) {
	if len(buf) < HeaderSize {
		return nil, errors.New("buffer too small for header")
	}
	h := &FileHeader{}
	h.Magic = binary.LittleEndian.Uint32(buf[0:])
	if h.Magic != MagicNumber {
		return nil, ErrInvalidMagic
	}
	h.Version = binary.LittleEndian.Uint32(buf[4:])
	if h.Version != Version {
		return nil, ErrInvalidVersion
	}
	h.SegmentID = binary.LittleEndian.Uint64(buf[8:])
	h.RowCount = binary.LittleEndian.Uint32(buf[16:])
	h.Dim = binary.LittleEndian.Uint32(buf[20:])
	h.Metric = buf[24]
	h.NumPartitions = binary.LittleEndian.Uint32(buf[28:])
	h.QuantizationType = buf[32]
	// Padding [33:40]
	h.CentroidOffset = binary.LittleEndian.Uint64(buf[40:])
	h.PartitionOffsetOffset = binary.LittleEndian.Uint64(buf[48:])
	h.QuantizationOffset = binary.LittleEndian.Uint64(buf[56:])
	h.CodesOffset = binary.LittleEndian.Uint64(buf[64:])
	h.VectorOffset = binary.LittleEndian.Uint64(buf[72:])
	h.PKOffset = binary.LittleEndian.Uint64(buf[80:])
	h.MetadataOffset = binary.LittleEndian.Uint64(buf[88:])
	h.Checksum = binary.LittleEndian.Uint32(buf[104:])
	h.PayloadMode = segment.PayloadMode(buf[108])
	return h, nil
}

// Validate section boundaries before constructing typed views. Divide the
// remaining space by the stride to avoid overflowing a byte count.
func (h *FileHeader) validate(size int64) error {
	if h.Dim == 0 || h.NumPartitions > h.RowCount || h.QuantizationType > QuantizationSQ8 {
		return segment.ErrCorrupt
	}
	pos := uint64(HeaderSize)
	section := func(off, n, stride uint64) bool {
		if off != pos || pos > uint64(size) || n > (uint64(size)-pos)/stride {
			return false
		}
		pos += n * stride
		return true
	}
	n, d, k := uint64(h.RowCount), uint64(h.Dim), uint64(h.NumPartitions)
	parts := uint64(0)
	if k > 0 {
		parts = k + 1
	}
	var quant, codes uint64
	if h.QuantizationType == QuantizationSQ8 {
		quant = 2
		codes = n
	}
	if !section(h.CentroidOffset, k, 4*d) || !section(h.PartitionOffsetOffset, parts, 4) ||
		!section(h.QuantizationOffset, quant, d*4) || !section(h.CodesOffset, codes, d) {
		return segment.ErrCorrupt
	}
	pos = (pos + 3) &^ 3
	if !section(h.VectorOffset, n, d*4) {
		return segment.ErrCorrupt
	}
	pos = (pos + 7) &^ 7
	if !section(h.PKOffset, n, 8) || !section(h.MetadataOffset, n+1, 4) {
		return segment.ErrCorrupt
	}
	return nil
}
