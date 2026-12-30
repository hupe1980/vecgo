package diskann

import (
	"encoding/binary"
	"errors"

	"github.com/hupe1980/vecgo/internal/segment"
)

const (
	MagicNumber = 0x4449534B // "DISK"
	Version     = 4          // Aligned ID and metadata offset tables.
)

var (
	ErrInvalidMagic   = errors.New("invalid magic number")
	ErrInvalidVersion = errors.New("unsupported version")
)

// FileHeader describes the layout of a DiskANN segment file.
type FileHeader struct {
	Magic            uint32
	Version          uint32
	SegmentID        uint64
	RowCount         uint32
	Dim              uint32
	Metric           uint8
	MaxDegree        uint32  // R
	SearchListSize   uint32  // L
	Entrypoint       uint32  // ID of the entry point node
	QuantizationType uint8   // Stored quantization.Type value
	PQSubvectors     uint16  // M
	PQCentroids      uint16  // K
	_                [6]byte // Padding to align offsets to 8 bytes

	// Offsets
	VectorOffset     uint64 // Full precision vectors
	GraphOffset      uint64 // Adjacency list (fixed size per node: R * 4 bytes)
	PQCodesOffset    uint64 // PQ compressed vectors
	BQCodesOffset    uint64 // SignNorm codes
	PQCodebookOffset uint64 // PQ codebooks (if PQ enabled)
	PKOffset         uint64 // Primary keys (uint64)
	MetadataOffset   uint64 // Offset to start of metadata
	Checksum         uint32 // CRC32C of the body
	PayloadMode      segment.PayloadMode
	_                [19]byte // Reserved
}

const HeaderSize = 128

func (h *FileHeader) Encode() []byte {
	buf := make([]byte, HeaderSize)
	binary.LittleEndian.PutUint32(buf[0:], h.Magic)
	binary.LittleEndian.PutUint32(buf[4:], h.Version)
	binary.LittleEndian.PutUint64(buf[8:], h.SegmentID)
	binary.LittleEndian.PutUint32(buf[16:], h.RowCount)
	binary.LittleEndian.PutUint32(buf[20:], h.Dim)
	buf[24] = h.Metric
	binary.LittleEndian.PutUint32(buf[25:], h.MaxDegree)
	binary.LittleEndian.PutUint32(buf[29:], h.SearchListSize)
	binary.LittleEndian.PutUint32(buf[33:], h.Entrypoint)
	buf[37] = h.QuantizationType
	binary.LittleEndian.PutUint16(buf[38:], h.PQSubvectors)
	binary.LittleEndian.PutUint16(buf[40:], h.PQCentroids)
	// Padding [42:48]
	binary.LittleEndian.PutUint64(buf[48:], h.VectorOffset)
	binary.LittleEndian.PutUint64(buf[56:], h.GraphOffset)
	binary.LittleEndian.PutUint64(buf[64:], h.PQCodesOffset)
	binary.LittleEndian.PutUint64(buf[72:], h.BQCodesOffset)
	binary.LittleEndian.PutUint64(buf[80:], h.PQCodebookOffset)
	binary.LittleEndian.PutUint64(buf[88:], h.PKOffset)
	binary.LittleEndian.PutUint64(buf[96:], h.MetadataOffset)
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
	h.MaxDegree = binary.LittleEndian.Uint32(buf[25:])
	h.SearchListSize = binary.LittleEndian.Uint32(buf[29:])
	h.Entrypoint = binary.LittleEndian.Uint32(buf[33:])
	h.QuantizationType = buf[37]
	h.PQSubvectors = binary.LittleEndian.Uint16(buf[38:])
	h.PQCentroids = binary.LittleEndian.Uint16(buf[40:])

	h.VectorOffset = binary.LittleEndian.Uint64(buf[48:])
	h.GraphOffset = binary.LittleEndian.Uint64(buf[56:])
	h.PQCodesOffset = binary.LittleEndian.Uint64(buf[64:])
	h.BQCodesOffset = binary.LittleEndian.Uint64(buf[72:])
	h.PQCodebookOffset = binary.LittleEndian.Uint64(buf[80:])
	h.PKOffset = binary.LittleEndian.Uint64(buf[88:])
	h.MetadataOffset = binary.LittleEndian.Uint64(buf[96:])
	h.Checksum = binary.LittleEndian.Uint32(buf[104:])
	h.PayloadMode = segment.PayloadMode(buf[108])

	return h, nil
}

func (h *FileHeader) validate(size int64) error {
	n := uint64(h.RowCount)
	if n == 0 {
		return nil
	}
	fits := func(off, n, stride uint64) bool {
		return off >= HeaderSize && off <= uint64(size) && stride > 0 && n <= (uint64(size)-off)/stride
	}
	if h.Entrypoint >= h.RowCount || h.VectorOffset%4 != 0 || h.GraphOffset%4 != 0 || h.PKOffset%8 != 0 || h.MetadataOffset%8 != 0 ||
		!fits(h.VectorOffset, n, 4*uint64(h.Dim)) ||
		!fits(h.PKOffset, n, 8) ||
		!fits(h.GraphOffset, n, 4*uint64(h.MaxDegree)) ||
		h.MetadataOffset != 0 && !fits(h.MetadataOffset, n+1, 8) {
		return segment.ErrCorrupt
	}
	return nil
}
