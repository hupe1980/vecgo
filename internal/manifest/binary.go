package manifest

import (
	"encoding/binary"
	"fmt"
	"io"
	"time"

	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/model"
)

// binaryMagic identifies vecgo manifest files.
const binaryMagic = 0x56454347 // "VECG"

// Each manifest is self-contained, including deletions and the ID high-water mark.
const binaryVersion = CurrentVersion
const maxPayloadSize = 256 << 20

// WriteBinary writes a length-delimited payload with a CRC32C checksum.
func (m *Manifest) WriteBinary(w io.Writer) error {
	buf := make([]byte, 0, 120+len(m.Segments)*96)
	pb := newPayloadBuffer(buf)

	pb.writeUint64(m.ID)
	pb.writeUint64(uint64(m.CreatedAt.UnixNano()))
	pb.writeUint64(uint64(m.Dim))
	pb.writeString(m.Metric)
	pb.writeUint64(uint64(m.NextSegmentID))
	pb.writeUint64(m.MaxLSN)
	pb.writeUint64(m.MaxID)
	pb.writeUint32(uint32(len(m.Segments)))

	for _, s := range m.Segments {
		pb.writeUint64(uint64(s.ID))
		pb.writeUint32(uint32(s.Level))
		pb.writeUint32(s.RowCount)
		pb.writeUint64(uint64(s.Size))
		pb.writeUint64(uint64(s.MinID))
		pb.writeUint64(uint64(s.MaxID))
		pb.writeString(s.Path)
		pb.writeBool(s.HasPayload)
		pb.writeBool(s.Graph)
		pb.writeUint32(s.HeaderCRC)
		pb.writeUint32(s.KeysCRC)
		pb.writeUint32(s.DirectoryCRC)
		pb.writeUint32(uint32(len(s.Deleted)))
		for _, row := range s.Deleted {
			pb.writeUint32(row)
		}
	}

	if len(pb.buf) > maxPayloadSize {
		return fmt.Errorf("manifest exceeds %d bytes", maxPayloadSize)
	}

	// Check for any errors during payload construction (e.g., string too long)
	if pb.err != nil {
		return pb.err
	}

	payload := pb.buf
	checksum := hash.CRC32C(payload)

	// Write header: magic(4) + version(4) + checksum(4) + length(4) = 16 bytes
	header := make([]byte, 16)
	binary.LittleEndian.PutUint32(header[0:4], binaryMagic)
	binary.LittleEndian.PutUint32(header[4:8], binaryVersion)
	binary.LittleEndian.PutUint32(header[8:12], checksum)
	binary.LittleEndian.PutUint32(header[12:16], uint32(len(payload)))

	if _, err := w.Write(header); err != nil {
		return err
	}
	if _, err := w.Write(payload); err != nil {
		return err
	}
	return nil
}

func decodeBinary(data []byte) (*Manifest, error) {
	if len(data) < 16 {
		return nil, ErrInvalidManifest
	}
	header, payload := data[:16], data[16:]
	magic := binary.LittleEndian.Uint32(header[0:4])
	if magic != binaryMagic {
		return nil, fmt.Errorf("%w: invalid magic: %x", ErrInvalidManifest, magic)
	}
	version := binary.LittleEndian.Uint32(header[4:8])
	if version != binaryVersion {
		return nil, fmt.Errorf("%w: unsupported version: %d (expected %d)", ErrIncompatibleFormat, version, binaryVersion)
	}
	checksum := binary.LittleEndian.Uint32(header[8:12])
	length := binary.LittleEndian.Uint32(header[12:16])

	if length > maxPayloadSize || int(length) != len(payload) {
		return nil, ErrInvalidManifest
	}
	if hash.CRC32C(payload) != checksum {
		return nil, fmt.Errorf("%w: checksum mismatch", ErrInvalidManifest)
	}

	pb := newPayloadBuffer(payload)
	m := &Manifest{}
	m.Version = int(version)

	m.ID = pb.readUint64()
	m.CreatedAt = time.Unix(0, int64(pb.readUint64()))
	m.Dim = int(pb.readUint64())
	m.Metric = pb.readString()
	m.NextSegmentID = model.SegmentID(pb.readUint64())
	m.MaxLSN = pb.readUint64()
	m.MaxID = pb.readUint64()

	numSegments := pb.readUint32()
	if pb.err != nil || uint64(numSegments)*60 > uint64(len(payload)-pb.pos) {
		return nil, ErrInvalidManifest
	}
	m.Segments = make([]SegmentInfo, numSegments)
	for i := 0; i < int(numSegments); i++ {
		m.Segments[i].ID = model.SegmentID(pb.readUint64())
		m.Segments[i].Level = int(pb.readUint32())
		m.Segments[i].RowCount = pb.readUint32()
		m.Segments[i].Size = int64(pb.readUint64())
		m.Segments[i].MinID = model.ID(pb.readUint64())
		m.Segments[i].MaxID = model.ID(pb.readUint64())
		m.Segments[i].Path = pb.readString()
		seg := &m.Segments[i]
		seg.HasPayload = pb.readBool()
		seg.Graph = pb.readBool()
		seg.HeaderCRC = pb.readUint32()
		seg.KeysCRC = pb.readUint32()
		seg.DirectoryCRC = pb.readUint32()
		n := pb.readUint32()
		if n > seg.RowCount || uint64(n)*4 > uint64(len(payload)-pb.pos) {
			return nil, ErrInvalidManifest
		}
		if n > 0 {
			seg.Deleted = make([]uint32, n)
		}
		for j := range seg.Deleted {
			row := pb.readUint32()
			if row >= seg.RowCount || (j > 0 && row <= seg.Deleted[j-1]) {
				return nil, ErrInvalidManifest
			}
			seg.Deleted[j] = row
		}
		if pb.err != nil {
			return nil, fmt.Errorf("%w: %w", ErrInvalidManifest, pb.err)
		}
	}
	if pb.pos != len(payload) {
		return nil, ErrInvalidManifest
	}
	if pb.err != nil {
		return nil, fmt.Errorf("%w: %w", ErrInvalidManifest, pb.err)
	}

	return m, nil
}

type payloadBuffer struct {
	buf []byte
	pos int
	err error
}

func newPayloadBuffer(b []byte) *payloadBuffer {
	return &payloadBuffer{buf: b}
}

func (p *payloadBuffer) writeUint64(v uint64) {
	if p.err != nil {
		return
	}
	p.buf = binary.LittleEndian.AppendUint64(p.buf, v)
}

func (p *payloadBuffer) writeUint32(v uint32) {
	if p.err != nil {
		return
	}
	p.buf = binary.LittleEndian.AppendUint32(p.buf, v)
}

func (p *payloadBuffer) writeString(s string) {
	if p.err != nil {
		return
	}
	if len(s) > 65535 {
		p.err = fmt.Errorf("string too long: %d", len(s))
		return
	}
	p.buf = binary.LittleEndian.AppendUint16(p.buf, uint16(len(s)))
	p.buf = append(p.buf, s...)
}

func (p *payloadBuffer) readUint64() uint64 {
	if p.err != nil {
		return 0
	}
	if p.pos+8 > len(p.buf) {
		p.err = io.ErrUnexpectedEOF
		return 0
	}
	v := binary.LittleEndian.Uint64(p.buf[p.pos:])
	p.pos += 8
	return v
}

func (p *payloadBuffer) readUint32() uint32 {
	if p.err != nil {
		return 0
	}
	if p.pos+4 > len(p.buf) {
		p.err = io.ErrUnexpectedEOF
		return 0
	}
	v := binary.LittleEndian.Uint32(p.buf[p.pos:])
	p.pos += 4
	return v
}

func (p *payloadBuffer) readString() string {
	if p.err != nil {
		return ""
	}
	if p.pos+2 > len(p.buf) {
		p.err = io.ErrUnexpectedEOF
		return ""
	}
	l := binary.LittleEndian.Uint16(p.buf[p.pos:])
	p.pos += 2

	if p.pos+int(l) > len(p.buf) {
		p.err = io.ErrUnexpectedEOF
		return ""
	}
	s := string(p.buf[p.pos : p.pos+int(l)])
	p.pos += int(l)
	return s
}

func (p *payloadBuffer) writeBool(v bool) {
	if p.err != nil {
		return
	}
	if v {
		p.buf = append(p.buf, 1)
	} else {
		p.buf = append(p.buf, 0)
	}
}

func (p *payloadBuffer) readBool() bool {
	if p.err != nil {
		return false
	}
	if p.pos >= len(p.buf) {
		p.err = io.ErrUnexpectedEOF
		return false
	}
	if p.buf[p.pos] > 1 {
		p.err = ErrInvalidManifest
		return false
	}
	v := p.buf[p.pos] != 0
	p.pos++
	return v
}
