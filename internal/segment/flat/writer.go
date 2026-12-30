package flat

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"slices"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/kmeans"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// Writer builds a flat segment.
type Writer struct {
	w         io.Writer
	payloadW  io.Writer
	segmentID model.SegmentID
	dim       int
	metric    distance.Metric
	vectors   []float32
	ids       []model.ID
	metadata  [][]byte // Serialized metadata
	payloads  [][]byte // Raw payload
	k         int      // Number of partitions
	quantType int

	// Scratch buffer to avoid allocations in binary.Write
	scratchBuf [8]byte
}

// writeUint32 writes a uint32 without allocating.
func (w *Writer) writeUint32(wr io.Writer, v uint32) error {
	binary.LittleEndian.PutUint32(w.scratchBuf[:4], v)
	_, err := wr.Write(w.scratchBuf[:4])
	return err
}

// NewWriter creates a new segment writer.
func NewWriter(w io.Writer, payloadW io.Writer, segID model.SegmentID, dim int, metric distance.Metric, k int, quantType int) *Writer {
	return &Writer{
		w:         w,
		payloadW:  payloadW,
		segmentID: segID,
		dim:       dim,
		metric:    metric,
		k:         k,
		quantType: quantType,
	}
}

// Reserve sizes the in-memory columns once for a known row count.
func (w *Writer) Reserve(rows int) {
	w.vectors = slices.Grow(w.vectors, rows*w.dim)
	w.ids = slices.Grow(w.ids, rows)
	w.metadata = slices.Grow(w.metadata, rows)
	w.payloads = slices.Grow(w.payloads, rows)
}

// Add appends all columns only after serialization succeeds.
func (w *Writer) Add(id model.ID, vec []float32, md metadata.Document, payload []byte) error {
	if len(vec) != w.dim {
		return errors.New("dimension mismatch")
	}
	var doc []byte
	if md != nil {
		var err error
		if doc, err = md.MarshalBinary(); err != nil {
			return err
		}
	}
	w.vectors = append(w.vectors, vec...)
	w.ids = append(w.ids, id)
	w.metadata = append(w.metadata, doc)
	w.payloads = append(w.payloads, payload)
	return nil
}

// Flush writes the segment to the underlying writer.
// The context can be used for cancellation during kmeans training.
func (w *Writer) Flush(ctx context.Context) error {
	if uint64(len(w.ids)) > math.MaxUint32 {
		return errors.New("flat: too many rows")
	}
	if w.quantType != QuantizationNone && w.quantType != QuantizationSQ8 {
		return errors.New("flat: unsupported encoding")
	}
	rowCount := uint32(len(w.ids))
	var centroids []float32
	var partitionOffsets []uint32

	// Partitioning logic
	if w.k > 1 && rowCount >= uint32(w.k) {
		// Train on the full segment.
		var err error
		centroids, err = kmeans.TrainKMeans(ctx, w.vectors, w.dim, w.k, w.metric, 10)
		if err != nil {
			return err
		}

		// Assign vectors to partitions.
		assignments := make([]int, rowCount)
		partitionCounts := make([]int, w.k)
		for i := 0; i < int(rowCount); i++ {
			vec := w.vectors[i*w.dim : (i+1)*w.dim]
			p, err := kmeans.AssignPartition(vec, centroids, w.dim, w.metric)
			if err != nil {
				return err
			}
			assignments[i] = p
			partitionCounts[p]++
		}

		// Apply the same permutation to every column.
		newVectors := make([]float32, len(w.vectors))
		newIDs := make([]model.ID, len(w.ids))
		newPayloads := make([][]byte, len(w.payloads))
		newMetadata := make([][]byte, len(w.metadata))

		// Calculate start offsets for each partition
		partitionStarts := make([]int, w.k)
		current := 0
		for i := 0; i < w.k; i++ {
			partitionStarts[i] = current
			current += partitionCounts[i]
		}

		// Fill new arrays
		currentOffsets := make([]int, w.k)
		copy(currentOffsets, partitionStarts)

		for i := 0; i < int(rowCount); i++ {
			p := assignments[i]
			idx := currentOffsets[p]

			copy(newVectors[idx*w.dim:(idx+1)*w.dim], w.vectors[i*w.dim:(i+1)*w.dim])
			newIDs[idx] = w.ids[i]
			newMetadata[idx] = w.metadata[i]
			newPayloads[idx] = w.payloads[i]

			currentOffsets[p]++
		}

		w.vectors = newVectors
		w.ids = newIDs
		w.metadata = newMetadata
		w.payloads = newPayloads

		// Include one sentinel after the last partition.
		partitionOffsets = make([]uint32, w.k+1)
		for i := 0; i < w.k; i++ {
			partitionOffsets[i] = uint32(partitionStarts[i])
		}
		partitionOffsets[w.k] = rowCount
	} else {
		w.k = 0
	}

	// Quantization logic
	var mins, maxs []float32
	var codes []byte
	if rowCount == 0 {
		w.quantType = QuantizationNone
	}
	if w.quantType == QuantizationSQ8 {
		vecs := make([][]float32, rowCount)
		for i := range vecs {
			vecs[i] = w.vectors[i*w.dim : (i+1)*w.dim]
		}
		sq := quantization.NewScalarQuantizer(w.dim)
		if err := sq.Train(vecs); err != nil {
			return err
		}
		mins, maxs = sq.Mins(), sq.Maxs()
		codes = make([]byte, len(w.vectors))
		for i, vec := range vecs {
			sq.EncodeInto(vec, codes[i*w.dim:(i+1)*w.dim])
		}
	}
	// Fail before narrowing the cumulative document size to a 32-bit offset.
	var total uint64
	for _, doc := range w.metadata {
		total += uint64(len(doc))
		if total > math.MaxUint32 {
			return errors.New("flat: metadata exceeds 4 GiB")
		}
	}

	// Calculate offsets
	centroidSize := uint64(len(centroids)) * 4
	partitionOffsetSize := uint64(len(partitionOffsets)) * 4

	var quantMetaSize uint64
	if w.quantType == QuantizationSQ8 {
		quantMetaSize = uint64(len(mins)+len(maxs)) * 4
	}
	codesSize := uint64(len(codes))

	centroidOffset := uint64(HeaderSize)
	partitionOffsetOffset := centroidOffset + centroidSize
	quantOffset := partitionOffsetOffset + partitionOffsetSize
	codesOffset := quantOffset + quantMetaSize
	vectorOffset := (codesOffset + codesSize + 3) &^ 3
	vectorSize := uint64(len(w.vectors)) * 4
	pkOffset := (vectorOffset + vectorSize + 7) &^ 7
	pkSize := uint64(rowCount) * 8
	metadataOffset := pkOffset + pkSize
	header := &FileHeader{
		Magic:                 MagicNumber,
		Version:               Version,
		SegmentID:             uint64(w.segmentID),
		RowCount:              rowCount,
		Dim:                   uint32(w.dim),
		Metric:                uint8(w.metric),
		NumPartitions:         uint32(w.k),
		QuantizationType:      uint8(w.quantType),
		CentroidOffset:        centroidOffset,
		PartitionOffsetOffset: partitionOffsetOffset,
		QuantizationOffset:    quantOffset,
		CodesOffset:           codesOffset,
		VectorOffset:          vectorOffset,
		PKOffset:              pkOffset,
		MetadataOffset:        metadataOffset,
	}

	if b, ok := w.w.(interface{ Grow(int) }); ok {
		size := metadataOffset + (uint64(rowCount)+1)*4 + total
		if size > math.MaxInt {
			return errors.New("flat: file too large")
		}
		b.Grow(int(size))
	}

	if _, err := w.w.Write(header.Encode()); err != nil {
		return err
	}

	// Calculate Checksum of the body
	crc := hash.NewCRC32C()
	mw := bufio.NewWriterSize(io.MultiWriter(w.w, crc), 32<<10)
	if err := segment.WriteFloats(mw, centroids); err != nil {
		return err
	}
	for _, o := range partitionOffsets {
		if err := w.writeUint32(mw, o); err != nil {
			return err
		}
	}
	if w.quantType == QuantizationSQ8 {
		if err := segment.WriteFloats(mw, mins); err != nil {
			return err
		}
		if err := segment.WriteFloats(mw, maxs); err != nil {
			return err
		}
	}
	if len(codes) > 0 {
		if _, err := mw.Write(codes); err != nil {
			return err
		}
	}

	// Keep float and ID views naturally aligned, even for odd-width SQ8 codes.
	var padding [8]byte
	if _, err := mw.Write(padding[:vectorOffset-codesOffset-codesSize]); err != nil {
		return err
	}

	if err := segment.WriteFloats(mw, w.vectors); err != nil {
		return err
	}

	if _, err := mw.Write(padding[:pkOffset-vectorOffset-vectorSize]); err != nil {
		return err
	}
	for _, id := range w.ids {
		binary.LittleEndian.PutUint64(w.scratchBuf[:], uint64(id))
		if _, err := mw.Write(w.scratchBuf[:]); err != nil {
			return err
		}
	}
	var offset uint32
	if err := w.writeUint32(mw, 0); err != nil {
		return err
	}
	for _, doc := range w.metadata {
		offset += uint32(len(doc))
		if err := w.writeUint32(mw, offset); err != nil {
			return err
		}
	}
	for _, doc := range w.metadata {
		if len(doc) > 0 {
			if _, err := mw.Write(doc); err != nil {
				return err
			}
		}
	}
	if err := mw.Flush(); err != nil {
		return err
	}

	if err := segment.WritePayloads(w.payloadW, w.payloads); err != nil {
		return err
	}
	// Update Header with Checksum if seekable
	if seeker, ok := w.w.(io.WriteSeeker); ok {
		header.Checksum = crc.Sum32()
		if _, err := seeker.Seek(0, io.SeekStart); err != nil {
			return err
		}
		if _, err := seeker.Write(header.Encode()); err != nil {
			return err
		}

		if _, err := seeker.Seek(0, io.SeekEnd); err != nil {
			return err
		}
	}

	return nil
}
