package flat

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"
	"unsafe"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"

	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/kmeans"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// Segment implements an immutable flat segment.
type Segment struct {
	header *FileHeader
	blob   blobstore.Blob
	data   []byte // Mmapped data or in-memory copy

	// Pointers to data sections
	vectors []float32
	ids     []model.ID

	// Partitioning
	centroids        []float32
	partitionOffsets []uint32
	numPartitions    int

	// Quantization
	sq *quantization.ScalarQuantizer

	codes []byte

	// Metadata
	metadataOffsets []uint32
	metadataBlob    []byte
	metadataIndex   scalarIndex

	verifyChecksum bool
	headerCRC      *uint32
	payload        *segment.Payload
	indexMetadata  bool // Build inverted index at open time
}

// GetID returns the external ID for a given internal row ID.
func (s *Segment) GetID(_ context.Context, rowID uint32) (model.ID, bool) {
	if int(rowID) >= len(s.ids) {
		return 0, false
	}
	return s.ids[rowID], true
}

// Option defines a configuration option for the Segment.
type Option func(*Segment)

// WithVerifyChecksum enables full checksum verification on open.
func WithVerifyChecksum(verify bool) Option {
	return func(s *Segment) {
		s.verifyChecksum = verify
	}
}

// WithPayload transfers ownership of a checked payload directory to Open.
func WithPayload(p *segment.Payload) Option { return func(s *Segment) { s.payload = p } }

// WithHeaderCRC binds the layout to its published descriptor.
func WithHeaderCRC(want uint32) Option { return func(s *Segment) { s.headerCRC = &want } }

// WithMetadataIndex enables building an inverted index at segment open time.
// This significantly speeds up filtered search at the cost of memory.
// Recommended for segments that will be searched with filters.
func WithMetadataIndex(index bool) Option {
	return func(s *Segment) {
		s.indexMetadata = index
	}
}

// Open takes ownership of all supplied blobs, including on failure.
func Open(ctx context.Context, blob blobstore.Blob, opts ...Option) (_ *Segment, err error) {
	s := &Segment{blob: blob}
	for _, opt := range opts {
		opt(s)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.Close())
		}
	}()
	size := blob.Size()
	if size < HeaderSize || int64(int(size)) != size {
		return nil, fmt.Errorf("%w: invalid flat size", segment.ErrCorrupt)
	}
	var data []byte
	if m, ok := blob.(blobstore.Mappable); ok {
		data, err = m.Bytes()
		if err != nil {
			return nil, err
		}
	} else {
		// The resident flat file is its own cache. Stream directly into its final slice.
		r, e := blob.ReadRange(ctx, 0, size)
		if e != nil {
			return nil, e
		}
		data = make([]byte, size)
		if err = errors.Join(segment.ReadFull(ctx, r, data), r.Close()); err != nil {
			return nil, err
		}
	}
	if int64(len(data)) != size || s.headerCRC != nil && hash.CRC32C(data[:HeaderSize]) != *s.headerCRC {
		return nil, fmt.Errorf("%w: flat header mismatch", segment.ErrCorrupt)
	}
	header, err := DecodeHeader(data)
	if err != nil {
		return nil, err
	}
	if err = header.validate(size); err != nil {
		return nil, err
	}
	s.header, s.data, s.numPartitions = header, data, int(header.NumPartitions)
	if s.verifyChecksum {
		if err = segment.VerifyBody(ctx, blob, data, HeaderSize, header.Checksum); err != nil {
			return nil, err
		}
	}

	// Set up views
	// Safety: We assume the file is immutable and not truncated while open.
	// We use unsafe to cast []byte to []float32 and []uint64 to avoid copying.

	// Centroids
	if s.numPartitions > 0 {
		cStart := header.CentroidOffset
		cBytes := uint64(s.numPartitions) * uint64(header.Dim) * 4
		cData := data[cStart : cStart+cBytes]
		s.centroids = unsafe.Slice((*float32)(unsafe.Pointer(&cData[0])), len(cData)/4)

		pStart := header.PartitionOffsetOffset
		pBytes := uint64(s.numPartitions+1) * 4
		pData := data[pStart : pStart+pBytes]
		s.partitionOffsets = unsafe.Slice((*uint32)(unsafe.Pointer(&pData[0])), len(pData)/4)
		if s.partitionOffsets[0] != 0 || s.partitionOffsets[s.numPartitions] != header.RowCount || !slices.IsSorted(s.partitionOffsets) {
			return nil, fmt.Errorf("%w: invalid partition offsets", segment.ErrCorrupt)
		}
	}

	// Quantization
	if header.QuantizationType == QuantizationSQ8 {
		qStart := header.QuantizationOffset
		// Mins (dim * 4) + Maxs (dim * 4)
		qBytes := uint64(header.Dim) * 4 * 2

		qData := data[qStart : qStart+qBytes]
		mins := unsafe.Slice((*float32)(unsafe.Pointer(&qData[0])), header.Dim)
		maxs := unsafe.Slice((*float32)(unsafe.Pointer(&qData[uint64(header.Dim)*4])), header.Dim)

		s.sq = quantization.NewScalarQuantizer(int(header.Dim))
		if err := s.sq.SetBounds(mins, maxs); err != nil {
			return nil, err
		}

		cStart := header.CodesOffset
		cBytes := uint64(header.RowCount) * uint64(header.Dim)
		s.codes = data[cStart : cStart+cBytes]
	}

	// Vectors
	vecStart := header.VectorOffset
	vecBytes := uint64(header.RowCount) * uint64(header.Dim) * 4

	vecData := data[vecStart : vecStart+vecBytes]
	if len(vecData) > 0 {
		s.vectors = unsafe.Slice((*float32)(unsafe.Pointer(&vecData[0])), len(vecData)/4)
	}

	// IDs
	pkStart := header.PKOffset

	if header.RowCount > 0 {
		expectedSize := uint64(header.RowCount) * 8

		idData := data[pkStart : pkStart+expectedSize]
		// model.ID is uint64, so we can use unsafe.Slice directly
		s.ids = unsafe.Slice((*model.ID)(unsafe.Pointer(&idData[0])), header.RowCount)
	}

	// Metadata
	if header.MetadataOffset > 0 && header.RowCount > 0 {
		mdStart := header.MetadataOffset
		// Offsets: (RowCount + 1) * 4
		offsetBytes := (uint64(header.RowCount) + 1) * 4
		if mdStart > uint64(len(data)) || offsetBytes > uint64(len(data))-mdStart {
			return nil, fmt.Errorf("%w: short metadata offsets", segment.ErrCorrupt)
		}

		offsetData := data[mdStart : mdStart+offsetBytes]
		s.metadataOffsets = unsafe.Slice((*uint32)(unsafe.Pointer(&offsetData[0])), len(offsetData)/4)

		for i, end := range s.metadataOffsets[1:] {
			if end < s.metadataOffsets[i] {
				return nil, fmt.Errorf("%w: metadata offsets out of order", segment.ErrCorrupt)
			}
		}

		blobStart := mdStart + offsetBytes
		blobSize := s.metadataOffsets[header.RowCount] // Last offset is total size

		if s.metadataOffsets[0] != 0 || uint64(len(data)) != blobStart+uint64(blobSize) {
			return nil, fmt.Errorf("%w: inconsistent metadata size", segment.ErrCorrupt)
		}
		s.metadataBlob = data[blobStart : blobStart+uint64(blobSize)]
	}

	// Build metadata inverted index if enabled
	if s.indexMetadata && len(s.metadataOffsets) > 0 {
		s.metadataIndex = make(scalarIndex)
		var md metadata.Document
		for i := 0; i < int(s.header.RowCount); i++ {
			if i%256 == 0 && ctx.Err() != nil {
				return nil, ctx.Err()
			}
			start := s.metadataOffsets[i]
			end := s.metadataOffsets[i+1]
			if start < end {
				mdBytes := s.metadataBlob[start:end]
				if err := md.UnmarshalBinaryInto(mdBytes); err != nil {
					return nil, err
				}
				if md != nil {
					s.metadataIndex.add(uint32(i), md)
				}
			}
		}
		// Seal the numeric index to enable sorted binary search
		s.metadataIndex.seal()
	}

	return s, nil
}

func (s *Segment) MatchesMetadata(_ context.Context, row uint32, filter *metadata.FilterSet) (bool, error) {
	if row >= s.header.RowCount {
		return false, errors.New("metadata row out of bounds")
	}
	if len(s.metadataOffsets) == 0 || s.metadataOffsets[row] == s.metadataOffsets[row+1] {
		return len(filter.Filters) == 0, nil
	}
	return filter.MatchesBinary(s.metadataBlob[s.metadataOffsets[row]:s.metadataOffsets[row+1]])
}

// Size returns the size of the segment in bytes.
func (s *Segment) Size() int64 {
	return int64(len(s.data))
}

func (s *Segment) Close() error {
	return errors.Join(s.payload.Close(), s.blob.Close())
}

func (s *Segment) ID() model.SegmentID {
	return model.SegmentID(s.header.SegmentID)
}

// QuantizationType returns the quantization type of the segment.
func (s *Segment) QuantizationType() int {
	return int(s.header.QuantizationType)
}

func (s *Segment) RowCount() uint32 {
	return s.header.RowCount
}

func (s *Segment) Dimension() int { return int(s.header.Dim) }

func (s *Segment) Encoding() string {
	switch s.QuantizationType() {
	case QuantizationSQ8:
		return "SQ8"

	default:
		return "None"
	}
}

func (s *Segment) Metric() distance.Metric {
	return distance.Metric(s.header.Metric)
}

func (s *Segment) HasGraphIndex() bool {
	return false
}

// Search scans the requested partitions or evaluates a predicate at full precision.
func (s *Segment) Search(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, searcherCtx *searcher.Searcher) error {
	searchStart := time.Now()
	descending := s.Metric() != distance.MetricL2

	var h *searcher.CandidateHeap
	var stats *searcher.FilterGateStats
	if searcherCtx != nil {
		h = searcherCtx.Heap
		stats = &searcherCtx.FilterGateStats
		// Track that this is a brute-force segment search
		stats.BruteForceSegments++
	} else {
		h = searcher.NewCandidateHeap(k, descending)
	}
	// Track search timing
	defer func() {
		if stats != nil {
			stats.SearchTimeNanos += time.Since(searchStart).Nanoseconds()
		}
	}()

	dim := int(s.header.Dim)

	if opts.Exact || opts.Filter != nil || filter != nil {
		score, err := distance.Provider(s.Metric())
		if err != nil {
			return err
		}
		var selected selection
		var indexed bool
		checkDocument := opts.Filter != nil && len(opts.Filter.Filters) > 0
		count := int(s.header.RowCount)
		if checkDocument && s.metadataIndex != nil {
			var complete bool
			selected, indexed, complete = s.metadataIndex.narrowest(opts.Filter.Filters)
			if indexed {
				count = selected.count()
				checkDocument = !complete
			}
		}
		for i := range count {
			if i&255 == 0 && ctx.Err() != nil {
				return ctx.Err()
			}
			row := i
			if indexed {
				row = int(selected.row(i))
			}
			if stats != nil {
				stats.NodesVisited++
			}
			if filter != nil && !filter.Matches(uint32(row)) {
				continue
			}
			if checkDocument {
				match, err := s.MatchesMetadata(ctx, uint32(row), opts.Filter)
				if err != nil {
					return err
				}
				if !match {
					continue
				}
			}
			if stats != nil {
				stats.NodesPassedFilter++
				stats.DistanceComputations++
				stats.CandidatesEvaluated++
			}
			d := score(q, s.vectors[row*dim:(row+1)*dim])
			if h.Competitive(d, k) {
				h.TryPushBounded(searcher.InternalCandidate{ID: s.ids[row], SegmentID: s.ID(), RowID: uint32(row), Score: d}, k)
			}
		}
		return nil
	}

	// Scratch buffer for SQ8 batch processing
	var batchScores []float32
	const batchSize = 256
	if s.sq != nil && s.Metric() == distance.MetricL2 {
		if searcherCtx != nil {
			if cap(searcherCtx.Scores) < batchSize {
				searcherCtx.Scores = make([]float32, batchSize)
			}
			batchScores = searcherCtx.Scores[:batchSize]
		} else {
			batchScores = make([]float32, batchSize)
		}
	}

	// This path is unfiltered. For quantized vectors the engine reranks
	// candidates against the full-precision values.
	scan := func(start, end int) error {
		for i := start; i < end; {
			if (i-start)&255 == 0 && ctx.Err() != nil {
				return ctx.Err()
			}
			if s.sq != nil && !descending {
				limit := min(i+batchSize, end)
				count := limit - i
				if err := s.sq.L2DistanceBatch(q, s.codes[i*dim:limit*dim], count, batchScores[:count]); err != nil {
					return err
				}
				for j, d := range batchScores[:count] {
					if h.Competitive(d, k) {
						h.TryPushBounded(searcher.InternalCandidate{ID: s.ids[i+j], SegmentID: s.ID(), RowID: uint32(i + j), Score: d, Approx: true}, k)
					}
				}
				i = limit
				continue
			}
			var d float32
			var err error
			switch {
			case s.sq != nil:
				d, err = s.sq.DotProduct(q, s.codes[i*dim:(i+1)*dim])
			case descending:
				d = distance.Dot(q, s.vectors[i*dim:(i+1)*dim])
			default:
				d = distance.SquaredL2(q, s.vectors[i*dim:(i+1)*dim])
			}
			if err != nil {
				return err
			}
			if h.Competitive(d, k) {
				h.TryPushBounded(searcher.InternalCandidate{ID: s.ids[i], SegmentID: s.ID(), RowID: uint32(i), Score: d, Approx: s.sq != nil}, k)
			}
			i++
		}
		if stats != nil {
			stats.NodesVisited += end - start
			stats.NodesPassedFilter += end - start
			stats.DistanceComputations += end - start
			stats.CandidatesEvaluated += end - start
		}
		return nil
	}

	if s.numPartitions > 1 {
		nprobes := opts.NProbes
		if nprobes <= 0 {
			nprobes = 1
		}

		partitions, err := kmeans.FindClosestCentroids(q, s.centroids, dim, nprobes, s.Metric())
		if err != nil {
			return err
		}

		for _, p := range partitions {
			start := int(s.partitionOffsets[p])
			end := int(s.partitionOffsets[p+1])
			if err := scan(start, end); err != nil {
				return err
			}
		}
	} else {
		if err := scan(0, int(s.header.RowCount)); err != nil {
			return err
		}
	}

	return nil
}

func (s *Segment) Rerank(ctx context.Context, q []float32, cands []model.Candidate, dst []model.Candidate) ([]model.Candidate, error) {
	dim := int(s.header.Dim)
	isL2 := s.Metric() == distance.MetricL2

	for _, c := range cands {
		if c.Loc.SegmentID != s.ID() {
			continue
		}
		rowID := int(c.Loc.RowID)
		if rowID >= int(s.header.RowCount) {
			continue
		}

		vec := s.vectors[rowID*dim : (rowID+1)*dim]
		var dist float32
		if isL2 {
			dist = distance.SquaredL2(q, vec)
		} else {
			dist = distance.Dot(q, vec)
		}

		c.Score = dist
		c.Approx = false
		dst = append(dst, c)
	}

	return dst, nil
}

func (s *Segment) Fetch(ctx context.Context, rows []uint32, cols []string) (segment.RecordBatch, error) {
	fetchVectors, fetchMetadata, fetchPayloads := segment.SelectedColumns(cols)

	batch := &segment.SimpleRecordBatch{
		IDs: make([]model.ID, len(rows)),
	}
	if fetchVectors {
		batch.Vectors = make([][]float32, len(rows))
	}
	if fetchMetadata {
		batch.Metadatas = make([]metadata.Document, len(rows))
	}
	if fetchPayloads {
		batch.Payloads = make([][]byte, len(rows))
	}

	dim := int(s.header.Dim)
	var vectorsBacking []float32
	if fetchVectors {
		vectorsBacking = make([]float32, len(rows)*dim)
	}

	for i, rowID := range rows {
		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}

		// Fetch ID
		batch.IDs[i] = s.ids[rowID]

		if fetchVectors {
			vec := s.vectors[int(rowID)*dim : (int(rowID)+1)*dim]
			// Use backing array
			v := vectorsBacking[i*dim : (i+1)*dim]
			copy(v, vec)
			batch.Vectors[i] = v
		}

		// Fetch Metadata
		if fetchMetadata && len(s.metadataOffsets) > 0 && rowID < uint32(len(s.metadataOffsets)-1) {
			start := s.metadataOffsets[rowID]
			end := s.metadataOffsets[rowID+1]
			size := end - start
			if size > 0 {
				mdBytes := s.metadataBlob[start:end]
				var md metadata.Document
				if err := md.UnmarshalBinary(mdBytes); err != nil {
					return nil, fmt.Errorf("failed to unmarshal metadata for row %d: %w", rowID, err)
				}
				batch.Metadatas[i] = md
			}
		}

		// Fetch Payload
		if fetchPayloads {
			p, err := s.payload.Read(ctx, rowID)
			if err != nil {
				return nil, err
			}
			batch.Payloads[i] = p
		}
	}

	return batch, nil
}

// FetchInto borrows vectors while the segment is pinned. Each payload is owned.
func (s *Segment) FetchInto(ctx context.Context, rows []uint32, cols []string, arena *segment.FetchArena) (*segment.SimpleRecordBatch, error) {
	dim := int(s.header.Dim)
	fetchVectors, fetchMetadata, fetchPayloads := arena.PrepareColumns(len(rows), 0, cols)

	for i, rowID := range rows {
		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}

		arena.IDs[i] = s.ids[rowID]

		if fetchVectors {
			arena.Vectors[i] = s.vectors[int(rowID)*dim : (int(rowID)+1)*dim]
		}

		if fetchMetadata && len(s.metadataOffsets) > 0 && rowID < uint32(len(s.metadataOffsets)-1) {
			start := s.metadataOffsets[rowID]
			end := s.metadataOffsets[rowID+1]
			size := end - start
			if size > 0 {
				mdBytes := s.metadataBlob[start:end]
				// Acquire pooled metadata map
				md := arena.AcquireMetadata(i)
				if err := md.UnmarshalBinaryInto(mdBytes); err != nil {
					return nil, fmt.Errorf("failed to unmarshal metadata for row %d: %w", rowID, err)
				}
				arena.Metadatas[i] = *md
			}
		}

		if fetchPayloads {
			p, err := s.payload.Read(ctx, rowID)
			if err != nil {
				return nil, err
			}
			arena.Payloads[i] = p
		}
	}

	return arena.BuildRecordBatch(fetchVectors, fetchMetadata, fetchPayloads), nil
}

func (s *Segment) FetchIDs(ctx context.Context, rows []uint32, dst []model.ID) error {
	if len(dst) != len(rows) {
		return fmt.Errorf("dst length mismatch")
	}
	for i, rowID := range rows {
		if rowID >= s.header.RowCount {
			return fmt.Errorf("rowID %d out of bounds", rowID)
		}
		dst[i] = s.ids[rowID]
	}
	return nil
}

// FetchVectorsInto copies vectors for the given rows into dst.
// dst must have len >= len(rows)*dim.
// All vectors are always valid for flat segment (no deletions at segment level).
func (s *Segment) FetchVectorsInto(_ context.Context, rows []uint32, dim int, dst []float32) ([]bool, error) {
	if dim != int(s.header.Dim) {
		return nil, fmt.Errorf("dimension mismatch: got %d, expected %d", dim, s.header.Dim)
	}
	if len(dst) < len(rows)*dim {
		return nil, fmt.Errorf("dst too small: need %d, got %d", len(rows)*dim, len(dst))
	}

	for i, rowID := range rows {
		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}
		src := s.vectors[int(rowID)*dim : int(rowID+1)*dim]
		dstSlice := dst[i*dim : (i+1)*dim]
		copy(dstSlice, src)
	}

	return nil, nil // All valid
}

// FetchVectorDirect returns a slice pointing directly to the mmap'd vector data.
// This is zero-copy and very fast, but:
// - The returned slice must NOT be modified
// - The slice is only valid while the segment is open
// - The slice points to mmap'd memory
// Returns nil if the rowID is out of bounds.
func (s *Segment) FetchVectorDirect(rowID uint32) []float32 {
	if rowID >= s.header.RowCount {
		return nil
	}
	dim := int(s.header.Dim)
	return s.vectors[int(rowID)*dim : int(rowID+1)*dim]
}

// Iterate iterates over all vectors in the segment.
// The context is used for cancellation during long iterations.
func (s *Segment) Iterate(ctx context.Context, fn func(rowID uint32, id model.ID, vec []float32, md metadata.Document, payload []byte) error) error {
	if s.headerCRC != nil {
		if err := segment.VerifyBody(ctx, s.blob, s.data, HeaderSize, s.header.Checksum); err != nil {
			return err
		}
	}
	dim := int(s.header.Dim)
	for i := 0; i < int(s.header.RowCount); i++ {
		// Periodic context check (every 256 rows)
		if i&255 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		vec := s.vectors[i*dim : (i+1)*dim]
		id := s.ids[i]

		var md metadata.Document
		if len(s.metadataOffsets) > 0 {
			start := s.metadataOffsets[i]
			end := s.metadataOffsets[i+1]
			if start < end {
				mdBytes := s.metadataBlob[start:end]
				if err := md.UnmarshalBinary(mdBytes); err != nil {
					return err
				}
			}
		}

		payload, err := s.payload.Read(ctx, uint32(i))
		if err != nil {
			return err
		}

		if err := fn(uint32(i), id, vec, md, payload); err != nil {
			return err
		}
	}
	return nil
}

// Advise hints the kernel about access patterns.
func (s *Segment) Advise(pattern segment.AccessPattern) error {
	return nil
}
