package diskann

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"unsafe"

	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/distance"

	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// Segment implements an immutable DiskANN segment.
type Segment struct {
	header *FileHeader
	blob   blobstore.Blob

	data           []byte
	verifyChecksum bool
	headerCRC      *uint32
	payload        *segment.Payload

	// Data pointers
	vectors []float32  // Full precision vectors
	ids     []model.ID // Primary keys
	graph   []uint32   // Adjacency list (flat)
	pqCodes []byte     // PQ codes

	// Metadata
	metadataOffsets []uint64

	// Helpers
	pq       *quantization.ProductQuantizer
	rq       *quantization.SignNormQuantizer
	iq       *quantization.Int4Quantizer
	distFunc distance.Func
}

// GetID returns the external ID for a given internal row ID.
func (s *Segment) GetID(ctx context.Context, rowID uint32) (model.ID, bool) {
	id, err := s.readID(ctx, rowID, nil)
	return id, err == nil
}

// Option configures a Segment.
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
	if m, ok := blob.(blobstore.Mappable); ok {
		s.data, err = m.Bytes()
		if err != nil {
			return nil, err
		}
		if int64(len(s.data)) != blob.Size() {
			return nil, segment.ErrCorrupt
		}
	}
	if err = s.load(ctx); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Segment) load(ctx context.Context) error {
	if s.blob.Size() < HeaderSize {
		return fmt.Errorf("%w: file too small", segment.ErrCorrupt)
	}
	var data []byte
	if s.data != nil {
		data = s.data[:HeaderSize]
	} else {
		data = make([]byte, HeaderSize)
		if err := readInto(ctx, s.blob, data, 0); err != nil {
			return fmt.Errorf("read graph header: %w", err)
		}
	}
	if s.headerCRC != nil && hash.CRC32C(data) != *s.headerCRC {
		return fmt.Errorf("%w: graph header mismatch", segment.ErrCorrupt)
	}
	var err error
	s.header, err = DecodeHeader(data)
	if err != nil {
		return err
	}
	if s.verifyChecksum {
		if err = segment.VerifyBody(ctx, s.blob, s.data, HeaderSize, s.header.Checksum); err != nil {
			return err
		}
	}
	if err = s.header.validate(s.blob.Size()); err != nil {
		return err
	}

	// Setup vectors pointer if data is loaded
	if s.data != nil {
		if s.header.VectorOffset+uint64(s.header.RowCount)*uint64(s.header.Dim)*4 > uint64(len(s.data)) {
			return errors.New("vector section out of bounds")
		}
		// Unsafe cast to []float32
		// Note: This assumes little-endian architecture matching file format
		vectorBytes := s.data[s.header.VectorOffset : s.header.VectorOffset+uint64(s.header.RowCount)*uint64(s.header.Dim)*4]
		if len(vectorBytes) > 0 {
			s.vectors = unsafe.Slice((*float32)(unsafe.Pointer(&vectorBytes[0])), int(s.header.RowCount)*int(s.header.Dim))
		} else {
			s.vectors = make([]float32, 0)
		}
	}

	// Setup IDs if data is loaded
	// Zero-copy: model.ID is uint64, so we can directly cast the slice
	if s.data != nil {
		idSize := uint64(s.header.RowCount) * 8
		if s.header.PKOffset+idSize > uint64(len(s.data)) {
			return errors.New("ID section out of bounds")
		}
		idBytes := s.data[s.header.PKOffset : s.header.PKOffset+idSize]
		if len(idBytes) > 0 {
			s.ids = unsafe.Slice((*model.ID)(unsafe.Pointer(&idBytes[0])), int(s.header.RowCount))
		} else {
			s.ids = make([]model.ID, 0)
		}
	}

	// Setup Metadata
	if s.header.MetadataOffset > 0 {
		offsetsSize := (uint64(s.header.RowCount) + 1) * 8
		if s.data != nil {
			if s.header.MetadataOffset+offsetsSize > uint64(len(s.data)) {
				return errors.New("metadata offsets section out of bounds")
			}
			offsetsBytes := s.data[s.header.MetadataOffset : s.header.MetadataOffset+offsetsSize]
			s.metadataOffsets = unsafe.Slice((*uint64)(unsafe.Pointer(&offsetsBytes[0])), int(s.header.RowCount)+1)
		}
	}

	// Setup graph pointer
	graphSize := uint64(s.header.RowCount) * uint64(s.header.MaxDegree) * 4
	if s.data != nil {
		if s.header.GraphOffset+graphSize > uint64(len(s.data)) {
			return errors.New("graph section out of bounds")
		}
		graphBytes := s.data[s.header.GraphOffset : s.header.GraphOffset+graphSize]
		if len(graphBytes) > 0 {
			s.graph = unsafe.Slice((*uint32)(unsafe.Pointer(&graphBytes[0])), int(s.header.RowCount)*int(s.header.MaxDegree))
		} else {
			s.graph = make([]uint32, 0)
		}
	}

	// Setup Quantization
	switch quantization.Type(s.header.QuantizationType) {
	case quantization.TypePQ:
		if err := s.loadPQ(ctx); err != nil {
			return err
		}
	case quantization.TypeSignNorm:
		if err := s.loadSignNorm(ctx); err != nil {
			return err
		}
	case quantization.TypeINT4:
		if err := s.loadINT4(ctx); err != nil {
			return err
		}
	}

	// Setup distance function
	// Metric is in header
	s.distFunc, err = distance.Provider(distance.Metric(s.header.Metric))
	if err != nil {
		return err
	}

	return nil
}

func (s *Segment) loadPQ(ctx context.Context) error {
	m := int(s.header.PQSubvectors)
	k := int(s.header.PQCentroids)
	if m <= 0 || k <= 0 || k > 256 || int(s.header.Dim)%m != 0 {
		return errors.New("invalid PQ shape")
	}
	subDim := int(s.header.Dim) / m

	// PQ Codes
	pqCodesSize := uint64(s.header.RowCount) * uint64(m)
	if s.data != nil {
		if s.header.PQCodesOffset+pqCodesSize > uint64(len(s.data)) {
			return errors.New("PQ codes section out of bounds")
		}
		s.pqCodes = s.data[s.header.PQCodesOffset : s.header.PQCodesOffset+pqCodesSize]
	}

	// PQ Codebooks
	offset := s.header.PQCodebookOffset

	// Helper to read bytes
	readBytes := func(off uint64, size uint64) ([]byte, error) {
		if s.data != nil {
			if off+size > uint64(len(s.data)) {
				return nil, errors.New("out of bounds")
			}
			return s.data[off : off+size], nil
		}
		buf := make([]byte, size)
		if err := readInto(ctx, s.blob, buf, int64(off)); err != nil {
			return nil, err
		}
		return buf, nil
	}

	// Scales (M * 4 bytes)
	scalesSize := uint64(m * 4)
	scalesBytes, err := readBytes(offset, scalesSize)
	if err != nil {
		return fmt.Errorf("failed to read PQ scales: %w", err)
	}
	scales := make([]float32, m)
	for i := 0; i < m; i++ {
		bits := binary.LittleEndian.Uint32(scalesBytes[i*4:])
		scales[i] = math.Float32frombits(bits)
	}
	offset += scalesSize

	// Offsets (M * 4 bytes)
	offsetsSize := uint64(m * 4)
	offsetsBytes, err := readBytes(offset, offsetsSize)
	if err != nil {
		return fmt.Errorf("failed to read PQ offsets: %w", err)
	}
	offsets := make([]float32, m)
	for i := 0; i < m; i++ {
		bits := binary.LittleEndian.Uint32(offsetsBytes[i*4:])
		offsets[i] = math.Float32frombits(bits)
	}
	offset += offsetsSize

	// Codebooks (M * K * SubDim * 1 byte)
	codebooksSize := uint64(m * k * subDim)
	cbBytes, err := readBytes(offset, codebooksSize)
	if err != nil {
		return fmt.Errorf("failed to read PQ codebooks: %w", err)
	}
	codebooks := make([]int8, m*k*subDim)
	for i, b := range cbBytes {
		codebooks[i] = int8(b)
	}

	pq, err := quantization.NewProductQuantizer(int(s.header.Dim), m, k)
	if err != nil {
		return err
	}
	pq.SetCodebooks(codebooks, scales, offsets)
	s.pq = pq

	return nil
}

func (s *Segment) loadINT4(ctx context.Context) error {
	// Read Params (CodebookOffset)
	if s.header.PQCodebookOffset == 0 {
		return errors.New("missing INT4 params")
	}

	size := 4 + 8*int64(s.header.Dim)
	if s.header.PQCodebookOffset > s.header.PKOffset || uint64(size) > s.header.PKOffset-s.header.PQCodebookOffset {
		return errors.New("invalid INT4 params size")
	}

	params := make([]byte, size)
	if s.data != nil {
		if s.header.PQCodebookOffset+uint64(size) > uint64(len(s.data)) {
			return errors.New("INT4 params out of bounds")
		}
		copy(params, s.data[s.header.PQCodebookOffset:][:size])
	} else {
		if err := readInto(ctx, s.blob, params, int64(s.header.PQCodebookOffset)); err != nil {
			return err
		}
	}

	s.iq = quantization.NewInt4Quantizer(int(s.header.Dim))
	if err := s.iq.UnmarshalBinary(params); err != nil {
		return err
	}

	// Codes
	if s.header.PQCodesOffset == 0 {
		return errors.New("missing INT4 codes")
	}

	codeSize := (uint64(s.header.Dim) + 1) / 2
	totalCodesSize := codeSize * uint64(s.header.RowCount)

	if s.data != nil {
		if s.header.PQCodesOffset+totalCodesSize > uint64(len(s.data)) {
			return errors.New("INT4 codes out of bounds")
		}
		s.pqCodes = s.data[s.header.PQCodesOffset : s.header.PQCodesOffset+totalCodesSize]
	}
	return nil
}

func (s *Segment) ID() model.SegmentID {
	return model.SegmentID(s.header.SegmentID)
}

// RowCount returns the number of rows in the segment.
func (s *Segment) RowCount() uint32 {
	return s.header.RowCount
}

func (s *Segment) Dimension() int { return int(s.header.Dim) }

func (s *Segment) Encoding() string { return quantization.Type(s.header.QuantizationType).String() }

func (s *Segment) Metric() distance.Metric {
	return distance.Metric(s.header.Metric)
}

// HasGraphIndex returns true for DiskANN segments.
// DiskANN uses Vamana graph for approximate nearest neighbor search.
func (s *Segment) HasGraphIndex() bool {
	return true
}

// Get returns the vector for the given ID.
func (s *Segment) Get(ctx context.Context, id uint32) ([]float32, error) {
	if id >= s.header.RowCount {
		return nil, errors.New("id out of bounds")
	}
	dim := int(s.header.Dim)

	if s.vectors != nil {
		start := int(id) * dim
		return s.vectors[start : start+dim], nil
	}

	vec := make([]float32, dim)
	if err := s.readVector(ctx, id, vec); err != nil {
		return nil, err
	}
	return vec, nil
}

// Search performs an approximate nearest neighbor search.
func (s *Segment) Search(ctx context.Context, q []float32, k int, filter segment.Filter, opts model.SearchOptions, searcherCtx *searcher.Searcher) error {
	// Graph traversal minimizes an L2 cost. Other metrics and selectors
	// score full vectors directly and never read unrelated payloads.
	if opts.Exact || opts.Filter != nil || filter != nil || s.Metric() != distance.MetricL2 {
		if searcherCtx == nil {
			searcherCtx = searcher.Get()
			defer searcher.Put(searcherCtx)
			searcherCtx.Heap.Reset(s.Metric() != distance.MetricL2)
		}
		stats := &searcherCtx.FilterGateStats
		stats.BruteForceSegments++
		score, err := distance.Provider(s.Metric())
		if err != nil {
			return err
		}
		var ids, offsets, documents readWindow
		if s.data == nil {
			// Adjacent rows share reads. Keep scratch bounded even for long text.
			const page = 4096
			size := page
			if opts.Filter != nil {
				size = 10 * page
			}
			if cap(searcherCtx.IOBuffer) < size {
				searcherCtx.IOBuffer = make([]byte, size)
			}
			buf := searcherCtx.IOBuffer[:size]
			ids.data = buf[:0:page]
			if opts.Filter != nil {
				offsets.data = buf[page : page : 2*page]
				documents.data = buf[2*page : 2*page : size]
			}
			if cap(searcherCtx.ScratchVec) < s.Dimension() {
				searcherCtx.ScratchVec = make([]float32, s.Dimension())
			}
		}
		for row := range s.RowCount() {
			if row&255 == 0 && ctx.Err() != nil {
				return ctx.Err()
			}
			stats.NodesVisited++
			if filter != nil && !filter.Matches(row) {
				continue
			}
			if opts.Filter != nil {
				match, err := s.matchesMetadata(ctx, row, opts.Filter, &offsets, &documents)
				if err != nil {
					return err
				}
				if !match {
					continue
				}
			}
			vec := s.FetchVectorDirect(row)
			if vec == nil {
				vec = searcherCtx.ScratchVec[:s.Dimension()]
				if err := s.readVector(ctx, row, vec); err != nil {
					return err
				}
			}
			stats.NodesPassedFilter++
			stats.DistanceComputations++
			stats.CandidatesEvaluated++
			d := score(q, vec)
			// Fetch remote IDs only when the score could enter the L2 heap.
			if !searcherCtx.Heap.Competitive(d, k) {
				continue
			}
			id, err := s.readID(ctx, row, &ids)
			if err != nil {
				return err
			}
			searcherCtx.Heap.TryPushBounded(searcher.InternalCandidate{ID: id, SegmentID: s.ID(), RowID: row, Score: d}, k)
		}
		return nil
	}
	return s.searchInternal(ctx, q, k, max(k+100, opts.NProbes), searcherCtx)
}

func (s *Segment) searchInternal(ctx context.Context, query []float32, k, l int, searcherCtx *searcher.Searcher) error {
	sc := searcherCtx
	if sc == nil {
		sc = searcher.Get()
		defer searcher.Put(sc)
		sc.Heap.Reset(false)
	}
	if s.RowCount() == 0 {
		return nil
	}
	if s.header.Entrypoint >= s.RowCount() {
		return errors.New("invalid graph entry point")
	}

	// Mapped and remote traversal share scoring. One query owns its code,
	// neighbor and vector buffers for the duration of the search.
	width := 0
	codeOffset := s.header.PQCodesOffset
	var queryCode []byte
	var table []float32
	var err error
	switch {
	case s.rq != nil:
		queryCode, err = s.rq.Encode(query)
		width = len(queryCode)
		codeOffset = s.header.BQCodesOffset
	case s.pq != nil:
		width = s.pq.NumSubvectors()
		// Precomputation pays for itself when the search breadth covers at
		// least one distance computation per centroid.
		if min(l, int(s.RowCount())) >= s.pq.NumCentroids() {
			table, err = s.pq.DistanceTableInto(query, sc.Scores)
			sc.Scores = table
		}
	case s.iq != nil:
		width = (s.Dimension() + 1) / 2
	}
	if err != nil {
		return err
	}
	if s.data == nil {
		if cap(sc.IOBuffer) < max(8, width) {
			sc.IOBuffer = make([]byte, max(8, width))
		}
		if width == 0 && cap(sc.ScratchVec) < s.Dimension() {
			sc.ScratchVec = make([]float32, s.Dimension())
		}
		if cap(sc.ScratchIDs) < int(s.header.MaxDegree) {
			sc.ScratchIDs = make([]uint32, s.header.MaxDegree)
		}
	}
	distFn := func(row uint32) (float32, error) {
		if width == 0 {
			vec := s.FetchVectorDirect(row)
			if vec == nil {
				vec = sc.ScratchVec[:s.Dimension()]
				if err := s.readVector(ctx, row, vec); err != nil {
					return 0, err
				}
			}
			return s.distFunc(query, vec), nil
		}
		var code []byte
		pos := int(row) * width
		if s.pqCodes != nil {
			code = s.pqCodes[pos : pos+width]
		} else {
			code = sc.IOBuffer[:width]
			if err := readInto(ctx, s.blob, code, int64(codeOffset)+int64(pos)); err != nil {
				return 0, err
			}
		}
		switch {
		case s.rq != nil:
			return s.rq.CodeDistance(queryCode, code)
		case s.iq != nil:
			return s.iq.L2Distance(query, code)
		case table != nil:
			return s.pq.AdcDistance(table, code)
		default:
			return s.pq.ComputeAsymmetricDistance(query, code)
		}
	}

	sc.Visited.Reset()
	sc.ScratchCandidates.Reset() // MinHeap for traversal (explore closest first)
	// sc.Heap is already initialized by caller (engine) or above

	// Greedy search
	startNode := s.header.Entrypoint

	sc.Visited.Visit(model.RowID(startNode))
	startDist, err := distFn(startNode)
	if err != nil {
		return err
	}

	sc.ScratchCandidates.PushItem(searcher.PriorityQueueItem{Node: model.RowID(startNode), Distance: startDist})

	// Helper to push to heap
	// Search breadth belongs to this graph. A strong result from a
	// different segment must not stop expansion at the entry point.
	sc.Candidates.Reset()
	sc.Candidates.PushItem(searcher.PriorityQueueItem{Node: model.RowID(startNode), Distance: startDist})
	sc.FilterGateStats.DistanceComputations++
	sc.FilterGateStats.NodesVisited++
	iterations := 0
	for sc.ScratchCandidates.Len() > 0 {
		iterations++
		if iterations&127 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		curr, _ := sc.ScratchCandidates.PopItem()
		if worst, ok := sc.Candidates.TopItem(); ok && sc.Candidates.Len() >= l && curr.Distance > worst.Distance {
			break
		}

		// Neighbors
		var neighbors []uint32
		if s.graph != nil {
			r := int(s.header.MaxDegree)
			start := int(curr.Node) * r
			neighbors = s.graph[start : start+r]
		} else {
			var err error
			neighbors, err = s.readGraphNode(ctx, uint32(curr.Node), sc.ScratchIDs[:s.header.MaxDegree])
			if err != nil {
				return err
			}
		}

		for _, neighbor := range neighbors {
			if neighbor == 0xFFFFFFFF {
				continue
			}

			if neighbor >= s.RowCount() {
				return fmt.Errorf("invalid graph neighbor %d", neighbor)
			}
			neighborID := model.RowID(neighbor)
			if !sc.Visited.Visited(neighborID) {
				sc.Visited.Visit(neighborID)
				d, err := distFn(neighbor)
				if err != nil {
					return err
				}

				sc.FilterGateStats.DistanceComputations++
				sc.FilterGateStats.NodesVisited++
				item := searcher.PriorityQueueItem{Node: neighborID, Distance: d}
				if sc.Candidates.TryPushBounded(item, l) {
					sc.ScratchCandidates.PushItem(item)
				}
			}
		}
	}
	// Do not merge a short list from a disconnected graph. Retry this
	// segment exactly before any of its candidates enter the shared heap.
	if sc.Candidates.Len() < min(k, int(s.RowCount())) {
		if err := ctx.Err(); err != nil {
			return err
		}
		return s.Search(ctx, query, k, nil, model.SearchOptions{Exact: true}, sc)
	}
	var ids readWindow
	if s.ids == nil {
		ids.data = sc.IOBuffer[:0:8]
	}
	for sc.Candidates.Len() > k {
		sc.Candidates.PopItem()
	}
	for sc.Candidates.Len() > 0 {
		item, _ := sc.Candidates.PopItem()
		sc.FilterGateStats.CandidatesEvaluated++
		id, err := s.readID(ctx, uint32(item.Node), &ids)
		if err != nil {
			return err
		}
		sc.Heap.TryPushBounded(searcher.InternalCandidate{ID: id, SegmentID: s.ID(), RowID: uint32(item.Node), Score: item.Distance, Approx: s.rq != nil || s.pq != nil || s.iq != nil}, k)
	}
	return nil
}

func (s *Segment) metadataBytes(ctx context.Context, rowID uint32, offsets, documents *readWindow) ([]byte, error) {
	if s.header.MetadataOffset == 0 {
		return nil, nil
	}
	if rowID >= s.header.RowCount {
		return nil, errors.New("rowID out of bounds")
	}

	var start, end uint64
	if s.metadataOffsets != nil {
		start = s.metadataOffsets[rowID]
		end = s.metadataOffsets[rowID+1]
	} else {
		// Read offsets from blob
		offsetPos := int64(s.header.MetadataOffset) + int64(rowID)*8
		buf, err := offsets.read(ctx, s.blob, offsetPos, 16)
		if err != nil {
			return nil, err
		}
		start = binary.LittleEndian.Uint64(buf[0:8])
		end = binary.LittleEndian.Uint64(buf[8:16])
	}

	if start == end {
		return nil, nil
	}

	offsetsSize := (uint64(s.header.RowCount) + 1) * 8
	dataStart := s.header.MetadataOffset + offsetsSize

	size := uint64(s.blob.Size())
	if dataStart < s.header.MetadataOffset || dataStart > size || end < start || end > size-dataStart {
		return nil, errors.New("metadata blob out of bounds")
	}
	if s.data != nil {
		return s.data[dataStart+start : dataStart+end], nil
	}
	return documents.read(ctx, s.blob, int64(dataStart+start), int(end-start))
}

func (s *Segment) MatchesMetadata(ctx context.Context, row uint32, filter *metadata.FilterSet) (bool, error) {
	return s.matchesMetadata(ctx, row, filter, nil, nil)
}
func (s *Segment) matchesMetadata(ctx context.Context, row uint32, filter *metadata.FilterSet, offsets, documents *readWindow) (bool, error) {
	blob, err := s.metadataBytes(ctx, row, offsets, documents)
	if err != nil || len(blob) == 0 {
		return len(filter.Filters) == 0, err
	}
	return filter.MatchesBinary(blob)
}

func (s *Segment) readMetadata(ctx context.Context, rowID uint32) (metadata.Document, error) {
	blob, err := s.metadataBytes(ctx, rowID, nil, nil)
	if err != nil || len(blob) == 0 {
		return nil, err
	}
	var md metadata.Document
	if err := md.UnmarshalBinary(blob); err != nil {
		return nil, err
	}
	return md, nil
}

// Fetch resolves RowIDs to payload columns.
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

	// Optimization: Allocate single backing array for vectors to reduce GC pressure
	var vectorBacking []float32
	dim := int(s.header.Dim)
	if fetchVectors {
		vectorBacking = make([]float32, len(rows)*dim)
	}

	for i, rowID := range rows {
		// Periodic context check (every 64 rows)
		if i&63 == 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
		}

		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}

		// Fetch ID
		id, err := s.readID(ctx, rowID, nil)
		if err != nil {
			return nil, err
		}
		batch.IDs[i] = id

		// Fetch Vector
		if fetchVectors {
			vec, err := s.Get(ctx, rowID)
			if err != nil {
				return nil, err
			}
			// Copy into backing array
			dst := vectorBacking[i*dim : (i+1)*dim]
			copy(dst, vec)
			batch.Vectors[i] = dst
		}

		// Fetch Metadata
		if fetchMetadata {
			md, err := s.readMetadata(ctx, rowID)
			if err != nil {
				return nil, err
			}
			batch.Metadatas[i] = md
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
	dim := 0
	if s.vectors == nil {
		dim = int(s.header.Dim)
	}
	fetchVectors, fetchMetadata, fetchPayloads := arena.PrepareColumns(len(rows), dim, cols)

	for i, rowID := range rows {
		// Periodic context check (every 64 rows)
		if i&63 == 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
		}

		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}

		// Fetch ID
		id, err := s.readID(ctx, rowID, nil)
		if err != nil {
			return nil, err
		}
		arena.IDs[i] = id

		if fetchVectors {
			vec := s.FetchVectorDirect(rowID)
			if vec == nil {
				vec = arena.AllocVectorSlice(i)
				if err := s.readVector(ctx, rowID, vec); err != nil {
					return nil, err
				}
			}
			arena.Vectors[i] = vec
		}
		if fetchMetadata {
			raw, err := s.metadataBytes(ctx, rowID, nil, nil)
			if err != nil {
				return nil, err
			}
			if len(raw) > 0 {
				md := arena.AcquireMetadata(i)
				if err := md.UnmarshalBinaryInto(raw); err != nil {
					return nil, err
				}
				arena.Metadatas[i] = *md
			}
		}

		// Fetch Payload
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
	// Recovery requests consecutive pages. Fetch each in one read.
	if s.ids == nil && len(rows) > 1 && s.header.PKOffset != 0 && uint64(rows[0])+uint64(len(rows)) <= uint64(s.header.RowCount) {
		contiguous := true
		for i, row := range rows {
			if row != rows[0]+uint32(i) {
				contiguous = false
				break
			}
		}
		if contiguous {
			if err := ctx.Err(); err != nil {
				return err
			}
			data := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(dst))), len(dst)*8)
			if err := readInto(ctx, s.blob, data, int64(s.header.PKOffset)+int64(rows[0])*8); err != nil {
				return err
			}
			return ctx.Err()
		}
	}
	for i, rowID := range rows {
		// Periodic context check (every 256 rows)
		if i&255 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		if rowID >= s.header.RowCount {
			return fmt.Errorf("rowID %d out of bounds", rowID)
		}
		id, err := s.readID(ctx, rowID, nil)
		if err != nil {
			return err
		}
		dst[i] = id
	}
	return nil
}

// FetchVectorsInto copies vectors for the given rows into dst.
// dst must have len >= len(rows)*dim.
// All vectors are always valid for diskann segment (no deletions at segment level).
func (s *Segment) FetchVectorsInto(ctx context.Context, rows []uint32, dim int, dst []float32) ([]bool, error) {
	if dim != int(s.header.Dim) {
		return nil, fmt.Errorf("dimension mismatch: got %d, expected %d", dim, s.header.Dim)
	}
	if len(dst) < len(rows)*dim {
		return nil, fmt.Errorf("dst too small: need %d, got %d", len(rows)*dim, len(dst))
	}

	for i, rowID := range rows {
		// Periodic context check (every 256 rows)
		if i&255 == 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			default:
			}
		}

		if rowID >= s.header.RowCount {
			return nil, fmt.Errorf("rowID %d out of bounds", rowID)
		}

		target := dst[i*dim : (i+1)*dim]
		if src := s.FetchVectorDirect(rowID); src != nil {
			copy(target, src)
		} else if err := s.readVector(ctx, rowID, target); err != nil {
			return nil, err
		}
	}

	return nil, nil // All valid
}

// FetchVectorDirect borrows a read-only vector until Close. Remote rows return nil.
func (s *Segment) FetchVectorDirect(rowID uint32) []float32 {
	if s.vectors == nil || rowID >= s.header.RowCount {
		return nil
	}
	dim := int(s.header.Dim)
	return s.vectors[int(rowID)*dim : int(rowID+1)*dim]
}

// Iterate iterates over all vectors in the segment.
// The context is used for cancellation during long iterations.
func (s *Segment) Iterate(ctx context.Context, fn func(rowID uint32, id model.ID, vec []float32, md metadata.Document, payload []byte) error) error {
	// A maintenance rewrite must not bless damaged bytes with a fresh checksum.
	if s.headerCRC != nil {
		if err := segment.VerifyBody(ctx, s.blob, s.data, HeaderSize, s.header.Checksum); err != nil {
			return err
		}
	}

	for i := 0; i < int(s.header.RowCount); i++ {
		// Periodic context check (every 256 rows)
		if i&255 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
			}
		}

		id, err := s.readID(ctx, uint32(i), nil)
		if err != nil {
			return err
		}
		vec, err := s.Get(ctx, uint32(i))
		if err != nil {
			return err
		}

		payload, err := s.payload.Read(ctx, uint32(i))
		if err != nil {
			return err
		}

		md, err := s.readMetadata(ctx, uint32(i))
		if err != nil {
			return err
		}

		if err := fn(uint32(i), id, vec, md, payload); err != nil {
			return err
		}
	}
	return nil
}

// Rerank computes exact distances for a candidate set.
func (s *Segment) Rerank(ctx context.Context, q []float32, cands []model.Candidate, dst []model.Candidate) ([]model.Candidate, error) {
	for i, c := range cands {
		// Periodic context check (every 64 candidates)
		if i&63 == 0 {
			select {
			case <-ctx.Done():
				return dst, ctx.Err()
			default:
			}
		}

		rowID := uint32(c.Loc.RowID)
		vec, err := s.Get(ctx, rowID)
		if err != nil {
			return dst, err
		}
		dist := s.distFunc(q, vec)
		c.Score = dist
		c.Approx = false
		dst = append(dst, c)
	}
	return dst, nil
}

// Size returns the size of the segment in bytes.
func (s *Segment) Size() int64 {
	if s.data != nil {
		return int64(len(s.data))
	}
	return s.blob.Size()
}

// Close closes the segment.
func (s *Segment) Close() error {
	return errors.Join(s.payload.Close(), s.blob.Close())
}

// Advise hints the kernel about access patterns.
func (s *Segment) Advise(pattern segment.AccessPattern) error {
	return nil
}

// A readWindow belongs to a single sequential scan. Its borrowed bytes are
// valid until the next read. A nil window issues an exact-sized point read.
type readWindow struct {
	offset int64
	data   []byte
}

func (w *readWindow) read(ctx context.Context, b blobstore.Blob, off int64, size int) ([]byte, error) {
	if off < 0 || size < 0 || int64(size) > b.Size()-off {
		return nil, io.ErrUnexpectedEOF
	}
	if w == nil || size > cap(w.data) {
		buf := make([]byte, size)
		return buf, readInto(ctx, b, buf, off)
	}
	start := off - w.offset
	if start < 0 || start > int64(len(w.data)-size) {
		w.data = w.data[:min(int64(cap(w.data)), b.Size()-off)]
		w.offset = off
		if err := readInto(ctx, b, w.data, off); err != nil {
			return nil, err
		}
		start = 0
	}
	return w.data[start : start+int64(size)], nil
}

func readInto(ctx context.Context, b blobstore.Blob, buf []byte, off int64) error {
	n, err := b.ReadAt(ctx, buf, off)
	if err == nil && n != len(buf) {
		return io.ErrUnexpectedEOF
	}
	return err
}

func (s *Segment) readID(ctx context.Context, row uint32, w *readWindow) (model.ID, error) {
	if row >= s.RowCount() {
		return 0, fmt.Errorf("row %d out of bounds", row)
	}
	if s.ids != nil {
		return s.ids[row], nil
	}
	if s.header.PKOffset == 0 {
		return 0, errors.New("missing graph key table")
	}
	buf, err := w.read(ctx, s.blob, int64(s.header.PKOffset)+int64(row)*8, 8)
	if err != nil {
		return 0, fmt.Errorf("read graph key at row %d: %w", row, err)
	}
	return model.ID(binary.LittleEndian.Uint64(buf)), nil
}

// readVector reads the vector for the given row from the blob.
func (s *Segment) readVector(ctx context.Context, rowID uint32, out []float32) error {
	dim := int(s.header.Dim)
	if len(out) != dim {
		return errors.New("output buffer size mismatch")
	}
	offset := int64(s.header.VectorOffset) + int64(rowID)*int64(dim)*4

	// The on-disk vectors use the same little-endian layout as mapped vectors.
	buf := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(out))), len(out)*4)
	return readInto(ctx, s.blob, buf, offset)
}

// readGraphNode reads the neighbors for the given row.
func (s *Segment) readGraphNode(ctx context.Context, rowID uint32, neighbors []uint32) ([]uint32, error) {
	maxDegree := int(s.header.MaxDegree)
	offset := int64(s.header.GraphOffset) + int64(rowID)*int64(maxDegree)*4

	if len(neighbors) != maxDegree {
		return nil, errors.New("invalid graph buffer size")
	}
	buf := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(neighbors))), maxDegree*4)
	return neighbors, readInto(ctx, s.blob, buf, offset)
}

func (s *Segment) loadSignNorm(_ context.Context) error {
	s.rq = quantization.NewSignNormQuantizer(int(s.header.Dim))

	// Calculate size: (Dim/64)*8 + 4 bytes per vector
	bytesPerVec := uint64(((int(s.header.Dim)+63)/64)*8 + 4)
	size := uint64(s.header.RowCount) * bytesPerVec
	offset := s.header.BQCodesOffset

	if s.data != nil {
		if offset+size > uint64(len(s.data)) {
			return errors.New("SignNorm codes section out of bounds")
		}
		s.pqCodes = s.data[offset : offset+size]
	}
	return nil
}
