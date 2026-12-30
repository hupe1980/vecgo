package diskann

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/hash"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/resource"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
)

// Writer builds a DiskANN segment.
type Writer struct {
	reserved  int64
	w         io.WriteSeeker
	payloadW  io.Writer
	segmentID uint64
	dim       int
	metric    distance.Metric
	rc        *resource.Controller

	// Configuration
	r            int     // Max degree
	l            int     // Search list size
	alpha        float32 // Pruning factor
	pqSubvectors int     // PQ M
	pqCentroids  int     // PQ K

	// Data
	vectors  [][]float32
	ids      []model.ID
	metadata [][]byte
	payloads [][]byte

	// Build state
	graph            [][]uint32
	entryPoint       uint32
	quantizationType quantization.Type
	pq               *quantization.ProductQuantizer
	iq               *quantization.Int4Quantizer

	compressedVectors [][]byte // Stores PQ codes or SignNorm codes or INT4

	distFunc distance.Func

	// Scratch buffers to reduce allocations in hot paths
	visited       searcher.VisitedSet
	expanded      searcher.VisitedSet
	scratchPool   []distNode
	scratchCands  []distNode
	scratchResult []uint32
	scratchBuf    [8]byte // Reused for binary writes
}

// Options for the DiskANN writer.
type Options struct {
	R                  int
	L                  int
	Alpha              float32
	QuantizationType   quantization.Type
	PQSubvectors       int
	PQCentroids        int
	ResourceController *resource.Controller
}

func DefaultOptions() Options {
	return Options{
		R:                64,
		L:                100,
		Alpha:            1.2,
		QuantizationType: quantization.TypeNone,
		PQSubvectors:     0, // Auto-detect or disable
		PQCentroids:      256,
	}
}

// NewWriter creates a new DiskANN segment writer.
func NewWriter(w io.WriteSeeker, payloadW io.Writer, segID uint64, dim int, metric distance.Metric, opts Options) *Writer {
	defaults := DefaultOptions()
	if opts.R == 0 {
		opts.R = defaults.R
	}
	if opts.L == 0 {
		opts.L = defaults.L
	}
	if opts.Alpha == 0 {
		opts.Alpha = defaults.Alpha
	}
	if opts.PQCentroids == 0 {
		opts.PQCentroids = defaults.PQCentroids
	}

	return &Writer{
		w:                w,
		payloadW:         payloadW,
		segmentID:        segID,
		dim:              dim,
		metric:           metric,
		rc:               opts.ResourceController,
		r:                opts.R,
		l:                opts.L,
		alpha:            opts.Alpha,
		quantizationType: opts.QuantizationType,
		pqSubvectors:     opts.PQSubvectors,
		pqCentroids:      opts.PQCentroids,
	}
}

// writeUint32 writes a uint32 without allocating.
func (w *Writer) writeUint32(wr io.Writer, v uint32) error {
	binary.LittleEndian.PutUint32(w.scratchBuf[:4], v)
	_, err := wr.Write(w.scratchBuf[:4])
	return err
}

// writeFloat32 writes a float32 without allocating.
func (w *Writer) writeFloat32(wr io.Writer, v float32) error {
	binary.LittleEndian.PutUint32(w.scratchBuf[:4], math.Float32bits(v))
	_, err := wr.Write(w.scratchBuf[:4])
	return err
}

// writeUint64 writes a uint64 without allocating.
func (w *Writer) writeUint64(wr io.Writer, v uint64) error {
	binary.LittleEndian.PutUint64(w.scratchBuf[:8], v)
	_, err := wr.Write(w.scratchBuf[:8])
	return err
}

// Add adds a vector and its ID to the segment.
func (w *Writer) Add(id model.ID, vec []float32, md metadata.Document, payload []byte) error {
	if len(vec) != w.dim {
		return errors.New("dimension mismatch")
	}
	var doc []byte
	if md != nil {
		var err error
		doc, err = md.MarshalBinary()
		if err != nil {
			return err
		}
	}
	w.vectors = append(w.vectors, slices.Clone(vec))
	w.ids = append(w.ids, id)
	w.payloads = append(w.payloads, payload)
	w.metadata = append(w.metadata, doc)
	return nil
}

// Write builds the graph and writes the segment to the underlying writer.
func (w *Writer) Write(ctx context.Context) error {
	if len(w.vectors) == 0 {
		return errors.New("no vectors to write")
	}

	if w.rc != nil {
		if err := w.rc.AcquireBackground(ctx); err != nil {
			return err
		}
		defer w.rc.ReleaseBackground()
		defer func() { w.rc.ReleaseMemory(w.reserved); w.reserved = 0 }()
	}

	// 1. Train Quantizer
	if w.quantizationType == quantization.TypePQ && w.pqSubvectors > 0 {
		if err := w.trainPQ(ctx); err != nil {
			return fmt.Errorf("train PQ: %w", err)
		}
	} else if w.quantizationType == quantization.TypeSignNorm {
		if err := w.trainSignNorm(ctx); err != nil {
			return fmt.Errorf("train SignNorm: %w", err)
		}
	} else if w.quantizationType == quantization.TypeINT4 {
		if err := w.trainInt4(ctx); err != nil {
			return fmt.Errorf("train INT4: %w", err)
		}
	}

	// 2. Build Graph (Vamana)
	if err := w.buildGraph(ctx); err != nil {
		return fmt.Errorf("build graph: %w", err)
	}

	// 2.5. Optimize Graph Layout (BFS Reordering)
	if err := w.reorderBFS(ctx); err != nil {
		return fmt.Errorf("reorder graph: %w", err)
	}

	return w.Flush()
}

func (w *Writer) reserve(size int64) error {
	if err := w.rc.AcquireMemory(size); err != nil {
		return err
	}
	w.reserved += size
	return nil
}

func (w *Writer) trainPQ(ctx context.Context) error {
	// Simple heuristic: if not enough vectors, don't use PQ or reduce params
	if len(w.vectors) < w.pqCentroids {
		w.quantizationType = quantization.TypeNone // Disable PQ
		return nil
	}

	pq, err := quantization.NewProductQuantizer(
		w.dim,
		w.pqSubvectors,
		w.pqCentroids,
	)
	if err != nil {
		return err
	}

	if err := pq.Train(w.vectors); err != nil {
		return err
	}
	w.pq = pq

	if w.rc != nil {
		size := int64(len(w.vectors) * w.pqSubvectors)
		if err := w.reserve(size); err != nil {
			return err
		}
	}

	w.compressedVectors = make([][]byte, len(w.vectors))
	for i, vec := range w.vectors {
		w.compressedVectors[i], err = pq.Encode(vec)
		if err != nil {
			return err
		}
	}
	return nil
}

func (w *Writer) trainSignNorm(ctx context.Context) error {
	rq := quantization.NewSignNormQuantizer(w.dim)

	// Estimate memory: (Dim/64)*8 + 4 bytes per vector
	bytesPerVec := ((w.dim+63)/64)*8 + 4
	if w.rc != nil {
		size := int64(len(w.vectors) * bytesPerVec)
		if err := w.reserve(size); err != nil {
			return err
		}
	}

	w.compressedVectors = make([][]byte, len(w.vectors))
	var err error
	for i, vec := range w.vectors {
		w.compressedVectors[i], err = rq.Encode(vec)
		if err != nil {
			return err
		}
	}
	return nil
}

func (w *Writer) trainInt4(ctx context.Context) error {
	iq := quantization.NewInt4Quantizer(w.dim)
	if err := iq.Train(w.vectors); err != nil {
		return err
	}
	w.iq = iq

	// Estimate memory: ceil(dim/2) bytes per vector
	bytesPerVec := (w.dim + 1) / 2
	if w.rc != nil {
		size := int64(len(w.vectors) * bytesPerVec)
		if err := w.reserve(size); err != nil {
			return err
		}
	}

	w.compressedVectors = make([][]byte, len(w.vectors))
	var err error
	for i, vec := range w.vectors {
		w.compressedVectors[i], err = iq.Encode(vec)
		if err != nil {
			return err
		}
	}
	return nil
}

func (w *Writer) buildGraph(ctx context.Context) error {
	distFunc, err := distance.Provider(w.metric)
	if err != nil {
		return err
	}
	w.distFunc = distFunc

	n := len(w.vectors)

	// Limit configuration-dependent allocations to what these rows can use.
	w.r = min(w.r, max(1, n-1))
	w.l = min(w.l, n)
	if w.r < 1 || w.l < 1 {
		return errors.New("graph degree and search breadth must be positive")
	}
	if w.rc != nil {
		estimated := int64(n) * (4*int64(w.r+1) + 2)
		if err := w.reserve(estimated); err != nil {
			return err
		}
	}
	w.graph = make([][]uint32, n)
	for i := range w.graph {
		w.graph[i] = make([]uint32, 0, w.r+1)
	}
	w.visited.EnsureCapacity(n)
	w.expanded.EnsureCapacity(n)
	w.scratchPool = make([]distNode, 0, w.l)
	w.scratchResult = make([]uint32, 0, w.l)
	w.scratchCands = make([]distNode, 0, w.l+w.r+1)

	// Calculate centroid to find entry point
	centroid := make([]float32, w.dim)
	for _, vec := range w.vectors {
		for j, val := range vec {
			centroid[j] += val
		}
	}
	for j := range centroid {
		centroid[j] /= float32(n)
	}

	// Find entry point (closest to centroid)
	minDist := float32(math.MaxFloat32)
	for i, vec := range w.vectors {
		d := w.dist(vec, centroid)
		if d < minDist {
			minDist = d
			w.entryPoint = uint32(i)
		}
	}

	// A partial Fisher-Yates shuffle samples distinct non-self neighbors.
	// Reuse the permutation for every node, bounding initialization at O(n*R).
	rng := rand.New(rand.NewPCG(w.segmentID, uint64(n))) // #nosec G404 -- deterministic graph construction
	perm := make([]uint32, n-1)
	for i := range perm {
		perm[i] = uint32(i)
	}
	for i := range n {
		if i&255 == 0 && ctx.Err() != nil {
			return ctx.Err()
		}
		for j := range min(w.r, len(perm)) {
			pos := j + rng.IntN(len(perm)-j)
			perm[j], perm[pos] = perm[pos], perm[j]
			neighbor := perm[j]
			if neighbor >= uint32(i) {
				neighbor++
			}
			w.graph[i] = append(w.graph[i], neighbor)
		}
	}

	// First establish local connections, then prune with the requested alpha.
	for pass := 0; pass < 2; pass++ {
		alpha := w.alpha
		if pass == 0 {
			alpha = 1.0 // First pass with alpha=1
		}

		for i := 0; i < n; i++ {
			// Check for cancellation periodically (every 100 nodes)
			if i%100 == 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
			}

			// Greedy search to find candidates
			candidates := w.greedySearch(w.vectors[i], w.entryPoint, w.l)

			// Robust prune
			w.graph[i] = w.robustPrune(uint32(i), candidates, w.r, alpha)

			// Add back-edges
			for _, neighbor := range w.graph[i] {
				w.addBackEdge(neighbor, uint32(i), w.r, alpha)
			}
		}
	}

	return nil
}

func (w *Writer) dist(v1, v2 []float32) float32 {
	if w.distFunc == nil {
		f, _ := distance.Provider(w.metric)
		w.distFunc = f
	}
	return w.distFunc(v1, v2)
}

func (w *Writer) greedySearch(query []float32, startNode uint32, l int) []uint32 {
	// Keep only the best L discovered rows. The cutoff can only improve,
	// so an evicted vertex can never enter the expansion list again.
	w.visited.Reset()
	w.expanded.Reset()
	w.visited.Visit(model.RowID(startNode))
	pool := w.scratchPool[:0]
	pool = append(pool, distNode{id: startNode, dist: w.dist(w.vectors[startNode], query)})
	for next := 0; next < len(pool); {
		current := pool[next].id
		next++
		if w.expanded.CheckAndVisit(model.RowID(current)) {
			continue
		}
		for _, id := range w.graph[current] {
			if w.visited.CheckAndVisit(model.RowID(id)) {
				continue
			}
			item := distNode{id: id, dist: w.dist(w.vectors[id], query)}
			if len(pool) == l && cmpDistNodeByDist(item, pool[l-1]) >= 0 {
				continue
			}
			pos, _ := slices.BinarySearchFunc(pool, item, cmpDistNodeByDist)
			if len(pool) < l {
				pool = append(pool, distNode{})
			}
			copy(pool[pos+1:], pool[pos:])
			pool[pos] = item
			next = min(next, pos)
		}
	}
	w.scratchPool = pool
	w.scratchResult = w.scratchResult[:0]
	for _, v := range pool {
		w.scratchResult = append(w.scratchResult, v.id)
	}
	return w.scratchResult
}

// robustPrune owns the node's adjacency slice. Collect the union before
// rewriting it, since inserting a back edge can pass that same slice.
func (w *Writer) robustPrune(node uint32, candidates []uint32, r int, alpha float32) []uint32 {
	w.visited.Reset()
	w.visited.Visit(model.RowID(node))
	cands := w.scratchCands[:0]
	for _, group := range [][]uint32{candidates, w.graph[node]} {
		for _, id := range group {
			if !w.visited.CheckAndVisit(model.RowID(id)) {
				cands = append(cands, distNode{id: id, dist: w.dist(w.vectors[id], w.vectors[node])})
			}
		}
	}
	w.scratchCands = cands
	sortDistNodes(cands)
	selected := w.graph[node][:0]
outer:
	for _, c := range cands {
		for _, s := range selected {
			if alpha*w.dist(w.vectors[c.id], w.vectors[s]) < c.dist {
				continue outer
			}
		}
		selected = append(selected, c.id)
		if len(selected) == r {
			break
		}
	}
	return selected
}

func (w *Writer) addBackEdge(src, dst uint32, r int, alpha float32) {
	// Check if exists
	for _, n := range w.graph[src] {
		if n == dst {
			return
		}
	}

	w.graph[src] = append(w.graph[src], dst)
	if len(w.graph[src]) > r {
		w.graph[src] = w.robustPrune(src, nil, r, alpha)
	}
}

func (w *Writer) Flush() error {
	// Calculate offsets

	// Vectors
	vectorSize := uint64(len(w.vectors) * w.dim * 4)

	// Graph
	// Fixed size: N * R * 4 bytes
	graphSize := uint64(len(w.vectors) * w.r * 4)

	// Compressed Vectors (PQ or SignNorm)
	compressedVectorsSize := uint64(0)
	if len(w.compressedVectors) > 0 {
		compressedVectorsSize = uint64(len(w.vectors) * len(w.compressedVectors[0]))
	}

	// We'll use a buffered writer
	bw := bufio.NewWriterSize(w.w, 4*1024*1024) // 4MB buffer

	// Placeholder header
	h := FileHeader{
		Magic:            MagicNumber,
		Version:          Version,
		SegmentID:        w.segmentID,
		RowCount:         uint32(len(w.vectors)),
		Dim:              uint32(w.dim),
		Metric:           uint8(w.metric),
		MaxDegree:        uint32(w.r),
		SearchListSize:   uint32(w.l),
		Entrypoint:       w.entryPoint,
		QuantizationType: uint8(w.quantizationType),
	}
	if w.quantizationType == quantization.TypePQ {
		h.PQSubvectors = uint16(w.pqSubvectors)
		h.PQCentroids = uint16(w.pqCentroids)
	}

	// Write header (will overwrite later with correct offsets)
	if _, err := bw.Write(h.Encode()); err != nil {
		return err
	}

	// Calculate Checksum of the body
	crc := hash.NewCRC32C()
	mw := io.MultiWriter(bw, crc)

	// Write Vectors
	h.VectorOffset = uint64(HeaderSize) // Assuming we are at start
	// Actually, we should track bytes written.
	bytesWritten := uint64(HeaderSize)

	for _, vec := range w.vectors {
		for _, v := range vec {
			if err := w.writeFloat32(mw, v); err != nil {
				return err
			}
		}
	}
	bytesWritten += vectorSize

	// Write Graph
	h.GraphOffset = bytesWritten
	for i := 0; i < len(w.vectors); i++ {
		var neighbors []uint32
		if i < len(w.graph) {
			neighbors = w.graph[i]
		}
		// Write neighbors, padded to R
		for j := 0; j < w.r; j++ {
			val := uint32(0xFFFFFFFF) // Sentinel
			if j < len(neighbors) {
				val = neighbors[j]
			}
			if err := w.writeUint32(mw, val); err != nil {
				return err
			}
		}
	}
	bytesWritten += graphSize

	// Write Compressed Vectors (PQ or SignNorm or INT4)
	if len(w.compressedVectors) > 0 {
		if w.quantizationType == quantization.TypePQ || w.quantizationType == quantization.TypeINT4 {
			h.PQCodesOffset = bytesWritten
		} else if w.quantizationType == quantization.TypeSignNorm {
			h.BQCodesOffset = bytesWritten
		}

		for _, code := range w.compressedVectors {
			if _, err := mw.Write(code); err != nil {
				return err
			}
		}
		bytesWritten += compressedVectorsSize

		// Write PQ Codebooks if PQ
		if w.quantizationType == quantization.TypePQ && w.pq != nil {
			h.PQCodebookOffset = bytesWritten
			// Serialize PQ
			codebooks, scales, offsets := w.pq.Codebooks()

			// Write scales
			if err := binary.Write(mw, binary.LittleEndian, scales); err != nil {
				return err
			}
			bytesWritten += uint64(len(scales) * 4)

			// Write offsets
			if err := binary.Write(mw, binary.LittleEndian, offsets); err != nil {
				return err
			}
			bytesWritten += uint64(len(offsets) * 4)

			// Write codebooks
			if err := binary.Write(mw, binary.LittleEndian, codebooks); err != nil {
				return err
			}
			bytesWritten += uint64(len(codebooks)) // int8 = 1 byte
		} else if w.quantizationType == quantization.TypeINT4 && w.iq != nil {
			// Write INT4 params (Min, Diff)
			h.PQCodebookOffset = bytesWritten
			b, err := w.iq.MarshalBinary()
			if err != nil {
				return err
			}
			if _, err := mw.Write(b); err != nil {
				return err
			}
			bytesWritten += uint64(len(b))
		}
	}

	// Write IDs
	h.PKOffset = bytesWritten

	// Calculate blob - use scratchBuf to avoid per-write allocations
	var pkBlob bytes.Buffer
	pkBlob.Grow(len(w.ids) * 8)

	for _, id := range w.ids {
		binary.LittleEndian.PutUint64(w.scratchBuf[:8], uint64(id))
		_, _ = pkBlob.Write(w.scratchBuf[:8]) // bytes.Buffer.Write never fails
	}

	// Write Blob
	if _, err := mw.Write(pkBlob.Bytes()); err != nil {
		return err
	}
	bytesWritten += uint64(pkBlob.Len())

	// Write Metadata
	h.MetadataOffset = bytesWritten
	// 1. Calculate offsets
	mdOffsets := make([]uint64, len(w.vectors)+1)
	currentOffset := uint64(0)
	for i, md := range w.metadata {
		mdOffsets[i] = currentOffset
		if md != nil {
			currentOffset += uint64(len(md))
		}
	}
	mdOffsets[len(w.vectors)] = currentOffset

	// 2. Write Offsets
	if err := binary.Write(mw, binary.LittleEndian, mdOffsets); err != nil {
		return err
	}

	// 3. Write Data
	for _, md := range w.metadata {
		if md != nil {
			if _, err := mw.Write(md); err != nil {
				return err
			}
		}
	}
	// Flush
	if err := bw.Flush(); err != nil {
		return err
	}

	// Publish a complete header before syncing the file.
	h.Checksum = crc.Sum32()
	if _, err := w.w.Seek(0, io.SeekStart); err != nil {
		return err
	}
	if _, err := w.w.Write(h.Encode()); err != nil {
		return err
	}
	if syncer, ok := w.w.(interface{ Sync() error }); ok {
		if err := syncer.Sync(); err != nil {
			return err
		}
	}

	// Write payloads
	if w.payloadW != nil {
		// 1. Count
		if err := w.writeUint32(w.payloadW, uint32(len(w.payloads))); err != nil {
			return err
		}

		// 2. Offsets
		offset := uint64(0)
		for _, p := range w.payloads {
			if err := w.writeUint64(w.payloadW, offset); err != nil {
				return err
			}
			offset += uint64(len(p))
		}
		// Write total size as last offset (so we can calculate size of last element)
		if err := w.writeUint64(w.payloadW, offset); err != nil {
			return err
		}

		// 3. Data
		for _, p := range w.payloads {
			if _, err := w.payloadW.Write(p); err != nil {
				return err
			}
		}
	}

	return nil
}
