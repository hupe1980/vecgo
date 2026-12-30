package diskann

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"math"
	"os"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/internal/searcher"
	"github.com/hupe1980/vecgo/internal/segment"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// memoryBlob implements both Blob and Mappable for testing
type memoryBlob struct {
	data []byte
}

func (m *memoryBlob) ReadAt(_ context.Context, p []byte, off int64) (n int, err error) {
	if off >= int64(len(m.data)) {
		return 0, io.EOF
	}
	n = copy(p, m.data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (m *memoryBlob) Size() int64 {
	return int64(len(m.data))
}

func (m *memoryBlob) Close() error { return nil }

func (m *memoryBlob) Bytes() ([]byte, error) {
	return m.data, nil
}

func (m *memoryBlob) ReadRange(_ context.Context, off, length int64) (io.ReadCloser, error) {
	if off < 0 {
		return nil, io.EOF
	}
	if off >= int64(len(m.data)) {
		return io.NopCloser(bytes.NewReader(nil)), nil
	}
	if off+length > int64(len(m.data)) {
		length = int64(len(m.data)) - off
	}
	return io.NopCloser(bytes.NewReader(m.data[off : off+length])), nil
}

// nonMappableBlob implements Blob but NOT Mappable
type nonMappableBlob struct {
	data []byte
}

func (m *nonMappableBlob) ReadAt(_ context.Context, p []byte, off int64) (n int, err error) {
	if off >= int64(len(m.data)) {
		return 0, io.EOF
	}
	n = copy(p, m.data[off:])
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (m *nonMappableBlob) Size() int64 {
	return int64(len(m.data))
}

func (m *nonMappableBlob) Close() error { return nil }

func (m *nonMappableBlob) ReadRange(_ context.Context, off, length int64) (io.ReadCloser, error) {
	if off < 0 {
		return nil, io.EOF
	}
	if off >= int64(len(m.data)) {
		return io.NopCloser(bytes.NewReader(nil)), nil
	}
	if off+length > int64(len(m.data)) {
		length = int64(len(m.data)) - off
	}
	return io.NopCloser(bytes.NewReader(m.data[off : off+length])), nil
}

func TestOpen_Errors(t *testing.T) {
	header := FileHeader{
		Magic:    MagicNumber,
		Version:  Version,
		RowCount: 10,
		Dim:      128,
	}
	headerBytes := header.Encode()

	t.Run("FileTooSmall", func(t *testing.T) {
		blob := &memoryBlob{data: make([]byte, HeaderSize-1)}
		_, err := Open(context.Background(), blob)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "too small")
	})

	t.Run("HeaderDecodeFail", func(t *testing.T) {
		badData := make([]byte, HeaderSize)
		copy(badData, headerBytes)
		badData[0] = 0 // Bad magic
		blob := &memoryBlob{data: badData}
		_, err := Open(context.Background(), blob)
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "magic")
	})

	t.Run("ChecksumMismatch", func(t *testing.T) {
		h := header
		h.Checksum = 0xDEADBEEF
		data := make([]byte, HeaderSize+100)
		copy(data, h.Encode())
		blob := &memoryBlob{data: data}
		_, err := Open(context.Background(), blob, WithVerifyChecksum(true))
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "checksum mismatch")
	})

	t.Run("VectorSectionOutOfBounds", func(t *testing.T) {
		h := header
		h.VectorOffset = 1000000
		blob := &memoryBlob{data: h.Encode()}
		_, err := Open(context.Background(), blob)
		assert.Error(t, err)
	})
}

func TestOpen_NonMappable(t *testing.T) {
	h := FileHeader{
		Magic:        MagicNumber,
		Version:      Version,
		RowCount:     0,
		Dim:          16,
		PKOffset:     HeaderSize,
		VectorOffset: HeaderSize,
	}
	data := h.Encode()

	blob := &nonMappableBlob{data: data}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	defer s.Close()
	assert.Equal(t, int64(len(data)), s.Size())
}

func TestSegment_Close(t *testing.T) {
	h := FileHeader{
		Magic:        MagicNumber,
		Version:      Version,
		RowCount:     0,
		Dim:          16,
		PKOffset:     HeaderSize,
		VectorOffset: HeaderSize,
	}
	blob := &memoryBlob{data: h.Encode()}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	err = s.Close()
	assert.NoError(t, err)
}

func TestNonMappable_Integration(t *testing.T) {
	f, err := os.CreateTemp("", "diskann_integration")
	require.NoError(t, err)
	defer os.Remove(f.Name())

	opts := Options{R: 4, L: 10}
	w := NewWriter(f, nil, 123, 2, distance.MetricL2, opts)
	require.NoError(t, w.Add(model.ID(1), []float32{1.0, 0.0}, nil, nil))
	require.NoError(t, w.Add(model.ID(2), []float32{0.0, 1.0}, nil, nil))
	require.NoError(t, w.Write(context.Background()))
	f.Close()

	content, err := os.ReadFile(f.Name())
	require.NoError(t, err)

	blob := &nonMappableBlob{data: content}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	defer s.Close()

	sc := searcher.Get()
	defer searcher.Put(sc)
	sc.Heap.Reset(false)

	err = s.Search(context.Background(), []float32{1.0, 0.0}, 2, nil, model.SearchOptions{}, sc)
	require.NoError(t, err)
	assert.GreaterOrEqual(t, sc.Heap.Len(), 1)

	vec, err := s.Get(context.Background(), 0)
	require.NoError(t, err)
	assert.Equal(t, float32(1.0), vec[0])
}

func TestExtras_Integration(t *testing.T) {
	f, err := os.CreateTemp("", "diskann_extras")
	require.NoError(t, err)
	defer os.Remove(f.Name())

	opts := Options{R: 4, L: 10}
	w := NewWriter(f, nil, 123, 2, distance.MetricL2, opts)

	md := metadata.Document{"key": metadata.String("value")}
	require.NoError(t, w.Add(model.ID(1), []float32{1.0, 0.0}, md, nil))
	require.NoError(t, w.Add(model.ID(2), []float32{0.0, 1.0}, nil, nil))
	require.NoError(t, w.Write(context.Background()))
	f.Close()

	content, err := os.ReadFile(f.Name())
	require.NoError(t, err)

	blob := &memoryBlob{data: content}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	defer s.Close()

	count := 0
	err = s.Iterate(context.Background(), func(rowID uint32, id model.ID, vec []float32, md metadata.Document, p []byte) error {
		count++
		if rowID == 0 {
			assert.Equal(t, float32(1.0), vec[0])
			require.NotNil(t, md)
			assert.Equal(t, "value", md["key"].StringValue())
		}
		if rowID == 1 {
			assert.Nil(t, md)
		}
		return nil
	})
	require.NoError(t, err)
	assert.Equal(t, 2, count)

	ids := make([]model.ID, 2)
	err = s.FetchIDs(context.Background(), []uint32{0, 1}, ids)
	require.NoError(t, err)
	assert.Equal(t, model.ID(1), ids[0])

	batch, err := s.FetchInto(context.Background(), []uint32{0}, nil, segment.NewFetchArena())
	require.NoError(t, err)
	assert.NotNil(t, batch)
}

func TestPQ_Integration(t *testing.T) {
	// t.Skip("PQ integration test disabled due to panic in quantization")
	f, err := os.CreateTemp("", "diskann_pq")
	require.NoError(t, err)
	defer os.Remove(f.Name())

	opts := Options{
		R:            4,
		L:            10,
		PQSubvectors: 2,
	}
	w := NewWriter(f, nil, 123, 4, distance.MetricL2, opts)

	for i := 0; i < 256; i++ {
		vec := []float32{float32(i), float32(i), float32(i), float32(i)}
		require.NoError(t, w.Add(model.ID(uint64(i)), vec, nil, nil))
	}
	require.NoError(t, w.Write(context.Background()))
	f.Close()

	content, err := os.ReadFile(f.Name())
	require.NoError(t, err)

	blob := &memoryBlob{data: content}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	defer s.Close()

	sc := searcher.Get()
	defer searcher.Put(sc)
	sc.Heap.Reset(false)

	err = s.Search(context.Background(), []float32{0, 0, 0, 0}, 2, nil, model.SearchOptions{}, sc)
	require.NoError(t, err)
	assert.Greater(t, sc.Heap.Len(), 0)
}

func TestSignNorm_Integration(t *testing.T) {
	f, err := os.CreateTemp("", "diskann_signnorm")
	require.NoError(t, err)
	defer os.Remove(f.Name())

	opts := Options{
		R:                4,
		L:                10,
		QuantizationType: quantization.TypeSignNorm,
	}
	w := NewWriter(f, nil, 123, 4, distance.MetricL2, opts)

	for i := 0; i < 256; i++ {
		vec := []float32{float32(i), float32(i), float32(i), float32(i)}
		require.NoError(t, w.Add(model.ID(uint64(i)), vec, nil, nil))
	}
	require.NoError(t, w.Write(context.Background()))
	f.Close()

	content, err := os.ReadFile(f.Name())
	require.NoError(t, err)

	blob := &memoryBlob{data: content}
	s, err := Open(context.Background(), blob)
	require.NoError(t, err)
	defer s.Close()

	sc := searcher.Get()
	defer searcher.Put(sc)
	sc.Heap.Reset(false)

	err = s.Search(context.Background(), []float32{0, 0, 0, 0}, 2, nil, model.SearchOptions{}, sc)
	require.NoError(t, err)
	assert.Greater(t, sc.Heap.Len(), 0)
}

func TestRemoteExactWindows(t *testing.T) {
	ctx := t.Context()
	out, err := os.CreateTemp(t.TempDir(), "graph")
	require.NoError(t, err)
	writer := NewWriter(out, nil, 1<<33, 4, distance.MetricL2, Options{R: 4, L: 12})
	for i := range 530 {
		md := metadata.Document{"tag": metadata.Int(int64(i % 2))}
		if i == 12 {
			md["body"] = metadata.String(string(make([]byte, 40000)))
		}
		require.NoError(t, writer.Add(model.ID(i+1), []float32{float32(i), 2, 3, 4}, md, nil))
	}
	require.NoError(t, writer.Write(ctx))
	require.NoError(t, out.Close())
	data, err := os.ReadFile(out.Name())
	require.NoError(t, err)
	counter := &keyCounter{nonMappableBlob: &nonMappableBlob{data: data}}
	remote, err := Open(ctx, counter)
	require.NoError(t, err)
	defer remote.Close()
	local, err := Open(ctx, &memoryBlob{data: data})
	require.NoError(t, err)
	defer local.Close()
	require.Nil(t, remote.FetchVectorDirect(0))
	batch, err := remote.FetchInto(ctx, []uint32{0, 510}, []string{segment.ColVector}, segment.NewFetchArena())
	require.NoError(t, err)
	require.Equal(t, local.FetchVectorDirect(0), batch.Vector(0))
	require.Equal(t, local.FetchVectorDirect(510), batch.Vector(1))
	opts := model.SearchOptions{Filter: metadata.NewFilterSet(metadata.Filter{Key: "tag", Operator: metadata.OpEqual, Value: metadata.Int(0)})}
	a, b := searcher.Get(), searcher.Get()
	defer searcher.Put(a)
	defer searcher.Put(b)
	q := []float32{5, 1, 1, 1}
	for _, sc := range []*searcher.Searcher{a, b} {
		sc.Heap.Reset(false)
	}
	require.NoError(t, remote.Search(ctx, q, 530, nil, opts, a))
	require.NoError(t, local.Search(ctx, q, 530, nil, opts, b))
	require.Len(t, a.Heap.Candidates, 265)
	require.Equal(t, b.Heap.Candidates, a.Heap.Candidates)
	require.Equal(t, model.SegmentID(1<<33), a.Heap.Candidates[0].ToModel().Loc.SegmentID)

	counter.reads = 0
	seen := 0
	require.NoError(t, remote.Iterate(ctx, func(row uint32, id model.ID, vec []float32, md metadata.Document, _ []byte) error {
		require.Equal(t, uint32(seen), row)
		require.Equal(t, local.ids[row], id)
		require.Equal(t, local.FetchVectorDirect(row), vec)
		require.Equal(t, metadata.Int(int64((id-1)%2)), md["tag"])
		if id == 13 {
			require.Equal(t, metadata.String(string(make([]byte, 40000))), md["body"])
		}
		seen++
		return nil
	}))
	require.Equal(t, 530, seen)
	t.Logf("iteration reads=%d", counter.reads)
	require.LessOrEqual(t, counter.reads, 10)

}

func graphPair(t testing.TB, kind quantization.Type) (*Segment, *Segment) {
	t.Helper()
	ctx := t.Context()
	file, err := os.CreateTemp(t.TempDir(), "graph")
	require.NoError(t, err)
	writer := NewWriter(file, nil, 49, 32, distance.MetricL2, Options{R: 8, L: 16, QuantizationType: kind, PQCentroids: 16, PQSubvectors: 4})
	for i := range 320 {
		v := make([]float32, 32)
		for j := range v {
			v[j] = float32(((i + 1) * (j + 3)) % 97)
		}
		require.NoError(t, writer.Add(model.ID(i+1), v, nil, nil))
	}
	require.NoError(t, writer.Write(ctx))
	require.NoError(t, file.Close())
	data, err := os.ReadFile(file.Name())
	require.NoError(t, err)
	mapped, err := Open(ctx, &memoryBlob{data: data})
	require.NoError(t, err)
	remote, err := Open(ctx, &nonMappableBlob{data: data})
	require.NoError(t, err)
	t.Cleanup(func() { mapped.Close(); remote.Close() })
	return mapped, remote
}

func TestGraphScratch(t *testing.T) {
	a, b := searcher.Get(), searcher.Get()
	defer searcher.Put(a)
	defer searcher.Put(b)
	for _, kind := range []quantization.Type{quantization.TypeNone, quantization.TypePQ, quantization.TypeINT4, quantization.TypeSignNorm} {
		mapped, remote := graphPair(t, kind)
		for _, row := range []uint32{1, 235, 8, 1} {
			q := mapped.FetchVectorDirect(row)
			a.Reset()
			b.Reset()
			require.NoError(t, mapped.Search(t.Context(), q, 10, nil, model.SearchOptions{}, a))
			require.NoError(t, remote.Search(t.Context(), q, 10, nil, model.SearchOptions{}, b))
			require.Len(t, a.Heap.Candidates, 10)
			require.Equal(t, a.Heap.Candidates, b.Heap.Candidates)
		}
	}
}

func BenchmarkGraphRange(b *testing.B) {
	for _, kind := range []quantization.Type{quantization.TypeNone, quantization.TypePQ} {
		b.Run(kind.String(), func(b *testing.B) {
			mapped, remote := graphPair(b, kind)
			sc := searcher.Get()
			defer searcher.Put(sc)
			q := mapped.FetchVectorDirect(7)
			b.ReportAllocs()
			for b.Loop() {
				sc.Reset()
				if err := remote.Search(b.Context(), q, 10, nil, model.SearchOptions{}, sc); err != nil || sc.Heap.Len() != 10 {
					b.Fatal(err)
				}
			}
		})
	}
}

type unavailableRange struct{ *nonMappableBlob }

func (b unavailableRange) ReadAt(context.Context, []byte, int64) (int, error) {
	return 0, io.ErrClosedPipe
}
func TestRemoteIDFailure(t *testing.T) {
	_, s := graphPair(t, quantization.TypeNone)
	s.blob = unavailableRange{s.blob.(*nonMappableBlob)}
	require.ErrorIs(t, s.FetchIDs(t.Context(), []uint32{0}, make([]model.ID, 1)), io.ErrClosedPipe)
}

func TestDisconnectedGraph(t *testing.T) {
	// Replace all edges with self loops to model a component smaller than k.
	mapped, _ := graphPair(t, quantization.TypeNone)
	for i := range mapped.graph {
		mapped.graph[i] = uint32(i / int(mapped.header.MaxDegree))
	}
	a, b := searcher.Get(), searcher.Get()
	defer searcher.Put(a)
	defer searcher.Put(b)
	q := mapped.FetchVectorDirect(72)
	require.NoError(t, mapped.Search(t.Context(), q, 10, nil, model.SearchOptions{}, a))
	require.NoError(t, mapped.Search(t.Context(), q, 10, nil, model.SearchOptions{Exact: true}, b))
	require.Equal(t, b.Heap.Candidates, a.Heap.Candidates)
	require.Equal(t, 1, a.FilterGateStats.BruteForceSegments)
}

type keyCounter struct {
	*nonMappableBlob
	reads int
}

func (b *keyCounter) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	b.reads++
	return b.nonMappableBlob.ReadAt(ctx, p, off)
}

func TestRemoteKeyPage(t *testing.T) {
	raw := make([]byte, 8)
	for i := range 5 {
		raw = binary.LittleEndian.AppendUint64(raw, uint64(i+1))
	}
	b := &keyCounter{nonMappableBlob: &nonMappableBlob{data: raw}}
	s := &Segment{blob: b, header: &FileHeader{RowCount: 5, PKOffset: 8}}
	dst := make([]model.ID, 3)
	require.NoError(t, s.FetchIDs(t.Context(), []uint32{1, 2, 3}, dst))
	require.Equal(t, 1, b.reads)
	require.Equal(t, []model.ID{2, 3, 4}, dst)
	require.NoError(t, s.FetchIDs(t.Context(), []uint32{3, 1, 3}, dst))
	require.Equal(t, []model.ID{4, 2, 4}, dst)
	require.Error(t, s.FetchIDs(t.Context(), []uint32{3, 4, 5}, dst))
}

func TestRemoteIterationPages(t *testing.T) {
	// One partial last page and a single vector wider than a page.
	for _, dim := range []int{257, (64<<10)/4 + 1} {
		rows := 129
		if dim > 1000 {
			rows = 2
		}
		const base = 8
		keys := base + 4*dim*rows
		raw := make([]byte, keys+8*rows)
		for row := range rows {
			binary.LittleEndian.PutUint64(raw[keys+8*row:], uint64(row+1))
			binary.LittleEndian.PutUint32(raw[base+4*((row+1)*dim-1):], math.Float32bits(float32(row+1)))
		}
		counter := &keyCounter{nonMappableBlob: &nonMappableBlob{data: raw}}
		s := &Segment{blob: counter, header: &FileHeader{RowCount: uint32(rows), Dim: uint32(dim), PKOffset: uint64(keys), VectorOffset: base}}
		seen := 0
		err := s.Iterate(t.Context(), func(row uint32, id model.ID, vec []float32, _ metadata.Document, _ []byte) error {
			require.EqualValues(t, seen, row)
			require.EqualValues(t, seen+1, id)
			require.Len(t, vec, dim)
			require.Equal(t, float32(id), vec[dim-1])
			seen++
			return nil
		})
		require.NoError(t, err)
		require.Equal(t, rows, seen)
		require.LessOrEqual(t, counter.reads, 4)
	}
}
