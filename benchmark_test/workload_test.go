package benchmark_test

import (
	"cmp"
	"context"
	"encoding/json"
	"flag"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/blobstore"
	"github.com/hupe1980/vecgo/internal/simd"
	"github.com/hupe1980/vecgo/metadata"
)

var (
	reportFile    = flag.String("filter-report", "", "new JSON report path, enables TestFilterWorkload")
	reportLayout  = flag.String("filter-layout", "flat", "active, flat, graph or remote")
	reportRows    = flag.Int("filter-rows", 10000, "number of synthetic rows")
	reportDim     = flag.Int("filter-dim", 384, "dimensions")
	reportQueries = flag.Int("filter-queries", 1000, "queries per cell per repetition")
)

const filterK = 10

type filterRun struct {
	Schema, Rows, Dim, Queries, K, Procs int
	Seed                                 uint64
	Metric, Layout, Go, OS, Arch, ISA    string
}

func (r filterRun) valid() bool {
	switch r.Layout {
	case "active", "flat", "graph", "remote":
	default:
		return false
	}
	return r.Rows >= 100 && r.Rows <= 100000 && r.Rows%100 == 0 && r.Dim >= 2 && r.Dim <= 1536 && r.Queries >= 1 && r.Queries <= 1000
}

type cell struct {
	Label    string
	Eligible int
}
type neighbor struct {
	id    vecgo.ID
	score float64
}
type reference struct {
	best    []neighbor
	rank    *int
	nearTie bool
}

// The reference knows nothing about the engine's indexes, SIMD or heap.
func scalarOrder(data [][]float32, q []float32, deleted map[vecgo.ID]bool) []neighbor {
	ranked := make([]neighbor, 0, len(data))
	for i, v := range data {
		id := vecgo.ID(i + 1)
		if deleted[id] {
			continue
		}
		var d float64
		for j, x := range v {
			delta := float64(x) - float64(q[j])
			d += delta * delta
		}
		ranked = append(ranked, neighbor{id, d})
	}
	slices.SortFunc(ranked, func(a, b neighbor) int {
		if a.score != b.score {
			return cmp.Compare(a.score, b.score)
		}
		return cmp.Compare(a.id, b.id)
	})
	return ranked
}
func (c cell) accepts(doc metadata.Document) bool {
	v, ok := doc[c.Label]
	return ok && v.Kind == metadata.KindInt && v.I64 < int64(c.Eligible)
}
func (c cell) truth(order []neighbor, docs []metadata.Document) reference {
	var ref reference
	for i, n := range order {
		if !c.accepts(docs[n.id-1]) {
			continue
		}
		if len(ref.best) == filterK {
			last := ref.best[filterK-1].score
			ref.nearTie = n.score > last && n.score-last <= 1e-6*max(1, last)
			break
		}
		ref.best = append(ref.best, n)
		if len(ref.best) == filterK {
			rank := i + 1
			ref.rank = &rank
		}
	}
	return ref
}

type quality struct {
	Hits, Unique         int
	Recall, Fill, Excess *float64
}

func (ref reference) evaluate(rows []vecgo.Candidate, c cell, docs []metadata.Document) quality {
	var m quality
	var sum float64
	seen := make(map[vecgo.ID]bool)
	for _, row := range rows[:min(len(rows), filterK)] {
		if row.ID == 0 || uint64(row.ID) > uint64(len(docs)) || seen[row.ID] || !c.accepts(docs[row.ID-1]) {
			continue
		}
		seen[row.ID] = true
		if m.Unique < len(ref.best) {
			sum += max(0, float64(row.Score)-ref.best[m.Unique].score)
		}
		m.Unique++
	}
	for _, n := range ref.best {
		if seen[n.id] {
			m.Hits++
		}
	}
	if len(ref.best) > 0 {
		recall := float64(m.Hits) / float64(len(ref.best))
		fill := float64(m.Unique) / float64(len(ref.best))
		m.Recall, m.Fill = &recall, &fill
	}
	if m.Unique > 0 {
		excess := sum / float64(m.Unique)
		m.Excess = &excess
	}
	return m
}

type filterMeter struct {
	blobstore.BlobStore
	requests, bytes atomic.Int64
}
type meteredRange struct {
	blobstore.Blob
	meter *filterMeter
}

func (s *filterMeter) Open(ctx context.Context, key string) (blobstore.Blob, error) {
	b, err := s.BlobStore.Open(ctx, key)
	if err != nil {
		return nil, err
	}
	return meteredRange{b, s}, nil
}

// Measure bytes consumed through both streaming and random reads.
type meteredStream struct {
	io.ReadCloser
	meter *filterMeter
}

func (s meteredStream) Read(p []byte) (int, error) {
	n, err := s.ReadCloser.Read(p)
	s.meter.bytes.Add(int64(n))
	return n, err
}

func (b meteredRange) ReadRange(ctx context.Context, off, length int64) (io.ReadCloser, error) {
	r, err := b.Blob.ReadRange(ctx, off, length)
	b.meter.requests.Add(1)
	if err != nil {
		return nil, err
	}
	return meteredStream{r, b.meter}, nil
}

func (b meteredRange) ReadAt(ctx context.Context, p []byte, off int64) (int, error) {
	n, err := b.Blob.ReadAt(ctx, p, off)
	b.meter.bytes.Add(int64(n))
	b.meter.requests.Add(1)
	return n, err
}

type observation struct {
	Query        int
	LatencyNS    int64
	Reads, Bytes int64
	Rank         *int
	NearTie      bool
	quality
}
type measurement struct {
	cell
	Run                 int
	Strategy            string
	Allocs              float64
	P50NS, P95NS, P99NS int64
	Samples             []observation
}

func (r filterRun) inputs() ([][]float32, []metadata.Document, [][]float32) {
	rng := rand.New(rand.NewPCG(r.Seed, 17))
	vector := func() []float32 {
		v := make([]float32, r.Dim)
		for i := 1; i < len(v); i++ {
			v[i] = float32(rng.IntN(7) - 3)
		}
		return v
	}
	// Integer inputs keep every partial squared distance exact in float32.
	// Shuffle proximity independently of physical row order and independent labels.
	near, random := rng.Perm(r.Rows), rng.Perm(r.Rows)
	data := make([][]float32, r.Rows)
	docs := make([]metadata.Document, r.Rows)
	for i, x := range near {
		data[i] = vector()
		data[i][0] = float32(x * 1024 / r.Rows)
		docs[i] = metadata.Document{"near": metadata.Int(int64(x)), "far": metadata.Int(int64(r.Rows - 1 - x)), "random": metadata.Int(int64(random[i]))}
	}
	queries := make([][]float32, r.Queries)
	for i := range queries {
		queries[i] = vector()
	}
	return data, docs, queries
}

func TestFilterWorkload(t *testing.T) {
	if *reportFile == "" {
		t.Skip("set -filter-report to run the synthetic workload")
	}
	r := filterRun{Schema: 1, Seed: 42, K: filterK, Rows: *reportRows, Dim: *reportDim, Queries: *reportQueries, Layout: *reportLayout, Metric: "squared L2", Go: runtime.Version(), OS: runtime.GOOS, Arch: runtime.GOARCH, ISA: simd.ActiveISA().String(), Procs: runtime.GOMAXPROCS(0)}
	if !r.valid() {
		t.Fatal("expected 100..100000 rows in multiples of 100, 2..1536 dimensions, 1..1000 queries and a supported layout")
	}
	data, docs, queries := r.inputs()
	cells := []cell{{"near", 0}, {"near", 5}}
	for _, pct := range []int{1, 10, 50} {
		for _, label := range []string{"near", "random", "far"} {
			cells = append(cells, cell{label, r.Rows * pct / 100})
		}
	}
	refs := make(map[cell][]reference)
	for _, q := range queries {
		order := scalarOrder(data, q, nil)
		for _, c := range cells {
			refs[c] = append(refs[c], c.truth(order, docs))
		}
	}
	ctx := t.Context()
	meter := &filterMeter{BlobStore: blobstore.NewMemoryStore()}
	backend := vecgo.Local(t.TempDir())
	if r.Layout == "remote" {
		backend = vecgo.Remote(meter)
	}
	db, err := vecgo.Open(ctx, backend, vecgo.Create(r.Dim, vecgo.MetricL2), vecgo.WithCompactionThreshold(math.MaxInt), vecgo.WithDiskANNThreshold(1))
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if db != nil {
			if err := db.Close(); err != nil {
				t.Error(err)
			}
		}
	}()
	ids, err := db.BatchInsertDeferred(ctx, data, docs, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, id := range ids {
		if id != vecgo.ID(i+1) {
			t.Fatalf("unexpected generated ID %d", id)
		}
	}
	if r.Layout != "active" {
		if err := db.Commit(ctx); err != nil {
			t.Fatal(err)
		}
	}
	if r.Layout == "graph" || r.Layout == "remote" {
		if err := db.CompactWithContext(ctx, []vecgo.SegmentID{1}, 1); err != nil {
			t.Fatal(err)
		}
	}
	if r.Layout == "remote" {
		if err := db.Close(); err != nil {
			t.Fatal(err)
		}
		meter.requests.Store(0)
		meter.bytes.Store(0)
		db, err = vecgo.Open(ctx, backend, vecgo.ReadOnly())
		if err != nil {
			t.Fatal(err)
		}
	}
	report := struct {
		filterRun
		OpenReads, OpenBytes int64
		Cells                []measurement
	}{filterRun: r, OpenReads: meter.requests.Load(), OpenBytes: meter.bytes.Load()}
	// Rotate the starting cell to avoid giving one distribution every first run.
	for run := range 5 {
		for i := range cells {
			c := cells[(i+run)%len(cells)]
			report.Cells = append(report.Cells, measureFilter(t, db, c, docs, queries, refs[c], meter, run))
		}
	}
	f, err := os.OpenFile(*reportFile, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	err = json.NewEncoder(f).Encode(report)
	if e := f.Close(); e != nil {
		t.Error(e)
	}
	if err != nil {
		t.Fatal(err)
	}
}

func measureFilter(t *testing.T, db *vecgo.DB, c cell, docs []metadata.Document, queries [][]float32, refs []reference, meter *filterMeter, run int) measurement {
	t.Helper()
	var stats vecgo.QueryStats
	opts := []vecgo.SearchOption{vecgo.WithoutData(), vecgo.WithStats(&stats), vecgo.WithFilter(metadata.NewFilterSet(metadata.Filter{Key: c.Label, Operator: metadata.OpLessThan, Value: metadata.Int(int64(c.Eligible))}))}
	ctx := t.Context()
	m := measurement{cell: c, Run: run, Samples: make([]observation, len(queries))}
	times := make([]int64, len(queries))
	for i, q := range queries {
		reads, bytes := meter.requests.Load(), meter.bytes.Load()
		start := time.Now()
		rows, err := db.Search(ctx, q, filterK, opts...)
		times[i] = time.Since(start).Nanoseconds()
		if err != nil {
			t.Fatal(err)
		}
		ref := refs[i]
		if len(ref.best) != min(filterK, c.Eligible) || len(rows) != len(ref.best) {
			t.Fatalf("%v query %d: unexpected fill %d", c, i, len(rows))
		}
		for j, want := range ref.best {
			if rows[j].ID != want.id || float64(rows[j].Score) != want.score {
				t.Fatalf("%v query %d rank %d: got %d,%g want %v", c, i, j, rows[j].ID, rows[j].Score, want)
			}
		}
		m.Samples[i] = observation{Query: i, LatencyNS: times[i], Reads: meter.requests.Load() - reads, Bytes: meter.bytes.Load() - bytes, Rank: ref.rank, NearTie: ref.nearTie, quality: ref.evaluate(rows, c, docs)}
		m.Strategy = stats.Strategy
	}
	m.Allocs = testing.AllocsPerRun(10, func() {
		if _, err := db.Search(ctx, queries[0], filterK, opts...); err != nil {
			t.Fatal(err)
		}
	})
	slices.Sort(times)
	percentile := func(p int) int64 { return times[(p*len(times)+99)/100-1] }
	m.P50NS, m.P95NS, m.P99NS = percentile(50), percentile(95), percentile(99)
	t.Logf("%v run %d p95 %d ns", c, run, m.P95NS)
	return m
}
