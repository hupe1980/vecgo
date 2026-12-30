package benchmark_test

import (
	"cmp"
	"flag"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/distance"
	"github.com/stretchr/testify/require"
)

var pairedCosts = flag.Bool("paired-costs", false, "run paired local latency and allocation experiments")

type costSample struct {
	p95   time.Duration
	bytes uint64
}

// Sample the complete call. Keep construction and verification outside timing.
func sampleCost(n int, fn func(int)) costSample {
	samples := make([]time.Duration, n)
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for i := range samples {
		start := time.Now()
		fn(i)
		samples[i] = time.Since(start)
	}
	runtime.ReadMemStats(&after)
	slices.Sort(samples)
	return costSample{samples[(95*n-1)/100], (after.TotalAlloc - before.TotalAlloc) / uint64(n)}
}

func compareCosts(t *testing.T, label string, run func(bool) costSample) {
	// Use dedicated control repeats so the stability check never selects
	// favorable values from the paired samples.
	a, b := run(false), run(false)
	t.Logf("%s controls=%dns,%dns spread=%.1f%%", label, a.p95.Nanoseconds(), b.p95.Nanoseconds(), 100*(float64(max(a.p95, b.p95))/float64(min(a.p95, b.p95))-1))
	var ratios []float64
	for pair := range 5 {
		var control, candidate costSample
		if pair%2 == 0 {
			control = run(false)
			candidate = run(true)
		} else {
			candidate = run(true)
			control = run(false)
		}
		ratios = append(ratios, float64(candidate.p95)/float64(control.p95))
		t.Logf("%s pair=%d control=%dns %dB candidate=%dns %dB", label, pair+1, control.p95.Nanoseconds(), control.bytes, candidate.p95.Nanoseconds(), candidate.bytes)
	}
	slices.Sort(ratios)
	t.Logf("%s median paired p95 ratio=%.3f", label, ratios[2])
}

func costVectors(n int, seed uint64) [][]float32 {
	rng := rand.New(rand.NewPCG(seed, 456))
	x := make([][]float32, n)
	for i := range x {
		x[i] = make([]float32, 128)
		for j := range x[i] {
			x[i][j] = float32(rng.IntN(10))
		}
	}
	return x
}

// The control receives unique, live IDs. Maintain ten ordered scores without
// a full sort or a vector copy beyond the GetMany result.
func clientTopTen(records []*vecgo.Record, q []float32) []vecgo.Candidate {
	top := make([]vecgo.Candidate, 0, 10)
	for _, r := range records {
		c := vecgo.Candidate{ID: r.ID, Score: distance.SquaredL2(q, r.Vector)}
		if len(top) == 10 && (c.Score > top[9].Score || c.Score == top[9].Score && c.ID > top[9].ID) {
			continue
		}
		i, _ := slices.BinarySearchFunc(top, c, func(a, b vecgo.Candidate) int {
			if a.Score != b.Score {
				return cmp.Compare(a.Score, b.Score)
			}
			return cmp.Compare(a.ID, b.ID)
		})
		if len(top) < 10 {
			top = top[:len(top)+1]
		}
		copy(top[i+1:], top[i:])
		top[i] = c
	}
	return top
}

func TestSearchIDsCosts(t *testing.T) {
	if !*pairedCosts {
		t.Skip("enable -paired-costs on an idle host")
	}
	ctx, dir := t.Context(), t.TempDir()
	x := costVectors(16384, 123)
	db, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.Create(128, vecgo.MetricL2), vecgo.WithDiskANNThreshold(1), vecgo.WithCompactionThreshold(100))
	require.NoError(t, err)
	defer db.Close()
	ids, err := db.BatchInsertDeferred(ctx, x, nil, nil)
	require.NoError(t, err)
	require.NoError(t, db.Commit(ctx))
	require.NoError(t, db.Compact([]vecgo.SegmentID{1}, 1))
	require.True(t, db.SegmentInfo()[0].Graph)
	require.NoError(t, db.Delete(ctx, ids[len(ids)-1]))
	require.NoError(t, db.Commit(ctx))
	rd, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.ReadOnly())
	require.NoError(t, err)
	defer rd.Close()
	ids = ids[:len(ids)-1]
	rng := rand.New(rand.NewPCG(123, 456))
	const n = 1000
	requests := make([][]vecgo.ID, n)
	for i := range requests {
		start := rng.IntN(len(ids))
		requests[i] = make([]vecgo.ID, 256)
		for j := range requests[i] {
			requests[i][j] = ids[(start+4099*j)%len(ids)]
		}
	}
	outputs := make([][]vecgo.Candidate, n)
	run := func(candidate bool) costSample {
		return sampleCost(n, func(i int) {
			if candidate {
				outputs[i], err = rd.SearchIDs(ctx, x[i], requests[i], 10, vecgo.WithoutData())
			} else {
				var recs []*vecgo.Record
				recs, err = rd.GetMany(ctx, requests[i], vecgo.VectorField)
				if err == nil {
					outputs[i] = clientTopTen(recs, x[i])
				}
			}
			if err != nil {
				t.Fatal(err)
			}
		})
	}
	run(false)
	want := slices.Clone(outputs)
	run(true)
	verify := func() {
		for i, hits := range outputs {
			if !slices.EqualFunc(hits, want[i], func(a, b vecgo.Candidate) bool { return a.ID == b.ID && a.Score == b.Score }) {
				t.Fatalf("request %d differs from caller ranking", i)
			}
		}
	}
	verify()
	compareCosts(t, "256 IDs", func(candidate bool) costSample {
		sample := run(candidate)
		verify()
		return sample
	})
	for _, req := range [][]vecgo.ID{ids[:32], ids[:256], ids[:1024], slices.Repeat(ids[:32], 32)} {
		var st vecgo.QueryStats
		hits, err := rd.SearchIDs(ctx, x[0], req, 10, vecgo.WithoutData(), vecgo.WithStats(&st))
		require.NoError(t, err)
		require.Len(t, hits, 10)
		sample := sampleCost(n, func(i int) {
			if _, err := rd.SearchIDs(ctx, x[i], req, 10, vecgo.WithoutData()); err != nil {
				t.Fatal(err)
			}
		})
		t.Logf("ids=%d distances=%d p95=%s bytes=%d", len(req), st.DistanceComputations, sample.p95, sample.bytes)
	}
}
