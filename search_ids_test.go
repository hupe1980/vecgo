package vecgo_test

import (
	"cmp"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/stretchr/testify/require"
)

// Use small integers and unit axes so scalar and SIMD scores agree exactly.
func TestSearchIDsClient(t *testing.T) {
	for _, metric := range []vecgo.Metric{vecgo.MetricL2, vecgo.MetricDot, vecgo.MetricCosine} {
		t.Run(metric.String(), func(t *testing.T) {
			ctx, dir := t.Context(), t.TempDir()
			options := []vecgo.Option{vecgo.Create(4, metric), vecgo.WithCompactionThreshold(100)}
			if metric == vecgo.MetricL2 {
				options = append(options, vecgo.WithDiskANNThreshold(1))
			} else {
				options = append(options, vecgo.WithQuantization(vecgo.QuantizationTypeSQ8))
			}
			db, err := vecgo.Open(ctx, vecgo.Local(dir), options...)
			require.NoError(t, err)
			defer db.Close()
			rng := rand.New(rand.NewPCG(123, 456))
			vector := func() []float32 {
				v := make([]float32, 4)
				if metric == vecgo.MetricCosine {
					v[rng.IntN(4)] = 1
				} else {
					for i := range v {
						v[i] = float32(rng.IntN(7) - 3)
					}
				}
				return v
			}
			live := map[vecgo.ID][]float32{}
			insert := func() {
				for range 64 {
					v := vector()
					i := len(live) + 1
					id, err := db.Insert(ctx, v, metadata.Document{"even": metadata.Bool(i%2 == 0), "keep": metadata.Bool(i%3 != 0)}, []byte{byte(i)})
					require.NoError(t, err)
					live[id] = v
				}
			}
			insert()
			filter := metadata.NewFilterSet(metadata.Filter{Key: "even", Operator: metadata.OpEqual, Value: metadata.Bool(true)}, metadata.Filter{Key: "keep", Operator: metadata.OpEqual, Value: metadata.Bool(true)})
			var first uint64
			for trial := range 1000 {
				switch trial {
				case 250:
					first, err = db.CommitVersion(ctx)
					require.NoError(t, err)
				case 500:
					insert()
					require.NoError(t, db.Delete(ctx, 2))
					delete(live, 2)
				case 750:
					require.NoError(t, db.Commit(ctx))
					require.NoError(t, db.Compact([]vecgo.SegmentID{1, 2}, 1))
				}
				q := vector()
				k := 1 + rng.IntN(24)
				ids := make([]vecgo.ID, rng.IntN(160))
				for i := range ids {
					ids[i] = vecgo.ID(rng.IntN(138))
				}
				var stats vecgo.QueryStats
				opts := []vecgo.SearchOption{vecgo.WithStats(&stats), vecgo.WithoutData()}
				if trial%2 == 0 {
					opts = append(opts, vecgo.WithFilter(filter))
				}
				if trial%3 == 0 {
					opts = append(opts, vecgo.WithPayload(), vecgo.WithVector(), vecgo.WithMetadata())
				}
				seen := map[vecgo.ID]bool{}
				var want []vecgo.Candidate
				for _, id := range ids {
					v := live[id]
					if v == nil || seen[id] || trial%2 == 0 && (id%2 != 0 || id%3 == 0) {
						continue
					}
					seen[id] = true
					var score float32
					for j, x := range q {
						if metric == vecgo.MetricL2 {
							d := x - v[j]
							score += d * d
						} else {
							score += x * v[j]
						}
					}
					want = append(want, vecgo.Candidate{ID: id, Score: score})
				}
				slices.SortFunc(want, func(a, b vecgo.Candidate) int {
					if c := cmp.Compare(a.Score, b.Score); c != 0 {
						if metric == vecgo.MetricL2 {
							return c
						}
						return -c
					}
					return cmp.Compare(a.ID, b.ID)
				})
				before := slices.Clone(ids)
				got, err := db.SearchIDs(ctx, q, ids, k, opts...)
				require.NoError(t, err)
				require.Equal(t, before, ids)
				require.Equal(t, "ids", stats.Strategy)
				require.EqualValues(t, len(want), stats.DistanceComputations)
				require.Len(t, got, min(k, len(want)))
				for i, h := range got {
					if h.ID != want[i].ID || h.Score != want[i].Score || h.Approx {
						t.Fatalf("trial %d hit %d got %+v want %+v", trial, i, h, want[i])
					}
					if trial%3 == 0 {
						require.Equal(t, live[h.ID], h.Vector)
						require.Equal(t, []byte{byte(h.ID)}, h.Payload)
						require.Len(t, h.Metadata, 2)
						clear(h.Metadata)
						clear(h.Vector)
						clear(h.Payload)
					} else if h.Payload != nil || h.Metadata != nil || h.Vector != nil {
						t.Fatal("unrequested data")
					}
				}
			}
			rd, err := vecgo.Open(ctx, vecgo.Local(dir), vecgo.WithVersion(first))
			require.NoError(t, err)
			defer rd.Close()
			hits, err := rd.SearchIDs(ctx, live[1], []vecgo.ID{2, 2, 70}, 3)
			require.NoError(t, err)
			require.Len(t, hits, 1)
			require.EqualValues(t, 2, hits[0].ID)
		})
	}
}

// Compare nontied floats with full ranking on the same host and snapshot.
func TestSearchIDsExact(t *testing.T) {
	ctx := t.Context()
	for _, metric := range []vecgo.Metric{vecgo.MetricL2, vecgo.MetricDot, vecgo.MetricCosine} {
		db, err := vecgo.Open(ctx, vecgo.Local(t.TempDir()), vecgo.Create(17, metric))
		require.NoError(t, err)
		defer db.Close()
		rng := rand.New(rand.NewPCG(8, 9))
		vec := func() []float32 {
			v := make([]float32, 17)
			for i := range v {
				v[i] = rng.Float32() - 0.5
			}
			return v
		}
		var ids []vecgo.ID
		for i := range 64 {
			id, err := db.Insert(ctx, vec(), nil, nil)
			require.NoError(t, err)
			if i%3 == 0 {
				ids = append(ids, id)
			}
		}
		require.NoError(t, db.Commit(ctx))
		slices.Reverse(ids)
		q := vec()
		before := slices.Clone(q)
		all, err := db.Search(ctx, q, 64, vecgo.WithExact())
		require.NoError(t, err)
		want := slices.DeleteFunc(all, func(c vecgo.Candidate) bool { return !slices.Contains(ids, c.ID) })
		got, err := db.SearchIDs(ctx, q, ids, 5, vecgo.WithExact(), vecgo.WithNProbes(2), vecgo.WithRefineFactor(2))
		require.NoError(t, err)
		require.Equal(t, before, q)
		require.Len(t, got, 5)
		for i, h := range got {
			require.Equal(t, want[i].ID, h.ID)
			require.InDelta(t, want[i].Score, h.Score, 1e-5)
		}
		_, err = db.SearchIDs(ctx, q, nil, 1, vecgo.WithNProbes(-1))
		require.ErrorIs(t, err, vecgo.ErrInvalidArgument)
		if metric == vecgo.MetricCosine {
			_, err = db.SearchIDs(ctx, make([]float32, 17), nil, 1)
			require.ErrorIs(t, err, vecgo.ErrInvalidArgument)
		}
	}
}
