package engine

import (
	"cmp"
	"fmt"
	"math"
	"math/big"
	"slices"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/lexical/bm25"
	"github.com/hupe1980/vecgo/metadata"
	"github.com/hupe1980/vecgo/model"
	"github.com/stretchr/testify/require"
)

func contribution(constant, rank int) *big.Rat {
	d := new(big.Int).Add(big.NewInt(int64(constant)), big.NewInt(int64(rank)))
	return new(big.Rat).SetFrac(big.NewInt(1), d)
}

func TestRRFOracle(t *testing.T) {
	ctx := t.Context()
	for _, shape := range []string{"swap", "reverse", "uneven"} {
		t.Run(shape, func(t *testing.T) {
			z, err := OpenLocal(ctx, t.TempDir(), WithDimension(1), WithMetric(distance.MetricL2), WithLexicalIndex(bm25.New(), "text"))
			require.NoError(t, err)
			defer z.Close()
			var positions [51]int
			for i := 1; i <= 50; i++ {
				a := i
				if shape == "swap" {
					if i == 30 {
						a = 50
					}
					if i == 50 {
						a = 30
					}
				}
				if shape == "reverse" {
					a = 51 - i
				}
				if shape == "uneven" {
					a = (i*17)%50 + 1
				}
				positions[i] = a
				_, err := z.Insert(ctx, []float32{float32(a)}, metadata.Document{"text": metadata.String("moon")}, nil)
				require.NoError(t, err)
			}
			for _, constant := range []int{0, 1, 5, 60, math.MaxInt} {
				t.Run(fmt.Sprint(constant), func(t *testing.T) {
					expected := make([]model.ID, 50)
					var scores [51]*big.Rat
					for i := 1; i <= 50; i++ {
						expected[i-1] = model.ID(i)
						scores[i] = new(big.Rat).Add(contribution(constant, i), contribution(constant, positions[i]))
					}
					slices.SortFunc(expected, func(a, b model.ID) int {
						if c := scores[b].Cmp(scores[a]); c != 0 {
							return c
						}
						return cmp.Compare(a, b)
					})
					h, e := z.HybridSearch(ctx, []float32{0}, "moon", 50, constant)
					if e != nil {
						t.Fatal(e)
					}
					if len(h) != len(expected) {
						t.Fatal(len(h))
					}
					for i, x := range h {
						if x.ID != expected[i] {
							t.Fatalf("rank %d got %d expected %d", i+1, x.ID, expected[i])
						}
					}
				})
			}
		})
	}
}
