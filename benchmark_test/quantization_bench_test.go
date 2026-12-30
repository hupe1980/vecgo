package benchmark_test

import (
	"github.com/hupe1980/vecgo/internal/quantization"
	"github.com/hupe1980/vecgo/testutil"
	"testing"
)

func BenchmarkSignNormDistance(b *testing.B) {
	const dim = 1536
	q := quantization.NewSignNormQuantizer(dim)
	vectors := testutil.NewRNG(1).UnitVectors(2, dim)
	a, err := q.Encode(vectors[0])
	if err != nil {
		b.Fatal(err)
	}
	c, err := q.Encode(vectors[1])
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := q.CodeDistance(a, c); err != nil {
			b.Fatal(err)
		}
	}
}
