package flat

import (
	"io"
	"testing"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/model"
)

func BenchmarkPartitionBuild(b *testing.B) {
	ctx := b.Context()
	const rows = 16384
	for b.Loop() {
		w := NewWriter(io.Discard, io.Discard, 1, 2, distance.MetricDot, 2, QuantizationNone)
		w.Reserve(rows)
		for i := range rows {
			if err := w.Add(model.ID(i+1), []float32{float32(i + 1), 0}, nil, nil); err != nil {
				b.Fatal(err)
			}
		}
		if err := w.Flush(ctx); err != nil {
			b.Fatal(err)
		}
	}
}
