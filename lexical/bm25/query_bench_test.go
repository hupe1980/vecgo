package bm25

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hupe1980/vecgo/model"
)

func BenchmarkQueries(b *testing.B) {
	idx := New()
	const n = 4096
	for i := range n {
		if err := idx.Add(model.ID(i+1), fmt.Sprintf("red blue green code%d", i%32)); err != nil {
			b.Fatal(err)
		}
	}
	for _, c := range []struct{ name, query string }{
		{"one", "red"}, {"repeated", strings.Repeat("red ", 64)}, {"distinct", "red blue green code5"}, {"sparse", "code5 code15 code25"}, {"missing", "unknown"},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				rows, err := idx.Search(b.Context(), c.query, 10)
				if err != nil || c.name != "missing" && len(rows) != 10 {
					b.Fatal(len(rows), err)
				}
			}
		})
	}
}
