// Package kmeans trains and selects flat-segment partitions.
package kmeans

import (
	"cmp"
	"context"
	"errors"
	"math/rand/v2"
	"slices"

	"github.com/hupe1980/vecgo/distance"
	"github.com/hupe1980/vecgo/internal/simd"
)

// Scores are distances to minimize. Similarity uses unit routing centers
// so a large centroid magnitude alone cannot attract every assignment.
func distances(query, centers []float32, metric distance.Metric, out []float32) {
	if metric == distance.MetricL2 {
		simd.SquaredL2Batch(query, centers, len(query), out)
		return
	}
	simd.DotBatch(query, centers, len(query), out)
	for i := range out {
		out[i] = -out[i]
	}
}

// Train returns the centers and the final assignment of every row. The
// writer can apply the permutation without scoring each vector again.
func Train(ctx context.Context, vectors []float32, dim, k int, metric distance.Metric, iterations int) ([]float32, []int, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if dim <= 0 || len(vectors)%dim != 0 || k <= 0 || iterations <= 0 {
		return nil, nil, errors.New("invalid partition training shape or iteration limit")
	}
	if _, err := distance.Provider(metric); err != nil {
		return nil, nil, err
	}
	n := len(vectors) / dim
	if n < k {
		return nil, nil, errors.New("more partitions than vectors")
	}
	// Sample without replacement, then reuse the permutation for assignments.
	assignment := rand.New(rand.NewPCG(42, 1)).Perm(n)
	centers := make([]float32, k*dim)
	for i, row := range assignment[:k] {
		center := centers[i*dim : (i+1)*dim]
		copy(center, vectors[row*dim:(row+1)*dim])
		if metric != distance.MetricL2 {
			distance.NormalizeL2InPlace(center)
		}
	}
	scores := make([]float32, k)
	sums := make([]float64, len(centers))
	counts := make([]int, k)
	for pass := 0; ; pass++ {
		clear(sums)
		clear(counts)
		changed := pass == 0
		for i := range n {
			if i%256 == 0 && ctx.Err() != nil {
				return nil, nil, ctx.Err()
			}
			vec := vectors[i*dim : (i+1)*dim]
			distances(vec, centers, metric, scores)
			best := 0
			for j := 1; j < k; j++ {
				if scores[j] < scores[best] {
					best = j
				}
			}
			changed = changed || assignment[i] != best
			assignment[i] = best
			if pass < iterations {
				counts[best]++
				for j, x := range vec {
					sums[best*dim+j] += float64(x)
				}
			}
		}
		if !changed || pass == iterations {
			return centers, assignment, ctx.Err()
		}
		for i, count := range counts {
			// Empty partitions keep their prior center. Coincident data can make
			// a nonempty partition for every center impossible.
			if count == 0 {
				continue
			}
			center := centers[i*dim : (i+1)*dim]
			for j := range center {
				center[j] = float32(sums[i*dim+j] / float64(count))
			}
			if metric != distance.MetricL2 {
				distance.NormalizeL2InPlace(center)
			}
		}
	}
}

// Select returns disjoint lists in routing order. The initial probes may
// cover fewer rows than the requested candidate pool.
func Select(query, centers []float32, offsets []uint32, metric distance.Metric, probes, pool int) []int {
	count := len(offsets) - 1
	scores := make([]float32, count)
	distances(query, centers, metric, scores)
	order := make([]int, count)
	for i := range order {
		order[i] = i
	}
	less := func(i, j int) int {
		if c := cmp.Compare(scores[i], scores[j]); c != 0 {
			return c
		}
		return cmp.Compare(i, j)
	}
	// Most queries need only one list. Select that prefix lazily and
	// switch to sorting if more than a few lists are needed.
	remaining := pool
	for i := range order {
		if i == 8 {
			slices.SortFunc(order[i:], less)
		}
		if i < 8 {
			best := i
			for j := i + 1; j < count; j++ {
				if less(order[j], order[best]) < 0 {
					best = j
				}
			}
			order[i], order[best] = order[best], order[i]
		}
		p := order[i]
		remaining -= int(offsets[p+1] - offsets[p])
		if i+1 >= probes && remaining <= 0 {
			return order[:i+1]
		}
	}
	return order
}
