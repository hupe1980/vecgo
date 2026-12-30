package engine

import (
	"cmp"
	"slices"

	"github.com/hupe1980/vecgo/model"
)

// SegmentStats holds metadata about a segment needed for compaction decisions.
type SegmentStats struct {
	ID    model.SegmentID
	Size  int64
	Level int
	MinID model.ID
	MaxID model.ID
}

// CompactionTask describes a compaction unit of work.
type CompactionTask struct {
	Segments    []model.SegmentID
	TargetLevel int
}

// CompactionPolicy determines which segments should be compacted.
type CompactionPolicy interface {
	// Pick selects segments to compact.
	// Returns a task or nil if no compaction is needed.
	Pick(segments []SegmentStats) *CompactionTask
}

// BoundedSizeTieredPolicy merges older segments within one size tier.
type BoundedSizeTieredPolicy struct {
	Threshold int
}

func (p *BoundedSizeTieredPolicy) Pick(segments []SegmentStats) *CompactionTask {
	var tiers [4][]SegmentStats
	for _, s := range segments {
		tier := p.getBucket(s.Size)
		tiers[tier] = append(tiers[tier], s)
	}
	for i, tier := range tiers {
		if len(tier) < max(2, p.Threshold) {
			continue
		}
		slices.SortFunc(tier, func(a, b SegmentStats) int { return cmp.Compare(a.ID, b.ID) })
		const budget = 2 << 30
		remaining := int64(budget)
		var ids []model.SegmentID
		for _, s := range tier {
			// A segment over 1 GiB shares its tier only with others of at
			// least 1 GiB. It cannot participate in any pair within budget.
			if s.Size > budget/2 || s.Size > remaining {
				continue
			}
			ids = append(ids, s.ID)
			remaining -= s.Size
		}
		if len(ids) >= 2 {
			return &CompactionTask{Segments: ids, TargetLevel: i + 1}
		}
	}
	return nil
}

func (p *BoundedSizeTieredPolicy) getBucket(size int64) int {
	const (
		MB = 1024 * 1024
		GB = 1024 * MB
	)
	if size < 10*MB {
		return 0
	}
	if size < 100*MB {
		return 1
	}
	if size < 1*GB {
		return 2
	}
	return 3
}
