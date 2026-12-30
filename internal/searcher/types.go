package searcher

import "github.com/hupe1980/vecgo/model"

// InternalCandidate keeps the public tie key through selection and reranking.
type InternalCandidate struct {
	ID        model.ID
	SegmentID model.SegmentID
	RowID     uint32
	Score     float32
	Approx    bool
}

// ToModel converts InternalCandidate to model.Candidate
func (c InternalCandidate) ToModel() model.Candidate {
	return model.Candidate{ID: c.ID,
		Loc: model.Location{
			SegmentID: c.SegmentID,
			RowID:     model.RowID(c.RowID),
		},
		Score:  c.Score,
		Approx: c.Approx,
	}
}

// FromModel converts model.Candidate to InternalCandidate
func FromModel(c model.Candidate) InternalCandidate {
	return InternalCandidate{ID: c.ID,
		SegmentID: c.Loc.SegmentID,
		RowID:     uint32(c.Loc.RowID),
		Score:     c.Score,
		Approx:    c.Approx,
	}
}
