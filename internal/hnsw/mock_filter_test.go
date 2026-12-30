package hnsw

import (
	"github.com/hupe1980/vecgo/model"
)

type mockFilter func(model.RowID) bool

func (f mockFilter) Matches(id uint32) bool {
	return f(model.RowID(id))
}
