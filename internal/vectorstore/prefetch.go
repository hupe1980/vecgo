// Copyright 2024 The Vecgo Authors
// SPDX-License-Identifier: MIT

//go:build !noasm && (amd64 || arm64)

package vectorstore

import "github.com/hupe1980/vecgo/model"

// Prefetch hints the start of each row. A concurrent insertion can refer
// to a row beyond this snapshot. Stop hinting at the first such row.
func (vs VectorSnapshot) Prefetch(ids []model.RowID) {
	if vs.dim <= 0 {
		return
	}
	rows := len(vs.data) / vs.dim
	for i, id := range ids {
		if uint64(id) >= uint64(rows) {
			ids = ids[:i]
			break
		}
	}
	if len(ids) != 0 {
		prefetchBatch(&vs.data[0], uintptr(vs.dim)*4, ids)
	}
}

//go:noescape
func prefetchBatch(base *float32, stride uintptr, ids []model.RowID)
