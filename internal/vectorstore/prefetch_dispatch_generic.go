// Copyright 2024 The Vecgo Authors
// SPDX-License-Identifier: MIT

//go:build (!arm64 && !amd64) || noasm

package vectorstore

import "github.com/hupe1980/vecgo/model"

// Prefetch is optional on targets without native cache hints.
func (VectorSnapshot) Prefetch([]model.RowID) {}
