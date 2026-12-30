// Copyright 2024 The Vecgo Authors
// SPDX-License-Identifier: MIT

//go:build !noasm && arm64

#include "textflag.h"

// func prefetchBatch(base *float32, stride uintptr, ids []model.RowID)
TEXT ·prefetchBatch(SB), NOSPLIT, $0-40
	MOVD base+0(FP), R0
	MOVD stride+8(FP), R1
	MOVD ids_base+16(FP), R2
	MOVD ids_len+24(FP), R3
	CBZ R3, done
loop:
	MOVWU (R2), R4
	MUL R1, R4, R4
	ADD R0, R4, R4
	PRFM (R4), PLDL1KEEP
	CMP $64, R1
	BLS next
	PRFM 64(R4), PLDL1KEEP
next:
	ADD $4, R2
	SUB $1, R3
	CBNZ R3, loop
done:
	RET
