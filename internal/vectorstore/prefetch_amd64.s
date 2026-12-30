// Copyright 2024 The Vecgo Authors
// SPDX-License-Identifier: MIT

//go:build !noasm && amd64

#include "textflag.h"

// func prefetchBatch(base *float32, stride uintptr, ids []model.RowID)
TEXT ·prefetchBatch(SB), NOSPLIT, $0-40
	MOVQ base+0(FP), AX
	MOVQ stride+8(FP), BX
	MOVQ ids_base+16(FP), DX
	MOVQ ids_len+24(FP), CX
	TESTQ CX, CX
	JZ done
loop:
	MOVL (DX), SI
	IMULQ BX, SI
	PREFETCHT0 (AX)(SI*1)
	CMPQ BX, $64
	JBE next
	PREFETCHT0 64(AX)(SI*1)
next:
	ADDQ $4, DX
	DECQ CX
	JNZ loop
done:
	RET
