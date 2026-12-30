//go:build amd64 && !noasm

package simd

import "golang.org/x/sys/cpu"

func init() {
	// Match the complete target flags in cmd/generator. In particular,
	// the AVX-512 Hamming kernel executes VPOPCNTQ.
	x := &cpu.X86
	hasAVX2 = x.HasAVX2 && x.HasFMA && x.HasPOPCNT
	hasAVX512 = hasAVX2 && x.HasAVX512F && x.HasAVX512BW && x.HasAVX512VL && x.HasAVX512DQ && x.HasAVX512VPOPCNTDQ
	initCapabilities()
}
