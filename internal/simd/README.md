# SIMD kernels

Vecgo selects an implementation at startup. ARM64 supports NEON and SVE2. On amd64 the AVX2 kernels require FMA and POPCNT. AVX-512 also requires F, BW, DQ, VL and VPOPCNTDQ. Unsupported overrides fall back to automatic selection. Some operations use Go on every platform.

```sh
go test -count=1 -v ./internal/simd -run 'Kernel|Tails'
go test -tags noasm ./internal/simd
go test ./internal/simd -run '^$' -bench 'Dot|SquaredL2' -benchmem
VECGO_SIMD=generic go test ./internal/simd -run '^$' -bench 'Dot|SquaredL2' -benchmem
```

Compare the same workload on the same host. Floating-point reductions can round differently across instruction sets. The tests use exact inputs for lane and tail checks and a float64 reference for dequantization.

Change the [C sources](src/) and follow the [generator guide](cmd/generator/). Run `just simd-check` before submitting generated code.
