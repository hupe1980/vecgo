# Generate Go assembly

Edit the C kernels under [src](../../src/). The generator emits the assembly and matching Go declarations together. Go builds use the checked-in files directly.

## Reproduce the checked-in output

Use Ubuntu 24.04 with Clang and LLVM 18.1.3, the same toolchain as CI. Other versions can change instruction scheduling, disassembly and register allocation. Run from the repository root.

```sh
sudo apt-get install clang-18 llvm-18
export PATH="/usr/lib/llvm-18/bin:$PATH"
go generate ./internal/simd
go run ./internal/simd/cmd/generator -all internal/simd -check
go test ./internal/simd/...
go test -tags noasm ./internal/simd/...
```

The check regenerates into temporary storage. It reports changed, missing and orphaned files without rewriting the checkout. Use `just simd-check` to include amd64 and arm64 argument checks.

## Kernel constraints

Each filename ends in `_neon.c`, `_sve2.c`, `_avx2.c` or `_avx512.c`. Generation targets Linux ELF for both architectures. Kernels must be leaf routines with register arguments. The generator rejects relocations, hidden stack access and reserved registers. Keep tail handling in each kernel and validate slice lengths in Go before calling assembly.

For one routine, inspect the output in a temporary directory.

```sh
out=$(mktemp -d)
go run ./internal/simd/cmd/generator -arch arm64 -goos linux -o "$out" internal/simd/src/floats_neon.c
```

Check the active instruction set in verbose test output. Verify on the intended hardware before drawing performance conclusions.
