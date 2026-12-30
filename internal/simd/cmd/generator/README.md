# Generate Go assembly

Install Clang and LLVM. Both `clang` and `llvm-objdump` must be on PATH. From the repository root, generate a kernel into a temporary directory for review.

```sh
out=$(mktemp -d)
go run ./internal/simd/cmd/generator -arch arm64 -goos linux -o "$out" internal/simd/src/floats_neon.c
go run ./internal/simd/cmd/generator -arch amd64 -goos linux -o "$out" internal/simd/src/floats_avx2.c
```

The generator reads the instruction set from the source filename. It compiles each kernel, checks for relocations, then writes assembly and Go declarations. The emitted instruction bytes cannot resolve external calls or references to a literal pool. Rewrite the kernel if the relocation check fails.

Review the output before replacing checked-in files. Use `-keep-temp` to inspect intermediate files and `-h` for available options. Run the [kernel tests](../../) on hardware that supports the target instructions.
