# SIMD kernels

Vecgo detects CPU features at startup and selects compatible kernels. Use the same input and host when comparing the assembly and Go implementations.

```sh
go test ./internal/simd
go test -tags noasm ./internal/simd
go test ./internal/simd -run '^$' -bench 'Dot|SquaredL2' -benchmem
go test ./internal/simd -tags noasm -run '^$' -bench 'Dot|SquaredL2' -benchmem
```

The generated assembly and declarations are checked in. Edit the C sources in [src](src/) and use the [generator](cmd/generator/) when changing a kernel. Verify output on the target architecture.
