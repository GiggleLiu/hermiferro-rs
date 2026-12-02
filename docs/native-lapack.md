# Optional native LAPACK

Default builds use `colmat 0.34.0`. The optional system backend accelerates real and complex PSD scaling, eigensolves, matrix products, and dense block-Schur factorization and solves. Portable FFI builds can use the same kernels through [host registration](ffi.md#host-blaslapack-registration).

```sh
cargo build --release --locked -j1 --features native-lapack
cargo build --release --locked -j1 --features ffi,native-lapack
```

`native-lapack` links a system library. Supported targets are 64-bit macOS (13.3 or newer with Accelerate `NEWLAPACK`) and 64-bit GNU/Linux with LP64 OpenBLAS providing the ten Fortran routines below and `openblas_get_config`. The Linux development linker name must be `libopenblas`, such as the LP64 `libopenblas-dev` package on Ubuntu. The feature requires LP64 symbols and rejects unsupported targets at compile time.

The native Cholesky path has been validated on macOS with Accelerate and on Ubuntu 22.04 x86_64 with Rust 1.98.0 and LP64 OpenBLAS pthread 0.3.20. The package obtains system libraries from the host.

Native `ipm` results report the dense or sparse block-Schur provider in `schur_backend` when that KKT path is active (`colmat-0.34.0`, `accelerate-lp64-dpotrf+dpotrs`, `openblas-lp64-dpotrf+dpotrs`, or `sparse-colmat-0.34.0-llt`). Record the installed system library version separately with the build features and binary hash. See the [backend table](api.md#block-schur-path).

## ABI and safety

Both linked providers use 32-bit Fortran integers. The macOS binding uses the Accelerate `$NEWLAPACK` entry points declared in `lapack.h` and `blas_new.h`. The GNU/Linux binding uses underscore-suffixed Fortran symbols with one trailing `size_t` per character argument. The solver checks `openblas_get_config` for `USE64BITINT` before enabling the linked provider. If that check fails, solves use colmat.

| Operation | Routines |
| --- | --- |
| Lower Cholesky, dense SPD solve, triangular vector solve | `dpotrf`, `zpotrf`, `dpotrs`, `dtrsv` |
| Symmetric and Hermitian eigenvalues and vectors | `dsyevd`, `zheevd` |
| Real and complex matrix products | `dgemm`, `zgemm` |
| Singular value decompositions for NT scaling | `dgesdd`, `zgesdd` |

The binding checks shapes, strides, and integer conversions. The Schur factor reads the lower triangle at its actual column stride. A positive Cholesky INFO allows the Schur solver to reassemble and retry with its existing diagonal shift. A negative INFO reports an invalid argument. Single-RHS solves use forward and transposed triangular solves when available. PSD cones reuse decomposition workspaces and retain the input for a colmat retry.

For compatibility, linked Hermitian solves keep the existing `blas_backend` strings ending in `-lp64-zheevd`. Portable FFI builds with host registration report `colmat-0.34.0+host-lp64-lapack` or `colmat-0.34.0+host-ilp64-lapack`. A host dense Schur provider with both Cholesky routines reports `host-lp64-dpotrf+dpotrs` or `host-ilp64-dpotrf+dpotrs`.

## Threading and licensing

Set native thread limits **before starting the process** for reproducible single-thread comparisons:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  target/release/hermiferro solve INPUT [OPTIONS]
```

The wrapper does not mutate process-global native thread settings. The solver uses `num_threads` to size scoped colmat teams and outer block workers. Outer block and Schur workers use colmat when the linked provider is OpenBLAS or a host table sets `concurrent_safe` to 0. Accelerate and host tables with `concurrent_safe` set to 1 also serve worker calls.

The Rust wrapper is original Apache-2.0 code. Accelerate is an Apple system framework subject to Apple's platform terms; it is not bundled here. OpenBLAS uses the [BSD 3-clause license](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/LICENSE). Linking a system library does not relicense that library under this crate's Apache-2.0 license.
