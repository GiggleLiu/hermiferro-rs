# Optional native LAPACK

Default builds use `colmat 0.34.0` for Cholesky, SVD, eigensolves, triangular solves, and refinement. Build with `native-lapack` to use system `dpotrf`, `cblas_dtrsv`, and `dpotrs` for block-Schur KKT dense Cholesky factors and triangular solves, and system `zheevd_` for Hermitian cone eigensolves.

```sh
cargo build --release --locked -j1 --features native-lapack
cargo build --release --locked -j1 --features ffi,experimental-projection,native-lapack
```

`native-lapack` links a system library. Supported targets are 64-bit macOS (13.3 or newer with Accelerate `NEWLAPACK`) and 64-bit GNU/Linux with LP64 OpenBLAS providing `dpotrf_`, `dpotrs_`, `cblas_dtrsv`, `zheevd_`, and `openblas_get_config`. The Linux development linker name must be `libopenblas`, such as the LP64 `libopenblas-dev` package on Ubuntu. The feature requires LP64 symbols and rejects unsupported targets at compile time.

The native Cholesky path has been validated on macOS with Accelerate and on Ubuntu 22.04 x86_64 with Rust 1.98.0 and LP64 OpenBLAS pthread 0.3.20. The package obtains system libraries from the host.

Native `ipm` results report the dense or sparse block-Schur provider in `schur_backend` when that KKT path is active (`colmat-0.34.0`, `accelerate-lp64-dpotrf+dpotrs`, `openblas-lp64-dpotrf+dpotrs`, or `sparse-colmat-0.34.0-llt`). Record the installed system library version separately with the build features and binary hash. See the [backend table](api.md#block-schur-path).

## ABI and safety

The macOS dense Cholesky and triangular-solve binding follows the installed SDK's `Accelerate.framework/.../vecLib.framework/.../Headers/lapack.h` and `cblas_new.h` under `ACCELERATE_NEW_LAPACK`: with LP64 `__LAPACK_int` equal to `int` (32-bit), `dpotrf$NEWLAPACK` and `dpotrs$NEWLAPACK` take pointer arguments, return `void`, and omit trailing Fortran character-length parameters, while single-RHS solves call `cblas_dtrsv$NEWLAPACK` twice (`L` then `L^T`) to avoid Level-3 `dtrsm` packing overhead. The Hermitian eigensolve binding (`zheevd_`) follows the legacy LP64 `clapack.h` declaration.

The Linux binding follows OpenBLAS v0.3.30's official [LAPACK declaration](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/lapack-netlib/LAPACKE/include/lapack.h#L12875-L12888), [integer/character-length definitions](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/lapack-netlib/LAPACKE/include/lapack.h#L16-L24), and [LP64 integer definition](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/lapack-netlib/LAPACKE/include/lapack.h#L83-L88) for `dpotrf_`, `dpotrs_`, `cblas_dtrsv`, and `zheevd_`. Before Linux factorization, the binding queries the documented [OpenBLAS build configuration API](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/cblas.h#L20-L21) and rejects `USE64BITINT`. This check is cached through `OnceLock`.

The wrapper checks the matrix dimension, conversion to 32-bit C integers, `n*n`, leading dimension, and addressable strided span. It passes the owned `colmat` matrix's actual column stride as `lda`. LAPACK reads the logical lower triangle through that stride. Public `SpdFactor::new_owned` and `from_lower_triangle_owned` validate the input, zero the upper triangle after factorization, and check every lower entry. Internal Schur factorization (`from_checked_lower_owned`) skips zeroing the unread upper triangle, validates every diagonal pivot, and passes the lower factor directly to native `cblas_dtrsv` / `dpotrs`. `INFO<0` and `INFO>0` return explicit errors. Refinement residuals use the original sparse KKT operator rather than reading back the dense factor.

## Hermitian cone eigenvalues

With `native-lapack`, the native `ipm` engine uses system `zheevd_` for Hermitian cone margins, step bounds (values only), and Gondzio centrality spectral projections (eigenvectors). It reuses per-cone workspace sized by LAPACK. `colmat 0.34.0` computes the cone products, cone Cholesky factors, SVD, and original-data Hermitian PSD checks. Native `ipm` solve JSON reports `colmat-0.34.0+accelerate-lp64-zheevd` or `colmat-0.34.0+openblas-lp64-zheevd` in `blas_backend` when the model has Hermitian blocks.

The experimental projection engine also requests eigenvectors (LAPACK `JOBZ=V`) to recover the positive part of each Hermitian block, reconstructing the smaller of the positive and negative eigenspaces with serial `colmat`. Without `native-lapack`, both engines compute eigenvalues and eigenvectors with serial `colmat`.

## Threading and licensing

Set native thread limits **before starting the process** for reproducible single-thread comparisons:

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  target/release/hermiferro solve INPUT [OPTIONS]
```

The wrapper does not mutate process-global native thread settings. `colmat` remains sequential because its Rayon feature is disabled.

The Rust wrapper is original Apache-2.0 code. Accelerate is an Apple system framework subject to Apple's platform terms; it is not bundled here. OpenBLAS uses the [BSD 3-clause license](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/LICENSE). Linking a system library does not relicense that library under this crate's Apache-2.0 license.
