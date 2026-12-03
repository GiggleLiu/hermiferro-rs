# Changelog

## 0.1.5

- Replace `general_contractions` in `src/schur.rs` with a precomputed flat-CSR `FastBlockPlan`: splits rows via a greedy cost model (`F1_TO_F2_RATIO = 16`) into a branchless column-bucketed light-row kernel (parallelized only above 200,000 pairs) and a 4-row batched matrix-space heavy-row kernel (sharing CSR loads across 4 matrices via `dgemm` or zero-copy 4-column SIMD with direct disjoint-column writes and work-balanced prefix chunking), speeding up `i3322-order3` Schur assembly by 6x-8.8x.
- Make `SchurQr` lazy in `BlockKktBackend` (`src/block_kkt.rs`, `src/structured_kkt.rs`, `src/block_diagonal.rs`): build the square-root QR fallback eagerly only when normal-equation Cholesky needed diagonal regularization, or on demand when iterative refinement stalls (`norm > 1e2 * tol`).
- Optimize real and Hermitian PSD cone kernels (`src/ipm/cones/`): restrict `spectral_shift` to active eigenvectors when at most `n/2` fall outside `[lo, hi]`, reuse the step congruence cache in `RealPsdCone::combined_ds_shift`, and add `joint_step_length` with a binding-side predictor so the non-binding side validates via Cholesky (`dpotrf`/`zpotrf`) without a second eigendecomposition.

## 0.1.4

- Unify linked (`native-lapack`) and optional runtime host-registered BLAS/LAPACK dispatch in `src/blas_lapack.rs` with full LP64 (`int32_t`) and ILP64 (`int64_t`) support across 10 Fortran kernels (`dpotrf`, `dpotrs`, `dtrsv`, `zpotrf`, `dsyevd`, `zheevd`, `dgemm`, `zgemm`, `dgesdd`, `zgesdd`), fail-closed `colmat` fallback, and a panic-safe thread-local parallel scope guard to prevent oversubscription in non-reentrant host BLAS pools.
- Add additive C FFI symbols `hermiferro_has_native_lapack` and `hermiferro_register_lapack` (`HermiferroLapackTable`) so external hosts (e.g., Julia/MKL/custom BLAS) can register LP64 or ILP64 kernels at runtime.
- Accelerate `RealPsdCone` and `HermitianPsdCone` NT scaling (`dpotrf`/`zpotrf`, `dgesdd`/`zgesdd`), eigendecompositions (`dsyevd`/`zheevd`), step feasibility (`StepCholesky`), and `dgemm`/`zgemm` congruences and `MatrixSpace` products through one shared `DenseScalar` path.
- Parallelize single-block `Singleton` (`PhaseRows`) and `SparsePlan` Hermitian Schur assembly when `eq >= 256` with contiguous column reads, and deduplicate parallel `ActiveHessian` local Hessian construction into bounded 16 MiB batches.

## 0.1.3

- Stabilize late-iteration `RealSchur` convergence (fixing `ubuntu-latest x86_64` `NUMERICAL_ERROR` on order-3 I3322) by evaluating ill-conditioned `BlockKktBackend` congruences via the unsquared NT factor `R (R^T X R) R^T`, adding regularized dense Schur Cholesky retries (`SpdFactor::factor_schur`), and adding an exact square-root QR KKT fallback (`SchurQr`) when normal-equations Cholesky loses conditioning.
- Add zero-allocation Cholesky feasibility short-circuit (`StepCholesky`) in `HermitianPsdCone::step_length` and `RealPsdCone::step_length`, upper-triangular `hermitian_product` congruences, rotation-invariant Frobenius NT condition switching (`nt_scaling_ill_conditioned`), and a zero-RHS short-circuit in `StructuredKkt::solve_once`.
- Speed up Hermitian sparse and active-Hessian Schur assembly with a flattened, phase-split `SparsePlan` (hoisting L1-resident `G[:, k]`/`G[:, l]` columns, pre-scaling `sqrt(2)` factors, branchless inner loops, and a `real-G` fast path), hoisted `ActiveHessian` assembly, parallel dense column assembly alongside `MatrixSpace` blocks, and a contention-safe `with_psd_par` threshold (`side >= 256`).

## 0.1.2

- Fix premature `validation_failed` termination on `KktBackend::RealSchur` (reproduced on order-3 I3322) by enabling original-data candidate checking (`check_points = true`) on `RealSchur` just like `HermitianSchur` and retaining the lowest-error rejected candidate if an iteration or progress limit is reached.
- Enable `colmat` `threadteam` (`Par::Team`) multi-threading across dense Cholesky factorization (`n >= 512`), large sparse numeric Cholesky (`nnz_l >= 100_000`), equality rank QR, large single-block PSD cone operations (`side >= 128`), and `IpmSolver::new_with_threads`.
- Parallelize multi-block PSD cone updates/step lengths, real and Hermitian Schur assembly (including GEMM general contractions and sparse CSC column panels), and switch portable `SpdFactor` to in-place `colmat` `cholesky_in_place` (removing two full-matrix copies per IPM iteration).

## 0.1.1

- Add dense Bunch-Kaufman `LBL^T` fallback (`colmat::MatRef::lblt`) when sparse QDLDL triggers dynamic regularization on small ill-conditioned KKT matrices (`dim <= 512`), fixing cross-architecture convergence on degenerate real-PSD regressions.
- Evaluate `RealPsdCone::mul_hs` through factored congruence `R (R^T X R) R^T` for improved numerical accuracy near optimality.
- Remove the unused `experimental-projection` engine, static site generator, vendored transitive license files, and Typst PDF build pipeline to keep the crate and CI minimal.
- Rewrite `README.md` with key features, 10-case MOSEK 11.2.8 benchmark table, and quick start guide.

## 0.1.0

Initial public release of `hermiferro` on crates.io and GitHub Releases.

- Native pure-Rust homogeneous self-dual interior-point solver (`src/ipm/`) built on `colmat 0.34.0` supporting `Zero`, `Nonnegative`, `SecondOrderCone`, real symmetric PSD, and native complex Hermitian PSD cones.
- Matrix-free block-Schur KKT solver with factored Nesterov-Todd congruence `R (R^H X R) R^H`, Gondzio centrality correction, sparse/dense Cholesky selection, and checked original-coordinate solutions and Farkas certificates.
- Optional `ffi` feature (JSON ABI 1 + Binary ABI v2) and optional `native-lapack` feature (macOS Accelerate `NEWLAPACK` LP64 / Linux LP64 OpenBLAS).
