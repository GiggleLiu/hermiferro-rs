# Changelog

## Unreleased

- Accept Gram models whose equality rows share cone coordinates on the real and Hermitian block-Schur paths, instead of falling back to QDLDL. Overlapping rows are rank-checked by a shifted Gram Cholesky test, with the existing exact QR reduction as fallback. The real path no longer applies its identity-scaling diagonal shortcut when rows overlap ([#4](https://github.com/GiggleLiu/hermiferro-rs/issues/4)).
- Choose an SDPA-style F1/F2/F3 Schur contraction kernel per equality row when the real block-Schur path assembles into sparse Schur storage (previously pair contraction only). Dense storage keeps the per-row triangular GEMM for blocks of order at least 16, which measured faster there.
- Spread general (multi-coefficient) equality rows of PSD blocks of order >= 16 over `num_threads` in the dense real block-Schur assembly; previously only single-coefficient rows were threaded. The result is bitwise identical to the serial assembly.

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
