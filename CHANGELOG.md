# Changelog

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
