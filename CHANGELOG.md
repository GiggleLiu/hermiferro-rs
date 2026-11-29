# Changelog

## Unreleased

- Unify on the native pure-Rust homogeneous self-dual IPM (`src/ipm/`) as the sole default engine (`engine = "ipm"`, `block_schur = true`, `max_iterations = 200`) and retire the legacy restricted `specialized` feasible-start engine.
- Build directly on `colmat 0.34.0` supporting `Zero`, `Nonnegative`, native `SecondOrderCone` (`soc_blocks`), real symmetric PSD, and native complex Hermitian PSD (`hermitian_blocks`) cones, Gondzio centrality correctors, compensated sparse QDLDL fallback ordered with `colmat::sparse::linalg::amd`, and checked Farkas infeasibility certificates.
- Add factored NT congruence evaluation `H(X) = R (R^H X R) R^H`, accumulated `H(v + dv)` iterative refinement in `StructuredKkt`, sum-of-squares `tau` denominator stabilization `||W z_2||_2^2`, and a residual-preserving fallback guard in `general::solve`, resolving strict `5e-11` convergence on `pauli-chiral-24` (12 iterations, ~0.12 s) while improving accuracy and speed on Hubbard models.
- Add native `SecondOrderCone` across `src/ipm/cones/soc.rs`, canonical JSON (`soc_blocks`), `HermitianKktBackend` (rank-1 + diagonal Schur assembly), additive Binary C ABI v2 (`hermiferro_supports_soc` and `hermiferro_solve_binary_v2`), and `NCTSSoS.Hermiferro`.
- Unify crate, CLI, and C ABI naming under `hermiferro` (`libhermiferro`, `hermiferro_solve_binary_v2`, `HERMIFERRO_LIBRARY`), add automated 4-platform `.tar.gz` GitHub Release + `lazy = true` `Artifacts.toml` generation for `NCTSSoS.Hermiferro`, and refresh `third-party-licenses/`.
- Optional `native-lapack` backend using Apple Accelerate `NEWLAPACK` LP64 (`dpotrf$NEWLAPACK`, `dpotrs$NEWLAPACK`, `cblas_dtrsv$NEWLAPACK`, and `zheevd_`) on macOS and LP64 OpenBLAS on GNU/Linux, with recycled lower-triangle Schur storage.
- Optional experimental Hermitian Gram Douglas-Rachford projection engine (`experimental-projection`) with rank-revealing equality reduction, scaled Anderson acceleration, and free complex variable support.
- Typst manual, worked tutorial, design note, status report, vector benchmark figures, and static release site builder (`make pages`).

## 0.1.0

First local, unpublished package of the crate.

- Rust library and `inspect`, `export`, and `solve` JSON CLI, with help/version commands.
- Exact canonical-to-block-PSD conversion and original-coordinate solution recovery.
- Standalone analytic fixture, runnable Rust example, tests, and interface documentation.
