# hermiferro-rs

A pure-Rust homogeneous self-dual interior-point solver for real symmetric, complex Hermitian, and second-order cone semidefinite programs.
Available as a Rust library (`hermiferro`), standalone CLI, and C ABI shared library (`libhermiferro`).

## Key features

- **Native complex Hermitian PSD cone (no realification):** Solves `n x n` Hermitian blocks directly in Nesterov-Todd scaling and Schur assembly instead of embedding them as `2n x 2n` real symmetric matrices (which inflates matrix storage 4x and dense factorization work up to 8x in real-only solvers).
- **Matrix-free block-Schur KKT with factored NT congruence:** Avoids forming explicit `O(n^4)` Kronecker scaling blocks inside the KKT matrix, evaluating `R (R^H X R) R^H` directly with automatic sparse/dense Cholesky selection and automatic fallback to compensated sparse QDLDL + Bunch-Kaufman `LBL^T` on general affine SDPs.
- **Unified symmetric-cone HSD-IPM with checked certificates:** One solver handles real PSD, complex Hermitian PSD, nonnegative, and second-order cones (SOC) with Gondzio centrality correction. Every returned point and Farkas infeasibility certificate is verified against the unscaled original problem data before reporting `solved`.
- **Pure Rust, zero mandatory system BLAS:** Builds out of the box on pure-Rust `colmat` with zero git dependencies. Set `--threads` to parallelize PSD operations and Schur assembly and factorization. Optional `--features native-lapack` links macOS Accelerate or Linux LP64 OpenBLAS for faster large-block factorizations and eigensolves.

## Benchmarks

Single-threaded paired comparison against MOSEK 11.2.8 on Apple M2 (`aarch64-apple-darwin`, 3-round medians, matched tolerances, objective agreement `2.5e-13` to `3.2e-8`; full data in [docs/data/benchmarks.json](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/data/benchmarks.json)):

| Workload | Regime | Blocks / Equalities | hermiferro | MOSEK 11.2.8 | Speedup |
|---|---|---|---:|---:|---:|
| `dense4` (Hubbard) | Dense Hermitian | 1x137, 2,517 eq | 1.560 s | 11.114 s | **7.13x** |
| `sparse4` (Hubbard) | Term-sparse Hermitian | 487 (1..9), 884 eq | 0.249 s | 1.377 s | **5.54x** |
| `flux5` (Hubbard) | Term-sparse Hermitian | 1,007 blocks, 2,914 eq | 1.839 s | 7.021 s | **3.82x** |
| `flux3` (Hubbard) | Dense Hermitian | 1 block, order 1 | 1.32 ms | 3.60 ms | **2.73x** |
| `pauli-xyz8-ts` | Term-sparse Hermitian | 42 (10..13), 142 eq | 0.048 s | 0.088 s | **1.84x** |
| `pauli-8-ts` | Term-sparse real | 54 (8..11), 81 eq | 0.019 s | 0.032 s | **1.66x** |
| `pauli-chiral-24` | Dense Hermitian | 1x49, 1,177 eq | 0.090 s | 0.127 s | **1.41x** |
| `pauli-12-full` | Dense real | 1x145, 4,080 eq | 2.780 s | 3.499 s | **1.26x** |
| `pauli-xyz8-full` | Dense Hermitian | 1x97, 2,977 eq | 1.477 s | 1.779 s | **1.21x** |
| `pauli-8-full` | Dense real | 1x97, 1,536 eq | 0.300 s | 0.344 s | **1.15x** |

## Quick start

Requires Rust 1.98 or newer.

### Rust library

```sh
cargo add hermiferro
```

```rust,no_run
use hermiferro::CanonicalProblem;
use hermiferro::general::{GeneralSettings, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let problem = CanonicalProblem::from_json(include_str!("examples/fixtures/trace-2x2.json"))?;
    let solution = solve(&problem, &GeneralSettings::default())?;
    assert_eq!(solution.status, "solved");
    println!("objective: {:.9}", solution.primal_objective.unwrap());
    Ok(())
}
```

Or run the packaged example from a clone:

```sh
cargo run --release --example solve_trace
```

### CLI

```sh
cargo install hermiferro --locked
hermiferro solve examples/fixtures/trace-2x2.json
```

### C ABI and optional native LAPACK

```sh
# Portable pure-Rust shared library (no system BLAS needed)
cargo build --release --locked --features ffi

# Optional system LAPACK (Accelerate on macOS, LP64 OpenBLAS on Linux)
cargo build --release --locked --features ffi,native-lapack
```

Prebuilt stripped CLI and C ABI binaries (`libhermiferro.dylib`, `libhermiferro.so`, `hermiferro.dll`) are attached to [GitHub Releases](https://github.com/GiggleLiu/hermiferro-rs/releases).

## Documentation and license

- [API documentation (GitHub Pages)](https://giggleliu.github.io/hermiferro-rs/)
- [Library API](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/api.md)
- [Canonical input format and cone coordinates](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/input-format.md)
- [C ABI reference](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/ffi.md)
- [Optional native LAPACK requirements](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/native-lapack.md)
- [Release and distribution](https://github.com/GiggleLiu/hermiferro-rs/blob/main/docs/release.md)
- [Changelog](https://github.com/GiggleLiu/hermiferro-rs/blob/main/CHANGELOG.md)

Licensed under [Apache-2.0](https://github.com/GiggleLiu/hermiferro-rs/blob/main/LICENSE).
