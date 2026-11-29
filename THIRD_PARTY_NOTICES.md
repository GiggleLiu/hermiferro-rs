# Third-party notices

The original `hermiferro` code (including the native HSD-IPM solver in `src/ipm/`, unified block-Schur KKT solver, and Hermitian projection solver) is licensed under Apache-2.0. Dependencies and system libraries retain their own licenses. The top-level license does not replace the notices below.

`third-party-licenses/manifest.json` records the 74 crates covered by a release notice collection, their exact versions, declared licenses, and hashes of the included notice texts. Registry package receipts identify the locked archive checksum and exact crates.io archive URLs. To regenerate notices for a release build, run `tools/collect_notices.py` against `cargo metadata --locked --all-features --format-version 1`.

## Linear algebra and core crates

`hermiferro` declares four direct crates.io dependencies with zero git or vendored path dependencies:

- `colmat 0.34.0` (SHA-256 `377a0236b482724d72c85121804a30499ac73a38ae3d6b7a5e0e54a0e90264fc` in `Cargo.lock`, source archive at `https://crates.io/api/v1/crates/colmat/0.34.0/download`): dense and sparse matrix kernels and AMD ordering. `colmat` declares MIT in its Cargo metadata and includes BSD and MPL 2.0 notices for ported algorithms (such as divide-and-conquer SVD). All upstream license and notice texts are retained under `third-party-licenses/colmat-0.34.0/` alongside the immutable crates.io source URL and SHA-256 above, following [MPL 2.0 sections 3.1-3.3](https://www.mozilla.org/en-US/MPL/2.0/). No `colmat` source has been modified or copied into `hermiferro`.
- `num-complex 0.4` (MIT OR Apache-2.0).
- `serde 1` and `serde_json 1` (MIT OR Apache-2.0).

## Rust and native libraries

Rust standard-library notices and the toolchain's license texts are collected under `third-party-licenses/rust-standard-library/` for release packages.

Optional builds with `--features native-lapack` link a platform LAPACK library directly via FFI:

- On 64-bit macOS, the native binary links the installed Apple Accelerate system framework under Apple's platform terms; it is not bundled here.
- On 64-bit GNU/Linux, optional local `--features native-lapack` builds link LP64 OpenBLAS (BSD 3-clause) from the host. Official Linux and Windows release binaries use pure-Rust `colmat 0.34.0` with no external BLAS or OpenBLAS runtime dependency. See `docs/native-lapack.md` for ABI details.

MOSEK is an optional benchmark comparator with its own installation and license. No MOSEK binary or license credential is included.
