# hermiferro-rs

hermiferro solves real symmetric, complex Hermitian, and second-order cone semidefinite relaxations in pure Rust.
NCTSSoS calls the solver through its `NCTSSoS.Hermiferro` submodule backed by prebuilt GitHub Release binaries.
The Rust crate, CLI, and C ABI library all use the name `hermiferro`. Build from source with Rust 1.98 or newer.

| Engine | Models | Cargo feature |
|---|---|---|
| `ipm` (default) | Native homogeneous self-dual interior-point solver for arbitrary real PSD, complex Hermitian PSD, nonnegative, and second-order cone affine SDPs, with default block-Schur KKT, Gondzio centrality correction, and checked Farkas certificates. | Default build |
| `projection` | Native Hermitian Gram SDPs, including dependent moment equalities and free variables. Returns checked primal and dual points. | `experimental-projection` |

## Native IPM with `colmat 0.34.0`

Default builds ship the unified `ipm` engine (`src/ipm/`), backed directly by `colmat 0.34.0` (~2.1 MiB release shared library, 75 crates in `Cargo.lock`, zero git dependencies).
The solver defaults to `block_schur = true` and `max_iterations = 200`, handles real PSD, native complex Hermitian PSD, nonnegative, and native second-order cones without requiring a feasible starting point, and validates every returned point and infeasibility certificate against the full original problem.

```sh
# Pure-Rust colmat backend (~2.1 MiB dylib, no system BLAS required)
cargo build --release --locked -j1 --features ffi
./target/release/hermiferro solve examples/fixtures/trace-2x2.json
```

A build with default features or `--features ffi` needs no system BLAS. Add `native-lapack` to select system LP64 LAPACK (`dpotrf`, `cblas_dtrsv`, `dpotrs`, and `zheevd_`) for block-Schur Cholesky, triangular solves, and Hermitian cone eigenvalues. See [native requirements and ABI](docs/native-lapack.md).

Native complex input marks block indices with `hermitian_blocks`, and native second-order cone input marks block indices with `soc_blocks`; see the [coordinate convention](docs/input-format.md). The Julia binding detects native Hermitian, Binary ABI v2, and SOC support in the loaded library automatically. Decompose term sparsity upstream (`chordal_decomposition` is rejected by `ipm`).

## Experimental Hermitian projection

```sh
cargo build --release --locked -j1 --features ffi,experimental-projection
./target/release/hermiferro solve tests/fixtures/hermitian-pauli-two-sites.json \
  --engine projection --max-iterations 2048
```

Projection accepts Hermitian Gram blocks with zero cone offsets and separate free variables. Each cone row must select a distinct variable with a negative coefficient. NCTSSoS can pass complex moments outside its Gram blocks with `build_jump_model(moment; formulation=:psd_blocks, representation=:complex, orphan_policy=:free_variables)`. Equality rows may overlap. When rows are dependent, projection selects an independent basis and checks the remaining right-hand sides. Returned points and multipliers are checked on the original model. Use `--engine ipm` for infeasibility certificates or second-order cones. Add `native-lapack` to use the system eigensolver.

## Build and try

Rust 1.98.0 is the tested toolchain. From the repository root:

```sh
cargo build --release --locked -j1
cargo run --locked -j1 --example solve_trace
./target/release/hermiferro --help
./target/release/hermiferro solve examples/fixtures/trace-2x2.json
./target/release/hermiferro solve tests/fixtures/hermitian-pauli-two-sites.json
```

The trace fixture minimizes `X11 + X22` subject to `X12 = 1` and `X` positive semidefinite. Its optimal objective is 2. The library example parses the same packaged JSON and checks the returned status.

Install the CLI locally with:

```sh
cargo install --path . --locked
hermiferro --version
```

Cargo needs the pinned dependencies in its cache or access to the crate registry.
`--locked` preserves the supplied dependency versions; it does not make the build offline.

## Optional native build

```sh
cargo build --release --locked -j1 --features native-lapack
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  ./target/release/hermiferro solve examples/fixtures/trace-2x2.json
```

On 64-bit macOS this links Accelerate. On 64-bit GNU/Linux it requires LP64 OpenBLAS with development linker files. ILP64 libraries and other native targets are unsupported. The portable default needs neither library. See [native requirements and ABI](docs/native-lapack.md).

## Julia and NCTSSoS

Build the shared library and CLI for Julia with:

```sh
cargo build --release --locked -j1 --features ffi,experimental-projection,native-lapack
```

[NCTSSoS.jl](https://github.com/QuantumSOS/NCTSSoS.jl) embeds the `NCTSSoS.Hermiferro` MathOptInterface submodule with a `lazy = true` `Artifacts.toml` pointing to `hermiferro` GitHub Releases, so users simply pass `SolverConfig(optimizer=NCTSSoS.Hermiferro.SOSOptimizer, ...)` without installing a Rust toolchain.
`NCTSSoS.Hermiferro.SOSOptimizer` selects `engine="ipm"`, `block_schur=true`, `tolerance=5e-11`, and `max_iterations=200`. `NCTSSoS.Hermiferro.Optimizer` also defaults to `engine="ipm"` with `block_schur=true`, supports `MOI.NumberOfThreads` and `MOI.Silent`, lowers `MOI.SecondOrderCone` and `MOI.HermitianPositiveSemidefiniteConeTriangle` directly in one pass over Binary C ABI v2 without an intermediate `MOI.Utilities.Model` copy, and accepts `ENV["HERMIFERRO_LIBRARY"]` for local Rust development. The [C ABI](docs/ffi.md) also supports Swift, C, and Python.

## Interface and scope

```sh
hermiferro inspect INPUT.json
hermiferro export INPUT.json
hermiferro solve INPUT.json --tolerance 1e-9 --seconds 30 \
  --max-iterations 200 --block-schur true --verbose false
```

`inspect` and `export` validate the block-PSD conversion. `solve` returns primal, slack, and dual vectors in original canonical coordinates, plus residuals and engine identity. See the [input format](docs/input-format.md) and [library API](docs/api.md).

The default `ipm` engine accepts general affine real PSD, complex Hermitian PSD, nonnegative, and second-order cone maps, free variables, and equalities. Eligible Gram models use the unified `StructuredKkt` block-Schur KKT solver with factored NT congruence `R (R^H X R) R^H`, Gondzio centrality correction, and automatic sparse `colmat::sparse` LLT or dense Cholesky, without forming explicit Kronecker scaling matrices. Non-Gram models use compensated sparse QDLDL automatically. See [block Schur scope and API](docs/api.md#block-schur-path).

Exit code 0 means the command produced its normal output. A solve may return `iteration_limit`, `time_limit`, `almost_solved`, `primal_infeasible`, `dual_infeasible`, or another IPM status with exit code 0. Always inspect `status` and `solution_kind`; only `solved` means the full original-data residual tests passed. Independent conic and application checks remain the caller's responsibility. Input, option, unsupported-model, and setup errors exit 1 and write to stderr.

Time is checked between iterations. The block-Schur path enforces a 512 MiB default Schur-matrix cap (overridable via `block_schur_bytes` in the C ABI). Use an external supervisor for hard wall-time and memory bounds.

## Test and license

```sh
cargo test --locked -j1
cargo test --locked -j1 --features ffi,experimental-projection,native-lapack
make check FEATURES=ffi,experimental-projection
make ffi-smoke FEATURES=ffi,experimental-projection,native-lapack
cargo fmt --all -- --check
cargo clippy --all-targets --locked -j1 -- -D warnings
```

The native tests require the platform library above. Numerical tests cover conversion, NT scaling, Newton identities, SOC scaling and step lengths, Schur assembly, compensated QDLDL, analytic optima, original-coordinate recovery, malformed input, and resource guards.

`make package` verifies the `crates.io` source crate archive with `cargo package --locked`.
`make pages FEATURES=ffi,experimental-projection,native-lapack` compiles the Typst manual, tutorial, and design note PDFs and assembles the static release site in `_site/`.

Original Rust implementation under Apache-2.0; see [LICENSE](LICENSE). Native system libraries are not bundled. Dependency notices are listed in [third-party notices](THIRD_PARTY_NOTICES.md). See [CHANGELOG](CHANGELOG.md) and [distribution instructions](docs/release.md).
