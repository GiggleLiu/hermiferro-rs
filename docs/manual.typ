// hermiferro command-line, canonical format, and ABI manual.
// Build from the repository root:  make manual
#let ink = rgb("253a34")
#let teal = rgb("277765")
#let pale = rgb("eef2ef")
#let rule = rgb("d6ded8")
#let bench = json("data/benchmarks.json")
#let fmt-mib(b) = str(calc.round(b / (1024 * 1024), digits: 2)) + " MiB"

#set document(
  title: "hermiferro manual",
  description: "Command-line, canonical conic format, C ABI, and Julia/MOI reference for hermiferro 0.1.0",
)
#set page(paper: "a4", margin: (x: 2cm, y: 2cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt, fill: ink)
#set par(justify: false, leading: .62em, spacing: .88em)
#set heading(numbering: "1.")
#show heading: set block(sticky: true)
#show heading.where(level: 1): set text(size: 14.5pt)
#show heading.where(level: 1): set block(above: 1.5em, below: 0.6em)
#show heading.where(level: 2): set text(size: 11.2pt)
#show heading.where(level: 2): set block(above: 1.15em, below: 0.45em)
#show link: set text(fill: teal)
#show raw: set text(font: "DejaVu Sans Mono", size: 8.1pt)
#show raw.where(block: true): it => block(
  width: 100%,
  inset: 8pt,
  radius: 3pt,
  fill: pale,
  breakable: true,
  it,
)
#set table(inset: 5pt, stroke: (x: none, y: .4pt + rule), align: left)
#show table.cell.where(y: 0): set text(weight: "bold")

#let note(body) = block(width: 100%, inset: 9pt, fill: pale, stroke: (left: 2pt + teal), body)
#let code(s, lang: "sh") = raw(s, lang: lang, block: true)
#let section-field(title, body) = block(breakable: true, above: .65em)[*#title.* #body]

#align(center)[
  #text(size: 18pt, weight: "bold")[hermiferro manual] \
  #v(2pt)
  #text(size: 10.5pt, fill: rgb("4c615b"))[Command-line, canonical format, C ABI, and Julia/MOI reference (`hermiferro` 0.1.0)] \
  #v(2pt)
  #text(size: 8.8pt, fill: rgb("677a74"))[Native pure-Rust HSD-IPM & `colmat 0.34.0` · Apache-2.0]
]
#v(6pt)

#note[
  *Scope.* `hermiferro-rs` ships as the Rust crate and CLI `hermiferro`, the C ABI shared library
  `libhermiferro` (`dylib` on macOS, `so` on Linux, `dll` on Windows), and the Julia/MathOptInterface
  wrapper `NCTSSoS.Hermiferro`. Every solver engine validates returned points and infeasibility certificates
  against the full original problem before reporting `solved` or a valid certificate.
]

= Build features and solver engines

Two solver engines share one canonical parser and one original-data verification gate. Build with
Rust 1.98 or newer using `--locked`. The unified native `ipm` engine (real PSD, complex Hermitian
PSD, nonnegative, and second-order cones) is compiled by default with zero external BLAS
dependencies.

#table(
  columns: (32mm, 36mm, 1fr),
  [Feature], [Enables], [Notes],
  [Default (none)], [`ipm` engine], [Native HSD-IPM (real PSD, complex Hermitian PSD, nonnegative, and native SOC, default `block_schur = true`, compensated QDLDL fallback) on `colmat 0.34.0`. No system BLAS required.],
  [`ffi`], [C ABI v1 + Binary ABI v2], [Exports `hermiferro_solve_json`, `hermiferro_solve_binary`, `hermiferro_solve_binary_v2`, memory free helpers, and capability probes from `cdylib` (#raw(fmt-mib(bench.footprint.dylib_bytes)) stripped).],
  [`native-lapack`], [System `dpotrf`, `cblas_dtrsv`, and `zheevd_`], [Links macOS Accelerate `NEWLAPACK` (LP64) or GNU/Linux LP64 OpenBLAS for block-Schur Cholesky, triangular solves, and Hermitian cone eigenvalues.],
  [`experimental-projection`], [`projection` engine], [Douglas-Rachford Hermitian Gram projection with regularized Anderson acceleration.],
)

#section-field("Engine selection")[
  Selection is always explicit; no engine silently substitutes for another.
  - `ipm` (default): native pure-Rust homogeneous self-dual interior-point solver for arbitrary real PSD, native Hermitian PSD, nonnegative, and second-order cone affine conic programs, including checked primal and dual Farkas certificates. Defaults to `block_schur = true` (unified `StructuredKkt` block-Schur solver with factored NT congruence `R (R^H X R) R^H`, Gondzio centrality correction, and automatic sparse `colmat::sparse` LLT or dense Cholesky), falling back automatically to compensated sparse QDLDL on non-Gram affine models.
  - `projection`: solves native Hermitian Gram SDPs with dependent or overlapping equality rows and separate free complex variables. Returns checked primal and dual points (`solution_kind = "point"`), with no infeasibility certificates.
]

= Command-line interface

```
hermiferro inspect PATH...
hermiferro export PATH
hermiferro solve PATH [OPTIONS]
hermiferro --help | --version
```

== Subcommands

- `inspect PATH...`: validates one or more canonical JSON files and prints one JSON summary object per path.
- `export PATH`: converts a real Gram SDP to exact block-PSD equality form (`u = D x`, `B = A_eq D^-1`) and writes JSON to stdout.
- `solve PATH [OPTIONS]`: runs the requested engine and writes a single JSON solution object in original input coordinates.

== Options for `solve`

#table(
  columns: (34mm, 24mm, 1fr),
  [Flag], [Default], [Meaning and validation],
  [`--engine NAME`], [`ipm`], [`ipm`, or `projection` (`projection` requires `--features experimental-projection`).],
  [`--tolerance N`], [`1e-9`], [Original-data residual target; must satisfy `0 < N < 1`. Native `ipm` targets `0.1 * N` internally.],
  [`--seconds N`], [`30`], [Positive finite wall-clock budget checked between iterations.],
  [`--max-iterations N`], [`200`], [Positive iteration cap (`projection` defaults to `2048` in Julia `NCTSSoS.Hermiferro`).],
  [`--chordal BOOL`], [`false`], [Reserved flag; setting `true` is rejected by all engines (decompose sparsity upstream).],
  [`--block-schur BOOL`], [`true`], [Enables unified block-Schur KKT elimination for eligible `ipm` Gram models.],
  [`--verbose BOOL`], [`false`], [Prints a per-iteration `ipm` progress table to stderr.],
)

== Exit codes and status contract

- Exit `0`: solver completed cleanly or reached an expected numerical termination (`solved`, `iteration_limit`, `time_limit`, `almost_solved`, `primal_infeasible`, `dual_infeasible`, `validation_failed`, `insufficient_progress`). Always inspect the JSON `status` and `solution_kind` fields.
- Exit `1`: malformed input, unsupported model structure, missing Cargo feature, or invalid option.

= Canonical input format (`nctssos-conic-v1`)

All engines parse the same canonical primal conic form:
$ min_x quad c^top x + "objective_offset" quad "subject to" quad A x + s = b, quad s in cal(K), $
with cone blocks ordered as: `zero_rows` equality rows (`s_eq = 0`), followed by ordered blocks from `blocks`: nonnegative orthant entries (`blocks[i] < 0`), second-order cones (`i in soc_blocks`, `blocks[i] >= 1`), real symmetric PSD blocks (`blocks[i] > 0`), and complex Hermitian PSD blocks (`i in hermitian_blocks`, `blocks[i] > 0`).

== Required and optional JSON fields

#table(
  columns: (38mm, 26mm, 1fr),
  [Field], [Type], [Contract],
  [`schema_version`], [integer], [Must equal `1`.],
  [`format`], [string], [Must equal `"nctssos-conic-v1"`.],
  [`A`], [object], [COO sparse matrix with `shape: [m, n]`, 0-based `row`, `col`, and finite `value` arrays.],
  [`b`, `c`], [`f64[]`], [Finite vectors of length `m` and `n`.],
  [`blocks`], [`i64[]`], [Negative `-k` marks a nonnegative orthant of length `k`; positive `d` marks a PSD or SOC block.],
  [`hermitian_blocks`], [`usize[]` (opt.)], [Distinct 0-based indices into `blocks` marking complex Hermitian PSD cones (width $d^2$).],
  [`soc_blocks`], [`usize[]` (opt.)], [Distinct 0-based indices into `blocks`, disjoint from `hermitian_blocks`, marking Lorentz cones $cal(Q)^d = {(t, u) : t >= ||u||_2}$ (width $d$).],
  [`zero_rows`], [integer], [Number of leading equality rows before cone blocks.],
  [`objective_offset`], [`f64`], [Constant offset included in reported canonical objectives.],
  [`source_objective_sign`], [`+1` or `-1`], [Original objective sense multiplier (`-1` for maximization problems).],
)

== Upper-column `sqrt(2)` coordinate convention

Both real symmetric and complex Hermitian blocks use an isometric vectorization so inner products preserve the matrix Frobenius trace inner product $chevron.l X, Z chevron.r = "Re" "tr"(X^dagger Z)$:

- *Real PSD block of order $d$:* width $d(d+1)/2$. Column $j = 0, dots, d-1$ stores $sqrt(2) X_(i j)$ for $i < j$ followed by $X_(j j)$.
- *Hermitian PSD block of order $d$:* width $d^2$. Column $j$ interleaves real and imaginary off-diagonals before each real diagonal: for $d = 2$, the vector is $[X_(00), sqrt(2) "Re" X_(01), sqrt(2) "Im" X_(01), X_(11)]$ with implicit lower entry $X_(10) = overline(X_(01))$.
- *Second-order cone of dimension $d$:* width $d$, storing $[t, u_1, dots, u_(d-1)]$ with $t >= ||u||_2$.

= Solution contract and original-data checks

Every solution JSON carries `status`, `solution_kind`, `engine` (`"hermiferro-ipm"` or `"projection"`), `kkt_backend`, `blas_backend`, optional `schur_backend`, `iterations`, `seconds`, and `diagnostics`.

- `solution_kind = "point"`: `x`, `s`, `z` are populated in original input coordinates, along with `internal_errors` (`primal_affine`, `dual_affine`, `relative_gap`, `complementarity`, `primal_objective`, `dual_objective`) and `primal_cone_violation` / `dual_cone_violation`. A candidate is reported `solved` only if all original-data residuals and cone violations satisfy `tolerance`. Otherwise `status = "validation_failed"` (or limit/progress status).
- `solution_kind = "primal_infeasibility_certificate"`: only `z` is populated, normalized to $b^top z = -1$ with $A^top z approx 0$ and dual-cone membership checked in `certificate_residuals`.
- `solution_kind = "dual_infeasibility_certificate"`: `x` and `s` give a recession ray normalized to $c^top x = -1$ with $A x + s approx 0$ and primal-cone membership checked.
- `solution_kind = "none"`: no accepted vector is exposed.

= C ABI v1 and Binary ABI v2 (`--features ffi`)

All exported symbols use C linkage (`extern "C"`), catch unwinding Rust panics, and never expose Rust allocator layouts. Free every returned buffer through the matching release function from the same loaded library.

== Exported symbols

#table(
  columns: (76mm, 1fr),
  [C signature], [Behavior],
  [`uint32_t hermiferro_abi_version(void)`], [Returns `1`. Check before calling any solve entry point.],
  [`uint32_t hermiferro_supports_hermitian_psd(void)`], [Returns `1` (native Hermitian PSD cones are built in).],
  [`uint32_t hermiferro_supports_projection(void)`], [Returns `1` when built with `experimental-projection`, else `0`.],
  [`uint32_t hermiferro_supports_binary_abi(void)`], [Returns `1` when binary solve entry points are available.],
  [`uint32_t hermiferro_supports_soc(void)`], [Returns `1` when `hermiferro_solve_binary_v2` and native `soc_blocks` are available.],
  [`char* hermiferro_solve_json(const uint8_t* prob, size_t plen, const uint8_t* opts, size_t olen)`], [Solves JSON problem + settings; returns owned UTF-8 JSON (errors return `{"status":"error","error":"..."}`).],
  [`void hermiferro_string_free(char* ptr)`], [Frees a pointer returned by `hermiferro_solve_json`. Null is a no-op.],
  [`int32_t hermiferro_solve_binary(const HermiferroBinaryProblem* prob, const uint8_t* opts, size_t olen, HermiferroBinaryResult* out)`], [Zero-JSON-serialization binary solve (no `soc_blocks`). Populates `out->meta_json` plus contiguous `double*` arrays `x`, `s`, `z`. Returns `0` when `out` is populated.],
  [`int32_t hermiferro_solve_binary_v2(const HermiferroBinaryProblemV2* prob, const uint8_t* opts, size_t olen, HermiferroBinaryResult* out)`], [Additive Binary ABI v2 entry point adding `soc_blocks` / `num_soc_blocks` for native second-order cones.],
  [`void hermiferro_binary_result_free(` \ `  HermiferroBinaryResult* res)`], [Frees `meta_json`, `x`, `s`, and `z` owned by `res`.],
)

#block(breakable: false)[
== Binary C structs (for Julia, Swift, C, and Python)

```c
typedef struct {
    size_t nrows, ncols, nnz;
    const size_t *a_row, *a_col;
    const double *a_val, *b, *c;
    const int64_t *blocks;
    size_t num_blocks;
    const size_t *hermitian_blocks;
    size_t num_hermitian_blocks;
    const size_t *soc_blocks;
    size_t num_soc_blocks;
    size_t zero_rows;
    double objective_offset;
    int8_t source_objective_sign;
} HermiferroBinaryProblemV2;

typedef struct {
    uint8_t *meta_json;
    double *x_ptr; size_t x_len;
    double *s_ptr; size_t s_len;
    double *z_ptr; size_t z_len;
} HermiferroBinaryResult;
```
]

#section-field("Settings JSON fields")[
  In addition to the CLI flags, the JSON settings object passed to the C ABI accepts `num_threads` (positive integer, `ipm` only, default `1`), `block_schur_bytes` (optional Schur byte budget override for `ipm` with `block_schur = true`), and `verbose` (boolean, default `false`). Unknown or duplicate keys are rejected.
]

= Julia / MathOptInterface binding (`NCTSSoS.Hermiferro`)

`NCTSSoS.Hermiferro` wraps the shared library via `Libdl`, canonicalizes source MOI models in a single pass without an intermediate `MOI.Utilities.Model{Float64}` copy, prefers `hermiferro_solve_binary_v2` (or `hermiferro_solve_binary`), and translates between MOI's real-then-imaginary triangle ordering and `hermiferro`'s interleaved Hermitian ordering.

- `NCTSSoS.Hermiferro.Optimizer(; engine="ipm", library_path="")`: general MOI optimizer supporting `Zeros`, `Nonnegatives`, `SecondOrderCone`, `PositiveSemidefiniteConeTriangle`, and `HermitianPositiveSemidefiniteConeTriangle`, with `block_schur = true` and `max_iterations = 200` by default.
- `NCTSSoS.Hermiferro.SOSOptimizer(; library_path="")`: preconfigured factory for NCTSSoS moment relaxations (`engine="ipm"`, `block_schur=true`, `tolerance=5e-11`, `max_iterations=200`).
- Standard MOI attributes: `MOI.Silent` (forwarded as `"verbose" => !o.silent`), `MOI.NumberOfThreads` (get/set wired to `num_threads`), and `MOI.TimeLimitSec`.
- Library lookup order: explicit `library_path` attribute, `ENV["HERMIFERRO_LIBRARY"]`, then the lazy `Artifacts.toml` entry (`hermiferro`) pointing to GitHub Release `.tar.gz` binaries.
- Raw attributes: `engine`, `tolerance`, `max_iterations`, `seconds`, `block_schur`, `block_schur_bytes`, `chordal_decomposition`, `num_threads`, and `library_path`.

== Backend telemetry strings

#table(
  columns: (38mm, 54mm, 1fr),
  [Build features], [`blas_backend`], [`schur_backend` (when `block_schur`)],
  [Default / `ffi` (portable)], [`colmat-0.34.0`], [`colmat-0.34.0` or `sparse-colmat-0.34.0-llt`],
  [`native-lapack` (macOS)], [`colmat-0.34.0+accelerate-lp64-zheevd`], [`accelerate-lp64-dpotrf+dpotrs` or `sparse-colmat-0.34.0-llt`],
  [`native-lapack` (Linux)], [`colmat-0.34.0+openblas-lp64-zheevd`], [`openblas-lp64-dpotrf+dpotrs` or `sparse-colmat-0.34.0-llt`],
)
