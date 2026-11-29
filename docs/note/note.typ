// hermiferro design, verification, and benchmark note.
// Build from the repository root:  make note (writes docs/build/hermiferro-note.pdf).
#let bench = json("../data/benchmarks.json")

#set document(title: "Native Hermitian semidefinite relaxations in pure Rust")
#set page(paper: "a4", margin: (x: 2.0cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.0pt, fill: rgb("#1f2b28"))
#set par(justify: true, leading: 0.60em)
#set heading(numbering: "1.")
#set math.equation(numbering: "(1)")
#show heading: set block(sticky: true)
#show link: set text(fill: rgb("#1f5fa8"))
#show table: set par(justify: false)
#set table(align: left, inset: 4.5pt, stroke: (x: none, y: 0.4pt + rgb("#d4ddd9")))
#show table.cell.where(y: 0): set text(weight: "bold")
#show figure.where(kind: table): set block(breakable: true)
#show figure.caption: set text(size: 8.7pt)
#show raw: set text(font: "DejaVu Sans Mono", size: 8.1pt)

#let tag(fill, ink, label) = box(
  inset: (x: 3pt, y: 1pt),
  radius: 2pt,
  fill: rgb(fill),
  text(size: 7.5pt, fill: rgb(ink), weight: "bold", label),
)
#let checked = tag("#e4f2e7", "#2b7a3d", [CHECKED])
#let planned = tag("#fbeedf", "#a3530f", [PLANNED])
#let box-note(body) = block(fill: rgb("#f3f6fa"), inset: 9pt, radius: 3pt, width: 100%, body)
#let fmt-s(x) = if x < 0.05 { str(calc.round(x * 1000, digits: 2)) + " ms" } else { str(calc.round(x, digits: 3)) + " s" }
#let fmt-x(x) = str(calc.round(x, digits: 2)) + "x"
#let fmt-mib(b) = str(calc.round(b / (1024 * 1024), digits: 2)) + " MiB"

#let hubbard = bench.paired_mosek
#let pauli-c = bench.paired_pauli_complex
#let pauli-r = bench.paired_pauli_real
#let hermitian-all = hubbard + pauli-c
#let flux3 = hubbard.find(r => r.case == "flux3")
#let dense4 = hubbard.find(r => r.case == "dense4")
#let sparse4 = hubbard.find(r => r.case == "sparse4")
#let flux5 = hubbard.find(r => r.case == "flux5")
#let pchiral = pauli-c.find(r => r.case == "pauli-chiral-24")
#let pxyz-ts = pauli-c.find(r => r.case == "pauli-xyz8-ts")
#let pxyz-full = pauli-c.find(r => r.case == "pauli-xyz8-full")
#let p8-ts = pauli-r.find(r => r.case == "pauli-8-ts")
#let p8-full = pauli-r.find(r => r.case == "pauli-8-full")
#let p12-full = pauli-r.find(r => r.case == "pauli-12-full")
#let fp = bench.footprint

#align(center)[
  #text(size: 16pt, weight: "bold")[Native Hermitian semidefinite relaxations in pure Rust] \
  #v(2pt)
  #text(size: 10.3pt)[Native HSD-IPM architecture, `colmat 0.34.0` linear algebra, and audited Hubbard & Pauli benchmarks vs MOSEK 11.2.8] \
  #v(2pt)
  #text(size: 8.7pt, fill: luma(90))[`hermiferro` 0.1.0 · #bench.metadata.date · #bench.metadata.host_summary]
]
#v(4pt)

#box-note[
  Quantum polynomial optimization (NCTSSoS) produces semidefinite programs whose moment matrices are
  complex Hermitian and structured by term sparsity. Real-only solvers lift every $d times d$ Hermitian
  block into a $2d times 2d$ real symmetric block, multiplying dense $O(d^3)$ work by up to $8 times$.
  We built `hermiferro`, a self-contained pure-Rust solver combining a native
  homogeneous self-dual interior-point method (`src/ipm/`, #fp.ipm_loc lines) with Gondzio centrality
  correctors, native complex Hermitian PSD cones, a unified block-Schur KKT solver with automatic sparse
  Cholesky, Binary C ABI v2, and direct `colmat 0.34.0` linear algebra. Across 10 paired single-thread
  Apple M2 benchmarks against MOSEK 11.2.8 covering fermionic Hubbard rings, complex Hermitian Pauli
  spin chains, and antiunitary real symmetric Pauli chains, `hermiferro` beats MOSEK on all 10 models.
  It wins all four Hubbard models up to *#fmt-x(dense4.speedup_opt)* optimizer time
  (*#fmt-x(dense4.speedup_e2e)* end-to-end on `dense4`, *#fmt-x(sparse4.speedup_opt)* on `sparse4`,
  *#fmt-x(flux5.speedup_opt)* on `flux5`), wins all three complex Hermitian Pauli models
  (*#fmt-x(pxyz-ts.speedup_opt)* on `pauli-xyz8-ts`, *#fmt-x(pchiral.speedup_opt)* on `pauli-chiral-24`,
  *#fmt-x(pxyz-full.speedup_opt)* on `pauli-xyz8-full`), and wins all three real symmetric Pauli models
  (*#fmt-x(p8-ts.speedup_ipm)* on `pauli-8-ts`, *#fmt-x(p8-full.speedup_ipm)* on `pauli-8-full`, and
  *#fmt-x(p12-full.speedup_ipm)* on `pauli-12-full`). The stripped release shared library is
  *#fmt-mib(fp.dylib_bytes)* with *#fp.lock_crates* crates in `Cargo.lock`, zero git dependencies,
  and native support for real PSD, complex Hermitian PSD, nonnegative, and second-order cones.
]

= Problem structure and native Hermitian cones

In noncommutative polynomial optimization @pna2010 and term-sparse moment hierarchies @wang2021tssos,
computing a ground-state energy lower bound for a fermionic or spin Hamiltonian reduces to a conic
program in canonical primal form:
$ min_x quad c^top x + c_0 quad "subject to" quad A x + s = b, quad s in {0}^m times RR_+^p times product_(k=1)^K cal(H)_+^(d_k) , $ <eq-conic>
where each $cal(H)_+^(d_k)$ is the cone of $d_k times d_k$ complex Hermitian positive semidefinite
matrices (or real symmetric PSD matrices $cal(S)_+^(d_k)$).

A real-only interior-point solver must realify each $X = A + i B in cal(H)_+^d$ into the $2d times 2d$
real symmetric matrix
$ Phi(X) = mat(A, -B; B, A) succ.eq 0 . $ <eq-realify>
Realification doubles matrix dimension, quadruples storage, and increases dense $O(d^3)$ eigensolve,
Cholesky, and SVD costs by up to $8 times$ while duplicating every eigenvalue.

`hermiferro` keeps Hermitian blocks native. It maps $X in cal(H)^d$ isometrically into $RR^(d^2)$
using upper-column interleaved real and imaginary entries scaled by $sqrt(2)$ off the diagonal:
$ "hvec"(X) = (X_(00), sqrt(2) "Re" X_(01), sqrt(2) "Im" X_(01), X_(11), dots, X_(d-1, d-1))^top . $ <eq-hvec>
Because $chevron.l "hvec"(X), "hvec"(Z) chevron.r = "Re" "tr"(X^dagger Z)$, all affine residuals, dual
constraints, and Farkas infeasibility certificates remain ordinary real equations, while cone scaling
and factorization stay in $CC^(d times d)$.

= Solver architecture

`hermiferro` exposes two engines over one canonical parser and one original-data verification gate,
with four direct crate dependencies (`colmat 0.34.0`, `num-complex`, `serde`, and `serde_json`).

1. *Unified native homogeneous self-dual interior-point engine (`ipm`, #fp.ipm_loc LOC, default).*
   Built directly in `src/ipm/` for linear-objective symmetric-cone SDPs over `Zero`, `Nonnegative`,
   `SecondOrderCone` (`soc_blocks`), `RealPsd`, and `HermitianPsd` (`hermitian_blocks`) cones
   @ytm1994 @nt1997. It combines Ruiz equilibration, Nesterov-Todd congruence scaling with cached step
   congruences, Mehrotra predictor-corrector steps, original-data candidate validation, and checked
   Farkas infeasibility certificates.
   - *Unified block-Schur KKT (`StructuredKkt`) with factored NT congruence and Gondzio correctors.*
     Defaulting to `block_schur = true` on eligible Gram SDPs, `StructuredKkt` eliminates cone
     variables implicitly by forming the reduced Schur complement $S = F H F^top$ without
     materializing dense Kronecker scaling matrices @fujisawa1997 (using rank-1 plus diagonal updates
     for SOC blocks). On Hermitian blocks, `apply_scaling` evaluates $H(X) = R (R^dagger X R) R^dagger$
     via the half-log-condition-number NT factor $R$ rather than squaring into $G = R R^dagger$,
     iterative refinement accumulates $H(v + delta v) = H v + H delta v$, and the $tau$ denominator
     switches to $||W z_2||_2^2$ when cancellation erodes $-q^top x_2 - b^top z_2$. Each non-asymptotic
     iteration applies one Gondzio centrality corrector @gondzio1996 (with a 1-step refinement cap),
     cutting interior-point iterations by 15% to 25%.
   - *Automatic sparse Schur factorization and compensated QDLDL fallback.* When the symbolic fill-in of
     $S$ is smaller than its dense lower triangle, `StructuredKkt` switches to `colmat::sparse`
     simplicial or supernodal LLT Cholesky; otherwise it uses dense Cholesky (`colmat 0.34.0` or
     optional LP64 system `dpotrf` and `cblas_dtrsv` / `dpotrs`), skipping the initial dense assembly
     and factorization via an exact diagonal solve at identity scaling. Arbitrary non-Gram affine models
     use a native compensated sparse QDLDL solver ordered with `colmat::sparse::linalg::amd`.
   - *Outer block threading.* Passing `num_threads > 1` (or `MOI.NumberOfThreads` in Julia)
     parallelizes Schur accumulation across disjoint block groups via scoped threads while keeping
     deterministic reduction order.
2. *Hermitian Douglas-Rachford projection engine (`projection`).*
   For native Hermitian Gram models with overlapping or redundant moment equalities and free complex
   variables, `projection` alternates exact Hermitian PSD eigenspace projection with affine subspace
   projection accelerated by regularized Anderson extrapolation @walker2011anderson (adaptive window of
   8 to 32 directions with column-normalized least squares).
3. *Binary C ABI v2 and single-pass Julia/MOI adapter.*
   `hermiferro_solve_binary_v2` passes CSR/COO index arrays, `hermitian_blocks`, `soc_blocks`, and `f64`
   vectors across FFI by pointer with zero JSON serialization of large matrices, returning a compact
   metadata JSON alongside contiguous `x`, `s`, and `z` arrays. `NCTSSoS.Hermiferro` canonicalizes source
   MOI models in one pass without an intermediate `MOI.Utilities.Model{Float64}` copy, supports
   `MOI.SecondOrderCone`, `MOI.NumberOfThreads`, and `MOI.Silent`, and exposes `NCTSSoS.Hermiferro.SOSOptimizer`
   directly to JuMP and NCTSSoS.

= Linear algebra backend: why `colmat 0.34.0`

All dense operations in `hermiferro` (`matmul`, `cholesky`, `svd`, `eigh`, `eigvalsh`, `triangular_solve`,
and `lu`) are 2D operations on `f64` and `c64` buffers. Calling `colmat 0.34.0` @colmat2026 directly
addresses three requirements of scientific SDP workloads:

*Numerical accuracy vs upstream `faer 0.24.4`.* When tested against upstream `faer 0.24.4` @faer2024,
two strict-tolerance ($10^(-9)$) real-PSD NCTSSoS regressions (`nctssos-general-5` and
`nctssos-general-14`) stalled at `almost_solved` (`primal_affine = 2.64e-9`). Per-iteration tracing
isolated $O(epsilon slash mu)$ dual error growth caused by upstream `faer`'s 2x2 bidiagonal QR shift
squaring ($f^2$, $h^2 + g^2$) losing relative digits on tiny singular values of $L_2^top L_1$ near
optimality. Switching to `colmat 0.34.0` resolved both regressions immediately via closed-form 2x2
Jacobi SVD with determinant recovery and secular-root bisection safeguards.

*Low call overhead on term-sparse block histograms.* Term-sparse NCTSSoS relaxations (`pauli-8-ts`,
`pauli-xyz8-ts`, `sparse4`, `flux5`) execute over $10^5$ small `3x3` to `13x13` matrix factorizations
and products per solve. Calling `colmat`'s typed 2D views directly avoids runtime dispatch layers and
intermediate heap allocations, solving the 54-block `pauli-8-ts` relaxation in #raw(fmt-s(p8-ts.ipm_s))
(#p8-ts.ipm_iters iterations), the 42-block complex `pauli-xyz8-ts` in #raw(fmt-s(pxyz-ts.hermiferro_opt_s))
(#pxyz-ts.hermiferro_iters iterations), and the 487-block `sparse4` in #raw(fmt-s(sparse4.hermiferro_opt_s))
on one Apple M2 core (@fig-workloads).

*Compact standalone distribution.* Replacing external vendored solver code with `src/ipm/` on top of
`colmat 0.34.0` from crates.io yields a *#fmt-mib(fp.dylib_bytes)* stripped release
`libhermiferro.dylib`, *#fp.lock_crates* total crates in `Cargo.lock`, and zero git dependencies.
On macOS and Linux, adding `--features native-lapack` selects system LP64 `dpotrf`, `cblas_dtrsv`
(`dpotrs` for multiple right-hand sides), and `zheevd_` without pulling in external BLAS wrappers for
portable builds.

#figure(
  image("fig/workload_profile.svg", width: 100%),
  caption: [(a) Single-thread `colmat 0.34.0` native IPM optimizer runtimes across nine real and Hermitian workloads on Apple M2, grouped into term-sparse small-block and dense single-block regimes (log scale). (b) End-to-end wall-time split on all seven paired NCTSSoS Hermitian models (Hubbard + complex Pauli), separating Rust solve time from Julia/NCTSSoS model construction.],
) <fig-workloads>

= Paired benchmarks against MOSEK 11.2.8

We ran paired single-thread benchmarks (`VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`JULIA_NUM_THREADS=1`, `MSK_IPAR_NUM_THREADS=1`) on #bench.metadata.host_summary across three model
families, with warmup round 0 followed by three alternating measured rounds ($n = 3$):
- *Fermionic Hubbard & flux rings (4 cases, NCTSSoS):* `flux3`, `sparse4`, `dense4`, and `flux5`
  using `NCTSSoS.Hermiferro.SOSOptimizer` (`tolerance = 5e-11`, `representation=:complex`) vs stock MOSEK 11.2.8
  @mosek2026 (`1e-10`, `representation=:real`). Both solvers terminate `OPTIMAL`.
- *Complex Hermitian Pauli spin chains (3 cases, NCTSSoS):* `pauli-chiral-24` (24-site open chain
  with $X_i, Y_i, Z_i$ fields and chiral $X_i Y_(i+1)$ couplings on basis $[I; x; y]$) and
  `pauli-xyz8-ts` / `pauli-xyz8-full` (8-site periodic inhomogeneous XYZ+$Y_i$+chiral $X_i Y_(i+1)$
  chain on length-2 contiguous chain basis with `MF()` vs dense). @tab-mosek reports matched `1e-8`
  runs where both solvers reach `OPTIMAL` cleanly. At strict `5e-11`, `hermiferro` also reaches
  `OPTIMAL` on all three models: `pauli-chiral-24` (#raw(fmt-s(pchiral.strict_5e11_opt_s)),
  #pchiral.strict_5e11_iters iterations), `pauli-xyz8-ts` (#raw(fmt-s(pxyz-ts.strict_5e11_opt_s)),
  #pxyz-ts.strict_5e11_iters iterations), and `pauli-xyz8-full`
  (#raw(fmt-s(pxyz-full.strict_5e11_opt_s)), #pxyz-full.strict_5e11_iters iterations), where realified
  MOSEK at `1e-10` hits `SLOW_PROGRESS`.
- *Real symmetric Pauli spin chains (3 cases, canonical JSON):* antiunitary-reduced periodic
  inhomogeneous XYZ chains (`pauli-8-ts`, `pauli-8-full`, `pauli-12-full`) comparing in-process
  `libhermiferro` Binary ABI v2 (unified `ipm` with `block_schur = true`) directly against MOSEK 11.2.8
  `Task.optimize()` at matched `1e-9` tolerance, independently verified at `1e-8` on original conic data.

#block(breakable: false)[
#figure(
  table(
    columns: (23mm, 24mm, 34mm, 21mm, 21mm, 17mm, 1fr),
    table.header([Case], [Category], [Structure], [hermiferro], [MOSEK 11.2.8], [Speedup], [$|Delta E|$]),
    ..hermitian-all.map(r => (
      [*#r.case* \ #text(size: 7.4pt, fill: luma(95))[tol #r.tolerance]],
      [#r.category],
      [#r.summary],
      [#fmt-s(r.hermiferro_opt_s) opt \ #text(size: 7.8pt, fill: luma(90))[#fmt-s(r.hermiferro_e2e_s) e2e]],
      [#fmt-s(r.mosek_opt_s) opt \ #text(size: 7.8pt, fill: luma(90))[#fmt-s(r.mosek_e2e_s) e2e]],
      [*#fmt-x(r.speedup_opt)* opt \ #text(size: 7.8pt, fill: luma(90))[#fmt-x(r.speedup_e2e) e2e]],
      [#r.max_obj_diff_str \ #checked],
    )).flatten()
  ),
  caption: [Paired complex Hermitian benchmarks (4 Hubbard + 3 complex Pauli spin chains) on #bench.metadata.host_summary. Every run terminated `OPTIMAL` and passed independent moment and PSD audits.],
) <tab-mosek>
]

#block(breakable: false)[
#figure(
  table(
    columns: (23mm, 24mm, 38mm, 22mm, 22mm, 18mm, 1fr),
    table.header([Case], [Category], [Structure], [hermiferro], [MOSEK 11.2.8], [Speedup], [$|Delta E|$]),
    ..pauli-r.map(r => (
      [*#r.case*],
      [#r.category],
      [#r.summary],
      [#fmt-s(r.ipm_s) \ #text(size: 7.8pt, fill: luma(90))[#r.ipm_iters iters]],
      [#fmt-s(r.mosek_opt_s) \ #text(size: 7.8pt, fill: luma(90))[#r.mosek_iters iters]],
      [*#fmt-x(r.speedup_ipm)*],
      [#r.max_obj_diff_str \ #checked],
    )).flatten()
  ),
  caption: [Paired real symmetric Pauli benchmarks on frozen antiunitary canonical JSONs (matched `1e-9` tolerance, `1` thread). Both unified `hermiferro` (`ipm`, `block_schur = true`) and MOSEK pass original conic verification at `1e-8`. Speedup is `MOSEK opt / hermiferro` (`> 1` favors `hermiferro`).],
) <tab-real-pauli>
]

#figure(
  image("fig/mosek_comparison.svg", width: 100%),
  caption: [(a) Optimizer speedup ratios (`MOSEK / hermiferro`) across all 10 paired benchmarks grouped by model family. (b) Median wall time on the five largest models separating optimizer solve time (solid) from Julia model construction (hatched).],
) <fig-mosek>

Four regime boundaries stand out across @tab-mosek, @tab-real-pauli, and @fig-mosek:
1. *Large dense Hermitian relaxations (`dense4` and `pauli-xyz8-full`).* On `dense4` ($n = 137$ native vs
   $274$ realified, $m = 2,517$ moments), avoiding realification plus factored NT congruence and
   Gondzio centrality corrections delivers a *#fmt-x(dense4.speedup_opt)* optimizer speedup
   (*#fmt-x(dense4.speedup_e2e)* end-to-end). On `pauli-xyz8-full` ($n = 97$ vs $194$, $m = 2,977$
   moments), where the dense $2,977 times 2,977$ Schur Cholesky dominates runtime, `hermiferro`
   finishes in #pxyz-full.hermiferro_iters iterations and beats MOSEK by
   *#fmt-x(pxyz-full.speedup_opt)* at `1e-8` (and reaches `OPTIMAL` in
   #raw(fmt-s(pxyz-full.strict_5e11_opt_s)) at `5e-11`).
2. *Term-sparse multi-block wins in both fields.* Direct `colmat 0.34.0` beats MOSEK on all four
   term-sparse models: *#fmt-x(sparse4.speedup_opt)* on `sparse4` (487 Hermitian blocks),
   *#fmt-x(flux5.speedup_opt)* on `flux5` (1,007 blocks), *#fmt-x(pxyz-ts.speedup_opt)* on
   `pauli-xyz8-ts` (42 Hermitian blocks), and *#fmt-x(p8-ts.speedup_ipm)* on real `pauli-8-ts` (54 real
   blocks). Single-pass `MOI.copy_to` cuts Julia wrapper overhead without allocating an intermediate
   `MOI.Utilities.Model{Float64}` cache.
3. *Dense single-block real Pauli (`pauli-8-full`, `pauli-12-full`).* With real symmetric blocks there
   is no complex realification penalty on MOSEK, and dense Cholesky on $m = 1,536$ or $4,080$ equalities
   dominates runtime. Combining Apple `NEWLAPACK` `dpotrf` and `cblas_dtrsv`, column-bucketed singleton
   and GEMM general Schur assembly, exact diagonal identity-scaling initialization, and early original-data
   candidate checks lets unified native `ipm` beat MOSEK on both `pauli-8-full`
   (*#fmt-x(p8-full.speedup_ipm)*, #p8-full.ipm_iters iterations) and `pauli-12-full`
   (*#fmt-x(p12-full.speedup_ipm)*, #p12-full.ipm_iters iterations).
4. *Strict verification and native SOC.* All 10 paired cases pass independent moment, PSD eigenvalue,
   or full conic original-data audits. On `NCTSSoS.jl`'s `pauli_invariant_soc_nctssos`, native
   `SecondOrderCone` matches the exact analytic bound $-sqrt(15)$ to $1.92 times 10^(-11)$ without
   PSD arrow bridging.

#block(breakable: false)[
= Verification matrix and open work

#table(
  columns: (42mm, 24mm, 1fr),
  table.header([Item], [Status], [Evidence and remaining work]),
  [Rust feature matrices], [#checked], [`fmt`, `clippy -D warnings`, `rustdoc -D warnings`, and 132 Rust tests pass on default and `ffi,experimental-projection,native-lapack`.],
  [C ABI & Julia MOI wrapper], [#checked], [`ffi-smoke` (JSON + Binary ABI v2 + SOC probe) and all 19 Julia testsets (361 assertions) pass against the bundled #raw(fmt-mib(fp.dylib_bytes)) `.dylib`.],
  [10-case Hubbard & Pauli suite], [#checked], [All 4 Hubbard, 3 complex Pauli (including strict `5e-11` on all 3), and 3 real Pauli paired models plus `pauli_invariant_soc_nctssos` pass.],
  [`colmat` `Par::Team` threading], [#planned], [Wire caller-owned `threadteam` into large single-block factorizations behind an opt-in feature while keeping the default single-thread library free of Rayon.],
  [GPU acceleration], [#planned], [Evaluate GPU-offloaded `eigh` and `cholesky` kernels when target PSD blocks reach $n >= 500$ or batched large-block relaxations dominate runtime.],
)
]

#bibliography("refs.yml", title: "References", style: "ieee")
