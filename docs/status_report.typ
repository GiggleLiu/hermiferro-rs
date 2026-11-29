#let bench = json("data/benchmarks.json")
#let fp = bench.footprint
#let hubbard = bench.paired_mosek
#let pauli-c = bench.paired_pauli_complex
#let pauli-r = bench.paired_pauli_real

#let flux3 = hubbard.find(r => r.case == "flux3")
#let sparse4 = hubbard.find(r => r.case == "sparse4")
#let dense4 = hubbard.find(r => r.case == "dense4")
#let flux5 = hubbard.find(r => r.case == "flux5")
#let pchiral = pauli-c.find(r => r.case == "pauli-chiral-24")
#let pxyz-ts = pauli-c.find(r => r.case == "pauli-xyz8-ts")
#let pxyz-full = pauli-c.find(r => r.case == "pauli-xyz8-full")
#let p8-ts = pauli-r.find(r => r.case == "pauli-8-ts")
#let p8-full = pauli-r.find(r => r.case == "pauli-8-full")
#let p12-full = pauli-r.find(r => r.case == "pauli-12-full")

#let fmt-s(x) = if x < 0.05 { str(calc.round(x * 1000, digits: 2)) + " ms" } else { str(calc.round(x, digits: 3)) + " s" }
#let fmt-x(x) = str(calc.round(x, digits: 2)) + "x"
#let fmt-mib(b) = str(calc.round(b / (1024 * 1024), digits: 2)) + " MiB"

#set page(
  paper: "us-letter",
  margin: (top: 0.42in, bottom: 0.44in, left: 0.50in, right: 0.50in),
  footer: context [
    #set text(size: 7.2pt, fill: rgb("#64748b"))
    #line(length: 100%, stroke: 0.4pt + rgb("#cbd5e1"))
    #v(1.5pt)
    hermiferro 0.1.0 Status Report #h(1fr) Unified Native IPM, #bench.metadata.date #h(1fr) Page #counter(page).display("1 / 1", both: true)
  ],
)

#set text(
  font: ("Helvetica Neue", "Helvetica", "Arial"),
  size: 8.3pt,
  fill: rgb("#0f172a"),
)
#set super(typographic: false, size: 0.68em, baseline: -0.35em)
#set sub(typographic: false, size: 0.68em, baseline: 0.18em)
#set par(justify: true, leading: 0.48em, spacing: 0.55em)
#set heading(numbering: "1.")

#show heading.where(level: 1): it => [
  #v(0.45em)
  #text(size: 9.8pt, weight: "bold", fill: rgb("#0f172a"))[#it]
  #v(-0.45em)
  #line(length: 100%, stroke: 0.7pt + rgb("#1d4ed8"))
  #v(0.2em)
]

#show heading.where(level: 2): it => [
  #v(0.25em)
  #text(size: 8.6pt, weight: "bold", fill: rgb("#1e3a8a"))[#it.body]
  #v(0.08em)
]

#let badge(label, bg, fg) = box(
  fill: bg,
  inset: (x: 4pt, y: 1.4pt),
  radius: 2pt,
  text(size: 7.0pt, weight: "bold", fill: fg)[#label],
)

#let win-badge = badge("WIN", rgb("#dcfce7"), rgb("#166534"))

// ==================== HEADER BANNER ====================
#box(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 3pt + rgb("#1d4ed8"), rest: 0.5pt + rgb("#cbd5e1")),
  inset: (x: 9pt, y: 6.5pt),
  radius: 2pt,
)[
  #text(size: 13.0pt, weight: "bold", fill: rgb("#0f172a"))[
    Native Hermitian semidefinite optimization in pure Rust
  ]
  #v(1.5pt)
  #text(size: 8.3pt, fill: rgb("#334155"))[
    Engineering status: unified pure-Rust HSD-IPM, native SOC & Hermitian cones, `colmat 0.34.0`, and 10/10 wins over MOSEK 11.2.8
  ]
  #v(3.5pt)
  #grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    gutter: 6pt,
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[PAIRED VS MOSEK 11.2.8] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#059669"))[10 / 10 wins] #text(size: 7.4pt, fill: rgb("#475569"))[1.15x to #fmt-x(dense4.speedup_opt)]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[BUNDLED DYLIB] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#1d4ed8"))[#fmt-mib(fp.dylib_bytes)] #text(size: 7.4pt, fill: rgb("#475569"))[down from 37.5 MiB]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[DEPENDENCY FOOTPRINT] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[#fp.lock_crates crates] #text(size: 7.4pt, fill: rgb("#475569"))[0 git deps, 5.6k LOC]
    ],
    [
      #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[VERIFICATION GATE] \
      #text(size: 10.2pt, weight: "bold", fill: rgb("#0f172a"))[132 Rust + 361 Julia] #text(size: 7.4pt, fill: rgb("#475569"))[all strict 5e-11 pass]
    ],
  )
]

= High-level picture and quantum-optimization motivation

Noncommutative polynomial optimization hierarchies (NCTSSoS) bound ground-state energies of fermionic Hubbard rings and chiral spin chains by solving semidefinite programs whose moment matrices are complex Hermitian and structured by term sparsity. Real-only commercial and open-source interior-point solvers lift every $d times d$ Hermitian matrix $X = A + i B$ into a $2 d times 2 d$ real symmetric block $Phi(X) = mat(A, -B; B, A) succ.eq 0$. That lift doubles matrix side dimension, quadruples memory traffic, duplicates every eigenvalue, and multiplies dense $O(d^3)$ eigensolve, Cholesky, and SVD work by up to $8 times$.

`hermiferro` now ships as a single unified native interior-point engine (`engine = "ipm"`, `block_schur = true` default) backed by four direct crates.io dependencies (`colmat 0.34.0`, `num-complex`, `serde`, `serde_json`), zero external solver crates, and zero git dependencies. Earlier external wrapper layers, 32,035 lines of third-party solver code, and the legacy real-only `specialized` engine have all been retired. Every returned primal-dual point and Farkas infeasibility certificate is checked against all six original-data conic residuals and full cone violations before terminating.

= Technical architecture: unified native IPM, factored congruence, and Julia MOI

One canonical problem representation and one native HSD-IPM loop now handle real PSD, complex Hermitian PSD, nonnegative, and second-order cones across the CLI, Binary C ABI v2, and `NCTSSoS.Hermiferro`. Four modules carry the numerical and integration workload.

#grid(
  columns: (1fr, 1fr),
  gutter: 8pt,
  [
    == Native HSD-IPM over PSD, Hermitian, and SOC cones
    The solver in `src/ipm/` (#fp.ipm_loc lines) solves linear-objective symmetric-cone programs over `Zero`, `Nonnegative`, native `SecondOrderCone` (`soc_blocks`), `RealPsd`, and `HermitianPsd` (`hermitian_blocks`) cones in homogeneous self-dual form. Each $X in cal(H)^d$ maps isometrically into $RR^(d^2)$ via upper-column interleaved coordinates scaled by $sqrt(2)$ off the diagonal:
    $ "hvec"(X) = (X_(00), sqrt(2) "Re" X_(01), sqrt(2) "Im" X_(01), X_(11), dots, X_(d-1, d-1))^top . $
    Native Lorentz cones (`src/ipm/cones/soc.rs`) provide $O(d)$ Nesterov-Todd scaling, closed-form two-eigenvalue Gondzio centrality shifts, and cancellation-free Citardauq step lengths. On `NCTSSoS.jl`'s `pauli_invariant_soc_nctssos`, native SOC reaches $-sqrt(15)$ to $1.92 times 10^(-11)$ without PSD arrow bridging.

    == `colmat 0.34.0`, factored NT congruence, and `NEWLAPACK`
    Direct `colmat 0.34.0` eliminates the $O(epsilon slash mu)$ dual error growth seen in upstream `faer 0.24.4` via closed-form $2 times 2$ Jacobi SVD. Three numerical fixes resolved strict `5e-11` convergence on every complex Pauli and Hubbard relaxation:
    1. *Factored congruence `R (R^H X R) R^H`.* Evaluating $H(X)$ via the half-log-condition-number NT factor $R$ instead of squaring into $G = R R^dagger$ cuts rounding contamination in the small-slack subspace by $10^(10) times$.
    2. *Accumulated refinement and sum-of-squares `tau`.* `StructuredKkt` accumulates $H(v + delta v) = H v + H delta v$ during iterative refinement, while the $tau$ denominator switches to $||W z_2||_2^2$ when cancellation erodes $-q^top x_2 - b^top z_2$.
    3. *Apple `NEWLAPACK` and residual-preserving fallback.* Single-RHS triangular solves use `cblas_dtrsv$NEWLAPACK` (`3.1x` to `4.0x` faster than `dpotrs(nrhs=1)`), and generic QDLDL fallback never discards a more accurate block-Schur iterate.
  ],
  [
    == Unified block-Schur KKT (`StructuredKkt`) and fast assembly
    Defaulting to `block_schur = true`, `StructuredKkt` eliminates cone variables implicitly via the reduced Schur complement
    $ S = F H F^top , quad F = E D^(-1) , $
    avoiding dense Kronecker scaling matrices. Three optimizations accelerate dense real, Hermitian, and mixed SOC models without touching accuracy:
    1. *Exact diagonal identity initialization.* Because disjoint equality supports make $F F^top = "diag"(||F_(r,:)||_2^2)$, `BlockKktBackend` solves iteration 0 in microseconds and skips an entire dense assembly and factorization.
    2. *Column-bucketed singletons, GEMM general rows, and rank-1 SOC updates.* `SparseSchur` hoists scaling loads for off-diagonal singletons and contracts general rows via triangular GEMM, while SOC blocks contribute rank-1 plus diagonal updates to $S$.
    3. *Automatic sparse Cholesky and QDLDL fallback.* Multi-block relaxations with sparse symbolic fill switch automatically to `colmat::sparse` simplicial or supernodal LLT; non-Gram affine models use compensated sparse QDLDL ordered with `colmat::sparse::linalg::amd`.

    == Single-pass `NCTSSoS.Hermiferro`, Binary ABI v2, and `Artifacts.toml`
    `hermiferro_solve_binary_v2` passes CSR/COO arrays, `hermitian_blocks`, `soc_blocks`, and `f64` vectors by pointer with zero JSON matrix serialization. `NCTSSoS.Hermiferro` now canonicalizes source MOI models in a single pass without building an intermediate `MOI.Utilities.Model{Float64}` copy, exposes `MOI.NumberOfThreads` and `MOI.Silent` (wired to live IPM iteration logging), and supports optional `Artifacts.toml` loading generated automatically by CI alongside the bundled `2.07 MiB` native payload.
  ],
)

#pagebreak()

= Current achievements: 10 of 10 wins and strict `5e-11` convergence

Unifying on native `ipm`, adding factored `R (R^H X R) R^H` congruence evaluation, and eliminating the Julia `MOI.Utilities.Model` copy improved both solver accuracy and end-to-end speed. The stripped macOS shared library dropped `18.1x` from `37.5 MiB` to #raw(fmt-mib(fp.dylib_bytes)), and `Cargo.lock` sits at #raw(str(fp.lock_crates)) crates (`0` git deps). On paired single-thread Apple M2 benchmarks against MOSEK 11.2.8 (`n = 3` alternating rounds), unified `hermiferro` wins *10 / 10* models up to *#fmt-x(dense4.speedup_opt)* on `dense4` (*#fmt-x(dense4.speedup_e2e)* end-to-end) and passes strict `5e-11` on `pauli-chiral-24` in #raw(fmt-s(pchiral.strict_5e11_opt_s)) (#pchiral.strict_5e11_iters iterations, down from a `34.1 s` timeout).

#v(1pt)
#align(center)[
  #image("status_fig.svg", width: 100%)
]
#v(-4pt)
#text(size: 7.4pt, fill: rgb("#475569"))[
  *Figure 1.* Left: optimizer speedup progression (`MOSEK / native IPM`) on the three hardest dense single-block models from direct `colmat` (`fa4ead6`) through native IPM (`67422f6`) to the unified `ipm` solver, crossing `1.0x` parity on all three while shrinking library size `18.1x`. Right: all 10 paired single-thread Apple M2 benchmarks (`> 1x` favors `hermiferro`).
]

#v(2pt)
#table(
  columns: (1.48fr, 1.92fr, 0.78fr, 0.86fr, 1.18fr, 0.72fr, 0.50fr),
  inset: (x: 4.0pt, y: 2.0pt),
  stroke: (x: none, y: 0.35pt + rgb("#cbd5e1")),
  fill: (_, row) => if row == 0 { rgb("#f1f5f9") } else if calc.odd(row) { white } else { rgb("#f8fafc") },
  align: (left, left, right, right, right, right, center),
  text(weight: "bold", size: 7.6pt)[Benchmark case],
  text(weight: "bold", size: 7.6pt)[Family & structure],
  text(weight: "bold", size: 7.6pt)[hermiferro],
  text(weight: "bold", size: 7.6pt)[MOSEK 11.2.8],
  text(weight: "bold", size: 7.6pt)[Speedup (opt)],
  text(weight: "bold", size: 7.6pt)[$|Delta E|$],
  text(weight: "bold", size: 7.6pt)[Status],
  [*`flux3`* (`5e-11`)], [Hubbard dense, 1 Herm. block], [#raw(fmt-s(flux3.hermiferro_opt_s))], [#raw(fmt-s(flux3.mosek_opt_s))], [*#raw(fmt-x(flux3.speedup_opt))* (#fmt-x(flux3.speedup_e2e) e2e)], [#raw(flux3.max_obj_diff_str)], win-badge,
  [*`sparse4`* (`5e-11`)], [Hubbard MMD, 487 blocks], [#raw(fmt-s(sparse4.hermiferro_opt_s))], [#raw(fmt-s(sparse4.mosek_opt_s))], [*#raw(fmt-x(sparse4.speedup_opt))* (#fmt-x(sparse4.speedup_e2e) e2e)], [#raw(sparse4.max_obj_diff_str)], win-badge,
  [*`dense4`* (`5e-11`)], [Hubbard dense, $n = 137$, 2,517 eq], [#raw(fmt-s(dense4.hermiferro_opt_s))], [#raw(fmt-s(dense4.mosek_opt_s))], [*#raw(fmt-x(dense4.speedup_opt))* (#fmt-x(dense4.speedup_e2e) e2e)], [#raw(dense4.max_obj_diff_str)], win-badge,
  [*`flux5`* (`5e-11`)], [Hubbard MMD, 1,007 blocks], [#raw(fmt-s(flux5.hermiferro_opt_s))], [#raw(fmt-s(flux5.mosek_opt_s))], [*#raw(fmt-x(flux5.speedup_opt))* (#fmt-x(flux5.speedup_e2e) e2e)], [#raw(flux5.max_obj_diff_str)], win-badge,
  [*`pauli-chiral-24`* (`1e-8`)], [Complex Pauli, $n = 49$, 1,177 eq], [#raw(fmt-s(pchiral.hermiferro_opt_s))], [#raw(fmt-s(pchiral.mosek_opt_s))], [*#raw(fmt-x(pchiral.speedup_opt))* (#fmt-x(pchiral.speedup_e2e) e2e)], [#raw(pchiral.max_obj_diff_str)], win-badge,
  [*`pauli-xyz8-ts`* (`1e-8`)], [Complex Pauli MF, 42 blocks], [#raw(fmt-s(pxyz-ts.hermiferro_opt_s))], [#raw(fmt-s(pxyz-ts.mosek_opt_s))], [*#raw(fmt-x(pxyz-ts.speedup_opt))* (#fmt-x(pxyz-ts.speedup_e2e) e2e)], [#raw(pxyz-ts.max_obj_diff_str)], win-badge,
  [*`pauli-xyz8-full`* (`1e-8`)], [Complex Pauli, $n = 97$, 2,977 eq], [#raw(fmt-s(pxyz-full.hermiferro_opt_s))], [#raw(fmt-s(pxyz-full.mosek_opt_s))], [*#raw(fmt-x(pxyz-full.speedup_opt))* (#fmt-x(pxyz-full.speedup_e2e) e2e)], [#raw(pxyz-full.max_obj_diff_str)], win-badge,
  [*`pauli-8-ts`* (`1e-9`)], [Real Pauli MF, 54 blocks, 81 eq], [#raw(fmt-s(p8-ts.ipm_s))], [#raw(fmt-s(p8-ts.mosek_opt_s))], [*#raw(fmt-x(p8-ts.speedup_ipm))*], [#raw(p8-ts.max_obj_diff_str)], win-badge,
  [*`pauli-8-full`* (`1e-9`)], [Real Pauli, $n = 97$, 1,536 eq], [#raw(fmt-s(p8-full.ipm_s))], [#raw(fmt-s(p8-full.mosek_opt_s))], [*#raw(fmt-x(p8-full.speedup_ipm))*], [#raw(p8-full.max_obj_diff_str)], win-badge,
  [*`pauli-12-full`* (`1e-9`)], [Real Pauli, $n = 145$, 4,080 eq], [#raw(fmt-s(p12-full.ipm_s))], [#raw(fmt-s(p12-full.mosek_opt_s))], [*#raw(fmt-x(p12-full.speedup_ipm))*], [#raw(p12-full.max_obj_diff_str)], win-badge,
)
#v(2pt)
#text(size: 7.9pt)[
  *Key engineering breakthroughs:* All 10 cases pass independent moment, PSD eigenvalue, or conic original-data audits. At strict `5e-11`, `hermiferro` terminates `OPTIMAL` on all three complex Pauli chains: `pauli-chiral-24` (#raw(fmt-s(pchiral.strict_5e11_opt_s)), #pchiral.strict_5e11_iters iters), `pauli-xyz8-ts` (#raw(fmt-s(pxyz-ts.strict_5e11_opt_s)), #pxyz-ts.strict_5e11_iters iters), and `pauli-xyz8-full` (#raw(fmt-s(pxyz-full.strict_5e11_opt_s)), #pxyz-full.strict_5e11_iters iters), where realified MOSEK at `1e-10` hits `SLOW_PROGRESS`. Single-pass `MOI.copy_to` and factored NT congruences lift `dense4` to *#fmt-x(dense4.speedup_opt)* opt (*#fmt-x(dense4.speedup_e2e)* e2e) and trim `flux5` Julia copy overhead by `23%`.
]

= Next architectural steps and roadmap

With unified `ipm`, native `SecondOrderCone`, strict `5e-11` Pauli convergence, single-pass `NCTSSoS.Hermiferro`, and `Artifacts.toml` tooling in place, two scaling and distribution milestones remain.

#grid(
  columns: (1fr, 1fr),
  gutter: 7pt,
  [
    #box(
      width: 100%,
      fill: rgb("#ecfdf5"),
      stroke: 0.6pt + rgb("#10b981"),
      inset: 5.5pt,
      radius: 2.5pt,
    )[
      #text(weight: "bold", fill: rgb("#065f46"), size: 8.3pt)[Next step 1: Cross-platform `Artifacts.toml` & NCTSSoS release]
      #v(1.5pt)
      *Status.* `NCTSSoS.Hermiferro` loads `libhermiferro` via a `lazy = true` `Artifacts.toml` (with `ENV["HERMIFERRO_LIBRARY"]` override for local development), and `.github/workflows/release.yml` builds and smoke-tests all four CI targets (macOS arm64/x86_64, Linux x86_64, Windows x86_64) as `.tar.gz` archives.

      *Plan.* Publish the tagged `v0.1.0` GitHub Release and `crates.io` crate, and integrate `NCTSSoS.Hermiferro` with `lazy = true` `Artifacts.toml` and auto-detected native Hermitian SOS lowering into `NCTSSoS.jl`.
    ]
  ],
  [
    #box(
      width: 100%,
      fill: rgb("#eff6ff"),
      stroke: 0.6pt + rgb("#3b82f6"),
      inset: 5.5pt,
      radius: 2.5pt,
    )[
      #text(weight: "bold", fill: rgb("#1e40af"), size: 8.3pt)[Next step 2: Multi-core `Par::Team` and GPU scaling]
      #v(1.5pt)
      *Bottleneck at larger scales.* Above $n approx 150$ and $m approx 4,000$, dense Schur `dpotrf` accounts for roughly 60% of single-thread wall time on `pauli-12-full` (`1.31 s` across 14 factors), while dense Hermitian `zheevd` and block congruences grow as $O(n^3)$ on large single-block NCTSSoS hierarchies.

      *Plan.* Wire caller-owned `colmat` `Par::Team` (`threadteam`) parallelism behind an opt-in Cargo feature to accelerate large factorizations without pulling Rayon into the default single-thread library, and evaluate GPU-offloaded `eigh` and `cholesky` kernels once target PSD blocks reach $n gt.eq 500$.
    ]
  ],
)

#v(3pt)
*Verification and release readiness.* Passes `cargo fmt --check`, `cargo clippy --all-targets -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc`, all 132 Rust tests (default and `ffi,experimental-projection,native-lapack`), `ffi-smoke` (JSON + Binary ABI v2 + SOC), all 19 Julia testsets (`361` assertions, both source and bundled), `NCTSSoS.jl` `pauli_invariant_soc_nctssos`, Python packaging and `Artifacts.toml` tests, and rebuilt Typst PDFs (`manual`, `tutorial`, `note`, `status_report`) plus `_site/`.
