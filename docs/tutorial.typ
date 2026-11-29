// hermiferro by example: worked CLI, Julia/NCTSSoS, and C ABI examples with live solver output.
// Build from the repository root:  make tutorial
#let ink = rgb("253a34")
#let teal = rgb("277765")
#let pale = rgb("eef2ef")
#let tint = rgb("f7faf8")
#let rule = rgb("d6ded8")
#let term-bg = rgb("17201c")
#let term-edge = rgb("2c3a33")
#let term-fg = rgb("dce6e0")
#let term-accent = rgb("72d6b4")
#let term-head = rgb("f2c879")

#let nums = json("../target/manual/tutorial/numbers.json")
#let bench = json("data/benchmarks.json")
#let fmt-s(x) = if x < 0.05 { str(calc.round(x * 1000, digits: 2)) + " ms" } else { str(calc.round(x, digits: 3)) + " s" }
#let fmt-x(x) = str(calc.round(x, digits: 2)) + "x"
#let fmt-mib(b) = str(calc.round(b / (1024 * 1024), digits: 2)) + " MiB"

#let flux3 = bench.paired_mosek.find(r => r.case == "flux3")
#let sparse4 = bench.paired_mosek.find(r => r.case == "sparse4")
#let dense4 = bench.paired_mosek.find(r => r.case == "dense4")
#let flux5 = bench.paired_mosek.find(r => r.case == "flux5")
#let pchiral = bench.paired_pauli_complex.find(r => r.case == "pauli-chiral-24")
#let pxyz-ts = bench.paired_pauli_complex.find(r => r.case == "pauli-xyz8-ts")
#let pxyz-full = bench.paired_pauli_complex.find(r => r.case == "pauli-xyz8-full")
#let p8-ts = bench.paired_pauli_real.find(r => r.case == "pauli-8-ts")
#let p8-full = bench.paired_pauli_real.find(r => r.case == "pauli-8-full")
#let p12-full = bench.paired_pauli_real.find(r => r.case == "pauli-12-full")
#let fp = bench.footprint

#let term-block(breakable: true, body) = block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 4pt,
  fill: term-bg,
  stroke: 0.6pt + term-edge,
  breakable: breakable,
  above: 0.85em,
  below: 1.05em,
  {
    set par(leading: 0.5em, justify: false)
    set text(fill: term-fg)
    show raw: set text(font: "DejaVu Sans Mono", size: 7.4pt)
    body
  },
)

#let out(name, breakable: true) = {
  let lines = read("../target/manual/tutorial/" + name + ".txt").trim("\n").split("\n")
  let cmd = lines.at(0).trim("$ ", at: start)
  let body = lines.slice(1)
  let styled(l) = {
    let t = l.trim()
    if t == "" { raw(" ") }
    else if not l.starts-with(" ") and not l.starts-with("{") and not l.starts-with("}") {
      text(fill: term-head, weight: "bold", raw(l))
    } else { raw(l) }
  }
  term-block(breakable: breakable, {
    block(breakable: false, spacing: 0pt, width: 100%, {
      text(fill: term-accent, weight: "bold", raw("$ "))
      text(weight: "bold", raw(cmd))
      v(4pt, weak: true)
      line(length: 100%, stroke: 0.4pt + term-edge)
      v(4pt, weak: true)
      body.map(styled).join(linebreak())
    })
  })
}

#let check(body) = block(
  width: 100%,
  inset: (x: 9pt, y: 7pt),
  radius: (right: 2pt),
  stroke: (left: 2pt + teal),
  fill: tint,
  [*Check it yourself.* #body],
)

#set document(title: "hermiferro by example")
#set page(paper: "a4", margin: (x: 2.0cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.2pt, fill: ink)
#set par(justify: false, leading: 0.62em, spacing: 0.88em)
#set heading(numbering: "1.")
#show heading: set block(sticky: true)
#show heading.where(level: 1): set text(size: 13.5pt)
#show heading.where(level: 1): set block(above: 1.45em, below: 0.55em)
#show heading.where(level: 2): set text(size: 11pt)
#show heading.where(level: 2): set block(above: 1.15em, below: 0.45em)
#show link: set text(fill: teal)
#show raw.where(block: false): set text(font: "DejaVu Sans Mono", size: 0.84em)
#show raw.where(block: true): it => block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  radius: 4pt,
  fill: pale,
  stroke: 0.5pt + rule,
  breakable: true,
  above: 0.85em,
  below: 1.05em,
  {
    set par(leading: 0.52em, justify: false)
    set text(font: "DejaVu Sans Mono", size: 7.8pt, fill: ink)
    it
  },
)

#align(center)[
  #text(size: 18pt, weight: "bold")[hermiferro by example] \
  #v(2pt)
  #text(size: 10.2pt, fill: rgb("4c615b"))[Worked real and native Hermitian SDP solves on the CLI, Julia/NCTSSoS, and C ABI] \
  #v(2pt)
  #text(size: 8.8pt, fill: rgb("677a74"))[`hermiferro` 0.1.0 · every console block below is generated directly by `make tutorial`]
]
#v(6pt)

= First solve: the analytic 2x2 PSD trace fixture

Start with `examples/fixtures/trace-2x2.json`, which minimizes $X_(11) + X_(22)$ subject to $X_(12) = 1$
and $X succ.eq 0$. The unique optimum is $2.0$ at $X = mat(1, 1; 1, 1)$. Running `inspect` validates
the canonical schema and reports cone dimensions before solving.

#out("inspect_trace")

The default `ipm` engine (`block_schur = true`) solves the model from an automatic interior start,
converging in #nums.trace_iters iterations to objective #raw(str(nums.trace_objective)):

#out("solve_trace_ipm")

#check[
  Verify that `primal_affine`, `dual_affine`, `relative_gap`, and `complementarity` all fall below
  the `1e-9` tolerance and that `kkt_backend` reports `block-schur`.
]

= Native Hermitian PSD solves without realification

Complex quantum moment matrices are Hermitian ($H = H^dagger succ.eq 0$). Real-only solvers lift a
$d times d$ Hermitian matrix into a $2d times 2d$ real symmetric matrix, doubling side dimension and
multiplying dense factorization work by up to $8 times$. `hermiferro` keeps complex blocks native
in default builds whenever `hermitian_blocks` is set.

The fixture `tests/fixtures/hermitian-pauli-two-sites.json` encodes a two-site complex Pauli moment
relaxation (`blocks = [5]`, `hermitian_blocks = [0]`, 10 equality rows, MOSEK reference objective
`1.3870175811`). Solving it with native `ipm` and block-Schur converges in #nums.herm_ipm_iters iterations:

#out("solve_hermitian_ipm")

The `projection` engine solves the same native Hermitian Gram model using Douglas-Rachford splitting
with Anderson acceleration (relying only on Hermitian eigendecompositions and affine projection):

#out("solve_hermitian_projection")

Both engines agree on the original-coordinate objective (#raw(str(nums.herm_ipm_obj)) vs
#raw(str(nums.herm_proj_obj)), difference `< 1e-9`) and pass the full primal and dual cone eigenvalue checks.

= Term-sparse multi-block relaxations

Term sparsity in NCTSSoS breaks one large moment matrix into dozens or hundreds of small PSD blocks.
The fixture `tests/fixtures/nctssos-pauli-8-antiunitary-ts.json` has 54 real PSD blocks of sizes
8 to 11 and 81 equality rows. Calling `colmat 0.34.0` directly avoids per-call dispatch overhead,
solving the entire 54-block relaxation in #nums.pauli8_iters iterations (#raw(str(nums.pauli8_ms) + " ms")):

#out("solve_pauli8_ts")

= Calling `hermiferro` from Julia, JuMP, and NCTSSoS

The `NCTSSoS.Hermiferro` package implements MathOptInterface (`MOI.AbstractOptimizer`) and talks to
`libhermiferro` over Binary ABI v2 so large sparse matrices transfer without JSON formatting overhead.

== Direct JuMP model with `HermitianPSDCone`

```julia
using JuMP, NCTSSoS.Hermiferro

model = Model(NCTSSoS.Hermiferro.SOSOptimizer)
@variable(model, X[1:2, 1:2] in HermitianPSDCone())
@constraint(model, real(X[1, 2]) == 3.0)
@constraint(model, imag(X[1, 2]) == -4.0)
@objective(model, Min, 4 * real(X[1, 1]) + real(X[2, 2]) + 11.0)

optimize!(model)
@assert termination_status(model) == MOI.OPTIMAL
@assert isapprox(objective_value(model), 31.0; atol = 1e-7)
```

== Native complex moment relaxations in NCTSSoS

`NCTSSoS.Hermiferro.SOSOptimizer` sets `engine="ipm"`, `block_schur=true`, `tolerance=5e-11`, and
`max_iterations=200`. Pass it straight to `cs_nctssos` with `dualize=true, representation=:complex`:

```julia
using NCTSSoS, NCTSSoS.Hermiferro

config = SolverConfig(
    optimizer = NCTSSoS.Hermiferro.SOSOptimizer,
    order = 3,
    ts_algo = MMD(),
)
result = cs_nctssos(pop, config; dualize = true, representation = :complex)
moments = sos_moments(result)  # recover native complex moments from duals
```

Set `ENV["HERMIFERRO_LIBRARY"] = "/path/to/libhermiferro.dylib"` to override the bundled library, and
set `VECLIB_MAXIMUM_THREADS=1` (macOS) or `OPENBLAS_NUM_THREADS=1` (Linux) before launching Julia
for deterministic single-thread runs.

= Embedding the C ABI in Swift, C, or Python

The release archive ships `libhermiferro.dylib` (#raw(fmt-mib(fp.dylib_bytes)) stripped on Apple Silicon)
with zero external non-system runtime dependencies. Callers probe capabilities once on load and invoke
`hermiferro_solve_binary_v2` (or `hermiferro_solve_json` for quick integration):

```python
import ctypes, json

lib = ctypes.CDLL("./libhermiferro.dylib")
assert lib.hermiferro_abi_version() == 1
assert lib.hermiferro_supports_hermitian_psd() == 1
assert lib.hermiferro_supports_binary_abi() == 1
assert lib.hermiferro_supports_soc() == 1

lib.hermiferro_solve_json.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
]
lib.hermiferro_solve_json.restype = ctypes.c_void_p
lib.hermiferro_string_free.argtypes = [ctypes.c_void_p]

prob = open("examples/fixtures/trace-2x2.json", "rb").read()
opts = json.dumps({"engine": "ipm", "block_schur": True}).encode()
ptr = lib.hermiferro_solve_json(prob, len(prob), opts, len(opts))
try:
    res = json.loads(ctypes.string_at(ptr).decode("utf-8"))
    print(res["status"], res["primal_objective"], res["blas_backend"])
finally:
    lib.hermiferro_string_free(ptr)
```

For Swift packages, bundle `libhermiferro.dylib` (or a static `.a` compiled with `--features ffi,experimental-projection,native-lapack`)
with a tiny C module map declaring the structs in Section 5 of `hermiferro-manual.pdf`.

= Expected performance: categorized benchmarks vs MOSEK

Before choosing a solver engine or relaxation order for your own quantum Hamiltonian, it helps to know
how different SDP families behave. Our benchmark suite tests 10 paired models across three categories
by block structure and scalar field, measured on #bench.metadata.host_summary (alternating paired rounds
against MOSEK 11.2.8, every run audited on original polynomials, PSD blocks, or canonical conic data).

== Category 1: dense single-block complex Hermitian relaxations (`flux3`, `dense4`, `pauli-chiral-24`, `pauli-xyz8-full`)

*What these test.* A single dense complex Hermitian moment matrix with no term sparsity: `flux3`
(3-site free-fermion ring, flux $2 pi slash 3$, order 1), `dense4` (4-site periodic Hubbard $U = 4$,
order 2, one `137 x 137` Hermitian block), `pauli-chiral-24` (24-site chiral Pauli chain, `49 x 49`
block), and `pauli-xyz8-full` (8-site periodic chiral XYZ+$Y$ Pauli chain, `97 x 97` block, 2,977 moments).

*What to expect.* Keeping the block native avoids realification ($137 times 137$ complex vs MOSEK's
$274 times 274$ real block) and factored NT congruences plus Gondzio centrality corrections cut
iteration counts across all four models: *#fmt-x(dense4.speedup_opt)* optimizer speedup on `dense4`
(*#fmt-x(dense4.speedup_e2e)* end-to-end), *#fmt-x(flux3.speedup_opt)* on `flux3`,
*#fmt-x(pchiral.speedup_opt)* on `pauli-chiral-24`, and *#fmt-x(pxyz-full.speedup_opt)* on
`pauli-xyz8-full` at `1e-8` (while all three complex Pauli chains also reach `OPTIMAL` at strict
`5e-11`, including `pauli-chiral-24` in #raw(fmt-s(pchiral.strict_5e11_opt_s)) and `pauli-xyz8-full`
in #raw(fmt-s(pxyz-full.strict_5e11_opt_s))).

*How to run them.* Use `NCTSSoS.Hermiferro.SOSOptimizer` (`engine="ipm"`, `block_schur=true`,
`representation=:complex`), or switch to `engine="projection"` when dependent equalities make the
Schur complement too large to factor directly.

== Category 2: term-sparse multi-block relaxations (`sparse4`, `flux5`, `pauli-xyz8-ts`, `pauli-8-ts`)

*What these test.* High-order or term-sparse relaxations (`MMD()` / `MF()`) that split one large moment
matrix into dozens or hundreds of small PSD blocks: `pauli-8-ts` (54 real blocks, `n = 8..11`),
`pauli-xyz8-ts` (42 Hermitian blocks, `n = 10..13`), `sparse4` (487 Hermitian blocks, `n = 1..9`), and
`flux5` (1,007 Hermitian blocks).

*What to expect.* Direct `colmat 0.34.0` + `StructuredKkt` beats MOSEK across all four term-sparse
models: *#fmt-x(p8-ts.speedup_ipm)* on real `pauli-8-ts` (#raw(fmt-s(p8-ts.ipm_s)) vs #raw(fmt-s(p8-ts.mosek_opt_s))),
*#fmt-x(pxyz-ts.speedup_opt)* on complex `pauli-xyz8-ts`, *#fmt-x(sparse4.speedup_opt)* on `sparse4`,
and *#fmt-x(flux5.speedup_opt)* on `flux5`. On `sparse4` and `flux5`, the Rust solver finishes fast
enough that Julia model construction in NCTSSoS accounts for half to three-quarters of end-to-end wall time.

== Category 3: dense real symmetric relaxations (`pauli-8-full`, `pauli-12-full`)

*What these test.* Purely real antiunitary-reduced Pauli chains dominated by one large dense Schur
Cholesky (`dpotrf`): `pauli-8-full` (`n = 97`, 1,536 equalities) and `pauli-12-full` (`n = 145`,
4,080 equalities).

*What to expect.* Without a complex realification factor over MOSEK, dense Schur factorization and
triangular solves set the pace. With `NEWLAPACK` `dpotrf` / `cblas_dtrsv`, fast Schur assembly,
diagonal identity-scaling initialization, and early original-data checks, unified native `ipm` beats
MOSEK on both `pauli-8-full` (*#fmt-x(p8-full.speedup_ipm)*, #p8-full.ipm_iters iterations) and
`pauli-12-full` (*#fmt-x(p12-full.speedup_ipm)*, #p12-full.ipm_iters iterations, #raw(fmt-s(p12-full.ipm_s))
vs MOSEK #raw(fmt-s(p12-full.mosek_opt_s))).

#block(breakable: false)[
== Summary table 1: paired complex Hermitian models vs MOSEK 11.2.8

#set table(inset: 4.2pt, stroke: (x: none, y: 0.4pt + rule), align: left)
#show table.cell.where(y: 0): set text(weight: "bold")

#table(
  columns: (23mm, 24mm, 22mm, 22mm, 19mm, 1fr),
  table.header([Case], [Category], [hermiferro], [MOSEK 11.2.8], [Speedup], [Notes]),
  ..(bench.paired_mosek + bench.paired_pauli_complex).map(r => (
    [*#r.case* \ #text(size: 7.4pt, fill: rgb("5c6e68"))[tol #r.tolerance]],
    [#r.category],
    [#fmt-s(r.hermiferro_opt_s) opt \ #text(size: 7.8pt, fill: rgb("5c6e68"))[#fmt-s(r.hermiferro_e2e_s) e2e]],
    [#fmt-s(r.mosek_opt_s) opt \ #text(size: 7.8pt, fill: rgb("5c6e68"))[#fmt-s(r.mosek_e2e_s) e2e]],
    [*#fmt-x(r.speedup_opt)* opt \ #text(size: 7.8pt, fill: rgb("5c6e68"))[#fmt-x(r.speedup_e2e) e2e]],
    [#r.summary, $|Delta E| = #r.max_obj_diff_str$],
  )).flatten()
)
]

#block(breakable: false)[
== Summary table 2: paired real symmetric Pauli models vs MOSEK 11.2.8 (tol `1e-9`)

#set table(inset: 4.2pt, stroke: (x: none, y: 0.4pt + rule), align: left)
#show table.cell.where(y: 0): set text(weight: "bold")

#table(
  columns: (23mm, 24mm, 22mm, 22mm, 19mm, 1fr),
  table.header([Case], [Category], [hermiferro], [MOSEK 11.2.8], [Speedup], [Notes]),
  ..bench.paired_pauli_real.map(r => (
    [*#r.case*],
    [#r.category],
    [#fmt-s(r.ipm_s) \ #text(size: 7.8pt, fill: rgb("5c6e68"))[#r.ipm_iters iters]],
    [#fmt-s(r.mosek_opt_s) \ #text(size: 7.8pt, fill: rgb("5c6e68"))[#r.mosek_iters iters]],
    [*#fmt-x(r.speedup_ipm)*],
    [#r.summary, $|Delta E| = #r.max_obj_diff_str$],
  )).flatten()
)
]

#check[
  To reproduce the Hubbard paired benchmarks on your own machine (with a MOSEK license), run:
  `benchmarks/hubbard/integrated.jl flux3 out.jsonl 3 120` with `VECLIB_MAXIMUM_THREADS=1` (macOS) or
  `OPENBLAS_NUM_THREADS=1` (Linux). For full workload profiles and wall-time breakdown plots across all
  10 models, see `hermiferro-note.pdf`.
]
