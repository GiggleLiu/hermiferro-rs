# Canonical JSON input

The CLI and `CanonicalProblem::from_json` accept `schema_version: 1` and `format: "nctssos-conic-v1"`. A complete standalone example is [trace-2x2.json](../examples/fixtures/trace-2x2.json).

The canonical problem is

```text
minimize cᵀ x + objective_offset
subject to A x + s = b
           s[0..zero_rows] = 0
           remaining s belongs to the ordered cone blocks
```

`A` is zero-based COO with `shape: [rows, columns]` and equally sized `row`, `col`, and `value` arrays. Repeated coordinates, even explicit-zero duplicates, are errors. Array dimensions must agree; all numerical values must be finite. JSON duplicate named fields are rejected for typed schema fields.

Required fields are `A`, `b`, `c`, `blocks`, `zero_rows`, `objective_offset`, `source_objective_sign`, and `source`, besides the schema identifiers above. `source` must be an object containing `revision`, `case_id`, `family`, `n`, `mode`, and `formulation`. These identify the input; they do not select a solver path or certify a solution. Additional document metadata is retained in `original_document` and does not influence numerical acceptance.

## Coordinate order and exact conversion

Negative entries `-k` in `blocks` mark nonnegative orthant blocks of length `k`. Unmarked positive entries `n` in `blocks` mark real symmetric PSD blocks contributing `n(n+1)/2` cone coordinates. Within each PSD block, upper-triangle entries are ordered by column: `(0,0), (0,1), (1,1), (0,2), ...`. The svec convention multiplies off-diagonal matrix entries by `sqrt(2)` and leaves diagonals unchanged. Blocks are concatenated in `blocks` order.

For Gram SDP models, raw decision vector `x` contains the unscaled upper entries. Let `D` be diagonal with 1 on diagonal positions and `sqrt(2)` on off-diagonal positions:

```text
A_cone = -D
b_cone = 0
s_cone = D x = svec(X)
```

When a Gram model satisfies this exact selector layout, `inspect` and `export` convert it to equality form `u = D x`, `B = A_equality D⁻¹`, objective coefficients `c D⁻¹`, and unchanged equality RHS and objective offset. `export` writes this numerical form; it is not an application certificate. The default `ipm` engine accepts general affine maps without requiring this Gram layout, and automatically uses the faster block-Schur KKT solver whenever the layout is eligible.

## Native Hermitian blocks

The optional `hermitian_blocks` array contains distinct, zero-based indices into `blocks`. Each marked descriptor must be positive. Its order `n` consumes `n²` real cone coordinates, while unmarked PSD descriptors retain their `n(n+1)/2` width. Omitting this field means no PSD blocks are complex Hermitian. `inspect` and `export` accept only real Gram models.

Each upper column stores its off-diagonal real and imaginary components, followed by the real diagonal. Both off-diagonal components carry `sqrt(2)`: for order two the vector is `[X00, sqrt(2) Re X01, sqrt(2) Im X01, X11]`. The implicit lower entry is `conj(X01)`. This convention preserves the real trace inner product, so primal/dual residuals and Farkas certificates use the same real canonical equations. The field describes cone rows, not decision variables: general affine maps into Hermitian cones are supported.

The C ABI and `solve --engine ipm` support native Hermitian blocks in all builds. The Julia binding converts MOI's real-triangle then imaginary-triangle ordering and recovers both primal and dual vectors. No feasible initial primal or dual point is required.

For `--engine projection`, each cone row must select a distinct column with a negative coefficient and zero offset. A column absent from all cone rows is free and may occur in the equalities or objective. For example, NCTSSoS can store a free complex moment as two scalar columns. Both are returned in the original column order in `x`.

## Native second-order cone blocks

The optional `soc_blocks` array contains distinct, zero-based indices into `blocks`, disjoint from `hermitian_blocks`. Each marked descriptor must be a positive dimension `d >= 1` and consumes `d` real cone coordinates representing the Lorentz cone `{(t, u) in R x R^(d-1) : t >= ||u||_2}` (with `t` at index 0 and `u` at indices `1..d`). Omitting this field means no blocks are second-order cones.

The native `ipm` engine supports `soc_blocks` in all builds, including mixed models combining real PSD, Hermitian PSD, nonnegative, and SOC blocks on both `block-schur` and compensated sparse `qdldl` KKT paths. The Binary C ABI exposes `soc_blocks` via `HermiferroBinaryProblemV2` and `hermiferro_solve_binary_v2` (advertised by `hermiferro_supports_soc() == 1`).

## Objective sign and returned vectors

`source_objective_sign` must be +1 or -1. The solver minimizes the supplied canonical objective, including `objective_offset`; it does not change the optimization direction based on this metadata. To express a canonical objective value in the original source convention, multiply that whole value by `source_objective_sign`.

Solve output `x`, `s`, and `z` use the original canonical ordering and satisfy, to reported residual accuracy:

```text
A x + s = b
Aᵀ z + c = 0
primal objective = cᵀ x + objective_offset
dual objective   = -bᵀ z + objective_offset
```

Equality coordinates precede cone coordinates in `s` and `z`. Equality slack is zero; equality entries of `z` are unrestricted multipliers. Off-diagonal PSD entries of both returned cone vectors use svec scaling. Raw `x` remains unscaled.

Internal relative gap and complementarity normalization exclude the additive objective offset, so a large constant cannot hide an inaccurate solution. Internal status does not replace independent original-data or application-specific verification.
