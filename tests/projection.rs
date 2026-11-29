#![cfg(feature = "experimental-projection")]

use hermiferro::general::{GeneralSettings, GeneralSolution};
use hermiferro::{CanonicalProblem, SparseCoo, projection};
use std::f64::consts::SQRT_2;

const CHECK_TOLERANCE: f64 = 1e-8;
type Equality<'a> = (&'a [(usize, f64)], f64);

fn gram(
    blocks: Vec<i64>,
    selector: &[f64],
    c: Vec<f64>,
    equalities: &[Equality<'_>],
    objective_offset: f64,
) -> CanonicalProblem {
    let selector: Vec<_> = selector.iter().copied().enumerate().collect();
    gram_with_columns(blocks, &selector, c, equalities, objective_offset)
}

fn gram_with_columns(
    blocks: Vec<i64>,
    selector: &[(usize, f64)],
    c: Vec<f64>,
    equalities: &[Equality<'_>],
    objective_offset: f64,
) -> CanonicalProblem {
    let width = c.len();
    let zero_rows = equalities.len();
    let mut a = SparseCoo {
        shape: [zero_rows + selector.len(), width],
        row: vec![],
        col: vec![],
        value: vec![],
    };
    let mut b = vec![0.0; a.shape[0]];
    for (row, &(terms, rhs)) in equalities.iter().enumerate() {
        b[row] = rhs;
        for &(column, value) in terms {
            a.row.push(row);
            a.col.push(column);
            a.value.push(value);
        }
    }
    for (coordinate, &(column, d)) in selector.iter().enumerate() {
        a.row.push(zero_rows + coordinate);
        a.col.push(column);
        a.value.push(-d);
    }
    CanonicalProblem {
        a,
        b,
        c,
        hermitian_blocks: (0..blocks.len()).collect(),
        soc_blocks: Vec::new(),
        blocks,
        zero_rows,
        objective_offset,
        source_objective_sign: -1,
        original_document: serde_json::Value::Null,
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= CHECK_TOLERANCE,
        "expected {expected:.12e}, got {actual:.12e}"
    );
}

fn sum_products(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn assert_original_point(p: &CanonicalProblem, result: &GeneralSolution, optimum: f64) {
    assert_eq!(result.status, "solved", "{result:?}");
    assert_eq!(result.solution_kind, "point");
    assert_eq!(result.x.len(), p.c.len());
    assert_eq!(result.s.len(), p.b.len());
    assert_eq!(result.z.len(), p.b.len());

    let mut primal: Vec<_> = result.s.iter().zip(&p.b).map(|(s, b)| s - b).collect();
    let mut dual = p.c.clone();
    for ((&row, &column), &value) in p.a.row.iter().zip(&p.a.col).zip(&p.a.value) {
        primal[row] += value * result.x[column];
        dual[column] += value * result.z[row];
    }
    for error in primal.into_iter().chain(dual) {
        close(error, 0.0);
    }
    for &slack in &result.s[..p.zero_rows] {
        close(slack, 0.0);
    }

    // The only test block orders are one and two. For a Hermitian 2x2
    // matrix, the diagonal and determinant characterize the PSD cone.
    let mut start = p.zero_rows;
    for &order in &p.blocks {
        let end = start + (order * order) as usize;
        for vector in [&result.s, &result.z] {
            match &vector[start..end] {
                &[aa, re, im, bb] => {
                    assert!(aa >= -CHECK_TOLERANCE);
                    assert!(bb >= -CHECK_TOLERANCE);
                    assert!(aa * bb - (re * re + im * im) / 2.0 >= -CHECK_TOLERANCE);
                }
                &[aa] => assert!(aa >= -CHECK_TOLERANCE),
                block => panic!("unexpected block width {}", block.len()),
            }
        }
        start = end;
    }
    close(sum_products(&result.s, &result.z), 0.0);
    close(sum_products(&p.c, &result.x) + p.objective_offset, optimum);
    close(p.objective_offset - sum_products(&p.b, &result.z), optimum);
    close(result.primal_objective.unwrap(), optimum);
    close(result.dual_objective.unwrap(), optimum);
}

fn settings() -> GeneralSettings {
    GeneralSettings {
        max_iterations: 1000,
        ..GeneralSettings::default()
    }
}

#[test]
fn imaginary_objective_selects_the_positive_imaginary_primal_phase() {
    // With both diagonal entries fixed to one, PSD imposes |X01| <= 1.
    // Minimize 3.5 - 2 Im X01. The unique optimizer has X01 = i.
    let p = gram(
        vec![2],
        &[1.0, SQRT_2, SQRT_2, 1.0],
        vec![0.0, 0.0, -2.0, 0.0],
        &[(&[(0, 1.0)], 1.0), (&[(3, 1.0)], 1.0)],
        3.5,
    );
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 1.5);
    close(result.x[1], 0.0);
    close(result.x[2], 1.0);
    close(result.z[0], 1.0);
    close(result.z[1], 1.0);
    close(result.z[p.zero_rows + 2], -SQRT_2);
}

#[test]
fn multi_entry_disjoint_equalities_couple_scaled_hermitian_blocks() {
    // In physical matrix coordinates, Re X01 = 1 and Im X01 + t = 2.
    // For every t >= 0, the least possible trace is 2 sqrt(1 + (2-t)^2).
    // Its slope has magnitude below 2, so trace(X) + 3t is minimized at t=0.
    let p = gram(
        vec![2, 1],
        &[2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2.0, 0.0, 0.0, 5.0, 18.0],
        &[
            (&[(2, 4.0 / SQRT_2), (4, 6.0)], 2.0),
            (&[(1, 3.0 / SQRT_2)], 1.0),
        ],
        -0.75,
    );
    let root = 5.0_f64.sqrt();
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 2.0 * root - 0.75);
    for (&actual, expected) in result.x.iter().zip([
        root / 2.0,
        SQRT_2 / 3.0,
        2.0 * SQRT_2 / 4.0,
        root / 5.0,
        0.0,
    ]) {
        close(actual, expected);
    }
    close(result.z[0], -4.0 / root);
    close(result.z[1], -2.0 / root);
}

#[test]
fn nctssos_adjoint_equalities_overlap_and_zero_row_recovers_original_dual() {
    // Equalities and objective from NCTSSoS's native complex PSD-block
    // lowering of the adjoint example. The middle equality is 0 = 0.
    let mut p = gram(
        vec![2],
        &[1.0, SQRT_2, SQRT_2, 1.0],
        vec![0.0, -2.0, 0.0, 0.0],
        &[
            (&[(0, 1.0)], 1.0),
            (&[], 0.0),
            (&[(0, -1.0), (3, 1.0)], 0.0),
        ],
        0.0,
    );
    p.source_objective_sign = 1;
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, -2.0);
    assert_eq!(result.equality_rows_removed, 1);
    for (&actual, expected) in result.x.iter().zip([1.0, 1.0, 0.0, 1.0]) {
        close(actual, expected);
    }
    for (&actual, expected) in result.z.iter().zip([2.0, 0.0, 1.0, 1.0, -SQRT_2, 0.0, 1.0]) {
        close(actual, expected);
    }
}

fn dependent_diagonal_pins(combination_rhs: f64) -> CanonicalProblem {
    gram(
        vec![2],
        &[1.0, SQRT_2, SQRT_2, 1.0],
        vec![0.0, 0.0, -2.0, 0.0],
        &[
            (&[(0, 1.0 / 1024.0)], 1.0 / 1024.0),
            (&[(0, -2.0), (3, 2.0)], 0.0),
            (&[(0, 3.0), (3, -4.0)], combination_rhs),
        ],
        3.5,
    )
}

#[test]
fn dependent_overlapping_equalities_preserve_original_primal_and_dual() {
    // The third row is -1024 times the first minus twice the second.
    // Together the equalities pin both diagonals to one, so Im X01 is at most one.
    let p = dependent_diagonal_pins(-1.0);
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 1.5);
    assert_eq!(result.equality_rows_removed, 1);
    for (&actual, expected) in result.x.iter().zip([1.0, 0.0, 1.0, 1.0]) {
        close(actual, expected);
    }
}

#[test]
fn compact_affine_components_recover_dual_in_original_coordinates() {
    // Set x1 = 3 to minimize -x1 while x0 = 3 - x1 and x2 = 4 - x1
    // stay nonnegative. The third equality repeats the sum of the first two.
    // The other components fix (x3, x4) = (2, 1) and put all of x5 + x6 + x7
    // in x5, the cheapest coordinate.
    let p = gram(
        vec![1; 8],
        &[1.0; 8],
        vec![0.0, -1.0, 0.0, 2.0, 3.0, 0.0, 1.0, 2.0],
        &[
            (&[(0, 1.0), (1, 1.0)], 3.0),
            (&[(1, 1.0), (2, 1.0)], 4.0),
            (&[(0, 1.0), (1, 2.0), (2, 1.0)], 7.0),
            (&[(3, 1.0), (4, 1.0)], 3.0),
            (&[(3, 1.0), (4, -1.0)], 1.0),
            (&[(5, 1.0), (6, 1.0), (7, 1.0)], 2.0),
        ],
        0.0,
    );
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 4.0);
    assert_eq!(result.equality_rows_removed, 1);
    for (&actual, expected) in result
        .x
        .iter()
        .zip([0.0, 3.0, 1.0, 2.0, 1.0, 2.0, 0.0, 0.0])
    {
        close(actual, expected);
    }
}

#[test]
fn dependent_overlapping_equalities_with_inconsistent_rhs_are_rejected() {
    let p = dependent_diagonal_pins(-1.25);
    let error = projection::solve(&p, &settings()).unwrap_err();
    assert!(error.to_string().contains("inconsistent"), "{error}");
}

#[test]
fn gram_roundoff_does_not_hide_inconsistent_proportional_rows() {
    // The small terms round away in the first norm and cross product, but
    // round up in the second norm. The computed Gram matrix has a false pivot.
    let mut first = vec![(0, 1.0)];
    first.extend((1..9).map(|column| (column, 9.0 / 1_073_741_824.0)));
    let second: Vec<_> = first
        .iter()
        .map(|&(column, value)| (column, (11.0 / 8.0) * value))
        .collect();
    let p = gram(
        vec![1; 9],
        &[1.0; 9],
        vec![0.0; 9],
        &[(&first, 1.0), (&second, 1.0)],
        0.0,
    );
    let error = projection::solve(&p, &settings()).unwrap_err();
    assert!(error.to_string().contains("inconsistent"), "{error}");
}

#[test]
fn independent_large_rhs_does_not_hide_inconsistent_rows() {
    let p = gram(
        vec![1, 1],
        &[1.0, 1.0],
        vec![0.0, 0.0],
        &[(&[(0, 1.0)], 1.0), (&[(0, 2.0)], 4.0), (&[(1, 1.0)], 1e16)],
        0.0,
    );
    let error = projection::solve(&p, &settings()).unwrap_err();
    assert!(error.to_string().contains("inconsistent"), "{error}");
}

#[test]
fn nearly_parallel_independent_equalities_still_pin_both_coordinates() {
    let separation = 1.0 / 1_048_576.0;
    let p = gram(
        vec![1, 1],
        &[1.0, 1.0],
        vec![1.0, 0.0],
        &[
            (&[(0, 1.0)], 1.0),
            (&[(0, 1.0), (1, separation)], 1.0 + 2.0 * separation),
        ],
        0.0,
    );
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 1.0);
    assert_eq!(result.equality_rows_removed, 0);
    close(result.x[1], 2.0);
}

#[test]
fn infeasible_diagonal_pin_reaches_iteration_limit_without_a_point() {
    let p = gram(
        vec![2],
        &[1.0; 4],
        vec![1.0, 0.0, 0.0, 1.0],
        &[(&[(0, 1.0)], -1.0)],
        0.0,
    );
    let settings = GeneralSettings {
        max_iterations: 3,
        ..settings()
    };
    let result = projection::solve(&p, &settings).unwrap();
    assert_eq!(result.status, "iteration_limit");
    assert_eq!(result.upstream_status, "iteration_limit");
    assert_eq!(result.solution_kind, "none");
    assert_eq!(result.iterations, settings.max_iterations);
    assert!(result.x.is_empty() && result.s.is_empty() && result.z.is_empty());
    assert_eq!(result.primal_objective, None);
    assert_eq!(result.dual_objective, None);
}

#[test]
fn scaled_equality_continues_after_original_check_rejects_early_candidate() {
    // The first projection produces x = 2e-12. Its fixed-point residual
    // is small, but the original equality evaluates to 2 instead of 1.
    let p = gram(vec![1], &[1.0], vec![0.0], &[(&[(0, 1e12)], 1.0)], 0.0);
    let settings = settings();
    let result = projection::solve(&p, &settings).unwrap();
    assert!(result.iterations > 1);
    assert_original_point(&p, &result, 0.0);
    assert!((1e12 * result.x[0] - 1.0).abs() <= settings.tolerance);
}

#[test]
fn interleaved_free_columns_and_scaled_selectors_restore_original_point() {
    // Raw variables are [u, re, b, v, a, im], where the scaled Hermitian
    // coordinates are [2a, 3re, 4im, 5b]. Pin both matrix diagonals to one.
    // Minimizing 2u with u + im = -1 maximizes im, so X01 = i.
    let p = gram_with_columns(
        vec![2],
        &[(4, 2.0), (1, 3.0), (5, 4.0), (2, 5.0)],
        vec![2.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        &[
            (&[(4, 2.0)], 1.0),
            (&[(2, 5.0)], 1.0),
            (&[(0, 1.0), (5, 1.0)], -1.0),
            (&[(3, 1.0)], 3.0),
        ],
        0.5,
    );
    let result = projection::solve(&p, &settings()).unwrap();
    assert_original_point(&p, &result, 7.5 - SQRT_2 / 2.0);
    for (&actual, expected) in
        result
            .x
            .iter()
            .zip([-1.0 - SQRT_2 / 4.0, 0.0, 0.2, 3.0, 0.5, SQRT_2 / 4.0])
    {
        close(actual, expected);
    }
    for (&actual, expected) in result.s[p.zero_rows..].iter().zip([1.0, 0.0, SQRT_2, 1.0]) {
        close(actual, expected);
    }
    let diagonal = SQRT_2 / 4.0;
    for (&actual, expected) in result.z.iter().zip([
        diagonal, diagonal, -2.0, -3.0, diagonal, 0.0, -0.5, diagonal,
    ]) {
        close(actual, expected);
    }
}

#[test]
fn free_columns_do_not_hide_malformed_cone_selectors() {
    let valid = gram_with_columns(vec![1, 1], &[(1, 1.0), (0, 1.0)], vec![0.; 3], &[], 0.0);
    let mut missing = valid.clone();
    missing.a.value[0] = 0.0;
    let mut positive = valid.clone();
    positive.a.value[0] = 1.0;
    let mut repeated_column = valid.clone();
    repeated_column.a.col[1] = repeated_column.a.col[0];
    let mut repeated_row = valid;
    repeated_row.a.row[1] = repeated_row.a.row[0];
    for invalid in [missing, positive, repeated_column, repeated_row] {
        assert!(projection::solve(&invalid, &settings()).is_err());
    }
}

#[test]
fn negative_objective_on_unconstrained_free_column_cannot_return_a_point() {
    let p = gram_with_columns(
        vec![1],
        &[(1, 1.0)],
        vec![-1.0, 0.0],
        &[(&[(1, 1.0)], 1.0)],
        0.0,
    );
    let settings = GeneralSettings {
        max_iterations: 3,
        ..settings()
    };
    let result = projection::solve(&p, &settings).unwrap();
    assert_eq!(result.status, "iteration_limit");
    assert_eq!(result.solution_kind, "none");
    assert_eq!(result.iterations, settings.max_iterations);
    assert!(result.x.is_empty() && result.s.is_empty() && result.z.is_empty());
    assert_eq!(result.primal_objective, None);
    assert_eq!(result.dual_objective, None);
}
