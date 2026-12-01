use hermiferro::CanonicalProblem;
use serde_json::{Value, json};

fn trace_model() -> Value {
    json!({
        "schema_version":1, "format":"nctssos-conic-v1",
        "A":{"shape":[6,4], "row":[0,1,2,3,4,5], "col":[1,2,0,1,2,3], "value":[1.,1.,-1.,-1.,-1.,-1.]},
        "b":[3.*2_f64.sqrt(),4.*2_f64.sqrt(),0.,0.,0.,0.],
        "c":[1.,0.,0.,1.], "blocks":[2], "hermitian_blocks":[0], "zero_rows":2,
        "objective_offset":0., "source_objective_sign":1.,
        "source":{"revision":"analytic", "case_id":"complex-trace", "family":"analytic", "n":2, "mode":"dense", "formulation":"primal"}
    })
}

#[test]
fn hermitian_schema_requires_distinct_positive_blocks_and_correct_width() {
    let value = trace_model();
    let p = CanonicalProblem::from_json(&value.to_string()).unwrap();
    assert_eq!(p.hermitian_blocks, [0]);
    assert!(p.to_block_psd().is_err());
    for bad in [json!([0, 0]), json!([1]), json!([-1])] {
        let mut value = value.clone();
        value["hermitian_blocks"] = bad;
        assert!(CanonicalProblem::from_json(&value.to_string()).is_err());
    }
    let mut value = value.clone();
    value["blocks"] = json!([-4]);
    assert!(CanonicalProblem::from_json(&value.to_string()).is_err());
    let mut value = trace_model();
    value["hermitian_blocks"] = json!([]);
    assert!(CanonicalProblem::from_json(&value.to_string()).is_err());
}

#[test]
fn native_complex_optimum_and_original_coordinate_checks() {
    use hermiferro::general::{GeneralSettings, solve};
    let p = CanonicalProblem::from_json(&trace_model().to_string()).unwrap();
    for block_schur in [false, true] {
        let s = solve(
            &p,
            &GeneralSettings {
                block_schur,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(s.status, "solved", "{s:?}");
        let blas_backend = if cfg!(feature = "native-lapack") {
            if cfg!(target_os = "macos") {
                "colmat-0.34.0+accelerate-lp64-zheevd"
            } else {
                "colmat-0.34.0+openblas-lp64-zheevd"
            }
        } else {
            "colmat-0.34.0"
        };
        assert_eq!(s.blas_backend, blas_backend);
        assert_eq!(
            s.kkt_backend,
            if block_schur { "block-schur" } else { "qdldl" }
        );
        let schur_backend = if cfg!(feature = "native-lapack") {
            if cfg!(target_os = "macos") {
                "accelerate-lp64-dpotrf+dpotrs"
            } else {
                "openblas-lp64-dpotrf+dpotrs"
            }
        } else {
            "colmat-0.34.0"
        };
        assert_eq!(
            s.schur_backend.as_deref(),
            block_schur.then_some(schur_backend)
        );
        assert!((s.primal_objective.unwrap() - 10.).abs() < 1e-7, "{s:?}");
        assert!((s.x[0] - 5.).abs() < 1e-6);
        assert!((s.x[3] - 5.).abs() < 1e-6);
        assert!((s.x[2] - 4. * 2_f64.sqrt()).abs() < 1e-8);
        assert!((s.z[4] + 0.8 * 2_f64.sqrt()).abs() < 1e-6, "{s:?}");
        assert!(s.primal_cone_violation.unwrap() < 1e-9);
        assert!(s.dual_cone_violation.unwrap() < 1e-9);
    }
    assert!(
        solve(
            &p,
            &GeneralSettings {
                chordal_decomposition: true,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn native_complex_certificates_reject_wrong_sign_and_non_psd_vectors() {
    use hermiferro::general::*;
    let mut document = trace_model();
    document["A"] =
        json!({"shape":[5,4], "row":[0,1,2,3,4], "col":[0,0,1,2,3], "value":[1.,-1.,-1.,-1.,-1.]});
    document["b"] = json!([-1., 0., 0., 0., 0.]);
    document["c"] = json!([0., 0., 0., 0.]);
    document["zero_rows"] = json!(1);
    let p = CanonicalProblem::from_json(&document.to_string()).unwrap();
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "primal_infeasible", "{s:?}");
    assert_eq!(s.solution_kind, "primal_infeasibility_certificate");
    let mut bad = s.z.clone();
    bad[2] = 10.;
    bad[3] = 10.;
    assert!(check_primal_infeasibility(&p, &bad).unwrap().cone > 1.);

    document["A"] =
        json!({"shape":[4,4], "row":[0,1,2,3], "col":[0,1,2,3], "value":[-1.,-1.,-1.,-1.]});
    document["b"] = json!([0., 0., 0., 0.]);
    document["c"] = json!([-1., 0., 0., -1.]);
    document["zero_rows"] = json!(0);
    let p = CanonicalProblem::from_json(&document.to_string()).unwrap();
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "dual_infeasible", "{s:?}");
    assert_eq!(s.solution_kind, "dual_infeasibility_certificate");
    let bad: Vec<_> = s.x.iter().map(|x| -x).collect();
    assert!(
        check_dual_infeasibility(&p, &bad, &s.s)
            .unwrap()
            .normalization
            > 1.
    );
}

#[test]
fn frozen_nctssos_pauli_model_solves_with_both_hermitian_kkt_backends() {
    use hermiferro::general::{GeneralSettings, solve};

    const TOLERANCE: f64 = 1e-10;
    let problem =
        CanonicalProblem::from_json(include_str!("fixtures/hermitian-pauli-two-sites.json"))
            .unwrap();
    let reference = &problem.original_document["source"];
    let lower = reference["reference_dual"].as_f64().unwrap();
    let upper = reference["reference_primal"].as_f64().unwrap();
    for block_schur in [false, true] {
        let result = solve(
            &problem,
            &GeneralSettings {
                tolerance: TOLERANCE,
                block_schur,
                ..GeneralSettings::default()
            },
        )
        .unwrap();
        assert_eq!(result.kkt_backend == "block-schur", block_schur);
        assert_eq!(result.status, "solved", "{result:?}");
        let errors = result.internal_errors.as_ref().unwrap();
        for error in [
            errors.primal_affine,
            errors.dual_affine,
            errors.relative_gap,
            errors.complementarity,
            result.primal_cone_violation.unwrap(),
            result.dual_cone_violation.unwrap(),
        ] {
            assert!(error <= TOLERANCE, "{result:?}");
        }
        for objective in [errors.primal_objective, errors.dual_objective] {
            assert!(
                (lower - TOLERANCE..=upper + TOLERANCE).contains(&objective),
                "{result:?}"
            );
        }
    }
}

fn gram_equalities(equalities: &[([f64; 4], f64)]) -> CanonicalProblem {
    let mut model = trace_model();
    let eq = equalities.len();
    let mut row = Vec::new();
    let mut col = Vec::new();
    let mut value = Vec::new();
    let mut b = Vec::new();
    for (r, (coefficients, rhs)) in equalities.iter().enumerate() {
        for (c, &v) in coefficients.iter().enumerate() {
            // Keep explicit zeros to check that they do not join components.
            row.push(r);
            col.push(c);
            value.push(v);
        }
        b.push(*rhs);
    }
    for c in 0..4 {
        row.push(eq + c);
        col.push(c);
        value.push(-1.0);
        b.push(0.0);
    }
    model["A"] = json!({"shape": [eq + 4, 4], "row": row, "col": col, "value": value});
    model["b"] = json!(b);
    model["zero_rows"] = json!(eq);
    CanonicalProblem::from_json(&model.to_string()).unwrap()
}

#[test]
fn block_schur_reduces_dependent_rows_and_restores_original_coordinates() {
    use hermiferro::general::{GeneralSettings, solve};
    let root_two = 2_f64.sqrt();
    let p = gram_equalities(&[
        ([0., 1., 0., 0.], 1.),
        ([0., 0., root_two, 0.], 0.),
        ([0., 3., 2. * root_two, 0.], 3.),
        ([0., 0., 0., 1.], 1.),
        ([0., 0., 0., 7.], 7.),
        ([0., 0., 0., 0.], 0.),
    ]);
    let out = solve(
        &p,
        &GeneralSettings {
            block_schur: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.status, "solved", "{out:?}");
    assert_eq!(out.kkt_backend, "block-schur");
    assert_eq!(out.equality_rows_removed, 3);
    assert_eq!(&out.s[..p.zero_rows], &[0.; 6]);
    assert_eq!(out.s.len(), p.b.len());
    assert_eq!(out.z.len(), p.b.len());
    assert_eq!(out.z[5], 0.);
    assert_eq!(out.z[3], 0.);
    assert!(out.z[0] == 0. || out.z[1] == 0.);
    assert!((out.primal_objective.unwrap() - 1.5).abs() < 1e-8);
    assert!((out.dual_objective.unwrap() - 1.5).abs() < 1e-8);
    let e = out.internal_errors.unwrap();
    assert!(e.primal_affine <= 1e-9 && e.dual_affine <= 1e-9);
}

#[test]
fn block_schur_preserves_an_inconsistent_rhs_for_the_generic_certificate() {
    use hermiferro::general::*;
    let p = gram_equalities(&[
        ([0., 1., 0., 0.], 1.),
        ([0., 0., 1., 0.], 2.),
        ([0., 3., 2., 0.], 8.),
    ]);
    let out = solve(
        &p,
        &GeneralSettings {
            block_schur: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out.kkt_backend, "qdldl");
    assert_eq!(out.equality_rows_removed, 0);
    assert_eq!(out.status, "primal_infeasible", "{out:?}");
    assert_eq!(out.solution_kind, "primal_infeasibility_certificate");
    assert_eq!(out.z.len(), p.b.len());
    let e = check_primal_infeasibility(&p, &out.z).unwrap();
    assert!(e.affine <= 1e-9 && e.cone <= 1e-9 && e.normalization <= 1e-9);
    assert!(out.diagnostics.iter().any(|d| d.contains("inconsistent")));
}

#[test]
fn block_schur_keeps_nearly_dependent_equalities_and_respects_limits() {
    use hermiferro::general::{GeneralSettings, solve};
    let next = f64::from_bits(1_f64.to_bits() + 1);
    let p = gram_equalities(&[([0., 1., 1., 0.], 2.), ([0., 1., next, 0.], 2.)]);
    let settings = GeneralSettings {
        block_schur: true,
        ..Default::default()
    };
    let out = solve(&p, &settings).unwrap();
    assert_eq!(out.kkt_backend, "qdldl");
    assert_eq!(out.equality_rows_removed, 0);
    assert_eq!(out.status, "solved", "{out:?}");
    assert!(out.diagnostics.iter().any(|d| d.contains("coefficients")));
    let out = solve(
        &p,
        &GeneralSettings {
            max_iterations: 1,
            ..settings.clone()
        },
    )
    .unwrap();
    assert_eq!(out.status, "iteration_limit", "{out:?}");
    assert_eq!(out.iterations, 1);
    let out = solve(
        &p,
        &GeneralSettings {
            seconds: 1e-12,
            ..settings
        },
    )
    .unwrap();
    assert_eq!(out.status, "time_limit", "{out:?}");
    assert_eq!(out.solution_kind, "none");
    assert_eq!(out.iterations, 0);
    assert_eq!(out.optimizer_seconds, 0.0);
}

#[test]
fn frozen_nctssos_pauli_model_converges_at_strict_5e11_tolerance() {
    use hermiferro::general::{GeneralSettings, solve};

    const TOLERANCE: f64 = 5e-11;
    let problem =
        CanonicalProblem::from_json(include_str!("fixtures/hermitian-pauli-two-sites.json"))
            .unwrap();
    let result = solve(
        &problem,
        &GeneralSettings {
            tolerance: TOLERANCE,
            block_schur: true,
            ..GeneralSettings::default()
        },
    )
    .unwrap();
    assert_eq!(result.status, "solved", "{result:?}");
    assert_eq!(result.kkt_backend, "block-schur");
    let errors = result.internal_errors.as_ref().unwrap();
    for error in [
        errors.primal_affine,
        errors.dual_affine,
        errors.relative_gap,
        errors.complementarity,
        result.primal_cone_violation.unwrap(),
        result.dual_cone_violation.unwrap(),
    ] {
        assert!(error <= TOLERANCE, "{result:?}");
    }
}

#[test]
fn dense_and_sparse_hermitian_solutions_agree_across_thread_budgets() {
    use hermiferro::general::{GeneralSettings, solve};
    // Each Hermitian block has its first off-diagonal fixed to 3 + 4i.
    // Its minimum trace is 10. Disjoint block supports give a sparse Schur graph.
    for (count, side) in [(8, 8), (64, 4)] {
        let area = side * side;
        let eq = 2 * count;
        let width = area * count;
        let mut document = trace_model();
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        let mut b = vec![0.0; eq + width];
        let mut c = vec![0.0; width];
        for i in 0..count {
            for (j, component) in [3.0, 4.0].into_iter().enumerate() {
                rows.push(2 * i + j);
                cols.push(area * i + 1 + j);
                values.push(1.0);
                b[2 * i + j] = component * std::f64::consts::SQRT_2;
            }
            for j in 1..=side {
                c[area * i + j * j - 1] = 1.0;
            }
        }
        for k in 0..width {
            rows.push(eq + k);
            cols.push(k);
            values.push(-1.0);
        }
        document["A"] = json!({"shape":[eq+width,width],"row":rows,"col":cols,"value":values});
        document["blocks"] = json!(vec![side; count]);
        document["hermitian_blocks"] = json!((0..count).collect::<Vec<_>>());
        document["b"] = json!(b);
        document["c"] = json!(c);
        document["zero_rows"] = json!(eq);
        let p = CanonicalProblem::from_json(&document.to_string()).unwrap();
        let mut results = Vec::new();
        for num_threads in [1, 4] {
            let s = solve(
                &p,
                &GeneralSettings {
                    tolerance: 1e-8,
                    num_threads,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(s.status, "solved");
            assert_eq!(s.kkt_backend, "block-schur");
            assert_eq!(
                s.schur_backend.as_deref().unwrap().starts_with("sparse-"),
                count == 64
            );
            assert!(
                (s.primal_objective.unwrap() - 10.0 * count as f64).abs() <= 1e-6 * count as f64
            );
            results.push(s.x);
        }
        for (a, b) in results[0].iter().zip(&results[1]) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
