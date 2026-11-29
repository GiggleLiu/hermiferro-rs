use hermiferro::general::{
    GeneralSettings, check_dual_infeasibility, check_primal_infeasibility, solve,
};
use hermiferro::{CanonicalProblem, SparseCoo};
use serde_json::json;

fn soc_problem(
    b: Vec<f64>,
    c: Vec<f64>,
    blocks: Vec<i64>,
    hermitian_blocks: Vec<usize>,
    soc_blocks: Vec<usize>,
    zero_rows: usize,
    entries: &[(usize, usize, f64)],
) -> CanonicalProblem {
    let p = CanonicalProblem {
        a: SparseCoo {
            shape: [b.len(), c.len()],
            row: entries.iter().map(|e| e.0).collect(),
            col: entries.iter().map(|e| e.1).collect(),
            value: entries.iter().map(|e| e.2).collect(),
        },
        b,
        c,
        blocks,
        hermitian_blocks,
        soc_blocks,
        zero_rows,
        objective_offset: 0.0,
        source_objective_sign: 1,
        original_document: serde_json::Value::Null,
    };
    p.validate().unwrap();
    p
}

#[test]
fn soc_schema_validation_rejects_overlap_duplicates_and_nonpositive_blocks() {
    let valid = json!({
        "schema_version": 1,
        "format": "nctssos-conic-v1",
        "A": {"shape": [3, 1], "row": [0], "col": [0], "value": [-1.0]},
        "b": [0.0, 3.0, 4.0],
        "c": [1.0],
        "blocks": [3],
        "soc_blocks": [0],
        "zero_rows": 0,
        "objective_offset": 0.0,
        "source_objective_sign": 1.0,
        "source": {
            "revision": "test", "case_id": "soc-schema", "family": "soc",
            "n": 1, "mode": "dense", "formulation": "primal"
        }
    });
    let p = CanonicalProblem::from_json(&valid.to_string()).unwrap();
    assert_eq!(p.soc_blocks, [0]);
    assert!(p.to_block_psd().is_err());

    for bad in [json!([0, 0]), json!([1])] {
        let mut doc = valid.clone();
        doc["soc_blocks"] = bad;
        assert!(CanonicalProblem::from_json(&doc.to_string()).is_err());
    }
    let mut overlap = valid.clone();
    overlap["hermitian_blocks"] = json!([0]);
    assert!(CanonicalProblem::from_json(&overlap.to_string()).is_err());

    let mut neg = valid.clone();
    neg["blocks"] = json!([-3]);
    assert!(CanonicalProblem::from_json(&neg.to_string()).is_err());
}

#[test]
fn pure_analytic_soc_optimum_and_dual_multiplier() {
    // min t  s.t.  (t, 3, 4) in Q^3  =>  A = [-1; 0; 0], b = [0, 3, 4], s = [t, 3, 4] in Q^3.
    // Unique optimum: t = 5, z = [1, -0.6, -0.8].
    let p = soc_problem(
        vec![0.0, 3.0, 4.0],
        vec![1.0],
        vec![3],
        vec![],
        vec![0],
        0,
        &[(0, 0, -1.0)],
    );
    let sol = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(sol.status, "solved", "{sol:?}");
    assert!((sol.x[0] - 5.0).abs() < 1e-8, "{sol:?}");
    assert!((sol.primal_objective.unwrap() - 5.0).abs() < 1e-8);
    assert!((sol.dual_objective.unwrap() - 5.0).abs() < 1e-8);
    assert!((sol.z[0] - 1.0).abs() < 1e-8);
    assert!((sol.z[1] + 0.6).abs() < 1e-8);
    assert!((sol.z[2] + 0.8).abs() < 1e-8);
    assert!(sol.primal_cone_violation.unwrap() <= 1e-9);
    assert!(sol.dual_cone_violation.unwrap() <= 1e-9);
}

#[test]
fn mixed_psd_and_soc_norm_bound_matches_analytic_optimum() {
    // Variables: x = [a, b, d] with X = [a b; b d] >= 0, a + d == 2, ||(a - d, 2b)||_2 <= 1,
    // actually simpler: X = [1 x; x 1] >= 0 and ||(x, y)||_2 <= 0.5, max x + y => x = y = 1/(2*sqrt(2)).
    // Variables: x_0 = x, x_1 = y.
    // Minimize -(x + y) s.t.
    //   [1, sqrt(2)*x, 1] in PSD(2)  =>  s_psd = [1, sqrt(2)*x, 1] => A_psd = [[0,0],[-sqrt(2),0],[0,0]], b_psd = [1,0,1]
    //   [0.5, x, y] in Q^3           =>  s_soc = [0.5, x, y]       => A_soc = [[0,0],[-1,0],[0,-1]],     b_soc = [0.5,0,0]
    let r2 = std::f64::consts::SQRT_2;
    let p = soc_problem(
        vec![1.0, 0.0, 1.0, 0.5, 0.0, 0.0],
        vec![-1.0, -1.0],
        vec![2, 3],
        vec![],
        vec![1],
        0,
        &[(1, 0, -r2), (4, 0, -1.0), (5, 1, -1.0)],
    );
    let sol = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(sol.status, "solved", "{sol:?}");
    let expected = -0.5 * r2;
    assert!(
        (sol.primal_objective.unwrap() - expected).abs() < 1e-8,
        "{sol:?}"
    );
    assert!((sol.x[0] - 0.5 / r2).abs() < 1e-7);
    assert!((sol.x[1] - 0.5 / r2).abs() < 1e-7);
}

#[test]
fn mixed_hermitian_psd_and_soc_solves_on_both_block_schur_and_qdldl() {
    // Gram-selector problem with 2x2 Hermitian PSD block (4 coords: x0..x3) and Q^3 SOC block (3 coords: x4..x6):
    //   H = [x0, (x1+i x2)/sqrt(2); (x1-i x2)/sqrt(2), x3] >= 0
    //   v = (x4, x5, x6) in Q^3
    // Equalities:
    //   x0 + x3 == 2        (tr(H) == 2)
    //   x4 == 1             (SOC radius == 1)
    //   x1 - x5 == 0        (couple Re H_01 == v_1)
    //   x2 - x6 == 0        (couple Im H_01 == v_2)
    // Minimize -x1 - 2*x2: since x1^2 + x2^2 <= x4^2 = 1 and |H_01|^2 = (x1^2+x2^2)/2 <= x0*x3 <= 1,
    // the SOC constraint is tight (x1^2 + x2^2 = 1) => min = -sqrt(5).
    let p = soc_problem(
        vec![2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0],
        vec![2, 3],
        vec![0],
        vec![1],
        4,
        &[
            (0, 0, 1.0),
            (0, 3, 1.0),
            (1, 4, 1.0),
            (2, 1, 1.0),
            (2, 5, -1.0),
            (3, 2, 1.0),
            (3, 6, -1.0),
            (4, 0, -1.0),
            (5, 1, -1.0),
            (6, 2, -1.0),
            (7, 3, -1.0),
            (8, 4, -1.0),
            (9, 5, -1.0),
            (10, 6, -1.0),
        ],
    );
    let expected = -(5.0_f64).sqrt();
    for block_schur in [false, true] {
        let sol = solve(
            &p,
            &GeneralSettings {
                block_schur,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sol.status, "solved", "block_schur={block_schur}: {sol:?}");
        assert_eq!(
            sol.kkt_backend,
            if block_schur { "block-schur" } else { "qdldl" }
        );
        assert!(
            (sol.primal_objective.unwrap() - expected).abs() < 1e-8,
            "{sol:?}"
        );
        assert!((sol.dual_objective.unwrap() - expected).abs() < 1e-8);
        assert!((sol.x[1] - 1.0 / 5.0_f64.sqrt()).abs() < 1e-7);
        assert!((sol.x[2] - 2.0 / 5.0_f64.sqrt()).abs() < 1e-7);
    }
}

#[test]
fn soc_infeasibility_certificates_pass_original_data_checks() {
    // Primal infeasible: (-1, x) in Q^2 is impossible for any x.
    let pinf = soc_problem(
        vec![-1.0, 0.0],
        vec![0.0],
        vec![2],
        vec![],
        vec![0],
        0,
        &[(1, 0, -1.0)],
    );
    let sol = solve(&pinf, &GeneralSettings::default()).unwrap();
    assert_eq!(sol.status, "primal_infeasible", "{sol:?}");
    assert_eq!(sol.solution_kind, "primal_infeasibility_certificate");
    let cert = check_primal_infeasibility(&pinf, &sol.z).unwrap();
    assert!(cert.normalization <= 1e-9 && cert.affine <= 1e-9 && cert.cone <= 1e-9);

    // Dual infeasible (unbounded below): min -t s.t. (t, 0) in Q^2.
    let dinf = soc_problem(
        vec![0.0, 0.0],
        vec![-1.0],
        vec![2],
        vec![],
        vec![0],
        0,
        &[(0, 0, -1.0)],
    );
    let sol = solve(&dinf, &GeneralSettings::default()).unwrap();
    assert_eq!(sol.status, "dual_infeasible", "{sol:?}");
    assert_eq!(sol.solution_kind, "dual_infeasibility_certificate");
    let cert = check_dual_infeasibility(&dinf, &sol.x, &sol.s).unwrap();
    assert!(cert.normalization <= 1e-9 && cert.affine <= 1e-9 && cert.cone <= 1e-9);
}

#[cfg(feature = "ffi")]
#[test]
fn binary_c_abi_v2_solves_soc_and_reports_capability() {
    use hermiferro::ffi::{
        HermiferroBinaryProblemV2, HermiferroBinaryResult, hermiferro_binary_result_free,
        hermiferro_solve_binary_v2, hermiferro_supports_soc,
    };
    use std::ffi::CStr;

    assert_eq!(hermiferro_supports_soc(), 1);
    let a_row = [0usize];
    let a_col = [0usize];
    let a_val = [-1.0_f64];
    let b = [0.0_f64, 3.0, 4.0];
    let c = [1.0_f64];
    let blocks = [3_i64];
    let soc_blocks = [0usize];
    let problem = HermiferroBinaryProblemV2 {
        nrows: 3,
        ncols: 1,
        nnz: 1,
        a_row: a_row.as_ptr(),
        a_col: a_col.as_ptr(),
        a_val: a_val.as_ptr(),
        b: b.as_ptr(),
        c: c.as_ptr(),
        blocks: blocks.as_ptr(),
        num_blocks: 1,
        hermitian_blocks: std::ptr::null(),
        num_hermitian_blocks: 0,
        soc_blocks: soc_blocks.as_ptr(),
        num_soc_blocks: 1,
        zero_rows: 0,
        objective_offset: 0.0,
        source_objective_sign: 1,
    };
    let settings = b"{}";
    let mut out = HermiferroBinaryResult {
        meta_json: std::ptr::null_mut(),
        x_ptr: std::ptr::null_mut(),
        x_len: 0,
        s_ptr: std::ptr::null_mut(),
        s_len: 0,
        z_ptr: std::ptr::null_mut(),
        z_len: 0,
    };
    unsafe {
        let rc = hermiferro_solve_binary_v2(&problem, settings.as_ptr(), settings.len(), &mut out);
        assert_eq!(rc, 0);
        let meta: serde_json::Value =
            serde_json::from_str(CStr::from_ptr(out.meta_json).to_str().unwrap()).unwrap();
        assert_eq!(meta["status"], "solved", "{meta:?}");
        assert_eq!(out.x_len, 1);
        let x = std::slice::from_raw_parts(out.x_ptr, out.x_len);
        assert!((x[0] - 5.0).abs() < 1e-8);
        hermiferro_binary_result_free(&mut out);
    }
}
