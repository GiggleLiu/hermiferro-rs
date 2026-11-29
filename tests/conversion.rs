use hermiferro::{CanonicalProblem, SparseCoo};
use serde_json::{Value, json};

fn fixture() -> Value {
    let scales = [
        1.,
        std::f64::consts::SQRT_2,
        1.,
        std::f64::consts::SQRT_2,
        std::f64::consts::SQRT_2,
        1.,
        1.,
        std::f64::consts::SQRT_2,
        1.,
    ];
    let mut row = vec![0, 0, 0, 1, 1, 1];
    let mut col = vec![0, 1, 7, 2, 4, 8];
    let mut value = vec![-2., 3., -4., 5., -2., 0.5];
    for (i, scale) in scales.iter().enumerate() {
        row.push(2 + i);
        col.push(i);
        value.push(-scale);
    }
    json!({"schema_version":1,"format":"nctssos-conic-v1",
        "A":{"shape":[11,9],"row":row,"col":col,"value":value},
        "b":[-1.5,19.5,0,0,0,0,0,0,0,0,0],
        "c":[-1,2,-3,4,-5,6,-7,8,-9],"blocks":[3,2],"zero_rows":2,
        "objective_offset":1.25,"source_objective_sign":-1,
        "source":{"revision":"analytic","case_id":"mixed","family":"test","n":3,
            "mode":"test","formulation":"sos","extra":{"preserve":true}},
        "certificate":{"kind":"external-only","untouched":[1,2,3]}})
}

fn parse(value: &Value) -> CanonicalProblem {
    CanonicalProblem::from_json(&value.to_string()).unwrap()
}

fn multiply(a: &SparseCoo, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.; a.shape[0]];
    for ((&i, &j), &v) in a.row.iter().zip(&a.col).zip(&a.value) {
        y[i] += v * x[j];
    }
    y
}

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 2e-14 * (1. + a.abs() + b.abs()),
        "{a} != {b}"
    );
}

#[test]
fn analytic_mixed_blocks_preserve_equalities_objective_and_raw_variables() {
    let p = parse(&fixture());
    let f = p.to_block_psd().unwrap();
    assert_eq!(f.blocks, vec![3, 2]);
    assert_eq!(f.b_matrix.shape, [2, 9]);
    assert_eq!(f.objective_offset, 1.25);
    assert_eq!(f.source_objective_sign, -1);
    assert_eq!(
        f.scales,
        vec![
            1.,
            std::f64::consts::SQRT_2,
            1.,
            std::f64::consts::SQRT_2,
            std::f64::consts::SQRT_2,
            1.,
            1.,
            std::f64::consts::SQRT_2,
            1.
        ]
    );
    let x = [2., -0.5, 3., 0.25, -0.75, 4., 5., -1., 6.];
    let s: Vec<_> = x.iter().zip(&f.scales).map(|(&x, &d)| x * d).collect();
    let ax = multiply(&p.a, &x);
    let bs = multiply(&f.b_matrix, &s);
    for i in 0..2 {
        near(ax[i], p.b[i]);
        near(bs[i], p.b[i]);
    }
    for i in 0..9 {
        near(ax[i + 2] + s[i], 0.);
    }
    let original = p.c.iter().zip(x).map(|(&c, x)| c * x).sum::<f64>() + p.objective_offset;
    let converted = f.c.iter().zip(&s).map(|(&c, &s)| c * s).sum::<f64>() + f.objective_offset;
    near(original, converted);
    near(-original, f64::from(f.source_objective_sign) * converted);
    for (&a, &b) in f.recover_x(&s).unwrap().iter().zip(&x) {
        near(a, b);
    }
    // Equivalence holds away from the feasible affine subspace, too.
    let x2 = [-2., 1., 3., -4., 0., 7., -1., 0.5, 9.];
    let s2: Vec<_> = x2.iter().zip(&f.scales).map(|(&x, &d)| x * d).collect();
    let original_rows = multiply(&p.a, &x2);
    let transformed_rows = multiply(&f.b_matrix, &s2);
    for i in 0..2 {
        near(original_rows[i], transformed_rows[i]);
    }
}

#[test]
fn preserves_complete_external_metadata_and_numerical_export_is_separate() {
    let input = fixture();
    let p = parse(&input);
    assert_eq!(p.original_document, input);
    let exported = serde_json::to_value(p.to_block_psd().unwrap()).unwrap();
    assert!(exported.get("B").is_some());
    assert!(exported.get("certificate").is_none());
    assert!(exported.get("source").is_none());
}

#[test]
fn invalid_json_schema_types_and_dimensions_are_rejected() {
    let cases = [
        ("schema_version", json!(2)),
        ("schema_version", json!(true)),
        ("schema_version", json!(1.0)),
        ("format", json!("sdpa")),
        ("zero_rows", json!(-1)),
        ("zero_rows", json!(true)),
        ("blocks", json!([0])),
        ("blocks", json!([3, 3])),
        ("blocks", json!([i64::MAX])),
        ("blocks", json!([i64::MIN, i64::MIN])),
        ("zero_rows", json!(usize::MAX)),
        ("b", json!([])),
        ("c", json!([1])),
        ("objective_offset", json!(true)),
        ("source_objective_sign", json!(0)),
        ("source_objective_sign", json!(true)),
        ("source", json!({})),
        ("source", json!([])),
    ];
    for (key, value) in cases {
        let mut input = fixture();
        input[key] = value;
        assert!(
            CanonicalProblem::from_json(&input.to_string()).is_err(),
            "accepted {key}: {input}"
        );
    }
    let mut input = fixture();
    input.as_object_mut().unwrap().remove("objective_offset");
    assert!(CanonicalProblem::from_json(&input.to_string()).is_err());
    assert!(CanonicalProblem::from_json("not JSON").is_err());
    let duplicate = fixture().to_string().replacen(
        "\"schema_version\":1",
        "\"schema_version\":1,\"schema_version\":1",
        1,
    );
    assert!(CanonicalProblem::from_json(&duplicate).is_err());
}

#[test]
fn sparse_lengths_bounds_and_duplicate_coordinates_are_rejected() {
    for (key, value) in [
        ("shape", json!([11])),
        ("shape", json!([11, 9, 1])),
        ("shape", json!([11, 0])),
        ("shape", json!([0, 9])),
        ("row", json!([-1])),
        ("row", json!([true])),
        ("col", json!([0.0])),
    ] {
        let mut input = fixture();
        input["A"][key] = value;
        assert!(CanonicalProblem::from_json(&input.to_string()).is_err());
    }
    let mut p = parse(&fixture());
    p.a.row.pop();
    assert!(p.validate().is_err());
    let mut p = parse(&fixture());
    p.a.row[0] = 11;
    assert!(p.validate().is_err());
    let mut p = parse(&fixture());
    p.a.col[0] = 9;
    assert!(p.validate().is_err());
    let mut p = parse(&fixture());
    p.a.row.push(0);
    p.a.col.push(0);
    p.a.value.push(0.);
    assert!(p.validate().is_err());
}

#[test]
fn nonfinite_input_and_public_vectors_are_rejected() {
    for token in ["NaN", "Infinity", "1e400"] {
        let input = fixture().to_string().replacen(
            "\"objective_offset\":1.25",
            &format!("\"objective_offset\":{token}"),
            1,
        );
        assert!(CanonicalProblem::from_json(&input).is_err());
    }
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p = parse(&fixture());
        p.a.value[0] = invalid;
        assert!(p.validate().is_err());
        let mut p = parse(&fixture());
        p.b[0] = invalid;
        assert!(p.validate().is_err());
        let mut p = parse(&fixture());
        p.c[0] = invalid;
        assert!(p.to_block_psd().is_err());
        let mut p = parse(&fixture());
        p.objective_offset = invalid;
        assert!(p.validate().is_err());
    }
}

#[test]
fn transform_rejects_general_cones_and_every_unsupported_selector_change() {
    let mut input = fixture();
    input["blocks"] = json!([-9]);
    assert!(parse(&input).to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.b[2] = 1.;
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.value[6] = 1.;
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.value[7] = -1.;
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.value[7] = -std::f64::consts::SQRT_2 + 1e-14;
    assert!(p.to_block_psd().is_err()); // no tolerance-based approximation
    let mut p = parse(&fixture());
    p.a.value[7] = 0.;
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.col.swap(6, 7);
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.row.pop();
    p.a.col.pop();
    p.a.value.pop();
    assert!(p.to_block_psd().is_err());
    let mut p = parse(&fixture());
    p.a.shape[1] += 1;
    p.c.push(0.);
    assert!(p.to_block_psd().is_err());
}

#[test]
fn recovery_validates_lengths_finiteness_and_form() {
    let f = parse(&fixture()).to_block_psd().unwrap();
    assert!(f.recover_x(&[0.; 8]).is_err());
    assert!(f.recover_x(&[0.; 10]).is_err());
    let mut s = [0.; 9];
    s[0] = f64::NAN;
    assert!(f.recover_x(&s).is_err());
    let mut bad = f.clone();
    bad.scales[1] = 0.;
    assert!(bad.recover_x(&[0.; 9]).is_err());
    let mut bad = f.clone();
    bad.scales.pop();
    assert!(bad.recover_x(&[0.; 9]).is_err());
    let mut bad = f.clone();
    bad.source_objective_sign = 0;
    assert!(bad.validate().is_err());
    let mut bad = f.clone();
    bad.b_matrix.shape = [3, 9];
    assert!(bad.validate().is_err());
    let mut bad = f.clone();
    bad.b[0] = f64::INFINITY;
    assert!(bad.validate().is_err());
    let mut bad = f.clone();
    bad.c[0] = f64::INFINITY;
    assert!(bad.validate().is_err());
    let mut bad = f;
    bad.blocks = vec![usize::MAX];
    assert!(bad.validate().is_err());
}

#[test]
fn zero_equality_rows_and_psd_scalar_block_work() {
    let mut input = fixture();
    input["A"] = json!({"shape":[1,1],"row":[0],"col":[0],"value":[-1.]});
    input["b"] = json!([0]);
    input["c"] = json!([-2]);
    input["blocks"] = json!([1]);
    input["zero_rows"] = json!(0);
    input["source_objective_sign"] = json!(1.0);
    let f = parse(&input).to_block_psd().unwrap();
    assert_eq!(f.b_matrix.shape, [0, 1]);
    assert_eq!(f.c, vec![-2.]);
    assert_eq!(f.recover_x(&[3.]).unwrap(), vec![3.]);
}

#[test]
fn coo_order_is_irrelevant_but_coordinates_are_strict() {
    let mut p = parse(&fixture());
    p.a.row.reverse();
    p.a.col.reverse();
    p.a.value.reverse();
    let form = p.to_block_psd().unwrap();
    assert_eq!(form.b_matrix.value.len(), 6);
    form.validate().unwrap();

    // Unsorted duplicate coordinates must still be rejected.
    let mut dup = parse(&fixture());
    dup.a.row.reverse();
    dup.a.col.reverse();
    dup.a.value.reverse();
    dup.a.row.push(dup.a.row[0]);
    dup.a.col.push(dup.a.col[0]);
    dup.a.value.push(1.0);
    assert!(dup.validate().is_err());

    // Without-document parser matches all numerical fields and omits DOM retention.
    let raw = fixture().to_string();
    let with_doc = CanonicalProblem::from_json(&raw).unwrap();
    let without_doc = CanonicalProblem::from_json_without_document(&raw).unwrap();
    assert_eq!(without_doc.a, with_doc.a);
    assert_eq!(without_doc.b, with_doc.b);
    assert_eq!(without_doc.c, with_doc.c);
    assert_eq!(without_doc.blocks, with_doc.blocks);
    assert_eq!(without_doc.hermitian_blocks, with_doc.hermitian_blocks);
    assert_eq!(without_doc.zero_rows, with_doc.zero_rows);
    assert_eq!(without_doc.objective_offset, with_doc.objective_offset);
    assert_eq!(
        without_doc.source_objective_sign,
        with_doc.source_objective_sign
    );
    assert_eq!(without_doc.original_document, Value::Null);
}

#[test]
fn cli_inspects_multiple_paths_exports_and_fails_cleanly() {
    use std::process::Command;
    let name = format!(
        "hermiferro-test-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, fixture().to_string()).unwrap();
    let binary = env!("CARGO_BIN_EXE_hermiferro");
    let result = Command::new(binary)
        .arg("inspect")
        .arg(&path)
        .arg(&path)
        .output()
        .unwrap();
    assert!(result.status.success());
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 2);
    for line in stdout.lines() {
        let summary: Value = serde_json::from_str(line).unwrap();
        assert_eq!(summary["equality_nnz"], 6);
    }
    let result = Command::new(binary)
        .arg("export")
        .arg(&path)
        .output()
        .unwrap();
    assert!(result.status.success());
    let export: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(export["B"]["shape"], json!([2, 9]));
    assert_eq!(export["scales"].as_array().unwrap().len(), 9);
    for args in [vec![], vec!["inspect"], vec!["export"], vec!["solve"]] {
        let result = Command::new(binary).args(args).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
    let result = Command::new(binary)
        .arg("inspect")
        .arg(&path)
        .arg(path.with_extension("missing"))
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(result.stdout.is_empty());
    let result = Command::new(binary)
        .arg("export")
        .arg(&path)
        .arg(&path)
        .output()
        .unwrap();
    assert!(!result.status.success());
    std::fs::remove_file(path).unwrap();
}
