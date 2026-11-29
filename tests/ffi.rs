#![cfg(feature = "ffi")]
use hermiferro::ffi::{
    MAX_INPUT_BYTES, hermiferro_abi_version, hermiferro_solve_json, hermiferro_string_free,
    solve_json,
};
use serde_json::Value;
use std::ffi::CStr;
use std::ptr;

const PROBLEM: &str = include_str!("../examples/fixtures/trace-2x2.json");

fn call(problem: &[u8], settings: &[u8]) -> Value {
    // SAFETY: both slices remain readable throughout the call. The returned
    // string is copied before returning its ownership to the same library.
    unsafe {
        let output = hermiferro_solve_json(
            problem.as_ptr(),
            problem.len(),
            settings.as_ptr(),
            settings.len(),
        );
        assert!(!output.is_null());
        let text = CStr::from_ptr(output).to_str().unwrap().to_owned();
        hermiferro_string_free(output);
        serde_json::from_str(&text).unwrap()
    }
}

#[test]
fn public_abi_solves_analytic_fixture_and_preserves_solution_schema() {
    assert_eq!(hermiferro_abi_version(), 1);
    let result = call(PROBLEM.as_bytes(), b"{}");
    assert_eq!(result["status"], "solved");
    assert!(
        (result["internal_errors"]["primal_objective"]
            .as_f64()
            .unwrap()
            - 2.)
            .abs()
            < 1e-8
    );
    assert_eq!(result["x"].as_array().unwrap().len(), 3);
    assert_eq!(result["engine"], "hermiferro-ipm");
    assert_eq!(result["kkt_backend"], "block-schur");
    assert!(result.get("error").is_none());
}

#[test]
fn bad_json_utf8_and_strict_settings_return_owned_error_json() {
    for (problem, settings) in [
        (&b"{"[..], &b"{}"[..]),
        (&b"\xff"[..], &b"{}"[..]),
        (PROBLEM.as_bytes(), &b"\xff"[..]),
        (PROBLEM.as_bytes(), &b"{\"unknown\":1}"[..]),
        (PROBLEM.as_bytes(), &b"{\"seconds\":1,\"seconds\":2}"[..]),
        (PROBLEM.as_bytes(), &b"null"[..]),
    ] {
        let result = call(problem, settings);
        assert_eq!(result["status"], "error");
        assert!(!result["error"].as_str().unwrap().is_empty());
    }
    let safe: Value = serde_json::from_str(&solve_json("{", "{}")).unwrap();
    assert_eq!(safe["status"], "error");
}

#[test]
fn null_and_oversized_lengths_are_checked_before_dereference() {
    for (pointer, length) in [
        (ptr::null(), 1),
        (ptr::null(), 0),
        (ptr::null(), MAX_INPUT_BYTES + 1),
    ] {
        // SAFETY: null inputs exercise defined guard cases; no allocation is read.
        unsafe {
            let output = hermiferro_solve_json(pointer, length, b"{}".as_ptr(), 2);
            let result: Value = serde_json::from_slice(CStr::from_ptr(output).to_bytes()).unwrap();
            assert_eq!(result["status"], "error");
            hermiferro_string_free(output);
        }
    }
    // SAFETY: null free is explicitly permitted.
    unsafe { hermiferro_string_free(ptr::null_mut()) };
}

#[test]
fn limits_keep_solver_validation_and_nonerror_termination_statuses() {
    for options in [
        r#"{"tolerance":0}"#,
        r#"{"tolerance":1}"#,
        r#"{"seconds":0}"#,
        r#"{"seconds":-1}"#,
        r#"{"max_iterations":0}"#,
        r#"{"block_schur_bytes":0}"#,
        r#"{"block_schur_bytes":1}"#,
    ] {
        assert_eq!(
            call(PROBLEM.as_bytes(), options.as_bytes())["status"],
            "error"
        );
    }
    assert_eq!(
        call(PROBLEM.as_bytes(), br#"{"max_iterations":1}"#)["status"],
        "iteration_limit"
    );
    assert_eq!(
        call(PROBLEM.as_bytes(), br#"{"seconds":1e-300}"#)["status"],
        "time_limit"
    );
}

#[test]
fn repeated_allocate_read_and_free() {
    for _ in 0..32 {
        assert_eq!(call(b"{}", b"{}")["status"], "error");
    }
    for _ in 0..3 {
        assert_eq!(call(PROBLEM.as_bytes(), b"{}")["status"], "solved");
    }
}

#[test]
fn explicit_general_engine_uses_same_owned_abi() {
    let result = call(PROBLEM.as_bytes(), br#"{"engine":"ipm"}"#);
    assert_eq!(result["engine"], "hermiferro-ipm");
    assert_eq!(result["status"], "solved");
    assert_eq!(result["solution_kind"], "point");
    assert!(
        (result["internal_errors"]["dual_objective"]
            .as_f64()
            .unwrap()
            - 2.)
            .abs()
            < 1e-8
    );
    assert_eq!(
        call(
            PROBLEM.as_bytes(),
            br#"{"engine":"ipm","block_schur":false,"block_schur_bytes":512}"#
        )["status"],
        "error"
    );
}

#[test]
fn projection_capability_matches_json_dispatch() {
    assert_eq!(
        hermiferro::ffi::hermiferro_supports_projection(),
        u32::from(cfg!(feature = "experimental-projection"))
    );
    let result = call(
        PROBLEM.as_bytes(),
        br#"{"engine":"projection","max_iterations":2048}"#,
    );
    assert_eq!(result["status"], "error");
    let error = result["error"].as_str().unwrap();
    if cfg!(feature = "experimental-projection") {
        assert!(error.contains("projection requires Hermitian Gram blocks"));
        for (settings, option) in [
            (
                br#"{"engine":"projection","chordal_decomposition":true}"#.as_slice(),
                "chordal_decomposition",
            ),
            (
                br#"{"engine":"projection","block_schur":true}"#.as_slice(),
                "block_schur",
            ),
            (
                br#"{"engine":"projection","block_schur_bytes":512}"#.as_slice(),
                "block_schur_bytes",
            ),
        ] {
            let result = call(PROBLEM.as_bytes(), settings);
            assert_eq!(result["status"], "error");
            assert!(result["error"].as_str().unwrap().contains(option));
        }
    } else {
        assert!(error.contains("rebuild with feature experimental-projection"));
    }
}

#[test]
fn binary_c_abi_matches_json_and_guards_null_or_bad_inputs() {
    use hermiferro::ffi::{
        HermiferroBinaryProblem, HermiferroBinaryResult, hermiferro_binary_result_free,
        hermiferro_solve_binary, hermiferro_supports_binary_abi,
    };

    assert_eq!(hermiferro_supports_binary_abi(), 1);
    let parsed = hermiferro::CanonicalProblem::from_json_without_document(PROBLEM).unwrap();
    let settings = br#"{}"#;
    let json_ref = call(PROBLEM.as_bytes(), settings);

    let bin_problem = HermiferroBinaryProblem {
        nrows: parsed.a.shape[0],
        ncols: parsed.a.shape[1],
        nnz: parsed.a.row.len(),
        a_row: parsed.a.row.as_ptr(),
        a_col: parsed.a.col.as_ptr(),
        a_val: parsed.a.value.as_ptr(),
        b: parsed.b.as_ptr(),
        c: parsed.c.as_ptr(),
        blocks: parsed.blocks.as_ptr(),
        num_blocks: parsed.blocks.len(),
        hermitian_blocks: std::ptr::null(),
        num_hermitian_blocks: 0,
        zero_rows: parsed.zero_rows,
        objective_offset: parsed.objective_offset,
        source_objective_sign: parsed.source_objective_sign,
    };
    let mut out = HermiferroBinaryResult {
        meta_json: std::ptr::null_mut(),
        x_ptr: std::ptr::null_mut(),
        x_len: 0,
        s_ptr: std::ptr::null_mut(),
        s_len: 0,
        z_ptr: std::ptr::null_mut(),
        z_len: 0,
    };
    assert_eq!(
        unsafe {
            hermiferro_solve_binary(&bin_problem, settings.as_ptr(), settings.len(), &mut out)
        },
        0
    );
    assert!(!out.meta_json.is_null());
    let meta: Value = serde_json::from_str(
        unsafe { std::ffi::CStr::from_ptr(out.meta_json) }
            .to_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(meta["status"], "solved");
    assert_eq!(meta["status"], json_ref["status"]);
    let x = unsafe { std::slice::from_raw_parts(out.x_ptr, out.x_len) };
    let z = unsafe { std::slice::from_raw_parts(out.z_ptr, out.z_len) };
    let ref_x: Vec<f64> = json_ref["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let ref_z: Vec<f64> = json_ref["z"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    assert_eq!(x.len(), ref_x.len());
    assert_eq!(z.len(), ref_z.len());
    for (&a, &b) in x.iter().zip(&ref_x) {
        assert!((a - b).abs() < 1e-12);
    }
    for (&a, &b) in z.iter().zip(&ref_z) {
        assert!((a - b).abs() < 1e-12);
    }
    unsafe { hermiferro_binary_result_free(&mut out) };
    assert!(out.meta_json.is_null());
    assert!(out.x_ptr.is_null());
    // Freeing null is a no-op.
    unsafe { hermiferro_binary_result_free(std::ptr::null_mut()) };

    // Null output pointer returns -1.
    assert_eq!(
        unsafe {
            hermiferro_solve_binary(
                &bin_problem,
                settings.as_ptr(),
                settings.len(),
                std::ptr::null_mut(),
            )
        },
        -1
    );

    // Null problem pointer returns clean error JSON.
    assert_eq!(
        unsafe {
            hermiferro_solve_binary(
                std::ptr::null(),
                settings.as_ptr(),
                settings.len(),
                &mut out,
            )
        },
        0
    );
    let err: Value = serde_json::from_str(
        unsafe { std::ffi::CStr::from_ptr(out.meta_json) }
            .to_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(err["status"], "error");
    assert!(err["error"].as_str().unwrap().contains("null"));
    unsafe { hermiferro_binary_result_free(&mut out) };
}
