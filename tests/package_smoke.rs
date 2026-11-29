use hermiferro::CanonicalProblem;
use hermiferro::general::{GeneralSettings, solve};
use std::process::Command;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/examples/fixtures/trace-2x2.json"
);
fn cli(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_hermiferro"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn public_api_solves_packaged_analytic_fixture_in_original_coordinates() {
    let p =
        CanonicalProblem::from_json(include_str!("../examples/fixtures/trace-2x2.json")).unwrap();
    let s = solve(&p, &GeneralSettings::default()).unwrap();
    assert_eq!(s.status, "solved");
    let errors = s.internal_errors.as_ref().expect("residuals");
    assert!((errors.primal_objective - 2.).abs() < 1e-8);
    assert!((errors.dual_objective - 2.).abs() < 1e-8);
    assert!((s.x[1] - 1.).abs() < 1e-8);
    let mut primal = s.s.clone();
    let mut stationarity = p.c.clone();
    for ((&r, &c), &a) in p.a.row.iter().zip(&p.a.col).zip(&p.a.value) {
        primal[r] += a * s.x[c];
        stationarity[c] += a * s.z[r];
    }
    assert!(primal.iter().zip(&p.b).all(|(a, b)| (a - b).abs() < 1e-9));
    assert!(stationarity.iter().all(|v| v.abs() < 1e-9));
    assert!(CanonicalProblem::from_json("{}").is_err());
    assert!(
        solve(
            &p,
            &GeneralSettings {
                tolerance: 0.,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn cli_help_version_and_subcommand_help_are_successful() {
    for args in [
        &["--help"][..],
        &["-h"],
        &["solve", "--help"],
        &["inspect", "-h"],
        &["export", "--help"],
    ] {
        let out = cli(args);
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("--block-schur-mib"));
        assert!(text.contains("iteration_limit/time_limit"));
    }
    for flag in ["--version", "-V"] {
        let out = cli(&[flag]);
        assert!(out.status.success());
        assert_eq!(
            String::from_utf8(out.stdout).unwrap().trim(),
            concat!("hermiferro ", env!("CARGO_PKG_VERSION"))
        );
    }
}

#[test]
fn cli_fixture_results_limits_and_errors_preserve_exit_semantics() {
    for command in ["inspect", "export", "solve"] {
        let out = cli(&[command, FIXTURE]);
        assert!(out.status.success());
        let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        if command == "solve" {
            assert_eq!(result["status"], "solved");
            assert_eq!(result["engine"], "hermiferro-ipm");
            assert_eq!(result["kkt_backend"], "block-schur");
        }
    }
    let out = cli(&["solve", FIXTURE, "--max-iterations", "1"]);
    assert!(out.status.success());
    let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(result["status"], "iteration_limit");
    for args in [
        &[][..],
        &["unknown"],
        &["solve"],
        &["solve", FIXTURE, "--bogus", "1"],
        &["solve", FIXTURE, "--engine", "specialized"],
        &["--version", "extra"],
    ] {
        let out = cli(args);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
}

#[test]
fn cli_ipm_engine_respects_block_schur_flags() {
    let output = cli(&[
        "solve",
        FIXTURE,
        "--engine",
        "ipm",
        "--block-schur",
        "false",
    ]);
    assert!(output.status.success());
    let result: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["engine"], "hermiferro-ipm");
    assert_eq!(result["kkt_backend"], "qdldl");
    assert_eq!(result["status"], "solved");
    assert_eq!(
        cli(&[
            "solve",
            FIXTURE,
            "--engine",
            "ipm",
            "--block-schur",
            "false",
            "--block-schur-mib",
            "512"
        ])
        .status
        .code(),
        Some(1)
    );
}

#[test]
fn cli_projection_rejects_unsupported_models_or_reports_missing_feature() {
    let output = cli(&["solve", FIXTURE, "--engine", "projection"]);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    if cfg!(feature = "experimental-projection") {
        assert!(error.contains("projection requires Hermitian Gram blocks"));
    } else {
        assert!(error.contains("rebuild with feature experimental-projection"));
    }
}
