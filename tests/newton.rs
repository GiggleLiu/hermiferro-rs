use hermiferro::linalg::{Matrix, SpdFactor, matmul, transpose};
use hermiferro::schur::required_bytes;

fn matrix(rows: &[&[f64]]) -> Matrix {
    Matrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn close(actual: &Matrix, expected: &Matrix, tol: f64) {
    assert_eq!(actual.nrows(), expected.nrows());
    assert_eq!(actual.ncols(), expected.ncols());
    for i in 0..actual.nrows() {
        for j in 0..actual.ncols() {
            let diff = (actual[(i, j)] - expected[(i, j)]).abs();
            assert!(
                diff <= tol,
                "mismatch at ({i},{j}): {} vs {} (diff {diff})",
                actual[(i, j)],
                expected[(i, j)]
            );
        }
    }
}

#[test]
fn required_bytes_accounts_for_alignment_and_rejects_overflow() {
    assert_eq!(required_bytes(0).unwrap(), 0);
    assert_eq!(required_bytes(1).unwrap(), 64);
    assert_eq!(required_bytes(8).unwrap(), 512);
    assert_eq!(required_bytes(9).unwrap(), 1152);
    assert!(required_bytes(1usize << (usize::BITS / 2)).is_err());
}

#[test]
fn batched_spd_solve_matches_independent_known_solutions() {
    let a = Matrix::from_fn(5, 5, |i, j| {
        if i == j {
            5.0 + i as f64
        } else {
            0.2 / (1 + i.abs_diff(j)) as f64
        }
    });
    let expected = Matrix::from_fn(5, 3, |i, j| (i as f64 - 2.0) * (j as f64 + 0.5));
    // Build RHS by independent scalar arithmetic rather than the solve kernels.
    let rhs = Matrix::from_fn(5, 3, |i, j| {
        (0..5).map(|k| a[(i, k)] * expected[(k, j)]).sum()
    });
    let factor = SpdFactor::new(&a).unwrap();
    close(&factor.solve_matrix(&rhs).unwrap(), &expected, 2e-14);
    let inverse = factor.inverse_lower().unwrap();
    close(
        &matmul(factor.lower(), &inverse).unwrap(),
        &Matrix::identity(5, 5),
        2e-14,
    );
    close(
        &factor.solve_matrix(&Matrix::zeros(5, 0)).unwrap(),
        &Matrix::zeros(5, 0),
        0.0,
    );
    assert!(factor.solve_matrix(&Matrix::zeros(4, 1)).is_err());
    let mut bad = Matrix::zeros(5, 1);
    bad[(0, 0)] = f64::INFINITY;
    assert!(factor.solve_matrix(&bad).is_err());
}

#[test]
fn cholesky_factor_reconstructs_small_spd_and_checks_backend_identity() {
    let a = Matrix::from_fn(5, 5, |i, j| {
        if i == j {
            4.0 + i as f64
        } else {
            0.25 / (1 + i.abs_diff(j)) as f64
        }
    });
    let factor = SpdFactor::new(&a).unwrap();
    close(
        &matmul(factor.lower(), &transpose(factor.lower())).unwrap(),
        &a,
        2e-14,
    );
    for j in 0..5 {
        for i in 0..j {
            assert_eq!(factor.lower()[(i, j)], 0.0);
        }
    }
    assert!(SpdFactor::new(&Matrix::zeros(2, 2)).is_err());
    assert!(SpdFactor::new(&matrix(&[&[-1.0]])).is_err());
    assert!(SpdFactor::new(&Matrix::zeros(0, 0)).is_err());
    assert!(SpdFactor::new(&Matrix::zeros(2, 3)).is_err());
    let backend = hermiferro::linalg::cholesky_backend();
    #[cfg(not(feature = "native-lapack"))]
    assert_eq!(backend, "colmat-0.34.0");
    #[cfg(all(feature = "native-lapack", target_os = "macos"))]
    assert_eq!(backend, "accelerate-lp64-dpotrf");
    #[cfg(all(feature = "native-lapack", target_os = "linux"))]
    assert_eq!(backend, "openblas-lp64-dpotrf");
}
