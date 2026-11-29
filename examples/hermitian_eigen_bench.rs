//! Compare serial Complex64 eigensolvers on identical column-major inputs.
use colmat::{MatRef, Par, Side};
use num_complex::Complex64 as C64;
use std::{f64::consts::TAU, hint::black_box, time::Instant};

// Use the same destructive LAPACK call and workspace as the solver, including
// its input copy. The benchmark also measures the internal values-only path.
#[rustfmt::skip]
#[path = "../src/ipm/cones/native_eigen.rs"]
mod native_eigen;

fn fixture(n: usize) -> (Vec<C64>, Vec<f64>) {
    let mut spectrum: Vec<f64> = (0..n)
        .map(|k| ((17 * k % n) as f64 - (n / 2) as f64) / n as f64)
        .collect();
    spectrum[0] = -1e-10;
    spectrum[1] = 0.;
    spectrum[2] = 1e-10;
    // A = F diag(spectrum) F^H for the unitary discrete Fourier matrix F.
    let mut matrix = vec![C64::default(); n * n];
    for j in 0..n {
        for i in j..n {
            let value: C64 = spectrum
                .iter()
                .enumerate()
                .map(|(k, &lambda)| {
                    let theta = TAU * (((i - j) * k % n) as f64) / n as f64;
                    C64::from_polar(1., theta) * (lambda / n as f64)
                })
                .sum();
            matrix[i + j * n] = value;
            matrix[j + i * n] = value.conj();
        }
    }
    spectrum.sort_by(f64::total_cmp);
    (matrix, spectrum)
}

fn eigenvalue_error(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn residuals(n: usize, a: &[C64], values: &[f64], vectors: &[C64]) -> (f64, f64) {
    let norm_a_sq: f64 = a.iter().map(C64::norm_sqr).sum();
    let mut residual_sq = 0.;
    let mut orthogonal_sq = 0.;
    for j in 0..n {
        for i in 0..n {
            let av: C64 = (0..n).map(|k| a[i + k * n] * vectors[k + j * n]).sum();
            let v_h_v: C64 = (0..n)
                .map(|k| vectors[k + i * n].conj() * vectors[k + j * n])
                .sum();
            residual_sq += (av - values[j] * vectors[i + j * n]).norm_sqr();
            orthogonal_sq += (v_h_v - C64::new(f64::from(i == j), 0.)).norm_sqr();
        }
    }
    ((residual_sq / norm_a_sq).sqrt(), orthogonal_sq.sqrt())
}

fn sample(mut f: impl FnMut(), repetitions: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repetitions {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / repetitions as f64
}

fn main() {
    println!("order,mode,round,first,faer_us,native_us");
    for n in [49, 137] {
        let (matrix, expected) = fixture(n);
        for vectors in [false, true] {
            let label = if vectors { "eigh" } else { "eigvalsh" };
            let mut workspace = native_eigen::NativeHermitianEigenWorkspace::default();
            let a = MatRef::from_column_major_slice(&matrix, n, n);
            let error = if vectors {
                let dec = a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
                let (reference_values, reference_vectors) =
                    workspace.eigenvectors(n, &matrix).unwrap();
                let w: Vec<f64> = dec.S().column_vector().iter().map(|z| z.re).collect();
                let mut v = vec![C64::default(); n * n];
                let u = dec.U();
                for j in 0..n {
                    for i in 0..n {
                        v[i + j * n] = u[(i, j)];
                    }
                }
                let ours = residuals(n, &matrix, &w, &v);
                let reference = residuals(n, &matrix, reference_values, reference_vectors);
                assert!(
                    [ours.0, ours.1, reference.0, reference.1]
                        .iter()
                        .all(|e| *e < 1e-11)
                );
                eprintln!("{n} {label} residual,orthogonality: faer={ours:?} native={reference:?}");
                eigenvalue_error(&w, &expected).max(eigenvalue_error(reference_values, &expected))
            } else {
                let w: Vec<f64> = a
                    .self_adjoint_eigenvalues(Side::Lower, Par::Seq)
                    .unwrap()
                    .into_iter()
                    .collect();
                let reference = workspace.values(n, &matrix).unwrap();
                eigenvalue_error(&w, &expected).max(eigenvalue_error(reference, &expected))
            };
            eprintln!("{n} {label} max absolute eigenvalue error across both: {error:e}");
            assert!(error < 1e-12);
            let mut faer_bench = || {
                let a = MatRef::from_column_major_slice(black_box(matrix.as_slice()), n, n);
                if vectors {
                    black_box(a.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap());
                } else {
                    black_box(a.self_adjoint_eigenvalues(Side::Lower, Par::Seq).unwrap());
                }
            };
            let mut native = || {
                if vectors {
                    black_box(
                        workspace
                            .eigenvectors(n, black_box(matrix.as_slice()))
                            .unwrap(),
                    );
                } else {
                    black_box(workspace.values(n, black_box(matrix.as_slice())).unwrap());
                }
            };
            for _ in 0..30 {
                faer_bench();
                native();
            }
            let repetitions = if n == 49 { 400 } else { 100 };
            for round in 0..8 {
                let (t, a, first) = if round % 2 == 0 {
                    (
                        sample(&mut faer_bench, repetitions),
                        sample(&mut native, repetitions),
                        "faer",
                    )
                } else {
                    let a = sample(&mut native, repetitions);
                    (sample(&mut faer_bench, repetitions), a, "native")
                };
                println!("{n},{label},{round},{first},{t:.3},{a:.3}");
            }
        }
    }
}
