use hermiferro::general::{
    CertificateResiduals, GeneralSettings, GeneralSolution, check_dual_infeasibility,
    check_primal_infeasibility, solve,
};
use hermiferro::{CanonicalProblem, SparseCoo};
use std::f64::consts::SQRT_2;

const TOLERANCE: f64 = 1e-8;

// Upper packs of Φ(H) = [[Re H, -Im H], [Im H, Re H]], with both packs
// scaled by sqrt(2) on off-diagonal coordinates.
const LIFT: [Option<(usize, f64)>; 10] = [
    Some((0, 1.0)),
    Some((1, 1.0)),
    Some((3, 1.0)),
    None,
    Some((2, 1.0)),
    Some((0, 1.0)),
    Some((2, -1.0)),
    None,
    Some((1, 1.0)),
    Some((3, 1.0)),
];

fn native_model(
    zero_rows: usize,
    b: Vec<f64>,
    c: Vec<f64>,
    entries: &[(usize, usize, f64)],
) -> CanonicalProblem {
    let problem = CanonicalProblem {
        a: SparseCoo {
            shape: [b.len(), c.len()],
            row: entries.iter().map(|entry| entry.0).collect(),
            col: entries.iter().map(|entry| entry.1).collect(),
            value: entries.iter().map(|entry| entry.2).collect(),
        },
        b,
        c,
        blocks: vec![2],
        hermitian_blocks: vec![0],
        soc_blocks: Vec::new(),
        zero_rows,
        objective_offset: 0.0,
        source_objective_sign: 1,
        original_document: serde_json::Value::Null,
    };
    problem.validate().unwrap();
    problem
}

fn realify(native: &CanonicalProblem) -> CanonicalProblem {
    let equality = native.zero_rows;
    let mut b = native.b[..equality].to_vec();
    b.extend(LIFT.map(|entry| entry.map_or(0.0, |(k, scale)| scale * native.b[equality + k])));
    let mut a = SparseCoo {
        shape: [b.len(), native.c.len()],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    let mut push = |row, col, value| {
        a.row.push(row);
        a.col.push(col);
        a.value.push(value);
    };
    for ((&row, &col), &value) in native.a.row.iter().zip(&native.a.col).zip(&native.a.value) {
        if row < equality {
            push(row, col, value);
        } else {
            for (new, entry) in LIFT.iter().enumerate() {
                if let Some((old, scale)) = entry
                    && *old == row - equality
                {
                    push(equality + new, col, scale * value);
                }
            }
        }
    }
    let real = CanonicalProblem {
        a,
        b,
        blocks: vec![4],
        hermitian_blocks: Vec::new(),
        ..native.clone()
    };
    real.validate().unwrap();
    real
}

fn adjoint(equality: usize, real: &[f64]) -> Vec<f64> {
    assert_eq!(real.len(), equality + LIFT.len());
    let mut native = real[..equality].to_vec();
    native.resize(equality + 4, 0.0);
    for (value, entry) in real[equality..].iter().zip(LIFT) {
        if let Some((k, scale)) = entry {
            native[equality + k] += scale * value;
        }
    }
    native
}

fn primal_slack(equality: usize, real: &[f64]) -> Vec<f64> {
    // L* L = 2 I on the cone coordinates. The equality rows are copied once.
    let mut native = adjoint(equality, real);
    for value in &mut native[equality..] {
        *value *= 0.5;
    }
    native
}

fn solve_pair(problem: &CanonicalProblem, status: &str, kind: &str) -> [GeneralSolution; 2] {
    let settings = GeneralSettings::default();
    let real = realify(problem);
    [problem, &real].map(|model| {
        let result = solve(model, &settings).unwrap();
        assert_eq!(result.status, status, "{result:?}");
        assert_eq!(result.solution_kind, kind, "{result:?}");
        result
    })
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOLERANCE,
        "{actual} != {expected}"
    );
}

fn assert_certificate(certificate: CertificateResiduals) {
    for residual in [
        certificate.normalization,
        certificate.affine,
        certificate.cone,
    ] {
        assert!(residual <= TOLERANCE, "{certificate:?}");
    }
}

fn assert_hermitian_psd(packed: &[f64]) {
    let [a, u, v, d] = packed else {
        panic!("expected a Hermitian order-two pack")
    };
    let minimum = 0.5 * (a + d - (a - d).hypot(SQRT_2 * u.hypot(*v)));
    assert!(minimum >= -TOLERANCE, "minimum eigenvalue {minimum}");
}

fn assert_original_point(problem: &CanonicalProblem, x: &[f64], s: &[f64], z: &[f64]) {
    assert_eq!(x.len(), problem.c.len());
    assert_eq!(s.len(), problem.b.len());
    assert_eq!(z.len(), problem.b.len());
    let mut primal: Vec<_> = s.iter().zip(&problem.b).map(|(s, b)| s - b).collect();
    let mut dual = problem.c.clone();
    for ((&row, &col), &value) in problem
        .a
        .row
        .iter()
        .zip(&problem.a.col)
        .zip(&problem.a.value)
    {
        primal[row] += value * x[col];
        dual[col] += value * z[row];
    }
    for error in primal.into_iter().chain(dual) {
        close(error, 0.0);
    }
    assert_hermitian_psd(&s[problem.zero_rows..]);
    assert_hermitian_psd(&z[problem.zero_rows..]);
}

#[test]
fn native_and_doubled_real_imaginary_coupling_have_the_same_optimum() {
    // Minimize t with diag [t,t] and upper entry 3+4i. The imaginary
    // coordinate is a decision variable fixed by one equality.
    let problem = native_model(
        1,
        vec![4.0 * SQRT_2, 0.0, 3.0 * SQRT_2, 0.0, 0.0],
        vec![1.0, 0.0],
        &[(0, 1, 1.0), (1, 0, -1.0), (3, 1, -1.0), (4, 0, -1.0)],
    );
    let [native, real] = solve_pair(&problem, "solved", "point");
    for solution in [&native, &real] {
        close(solution.primal_objective.unwrap(), 5.0);
        close(solution.dual_objective.unwrap(), 5.0);
        close(solution.x[0], 5.0);
        close(solution.x[1], 4.0 * SQRT_2);
    }
    for (&a, &b) in native.x.iter().zip(&real.x) {
        close(a, b);
    }
    assert_original_point(&problem, &native.x, &native.s, &native.z);
    let s = primal_slack(problem.zero_rows, &real.s);
    let z = adjoint(problem.zero_rows, &real.z);
    assert_original_point(&problem, &real.x, &s, &z);
}

#[test]
fn native_and_doubled_real_farkas_certificates_pass_original_checks() {
    // A Hermitian PSD matrix cannot have its first diagonal fixed at -1.
    let problem = native_model(
        1,
        vec![-1.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0; 4],
        &[
            (0, 0, 1.0),
            (1, 0, -1.0),
            (2, 1, -1.0),
            (3, 2, -1.0),
            (4, 3, -1.0),
        ],
    );
    let [native, real] = solve_pair(
        &problem,
        "primal_infeasible",
        "primal_infeasibility_certificate",
    );
    assert_certificate(check_primal_infeasibility(&problem, &native.z).unwrap());
    let mut z = adjoint(problem.zero_rows, &real.z);
    assert_certificate(check_primal_infeasibility(&problem, &z).unwrap());
    // Multipliers use the adjoint directly. The inverse for lifted primal
    // slacks would halve these coordinates and violate stationarity.
    for value in &mut z[problem.zero_rows..] {
        *value *= 0.5;
    }
    assert!(check_primal_infeasibility(&problem, &z).unwrap().affine > 0.25);
}

#[test]
fn native_and_doubled_real_recession_certificates_pass_original_checks() {
    // Minimize minus the trace of x H, with H positive definite and complex.
    let problem = native_model(
        0,
        vec![0.0; 4],
        vec![-2.0],
        &[
            (0, 0, -1.0),
            (1, 0, -0.3 * SQRT_2),
            (2, 0, -0.6 * SQRT_2),
            (3, 0, -1.0),
        ],
    );
    let [native, real] = solve_pair(
        &problem,
        "dual_infeasible",
        "dual_infeasibility_certificate",
    );
    assert_certificate(check_dual_infeasibility(&problem, &native.x, &native.s).unwrap());
    let s = primal_slack(problem.zero_rows, &real.s);
    assert_certificate(check_dual_infeasibility(&problem, &real.x, &s).unwrap());
}
