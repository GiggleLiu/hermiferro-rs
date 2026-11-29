//! Persistent benchmark worker for the native IPM engine.
use hermiferro::general::{GeneralSettings, GeneralSolution};
use hermiferro::{CanonicalProblem, SparseCoo};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f64::consts::SQRT_2;
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Real,
    Complex,
    Realified,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Dense {
    re: Vec<f64>,
    im: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    row: usize,
    col: usize,
    re: f64,
    im: f64,
}

#[derive(Deserialize)]
struct Input {
    #[serde(rename = "name")]
    _name: String,
    blocks: Vec<usize>,
    c: Vec<Dense>,
    a: Vec<Vec<Vec<Entry>>>,
    b: Vec<f64>,
    // The benchmark exporter may also provide x0 and y0. They are ignored.
}

#[derive(Deserialize)]
struct Request {
    mode: Mode,
    input: Input,
}

#[derive(Serialize)]
struct Residuals {
    primal: f64,
    dual: f64,
    gap: f64,
    complementarity: f64,
}

#[derive(Default, Serialize)]
struct Vectors {
    x: Vec<Dense>,
    z: Vec<Dense>,
    y: Vec<f64>,
}

#[derive(Serialize)]
struct Solution {
    status: String,
    solution_kind: String,
    iterations: usize,
    seconds: f64,
    primal_objective: Option<f64>,
    dual_objective: Option<f64>,
    residuals: Option<Residuals>,
    blas_backend: String,
    schur_backend: Option<String>,
    kkt_backend: String,
    #[serde(flatten)]
    vectors: Vectors,
}

#[derive(Serialize)]
struct Response {
    api_seconds: Option<f64>,
    solution: Option<Solution>,
    error: Option<String>,
}

struct BlockLayout {
    order: usize,
    offset: usize,
    width: usize,
    complex: bool,
}

impl BlockLayout {
    fn real_coordinate(&self, row: usize, col: usize) -> usize {
        if self.complex {
            col * col + 2 * row
        } else {
            col * (col + 1) / 2 + row
        }
    }

    fn append_objective(&self, dense: Dense, values: &mut Vec<f64>) -> Result<(), String> {
        let n = self.order;
        if dense.re.len() != n * n || dense.im.len() != n * n {
            return Err("dense objective shape does not match block order".into());
        }
        if dense.re.iter().chain(&dense.im).any(|v| !v.is_finite()) {
            return Err("nonfinite objective matrix entry".into());
        }
        if !self.complex && dense.im.iter().any(|&v| v != 0.0) {
            return Err("real inputs require zero imaginary objective entries".into());
        }
        for col in 0..n {
            for row in 0..=col {
                let (upper, lower) = (row + n * col, col + n * row);
                let (re, im) = (dense.re[upper], dense.im[upper]);
                if re != dense.re[lower] || im != -dense.im[lower] {
                    return Err("objective matrix is not Hermitian".into());
                }
                if row == col {
                    values.push(re);
                } else {
                    values.push(SQRT_2 * re);
                    if self.complex {
                        values.push(SQRT_2 * im);
                    }
                }
            }
        }
        Ok(())
    }

    fn append_equality(
        &self,
        constraint: usize,
        entries: Vec<Entry>,
        a: &mut SparseCoo,
    ) -> Result<(), String> {
        let mut locations = HashSet::with_capacity(entries.len());
        for Entry { row, col, re, im } in entries {
            if row > col || col >= self.order || !locations.insert((row, col)) {
                return Err("invalid or duplicate upper-triangle constraint entry".into());
            }
            if !re.is_finite() || !im.is_finite() {
                return Err("nonfinite constraint matrix entry".into());
            }
            if im != 0.0 && (row == col || !self.complex) {
                return Err("imaginary constraint entry in a real coordinate".into());
            }
            let column = self.offset + self.real_coordinate(row, col);
            let scale = if row == col { 1.0 } else { SQRT_2 };
            if re != 0.0 {
                a.row.push(constraint);
                a.col.push(column);
                a.value.push(scale * re);
            }
            if im != 0.0 {
                a.row.push(constraint);
                a.col.push(column + 1);
                a.value.push(scale * im);
            }
        }
        Ok(())
    }

    fn unpack(&self, coordinates: &[f64]) -> Dense {
        let n = self.order;
        let coordinates = &coordinates[self.offset..self.offset + self.width];
        let mut dense = Dense {
            re: vec![0.0; n * n],
            im: vec![0.0; n * n],
        };
        for col in 0..n {
            let diag = self.real_coordinate(col, col);
            dense.re[col + n * col] = coordinates[diag];
            for row in 0..col {
                let (upper, lower) = (row + n * col, col + n * row);
                let k = self.real_coordinate(row, col);
                dense.re[upper] = coordinates[k] / SQRT_2;
                dense.re[lower] = dense.re[upper];
                if self.complex {
                    dense.im[upper] = coordinates[k + 1] / SQRT_2;
                    dense.im[lower] = -dense.im[upper];
                }
            }
        }
        dense
    }
}

fn canonical(input: Input, complex: bool) -> Result<(CanonicalProblem, Vec<BlockLayout>), String> {
    let Input {
        blocks,
        c,
        a,
        mut b,
        ..
    } = input;
    let zero_rows = b.len();
    if blocks.is_empty() || c.len() != blocks.len() || a.len() != zero_rows {
        return Err("invalid number of objective blocks or equality right-hand sides".into());
    }
    let mut canonical_blocks = Vec::with_capacity(blocks.len());
    let mut layouts = Vec::with_capacity(blocks.len());
    let mut objective = Vec::new();
    for (order, dense) in blocks.into_iter().zip(c) {
        if order == 0 || order.checked_mul(order).is_none() {
            return Err("invalid block order".into());
        }
        let offset = objective.len();
        let mut layout = BlockLayout {
            order,
            offset,
            width: 0,
            complex,
        };
        layout.append_objective(dense, &mut objective)?;
        layout.width = objective.len() - offset;
        layouts.push(layout);
        canonical_blocks.push(i64::try_from(order).map_err(|_| "block order exceeds i64")?);
    }
    let variables = objective.len();
    let rows = zero_rows
        .checked_add(variables)
        .ok_or("canonical row count overflow")?;
    let mut coo = SparseCoo {
        shape: [rows, variables],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for (row, blocks) in a.into_iter().enumerate() {
        if blocks.len() != layouts.len() {
            return Err("constraint block count does not match block orders".into());
        }
        for (layout, entries) in layouts.iter().zip(blocks) {
            layout.append_equality(row, entries, &mut coo)?;
        }
    }
    for col in 0..variables {
        coo.row.push(zero_rows + col);
        coo.col.push(col);
        coo.value.push(-1.0);
    }
    b.resize(rows, 0.0);
    let problem = CanonicalProblem {
        a: coo,
        b,
        c: objective,
        blocks: canonical_blocks,
        hermitian_blocks: if complex {
            (0..layouts.len()).collect()
        } else {
            Vec::new()
        },
        soc_blocks: Vec::new(),
        zero_rows,
        objective_offset: 0.0,
        source_objective_sign: 1,
        original_document: serde_json::Value::Null,
    };
    problem.validate().map_err(|error| error.to_string())?;
    Ok((problem, layouts))
}

fn recover_vectors(
    problem: &CanonicalProblem,
    layouts: &[BlockLayout],
    solution_kind: &str,
    s: &[f64],
    z: &[f64],
) -> Result<Vectors, String> {
    if solution_kind == "none" {
        return Ok(Vectors::default());
    }
    let primal_required = matches!(solution_kind, "point" | "dual_infeasibility_certificate");
    let dual_required = matches!(solution_kind, "point" | "primal_infeasibility_certificate");
    let valid =
        |v: &[f64], required: bool| v.len() == problem.b.len() || (!required && v.is_empty());
    if !valid(s, primal_required) || !valid(z, dual_required) {
        return Err("solver returned vector dimensions that differ from the problem".into());
    }
    let equality = problem.zero_rows;
    let blocks = |v: &[f64]| {
        if v.is_empty() {
            Vec::new()
        } else {
            layouts
                .iter()
                .map(|block| block.unpack(&v[equality..]))
                .collect()
        }
    };
    // c + A_eq^T z_eq - z_cone = 0 in canonical coordinates, whereas the benchmark
    // represents the matrix dual slack as C - A_eq^*(y).
    Ok(Vectors {
        x: blocks(s),
        z: blocks(z),
        y: z.get(..equality)
            .unwrap_or_default()
            .iter()
            .map(|v| -v)
            .collect(),
    })
}

type Solve = fn(&CanonicalProblem, &GeneralSettings) -> hermiferro::Result<GeneralSolution>;

fn run(request: Request, settings: &GeneralSettings, solve: Solve) -> Result<Solution, String> {
    let complex = match request.mode {
        Mode::Real => false,
        Mode::Complex => true,
        Mode::Realified => {
            return Err("the native IPM worker accepts real or native complex mode".into());
        }
    };
    let (problem, layouts) = canonical(request.input, complex)?;
    let result = solve(&problem, settings).map_err(|error| error.to_string())?;
    restore_solution(&problem, &layouts, result)
}

fn restore_solution(
    problem: &CanonicalProblem,
    layouts: &[BlockLayout],
    result: GeneralSolution,
) -> Result<Solution, String> {
    let vectors = recover_vectors(
        problem,
        layouts,
        &result.solution_kind,
        &result.s,
        &result.z,
    )?;
    Ok(Solution {
        status: result.status,
        solution_kind: result.solution_kind,
        iterations: result.iterations,
        seconds: result.seconds,
        primal_objective: result.primal_objective,
        dual_objective: result.dual_objective,
        residuals: result.internal_errors.map(|errors| Residuals {
            primal: errors.primal_affine,
            dual: errors.dual_affine,
            gap: errors.relative_gap,
            complementarity: errors.complementarity,
        }),
        blas_backend: result.blas_backend,
        schur_backend: result.schur_backend,
        kkt_backend: result.kkt_backend,
        vectors,
    })
}

fn handle(line: &str, settings: &GeneralSettings, solve: Solve) -> Response {
    let request: Request = match serde_json::from_str(line) {
        Ok(request) => request,
        Err(error) => {
            return Response {
                api_seconds: None,
                solution: None,
                error: Some(error.to_string()),
            };
        }
    };
    let started = Instant::now();
    let result = run(request, settings, solve);
    let api_seconds = Some(started.elapsed().as_secs_f64());
    match result {
        Ok(solution) => Response {
            api_seconds,
            solution: Some(solution),
            error: None,
        },
        Err(error) => Response {
            api_seconds,
            solution: None,
            error: Some(error),
        },
    }
}

pub(super) fn serve(
    solve: Solve,
    max_iterations: usize,
    supports_schur: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let block_schur = match (args.next(), args.next()) {
        (None, None) => supports_schur,
        (Some(arg), None) if supports_schur && arg == "--direct" => false,
        _ if supports_schur => return Err("usage: ipm_worker [--direct]".into()),
        _ => return Err("usage: projection_worker".into()),
    };
    let settings = GeneralSettings {
        tolerance: 1e-10,
        max_iterations,
        seconds: 120.0,
        block_schur,
        ..GeneralSettings::default()
    };
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let response = handle(&line?, &settings, solve);
        serde_json::to_writer(&mut output, &response)?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> Input {
        serde_json::from_str(
            r#"{
            "name": "two by two",
            "blocks": [2],
            "c": [{"re": [4.0, 2.0, 2.0, 5.0], "im": [0.0, -1.0, 1.0, 0.0]}],
            "a": [[[ {"row": 0, "col": 1, "re": -2.0, "im": 3.0} ]]],
            "b": [1.0],
            "x0": "unused",
            "y0": null
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn native_complex_round_trip_preserves_trace_scaling_and_multiplier_sign() {
        let (problem, layouts) = canonical(input(), true).unwrap();
        assert_eq!(problem.hermitian_blocks, [0]);
        assert_eq!(problem.a.shape, [5, 4]);
        assert_eq!(problem.b, [1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(problem.c, [4.0, 2.0 * SQRT_2, SQRT_2, 5.0]);
        assert_eq!(problem.a.row, [0, 0, 1, 2, 3, 4]);
        assert_eq!(problem.a.col, [1, 2, 0, 1, 2, 3]);
        assert_eq!(
            problem.a.value,
            [-2.0 * SQRT_2, 3.0 * SQRT_2, -1.0, -1.0, -1.0, -1.0]
        );
        let vectors = recover_vectors(
            &problem,
            &layouts,
            "point",
            &[0.0, 4.0, 2.0 * SQRT_2, SQRT_2, 5.0],
            &[-3.0, 2.0, -SQRT_2, 2.0 * SQRT_2, 7.0],
        )
        .unwrap();
        assert_eq!(vectors.y, [3.0]);
        assert_eq!(vectors.x[0].re, [4.0, 2.0, 2.0, 5.0]);
        assert_eq!(vectors.x[0].im, [0.0, -1.0, 1.0, 0.0]);
        assert_eq!(vectors.z[0].re, [2.0, -1.0, -1.0, 7.0]);
        assert_eq!(vectors.z[0].im, [0.0, -2.0, 2.0, 0.0]);
    }

    #[test]
    fn real_inputs_use_triangle_coordinates_and_reject_imaginary_values() {
        assert!(canonical(input(), false).is_err());
        let mut real = input();
        real.c[0].im.fill(0.0);
        assert!(canonical(real, false).is_err());
        let mut real = input();
        real.c[0].im.fill(0.0);
        real.a[0][0][0].im = 0.0;
        let (problem, layouts) = canonical(real, false).unwrap();
        assert!(problem.hermitian_blocks.is_empty());
        assert_eq!(problem.a.shape, [4, 3]);
        assert_eq!(problem.c, [4.0, 2.0 * SQRT_2, 5.0]);
        let vectors = recover_vectors(
            &problem,
            &layouts,
            "point",
            &[0.0, 4.0, 2.0 * SQRT_2, 5.0],
            &[0.0; 4],
        )
        .unwrap();
        assert_eq!(vectors.x[0].re, [4.0, 2.0, 2.0, 5.0]);
        assert_eq!(vectors.x[0].im, [0.0; 4]);
    }

    #[test]
    fn invalid_shapes_and_duplicate_upper_entries_are_rejected() {
        let mut duplicate = input();
        duplicate.a[0][0].push(Entry {
            row: 0,
            col: 1,
            re: 0.0,
            im: 0.0,
        });
        assert!(canonical(duplicate, true).is_err());
        let mut wrong_shape = input();
        wrong_shape.c[0].re.pop();
        assert!(canonical(wrong_shape, true).is_err());
        let mut nonhermitian = input();
        nonhermitian.c[0].im[1] = 1.0;
        assert!(canonical(nonhermitian, true).is_err());
    }

    fn solver_result(
        status: &str,
        solution_kind: &str,
        s: Vec<f64>,
        z: Vec<f64>,
    ) -> GeneralSolution {
        GeneralSolution {
            engine: "hermiferro-ipm".into(),
            upstream_status: status.into(),
            optimizer_seconds: 0.005,
            requested_tolerance: 1e-10,
            optimizer_tolerance: 1e-11,
            equality_rows_removed: 0,
            blas_backend: "colmat-0.34.0".into(),
            status: status.into(),
            solution_kind: solution_kind.into(),
            x: Vec::new(),
            s,
            z,
            iterations: 5,
            seconds: 0.01,
            primal_objective: None,
            dual_objective: None,
            internal_errors: None,
            certificate_residuals: None,
            primal_cone_violation: None,
            dual_cone_violation: None,
            kkt_backend: "block-schur".into(),
            schur_backend: Some("test-factor+test-solve".into()),
            diagnostics: Vec::new(),
        }
    }

    #[test]
    fn response_preserves_certificates_and_termination_without_vectors() {
        let (problem, layouts) = canonical(input(), true).unwrap();
        let primal = solver_result(
            "primal_infeasible",
            "primal_infeasibility_certificate",
            Vec::new(),
            vec![-1.0, 2.0, 0.0, SQRT_2, 2.0],
        );
        let primal = restore_solution(&problem, &layouts, primal).unwrap();
        assert_eq!(primal.status, "primal_infeasible");
        assert_eq!(primal.solution_kind, "primal_infeasibility_certificate");
        assert_eq!(primal.blas_backend, "colmat-0.34.0");
        assert_eq!(
            primal.schur_backend.as_deref(),
            Some("test-factor+test-solve")
        );
        assert!(primal.vectors.x.is_empty());
        assert_eq!(primal.vectors.y, [1.0]);
        assert_eq!(primal.vectors.z[0].im, [0.0, -1.0, 1.0, 0.0]);

        let dual = solver_result(
            "dual_infeasible",
            "dual_infeasibility_certificate",
            vec![0.0, 3.0, SQRT_2, 0.0, 2.0],
            Vec::new(),
        );
        let dual = restore_solution(&problem, &layouts, dual).unwrap();
        assert_eq!(dual.status, "dual_infeasible");
        assert_eq!(dual.solution_kind, "dual_infeasibility_certificate");
        assert_eq!(dual.vectors.x[0].re, [3.0, 1.0, 1.0, 2.0]);
        assert!(dual.vectors.y.is_empty());
        assert!(dual.vectors.z.is_empty());

        let limit = solver_result("time_limit", "none", Vec::new(), Vec::new());
        let limit = restore_solution(&problem, &layouts, limit).unwrap();
        assert_eq!(limit.status, "time_limit");
        assert_eq!(limit.solution_kind, "none");
        assert!(limit.vectors.x.is_empty());
        assert!(limit.vectors.y.is_empty());
        assert!(limit.vectors.z.is_empty());

        let missing_point = solver_result("solved", "point", Vec::new(), vec![0.0; 5]);
        assert!(restore_solution(&problem, &layouts, missing_point).is_err());
    }

    #[test]
    fn response_hides_rejected_certificate_vectors() {
        let (problem, layouts) = canonical(input(), true).unwrap();
        let rejected = solver_result(
            "certificate_check_failed",
            "none",
            Vec::new(),
            vec![-1.0, 0.0, 0.0, 10.0, 0.0],
        );
        let solution = restore_solution(&problem, &layouts, rejected).unwrap();
        let response = serde_json::to_value(solution).unwrap();
        assert_eq!(response["status"], "certificate_check_failed");
        assert_eq!(response["solution_kind"], "none");
        for key in ["x", "y", "z"] {
            assert_eq!(response[key], serde_json::json!([]));
        }
    }
}
