//! Experimental Douglas–Rachford solver for Hermitian Gram SDPs. The affine
//! projection reuses the fixed Gram system for the equality rows.
//! The PSD projection operates on the Hermitian blocks in Frobenius coordinates.
mod affine;
mod anderson;
mod kernel;
mod row_basis;

use crate::general::{EqualityReduction, GeneralSettings, GeneralSolution, check_point};
use crate::hermitian_kkt::Layout;
use crate::ipm::ConeSpec::{HermitianPsd, Zero};
use crate::linalg::dot;
use crate::{CanonicalProblem, Error, Result, finite};
use affine::Affine;
use anderson::Anderson;
use kernel::HermitianProjection;
use std::time::Instant;

/// Solve a Hermitian Gram SDP from zero, returning a point only after checking
/// the original affine equations, both cones, the gap and complementarity.
/// This experimental method does not produce infeasibility certificates.
pub fn solve(p: &CanonicalProblem, settings: &GeneralSettings) -> Result<GeneralSolution> {
    let start = Instant::now();
    p.validate()?;
    let n = p.c.len();
    if p.hermitian_blocks.len() != p.blocks.len()
        || settings.chordal_decomposition
        || p.b[p.zero_rows..].iter().any(|&v| v != 0.)
    {
        return Err(Error::new(
            "projection requires Hermitian Gram blocks with zero cone offsets",
        ));
    }
    let tolerance = settings.tolerance;
    let target = 0.1 * tolerance;
    if !(0.0 < tolerance
        && tolerance < 1.0
        && target > 0.0
        && settings.seconds.is_finite()
        && settings.seconds > 0.0
        && settings.max_iterations > 0)
    {
        return Err(Error::new("invalid projection solver settings"));
    }
    let reduction = EqualityReduction::new(p);
    let eq = reduction.zero_rows;
    let rhs = &reduction.b[..eq];
    let mut cones = Vec::new();
    if eq > 0 {
        cones.push(Zero(eq));
    }
    cones.extend(p.blocks.iter().map(|&k| HermitianPsd(k as usize)));
    let (layout, columns) = Layout::for_projection(&reduction.a, &cones)?;
    let mut projector = Affine::new(&layout, rhs)?;
    let cost: Vec<_> = columns
        .iter()
        .zip(&layout.d)
        .map(|(&raw, d)| p.c[raw] / d)
        .collect();
    finite(&cost, "scaled projection objective")?;
    let equality_rows_removed = p.zero_rows - projector.rank();
    let primal_norm = projector.primal_norm();
    let cost_norm = cost.iter().fold(0.0_f64, |len, &c| len.hypot(c));
    let ratio = primal_norm / cost_norm;
    let step = if ratio > 0.0 && ratio.is_finite() {
        ratio
    } else {
        1.0
    };
    let mut blocks = Vec::new();
    let mut offset = 0;
    for &k in &p.blocks {
        let side = k as usize;
        let end = offset + side * side;
        blocks.push((offset..end, HermitianProjection::new(side)?));
        offset = end;
    }

    let mut iterate = vec![0.; n];
    let mut affine = vec![0.; n];
    let mut reflected = vec![0.; n];
    let mut primal = vec![0.; n];
    let mut residual = vec![0.; n];
    let mut adjoint = vec![0.; n];
    let mut multipliers = vec![0.; eq];
    let mut anderson = Anderson::new(n);
    // R = primal - affine. The cone projection makes step*S+R PSD, where
    // S = cost + Fᵀ multipliers / step. F*primal - b = F*R up to rounding.
    let scale = 1. + cost.iter().map(|v| v.abs()).fold(0., f64::max);
    let empty_solution = |status: &str, iterations| GeneralSolution {
        engine: "hermitian-projection".into(),
        upstream_status: status.into(),
        optimizer_seconds: 0.,
        requested_tolerance: tolerance,
        optimizer_tolerance: target,
        equality_rows_removed,
        blas_backend: if !cfg!(feature = "native-lapack") {
            "colmat-0.34.0-eigh"
        } else if cfg!(target_os = "macos") {
            "accelerate-lp64-zheevd"
        } else {
            "openblas-lp64-zheevd"
        }
        .into(),
        status: status.into(),
        solution_kind: "none".into(),
        x: vec![],
        s: vec![],
        z: vec![],
        iterations,
        seconds: 0.,
        primal_objective: None,
        dual_objective: None,
        internal_errors: None,
        certificate_residuals: None,
        primal_cone_violation: None,
        dual_cone_violation: None,
        kkt_backend: "anderson-douglas-rachford".into(),
        schur_backend: None,
        diagnostics: vec![],
    };
    let mut iterations = 0;
    let mut limit = "iteration_limit";
    for iteration in 1..=settings.max_iterations {
        if start.elapsed().as_secs_f64() >= settings.seconds {
            limit = "time_limit";
            break;
        }
        iterations = iteration;
        for ((q, u), c) in affine.iter_mut().zip(&iterate).zip(&cost) {
            *q = u - step * c;
        }
        projector.project(&layout, &mut affine, &mut multipliers, &mut adjoint)?;
        for k in 0..n {
            reflected[k] = 2. * affine[k] - iterate[k];
        }
        for (range, block) in &mut blocks {
            block.project(&reflected[range.clone()], &mut primal[range.clone()])?;
        }
        // Projection onto the free factor of the product cone is the identity.
        primal[offset..].copy_from_slice(&reflected[offset..]);
        for k in 0..n {
            residual[k] = primal[k] - affine[k];
        }
        if dot(&residual, &residual).sqrt() <= target * step * scale {
            projector.recover_multipliers(&mut multipliers, &adjoint);
            let pobj = dot(&cost, &primal);
            let dobj = -dot(rhs, &multipliers) / step;
            if (pobj - dobj).abs() <= target * (1. + pobj.abs() + dobj.abs()) {
                let mut out = empty_solution("solved", iteration);
                out.x.resize(n, 0.);
                for (k, &raw) in columns.iter().enumerate() {
                    out.x[raw] = primal[k] / layout.d[k];
                }
                out.s.resize(p.zero_rows, 0.);
                out.s.extend_from_slice(&primal[..offset]);
                out.z.extend(multipliers.iter().map(|w| w / step));
                out.z.extend(
                    cost[..offset]
                        .iter()
                        .zip(&adjoint)
                        .map(|(c, v)| c + v / step),
                );
                out.z = reduction.restore(p, &out.z, false)?;
                out.optimizer_seconds = start.elapsed().as_secs_f64();
                let checked = check_point(p, out, true, start)?;
                if start.elapsed().as_secs_f64() >= settings.seconds {
                    limit = "time_limit";
                    break;
                }
                if checked.status == "solved" {
                    return Ok(checked);
                }
            }
        }
        anderson.apply(&iterate, &residual, &mut reflected);
        std::mem::swap(&mut iterate, &mut reflected);
    }
    if start.elapsed().as_secs_f64() >= settings.seconds {
        limit = "time_limit";
    }
    let mut out = empty_solution(limit, iterations);
    out.seconds = start.elapsed().as_secs_f64();
    out.optimizer_seconds = out.seconds;
    Ok(out)
}
