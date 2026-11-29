//! Direct quasidefinite `LDL^T` KKT solver for linear-objective symmetric-cone SDPs.
//!
//! Assembles the upper-triangular KKT matrix
//! `K = [0, A^T; A, -H_s]`
//! with explicit diagonal zeros on the primal block so static quasidefinite
//! regularization can be applied before refactoring and restored before
//! iterative refinement.
use colmat::linalg::solvers::{Lblt, SolveCore};
use colmat::{Conj, Mat, MatMut, Par, Side};

use super::cones::{CompositeCone, ConeBlock};
use super::csc::CscMatrix;
use super::qdldl::QdldlFactorization;
use super::solver::{IpmSettings, KktSolver, LinearSolverInfo};

const DENSE_LBLT_FALLBACK_MAX_DIM: usize = 512;

pub(crate) struct DirectLdlKktSolver {
    m: usize,
    n: usize,
    x: Vec<f64>,
    b: Vec<f64>,
    work1: Vec<f64>,
    work2: Vec<f64>,
    hs_map: Vec<usize>,
    diag_full: Vec<usize>,
    dsigns: Vec<i8>,
    hs_blocks: Vec<f64>,
    kkt: CscMatrix,
    qdldl: QdldlFactorization,
    dense_lblt: Option<Lblt<f64>>,
    affine_slack_recovery: bool,
}

impl DirectLdlKktSolver {
    pub(crate) fn new(
        a: &CscMatrix,
        cones: &CompositeCone,
        settings: &IpmSettings,
    ) -> Result<Self, String> {
        let (m, n) = (a.m, a.n);
        let dim = n + m;
        let (kkt, hs_map, diag_full) = assemble_linear_kkt_triu(a, cones);

        let mut dsigns = vec![1_i8; dim];
        dsigns[n..dim].fill(-1_i8);

        let qdldl = QdldlFactorization::new_symbolic(
            &kkt,
            &dsigns,
            settings.dynamic_regularization_enable,
            settings.dynamic_regularization_eps,
            settings.dynamic_regularization_delta,
        )
        .map_err(|e| format!("failed to initialize QDLDL KKT factorization: {e}"))?;

        let hs_len = hs_map.len();
        Ok(Self {
            m,
            n,
            x: vec![0.0; dim],
            b: vec![0.0; dim],
            work1: vec![0.0; dim],
            work2: vec![0.0; dim],
            hs_map,
            diag_full,
            dsigns,
            hs_blocks: vec![0.0; hs_len],
            kkt,
            qdldl,
            dense_lblt: None,
            affine_slack_recovery: false,
        })
    }

    fn build_dense_lblt(&self) -> Lblt<f64> {
        let dim = self.n + self.m;
        let mut dense = Mat::<f64>::zeros(dim, dim);
        for col in 0..dim {
            let start = self.kkt.colptr[col];
            let end = self.kkt.colptr[col + 1];
            for idx in start..end {
                let row = self.kkt.rowval[idx];
                let val = self.kkt.nzval[idx];
                dense[(row, col)] = val;
                dense[(col, row)] = val;
            }
        }
        dense.as_ref().lblt(Side::Lower, Par::Seq)
    }

    fn regularize_and_refactor(&mut self, settings: &IpmSettings) -> bool {
        self.dense_lblt = None;
        if settings.static_regularization_enable {
            let mut max_diag = 0.0_f64;
            for (dst, &idx) in self.work1.iter_mut().zip(&self.diag_full) {
                let v = self.kkt.nzval[idx];
                *dst = v;
                max_diag = max_diag.max(v.abs());
            }
            let eps = settings.static_regularization_constant
                + settings.static_regularization_proportional * max_diag;
            for ((dst, &orig), &sign) in self.work2.iter_mut().zip(&self.work1).zip(&self.dsigns) {
                *dst = if sign > 0 { orig + eps } else { orig - eps };
            }
            for (&idx, &val) in self.diag_full.iter().zip(&self.work2) {
                self.kkt.nzval[idx] = val;
            }
            self.qdldl.update_values(&self.diag_full, &self.work2);
        }

        let ok = self.qdldl.refactor().is_ok();

        if settings.static_regularization_enable {
            // Restore unregularized diagonal in `self.kkt` for exact iterative-refinement residuals.
            for (&idx, &val) in self.diag_full.iter().zip(&self.work1) {
                self.kkt.nzval[idx] = val;
            }
        }

        let dim = self.n + self.m;
        if (!ok || self.qdldl.regularize_count() > 0) && dim <= DENSE_LBLT_FALLBACK_MAX_DIM {
            self.dense_lblt = Some(self.build_dense_lblt());
            return true;
        }
        ok
    }

    fn iterative_refinement(&mut self, settings: &IpmSettings) -> bool {
        let norm_b = inf_norm(&self.b);
        let mut norm_e = residual_norm(&mut self.work1, &self.b, &self.kkt, &self.x);
        if !norm_e.is_finite() {
            return false;
        }
        let tol =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * norm_b;
        for _ in 0..settings.iterative_refinement_max_iter {
            if norm_e <= tol {
                break;
            }
            let last_norm = norm_e;
            self.work2.copy_from_slice(&self.work1);
            solve_factor(&mut self.qdldl, self.dense_lblt.as_ref(), &mut self.work2);
            for (cand, &xi) in self.work2.iter_mut().zip(&self.x) {
                *cand += xi;
            }
            norm_e = residual_norm(&mut self.work1, &self.b, &self.kkt, &self.work2);
            if !norm_e.is_finite() {
                return false;
            }
            let ratio = last_norm / norm_e;
            if ratio < settings.iterative_refinement_stop_ratio {
                if ratio > 1.0 {
                    std::mem::swap(&mut self.x, &mut self.work2);
                }
                break;
            }
            std::mem::swap(&mut self.x, &mut self.work2);
        }
        self.x.iter().all(|v| v.is_finite())
    }
}

impl KktSolver for DirectLdlKktSolver {
    fn update(&mut self, cones: &CompositeCone, settings: &IpmSettings) -> bool {
        cones.get_hs(&mut self.hs_blocks);
        for v in &mut self.hs_blocks {
            *v = -*v;
        }
        for (&idx, &val) in self.hs_map.iter().zip(&self.hs_blocks) {
            self.kkt.nzval[idx] = val;
        }
        self.qdldl.update_values(&self.hs_map, &self.hs_blocks);
        self.regularize_and_refactor(settings)
    }

    fn set_rhs(&mut self, rhs_x: &[f64], rhs_z: &[f64]) {
        self.b[..self.n].copy_from_slice(rhs_x);
        self.b[self.n..self.n + self.m].copy_from_slice(rhs_z);
    }

    fn solve(
        &mut self,
        lhs_x: Option<&mut [f64]>,
        lhs_z: Option<&mut [f64]>,
        settings: &IpmSettings,
    ) -> bool {
        self.x.copy_from_slice(&self.b);
        solve_factor(&mut self.qdldl, self.dense_lblt.as_ref(), &mut self.x);

        let ok = if settings.iterative_refinement_enable {
            self.iterative_refinement(settings)
        } else {
            self.x.iter().all(|v| v.is_finite())
        };
        if ok {
            if let Some(dst) = lhs_x {
                dst.copy_from_slice(&self.x[..self.n]);
            }
            if let Some(dst) = lhs_z {
                dst.copy_from_slice(&self.x[self.n..self.n + self.m]);
            }
        }
        ok
    }

    fn linear_solver_info(&self) -> LinearSolverInfo {
        LinearSolverInfo {
            name: "qdldl",
            nnz_l: self.qdldl.nnz_l(),
        }
    }

    fn use_affine_slack_recovery(&self) -> bool {
        self.affine_slack_recovery
    }
}

fn solve_factor(qdldl: &mut QdldlFactorization, dense_lblt: Option<&Lblt<f64>>, rhs: &mut [f64]) {
    if let Some(lblt) = dense_lblt {
        let dim = rhs.len();
        lblt.solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(rhs, dim, 1),
            Par::Seq,
        );
    } else {
        qdldl.solve(rhs);
    }
}

/// Assemble upper-triangular CSC `K = [0, A^T; A, -H_s]` with sorted rows per column
/// and diagonal entries at the end of every column.
fn assemble_linear_kkt_triu(
    a: &CscMatrix,
    cones: &CompositeCone,
) -> (CscMatrix, Vec<usize>, Vec<usize>) {
    let (m, n) = (a.m, a.n);
    let dim = n + m;

    let mut col_counts = vec![0usize; dim];
    // Columns 0..n hold one structural diagonal zero for static regularization.
    col_counts[..n].fill(1);

    // Top-right A^T: column n + r gets one entry per nonzero in row r of A.
    for &r in &a.rowval {
        col_counts[n + r] += 1;
    }

    // Bottom-right -H_s upper triangle.
    let mut hs_nnz = 0usize;
    for (cone, rng) in cones.iter().zip(&cones.ranges) {
        let block_dim = cone.numel();
        hs_nnz += cone.hs_entries();
        if cone.hs_is_diagonal() {
            for k in 0..block_dim {
                col_counts[n + rng.start + k] += 1;
            }
        } else {
            for k in 0..block_dim {
                col_counts[n + rng.start + k] += k + 1;
            }
        }
    }

    let total_nnz: usize = col_counts.iter().sum();
    let mut kkt = CscMatrix::spalloc(dim, dim, total_nnz);
    let mut acc = 0usize;
    for (colptr, &cnt) in kkt.colptr[..dim].iter_mut().zip(&col_counts) {
        *colptr = acc;
        acc += cnt;
    }
    kkt.colptr[dim] = acc;

    let mut cursor = kkt.colptr[..dim].to_vec();

    // Fill diagonal zeros of top-left 0 block.
    for (j, cur) in cursor[..n].iter_mut().enumerate() {
        let pos = *cur;
        kkt.rowval[pos] = j;
        kkt.nzval[pos] = 0.0;
        *cur = pos + 1;
    }

    // Fill A^T in increasing column-of-A order, so row indices within each K column are sorted.
    for j in 0..n {
        for idx in a.colptr[j]..a.colptr[j + 1] {
            let r = a.rowval[idx];
            let kcol = n + r;
            let pos = cursor[kcol];
            kkt.rowval[pos] = j;
            kkt.nzval[pos] = a.nzval[idx];
            cursor[kcol] = pos + 1;
        }
    }

    // Fill -H_s upper triangle in the exact packed order expected by `CompositeCone::get_hs`.
    let mut hs_map = Vec::with_capacity(hs_nnz);
    for (cone, rng) in cones.iter().zip(&cones.ranges) {
        let block_dim = cone.numel();
        let row0 = n + rng.start;
        if cone.hs_is_diagonal() {
            let init_val = match cone {
                ConeBlock::Zero(_) => 0.0,
                ConeBlock::Nonnegative(_) => -1.0,
                _ => unreachable!(),
            };
            for k in 0..block_dim {
                let col = row0 + k;
                let pos = cursor[col];
                kkt.rowval[pos] = col;
                kkt.nzval[pos] = init_val;
                hs_map.push(pos);
                cursor[col] = pos + 1;
            }
        } else {
            for c in 0..block_dim {
                let col = row0 + c;
                for r in 0..=c {
                    let pos = cursor[col];
                    kkt.rowval[pos] = row0 + r;
                    kkt.nzval[pos] = if r == c { -1.0 } else { 0.0 };
                    hs_map.push(pos);
                    cursor[col] = pos + 1;
                }
            }
        }
    }
    debug_assert_eq!(hs_map.len(), hs_nnz);

    // Every column ends with its diagonal entry `(j, j)`.
    let mut diag_full = Vec::with_capacity(dim);
    for j in 0..dim {
        let diag_pos = kkt.colptr[j + 1] - 1;
        debug_assert_eq!(kkt.rowval[diag_pos], j);
        diag_full.push(diag_pos);
    }

    (kkt, hs_map, diag_full)
}

fn inf_norm(v: &[f64]) -> f64 {
    let mut mx = 0.0_f64;
    for &x in v {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > mx {
            mx = a;
        }
    }
    mx
}

fn residual_norm(e: &mut [f64], b: &[f64], kkt: &CscMatrix, x: &[f64]) -> f64 {
    e.copy_from_slice(b);
    kkt.sym_triu_mv(e, x, -1.0, 1.0);
    inf_norm(e)
}
