//! Orthogonal projection onto the original affine equalities in hvec coordinates.

use super::row_basis::RowBasis;
use crate::hermitian_kkt::Layout;
use crate::linalg::{Matrix, SpdFactor};
use crate::schur::MAX_SCHUR_BYTES;
use crate::{Error, Result, finite};
use colmat::{
    MatMut, Par,
    linalg::triangular_solve::{solve_lower_triangular_in_place, solve_upper_triangular_in_place},
};

enum Gram {
    Diagonal(Vec<f64>),
    Dense(SpdFactor),
    Basis(RowBasis),
}

fn solve_dense(factor: &SpdFactor, rhs: &mut [f64]) -> Result<()> {
    let rows = rhs.len();
    let mut column = MatMut::from_column_major_slice_mut(rhs, rows, 1);
    let lower = factor.lower().as_ref();
    solve_lower_triangular_in_place(lower, column.as_mut(), Par::Seq);
    solve_upper_triangular_in_place(lower.transpose(), column, Par::Seq);
    finite(rhs, "affine projection multiplier")
}

pub(super) struct Affine<'a> {
    rhs: &'a [f64],
    gram: Gram,
    primal_norm: f64,
}

impl<'a> Affine<'a> {
    pub(super) fn new(layout: &Layout, rhs: &'a [f64]) -> Result<Self> {
        let mut norms = vec![0.0; rhs.len()];
        for term in &layout.f {
            norms[term.row] += term.value * term.value;
        }
        if norms.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(Error::new("invalid affine projection row norm"));
        }

        let (gram, primal_norm) = if layout.overlapping_equalities {
            let active = layout.f.chunk_by(|a, b| a.column == b.column).count();
            let mut factor = None;
            if rhs.len() <= active && crate::schur::required_bytes(rhs.len())? <= MAX_SCHUR_BYTES {
                let mut lower = Matrix::zeros(rhs.len(), rhs.len());
                for terms in layout.f.chunk_by(|a, b| a.column == b.column) {
                    for (i, a) in terms.iter().enumerate() {
                        for b in &terms[..=i] {
                            let row = a.row.max(b.row);
                            let column = a.row.min(b.row);
                            lower[(row, column)] += a.value * b.value;
                        }
                    }
                }
                factor = SpdFactor::from_lower_triangle_owned(lower)
                    .ok()
                    .filter(|factor| {
                        // Small Cholesky pivots can be roundoff from forming F Fᵀ.
                        // Gram accumulation also rounds once per active coordinate.
                        let threshold = 16.0 * active.max(rhs.len()) as f64 * f64::EPSILON;
                        norms
                            .iter()
                            .enumerate()
                            .all(|(i, &n)| factor.lower()[(i, i)].powi(2) > threshold * n)
                    });
            }
            if let Some(factor) = factor {
                let mut multipliers = rhs.to_vec();
                solve_dense(&factor, &mut multipliers)?;
                let mut minimum_norm_point = vec![0.0; layout.d.len()];
                layout.ft_mul(&multipliers, &mut minimum_norm_point);
                finite(&minimum_norm_point, "minimum-norm affine projection point")?;
                let norm = minimum_norm_point
                    .iter()
                    .fold(0.0_f64, |len, &v| len.hypot(v));
                (Gram::Dense(factor), norm)
            } else {
                let basis = RowBasis::new(layout, rhs, &norms)?;
                let norm = basis.primal_norm();
                (Gram::Basis(basis), norm)
            }
        } else {
            let norm = rhs
                .iter()
                .zip(&norms)
                .fold(0.0_f64, |len, (b, n)| len.hypot(b / n.sqrt()));
            (Gram::Diagonal(norms), norm)
        };
        Ok(Self {
            rhs,
            gram,
            primal_norm,
        })
    }

    pub(super) fn rank(&self) -> usize {
        match &self.gram {
            Gram::Basis(basis) => basis.rank(),
            _ => self.rhs.len(),
        }
    }

    pub(super) fn primal_norm(&self) -> f64 {
        self.primal_norm
    }

    /// Project q in place and save its normal correction Fᵀw. The Gram
    /// solvers also produce w when computing the projection.
    pub(super) fn project(
        &mut self,
        layout: &Layout,
        point: &mut [f64],
        multipliers: &mut [f64],
        adjoint: &mut [f64],
    ) -> Result<()> {
        match &mut self.gram {
            Gram::Basis(basis) => {
                basis.project(point, adjoint);
                return Ok(());
            }
            Gram::Diagonal(norms) => {
                layout.f_mul(point, multipliers);
                for ((w, b), norm) in multipliers.iter_mut().zip(self.rhs).zip(norms.iter()) {
                    *w = (*w - b) / norm;
                }
            }
            Gram::Dense(factor) => {
                layout.f_mul(point, multipliers);
                for (w, b) in multipliers.iter_mut().zip(self.rhs) {
                    *w -= b;
                }
                solve_dense(factor, multipliers)?;
            }
        }
        layout.ft_mul(multipliers, adjoint);
        for (q, change) in point.iter_mut().zip(adjoint) {
            *q -= *change;
        }
        Ok(())
    }

    pub(super) fn recover_multipliers(&mut self, multipliers: &mut [f64], adjoint: &[f64]) {
        if let Gram::Basis(basis) = &mut self.gram {
            basis.recover_multipliers(multipliers, adjoint);
        }
    }
}
