//! A rank-revealing affine projector for overlapping, dependent constraints.
use crate::affine_rows::{self, RowComponent};
use crate::hermitian_kkt::Layout;
use crate::linalg::Matrix;
use crate::schur::MAX_SCHUR_BYTES;
use crate::{Error, Result, finite};
use colmat::{
    Accum, Conj, MatMut, MatRef, Par,
    dyn_stack::{MemBuffer, MemStack},
    linalg::{householder, matmul::matmul, solvers::ColPivQr},
};

pub(super) struct RowBasis {
    components: Vec<Component>,
    rank: usize,
    primal_norm: f64,
}

struct Component {
    columns: Vec<usize>,
    rows: Vec<usize>,
    scales: Vec<f64>,
    q: Matrix,
    space: ProjectionSpace,
    input: Vec<f64>,
    output: Vec<f64>,
    work: Vec<f64>,
}

enum ProjectionSpace {
    Row {
        upper: Matrix,
        target: Vec<f64>,
    },
    Null {
        qr: ColPivQr<f64>,
        feasible: Vec<f64>,
        scratch: MemBuffer,
    },
}

impl RowBasis {
    pub(super) fn new(layout: &Layout, rhs: &[f64], norms: &[f64]) -> Result<Self> {
        let scales: Vec<_> = norms.iter().map(|n| n.sqrt()).collect();
        let mut local_row = vec![usize::MAX; rhs.len()];
        let mut components = Vec::new();
        let mut rank = 0;
        let mut primal_norm = 0.0_f64;
        let mut budget = MAX_SCHUR_BYTES;
        for RowComponent { rows, columns } in affine_rows::components(&layout.f, rhs.len()) {
            for (local, &row) in rows.iter().enumerate() {
                local_row[row] = local;
            }
            let height = columns.len();
            let width = rows.len();
            // Include padded columns, QR copies, reflectors and compact basis
            // construction. Reserve separate space for vectors and permutations.
            let bytes = height
                .next_multiple_of(16)
                .saturating_mul(width)
                .saturating_mul(6 * size_of::<f64>())
                .saturating_add(height.saturating_mul(5 * size_of::<f64>()))
                .saturating_add(width.saturating_mul(4 * size_of::<usize>()));
            budget = budget
                .checked_sub(bytes)
                .ok_or_else(|| Error::new("affine QR exceeds the 512 MiB allocation guard"))?;
            let mut transpose = Matrix::zeros(height, width);
            for (i, &terms) in columns.iter().enumerate() {
                for term in terms {
                    transpose[(i, local_row[term.row])] = term.value / scales[term.row];
                }
            }
            let coordinates = columns.into_iter().map(|terms| terms[0].column).collect();
            let (component, target_norm) =
                Component::new(transpose, coordinates, &rows, rhs, &scales)?;
            rank += component.rows.len();
            primal_norm = primal_norm.hypot(target_norm);
            components.push(component);
        }
        Ok(Self {
            components,
            rank,
            primal_norm,
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.rank
    }

    pub(super) fn primal_norm(&self) -> f64 {
        self.primal_norm
    }

    pub(super) fn project(&mut self, point: &mut [f64], adjoint: &mut [f64]) {
        adjoint.fill(0.0);
        for component in &mut self.components {
            component.project(point, adjoint);
        }
    }

    pub(super) fn recover_multipliers(&mut self, multipliers: &mut [f64], adjoint: &[f64]) {
        multipliers.fill(0.0);
        for component in &mut self.components {
            component.recover_multipliers(multipliers, adjoint);
        }
    }
}

impl Component {
    fn new(
        transpose: Matrix,
        columns: Vec<usize>,
        original_rows: &[usize],
        rhs: &[f64],
        scales: &[f64],
    ) -> Result<(Self, f64)> {
        let height = transpose.nrows();
        let width = transpose.ncols();
        let qr = transpose.col_piv_qr(colmat::Par::Seq);
        drop(transpose);
        let upper = qr.thin_R();
        let permutation = qr.P().arrays().0;
        let roundoff = affine_rows::qr_roundoff(height, width);
        let rank = affine_rows::qr_rank(upper, height, width);
        // F_normalized^T[:, permutation] = Q R. Every feasible point must
        // have the same first rank coordinates in this orthonormal basis.
        let mut target = vec![0.0; rank];
        let mut target_norm = 0.0_f64;
        for (j, &row) in permutation.iter().enumerate() {
            let row = original_rows[row];
            let b = rhs[row] / scales[row];
            let mut residual = b;
            let mut scale = b.abs();
            for i in 0..j.min(rank) {
                let term = upper[(i, j)] * target[i];
                residual -= term;
                scale += term.abs();
            }
            if j < rank {
                target[j] = residual / upper[(j, j)];
                target_norm = target_norm.hypot(target[j]);
            } else if !residual.is_finite()
                || residual.abs() > 16.0 * roundoff * (scale + target_norm)
            {
                return Err(Error::new("inconsistent dependent affine equalities"));
            }
        }
        finite(&target, "minimum-norm affine coordinates")?;
        let rows: Vec<_> = permutation[..rank]
            .iter()
            .map(|&i| original_rows[i])
            .collect();
        let (q, space) = if height - rank < rank {
            // Apply Q only to the trailing coordinate vectors. A full-rank
            // component needs just its feasible point.
            let q = basis_columns(&qr, height, rank, height - rank);
            let mut feasible = vec![0.0; height];
            feasible[..rank].copy_from_slice(&target);
            let mut scratch = householder_workspace(&qr, height, 1);
            householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
                qr.Q_basis(),
                qr.Q_coeff(),
                Conj::No,
                MatMut::from_column_major_slice_mut(&mut feasible, height, 1),
                Par::Seq,
                MemStack::new(&mut scratch),
            );
            finite(&feasible, "minimum-norm affine projection point")?;
            (
                q,
                ProjectionSpace::Null {
                    qr,
                    feasible,
                    scratch,
                },
            )
        } else {
            (
                basis_columns(&qr, height, 0, rank),
                ProjectionSpace::Row {
                    upper: upper.get(..rank, ..rank).to_owned(),
                    target,
                },
            )
        };
        Ok((
            Self {
                columns,
                scales: rows.iter().map(|&row| scales[row]).collect(),
                rows,
                q,
                space,
                input: vec![0.0; height],
                output: vec![0.0; height],
                work: vec![0.0; rank],
            },
            target_norm,
        ))
    }

    fn project(&mut self, point: &mut [f64], adjoint: &mut [f64]) {
        let height = self.columns.len();
        let count = self.q.ncols();
        let work = &mut self.work[..count];
        match &self.space {
            ProjectionSpace::Row { target, .. } => {
                for (value, &column) in self.input.iter_mut().zip(&self.columns) {
                    *value = point[column];
                }
                basis_coordinates(&self.q, &self.input, work);
                for (value, target) in work.iter_mut().zip(target) {
                    *value -= target;
                }
                matmul(
                    MatMut::from_column_major_slice_mut(&mut self.output, height, 1),
                    Accum::Replace,
                    self.q.as_ref(),
                    MatRef::from_column_major_slice(work, count, 1),
                    1.0,
                    Par::Seq,
                );
                for (&column, &change) in self.columns.iter().zip(&self.output) {
                    adjoint[column] = change;
                    point[column] -= change;
                }
            }
            ProjectionSpace::Null { feasible, .. } => {
                self.output.copy_from_slice(feasible);
                if count != 0 {
                    for ((value, &column), origin) in
                        self.input.iter_mut().zip(&self.columns).zip(feasible)
                    {
                        *value = point[column] - origin;
                    }
                    basis_coordinates(&self.q, &self.input, work);
                    matmul(
                        MatMut::from_column_major_slice_mut(&mut self.output, height, 1),
                        Accum::Add,
                        self.q.as_ref(),
                        MatRef::from_column_major_slice(work, count, 1),
                        1.0,
                        Par::Seq,
                    );
                }
                for (&column, &projected) in self.columns.iter().zip(&self.output) {
                    adjoint[column] = point[column] - projected;
                    point[column] = projected;
                }
            }
        }
    }

    fn recover_multipliers(&mut self, multipliers: &mut [f64], adjoint: &[f64]) {
        let height = self.columns.len();
        let rank = self.rows.len();
        for (value, &column) in self.input.iter_mut().zip(&self.columns) {
            *value = adjoint[column];
        }
        let upper = match &mut self.space {
            ProjectionSpace::Row { upper, .. } => {
                basis_coordinates(&self.q, &self.input, &mut self.work);
                upper.as_ref()
            }
            ProjectionSpace::Null { qr, scratch, .. } => {
                householder::apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj(
                    qr.Q_basis(),
                    qr.Q_coeff(),
                    Conj::No,
                    MatMut::from_column_major_slice_mut(&mut self.input, height, 1),
                    Par::Seq,
                    MemStack::new(scratch),
                );
                self.work.copy_from_slice(&self.input[..rank]);
                qr.thin_R().get(..rank, ..rank)
            }
        };
        // Solve R y = Q_rowᵀ adjoint on the selected rows. Dependent
        // rows retain zero multipliers in the original row order.
        for j in (0..rank).rev() {
            let y = self.work[j] / upper[(j, j)];
            multipliers[self.rows[j]] = y / self.scales[j];
            for (w, &a) in self.work[..j].iter_mut().zip(upper.col(j).iter()) {
                *w -= y * a;
            }
        }
    }
}

fn householder_workspace(qr: &ColPivQr<f64>, height: usize, count: usize) -> MemBuffer {
    MemBuffer::new(
        householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
            height,
            qr.Q_coeff().nrows(),
            count,
        ),
    )
}

fn basis_columns(qr: &ColPivQr<f64>, height: usize, start: usize, count: usize) -> Matrix {
    let mut basis = Matrix::zeros(height, count);
    if count != 0 {
        for j in 0..count {
            basis[(start + j, j)] = 1.0;
        }
        householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
            qr.Q_basis(),
            qr.Q_coeff(),
            Conj::No,
            basis.as_mut(),
            Par::Seq,
            MemStack::new(&mut householder_workspace(qr, height, count)),
        );
    }
    basis
}

fn basis_coordinates(q: &Matrix, input: &[f64], output: &mut [f64]) {
    matmul(
        MatMut::from_column_major_slice_mut(output, q.ncols(), 1),
        Accum::Replace,
        q.transpose(),
        MatRef::from_column_major_slice(input, q.nrows(), 1),
        1.0,
        Par::Seq,
    );
}
