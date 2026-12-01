use super::EqualityReduction;
use crate::affine_rows::{self, RowComponent};
use crate::hermitian_kkt::Layout;
use crate::ipm::CscMatrix;
use crate::schur::MAX_SCHUR_BYTES;
use crate::{CanonicalProblem, Error, Result, linalg::Matrix};
use std::time::Instant;

impl EqualityReduction {
    pub(super) fn reduce_rank(
        &self,
        p: &CanonicalProblem,
        layout: &Layout,
        started: Instant,
        seconds: f64,
        threads: usize,
    ) -> Result<Option<Self>> {
        if !layout.overlapping_equalities {
            return Ok(None);
        }
        let mut kept = vec![true; self.zero_rows];
        let mut local_row = vec![0; self.zero_rows];
        for RowComponent { rows, columns } in affine_rows::components(&layout.f, self.zero_rows) {
            if started.elapsed().as_secs_f64() >= seconds {
                return Err(Error::new("equality rank reduction reached the time limit"));
            }
            let height = columns.len();
            let width = rows.len();
            if width == 1 {
                continue;
            }
            // Count the transpose, its QR copy, and factorization workspace.
            let bytes = height
                .saturating_add(15)
                .saturating_mul(width)
                .saturating_mul(4 * size_of::<f64>());
            if bytes > MAX_SCHUR_BYTES {
                return Err(Error::new(
                    "equality QR exceeds the 512 MiB allocation guard",
                ));
            }
            for (local, &row) in rows.iter().enumerate() {
                local_row[row] = local;
            }
            let columns: Vec<_> = columns.iter().map(|terms| terms[0].column).collect();
            let mut transpose = Matrix::zeros(height, width);
            for (i, &column) in columns.iter().enumerate() {
                for (row, value) in equality_column(&self.a, column, self.zero_rows) {
                    transpose[(i, local_row[row])] = value;
                }
            }
            let qr = crate::parallel::with_par(threads, height.min(width) >= 128, |par| {
                transpose.col_piv_qr(par)
            });
            drop(transpose);
            let upper = qr.thin_R();
            let rank = affine_rows::qr_rank(upper, height, width);
            // Forming the Schur matrix squares the conditioning of the rows.
            if rank == 0
                || upper[(rank - 1, rank - 1)].abs() <= f64::EPSILON.sqrt() * upper[(0, 0)].abs()
            {
                return Err(Error::new("equality QR found an ill-conditioned row basis"));
            }
            let permutation = qr.P().arrays().0;
            let mut weights = vec![0.0; rank];
            for j in rank..width {
                for i in (0..rank).rev() {
                    let mut residual = upper[(i, j)];
                    for k in i + 1..rank {
                        residual -= upper[(i, k)] * weights[k];
                    }
                    weights[i] = residual / upper[(i, i)];
                }
                let roundoff = affine_rows::qr_roundoff(height, width);
                let identity = integer_relation(&weights, permutation, j, 128.0 * roundoff)
                    .ok_or_else(|| {
                        Error::new("could not verify dependent equality coefficients")
                    })?;
                // Check the identity in original Float64 coordinates. Rank and
                // rational reconstruction are proposals, never acceptance tests.
                for &column in &columns {
                    let values = equality_column(&self.a, column, self.zero_rows)
                        .map(|(row, value)| (value, identity[local_row[row]]));
                    if exact_zero(values) != Some(true) {
                        return Err(Error::new(
                            "could not verify dependent equality coefficients",
                        ));
                    }
                }
                match exact_zero(
                    rows.iter()
                        .zip(&identity)
                        .map(|(&row, &w)| (self.b[row], w)),
                ) {
                    Some(true) => kept[rows[permutation[j]]] = false,
                    Some(false) => return Err(Error::new("inconsistent dependent equality RHS")),
                    None => return Err(Error::new("could not verify dependent equality RHS")),
                }
            }
        }
        if kept.iter().all(|&keep| keep) {
            return Ok(None);
        }
        let independent = self.kept_rows[..self.zero_rows]
            .iter()
            .zip(kept)
            .filter_map(|(&row, keep)| keep.then_some(row))
            .collect();
        Ok(Some(Self::from_kept_equalities(p, independent)))
    }
}

fn equality_column(
    a: &CscMatrix,
    column: usize,
    zero_rows: usize,
) -> impl Iterator<Item = (usize, f64)> + '_ {
    (a.colptr[column]..a.colptr[column + 1])
        .map(|k| (a.rowval[k], a.nzval[k]))
        .take_while(move |&(row, _)| row < zero_rows)
        .filter(|&(_, value)| value != 0.0)
}

fn integer_relation(
    weights: &[f64],
    permutation: &[usize],
    j: usize,
    tol: f64,
) -> Option<Vec<i128>> {
    let mut denominator = 1_i128;
    let mut fractions = Vec::with_capacity(weights.len());
    for &weight in weights {
        let (p, q) = fraction(weight, tol)?;
        denominator = (denominator / gcd(denominator, q)).checked_mul(q)?;
        fractions.push((p, q));
    }
    let mut identity = vec![0; permutation.len()];
    for ((p, q), &row) in fractions.into_iter().zip(permutation) {
        identity[row] = p.checked_mul(denominator / q)?;
    }
    identity[permutation[j]] = -denominator;
    Some(identity)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Search continued-fraction convergents for a small rational multiplier.
fn fraction(value: f64, tol: f64) -> Option<(i128, i128)> {
    const LIMIT: i128 = 1_000_000;
    let target = value.abs();
    let mut remainder = target;
    let (mut prev_p, mut p) = (0, 1);
    let (mut prev_q, mut q) = (1, 0);
    loop {
        let integer = remainder.floor();
        if !integer.is_finite() || integer > LIMIT as f64 {
            return None;
        }
        let a = integer as i128;
        (prev_p, p) = (p, a * p + prev_p);
        (prev_q, q) = (q, a * q + prev_q);
        if p > LIMIT || q > LIMIT {
            return None;
        }
        if (p as f64 / q as f64 - target).abs() <= tol * target.max(1.0) {
            return Some((if value < 0.0 { -p } else { p }, q));
        }
        remainder = 1.0 / (remainder - integer);
    }
}

/// Sum weighted binary rationals exactly while the aligned mantissas fit i128.
fn exact_zero(terms: impl Iterator<Item = (f64, i128)>) -> Option<bool> {
    let mut sum = 0_i128;
    let mut exponent = 0;
    for (value, weight) in terms {
        if value == 0.0 || weight == 0 {
            continue;
        }
        let bits = value.to_bits();
        let encoded_exp = ((bits >> 52) & 0x7ff) as i32;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(encoded_exp != 0) << 52);
        let trailing = significand.trailing_zeros();
        let term_exp = encoded_exp.max(1) - 1075 + trailing as i32;
        let mantissa = i128::from(significand >> trailing);
        let term = (if value < 0.0 { -mantissa } else { mantissa }).checked_mul(weight)?;
        if sum == 0 {
            (sum, exponent) = (term, term_exp);
        } else {
            let base = exponent.min(term_exp);
            let align =
                |m: i128, e| m.checked_mul(1_i128.checked_shl((e - base) as u32)?.checked_abs()?);
            sum = align(sum, exponent)?.checked_add(align(term, term_exp)?)?;
            exponent = base;
        }
    }
    Some(sum == 0)
}
