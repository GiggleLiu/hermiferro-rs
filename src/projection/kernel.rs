#[cfg(feature = "native-lapack")]
use crate::ipm::NativeHermitianEigenWorkspace;
use crate::{Error, Result};
#[cfg(not(feature = "native-lapack"))]
use colmat::Side;
use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::triangular::{BlockStructure, matmul},
};
use num_complex::Complex64;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

/// Projection onto the Hermitian PSD cone in the Frobenius-isometric hvec basis.
pub(super) struct HermitianProjection {
    order: usize,
    matrix: Vec<Complex64>,
    scaled_vectors: Vec<Complex64>,
    #[cfg(feature = "native-lapack")]
    eigen: NativeHermitianEigenWorkspace,
}

impl HermitianProjection {
    pub(super) fn new(order: usize) -> Result<Self> {
        let area = order
            .checked_mul(order)
            .filter(|&n| order > 0 && n <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or_else(|| Error::new("invalid Hermitian projection order"))?;
        Ok(Self {
            order,
            matrix: vec![Complex64::default(); area],
            // Only the smaller signed eigenspace is needed.
            scaled_vectors: vec![Complex64::default(); order * (order / 2)],
            #[cfg(feature = "native-lapack")]
            eigen: NativeHermitianEigenWorkspace::default(),
        })
    }

    pub(super) fn project(&mut self, input: &[f64], output: &mut [f64]) -> Result<()> {
        let n = self.order;
        if input.len() != self.matrix.len() || output.len() != input.len() {
            return Err(Error::new("Hermitian projection coordinate count mismatch"));
        }
        if input.iter().any(|value| !value.is_finite()) {
            return Err(Error::new("nonfinite Hermitian projection input"));
        }
        if n == 1 {
            output[0] = input[0].max(0.0);
            return Ok(());
        }

        // The LAPACK path reads the lower triangle. The hvec imaginary
        // coordinate belongs to the upper entry, so negate it here.
        for j in 0..n {
            let base = j * j;
            self.matrix[j + j * n] = Complex64::new(input[base + 2 * j], 0.0);
            for i in 0..j {
                self.matrix[j + i * n] = Complex64::new(
                    FRAC_1_SQRT_2 * input[base + 2 * i],
                    -FRAC_1_SQRT_2 * input[base + 2 * i + 1],
                );
                #[cfg(not(feature = "native-lapack"))]
                {
                    self.matrix[i + j * n] = self.matrix[j + i * n].conj();
                }
            }
        }

        #[cfg(feature = "native-lapack")]
        let (values, vectors) = self
            .eigen
            .eigenvectors(n, &self.matrix)
            .ok_or_else(|| Error::new("native Hermitian projection eigendecomposition failed"))?;
        #[cfg(not(feature = "native-lapack"))]
        let (faer_values, faer_vectors) = {
            let eig = MatRef::from_column_major_slice(&self.matrix, n, n)
                .self_adjoint_eigen(Side::Lower, colmat::Par::Seq)
                .map_err(|_| Error::new("faer Hermitian projection eigendecomposition failed"))?;
            let s = eig.S().column_vector();
            let vals: Vec<f64> = (0..n).map(|i| s[i].re).collect();
            let u = eig.U();
            let mut vecs = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    vecs.push(u[(i, j)]);
                }
            }
            (vals, vecs)
        };
        #[cfg(not(feature = "native-lapack"))]
        let (values, vectors) = (faer_values.as_slice(), faer_vectors.as_slice());
        let value = |idx: usize| values[idx];

        if (0..n).any(|idx| !value(idx).is_finite()) {
            return Err(Error::new("nonfinite Hermitian projection eigenvalue"));
        }
        if value(0) >= 0.0 {
            output.copy_from_slice(input);
            return Ok(());
        }
        if value(n - 1) <= 0.0 {
            output.fill(0.0);
            return Ok(());
        }
        let negative = (0..n).take_while(|&idx| value(idx) < 0.0).count();
        let positive = (0..n).rev().take_while(|&idx| value(idx) > 0.0).count();
        let add_to_input = negative < positive;
        let selected = if add_to_input {
            0..negative
        } else {
            n - positive..n
        };
        let rank = selected.len();
        let scaled_vectors = &mut self.scaled_vectors[..n * rank];
        for (idx, column) in selected.zip(scaled_vectors.chunks_exact_mut(n)) {
            let scale = value(idx).abs().sqrt();
            for (dest, &entry) in column.iter_mut().zip(&vectors[idx * n..(idx + 1) * n]) {
                *dest = scale * entry;
            }
        }

        let scaled = MatRef::from_column_major_slice(scaled_vectors, n, rank);
        matmul(
            MatMut::from_column_major_slice_mut(&mut self.matrix, n, n),
            BlockStructure::TriangularUpper,
            Accum::Replace,
            scaled,
            BlockStructure::Rectangular,
            scaled.adjoint(),
            BlockStructure::Rectangular,
            Complex64::new(1.0, 0.0),
            Par::Seq,
        );
        for j in 0..n {
            let base = j * j;
            for i in 0..j {
                let entry = self.matrix[i + j * n];
                output[base + 2 * i] = SQRT_2 * entry.re;
                output[base + 2 * i + 1] = SQRT_2 * entry.im;
            }
            output[base + 2 * j] = self.matrix[j + j * n].re;
        }
        if add_to_input {
            for (out, &entry) in output.iter_mut().zip(input) {
                *out += entry;
            }
        }
        if output.iter().any(|value| !value.is_finite()) {
            return Err(Error::new("nonfinite Hermitian projection output"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_projection_reconstructs_either_signed_subspace() {
        // The leading Hermitian submatrix is [[0, i], [-i, 0]]. Its
        // positive part is [[1, i], [-i, 1]] / 2. The last diagonal
        // changes which signed eigenspace is smaller.
        let mut workspace = HermitianProjection::new(3).unwrap();
        for last in [-3.0_f64, 3.0, 0.0, -2.0] {
            let input = [0.0, 0.0, SQRT_2, 0.0, 0.0, 0.0, 0.0, 0.0, last];
            let expected = [
                0.5,
                0.0,
                SQRT_2 / 2.0,
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                last.max(0.0),
            ];
            let mut output = [0.0; 9];
            workspace.project(&input, &mut output).unwrap();
            for (actual, expected) in output.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 2e-14);
            }
        }
    }
}
