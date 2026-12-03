//! Reusable block congruences in upper-column sqrt(2) svec coordinates.
use crate::linalg::Matrix;
use crate::{Error, Result};

/// Owned symmetric blocks G and workspace for H(X) = G X G.
/// No dense svec operator or Kronecker matrix is materialized.
pub struct PsdBlockDiagonal {
    blocks: Vec<Matrix>,
    work: Vec<CongruenceWork>,
    offsets: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Operator {
    Full,
    Root,
    RootAdjoint,
}

struct CongruenceWork {
    factor: Option<Matrix>,
    use_factor: bool,
    x: Matrix,
    gx: Matrix,
    gxg: Matrix,
}

impl CongruenceWork {
    fn new(side: usize) -> Self {
        Self {
            factor: None,
            use_factor: false,
            x: Matrix::zeros(side, side),
            gx: Matrix::zeros(side, side),
            gxg: Matrix::zeros(side, side),
        }
    }
}

impl PsdBlockDiagonal {
    pub fn identity(sides: &[usize]) -> Result<Self> {
        let mut offsets = Vec::with_capacity(sides.len() + 1);
        offsets.push(0);
        let mut blocks = Vec::with_capacity(sides.len());
        let mut work = Vec::with_capacity(sides.len());
        let mut cursor = 0usize;
        for &n in sides {
            if n == 0 {
                return Err(Error::new("zero-size PSD block"));
            }
            let width = crate::psd_width(n)?;
            cursor = cursor
                .checked_add(width)
                .ok_or_else(|| Error::new("PSD block dimension overflow"))?;
            offsets.push(cursor);
            blocks.push(Matrix::identity(n, n));
            work.push(CongruenceWork::new(n));
        }
        Ok(Self {
            blocks,
            work,
            offsets,
        })
    }

    pub(crate) fn uses_nt_factor(&self) -> bool {
        self.work.iter().any(|w| w.use_factor)
    }

    pub fn blocks(&self) -> &[Matrix] {
        &self.blocks
    }

    pub(crate) fn factor(&self, index: usize) -> Option<&Matrix> {
        self.work.get(index).and_then(|w| w.factor.as_ref())
    }

    /// Replace one block from column-major values after validating the entire input.
    pub fn set_block_column_major(&mut self, index: usize, values: &[f64]) -> Result<()> {
        let block = self
            .blocks
            .get_mut(index)
            .ok_or_else(|| Error::new("PSD block index out of range"))?;
        let n = block.nrows();
        if values.len() != n * n {
            return Err(Error::new("PSD block data dimension mismatch"));
        }
        crate::finite(values, "PSD block")?;
        for j in 0..n {
            for i in 0..j {
                let a = values[i + j * n];
                let b = values[j + i * n];
                if (a - b).abs() > 64.0 * f64::EPSILON * 1.0_f64.max(a.abs()).max(b.abs()) {
                    return Err(Error::new("PSD block must be symmetric"));
                }
            }
        }
        for j in 0..n {
            for i in 0..n {
                block[(i, j)] = values[i + j * n];
            }
        }
        self.work[index].factor = None;
        self.work[index].use_factor = false;
        Ok(())
    }

    pub(crate) fn set_nt_scaling(
        &mut self,
        index: usize,
        g: &[f64],
        r: &[f64],
        ill_conditioned: bool,
    ) -> Result<()> {
        let cached = self
            .work
            .get_mut(index)
            .ok_or_else(|| Error::new("PSD block index out of range"))?;
        if r.len() != g.len() {
            return Err(Error::new("NT factor dimension mismatch"));
        }
        crate::finite(r, "real NT factor")?;
        let factor = cached.factor.take();
        self.set_block_column_major(index, g)?;
        let n = self.blocks[index].nrows();
        if n > 1 {
            let mut factor = factor.unwrap_or_else(|| Matrix::zeros(n, n));
            for (j, column) in r.chunks_exact(n).enumerate() {
                factor.col_as_slice_mut(j).copy_from_slice(column);
            }
            let work = &mut self.work[index];
            work.use_factor = ill_conditioned;
            work.factor = Some(factor);
        }
        Ok(())
    }

    /// Apply all block congruences, reusing the matrices allocated by `identity`.
    pub fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<()> {
        self.apply_with_threads(input, output, 1)
    }

    pub(crate) fn apply_with_threads(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        threads: usize,
    ) -> Result<()> {
        self.apply_operator(input, output, threads, Operator::Full)
    }

    pub(crate) fn apply_root(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        adjoint: bool,
    ) -> Result<()> {
        self.apply_operator(
            input,
            output,
            1,
            if adjoint {
                Operator::RootAdjoint
            } else {
                Operator::Root
            },
        )
    }

    fn apply_operator(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        threads: usize,
        op: Operator,
    ) -> Result<()> {
        let width = *self.offsets.last().unwrap();
        if input.len() != width || output.len() != width {
            return Err(Error::new("PSD operator dimension mismatch"));
        }
        crate::finite(input, "PSD operator input")?;
        for (b, (g, work)) in self.blocks.iter().zip(&mut self.work).enumerate() {
            let CongruenceWork {
                factor,
                use_factor,
                x,
                gx,
                gxg,
            } = work;
            let n = g.nrows();
            let mut k = self.offsets[b];
            if n == 1 {
                let v = g[(0, 0)] * input[k];
                output[k] = if matches!(op, Operator::Full) {
                    g[(0, 0)] * v
                } else {
                    v
                };
                if !output[k].is_finite() {
                    return Err(Error::new("PSD operator output overflow"));
                }
                continue;
            }

            for j in 0..n {
                for i in 0..=j {
                    let v = input[k]
                        / if i == j {
                            1.0
                        } else {
                            std::f64::consts::SQRT_2
                        };
                    x[(i, j)] = v;
                    x[(j, i)] = v;
                    k += 1;
                }
            }
            match op {
                Operator::Full => crate::parallel::with_psd_par(threads, n, |par| {
                    crate::linalg::nt_congruence(
                        g.as_ref(),
                        factor.as_ref().filter(|_| *use_factor).map(Matrix::as_ref),
                        x.as_mut(),
                        gx.as_mut(),
                        gxg.as_mut(),
                        par,
                    );
                }),
                Operator::Root | Operator::RootAdjoint => {
                    let r = factor
                        .as_ref()
                        .ok_or_else(|| Error::new("missing NT factor"))?
                        .as_ref();
                    let right = if matches!(op, Operator::Root) {
                        r
                    } else {
                        r.transpose()
                    };
                    colmat::linalg::matmul::matmul(
                        gx.as_mut(),
                        colmat::Accum::Replace,
                        right.transpose(),
                        x.as_ref(),
                        1.0,
                        colmat::Par::Seq,
                    );
                    crate::linalg::hermitian_product(
                        gxg.as_mut(),
                        gx.as_ref(),
                        right,
                        colmat::Par::Seq,
                    );
                }
            }
            k = self.offsets[b];
            for j in 0..n {
                for i in 0..=j {
                    output[k] = gxg[(i, j)]
                        * if i == j {
                            1.0
                        } else {
                            std::f64::consts::SQRT_2
                        };
                    if !output[k].is_finite() {
                        return Err(Error::new("PSD operator output overflow"));
                    }
                    k += 1;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsquared_nt_factor_preserves_the_small_eigenspace() {
        // Orthogonal columns with singular-value ratio 1e5. For u=(1,-3),
        // G u = (10 b^2) u, hence H(u u') = (10 b^2)^2 u u'.
        let (a, b) = (1e4, 0.1);
        let r = [3.0 * a, a, b, -3.0 * b];
        let cross = 3.0 * a * a - 3.0 * b * b;
        let g = [9.0 * a * a + b * b, cross, cross, a * a + 9.0 * b * b];
        let x = [1.0, -3.0 * std::f64::consts::SQRT_2, 9.0];
        let mut scaling = PsdBlockDiagonal::identity(&[2]).unwrap();
        scaling.set_nt_scaling(0, &g, &r, true).unwrap();
        let mut result = [0.0; 3];
        scaling.apply(&x, &mut result).unwrap();
        for (v, xi) in result.iter().zip(x) {
            assert!((v - 100.0 * b.powi(4) * xi).abs() < 1e-10, "{result:?}");
        }
        scaling.set_block_column_major(0, &g).unwrap();
        assert!(!scaling.uses_nt_factor());
        scaling.apply(&x, &mut result).unwrap();
        assert!((result[0] - 100.0 * b.powi(4)).abs() > 1e-8);
    }
}
