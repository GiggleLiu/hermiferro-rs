//! Reusable LAPACK buffers. Both decompositions overwrite a private copy so a
//! failed native call can always be retried on the original matrix.
use super::*;

#[derive(Default)]
struct Scratch<T> {
    shape: Option<(usize, bool)>,
    work: Vec<T>,
    rwork: Vec<f64>,
    // Aligned for both integer ABIs. LAPACK uses this as opaque scratch.
    iwork: Vec<i64>,
}

impl<T: DenseScalar> Scratch<T> {
    fn run(
        &mut self,
        t: &HermiferroLapackTable,
        shape: (usize, bool),
        lengths: [usize; 3],
        mut call: impl FnMut(&mut Self, isize) -> Option<()>,
    ) -> Option<()> {
        if self.shape != Some(shape) {
            self.shape = None;
            let [min_work, reals, ints] = lengths;
            let limit = if t.int_width == 4 {
                i32::MAX as usize
            } else {
                isize::MAX as usize
            };
            if lengths.into_iter().max()? > limit {
                return None;
            }
            self.rwork.resize(reals, 0.);
            self.iwork.resize(
                if t.int_width == 4 {
                    ints.div_ceil(2)
                } else {
                    ints
                },
                0,
            );
            self.work.resize(1, T::default());
            call(self, -1)?;
            let optimal = T::real_part_impl(&self.work[0]);
            if !optimal.is_finite()
                || optimal < min_work as f64
                || optimal.fract() != 0.0
                || optimal > limit as f64
            {
                return None;
            }
            let len = optimal as usize;
            if len > isize::MAX as usize / size_of::<T>() {
                return None;
            }
            self.work.try_reserve_exact(len.saturating_sub(1)).ok()?;
            self.work.resize(len, T::default());
            self.shape = Some(shape);
        }
        call(self, self.work.len() as isize)
    }
}

#[derive(Default)]
pub(crate) struct EigenWorkspace<T> {
    matrix: Vec<T>,
    values: Vec<f64>,
    scratch: Scratch<T>,
}

impl<T: DenseScalar> EigenWorkspace<T> {
    fn prepare(&mut self, n: usize, input: &[T], vectors: bool) -> Option<[usize; 3]> {
        let area = n.checked_mul(n)?;
        if n == 0
            || input.len() != area
            || input
                .chunks_exact(n)
                .enumerate()
                .any(|(j, column)| !column[j..].iter().all(T::is_finite_impl))
        {
            return None;
        }
        // This bound covers all workspace formulae below.
        area.checked_mul(2)?
            .checked_add(n.checked_mul(6)?)?
            .checked_add(1)?;
        let lengths = match (n, T::IS_REAL, vectors) {
            (1, _, _) => [1, 1, 1],
            (_, true, true) => [1 + 6 * n + 2 * area, 0, 3 + 5 * n],
            (_, true, false) => [2 * n + 1, 0, 1],
            (_, false, true) => [2 * n + area, 1 + 5 * n + 2 * area, 3 + 5 * n],
            (_, false, false) => [n + 1, n, 1],
        };
        self.matrix.resize(area, T::default());
        self.matrix.copy_from_slice(input);
        self.values.resize(n, 0.);
        Some(lengths)
    }

    pub(crate) fn values(&mut self, n: usize, matrix: &[T]) -> Option<&[f64]> {
        T::eigen(self, n, matrix, false)?;
        Some(&self.values)
    }
    pub(crate) fn eigenvectors(
        &mut self,
        n: usize,
        matrix: &[T],
    ) -> Option<(&[f64], MatRef<'_, T>)> {
        T::eigen(self, n, matrix, true)?;
        Some((
            &self.values,
            MatRef::from_column_major_slice(&self.matrix, n, n),
        ))
    }
}

#[derive(Default)]
pub(crate) struct SvdWorkspace<T> {
    matrix: Vec<T>,
    u: Vec<T>,
    vt: Vec<T>,
    values: Vec<f64>,
    scratch: Scratch<T>,
}

impl<T: DenseScalar> SvdWorkspace<T> {
    fn prepare(&mut self, n: usize, input: &[T], int_width: u32) -> Option<[usize; 3]> {
        let area = n.checked_mul(n)?;
        if n == 0 || input.len() != area || !input.iter().all(T::is_finite_impl) {
            return None;
        }
        // GESDD uses Fortran integers to index its intermediate products.
        let max_index = area.checked_mul(4)?.checked_add(n.checked_mul(7)?)?;
        if int_width == 4 && max_index > i32::MAX as usize {
            return None;
        }
        let reals = if T::IS_REAL {
            0
        } else {
            n.checked_mul(5 * n + 7)?
        };
        self.matrix.resize(area, T::default());
        self.matrix.copy_from_slice(input);
        self.u.resize(area, T::default());
        self.vt.resize(area, T::default());
        self.values.resize(n, 0.);
        Some([1, reals, 8 * n])
    }

    /// LAPACK returns the right singular vectors as rows of V^H.
    pub(crate) fn decompose(
        &mut self,
        n: usize,
        matrix: &[T],
    ) -> Option<(&[f64], MatRef<'_, T>, MatRef<'_, T>)> {
        T::svd(self, n, matrix)?;
        Some((
            &self.values,
            MatRef::from_column_major_slice(&self.u, n, n),
            MatRef::from_column_major_slice(&self.vt, n, n),
        ))
    }
}

// Only complex-valued routines have RWORK. Width selection also sets the
// element type of IWORK, including during workspace queries.
macro_rules! decomposition {
    ($t:ty, $evd:ident, $svd:ident $(, $rwork:ident, $lrwork:ident)?) => {
        pub(super) fn $evd(
            w: &mut EigenWorkspace<$t>, n: usize, input: &[$t], vectors: bool,
        ) -> Option<()> {
            let table = selected(|t| t.$evd)?;
            let lengths = w.prepare(n, input, vectors)?;
            let job = if vectors { b'V' } else { b'N' } as c_char;
            w.scratch.run(table, (n, vectors), lengths, |scratch, len| {
                with_integer!(table, |I| {
                    let n = I::try_from(n).ok()?;
                    let len = I::try_from(len).ok()?;
                    let liwork = I::try_from(lengths[2]).ok()?;
                    $(let $rwork = scratch.rwork.as_mut_ptr();
                      let $lrwork = I::try_from(lengths[1]).ok()?;)?
                    let mut info = 0;
                    unsafe {
                        raw::$evd(
                            table, &job, &LOWER, &n, w.matrix.as_mut_ptr(), &n,
                            w.values.as_mut_ptr(), scratch.work.as_mut_ptr(), &len,
                            $($rwork, &$lrwork,)?
                            scratch.iwork.as_mut_ptr().cast::<I>(), &liwork, &mut info,
                        );
                    }
                    (info == 0).then_some(())
                })
            })?;
            let finite = w.values.iter().all(|v| v.is_finite())
                && (!vectors || w.matrix.iter().all(<$t>::is_finite_impl));
            finite.then_some(())
        }

        pub(super) fn $svd(w: &mut SvdWorkspace<$t>, n: usize, input: &[$t]) -> Option<()> {
            let table = selected(|t| t.$svd)?;
            let lengths = w.prepare(n, input, table.int_width)?;
            w.scratch.run(table, (n, true), lengths, |scratch, len| {
                with_integer!(table, |I| {
                    let n = I::try_from(n).ok()?;
                    let len = I::try_from(len).ok()?;
                    $(let $rwork = scratch.rwork.as_mut_ptr();)?
                    let mut info = 0;
                    unsafe {
                        raw::$svd(
                            table, &(b'A' as c_char), &n, &n, w.matrix.as_mut_ptr(), &n,
                            w.values.as_mut_ptr(), w.u.as_mut_ptr(), &n, w.vt.as_mut_ptr(), &n,
                            scratch.work.as_mut_ptr(), &len, $($rwork,)?
                            scratch.iwork.as_mut_ptr().cast::<I>(), &mut info,
                        );
                    }
                    (info == 0).then_some(())
                })
            })?;
            let finite = w.values.iter().all(|v| v.is_finite() && *v >= 0.0)
                && w.u.iter().chain(&w.vt).all(<$t>::is_finite_impl);
            finite.then_some(())
        }
    };
}
decomposition!(f64, dsyevd, dgesdd);
decomposition!(Complex64, zheevd, zgesdd, rwork, lrwork);
