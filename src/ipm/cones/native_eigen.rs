//! Native Hermitian eigensolver using system LP64 LAPACK (`zheevd_`).
use num_complex::Complex64;
use std::ffi::{c_char, c_int};

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))
)))]
compile_error!("native-lapack requires 64-bit macOS or GNU/Linux LP64 LAPACK");

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn zheevd_(
        job: *mut c_char,
        uplo: *mut c_char,
        n: *mut c_int,
        a: *mut Complex64,
        lda: *mut c_int,
        w: *mut f64,
        work: *mut Complex64,
        lwork: *mut c_int,
        rwork: *mut f64,
        lrwork: *mut c_int,
        iwork: *mut c_int,
        liwork: *mut c_int,
        info: *mut c_int,
    ) -> c_int;
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[link(name = "openblas")]
unsafe extern "C" {
    fn zheevd_(
        job: *const c_char,
        uplo: *const c_char,
        n: *const c_int,
        a: *mut Complex64,
        lda: *const c_int,
        w: *mut f64,
        work: *mut Complex64,
        lwork: *const c_int,
        rwork: *mut f64,
        lrwork: *const c_int,
        iwork: *mut c_int,
        liwork: *const c_int,
        info: *mut c_int,
        job_len: usize,
        uplo_len: usize,
    );
    fn openblas_get_config() -> *const c_char;
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn openblas_lp64() -> bool {
    static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let pointer = unsafe { openblas_get_config() };
        !pointer.is_null()
            && unsafe { std::ffi::CStr::from_ptr(pointer) }
                .to_bytes()
                .windows(b"USE64BITINT".len())
                .all(|part| part != b"USE64BITINT")
    })
}

/// Reusable serial-call workspace for native Hermitian eigendecomposition.
#[derive(Default)]
pub(crate) struct NativeHermitianEigenWorkspace {
    vectors: bool,
    matrix: Vec<Complex64>,
    values: Vec<f64>,
    work: Vec<Complex64>,
    rwork: Vec<f64>,
    iwork: Vec<c_int>,
}

impl NativeHermitianEigenWorkspace {
    /// Return ascending eigenvalues of the Hermitian matrix specified by the
    /// lower triangle of `matrix`.
    pub(crate) fn values(&mut self, n: usize, matrix: &[Complex64]) -> Option<&[f64]> {
        self.solve(n, matrix, false)
            .then_some(self.values.as_slice())
    }

    /// Return ascending eigenvalues and column-major eigenvectors of the
    /// Hermitian matrix specified by the lower triangle of `matrix`.
    #[cfg(feature = "experimental-projection")]
    pub(crate) fn eigenvectors(
        &mut self,
        n: usize,
        matrix: &[Complex64],
    ) -> Option<(&[f64], &[Complex64])> {
        self.solve(n, matrix, true)
            .then_some((self.values.as_slice(), self.matrix.as_slice()))
    }

    fn solve(&mut self, n: usize, matrix: &[Complex64], vectors: bool) -> bool {
        let Some((dimension, entries)) = checked_dimension(n) else {
            return false;
        };
        if entries != matrix.len() {
            return false;
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if !openblas_lp64() {
            return false;
        }
        for (j, column) in matrix.chunks_exact(n).enumerate() {
            if !column[j].re.is_finite()
                || column[j + 1..]
                    .iter()
                    .any(|value| !value.re.is_finite() || !value.im.is_finite())
            {
                return false;
            }
        }
        if (self.values.len() != n || self.work.is_empty() || self.vectors != vectors)
            && self.prepare(dimension, n, entries, vectors).is_none()
        {
            return false;
        }
        self.matrix.copy_from_slice(matrix);
        self.call(dimension, false)
    }

    fn prepare(&mut self, dimension: c_int, n: usize, entries: usize, vectors: bool) -> Option<()> {
        let (min_work, min_rwork, min_iwork) = if n == 1 {
            (1, 1, 1)
        } else if vectors {
            (2 * n + entries, 1 + 5 * n + 2 * entries, 3 + 5 * n)
        } else {
            (n + 1, n, 1)
        };
        c_int::try_from(min_work).ok()?;
        c_int::try_from(min_rwork).ok()?;
        c_int::try_from(min_iwork).ok()?;
        let mut query = Self {
            vectors,
            matrix: vec![Complex64::default(); entries],
            values: vec![0.0; n],
            work: vec![Complex64::default()],
            rwork: vec![0.0],
            iwork: vec![0],
        };
        if !query.call(dimension, true) {
            return None;
        }
        let lwork = query_length(query.work[0].re, min_work)?;
        let lrwork = query_length(query.rwork[0], min_rwork)?;
        let liwork = query_length(f64::from(query.iwork[0]), min_iwork)?;
        query.work.resize(lwork, Complex64::default());
        query.rwork.resize(lrwork, 0.0);
        query.iwork.resize(liwork, 0);
        *self = query;
        Some(())
    }

    fn call(&mut self, n: c_int, query: bool) -> bool {
        let length = |len| {
            if query {
                -1
            } else {
                c_int::try_from(len).expect("validated workspace")
            }
        };
        let (lwork, lrwork, liwork) = (
            length(self.work.len()),
            length(self.rwork.len()),
            length(self.iwork.len()),
        );
        let mut info = 0;
        let job = if self.vectors { b'V' } else { b'N' } as c_char;
        #[cfg(target_os = "macos")]
        unsafe {
            let (mut job, mut uplo) = (job, b'L' as c_char);
            let (mut n, mut lda) = (n, n);
            let (mut lwork, mut lrwork, mut liwork) = (lwork, lrwork, liwork);
            zheevd_(
                &mut job,
                &mut uplo,
                &mut n,
                self.matrix.as_mut_ptr(),
                &mut lda,
                self.values.as_mut_ptr(),
                self.work.as_mut_ptr(),
                &mut lwork,
                self.rwork.as_mut_ptr(),
                &mut lrwork,
                self.iwork.as_mut_ptr(),
                &mut liwork,
                &mut info,
            );
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            let uplo = b'L' as c_char;
            zheevd_(
                &job,
                &uplo,
                &n,
                self.matrix.as_mut_ptr(),
                &n,
                self.values.as_mut_ptr(),
                self.work.as_mut_ptr(),
                &lwork,
                self.rwork.as_mut_ptr(),
                &lrwork,
                self.iwork.as_mut_ptr(),
                &liwork,
                &mut info,
                1,
                1,
            );
        }
        info == 0
    }
}

fn checked_dimension(n: usize) -> Option<(c_int, usize)> {
    if n == 0 {
        return None;
    }
    let entries = n.checked_mul(n)?;
    c_int::try_from(entries.checked_add(n)?.checked_add(1)?).ok()?;
    Some((c_int::try_from(n).ok()?, entries))
}

fn query_length(value: f64, minimum: usize) -> Option<usize> {
    (value.is_finite()
        && value >= minimum as f64
        && value <= f64::from(c_int::MAX)
        && value.fract() == 0.0)
        .then_some(value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_only_reads_lower_triangle_and_reuses_workspace() {
        let mut workspace = NativeHermitianEigenWorkspace::default();
        let mut matrix = [
            Complex64::new(2.0, 0.0),
            Complex64::new(1.0, -2.0),
            Complex64::new(900.0, -500.0),
            Complex64::new(4.0, 0.0),
        ];
        let expected = [3.0 - 6.0_f64.sqrt(), 3.0 + 6.0_f64.sqrt()];
        for _ in 0..2 {
            let values = workspace.values(2, &matrix).unwrap();
            for (&value, expected) in values.iter().zip(expected) {
                assert!((value - expected).abs() <= 1e-14);
            }
        }
        assert!(workspace.values(3, &matrix).is_none());
        matrix[1].im = f64::NAN;
        assert!(workspace.values(2, &matrix).is_none());
        assert_eq!(workspace.values(1, &matrix[..1]).unwrap(), &[2.0]);
    }
}
