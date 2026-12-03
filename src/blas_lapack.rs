//! Column-major BLAS/LAPACK dispatch. Linked and host-provided kernels use the
//! same checked matrix views, integer conversions and Fortran signatures.
use crate::{Error, Result};
use colmat::{
    MatMut, MatRef,
    traits::{ComplexField, Conjugate},
};
use num_complex::Complex64;
use std::ffi::{c_char, c_void};
#[cfg(any(
    all(feature = "ffi", not(feature = "native-lapack")),
    all(feature = "native-lapack", target_os = "linux")
))]
use std::sync::OnceLock;

pub(crate) use workspace::{EigenWorkspace, SvdWorkspace};

#[cfg(all(
    feature = "native-lapack",
    not(all(
        target_pointer_width = "64",
        any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))
    ))
))]
compile_error!("native-lapack supports 64-bit macOS Accelerate and GNU/Linux LP64 OpenBLAS only");

// Keep each signature in one place. The only differences between Fortran ABIs
// are the integer type, the symbol spelling and the trailing character lengths.
macro_rules! kernels {
    ($($name:ident($($arg:ident: $ty:ty),*) [$($length:ident),*]);* $(;)?) => {
        /// Versioned host BLAS/LAPACK function table. See docs/ffi.md for the C layout.
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        pub struct HermiferroLapackTable {
            pub struct_size: usize,
            pub int_width: u32,
            pub trailing_char_len: u32,
            pub concurrent_safe: u32,
            $(pub $name: *const c_void,)*
        }

        #[cfg(feature = "native-lapack")]
        mod linked {
            use super::*;
            type I = i32;
            #[cfg(target_os = "macos")]
            #[link(name = "Accelerate", kind = "framework")]
            unsafe extern "C" {
                $(#[link_name = concat!(stringify!($name), "$NEWLAPACK")]
                fn $name($($arg: $ty),*);)*
            }
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            #[link(name = "openblas")]
            unsafe extern "C" {
                $(#[link_name = concat!(stringify!($name), "_")]
                fn $name($($arg: $ty,)* $($length: usize),*);)*
            }
            pub(super) static TABLE: HermiferroLapackTable = HermiferroLapackTable {
                struct_size: size_of::<HermiferroLapackTable>(), int_width: 4,
                concurrent_safe: cfg!(target_os = "macos") as u32,
                trailing_char_len: cfg!(target_os = "linux") as u32,
                $($name: $name as *const c_void,)*
            };
        }
        mod raw {
            use super::*;
            $(#[allow(clippy::too_many_arguments)]
            pub(super) unsafe fn $name<I>(t: &HermiferroLapackTable, $($arg: $ty),*) {
                // SAFETY: callers select a non-null kernel, match I to the table
                // and check the buffers. Registration guarantees the callee ABI.
                unsafe {
                    if t.trailing_char_len == 0 {
                        let f: unsafe extern "C" fn($($ty),*) = std::mem::transmute(t.$name);
                        f($($arg),*);
                    } else {
                        let f: unsafe extern "C" fn($($ty,)* $($length: usize),*) = std::mem::transmute(t.$name);
                        $(let $length = 1;)*
                        f($($arg,)* $($length),*);
                    }
                }
            })*
        }
        #[cfg(feature = "ffi")]
        impl HermiferroLapackTable {
            pub(crate) fn valid(&self) -> bool {
                self.struct_size >= size_of::<Self>() && matches!(self.int_width, 4 | 8)
                    && self.concurrent_safe <= 1 && self.trailing_char_len <= 1
                    && ($(!self.$name.is_null())||*)
            }
        }
    };
}

kernels! {
    dpotrf(uplo: *const c_char, n: *const I, a: *mut f64, lda: *const I, info: *mut I) [uplo_len];
    dpotrs(uplo: *const c_char, n: *const I, nrhs: *const I, a: *const f64, lda: *const I, b: *mut f64, ldb: *const I, info: *mut I) [uplo_len];
    dtrsv(uplo: *const c_char, trans: *const c_char, diag: *const c_char, n: *const I, a: *const f64, lda: *const I, x: *mut f64, incx: *const I) [uplo_len, trans_len, diag_len];
    zpotrf(uplo: *const c_char, n: *const I, a: *mut Complex64, lda: *const I, info: *mut I) [uplo_len];
    dsyevd(jobz: *const c_char, uplo: *const c_char, n: *const I, a: *mut f64, lda: *const I, w: *mut f64, work: *mut f64, lwork: *const I, iwork: *mut I, liwork: *const I, info: *mut I) [jobz_len, uplo_len];
    zheevd(jobz: *const c_char, uplo: *const c_char, n: *const I, a: *mut Complex64, lda: *const I, w: *mut f64, work: *mut Complex64, lwork: *const I, rwork: *mut f64, lrwork: *const I, iwork: *mut I, liwork: *const I, info: *mut I) [jobz_len, uplo_len];
    dgemm(transa: *const c_char, transb: *const c_char, m: *const I, n: *const I, k: *const I, alpha: *const f64, a: *const f64, lda: *const I, b: *const f64, ldb: *const I, beta: *const f64, c: *mut f64, ldc: *const I) [transa_len, transb_len];
    zgemm(transa: *const c_char, transb: *const c_char, m: *const I, n: *const I, k: *const I, alpha: *const Complex64, a: *const Complex64, lda: *const I, b: *const Complex64, ldb: *const I, beta: *const Complex64, c: *mut Complex64, ldc: *const I) [transa_len, transb_len];
    dgesdd(jobz: *const c_char, m: *const I, n: *const I, a: *mut f64, lda: *const I, s: *mut f64, u: *mut f64, ldu: *const I, vt: *mut f64, ldvt: *const I, work: *mut f64, lwork: *const I, iwork: *mut I, info: *mut I) [jobz_len];
    zgesdd(jobz: *const c_char, m: *const I, n: *const I, a: *mut Complex64, lda: *const I, s: *mut f64, u: *mut Complex64, ldu: *const I, vt: *mut Complex64, ldvt: *const I, work: *mut Complex64, lwork: *const I, rwork: *mut f64, iwork: *mut I, info: *mut I) [jobz_len];
}

// These pointers name functions, never host-owned mutable data. The host keeps
// the code loaded for the library lifetime and guarantees its calling contract.
unsafe impl Sync for HermiferroLapackTable {}
unsafe impl Send for HermiferroLapackTable {}

#[cfg(all(feature = "ffi", not(feature = "native-lapack")))]
static HOST: OnceLock<HermiferroLapackTable> = OnceLock::new();

#[cfg(feature = "ffi")]
/// The installer guarantees the ABI and lifetime of each supplied function.
pub(crate) unsafe fn register(table: HermiferroLapackTable) -> bool {
    if !table.valid() {
        return false;
    }
    #[cfg(not(feature = "native-lapack"))]
    {
        HOST.set(table).is_ok()
    }
    #[cfg(feature = "native-lapack")]
    {
        false
    }
}

#[cfg(all(feature = "native-lapack", target_os = "linux", target_env = "gnu"))]
fn openblas_lp64() -> bool {
    unsafe extern "C" {
        fn openblas_get_config() -> *const c_char;
    }
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let p = unsafe { openblas_get_config() };
        !p.is_null()
            && !unsafe { std::ffi::CStr::from_ptr(p) }
                .to_bytes()
                .windows(b"USE64BITINT".len())
                .any(|part| part == b"USE64BITINT")
    })
}

fn backend() -> Option<&'static HermiferroLapackTable> {
    #[cfg(feature = "native-lapack")]
    {
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if !openblas_lp64() {
            return None;
        }
        Some(&linked::TABLE)
    }
    #[cfg(all(feature = "ffi", not(feature = "native-lapack")))]
    {
        HOST.get()
    }
    #[cfg(not(any(feature = "ffi", feature = "native-lapack")))]
    {
        None
    }
}

#[cfg(feature = "ffi")]
pub(crate) fn active() -> bool {
    backend().is_some()
}

pub(crate) fn dense_schur_backend() -> String {
    let Some(table) = backend().filter(|t| !t.dpotrf.is_null() && !t.dpotrs.is_null()) else {
        return "colmat-0.34.0".into();
    };
    if cfg!(feature = "native-lapack") {
        format!("{}+dpotrs", crate::linalg::cholesky_backend())
    } else if table.int_width == 8 {
        "host-ilp64-dpotrf+dpotrs".into()
    } else {
        "host-lp64-dpotrf+dpotrs".into()
    }
}

pub(crate) fn blas_backend(hermitian: bool) -> &'static str {
    let Some(table) = backend() else {
        return "colmat-0.34.0";
    };
    if !cfg!(feature = "native-lapack") {
        return if table.int_width == 8 {
            "colmat-0.34.0+host-ilp64-lapack"
        } else {
            "colmat-0.34.0+host-lp64-lapack"
        };
    }
    // Keep the linked provider's historical labels for existing clients.
    if !hermitian {
        "colmat-0.34.0"
    } else if cfg!(target_os = "macos") {
        "colmat-0.34.0+accelerate-lp64-zheevd"
    } else {
        "colmat-0.34.0+openblas-lp64-zheevd"
    }
}

fn selected(
    kernel: impl FnOnce(&HermiferroLapackTable) -> *const c_void,
) -> Option<&'static HermiferroLapackTable> {
    backend().filter(|t| {
        (t.concurrent_safe != 0 || !crate::parallel::in_parallel_scope()) && !kernel(t).is_null()
    })
}

pub(crate) fn has_dgemm() -> bool {
    selected(|t| t.dgemm).is_some()
}

macro_rules! with_integer {
    ($table:ident, |$i:ident| $body:block) => {
        if $table.int_width == 4 {
            type $i = i32;
            $body
        } else {
            type $i = i64;
            $body
        }
    };
}

mod workspace;

const LOWER: c_char = b'L' as c_char;
fn dimension_error() -> Error {
    Error::new("invalid BLAS/LAPACK dimension or stride")
}

// MatRef/MatMut establish the addressable span, including column padding.
fn leading<T>(a: MatRef<'_, T>) -> Result<usize> {
    if a.nrows() == 0 || a.row_stride() != 1 || a.col_stride() < a.nrows() as isize {
        return Err(dimension_error());
    }
    Ok(a.col_stride() as usize)
}

fn operand<T>(a: MatRef<'_, T>, conjugate: bool) -> Option<(c_char, usize)> {
    if !conjugate && let Ok(ld) = leading(a) {
        return Some((b'N' as c_char, ld));
    }
    let ld = leading(a.transpose()).ok()?;
    Some((if conjugate { b'C' } else { b'T' } as c_char, ld))
}

pub(crate) trait DenseScalar: ComplexField<Real = f64> + Copy + Default {
    fn has_potrf() -> bool;
    fn potrf(a: MatMut<'_, Self>) -> Result<Option<bool>>;
    fn gemm(
        out: MatMut<'_, Self>,
        a: MatRef<'_, Self>,
        conj_a: bool,
        b: MatRef<'_, Self>,
        conj_b: bool,
    ) -> Option<()>;
    fn eigen(w: &mut EigenWorkspace<Self>, n: usize, matrix: &[Self], vectors: bool) -> Option<()>;
    fn svd(w: &mut SvdWorkspace<Self>, n: usize, matrix: &[Self]) -> Option<()>;
}

macro_rules! dense_kernels {
    ($t:ty, $potrf:ident, $gemm:ident, $evd:ident, $svd:ident) => {
        pub(crate) fn $potrf(a: MatMut<'_, $t>) -> Result<Option<bool>> {
            let Some(t) = selected(|t| t.$potrf) else {
                return Ok(None);
            };
            let ld = leading(a.as_ref())?;
            if a.nrows() != a.ncols() {
                return Err(dimension_error());
            }
            with_integer!(t, |I| {
                let n = I::try_from(a.nrows()).map_err(|_| dimension_error())?;
                let ld = I::try_from(ld).map_err(|_| dimension_error())?;
                let mut info = 0;
                unsafe {
                    raw::$potrf(t, &LOWER, &n, a.as_ptr_mut(), &ld, &mut info);
                }
                if info < 0 {
                    Err(Error::new(format!(
                        "LAPACK POTRF invalid argument {}",
                        -i128::from(info)
                    )))
                } else {
                    Ok(Some(info == 0))
                }
            })
        }
        fn $gemm(
            out: MatMut<'_, $t>,
            a: MatRef<'_, $t>,
            conj_a: bool,
            b: MatRef<'_, $t>,
            conj_b: bool,
        ) -> Option<()> {
            let t = selected(|t| t.$gemm)?;
            if out.shape() != (a.nrows(), b.ncols())
                || a.ncols() != b.nrows()
                || out.ncols() == 0
                || a.ncols() == 0
            {
                return None;
            }
            let (ta, lda) = operand(a, conj_a)?;
            let (tb, ldb) = operand(b, conj_b)?;
            let ldc = leading(out.as_ref()).ok()?;
            with_integer!(t, |I| {
                let [m, n, k, lda, ldb, ldc] =
                    [out.nrows(), out.ncols(), a.ncols(), lda, ldb, ldc].map(I::try_from);
                unsafe {
                    raw::$gemm(
                        t,
                        &ta,
                        &tb,
                        &m.ok()?,
                        &n.ok()?,
                        &k.ok()?,
                        &<$t>::one_impl(),
                        a.as_ptr(),
                        &lda.ok()?,
                        b.as_ptr(),
                        &ldb.ok()?,
                        &<$t>::zero_impl(),
                        out.as_ptr_mut(),
                        &ldc.ok()?,
                    );
                }
                Some(())
            })
        }

        impl DenseScalar for $t {
            fn has_potrf() -> bool {
                selected(|t| t.$potrf).is_some()
            }
            fn potrf(a: MatMut<'_, Self>) -> Result<Option<bool>> {
                $potrf(a)
            }
            fn gemm(
                out: MatMut<'_, Self>,
                a: MatRef<'_, Self>,
                conj_a: bool,
                b: MatRef<'_, Self>,
                conj_b: bool,
            ) -> Option<()> {
                $gemm(out, a, conj_a, b, conj_b)
            }
            fn eigen(
                w: &mut EigenWorkspace<Self>,
                n: usize,
                a: &[Self],
                vectors: bool,
            ) -> Option<()> {
                workspace::$evd(w, n, a, vectors)
            }
            fn svd(w: &mut SvdWorkspace<Self>, n: usize, a: &[Self]) -> Option<()> {
                workspace::$svd(w, n, a)
            }
        }
    };
}
dense_kernels!(f64, dpotrf, dgemm, dsyevd, dgesdd);
dense_kernels!(Complex64, zpotrf, zgemm, zheevd, zgesdd);

pub(crate) fn try_gemm<T: DenseScalar, A: Conjugate<Canonical = T>, B: Conjugate<Canonical = T>>(
    out: MatMut<'_, T>,
    a: MatRef<'_, A>,
    b: MatRef<'_, B>,
) -> bool {
    T::gemm(
        out,
        a.canonical(),
        !A::IS_CANONICAL,
        b.canonical(),
        !B::IS_CANONICAL,
    )
    .is_some()
}

pub(crate) fn dpotrs(a: MatRef<'_, f64>, b: MatMut<'_, f64>) -> Result<bool> {
    let Some(t) = selected(|t| t.dpotrs) else {
        return Ok(false);
    };
    let lda = leading(a)?;
    let ldb = leading(b.as_ref())?;
    if a.nrows() != a.ncols() || a.nrows() != b.nrows() {
        return Err(dimension_error());
    }
    if b.ncols() == 0 {
        return Ok(true);
    }
    with_integer!(t, |I| {
        let [n, nrhs, lda, ldb] = [a.nrows(), b.ncols(), lda, ldb].map(I::try_from);
        let conv = |_| dimension_error();
        let mut info = 0;
        unsafe {
            raw::dpotrs(
                t,
                &LOWER,
                &n.map_err(conv)?,
                &nrhs.map_err(conv)?,
                a.as_ptr(),
                &lda.map_err(conv)?,
                b.as_ptr_mut(),
                &ldb.map_err(conv)?,
                &mut info,
            );
        }
        if info != 0 {
            Err(Error::new(format!("LAPACK DPOTRS failed with INFO={info}")))
        } else {
            Ok(true)
        }
    })
}

pub(crate) fn dtrsv(a: MatRef<'_, f64>, x: &mut [f64], transpose: bool) -> Result<bool> {
    let Some(t) = selected(|t| t.dtrsv) else {
        return Ok(false);
    };
    let ld = leading(a)?;
    if a.nrows() != a.ncols() || a.nrows() != x.len() {
        return Err(dimension_error());
    }
    with_integer!(t, |I| {
        let n = I::try_from(x.len()).map_err(|_| dimension_error())?;
        let ld = I::try_from(ld).map_err(|_| dimension_error())?;
        let trans = if transpose { b'T' } else { b'N' } as c_char;
        unsafe {
            raw::dtrsv(
                t,
                &LOWER,
                &trans,
                &(b'N' as c_char),
                &n,
                a.as_ptr(),
                &ld,
                x.as_mut_ptr(),
                &1,
            );
        }
        Ok(true)
    })
}

#[cfg(all(test, feature = "native-lapack"))]
mod native_tests {
    use super::*;
    use colmat::{Mat, Par, Side};

    fn complex<T: DenseScalar>(value: T) -> Complex64 {
        Complex64::new(T::real_part_impl(&value), T::imag_part_impl(&value))
    }

    fn check_vectors<T: DenseScalar>(actual: MatRef<'_, T>, expected: MatRef<'_, T>) {
        // Both algorithms may choose a different unit phase for each column.
        for j in 0..actual.ncols() {
            let pivot = (0..actual.nrows())
                .max_by(|&i, &k| {
                    T::abs_impl(&expected[(i, j)]).total_cmp(&T::abs_impl(&expected[(k, j)]))
                })
                .unwrap();
            let ratio = complex(actual[(pivot, j)]) / complex(expected[(pivot, j)]);
            let phase = ratio / ratio.norm();
            for i in 0..actual.nrows() {
                assert!(
                    (complex(actual[(i, j)]) - phase * complex(expected[(i, j)])).norm() <= 1e-11
                );
            }
        }
    }

    fn check_kernels<T: DenseScalar>(value: impl Fn(f64, f64) -> T) {
        let n = 17;
        let a = Mat::from_fn(n, n, |i, j| {
            value(
                if i == j {
                    2. + (i as f64) / 3.
                } else {
                    ((i * 7 + j * 3) % 13) as f64 / 83.
                },
                ((i * 2 + j * 5) % 11) as f64 / 97.,
            )
        });
        let gram = &a * a.adjoint();
        let mut lower = gram.clone();
        let chol = gram.llt(Side::Lower, Par::Seq).unwrap();
        assert_eq!(T::potrf(lower.as_mut()).unwrap(), Some(true));
        for j in 0..n {
            for i in j..n {
                assert!((complex(lower[(i, j)]) - complex(chol.L()[(i, j)])).norm() <= 1e-11);
            }
        }

        let mut product = Mat::zeros(n, n);
        let left = a.as_ref().subcols(1, 9);
        let right = a.as_ref().subcols(3, 9);
        for adjoint in [false, true] {
            let reference = if adjoint {
                assert!(try_gemm(product.as_mut(), left, right.adjoint()));
                left * right.adjoint()
            } else {
                assert!(try_gemm(product.as_mut(), left, right.transpose()));
                left * right.transpose()
            };
            assert!((&product - reference).norm_max() <= 1e-11);
        }
        assert!(try_gemm(product.as_mut(), a.adjoint(), a.as_ref()));
        assert!((&product - a.adjoint() * &a).norm_max() <= 1e-11);

        let compact = |m: &Mat<T>| -> Vec<T> {
            (0..m.ncols())
                .flat_map(|j| m.col_as_slice(j).iter().copied())
                .collect()
        };
        let mut input = compact(&gram);
        for j in 0..n {
            input[j * n..j * n + j].fill(T::nan_impl());
        }
        let reference = gram.self_adjoint_eigen(Side::Lower, Par::Seq).unwrap();
        let mut eig = EigenWorkspace::default();
        for _ in 0..2 {
            for (j, &v) in eig.values(n, &input).unwrap().iter().enumerate() {
                assert!((v - complex(reference.S().column_vector()[j]).re).abs() <= 1e-11);
            }
        }
        let (values, u) = eig.eigenvectors(n, &input).unwrap();
        for (j, &v) in values.iter().enumerate() {
            assert!((v - complex(reference.S().column_vector()[j]).re).abs() <= 1e-11);
        }
        check_vectors(u, reference.U());
        input[1] = T::nan_impl();
        assert!(eig.values(n, &input).is_none());

        let mut svd = SvdWorkspace::default();
        let reference = a.thin_svd(Par::Seq).unwrap();
        let (s, u, vt) = svd.decompose(n, &compact(&a)).unwrap();
        check_vectors(u, reference.U());
        check_vectors(vt.adjoint().to_owned().as_ref(), reference.V());
        let us = Mat::from_fn(n, n, |i, j| T::mul_real_impl(&u[(i, j)], &s[j]));
        assert!((us * vt - &a).norm_max() <= 1e-11);
        for (j, &v) in s.iter().enumerate() {
            assert!((v - complex(reference.S().column_vector()[j]).re).abs() <= 1e-11);
        }
    }

    #[test]
    fn real_dense_kernels_match_colmat() {
        check_kernels(|re, _| re);
    }
    #[test]
    fn complex_dense_kernels_match_colmat() {
        check_kernels(Complex64::new);
    }
}

#[cfg(all(test, feature = "ffi"))]
mod registration_tests {
    use super::*;
    use crate::ffi::{
        hermiferro_has_native_lapack as active, hermiferro_register_lapack as install,
    };

    // Use negative INFO to expose a mismatched width, flag, dimension or hidden length.
    unsafe extern "C" fn potrf64(
        u: *const c_char,
        n: *const i64,
        a: *mut f64,
        ld: *const i64,
        info: *mut i64,
        len: usize,
    ) {
        unsafe {
            *info = if *u != LOWER || *n != 1 || *ld < *n || len != 1 {
                -2
            } else if *a < 0. {
                1
            } else {
                *a = (*a).sqrt();
                0
            };
        }
    }
    unsafe extern "C" fn potrf32(
        u: *const c_char,
        n: *const i32,
        a: *mut f64,
        ld: *const i32,
        info: *mut i32,
    ) {
        unsafe {
            *info = if *u != LOWER || *n != 1 || *ld < *n {
                -2
            } else if *a < 0. {
                1
            } else {
                *a = (*a).sqrt();
                0
            };
        }
    }

    #[test]
    fn host_table_validation_and_dispatch() {
        const CHILD: &str = "HERMIFERRO_TEST_LAPACK_INTEGER_BYTES";
        let mut table = HermiferroLapackTable {
            struct_size: size_of::<HermiferroLapackTable>(),
            int_width: 4,
            dpotrf: potrf32 as *const c_void,
            ..Default::default()
        };
        unsafe {
            assert_eq!(install(std::ptr::null()), 0);
            let short = size_of::<usize>();
            assert_eq!(install((&raw const short).cast()), 0);
            for invalid in [
                HermiferroLapackTable {
                    int_width: 16,
                    ..table
                },
                HermiferroLapackTable {
                    trailing_char_len: 2,
                    ..table
                },
                HermiferroLapackTable {
                    concurrent_safe: 2,
                    ..table
                },
                HermiferroLapackTable {
                    dpotrf: std::ptr::null(),
                    ..table
                },
            ] {
                assert_eq!(install(&invalid), 0);
            }
        }
        if cfg!(feature = "native-lapack") {
            assert_eq!(active(), 1);
            assert_eq!(unsafe { install(&table) }, 0);
            return;
        }
        let Ok(width) = std::env::var(CHILD) else {
            // Registration is process-wide and permanent. Isolate each ABI
            // so other tests can continue to exercise the portable default.
            for width in ["4", "8"] {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "blas_lapack::registration_tests::host_table_validation_and_dispatch",
                    ])
                    .env(CHILD, width)
                    .status()
                    .unwrap();
                assert!(status.success());
            }
            return;
        };
        if width == "8" {
            table.int_width = 8;
            table.trailing_char_len = 1;
            table.dpotrf = potrf64 as *const c_void;
        } else {
            table.concurrent_safe = 1;
        }
        assert_eq!(active(), 0);
        assert_eq!(unsafe { install(&table) }, 1);
        assert_eq!(active(), 1);
        assert_eq!(unsafe { install(&table) }, 0);
        let mut a = colmat::Mat::from_fn(1, 1, |_, _| 9.);
        {
            let _outer = crate::parallel::enter_parallel_scope();
            {
                let _inner = crate::parallel::enter_parallel_scope();
            }
            let mut inside = a.clone();
            assert_eq!(
                dpotrf(inside.as_mut()).unwrap(),
                (width == "4").then_some(true)
            );
            assert_eq!(inside[(0, 0)], if width == "4" { 3. } else { 9. });
        }
        {
            let mut panel = colmat::Mat::zeros(4, 4);
            crate::parallel::dense_columns(&mut panel, 2, |_, _| {
                let mut inside = a.clone();
                assert_eq!(dpotrf(inside.as_mut())?, (width == "4").then_some(true));
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(dpotrf(a.as_mut()).unwrap(), Some(true));
        assert_eq!(a[(0, 0)], 3.);
        // The missing solve kernels transparently use colmat.
        let factor = crate::linalg::SpdFactor::new(&colmat::Mat::from_fn(1, 1, |_, _| 9.)).unwrap();
        assert_eq!(factor.solve(&[18.]).unwrap(), [2.]);
        a[(0, 0)] = -1.;
        assert_eq!(dpotrf(a.as_mut()).unwrap(), Some(false));
        let mut wrong = colmat::Mat::identity(2, 2);
        assert!(
            dpotrf(wrong.as_mut())
                .unwrap_err()
                .to_string()
                .contains("invalid argument 2")
        );
    }
}
