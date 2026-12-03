//! Symmetric cone product for the native SDP IPM:
//! `Zero`, `Nonnegative`, `SecondOrder`, `RealPsd`, and `HermitianPsd`.
pub(crate) mod hermitian_psd;
pub(crate) mod real_psd;
pub(crate) mod soc;

pub(crate) use hermitian_psd::{HermitianEigenChecker, HermitianPsdCone};
pub use real_psd::RealPsdCone;
pub(crate) use real_psd::triangular_number;
pub use soc::SecondOrderCone;
pub(crate) use soc::soc_violation;

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use std::ops::Range;

/// The cap test overwrites one cone-owned matrix and reuses this LLT workspace.
struct StepCholesky<T> {
    scratch: MemBuffer,
    backup: Vec<T>,
}
impl<T: crate::blas_lapack::DenseScalar> StepCholesky<T> {
    fn new(side: usize) -> Self {
        Self {
            scratch: MemBuffer::new(cholesky_in_place_scratch::<T>(
                side,
                colmat::Par::Seq.shape(),
                Default::default(),
            )),
            backup: Vec::new(),
        }
    }

    fn native(&mut self, n: usize, a: &mut [T]) -> Option<bool> {
        if n < 16 || !T::has_potrf() {
            return None;
        }
        self.backup.resize(a.len(), T::default());
        // Only the lower triangle is initialized by the cap test.
        for (j, (src, dst)) in a
            .chunks_exact(n)
            .zip(self.backup.chunks_exact_mut(n))
            .enumerate()
        {
            dst[j..].copy_from_slice(&src[j..]);
        }
        match T::potrf(colmat::MatMut::from_column_major_slice_mut(a, n, n)) {
            Ok(Some(true)) if Self::valid(n, a) => return Some(true),
            Ok(Some(false)) => return Some(false),
            _ => {}
        }
        for (j, (dst, src)) in a
            .chunks_exact_mut(n)
            .zip(self.backup.chunks_exact(n))
            .enumerate()
        {
            dst[j..].copy_from_slice(&src[j..]);
        }
        None
    }
    fn valid(n: usize, a: &[T]) -> bool {
        a.chunks_exact(n).enumerate().all(|(j, col)| {
            T::real_part_impl(&col[j]) > 0.0 && col[j..].iter().all(T::is_finite_impl)
        })
    }
    fn positive(&mut self, side: usize, a: &mut [T]) -> bool {
        if let Some(spd) = self.native(side, a) {
            return spd;
        }
        cholesky_in_place(
            colmat::MatMut::from_column_major_slice_mut(a, side, side),
            Default::default(),
            colmat::Par::Seq,
            MemStack::new(&mut self.scratch),
            Default::default(),
        )
        .is_ok()
            && Self::valid(side, a)
    }
    fn scaling_factor(&mut self, n: usize, a: &mut [T], par: colmat::Par<'_>) -> Option<()> {
        match self.native(n, a) {
            Some(true) => {}
            other => {
                if other == Some(false) {
                    for (j, (dst, src)) in a
                        .chunks_exact_mut(n)
                        .zip(self.backup.chunks_exact(n))
                        .enumerate()
                    {
                        dst[j..].copy_from_slice(&src[j..]);
                    }
                }
                let chol = colmat::MatRef::from_column_major_slice(a, n, n)
                    .llt(colmat::Side::Lower, par)
                    .ok()?;
                let l = chol.L();
                for (j, col) in a.chunks_exact_mut(n).enumerate() {
                    for i in j..n {
                        col[i] = l[(i, j)];
                    }
                }
            }
        }
        for (j, col) in a.chunks_exact_mut(n).enumerate() {
            col[..j].fill(T::default());
        }
        Some(())
    }
}

/// Form the NT factors from S and Z. On success the three matrix buffers
/// contain R^-1, G = R R^H, and R. Callers can install all three by swapping.
#[allow(clippy::too_many_arguments)]
fn nt_scaling<T: crate::blas_lapack::DenseScalar>(
    n: usize,
    s_to_inverse: &mut [T],
    z_to_g: &mut [T],
    r: &mut [T],
    lambda: &mut [f64],
    inv_sqrt: &mut [f64],
    chol: &mut StepCholesky<T>,
    svd: &mut crate::blas_lapack::SvdWorkspace<T>,
    mut par: colmat::Par<'_>,
) -> Option<()> {
    use crate::linalg::dense_product;
    use colmat::{MatMut, MatRef};
    chol.scaling_factor(n, s_to_inverse, par.reborrow())?;
    chol.scaling_factor(n, z_to_g, par.reborrow())?;
    let ls = MatRef::from_column_major_slice(s_to_inverse, n, n);
    let lz = MatRef::from_column_major_slice(z_to_g, n, n);
    dense_product(
        MatMut::from_column_major_slice_mut(r, n, n),
        lz.adjoint(),
        ls,
        par.reborrow(),
    );
    let portable;
    let u = if n >= 24
        && let Some((s, u, vt)) = svd.decompose(n, r)
        && s.iter().all(|&v| v > 0.)
    {
        lambda.copy_from_slice(s);
        dense_product(
            MatMut::from_column_major_slice_mut(r, n, n),
            ls,
            vt.adjoint(),
            par.reborrow(),
        );
        u
    } else {
        portable = MatRef::from_column_major_slice(r, n, n)
            .thin_svd(par.reborrow())
            .ok()?;
        let s = portable.S().column_vector();
        for (i, v) in lambda.iter_mut().enumerate() {
            *v = T::real_part_impl(&s[i]);
        }
        dense_product(
            MatMut::from_column_major_slice_mut(r, n, n),
            ls,
            portable.V(),
            par.reborrow(),
        );
        portable.U()
    };
    for (scale, &s) in inv_sqrt.iter_mut().zip(&*lambda) {
        if !s.is_finite() || s <= 0. {
            return None;
        }
        *scale = s.sqrt().recip();
    }
    dense_product(
        MatMut::from_column_major_slice_mut(s_to_inverse, n, n),
        u.adjoint(),
        lz.adjoint(),
        par.reborrow(),
    );
    for (col, &scale) in r.chunks_exact_mut(n).zip(&*inv_sqrt) {
        for v in col {
            *v = T::mul_real_impl(v, &scale);
        }
    }
    for col in s_to_inverse.chunks_exact_mut(n) {
        for (v, scale) in col.iter_mut().zip(&*inv_sqrt) {
            *v = T::mul_real_impl(v, scale);
        }
    }
    let factor = MatRef::from_column_major_slice(r, n, n);
    crate::linalg::hermitian_product(
        MatMut::from_column_major_slice_mut(z_to_g, n, n),
        factor,
        factor.adjoint(),
        par,
    );
    r.iter()
        .chain(&*s_to_inverse)
        .chain(&*z_to_g)
        .all(T::is_finite_impl)
        .then_some(())
}

/// Spectral part of the Gondzio correction, U (D - clamp(D)) U^H.
#[allow(clippy::too_many_arguments)]
fn spectral_shift<T: crate::blas_lapack::DenseScalar>(
    n: usize,
    matrix: &[T],
    bounds: (f64, f64),
    eigen: &mut crate::blas_lapack::EigenWorkspace<T>,
    scratch: &mut [T],
    output: &mut [T],
    mut par: colmat::Par<'_>,
) -> bool {
    use colmat::{MatMut, MatRef};
    let mut project =
        |u: MatRef<'_, T>, values: &mut dyn Iterator<Item = f64>, par: colmat::Par<'_>| {
            let mut active: Vec<(usize, f64)> = Vec::new();
            for (j, value) in values.enumerate() {
                if !value.is_finite() {
                    return false;
                }
                let delta = value - value.clamp(bounds.0, bounds.1);
                if delta != 0.0 {
                    active.push((j, delta));
                }
            }
            let k = active.len();
            if k == 0 {
                output.fill(T::default());
                return true;
            }
            if k * 2 <= n {
                let (lhs_buf, rhs_rest) = scratch.split_at_mut(k * n);
                let rhs_buf = &mut rhs_rest[..k * n];
                for (col, &(j, delta)) in active.iter().enumerate() {
                    let lhs_col = &mut lhs_buf[col * n..(col + 1) * n];
                    let rhs_col = &mut rhs_buf[col * n..(col + 1) * n];
                    for i in 0..n {
                        let uij = u[(i, j)];
                        lhs_col[i] = T::mul_real_impl(&uij, &delta);
                        rhs_col[i] = uij;
                    }
                }
                crate::linalg::hermitian_product(
                    MatMut::from_column_major_slice_mut(output, n, n),
                    MatRef::from_column_major_slice(lhs_buf, n, k),
                    MatRef::from_column_major_slice(rhs_buf, n, k).adjoint(),
                    par,
                );
            } else {
                scratch.fill(T::default());
                for &(j, delta) in &active {
                    for (i, dst) in scratch[j * n..(j + 1) * n].iter_mut().enumerate() {
                        *dst = T::mul_real_impl(&u[(i, j)], &delta);
                    }
                }
                crate::linalg::hermitian_product(
                    MatMut::from_column_major_slice_mut(output, n, n),
                    MatRef::from_column_major_slice(scratch, n, n),
                    u.adjoint(),
                    par,
                );
            }
            true
        };
    if (!T::IS_REAL || n >= 8)
        && let Some((values, u)) = eigen.eigenvectors(n, matrix)
    {
        return project(u, &mut values.iter().copied(), par);
    }
    let Ok(eig) = MatRef::from_column_major_slice(matrix, n, n)
        .self_adjoint_eigen(colmat::Side::Lower, par.reborrow())
    else {
        return false;
    };
    let values = eig.S().column_vector();
    project(
        eig.U(),
        &mut (0..n).map(|i| T::real_part_impl(&values[i])),
        par,
    )
}

/// Specification of one primitive cone in a canonical SDP problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConeSpec {
    /// Zero cone (equality constraints).
    Zero(usize),
    /// Nonnegative orthant.
    Nonnegative(usize),
    /// Second-order (Lorentz) cone of dimension `d` (`t >= ||u||_2`).
    SecondOrder(usize),
    /// Real symmetric PSD cone of order `n` (packed upper triangle `n(n+1)/2`).
    RealPsd(usize),
    /// Complex Hermitian PSD cone of order `n` (packed real/imag `n^2`).
    HermitianPsd(usize),
}

impl ConeSpec {
    pub(crate) fn nvars(self) -> usize {
        match self {
            Self::Zero(d) | Self::Nonnegative(d) | Self::SecondOrder(d) => d,
            Self::RealPsd(n) => triangular_number(n),
            Self::HermitianPsd(n) => n * n,
        }
    }
}

/// Collapse consecutive `Zero` or `Nonnegative` cones and drop zero-dimensional entries.
pub(crate) fn collapse_cones(specs: &[ConeSpec]) -> Vec<ConeSpec> {
    let mut out: Vec<ConeSpec> = Vec::with_capacity(specs.len());
    for &spec in specs {
        if spec.nvars() == 0 {
            continue;
        }
        match (out.last_mut(), spec) {
            (Some(ConeSpec::Zero(a)), ConeSpec::Zero(b)) => *a += b,
            (Some(ConeSpec::Nonnegative(a)), ConeSpec::Nonnegative(b)) => *a += b,
            _ => out.push(spec),
        }
    }
    out
}

pub(crate) struct NonnegativeCone {
    dim: usize,
    w: Vec<f64>,
    lambda: Vec<f64>,
}

impl NonnegativeCone {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            w: vec![0.0; dim],
            lambda: vec![0.0; dim],
        }
    }

    pub(crate) fn numel(&self) -> usize {
        self.dim
    }

    pub(crate) fn get_hs(&self, out: &mut [f64]) {
        for (dst, &wi) in out.iter_mut().zip(&self.w) {
            *dst = wi * wi;
        }
    }
}

pub(crate) enum ConeBlock {
    Zero(usize),
    Nonnegative(NonnegativeCone),
    SecondOrder(SecondOrderCone),
    RealPsd(RealPsdCone),
    HermitianPsd(HermitianPsdCone),
}

impl ConeBlock {
    pub(crate) fn degree(&self) -> usize {
        match self {
            Self::Zero(_) => 0,
            Self::Nonnegative(c) => c.dim,
            Self::SecondOrder(c) => c.degree(),
            Self::RealPsd(c) => c.degree(),
            Self::HermitianPsd(c) => c.degree(),
        }
    }

    pub(crate) fn numel(&self) -> usize {
        match self {
            Self::Zero(d) => *d,
            Self::Nonnegative(c) => c.dim,
            Self::SecondOrder(c) => c.numel(),
            Self::RealPsd(c) => c.numel(),
            Self::HermitianPsd(c) => c.numel(),
        }
    }

    pub(crate) fn hs_is_diagonal(&self) -> bool {
        matches!(self, Self::Zero(_) | Self::Nonnegative(_))
    }

    pub(crate) fn hs_entries(&self) -> usize {
        if self.hs_is_diagonal() {
            self.numel()
        } else {
            triangular_number(self.numel())
        }
    }
}

/// Composite product of symmetric cones in contiguous row order.
pub(crate) struct CompositeCone {
    pub(crate) cones: Vec<ConeBlock>,
    pub(crate) ranges: Vec<Range<usize>>,
    degree: usize,
    numel: usize,
    groups: Vec<usize>,
}

impl CompositeCone {
    #[cfg(test)]
    pub(crate) fn new(specs: &[ConeSpec], implicit_psd: bool) -> Self {
        Self::with_threads(specs, implicit_psd, 1)
    }

    pub(crate) fn with_threads(specs: &[ConeSpec], implicit_psd: bool, threads: usize) -> Self {
        let threads = crate::parallel::worker_count(threads);
        let groups = if threads > 1 {
            crate::parallel::block_groups(
                specs.iter().map(|spec| match spec {
                    ConeSpec::RealPsd(n) | ConeSpec::HermitianPsd(n) if *n > 1 => {
                        n.saturating_pow(3)
                    }
                    _ => 0,
                }),
                threads,
            )
        } else {
            Vec::new()
        };
        let inner_threads = if groups.is_empty() { threads } else { 1 };
        let mut cones = Vec::with_capacity(specs.len());
        let mut ranges = Vec::with_capacity(specs.len());
        let mut offset = 0usize;
        let mut degree = 0usize;
        for &spec in specs {
            let mut block = match spec {
                ConeSpec::Zero(d) => ConeBlock::Zero(d),
                ConeSpec::Nonnegative(d) => ConeBlock::Nonnegative(NonnegativeCone::new(d)),
                ConeSpec::SecondOrder(d) => ConeBlock::SecondOrder(SecondOrderCone::new(d)),
                ConeSpec::RealPsd(n) => ConeBlock::RealPsd(RealPsdCone::new(n, implicit_psd)),
                ConeSpec::HermitianPsd(n) => ConeBlock::HermitianPsd(HermitianPsdCone::new(n)),
            };
            match &mut block {
                ConeBlock::RealPsd(c) => c.threads = inner_threads,
                ConeBlock::HermitianPsd(c) => c.threads = inner_threads,
                _ => {}
            }
            let len = block.numel();
            degree += block.degree();
            ranges.push(offset..offset + len);
            offset += len;
            cones.push(block);
        }
        Self {
            cones,
            ranges,
            degree,
            numel: offset,
            groups,
        }
    }

    /// Each worker owns consecutive cones and the corresponding segments of
    /// every output. Input ranges remain in the original row coordinates.
    fn fold_blocks<const N: usize, T: Send + Sync + Copy>(
        &mut self,
        mut outputs: [&mut [f64]; N],
        initial: T,
        combine: impl Fn(T, T) -> T,
        op: impl Fn(T, &mut ConeBlock, Range<usize>, [&mut [f64]; N]) -> T + Sync,
    ) -> T {
        let run =
            |cones: &mut [ConeBlock], ranges: &[Range<usize>], mut outputs: [&mut [f64]; N]| {
                let mut acc = initial;
                for (cone, rng) in cones.iter_mut().zip(ranges) {
                    let parts = outputs
                        .each_mut()
                        .map(|buf| buf.split_off_mut(..rng.len()).unwrap());
                    acc = op(acc, cone, rng.clone(), parts);
                }
                acc
            };
        if self.groups.is_empty() {
            return run(&mut self.cones, &self.ranges, outputs);
        }
        std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(self.groups.len() - 1);
            let mut cones = self.cones.as_mut_slice();
            let mut ranges = self.ranges.as_slice();
            for &count in &self.groups[..self.groups.len() - 1] {
                let (group, rest) = cones.split_at_mut(count);
                cones = rest;
                let (rows, rest) = ranges.split_at(count);
                ranges = rest;
                let width = rows[count - 1].end - rows[0].start;
                let parts = outputs
                    .each_mut()
                    .map(|buf| buf.split_off_mut(..width).unwrap());
                let run = &run;
                workers.push(scope.spawn(move || {
                    let _scope = crate::parallel::enter_parallel_scope();
                    run(group, rows, parts)
                }));
            }
            let _scope = crate::parallel::enter_parallel_scope();
            let tail = run(cones, ranges, outputs);
            workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .fold(tail, combine)
        })
    }

    pub(crate) fn degree(&self) -> usize {
        self.degree
    }

    pub(crate) fn numel(&self) -> usize {
        self.numel
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, ConeBlock> {
        self.cones.iter()
    }

    pub(crate) fn rectify_equilibration(&self, delta: &mut [f64], e: &[f64]) -> bool {
        let mut any = false;
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let d = &mut delta[rng.clone()];
            let es = &e[rng.clone()];
            let changed = match cone {
                ConeBlock::Zero(_) | ConeBlock::Nonnegative(_) => {
                    d.fill(1.0);
                    false
                }
                ConeBlock::SecondOrder(c) => c.rectify_equilibration(d, es),
                ConeBlock::RealPsd(c) => c.rectify_equilibration(d, es),
                ConeBlock::HermitianPsd(c) => c.rectify_equilibration(d, es),
            };
            any |= changed;
        }
        any
    }

    pub(crate) fn margins(&mut self, z: &[f64]) -> (f64, f64) {
        let mut min_margin = f64::MAX;
        let mut pos_margin = 0.0;
        for (cone, rng) in self.cones.iter_mut().zip(&self.ranges) {
            let zs = &z[rng.clone()];
            let (a, b) = match cone {
                ConeBlock::Zero(_) => (f64::MAX, 0.0),
                ConeBlock::Nonnegative(_) => {
                    let mut mn = f64::INFINITY;
                    let mut ps = 0.0;
                    for &v in zs {
                        mn = mn.min(v);
                        ps += v.max(0.0);
                    }
                    (mn, ps)
                }
                ConeBlock::SecondOrder(c) => c.margins(zs),
                ConeBlock::RealPsd(c) => c.margins(zs),
                ConeBlock::HermitianPsd(c) => c.margins(zs),
            };
            if a.is_nan() || b.is_nan() {
                return (f64::NAN, f64::NAN);
            }
            min_margin = min_margin.min(a);
            pos_margin += b;
        }
        (min_margin, pos_margin)
    }

    pub(crate) fn scaled_unit_shift(&self, z: &mut [f64], alpha: f64, primal: bool) {
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let zs = &mut z[rng.clone()];
            match cone {
                ConeBlock::Zero(_) => {
                    if primal {
                        zs.fill(0.0);
                    }
                }
                ConeBlock::Nonnegative(_) => {
                    for v in zs {
                        *v += alpha;
                    }
                }
                ConeBlock::SecondOrder(c) => c.scaled_unit_shift(zs, alpha),
                ConeBlock::RealPsd(c) => c.scaled_unit_shift(zs, alpha),
                ConeBlock::HermitianPsd(c) => c.scaled_unit_shift(zs, alpha),
            }
        }
    }

    pub(crate) fn set_identity_scaling(&mut self) {
        for cone in &mut self.cones {
            match cone {
                ConeBlock::Zero(_) => {}
                ConeBlock::Nonnegative(c) => c.w.fill(1.0),
                ConeBlock::SecondOrder(c) => c.set_identity_scaling(),
                ConeBlock::RealPsd(c) => c.set_identity_scaling(),
                ConeBlock::HermitianPsd(c) => c.set_identity_scaling(),
            }
        }
    }

    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> bool {
        self.fold_blocks(
            [],
            true,
            |a, b| a && b,
            |ok, cone, rng, []| {
                let ss = &s[rng.clone()];
                let zs = &z[rng.clone()];
                ok && match cone {
                    ConeBlock::Zero(_) => true,
                    ConeBlock::Nonnegative(c) => {
                        let mut valid = true;
                        for ((lam, w), (&si, &zi)) in
                            c.lambda.iter_mut().zip(&mut c.w).zip(ss.iter().zip(zs))
                        {
                            if !si.is_finite() || !zi.is_finite() || si <= 0.0 || zi <= 0.0 {
                                valid = false;
                                break;
                            }
                            *lam = (si * zi).sqrt();
                            *w = (si / zi).sqrt();
                        }
                        valid
                    }
                    ConeBlock::SecondOrder(c) => c.update_scaling(ss, zs),
                    ConeBlock::RealPsd(c) => c.update_scaling(ss, zs),
                    ConeBlock::HermitianPsd(c) => c.update_scaling(ss, zs),
                }
            },
        )
    }

    pub(crate) fn get_hs(&self, hs_blocks: &mut [f64]) {
        let mut ptr = 0usize;
        for cone in &self.cones {
            let len = cone.hs_entries();
            let dst = &mut hs_blocks[ptr..ptr + len];
            match cone {
                ConeBlock::Zero(_) => dst.fill(0.0),
                ConeBlock::Nonnegative(c) => c.get_hs(dst),
                ConeBlock::SecondOrder(c) => c.get_hs(dst),
                ConeBlock::RealPsd(c) => c.get_hs(dst),
                ConeBlock::HermitianPsd(c) => c.get_hs(dst),
            }
            ptr += len;
        }
        debug_assert_eq!(ptr, hs_blocks.len());
    }

    pub(crate) fn mul_hs(&mut self, y: &mut [f64], x: &[f64]) {
        self.fold_blocks(
            [y],
            (),
            |(), ()| (),
            |(), cone, rng, [ys]| {
                let xs = &x[rng.clone()];
                match cone {
                    ConeBlock::Zero(_) => ys.fill(0.0),
                    ConeBlock::Nonnegative(c) => {
                        for (yi, (&wi, &xi)) in ys.iter_mut().zip(c.w.iter().zip(xs)) {
                            *yi = wi * (wi * xi);
                        }
                    }
                    ConeBlock::SecondOrder(c) => c.mul_hs(ys, xs),
                    ConeBlock::RealPsd(c) => c.mul_hs(ys, xs),
                    ConeBlock::HermitianPsd(c) => c.mul_hs(ys, xs),
                }
            },
        )
    }

    /// Exact nonnegative quadratic form `z^T H_s z = ||W z||_2^2`.
    pub(crate) fn quad_form_hs(&mut self, z: &[f64]) -> f64 {
        let mut total = 0.0;
        for (cone, rng) in self.cones.iter_mut().zip(&self.ranges) {
            let zs = &z[rng.clone()];
            total += match cone {
                ConeBlock::Zero(_) => 0.0,
                ConeBlock::Nonnegative(c) => {
                    c.w.iter()
                        .zip(zs)
                        .map(|(&wi, &zi)| {
                            let v = wi * zi;
                            v * v
                        })
                        .sum()
                }
                ConeBlock::SecondOrder(c) => c.quad_form_hs(zs),
                ConeBlock::RealPsd(c) => c.quad_form_hs(zs),
                ConeBlock::HermitianPsd(c) => c.quad_form_hs(zs),
            };
        }
        total
    }

    pub(crate) fn affine_ds(&self, ds: &mut [f64]) {
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let d = &mut ds[rng.clone()];
            match cone {
                ConeBlock::Zero(_) => d.fill(0.0),
                ConeBlock::Nonnegative(c) => {
                    for (di, &li) in d.iter_mut().zip(&c.lambda) {
                        *di = li * li;
                    }
                }
                ConeBlock::SecondOrder(c) => c.affine_ds(d),
                ConeBlock::RealPsd(c) => c.affine_ds(d),
                ConeBlock::HermitianPsd(c) => c.affine_ds(d),
            }
        }
    }

    pub(crate) fn combined_ds_shift(
        &mut self,
        shift: &mut [f64],
        step_z: &mut [f64],
        step_s: &mut [f64],
        sigma_mu: f64,
    ) {
        self.fold_blocks(
            [shift, step_z, step_s],
            (),
            |(), ()| (),
            |(), cone, _, [sh, dz, ds]| match cone {
                ConeBlock::Zero(_) => sh.fill(0.0),
                ConeBlock::Nonnegative(c) => {
                    for (((shi, dzi), dsi), &wi) in sh
                        .iter_mut()
                        .zip(dz.iter_mut())
                        .zip(ds.iter_mut())
                        .zip(&c.w)
                    {
                        let wz = wi * *dzi;
                        let wis = *dsi / wi;
                        *shi = wz * wis - sigma_mu;
                    }
                }
                ConeBlock::SecondOrder(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
                ConeBlock::RealPsd(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
                ConeBlock::HermitianPsd(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
            },
        )
    }

    pub(crate) fn ds_from_dz_offset(
        &mut self,
        out: &mut [f64],
        ds: &[f64],
        work: &mut [f64],
        z: &[f64],
    ) {
        self.fold_blocks(
            [out, work],
            (),
            |(), ()| (),
            |(), cone, rng, [o, w]| {
                let d = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                match cone {
                    ConeBlock::Zero(_) => o.fill(0.0),
                    ConeBlock::Nonnegative(_) => {
                        for (oi, (&di, &zi)) in o.iter_mut().zip(d.iter().zip(zs)) {
                            *oi = di / zi;
                        }
                    }
                    ConeBlock::SecondOrder(c) => c.ds_from_dz_offset(o, d, w),
                    ConeBlock::RealPsd(c) => c.ds_from_dz_offset(o, d, w),
                    ConeBlock::HermitianPsd(c) => c.ds_from_dz_offset(o, d, w),
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gondzio_rhs_shift(
        &mut self,
        out: &mut [f64],
        dz: &[f64],
        ds: &[f64],
        z: &[f64],
        s: &[f64],
        alpha: f64,
        lo: f64,
        hi: f64,
    ) -> bool {
        self.fold_blocks(
            [out],
            true,
            |a, b| a && b,
            |ok, cone, rng, [o]| {
                let dzs = &dz[rng.clone()];
                let dss = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                let ss = &s[rng.clone()];
                ok && match cone {
                    ConeBlock::Zero(_) => {
                        o.fill(0.0);
                        true
                    }
                    ConeBlock::Nonnegative(_) => {
                        let mut finite = true;
                        for i in 0..o.len() {
                            let v = (ss[i] + alpha * dss[i]) * (zs[i] + alpha * dzs[i]);
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            o[i] = v - v.clamp(lo, hi);
                        }
                        finite
                    }
                    ConeBlock::SecondOrder(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                    ConeBlock::RealPsd(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                    ConeBlock::HermitianPsd(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                }
            },
        )
    }

    pub(crate) fn step_length(
        &mut self,
        dz: &[f64],
        ds: &[f64],
        z: &[f64],
        s: &[f64],
        cap: f64,
    ) -> (f64, f64) {
        self.fold_blocks(
            [],
            (cap, cap),
            |(az, a_s), (bz, b_s)| (az.min(bz), a_s.min(b_s)),
            |(az, a_s), cone, rng, []| {
                let dzs = &dz[rng.clone()];
                let dss = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                let ss = &s[rng.clone()];
                let (lz, ls) = match cone {
                    ConeBlock::Zero(_) => (az, a_s),
                    ConeBlock::Nonnegative(_) => {
                        let mut tz = az;
                        let mut ts = a_s;
                        for i in 0..zs.len() {
                            if dzs[i] < 0.0 {
                                tz = tz.min(-zs[i] / dzs[i]);
                            }
                            if dss[i] < 0.0 {
                                ts = ts.min(-ss[i] / dss[i]);
                            }
                        }
                        (tz, ts)
                    }
                    ConeBlock::SecondOrder(c) => c.step_length(dzs, dss, zs, ss, az.min(a_s)),
                    ConeBlock::RealPsd(c) => {
                        let a = c.joint_step_length(dzs, dss, az.min(a_s));
                        (a, a)
                    }
                    ConeBlock::HermitianPsd(c) => {
                        let a = c.joint_step_length(dzs, dss, az.min(a_s));
                        (a, a)
                    }
                };
                (az.min(lz), a_s.min(ls))
            },
        )
    }
}

#[cfg(all(test, feature = "native-lapack"))]
mod scaling_test {
    use crate::blas_lapack::DenseScalar;
    use colmat::{MatRef, Par, Side};
    use num_complex::Complex64;

    pub(super) fn input(n: usize, complex: bool, dual: bool) -> Vec<f64> {
        let mut packed = Vec::new();
        for j in 0..n {
            for i in 0..j {
                let k = if dual { 5 * i + j } else { i + 7 * j };
                packed.push(((k % 11) as f64 - 5.) * 0.002);
                if complex {
                    packed.push(((k % 13) as f64 - 6.) * 0.003);
                }
            }
            packed.push(if dual {
                1.2 + j as f64 * 0.11
            } else {
                1.7 + j as f64 * 0.13
            });
        }
        packed
    }

    pub(super) fn check<T: DenseScalar>(
        s: &[T],
        z: &[T],
        lambda: &[f64],
        r: &[T],
        rinv: &[T],
        g: &[T],
    ) {
        let n = lambda.len();
        let ls = MatRef::from_column_major_slice(s, n, n)
            .llt(Side::Lower, Par::Seq)
            .unwrap();
        let lz = MatRef::from_column_major_slice(z, n, n)
            .llt(Side::Lower, Par::Seq)
            .unwrap();
        let svd = (lz.L().adjoint() * ls.L()).thin_svd(Par::Seq).unwrap();
        let mut expected_r = ls.L() * svd.V();
        let mut expected_inv = svd.U().adjoint() * lz.L().adjoint();
        for (j, &native) in lambda.iter().enumerate() {
            let sigma = T::real_part_impl(&svd.S().column_vector()[j]);
            assert!((native - sigma).abs() <= 1e-12);
            let scale = sigma.sqrt().recip();
            for i in 0..n {
                expected_r[(i, j)] = T::mul_real_impl(&expected_r[(i, j)], &scale);
                expected_inv[(j, i)] = T::mul_real_impl(&expected_inv[(j, i)], &scale);
            }
        }
        let complex = |x: &T| Complex64::new(T::real_part_impl(x), T::imag_part_impl(x));
        let expected_g = &expected_r * expected_r.adjoint();
        for j in 0..n {
            // Singular vectors have arbitrary phase. Its inverse acts on the
            // matching row of R^-1, while G is phase independent.
            let pivot = (0..n)
                .max_by(|&i, &k| {
                    T::abs_impl(&expected_r[(i, j)]).total_cmp(&T::abs_impl(&expected_r[(k, j)]))
                })
                .unwrap();
            let ratio = complex(&r[pivot + j * n]) / complex(&expected_r[(pivot, j)]);
            let phase = ratio / ratio.norm();
            for i in 0..n {
                assert!(
                    (complex(&r[i + j * n]) - phase * complex(&expected_r[(i, j)])).norm() <= 1e-12
                );
                assert!(
                    (complex(&rinv[j + i * n]) - phase.conj() * complex(&expected_inv[(j, i)]))
                        .norm()
                        <= 1e-12
                );
                assert!((complex(&g[i + j * n]) - complex(&expected_g[(i, j)])).norm() <= 1e-12);
            }
        }
    }
}
