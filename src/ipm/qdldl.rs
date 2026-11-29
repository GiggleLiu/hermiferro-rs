//! Compensated sparse quasidefinite `LDL^T` factorization with `colmat` AMD ordering.
//!
//! Uses `colmat::sparse::linalg::amd` for fill-reducing ordering and FMA + TwoProd/TwoSum
//! compensated pivot accumulation to preserve accuracy on ill-conditioned SDP KKT matrices.
use std::cmp::{max, min};

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::sparse::SymbolicSparseColMatRef;
use colmat::sparse::linalg::amd;

use super::csc::CscMatrix;

const UNKNOWN: usize = usize::MAX;

/// Sparse `LDL^T` factorization of a symmetric quasidefinite upper-triangular CSC matrix.
pub(crate) struct QdldlFactorization {
    perm: Vec<usize>,
    l: CscMatrix,
    d: Vec<f64>,
    dinv: Vec<f64>,
    triu_a: CscMatrix,
    a_to_papt: Vec<usize>,
    dsigns: Vec<i8>,
    etree: Vec<usize>,
    lnz: Vec<usize>,
    iwork: Vec<usize>,
    bwork: Vec<bool>,
    fwork: Vec<f64>,
    regularize_enable: bool,
    regularize_eps: f64,
    regularize_delta: f64,
    positive_inertia: usize,
    regularize_count: usize,
}

impl QdldlFactorization {
    /// Build a symbolic `LDL^T` factorization (AMD ordering + elimination tree + sparsity of `L`).
    pub(crate) fn new_symbolic(
        a_triu: &CscMatrix,
        dsigns: &[i8],
        regularize_enable: bool,
        regularize_eps: f64,
        regularize_delta: f64,
    ) -> Result<Self, &'static str> {
        if a_triu.m != a_triu.n || dsigns.len() != a_triu.n {
            return Err("incompatible QDLDL matrix dimensions");
        }
        let n = a_triu.n;
        if n == 0 {
            return Ok(Self {
                perm: Vec::new(),
                l: CscMatrix::spalloc(0, 0, 0),
                d: Vec::new(),
                dinv: Vec::new(),
                triu_a: CscMatrix::spalloc(0, 0, 0),
                a_to_papt: Vec::new(),
                dsigns: Vec::new(),
                etree: Vec::new(),
                lnz: Vec::new(),
                iwork: Vec::new(),
                bwork: Vec::new(),
                fwork: Vec::new(),
                regularize_enable,
                regularize_eps,
                regularize_delta,
                positive_inertia: 0,
                regularize_count: 0,
            });
        }
        for j in 0..n {
            let start = a_triu.colptr[j];
            let end = a_triu.colptr[j + 1];
            if start >= end {
                return Err("QDLDL matrix has an empty column");
            }
            for &r in &a_triu.rowval[start..end] {
                if r > j {
                    return Err("QDLDL matrix is not upper triangular");
                }
            }
        }

        let (perm, iperm) = amd_ordering(a_triu)?;
        let (triu_a, a_to_papt) = permute_symmetric(a_triu, &iperm);

        let mut perm_dsigns = vec![1_i8; n];
        permute_slice(&mut perm_dsigns, dsigns, &perm);

        let mut etree = vec![UNKNOWN; n];
        let mut lnz = vec![0usize; n];
        let mut iwork = vec![0usize; n * 3];
        let bwork = vec![false; n];
        let fwork = vec![0.0f64; n];

        compute_etree(
            n,
            &triu_a.colptr,
            &triu_a.rowval,
            &mut iwork[..n],
            &mut lnz,
            &mut etree,
        );

        let sum_lnz: usize = lnz.iter().sum();
        let l = CscMatrix::spalloc(n, n, sum_lnz);
        let d = vec![1.0f64; n];
        let dinv = vec![1.0f64; n];

        let mut this = Self {
            perm,
            l,
            d,
            dinv,
            triu_a,
            a_to_papt,
            dsigns: perm_dsigns,
            etree,
            lnz,
            iwork,
            bwork,
            fwork,
            regularize_enable,
            regularize_eps,
            regularize_delta,
            positive_inertia: 0,
            regularize_count: 0,
        };
        // Populate `L.colptr` and `L.rowval` symbolically once.
        this.factor_internal(true)?;
        Ok(this)
    }

    pub(crate) fn update_values(&mut self, indices: &[usize], values: &[f64]) {
        debug_assert_eq!(indices.len(), values.len());
        let nzval = &mut self.triu_a.nzval;
        let map = &self.a_to_papt;
        for (&idx, &val) in indices.iter().zip(values) {
            nzval[map[idx]] = val;
        }
    }

    pub(crate) fn refactor(&mut self) -> Result<(), &'static str> {
        self.factor_internal(false)
    }

    pub(crate) fn solve(&mut self, b: &mut [f64]) {
        let n = self.d.len();
        debug_assert_eq!(b.len(), n);
        if n == 0 {
            return;
        }
        let tmp = &mut self.fwork;
        permute_slice(tmp, b, &self.perm);
        lsolve(&self.l.colptr, &self.l.rowval, &self.l.nzval, tmp);
        dltsolve(
            &self.l.colptr,
            &self.l.rowval,
            &self.l.nzval,
            &self.dinv,
            tmp,
        );
        ipermute_slice(b, tmp, &self.perm);
    }

    pub(crate) fn nnz_l(&self) -> usize {
        self.l.nnz()
    }

    #[allow(dead_code)]
    pub(crate) fn positive_inertia(&self) -> usize {
        self.positive_inertia
    }

    #[allow(dead_code)]
    pub(crate) fn regularize_count(&self) -> usize {
        self.regularize_count
    }

    fn factor_internal(&mut self, logical: bool) -> Result<(), &'static str> {
        let n = self.triu_a.n;
        if n == 0 {
            return Ok(());
        }
        self.regularize_count = 0;
        let mut pos_in_d = 0usize;

        let ap = &self.triu_a.colptr;
        let ai = &self.triu_a.rowval;
        let ax = &self.triu_a.nzval;
        let lp = &mut self.l.colptr;
        let li = &mut self.l.rowval;
        let lx = &mut self.l.nzval;
        let d = &mut self.d;
        let dinv = &mut self.dinv;

        let y_markers = &mut self.bwork;
        let (y_idx, rest) = self.iwork.split_at_mut(n);
        let (elim_buf, next_colspace) = rest.split_at_mut(n);
        let y_vals = &mut self.fwork;

        lp[0] = 0;
        let mut acc = 0usize;
        for (dst, &cnt) in lp[1..].iter_mut().zip(&self.lnz) {
            acc += cnt;
            *dst = acc;
        }
        y_markers.fill(false);
        y_vals.fill(0.0);
        d.fill(0.0);
        next_colspace.copy_from_slice(&lp[..n]);

        if logical {
            lx.fill(1.0);
            d.fill(1.0);
            dinv.fill(1.0);
        } else {
            let mut d0 = 0.0;
            for idx in ap[0]..ap[1] {
                if ai[idx] == 0 {
                    d0 = ax[idx];
                    break;
                }
            }
            d[0] = d0;
            if self.regularize_enable {
                let sign = self.dsigns[0] as f64;
                if d[0] * sign < self.regularize_eps {
                    d[0] = self.regularize_delta * sign;
                    self.regularize_count += 1;
                }
            }
            if !d[0].is_finite() || d[0] == 0.0 {
                return Err("zero or non-finite pivot");
            }
            if d[0] > 0.0 {
                pos_in_d += 1;
            }
            dinv[0] = d[0].recip();
        }

        for k in 1..n {
            let mut pivot_error = 0.0f64;
            let mut nnz_y = 0usize;

            for i in ap[k]..ap[k + 1] {
                let bidx = ai[i];
                if bidx == k {
                    d[k] = ax[i];
                    continue;
                }
                y_vals[bidx] = ax[i];
                if !y_markers[bidx] {
                    y_markers[bidx] = true;
                    elim_buf[0] = bidx;
                    let mut nnz_e = 1usize;
                    let mut next = self.etree[bidx];
                    while next != UNKNOWN && next < k {
                        if y_markers[next] {
                            break;
                        }
                        y_markers[next] = true;
                        elim_buf[nnz_e] = next;
                        next = self.etree[next];
                        nnz_e += 1;
                    }
                    while nnz_e != 0 {
                        nnz_e -= 1;
                        y_idx[nnz_y] = elim_buf[nnz_e];
                        nnz_y += 1;
                    }
                }
            }

            for i in (0..nnz_y).rev() {
                let cidx = y_idx[i];
                let tmp_idx = next_colspace[cidx];

                if !logical {
                    let y_vals_cidx = y_vals[cidx];
                    let (f, l_end) = (lp[cidx], tmp_idx);
                    // SAFETY: `li` entries come from prior valid row indices `< n`, and
                    // `tmp_idx < lp[cidx + 1] <= lx.len()`.
                    unsafe {
                        for (&lxj, &lij) in lx[f..l_end].iter().zip(&li[f..l_end]) {
                            let entry = y_vals.get_unchecked_mut(lij);
                            *entry = (-lxj).mul_add(y_vals_cidx, *entry);
                        }
                        let lx_val = y_vals_cidx * *dinv.get_unchecked(cidx);
                        *lx.get_unchecked_mut(tmp_idx) = lx_val;

                        // Compensated TwoProd + TwoSum accumulation of the Schur pivot update.
                        let pivot = d.get_unchecked_mut(k);
                        let product = -y_vals_cidx * lx_val;
                        let product_error = (-y_vals_cidx).mul_add(lx_val, -product);
                        let sum = *pivot + product;
                        let z = sum - *pivot;
                        let sum_error = (*pivot - (sum - z)) + (product - z);
                        pivot_error += product_error + sum_error;
                        *pivot = sum;
                    }
                }

                li[tmp_idx] = k;
                next_colspace[cidx] += 1;
                y_vals[cidx] = 0.0;
                y_markers[cidx] = false;
            }

            if !logical {
                d[k] += pivot_error;
                if self.regularize_enable {
                    let sign = self.dsigns[k] as f64;
                    if d[k] * sign < self.regularize_eps {
                        d[k] = self.regularize_delta * sign;
                        self.regularize_count += 1;
                    }
                }
                if !d[k].is_finite() || d[k] == 0.0 {
                    return Err("zero or non-finite pivot");
                }
                if d[k] > 0.0 {
                    pos_in_d += 1;
                }
                dinv[k] = d[k].recip();
            }
        }

        self.positive_inertia = pos_in_d;
        Ok(())
    }
}

fn amd_ordering(a: &CscMatrix) -> Result<(Vec<usize>, Vec<usize>), &'static str> {
    let n = a.n;
    let sym = SymbolicSparseColMatRef::new_unsorted_checked(n, n, &a.colptr, None, &a.rowval);
    let mut perm = vec![0usize; n];
    let mut iperm = vec![0usize; n];
    let req = amd::order_maybe_unsorted_scratch::<usize>(n, a.nnz());
    let mut mem = MemBuffer::new(req);
    let control = amd::Control {
        dense: 15.0,
        aggressive: true,
    };
    amd::order_maybe_unsorted(&mut perm, &mut iperm, sym, control, MemStack::new(&mut mem))
        .map_err(|_| "AMD ordering failed")?;
    Ok((perm, iperm))
}

fn compute_etree(
    n: usize,
    ap: &[usize],
    ai: &[usize],
    work: &mut [usize],
    lnz: &mut [usize],
    etree: &mut [usize],
) {
    work.fill(0);
    lnz.fill(0);
    etree.fill(UNKNOWN);
    for j in 0..n {
        work[j] = j;
        for &istart in &ai[ap[j]..ap[j + 1]] {
            let mut i = istart;
            while work[i] != j {
                if etree[i] == UNKNOWN {
                    etree[i] = j;
                }
                lnz[i] += 1;
                work[i] = j;
                i = etree[i];
            }
        }
    }
}

fn permute_symmetric(a: &CscMatrix, iperm: &[usize]) -> (CscMatrix, Vec<usize>) {
    let n = a.n;
    let mut p = CscMatrix::spalloc(n, n, a.nnz());
    let mut a_to_papt = vec![0usize; a.nnz()];
    let mut counts = vec![0usize; n];

    for (col_a, &col_p) in iperm.iter().enumerate() {
        for &row_a in &a.rowval[a.colptr[col_a]..a.colptr[col_a + 1]] {
            if row_a <= col_a {
                let row_p = iperm[row_a];
                counts[max(row_p, col_p)] += 1;
            }
        }
    }
    p.colptr[0] = 0;
    let mut acc = 0usize;
    for (dst, &cnt) in p.colptr[1..].iter_mut().zip(&counts) {
        acc += cnt;
        *dst = acc;
    }
    let mut row_starts = p.colptr[..n].to_vec();
    for (col_a, &col_p) in iperm.iter().enumerate() {
        let range = a.colptr[col_a]..a.colptr[col_a + 1];
        for ((&row_a, &val_a), dst_map) in a.rowval[range.clone()]
            .iter()
            .zip(&a.nzval[range.clone()])
            .zip(&mut a_to_papt[range])
        {
            if row_a <= col_a {
                let row_p = iperm[row_a];
                let col_idx = max(col_p, row_p);
                let pos = row_starts[col_idx];
                p.rowval[pos] = min(col_p, row_p);
                p.nzval[pos] = val_a;
                *dst_map = pos;
                row_starts[col_idx] += 1;
            }
        }
    }
    (p, a_to_papt)
}

fn permute_slice<T: Copy>(dst: &mut [T], src: &[T], perm: &[usize]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), perm.len());
    for (d, &p) in dst.iter_mut().zip(perm) {
        *d = src[p];
    }
}

fn ipermute_slice<T: Copy>(dst: &mut [T], src: &[T], perm: &[usize]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len(), perm.len());
    for (&s, &p) in src.iter().zip(perm) {
        dst[p] = s;
    }
}

fn lsolve(lp: &[usize], li: &[usize], lx: &[f64], x: &mut [f64]) {
    // SAFETY: `li` entries are guaranteed `< x.len()` by elimination-tree construction.
    unsafe {
        for i in 0..x.len() {
            let xi = *x.get_unchecked(i);
            let f = *lp.get_unchecked(i);
            let l = *lp.get_unchecked(i + 1);
            for (&lxj, &lij) in lx[f..l].iter().zip(&li[f..l]) {
                *x.get_unchecked_mut(lij) -= lxj * xi;
            }
        }
    }
}

fn dltsolve(lp: &[usize], li: &[usize], lx: &[f64], dinv: &[f64], x: &mut [f64]) {
    // SAFETY: `li` entries are guaranteed `< x.len()` by elimination-tree construction.
    unsafe {
        for i in (0..x.len()).rev() {
            let mut s = 0.0;
            let f = *lp.get_unchecked(i);
            let l = *lp.get_unchecked(i + 1);
            for (&lxj, &lij) in lx[f..l].iter().zip(&li[f..l]) {
                s += lxj * *x.get_unchecked(lij);
            }
            let xi = x.get_unchecked_mut(i);
            *xi *= *dinv.get_unchecked(i);
            *xi -= s;
        }
    }
}
