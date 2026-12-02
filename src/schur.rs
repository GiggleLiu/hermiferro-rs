//! Sparse coefficient contraction for B H B'. No dense constraint matrices.
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::{Matrix, check_symmetric};
use crate::{BlockPsdEquality, Error, Result};
use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul},
};

/// Default allocation guard (512 MiB) shared by dense Schur, QR, and fallback checks.
pub(crate) const MAX_SCHUR_BYTES: usize = 512 * 1024 * 1024;

/// Dense Schur matrix allocation including faer 0.24.4's 64-byte f64 column alignment.
/// Factorization and other workspaces are not included.
pub fn required_bytes(m: usize) -> Result<usize> {
    let padded_rows = m
        .checked_add(7)
        .map(|x| (x / 8) * 8)
        .ok_or_else(|| Error::new("Schur matrix size overflow"))?;
    padded_rows
        .checked_mul(m)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| Error::new("Schur matrix size overflow"))
}

// One upper-triangle matrix entry; off-diagonals imply the transpose entry.
#[derive(Clone)]
struct Entry {
    row: usize,
    col: usize,
    value: f64,
}
struct ColBucket {
    col: usize,
    rows: Vec<usize>,
    r: Vec<usize>,
    val: Vec<f64>,
}
struct Block {
    side: usize,
    rows: Vec<(usize, Vec<Entry>)>,
    singletons: Vec<(usize, Entry)>,
    sing_buckets: Vec<ColBucket>,
}
pub struct SparseSchur {
    m: usize,
    blocks: Vec<Block>,
}
impl SparseSchur {
    pub fn new(form: &BlockPsdEquality) -> Result<Self> {
        form.validate()?;
        let m = form.b.len();
        let mut locations = Vec::new();
        for (block, &n) in form.blocks.iter().enumerate() {
            for j in 0..n {
                for i in 0..=j {
                    locations.push((block, i, j));
                }
            }
        }
        let mut rows: Vec<std::collections::BTreeMap<usize, Vec<Entry>>> = form
            .blocks
            .iter()
            .map(|_| std::collections::BTreeMap::new())
            .collect();
        for ((&row, &col), &coef) in form
            .b_matrix
            .row
            .iter()
            .zip(&form.b_matrix.col)
            .zip(&form.b_matrix.value)
        {
            if coef == 0.0 {
                continue;
            }
            let (block, i, j) = locations[col];
            let v = coef
                / if i == j {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
            let target = rows[block].entry(row).or_default();
            target.push(Entry {
                row: i,
                col: j,
                value: v,
            });
        }
        Ok(Self {
            m,
            blocks: rows
                .into_iter()
                .zip(&form.blocks)
                .map(|(rows, &side)| {
                    let mut general = Vec::new();
                    let mut singletons = Vec::new();
                    let mut bucket_map: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = (0..side)
                        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
                        .collect();
                    for (index, entries) in rows {
                        if entries.len() == 1 && entries[0].row != entries[0].col {
                            let e = entries[0].clone();
                            let b = &mut bucket_map[e.col];
                            b.0.push(index);
                            b.1.push(e.row);
                            b.2.push(e.value);
                            singletons.push((index, e));
                        } else {
                            general.push((index, entries));
                        }
                    }
                    let sing_buckets = bucket_map
                        .into_iter()
                        .enumerate()
                        .filter(|(_, (rs, _, _))| !rs.is_empty())
                        .map(|(col, (rows, r, val))| ColBucket { col, rows, r, val })
                        .collect();
                    Block {
                        side,
                        rows: general,
                        singletons,
                        sing_buckets,
                    }
                })
                .collect(),
        })
    }
    /// Allocate and assemble the full symmetric Schur matrix under `max_bytes`.
    pub fn assemble_blocks(&self, scaling: &PsdBlockDiagonal, max_bytes: usize) -> Result<Matrix> {
        if scaling.blocks().len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        let bytes = required_bytes(self.m)?;
        if bytes > max_bytes {
            return Err(Error::new(format!(
                "Schur matrix requires {bytes} bytes, exceeds cap {max_bytes}"
            )));
        }
        let mut out = Matrix::zeros(self.m, self.m);
        self.assemble_blocks_into(scaling, &mut out)?;
        Ok(out)
    }

    /// Assemble into an already allocated Schur matrix. Allocation caps belong
    /// to the caller, which can use `required_bytes` before creating `out`.
    pub fn assemble_blocks_into(&self, scaling: &PsdBlockDiagonal, out: &mut Matrix) -> Result<()> {
        self.assemble_matrix_refs_into::<false>(scaling.blocks().iter(), out)
    }

    /// Internal block-KKT storage: only the lower triangle is valid afterward.
    /// The untouched upper triangle must never be inspected before factoring.
    #[cfg(test)]
    pub(crate) fn assemble_blocks_lower_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
    ) -> Result<()> {
        self.assemble_blocks_lower_parallel_into(scaling, out, 1)
    }

    /// Lower-triangle block assembly with optional thread-level parallelism across
    /// disjoint singleton columns.
    pub(crate) fn assemble_blocks_lower_parallel_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        let refs: Vec<&Matrix> = scaling.blocks().iter().collect();
        self.assemble_lower_refs_parallel_into(&refs, out, threads)
    }

    fn assemble_lower_refs_parallel_into(
        &self,
        blocks: &[&Matrix],
        out: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        if out.nrows() != self.m || out.ncols() != self.m {
            return Err(Error::new("Schur output dimension mismatch"));
        }
        for (block, &w) in self.blocks.iter().zip(blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        for j in 0..self.m {
            out.col_as_slice_mut(j)[j..].fill(0.0);
        }
        // Each worker scans row supports and starts a sequential contraction.
        // Keep a few hundred output columns per worker on modest Schur systems.
        let workers = threads.max(1).min(self.m.div_ceil(256).max(2));
        // Many small blocks often share equality rows. Assign columns to
        // workers so no contribution needs a lock or a second dense matrix.
        if workers > 1
            && self.m >= 128
            && self.blocks.len() >= 4
            && self.blocks.iter().all(|b| b.side < 16)
        {
            return crate::parallel::dense_columns(out, workers, |first, mut panel| {
                let cols = first..first + panel.ncols();
                for (block, &w) in self.blocks.iter().zip(blocks) {
                    for (q, (j, b)) in block.singletons.iter().enumerate() {
                        if cols.contains(j) {
                            let mut col = panel.as_mut().col_mut(*j - first);
                            for (i, a) in &block.singletons[q..] {
                                let coef = a.value * b.value;
                                col[*i] += 2.0
                                    * (coef * w[(a.row, b.row)] * w[(a.col, b.col)]
                                        + coef * w[(a.row, b.col)] * w[(a.col, b.row)]);
                            }
                        }
                    }
                    general_pairs(block, w, cols.clone(), |i, j, value| {
                        panel[(i, j - first)] += value;
                        Ok(())
                    })?;
                }
                for j in 0..panel.ncols() {
                    let col = panel.as_ref().col(j).try_as_col_major().unwrap().as_slice();
                    crate::finite(&col[first + j..], "Schur contraction")?;
                }
                Ok(())
            });
        }
        for (block, &w) in self.blocks.iter().zip(blocks) {
            let n_sing = block.singletons.len();
            if workers > 1 && n_sing >= 128 {
                let mut rem = out.as_mut();
                let mut offset = 0usize;
                let mut cols: Vec<&mut [f64]> = Vec::with_capacity(n_sing);
                for (j, _) in &block.singletons {
                    let (_, right) = rem.split_at_col_mut(*j - offset);
                    let (col, rest) = right.split_at_col_mut(1);
                    cols.push(
                        col.col_mut(0)
                            .try_as_col_major_mut()
                            .unwrap()
                            .as_slice_mut(),
                    );
                    rem = rest;
                    offset = *j + 1;
                }
                let singletons = &block.singletons;
                let buckets = &block.sing_buckets;
                let chunk_size = n_sing.div_ceil(workers);
                std::thread::scope(|scope| {
                    let mut start_q = 0usize;
                    for col_chunk in cols.chunks_mut(chunk_size) {
                        let chunk_start = start_q;
                        start_q += col_chunk.len();
                        scope.spawn(move || {
                            let _scope = crate::parallel::enter_parallel_scope();
                            if col_chunk.is_empty() {
                                return;
                            }
                            let first_j = singletons[chunk_start].0;
                            let mut cursors: Vec<usize> = buckets
                                .iter()
                                .map(|b| b.rows.partition_point(|&i| i < first_j))
                                .collect();
                            for (local, col_slice) in col_chunk.iter_mut().enumerate() {
                                let q = chunk_start + local;
                                let (j, b) = &singletons[q];
                                accumulate_singleton_col(
                                    *j,
                                    b,
                                    w,
                                    buckets,
                                    &mut cursors,
                                    col_slice,
                                );
                            }
                        });
                    }
                });
            } else if n_sing >= 32 {
                let buckets = &block.sing_buckets;
                let mut cursors = vec![0usize; buckets.len()];
                for (j, b) in &block.singletons {
                    let col_slice = out.col_as_slice_mut(*j);
                    accumulate_singleton_col(*j, b, w, buckets, &mut cursors, col_slice);
                }
            } else {
                for q in 0..n_sing {
                    let (j, b) = &block.singletons[q];
                    let col_slice = out.col_as_slice_mut(*j);
                    let w_br = w.col_as_slice(b.row);
                    let w_bc = w.col_as_slice(b.col);
                    for (i, a) in &block.singletons[q..] {
                        let coefficient = a.value * b.value;
                        col_slice[*i] += 2.0
                            * (coefficient * w_br[a.row] * w_bc[a.col]
                                + coefficient * w_bc[a.row] * w_br[a.col]);
                    }
                }
            }
            if !block.rows.is_empty() && block.side >= 16 && (n_sing + block.rows.len()) >= 32 {
                accumulate_general_via_gemm(block, w, out, workers);
            } else {
                general_pairs(block, w, 0..self.m, |i, j, v| {
                    out[(i, j)] += v;
                    Ok(())
                })?;
            }
        }
        for j in 0..self.m {
            crate::finite(&out.col_as_slice(j)[j..], "Schur contraction")?;
        }
        Ok(())
    }

    /// Lower-triangle row co-occurrence graph across PSD blocks (only for multi-block models).
    pub(crate) fn row_cooccurrence(
        &self,
        abort_if_nnz_exceeds: Option<usize>,
    ) -> Option<Vec<Vec<usize>>> {
        if self.blocks.len() <= 1 || self.m == 0 {
            return None;
        }
        let block_rows: Vec<Vec<usize>> = self
            .blocks
            .iter()
            .map(|b| {
                let mut rs: Vec<usize> = b
                    .singletons
                    .iter()
                    .map(|(r, _)| *r)
                    .chain(b.rows.iter().map(|(r, _)| *r))
                    .collect();
                rs.sort_unstable();
                rs.dedup();
                rs
            })
            .collect();
        crate::schur_factor::lower_cooccurrence_from_blocks(
            self.m,
            block_rows.iter().map(Vec::as_slice),
            abort_if_nnz_exceeds,
        )
    }

    /// Assemble directly into a sparse lower-triangle Schur solver without allocating dense storage.
    pub(crate) fn assemble_blocks_sparse_into(
        &self,
        scaling: &PsdBlockDiagonal,
        sparse: &mut crate::schur_factor::SparseSchurSolver,
    ) -> Result<()> {
        let blocks = scaling.blocks();
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        for (block, w) in self.blocks.iter().zip(blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        sparse.assemble(|mut panel| {
            for (block, w) in self.blocks.iter().zip(blocks) {
                for q in 0..block.singletons.len() {
                    let (j, b) = &block.singletons[q];
                    let w_br = w.col_as_slice(b.row);
                    let w_bc = w.col_as_slice(b.col);
                    let b_val = 2.0 * b.value;
                    panel.with_col(*j, |col| {
                        for (i, a) in &block.singletons[q..] {
                            let coeff = a.value * b_val;
                            col[*i] +=
                                coeff * (w_br[a.row] * w_bc[a.col] + w_bc[a.row] * w_br[a.col]);
                        }
                    });
                }
                general_pairs(block, w, panel.range(), |i, j, v| panel.add_entry(i, j, v))?;
            }
            Ok(())
        })
    }

    fn assemble_matrix_refs_into<'a, const LOWER_ONLY: bool>(
        &self,
        scaling: impl ExactSizeIterator<Item = &'a Matrix> + Clone,
        out: &mut Matrix,
    ) -> Result<()> {
        if scaling.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        if out.nrows() != self.m || out.ncols() != self.m {
            return Err(Error::new("Schur output dimension mismatch"));
        }
        for (block, w) in self.blocks.iter().zip(scaling.clone()) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        if LOWER_ONLY {
            for j in 0..self.m {
                for i in j..self.m {
                    out[(i, j)] = 0.0;
                }
            }
        } else {
            out.fill(0.0);
        }
        for (block, w) in self.blocks.iter().zip(scaling) {
            // Traverse singleton output columns in order. No pair descriptors
            // or dense constraint matrices are stored.
            for q in 0..block.singletons.len() {
                let (j, b) = &block.singletons[q];
                for (i, a) in &block.singletons[q..] {
                    let coefficient = a.value * b.value;
                    let value = 2.0
                        * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                            + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)]);
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
            for (i, a) in &block.singletons {
                for (j, entries) in &block.rows {
                    let mut value = 0.0;
                    for b in entries {
                        let coefficient = a.value * b.value;
                        value += if b.row == b.col {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                        } else {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                        };
                    }
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
            for (p, (i, ai)) in block.rows.iter().enumerate() {
                for (j, aj) in &block.rows[..=p] {
                    let mut value = 0.0;
                    for a in ai {
                        for b in aj {
                            // Each off-diagonal entry represents both symmetric positions.
                            let coefficient = a.value * b.value;
                            let contraction = match (a.row == a.col, b.row == b.col) {
                                (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
                                (true, false) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)])
                                }
                                (false, true) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                                }
                                (false, false) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                        + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                                }
                            };
                            value += contraction;
                        }
                    }
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
        }
        Ok(())
    }
}

fn accumulate_singleton_col(
    j: usize,
    b: &Entry,
    w: &Matrix,
    buckets: &[ColBucket],
    cursors: &mut [usize],
    col_slice: &mut [f64],
) {
    let w_br = w.col_as_slice(b.row);
    let w_bc = w.col_as_slice(b.col);
    let two_b = 2.0 * b.value;
    for (bkt, cursor) in buckets.iter().zip(cursors.iter_mut()) {
        let mut start = *cursor;
        while start < bkt.rows.len() && bkt.rows[start] < j {
            start += 1;
        }
        *cursor = start;
        if start == bkt.rows.len() {
            continue;
        }
        let s1 = two_b * w_bc[bkt.col];
        let s2 = two_b * w_br[bkt.col];
        let rows = &bkt.rows[start..];
        let rs = &bkt.r[start..];
        let vals = &bkt.val[start..];
        for ((&i, &r), &val) in rows.iter().zip(rs).zip(vals) {
            col_slice[i] += val * (s1 * w_br[r] + s2 * w_bc[r]);
        }
    }
}

fn general_pairs(
    block: &Block,
    w: &Matrix,
    cols: std::ops::Range<usize>,
    mut add: impl FnMut(usize, usize, f64) -> Result<()>,
) -> Result<()> {
    for (i, a) in &block.singletons {
        for (j, entries) in &block.rows {
            let col = (*i).min(*j);
            if !cols.contains(&col) {
                continue;
            }
            let mut value = 0.0;
            for b in entries {
                let coefficient = a.value * b.value;
                value += if b.row == b.col {
                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                } else {
                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                        + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                };
            }
            add((*i).max(*j), col, value)?;
        }
    }
    for (p, (i, ai)) in block.rows.iter().enumerate() {
        for (j, aj) in &block.rows[..=p] {
            let col = (*i).min(*j);
            if !cols.contains(&col) {
                continue;
            }
            let mut value = 0.0;
            for a in ai {
                for b in aj {
                    let coefficient = a.value * b.value;
                    let contraction = match (a.row == a.col, b.row == b.col) {
                        (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
                        (true, false) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)])
                        }
                        (false, true) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                        }
                        (false, false) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                        }
                    };
                    value += contraction;
                }
            }
            add((*i).max(*j), col, value)?;
        }
    }
    Ok(())
}

fn accumulate_general_via_gemm(block: &Block, w: &Matrix, out: &mut Matrix, workers: usize) {
    let rows = block.rows.len();
    let scatter = |out: &mut Matrix, p: usize, values: &[f64]| {
        let j = block.rows[p].0;
        let (singleton, general) = values.split_at(block.singletons.len());
        for (&value, &(i, _)) in singleton.iter().zip(&block.singletons) {
            out[(i.max(j), i.min(j))] += value;
        }
        let column = out.col_as_slice_mut(j);
        for (&value, &(i, _)) in general.iter().zip(&block.rows[p..]) {
            column[i] += value;
        }
    };
    let width = rows + block.singletons.len();
    if workers <= 1 || rows < 4 {
        general_contractions(block, w, 0..rows, |p, values| scatter(out, p, values));
        return;
    }
    // General rows can update the same singleton column. Compute batches
    // independently, then scatter in row order with bounded extra storage.
    let mut start = 0;
    while start < rows {
        let mut end = start + 1;
        let mut entries = width - start;
        while end < rows && entries + (width - end) <= 512 * 1024 {
            entries += width - end;
            end += 1;
        }
        let chunk = (end - start).div_ceil(workers);
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for first in (start..end).step_by(chunk) {
                let last = end.min(first + chunk);
                jobs.push((
                    first..last,
                    scope.spawn(move || {
                        let _scope = crate::parallel::enter_parallel_scope();
                        let mut values = Vec::with_capacity((first..last).map(|p| width - p).sum());
                        general_contractions(block, w, first..last, |_, row| {
                            values.extend_from_slice(row)
                        });
                        values
                    }),
                ));
            }
            for (range, job) in jobs {
                let values = job.join().unwrap();
                let mut rest = values.as_slice();
                for p in range {
                    let (row, tail) = rest.split_at(width - p);
                    scatter(out, p, row);
                    rest = tail;
                }
            }
        });
        start = end;
    }
}

fn general_contractions(
    block: &Block,
    w: &Matrix,
    range: std::ops::Range<usize>,
    mut emit: impl FnMut(usize, &[f64]),
) {
    let side = block.side;
    let mut slot = vec![usize::MAX; side];
    let mut touched = Vec::with_capacity(side);
    let mut u_buf = Vec::new();
    let mut vt_buf = Vec::new();
    let mut m_buf = vec![0.0; side * side];

    let mut values = Vec::with_capacity(block.rows.len() + block.singletons.len());
    for p in range {
        values.clear();
        let entries = &block.rows[p].1;

        for e in entries {
            if slot[e.row] == usize::MAX {
                slot[e.row] = touched.len();
                touched.push(e.row);
            }
            if slot[e.col] == usize::MAX {
                slot[e.col] = touched.len();
                touched.push(e.col);
            }
        }
        let mr = touched.len();
        u_buf.resize(side * mr, 0.0);
        vt_buf.resize(mr * side, 0.0);
        vt_buf[..mr * side].fill(0.0);
        for (local, &idx) in touched.iter().enumerate() {
            u_buf[local * side..(local + 1) * side].copy_from_slice(w.col_as_slice(idx));
        }
        for e in entries {
            let lr = slot[e.row];
            let w_c = w.col_as_slice(e.col);
            let vt_r = &mut vt_buf[lr * side..(lr + 1) * side];
            for (dst, &src) in vt_r.iter_mut().zip(w_c) {
                *dst += e.value * src;
            }
            if e.row != e.col {
                let lc = slot[e.col];
                let w_r = w.col_as_slice(e.row);
                let vt_c = &mut vt_buf[lc * side..(lc + 1) * side];
                for (dst, &src) in vt_c.iter_mut().zip(w_r) {
                    *dst += e.value * src;
                }
            }
        }
        for &idx in &touched {
            slot[idx] = usize::MAX;
        }
        touched.clear();

        triangular_matmul(
            MatMut::from_column_major_slice_mut(&mut m_buf, side, side),
            BlockStructure::TriangularUpper,
            Accum::Replace,
            MatRef::from_column_major_slice(&u_buf[..side * mr], side, mr),
            BlockStructure::Rectangular,
            MatRef::from_row_major_slice(&vt_buf[..mr * side], mr, side),
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );

        for (_, a) in &block.singletons {
            values.push(2.0 * a.value * m_buf[a.row + a.col * side]);
        }
        for (_, ai) in &block.rows[p..] {
            let mut value = 0.0;
            for a in ai {
                let m = m_buf[a.row + a.col * side];
                value += if a.row == a.col {
                    a.value * m
                } else {
                    2.0 * a.value * m
                };
            }
            values.push(value);
        }
        emit(p, &values);
    }
}

fn add_entry<const LOWER_ONLY: bool>(
    out: &mut Matrix,
    i: usize,
    j: usize,
    value: f64,
) -> Result<()> {
    let (row, col) = if LOWER_ONLY {
        (i.max(j), i.min(j))
    } else {
        (i, j)
    };
    let sum = out[(row, col)] + value;
    if !sum.is_finite() {
        return Err(Error::new("nonfinite Schur contraction"));
    }
    out[(row, col)] = sum;
    if !LOWER_ONLY {
        out[(j, i)] = sum;
    }
    Ok(())
}

#[cfg(test)]
mod lower_tests {
    use super::*;
    use crate::linalg::SpdFactor;

    fn fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
        // Interleaved singleton/general rows in both non-scalar blocks.
        // Several row pairs receive contributions from all three blocks.
        let rows: [&[(usize, f64)]; 7] = [
            &[(0, 1.2), (1, -0.4), (4, 0.7), (11, -0.8), (16, 0.3)],
            &[(3, -0.9), (10, 0.5), (14, 1.1), (16, -0.2)],
            &[(7, 0.6), (13, -1.2), (16, 0.4)],
            &[
                (2, 0.8),
                (5, -0.3),
                (9, 1.3),
                (11, 0.2),
                (15, -0.7),
                (16, 0.),
            ],
            &[(1, -0.5), (10, 0.9), (12, 0.4)],
            &[(6, 0.7), (8, -0.6), (14, 0.8)],
            &[(0, -0.2), (11, 0.6), (16, -0.9)],
        ];
        let mut b_matrix = crate::SparseCoo {
            shape: [rows.len(), 17],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for (row, entries) in rows.iter().enumerate() {
            for &(col, value) in *entries {
                b_matrix.row.push(row);
                b_matrix.col.push(col);
                b_matrix.value.push(value);
            }
        }
        let blocks = vec![4, 3, 1];
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; rows.len()],
            c: vec![0.; 17],
            scales: crate::expected_scales(&blocks, 17).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        (form, scaling)
    }

    fn update_scaling(scaling: &mut PsdBlockDiagonal, generation: usize) {
        for block in 0..scaling.blocks().len() {
            let n = scaling.blocks()[block].nrows();
            let v = |i: usize| {
                let sign = if i.is_multiple_of(2) { 1. } else { -1. };
                sign * (i + 1) as f64 / (7. * n as f64)
            };
            let values: Vec<_> = (0..n)
                .flat_map(|j| {
                    (0..n).map(move |i| {
                        v(i) * v(j)
                            + if i == j {
                                1. + i as f64 / 5. + generation as f64 / 9.
                            } else {
                                0.
                            }
                    })
                })
                .collect();
            scaling.set_block_column_major(block, &values).unwrap();
        }
    }

    // Independent sparse B * H(B' * x) action, without Schur contraction.
    fn operator(form: &BlockPsdEquality, scaling: &mut PsdBlockDiagonal, x: &[f64]) -> Vec<f64> {
        let b = &form.b_matrix;
        let mut bt_x = vec![0.; b.shape[1]];
        for k in 0..b.value.len() {
            bt_x[b.col[k]] += b.value[k] * x[b.row[k]];
        }
        let mut h = vec![0.; bt_x.len()];
        scaling.apply(&bt_x, &mut h).unwrap();
        let mut result = vec![0.; b.shape[0]];
        for k in 0..b.value.len() {
            result[b.row[k]] += b.value[k] * h[b.col[k]];
        }
        result
    }

    #[test]
    fn lower_assembly_matches_symmetric_bits_and_factorization_ignores_poisoned_upper() {
        let (form, mut scaling) = fixture();
        let kernel = SparseSchur::new(&form).unwrap();
        assert!(
            kernel.blocks[..2]
                .iter()
                .all(|b| !b.rows.is_empty() && !b.singletons.is_empty())
        );
        let m = form.b.len();
        let poison = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut lower = Matrix::zeros(m, m);
        for generation in 0..5 {
            update_scaling(&mut scaling, generation);
            for j in 0..m {
                for i in 0..m {
                    lower[(i, j)] = if i < j { poison } else { -987. };
                }
            }
            let mut symmetric = Matrix::from_fn(m, m, |_, _| f64::NAN);
            kernel
                .assemble_blocks_into(&scaling, &mut symmetric)
                .unwrap();
            kernel
                .assemble_blocks_lower_into(&scaling, &mut lower)
                .unwrap();
            for j in 0..m {
                for i in 0..m {
                    assert!(symmetric[(i, j)].is_finite());
                    assert_eq!(symmetric[(i, j)].to_bits(), symmetric[(j, i)].to_bits());
                    if i >= j {
                        assert_eq!(
                            lower[(i, j)].to_bits(),
                            symmetric[(i, j)].to_bits(),
                            "lower mismatch at ({i},{j}), generation {generation}"
                        );
                    } else {
                        assert_eq!(
                            lower[(i, j)].to_bits(),
                            poison.to_bits(),
                            "upper was touched"
                        );
                    }
                }
            }
            #[cfg(feature = "native-lapack")]
            let allocation = lower.as_ptr();
            let factor = SpdFactor::from_checked_symmetric_owned(lower).unwrap();
            #[cfg(feature = "native-lapack")]
            assert_eq!(factor.lower().as_ptr(), allocation);
            let reference = SpdFactor::new(&symmetric).unwrap();
            let known: Vec<_> = (0..m).map(|i| i as f64 / 6. - 0.3).collect();
            let rhs = operator(&form, &mut scaling, &known);
            let actual = factor.solve(&rhs).unwrap();
            let expected = reference.solve(&rhs).unwrap();
            let product = operator(&form, &mut scaling, &actual);
            for i in 0..m {
                assert_eq!(actual[i].to_bits(), expected[i].to_bits());
                assert!((actual[i] - known[i]).abs() < 2e-11);
                assert!((product[i] - rhs[i]).abs() < 2e-11 * (1. + rhs[i].abs()));
            }
            lower = factor.into_matrix();
        }
    }

    #[test]
    fn lower_assembly_keeps_shape_finite_guards_and_recovers_after_partial_failure() {
        let (form, mut scaling) = fixture();
        update_scaling(&mut scaling, 0);
        let kernel = SparseSchur::new(&form).unwrap();
        let m = form.b.len();
        let poison = f64::from_bits(0x7ff8_0000_0000_0063);
        let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 91. });
        let wrong = PsdBlockDiagonal::identity(&[4, 3]).unwrap();
        assert!(
            kernel
                .assemble_blocks_lower_into(&wrong, &mut lower)
                .is_err()
        );
        assert!(
            kernel
                .assemble_blocks_lower_into(&scaling, &mut Matrix::zeros(m, m - 1))
                .is_err()
        );
        let mut overflowing = form.clone();
        overflowing.b_matrix.value.fill(f64::MAX);
        let bad = SparseSchur::new(&overflowing).unwrap();
        assert!(
            bad.assemble_blocks_lower_into(&scaling, &mut lower)
                .is_err()
        );
        assert!(
            bad.assemble_blocks_into(&scaling, &mut Matrix::zeros(m, m))
                .is_err()
        );
        for j in 0..m {
            for i in 0..j {
                assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
            }
        }
        kernel
            .assemble_blocks_lower_into(&scaling, &mut lower)
            .unwrap();
        let mut symmetric = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut symmetric)
            .unwrap();
        for j in 0..m {
            for i in j..m {
                assert_eq!(lower[(i, j)].to_bits(), symmetric[(i, j)].to_bits());
            }
        }
    }

    #[test]
    fn bucketed_singletons_and_gemm_general_match_reference_serial_and_parallel() {
        let side = 20usize;
        let width = side * (side + 1) / 2;
        let svec_of = |i: usize, j: usize| {
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            c * (c + 1) / 2 + r
        };
        let mut row_entries: Vec<Vec<(usize, f64)>> = Vec::new();
        // Mix >= 128 off-diagonal singletons interleaved with multi-entry general rows
        // (containing diagonal, off-diagonal, and shared-index entries).
        let mut singleton_count = 0usize;
        for j in 1..side {
            for i in 0..j {
                if singleton_count < 140 && !(i + j).is_multiple_of(7) {
                    let v = 0.4 + ((i * 5 + j * 3) % 11) as f64 / 10.0;
                    row_entries.push(vec![(svec_of(i, j), v)]);
                    singleton_count += 1;
                }
                if singleton_count > 0 && singleton_count.is_multiple_of(14) {
                    let d = (singleton_count / 14) % side;
                    let d2 = (d + 3) % side;
                    let d3 = (d + 7) % side;
                    row_entries.push(vec![
                        (svec_of(d, d), 1.1),
                        (svec_of(d, d2), -0.6),
                        (svec_of(d2, d3), 0.8),
                        (svec_of(d3, d3), -0.3),
                    ]);
                }
            }
        }
        // Add a single-diagonal general row too.
        row_entries.push(vec![(svec_of(0, 0), 1.0)]);

        let m = row_entries.len();
        let mut b_matrix = crate::SparseCoo {
            shape: [m, width],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for (r, entries) in row_entries.iter().enumerate() {
            for &(c, v) in entries {
                b_matrix.row.push(r);
                b_matrix.col.push(c);
                b_matrix.value.push(v);
            }
        }
        let blocks = vec![side];
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.0; m],
            c: vec![0.0; width],
            scales: crate::expected_scales(&blocks, width).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.0,
            source_objective_sign: 1,
        };
        let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        update_scaling(&mut scaling, 2);
        let kernel = SparseSchur::new(&form).unwrap();
        assert!(kernel.blocks[0].singletons.len() >= 128);
        assert!(!kernel.blocks[0].rows.is_empty());

        let mut reference = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();

        let poison = f64::from_bits(0x7ff8_0000_0000_0055);
        for threads in [1usize, 2usize] {
            let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { -123.0 });
            kernel
                .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                .unwrap();
            for j in 0..m {
                for i in 0..m {
                    if i >= j {
                        let expected = reference[(i, j)];
                        let actual = lower[(i, j)];
                        let diff = (actual - expected).abs();
                        assert!(
                            diff <= 1e-12 * (1.0 + expected.abs()),
                            "threads={threads} mismatch at ({i},{j}): actual={actual} expected={expected} diff={diff}"
                        );
                    } else {
                        assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
                    }
                }
            }
        }
    }
}
