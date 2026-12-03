//! Sparse coefficient contraction for B H B'. No dense constraint matrices.
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::{Matrix, check_symmetric};
use crate::{BlockPsdEquality, Error, Result};
use colmat::{MatMut, MatRef};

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
struct LightBucket {
    col: usize,
    rows: Vec<usize>,
    r: Vec<u16>,
    val: Vec<f64>,
}
struct FastBlockPlan {
    side: usize,
    light_rows: Vec<usize>,
    light_src_offsets: Vec<usize>,
    light_src_r: Vec<u16>,
    light_src_c: Vec<u16>,
    light_src_val: Vec<f64>,
    light_buckets: Vec<LightBucket>,
    light_work_prefix: Vec<usize>,
    heavy_rows: Vec<usize>,
    heavy_touched_offsets: Vec<usize>,
    heavy_touched: Vec<u16>,
    heavy_term_offsets: Vec<usize>,
    heavy_terms: Vec<(u16, u16, f64)>,
    heavy_split_light: Vec<usize>,
    light_target_offsets: Vec<usize>,
    light_target_idx: Vec<u32>,
    light_target_val: Vec<f64>,
    heavy_target_offsets: Vec<usize>,
    heavy_target_idx: Vec<u32>,
    heavy_target_val: Vec<f64>,
    heavy_work_prefix: Vec<usize>,
}
impl FastBlockPlan {
    fn from_block(
        side: usize,
        singletons: &[(usize, Entry)],
        general: &[(usize, Vec<Entry>)],
    ) -> Option<Self> {
        let total_rows = singletons.len() + general.len();
        if side < 16 || total_rows < 32 || side > 65535 {
            return None;
        }
        // Partition rows into column-bucketed F1 (`light`) vs matrix-space F2
        // (`heavy`) by greedily adding the sparsest rows to `light` while their
        // marginal indirect F1 pair cost stays below the dense F2 upper-triangle cost.
        let mut all_rows: Vec<(usize, Vec<Entry>, usize)> = Vec::with_capacity(total_rows);
        let mut seen = vec![false; side];
        let mut distinct_count = |entries: &[Entry]| -> usize {
            let mut mr = 0usize;
            for e in entries {
                if !seen[e.row] {
                    seen[e.row] = true;
                    mr += 1;
                }
                if !seen[e.col] {
                    seen[e.col] = true;
                    mr += 1;
                }
            }
            for e in entries {
                seen[e.row] = false;
                seen[e.col] = false;
            }
            mr
        };
        for (idx, e) in singletons {
            let entries = vec![e.clone()];
            let mr = distinct_count(&entries);
            all_rows.push((*idx, entries, mr));
        }
        for (idx, entries) in general {
            let mr = distinct_count(entries);
            all_rows.push((*idx, entries.clone(), mr));
        }
        all_rows.sort_unstable_by_key(|(row_id, entries, mr)| (entries.len(), *mr, *row_id));

        let tri = side * (side + 1) / 2;
        // One indirect F1 pair (bucket lookup + gather/scatter) costs ~16x one
        // contiguous SIMD/BLAS FMA in the batched F2 upper-triangle contraction.
        const F1_TO_F2_RATIO: usize = 16;
        let mut light: Vec<(usize, Vec<Entry>)> = Vec::new();
        let mut heavy: Vec<(usize, Vec<Entry>)> = Vec::new();
        let mut light_nnz = 0usize;
        for (row_id, entries, mr) in all_rows {
            let k = entries.len();
            let f1_marginal = F1_TO_F2_RATIO
                .saturating_mul(k)
                .saturating_mul(light_nnz.saturating_add(k));
            let f2_cost = tri.saturating_mul(mr);
            if f1_marginal <= f2_cost {
                light_nnz += k;
                light.push((row_id, entries));
            } else {
                heavy.push((row_id, entries));
            }
        }
        light.sort_unstable_by_key(|(r, _)| *r);
        heavy.sort_unstable_by_key(|(r, _)| *r);

        // Build LightPlan (column-bucketed F1 for light x light).
        let n_light = light.len();
        let mut light_rows = Vec::with_capacity(n_light);
        let mut light_src_offsets = Vec::with_capacity(n_light + 1);
        let mut light_src_r = Vec::new();
        let mut light_src_c = Vec::new();
        let mut light_src_val = Vec::new();
        let mut bucket_map: Vec<(Vec<usize>, Vec<u16>, Vec<f64>)> = (0..side)
            .map(|_| (Vec::new(), Vec::new(), Vec::new()))
            .collect();
        let mut light_target_offsets = Vec::with_capacity(n_light + 1);
        let mut light_target_idx = Vec::new();
        let mut light_target_val = Vec::new();
        light_src_offsets.push(0);
        light_target_offsets.push(0);
        for (row_id, entries) in &light {
            light_rows.push(*row_id);
            for e in entries {
                let diag = e.row == e.col;
                light_src_r.push(e.row as u16);
                light_src_c.push(e.col as u16);
                light_src_val.push(if diag { e.value } else { 2.0 * e.value });
                let b = &mut bucket_map[e.col];
                b.0.push(*row_id);
                b.1.push(e.row as u16);
                b.2.push(if diag { 0.5 * e.value } else { e.value });
                light_target_idx.push((e.row + e.col * side) as u32);
                light_target_val.push(if diag { e.value } else { 2.0 * e.value });
            }
            light_src_offsets.push(light_src_r.len());
            light_target_offsets.push(light_target_idx.len());
        }
        let light_buckets: Vec<LightBucket> = bucket_map
            .into_iter()
            .enumerate()
            .filter(|(_, (rs, _, _))| !rs.is_empty())
            .map(|(col, (rows, r, val))| LightBucket { col, rows, r, val })
            .collect();
        let total_light_nnz = light_src_r.len();
        let mut rem_light = total_light_nnz;
        let mut light_work_prefix = Vec::with_capacity(n_light + 1);
        light_work_prefix.push(0);
        let mut light_acc = 0usize;
        for q in 0..n_light {
            let k = light_src_offsets[q + 1] - light_src_offsets[q];
            light_acc = light_acc.saturating_add(k.saturating_mul(rem_light));
            light_work_prefix.push(light_acc);
            rem_light -= k;
        }

        // Build HeavyPlan (matrix-space F2 for heavy x (heavy + light)).
        let n_heavy = heavy.len();
        let mut heavy_rows = Vec::with_capacity(n_heavy);
        let mut heavy_touched_offsets = Vec::with_capacity(n_heavy + 1);
        let mut heavy_touched = Vec::new();
        let mut heavy_term_offsets = Vec::with_capacity(n_heavy + 1);
        let mut heavy_terms = Vec::new();
        let mut heavy_split_light = Vec::with_capacity(n_heavy);
        let mut heavy_target_offsets = Vec::with_capacity(n_heavy + 1);
        let mut heavy_target_idx = Vec::new();
        let mut heavy_target_val = Vec::new();
        heavy_touched_offsets.push(0);
        heavy_term_offsets.push(0);
        heavy_target_offsets.push(0);

        let mut slot = vec![usize::MAX; side];
        let mut scratch_touched: Vec<usize> = Vec::with_capacity(side);
        let mut row_terms: Vec<(u16, u16, f64)> = Vec::new();
        for (row_id, entries) in &heavy {
            heavy_rows.push(*row_id);
            heavy_split_light.push(light_rows.partition_point(|&r| r < *row_id));
            scratch_touched.clear();
            row_terms.clear();
            for e in entries {
                let diag = e.row == e.col;
                heavy_target_idx.push((e.row + e.col * side) as u32);
                heavy_target_val.push(if diag { e.value } else { 2.0 * e.value });
                if slot[e.row] == usize::MAX {
                    slot[e.row] = scratch_touched.len();
                    scratch_touched.push(e.row);
                }
                if slot[e.col] == usize::MAX {
                    slot[e.col] = scratch_touched.len();
                    scratch_touched.push(e.col);
                }
                row_terms.push((slot[e.row] as u16, e.col as u16, e.value));
                if !diag {
                    row_terms.push((slot[e.col] as u16, e.row as u16, e.value));
                }
            }
            for &idx in &scratch_touched {
                slot[idx] = usize::MAX;
                heavy_touched.push(idx as u16);
            }
            row_terms.sort_unstable_by_key(|&(lr, col, _)| (lr, col));
            heavy_terms.extend_from_slice(&row_terms);
            heavy_touched_offsets.push(heavy_touched.len());
            heavy_term_offsets.push(heavy_terms.len());
            heavy_target_offsets.push(heavy_target_idx.len());
        }

        let tri = side * (side + 1) / 2;
        let total_heavy_nnz = heavy_target_idx.len();
        let mut rem_heavy = total_heavy_nnz;
        let mut heavy_work_prefix = Vec::with_capacity(n_heavy + 1);
        heavy_work_prefix.push(0);
        let mut heavy_acc = 0usize;
        for p in 0..n_heavy {
            let mr = heavy_touched_offsets[p + 1] - heavy_touched_offsets[p];
            let dot_nnz = total_light_nnz + rem_heavy;
            // Weight indirect dot reads ~4x relative to contiguous SIMD FMAs.
            let cost = mr
                .saturating_mul(tri)
                .saturating_add(dot_nnz.saturating_mul(4));
            heavy_acc = heavy_acc.saturating_add(cost);
            heavy_work_prefix.push(heavy_acc);
            rem_heavy -= heavy_target_offsets[p + 1] - heavy_target_offsets[p];
        }

        Some(Self {
            side,
            light_rows,
            light_src_offsets,
            light_src_r,
            light_src_c,
            light_src_val,
            light_buckets,
            light_work_prefix,
            heavy_rows,
            heavy_touched_offsets,
            heavy_touched,
            heavy_term_offsets,
            heavy_terms,
            heavy_split_light,
            light_target_offsets,
            light_target_idx,
            light_target_val,
            heavy_target_offsets,
            heavy_target_idx,
            heavy_target_val,
            heavy_work_prefix,
        })
    }
}
struct Block {
    side: usize,
    rows: Vec<(usize, Vec<Entry>)>,
    singletons: Vec<(usize, Entry)>,
    sing_buckets: Vec<ColBucket>,
    fast_plan: Option<FastBlockPlan>,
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
                    let fast_plan = FastBlockPlan::from_block(side, &singletons, &general);
                    Block {
                        side,
                        rows: general,
                        singletons,
                        sing_buckets,
                        fast_plan,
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
            if let Some(plan) = &block.fast_plan {
                accumulate_fast_plan(plan, w, out, workers);
                continue;
            }
            let n_sing = block.singletons.len();
            if n_sing >= 32 {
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
            general_pairs(block, w, 0..self.m, |i, j, v| {
                out[(i, j)] += v;
                Ok(())
            })?;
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

fn split_by_work(prefix: &[usize], workers: usize) -> Vec<std::ops::Range<usize>> {
    let n = prefix.len().saturating_sub(1);
    if n == 0 {
        return Vec::new();
    }
    let total = prefix[n];
    if workers <= 1 || total == 0 {
        return std::iter::once(0..n).collect();
    }
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0;
    for w in 0..workers {
        if start >= n {
            break;
        }
        let end = if w + 1 == workers {
            n
        } else {
            let target = total.saturating_mul(w + 1) / workers;
            let pos = prefix[start..=n].partition_point(|&v| v < target) + start;
            pos.clamp(start + 1, n)
        };
        ranges.push(start..end);
        start = end;
    }
    ranges
}

fn split_disjoint_cols<'a>(out: &'a mut Matrix, row_ids: &[usize]) -> Vec<&'a mut [f64]> {
    let mut rem = out.as_mut();
    let mut offset = 0usize;
    let mut cols = Vec::with_capacity(row_ids.len());
    for &j in row_ids {
        let (_, right) = rem.split_at_col_mut(j - offset);
        let (col, rest) = right.split_at_col_mut(1);
        cols.push(
            col.col_mut(0)
                .try_as_col_major_mut()
                .unwrap()
                .as_slice_mut(),
        );
        rem = rest;
        offset = j + 1;
    }
    cols
}

fn accumulate_fast_plan(plan: &FastBlockPlan, w: &Matrix, out: &mut Matrix, workers: usize) {
    // 1. Light x Light via unified column-bucketed F1 (zero scatter).
    let n_light = plan.light_rows.len();
    let total_light_pairs = *plan.light_work_prefix.last().unwrap_or(&0);
    if n_light > 0 {
        if workers > 1 && total_light_pairs >= 200_000 {
            let ranges = split_by_work(&plan.light_work_prefix, workers);
            let mut cols = split_disjoint_cols(out, &plan.light_rows);
            let mut col_rest = cols.as_mut_slice();
            std::thread::scope(|scope| {
                for range in ranges {
                    let len = range.len();
                    let (chunk, rest) = col_rest.split_at_mut(len);
                    col_rest = rest;
                    scope.spawn(move || {
                        let _scope = crate::parallel::enter_parallel_scope();
                        accumulate_light_range(plan, w, range, chunk);
                    });
                }
            });
        } else {
            let mut cursors = vec![0usize; plan.light_buckets.len()];
            for (q, &j) in plan.light_rows.iter().enumerate() {
                let col_slice = out.col_as_slice_mut(j);
                accumulate_light_row(plan, w, q, j, &mut cursors, col_slice);
            }
        }
    }

    // 2. Heavy x (Heavy + Light) via precomputed matrix-space F2.
    let n_heavy = plan.heavy_rows.len();
    if n_heavy == 0 {
        return;
    }
    let total_heavy_work = *plan.heavy_work_prefix.last().unwrap_or(&0);
    if workers <= 1 || n_heavy < 4 || total_heavy_work < 300_000 {
        accumulate_heavy_serial(plan, w, out);
        return;
    }
    let ranges = split_by_work(&plan.heavy_work_prefix, workers);
    let upper_updates: Vec<(std::ops::Range<usize>, Vec<f64>)> = {
        let mut cols = split_disjoint_cols(out, &plan.heavy_rows);
        let mut col_rest = cols.as_mut_slice();
        std::thread::scope(|scope| {
            let mut jobs = Vec::with_capacity(ranges.len());
            for range in ranges {
                let len = range.len();
                let (chunk, rest) = col_rest.split_at_mut(len);
                col_rest = rest;
                jobs.push((
                    range.clone(),
                    scope.spawn(move || {
                        let _scope = crate::parallel::enter_parallel_scope();
                        accumulate_heavy_range(plan, w, range, chunk)
                    }),
                ));
            }
            jobs.into_iter()
                .map(|(range, job)| (range, job.join().unwrap()))
                .collect()
        })
    };
    // Scatter ONLY light_rows[l] < heavy_rows[p] (small subset).
    for (range, buf) in upper_updates {
        let mut cursor = 0usize;
        for p in range {
            let j = plan.heavy_rows[p];
            let split = plan.heavy_split_light[p];
            let vals = &buf[cursor..cursor + split];
            cursor += split;
            for (&i, &v) in plan.light_rows[..split].iter().zip(vals) {
                out.col_as_slice_mut(i)[j] += v;
            }
        }
    }
}

fn accumulate_light_range(
    plan: &FastBlockPlan,
    w: &Matrix,
    range: std::ops::Range<usize>,
    cols: &mut [&mut [f64]],
) {
    if cols.is_empty() {
        return;
    }
    let first_j = plan.light_rows[range.start];
    let mut cursors: Vec<usize> = plan
        .light_buckets
        .iter()
        .map(|b| b.rows.partition_point(|&i| i < first_j))
        .collect();
    for (local, col_slice) in cols.iter_mut().enumerate() {
        let q = range.start + local;
        let j = plan.light_rows[q];
        accumulate_light_row(plan, w, q, j, &mut cursors, col_slice);
    }
}

#[inline]
fn accumulate_light_row(
    plan: &FastBlockPlan,
    w: &Matrix,
    q: usize,
    j: usize,
    cursors: &mut [usize],
    col_slice: &mut [f64],
) {
    let s0 = plan.light_src_offsets[q];
    let s1 = plan.light_src_offsets[q + 1];
    // Advance bucket cursors once for all source entries in row q.
    for (bkt, cursor) in plan.light_buckets.iter().zip(cursors.iter_mut()) {
        let mut start = *cursor;
        while start < bkt.rows.len() && bkt.rows[start] < j {
            start += 1;
        }
        *cursor = start;
    }
    for s in s0..s1 {
        let br = plan.light_src_r[s] as usize;
        let bc = plan.light_src_c[s] as usize;
        let sval = plan.light_src_val[s];
        let w_br = w.col_as_slice(br);
        if br == bc {
            let two_sval = 2.0 * sval;
            for (bkt, &start) in plan.light_buckets.iter().zip(cursors.iter()) {
                if start == bkt.rows.len() {
                    continue;
                }
                let coeff = two_sval * w_br[bkt.col];
                let rows = &bkt.rows[start..];
                let rs = &bkt.r[start..];
                let vals = &bkt.val[start..];
                for ((&i, &r), &val) in rows.iter().zip(rs).zip(vals) {
                    col_slice[i] += (val * coeff) * w_br[r as usize];
                }
            }
        } else {
            let w_bc = w.col_as_slice(bc);
            for (bkt, &start) in plan.light_buckets.iter().zip(cursors.iter()) {
                if start == bkt.rows.len() {
                    continue;
                }
                let c1 = sval * w_bc[bkt.col];
                let c2 = sval * w_br[bkt.col];
                let rows = &bkt.rows[start..];
                let rs = &bkt.r[start..];
                let vals = &bkt.val[start..];
                for ((&i, &r), &val) in rows.iter().zip(rs).zip(vals) {
                    let ru = r as usize;
                    col_slice[i] += val * (c1 * w_br[ru] + c2 * w_bc[ru]);
                }
            }
        }
    }
}

fn fill_heavy_m_buf(
    plan: &FastBlockPlan,
    w: &Matrix,
    p: usize,
    u_buf: &mut Vec<f64>,
    vt_buf: &mut Vec<f64>,
    m_buf: &mut [f64],
) {
    let side = plan.side;
    let touched =
        &plan.heavy_touched[plan.heavy_touched_offsets[p]..plan.heavy_touched_offsets[p + 1]];
    let mr = touched.len();
    vt_buf.resize(mr * side, 0.0);
    vt_buf[..mr * side].fill(0.0);
    let terms = &plan.heavy_terms[plan.heavy_term_offsets[p]..plan.heavy_term_offsets[p + 1]];
    for &(lr, col, val) in terms {
        let w_c = w.col_as_slice(col as usize);
        let vt_r = &mut vt_buf[lr as usize * side..(lr as usize + 1) * side];
        for (dst, &src) in vt_r.iter_mut().zip(w_c) {
            *dst += val * src;
        }
    }
    if side >= 32 && mr >= 4 && crate::blas_lapack::has_dgemm() {
        u_buf.resize(side * mr, 0.0);
        for (local, &idx) in touched.iter().enumerate() {
            u_buf[local * side..(local + 1) * side].copy_from_slice(w.col_as_slice(idx as usize));
        }
        if crate::blas_lapack::try_gemm(
            MatMut::from_column_major_slice_mut(m_buf, side, side),
            MatRef::from_column_major_slice(&u_buf[..side * mr], side, mr),
            MatRef::from_row_major_slice(&vt_buf[..mr * side], mr, side),
        ) {
            return;
        }
    }
    upper_tri_direct_4col(side, touched, w, &vt_buf[..mr * side], m_buf);
}

#[inline]
fn dot_csr_row(m_buf: &[f64], idxs: &[u32], vals: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&idx, &val) in idxs.iter().zip(vals) {
        sum += val * m_buf[idx as usize];
    }
    sum
}

#[inline]
fn dot_csr_row4(
    m0: &[f64],
    m1: &[f64],
    m2: &[f64],
    m3: &[f64],
    idxs: &[u32],
    vals: &[f64],
) -> [f64; 4] {
    let (mut a0, mut a1, mut a2, mut a3) = (0.0, 0.0, 0.0, 0.0);
    for (&idx, &val) in idxs.iter().zip(vals) {
        let k = idx as usize;
        a0 += val * m0[k];
        a1 += val * m1[k];
        a2 += val * m2[k];
        a3 += val * m3[k];
    }
    [a0, a1, a2, a3]
}

fn accumulate_heavy_serial(plan: &FastBlockPlan, w: &Matrix, out: &mut Matrix) {
    let side = plan.side;
    let n_heavy = plan.heavy_rows.len();
    let n_light = plan.light_rows.len();
    let mut u_buf = Vec::new();
    let mut vt_buf = Vec::new();
    let batch4 = side <= 512 && n_heavy >= 4;
    let area = side * side;
    let mut m_bufs = vec![0.0; if batch4 { 4 * area } else { area }];

    let mut p0 = 0;
    if batch4 {
        while p0 + 4 <= n_heavy {
            for lane in 0..4 {
                fill_heavy_m_buf(
                    plan,
                    w,
                    p0 + lane,
                    &mut u_buf,
                    &mut vt_buf,
                    &mut m_bufs[lane * area..(lane + 1) * area],
                );
            }
            let (m0, rest) = m_bufs.split_at(area);
            let (m1, rest) = rest.split_at(area);
            let (m2, m3) = rest.split_at(area);
            let js = [
                plan.heavy_rows[p0],
                plan.heavy_rows[p0 + 1],
                plan.heavy_rows[p0 + 2],
                plan.heavy_rows[p0 + 3],
            ];
            let splits = [
                plan.heavy_split_light[p0],
                plan.heavy_split_light[p0 + 1],
                plan.heavy_split_light[p0 + 2],
                plan.heavy_split_light[p0 + 3],
            ];
            for (l, &i) in plan.light_rows.iter().enumerate() {
                let a = plan.light_target_offsets[l];
                let b = plan.light_target_offsets[l + 1];
                let acc = dot_csr_row4(
                    m0,
                    m1,
                    m2,
                    m3,
                    &plan.light_target_idx[a..b],
                    &plan.light_target_val[a..b],
                );
                for lane in 0..4 {
                    if l < splits[lane] {
                        out.col_as_slice_mut(i)[js[lane]] += acc[lane];
                    } else {
                        out.col_as_slice_mut(js[lane])[i] += acc[lane];
                    }
                }
            }
            for q in p0..n_heavy {
                let a = plan.heavy_target_offsets[q];
                let b = plan.heavy_target_offsets[q + 1];
                let acc = dot_csr_row4(
                    m0,
                    m1,
                    m2,
                    m3,
                    &plan.heavy_target_idx[a..b],
                    &plan.heavy_target_val[a..b],
                );
                let qi = plan.heavy_rows[q];
                let max_lane = 4.min(q - p0 + 1);
                for lane in 0..max_lane {
                    out.col_as_slice_mut(js[lane])[qi] += acc[lane];
                }
            }
            p0 += 4;
        }
    }
    let m_buf = &mut m_bufs[..area];
    for p in p0..n_heavy {
        fill_heavy_m_buf(plan, w, p, &mut u_buf, &mut vt_buf, m_buf);
        let j = plan.heavy_rows[p];
        let split = plan.heavy_split_light[p];
        for l in 0..split {
            let a = plan.light_target_offsets[l];
            let b = plan.light_target_offsets[l + 1];
            let v = dot_csr_row(
                m_buf,
                &plan.light_target_idx[a..b],
                &plan.light_target_val[a..b],
            );
            out.col_as_slice_mut(plan.light_rows[l])[j] += v;
        }
        let col_j = out.col_as_slice_mut(j);
        for l in split..n_light {
            let a = plan.light_target_offsets[l];
            let b = plan.light_target_offsets[l + 1];
            col_j[plan.light_rows[l]] += dot_csr_row(
                m_buf,
                &plan.light_target_idx[a..b],
                &plan.light_target_val[a..b],
            );
        }
        for q in p..n_heavy {
            let a = plan.heavy_target_offsets[q];
            let b = plan.heavy_target_offsets[q + 1];
            col_j[plan.heavy_rows[q]] += dot_csr_row(
                m_buf,
                &plan.heavy_target_idx[a..b],
                &plan.heavy_target_val[a..b],
            );
        }
    }
}

fn accumulate_heavy_range(
    plan: &FastBlockPlan,
    w: &Matrix,
    range: std::ops::Range<usize>,
    cols: &mut [&mut [f64]],
) -> Vec<f64> {
    let side = plan.side;
    let n_heavy = plan.heavy_rows.len();
    let n_light = plan.light_rows.len();
    let mut u_buf = Vec::new();
    let mut vt_buf = Vec::new();
    let area = side * side;
    let batch4 = side <= 512 && range.len() >= 4;
    let mut m_bufs = vec![0.0; if batch4 { 4 * area } else { area }];
    let upper_len: usize = range.clone().map(|p| plan.heavy_split_light[p]).sum();
    let mut upper_vals = Vec::with_capacity(upper_len);

    let mut local = 0usize;
    if batch4 {
        let mut lane_upper: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
        while local + 4 <= cols.len() {
            let p0 = range.start + local;
            for lane in 0..4 {
                lane_upper[lane].clear();
                fill_heavy_m_buf(
                    plan,
                    w,
                    p0 + lane,
                    &mut u_buf,
                    &mut vt_buf,
                    &mut m_bufs[lane * area..(lane + 1) * area],
                );
            }
            let (m0, rest) = m_bufs.split_at(area);
            let (m1, rest) = rest.split_at(area);
            let (m2, m3) = rest.split_at(area);
            let splits = [
                plan.heavy_split_light[p0],
                plan.heavy_split_light[p0 + 1],
                plan.heavy_split_light[p0 + 2],
                plan.heavy_split_light[p0 + 3],
            ];
            let col_batch = &mut cols[local..local + 4];
            for (l, &i) in plan.light_rows.iter().enumerate() {
                let a = plan.light_target_offsets[l];
                let b = plan.light_target_offsets[l + 1];
                let acc = dot_csr_row4(
                    m0,
                    m1,
                    m2,
                    m3,
                    &plan.light_target_idx[a..b],
                    &plan.light_target_val[a..b],
                );
                for lane in 0..4 {
                    if l < splits[lane] {
                        lane_upper[lane].push(acc[lane]);
                    } else {
                        col_batch[lane][i] += acc[lane];
                    }
                }
            }
            for buf in &lane_upper {
                upper_vals.extend_from_slice(buf);
            }
            for q in p0..n_heavy {
                let a = plan.heavy_target_offsets[q];
                let b = plan.heavy_target_offsets[q + 1];
                let acc = dot_csr_row4(
                    m0,
                    m1,
                    m2,
                    m3,
                    &plan.heavy_target_idx[a..b],
                    &plan.heavy_target_val[a..b],
                );
                let qi = plan.heavy_rows[q];
                let max_lane = 4.min(q - p0 + 1);
                for lane in 0..max_lane {
                    col_batch[lane][qi] += acc[lane];
                }
            }
            local += 4;
        }
    }
    let m_buf = &mut m_bufs[..area];
    for (off, col_j) in cols[local..].iter_mut().enumerate() {
        let p = range.start + local + off;
        fill_heavy_m_buf(plan, w, p, &mut u_buf, &mut vt_buf, m_buf);
        let split = plan.heavy_split_light[p];
        for l in 0..split {
            let a = plan.light_target_offsets[l];
            let b = plan.light_target_offsets[l + 1];
            upper_vals.push(dot_csr_row(
                m_buf,
                &plan.light_target_idx[a..b],
                &plan.light_target_val[a..b],
            ));
        }
        for l in split..n_light {
            let a = plan.light_target_offsets[l];
            let b = plan.light_target_offsets[l + 1];
            col_j[plan.light_rows[l]] += dot_csr_row(
                m_buf,
                &plan.light_target_idx[a..b],
                &plan.light_target_val[a..b],
            );
        }
        for q in p..n_heavy {
            let a = plan.heavy_target_offsets[q];
            let b = plan.heavy_target_offsets[q + 1];
            col_j[plan.heavy_rows[q]] += dot_csr_row(
                m_buf,
                &plan.heavy_target_idx[a..b],
                &plan.heavy_target_val[a..b],
            );
        }
    }
    upper_vals
}

fn upper_tri_direct_4col(side: usize, touched: &[u16], w: &Matrix, vt: &[f64], m: &mut [f64]) {
    let mr = touched.len();
    if mr == 0 {
        for j in 0..side {
            m[j * side..j * side + j + 1].fill(0.0);
        }
        return;
    }
    let mut j0 = 0;
    while j0 + 4 <= side {
        let len = j0 + 1;
        let (m0, rest) = m[j0 * side..].split_at_mut(side);
        let (m1, rest) = rest.split_at_mut(side);
        let (m2, rest) = rest.split_at_mut(side);
        let m3 = &mut rest[..side];
        let (m0, m1, m2, m3) = (
            &mut m0[..len],
            &mut m1[..len],
            &mut m2[..len],
            &mut m3[..len],
        );
        {
            let u0 = &w.col_as_slice(touched[0] as usize)[..len];
            let (v0, v1, v2, v3) = (vt[j0], vt[j0 + 1], vt[j0 + 2], vt[j0 + 3]);
            for i in 0..len {
                let ui = u0[i];
                m0[i] = ui * v0;
                m1[i] = ui * v1;
                m2[i] = ui * v2;
                m3[i] = ui * v3;
            }
        }
        let mut t = 1;
        while t + 1 < mr {
            let u0 = &w.col_as_slice(touched[t] as usize)[..len];
            let u1 = &w.col_as_slice(touched[t + 1] as usize)[..len];
            let vt0 = &vt[t * side + j0..t * side + j0 + 4];
            let vt1 = &vt[(t + 1) * side + j0..(t + 1) * side + j0 + 4];
            let (a0, a1, a2, a3) = (vt0[0], vt0[1], vt0[2], vt0[3]);
            let (b0, b1, b2, b3) = (vt1[0], vt1[1], vt1[2], vt1[3]);
            for i in 0..len {
                let x = u0[i];
                let y = u1[i];
                m0[i] += x * a0 + y * b0;
                m1[i] += x * a1 + y * b1;
                m2[i] += x * a2 + y * b2;
                m3[i] += x * a3 + y * b3;
            }
            t += 2;
        }
        if t < mr {
            let u0 = &w.col_as_slice(touched[t] as usize)[..len];
            let vt0 = &vt[t * side + j0..t * side + j0 + 4];
            let (a0, a1, a2, a3) = (vt0[0], vt0[1], vt0[2], vt0[3]);
            for i in 0..len {
                let x = u0[i];
                m0[i] += x * a0;
                m1[i] += x * a1;
                m2[i] += x * a2;
                m3[i] += x * a3;
            }
        }
        for dj in 1..4 {
            let j = j0 + dj;
            let col = &mut m[j * side..j * side + j + 1];
            for (off, dst) in col[j0 + 1..=j].iter_mut().enumerate() {
                let i = j0 + 1 + off;
                let mut acc = 0.0;
                for (t, &idx) in touched.iter().enumerate() {
                    acc += w.col_as_slice(idx as usize)[i] * vt[t * side + j];
                }
                *dst = acc;
            }
        }
        j0 += 4;
    }
    for j in j0..side {
        let len = j + 1;
        let col = &mut m[j * side..j * side + len];
        let u0 = &w.col_as_slice(touched[0] as usize)[..len];
        let v0 = vt[j];
        for i in 0..len {
            col[i] = u0[i] * v0;
        }
        for (t, &idx) in touched.iter().enumerate().skip(1) {
            let ut = &w.col_as_slice(idx as usize)[..len];
            let vt_j = vt[t * side + j];
            for i in 0..len {
                col[i] += ut[i] * vt_j;
            }
        }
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

    #[test]
    fn fast_plan_batched_heavy_and_mixed_light_match_reference_on_odd_side() {
        let side = 35usize; // non-multiple of 4, >= 32 (exercises dgemm + direct_4col tail + batch4)
        let width = side * (side + 1) / 2;
        let svec_of = |i: usize, j: usize| {
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            c * (c + 1) / 2 + r
        };
        let mut row_entries: Vec<Vec<(usize, f64)>> = Vec::new();
        // Mix nnz=1 (diag and off-diag), nnz=2, nnz=3, nnz=5, nnz=9 so both light and heavy
        // sets have >= 12 rows (exercising 4-row batches and <4 tails in serial and parallel).
        for k in 0..30 {
            let i = k % (side - 1);
            let j = i + 1 + (k / (side - 1));
            row_entries.push(vec![(svec_of(i, j % side), 0.7 - 0.01 * k as f64)]);
        }
        for k in 0..16 {
            let a = (k * 3) % side;
            let b = (a + 5) % side;
            let c = (a + 11) % side;
            row_entries.push(vec![(svec_of(a, a), 0.9), (svec_of(b, c), -0.4)]);
        }
        for k in 0..19 {
            let mut row = Vec::new();
            let count = if k % 2 == 0 { 5 } else { 9 };
            for t in 0..count {
                let a = (k * 7 + t * 5) % side;
                let b = (k * 11 + t * 3 + 1) % side;
                let col = svec_of(a, b);
                if !row.iter().any(|&(c, _)| c == col) {
                    row.push((col, if t % 2 == 0 { 0.6 } else { -0.35 }));
                }
            }
            row_entries.push(row);
        }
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
        update_scaling(&mut scaling, 3);
        let kernel = SparseSchur::new(&form).unwrap();
        let plan = kernel.blocks[0].fast_plan.as_ref().unwrap();
        assert!(plan.light_rows.len() >= 10);
        assert!(plan.heavy_rows.len() >= 10);

        let mut reference = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();
        let poison = f64::from_bits(0x7ff8_0000_0000_0077);
        for threads in [1usize, 4usize] {
            let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { -55.0 });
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
                            "threads={threads} mismatch at ({i},{j}): actual={actual} expected={expected}"
                        );
                    } else {
                        assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
                    }
                }
            }
        }
    }
}
