//! Thread budgets for disjoint block work and scoped colmat kernels.
use colmat::Par;
use std::sync::{Mutex, OnceLock, TryLockError};

thread_local! {
    static PARALLEL_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn in_parallel_scope() -> bool {
    PARALLEL_DEPTH.get() != 0
}

/// The guard must drop on the thread that entered the scope.
#[must_use]
pub(crate) struct ParallelScope(std::marker::PhantomData<std::rc::Rc<()>>);

pub(crate) fn enter_parallel_scope() -> ParallelScope {
    PARALLEL_DEPTH.set(PARALLEL_DEPTH.get() + 1);
    ParallelScope(std::marker::PhantomData)
}

impl Drop for ParallelScope {
    fn drop(&mut self) {
        PARALLEL_DEPTH.set(PARALLEL_DEPTH.get() - 1);
    }
}

pub(crate) fn worker_count(requested: usize) -> usize {
    static AVAILABLE: OnceLock<usize> = OnceLock::new();
    if requested <= 1 {
        return 1;
    }
    requested
        .min(*AVAILABLE.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from)))
}

/// Reserve a team only for a colmat compute phase. Concurrent solves can
/// continue sequentially while another solve holds the process's team.
#[inline]
pub(crate) fn with_par<R>(threads: usize, large: bool, f: impl FnOnce(Par<'_>) -> R) -> R {
    static TEAM: Mutex<()> = Mutex::new(());
    if threads <= 1 || !large {
        return f(Par::Seq);
    }
    let guard = match TEAM.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    };
    if let Some(_guard) = guard {
        colmat::team::with_team(threads, f)
    } else {
        f(Par::Seq)
    }
}

/// A small dense block has little work per worker, especially in SVD and
/// eigensolves. Reserve wider teams deterministically as block side grows.
#[inline]
pub(crate) fn with_psd_par<R>(threads: usize, side: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
    if threads <= 1 || side < 256 {
        return f(Par::Seq);
    }
    let width = threads.min(side.div_ceil(96).max(2));
    with_par(width, true, f)
}

/// Partition adjacent blocks by cubic PSD work. Small products run inline.
pub(crate) fn block_groups(costs: impl Iterator<Item = usize>, threads: usize) -> Vec<usize> {
    let costs: Vec<_> = costs.collect();
    let nontrivial = costs.iter().filter(|&&c| c > 0).count();
    let total: usize = costs.iter().copied().fold(0, usize::saturating_add);
    if nontrivial < 2 || total < 4096 || threads <= 1 {
        return Vec::new();
    }
    // Small PSD products spend a substantial fraction of a phase starting
    // workers. Increase the number of groups as their cubic work grows.
    let workers = threads.min(nontrivial).min(total.div_ceil(8192).max(2));
    let target = total.div_ceil(workers);
    let mut groups = Vec::new();
    let mut work = 0usize;
    let mut start = 0;
    for (i, &cost) in costs.iter().enumerate() {
        work = work.saturating_add(cost);
        if work >= target && groups.len() + 1 < workers && i + 1 < costs.len() {
            groups.push(i + 1 - start);
            start = i + 1;
            work = 0;
        }
    }
    groups.push(costs.len() - start);
    if groups.len() == 1 {
        groups.clear();
    }
    groups
}

/// Lend disjoint contiguous panels of a column-major Schur matrix.
pub(crate) fn dense_columns(
    out: &mut crate::linalg::Matrix,
    workers: usize,
    f: impl Fn(usize, colmat::MatMut<'_, f64>) -> crate::Result<()> + Sync,
) -> crate::Result<()> {
    let width = out.ncols();
    let chunk = width.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(workers);
        let mut remaining = out.as_mut();
        for first in (0..width).step_by(chunk) {
            let (panel, rest) = remaining.split_at_col_mut(chunk.min(width - first));
            remaining = rest;
            let f = &f;
            jobs.push(scope.spawn(move || {
                let _scope = enter_parallel_scope();
                f(first, panel)
            }));
        }
        for job in jobs {
            job.join().unwrap()?;
        }
        Ok(())
    })
}
