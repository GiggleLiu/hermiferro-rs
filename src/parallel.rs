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

/// Reserve a team from a process-wide reusable pool for a colmat compute phase.
/// Concurrent solves (or nested calls on the same thread) fall back to `Par::Seq`
/// without blocking while another call holds the pool.
#[inline]
pub(crate) fn with_par<R>(threads: usize, large: bool, f: impl FnOnce(Par<'_>) -> R) -> R {
    static POOL: Mutex<Option<threadteam::Pool>> = Mutex::new(None);
    if threads <= 1 || !large {
        return f(Par::Seq);
    }
    let width = worker_count(threads);
    if width <= 1 {
        return f(Par::Seq);
    }
    let mut guard = match POOL.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => return f(Par::Seq),
    };
    let need_rebuild = guard.as_ref().is_none_or(|pool| pool.width().get() < width);
    if need_rebuild {
        // Join the narrower pool's workers before building a wider pool.
        drop(guard.take());
        let Ok(pool) = threadteam::Pool::builder()
            .threads(width)
            .thread_name(|i| format!("hermiferro-{i}"))
            .acquire_timeout(std::time::Duration::from_secs(30))
            .build()
        else {
            return f(Par::Seq);
        };
        *guard = Some(pool);
    }
    let Some(pool) = guard.take() else {
        return f(Par::Seq);
    };
    let team = match pool.into_team(width) {
        Ok(team) => team,
        Err(err) => {
            *guard = Some(err.into_pool());
            return f(Par::Seq);
        }
    };
    // Always return the pool to `POOL`, even if `f` panics, so reserved workers
    // are released promptly and subsequent calls keep reusing the pool.
    struct ReturnTeam<'a> {
        slot: &'a mut Option<threadteam::Pool>,
        team: Option<threadteam::Team>,
    }
    impl Drop for ReturnTeam<'_> {
        fn drop(&mut self) {
            if let Some(team) = self.team.take() {
                *self.slot = Some(team.into_pool());
            }
        }
    }
    let held = ReturnTeam {
        slot: &mut guard,
        team: Some(team),
    };
    let team_ref = held.team.as_ref().expect("team held for call");
    let mut exec = team_ref.exec(width);
    exec.team(|token| f(Par::Team(token)))
        .expect("a team token for an idle team")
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    // Serialize tests that assert exclusive ownership of the process-wide `POOL`.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn with_par_reuses_pool_across_varying_widths_and_nested_calls() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cap = worker_count(4);
        if cap < 2 {
            return;
        }
        // Grow, shrink, and alternate widths without losing team authority.
        for requested in [2, cap, 2, cap.min(3), cap] {
            let expected = worker_count(requested);
            let seen = with_par(requested, true, |par| {
                // Nested call on the same thread must fall back to Seq without deadlocking.
                let nested = with_par(requested, true, |inner| inner.degree());
                assert_eq!(nested, 1);
                par.degree()
            });
            assert_eq!(seen, expected);
        }
        // Small or single-thread requests stay sequential.
        assert_eq!(with_par(cap, false, |par| par.degree()), 1);
        assert_eq!(with_par(1, true, |par| par.degree()), 1);
    }

    #[test]
    fn with_par_recovers_pool_after_panic_and_falls_back_when_contended() {
        let _serial = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cap = worker_count(2);
        if cap < 2 {
            return;
        }
        let panicked = std::panic::catch_unwind(|| {
            with_par(2, true, |par| {
                assert_eq!(par.degree(), 2);
                panic!("simulated kernel panic");
            });
        });
        assert!(panicked.is_err());
        // The Drop guard must have returned the pool so the next call still gets a team.
        assert_eq!(with_par(2, true, |par| par.degree()), 2);

        // While one thread holds the pool, a concurrent caller runs sequentially without blocking.
        let entered = Arc::new(Barrier::new(2));
        let done = Arc::new(Barrier::new(2));
        let entered_bg = Arc::clone(&entered);
        let done_bg = Arc::clone(&done);
        let handle = std::thread::spawn(move || {
            with_par(2, true, |par| {
                entered_bg.wait();
                done_bg.wait();
                par.degree()
            })
        });
        entered.wait();
        let contended = with_par(2, true, |par| par.degree());
        done.wait();
        let holder = handle.join().unwrap();
        assert_eq!(holder, 2);
        assert_eq!(contended, 1);
    }
}
