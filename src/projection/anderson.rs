//! Type-II Anderson acceleration for a fixed-point map in Euclidean coordinates.
use crate::linalg::dot;

// The equality and cone projections can have many slowly contracting modes.
const MAX_HISTORY: usize = 32;
const MIN_HISTORY: usize = 8;
const SHORT_WINDOW_STEPS: usize = MAX_HISTORY;
const HISTORY_BUDGET_BYTES: usize = 32 * 1024 * 1024;
const RELATIVE_RIDGE: f64 = 1e-12;
const MAX_WEIGHT_NORM: f64 = 1e4;

pub(super) struct Anderson {
    changes: Vec<Change>,
    capacity: usize,
    max_capacity: usize,
    short_steps_left: usize,
    gram: [[f64; MAX_HISTORY]; MAX_HISTORY],
    previous_residual: Vec<f64>,
    previous_map: Vec<f64>,
    candidate: Vec<f64>,
    oldest: usize,
    count: usize,
    has_previous: bool,
    accelerated_from: Option<f64>,
}

struct Change {
    residual: Vec<f64>,
    map: Vec<f64>,
}

impl Anderson {
    pub(super) fn new(size: usize) -> Self {
        let bytes_per_change = size.saturating_mul(2 * size_of::<f64>()).max(1);
        // Bound the additional history on large problems while retaining the
        // depth supported before expanding the window. Allocate vectors only
        // when an iteration actually contributes a new secant pair.
        let max_capacity =
            (HISTORY_BUDGET_BYTES / bytes_per_change).clamp(MIN_HISTORY, MAX_HISTORY);
        Self {
            changes: Vec::with_capacity(max_capacity),
            capacity: MIN_HISTORY,
            max_capacity,
            short_steps_left: SHORT_WINDOW_STEPS,
            gram: [[0.0; MAX_HISTORY]; MAX_HISTORY],
            previous_residual: vec![0.0; size],
            previous_map: vec![0.0; size],
            candidate: vec![0.0; size],
            oldest: 0,
            count: 0,
            has_previous: false,
            accelerated_from: None,
        }
    }

    pub(super) fn apply(&mut self, input: &[f64], residual: &[f64], next: &mut [f64]) {
        assert_eq!(input.len(), self.previous_map.len());
        assert_eq!(residual.len(), input.len());
        assert_eq!(next.len(), input.len());
        // A plain Douglas–Rachford step cannot increase the fixed-point
        // residual. If extrapolation doubled it, return to the saved plain
        // step and discard the history that produced the rejected candidate.
        if let Some(previous) = self.accelerated_from.take()
            && dot(residual, residual) > 4.0 * previous
            && input == self.candidate.as_slice()
        {
            next.copy_from_slice(&self.previous_map);
            self.count = 0;
            self.has_previous = false;
            return;
        }
        for ((next, &input), &residual) in next.iter_mut().zip(input).zip(residual) {
            *next = input + residual;
        }
        // Give fast-converging maps a short window. Restart once when widening
        // so a secant from the short window cannot cross the restart.
        if self.short_steps_left > 0 {
            self.short_steps_left -= 1;
        } else if self.capacity < self.max_capacity {
            self.capacity = self.max_capacity;
            self.oldest = 0;
            self.count = 0;
            self.has_previous = false;
        }
        if self.has_previous {
            self.push_change(residual, next);
        }
        self.previous_residual.copy_from_slice(residual);
        self.previous_map.copy_from_slice(next);
        self.has_previous = true;

        if self.count == 0 {
            return;
        }
        let Some(weights) = self.weights(residual) else {
            self.count = 0;
            return;
        };

        self.candidate.copy_from_slice(next);
        for (age, &weight) in weights[..self.count].iter().enumerate() {
            let change = &self.changes[(self.oldest + age) % self.capacity];
            for (coordinate, &delta) in self.candidate.iter_mut().zip(&change.map) {
                *coordinate -= weight * delta;
            }
        }
        if self.candidate.iter().all(|value| value.is_finite()) {
            self.accelerated_from = Some(dot(residual, residual));
            next.copy_from_slice(&self.candidate);
        } else {
            self.count = 0;
        }
    }

    fn push_change(&mut self, residual: &[f64], map: &[f64]) {
        let slot = (self.oldest + self.count) % self.capacity;
        if self.count == self.capacity {
            self.oldest = (self.oldest + 1) % self.capacity;
        } else {
            self.count += 1;
        }
        if slot == self.changes.len() {
            self.changes.push(Change {
                residual: vec![0.0; residual.len()],
                map: vec![0.0; map.len()],
            });
        }
        let change = &mut self.changes[slot];
        for (delta, (&current, &previous)) in change
            .residual
            .iter_mut()
            .zip(residual.iter().zip(&self.previous_residual))
        {
            *delta = current - previous;
        }
        for (delta, (&current, &previous)) in change
            .map
            .iter_mut()
            .zip(map.iter().zip(&self.previous_map))
        {
            *delta = current - previous;
        }

        for age in 0..self.count {
            let other = (self.oldest + age) % self.capacity;
            let product = dot(&self.changes[slot].residual, &self.changes[other].residual);
            self.gram[slot][other] = product;
            self.gram[other][slot] = product;
        }
    }

    fn weights(&self, residual: &[f64]) -> Option<[f64; MAX_HISTORY]> {
        let mut gram = [[0.0; MAX_HISTORY]; MAX_HISTORY];
        let mut rhs = [0.0; MAX_HISTORY];
        // Fit the current residual to adjacent residual differences. Scale
        // columns before regularization so small recent steps retain weight.
        let mut scales = [1.; MAX_HISTORY];
        for i in 0..self.count {
            let row = (self.oldest + i) % self.capacity;
            let length = self.gram[row][row].sqrt();
            if length > 0. {
                scales[i] = length;
            }
            rhs[i] = dot(&self.changes[row].residual, residual) / scales[i];
        }
        for (i, gram_row) in gram[..self.count].iter_mut().enumerate() {
            let row = (self.oldest + i) % self.capacity;
            for (j, entry) in gram_row[..self.count].iter_mut().enumerate() {
                let column = (self.oldest + j) % self.capacity;
                *entry = self.gram[row][column] / scales[i] / scales[j];
            }
        }
        let trace: f64 = (0..self.count).map(|i| gram[i][i]).sum();
        let ridge = RELATIVE_RIDGE * (trace / self.count as f64).max(1e-32);
        cholesky_solve(&mut gram, &mut rhs, self.count, ridge)?;
        for (weight, scale) in rhs[..self.count].iter_mut().zip(scales) {
            *weight /= scale;
        }
        let norm: f64 = rhs[..self.count].iter().map(|q| q.abs()).sum();
        (norm <= MAX_WEIGHT_NORM).then_some(rhs)
    }
}

fn cholesky_solve(
    gram: &mut [[f64; MAX_HISTORY]; MAX_HISTORY],
    rhs: &mut [f64; MAX_HISTORY],
    size: usize,
    ridge: f64,
) -> Option<()> {
    for i in 0..size {
        for j in 0..=i {
            let cross = dot(&gram[i][..j], &gram[j][..j]);
            let entry = gram[i][j] - cross;
            if i == j {
                let pivot = entry + ridge;
                if !pivot.is_finite() || pivot <= 0.0 {
                    return None;
                }
                gram[i][i] = pivot.sqrt();
            } else {
                gram[i][j] = entry / gram[j][j];
            }
        }
        rhs[i] = (rhs[i] - dot(&gram[i][..i], &rhs[..i])) / gram[i][i];
    }
    for i in (0..size).rev() {
        let cross: f64 = (i + 1..size).map(|j| gram[j][i] * rhs[j]).sum();
        rhs[i] = (rhs[i] - cross) / gram[i][i];
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerates_linear_fixed_point() {
        let mut anderson = Anderson::new(1);
        let mut next = [0.0];
        // T(x) = x / 2 + 1, and x* = 2.
        anderson.apply(&[0.0], &[1.0], &mut next);
        assert_eq!(next, [1.0]);
        anderson.apply(&[1.0], &[0.5], &mut next);
        assert!((next[0] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn rejected_trial_recovers_the_saved_plain_step() {
        let mut anderson = Anderson::new(1);
        let mut next = [0.];
        anderson.apply(&[0.], &[1.], &mut next);
        anderson.apply(&[1.], &[0.5], &mut next);
        let trial = next;
        assert!((trial[0] - 2.).abs() < 1e-10);
        anderson.apply(&trial, &[1.1], &mut next);
        assert_eq!(next, [1.5]);
        anderson.apply(&[1.5], &[0.25], &mut next);
        assert_eq!(next, [1.75]);
        anderson.apply(&[1.75], &[0.125], &mut next);
        assert!((next[0] - 2.).abs() < 1e-10);
    }

    #[test]
    fn resolves_many_principal_angles_before_the_iteration_limit() {
        // DR for two linear subspaces acts on each principal plane as a
        // rotation by its angle followed by a contraction by its cosine.
        let mut iterate = [1.0; 24];
        let mut residual = [0.0; 24];
        let mut next = [0.0; 24];
        let mut anderson = Anderson::new(iterate.len());
        for _ in 0..SHORT_WINDOW_STEPS + 40 {
            let (points, _) = iterate.as_chunks::<2>();
            let (residuals, _) = residual.as_chunks_mut::<2>();
            for (i, (x, r)) in points.iter().zip(residuals).enumerate() {
                let angle = (i + 1) as f64 * std::f64::consts::PI / 26.0;
                let (sin, cos) = angle.sin_cos();
                r[0] = cos * (cos * x[0] - sin * x[1]) - x[0];
                r[1] = cos * (sin * x[0] + cos * x[1]) - x[1];
            }
            if dot(&residual, &residual).sqrt() < 1e-10 {
                return;
            }
            anderson.apply(&iterate, &residual, &mut next);
            std::mem::swap(&mut iterate, &mut next);
        }
        panic!(
            "unresolved projection modes: residual {}",
            dot(&residual, &residual).sqrt()
        );
    }

    #[test]
    fn fits_small_and_large_residual_changes() {
        let mut anderson = Anderson::new(2);
        let mut next = [0.; 2];
        for residual in [[0., 0.], [1., 0.], [1., 1e-8]] {
            anderson.apply(&[0., 0.], &residual, &mut next);
        }
        // The two successive changes are orthogonal and differ by eight
        // orders of magnitude. Each contributes once to the current residual.
        let weights = anderson.weights(&[1., 1e-8]).unwrap();
        assert!((weights[0] - 1.).abs() < 1e-10);
        assert!((weights[1] - 1.).abs() < 1e-10);
    }

    #[test]
    fn evicts_oldest_difference_in_rank_deficient_history() {
        let mut anderson = Anderson::new(2);
        // Exercise wraparound when the memory budget limits the window.
        anderson.max_capacity = MIN_HISTORY;
        assert!(anderson.changes.is_empty());
        let mut next = [0.0; 2];
        for i in 0..3 * anderson.capacity {
            let x = 1.0 + (i as f64) / 16.0;
            let input = [x, -x];
            let residual = [1.0 - 0.5 * x, -1.0 + 0.5 * x];
            anderson.apply(&input, &residual, &mut next);
            if i > 0 {
                assert!((next[0] - 2.0).abs() < 1e-10);
                assert!((next[1] + 2.0).abs() < 1e-10);
            }
        }
        assert_eq!(anderson.count, anderson.capacity);
        assert_eq!(anderson.changes.len(), anderson.capacity);
        assert_eq!(anderson.oldest, anderson.capacity - 1);
    }

    #[test]
    fn sizes_history_by_coordinate_count() {
        let coordinates = HISTORY_BUDGET_BYTES / (16 * 2 * size_of::<f64>());
        let anderson = Anderson::new(coordinates);
        assert_eq!(anderson.max_capacity, 16);
        assert!(anderson.changes.is_empty());
    }

    #[test]
    fn falls_back_when_weights_are_large_and_recovers() {
        let mut anderson = Anderson::new(1);
        let mut next = [0.0];
        anderson.apply(&[0.0], &[1.0], &mut next);
        anderson.apply(&[1.0], &[1.0 - 1e-8], &mut next);
        assert_eq!(next, [2.0 - 1e-8]);
        assert_eq!(anderson.count, 0);
        anderson.apply(&[2.0], &[0.5], &mut next);
        assert!((next[0] - 3.0).abs() < 1e-7);
    }
}
