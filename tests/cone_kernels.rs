use hermiferro::ipm::RealPsdCone;

// Test matrices use independent scalar column-major construction and svec
// packing, rather than the cone's private matrix conversion helpers.
fn packed(matrix: &[f64], n: usize) -> Vec<f64> {
    let mut result = Vec::new();
    for j in 0..n {
        for i in 0..=j {
            result.push(matrix[i + j * n] * if i == j { 1. } else { 2_f64.sqrt() });
        }
    }
    result
}

fn identity(n: usize) -> Vec<f64> {
    let mut matrix = vec![0.; n * n];
    for i in 0..n {
        matrix[i + i * n] = 1.;
    }
    packed(&matrix, n)
}

fn rotated_spectrum(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let norm: f64 = (1..=n).map(|i| (i * i) as f64).sum();
    let q = |i: usize, j: usize| {
        (if i == j { 1. } else { 0. }) - 2. * ((i + 1) * (j + 1)) as f64 / norm
    };
    let mut matrix = vec![0.; n * n];
    for j in 0..n {
        for i in 0..n {
            matrix[i + j * n] = (0..n).map(|k| q(i, k) * values[k] * q(j, k)).sum();
        }
    }
    packed(&matrix, n)
}

fn pair(n: usize, s: &[f64], z: &[f64]) -> (RealPsdCone, RealPsdCone) {
    let mut implicit = RealPsdCone::new(n, true);
    let mut explicit = RealPsdCone::new(n, false);
    assert!(implicit.update_scaling(s, z));
    assert!(explicit.update_scaling(s, z));
    (implicit, explicit)
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} != {b}");
    }
}

#[test]
fn small_implicit_steps_match_known_rotated_spectra_and_explicit_oracle() {
    for n in [3, 4, 8, 11, 16, 17] {
        let state = identity(n);
        let zeros = vec![0.; state.len()];
        let (mut implicit, mut explicit) = pair(n, &state, &state);
        let mut spectrum: Vec<_> = (0..n).map(|i| 0.3 + i as f64 / 8.).collect();
        spectrum[0] = -2.;
        let direction = rotated_spectrum(&spectrum);
        for cap in [
            0.25,
            0.5 * (1. - 8. * f64::EPSILON),
            0.5,
            0.5 * (1. + 8. * f64::EPSILON),
            0.75,
        ] {
            let actual = implicit.step_length(&direction, &zeros, cap);
            let expected = explicit.step_length(&direction, &zeros, cap);
            close(&[actual.0, actual.1], &[expected.0, expected.1]);
            close(&[actual.0, actual.1], &[cap.min(0.5), cap]);
            if cap == 0.25 {
                assert_eq!(actual, (cap, cap));
            }
            if cap == 0.75 {
                assert!(actual.0 < cap, "An infeasible cap must not be returned");
            }
        }
        spectrum.fill(0.);
        spectrum[0] = 1.;
        let positive = rotated_spectrum(&spectrum);
        assert_eq!(implicit.step_length(&positive, &zeros, 0.7), (0.7, 0.7));
        assert_eq!(implicit.step_length(&zeros, &zeros, 0.7), (0.7, 0.7));
    }
}

fn spd_state(n: usize, alternate: bool) -> Vec<f64> {
    let mut matrix = vec![0.; n * n];
    for j in 0..n {
        for i in 0..n {
            let vector = |k: usize| {
                let sign = if alternate && k.is_multiple_of(2) {
                    -1.
                } else {
                    1.
                };
                sign * 0.2 * (k + 1) as f64 / n as f64
            };
            matrix[i + j * n] = vector(i) * vector(j)
                + if i == j {
                    1.5 + 0.1 * i as f64 + if alternate { 0.7 } else { 0. }
                } else {
                    0.
                };
        }
    }
    packed(&matrix, n)
}

#[test]
fn consecutive_step_and_scaling_updates_preserve_public_cone_operations() {
    for n in [4, 8, 11, 16] {
        let mut s = spd_state(n, false);
        let mut z = spd_state(n, true);
        let (mut implicit, mut explicit) = pair(n, &s, &z);
        for generation in 0..2 {
            let scaling = implicit.congruence_scaling().to_vec();
            let probe: Vec<_> = (0..s.len()).map(|i| (i % 7) as f64 / 13. - 0.2).collect();
            let mut before = vec![0.; s.len()];
            implicit.mul_hs(&mut before, &probe);
            for (kz, ks) in [(-0.2, -0.3), (-2., -0.4), (-0.4, -2.), (0.1, 0.2)] {
                let dz: Vec<_> = z.iter().map(|v| kz * v).collect();
                let ds: Vec<_> = s.iter().map(|v| ks * v).collect();
                let actual = implicit.step_length(&dz, &ds, 0.8);
                let expected = explicit.step_length(&dz, &ds, 0.8);
                close(&[actual.0, actual.1], &[expected.0, expected.1]);
                assert_eq!(implicit.congruence_scaling(), scaling);
                let mut after = vec![0.; s.len()];
                let mut oracle = vec![0.; s.len()];
                implicit.mul_hs(&mut after, &probe);
                explicit.mul_hs(&mut oracle, &probe);
                close(&after, &before);
                close(&after, &oracle);
            }
            if generation == 0 {
                s.iter_mut().for_each(|v| *v *= 1.3);
                z.iter_mut().for_each(|v| *v *= 0.8);
                assert!(implicit.update_scaling(&s, &z));
                assert!(explicit.update_scaling(&s, &z));
                assert_ne!(implicit.congruence_scaling(), scaling);
                close(implicit.congruence_scaling(), explicit.congruence_scaling());
            }
        }
    }
}

#[test]
fn noncommuting_directions_under_nonidentity_scaling_match_explicit_cones() {
    for n in [4, 8, 11, 16] {
        let s = spd_state(n, false);
        let z = spd_state(n, true);
        let (mut implicit, mut explicit) = pair(n, &s, &z);
        let mut matrix = vec![0.; n * n];
        for j in 0..n {
            for i in 0..n {
                matrix[i + j * n] = ((i + j + 1) as f64).sin() / n as f64;
            }
        }
        let direction = packed(&matrix, n);
        let dz: Vec<_> = z
            .iter()
            .zip(&direction)
            .map(|(v, d)| -1.3 * v + d)
            .collect();
        let ds: Vec<_> = s
            .iter()
            .zip(&direction)
            .map(|(v, d)| -0.3 * v - 0.7 * d)
            .collect();
        for cap in [0.05, 0.5, 1.] {
            let actual = implicit.step_length(&dz, &ds, cap);
            let expected = explicit.step_length(&dz, &ds, cap);
            close(&[actual.0, actual.1], &[expected.0, expected.1]);
            if cap == 0.05 {
                assert_eq!(actual, (cap, cap));
            }
            if cap == 1. {
                assert!(actual.0 < cap);
            }
        }
    }
}
