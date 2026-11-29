use hermiferro::block_diagonal::PsdBlockDiagonal;
use hermiferro::linalg::Matrix;
use hermiferro::schur::{SparseSchur, required_bytes};
use hermiferro::{BlockPsdEquality, SparseCoo};

fn col_major(values: &[&[f64]]) -> Vec<f64> {
    let n = values.len();
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        for row in values {
            out.push(row[j]);
        }
    }
    out
}

fn fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
    let form = BlockPsdEquality {
        b_matrix: SparseCoo {
            shape: [6, 9],
            row: vec![0, 1, 2, 3, 3, 3, 3, 3, 4, 4, 5],
            col: vec![0, 1, 3, 0, 1, 4, 6, 7, 7, 8, 5],
            value: vec![1.2, -0.7, 0.9, -0.4, 0.6, -1.1, 0.3, -0.8, 1.3, -0.5, 0.2],
        },
        b: vec![0.0; 6],
        c: vec![0.0; 9],
        blocks: vec![3, 2],
        objective_offset: 0.0,
        source_objective_sign: 1,
        scales: vec![
            1.0,
            2_f64.sqrt(),
            1.0,
            2_f64.sqrt(),
            2_f64.sqrt(),
            1.0,
            1.0,
            2_f64.sqrt(),
            1.0,
        ],
    };
    let mut scaling = PsdBlockDiagonal::identity(&[3, 2]).unwrap();
    scaling
        .set_block_column_major(
            0,
            &col_major(&[&[2.2, 0.4, -0.2], &[0.4, 1.8, 0.3], &[-0.2, 0.3, 1.5]]),
        )
        .unwrap();
    scaling
        .set_block_column_major(1, &col_major(&[&[1.6, -0.35], &[-0.35, 2.1]]))
        .unwrap();
    (form, scaling)
}

#[test]
fn compressed_symmetric_entries_match_full_svec_operator() {
    let (form, scaling) = fixture();
    let actual = SparseSchur::new(&form)
        .unwrap()
        .assemble_blocks(&scaling, required_bytes(6).unwrap())
        .unwrap();
    // Explicit coordinates and full dense congruences give an independent H.
    // This reference never contracts compressed symmetric coefficient entries.
    let coordinates = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 1),
        (0, 0, 2),
        (0, 1, 2),
        (0, 2, 2),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 1),
    ];
    let mut h = [[0.0; 9]; 9];
    for (k, &(block, i, j)) in coordinates.iter().enumerate() {
        let n = form.blocks[block];
        let mut basis = Matrix::zeros(n, n);
        let coefficient = if i == j { 1.0 } else { 1.0 / 2_f64.sqrt() };
        basis[(i, j)] = coefficient;
        basis[(j, i)] = coefficient;
        let w = &scaling.blocks()[block];
        for (l, &(other_block, r, s)) in coordinates.iter().enumerate() {
            if other_block != block {
                continue;
            }
            let mut value = 0.0;
            for a in 0..n {
                for b in 0..n {
                    value += w[(r, a)] * basis[(a, b)] * w[(b, s)];
                }
            }
            h[l][k] = value * if r == s { 1.0 } else { 2_f64.sqrt() };
        }
    }
    let mut b = [[0.0; 9]; 6];
    for k in 0..form.b_matrix.value.len() {
        b[form.b_matrix.row[k]][form.b_matrix.col[k]] = form.b_matrix.value[k];
    }
    for i in 0..6 {
        for j in 0..6 {
            let mut expected = 0.0;
            for k in 0..9 {
                for l in 0..9 {
                    expected += b[i][k] * h[k][l] * b[j][l];
                }
            }
            assert!(
                (actual[(i, j)] - expected).abs() < 2e-12,
                "Schur entry ({i},{j}): {} != {expected}",
                actual[(i, j)]
            );
            assert_eq!(actual[(i, j)], actual[(j, i)]);
        }
    }
}

#[test]
fn compressed_contraction_keeps_dimension_cap_and_finite_guards() {
    let (form, scaling) = fixture();
    let kernel = SparseSchur::new(&form).unwrap();
    let bytes = required_bytes(form.b.len()).unwrap();
    assert!(kernel.assemble_blocks(&scaling, bytes - 1).is_err());
    assert!(kernel.assemble_blocks(&scaling, bytes).is_ok());
    let short = PsdBlockDiagonal::identity(&[3]).unwrap();
    assert!(kernel.assemble_blocks(&short, bytes).is_err());
    let wrong = PsdBlockDiagonal::identity(&[2, 2]).unwrap();
    assert!(kernel.assemble_blocks(&wrong, bytes).is_err());
    let mut overflow = form;
    overflow.b_matrix.value[0] = 1e308;
    assert!(
        SparseSchur::new(&overflow)
            .unwrap()
            .assemble_blocks(&scaling, bytes)
            .is_err()
    );
}

#[test]
fn randomized_mixed_rows_match_dense_trace_reference() {
    // Deterministic randomized inputs, no additional RNG dependency.
    let mut state = 0x193af235_u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 32) as f64 / u32::MAX as f64) - 0.5
    };
    for trial in 0..20 {
        let blocks = vec![4, 3, 1];
        let m = 39; // Exercise many singleton rows alongside the general fallback.
        let mut coordinates = Vec::new();
        let mut scales = Vec::new();
        for (block, &n) in blocks.iter().enumerate() {
            for j in 0..n {
                for i in 0..=j {
                    coordinates.push((block, i, j));
                    scales.push(if i == j { 1.0 } else { 2_f64.sqrt() });
                }
            }
        }
        let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        for (b_idx, &n) in blocks.iter().enumerate() {
            let a = Matrix::from_fn(n, n, |_, _| random());
            let mut vals = Vec::with_capacity(n * n);
            for j in 0..n {
                for i in 0..n {
                    let s: f64 = (0..n).map(|k| a[(i, k)] * a[(j, k)]).sum();
                    vals.push(s + if i == j { 1.0 } else { 0.0 });
                }
            }
            scaling.set_block_column_major(b_idx, &vals).unwrap();
        }
        let nvars = coordinates.len();
        let mut coo = SparseCoo {
            shape: [m, nvars],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        let mut dense: Vec<Vec<Matrix>> = (0..m)
            .map(|_| blocks.iter().map(|&n| Matrix::zeros(n, n)).collect())
            .collect();
        for (row, row_blocks) in dense.iter_mut().enumerate() {
            for (column, &(block, i, j)) in coordinates.iter().enumerate() {
                // Many singleton offdiagonals; other rows mix diagonal,
                // offdiagonal and multiple blocks. Empty rows occur too.
                let selected = if row < 33 {
                    column == 1 + 2 * (row % 2)
                } else {
                    row != 38 && (column + row + trial) % 3 == 0
                };
                if !selected {
                    continue;
                }
                let value = random();
                coo.row.push(row);
                coo.col.push(column);
                coo.value.push(value);
                row_blocks[block][(i, j)] = value / scales[column];
                row_blocks[block][(j, i)] = value / scales[column];
            }
        }
        let form = BlockPsdEquality {
            b_matrix: coo,
            b: vec![0.0; m],
            c: vec![0.0; nvars],
            blocks,
            objective_offset: 0.0,
            source_objective_sign: 1,
            scales,
        };
        let actual = SparseSchur::new(&form)
            .unwrap()
            .assemble_blocks(&scaling, required_bytes(m).unwrap())
            .unwrap();
        for i in 0..m {
            for j in 0..m {
                let mut expected = 0.0;
                for (block, w) in scaling.blocks().iter().enumerate() {
                    let n = w.nrows();
                    // Independent dense multiplication and Frobenius product.
                    let wa = Matrix::from_fn(n, n, |r, c| {
                        (0..n)
                            .map(|k| w[(r, k)] * dense[j][block][(k, c)])
                            .sum::<f64>()
                    });
                    let waw = Matrix::from_fn(n, n, |r, c| {
                        (0..n).map(|k| wa[(r, k)] * w[(k, c)]).sum::<f64>()
                    });
                    for r in 0..n {
                        for c in 0..n {
                            expected += dense[i][block][(r, c)] * waw[(r, c)];
                        }
                    }
                }
                assert!(
                    (actual[(i, j)] - expected).abs() <= 2e-12 * (1.0 + expected.abs()),
                    "trial {trial}, ({i},{j})"
                );
                assert_eq!(actual[(i, j)], actual[(j, i)]);
            }
        }
    }
}
