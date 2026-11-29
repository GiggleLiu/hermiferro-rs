use hermiferro::block_diagonal::PsdBlockDiagonal;
use hermiferro::linalg::{Matrix, smat, svec};
use hermiferro::schur::SparseSchur;
use hermiferro::{BlockPsdEquality, SparseCoo};

fn reference(op: &PsdBlockDiagonal, input: &[f64]) -> Vec<f64> {
    let mut offset = 0;
    let mut result = Vec::new();
    for g in op.blocks() {
        let n = g.nrows();
        let width = n * (n + 1) / 2;
        let x = smat(&input[offset..offset + width], n).unwrap();
        // Explicit four-index multiplication is an independent Kronecker action.
        let y = Matrix::from_fn(n, n, |i, j| {
            let mut sum = 0.0;
            for k in 0..n {
                for l in 0..n {
                    sum += g[(i, k)] * x[(k, l)] * g[(l, j)];
                }
            }
            sum
        });
        result.extend(svec(&y).unwrap());
        offset += width;
    }
    result
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 2e-11, "{x} != {y}");
    }
}

#[test]
fn mixed_blocks_reuse_workspace_and_update() {
    let mut op = PsdBlockDiagonal::identity(&[1, 2, 3]).unwrap();
    let input = [0.4, -1.0, 0.7, 2.0, 1.0, -0.2, 0.9, 0.3, -0.8, 1.2];
    let mut output = [0.0; 10];
    op.apply(&input, &mut output).unwrap();
    close(&output, &input);
    op.set_block_column_major(0, &[2.0]).unwrap();
    op.set_block_column_major(1, &[2.0, 0.4, 0.4, 1.0]).unwrap();
    op.set_block_column_major(2, &[3.0, 0.3, -0.2, 0.3, 2.0, 0.5, -0.2, 0.5, 1.5])
        .unwrap();
    let expected = reference(&op, &input);
    for _ in 0..3 {
        output.fill(99.0);
        op.apply(&input, &mut output).unwrap();
        close(&output, &expected);
    }
    op.set_block_column_major(1, &[1.0, -0.2, -0.2, 3.0])
        .unwrap();
    let expected = reference(&op, &input);
    op.apply(&input, &mut output).unwrap();
    close(&output, &expected);
}

#[test]
fn checked_inputs_and_empty_operator() {
    assert!(PsdBlockDiagonal::identity(&[0]).is_err());
    assert!(PsdBlockDiagonal::identity(&[usize::MAX]).is_err());
    let mut empty = PsdBlockDiagonal::identity(&[]).unwrap();
    empty.apply(&[], &mut []).unwrap();
    assert!(empty.apply(&[1.0], &mut []).is_err());
    let mut op = PsdBlockDiagonal::identity(&[2]).unwrap();
    assert!(op.set_block_column_major(1, &[0.0; 4]).is_err());
    assert!(op.set_block_column_major(0, &[0.0; 3]).is_err());
    assert!(op.set_block_column_major(0, &[1.0, 0.1, 0.2, 1.0]).is_err());
    assert!(
        op.set_block_column_major(0, &[f64::NAN, 0.0, 0.0, 1.0])
            .is_err()
    );
    assert!(op.apply(&[1.0; 2], &mut [0.0; 3]).is_err());
    assert!(op.apply(&[1.0; 3], &mut [0.0; 2]).is_err());
    assert!(op.apply(&[f64::INFINITY, 0.0, 0.0], &mut [0.0; 3]).is_err());
    op.set_block_column_major(0, &[f64::MAX, 0.0, 0.0, 1.0])
        .unwrap();
    assert!(op.apply(&[2.0, 0.0, 0.0], &mut [0.0; 3]).is_err());
}

#[test]
fn schur_matches_explicit_operator_with_overlapping_equalities() {
    let form = BlockPsdEquality {
        blocks: vec![2, 1],
        b: vec![0.0; 3],
        c: vec![0.0; 4],
        b_matrix: SparseCoo {
            shape: [3, 4],
            row: vec![0, 0, 0, 1, 1, 2, 2, 2],
            col: vec![0, 1, 3, 1, 2, 0, 1, 2],
            value: vec![1.0, 0.7, -0.3, -1.2, 0.4, 0.6, 0.2, 1.1],
        },
        scales: vec![1.0, 2.0_f64.sqrt(), 1.0, 1.0],
        objective_offset: 0.0,
        source_objective_sign: 1,
    };
    let schur = SparseSchur::new(&form).unwrap();
    let mut op = PsdBlockDiagonal::identity(&[2, 1]).unwrap();
    op.set_block_column_major(0, &[2.0, 0.5, 0.5, 1.0]).unwrap();
    op.set_block_column_major(1, &[1.3]).unwrap();
    let mut b = [[0.0; 4]; 3];
    for k in 0..form.b_matrix.value.len() {
        b[form.b_matrix.row[k]][form.b_matrix.col[k]] = form.b_matrix.value[k];
    }
    let mut expected = Matrix::zeros(3, 3);
    for j in 0..3 {
        let hb = reference(&op, &b[j]);
        for i in 0..3 {
            expected[(i, j)] = b[i].iter().zip(&hb).map(|(a, h)| a * h).sum();
        }
    }
    let mut actual = Matrix::zeros(3, 3);
    for _ in 0..2 {
        actual.fill(42.0);
        schur.assemble_blocks_into(&op, &mut actual).unwrap();
        for j in 0..3 {
            for i in 0..3 {
                assert!((actual[(i, j)] - expected[(i, j)]).abs() < 1e-12);
                assert_eq!(actual[(i, j)], actual[(j, i)]);
            }
        }
    }
    assert!(
        schur
            .assemble_blocks_into(&op, &mut Matrix::zeros(2, 2))
            .is_err()
    );
    assert!(
        schur
            .assemble_blocks_into(&PsdBlockDiagonal::identity(&[2]).unwrap(), &mut actual)
            .is_err()
    );
    assert!(
        schur
            .assemble_blocks_into(&PsdBlockDiagonal::identity(&[1, 2]).unwrap(), &mut actual)
            .is_err()
    );
}
