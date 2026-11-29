use crate::hermitian_kkt::Coefficient;

pub(crate) struct RowComponent<'a> {
    pub(crate) rows: Vec<usize>,
    pub(crate) columns: Vec<&'a [Coefficient]>,
}

/// Connected components of the row supports, traversed through column groups.
pub(crate) fn components(terms: &[Coefficient], row_count: usize) -> Vec<RowComponent<'_>> {
    let groups: Vec<_> = terms.chunk_by(|a, b| a.column == b.column).collect();
    let mut row_columns = vec![Vec::new(); row_count];
    for (column, terms) in groups.iter().enumerate() {
        for term in *terms {
            row_columns[term.row].push(column);
        }
    }
    let mut visited_row = vec![false; row_count];
    let mut visited_column = vec![false; groups.len()];
    let mut components = Vec::new();
    for seed in 0..row_count {
        if visited_row[seed] {
            continue;
        }
        let mut rows = vec![seed];
        visited_row[seed] = true;
        let mut columns = Vec::new();
        let mut next = 0;
        while next < rows.len() {
            for &column in &row_columns[rows[next]] {
                if visited_column[column] {
                    continue;
                }
                visited_column[column] = true;
                columns.push(groups[column]);
                for term in groups[column] {
                    if !visited_row[term.row] {
                        visited_row[term.row] = true;
                        rows.push(term.row);
                    }
                }
            }
            next += 1;
        }
        components.push(RowComponent { rows, columns });
    }
    components
}

pub(crate) fn qr_roundoff(height: usize, width: usize) -> f64 {
    height.max(width) as f64 * f64::EPSILON
}

pub(crate) fn qr_rank(upper: colmat::MatRef<'_, f64>, height: usize, width: usize) -> usize {
    let threshold = qr_roundoff(height, width) * upper[(0, 0)].abs();
    (0..height.min(width))
        .take_while(|&i| upper[(i, i)].abs() > threshold)
        .count()
}
