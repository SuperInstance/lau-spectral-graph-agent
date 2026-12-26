use crate::graph::MAX_DENSE;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Vec<f64>>,
}

impl DenseMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        // too large to hold: the empty matrix
        let (rows, cols) = match rows.checked_mul(cols) {
            Some(size) if size <= 16_000_000 => (rows, cols),
            _ => (0, 0),
        };
        Self {
            rows,
            cols,
            data: vec![vec![0.0; cols]; rows],
        }
    }

    pub fn identity(n: usize) -> Self {
        let n = if n > 4000 { 0 } else { n };
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i][i] = 1.0;
        }
        m
    }

    pub fn from_vec(data: Vec<Vec<f64>>) -> Self {
        let rows = data.len();
        let cols = if rows > 0 { data[0].len() } else { 0 };
        Self { rows, cols, data }
    }

    /// Entry (i, j); NaN outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data
            .get(i)
            .and_then(|r| r.get(j))
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// Set entry (i, j). Returns false, changing nothing, outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, v: f64) -> bool {
        match self.data.get_mut(i).and_then(|r| r.get_mut(j)) {
            Some(x) => {
                *x = v;
                true
            }
            None => false,
        }
    }

    /// The data has the stated shape.
    pub fn well_formed(&self) -> bool {
        self.data.len() == self.rows && self.data.iter().all(|r| r.len() == self.cols)
    }

    fn square_and_finite(&self) -> bool {
        self.rows == self.cols
            && self.rows <= MAX_DENSE
            && self.well_formed()
            && self.data.iter().flatten().all(|v| v.is_finite())
    }

    fn unknown(rows: usize, cols: usize) -> Self {
        let mut m = Self::zeros(rows, cols);
        m.data.iter_mut().flatten().for_each(|v| *v = f64::NAN);
        m
    }

    pub fn is_symmetric(&self) -> bool {
        if !self.well_formed() {
            return false;
        }
        if self.rows != self.cols {
            return false;
        }
        for i in 0..self.rows {
            for j in (i + 1)..self.cols {
                if (self.data[i][j] - self.data[j][i]).abs() > 1e-10 {
                    return false;
                }
            }
        }
        true
    }

    pub fn is_positive_semidefinite(&self) -> bool {
        if !self.is_symmetric() {
            return false;
        }
        // Check via eigenvalues — but we use Cholesky-like check for efficiency
        // For small matrices, compute eigenvalues
        let eigenvals = self.eigenvalues();
        eigenvals.iter().all(|&v| v > -1e-10)
    }

    pub fn transpose(&self) -> Self {
        if !self.well_formed() {
            return Self::unknown(self.cols, self.rows);
        }
        let mut result = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[j][i] = self.data[i][j];
            }
        }
        result
    }

    pub fn add(&self, other: &Self) -> Self {
        if (self.rows, self.cols) != (other.rows, other.cols)
            || !self.well_formed()
            || !other.well_formed()
        {
            return Self::unknown(self.rows, self.cols);
        }
        let mut result = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[i][j] = self.data[i][j] + other.data[i][j];
            }
        }
        result
    }

    pub fn sub(&self, other: &Self) -> Self {
        if (self.rows, self.cols) != (other.rows, other.cols)
            || !self.well_formed()
            || !other.well_formed()
        {
            return Self::unknown(self.rows, self.cols);
        }
        let mut result = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[i][j] = self.data[i][j] - other.data[i][j];
            }
        }
        result
    }

    pub fn scale(&self, s: f64) -> Self {
        if !self.well_formed() {
            return Self::unknown(self.rows, self.cols);
        }
        let mut result = Self::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[i][j] = self.data[i][j] * s;
            }
        }
        result
    }

    pub fn mul(&self, other: &Self) -> Self {
        if self.cols != other.rows || !self.well_formed() || !other.well_formed() {
            return Self::unknown(self.rows, other.cols);
        }
        let mut result = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = 0.0;
                for k in 0..self.cols {
                    sum += self.data[i][k] * other.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        result
    }

    pub fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        if v.len() != self.cols || !self.well_formed() {
            return vec![f64::NAN; self.rows.min(self.data.len())];
        }
        let mut result = vec![0.0; self.rows];
        for i in 0..self.rows {
            for j in 0..self.cols {
                result[i] += self.data[i][j] * v[j];
            }
        }
        result
    }

    /// Eigenvalues in ascending order. All NaN if the matrix is not square and
    /// finite, or if it is not symmetric and the unshifted QR iteration does not
    /// reach real eigenvalues.
    pub fn eigenvalues(&self) -> Vec<f64> {
        if !self.square_and_finite() {
            return vec![f64::NAN; self.rows.min(self.data.len())];
        }
        if self.is_symmetric() {
            self.eigendecomposition().0
        } else if self.rows > 200 {
            vec![f64::NAN; self.rows]
        } else {
            self.qr_eigenvalues()
        }
    }

    fn qr_eigenvalues(&self) -> Vec<f64> {
        let n = self.rows;
        let mut a = self.data.clone();

        for _ in 0..200 * n {
            // QR decomposition via Householder
            let (q, r) = Self::qr_decompose(&a, n);
            // A = R * Q
            for i in 0..n {
                for j in 0..n {
                    a[i][j] = 0.0;
                    for k in 0..n {
                        a[i][j] += r.data[i][k] * q.data[k][j];
                    }
                }
            }

            // Check convergence
            let mut off_diag_sum = 0.0;
            for i in 0..n {
                for j in 0..n {
                    if i != j {
                        off_diag_sum += a[i][j] * a[i][j];
                    }
                }
            }
            if off_diag_sum < 1e-20 {
                break;
            }
        }

        let size = a.iter().flatten().fold(1.0f64, |s, v| s.max(v.abs()));
        if (0..n).any(|i| (0..i).any(|j| a[i][j].abs() > 1e-8 * size)) {
            return vec![f64::NAN; n];
        }
        let mut eigenvals: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
        eigenvals.sort_by(|a, b| a.total_cmp(b));
        eigenvals
    }

    fn qr_decompose(a: &[Vec<f64>], n: usize) -> (Self, Self) {
        let mut r = Self::from_vec(a.to_vec());
        let mut q = Self::identity(n);

        for k in 0..n.saturating_sub(1) {
            // Householder for column k
            let mut x = vec![0.0; n - k];
            for i in k..n {
                x[i - k] = r.data[i][k];
            }

            let norm_x = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm_x < 1e-15 {
                continue;
            }

            let alpha = if x[0] >= 0.0 { -norm_x } else { norm_x };
            x[0] -= alpha;
            let norm_u = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm_u < 1e-15 {
                continue;
            }
            for item in &mut x {
                *item /= norm_u;
            }

            // R = H * R
            for j in k..n {
                let dot: f64 = x.iter().zip(k..n).map(|(u, i)| u * r.data[i][j]).sum();
                for i in k..n {
                    r.data[i][j] -= 2.0 * x[i - k] * dot;
                }
            }

            // Q = Q * H
            for j in 0..n {
                let dot: f64 = x.iter().zip(k..n).map(|(u, i)| u * q.data[j][i]).sum();
                for i in k..n {
                    q.data[j][i] -= 2.0 * x[i - k] * dot;
                }
            }
        }

        (q, r)
    }

    /// Eigenvalues (ascending) and unit eigenvectors of a symmetric matrix, by
    /// cyclic Jacobi rotations. All NaN for anything else.
    pub fn eigendecomposition(&self) -> (Vec<f64>, Vec<Vec<f64>>) {
        let n = self.rows.min(self.data.len());
        let unknown = || (vec![f64::NAN; n], vec![vec![f64::NAN; n]; n]);
        if !self.square_and_finite() || !self.is_symmetric() {
            return unknown();
        }
        let mut a = self.data.clone();
        let mut v = Self::identity(n).data;
        let size: f64 = a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
        let off = |a: &[Vec<f64>]| {
            let upper = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j)));
            upper.map(|(i, j)| a[i][j] * a[i][j]).sum::<f64>().sqrt()
        };
        for _sweep in 0..60 {
            if off(&a) <= 1e-14 * size {
                break;
            }
            for p in 0..n {
                for q in p + 1..n {
                    if a[p][q] == 0.0 {
                        continue;
                    }
                    let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                    let t = tau.signum() / (tau.abs() + tau.hypot(1.0));
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;
                    for row in a.iter_mut().chain(v.iter_mut()) {
                        let (x, y) = (row[p], row[q]);
                        row[p] = c * x - s * y;
                        row[q] = s * x + c * y;
                    }
                    for r in 0..n {
                        let (x, y) = (a[p][r], a[q][r]);
                        a[p][r] = c * x - s * y;
                        a[q][r] = s * x + c * y;
                    }
                }
            }
        }
        if off(&a).is_nan() || off(&a) > 1e-8 * size {
            return unknown();
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
        let values = order.iter().map(|&i| a[i][i]).collect();
        let vectors = order
            .iter()
            .map(|&k| (0..n).map(|r| v[r][k]).collect())
            .collect();
        (values, vectors)
    }

    /// Compute inverse (for small matrices)
    pub fn inverse(&self) -> Option<Self> {
        if !self.square_and_finite() {
            return None;
        }
        let largest = self
            .data
            .iter()
            .flatten()
            .fold(0.0f64, |s, v| s.max(v.abs()));
        let n = self.rows;
        // Gauss-Jordan elimination
        let mut aug = vec![vec![0.0; 2 * n]; n];
        for i in 0..n {
            for j in 0..n {
                aug[i][j] = self.data[i][j];
            }
            aug[i][n + i] = 1.0;
        }

        for col in 0..n {
            // Find pivot
            let mut max_row = col;
            let mut max_val = aug[col][col].abs();
            for row in (col + 1)..n {
                if aug[row][col].abs() > max_val {
                    max_val = aug[row][col].abs();
                    max_row = row;
                }
            }
            if max_val <= 1e-13 * largest {
                return None; // Singular
            }

            // Swap rows
            aug.swap(col, max_row);

            // Scale pivot row
            let pivot = aug[col][col];
            for j in 0..2 * n {
                aug[col][j] /= pivot;
            }

            // Eliminate column
            for row in 0..n {
                if row != col {
                    let factor = aug[row][col];
                    for j in 0..2 * n {
                        aug[row][j] -= factor * aug[col][j];
                    }
                }
            }
        }

        let mut inv = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                inv.data[i][j] = aug[i][n + j];
            }
        }
        Some(inv)
    }

    /// Solve Ax = b
    pub fn solve(&self, b: &[f64]) -> Option<Vec<f64>> {
        if b.len() != self.rows {
            return None;
        }
        let inv = self.inverse()?;
        Some(inv.mul_vec(b))
    }

    /// Matrix exponentiation via eigendecomposition (symmetric only)
    pub fn exp_symmetric(&self) -> Self {
        if !self.square_and_finite() || !self.is_symmetric() {
            return Self::unknown(self.rows, self.cols);
        }
        let (eigenvalues, eigenvectors) = self.eigendecomposition();
        let n = self.rows;

        // A = V * diag(λ) * V^T
        // exp(A) = V * diag(exp(λ)) * V^T
        let mut result = Self::zeros(n, n);
        for k in 0..n {
            let exp_lambda = eigenvalues[k].exp();
            for i in 0..n {
                for j in 0..n {
                    result.data[i][j] += exp_lambda * eigenvectors[k][i] * eigenvectors[k][j];
                }
            }
        }
        result
    }

    /// Sum of the diagonal; NaN unless square.
    pub fn trace(&self) -> f64 {
        if self.rows != self.cols || !self.well_formed() {
            return f64::NAN;
        }
        (0..self.rows).map(|i| self.data[i][i]).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity() {
        let m = DenseMatrix::identity(3);
        assert!(m.is_symmetric());
        assert_eq!(m.get(0, 0), 1.0);
        assert_eq!(m.get(1, 2), 0.0);
    }

    #[test]
    fn test_mul() {
        let a = DenseMatrix::from_vec(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let b = DenseMatrix::from_vec(vec![vec![5.0, 6.0], vec![7.0, 8.0]]);
        let c = a.mul(&b);
        assert_eq!(c.get(0, 0), 19.0);
        assert_eq!(c.get(0, 1), 22.0);
        assert_eq!(c.get(1, 0), 43.0);
        assert_eq!(c.get(1, 1), 50.0);
    }

    #[test]
    fn test_inverse() {
        let a = DenseMatrix::from_vec(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let inv = a.inverse().unwrap();
        let product = a.mul(&inv);
        for i in 0..2 {
            for j in 0..2 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product.get(i, j) - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_eigenvalues_identity() {
        let m = DenseMatrix::identity(3);
        let eigs = m.eigenvalues();
        for e in &eigs {
            assert!((e - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn test_eigenvalues_diagonal() {
        let m = DenseMatrix::from_vec(vec![vec![3.0, 0.0], vec![0.0, 7.0]]);
        let eigs = m.eigenvalues();
        assert!((eigs[0] - 3.0).abs() < 1e-8);
        assert!((eigs[1] - 7.0).abs() < 1e-8);
    }

    #[test]
    fn test_is_positive_semidefinite() {
        let m = DenseMatrix::identity(3);
        assert!(m.is_positive_semidefinite());
        let neg = DenseMatrix::from_vec(vec![vec![-1.0, 0.0], vec![0.0, -1.0]]);
        assert!(!neg.is_positive_semidefinite());
    }

    #[test]
    fn test_serde() {
        let m = DenseMatrix::from_vec(vec![vec![1.0, 2.0], vec![3.0, 4.0]]);
        let json = serde_json::to_string(&m).unwrap();
        let m2: DenseMatrix = serde_json::from_str(&json).unwrap();
        assert_eq!(m2.get(0, 1), 2.0);
    }
}
