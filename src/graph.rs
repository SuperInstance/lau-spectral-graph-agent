use crate::matrix::DenseMatrix;
use serde::{Deserialize, Serialize};

/// Largest number of vertices a graph holds.
pub const MAX_VERTICES: usize = 100_000;
/// Largest graph or matrix that dense calculations accept.
pub const MAX_DENSE: usize = 2000;

#[derive(Deserialize)]
struct RawGraph {
    n: usize,
    edges: Vec<Vec<(usize, f64)>>,
}

impl TryFrom<RawGraph> for Graph {
    type Error = String;
    fn try_from(raw: RawGraph) -> Result<Self, String> {
        let g = Graph {
            n: raw.n,
            edges: raw.edges,
        };
        if g.is_valid() {
            Ok(g)
        } else {
            Err("not an undirected graph with positive weights".into())
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "RawGraph")]
pub struct Graph {
    pub n: usize,
    pub edges: Vec<Vec<(usize, f64)>>,
}

impl Graph {
    /// `edges` has `n` lists, every edge is listed from both ends with the same
    /// finite positive weight, and there are no self-loops or repeats. The
    /// fields are public, so dense calculations check this first.
    pub fn is_valid(&self) -> bool {
        self.n <= MAX_VERTICES
            && self.edges.len() == self.n
            && self.edges.iter().enumerate().all(|(i, list)| {
                let mut seen = std::collections::HashSet::new();
                list.iter().all(|&(j, w)| {
                    j != i
                        && j < self.n
                        && seen.insert(j)
                        && w.is_finite()
                        && w > 0.0
                        && self.edges[j].contains(&(i, w))
                })
            })
    }

    /// An empty graph. Above `MAX_VERTICES` the result has no vertices.
    pub fn new(n: usize) -> Self {
        let n = if n > MAX_VERTICES { 0 } else { n };
        Self {
            n,
            edges: vec![vec![]; n],
        }
    }

    /// Add an undirected edge; a repeated edge adds its weight. Returns false,
    /// changing nothing, for a self-loop, a vertex that does not exist or a
    /// weight that is not finite and positive.
    pub fn add_edge(&mut self, i: usize, j: usize, weight: f64) -> bool {
        let n = self.edges.len();
        if i == j || i >= n || j >= n || !(weight.is_finite() && weight > 0.0) {
            return false;
        }
        for (a, b) in [(i, j), (j, i)] {
            match self.edges[a].iter_mut().find(|e| e.0 == b) {
                Some(e) => e.1 += weight,
                None => self.edges[a].push((b, weight)),
            }
        }
        true
    }

    pub fn adjacency_matrix(&self) -> DenseMatrix {
        if self.n > MAX_DENSE || !self.is_valid() {
            return DenseMatrix::zeros(0, 0);
        }
        let mut m = DenseMatrix::zeros(self.n, self.n);
        for (i, neighbors) in self.edges.iter().enumerate() {
            for &(j, w) in neighbors {
                m.data[i][j] = w;
            }
        }
        m
    }

    pub fn degree_matrix(&self) -> DenseMatrix {
        if self.n > MAX_DENSE || !self.is_valid() {
            return DenseMatrix::zeros(0, 0);
        }
        let mut m = DenseMatrix::zeros(self.n, self.n);
        for (i, neighbors) in self.edges.iter().enumerate() {
            let deg: f64 = neighbors.iter().map(|(_, w)| w).sum();
            m.data[i][i] = deg;
        }
        m
    }

    pub fn laplacian(&self) -> DenseMatrix {
        if self.n > MAX_DENSE || !self.is_valid() {
            return DenseMatrix::zeros(0, 0);
        }
        self.degree_matrix().sub(&self.adjacency_matrix())
    }

    pub fn normalized_laplacian(&self) -> DenseMatrix {
        if self.n > MAX_DENSE || !self.is_valid() {
            return DenseMatrix::zeros(0, 0);
        }
        let d = self.degree_matrix();
        let l = self.laplacian();
        // L_sym = D^{-1/2} L D^{-1/2}
        let mut d_inv_sqrt = vec![0.0; self.n];
        for i in 0..self.n {
            if d.data[i][i] > 1e-15 {
                d_inv_sqrt[i] = 1.0 / d.data[i][i].sqrt();
            }
        }
        let mut result = DenseMatrix::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                result.data[i][j] = d_inv_sqrt[i] * l.data[i][j] * d_inv_sqrt[j];
            }
        }
        result
    }

    pub fn random_walk_laplacian(&self) -> DenseMatrix {
        if self.n > MAX_DENSE || !self.is_valid() {
            return DenseMatrix::zeros(0, 0);
        }
        let d = self.degree_matrix();
        let l = self.laplacian();
        // L_rw = D^{-1} L
        let mut d_inv = vec![0.0; self.n];
        for i in 0..self.n {
            if d.data[i][i] > 1e-15 {
                d_inv[i] = 1.0 / d.data[i][i];
            }
        }
        let mut result = DenseMatrix::zeros(self.n, self.n);
        for i in 0..self.n {
            for j in 0..self.n {
                result.data[i][j] = d_inv[i] * l.data[i][j];
            }
        }
        result
    }

    /// Weighted degree; NaN for a vertex that does not exist.
    pub fn degree(&self, i: usize) -> f64 {
        match self.edges.get(i) {
            Some(e) => e.iter().map(|(_, w)| w).sum(),
            None => f64::NAN,
        }
    }

    pub fn total_volume(&self) -> f64 {
        (0..self.n).map(|i| self.degree(i)).sum()
    }

    pub fn has_edge(&self, i: usize, j: usize) -> bool {
        if i >= self.edges.len() {
            return false;
        }
        self.edges[i].iter().any(|&(neighbor, _)| neighbor == j)
    }

    pub fn edge_weight(&self, i: usize, j: usize) -> f64 {
        if i >= self.edges.len() {
            return 0.0;
        }
        self.edges[i]
            .iter()
            .find(|&&(neighbor, _)| neighbor == j)
            .map(|&(_, w)| w)
            .unwrap_or(0.0)
    }

    pub fn num_edges(&self) -> usize {
        self.edges.iter().map(|e| e.len()).sum::<usize>() / 2
    }

    /// Complete graph K_n
    pub fn complete(n: usize) -> Self {
        let n = if n > MAX_DENSE { 0 } else { n };
        let mut g = Self::new(n);
        for i in 0..n {
            for j in (i + 1)..n {
                g.add_edge(i, j, 1.0);
            }
        }
        g
    }

    /// Path graph P_n
    pub fn path(n: usize) -> Self {
        let n = if n > MAX_VERTICES { 0 } else { n };
        let mut g = Self::new(n);
        for i in 0..n.saturating_sub(1) {
            g.add_edge(i, i + 1, 1.0);
        }
        g
    }

    /// Cycle graph C_n
    pub fn cycle(n: usize) -> Self {
        let mut g = Self::path(n);
        if n > 2 {
            g.add_edge(0, n - 1, 1.0);
        }
        g
    }

    /// Star graph S_n (1 center + n-1 leaves)
    pub fn star(n: usize) -> Self {
        let n = if n > MAX_VERTICES { 0 } else { n };
        let mut g = Self::new(n);
        for i in 1..n {
            g.add_edge(0, i, 1.0);
        }
        g
    }

    /// The subgraph on these vertices, in this order; repeats and vertices
    /// that do not exist are left out.
    pub fn induced_subgraph(&self, vertices: &[usize]) -> Self {
        let mut index_map = vec![None; self.n];
        let mut kept = Vec::new();
        for &v in vertices {
            if v < self.n && index_map[v].is_none() {
                index_map[v] = Some(kept.len());
                kept.push(v);
            }
        }
        let mut g = Self::new(kept.len());
        for (new_i, &old_i) in kept.iter().enumerate() {
            for &(old_j, w) in &self.edges[old_i] {
                if let Some(new_j) = index_map[old_j] {
                    if new_i < new_j {
                        g.add_edge(new_i, new_j, w);
                    }
                }
            }
        }
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_laplacian_complete() {
        let g = Graph::complete(4);
        let l = g.laplacian();
        // K_4: diagonal = 3, off-diagonal = -1
        assert!((l.get(0, 0) - 3.0).abs() < 1e-10);
        assert!((l.get(0, 1) - (-1.0)).abs() < 1e-10);
    }

    #[test]
    fn test_laplacian_path() {
        let g = Graph::path(3);
        let l = g.laplacian();
        // P_3: [[1,-1,0],[-1,2,-1],[0,-1,1]]
        assert!((l.get(0, 0) - 1.0).abs() < 1e-10);
        assert!((l.get(1, 1) - 2.0).abs() < 1e-10);
        assert!((l.get(0, 2)).abs() < 1e-10);
    }

    #[test]
    fn test_normalized_laplacian() {
        let g = Graph::complete(3);
        let l_norm = g.normalized_laplacian();
        assert!(l_norm.is_symmetric());
    }

    #[test]
    fn test_graph_serde() {
        let mut g = Graph::new(3);
        g.add_edge(0, 1, 2.5);
        g.add_edge(1, 2, 1.0);
        let json = serde_json::to_string(&g).unwrap();
        let g2: Graph = serde_json::from_str(&json).unwrap();
        assert_eq!(g2.n, 3);
        assert_eq!(g2.edges[0].len(), 1);
    }

    #[test]
    fn test_star_graph() {
        let g = Graph::star(5);
        assert_eq!(g.edges[0].len(), 4); // center has degree 4
        for i in 1..5 {
            assert_eq!(g.edges[i].len(), 1); // leaves have degree 1
        }
    }
}
