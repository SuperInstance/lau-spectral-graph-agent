use rand::Rng;

use crate::graph::{Graph, MAX_DENSE};

#[derive(Debug, Clone)]
pub struct GraphSparsifier;

impl GraphSparsifier {
    pub fn new() -> Self {
        Self
    }

    /// Effective resistance with the weights read as conductances. Infinite
    /// between components; NaN for a vertex that does not exist, or a graph
    /// of more than `MAX_DENSE` vertices.
    pub fn effective_resistance(&self, graph: &Graph, i: usize, j: usize) -> f64 {
        if !graph.is_valid() || i >= graph.n || j >= graph.n {
            return f64::NAN;
        }
        if i == j {
            return 0.0;
        }
        if !self.is_connected_in(graph, i, j) {
            return f64::INFINITY;
        }
        if graph.n > MAX_DENSE {
            return f64::NAN;
        }
        series_parallel(graph, i, j)
    }

    /// Greedy spanner (Althöfer et al.) with the weights read as lengths: the
    /// result keeps every distance within `stretch` times the original.
    /// `None` if `stretch` is below 1 or not finite, or the graph is invalid.
    pub fn spanner(&self, graph: &Graph, stretch: f64) -> Option<Graph> {
        if !(stretch.is_finite() && stretch >= 1.0 && graph.is_valid()) || graph.n > MAX_DENSE {
            return None;
        }
        let mut all_edges: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..graph.n {
            for &(j, w) in &graph.edges[i] {
                if j > i {
                    all_edges.push((i, j, w));
                }
            }
        }
        all_edges.sort_by(|a, b| a.2.total_cmp(&b.2));
        let mut result = Graph::new(graph.n);
        for (i, j, w) in all_edges {
            if !within(&result, i, j, stretch * w * (1.0 + 1e-12)) {
                result.add_edge(i, j, w);
            }
        }
        Some(result)
    }

    /// Spielman-Srivastava sampling: draw `q ≈ 4 n ln n / ε²` edges with
    /// replacement, with probability proportional to weight times effective
    /// resistance, so that each edge keeps its weight in expectation. The
    /// approximation holds with high probability, not always: a sample can
    /// even disconnect the graph. A graph with fewer edges than vertices is
    /// returned as it is. `None` for an invalid graph or `epsilon <= 0`.
    pub fn spectral_sparsify(&self, graph: &Graph, epsilon: f64) -> Option<Graph> {
        let n = graph.n;
        if !(epsilon.is_finite() && epsilon > 0.0 && graph.is_valid()) || n > MAX_DENSE {
            return None;
        }
        if graph.num_edges() < n {
            return Some(graph.clone());
        }
        let decomposition = graph.laplacian().eigendecomposition();
        // one zero eigenvalue per component
        let zeros = components(graph);
        let mut edges = Vec::new(); // (i, j, weight, weight * resistance)
        let mut total = 0.0;
        for i in 0..n {
            for &(j, w) in &graph.edges[i] {
                if j > i {
                    let score = (w * resistance(&decomposition, zeros, i, j)).max(0.0);
                    total += score;
                    edges.push((i, j, w, total));
                }
            }
        }
        if !(total.is_finite() && total > 0.0) {
            return None;
        }
        let wanted = 4.0 * n as f64 * (n as f64).ln() / (epsilon * epsilon);
        if wanted.is_nan() || wanted > 1_000_000.0 {
            return Some(graph.clone());
        }
        let q = (wanted.ceil() as usize).max(n);
        let mut counts = vec![0usize; edges.len()];
        let mut rng = rand::rng();
        for _ in 0..q {
            let r: f64 = rng.random_range(0.0..total);
            let k = edges.partition_point(|e| e.3 <= r).min(edges.len() - 1);
            counts[k] += 1;
        }
        let mut result = Graph::new(n);
        let mut before = 0.0;
        for (&(i, j, w, upto), &count) in edges.iter().zip(&counts) {
            let probability = (upto - before) / total;
            before = upto;
            if count > 0 {
                result.add_edge(i, j, w * count as f64 / (q as f64 * probability));
            }
        }
        Some(result)
    }

    fn is_connected_in(&self, graph: &Graph, start: usize, target: usize) -> bool {
        if start == target {
            return true;
        }
        let mut visited = vec![false; graph.n];
        let mut stack = vec![start];
        visited[start] = true;

        while let Some(node) = stack.pop() {
            for &(neighbor, _) in &graph.edges[node] {
                if neighbor == target {
                    return true;
                }
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    stack.push(neighbor);
                }
            }
        }
        false
    }
}

/// Removes every other vertex by the star-mesh rule, which only adds positive
/// numbers, so weights of very different sizes lose no accuracy.
fn series_parallel(graph: &Graph, i: usize, j: usize) -> f64 {
    let n = graph.n;
    let mut w = vec![vec![0.0; n]; n];
    for (a, list) in graph.edges.iter().enumerate() {
        for &(b, weight) in list {
            w[a][b] = weight;
        }
    }
    for k in (0..n).filter(|&k| k != i && k != j) {
        let star: Vec<(usize, f64)> = (0..n)
            .filter(|&a| w[k][a] > 0.0)
            .map(|a| (a, w[k][a]))
            .collect();
        let total: f64 = star.iter().map(|e| e.1).sum();
        for &(a, x) in &star {
            for &(b, y) in &star {
                if a != b {
                    w[a][b] += x * (y / total);
                }
            }
            w[a][k] = 0.0;
        }
    }
    1.0 / w[i][j]
}

fn components(graph: &Graph) -> usize {
    let mut seen = vec![false; graph.n];
    let mut found = 0;
    for start in 0..graph.n {
        if std::mem::replace(&mut seen[start], true) {
            continue;
        }
        found += 1;
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            for &(u, _) in &graph.edges[v] {
                if !std::mem::replace(&mut seen[u], true) {
                    stack.push(u);
                }
            }
        }
    }
    found
}

/// `zeros` eigenvalues, the smallest, belong to the null space.
fn resistance(decomposition: &(Vec<f64>, Vec<Vec<f64>>), zeros: usize, i: usize, j: usize) -> f64 {
    let (values, vectors) = decomposition;
    values
        .iter()
        .zip(vectors)
        .skip(zeros)
        .map(|(value, v)| (v[i] - v[j]).powi(2) / value)
        .sum()
}

/// Whether `to` is at most `limit` away from `from`.
fn within(graph: &Graph, from: usize, to: usize, limit: f64) -> bool {
    let mut distance = vec![f64::INFINITY; graph.n];
    distance[from] = 0.0;
    let mut done = vec![false; graph.n];
    loop {
        let nearest = (0..graph.n)
            .filter(|&v| !done[v] && distance[v] <= limit)
            .min_by(|&a, &b| distance[a].total_cmp(&distance[b]));
        match nearest {
            None => return false,
            Some(v) if v == to => return true,
            Some(v) => {
                done[v] = true;
                for &(u, w) in &graph.edges[v] {
                    distance[u] = distance[u].min(distance[v] + w);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Spectrum;

    #[test]
    fn test_effective_resistance_same_node() {
        let g = Graph::complete(4);
        let sp = GraphSparsifier::new();
        let r = sp.effective_resistance(&g, 0, 0);
        assert!((r - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_effective_resistance_complete() {
        // K_n: R_ij = 2/n
        let g = Graph::complete(4);
        let sp = GraphSparsifier::new();
        let r = sp.effective_resistance(&g, 0, 1);
        assert!((r - 0.5).abs() < 0.1, "R_01 = {r}, expected 0.5");
    }

    #[test]
    fn test_effective_resistance_symmetric() {
        let g = Graph::complete(5);
        let sp = GraphSparsifier::new();
        let r01 = sp.effective_resistance(&g, 0, 1);
        let r10 = sp.effective_resistance(&g, 1, 0);
        assert!((r01 - r10).abs() < 1e-8, "resistance should be symmetric");
    }

    #[test]
    fn test_effective_resistance_triangle_inequality() {
        let g = Graph::complete(4);
        let sp = GraphSparsifier::new();
        let r01 = sp.effective_resistance(&g, 0, 1);
        let r12 = sp.effective_resistance(&g, 1, 2);
        let r02 = sp.effective_resistance(&g, 0, 2);
        assert!(
            r02 <= r01 + r12 + 0.01,
            "triangle inequality: R_02 ({r02}) <= R_01 ({r01}) + R_12 ({r12})"
        );
    }

    #[test]
    fn test_effective_resistance_nonneg() {
        let mut g = Graph::new(4);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let sp = GraphSparsifier::new();
        let r = sp.effective_resistance(&g, 0, 3);
        assert!(r >= 0.0, "resistance should be non-negative");
    }

    #[test]
    fn test_spanner_connectivity() {
        let g = Graph::complete(5);
        let sp = GraphSparsifier::new();
        let spanner = sp.spanner(&g, 2.0).unwrap();
        // Spanner should maintain connectivity
        let spectrum = Spectrum::from_graph_laplacian(&spanner);
        assert!(spectrum.is_connected());
    }

    #[test]
    fn test_spanner_fewer_edges() {
        let g = Graph::complete(5);
        let sp = GraphSparsifier::new();
        let spanner = sp.spanner(&g, 2.0).unwrap();
        assert!(spanner.num_edges() <= g.num_edges());
    }

    #[test]
    fn test_spectral_sparsify_connectivity() {
        let mut g = Graph::new(6);
        for i in 0..6 {
            for j in (i + 1)..6 {
                g.add_edge(i, j, 1.0);
            }
        }
        let sp = GraphSparsifier::new();
        let sparse = sp.spectral_sparsify(&g, 0.5).unwrap();
        let spectrum = Spectrum::from_graph_laplacian(&sparse);
        assert!(spectrum.is_connected());
    }
}
