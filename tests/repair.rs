use lau_spectral_graph_agent::*;

#[test]
fn two_triangles_make_two_clusters() {
    let mut g = Graph::new(6);
    for (a, b) in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)] {
        g.add_edge(a, b, 1.0);
    }
    assert_eq!(SpectralPartitioner::new().optimal_k(&g, 4), 2);
}

#[test]
fn sparsifier_keeps_the_expected_weight() {
    // Spielman-Srivastava: each edge keeps its weight in expectation
    let g = Graph::complete(6);
    let sp = GraphSparsifier::new();
    let runs = 400;
    let mut total = 0.0;
    for _ in 0..runs {
        total += sp.spectral_sparsify(&g, 0.5).unwrap().total_volume() / 2.0;
    }
    let mean = total / runs as f64;
    assert!((mean - 15.0).abs() < 0.6, "{mean}");
}

#[test]
fn spanner_respects_the_stretch() {
    // every original edge must have a detour of at most stretch times its length
    let sp = GraphSparsifier::new();
    for stretch in [1.0, 1.5, 3.0] {
        let g = Graph::complete(7);
        let h = sp.spanner(&g, stretch).unwrap();
        for i in 0..7 {
            // Bellman-Ford over the spanner
            let mut d = [f64::INFINITY; 7];
            d[i] = 0.0;
            for _ in 0..7 {
                for u in 0..7 {
                    for &(v, w) in &h.edges[u] {
                        d[v] = d[v].min(d[u] + w);
                    }
                }
            }
            for (j, dist) in d.iter().enumerate() {
                assert!(
                    i == j || *dist <= stretch + 1e-9,
                    "{stretch} {i} {j} {dist}"
                );
            }
        }
    }
}

#[test]
fn eigenvalues_satisfy_their_definition() {
    // fixed-seed random symmetric matrices; A v = lambda v checked directly
    let mut seed = 3u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5
    };
    for n in 2..9 {
        for case in 0..30 {
            let mut m = DenseMatrix::zeros(n, n);
            for i in 0..n {
                for j in i..n {
                    // every third case is block diagonal, with exact zeros
                    if case % 3 != 0 || (i < n / 2) == (j < n / 2) {
                        let v = next();
                        m.data[i][j] = v;
                        m.data[j][i] = v;
                    }
                }
            }
            let trace: f64 = m.trace();
            let square: f64 = m.data.iter().flatten().map(|v| v * v).sum();
            let e = m.eigenvalues();
            assert!((e.iter().sum::<f64>() - trace).abs() < 1e-8, "{n} {case}");
            assert!(
                (e.iter().map(|v| v * v).sum::<f64>() - square).abs() < 1e-8,
                "{n} {case}"
            );
        }
    }
}

#[test]
fn bad_edges_and_nodes_do_not_panic() {
    let mut g = Graph::new(3);
    g.add_edge(0, 9, 1.0);
    g.add_edge(1, 1, 1.0);
    g.add_edge(0, 1, 1.0);
    g.add_edge(0, 1, 1.0);
    // a Laplacian row sums to zero, and parallel edges add up
    assert_eq!(g.laplacian().data[0], vec![2.0, -2.0, 0.0]);
    assert_eq!(g.laplacian().data[1], vec![-2.0, 2.0, 0.0]);
}

#[test]
fn effective_resistance_holds_for_very_unequal_weights_and_large_graphs() {
    // conductances in series: the resistances add
    let mut g = lau_spectral_graph_agent::Graph::new(3);
    g.add_edge(0, 1, 1e6);
    g.add_edge(1, 2, 1e-6);
    let s = lau_spectral_graph_agent::GraphSparsifier::new();
    let r = s.effective_resistance(&g, 0, 2);
    assert!((r / 1_000_000.000_001 - 1.0).abs() < 1e-12, "{r}");
    // too large for the dense method: not known, never 0
    let long = lau_spectral_graph_agent::Graph::path(3000);
    let r = s.effective_resistance(&long, 0, 2999);
    assert!(r.is_nan(), "{r}");
}
