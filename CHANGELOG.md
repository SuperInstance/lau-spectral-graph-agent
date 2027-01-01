# Changelog

## 0.2.0

optimal_k returned one less than the number of clusters. The symmetric eigenvalue routine returned wrong values and is replaced by Jacobi rotations. spanner now honours stretch and spectral_sparsify keeps weights in expectation (both return Option). add_edge returns bool; AgentNetwork::new returns Result and bottleneck Option. conductance divides by the smaller volume. Invalid input no longer panics.

Effective resistance was wrong for weights of very different sizes, and 0 for graphs too large to solve.
