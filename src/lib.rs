#![deny(unsafe_code)]
#![allow(
    clippy::needless_range_loop,
    clippy::assign_op_pattern,
    clippy::new_without_default,
    clippy::collapsible_if
)]

pub mod agent_network;
pub mod cheeger;
pub mod graph;
pub mod matrix;
pub mod pagerank;
pub mod partitioner;
pub mod sparsifier;
pub mod spectrum;
pub mod wavelets;

pub use agent_network::AgentNetwork;
pub use cheeger::CheegerInvariant;
pub use graph::{Graph, MAX_DENSE, MAX_VERTICES};
pub use matrix::DenseMatrix;
pub use pagerank::PageRank;
pub use partitioner::SpectralPartitioner;
pub use sparsifier::GraphSparsifier;
pub use spectrum::Spectrum;
pub use wavelets::GraphWave;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
