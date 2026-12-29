//! Cross-encoder reranker backend trait and feature-gated implementations.
//!
//! Implementations score `(query, document)` pairs jointly to refine an initial
//! retrieval candidate list.

use async_trait::async_trait;

/// Thread-safe boxed error type returned by reranker backends.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;


#[cfg(feature = "candle")]
pub mod candle;


#[cfg(feature = "ort")]
pub mod ort;



/// Asynchronous interface for cross-encoder reranking models.
#[async_trait]
pub trait RerankerBackend: Send + Sync {
    /// Scores each document in `docs` relative to `query`, returning one score
    /// per document in the same order.
    async fn predict_scores(&self, query: &str, docs: Vec<String>) -> Result<Vec<f32>, BoxError>;
}