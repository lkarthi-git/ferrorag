//! # Ferro RAG Pipeline
//!
//! Domain-specific Retrieval-Augmented Generation (RAG) building blocks constructed
//! on top of [`ferro_core`]'s concurrent DAG pipeline runtime.
//!
//! ## Architecture Overview
//!
//! The crate is organized around the two primary RAG workflows:
//!
//! - **Ingestion Pipeline:** [`source`] → [`store::dedup`] → [`document`] → [`chunk`]
//!   → (optional [`extraction`]) → [`embedding::chunk`] / [`embedding::late_chunk`]
//!   → [`store::vector_store_node`]
//! - **Retrieval Pipeline:** [`embedding::query`] → [`search::vector`] /
//!   [`search::rerank`] / [`search::parent`] → [`search::print`]
//!
//! ## Feature Flags
//!
//! Optional heavy dependencies are gated behind Cargo features:
//!
//! - `token-greedy-chunker` — Enables [`chunk::token_greedy`] (uses `tokenizers`).
//! - `structural-chunker` — Enables [`chunk::structural`] (uses `tokenizers`).
//! - `pdf-inspector` — Enables [`document::pdf`] (uses `pdf-inspector`).
//! - `lance-db` — Enables [`store::lancedb`] (uses `lancedb`).
//! - `candle` — Enables Candle-based embedding and reranking backends.
//! - `ort` — Enables ONNX Runtime embedding and reranking backends.
//! - `cuda` / `metal` — Enables GPU execution providers for `candle` and `ort`.

pub mod error;
pub mod source;
pub mod document;
pub mod chunk;
pub mod store;
pub mod search;
pub mod reranker_backend;
pub mod embedding_backend;
pub mod embedding;
#[cfg(any(feature = "candle", feature = "ort"))]
pub mod extraction;
#[cfg(any(feature = "candle", feature = "ort"))]
pub mod util;

pub use error::{BoxError, RagError};
