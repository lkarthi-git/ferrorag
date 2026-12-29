//! Embedding pipeline nodes for chunks, queries, and late chunking.
//!
//! - [`query`] embeds incoming search queries into [`crate::search::EmbeddedQuery`].
//! - [`chunk`] embeds pre-chunked documents in batches into [`crate::chunk::EmbeddedChunk`].
//! - [`token`] provides unpooled token-level embeddings and L2-normalized span pooling
//!   (enabled with `candle` or `ort`).
//! - [`late_chunk`] embeds full parent chunks first and then pools overlapping sub-chunk
//!   spans (enabled with `candle` or `ort`).

pub mod query;
pub mod chunk;
#[cfg(any(feature = "candle", feature = "ort"))]
pub mod token;

#[cfg(any(feature = "candle", feature = "ort"))]
pub mod late_chunk;