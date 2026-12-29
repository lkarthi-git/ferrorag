//! Embedding backend traits and feature-gated inference implementations.
//!
//! Defines [`EmbeddingBackend`] for standard vector embedding and
//! [`AdvancedEmbeddingBackend`] for backends that also expose unpooled token
//! hidden states required by late chunking.

/// Thread-safe boxed error type returned by embedding backends.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;


#[cfg(feature = "candle")]
pub mod candle;


#[cfg(feature = "ort")]
pub mod ort;



/// Core asynchronous interface for text embedding models.
#[async_trait::async_trait]
pub trait EmbeddingBackend: Send + Sync {
    /// Embeds a single query string.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, BoxError>;
    
    /// Embeds a batch of document strings.
    async fn embed_documents(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, BoxError>;

    /// Returns the output embedding dimensionality.
    fn vector_dimension(&self) -> usize;

    /// Returns the maximum number of texts processed per batch.
    fn max_batch_size(&self) -> usize;
}


/// Extended embedding interface supporting token-level outputs for late chunking.
#[async_trait::async_trait]
pub trait AdvancedEmbeddingBackend: Send + Sync {
    /// Traditional naive embedding for queries.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>, BoxError>;
    
    /// Traditional naive embedding for multiple chunks.
    async fn embed_documents(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, BoxError>;
    
    /// Advanced Late Chunking: returns unpooled per-document token embeddings.
    #[cfg(any(feature = "candle", feature = "ort"))]
    async fn embed_document_tokens(&self, documents: Vec<String>) -> Result<Vec<crate::embedding::token::TokenEmbeddings>, BoxError>;

    /// Returns the output embedding dimensionality.
    fn vector_dimension(&self) -> usize;

    /// Returns the maximum number of texts processed per batch.
    fn max_batch_size(&self) -> usize;
}
