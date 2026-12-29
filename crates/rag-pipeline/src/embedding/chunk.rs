//! Batch chunk embedding pipeline node.
//!
//! Converts a batch of [`Chunk`]s into [`EmbeddedChunk`]s by delegating vector
//! generation to an [`AdvancedEmbeddingBackend`].

use ferro_core::node::Node;
// Adjust these imports based on your actual workspace structure
use crate::chunk::{Chunk, EmbeddedChunk}; 
use std::sync::Arc;
use std::future::Future;
use crate::embedding_backend::{AdvancedEmbeddingBackend};

/// Thread-safe boxed error type used by [`ChunkEmbeddingNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Pipeline [`Node`] that embeds a batch of [`Chunk`]s using an
/// [`AdvancedEmbeddingBackend`] and preserves original chunk metadata.
pub struct ChunkEmbeddingNode {
    backend: Arc<dyn AdvancedEmbeddingBackend>,
}

impl ChunkEmbeddingNode {
    /// Creates a new `ChunkEmbeddingNode` backed by `backend`.
    pub fn new(backend: Arc<dyn AdvancedEmbeddingBackend>) -> Self {
        Self { backend }
    }
}

impl Node for ChunkEmbeddingNode {
    type Input = Vec<Chunk>;
    type Output = Vec<EmbeddedChunk>;
    type Error = BoxError;

    fn execute(&self, input: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        // Clone data to move it safely into the async execution block
        let input = input.clone();
        let backend = self.backend.clone();

        async move {
            // 1. Prepare the input data
            // Extract the texts using your closure/iterator mapping.
            // Note: If you moved the "search_document: " prefix logic inside the LocalEmbedder's 
            // EmbedderConfig (as discussed earlier), you can just use `chunk.text.to_string()` here.
            // If you want the node to handle it, keep the format! macro.
            let texts_to_embed: Vec<String> = input
                .iter()
                .map(|chunk| chunk.text.to_string()) 
                .collect();

            // 2. Execute the heavy embedding strategy
            let vectors = backend.embed_documents(texts_to_embed).await?;

            // 3. Ensure the lengths match to prevent panic on zip
            if input.len() != vectors.len() {
                return Err(format!(
                    "Mismatch: sent {} texts to embedder, received {} vectors",
                    input.len(),
                    vectors.len()
                )
                .into());
            }

            // 4. Re-zip the original chunks with their newly computed vectors
            let embedded_chunks: Vec<EmbeddedChunk> = input
                .into_iter()
                .zip(vectors)
                .map(|(chunk, vector)| EmbeddedChunk { chunk, vector })
                .collect();

            Ok(embedded_chunks)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct MockEmbedder {
        vectors: Option<Vec<Vec<f32>>>,
        fail: bool,
    }

    #[async_trait]
    impl AdvancedEmbeddingBackend for MockEmbedder {
        async fn embed_query(&self, _text: &str) -> Result<Vec<f32>, BoxError> {
            Ok(vec![1.0])
        }

        async fn embed_documents(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, BoxError> {
            if self.fail {
                return Err("embedder offline".into());
            }
            if let Some(ref v) = self.vectors {
                return Ok(v.clone());
            }
            Ok(texts
                .iter()
                .enumerate()
                .map(|(i, t)| vec![i as f32, t.len() as f32])
                .collect())
        }

        #[cfg(any(feature = "candle", feature = "ort"))]
        async fn embed_document_tokens(
            &self,
            _documents: Vec<String>,
        ) -> Result<Vec<crate::embedding::token::TokenEmbeddings>, BoxError> {
            Ok(vec![])
        }

        fn vector_dimension(&self) -> usize {
            2
        }

        fn max_batch_size(&self) -> usize {
            16
        }
    }

    fn make_chunk(index: u32, text: &str) -> Chunk {
        Chunk {
            document_uri: Arc::from("doc://1"),
            chunk_index: index,
            text: Arc::from(text),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_embeds_and_zips_chunks_in_order() {
        let node = ChunkEmbeddingNode::new(Arc::new(MockEmbedder {
            vectors: None,
            fail: false,
        }));
        let chunks = vec![make_chunk(0, "hi"), make_chunk(1, "hello")];

        let embedded = node.execute(&chunks).await.unwrap();
        assert_eq!(embedded.len(), 2);
        assert_eq!(embedded[0].chunk.chunk_index, 0);
        assert_eq!(embedded[0].vector, vec![0.0, 2.0]);
        assert_eq!(embedded[1].chunk.chunk_index, 1);
        assert_eq!(embedded[1].vector, vec![1.0, 5.0]);
    }

    #[tokio::test]
    async fn test_empty_input_returns_empty() {
        let node = ChunkEmbeddingNode::new(Arc::new(MockEmbedder {
            vectors: None,
            fail: false,
        }));
        let embedded = node.execute(&vec![]).await.unwrap();
        assert!(embedded.is_empty());
    }

    #[tokio::test]
    async fn test_mismatched_vector_count_returns_error() {
        let node = ChunkEmbeddingNode::new(Arc::new(MockEmbedder {
            vectors: Some(vec![vec![1.0, 2.0]]),
            fail: false,
        }));
        let chunks = vec![make_chunk(0, "a"), make_chunk(1, "b")];
        let err = node.execute(&chunks).await.unwrap_err();
        assert!(err.to_string().contains("Mismatch"));
    }

    #[tokio::test]
    async fn test_propagates_backend_error() {
        let node = ChunkEmbeddingNode::new(Arc::new(MockEmbedder {
            vectors: None,
            fail: true,
        }));
        let err = node.execute(&vec![make_chunk(0, "a")]).await.unwrap_err();
        assert!(err.to_string().contains("embedder offline"));
    }
}