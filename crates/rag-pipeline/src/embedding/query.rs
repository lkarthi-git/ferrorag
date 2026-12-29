//! Query embedding pipeline node.
//!
//! Converts incoming [`Query`] items into [`EmbeddedQuery`] values. On backend
//! failure, the node logs the error and emits an empty vector so batch retrieval
//! pipelines can continue processing remaining queries.

use ferro_core::node::Node;
use crate::search::{Query, EmbeddedQuery}; 
use crate::embedding_backend::{AdvancedEmbeddingBackend};
use std::sync::Arc;
use std::future::Future;

/// Thread-safe boxed error type used by [`QueryEmbeddingNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Pipeline [`Node`] that embeds a single [`Query`] into `Vec<EmbeddedQuery>`.
///
/// Returning a `Vec` lets the node emit either one embedded query on success or
/// zero items on failure without halting the surrounding DAG.
pub struct QueryEmbeddingNode {
    backend: Arc<dyn AdvancedEmbeddingBackend>,
}

impl QueryEmbeddingNode {
    /// Creates a new `QueryEmbeddingNode` backed by `backend`.
    pub fn new(backend: Arc<dyn AdvancedEmbeddingBackend>) -> Self {
        Self { backend }
    }
}

impl Node for QueryEmbeddingNode {
    type Input = Query;
    type Output = Vec<EmbeddedQuery>; // Changed from Option to Vec
    type Error = BoxError;

    fn execute(&self, input: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        let text = input.text.clone();
        let limit = input.limit;
        let backend = self.backend.clone();
        let metadata = input.metadata.clone();
        async move {
            match backend.embed_query(&text).await {
                Ok(vector) => {
                    // Wrap the successful result in a Vec
                    Ok(vec![EmbeddedQuery {
                        text,
                        limit,
                        vector,
                        metadata
                    }])
                }
                Err(e) => {
                    tracing::error!("Failed to embed query: {}", e);
                    // Return an empty Vec so the pipeline gracefully drops it
                    Ok(Vec::new()) 
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::QueryMetadata;
    use async_trait::async_trait;

    struct MockQueryEmbedder {
        fail: bool,
    }

    #[async_trait]
    impl AdvancedEmbeddingBackend for MockQueryEmbedder {
        async fn embed_query(&self, text: &str) -> Result<Vec<f32>, BoxError> {
            if self.fail {
                return Err("query embedding failed".into());
            }
            Ok(vec![text.len() as f32, 1.0])
        }

        async fn embed_documents(&self, _texts: Vec<String>) -> Result<Vec<Vec<f32>>, BoxError> {
            Ok(vec![])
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
            8
        }
    }

    fn make_query() -> Query {
        Query {
            text: "rust rag".into(),
            limit: 5,
            metadata: Arc::new(QueryMetadata {
                query_id: "q1".into(),
                ..Default::default()
            }),
        }
    }

    #[tokio::test]
    async fn test_embeds_query_and_preserves_metadata() {
        let node = QueryEmbeddingNode::new(Arc::new(MockQueryEmbedder { fail: false }));
        let out = node.execute(&make_query()).await.unwrap();

        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "rust rag");
        assert_eq!(out[0].limit, 5);
        assert_eq!(out[0].vector, vec![8.0, 1.0]);
        assert_eq!(out[0].metadata.query_id, "q1");
    }

    #[tokio::test]
    async fn test_backend_error_drops_query_gracefully() {
        let node = QueryEmbeddingNode::new(Arc::new(MockQueryEmbedder { fail: true }));
        let out = node.execute(&make_query()).await.unwrap();
        assert!(out.is_empty());
    }
}