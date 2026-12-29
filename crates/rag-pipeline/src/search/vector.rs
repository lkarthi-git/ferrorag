//! Vector, full-text, and hybrid search pipeline node.
//!
//! Dispatches [`EmbeddedQuery`] inputs to the appropriate [`VectorStore`]
//! retrieval method according to the configured [`SearchMode`].

use ferro_core::node::Node;
use crate::store::{ VectorStore, SearchResult};
use super::{EmbeddedQuery,SearchMode};
use std::sync::Arc;
use std::future::Future;

/// Pipeline [`Node`] executing vector, full-text, or hybrid retrieval against a
/// [`VectorStore`] table.
pub struct VectorSearchNode {
    store: Arc<dyn VectorStore>,
    table_name: String,
    mode: SearchMode,
}

impl VectorSearchNode {
    /// Creates a new `VectorSearchNode` targeting `table_name` with the given `mode`.
    pub fn new(store: Arc<dyn VectorStore>, table_name: impl Into<String>, mode: SearchMode) -> Self {
        Self {
            store,
            table_name: table_name.into(),
            mode
        }
    }
}

/// Thread-safe boxed error type used by [`VectorSearchNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;


impl Node for VectorSearchNode {
    type Input = EmbeddedQuery;
    type Output = Vec<SearchResult>; 
    type Error = BoxError;

    fn execute(&self, input: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        let input = input.clone();
        let store = self.store.clone();
        let table_name = self.table_name.clone();
        let mode = self.mode;
        let metadata = input.metadata.clone();
        async move {
            let results = match mode {
                SearchMode::Vector => {
                    // Requires only the vector
                    store.search(&table_name, &input.vector, input.limit,metadata).await?
                },
                SearchMode::FullText => {
                    // Requires only the raw text
                    store.full_text_search(&table_name, &input.text, input.limit,metadata).await?
                },
                SearchMode::Hybrid { rrf_k } => {
                    // Requires both text and vector
                    store.hybrid_search(&table_name, &input.text, &input.vector, input.limit,metadata,rrf_k).await?
                }
            };
            Ok(results)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::EmbeddedChunk;
    use crate::document::DocumentMetadata;
    use crate::search::QueryMetadata;
    use crate::store::FileStatus;
    use std::collections::HashMap;
    use std::sync::Mutex;

    struct RecordingStore {
        last_call: Mutex<Option<String>>,
        fail: bool,
    }

    impl RecordingStore {
        fn new(fail: bool) -> Self {
            Self {
                last_call: Mutex::new(None),
                fail,
            }
        }

        fn stub_result(id: &str, query_metadata: Arc<QueryMetadata>) -> SearchResult {
            SearchResult {
                id: id.into(),
                document_uri: "doc://1".into(),
                document_hash: "h".into(),
                chunk_index: 0,
                token_count: 1,
                text: "match".into(),
                pages: vec![1],
                entities: vec![],
                triplets: vec![],
                chunk_attributes: HashMap::new(),
                metadata: DocumentMetadata::default(),
                score: 0.9,
                query_metadata,
            }
        }
    }

    #[async_trait::async_trait]
    impl VectorStore for RecordingStore {
        async fn store_chunks(&self, _: &str, _: &[EmbeddedChunk]) -> Result<(), BoxError> {
            Ok(())
        }

        async fn search(&self, table: &str, _: &[f32], limit: usize, meta: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            *self.last_call.lock().unwrap() = Some(format!("vector:{table}:{limit}"));
            if self.fail { return Err("db error".into()); }
            Ok(vec![Self::stub_result("v1", meta)])
        }

        async fn full_text_search(&self, table: &str, text: &str, limit: usize, meta: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            *self.last_call.lock().unwrap() = Some(format!("fts:{table}:{text}:{limit}"));
            if self.fail { return Err("db error".into()); }
            Ok(vec![Self::stub_result("f1", meta)])
        }

        async fn hybrid_search(&self, table: &str, text: &str, _: &[f32], limit: usize, meta: Arc<QueryMetadata>, rrf_k: f32) -> Result<Vec<SearchResult>, BoxError> {
            *self.last_call.lock().unwrap() = Some(format!("hybrid:{table}:{text}:{limit}:{rrf_k}"));
            if self.fail { return Err("db error".into()); }
            Ok(vec![Self::stub_result("h1", meta)])
        }

        async fn expand_context(&self, _: &str, _: &[SearchResult], _: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            Ok(vec![])
        }

        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }

        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> {
            Ok(FileStatus::New)
        }

        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> { Ok(()) }
    }

    fn make_query() -> EmbeddedQuery {
        EmbeddedQuery {
            text: "ferro".into(),
            limit: 4,
            vector: vec![0.1, 0.2],
            metadata: Arc::new(QueryMetadata::default()),
        }
    }

    #[tokio::test]
    async fn test_dispatches_vector_fulltext_and_hybrid() {
        let store = Arc::new(RecordingStore::new(false));
        let query = make_query();

        let vec_node = VectorSearchNode::new(store.clone(), "chunks", SearchMode::Vector);
        let res = vec_node.execute(&query).await.unwrap();
        assert_eq!(res[0].id, "v1");
        assert_eq!(store.last_call.lock().unwrap().as_deref(), Some("vector:chunks:4"));

        let fts_node = VectorSearchNode::new(store.clone(), "chunks", SearchMode::FullText);
        let res = fts_node.execute(&query).await.unwrap();
        assert_eq!(res[0].id, "f1");
        assert_eq!(store.last_call.lock().unwrap().as_deref(), Some("fts:chunks:ferro:4"));

        let hybrid_node = VectorSearchNode::new(store.clone(), "chunks", SearchMode::Hybrid { rrf_k: 60.0 });
        let res = hybrid_node.execute(&query).await.unwrap();
        assert_eq!(res[0].id, "h1");
        assert_eq!(store.last_call.lock().unwrap().as_deref(), Some("hybrid:chunks:ferro:4:60"));
    }

    #[tokio::test]
    async fn test_propagates_store_error() {
        let store = Arc::new(RecordingStore::new(true));
        let node = VectorSearchNode::new(store, "chunks", SearchMode::Vector);
        let err = node.execute(&make_query()).await.unwrap_err();
        assert!(err.to_string().contains("db error"));
    }
}
