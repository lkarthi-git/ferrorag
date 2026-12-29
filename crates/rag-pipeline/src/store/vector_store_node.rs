//! Pipeline node that persists [`EmbeddedChunk`] batches into a [`VectorStore`].

use std::sync::Arc;
use std::future::Future;

// Import your existing types and VectorStore
use crate::chunk::EmbeddedChunk;
use crate::store::VectorStore;
use ferro_core::node::Node;



/// Pipeline [`Node`] that writes incoming [`EmbeddedChunk`] batches to a
/// [`VectorStore`] table and forwards the cloned batch downstream.
pub struct VectorStorageNode {
    /// Use an Arc to share the connection safely across async boundaries
    store: Arc<dyn VectorStore>,
    table_name: String,
}

impl VectorStorageNode {
    /// Creates a new `VectorStorageNode` targeting `table_name`.
    pub fn new(store: Arc<dyn VectorStore>, table_name: &str) -> Self {
        Self {
            store,
            table_name: table_name.to_string(),
        }
    }
}

impl Node for VectorStorageNode {
    // We expect a Vec of embedded chunks as input from the previous node
    type Input = Vec<EmbeddedChunk>;
    
    // The Unit type () implements Default. 
    // You could also use a custom struct if you wanted to output a success metric (e.g., records inserted)
    type Output = Vec<EmbeddedChunk>; 
    
    // Ensure our error type is thread-safe
    type Error = Box<dyn std::error::Error + Send + Sync>;

    fn execute(&self, input: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        // Because of the `+ Send` constraint on the trait, an async block natively captures 
        // `&self` and `input` references and guarantees they are safe to cross thread boundaries.
        async {
            self.store
                .store_chunks(&self.table_name, input)
                .await
                .map_err(|e| {
                    e.to_string() 
                })?;

            Ok(input.clone()) 
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::Chunk;
    use crate::search::QueryMetadata;
    use crate::store::{BoxError, FileStatus, SearchResult};
    use std::sync::Mutex;

    struct CaptureStore {
        stored: Mutex<Vec<(String, usize)>>,
        fail: bool,
    }

    #[async_trait::async_trait]
    impl VectorStore for CaptureStore {
        async fn store_chunks(&self, collection: &str, chunks: &[EmbeddedChunk]) -> Result<(), BoxError> {
            if self.fail { return Err("write failed".into()); }
            self.stored.lock().unwrap().push((collection.to_string(), chunks.len()));
            Ok(())
        }
        async fn search(&self, _: &str, _: &[f32], _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn full_text_search(&self, _: &str, _: &str, _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn expand_context(&self, _: &str, _: &[SearchResult], _: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }
        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> { Ok(FileStatus::New) }
        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> { Ok(()) }
    }

    #[tokio::test]
    async fn test_stores_and_forwards_chunks() {
        let store = Arc::new(CaptureStore { stored: Mutex::new(vec![]), fail: false });
        let node = VectorStorageNode::new(store.clone(), "chunks");
        let input = vec![EmbeddedChunk {
            chunk: Chunk { text: Arc::from("hello"), chunk_index: 1, ..Default::default() },
            vector: vec![0.1, 0.2],
        }];

        let out = node.execute(&input).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].chunk.chunk_index, 1);
        assert_eq!(*store.stored.lock().unwrap(), vec![("chunks".to_string(), 1)]);
    }

    #[tokio::test]
    async fn test_propagates_store_error() {
        let store = Arc::new(CaptureStore { stored: Mutex::new(vec![]), fail: true });
        let node = VectorStorageNode::new(store, "chunks");
        let err = node.execute(&vec![]).await.unwrap_err();
        assert!(err.to_string().contains("write failed"));
    }
}