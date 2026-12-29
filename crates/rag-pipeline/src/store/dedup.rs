//! Content-hash deduplication middleware node for document ingestion.
//!
//! Wraps a parser node and consults [`VectorStore::check_file_status`] before
//! invoking it: unchanged files are skipped, new files pass straight through,
//! and modified files have their stale chunks deleted prior to re-parsing.

use ferro_core::node::Node;
use crate::document::{Document};
use crate::source::Record;
use crate::store::{VectorStore, FileStatus};
use std::sync::Arc;
use crate::document::DocumentError;

/// Middleware [`Node`] that prevents redundant ingestion of unchanged files and
/// purges outdated chunks when a file's content hash changes.
pub struct DeduplicatorNode<N>{
    store: Arc<dyn VectorStore>,
    table_name: String,
    inner_node: N,
}

/// Thread-safe boxed error type alias.
pub type GenericError = Box<dyn std::error::Error + Send + Sync>;


impl<N> DeduplicatorNode<N> {
    /// Creates a new `DeduplicatorNode` backed by `store` and `table_name`,
    /// wrapping `node`.
    pub fn new(store: Arc<dyn VectorStore>, table_name: &str,node: N) -> Self {
        Self {
            store,
            table_name: table_name.to_string(),
            inner_node: node,
        }
    }
}

impl<N> Node for DeduplicatorNode<N> where  N: Node<Input = Record, Output = Vec<Document>, Error = DocumentError> + Send + Sync, {
    type Input = Record;
    type Output = Vec<Document>;
    type Error = DocumentError;

    fn name(&self) -> &'static str {
        "DeduplicatorNode"
    }

    async fn execute(&self, input: &Self::Input) -> Result<Self::Output, Self::Error> { 
          let documents =  match self.store.check_file_status(&self.table_name, &input.uri, &input.hash).await.map_err(|e| DocumentError::ParseFailed(e.to_string()))? {
                FileStatus::Unchanged => {
                    tracing::info!("File {} is unchanged. Skipping ingestion.", input.uri);
                    Vec::new()
                },
                FileStatus::Modified => {
                    tracing::info!("File {} was modified. Deleting old chunks...", input.uri);
                    self.store.delete_by_uri(&self.table_name, &input.uri).await.map_err(|e| DocumentError::ParseFailed(e.to_string()))?;
                    let documents = self.inner_node.execute(input).await?;
                    documents
                    // Clone the document to pass it downstream (cheap since fields are Arcs)
                },
                FileStatus::New => {
                    tracing::info!("New file detected: {}", input.uri);
                    let documents = self.inner_node.execute(input).await?;
                    documents
                }
            };

            Result::Ok(documents)
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::EmbeddedChunk;
    use crate::search::QueryMetadata;
    use crate::source::Payload;
    use crate::store::{BoxError, SearchResult};
    use bytes::Bytes;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StatusMockStore {
        status: FileStatus,
        fail_check: bool,
        fail_delete: bool,
        delete_calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl VectorStore for StatusMockStore {
        async fn store_chunks(&self, _: &str, _: &[EmbeddedChunk]) -> Result<(), BoxError> { Ok(()) }
        async fn search(&self, _: &str, _: &[f32], _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn full_text_search(&self, _: &str, _: &str, _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn expand_context(&self, _: &str, _: &[SearchResult], _: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }
        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> {
            if self.fail_check { return Err("check failed".into()); }
            Ok(self.status.clone())
        }
        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> {
            self.delete_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_delete { return Err("delete failed".into()); }
            Ok(())
        }
    }

    struct MockParserNode {
        calls: Arc<AtomicUsize>,
    }

    impl Node for MockParserNode {
        type Input = Record;
        type Output = Vec<Document>;
        type Error = DocumentError;

        async fn execute(&self, input: &Self::Input) -> Result<Self::Output, Self::Error> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(vec![Document {
                uri: input.uri.clone(),
                hash: input.hash.clone(),
                ..Default::default()
            }])
        }
    }

    fn record() -> Record {
        Record {
            uri: Arc::from("file:///doc.pdf"),
            mime_type: Arc::from("application/pdf"),
            payload: Payload::Inline(Bytes::from_static(b"pdf")),
            hash: Arc::from("sha256"),
        }
    }

    #[tokio::test]
    async fn test_unchanged_skips_delete_and_inner_node() {
        let deletes = Arc::new(AtomicUsize::new(0));
        let parses = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(StatusMockStore {
            status: FileStatus::Unchanged,
            fail_check: false,
            fail_delete: false,
            delete_calls: deletes.clone(),
        });
        let node = DeduplicatorNode::new(store, "chunks", MockParserNode { calls: parses.clone() });
        assert_eq!(node.name(), "DeduplicatorNode");

        let docs = node.execute(&record()).await.unwrap();
        assert!(docs.is_empty());
        assert_eq!(deletes.load(Ordering::SeqCst), 0);
        assert_eq!(parses.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_new_invokes_inner_node_without_delete() {
        let deletes = Arc::new(AtomicUsize::new(0));
        let parses = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(StatusMockStore {
            status: FileStatus::New,
            fail_check: false,
            fail_delete: false,
            delete_calls: deletes.clone(),
        });
        let node = DeduplicatorNode::new(store, "chunks", MockParserNode { calls: parses.clone() });

        let docs = node.execute(&record()).await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(deletes.load(Ordering::SeqCst), 0);
        assert_eq!(parses.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_modified_deletes_then_invokes_inner_node() {
        let deletes = Arc::new(AtomicUsize::new(0));
        let parses = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(StatusMockStore {
            status: FileStatus::Modified,
            fail_check: false,
            fail_delete: false,
            delete_calls: deletes.clone(),
        });
        let node = DeduplicatorNode::new(store, "chunks", MockParserNode { calls: parses.clone() });

        let docs = node.execute(&record()).await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(deletes.load(Ordering::SeqCst), 1);
        assert_eq!(parses.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_store_errors_map_to_parse_failed() {
        let err_check = DeduplicatorNode::new(
            Arc::new(StatusMockStore {
                status: FileStatus::New,
                fail_check: true,
                fail_delete: false,
                delete_calls: Arc::new(AtomicUsize::new(0)),
            }),
            "chunks",
            MockParserNode { calls: Arc::new(AtomicUsize::new(0)) },
        )
        .execute(&record())
        .await
        .unwrap_err();
        assert!(matches!(err_check, DocumentError::ParseFailed(m) if m.contains("check failed")));

        let err_delete = DeduplicatorNode::new(
            Arc::new(StatusMockStore {
                status: FileStatus::Modified,
                fail_check: false,
                fail_delete: true,
                delete_calls: Arc::new(AtomicUsize::new(0)),
            }),
            "chunks",
            MockParserNode { calls: Arc::new(AtomicUsize::new(0)) },
        )
        .execute(&record())
        .await
        .unwrap_err();
        assert!(matches!(err_delete, DocumentError::ParseFailed(m) if m.contains("delete failed")));
    }
}