//! Parent-context expansion search node.
//!
//! Runs an initial [`super::BaseSearchNode`] query, fetches neighboring chunks
//! within `±window_size` from the [`VectorStore`], and stitches each document's
//! chunks chronologically while preserving the original hit ranking.

use ferro_core::node::Node;
use crate::store::{VectorStore, SearchResult};
use std::future::Future;
use std::collections::{HashMap, HashSet};
use super::{EmbeddedQuery};
use std::sync::Arc;

/// Pipeline [`Node`] that expands initial search hits with surrounding context
/// chunks and merges them per document.
pub struct VectorAndParentSearchNode {
    search_node: super::BaseSearchNode,
    store: Arc<dyn VectorStore>,
    table_name: String,
    window_size: i32,
}

impl VectorAndParentSearchNode {
    /// Creates a new `VectorAndParentSearchNode`.
    ///
    /// `window_size` controls how many neighboring chunks before and after each
    /// matched `chunk_index` are fetched from `store`.
    pub fn new(
        search_node: super::BaseSearchNode,
        store: Arc<dyn VectorStore>,
        table_name: impl Into<String>,
        window_size: i32,
    ) -> Self {
        Self {
            search_node,
            store,
            table_name: table_name.into(),
            window_size,
        }
    }

    /// Groups expanded rows by `document_uri`, sorts each group by `chunk_index`,
    /// joins text with `"\n\n"`, preserves the highest score per document, and
    /// restores the original candidate document order.
    fn stitch_chunks(raw_rows: Vec<SearchResult>, original_candidates: &[SearchResult]) -> Vec<SearchResult> {
        let mut grouped: HashMap<String, Vec<SearchResult>> = HashMap::new();
        for row in raw_rows {
            grouped.entry(row.document_uri.clone()).or_default().push(row);
        }

        // 1. Memorize the correct ranking order from the original RRF hits
        let mut doc_order = Vec::new();
        let mut seen = HashSet::new();
        for candidate in original_candidates {
            if seen.insert(candidate.document_uri.clone()) {
                doc_order.push(candidate.document_uri.clone());
            }
        }

        // 2. Rebuild the stitched array in the correct rank order
        let mut stitched = Vec::with_capacity(doc_order.len());
        for uri in doc_order {
            if let Some(mut chunks) = grouped.remove(&uri) {
                // Sort chunks chronologically by index for readable text
                chunks.sort_by_key(|c| c.chunk_index);

                // Preserve the highest RRF score for this document
                let best_score = chunks.iter()
                    .filter_map(|c| Some(c.score))
                    .fold(f32::NEG_INFINITY, |a, b| a.max(b));

                let merged_text = chunks
                    .iter()
                    .map(|c| c.text.as_str())
                    .collect::<Vec<_>>()
                    .join("\n\n");

                let mut representative = chunks.remove(0);
                representative.text = merged_text;
                
                if best_score > f32::NEG_INFINITY {
                    representative.score = best_score;
                }
                
                stitched.push(representative);
            }
        }

        stitched
    }
}

/// Thread-safe boxed error type used by [`VectorAndParentSearchNode`].
pub use crate::error::BoxError;

impl Node for VectorAndParentSearchNode {
    type Input = EmbeddedQuery;
    type Output = Vec<SearchResult>;
    type Error = BoxError;

    fn execute(
        &self,
        input: &Self::Input,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        async move {
            // 1. Initial Vector Search 
            let candidates = match &self.search_node {
                #[cfg(any(feature = "candle", feature = "ort"))]
                super::BaseSearchNode::SearchAndRerank(node) =>{
                    node.execute(input).await?
                },
                super::BaseSearchNode::Vector(node) =>{
                    node.execute(input).await?
                }
            };

            if candidates.is_empty() {
                return Ok(vec![]);
            }

            // 2. Fetch the sliding window of surrounding chunks
            let expanded_rows = self.store.expand_context(
                &self.table_name, 
                &candidates, 
                self.window_size, 
                input.metadata.clone()
            ).await?;
            
            // 3. Stitch chunks while passing the candidates to maintain ranking
            let merged_results = Self::stitch_chunks(expanded_rows, &candidates);

            Ok(merged_results)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::EmbeddedChunk;
    use crate::document::DocumentMetadata;
    use crate::search::{BaseSearchNode, QueryMetadata, SearchMode, vector::VectorSearchNode};
    use crate::store::FileStatus;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ExpandMockStore {
        candidates: Vec<SearchResult>,
        expanded: Vec<SearchResult>,
        expand_calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl VectorStore for ExpandMockStore {
        async fn store_chunks(&self, _: &str, _: &[EmbeddedChunk]) -> Result<(), BoxError> { Ok(()) }
        async fn search(&self, _: &str, _: &[f32], _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            Ok(self.candidates.clone())
        }
        async fn full_text_search(&self, _: &str, _: &str, _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn expand_context(&self, _: &str, _: &[SearchResult], window: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            assert_eq!(window, 1);
            self.expand_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.expanded.clone())
        }
        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }
        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> { Ok(FileStatus::New) }
        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> { Ok(()) }
    }

    fn sr(uri: &str, chunk_index: u32, text: &str, score: f32) -> SearchResult {
        SearchResult {
            id: format!("{uri}-{chunk_index}"),
            document_uri: uri.into(),
            document_hash: "h".into(),
            chunk_index,
            token_count: 1,
            text: text.into(),
            pages: vec![1],
            entities: vec![],
            triplets: vec![],
            chunk_attributes: HashMap::new(),
            metadata: DocumentMetadata::default(),
            score,
            query_metadata: Arc::new(QueryMetadata::default()),
        }
    }

    #[test]
    fn test_stitch_chunks_sorts_merges_and_preserves_order() {
        let candidates = vec![
            sr("doc://second", 2, "hit2", 0.9),
            sr("doc://first", 1, "hit1", 0.7),
            sr("doc://second", 3, "hit2b", 0.5), // duplicate URI should not reorder
        ];

        let raw = vec![
            sr("doc://first", 2, "first-after", 0.2),
            sr("doc://second", 3, "second-b", 0.4),
            sr("doc://first", 0, "first-before", 0.8),
            sr("doc://second", 1, "second-a", 0.95),
        ];

        let stitched = VectorAndParentSearchNode::stitch_chunks(raw, &candidates);
        assert_eq!(stitched.len(), 2);
        assert_eq!(stitched[0].document_uri, "doc://second");
        assert_eq!(stitched[0].text, "second-a\n\nsecond-b");
        assert!((stitched[0].score - 0.95).abs() < 1e-6);

        assert_eq!(stitched[1].document_uri, "doc://first");
        assert_eq!(stitched[1].text, "first-before\n\nfirst-after");
        assert!((stitched[1].score - 0.8).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_execute_expands_and_stitches() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(ExpandMockStore {
            candidates: vec![sr("doc://a", 1, "mid", 0.8)],
            expanded: vec![
                sr("doc://a", 2, "after", 0.1),
                sr("doc://a", 0, "before", 0.2),
                sr("doc://a", 1, "mid", 0.8),
            ],
            expand_calls: calls.clone(),
        });
        let base = BaseSearchNode::Vector(VectorSearchNode::new(store.clone(), "chunks", SearchMode::Vector));
        let node = VectorAndParentSearchNode::new(base, store, "chunks", 1);

        let query = EmbeddedQuery {
            text: "q".into(),
            limit: 3,
            vector: vec![0.1],
            metadata: Arc::new(QueryMetadata::default()),
        };

        let out = node.execute(&query).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].text, "before\n\nmid\n\nafter");
        assert!((out[0].score - 0.8).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_execute_empty_candidates_skips_expand() {
        let calls = Arc::new(AtomicUsize::new(0));
        let store = Arc::new(ExpandMockStore {
            candidates: vec![],
            expanded: vec![],
            expand_calls: calls.clone(),
        });
        let base = BaseSearchNode::Vector(VectorSearchNode::new(store.clone(), "chunks", SearchMode::Vector));
        let node = VectorAndParentSearchNode::new(base, store, "chunks", 1);

        let query = EmbeddedQuery {
            text: "q".into(),
            limit: 3,
            vector: vec![0.1],
            metadata: Arc::new(QueryMetadata::default()),
        };

        let out = node.execute(&query).await.unwrap();
        assert!(out.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }
}