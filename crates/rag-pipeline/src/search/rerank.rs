//! Two-stage search-and-rerank pipeline node.
//!
//! Fetches candidate results from a [`VectorSearchNode`], scores them jointly
//! with a [`RerankerBackend`] cross-encoder, sorts by descending relevance score
//! (breaking ties deterministically by `document_uri`), and truncates to `final_top_k`.
//! Missing query text, reranker errors, or score count mismatches gracefully fall
//! back to the truncated initial candidate ordering.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc};

use crate::search::{EmbeddedQuery, vector::VectorSearchNode};
use crate::store::SearchResult;
use ferro_core::node::Node;
use crate::reranker_backend::RerankerBackend;

/// Thread-safe boxed error type used by [`SearchAndRerankNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;


/// Pipeline [`Node`] that composes a [`VectorSearchNode`] with a cross-encoder
/// [`RerankerBackend`].
pub struct SearchAndRerankNode {
    search_node: Arc<VectorSearchNode>, // Wrapped in Arc to avoid requiring Clone on VectorSearchNode
    reranker: Arc<dyn RerankerBackend>,
    query_text_map: Arc<HashMap<String, String>>,
    final_top_k: usize,
}

impl SearchAndRerankNode {
    /// Creates a new `SearchAndRerankNode`.
    ///
    /// `query_text_map` maps `query_metadata.query_id` values to the raw query
    /// text passed to the cross-encoder.
    pub fn new(
        search_node: VectorSearchNode,
        reranker: Arc<dyn RerankerBackend>,
        query_text_map: Arc<HashMap<String, String>>,
        final_top_k: usize,
    ) -> Result<Self, BoxError> {
        Ok(Self {
            search_node: Arc::new(search_node),
            reranker,
            query_text_map,
            final_top_k,
        })
    }
}

impl Node for SearchAndRerankNode {
    type Input = EmbeddedQuery;
    type Output = Vec<SearchResult>;
    type Error = BoxError;

    fn execute(
        &self,
        input: &Self::Input,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        // Clone Arc handles rather than requiring direct object clones
        let search_node = Arc::clone(&self.search_node);
        let input = input.clone();

        let reranker = self.reranker.clone();
        let query_text_map = self.query_text_map.clone();
        let final_top_k = self.final_top_k;

        async move {
            let mut results = search_node.execute(&input).await?;

            if results.is_empty() {
                return Ok(results);
            }

            let q_id = &results[0].query_metadata.query_id;
            let query_text = match query_text_map.get(q_id) {
                Some(text) => text.clone(),
                None => {
                    tracing::warn!("Query text missing for reranking query_id: {}", q_id);
                    results.truncate(final_top_k);
                    return Ok(results);
                }
            };

            let docs: Vec<String> = results.iter().map(|r| r.text.to_string()).collect();

            let scores = match reranker.predict_scores(&query_text, docs).await {
                Ok(s) => s,
                Err(e) => {
                    tracing::error!("Reranking inference failed: {:?}", e);
                    results.truncate(final_top_k);
                    return Ok(results);
                }
            };

            if scores.len() != results.len() {
                tracing::error!(
                    "Reranker score count ({}) != result count ({})",
                    scores.len(),
                    results.len()
                );
                results.truncate(final_top_k);
                return Ok(results);
            }

            for (i, score) in scores.into_iter().enumerate() {
                results[i].score = score;
            }

            results.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.document_uri.cmp(&b.document_uri))
            });

            results.truncate(final_top_k);
            Ok(results)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::EmbeddedChunk;
    use crate::document::DocumentMetadata;
    use crate::search::{QueryMetadata, SearchMode};
    use crate::store::{FileStatus, VectorStore};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StaticStore {
        results: Vec<SearchResult>,
    }

    #[async_trait::async_trait]
    impl VectorStore for StaticStore {
        async fn store_chunks(&self, _: &str, _: &[EmbeddedChunk]) -> Result<(), BoxError> { Ok(()) }
        async fn search(&self, _: &str, _: &[f32], _: usize, meta: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            Ok(self.results.iter().cloned().map(|mut r| { r.query_metadata = meta.clone(); r }).collect())
        }
        async fn full_text_search(&self, _: &str, _: &str, _: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn expand_context(&self, _: &str, _: &[SearchResult], _: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }
        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> { Ok(FileStatus::New) }
        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> { Ok(()) }
    }

    struct MockReranker {
        scores: Option<Vec<f32>>,
        fail: bool,
        calls: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl RerankerBackend for MockReranker {
        async fn predict_scores(&self, _query: &str, _docs: Vec<String>) -> Result<Vec<f32>, BoxError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err("reranker crashed".into());
            }
            Ok(self.scores.clone().unwrap_or_default())
        }
    }

    fn sr(id: &str, uri: &str, score: f32) -> SearchResult {
        SearchResult {
            id: id.into(),
            document_uri: uri.into(),
            document_hash: "h".into(),
            chunk_index: 0,
            token_count: 1,
            text: format!("text-{id}"),
            pages: vec![1],
            entities: vec![],
            triplets: vec![],
            chunk_attributes: HashMap::new(),
            metadata: DocumentMetadata::default(),
            score,
            query_metadata: Arc::new(QueryMetadata::default()),
        }
    }

    fn query(q_id: &str) -> EmbeddedQuery {
        EmbeddedQuery {
            text: "q".into(),
            limit: 10,
            vector: vec![1.0],
            metadata: Arc::new(QueryMetadata {
                query_id: q_id.into(),
                ..Default::default()
            }),
        }
    }

    fn candidates() -> Vec<SearchResult> {
        vec![sr("a", "uri://z", 0.5), sr("b", "uri://b", 0.4), sr("c", "uri://a", 0.3)]
    }

    #[tokio::test]
    async fn test_reranks_tie_breaks_and_truncates() {
        let store = Arc::new(StaticStore { results: candidates() });
        let search = VectorSearchNode::new(store, "t", SearchMode::Vector);
        let calls = Arc::new(AtomicUsize::new(0));
        let reranker = Arc::new(MockReranker {
            scores: Some(vec![0.9, 0.9, 0.2]),
            fail: false,
            calls: calls.clone(),
        });
        let map = Arc::new(HashMap::from([("q1".to_string(), "query text".to_string())]));
        let node = SearchAndRerankNode::new(search, reranker, map, 2).unwrap();

        let res = node.execute(&query("q1")).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(res.len(), 2);
        // Tie at 0.9 broken by ascending document_uri: uri://b before uri://z
        assert_eq!(res[0].id, "b");
        assert_eq!(res[1].id, "a");
        assert!((res[0].score - 0.9).abs() < 1e-6);
    }

    #[tokio::test]
    async fn test_empty_results_skips_reranker() {
        let store = Arc::new(StaticStore { results: vec![] });
        let search = VectorSearchNode::new(store, "t", SearchMode::Vector);
        let calls = Arc::new(AtomicUsize::new(0));
        let reranker = Arc::new(MockReranker {
            scores: None,
            fail: false,
            calls: calls.clone(),
        });
        let node = SearchAndRerankNode::new(search, reranker, Arc::new(HashMap::new()), 2).unwrap();

        let res = node.execute(&query("q1")).await.unwrap();
        assert!(res.is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn test_fallbacks_on_missing_query_error_and_mismatch() {
        let map = Arc::new(HashMap::from([("q1".to_string(), "query".to_string())]));

        // Missing query_id
        let node_missing = SearchAndRerankNode::new(
            VectorSearchNode::new(Arc::new(StaticStore { results: candidates() }), "t", SearchMode::Vector),
            Arc::new(MockReranker { scores: Some(vec![0.1, 0.2, 0.9]), fail: false, calls: Arc::new(AtomicUsize::new(0)) }),
            map.clone(),
            2,
        ).unwrap();
        let res = node_missing.execute(&query("unknown")).await.unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, "a");

        // Reranker error
        let node_err = SearchAndRerankNode::new(
            VectorSearchNode::new(Arc::new(StaticStore { results: candidates() }), "t", SearchMode::Vector),
            Arc::new(MockReranker { scores: None, fail: true, calls: Arc::new(AtomicUsize::new(0)) }),
            map.clone(),
            2,
        ).unwrap();
        let res = node_err.execute(&query("q1")).await.unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, "a");

        // Score length mismatch
        let node_mismatch = SearchAndRerankNode::new(
            VectorSearchNode::new(Arc::new(StaticStore { results: candidates() }), "t", SearchMode::Vector),
            Arc::new(MockReranker { scores: Some(vec![1.0]), fail: false, calls: Arc::new(AtomicUsize::new(0)) }),
            map,
            2,
        ).unwrap();
        let res = node_mismatch.execute(&query("q1")).await.unwrap();
        assert_eq!(res.len(), 2);
        assert_eq!(res[0].id, "a");
    }
}
