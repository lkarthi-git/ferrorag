//! Vector store abstraction, search result model, and Reciprocal Rank Fusion.
//!
//! Defines the backend-agnostic [`VectorStore`] trait, [`SearchResult`],
//! [`FileStatus`], and the [`reciprocal_rank_fusion`] helper used by default
//! hybrid search implementations.

use std::error::Error;
use crate::chunk::{EmbeddedChunk,ExtractedEntity,Triplet};
use std::collections::HashMap;
use crate::search::QueryMetadata;
use crate::document::DocumentMetadata;
use std::sync::Arc;

#[cfg(feature = "lance-db")]
pub mod lancedb;

pub mod dedup;
pub mod vector_store_node;

/// Standard thread-safe boxed error for async vector store operations.
pub type BoxError = Box<dyn Error + Send + Sync>;

/// Deduplication status returned when comparing an incoming file hash against the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileStatus {
    /// URI not found in the store; ingest normally.
    New,
    /// URI found and content hash matches; skip ingestion.
    Unchanged,
    /// URI found with a different hash; delete old chunks and re-ingest.
    Modified,
}

/// Backend-agnostic search result returned by [`VectorStore`] queries.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Unique identifier of the stored chunk row.
    pub id: String,
    /// Originating document URI.
    pub document_uri: String,
    /// Content hash of the originating document.
    pub document_hash: String,
    /// Sequential 0-based index of the chunk within its document.
    pub chunk_index: u32,
    /// Token count recorded when the chunk was produced.
    pub token_count: usize,
    /// Chunk text content.
    pub text: String,
    /// 1-indexed page numbers contributing to this chunk.
    pub pages: Vec<u32>,
    /// Extracted named entities attached to this chunk.
    pub entities: Vec<ExtractedEntity>,
    /// Extracted relation triplets attached to this chunk.
    pub triplets: Vec<Triplet>,
    /// Chunk-level classification attributes.
    pub chunk_attributes: HashMap<String, String>,
    /// Document-level metadata inherited at ingestion time.
    pub metadata: DocumentMetadata,
    /// Distance, BM25 score, RRF score, or reranker logit depending on stage.
    pub score: f32,
    /// Query metadata propagated from the originating search request.
    pub query_metadata: Arc<QueryMetadata>,
}

/// Backend-agnostic asynchronous vector and full-text storage interface.
#[async_trait::async_trait]
pub trait VectorStore: Send + Sync {
    /// Persists a batch of [`EmbeddedChunk`]s into `collection`.
    async fn store_chunks(&self, collection: &str, chunks: &[EmbeddedChunk]) -> Result<(), BoxError>;

    /// Executes a nearest-neighbor dense vector search in `collection`.
    async fn search(
        &self,
        collection: &str,
        query_vector: &[f32],
        limit: usize,
        query_metadata: Arc<QueryMetadata>,
    ) -> Result<Vec<SearchResult>, BoxError>;
    

    /// Executes a full-text lexical search in `collection`.
    async fn full_text_search(
        &self,
        collection: &str,
        query_text: &str,
        limit: usize,
        query_metadata: Arc<QueryMetadata>,
    ) -> Result<Vec<SearchResult>, BoxError>;

    /// Fetches neighboring chunks within `±window_size` of each candidate's `chunk_index`.
    async fn expand_context(
        &self,
        table_name: &str,
        candidates: &[SearchResult],
        window_size: i32,
        query_metadata: Arc<QueryMetadata>,
    ) -> Result<Vec<SearchResult>, BoxError>;

    /// Drops `collection` from the underlying store.
    async fn drop_table(&self, collection: &str) -> Result<(),BoxError>;

    /// Hybrid Search (Vector + FTS combined via Reciprocal Rank Fusion).
    ///
    /// Fetches `limit * 2` candidates from each retriever concurrently using
    /// `tokio::try_join!` and merges them via [`reciprocal_rank_fusion`].
    async fn hybrid_search(
        &self,
        collection: &str,
        query_text: &str,
        query_vector: &[f32],
        limit: usize,
        query_metadata: Arc<QueryMetadata>,
        rrf_k: f32
    ) -> Result<Vec<SearchResult>, BoxError> {
        // Fetch 2x limit from each retriever concurrently, then fuse with RRF
        let fetch_k = limit * 2;
        let (vec_res, fts_res) = tokio::try_join!(
            self.search(collection, query_vector, fetch_k,query_metadata.clone()),
            self.full_text_search(collection, query_text, fetch_k,query_metadata)
        )?;
        Ok(reciprocal_rank_fusion(vec_res, fts_res, limit, rrf_k))
    }

    /// Checks whether `file_uri` is new, unchanged, or modified relative to `new_hash`.
    async fn check_file_status(
        &self,
        collection: &str,
        file_uri: &str,
        new_hash: &str,
    ) -> Result<FileStatus, BoxError>;

    /// Deletes all chunks belonging to `file_uri` from `collection`.
    async fn delete_by_uri(&self, collection: &str, file_uri: &str) -> Result<(), BoxError>;

    /// Optional maintenance hook for compaction/optimization. Defaults to a no-op.
    async fn optimize(&self, _collection: &str) -> Result<(), BoxError> {
        Ok(())
    }

    /// Optional hook to build scalar, FTS, and vector indexes. Defaults to a no-op.
    async fn ensure_indexes(&self, _collection: &str) -> Result<(), BoxError> {
        Ok(())
    }
}



/// Combines ranked vector and full-text result lists using Reciprocal Rank Fusion:
/// `score = sum(1.0 / (k + rank + 1.0))`.
///
/// Results are sorted in descending RRF score order and truncated to `limit`.
pub fn reciprocal_rank_fusion(
    vector_results: Vec<SearchResult>,
    fts_results: Vec<SearchResult>,
    limit: usize,
    k: f32, // Usually 60.0
) -> Vec<SearchResult> {
    let mut scores: HashMap<String, (f32, SearchResult)> = HashMap::new();

    for (rank, item) in vector_results.into_iter().enumerate() {
        let rrf_score = 1.0 / (k + (rank as f32) + 1.0);
        scores.insert(item.id.clone(), (rrf_score, item));
    }

    for (rank, item) in fts_results.into_iter().enumerate() {
        let rrf_score = 1.0 / (k + (rank as f32) + 1.0);
        scores
            .entry(item.id.clone())
            .and_modify(|(score, _)| *score += rrf_score)
            .or_insert((rrf_score, item));
    }

    let mut fused: Vec<SearchResult> = scores
        .into_values()
        .map(|(score, mut item)| {
            item.score = score;
            item
        })
        .collect();

    // Sort highest RRF score first
    fused.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    fused.truncate(limit);
    fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn sr(id: &str, score: f32) -> SearchResult {
        SearchResult {
            id: id.into(),
            document_uri: format!("doc://{id}"),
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

    struct HybridMockStore {
        vec_limit_seen: Arc<AtomicUsize>,
        fts_limit_seen: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl VectorStore for HybridMockStore {
        async fn store_chunks(&self, _: &str, _: &[EmbeddedChunk]) -> Result<(), BoxError> { Ok(()) }
        async fn search(&self, _: &str, _: &[f32], limit: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            self.vec_limit_seen.store(limit, Ordering::SeqCst);
            Ok(vec![sr("shared", 0.9), sr("vec_only", 0.8)])
        }
        async fn full_text_search(&self, _: &str, _: &str, limit: usize, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> {
            self.fts_limit_seen.store(limit, Ordering::SeqCst);
            Ok(vec![sr("fts_only", 5.0), sr("shared", 4.0)])
        }
        async fn expand_context(&self, _: &str, _: &[SearchResult], _: i32, _: Arc<QueryMetadata>) -> Result<Vec<SearchResult>, BoxError> { Ok(vec![]) }
        async fn drop_table(&self, _: &str) -> Result<(), BoxError> { Ok(()) }
        async fn check_file_status(&self, _: &str, _: &str, _: &str) -> Result<FileStatus, BoxError> { Ok(FileStatus::New) }
        async fn delete_by_uri(&self, _: &str, _: &str) -> Result<(), BoxError> { Ok(()) }
    }

    #[test]
    fn test_reciprocal_rank_fusion_boosts_overlap_and_truncates() {
        let vec_res = vec![sr("a", 0.1), sr("b", 0.2)];
        let fts_res = vec![sr("c", 9.0), sr("b", 8.0)];

        let fused = reciprocal_rank_fusion(vec_res, fts_res, 2, 60.0);
        assert_eq!(fused.len(), 2);
        // "b" appears in both lists at rank 1 => 2 / 62
        assert_eq!(fused[0].id, "b");
        let expected_b = 2.0 / 62.0;
        assert!((fused[0].score - expected_b).abs() < 1e-6);

        let expected_single = 1.0 / 61.0;
        assert!((fused[1].score - expected_single).abs() < 1e-6);
    }

    #[test]
    fn test_reciprocal_rank_fusion_empty_inputs() {
        assert!(reciprocal_rank_fusion(vec![], vec![], 5, 60.0).is_empty());
    }

    #[tokio::test]
    async fn test_default_hybrid_search_fetches_2x_and_hooks_noop() {
        let vec_limit = Arc::new(AtomicUsize::new(0));
        let fts_limit = Arc::new(AtomicUsize::new(0));
        let store = HybridMockStore {
            vec_limit_seen: vec_limit.clone(),
            fts_limit_seen: fts_limit.clone(),
        };

        let results = store
            .hybrid_search("chunks", "hello", &[0.1], 2, Arc::new(QueryMetadata::default()), 60.0)
            .await
            .unwrap();

        assert_eq!(vec_limit.load(Ordering::SeqCst), 4);
        assert_eq!(fts_limit.load(Ordering::SeqCst), 4);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].id, "shared");

        // Default hooks succeed as no-ops
        assert!(store.optimize("chunks").await.is_ok());
        assert!(store.ensure_indexes("chunks").await.is_ok());
    }
}