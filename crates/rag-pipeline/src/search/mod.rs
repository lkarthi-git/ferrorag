//! Retrieval query types, metadata filters, and search pipeline nodes.
//!
//! Provides [`Query`], [`EmbeddedQuery`], SQL-rendering [`MetadataFilter`],
//! [`SearchMode`], and [`BaseSearchNode`] dispatch across vector, hybrid,
//! reranking, and parent-context expansion nodes.

use std::collections::HashMap;
use std::sync::Arc;

pub mod vector;
pub mod print;
pub mod parent;

#[cfg(any(feature = "candle", feature = "ort"))]
pub mod rerank;


/// Enum wrapper allowing [`parent::VectorAndParentSearchNode`] to compose over
/// either plain search or search-plus-rerank stages.
pub enum BaseSearchNode {
    /// Pure vector, full-text, or hybrid retrieval stage.
    Vector(vector::VectorSearchNode),
    /// Two-stage retrieval followed by cross-encoder reranking.
    SearchAndRerank(rerank::SearchAndRerankNode),
}


/// Retrieval mode executed by [`vector::VectorSearchNode`].
#[derive(Debug, Clone, Copy)]
pub enum SearchMode {
    /// Dense vector similarity search only.
    Vector,
    /// Full-text lexical search (BM25/FTS) only.
    FullText,
    /// Concurrent vector + FTS search fused via Reciprocal Rank Fusion.
    Hybrid {
        /// Smoothing constant `k` used in `1 / (k + rank + 1)` (commonly `60.0`).
        rrf_k: f32,
    },
}

/// Composable filter AST translated to DataFusion/SQL predicates for pre-filtering.
#[derive(Debug, Clone)]
pub enum MetadataFilter {
    /// Exact string equality (`col = 'val'`).
    Eq(String, String),           
    /// Numeric strictly-greater-than comparison (`col > val`).
    GreaterThan(String, usize),   
    /// Substring match (`col LIKE '%val%'`), useful for serialized JSON columns.
    Contains(String, String),     
    /// Set membership test (`col IN ('a', 'b', ...)`).
    In(String, Vec<String>),      
    /// Logical conjunction of two filters.
    And(Box<MetadataFilter>, Box<MetadataFilter>),
    /// Logical disjunction of two filters.
    Or(Box<MetadataFilter>, Box<MetadataFilter>),
}

/// Tracing, evaluation, and filtering context attached to a search query.
#[derive(Debug, Clone, Default)]
pub struct QueryMetadata {
    /// Stable identifier used for evaluation mapping and reranker lookup.
    pub query_id: String,           // Essential for evaluation mapping
    /// Distributed tracing identifier for observability.
    pub trace_id: String,           // Essential for OpenTelemetry/logging
    /// Optional metadata predicate pushed down to the vector store.
    pub filter: Option<MetadataFilter>, // For LanceDB pre-filtering (e.g., tenant_id: "123")
    /// Arbitrary framework extension attributes.
    pub custom: HashMap<String, String>,  // For any framework extensions
}

/// Raw user query entering the retrieval pipeline prior to embedding.
#[derive(Debug, Clone)]
pub struct Query {
    /// Query text to embed and/or run full-text search against.
    pub text: String,
    /// Maximum number of results to return.
    pub limit: usize,
    /// Shared query metadata propagated to downstream results.
    pub metadata: Arc<QueryMetadata>,
}

/// Query enriched with its dense embedding vector.
#[derive(Debug, Clone)]
pub struct EmbeddedQuery {
    /// Original query text.
    pub text: String,
    /// Maximum number of results to return.
    pub limit: usize,
    /// Dense vector produced by an embedding backend.
    pub vector: Vec<f32>,
    /// Shared query metadata propagated to downstream results.
    pub metadata: Arc<QueryMetadata>,
}



impl MetadataFilter {
    /// Renders this filter AST into a SQL WHERE clause fragment with single-quote escaping.
    pub fn to_sql(&self) -> String {
        match self {
            MetadataFilter::Eq(col, val) => {
                let escaped_val = val.replace('\'', "''");
                format!("{} = '{}'", col, escaped_val)
            }
            MetadataFilter::GreaterThan(col, val) => {
                format!("{} > {}", col, val)
            }
            MetadataFilter::Contains(col, val) => {
                // Perfect for searching inside your serialized JSON strings
                let escaped_val = val.replace('\'', "''");
                format!("{} LIKE '%{}%'", col, escaped_val)
            }
            MetadataFilter::In(col, vals) => {
                let formatted_vals: Vec<String> = vals
                    .iter()
                    .map(|v| format!("'{}'", v.replace('\'', "''")))
                    .collect();
                format!("{} IN ({})", col, formatted_vals.join(", "))
            }
            MetadataFilter::And(left, right) => {
                format!("({} AND {})", left.to_sql(), right.to_sql())
            }
            MetadataFilter::Or(left, right) => {
                format!("({} OR {})", left.to_sql(), right.to_sql())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metadata_filter_to_sql_variants_and_escaping() {
        let eq = MetadataFilter::Eq("tenant".into(), "o'reilly".into());
        assert_eq!(eq.to_sql(), "tenant = 'o''reilly'");

        let gt = MetadataFilter::GreaterThan("token_count".into(), 128);
        assert_eq!(gt.to_sql(), "token_count > 128");

        let contains = MetadataFilter::Contains("metadata".into(), "eng's team".into());
        assert_eq!(contains.to_sql(), "metadata LIKE '%eng''s team%'");

        let in_filter = MetadataFilter::In("tag".into(), vec!["a".into(), "b'c".into()]);
        assert_eq!(in_filter.to_sql(), "tag IN ('a', 'b''c')");

        let nested = MetadataFilter::And(
            Box::new(eq),
            Box::new(MetadataFilter::Or(Box::new(gt), Box::new(in_filter))),
        );
        assert_eq!(
            nested.to_sql(),
            "(tenant = 'o''reilly' AND (token_count > 128 OR tag IN ('a', 'b''c')))"
        );
    }

    #[test]
    fn test_query_metadata_default() {
        let meta = QueryMetadata::default();
        assert!(meta.query_id.is_empty());
        assert!(meta.trace_id.is_empty());
        assert!(meta.filter.is_none());
        assert!(meta.custom.is_empty());
    }
}