//! Document chunking data types, strategy trait, and pipeline node wrapper.
//!
//! Splits structured [`Document`] instances into [`Chunk`]s suitable for
//! embedding, entity extraction, and vector storage.

use std::sync::Arc; 
use async_trait::async_trait;
use ferro_core::node::Node;
use std::collections::HashMap;
use serde::{Serialize, Deserialize};
// Adjust paths to your actual structs
use crate::document::{Document, DocumentError, DocumentMetadata};

#[cfg(feature = "token-greedy-chunker")]
pub mod token_greedy;

#[cfg(feature = "structural-chunker")]
pub mod structural;


/// A named entity extracted from a [`Chunk`]'s text.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExtractedEntity {
    /// Chunk-local sequential identifier referenced by [`Triplet`]s.
    pub local_id: usize,
    /// Exact surface span text extracted from the chunk.
    pub text: String,
    /// Entity type/label (e.g., `"person"`, `"organization"`).
    pub label: String,
    /// Starting offset returned by the extraction engine.
    pub token_start: usize, 
    /// Ending offset returned by the extraction engine.
    pub token_end: usize,
    /// Optional globally resolved identifier for graph canonicalization.
    pub canonical_id: Option<String>,
}

/// A directed relation triple connecting two [`ExtractedEntity`] items.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Triplet {
    /// `local_id` of the head (subject) entity.
    pub head_id: usize,
    /// Relation label connecting head and tail entities.
    pub relation: String,
    /// `local_id` of the tail (object) entity.
    pub tail_id: usize,
}


/// A single text chunk produced from a [`Document`], carrying provenance and
/// optional knowledge-graph annotations.
#[derive(Debug, Clone, Default,Serialize, Deserialize)]
pub struct Chunk {
    /// URI of the parent document.
    pub document_uri: Arc<str>,
    /// Content hash of the parent document.
    pub document_hash: Arc<str>,
    /// Shared metadata inherited from the parent document.
    pub metadata: Arc<DocumentMetadata>,
    /// Sequential 0-based index of this chunk within its document.
    pub chunk_index: u32,
    /// Chunk text content stored behind [`Arc<str>`] for cheap cloning.
    pub text: Arc<str>,
    /// Token count computed using the active chunker's tokenizer.
    pub token_count: usize,
    /// Deduplicated 1-indexed page numbers contributing to this chunk.
    pub pages: Vec<u32>,
    /// Entities extracted from this chunk (empty unless enrichment ran).
    pub entities: Vec<ExtractedEntity>,
    /// Relation triplets extracted from this chunk.
    pub triplets: Vec<Triplet>,
    /// Classification labels and arbitrary chunk-level key-value attributes.
    pub chunk_attributes: HashMap<String, String>
}

/// Internal accumulator unit holding a body block and its active header breadcrumb.
#[derive(Clone)]
#[cfg_attr(not(feature = "structural-chunker"), allow(dead_code))]
struct ChunkBlock {
    header_context: String, // Stored separately so we only print it when it changes!
    text: String,
    token_count: usize,
    page: Option<u32>,
}

/// A [`Chunk`] paired with its dense embedding vector.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmbeddedChunk {
    /// The source chunk and its metadata.
    pub chunk: Chunk,
    /// Dense vector representation produced by an embedding backend.
    pub vector: Vec<f32>,
}



/// Strategy trait implemented by document chunkers.
#[async_trait]
pub trait ChunkerStrategy: Send + Sync + 'static {
    /// Splits a [`Document`] into ordered [`Chunk`]s.
    async fn chunk(&self, documents: &Document) -> Result<Vec<Chunk>, DocumentError>;
}

/// Pipeline [`Node`] wrapper that executes any [`ChunkerStrategy`].
pub struct ChunkerNode<S: ChunkerStrategy> {
    strategy: S,
}

impl<S: ChunkerStrategy> ChunkerNode<S> {
    /// Creates a new `ChunkerNode` wrapping the supplied `strategy`.
    pub fn new(strategy: S) -> Self {
        Self { strategy }
    }
}

impl<S: ChunkerStrategy> Node for ChunkerNode<S> {
    type Input = Document;
    type Output = Vec<Chunk>;
    type Error = DocumentError;

    fn name(&self) -> &'static str {
        "ChunkerNode"
    }

    async fn execute(&self, document: &Self::Input) -> Result<Self::Output, Self::Error> {
        self.strategy.chunk(document).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Element, ElementType};

    struct StaticChunker {
        should_fail: bool,
    }

    #[async_trait]
    impl ChunkerStrategy for StaticChunker {
        async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>, DocumentError> {
            if self.should_fail {
                return Err(DocumentError::ParseFailed("chunk error".into()));
            }
            Ok(vec![Chunk {
                document_uri: doc.uri.clone(),
                document_hash: doc.hash.clone(),
                metadata: doc.metadata.clone(),
                chunk_index: 0,
                text: Arc::from(doc.elements[0].text.as_str()),
                token_count: 2,
                pages: vec![1],
                ..Default::default()
            }])
        }
    }

    fn sample_doc() -> Document {
        Document {
            uri: Arc::from("file:///doc.md"),
            hash: Arc::from("h1"),
            metadata: Arc::new(DocumentMetadata::default()),
            elements: vec![Element {
                element_type: ElementType::Paragraph,
                text: "hello world".into(),
                provenance: None,
            }],
        }
    }

    #[tokio::test]
    async fn test_chunker_node_delegates_to_strategy() {
        let node = ChunkerNode::new(StaticChunker { should_fail: false });
        assert_eq!(node.name(), "ChunkerNode");

        let chunks = node.execute(&sample_doc()).await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(&*chunks[0].text, "hello world");
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].pages, vec![1]);
    }

    #[tokio::test]
    async fn test_chunker_node_propagates_error() {
        let node = ChunkerNode::new(StaticChunker { should_fail: true });
        let err = node.execute(&sample_doc()).await.unwrap_err();
        assert!(matches!(err, DocumentError::ParseFailed(msg) if msg == "chunk error"));
    }

    #[test]
    fn test_embedded_chunk_serde_roundtrip() {
        let mut attrs = HashMap::new();
        attrs.insert("category".to_string(), "finance".to_string());

        let embedded = EmbeddedChunk {
            chunk: Chunk {
                document_uri: Arc::from("uri://a"),
                document_hash: Arc::from("hash"),
                metadata: Arc::new(DocumentMetadata::default()),
                chunk_index: 3,
                text: Arc::from("sample text"),
                token_count: 2,
                pages: vec![1, 2],
                entities: vec![ExtractedEntity {
                    local_id: 0,
                    text: "Acme".into(),
                    label: "ORG".into(),
                    token_start: 0,
                    token_end: 1,
                    canonical_id: Some("org:acme".into()),
                }],
                triplets: vec![Triplet {
                    head_id: 0,
                    relation: "owns".into(),
                    tail_id: 1,
                }],
                chunk_attributes: attrs,
            },
            vector: vec![0.1, 0.2, 0.3],
        };

        let json = serde_json::to_string(&embedded).unwrap();
        let decoded: EmbeddedChunk = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.chunk.chunk_index, 3);
        assert_eq!(decoded.chunk.entities[0].canonical_id.as_deref(), Some("org:acme"));
        assert_eq!(decoded.chunk.triplets[0].relation, "owns");
        assert_eq!(decoded.chunk.chunk_attributes.get("category").map(String::as_str), Some("finance"));
        assert_eq!(decoded.vector, vec![0.1, 0.2, 0.3]);
    }
}