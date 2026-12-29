//! Document model and MIME-type-routed parsing stage.
//!
//! Defines the structured [`Document`] intermediate representation emitted by
//! [`ParserStrategy`] implementations and routed by [`DocumentParserNode`].

use std::collections::HashMap;
use async_trait::async_trait;
use thiserror::Error;
use ferro_core::node::Node;
use crate::source::Record;
use std::sync::Arc; 
use serde::{Serialize, Deserialize};

pub mod json;
#[cfg(feature = "pdf-inspector")]
pub mod pdf;

/// Errors produced during document parsing or chunking.
#[derive(Error, Debug)]
pub enum DocumentError {
    /// No [`ParserStrategy`] was registered for the record's MIME type.
    #[error("No parser strategy registered for mime_type: {0}")]
    StrategyNotFound(String),
    
    /// An underlying filesystem or stream I/O error occurred.
    #[error("I/O error during parsing: {0}")]
    Io(#[from] std::io::Error),
    
    /// Parsing or tokenization failed with a descriptive message.
    #[error("Parsing failed: {0}")]
    ParseFailed(String),
}

/// A parsed, structured document ready for chunking.
#[derive(Debug, Clone,Default)]
pub struct Document {
    /// Canonical URI identifying this document (may include fragments such as `#id=`).
    pub uri: Arc<str>, 
    /// Shared metadata inherited by chunks derived from this document.
    pub metadata: Arc<DocumentMetadata>,
    /// Ordered sequence of structural elements extracted from the source.
    pub elements: Vec<Element>,
    /// Content hash copied from the originating [`Record`].
    pub hash: Arc<str>,
}

/// Descriptive and access-control metadata associated with a [`Document`].
#[derive(Debug, Clone, Default,Serialize, Deserialize)]
pub struct DocumentMetadata {
    /// Document author, if known.
    pub author: Option<String>,
    /// Creation timestamp string (typically ISO-8601), if known.
    pub created_at: Option<String>, 
    /// Last modification timestamp string (typically ISO-8601), if known.
    pub modified_at: Option<String>,
    /// Groups authorized to access this document during retrieval filtering.
    pub allowed_groups: Vec<String>, 
    /// Arbitrary key-value attributes supplied by ingestion pipelines.
    pub custom_attributes: HashMap<String, String>,
}

/// A single logical unit of content within a [`Document`].
#[derive(Debug, Clone)]
pub struct Element {
    /// Structural role of the element (heading, paragraph, list item, etc.).
    pub element_type: ElementType,
    /// Extracted textual content.
    pub text: String,
    /// Optional source location metadata such as page number and bounding box.
    pub provenance: Option<ProvenanceData>, 
}

/// Structural classification for a document [`Element`].
#[derive(Debug, Clone, PartialEq)]
pub enum ElementType {
    /// Document-level title.
    Title,
    /// Section heading with hierarchy level (e.g., `1` for H1, `2` for H2).
    Header(u8),
    /// Standard body paragraph.
    Paragraph,
    /// Bullet or numbered list item.
    ListItem,
    /// Tabular data with serialized representation.
    Table(String),    
    /// Caption describing an image or figure.
    ImageCaption,
    /// General figure or table caption.
    Caption
}

/// Source location metadata attached to an [`Element`].
#[derive(Debug, Clone)]
pub struct ProvenanceData {
    /// 1-indexed page number, when applicable.
    pub page_number: Option<u32>,
    /// Spatial coordinates on the page, when extracted.
    pub bounding_box: Option<BoundingBox>,
    /// Row index for tabular or line-based sources.
    pub row_index: Option<usize>,
}

/// Axis-aligned rectangle locating an element on a document page.
#[derive(Debug, Clone)]
pub struct BoundingBox {
    /// Left edge coordinate.
    pub x_min: f32,
    /// Bottom/top minimum vertical coordinate (source coordinate system).
    pub y_min: f32,
    /// Right edge coordinate.
    pub x_max: f32,
    /// Maximum vertical coordinate (source coordinate system).
    pub y_max: f32,
}

/// Object-safe parsing strategy trait converting a [`Record`] into one or more [`Document`]s.
///
/// `#[async_trait]` boxes the returned future so heterogeneous strategies can be
/// registered dynamically in [`DocumentParserNode`].
#[async_trait]
pub trait ParserStrategy: Send + Sync + 'static {
    /// Parses the given [`Record`] into structured [`Document`] instances.
    async fn parse(&self, record: &Record) -> Result<Vec<Document>, DocumentError>;
}

/// A pipeline [`Node`] that dispatches incoming [`Record`]s to a registered
/// [`ParserStrategy`] based on `record.mime_type`.
pub struct DocumentParserNode {
    strategies: HashMap<String, Box<dyn ParserStrategy>>,
}

impl DocumentParserNode {
    /// Creates an empty `DocumentParserNode` with no registered strategies.
    pub fn new() -> Self {
        Self {
            strategies: HashMap::new(),
        }
    }

    /// Registers a [`ParserStrategy`] for the given MIME type string.
    pub fn with_strategy<S: ParserStrategy>(mut self, mime_type: &str, strategy: S) -> Self {
        self.strategies.insert(mime_type.to_string(), Box::new(strategy));
        self
    }
}

// 5. Node Implementation
impl Node for DocumentParserNode {
    type Input = Record;
    type Output = Vec<Document>; 
    type Error = DocumentError; // Using our custom framework error!

    fn name(&self) -> &'static str {
        "DocumentParserNode"
    }

    async fn execute(&self, input: &Self::Input) -> Result<Self::Output, Self::Error> {
        // Find the strategy or return our specific enum variant
        let strategy = self.strategies.get(&*input.mime_type).ok_or_else(|| {
            DocumentError::StrategyNotFound(input.mime_type.to_string())
        })?;

        let documents = strategy.parse(input).await?;
        
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Payload;
    use bytes::Bytes;

    struct MockParser {
        label: &'static str,
        should_fail: bool,
    }

    #[async_trait]
    impl ParserStrategy for MockParser {
        async fn parse(&self, record: &Record) -> Result<Vec<Document>, DocumentError> {
            if self.should_fail {
                return Err(DocumentError::ParseFailed("mock failure".into()));
            }
            Ok(vec![Document {
                uri: record.uri.clone(),
                hash: record.hash.clone(),
                metadata: Arc::new(DocumentMetadata::default()),
                elements: vec![Element {
                    element_type: ElementType::Paragraph,
                    text: self.label.to_string(),
                    provenance: None,
                }],
            }])
        }
    }

    fn make_record(mime_type: &str) -> Record {
        Record {
            uri: Arc::from("mem://doc"),
            mime_type: Arc::from(mime_type),
            payload: Payload::Inline(Bytes::from_static(b"data")),
            hash: Arc::from("hash1"),
        }
    }

    #[test]
    fn test_document_error_display() {
        let err = DocumentError::StrategyNotFound("application/xml".into());
        assert!(err.to_string().contains("application/xml"));

        let err = DocumentError::ParseFailed("bad syntax".into());
        assert!(err.to_string().contains("bad syntax"));

        let io_err = DocumentError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
        assert!(io_err.to_string().contains("missing"));
    }

    #[tokio::test]
    async fn test_routes_to_matching_strategy() {
        let node = DocumentParserNode::new()
            .with_strategy("text/plain", MockParser { label: "plain", should_fail: false })
            .with_strategy("application/json", MockParser { label: "json", should_fail: false });

        assert_eq!(node.name(), "DocumentParserNode");

        let docs = node.execute(&make_record("application/json")).await.unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].elements[0].text, "json");
        assert_eq!(&*docs[0].uri, "mem://doc");
    }

    #[tokio::test]
    async fn test_strategy_not_found() {
        let node = DocumentParserNode::new();
        let err = node.execute(&make_record("text/csv")).await.unwrap_err();
        assert!(matches!(err, DocumentError::StrategyNotFound(m) if m == "text/csv"));
    }

    #[tokio::test]
    async fn test_propagates_strategy_error() {
        let node = DocumentParserNode::new()
            .with_strategy("text/plain", MockParser { label: "err", should_fail: true });

        let err = node.execute(&make_record("text/plain")).await.unwrap_err();
        assert!(matches!(err, DocumentError::ParseFailed(msg) if msg == "mock failure"));
    }
}