//! JSON Lines (JSONL / NDJSON) parser strategy.
//!
//! Reads a JSONL file line-by-line and maps BEIR-style objects (`_id`, `title`,
//! `text`) into structured [`Document`] instances. Blank lines are skipped and
//! unrecognized JSON shapes or malformed lines fall back to storing the raw line
//! as a [`ElementType::Paragraph`].

use async_trait::async_trait;
use std::sync::Arc;
use tokio::fs::File;
use tokio::io::{AsyncBufReadExt, BufReader};
use crate::source::{Payload, Record};
use super::{
    Document, DocumentMetadata, DocumentError, Element, ElementType, ParserStrategy
};
use serde_json::Value;

/// [`ParserStrategy`] for `application/x-ndjson` / JSONL files.
///
/// Expects [`Payload::Pointer`] pointing to a readable UTF-8 file.
pub struct JsonlParserStrategy;

#[async_trait]
impl ParserStrategy for JsonlParserStrategy {
    async fn parse(&self, record: &Record) -> Result<Vec<Document>, DocumentError> {
        let Payload::Pointer(path) = &record.payload else {
            return Err(DocumentError::ParseFailed("Expected file pointer for JSONL".into()));
        };

        let file = File::open(path).await.map_err(DocumentError::Io)?;
        let mut lines = BufReader::new(file).lines();
        let mut documents = Vec::new();
        let mut line_number = 0;

        let default_metadata = Arc::new(DocumentMetadata::default());

        while let Some(line) = lines.next_line().await.map_err(DocumentError::Io)? {
            line_number += 1;
            if line.trim().is_empty() { 
                continue; 
            }

            // 1. Deserialize the JSON line
            let parsed_json: Value = serde_json::from_str(&line)
                .unwrap_or_else(|_| Value::String(line.clone()));

            let mut elements = Vec::new();
            let mut doc_id = format!("{}#line={}", record.uri, line_number);

            // 2. Map standard BEIR fields to your Structural Elements
            if let Value::Object(map) = &parsed_json {
                // Override the URI if the dataset provides a distinct document ID
                if let Some(id) = map.get("_id").and_then(|v| v.as_str()) {
                    doc_id = format!("{}#id={}", record.uri, id);
                }

                // If a title exists, make it a Title element so your chunker catches it
                if let Some(title) = map.get("title").and_then(|v| v.as_str()) {
                    if !title.is_empty() {
                        elements.push(Element {
                            element_type: ElementType::Title, // Triggers your update_headers()
                            text: title.to_string(),
                            provenance: None,
                        });
                    }
                }

                // Extract the main body text
                if let Some(text) = map.get("text").and_then(|v| v.as_str()) {
                    elements.push(Element {
                        element_type: ElementType::Paragraph,
                        text: text.to_string(),
                        provenance: None,
                    });
                } else {
                    // Fallback if no "text" key exists
                    elements.push(Element {
                        element_type: ElementType::Paragraph,
                        text: line, 
                        provenance: None,
                    });
                }
            } else {
                 elements.push(Element {
                    element_type: ElementType::Paragraph,
                    text: line, 
                    provenance: None,
                });
            }

            // 3. Construct the document
            documents.push(Document {
                uri: Arc::from(doc_id),
                metadata: default_metadata.clone(),
                elements,
                hash: record.hash.clone(), 
            });
        }

        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use std::path::PathBuf;
    use uuid::Uuid;

    fn write_temp_jsonl(content: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("ferro_jsonl_{}.jsonl", Uuid::new_v4()));
        std::fs::write(&path, content).unwrap();
        path
    }

    fn pointer_record(path: PathBuf) -> Record {
        Record {
            uri: Arc::from("file:///corpus.jsonl"),
            mime_type: Arc::from("application/x-ndjson"),
            payload: Payload::Pointer(path),
            hash: Arc::from("sha256-test"),
        }
    }

    #[tokio::test]
    async fn test_rejects_inline_payload() {
        let record = Record {
            uri: Arc::from("mem://inline.jsonl"),
            mime_type: Arc::from("application/x-ndjson"),
            payload: Payload::Inline(Bytes::from_static(b"{\"text\":\"hi\"}")),
            hash: Arc::from("h"),
        };

        let err = JsonlParserStrategy.parse(&record).await.unwrap_err();
        assert!(matches!(err, DocumentError::ParseFailed(_)));
    }

    #[tokio::test]
    async fn test_missing_file_returns_io_error() {
        let missing = std::env::temp_dir().join(format!("missing_{}.jsonl", Uuid::new_v4()));
        let err = JsonlParserStrategy.parse(&pointer_record(missing)).await.unwrap_err();
        assert!(matches!(err, DocumentError::Io(_)));
    }

    #[tokio::test]
    async fn test_parses_beir_and_fallback_lines() {
        let content = concat!(
            "{\"_id\":\"d1\",\"title\":\"Intro\",\"text\":\"Hello world\"}\n",
            "   \n",
            "{\"title\":\"\",\"text\":\"No id or title\"}\n",
            "{\"other\":123}\n",
            "not valid json\n"
        );
        let path = write_temp_jsonl(content);
        let docs = JsonlParserStrategy.parse(&pointer_record(path.clone())).await.unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(docs.len(), 4);

        // Line 1: _id + non-empty title + text
        assert_eq!(&*docs[0].uri, "file:///corpus.jsonl#id=d1");
        assert_eq!(&*docs[0].hash, "sha256-test");
        assert_eq!(docs[0].elements.len(), 2);
        assert_eq!(docs[0].elements[0].element_type, ElementType::Title);
        assert_eq!(docs[0].elements[0].text, "Intro");
        assert_eq!(docs[0].elements[1].element_type, ElementType::Paragraph);
        assert_eq!(docs[0].elements[1].text, "Hello world");

        // Line 3 (after blank line 2): empty title omitted, #line=3 URI
        assert_eq!(&*docs[1].uri, "file:///corpus.jsonl#line=3");
        assert_eq!(docs[1].elements.len(), 1);
        assert_eq!(docs[1].elements[0].text, "No id or title");

        // Line 4: object without "text" falls back to raw JSON line
        assert_eq!(&*docs[2].uri, "file:///corpus.jsonl#line=4");
        assert_eq!(docs[2].elements[0].text, "{\"other\":123}");

        // Line 5: malformed JSON falls back to raw string
        assert_eq!(&*docs[3].uri, "file:///corpus.jsonl#line=5");
        assert_eq!(docs[3].elements[0].element_type, ElementType::Paragraph);
        assert_eq!(docs[3].elements[0].text, "not valid json");
    }
}