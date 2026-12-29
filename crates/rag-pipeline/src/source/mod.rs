//! Ingestion sources and canonical input records.
//!
//! Defines the [`Record`] and [`Payload`] types emitted by RAG sources (such as
//! [`FileSource`]) and consumed by downstream parser and deduplication nodes.

use bytes::Bytes;
use std::path::PathBuf;
use std::sync::Arc;

pub mod file_source;
pub mod kafka_source;
pub mod memory_source;


pub use file_source::FileSource;

/// Transport representation for a [`Record`]'s raw content.
///
/// Using [`Payload::Pointer`] avoids loading large files into memory until a
/// parser node is ready to consume them.
#[derive(Debug)]
pub enum Payload {
    /// Raw content bytes held directly in memory.
    Inline(Bytes),
    /// Filesystem path pointing to the source content on disk.
    Pointer(PathBuf), 
}

/// A single raw item yielded by a source before parsing and chunking.
///
/// String fields use [`Arc<str>`] so downstream pipeline stages can clone records
/// cheaply without duplicating heap allocations.
#[derive(Debug)]
pub struct Record {
    /// Canonical identifier or path URI for the source item.
    pub uri: Arc<str>,
    /// Detected or declared MIME type used to route to a parser strategy.
    pub mime_type: Arc<str>,
    /// Raw bytes or a path pointer to the item's payload.
    pub payload: Payload,
    /// Hex-encoded content hash (e.g., SHA-256) used for deduplication.
    pub hash: Arc<str>
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_record_and_payload_inline() {
        let record = Record {
            uri: Arc::from("memory://doc-1"),
            mime_type: Arc::from("text/plain"),
            payload: Payload::Inline(Bytes::from_static(b"hello")),
            hash: Arc::from("abc123"),
        };

        assert_eq!(&*record.uri, "memory://doc-1");
        assert_eq!(&*record.mime_type, "text/plain");
        assert_eq!(&*record.hash, "abc123");
        match record.payload {
            Payload::Inline(b) => assert_eq!(b.as_ref(), b"hello"),
            Payload::Pointer(_) => panic!("Expected Inline payload"),
        }
        assert!(format!("{:?}", record.hash).contains("abc123"));
    }

    #[test]
    fn test_record_and_payload_pointer() {
        let path = PathBuf::from("/tmp/example.pdf");
        let record = Record {
            uri: Arc::from("/tmp/example.pdf"),
            mime_type: Arc::from("application/pdf"),
            payload: Payload::Pointer(path.clone()),
            hash: Arc::from("deadbeef"),
        };

        match &record.payload {
            Payload::Pointer(p) => assert_eq!(p, &path),
            Payload::Inline(_) => panic!("Expected Pointer payload"),
        }
        assert!(format!("{record:?}").contains("example.pdf"));
    }
}