//! Unified error types and aliases for `ferro-rag`.
//!
//! Centralizes the shared [`BoxError`] alias used across async pipeline nodes
//! and backend traits, alongside [`RagError`] for structured error handling.

use thiserror::Error;

/// Shared thread-safe boxed error type used across `ferro-rag` traits and nodes.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Shared result alias backed by [`BoxError`].
pub type Result<T> = std::result::Result<T, BoxError>;

/// Structured error type covering common `ferro-rag` failure modes.
#[derive(Error, Debug)]
pub enum RagError {
    /// Document parsing or chunking failure.
    #[error(transparent)]
    Document(#[from] crate::document::DocumentError),

    /// Configuration validation or parsing failure.
    #[error("Invalid configuration: {0}")]
    Config(String),

    /// I/O error reading local files or writing artifacts.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization or deserialization failure.
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// Underlying vector store, backend, or model inference failure.
    #[error("{0}")]
    Backend(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::DocumentError;

    #[test]
    fn test_rag_error_conversions_and_display() {
        let doc_err = DocumentError::StrategyNotFound("text/xml".into());
        let wrapped: RagError = doc_err.into();
        assert!(matches!(wrapped, RagError::Document(_)));
        assert!(wrapped.to_string().contains("text/xml"));

        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
        let wrapped_io: RagError = io_err.into();
        assert!(matches!(wrapped_io, RagError::Io(_)));
        assert!(wrapped_io.to_string().contains("missing"));

        let serde_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        let wrapped_serde: RagError = serde_err.into();
        assert!(matches!(wrapped_serde, RagError::Serde(_)));

        let cfg = RagError::Config("k must be > 0".into());
        assert_eq!(cfg.to_string(), "Invalid configuration: k must be > 0");

        let backend = RagError::Backend("timeout".into());
        assert_eq!(backend.to_string(), "timeout");

        // BoxError accepts RagError seamlessly
        let boxed: BoxError = Box::new(backend);
        assert_eq!(boxed.to_string(), "timeout");
    }
}
