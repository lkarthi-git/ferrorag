//! Local filesystem [`Source`] implementation for document ingestion.
//!
//! Recursively traverses a file or directory, infers MIME types from file
//! extensions, computes a SHA-256 content hash for deduplication, and emits
//! [`Record`] items backed by [`Payload::Pointer`].

use std::collections::{ VecDeque};
use std::path::{Path, PathBuf};
use tokio::fs::{self, ReadDir};

use ferro_core::source::Source;
use super::{Payload, Record};
use std::sync::Arc;
use tracing::{ error};
use sha2::{Sha256, Digest}; 


/// A [`Source`] that streams files from a local path or directory tree.
///
/// Directories are traversed lazily using an explicit stack so large directory
/// trees do not require pre-scanning all paths into memory at once.
pub struct FileSource {
    dir_stack: Vec<ReadDir>,
    pending_files: VecDeque<PathBuf>,
}

impl FileSource {
    /// Creates a new `FileSource` rooted at a local file or directory path.
    ///
    /// Accepts plain filesystem paths as well as `file://`-prefixed URIs.
    ///
    /// # Errors
    /// Returns [`std::io::ErrorKind::InvalidInput`] for unsupported remote URI
    /// schemes (`http://`, `https://`, `s3://`), or any I/O error encountered
    /// while inspecting the root path.
    pub async fn new(uri: impl Into<String>) -> std::io::Result<Self> {
        let uri_str = uri.into();

        // 1. Reject network schemes early with a clear error message
        if uri_str.starts_with("http://") || uri_str.starts_with("https://") || uri_str.starts_with("s3://") {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("FileSource only supports local paths. Unsupported URI scheme: {}", uri_str)
            ));
        }

        // 2. Strip the formal "file://" prefix if the user included it
        let clean_path = uri_str.strip_prefix("file://").unwrap_or(&uri_str);
        
        let root_path = PathBuf::from(clean_path);
        let mut dir_stack = Vec::new();
        let mut pending_files = VecDeque::new();
        let metadata = fs::metadata(&root_path).await?;
        if metadata.is_file() { pending_files.push_back(root_path); }
        else if metadata.is_dir() { 
            dir_stack.push(fs::read_dir(root_path).await?);
        }
        Ok(Self { dir_stack, pending_files })
    }


    /// Infers a MIME type string from a file's extension, defaulting to
    /// `application/octet-stream` for unrecognized or missing extensions.
    fn infer_mime_type(path: &Path) -> &'static str {
        match path.extension().and_then(|ext| ext.to_str()) {
            Some("pdf") => "application/pdf",
            Some("docx") => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            Some("md") => "text/markdown",
            Some("html") | Some("htm") => "text/html",
            Some("jsonl") | Some("ndjson") => "application/x-ndjson",
            Some("csv") => "text/csv",
            Some("json") => "application/json",
            Some("txt") => "text/plain",
            _ => "application/octet-stream",
        }
    }

}

impl Source for FileSource {
    type Item = Record;
    type Error = std::io::Error;

async fn next(&mut self) -> Result<Option<Self::Item>, Self::Error> {
        loop {

            if let Some(path) = self.pending_files.pop_front() {
                // Arc::from cleanly allocates the Arc<str>. 
                // to_string_lossy() is safer than unwrap() to prevent panics on invalid UTF-8 paths.
                let uri: Arc<str> = Arc::from(path.to_string_lossy().as_ref());
                let mime_type: Arc<str> = Arc::from(Self::infer_mime_type(&path)); 

                let file_bytes = fs::read(&path).await?;
            
                let mut hasher = Sha256::new();
                hasher.update(&file_bytes);
                let file_hash = Arc::from(hasher.finalize().iter().map(|b| format!("{:02x}", b)).collect::<String>());


                return Ok(Some(Record { 
                    uri, 
                    mime_type, 
                    payload: Payload::Pointer(path),
                    hash: file_hash,
                }));
            }

            let Some(mut current_dir) = self.dir_stack.pop() else {
                // Both queue and stack are empty: pipeline is complete.
                return Ok(None);
            };

            // Pull exactly one entry from the active directory iterator
            if let Some(entry) = current_dir.next_entry().await? {
                // Push the directory BACK onto the stack to process its remaining items later
                self.dir_stack.push(current_dir);
                
                let path = entry.path();
                let file_type = entry.file_type().await?;

                if file_type.is_dir() {
                    // Open the subdirectory and push it to the top of the stack
                    if let Ok(new_dir) = tokio::fs::read_dir(&path).await {
                        self.dir_stack.push(new_dir);
                    } else {
                        error!("Failed to open directory {}", path.display());
                        continue;
                    }
                } else if file_type.is_file() {
                    // Queue the file for processing on the next loop iteration
                    self.pending_files.push_back(path);
                }
            }
            // If next_entry() returns None, the directory is exhausted. 
            // We intentionally do not push it back, naturally dropping it.
        } 
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use uuid::Uuid;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{}_{}", prefix, Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_infer_mime_type_known_and_unknown() {
        let cases = [
            ("doc.pdf", "application/pdf"),
            ("doc.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            ("README.md", "text/markdown"),
            ("index.html", "text/html"),
            ("page.htm", "text/html"),
            ("data.jsonl", "application/x-ndjson"),
            ("data.ndjson", "application/x-ndjson"),
            ("table.csv", "text/csv"),
            ("config.json", "application/json"),
            ("notes.txt", "text/plain"),
            ("archive.bin", "application/octet-stream"),
            ("no_extension", "application/octet-stream"),
        ];

        for (file, expected) in cases {
            assert_eq!(FileSource::infer_mime_type(Path::new(file)), expected, "for {file}");
        }
    }

    #[tokio::test]
    async fn test_new_rejects_remote_schemes() {
        for uri in ["http://example.com/a.pdf", "https://example.com/a.pdf", "s3://bucket/key"] {
            let err = FileSource::new(uri).await.err().expect("should fail");
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }
    }

    #[tokio::test]
    async fn test_new_errors_on_missing_path() {
        let missing = std::env::temp_dir().join(format!("nonexistent_{}", Uuid::new_v4()));
        let err = FileSource::new(missing.to_string_lossy().to_string())
            .await
            .err()
            .expect("should fail");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    #[tokio::test]
    async fn test_single_file_and_file_scheme_and_hash() {
        let dir = make_temp_dir("ferro_file_source_single");
        let file_path = dir.join("sample.txt");
        let content = b"hello ferro rag";
        std::fs::write(&file_path, content).unwrap();

        let expected_hash: String = Sha256::digest(content)
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect();

        let uri = format!("file://{}", file_path.display());
        let mut source = FileSource::new(uri).await.unwrap();

        let record = source.next().await.unwrap().expect("expected one record");
        assert_eq!(&*record.uri, file_path.to_string_lossy().as_ref());
        assert_eq!(&*record.mime_type, "text/plain");
        assert_eq!(&*record.hash, expected_hash.as_str());
        match record.payload {
            Payload::Pointer(p) => assert_eq!(p, file_path),
            Payload::Inline(_) => panic!("Expected Pointer payload"),
        }

        assert!(source.next().await.unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_recursive_directory_traversal() {
        let dir = make_temp_dir("ferro_file_source_dir");
        let sub = dir.join("nested").join("deep");
        let empty = dir.join("empty_dir");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(&empty).unwrap();

        let f1 = dir.join("root.md");
        let f2 = sub.join("data.jsonl");
        std::fs::write(&f1, "# Root").unwrap();
        std::fs::write(&f2, "{\"text\":\"hi\"}\n").unwrap();

        let mut source = FileSource::new(dir.to_string_lossy().to_string()).await.unwrap();
        let mut seen = HashSet::new();

        while let Some(rec) = source.next().await.unwrap() {
            seen.insert((rec.uri.to_string(), rec.mime_type.to_string()));
        }

        assert_eq!(seen.len(), 2);
        assert!(seen.contains(&(f1.to_string_lossy().to_string(), "text/markdown".to_string())));
        assert!(seen.contains(&(f2.to_string_lossy().to_string(), "application/x-ndjson".to_string())));

        let _ = std::fs::remove_dir_all(&dir);
    }
}