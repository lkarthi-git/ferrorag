//! Shared utility helpers for downloading model artifacts.

use hf_hub::{HFClientSync, RepoTypeAny};
use std::path::PathBuf;

/// Thread-safe boxed error type returned by utility helpers.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Splits a Hugging Face repository identifier (`"owner/name"` or `"name"`)
/// into its `(owner, name)` components.
fn split_repo_id(repo_id: &str) -> (String, String) {
    match repo_id.split_once('/') {
        Some((owner, name)) => (owner.to_string(), name.to_string()),
        None => (String::new(), repo_id.to_string()),
    }
}

/// Downloads a single file from a Hugging Face model repository.
///
/// # Errors
/// Returns an error if the Hugging Face client cannot be initialized or if the
/// requested `filename` at `revision` cannot be retrieved.
pub fn hf_download(repo_id: &str, revision: &str, filename: &str) -> Result<PathBuf, BoxError> {
    let client = HFClientSync::new().map_err(|e| format!("Failed to init HF API: {}", e))?;

    let (owner, name) = split_repo_id(repo_id);

    let repo = client.repository(RepoTypeAny::Model, owner, name);

    let path = repo
        .download_file()
        .filename(filename)
        .revision(revision.to_string())
        .send()
        .map_err(|e| format!("Failed to download '{}' from '{}': {}", filename, repo_id, e))?;

    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_repo_id_with_and_without_owner() {
        assert_eq!(
            split_repo_id("jinaai/jina-embeddings-v2-base-en"),
            ("jinaai".to_string(), "jina-embeddings-v2-base-en".to_string())
        );
        assert_eq!(
            split_repo_id("standalone-model"),
            (String::new(), "standalone-model".to_string())
        );
        assert_eq!(
            split_repo_id("org/sub/name"),
            ("org".to_string(), "sub/name".to_string())
        );
    }
}