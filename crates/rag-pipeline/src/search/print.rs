//! Terminal sink node that pretty-prints [`SearchResult`] items to stdout.

use ferro_core::node::Node;
use crate::store::{SearchResult};
use std::future::Future;

/// Thread-safe boxed error type used by [`PrintResultsNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Utility sink [`Node`] that formats and prints each [`SearchResult`] to stdout
/// and emits an empty `Vec<()>`.
pub struct PrintResultsNode;

impl Node for PrintResultsNode {
    type Input = SearchResult;
    // The unit type () implements Default
    type Output = Vec<()>; 
    type Error = BoxError;

    fn execute(&self, res: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        let res = res.clone();
        async move {
                    println!("Score: {:.4} | File: {}", res.score, res.document_uri);
                    println!("Pages: {:?}", res.pages);
                    println!("{}\n", res.text.trim());
                    println!("--------------------------------------------------");
            Ok(Vec::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::DocumentMetadata;
    use crate::search::QueryMetadata;
    use std::collections::HashMap;
    use std::sync::Arc;

    #[tokio::test]
    async fn test_print_results_node_succeeds_with_empty_output() {
        let result = SearchResult {
            id: "1".into(),
            document_uri: "file:///a.pdf".into(),
            document_hash: "h".into(),
            chunk_index: 0,
            token_count: 2,
            text: "  hello world  ".into(),
            pages: vec![1, 2],
            entities: vec![],
            triplets: vec![],
            chunk_attributes: HashMap::new(),
            metadata: DocumentMetadata::default(),
            score: 0.9123,
            query_metadata: Arc::new(QueryMetadata::default()),
        };

        let out = PrintResultsNode.execute(&result).await.unwrap();
        assert!(out.is_empty());
    }
}