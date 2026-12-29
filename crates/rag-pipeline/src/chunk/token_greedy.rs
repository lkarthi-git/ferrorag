//! Greedy token-budget document chunker.
//!
//! Packs consecutive non-heading [`crate::document::Element`]s into [`Chunk`]s
//! up to `max_tokens`, skipping titles and headers, and hard-splitting any
//! single element that exceeds the token budget.

use std::sync::Arc;
use async_trait::async_trait;
use tokenizers::Tokenizer;

use crate::document::{Document, DocumentError, ElementType};
use crate::chunk::{ChunkerStrategy, Chunk};

/// [`ChunkerStrategy`] that greedily accumulates body elements up to a fixed
/// token limit without overlap or header breadcrumbs.
pub struct TokenGreedyStrategy {
    tokenizer: Arc<Tokenizer>,
    max_tokens: usize,
}

impl TokenGreedyStrategy {
    /// Initializes the strategy with the Hugging Face tokenizer matching your
    /// embedding model (for example, `"BAAI/bge-small-en-v1.5"` or
    /// `"jinaai/jina-embeddings-v2-base-en"`).
    ///
    /// # Panics
    /// Panics if the tokenizer cannot be downloaded or loaded.
    pub fn new(hf_model_name: &str, max_tokens: usize) -> Self {
        // Automatically fetches the exact tokenizer rules for your chosen model
        let tokenizer = Tokenizer::from_pretrained(hf_model_name, None)
            .expect("Failed to download or load tokenizer from Hugging Face");
            
        Self {
            tokenizer: Arc::new(tokenizer),
            max_tokens,
        }
    }
}

#[async_trait]
impl ChunkerStrategy for TokenGreedyStrategy {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>, DocumentError> {
        let mut all_chunks = Vec::new();

            let mut current_chunk_text = String::new();
            let mut current_chunk_tokens = 0;
            let mut current_pages = Vec::new();
            
            for element in &doc.elements {
                if matches!(element.element_type, ElementType::Title | ElementType::Header(_)) {
                    continue; 
                }

                // 2. Encode text using the Hugging Face Tokenizer
                // The `false` flag tells it NOT to add special tokens (like [CLS] or [SEP]) yet,
                // which is exactly what we want for raw length counting.
                let encoding = self.tokenizer.encode(element.text.as_str(), false)
                    .map_err(|e| DocumentError::ParseFailed(e.to_string()))?;
                
                let element_ids = encoding.get_ids();
                let element_token_count = element_ids.len();

                // 3. Flush condition
                if current_chunk_tokens > 0 && (current_chunk_tokens + element_token_count > self.max_tokens) {
                    current_pages.dedup();
                    let chunk_index = all_chunks.len() as u32;

                    all_chunks.push(Chunk {
                        document_uri: Arc::clone(&doc.uri),
                        document_hash: Arc::clone(&doc.hash),
                        text: Arc::from(current_chunk_text.trim().to_string()),
                        token_count: current_chunk_tokens,
                        pages: std::mem::take(&mut current_pages),
                        chunk_index,
                        ..Default::default()
                    });
                    
                    current_chunk_text.clear();
                    current_chunk_tokens = 0;
                }

                let page_number = element.provenance.as_ref().and_then(|p| p.page_number);

                // 4. Fallback for massive elements
                if element_token_count > self.max_tokens {
                    for token_slice in element_ids.chunks(self.max_tokens) {
                        
                        // Decode the chunked slice back into a String
                        // `false` means don't skip special tokens (since we didn't add them anyway)
                        if let Ok(decoded_text) = self.tokenizer.decode(token_slice, false) {
                             let chunk_index = all_chunks.len() as u32;
                            all_chunks.push(Chunk {
                                document_uri: Arc::clone(&doc.uri),
                                document_hash: Arc::clone(&doc.hash),
                                text: Arc::from(decoded_text.trim().to_string()),
                                token_count: token_slice.len(),
                                pages: page_number.map(|p| vec![p]).unwrap_or_default(),
                                chunk_index,
                                ..Default::default()
                            });
                        }
                    }
                    continue;
                }

                // 5. Accumulate normal elements
                current_chunk_text.push_str(&element.text);
                current_chunk_text.push_str("\n\n");
                
                // +2 tokens approximate the double newline we just appended
                current_chunk_tokens += element_token_count + 2; 
                
                if let Some(page) = page_number {
                    current_pages.push(page);
                }
            }

            // 6. Flush the final remaining buffer
            if current_chunk_tokens > 0 {
                current_pages.dedup();
                let chunk_index = all_chunks.len() as u32;
                all_chunks.push(Chunk {
                    document_uri: Arc::clone(&doc.uri),
                    document_hash: Arc::clone(&doc.hash),
                    text: Arc::from(current_chunk_text.trim().to_string()),
                    token_count: current_chunk_tokens,
                    pages: current_pages,
                    chunk_index,
                    ..Default::default()
                });
            }

        Ok(all_chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{DocumentMetadata, Element, ProvenanceData};
    use tokenizers::decoders::wordpiece::WordPiece;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    fn make_strategy(max_tokens: usize) -> TokenGreedyStrategy {
        let vocab = [
            ("[UNK]", 0),
            ("a", 1),
            ("b", 2),
            ("c", 3),
            ("d", 4),
            ("e", 5),
            ("f", 6),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer.with_decoder(Some(WordPiece::default()));
        TokenGreedyStrategy {
            tokenizer: Arc::new(tokenizer),
            max_tokens,
        }
    }

    fn el(element_type: ElementType, text: &str, page: Option<u32>) -> Element {
        Element {
            element_type,
            text: text.to_string(),
            provenance: page.map(|p| ProvenanceData {
                page_number: Some(p),
                bounding_box: None,
                row_index: None,
            }),
        }
    }

    #[tokio::test]
    async fn test_skips_headers_and_accumulates_within_budget() {
        let strategy = make_strategy(6);
        let doc = Document {
            uri: Arc::from("file:///a.txt"),
            hash: Arc::from("h"),
            metadata: Arc::new(DocumentMetadata::default()),
            elements: vec![
                el(ElementType::Title, "Title", None),
                el(ElementType::Header(1), "Header", None),
                el(ElementType::Paragraph, "a b", Some(1)),   // 2 + 2 = 4
                el(ElementType::Paragraph, "c d", Some(2)),   // would be 6 -> fits
                el(ElementType::Paragraph, "e f", Some(2)),   // would be 10 -> flush
            ],
        };

        let chunks = strategy.chunk(&doc).await.unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].pages, vec![1, 2]);
        assert!(!chunks[0].text.contains("Title"));
        assert!(!chunks[0].text.contains("Header"));
        assert!(chunks[0].text.contains("a b"));
        assert!(chunks[0].text.contains("c d"));

        assert_eq!(chunks[1].chunk_index, 1);
        assert_eq!(chunks[1].pages, vec![2]);
        assert_eq!(&*chunks[1].text, "e f");
    }

    #[tokio::test]
    async fn test_splits_oversized_single_element() {
        let strategy = make_strategy(2);
        let doc = Document {
            uri: Arc::from("file:///b.txt"),
            hash: Arc::from("h"),
            metadata: Arc::new(DocumentMetadata::default()),
            elements: vec![el(ElementType::Paragraph, "a b c d e", Some(4))],
        };

        let chunks = strategy.chunk(&doc).await.unwrap();
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].token_count, 2);
        assert_eq!(chunks[1].token_count, 2);
        assert_eq!(chunks[2].token_count, 1);
        assert!(chunks.iter().all(|c| c.pages == vec![4]));
    }
}