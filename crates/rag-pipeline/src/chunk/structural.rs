//! Structure-aware document chunker that preserves heading hierarchy.
//!
//! Tracks active [`ElementType::Title`] and [`ElementType::Header`] breadcrumbs,
//! flushes cleanly on major section boundaries (`H1`/`H2`), packs body elements
//! into overlapping sliding windows measured in tokenizer tokens, and falls back
//! to sentence splitting and hard token slicing for oversized elements.

use std::sync::Arc;
use std::collections::{HashMap, VecDeque};
use async_trait::async_trait;
use tokenizers::Tokenizer;

use crate::document::{Document, DocumentError, DocumentMetadata, ElementType};
use crate::chunk::{ChunkerStrategy, Chunk,ChunkBlock};

/// [`ChunkerStrategy`] that groups document elements while retaining section
/// header breadcrumbs and configurable token overlap.
pub struct StructuralChunkerStrategy {
    tokenizer: Arc<Tokenizer>,
    max_tokens: usize,
    overlap_tokens: usize,
}



impl StructuralChunkerStrategy {
    /// Loads a Hugging Face pretrained tokenizer and configures window limits.
    ///
    /// # Panics
    /// Panics if the tokenizer for `hf_model_name` cannot be loaded.
    pub fn new(hf_model_name: &str, max_tokens: usize, overlap_tokens: usize) -> Self {
        let tokenizer = Tokenizer::from_pretrained(hf_model_name, None)
            .expect("Failed to load tokenizer");
            
        Self {
            tokenizer: Arc::new(tokenizer),
            max_tokens,
            overlap_tokens,
        }
    }

    /// Updates the active heading stack by dropping headings at or below `level`
    /// and pushing `(level, text)`.
    fn update_headers(active_headers: &mut Vec<(u8, String)>, level: u8, text: String) {
        active_headers.retain(|&(l, _)| l < level);
        active_headers.push((level, text));
    }

    /// Formats the active heading stack as `[Context: H1 - H2 - ...]`.
    fn format_header_context(active_headers: &[(u8, String)]) -> String {
        if active_headers.is_empty() {
            return String::new();
        }
        let breadcrumbs = active_headers
            .iter()
            .map(|(_, text)| text.trim())
            .collect::<Vec<_>>()
            .join(" - ");
        format!("[Context: {}]", breadcrumbs)
    }

    /// Counts raw tokens in `text` without adding special tokens.
    fn count_tokens(&self, text: &str) -> Result<usize, DocumentError> {
        let encoding = self.tokenizer
            .encode(text, false)
            .map_err(|e| DocumentError::ParseFailed(e.to_string()))?;
        Ok(encoding.get_ids().len())
    }

    /// Safely slices a massive token sequence into `limit`-sized pieces without
    /// dropping data.
    fn slice_by_tokens(&self, text: &str, limit: usize) -> Result<Vec<(String, usize)>, DocumentError> {
        let encoding = self.tokenizer
            .encode(text, false)
            .map_err(|e| DocumentError::ParseFailed(e.to_string()))?;
        let ids = encoding.get_ids();
        let mut slices = Vec::new();

        for chunk_ids in ids.chunks(limit) {
            let decoded = self.tokenizer
                .decode(chunk_ids, true)
                .map_err(|e| DocumentError::ParseFailed(e.to_string()))?;
            slices.push((decoded, chunk_ids.len()));
        }
        Ok(slices)
    }
}

#[async_trait]
impl ChunkerStrategy for StructuralChunkerStrategy {
    async fn chunk(&self, doc: &Document) -> Result<Vec<Chunk>, DocumentError> {
        let mut all_chunks = Vec::new();
        let mut active_headers: Vec<(u8, String)> = Vec::new();
        
        let mut current_window: VecDeque<ChunkBlock> = VecDeque::new();
        let mut current_window_tokens = 0;

        for element in &doc.elements {
            // 1. Track Hierarchy & Flush on Major Section Boundaries (H1/H2)
            match element.element_type {
                ElementType::Header(level) => {
                    if level <= 2 && !current_window.is_empty() {
                        // Cleanly flush before starting a new major section (0 overlap)
                        flush_window(
                            &mut current_window,
                            &mut current_window_tokens,
                            &mut all_chunks,
                            Arc::clone(&doc.uri),
                            0,
                            Arc::clone(&doc.hash),
                            Arc::clone(&doc.metadata)
                        );
                    }
                    Self::update_headers(&mut active_headers, level, element.text.clone());
                    continue;
                }
                ElementType::Title => {
                    Self::update_headers(&mut active_headers, 1, element.text.clone());
                    continue;
                }
                _ => {}
            }

            let raw_text = element.text.trim();
            if raw_text.is_empty() {
                continue;
            }

            let header_context = Self::format_header_context(&active_headers);
            let header_tokens = if header_context.is_empty() {
                0
            } else {
                self.count_tokens(&header_context)?
            };

            // Budget available for body text after accounting for the header once
            let effective_max = self.max_tokens.saturating_sub(header_tokens + 4).max(64);
            let token_count = self.count_tokens(raw_text)?;
            let page = element.provenance.as_ref().and_then(|p| p.page_number);

            // 2. Handle massive single elements (Tables, long paragraphs)
            if token_count > effective_max {
                let sentences: Vec<&str> = raw_text.split_inclusive(". ").collect();
                
                for sentence in sentences {
                    let s_tokens = self.count_tokens(sentence)?;
                    
                    // Fallback: Hard token slice if a single sentence/table exceeds effective_max
                    if s_tokens > effective_max {
                        for (sliced_text, sliced_len) in self.slice_by_tokens(sentence, effective_max)? {
                            push_to_window(
                                ChunkBlock {
                                    header_context: header_context.clone(),
                                    text: sliced_text,
                                    token_count: sliced_len,
                                    page,
                                },
                                &mut current_window,
                                &mut current_window_tokens,
                                &mut all_chunks,
                                effective_max,
                                self.overlap_tokens,
                                Arc::clone(&doc.uri),
                                Arc::clone(&doc.hash),
                                Arc::clone(&doc.metadata)
                            );
                        }
                        continue;
                    }

                    push_to_window(
                        ChunkBlock {
                            header_context: header_context.clone(),
                            text: sentence.to_string(),
                            token_count: s_tokens,
                            page,
                        },
                        &mut current_window,
                        &mut current_window_tokens,
                        &mut all_chunks,
                        effective_max,
                        self.overlap_tokens,
                        Arc::clone(&doc.uri),
                        Arc::clone(&doc.hash),
                        Arc::clone(&doc.metadata)
                    );
                }
                continue;
            }

            // 3. Standard accumulation
            push_to_window(
                ChunkBlock {
                    header_context,
                    text: raw_text.to_string(),
                    token_count,
                    page,
                },
                &mut current_window,
                &mut current_window_tokens,
                &mut all_chunks,
                effective_max,
                self.overlap_tokens,
                Arc::clone(&doc.uri),
                Arc::clone(&doc.hash),
                Arc::clone(&doc.metadata)
            );
        }

        // 4. Final flush
        if !current_window.is_empty() {
            flush_window(
                &mut current_window,
                &mut current_window_tokens,
                &mut all_chunks,
                Arc::clone(&doc.uri),
                0,
                Arc::clone(&doc.hash),
                 Arc::clone(&doc.metadata)
            );
        }

        Ok(all_chunks)
    }
}

/// Appends `block` to `window`, flushing first if adding it would exceed `max_tokens`.
fn push_to_window(
    block: ChunkBlock,
    window: &mut VecDeque<ChunkBlock>,
    window_tokens: &mut usize,
    all_chunks: &mut Vec<Chunk>,
    max_tokens: usize,
    overlap_tokens: usize,
    uri: Arc<str>,
    hash: Arc<str>,
    metadata: Arc<DocumentMetadata>
) {
    if *window_tokens + block.token_count > max_tokens && !window.is_empty() {
        flush_window(window, window_tokens, all_chunks, uri, overlap_tokens, hash,metadata);
    }

    *window_tokens += block.token_count;
    window.push_back(block);
}

/// Emits a [`Chunk`] from the current sliding window and evicts leading blocks
/// until at most `overlap_tokens` remain for the next chunk.
fn flush_window(
    window: &mut VecDeque<ChunkBlock>,
    window_tokens: &mut usize,
    all_chunks: &mut Vec<Chunk>,
    uri: Arc<str>,
    overlap_tokens: usize,
    hash: Arc<str>,
    metadata: Arc<DocumentMetadata>
) {
    let mut combined_text = String::new();
    let mut pages = Vec::new();
    let mut last_header: Option<&str> = None;

    for block in window.iter() {
        // Only emit the header context once at the top of the chunk (or if sub-header changed)
        if !block.header_context.is_empty() && last_header != Some(block.header_context.as_str()) {
            combined_text.push_str(&block.header_context);
            combined_text.push('\n');
            last_header = Some(&block.header_context);
        }

        combined_text.push_str(&block.text);
        combined_text.push_str("\n\n");
        if let Some(p) = block.page {
            pages.push(p);
        }
    }
    pages.dedup();

    let chunk_index = all_chunks.len() as u32;

    all_chunks.push(Chunk {
        document_uri: uri,
        document_hash: hash,
        chunk_index, // Sequential ID (0, 1, 2...)
        text: Arc::from(combined_text.trim().to_string()),
        token_count: *window_tokens,
        pages,
        metadata,
        entities:Vec::new(),
        triplets:Vec::new(),
        chunk_attributes: HashMap::new()
    });

    while *window_tokens > overlap_tokens && !window.is_empty() {
        if let Some(removed) = window.pop_front() {
            *window_tokens -= removed.token_count;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Element, ProvenanceData};
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::decoders::wordpiece::WordPiece;

    /// Builds an offline whitespace tokenizer with a fixed vocabulary so tests
    /// run deterministically without downloading from Hugging Face.
    fn test_tokenizer() -> Arc<Tokenizer> {
        let vocab = ahash_to_map(&[
            ("[UNK]", 0),
            ("alpha", 1),
            ("beta", 2),
            ("gamma", 3),
            ("delta", 4),
            ("epsilon", 5),
            ("zeta", 6),
            ("Intro", 7),
            ("Details", 8),
            ("One", 9),
            ("Two", 10),
        ]);
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace {}));
        tokenizer.with_decoder(Some(WordPiece::default()));
        Arc::new(tokenizer)
    }

    fn ahash_to_map(pairs: &[(&str, u32)]) -> Vec<(String, u32)> {
        pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
    }

    fn make_strategy(max_tokens: usize, overlap_tokens: usize) -> StructuralChunkerStrategy {
        StructuralChunkerStrategy {
            tokenizer: test_tokenizer(),
            max_tokens,
            overlap_tokens,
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

    #[test]
    fn test_update_and_format_headers() {
        let mut headers = Vec::new();
        assert_eq!(StructuralChunkerStrategy::format_header_context(&headers), "");

        StructuralChunkerStrategy::update_headers(&mut headers, 1, "Chapter 1".into());
        StructuralChunkerStrategy::update_headers(&mut headers, 2, "Section A".into());
        StructuralChunkerStrategy::update_headers(&mut headers, 3, "Sub 1".into());
        assert_eq!(
            StructuralChunkerStrategy::format_header_context(&headers),
            "[Context: Chapter 1 - Section A - Sub 1]"
        );

        // A new H2 pops previous H2 and H3 while keeping H1
        StructuralChunkerStrategy::update_headers(&mut headers, 2, "Section B".into());
        assert_eq!(
            StructuralChunkerStrategy::format_header_context(&headers),
            "[Context: Chapter 1 - Section B]"
        );
    }

    #[test]
    fn test_count_and_slice_by_tokens() {
        let strategy = make_strategy(10, 0);
        assert_eq!(strategy.count_tokens("alpha beta gamma delta").unwrap(), 4);

        let slices = strategy.slice_by_tokens("alpha beta gamma delta epsilon", 2).unwrap();
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].1, 2);
        assert_eq!(slices[1].1, 2);
        assert_eq!(slices[2].1, 1);
    }

    #[test]
    fn test_flush_window_dedups_pages_and_retains_overlap() {
        let mut window = VecDeque::from([
            ChunkBlock {
                header_context: "[Context: Intro]".into(),
                text: "alpha".into(),
                token_count: 10,
                page: Some(1),
            },
            ChunkBlock {
                header_context: "[Context: Intro]".into(),
                text: "beta".into(),
                token_count: 10,
                page: Some(1),
            },
            ChunkBlock {
                header_context: "[Context: Details]".into(),
                text: "gamma".into(),
                token_count: 10,
                page: Some(2),
            },
        ]);
        let mut window_tokens = 30;
        let mut chunks = Vec::new();

        flush_window(
            &mut window,
            &mut window_tokens,
            &mut chunks,
            Arc::from("doc://1"),
            10,
            Arc::from("hash1"),
            Arc::new(DocumentMetadata::default()),
        );

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].token_count, 30);
        assert_eq!(chunks[0].pages, vec![1, 2]);
        // `[Context: Intro]` emitted only once despite two blocks sharing it
        assert_eq!(chunks[0].text.matches("[Context: Intro]").count(), 1);
        assert_eq!(chunks[0].text.matches("[Context: Details]").count(), 1);
        // Only the last block (10 tokens <= overlap 10) remains
        assert_eq!(window_tokens, 10);
        assert_eq!(window.len(), 1);
        assert_eq!(window[0].text, "gamma");
    }

    #[tokio::test]
    async fn test_chunk_flushes_on_major_headers_and_skips_empty() {
        let strategy = make_strategy(128, 16);
        let doc = Document {
            uri: Arc::from("file:///guide.md"),
            hash: Arc::from("abc"),
            metadata: Arc::new(DocumentMetadata::default()),
            elements: vec![
                el(ElementType::Title, "Intro", None),
                el(ElementType::Paragraph, "   ", Some(1)),
                el(ElementType::Paragraph, "alpha beta", Some(1)),
                el(ElementType::Header(2), "Details", None),
                el(ElementType::Paragraph, "gamma delta", Some(2)),
            ],
        };

        let chunks = strategy.chunk(&doc).await.unwrap();
        assert_eq!(chunks.len(), 2);

        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[0].pages, vec![1]);
        assert!(chunks[0].text.contains("[Context: Intro]"));
        assert!(chunks[0].text.contains("alpha beta"));

        assert_eq!(chunks[1].chunk_index, 1);
        assert_eq!(chunks[1].pages, vec![2]);
        assert!(chunks[1].text.contains("[Context: Intro - Details]"));
        assert!(chunks[1].text.contains("gamma delta"));
        // H2 boundary flushes with 0 overlap, so previous body is not repeated
        assert!(!chunks[1].text.contains("alpha beta"));
    }

    #[tokio::test]
    async fn test_chunk_splits_oversized_element_without_dropping_tokens() {
        // effective_max enforces a floor of 64 tokens
        let strategy = make_strategy(64, 0);
        let long_text = std::iter::repeat("alpha")
            .take(150)
            .collect::<Vec<_>>()
            .join(" ");
        let doc = Document {
            uri: Arc::from("file:///long.txt"),
            hash: Arc::from("xyz"),
            metadata: Arc::new(DocumentMetadata::default()),
            elements: vec![el(ElementType::Paragraph, &long_text, Some(3))],
        };

        let chunks = strategy.chunk(&doc).await.unwrap();
        assert_eq!(chunks.len(), 3); // 64 + 64 + 22 = 150
        let total_tokens: usize = chunks.iter().map(|c| c.token_count).sum();
        assert_eq!(total_tokens, 150);
        assert_eq!(chunks[0].chunk_index, 0);
        assert_eq!(chunks[1].chunk_index, 1);
        assert_eq!(chunks[2].chunk_index, 2);
        assert!(chunks.iter().all(|c| c.pages == vec![3]));
    }
}