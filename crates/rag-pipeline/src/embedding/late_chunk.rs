//! Late chunking embedding node.
//!
//! Runs a single long-context forward pass over each parent chunk to obtain
//! contextualized token embeddings, then mean-pools overlapping sub-chunk spans
//! so every child chunk retains cross-chunk semantic context.

use ferro_core::node::Node;
use std::future::Future;
use std::sync::Arc;
use tokenizers::Tokenizer;

// Adjust imports based on your actual workspace
use crate::chunk::{Chunk, EmbeddedChunk};
use crate::embedding_backend::AdvancedEmbeddingBackend;

/// Thread-safe boxed error type used by [`LateChunkingNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Pipeline [`Node`] that implements late chunking over a batch of parent [`Chunk`]s.
///
/// Child chunk indices are derived deterministically as
/// `(parent.chunk_index * 10_000) + sub_chunk_index`.
pub struct LateChunkingNode {
    backend: Arc<dyn AdvancedEmbeddingBackend>,
    tokenizer: Arc<Tokenizer>,
    target_chunk_size: usize,
    overlap_tokens: usize,
}

impl LateChunkingNode {
    /// Creates a new `LateChunkingNode` using the tokenizer associated with `hf_model_name`.
    ///
    /// # Panics
    /// Panics if the pretrained tokenizer cannot be loaded.
    pub fn new(
        backend: Arc<dyn AdvancedEmbeddingBackend>,
        hf_model_name: &str,
        target_chunk_size: usize,
        overlap_tokens: usize,
    ) -> Self {
        let tokenizer = Tokenizer::from_pretrained(hf_model_name, None)
            .expect("Failed to load tokenizer for LateChunkingNode");
        Self {
            backend,
            tokenizer: Arc::new(tokenizer),
            target_chunk_size,
            overlap_tokens,
        }
    }
}

impl Node for LateChunkingNode {
    type Input = Vec<Chunk>;
    type Output = Vec<EmbeddedChunk>;
    type Error = BoxError;

    fn execute(
        &self,
        input: &Self::Input,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        let backend = self.backend.clone();
        let tokenizer = self.tokenizer.clone();
        let parent_chunks = input.clone();

        let chunk_size = self.target_chunk_size;
        let overlap = self.overlap_tokens;

        async move {
            let max_seq_len = 8192; // Must match the backend's truncation limit

            // Calculate prefix tokens without special tokens, then add 1 for the [CLS] token
            let prefix_token_count = 1;

            // PHASE 1: Batch Preparation (CPU)
            let tokenizer_clone = tokenizer.clone();
            let (all_formatted_inputs, batch_metadata) = tokio::task::spawn_blocking(move || {
                let mut formatted_inputs = Vec::with_capacity(parent_chunks.len());
                let mut batch_meta = Vec::with_capacity(parent_chunks.len());

                for parent_chunk in parent_chunks {
                    let text = parent_chunk.text.to_string();
                    if text.is_empty() {
                        continue; // Prevent 0-length tensors on the GPU
                    }
                    formatted_inputs.push(text.clone());

                    // Tokenize EXACTLY as the backend will (with special tokens)
                    let encoding = tokenizer_clone
                        .encode(text, true)
                        .map_err(|e| e.to_string())?;
                    let all_ids = encoding.get_ids();

                    let mut total_len = all_ids.len();

                    // 1. Enforce truncation to match the backend
                    if total_len > max_seq_len {
                        total_len = max_seq_len;
                    }

                    // 2. Drop the [SEP] token at the end (if it wasn't truncated away)
                    let doc_end_idx = if total_len < max_seq_len {
                        total_len - 1
                    } else {
                        total_len
                    };

                    // 3. Calculate how many tokens actually belong to the document
                    let doc_token_count = doc_end_idx.saturating_sub(prefix_token_count);

                    let mut spans = Vec::new();
                    let mut sub_chunks = Vec::new();
                    let mut start = 0;
                    let mut sub_chunk_index = 0;

                    while start < doc_token_count {
                        let end = std::cmp::min(start + chunk_size, doc_token_count);

                        // Calculate absolute indices in the GPU tensor
                        let absolute_start = prefix_token_count + start;
                        let absolute_end = prefix_token_count + end;

                        spans.push((absolute_start, absolute_end));

                        // Decode text exactly from the token bounds
                        let chunk_token_ids = &all_ids[absolute_start..absolute_end];
                        let chunk_text = tokenizer_clone
                            .decode(chunk_token_ids, true)
                            .map_err(|e| e.to_string())?;

                        sub_chunks.push(Chunk {
                            document_uri: parent_chunk.document_uri.clone(),
                            document_hash: parent_chunk.document_hash.clone(),
                            chunk_index: (parent_chunk.chunk_index * 10_000)
                                + sub_chunk_index as u32,
                            text: Arc::from(chunk_text),
                            token_count: end - start,
                            pages: parent_chunk.pages.clone(),
                            metadata: parent_chunk.metadata.clone(),
                            entities: parent_chunk.entities.clone(),
                            triplets: parent_chunk.triplets.clone(),
                            chunk_attributes: parent_chunk.chunk_attributes.clone(),
                        });

                        sub_chunk_index += 1;
                        if end == doc_token_count {
                            break;
                        }
                        start += chunk_size - overlap;
                    }
                    batch_meta.push((spans, sub_chunks));
                }
                Ok::<_, BoxError>((formatted_inputs, batch_meta))
            })
            .await??;

            // PHASE 2: Batch Inference (GPU)
            let batch_token_embeddings =
                backend.embed_document_tokens(all_formatted_inputs).await?;

            // PHASE 3: Batch Pooling (CPU)
            let mut all_embedded_chunks = Vec::new();

            let embedded_results = tokio::task::spawn_blocking(move || {
                let mut final_chunks = Vec::new();

                for (token_embeddings, (spans, sub_chunks)) in
                    batch_token_embeddings.into_iter().zip(batch_metadata)
                {
                    let span_vectors = token_embeddings.pool_spans(&spans)?;

                    for (sub_chunk, vector) in sub_chunks.into_iter().zip(span_vectors) {
                        final_chunks.push(EmbeddedChunk {
                            chunk: sub_chunk,
                            vector,
                        });
                    }
                }
                Ok::<_, BoxError>(final_chunks)
            })
            .await??;

            all_embedded_chunks.extend(embedded_results);

            Ok(all_embedded_chunks)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::token::TokenEmbeddings;
    use async_trait::async_trait;
    use tokenizers::decoders::wordpiece::WordPiece;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::processors::template::TemplateProcessing;

    struct MockLateEmbedder {
        fail: bool,
    }

    #[async_trait]
    impl AdvancedEmbeddingBackend for MockLateEmbedder {
        async fn embed_query(&self, _text: &str) -> Result<Vec<f32>, BoxError> {
            Ok(vec![1.0, 0.0])
        }

        async fn embed_documents(&self, _texts: Vec<String>) -> Result<Vec<Vec<f32>>, BoxError> {
            Ok(vec![])
        }

        async fn embed_document_tokens(
            &self,
            documents: Vec<String>,
        ) -> Result<Vec<TokenEmbeddings>, BoxError> {
            if self.fail {
                return Err("gpu oom".into());
            }
            // Return distinct deterministic vectors per token position
            Ok(documents
                .iter()
                .map(|_| TokenEmbeddings {
                    seq_len: 16,
                    hidden_dim: 2,
                    data: (0..16).flat_map(|i| [i as f32 + 1.0, 1.0]).collect(),
                })
                .collect())
        }

        fn vector_dimension(&self) -> usize {
            2
        }

        fn max_batch_size(&self) -> usize {
            8
        }
    }

    fn test_tokenizer() -> Arc<Tokenizer> {
        let vocab = [
            ("[UNK]", 0),
            ("[CLS]", 1),
            ("[SEP]", 2),
            ("t1", 3),
            ("t2", 4),
            ("t3", 5),
            ("t4", 6),
            ("t5", 7),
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
        tokenizer.with_post_processor(Some(
            TemplateProcessing::builder()
                .try_single("[CLS] $A [SEP]")
                .unwrap()
                .special_tokens(vec![("[CLS]", 1), ("[SEP]", 2)])
                .build()
                .unwrap(),
        ));
        Arc::new(tokenizer)
    }

    fn make_node(target_chunk_size: usize, overlap_tokens: usize, fail: bool) -> LateChunkingNode {
        LateChunkingNode {
            backend: Arc::new(MockLateEmbedder { fail }),
            tokenizer: test_tokenizer(),
            target_chunk_size,
            overlap_tokens,
        }
    }

    #[tokio::test]
    async fn test_splits_into_overlapping_subchunks_with_derived_indices() {
        let node = make_node(3, 1, false);
        let parent = Chunk {
            document_uri: Arc::from("file:///doc.md"),
            document_hash: Arc::from("hash-1"),
            chunk_index: 2,
            text: Arc::from("t1 t2 t3 t4 t5"),
            pages: vec![4],
            ..Default::default()
        };

        let result = node.execute(&vec![parent]).await.unwrap();
        // 5 tokens with size=3, overlap=1 => spans [0..3], [2..5]
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].chunk.chunk_index, 20_000);
        assert_eq!(result[0].chunk.token_count, 3);
        assert_eq!(result[0].chunk.pages, vec![4]);
        assert_eq!(&*result[0].chunk.document_uri, "file:///doc.md");

        assert_eq!(result[1].chunk.chunk_index, 20_001);
        assert_eq!(result[1].chunk.token_count, 3);
        assert_eq!(result[1].vector.len(), 2);
        assert!(result[1].vector.iter().all(|v| v.is_finite()));
    }

    #[tokio::test]
    async fn test_skips_empty_parent_chunks() {
        let node = make_node(3, 1, false);
        let empty = Chunk {
            text: Arc::from(""),
            ..Default::default()
        };
        let non_empty = Chunk {
            chunk_index: 0,
            text: Arc::from("t1 t2"),
            ..Default::default()
        };

        let result = node.execute(&vec![empty, non_empty]).await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].chunk.chunk_index, 0);
        assert_eq!(result[0].chunk.token_count, 2);
    }

    #[tokio::test]
    async fn test_propagates_backend_error() {
        let node = make_node(3, 1, true);
        let parent = Chunk {
            text: Arc::from("t1 t2 t3"),
            ..Default::default()
        };
        let err = node.execute(&vec![parent]).await.unwrap_err();
        assert!(err.to_string().contains("gpu oom"));
    }
}
