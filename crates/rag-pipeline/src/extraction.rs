//! Named-entity recognition and classification node backed by GLiNER 2.5.
//!
//! Spawns a dedicated worker thread owning the non-`Send` GLiNER engine and
//! communicates with async pipeline callers over a bounded `mpsc` queue with
//! per-batch `oneshot` reply channels.

use ferro_core::node::Node;
use std::future::Future;
use std::thread;
use tokio::sync::{mpsc, oneshot};
use crate::chunk::{Chunk, ExtractedEntity};

use gliner25_rs::{BoundaryConfig, BoundaryEngine, SchemaTask, Spanned, hub};

/// Thread-safe boxed error type returned by [`GraphExtractionNode`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Internal message carrying a batch of chunks and the responder channel.
struct ExtractionTask {
    chunks: Vec<Chunk>,
    responder: oneshot::Sender<Result<Vec<Chunk>, String>>, 
}

/// Pipeline [`Node`] that enriches [`Chunk`]s with extracted entities (score > 0.65)
/// and classification attributes via a dedicated GLiNER worker thread.
pub struct GraphExtractionNode {
    sender: mpsc::Sender<ExtractionTask>,
}

impl GraphExtractionNode {
    /// Spawns the GLiNER worker thread configured with the requested `entity_types`
    /// and `classification_schemas` (`(feature_name, labels)` pairs).
    pub fn new(
        entity_types: Vec<&str>, 
        classification_schemas: Vec<(&str, Vec<&str>)>
    ) -> Result<Self, BoxError> {
        
        let (sender, mut receiver) = mpsc::channel::<ExtractionTask>(32);
        
        let mut tasks = vec![SchemaTask::Entities(
            entity_types.into_iter().map(|s| s.into()).collect()
        )];

        for (feature_name, labels) in classification_schemas {
            tasks.push(SchemaTask::classification(
                feature_name,
                labels.into_iter().map(|s| s.into()).collect()
            ));
        }

        thread::spawn(move || {
            let config = BoundaryConfig::from_hub(hub::GLINER25_MULTI_V1);
            let mut engine = match BoundaryEngine::new(config) {
                Ok(e) => e,
                Err(err) => {
                    tracing::error!("Failed to initialize GLiNER engine: {}", err);
                    return;
                }
            };

        while let Some(task) = receiver.blocking_recv() {
                // 1. Destructure the task to take ownership of its fields
                let ExtractionTask { chunks, responder } = task;
                
                let mut enriched_chunks = Vec::with_capacity(chunks.len());
                let mut error_msg = None;

                // 2. Process the chunks without touching the responder
                for mut chunk in chunks {
                    match engine.extract_long(&chunk.text, &tasks) {
                        Ok(out) => {
                            for (id, m) in out.mentions.into_iter().enumerate() {
                                if m.score > 0.65 {
                                    chunk.entities.push(ExtractedEntity {
                                        local_id: id,
                                        text: m.text.to_string(),
                                        label: m.field.to_string(),
                                        token_start: m.start(), 
                                        token_end: m.end(),     
                                        canonical_id: None,
                                    });
                                }
                            }

                            for c in out.classifications {
                                chunk.chunk_attributes.insert(c.task, c.label);
                            }

                            enriched_chunks.push(chunk);
                        }
                        Err(e) => {
                            // Capture the error and halt the batch
                            error_msg = Some(e.to_string());
                            break; 
                        }
                    }
                }

                // 3. Evaluate the result and send exactly once
                let response = match error_msg {
                    Some(err) => Err(err),
                    None => Ok(enriched_chunks),
                };

                let _ = responder.send(response);
            }
        });

        Ok(Self { sender })
    }
}

impl Node for GraphExtractionNode {
    type Input = Vec<Chunk>;
    type Output = Vec<Chunk>;
    type Error = BoxError;

    fn execute(&self, input: &Self::Input) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send {
        let chunks = input.clone();
        let sender = self.sender.clone();

        async move {
            let (resp_tx, resp_rx) = oneshot::channel();

            let task = ExtractionTask {
                chunks,
                responder: resp_tx,
            };

            sender.send(task).await.map_err(|_| "Failed to send batch to ONNX thread")?;

            match resp_rx.await {
                Ok(Ok(enriched_chunks)) => Ok(enriched_chunks),
                Ok(Err(e)) => Err(e.into()),
                Err(e) => Err(e.into()),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn sample_chunk(text: &str) -> Chunk {
        Chunk {
            text: Arc::from(text),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn test_execute_roundtrips_enriched_chunks_through_channel() {
        let (tx, mut rx) = mpsc::channel::<ExtractionTask>(4);
        tokio::spawn(async move {
            if let Some(task) = rx.recv().await {
                let mut chunks = task.chunks;
                chunks[0].chunk_attributes.insert("domain".into(), "tech".into());
                let _ = task.responder.send(Ok(chunks));
            }
        });

        let node = GraphExtractionNode { sender: tx };
        let out = node.execute(&vec![sample_chunk("Rust pipeline")]).await.unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].chunk_attributes.get("domain").map(String::as_str), Some("tech"));
    }

    #[tokio::test]
    async fn test_execute_surfaces_worker_error() {
        let (tx, mut rx) = mpsc::channel::<ExtractionTask>(4);
        tokio::spawn(async move {
            if let Some(task) = rx.recv().await {
                let _ = task.responder.send(Err("inference error".into()));
            }
        });

        let node = GraphExtractionNode { sender: tx };
        let err = node.execute(&vec![sample_chunk("text")]).await.unwrap_err();
        assert!(err.to_string().contains("inference error"));
    }

    #[tokio::test]
    async fn test_execute_errors_when_worker_channel_closed() {
        let (tx, rx) = mpsc::channel::<ExtractionTask>(1);
        drop(rx);

        let node = GraphExtractionNode { sender: tx };
        let err = node.execute(&vec![sample_chunk("text")]).await.unwrap_err();
        assert!(err.to_string().contains("Failed to send batch"));
    }
}