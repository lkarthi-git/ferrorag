use ferro_rag::{store::{self, VectorStore}};
use tokio;
use ferro_rag::source::FileSource;
use ferro_rag::document::pdf::PdfInspectorStrategy;
use ferro_rag::document::DocumentParserNode;
use ferro_rag::chunk::ChunkerNode;
use ferro_rag::embedding::chunk::ChunkEmbeddingNode;
use ferro_rag::embedding_backend::ort::OrtEmbedder;
use ferro_rag::embedding_backend::AdvancedEmbeddingBackend;
use ferro_rag::chunk::structural::StructuralChunkerStrategy;
use ferro_core::pipeline::Pipeline;
use ferro_core::node::ChunkNode;
use evals::config::EvalConfig;
use evals::telemetry::init_telemetry_with_port;
use ferro_rag::store::dedup::DeduplicatorNode;
use std::sync::{Arc};



#[tokio::main]
async fn main() -> Result<(), ferro_rag::BoxError> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let cfg = EvalConfig::load(EvalConfig::parse_cli_config_path(&args).as_deref())?;
    EvalConfig::strip_cli_config_flag(&mut args);
    init_telemetry_with_port(cfg.metrics_port);

    if args.is_empty() {
        eprintln!("Please provide a file");
        eprintln!("Usage: cargo run -p evals --bin injest [--config <path>] \"<your file/directory path>\"");
        std::process::exit(1);
    }
    let file_path: String = args[0].clone();
    let file = FileSource::new(file_path).await?;
    let parser = DocumentParserNode::new().with_strategy("application/pdf", PdfInspectorStrategy::new());
    let chunker = ChunkerNode::new(StructuralChunkerStrategy::new(
        &cfg.embedder_model,
        cfg.chunk_max_tokens,
        cfg.chunk_overlap_tokens,
    ));
    let chunk_node: ChunkNode<ferro_rag::chunk::Chunk> = ChunkNode::new(2);
    let local_embedder = Arc::new(OrtEmbedder::jina_v2_base_en()?);
    let embedder = ChunkEmbeddingNode::new(local_embedder.clone());
    let store = Arc::new(
        store::lancedb::LanceDbStore::new(&cfg.db_path, local_embedder.vector_dimension() as i32).await?,
    );
    let deduplicator_node = DeduplicatorNode::new(store.clone(), &cfg.table_name, parser);
    let vector_storage = store::vector_store_node::VectorStorageNode::new(store.clone(), &cfg.table_name);
    let batch_node = ChunkNode::new(500);

    let pipeline: Pipeline<ferro_rag::chunk::EmbeddedChunk> = Pipeline::from_source(file, ferro_core::dlq::NoOpDLQ, 16)
        .pipe(deduplicator_node, 16)
        .pipe(chunker, 16)
        .pipe(chunk_node, 16)
        .pipe(embedder, 16)
        .pipe(batch_node, 16)
        .pipe(vector_storage, 16);

    pipeline.execute().await;
    tracing::info!("Evaluating vector index threshold...");
    if let Err(e) = store.ensure_indexes(&cfg.table_name).await {
        tracing::error!("Failed to create/update IVF-PQ index: {}", e);
    }
    tracing::info!("Optimizing table...");
    if let Err(e) = store.optimize(&cfg.table_name).await {
        tracing::error!("Failed to optimize table: {}", e);
    }
    tracing::info!("Pipeline finished. Metrics server remains open on port {}.", cfg.metrics_port);
    tracing::info!("Press Ctrl+C to exit...");
    tokio::signal::ctrl_c().await?;
    tracing::info!("Shutting down.");
    Ok(())
}