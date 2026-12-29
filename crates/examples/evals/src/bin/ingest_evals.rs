use ferro_core::{dlq::NoOpDLQ, node::ChunkNode, pipeline::Pipeline};
use ferro_rag::{
    chunk::{ChunkerNode, structural::StructuralChunkerStrategy},
    document::{DocumentParserNode, json::JsonlParserStrategy},
    embedding::late_chunk::LateChunkingNode,
    embedding_backend::{AdvancedEmbeddingBackend, ort::OrtEmbedder},
    extraction::GraphExtractionNode,
    source::FileSource,
    store::{self, VectorStore, dedup::DeduplicatorNode, vector_store_node::VectorStorageNode},
};
use evals::config::EvalConfig;
use evals::telemetry::init_telemetry_with_port;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), ferro_rag::BoxError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = EvalConfig::load(EvalConfig::parse_cli_config_path(&args).as_deref())?;
    init_telemetry_with_port(cfg.metrics_port);

    let file = FileSource::new(&cfg.corpus_path).await?;

    // Parse JSON lines mapping "title" and "text" to your Document schema
    let parser =
        DocumentParserNode::new().with_strategy("application/x-ndjson", JsonlParserStrategy);
    let chunker = ChunkerNode::new(StructuralChunkerStrategy::new(
        &cfg.embedder_model,
        8000,
        256,
    ));
    let local_embedder = Arc::new(OrtEmbedder::jina_v2_base_en()?);
    let store = Arc::new(
        store::lancedb::LanceDbStore::new(&cfg.eval_db_path, local_embedder.vector_dimension() as i32)
            .await?,
    );

    // Reset table for clean eval runs
    let _ = store.drop_table(&cfg.eval_table_name).await;

    let extraction_labels: Vec<&str> = vec![
        "company",
        "organization",
        "person",
        "product",
        "location",
        "metric",   // Important for financial data (e.g., "gross margin", "revenue")
        "currency", // (e.g., "USD", "EUR")
    ];

    let _entity_extractor = GraphExtractionNode::new(extraction_labels, Vec::new())?;
    let deduplicator_node = DeduplicatorNode::new(store.clone(), &cfg.eval_table_name, parser);
    let batch_node = ChunkNode::new(4);
    let embedder = LateChunkingNode::new(
        local_embedder.clone(),
        &cfg.embedder_model,
        local_embedder.vector_dimension(),
        50,
    );
    // let batch_node_2 = ChunkNode::new(16);
    let batch_node_3 = ChunkNode::new(500);
    let vector_storage = VectorStorageNode::new(store.clone(), &cfg.eval_table_name);

    let pipeline = Pipeline::from_source(file, NoOpDLQ, 16)
        .pipe(deduplicator_node, 16)
        .pipe(chunker, 16)
        .pipe(batch_node, 16)
        // .pipe(entity_extractor, 16)
        // .pipe(batch_node_2, 16)
        .pipe(embedder, 16)
        .pipe(batch_node_3, 16)
        .pipe(vector_storage, 16);

    tracing::info!("Starting BEIR Ingestion Pipeline...");
    let summary = pipeline.execute().await;
    tracing::info!(
        "Ingestion complete. Processed items: {}",
        summary.successful_items
    );

    tracing::info!("Building LanceDB Indexes...");
    if let Err(e) = store.ensure_indexes(&cfg.eval_table_name).await {
        tracing::error!("Failed to create IVF-PQ index: {}", e);
    }
    tracing::info!("Ready for evaluation.");

    Ok(())
}
