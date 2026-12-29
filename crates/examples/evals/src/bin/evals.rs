use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use ferro_rag::embedding_backend::AdvancedEmbeddingBackend;
use ferro_rag::embedding_backend::ort::OrtEmbedder;
use ferro_rag::{
    embedding::query::QueryEmbeddingNode,
    search::rerank::SearchAndRerankNode,
    search::{SearchMode, vector::VectorSearchNode},
    reranker_backend::ort::OrtReranker,
    source::memory_source::MemorySource,
    store::{self, SearchResult},
};

use ferro_core::{dlq::NoOpDLQ, pipeline::Pipeline};
use evals::config::EvalConfig;
use evals::telemetry::init_telemetry_with_port;

use evals::rag_evals::{
    BeirDatasetLoader, CsvReporter, DatasetLoader, Evaluator, ResultReporter,
    StandardDocumentEvaluator,
};

fn parse_eval_k(args: &[String], default_k: usize) -> usize {
    if let Some(pos) = args.iter().position(|a| a == "--k") {
        if let Some(val) = args.get(pos + 1) {
            match val.parse::<usize>() {
                Ok(k) if k > 0 => return k,
                _ => {
                    tracing::warn!("Invalid --k value '{}', defaulting to {}", val, default_k);
                }
            }
        }
    }
    default_k
}

#[tokio::main]
async fn main() -> Result<(), ferro_rag::BoxError> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = EvalConfig::load(EvalConfig::parse_cli_config_path(&args).as_deref())?;
    init_telemetry_with_port(cfg.metrics_port);
    let eval_k = parse_eval_k(&args, cfg.eval_k);

    // 1. Load Data via Trait
    tracing::info!("Loading BEIR dataset...");
    let dataset = BeirDatasetLoader::new(&cfg.qrels_path, &cfg.queries_path);
    let (queries, ground_truth, arc_query_text_map) = dataset.load()?;
    tracing::info!(
        "Loaded {} ground truth targets and filtered test queries.",
        ground_truth.len()
    );

    // 2. Initialize Pipeline Architecture
    let local_embedder = Arc::new(OrtEmbedder::jina_v2_base_en()?);
    let store = Arc::new(
        store::lancedb::LanceDbStore::new(&cfg.eval_db_path, local_embedder.vector_dimension() as i32)
            .await?,
    );

    // 3. Initialize Evaluator Components
    let evaluator = StandardDocumentEvaluator::new(eval_k);
    let bge_reranker_model = Arc::new(OrtReranker::bge_reranker_v2_m3()?);

    for rrf_k in &cfg.rrf_k_values {
        let rrf_k = *rrf_k;
        let eval_source = MemorySource::new(queries.clone(), Duration::ZERO);
        let query_node = QueryEmbeddingNode::new(local_embedder.clone());

        let search_node =
            VectorSearchNode::new(store.clone(), &cfg.eval_table_name, SearchMode::Hybrid { rrf_k });

        let search_and_rerank_node = SearchAndRerankNode::new(
            search_node,
            bge_reranker_model.clone(),
            arc_query_text_map.clone(),
            eval_k,
        )?;

        // let parent_search_node = VectorAndParentSearchNode::new(
        //     BaseSearchNode::Vector(search_node),
        //     store.clone(),
        //     "eval_chunks",
        //     2,
        // );

        // let parent_search_node = VectorAndParentSearchNode::new(
        //     BaseSearchNode::SearchAndRerank(search_and_rerank_node),
        //     store.clone(),
        //     "eval_chunks",
        //     2
        // );
        let eval_pipeline = Pipeline::from_source(eval_source, NoOpDLQ, 16)
            .pipe(query_node, 16)
            .pipe(search_and_rerank_node, 16);

        let mut grouped_results: HashMap<String, Vec<SearchResult>> = HashMap::new();
        tracing::info!("Executing evaluation pipeline for RRF_K={}...", rrf_k);

        // Run Pipeline
        let _eval_summary = eval_pipeline
            .for_each(|result: SearchResult| {
                let q_id = result.query_metadata.query_id.clone();
                grouped_results.entry(q_id).or_default().push(result);
            })
            .await;

        // Initialize Reporter
        let mut reporter = CsvReporter::new(&format!("evaluation_results_k{}.csv", rrf_k))?;

        let mut total_evaluated = 0;
        let mut hits_at_k = 0;
        let mut mrr_sum = 0.0;
        let mut ndcg_sum = 0.0;

        // Evaluate and Report via Traits
        for (q_id, results) in grouped_results {
            if let Some(expected_docs) = ground_truth.get(&q_id) {
                total_evaluated += 1;

                let metrics = evaluator.evaluate_query(&results, expected_docs);

                if metrics.hit_at_k {
                    hits_at_k += 1;
                }
                mrr_sum += metrics.reciprocal_rank;
                ndcg_sum += metrics.ndcg;

                let query_text = arc_query_text_map
                    .get(&q_id)
                    .map(|s| s.as_str())
                    .unwrap_or("Unknown");
                reporter.report(&q_id, query_text, &metrics)?;
            }
        }

        reporter.flush()?;

        let (hit_rate, mrr, ndcg) = if total_evaluated > 0 {
            (
                (hits_at_k as f64 / total_evaluated as f64) * 100.0,
                mrr_sum / total_evaluated as f64,
                ndcg_sum / total_evaluated as f64,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        println!(
            "RRF k={:<5} | Hit Rate @ {}: {:.2}% | MRR: {:.4} | NDCG @ {}: {:.4}",
            rrf_k, evaluator.k, hit_rate, mrr, evaluator.k, ndcg
        );
    }

    Ok(())
}
