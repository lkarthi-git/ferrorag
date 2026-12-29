//! Dataset loading, composable retrieval evaluation metrics, and CSV reporting.
//!
//! Metrics are modeled via the [`EvalMetric`] trait so callers can run, swap, or
//! configure individual metrics such as [`HitAtK`], [`Mrr`], and [`NdcgAtK`].

use csv::Writer;
use serde::Serialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::sync::Arc;

use ferro_rag::search::{Query, QueryMetadata};
use ferro_rag::store::SearchResult;

/// Thread-safe boxed error type used across evaluation utilities.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

// ==========================================
// 1. DATASET LOADER
// ==========================================

/// Loads evaluation queries, ground-truth relevance judgments, and a lookup map
/// from `query_id` to raw query text.
pub trait DatasetLoader {
    /// Reads the dataset and returns `(queries, ground_truth, query_text_map)`.
    fn load(
        &self,
    ) -> Result<
        (
            Vec<Query>,
            HashMap<String, Vec<String>>,
            Arc<HashMap<String, String>>,
        ),
        BoxError,
    >;
}

/// [`DatasetLoader`] for BEIR-formatted datasets (`qrels/*.tsv` + `queries.jsonl`).
pub struct BeirDatasetLoader {
    qrels_path: String,
    queries_path: String,
}

impl BeirDatasetLoader {
    /// Creates a new `BeirDatasetLoader` pointing at the given qrels TSV and queries JSONL files.
    pub fn new(qrels_path: impl Into<String>, queries_path: impl Into<String>) -> Self {
        Self {
            qrels_path: qrels_path.into(),
            queries_path: queries_path.into(),
        }
    }
}

impl DatasetLoader for BeirDatasetLoader {
    fn load(
        &self,
    ) -> Result<
        (
            Vec<Query>,
            HashMap<String, Vec<String>>,
            Arc<HashMap<String, String>>,
        ),
        BoxError,
    > {
        // 1. Load Ground Truth (qrels)
        let mut ground_truth: HashMap<String, Vec<String>> = HashMap::new();
        let qrels_file = File::open(&self.qrels_path)?;
        for line in BufReader::new(qrels_file).lines().skip(1).flatten() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 3 {
                let score: i32 = parts[2].parse().unwrap_or(0);
                if score > 0 {
                    ground_truth
                        .entry(parts[0].to_string())
                        .or_default()
                        .push(parts[1].to_string());
                }
            }
        }

        // 2. Load Queries
        let mut all_queries = Vec::new();
        let queries_file = File::open(&self.queries_path)?;
        for line in BufReader::new(queries_file).lines().flatten() {
            if let Ok(parsed) = serde_json::from_str::<Value>(&line) {
                if let (Some(q_id), Some(text)) = (parsed["_id"].as_str(), parsed["text"].as_str())
                {
                    all_queries.push(Query {
                        text: text.to_string(),
                        limit: 32,
                        metadata: Arc::new(QueryMetadata {
                            query_id: q_id.to_string(),
                            trace_id: format!("eval-{}", q_id),
                            filter: Option::None,
                            custom: HashMap::new(),
                        }),
                    });
                }
            }
        }

        // 3. Filter and Map
        let queries: Vec<Query> = all_queries
            .into_iter()
            .filter(|q| ground_truth.contains_key(&q.metadata.query_id))
            .collect();

        let query_text_map: HashMap<String, String> = queries
            .iter()
            .map(|q| (q.metadata.query_id.clone(), q.text.clone()))
            .collect();

        Ok((queries, ground_truth, Arc::new(query_text_map)))
    }
}

// ==========================================
// 2. EVALUATION METRICS TRAIT
// ==========================================

/// Returns the 1-based rank of the first result matching any expected document ID,
/// or `None` if no match exists.
fn first_match_rank(doc_results: &[&SearchResult], expected_docs: &[String]) -> Option<usize> {
    doc_results
        .iter()
        .position(|result| {
            expected_docs
                .iter()
                .any(|exp| result.document_uri.contains(exp))
        })
        .map(|idx| idx + 1)
}

/// Evaluates a single retrieval metric over deduplicated document-level results.
pub trait EvalMetric: Send + Sync {
    /// Human-readable metric identifier (e.g., `"hit@10"`, `"mrr"`, `"ndcg@10"`).
    fn name(&self) -> String;

    /// Computes the metric score for a single query against its expected document IDs.
    fn compute(&self, doc_results: &[&SearchResult], expected_docs: &[String]) -> f64;
}

/// Binary Hit Rate at rank `k` (`Hit@k`).
///
/// Returns `1.0` if at least one expected document appears in the top `k`
/// deduplicated results, and `0.0` otherwise.
#[derive(Debug, Clone, Copy)]
pub struct HitAtK {
    /// Cutoff rank `k`.
    pub k: usize,
}

impl HitAtK {
    /// Creates a new `HitAtK` metric with the specified cutoff `k`.
    pub fn new(k: usize) -> Self {
        Self { k }
    }

    /// Returns the configured cutoff rank `k`.
    pub fn k(&self) -> usize {
        self.k
    }
}

impl Default for HitAtK {
    fn default() -> Self {
        Self::new(10)
    }
}

impl EvalMetric for HitAtK {
    fn name(&self) -> String {
        format!("hit@{}", self.k)
    }

    fn compute(&self, doc_results: &[&SearchResult], expected_docs: &[String]) -> f64 {
        match first_match_rank(doc_results, expected_docs) {
            Some(rank) if rank <= self.k => 1.0,
            _ => 0.0,
        }
    }
}

/// Reciprocal Rank metric used to compute Mean Reciprocal Rank (MRR).
///
/// Returns `1.0 / rank` for the first matching expected document, or `0.0` if none matches.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mrr;

impl Mrr {
    /// Creates a new `Mrr` metric.
    pub fn new() -> Self {
        Self
    }
}

impl EvalMetric for Mrr {
    fn name(&self) -> String {
        "mrr".to_string()
    }

    fn compute(&self, doc_results: &[&SearchResult], expected_docs: &[String]) -> f64 {
        match first_match_rank(doc_results, expected_docs) {
            Some(rank) => 1.0 / (rank as f64),
            None => 0.0,
        }
    }
}

/// Normalized Discounted Cumulative Gain at rank `k` (`NDCG@k`) with binary relevance.
#[derive(Debug, Clone, Copy)]
pub struct NdcgAtK {
    /// Cutoff rank `k`.
    pub k: usize,
}

impl NdcgAtK {
    /// Creates a new `NdcgAtK` metric with the specified cutoff `k`.
    pub fn new(k: usize) -> Self {
        Self { k }
    }

    /// Returns the configured cutoff rank `k`.
    pub fn k(&self) -> usize {
        self.k
    }
}

impl Default for NdcgAtK {
    fn default() -> Self {
        Self::new(10)
    }
}

impl EvalMetric for NdcgAtK {
    fn name(&self) -> String {
        format!("ndcg@{}", self.k)
    }

    fn compute(&self, doc_results: &[&SearchResult], expected_docs: &[String]) -> f64 {
        let mut dcg = 0.0;
        for (i, result) in doc_results.iter().take(self.k).enumerate() {
            if expected_docs
                .iter()
                .any(|exp| result.document_uri.contains(exp))
            {
                let rank = i + 1;
                dcg += 1.0 / ((rank + 1) as f64).log2();
            }
        }

        let mut idcg = 0.0;
        let num_ideal_hits = expected_docs.len().min(self.k);
        for i in 0..num_ideal_hits {
            let rank = i + 1;
            idcg += 1.0 / ((rank + 1) as f64).log2();
        }

        if idcg == 0.0 { 0.0 } else { dcg / idcg }
    }
}

// ==========================================
// 3. EVALUATOR
// ==========================================

/// Aggregated per-query metrics returned by an [`Evaluator`].
#[derive(Debug, Clone, PartialEq)]
pub struct QueryMetrics {
    /// Whether any expected document appeared within the top `k` unique documents.
    pub hit_at_k: bool,
    /// Reciprocal rank (`1.0 / rank`) of the first relevant document, or `0.0`.
    pub reciprocal_rank: f64,
    /// Normalized Discounted Cumulative Gain at `k`.
    pub ndcg: f64,
}

/// Evaluates raw chunk-level [`SearchResult`]s for a single query against expected document IDs.
pub trait Evaluator {
    /// Computes [`QueryMetrics`] for one query.
    fn evaluate_query(
        &self,
        raw_results: &[SearchResult],
        expected_docs: &[String],
    ) -> QueryMetrics;
}

/// Document-level evaluator that deduplicates chunks by `document_uri` and delegates
/// scoring to composable [`EvalMetric`] implementations ([`HitAtK`], [`Mrr`], [`NdcgAtK`]).
pub struct StandardDocumentEvaluator {
    /// Configured cutoff rank `k` used for `Hit@k` and `NDCG@k`.
    pub k: usize,
    hit_metric: Box<dyn EvalMetric>,
    mrr_metric: Box<dyn EvalMetric>,
    ndcg_metric: Box<dyn EvalMetric>,
}

impl StandardDocumentEvaluator {
    /// Creates a `StandardDocumentEvaluator` using [`HitAtK::new(k)`], [`Mrr::new()`],
    /// and [`NdcgAtK::new(k)`].
    pub fn new(k: usize) -> Self {
        Self::with_metrics(
            k,
            Box::new(HitAtK::new(k)),
            Box::new(Mrr::new()),
            Box::new(NdcgAtK::new(k)),
        )
    }

    /// Creates a `StandardDocumentEvaluator` with custom [`EvalMetric`] implementations.
    pub fn with_metrics(
        k: usize,
        hit_metric: Box<dyn EvalMetric>,
        mrr_metric: Box<dyn EvalMetric>,
        ndcg_metric: Box<dyn EvalMetric>,
    ) -> Self {
        Self {
            k,
            hit_metric,
            mrr_metric,
            ndcg_metric,
        }
    }

    /// Deduplicates chunk-level results into first-seen document-level order.
    pub fn deduplicate_by_uri(raw_results: &[SearchResult]) -> Vec<&SearchResult> {
        let mut seen_uris = HashSet::new();
        raw_results
            .iter()
            .filter(|res| seen_uris.insert(&res.document_uri))
            .collect()
    }
}

impl Evaluator for StandardDocumentEvaluator {
    fn evaluate_query(
        &self,
        raw_results: &[SearchResult],
        expected_docs: &[String],
    ) -> QueryMetrics {
        let doc_level_results = Self::deduplicate_by_uri(raw_results);

        let hit_at_k = self.hit_metric.compute(&doc_level_results, expected_docs) > 0.0;
        let reciprocal_rank = self.mrr_metric.compute(&doc_level_results, expected_docs);
        let ndcg = self.ndcg_metric.compute(&doc_level_results, expected_docs);

        QueryMetrics {
            hit_at_k,
            reciprocal_rank,
            ndcg,
        }
    }
}

// ==========================================
// 4. REPORTER
// ==========================================

/// Writes per-query evaluation results to an output sink.
pub trait ResultReporter {
    /// Records one evaluated query row.
    fn report(
        &mut self,
        query_id: &str,
        query_text: &str,
        metrics: &QueryMetrics,
    ) -> Result<(), BoxError>;

    /// Flushes any buffered output to the underlying destination.
    fn flush(&mut self) -> Result<(), BoxError>;
}

#[derive(Serialize)]
struct CsvEvalRow<'a> {
    query_id: &'a str,
    query_text: &'a str,
    hit_at_k: bool,
    reciprocal_rank: f64,
    ndcg: f64,
}

/// [`ResultReporter`] that writes evaluation rows to a CSV file.
pub struct CsvReporter {
    wtr: Writer<File>,
}

impl CsvReporter {
    /// Creates a new `CsvReporter` writing to `path`.
    pub fn new(path: &str) -> Result<Self, BoxError> {
        Ok(Self {
            wtr: Writer::from_path(path)?,
        })
    }
}

impl ResultReporter for CsvReporter {
    fn report(
        &mut self,
        query_id: &str,
        query_text: &str,
        metrics: &QueryMetrics,
    ) -> Result<(), BoxError> {
        self.wtr.serialize(CsvEvalRow {
            query_id,
            query_text,
            hit_at_k: metrics.hit_at_k,
            reciprocal_rank: metrics.reciprocal_rank,
            ndcg: metrics.ndcg,
        })?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), BoxError> {
        self.wtr.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferro_rag::document::DocumentMetadata;
    use std::path::PathBuf;

    fn make_result(uri: &str, chunk_index: u32) -> SearchResult {
        SearchResult {
            id: format!("{uri}#{chunk_index}"),
            document_uri: uri.to_string(),
            document_hash: "h".to_string(),
            chunk_index,
            token_count: 1,
            text: "text".to_string(),
            pages: vec![1],
            entities: vec![],
            triplets: vec![],
            chunk_attributes: HashMap::new(),
            metadata: DocumentMetadata::default(),
            score: 1.0,
            query_metadata: Arc::new(QueryMetadata::default()),
        }
    }

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "ferro_evals_{}_{}",
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn test_hit_at_k_is_configurable() {
        let r1 = make_result("corpus#id=d1", 0);
        let r2 = make_result("corpus#id=d2", 0);
        let r3 = make_result("corpus#id=d3", 0);
        let results = vec![&r1, &r2, &r3];
        let expected = vec!["d3".to_string()];

        assert_eq!(HitAtK::new(1).name(), "hit@1");
        assert_eq!(HitAtK::new(2).compute(&results, &expected), 0.0);
        assert_eq!(HitAtK::new(3).compute(&results, &expected), 1.0);
        assert_eq!(HitAtK::default().k(), 10);
        assert_eq!(HitAtK::new(0).compute(&results, &expected), 0.0);
    }

    #[test]
    fn test_mrr_metric() {
        let r1 = make_result("corpus#id=d1", 0);
        let r2 = make_result("corpus#id=d2", 0);
        let r3 = make_result("corpus#id=d3", 0);
        let results = vec![&r1, &r2, &r3];

        let mrr = Mrr::new();
        assert_eq!(mrr.name(), "mrr");
        assert!((mrr.compute(&results, &["d1".into()]) - 1.0).abs() < 1e-9);
        assert!((mrr.compute(&results, &["d2".into()]) - 0.5).abs() < 1e-9);
        assert!((mrr.compute(&results, &["d3".into()]) - (1.0 / 3.0)).abs() < 1e-9);
        assert_eq!(mrr.compute(&results, &["missing".into()]), 0.0);
    }

    #[test]
    fn test_ndcg_at_k_metric() {
        let r1 = make_result("corpus#id=d1", 0);
        let r2 = make_result("corpus#id=d2", 0);
        let r3 = make_result("corpus#id=d3", 0);
        let results = vec![&r1, &r2, &r3];

        let ndcg = NdcgAtK::new(2);
        assert_eq!(ndcg.name(), "ndcg@2");
        assert_eq!(NdcgAtK::default().k(), 10);

        // Ideal ordering: both expected docs at ranks 1 and 2
        assert!((ndcg.compute(&results, &["d1".into(), "d2".into()]) - 1.0).abs() < 1e-9);

        // Relevant doc at rank 2 only: DCG = 1/log2(3), IDCG = 1/log2(2) = 1.0
        let expected_single = 1.0 / 3.0_f64.log2();
        assert!((ndcg.compute(&results, &["d2".into()]) - expected_single).abs() < 1e-9);

        // Empty ground truth returns 0.0
        assert_eq!(ndcg.compute(&results, &[]), 0.0);
    }

    #[test]
    fn test_standard_document_evaluator_deduplicates_chunks() {
        let raw = vec![
            make_result("corpus#id=d1", 0),
            make_result("corpus#id=d1", 1), // duplicate doc should be collapsed
            make_result("corpus#id=d2", 0),
        ];

        let evaluator = StandardDocumentEvaluator::new(2);
        let metrics = evaluator.evaluate_query(&raw, &["d2".into()]);

        // After dedup, d2 is at rank 2 (not rank 3)
        assert!(metrics.hit_at_k);
        assert!((metrics.reciprocal_rank - 0.5).abs() < 1e-9);
        assert!((metrics.ndcg - (1.0 / 3.0_f64.log2())).abs() < 1e-9);
    }

    #[test]
    fn test_standard_document_evaluator_with_custom_metric() {
        struct AlwaysZero;
        impl EvalMetric for AlwaysZero {
            fn name(&self) -> String {
                "zero".into()
            }
            fn compute(&self, _: &[&SearchResult], _: &[String]) -> f64 {
                0.0
            }
        }

        let evaluator = StandardDocumentEvaluator::with_metrics(
            5,
            Box::new(AlwaysZero),
            Box::new(Mrr::new()),
            Box::new(NdcgAtK::new(5)),
        );
        let raw = vec![make_result("corpus#id=d1", 0)];
        let metrics = evaluator.evaluate_query(&raw, &["d1".into()]);

        assert!(!metrics.hit_at_k);
        assert!((metrics.reciprocal_rank - 1.0).abs() < 1e-9);
        assert!((metrics.ndcg - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_beir_dataset_loader_filters_queries_and_scores() {
        let qrels = temp_path("qrels.tsv");
        let queries = temp_path("queries.jsonl");
        std::fs::write(
            &qrels,
            "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\nq2\td3\t2\n",
        )
        .unwrap();
        std::fs::write(
            &queries,
            "{\"_id\":\"q1\",\"text\":\"first\"}\n{\"_id\":\"q3\",\"text\":\"unlabeled\"}\n",
        )
        .unwrap();

        let loader = BeirDatasetLoader::new(
            qrels.to_string_lossy().to_string(),
            queries.to_string_lossy().to_string(),
        );
        let (loaded_queries, ground_truth, text_map) = loader.load().unwrap();

        let _ = std::fs::remove_file(&qrels);
        let _ = std::fs::remove_file(&queries);

        assert_eq!(ground_truth.len(), 2);
        assert_eq!(ground_truth["q1"], vec!["d1".to_string()]);
        assert_eq!(ground_truth["q2"], vec!["d3".to_string()]);
        assert_eq!(loaded_queries.len(), 1);
        assert_eq!(loaded_queries[0].metadata.query_id, "q1");
        assert_eq!(text_map.get("q1").map(String::as_str), Some("first"));
    }

    #[test]
    fn test_csv_reporter_writes_rows() {
        let path = temp_path("report.csv");
        let path_str = path.to_string_lossy().to_string();

        let mut reporter = CsvReporter::new(&path_str).unwrap();
        reporter
            .report(
                "q1",
                "what is rust",
                &QueryMetrics {
                    hit_at_k: true,
                    reciprocal_rank: 0.5,
                    ndcg: 0.6309,
                },
            )
            .unwrap();
        reporter.flush().unwrap();

        let contents = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(contents.contains("query_id,query_text,hit_at_k,reciprocal_rank,ndcg"));
        assert!(contents.contains("q1,what is rust,true,0.5,0.6309"));
    }
}
