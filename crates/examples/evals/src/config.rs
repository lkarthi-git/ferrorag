//! Unified configuration loader for `evals` binaries.
//!
//! Supports defaults, optional JSON config files (`--config <path>`), and
//! `FERRO_*` environment variable overrides with upfront validation.

use ferro_rag::{BoxError, RagError};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Shared configuration across ingestion, search, and evaluation binaries.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EvalConfig {
    /// Local path or URI for the primary LanceDB database.
    pub db_path: String,
    /// Table name in the primary LanceDB database.
    pub table_name: String,
    /// Local path or URI for the evaluation LanceDB database.
    pub eval_db_path: String,
    /// Table name in the evaluation LanceDB database.
    pub eval_table_name: String,
    /// Hugging Face model ID used for tokenization (matching the embedder).
    pub embedder_model: String,
    /// Path to the BEIR corpus JSONL file.
    pub corpus_path: String,
    /// Path to the BEIR qrels TSV file.
    pub qrels_path: String,
    /// Path to the BEIR queries JSONL file.
    pub queries_path: String,
    /// Cutoff rank `k` used for `Hit@k`, `NDCG@k`, and reranker truncation.
    pub eval_k: usize,
    /// Reciprocal Rank Fusion `k` values swept by the `evals` binary.
    pub rrf_k_values: Vec<f32>,
    /// Maximum tokens per chunk for ingestion chunking.
    pub chunk_max_tokens: usize,
    /// Token overlap between adjacent chunks during ingestion.
    pub chunk_overlap_tokens: usize,
    /// TCP port exposed by the Prometheus metrics endpoint.
    pub metrics_port: u16,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            db_path: "data/lancedb".to_string(),
            table_name: "chunks".to_string(),
            eval_db_path: "data/lancedb_eval".to_string(),
            eval_table_name: "eval_chunks".to_string(),
            embedder_model: "jinaai/jina-embeddings-v2-base-en".to_string(),
            corpus_path: "data/fiqa/corpus.jsonl".to_string(),
            qrels_path: "data/fiqa/qrels/test.tsv".to_string(),
            queries_path: "data/fiqa/queries.jsonl".to_string(),
            eval_k: 10,
            rrf_k_values: vec![10.0, 30.0, 60.0, 100.0, 150.0],
            chunk_max_tokens: 1000,
            chunk_overlap_tokens: 50,
            metrics_port: 9000,
        }
    }
}

impl EvalConfig {
    /// Loads configuration from an optional JSON file, applies `FERRO_*`
    /// environment variable overrides, and validates the resulting config.
    pub fn load(config_path: Option<&Path>) -> Result<Self, BoxError> {
        let mut cfg = match config_path {
            Some(path) => Self::from_json_file(path)?,
            None => Self::default(),
        };
        cfg.apply_env_overrides(|key| std::env::var(key).ok())?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reads configuration from a JSON file, filling omitted fields with defaults.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, BoxError> {
        let raw = std::fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    /// Applies `FERRO_*` overrides using the supplied lookup function.
    fn apply_env_overrides<F>(&mut self, get_var: F) -> Result<(), BoxError>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(v) = get_var("FERRO_DB_PATH") {
            self.db_path = v;
        }
        if let Some(v) = get_var("FERRO_TABLE") {
            self.table_name = v;
        }
        if let Some(v) = get_var("FERRO_EVAL_DB_PATH") {
            self.eval_db_path = v;
        }
        if let Some(v) = get_var("FERRO_EVAL_TABLE") {
            self.eval_table_name = v;
        }
        if let Some(v) = get_var("FERRO_EMBEDDER_MODEL") {
            self.embedder_model = v;
        }
        if let Some(v) = get_var("FERRO_CORPUS_PATH") {
            self.corpus_path = v;
        }
        if let Some(v) = get_var("FERRO_QRELS_PATH") {
            self.qrels_path = v;
        }
        if let Some(v) = get_var("FERRO_QUERIES_PATH") {
            self.queries_path = v;
        }
        if let Some(v) = get_var("FERRO_EVAL_K") {
            self.eval_k = v
                .parse()
                .map_err(|_| RagError::Config(format!("invalid FERRO_EVAL_K: '{v}'")))?;
        }
        if let Some(v) = get_var("FERRO_RRF_K_VALUES") {
            let parsed: Result<Vec<f32>, _> = v
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<f32>())
                .collect();
            self.rrf_k_values = parsed
                .map_err(|_| RagError::Config(format!("invalid FERRO_RRF_K_VALUES: '{v}'")))?;
        }
        if let Some(v) = get_var("FERRO_CHUNK_MAX_TOKENS") {
            self.chunk_max_tokens = v
                .parse()
                .map_err(|_| RagError::Config(format!("invalid FERRO_CHUNK_MAX_TOKENS: '{v}'")))?;
        }
        if let Some(v) = get_var("FERRO_CHUNK_OVERLAP_TOKENS") {
            self.chunk_overlap_tokens = v.parse().map_err(|_| {
                RagError::Config(format!("invalid FERRO_CHUNK_OVERLAP_TOKENS: '{v}'"))
            })?;
        }
        if let Some(v) = get_var("FERRO_METRICS_PORT") {
            self.metrics_port = v
                .parse()
                .map_err(|_| RagError::Config(format!("invalid FERRO_METRICS_PORT: '{v}'")))?;
        }
        Ok(())
    }

    /// Validates that required fields are non-empty and numeric parameters are sane.
    pub fn validate(&self) -> Result<(), BoxError> {
        if self.db_path.trim().is_empty() {
            return Err(RagError::Config("db_path cannot be empty".into()).into());
        }
        if self.table_name.trim().is_empty() {
            return Err(RagError::Config("table_name cannot be empty".into()).into());
        }
        if self.eval_db_path.trim().is_empty() {
            return Err(RagError::Config("eval_db_path cannot be empty".into()).into());
        }
        if self.eval_table_name.trim().is_empty() {
            return Err(RagError::Config("eval_table_name cannot be empty".into()).into());
        }
        if self.eval_k == 0 {
            return Err(RagError::Config("eval_k must be greater than 0".into()).into());
        }
        if self.chunk_max_tokens == 0 {
            return Err(RagError::Config("chunk_max_tokens must be greater than 0".into()).into());
        }
        if self.chunk_overlap_tokens >= self.chunk_max_tokens {
            return Err(RagError::Config(
                "chunk_overlap_tokens must be less than chunk_max_tokens".into(),
            )
            .into());
        }
        if self.rrf_k_values.is_empty()
            || self
                .rrf_k_values
                .iter()
                .any(|k| !k.is_finite() || *k <= 0.0)
        {
            return Err(RagError::Config(
                "rrf_k_values must contain only finite positive numbers".into(),
            )
            .into());
        }
        Ok(())
    }

    /// Extracts an optional `--config <path>` flag value from CLI arguments.
    pub fn parse_cli_config_path(args: &[String]) -> Option<PathBuf> {
        args.iter()
            .position(|a| a == "--config")
            .and_then(|pos| args.get(pos + 1))
            .map(PathBuf::from)
    }

    /// Removes `--config <path>` from an argument slice so positional args remain clean.
    pub fn strip_cli_config_flag(args: &mut Vec<String>) {
        if let Some(pos) = args.iter().position(|a| a == "--config") {
            args.remove(pos);
            if pos < args.len() {
                args.remove(pos);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn temp_config_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "ferro_cfg_{}_{}.json",
            name,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn test_default_config_is_valid() {
        let cfg = EvalConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.eval_k, 10);
        assert_eq!(cfg.metrics_port, 9000);
        assert!(!cfg.db_path.starts_with("/Users/"));
    }

    #[test]
    fn test_from_json_file_fills_defaults() {
        let path = temp_config_path("partial");
        std::fs::write(&path, r#"{"eval_k": 5, "table_name": "custom_chunks"}"#).unwrap();

        let cfg = EvalConfig::from_json_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(cfg.eval_k, 5);
        assert_eq!(cfg.table_name, "custom_chunks");
        assert_eq!(cfg.eval_db_path, "data/lancedb_eval");
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn test_apply_env_overrides_and_validation() {
        let mut cfg = EvalConfig::default();
        let env = HashMap::from([
            ("FERRO_EVAL_K", "20"),
            ("FERRO_RRF_K_VALUES", "15, 60.0, 120"),
            ("FERRO_METRICS_PORT", "9100"),
            ("FERRO_TABLE", "docs"),
        ]);
        cfg.apply_env_overrides(|k| env.get(k).map(|v| (*v).to_string()))
            .unwrap();
        assert_eq!(cfg.eval_k, 20);
        assert_eq!(cfg.rrf_k_values, vec![15.0, 60.0, 120.0]);
        assert_eq!(cfg.metrics_port, 9100);
        assert_eq!(cfg.table_name, "docs");
        assert!(cfg.validate().is_ok());

        // Invalid overlap >= max
        cfg.chunk_overlap_tokens = cfg.chunk_max_tokens;
        assert!(cfg.validate().is_err());

        // Invalid env number
        let mut bad = EvalConfig::default();
        let err = bad.apply_env_overrides(|k| {
            if k == "FERRO_EVAL_K" {
                Some("nope".into())
            } else {
                None
            }
        });
        assert!(err.is_err());
    }

    #[test]
    fn test_cli_config_flag_parse_and_strip() {
        let mut args = vec![
            "--config".into(),
            "eval.json".into(),
            "--mode".into(),
            "hybrid".into(),
            "hello".into(),
        ];
        assert_eq!(
            EvalConfig::parse_cli_config_path(&args),
            Some(PathBuf::from("eval.json"))
        );
        EvalConfig::strip_cli_config_flag(&mut args);
        assert_eq!(args, vec!["--mode", "hybrid", "hello"]);
    }
}
