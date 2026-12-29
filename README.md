# FerroRAG

[![CI](https://github.com/lkarthi-git/ferrorag/actions/workflows/ci.yml/badge.svg)](https://github.com/lkarthi-git/ferrorag/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ferro-rag.svg)](https://crates.io/crates/ferro-rag)
[![docs.rs](https://docs.rs/ferro-rag/badge.svg)](https://docs.rs/ferro-rag)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A concurrent, observable Retrieval-Augmented Generation (RAG) framework in Rust built on Tokio `mpsc` pipelines.

## Why FerroRAG?

- **Bounded memory & real backpressure:** Built on bounded Tokio `mpsc` channels with explicit buffer sizes instead of unbounded in-memory queues or eager Python lists, so slow embedding/DB stages throttle upstream readers automatically.
- **Production resilience out of the box:** Wrap any stage with `RetryNode`, `TimeoutNode`, `ConcurrencyLimitNode`, `CircuitBreakerNode`, or `RateLimitNode`—and every unhandled node error routes to a Dead Letter Queue (DLQ) with exact `ExecutionSummary` counts instead of crashing the batch or dropping data silently.
- **Local-first, zero Python runtime:** Native Rust embeddings and cross-encoder reranking via **ONNX Runtime (`ort`)** or **Candle**, PDF/JSONL parsing, late chunking, GLiNER entity extraction, and embedded **LanceDB** hybrid (Vector + FTS + RRF) storage in a single binary.
- **Built-in observability & evaluation:** First-class `tracing` spans, Prometheus metrics, and a BEIR evaluation harness with configurable `Hit@k`, `MRR`, and `NDCG@k` traits so retrieval changes are measured rather than guessed.

## Quick Example

```rust
let source = FileSource::new("docs/").await?;
let parser = DocumentParserNode::new()
    .with_strategy("application/pdf", PdfInspectorStrategy::new());
let chunker = ChunkerNode::new(
    StructuralChunkerStrategy::new("jinaai/jina-embeddings-v2-base-en", 1000, 50),
);
let embedder = Arc::new(OrtEmbedder::jina_v2_base_en()?);
let store = Arc::new(LanceDbStore::new("data/lancedb", embedder.vector_dimension() as i32).await?);

let summary = Pipeline::from_source(source, NoOpDLQ, 16)
    .pipe(DeduplicatorNode::new(store.clone(), "chunks", parser), 16)
    .pipe(chunker, 16)
    .pipe(ChunkNode::new(8), 16)
    .pipe(RetryNode::new(ChunkEmbeddingNode::new(embedder), 3, |_: &BoxError| true), 16)
    .pipe(ChunkNode::new(256), 16)
    .pipe(VectorStorageNode::new(store, "chunks"), 16)
    .execute()
    .await;
```

## Architecture

```mermaid
flowchart LR
    Source["Source<br/>(File / Memory)"] --> Parser["Parser<br/>(PDF / JSONL + Dedup)"]
    Parser --> Chunker["Chunker<br/>(Structural / Greedy)"]
    Chunker --> Embedder["Embedder<br/>(ORT / Candle / Late Chunk)"]
    Embedder --> Store["LanceDB<br/>(Vector + FTS + RRF)"]

    Parser -. error .-> DLQ["Dead Letter Queue (DLQ)"]
    Chunker -. error .-> DLQ
    Embedder -. error .-> DLQ
    Store -. error .-> DLQ
```

## Workspace Layout

| Crate | Path | Purpose |
| --- | --- | --- |
| `ferro-core` | `crates/core` | Concurrent DAG pipeline runtime, bounded backpressure, DLQ routing, graceful Ctrl+C shutdown, resilience middlewares (`RetryNode`, `TimeoutNode`, `ConcurrencyLimitNode`, `CircuitBreakerNode`, `RateLimitNode`, `IdempotencyNode`, `OrderingNode`, `ChunkNode`), and checkpointable `GraphEngine`. |
| `ferro-rag` | `crates/rag-pipeline` | RAG ingestion & retrieval stages: `FileSource`, `MemorySource`, JSONL/PDF parsers, structural & token-greedy chunkers, batch & late-chunking embedders, Candle/ORT embedding & reranking backends, GLiNER entity extraction, LanceDB vector/FTS/hybrid store, SQL-escaped `MetadataFilter`, deduplication, and parent-context expansion. |
| `evals` | `crates/examples/evals` | BEIR evaluation harness with composable `EvalMetric` traits (`HitAtK`, `Mrr`, `NdcgAtK`), unified `EvalConfig`, Prometheus telemetry bootstrap, and CLI binaries (`ingest`, `ingest_evals`, `evals`, `search`). |

## Feature Flags (`ferro-rag`)

| Feature | Enables |
| --- | --- |
| `token-greedy-chunker` | `chunk::token_greedy` (`tokenizers`) |
| `structural-chunker` | `chunk::structural` (`tokenizers`) |
| `pdf-inspector` | `document::pdf` (`pdf-inspector`) |
| `lance-db` | `store::lancedb` (`lancedb`) |
| `candle` | Candle embedding/reranking backends, late chunking, `extraction`, `util` |
| `ort` | ONNX Runtime embedding/reranking backends, late chunking, `extraction`, `util` |
| `cuda` / `metal` | GPU execution providers for `candle` and `ort` |

## Configuration (`evals`)

All `evals` binaries read [`EvalConfig`](crates/examples/evals/src/config.rs), supporting:
1. Built-in portable defaults (`data/lancedb`, `data/lancedb_eval`, `data/fiqa/...`, `eval_k = 10`, `metrics_port = 9000`).
2. Optional JSON config file via `--config <path>` (omitted keys fall back to defaults).
3. Environment variable overrides: `FERRO_DB_PATH`, `FERRO_TABLE`, `FERRO_EVAL_DB_PATH`, `FERRO_EVAL_TABLE`, `FERRO_EMBEDDER_MODEL`, `FERRO_CORPUS_PATH`, `FERRO_QRELS_PATH`, `FERRO_QUERIES_PATH`, `FERRO_EVAL_K`, `FERRO_RRF_K_VALUES` (comma-separated), `FERRO_CHUNK_MAX_TOKENS`, `FERRO_CHUNK_OVERLAP_TOKENS`, `FERRO_METRICS_PORT`.

## Quick Start

```bash
# Ingest local PDFs
cargo run -p evals --bin ingest -- path/to/docs

# Ingest BEIR corpus for evaluation
cargo run -p evals --bin ingest_evals

# Run BEIR evaluation (configurable Hit@k / NDCG@k)
cargo run -p evals --bin evals -- --k 10

# Run ad-hoc search (vector | fulltext | hybrid)
cargo run -p evals --bin search -- --mode hybrid "your query"
```

## Testing & Docs

```bash
# Core runtime unit tests
cargo test -p ferro-core --lib

# RAG crate with no optional features
cargo check -p ferro-rag --no-default-features

# RAG crate unit tests (ORT + LanceDB + chunkers + PDF)
cargo test -p ferro-rag --features "lance-db,structural-chunker,token-greedy-chunker,pdf-inspector,ort" --lib

# Evaluation harness unit tests & binary checks
cargo test -p evals --lib
cargo check -p evals --bins

# Rustdoc
cargo doc --no-deps -p ferro-core -p ferro-rag --features "lance-db,structural-chunker,token-greedy-chunker,pdf-inspector,ort"
```

Network-dependent model smoke tests are marked `#[ignore]`; run them explicitly with `-- --ignored` when Hugging Face access or cached weights are available.

## License

Licensed under the [MIT License](LICENSE).
