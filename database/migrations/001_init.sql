-- Initial schema for the equity research system.
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    variant TEXT NOT NULL DEFAULT 'full',
    created_at TEXT NOT NULL,
    completed_at TEXT,
    latency_ms INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    overall_score REAL,
    error TEXT,
    report_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_ticker ON runs(ticker, as_of);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

CREATE TABLE IF NOT EXISTS agent_traces (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    data_json TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_traces_run ON agent_traces(run_id);

CREATE TABLE IF NOT EXISTS judge_scores (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    judge TEXT NOT NULL,
    score REAL NOT NULL,
    passed INTEGER NOT NULL,
    rationale TEXT,
    details_json TEXT,
    UNIQUE(run_id, judge),
    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    title TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT,
    published_at TEXT,
    source_quality REAL DEFAULT 0.5,
    metadata_json TEXT,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_ticker ON documents(ticker, published_at);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page INTEGER,
    section TEXT,
    text TEXT NOT NULL,
    embedding BLOB,
    embedding_dim INTEGER,
    published_at TEXT,
    doc_type TEXT NOT NULL,
    source_quality REAL DEFAULT 0.5,
    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chunks_ticker ON chunks(ticker, published_at);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED, text, tokenize = 'porter'
);

CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    text TEXT NOT NULL,
    claim_type TEXT NOT NULL,
    metric TEXT,
    value REAL,
    unit TEXT,
    period TEXT,
    verified INTEGER,
    verification_note TEXT,
    confidence REAL DEFAULT 0.5,
    citations_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_claims_run ON claims(run_id);

CREATE TABLE IF NOT EXISTS citations (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    claim_id TEXT,
    document_id TEXT,
    chunk_id TEXT,
    source TEXT,
    doc_type TEXT,
    page INTEGER,
    quote TEXT,
    entailment INTEGER,
    entailment_score REAL,
    source_quality REAL,
    data_json TEXT,
    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_citations_run ON citations(run_id);

CREATE TABLE IF NOT EXISTS benchmark_tasks (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    case_number INTEGER,
    ground_truth_json TEXT
);

CREATE TABLE IF NOT EXISTS benchmark_results (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    variant TEXT NOT NULL,
    overall_score REAL,
    confidence REAL,
    directional_correct INTEGER,
    latency_ms INTEGER,
    cost_usd REAL,
    error TEXT,
    report_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bench_results_variant ON benchmark_results(variant);

CREATE TABLE IF NOT EXISTS ml_predictions (
    id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    as_of TEXT NOT NULL,
    horizon TEXT NOT NULL,
    probability REAL NOT NULL,
    model TEXT NOT NULL,
    features_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ml_models (
    name TEXT PRIMARY KEY,
    trained_through TEXT,
    metrics_json TEXT,
    artifact_path TEXT,
    created_at TEXT NOT NULL
);
