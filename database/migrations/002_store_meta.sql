-- Small key/value table used to track which data mode populated a ticker's
-- document set. Prevents synthetic/live/local chunks from mixing in one store.
CREATE TABLE IF NOT EXISTS store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
