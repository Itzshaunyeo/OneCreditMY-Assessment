-- The database tables. The consumer runs this file every time it starts.
-- NOTE TO SELF: "IF NOT EXISTS" everywhere means running it again does nothing, so it's always safe.

-- Turn on pgvector, which adds the `vector` column type and similarity search.
CREATE EXTENSION IF NOT EXISTS vector;


-- Cache of embeddings: one row per distinct text.
-- Many companies share the same description, so we embed each text once and reuse it.
CREATE TABLE IF NOT EXISTS embeddings (
    cache_key  text PRIMARY KEY,      -- fingerprint of (model name + text), see embedding.cache_key()
    model      text NOT NULL,         -- which model made this vector
    input_text text NOT NULL,         -- the text that was embedded
    embedding  vector(384) NOT NULL,  -- 384 numbers, scaled to length 1
    created_at timestamptz NOT NULL DEFAULT now()
);


-- One row per company: its latest known details.
CREATE TABLE IF NOT EXISTS companies (
    registration_number text PRIMARY KEY,  -- cleaned up, e.g. "SYN-001550"

    -- What the portal shows on a card. company_name is only empty for a struck-off company we never got details for.
    company_name        text,
    nature_of_business  text,
    state               text,
    industry            text,

    -- Which message the details above came from. A new message only replaces them if it's newer (see store.py).
    data_updated_at     timestamptz,
    data_message_id     text,

    -- Set when the company is struck off. Struck-off companies are never recommended.
    struck_off_at       timestamptz,

    -- The company's vector, copied from `embeddings`, so a similarity search only needs this one table.
    embedding           vector(384),
    embedding_key       text REFERENCES embeddings (cache_key),
    embedding_source    text CHECK (embedding_source IN ('description', 'industry')),  -- which field was embedded

    first_seen_at       timestamptz NOT NULL DEFAULT now(),
    last_changed_at     timestamptz NOT NULL DEFAULT now()
);

-- Index for fast "find the most similar vectors" searches (HNSW, using cosine distance).
-- It only covers companies that can be recommended. A query must use the same WHERE condition to use the index.
CREATE INDEX IF NOT EXISTS companies_embedding_hnsw
    ON companies USING hnsw (embedding vector_cosine_ops)
    WHERE struck_off_at IS NULL AND company_name IS NOT NULL;


-- Messages we couldn't use. We keep the raw message and the reason, so nothing is lost and it can be fixed later.
CREATE TABLE IF NOT EXISTS rejected_events (
    id            bigserial PRIMARY KEY,
    message_id    text UNIQUE,         -- if the same message arrives again, we bump times_seen instead of a new row
    reason        text NOT NULL,       -- short code, e.g. 'invalid_json', 'missing_updated_at'
    detail        text,
    body          text NOT NULL,       -- the message exactly as received
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    last_seen_at  timestamptz NOT NULL DEFAULT now(),
    times_seen    integer NOT NULL DEFAULT 1
);
