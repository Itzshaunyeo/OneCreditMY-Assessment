-- --- Extension: pgvector ---

CREATE EXTENSION IF NOT EXISTS vector;


-- --- Embedding cache: one vector per distinct text ---

CREATE TABLE IF NOT EXISTS embeddings (
    cache_key  text PRIMARY KEY,
    model      text NOT NULL,
    input_text text NOT NULL,
    embedding  vector(384) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);


-- --- Companies: latest details, strike-off and vector per company ---

CREATE TABLE IF NOT EXISTS companies (
    registration_number text PRIMARY KEY,
    company_name        text,
    nature_of_business  text,
    state               text,
    industry            text,
    data_updated_at     timestamptz,
    data_message_id     text,
    struck_off_at       timestamptz,
    embedding           vector(384),
    embedding_key       text REFERENCES embeddings (cache_key),
    embedding_source    text CHECK (embedding_source IN ('description', 'industry')),
    first_seen_at       timestamptz NOT NULL DEFAULT now(),
    last_changed_at     timestamptz NOT NULL DEFAULT now()
);


-- --- Similarity index: HNSW, cosine distance, recommendable companies only ---

CREATE INDEX IF NOT EXISTS companies_embedding_hnsw
    ON companies USING hnsw (embedding vector_cosine_ops)
    WHERE struck_off_at IS NULL AND company_name IS NOT NULL;


-- --- Rejected messages: raw body and reason, so nothing is lost ---

CREATE TABLE IF NOT EXISTS rejected_events (
    id            bigserial PRIMARY KEY,
    message_id    text UNIQUE,
    reason        text NOT NULL,
    detail        text,
    body          text NOT NULL,
    first_seen_at timestamptz NOT NULL DEFAULT now(),
    last_seen_at  timestamptz NOT NULL DEFAULT now(),
    times_seen    integer NOT NULL DEFAULT 1
);
