CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS pubmed_sections (
    id BIGSERIAL PRIMARY KEY,
    pmid TEXT NOT NULL,
    section_index INT NOT NULL,
    section_label TEXT,
    title TEXT,
    content TEXT NOT NULL,
    authors TEXT[],
    journal TEXT,
    pub_date TEXT,
    embedding vector(768) NOT NULL,
    UNIQUE (pmid, section_index)
);

-- Cosine similarity HNSW index (use `<=>` operator in queries)
CREATE INDEX IF NOT EXISTS pubmed_sections_embedding_hnsw_idx
    ON pubmed_sections
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS pubmed_sections_pmid_idx
    ON pubmed_sections (pmid);
