import os
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

DEFAULT_DATABASE_URL = "postgresql://pubmed:pubmed_dev@localhost:5434/pubmed_rag"

# Get the database URL from the environment variable or use the default
def get_database_url():
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)

# Get a connection to the database and register the pgvector extension
def get_connection(database_url = None):
    conn = psycopg.connect(database_url or get_database_url())
    register_vector(conn)
    return conn

# insert or update if the section already exists
UPSERT_SECTION_SQL = """
INSERT INTO pubmed_sections (
    pmid,
    section_index,
    section_label,
    title,
    content,
    authors,
    journal,
    pub_date,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (pmid, section_index) DO UPDATE SET
    section_label = EXCLUDED.section_label,
    title = EXCLUDED.title,
    content = EXCLUDED.content,
    authors = EXCLUDED.authors,
    journal = EXCLUDED.journal,
    pub_date = EXCLUDED.pub_date,
    embedding = EXCLUDED.embedding;
"""

# Run the upsert SQL
def upsert_sections(conn, rows):
    batch = list(rows)
    if not batch:
        return 0
    with conn.cursor() as cur:
        cur.executemany(UPSERT_SECTION_SQL, batch)
    conn.commit()
    return len(batch)

# pgvector uses <=> operator for cosine similarity, so we can use that to find the closest sections
SEARCH_SIMILAR_SQL = """
SELECT
    pmid,
    section_index,
    section_label,
    title,
    content,
    authors,
    journal,
    pub_date,
    1 - (embedding <=> %s::vector) AS similarity
FROM pubmed_sections
ORDER BY embedding <=> %s::vector
LIMIT %s;
"""

# Grab the top-k most similar
def search_similar(conn, query_embedding, top_k = 5):
    with conn.cursor() as cur:
        cur.execute(SEARCH_SIMILAR_SQL, (query_embedding, query_embedding, top_k))
        rows = cur.fetchall()

    results = []
    for row in rows:
        similarity = float(row[8])
        results.append(
            {
                "pmid": row[0],
                "section_index": row[1],
                "section_label": row[2],
                "title": row[3],
                "content": row[4],
                "authors": row[5],
                "journal": row[6],
                "pub_date": row[7],
                "similarity": similarity,
            }
        )
    return results
