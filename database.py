# database.py
import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))


def setup_table():
    """Create pgvector extension and document_chunks table"""
    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS document_chunks (
            id          SERIAL PRIMARY KEY,
            text        TEXT NOT NULL,
            source      TEXT NOT NULL,
            chunk_index INTEGER,
            embedding   vector(384),
            created_at  TIMESTAMP DEFAULT NOW()
        );
    """)

    conn.commit()
    cur.close()
    conn.close()


def chunk_count(source: str) -> int:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM document_chunks WHERE source = %s", (source,))
    count = cur.fetchone()[0]
    cur.close()
    conn.close()
    return count


def clear_source(source: str):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("DELETE FROM document_chunks WHERE source = %s", (source,))
    conn.commit()
    cur.close()
    conn.close()


def store_chunks(chunks: list[dict]):
    conn = get_connection()
    cur  = conn.cursor()

    for chunk in chunks:
        emb_str = "[" + ",".join(f"{x:.8f}" for x in chunk["embedding"]) + "]"
        cur.execute("""
            INSERT INTO document_chunks (text, source, chunk_index, embedding)
            VALUES (%s, %s, %s, %s::vector)
        """, (
            chunk["text"],
            chunk["source"],
            chunk["index"],
            emb_str
        ))

    conn.commit()
    cur.close()
    conn.close()


def retrieve(query_embedding: list, top_k: int = 5, min_score: float = 0.0) -> list[dict]:
    """Retrieve top_k most similar chunks from pgvector"""
    emb_str = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"

    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
        SELECT
            text,
            source,
            chunk_index,
            1 - (embedding <=> %s::vector) AS similarity
        FROM document_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (emb_str, emb_str, top_k))

    rows = cur.fetchall()
    cur.close()
    conn.close()

    return [
        {
            "text":        t,
            "source":      s,
            "chunk_index": ci,
            "score":       round(float(sim), 4)
        }
        for t, s, ci, sim in rows
        if sim >= min_score
    ]


def get_all_sources() -> list[str]:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("SELECT DISTINCT source FROM document_chunks ORDER BY source")
    sources = [row[0] for row in cur.fetchall()]
    cur.close()
    conn.close()
    return sources


def get_db_stats() -> dict:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
        SELECT source, COUNT(*), AVG(length(text))::int
        FROM document_chunks
        GROUP BY source
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return {
        source: {"chunks": count, "avg_chars": avg}
        for source, count, avg in rows
    }
