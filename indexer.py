# indexer.py
import fitz  # pymupdf
import re
from sentence_transformers import SentenceTransformer
from database import setup_table, clear_source, store_chunks, chunk_count

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def load_pdf(path: str) -> str:
    """Extract text from PDF with page markers"""
    doc   = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append(f"[Page {i+1}]\n{text}")
    doc.close()
    return "\n\n".join(pages)


def chunk_text(text: str, source: str,
               chunk_size: int = 600,
               overlap:    int = 100) -> list[dict]:
    """Sliding window chunker with sentence boundary detection"""
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text).strip()

    chunks = []
    start  = 0
    index  = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind('. ', start, end)
            if boundary != -1 and boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()
        if len(chunk) > 50:
            chunks.append({
                "text":   chunk,
                "source": source,
                "index":  index
            })
            index += 1

        start += chunk_size - overlap

    return chunks


def index_pdf(pdf_path: str, source: str, force: bool = False,
              progress_callback=None) -> dict:
    """
    Full pipeline: PDF → chunks → embeddings → pgvector
    Returns stats dict for the UI to display.
    """
    setup_table()

    existing = chunk_count(source)
    if existing > 0 and not force:
        return {"status": "already_indexed", "chunks": existing, "source": source}

    # Load
    if progress_callback:
        progress_callback(0.1, "Reading PDF...")
    text = load_pdf(pdf_path)

    # Chunk
    if progress_callback:
        progress_callback(0.3, "Splitting into chunks...")
    chunks = chunk_text(text, source)

    # Embed
    if progress_callback:
        progress_callback(0.5, f"Embedding {len(chunks)} chunks...")
    texts      = [c["text"] for c in chunks]
    embeddings = embedding_model.encode(texts, batch_size=32, show_progress_bar=False)

    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()

    # Store
    if progress_callback:
        progress_callback(0.85, "Storing in pgvector...")
    clear_source(source)
    store_chunks(chunks)

    if progress_callback:
        progress_callback(1.0, "Done!")

    return {
        "status":     "indexed",
        "chunks":     len(chunks),
        "source":     source,
        "characters": len(text),
        "pages":      text.count("[Page "),
    }


def embed_query(query: str) -> list:
    """Embed a single query string"""
    return embedding_model.encode(query).tolist()
