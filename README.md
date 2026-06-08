# 🔬 Visual RAG Explorer

A production-grade RAG system that visualizes retrieval internals —
chunk scores, vector similarity, document positions — in real time.

Built with: Python · pgvector · PostgreSQL · Streamlit · OpenRouter

---

## Project Structure

```
visual_rag_explorer/
├── app.py            ← Streamlit UI (run this)
├── database.py       ← All pgvector DB operations
├── indexer.py        ← PDF loading, chunking, embedding
├── generator.py      ← LLM answer generation via OpenRouter
├── requirements.txt  ← Python dependencies
├── .env.example      ← Copy this to .env
└── README.md
```

---

## Step-by-Step Setup

### Step 1 — Create the database in psql

Open SQL Shell (psql) from Start Menu and run:

```sql
CREATE DATABASE rag_explorer;
```

Type `\l` to confirm it appears in the list, then `\q` to exit.

---

### Step 2 — Create your .env file

Copy `.env.example` to `.env` and fill in your values:

```
OPENROUTER_API_KEY=sk-or-v1-your-key-here
DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/rag_explorer
```

Replace:
- `YOUR_PASSWORD` → the password you set when installing PostgreSQL 16
- `sk-or-v1-your-key-here` → your actual OpenRouter API key

---

### Step 3 — Install Python dependencies

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

This installs Streamlit, pgvector, sentence-transformers, PyMuPDF, etc.
(sentence-transformers may take a few minutes — it downloads the model)

---

### Step 4 — Run the app

```bash
streamlit run app.py
```

Your browser will open automatically at http://localhost:8501

---

## How to Use

1. **Upload a PDF** using the sidebar file uploader
2. Give it a source name and click **INDEX DOCUMENT**
   - Watch the progress bar as it: reads → chunks → embeds → stores
3. **Type a question** in the search bar
4. See the **retrieved chunks** with similarity scores and bar charts
5. Click **GENERATE ANSWER** to get the LLM response

---

## What Makes This Different

Most RAG demos only show a chat interface.
This shows the retrieval internals:

- **Chunk cards** with exact cosine similarity scores
- **Bar chart** comparing all retrieved chunks
- **Position chart** showing where chunks appear in the document
- **Score table** with progress bars
- **Streaming answer** with chunk attribution

---

## Troubleshooting

**"Database connection failed"**
→ Check your DATABASE_URL in .env
→ Make sure PostgreSQL service is running (search "Services" in Windows)
→ Make sure you created the `rag_explorer` database

**"extension vector does not exist"**
→ pgvector is not installed — follow the pgvector installation steps

**"No chunks retrieved"**
→ Make sure you indexed a document first
→ Lower the "Min similarity score" slider to 0.0

**Slow on first run**
→ Normal — sentence-transformers downloads the embedding model (~90MB) once

---

## LinkedIn Demo Tips

Record a 60-second screen recording showing:
1. Upload a PDF (use something people recognise — a research paper, a policy doc)
2. Ask a question
3. Zoom in on the chunk score visualization
4. Click Generate Answer and show streaming

Caption hook: "Most RAG tutorials show a chatbot. I built one that shows you what's happening inside — which chunks were retrieved, their similarity scores, and where they sit in the document."
