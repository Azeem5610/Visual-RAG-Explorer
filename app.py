# app.py
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import os
import tempfile
import time

from indexer import index_pdf, embed_query
from database import retrieve, get_all_sources, get_db_stats, setup_table
from generator import generate_answer

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Visual RAG Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS — Dark terminal / blueprint aesthetic
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Syne:wght@400;600;800&display=swap');

/* Root variables */
:root {
    --bg-primary:    #0a0e17;
    --bg-secondary:  #0f1623;
    --bg-card:       #131c2e;
    --bg-card-hover: #192236;
    --accent-cyan:   #00d4ff;
    --accent-green:  #00ff88;
    --accent-orange: #ff6b35;
    --accent-purple: #a855f7;
    --text-primary:  #e2e8f0;
    --text-muted:    #64748b;
    --border:        #1e2d45;
    --border-bright: #2a3f5f;
}

/* Global */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

.main { background-color: var(--bg-primary) !important; }
.block-container { padding: 1.5rem 2rem !important; max-width: 1400px; }

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Header banner */
.rag-header {
    background: linear-gradient(135deg, #0a0e17 0%, #0f1f3d 50%, #0a0e17 100%);
    border: 1px solid var(--border-bright);
    border-left: 3px solid var(--accent-cyan);
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.rag-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: repeating-linear-gradient(
        90deg,
        transparent,
        transparent 50px,
        rgba(0, 212, 255, 0.015) 50px,
        rgba(0, 212, 255, 0.015) 51px
    );
}
.rag-header h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    color: var(--accent-cyan) !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.rag-header p {
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    margin: 0.3rem 0 0 0 !important;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* Metric cards */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-top: 2px solid var(--accent-cyan);
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-val {
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem;
    font-weight: 800;
    color: var(--accent-cyan);
    line-height: 1;
}
.metric-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 0.3rem;
}

/* Chunk cards */
.chunk-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-cyan);
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    position: relative;
    transition: border-color 0.2s;
}
.chunk-card.top { border-left-color: var(--accent-green); }
.chunk-card.mid { border-left-color: var(--accent-cyan); }
.chunk-card.low { border-left-color: var(--accent-orange); }

.chunk-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.6rem;
}
.chunk-rank {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 2px;
}
.score-badge {
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.2rem 0.6rem;
    border-radius: 2px;
}
.score-high  { background: rgba(0,255,136,0.15); color: var(--accent-green); }
.score-mid   { background: rgba(0,212,255,0.15); color: var(--accent-cyan);  }
.score-low   { background: rgba(255,107,53,0.15); color: var(--accent-orange);}

.score-bar-bg {
    background: var(--border);
    height: 3px;
    border-radius: 2px;
    margin: 0.5rem 0;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.8s ease;
}

.chunk-text {
    font-size: 0.78rem;
    color: #94a3b8;
    line-height: 1.6;
    white-space: pre-wrap;
    max-height: 120px;
    overflow-y: auto;
    scrollbar-width: thin;
    scrollbar-color: var(--border) transparent;
}
.chunk-text.expanded { max-height: none; }

.chunk-meta {
    display: flex;
    gap: 1rem;
    margin-top: 0.6rem;
    font-size: 0.68rem;
    color: var(--text-muted);
}

/* Pipeline step indicator */
.pipeline-step {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.8rem;
    border: 1px solid var(--border);
    font-size: 0.72rem;
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
    border-color: var(--accent-cyan);
    color: var(--accent-cyan);
    background: rgba(0,212,255,0.05);
}
.pipeline-step.active {
    border-color: var(--accent-cyan);
    color: var(--accent-cyan);
    background: rgba(0,212,255,0.05);
}
.pipeline-arrow { color: var(--text-muted); margin: 0 0.2rem; }

/* Answer box */
.answer-box {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent-green);
    padding: 1.2rem 1.5rem;
    margin-top: 1rem;
}
.answer-label {
    font-size: 0.68rem;
    color: var(--accent-green);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.8rem;
}

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 3px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* Input overrides */
.stTextInput input, .stTextArea textarea {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-bright) !important;
    color: var(--text-primary) !important;
    border-radius: 0 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent-cyan) !important;
    box-shadow: 0 0 0 1px var(--accent-cyan) !important;
}

/* Button overrides */
.stButton button {
    background: transparent !important;
    border: 1px solid var(--accent-cyan) !important;
    color: var(--accent-cyan) !important;
    border-radius: 0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 1px !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    background: rgba(0,212,255,0.1) !important;
}

/* Plotly chart background */
.js-plotly-plot { background: transparent !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 2px; }

/* File uploader */
[data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 1px dashed var(--border-bright) !important;
    border-radius: 0 !important;
}
[data-testid="stFileUploader"] > div {
    background: var(--bg-card) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-card) !important;
    color: var(--text-muted) !important;
}
[data-testid="stFileUploaderDropzone"] * {
    background: var(--bg-card) !important;
    color: var(--text-muted) !important;
}

/* Selectbox */
[data-testid="stSelectbox"] div {
    background-color: var(--bg-card) !important;
    border-color: var(--border-bright) !important;
    border-radius: 0 !important;
}

/* Expander */
details {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────

def score_color_class(score: float) -> str:
    if score >= 0.6:   return "top", "score-high", "#00ff88"
    elif score >= 0.4: return "mid", "score-mid",  "#00d4ff"
    else:              return "low", "score-low",  "#ff6b35"


def render_chunk_card(chunk: dict, rank: int, expanded: bool = False):
    card_class, badge_class, bar_color = score_color_class(chunk["score"])
    bar_width = min(100, int(chunk["score"] * 100))
    text_class = "chunk-text expanded" if expanded else "chunk-text"
    preview    = chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 and not expanded else "")

    st.markdown(f"""
    <div class="chunk-card {card_class}">
        <div class="chunk-header">
            <span class="chunk-rank">CHUNK #{rank} &nbsp;·&nbsp; INDEX {chunk['chunk_index']}</span>
            <span class="score-badge {badge_class}">score: {chunk['score']:.4f}</span>
        </div>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{bar_width}%; background:{bar_color};"></div>
        </div>
        <div class="{text_class}">{preview}</div>
        <div class="chunk-meta">
            <span>📄 {chunk['source']}</span>
            <span>📏 {len(chunk['text'])} chars</span>
            <span>🎯 {bar_width}% similarity</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def build_score_chart(results: list) -> go.Figure:
    if not results:
        return None

    labels = [f"Chunk #{i+1}<br>(idx {r['chunk_index']})" for i, r in enumerate(results)]
    scores = [r["score"] for r in results]
    colors = ["#00ff88" if s >= 0.6 else "#00d4ff" if s >= 0.4 else "#ff6b35" for s in scores]

    fig = go.Figure(go.Bar(
        x=scores,
        y=labels,
        orientation='h',
        marker=dict(color=colors, opacity=0.85),
        text=[f"{s:.4f}" for s in scores],
        textposition='outside',
        textfont=dict(color='#94a3b8', size=11, family='JetBrains Mono'),
    ))

    fig.update_layout(
        plot_bgcolor  = 'rgba(0,0,0,0)',
        paper_bgcolor = 'rgba(0,0,0,0)',
        font=dict(family='JetBrains Mono', color='#64748b', size=11),
        xaxis=dict(
            range=[0, 1],
            gridcolor='#1e2d45',
            gridwidth=1,
            tickfont=dict(color='#64748b'),
            title=dict(text='Cosine Similarity Score', font=dict(color='#64748b', size=10)),
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor='rgba(0,0,0,0)',
            tickfont=dict(color='#94a3b8', size=11),
            autorange='reversed',
        ),
        margin=dict(l=10, r=60, t=10, b=30),
        height=max(180, len(results) * 60),
        bargap=0.35,
    )

    # Add threshold line at 0.4
    fig.add_vline(
        x=0.4,
        line_dash="dot",
        line_color="rgba(100,116,139,0.5)",
        annotation_text="threshold",
        annotation_font=dict(color='#64748b', size=9),
        annotation_position="top right"
    )

    return fig


def build_overlap_chart(results: list) -> go.Figure:
    """Show chunk positions and overlap as a timeline"""
    if not results:
        return None

    fig = go.Figure()

    colors = ["#00ff88", "#00d4ff", "#ff6b35", "#a855f7", "#fbbf24"]

    for i, r in enumerate(results):
        idx   = r["chunk_index"]
        score = r["score"]
        color = colors[i % len(colors)]
        alpha = max(0.3, score)

        fig.add_trace(go.Bar(
            name=f"Chunk #{i+1}",
            x=[len(r["text"])],
            y=[f"Chunk #{i+1}"],
            orientation='h',
            base=[idx * 500],
            marker=dict(
                color=color,
                opacity=alpha,
                line=dict(color=color, width=1)
            ),
            hovertemplate=f"<b>Chunk #{i+1}</b><br>Score: {score:.4f}<br>Length: {len(r['text'])} chars<extra></extra>",
            text=f"  #{i+1} score:{score:.3f}",
            textposition='inside',
            textfont=dict(color='white', size=10),
        ))

    fig.update_layout(
        plot_bgcolor  = 'rgba(0,0,0,0)',
        paper_bgcolor = 'rgba(0,0,0,0)',
        font=dict(family='JetBrains Mono', color='#64748b', size=10),
        xaxis=dict(
            title=dict(text='Document Position (estimated)', font=dict(color='#64748b', size=10)),
            gridcolor='#1e2d45',
            tickfont=dict(color='#64748b'),
            zeroline=False,
        ),
        yaxis=dict(
            gridcolor='rgba(0,0,0,0)',
            tickfont=dict(color='#94a3b8'),
        ),
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=40),
        height=max(160, len(results) * 55),
        barmode='overlay',
    )

    return fig


# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
if "results"       not in st.session_state: st.session_state.results       = []
if "answer"        not in st.session_state: st.session_state.answer        = ""
if "last_query"    not in st.session_state: st.session_state.last_query    = ""
if "query_history" not in st.session_state: st.session_state.query_history = []
if "db_ready"      not in st.session_state:
    try:
        setup_table()
        st.session_state.db_ready = True
    except Exception as e:
        st.session_state.db_ready = False
        st.session_state.db_error = str(e)


# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="rag-header">
    <h1>🔬 Visual RAG Explorer</h1>
    <p>Retrieval-Augmented Generation · pgvector · Real-time chunk inspection</p>
</div>
""", unsafe_allow_html=True)

# DB connection status
if not st.session_state.db_ready:
    st.error(f"⚠️ Database connection failed: {st.session_state.get('db_error', 'Unknown error')}\n\nCheck your DATABASE_URL in .env file.")
    st.stop()


# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="section-header">Document Upload</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_file:
        source_name = st.text_input(
            "Source name",
            value=uploaded_file.name.replace(".pdf", "").replace(" ", "_").lower(),
            placeholder="e.g. university_handbook"
        )

        force_reindex = st.checkbox("Force re-index", value=False)

        if st.button("⚡ INDEX DOCUMENT", use_container_width=True):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            progress = st.progress(0)
            status   = st.empty()

            def update_progress(val, msg):
                progress.progress(val)
                status.markdown(f'<span style="color:#64748b;font-size:0.75rem">{msg}</span>', unsafe_allow_html=True)

            try:
                result = index_pdf(tmp_path, source_name, force=force_reindex,
                                   progress_callback=update_progress)
                os.unlink(tmp_path)

                if result["status"] == "already_indexed":
                    st.info(f"Already indexed: {result['chunks']} chunks")
                else:
                    st.success(f"✓ {result['chunks']} chunks indexed")
                    st.markdown(f"""
                    <div style="font-size:0.72rem;color:#64748b;margin-top:0.5rem">
                    pages: {result.get('pages','?')} &nbsp;|&nbsp;
                    chars: {result.get('characters',0):,} &nbsp;|&nbsp;
                    chunks: {result['chunks']}
                    </div>
                    """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Indexing failed: {e}")

    # ── Retrieval settings ──
    st.markdown('<div class="section-header" style="margin-top:1.5rem">Retrieval Settings</div>', unsafe_allow_html=True)

    top_k     = st.slider("Top-K chunks", 1, 8, 3)
    min_score = st.slider("Min similarity score", 0.0, 0.9, 0.0, 0.05)

    # ── DB Stats ──
    st.markdown('<div class="section-header" style="margin-top:1.5rem">Database</div>', unsafe_allow_html=True)

    try:
        stats   = get_db_stats()
        sources = get_all_sources()
        if stats:
            for src, info in stats.items():
                st.markdown(f"""
                <div style="background:#131c2e;border:1px solid #1e2d45;padding:0.6rem 0.8rem;margin-bottom:0.4rem">
                    <div style="font-size:0.72rem;color:#00d4ff">{src}</div>
                    <div style="font-size:0.68rem;color:#64748b">{info['chunks']} chunks · avg {info['avg_chars']} chars</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#64748b;font-size:0.75rem">No documents indexed yet</span>', unsafe_allow_html=True)
    except:
        st.markdown('<span style="color:#64748b;font-size:0.75rem">Connect DB to view stats</span>', unsafe_allow_html=True)

    # ── Query history ──
    if st.session_state.query_history:
        st.markdown('<div class="section-header" style="margin-top:1.5rem">Query History</div>', unsafe_allow_html=True)
        for i, q in enumerate(reversed(st.session_state.query_history[-5:])):
            st.markdown(f'<div style="font-size:0.7rem;color:#64748b;padding:0.3rem 0;border-bottom:1px solid #1e2d45">{q[:45]}{"..." if len(q)>45 else ""}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────

# Pipeline visual
st.markdown("""
<div style="margin-bottom:1.2rem">
    <span class="pipeline-step">① Upload PDF</span>
    <span class="pipeline-arrow">→</span>
    <span class="pipeline-step">② Chunk Text</span>
    <span class="pipeline-arrow">→</span>
    <span class="pipeline-step">③ Embed → pgvector</span>
    <span class="pipeline-arrow">→</span>
    <span class="pipeline-step active">④ Query</span>
    <span class="pipeline-arrow">→</span>
    <span class="pipeline-step active">⑤ Retrieve + Visualize</span>
    <span class="pipeline-arrow">→</span>
    <span class="pipeline-step active">⑥ Generate Answer</span>
</div>
""", unsafe_allow_html=True)

# Query input
col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "query",
        placeholder="Ask anything about your document...",
        label_visibility="collapsed",
        key="query_input"
    )
with col_btn:
    search_btn = st.button("SEARCH →", use_container_width=True)

# Suggested queries
sources = get_all_sources()
if sources:
    st.markdown('<span style="font-size:0.68rem;color:#64748b">Try: </span>', unsafe_allow_html=True)
    sugg_cols = st.columns(4)
    suggestions = [
        "What are the main topics?",
        "Summarize the key points",
        "What fees are mentioned?",
        "What are the requirements?"
    ]
    for i, sug in enumerate(suggestions):
        with sugg_cols[i]:
            if st.button(sug, key=f"sug_{i}", use_container_width=True):
                query = sug
                search_btn = True


# ─────────────────────────────────────────
# SEARCH EXECUTION
# ─────────────────────────────────────────
if (search_btn or query) and query and query != st.session_state.last_query:
    st.session_state.last_query = query

    if query not in st.session_state.query_history:
        st.session_state.query_history.append(query)

    with st.spinner(""):
        # Embed query
        query_emb = embed_query(query)

        # Retrieve from pgvector
        results = retrieve(query_emb, top_k=top_k, min_score=min_score)
        st.session_state.results = results


# ─────────────────────────────────────────
# RESULTS DISPLAY
# ─────────────────────────────────────────
if st.session_state.results or st.session_state.last_query:
    results = st.session_state.results
    query   = st.session_state.last_query

    st.markdown("---")

    # ── Metrics row ──
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-val">{len(results)}</div><div class="metric-label">Chunks Retrieved</div></div>', unsafe_allow_html=True)
    with m2:
        best = results[0]["score"] if results else 0
        st.markdown(f'<div class="metric-card"><div class="metric-val">{best:.3f}</div><div class="metric-label">Best Score</div></div>', unsafe_allow_html=True)
    with m3:
        avg_score = round(sum(r["score"] for r in results) / len(results), 3) if results else 0
        st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_score:.3f}</div><div class="metric-label">Avg Score</div></div>', unsafe_allow_html=True)
    with m4:
        total_chars = sum(len(r["text"]) for r in results)
        st.markdown(f'<div class="metric-card"><div class="metric-val">{total_chars}</div><div class="metric-label">Context Chars</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two column layout: Chunks + Charts ──
    col_chunks, col_charts = st.columns([3, 2])

    with col_chunks:
        st.markdown('<div class="section-header">Retrieved Chunks</div>', unsafe_allow_html=True)

        if not results:
            st.markdown("""
            <div style="background:#131c2e;border:1px solid #1e2d45;border-left:3px solid #ff6b35;padding:1rem">
                <span style="color:#ff6b35;font-size:0.8rem">NO CHUNKS RETRIEVED</span><br>
                <span style="color:#64748b;font-size:0.75rem">Try lowering the min score threshold or upload a document first.</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            for i, chunk in enumerate(results):
                render_chunk_card(chunk, i + 1, expanded=(i == 0))

    with col_charts:
        st.markdown('<div class="section-header">Vector Similarity Scores</div>', unsafe_allow_html=True)

        if results:
            fig_scores = build_score_chart(results)
            if fig_scores:
                st.plotly_chart(fig_scores, use_container_width=True, config={"displayModeBar": False})

            st.markdown('<div class="section-header" style="margin-top:0.5rem">Chunk Position in Document</div>', unsafe_allow_html=True)

            fig_overlap = build_overlap_chart(results)
            if fig_overlap:
                st.plotly_chart(fig_overlap, use_container_width=True, config={"displayModeBar": False})

            # Score breakdown table
            st.markdown('<div class="section-header" style="margin-top:0.5rem">Score Breakdown</div>', unsafe_allow_html=True)
            df = pd.DataFrame([{
                "Rank":   f"#{i+1}",
                "Score":  r["score"],
                "Chars":  len(r["text"]),
                "Index":  r["chunk_index"],
            } for i, r in enumerate(results)])

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Score": st.column_config.ProgressColumn(
                        "Score", min_value=0, max_value=1, format="%.4f"
                    )
                }
            )

    # ── Answer Generation ──
    st.markdown("---")
    st.markdown('<div class="section-header">LLM Answer Generation</div>', unsafe_allow_html=True)

    gen_col1, gen_col2 = st.columns([1, 5])
    with gen_col1:
        gen_btn = st.button("⚡ GENERATE\nANSWER", use_container_width=True)
    with gen_col2:
        st.markdown(f'<span style="font-size:0.75rem;color:#64748b">Will synthesize answer from {len(results)} retrieved chunks using Llama 3.3 70B via OpenRouter</span>', unsafe_allow_html=True)

    if gen_btn and results:
        st.markdown('<div class="answer-box"><div class="answer-label">▶ AI Response</div>', unsafe_allow_html=True)
        answer_placeholder = st.empty()
        full_answer = ""

        for token in generate_answer(query, results, stream=True):
            full_answer += token
            answer_placeholder.markdown(
                f'<div style="color:#e2e8f0;font-size:0.85rem;line-height:1.8;font-family:JetBrains Mono,monospace">{full_answer}▌</div>',
                unsafe_allow_html=True
            )

        answer_placeholder.markdown(
            f'<div style="color:#e2e8f0;font-size:0.85rem;line-height:1.8;font-family:JetBrains Mono,monospace">{full_answer}</div>',
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)
        st.session_state.answer = full_answer

    elif gen_btn and not results:
        st.warning("No chunks retrieved — cannot generate answer. Try a different query or lower the min score threshold.")

    elif st.session_state.answer and not gen_btn:
        st.markdown(f"""
        <div class="answer-box">
            <div class="answer-label">▶ Last Answer</div>
            <div style="color:#e2e8f0;font-size:0.85rem;line-height:1.8">{st.session_state.answer}</div>
        </div>
        """, unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;border:1px dashed #1e2d45;margin-top:1rem">
        <div style="font-family:'Syne',sans-serif;font-size:3rem;color:#1e2d45">🔬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.2rem;color:#2a3f5f;margin:0.5rem 0">Upload a PDF and start exploring</div>
        <div style="font-size:0.75rem;color:#1e2d45;letter-spacing:2px;text-transform:uppercase">
            chunk retrieval · vector scores · similarity visualization
        </div>
    </div>
    """, unsafe_allow_html=True)
