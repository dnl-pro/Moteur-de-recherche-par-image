"""
app.py — Moteur de Recherche Visuel · Application Streamlit

Lancement :
    streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import base64
import io
import time

import config
from src.searcher import VisualSearchEngine

# ─────────────────────────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Visual Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CSS PERSONNALISÉ
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Variables ─────────────────────────────────────── */
:root {
    --bg-main     : #0a0a0f;
    --bg-card     : #13131a;
    --bg-card2    : #1a1a24;
    --accent      : #6366f1;
    --accent-soft : #818cf8;
    --accent-glow : rgba(99,102,241,0.15);
    --green       : #22d3a0;
    --red         : #f87171;
    --text-main   : #e2e8f0;
    --text-muted  : #64748b;
    --border      : rgba(99,102,241,0.2);
    --radius      : 14px;
}

/* ── Base ──────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg-main);
    color: var(--text-main);
}
.stApp { background: var(--bg-main); }

/* ── Header principal ──────────────────────────────── */
.app-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.app-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #a78bfa, #22d3a0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin: 0;
}
.app-subtitle {
    color: var(--text-muted);
    font-size: 1rem;
    margin-top: 0.4rem;
    font-weight: 300;
    letter-spacing: 0.5px;
}

/* ── Cards ─────────────────────────────────────────── */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1.2rem;
}
.card-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 2px;
    color: var(--accent-soft);
    text-transform: uppercase;
    margin-bottom: 1rem;
}

/* ── Image requête ─────────────────────────────────── */
.query-frame {
    border: 2px solid var(--accent);
    border-radius: var(--radius);
    box-shadow: 0 0 24px var(--accent-glow);
    overflow: hidden;
}
.query-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 2px;
    color: var(--accent-soft);
    text-transform: uppercase;
    text-align: center;
    margin-top: 0.6rem;
}

/* ── Résultats ─────────────────────────────────────── */
.result-item {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.result-item:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
}
.result-meta {
    padding: 0.55rem 0.7rem;
    background: var(--bg-card);
}
.result-rank {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--text-muted);
}
.result-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-main);
    margin: 1px 0;
}
.score-bar-wrap {
    height: 3px;
    background: rgba(255,255,255,0.07);
    border-radius: 2px;
    margin-top: 4px;
    overflow: hidden;
}
.score-bar {
    height: 100%;
    border-radius: 2px;
    transition: width 0.6s ease;
}

/* ── Badge de score ────────────────────────────────── */
.badge {
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    padding: 2px 7px;
    border-radius: 20px;
    margin-top: 2px;
}
.badge-high { background: rgba(34,211,160,0.15); color: #22d3a0; }
.badge-mid  { background: rgba(251,191,36,0.15);  color: #fbbf24; }
.badge-low  { background: rgba(248,113,113,0.15); color: #f87171; }

/* ── Sidebar ───────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-main) !important; }

/* ── Stat box ──────────────────────────────────────── */
.stat-box {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.7rem;
    text-align: center;
}
.stat-value {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent-soft);
}
.stat-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 2px;
    letter-spacing: 0.5px;
}

/* ── Tabs ──────────────────────────────────────────── */
[data-testid="stTabs"] button {
    font-family: 'Space Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 1px !important;
}

/* ── Divider ───────────────────────────────────────── */
.divider {
    height: 1px;
    background: var(--border);
    margin: 1.5rem 0;
}

/* ── Timing badge ──────────────────────────────────── */
.timing {
    font-family: 'Space Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-muted);
    text-align: right;
    margin-top: -0.5rem;
    margin-bottom: 1rem;
}

/* ── Boutons ───────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #818cf8) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Upload zone ───────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--bg-card2) !important;
    border: 1px dashed var(--border) !important;
    border-radius: var(--radius) !important;
}

/* ── Slider ────────────────────────────────────────── */
[data-testid="stSlider"] > div > div > div {
    background: var(--accent) !important;
}

/* ── Scrollbar ─────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg-main); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# FONCTIONS UTILITAIRES
# ─────────────────────────────────────────────────────────────────
def image_to_base64(img: Image.Image, max_size: int = 400) -> str:
    """Convertit une PIL Image en base64 pour l'affichage HTML."""
    img = img.copy()
    img.thumbnail((max_size, max_size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def score_badge(score: float) -> str:
    """Retourne le HTML d'un badge coloré selon le score."""
    if score >= 0.75:
        cls, txt = "badge-high", f"▲ {score:.3f}"
    elif score >= 0.55:
        cls, txt = "badge-mid",  f"◆ {score:.3f}"
    else:
        cls, txt = "badge-low",  f"▼ {score:.3f}"
    return f'<span class="badge {cls}">{txt}</span>'


def score_bar_color(score: float) -> str:
    """Retourne la couleur de la barre de score."""
    if score >= 0.75: return "#22d3a0"
    if score >= 0.55: return "#fbbf24"
    return "#f87171"


def render_result_card(col, result_row: pd.Series, query_label: str):
    """Affiche une carte résultat dans une colonne Streamlit."""
    with col:
        try:
            img = Image.open(result_row["path"]).convert("RGB")
            b64 = image_to_base64(img)
            correct = result_row["label"] == query_label
            border_color = "#22d3a0" if correct else "rgba(99,102,241,0.3)"
            img_html = f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;display:block;border-radius:10px 10px 0 0;">'
        except Exception:
            img_html = '<div style="height:160px;background:#1a1a24;border-radius:10px 10px 0 0;"></div>'
            correct  = False
            border_color = "rgba(99,102,241,0.2)"

        score      = result_row["score"]
        bar_color  = score_bar_color(score)
        bar_width  = int(score * 100)

        st.markdown(f"""
        <div class="result-item" style="border-color:{border_color}">
            {img_html}
            <div class="result-meta">
                <div class="result-rank">#{result_row['rank']}</div>
                <div class="result-label">{result_row['label']}</div>
                {score_badge(score)}
                <div class="score-bar-wrap">
                    <div class="score-bar"
                         style="width:{bar_width}%;background:{bar_color}">
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CHARGEMENT DU MOTEUR (mis en cache)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_engine() -> VisualSearchEngine:
    engine = VisualSearchEngine()
    engine.load()
    return engine


@st.cache_data(show_spinner=False)
def load_metadata() -> pd.DataFrame:
    return pd.read_csv(config.METADATA_FILE)


# ─────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <p class="app-title">🔍 Visual Search Engine</p>
    <p class="app-subtitle">
        Clothing Dataset · ResNet50 · FAISS IndexFlatIP · Similarité cosinus
    </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CHARGEMENT
# ─────────────────────────────────────────────────────────────────
with st.spinner("Chargement du moteur de recherche…"):
    try:
        engine   = load_engine()
        metadata = load_metadata()
        loaded   = True
    except Exception as e:
        st.error(f"❌ Erreur au chargement : {e}")
        st.info(
            "Assure-toi d'avoir exécuté **02_encoding.py** et "
            "**03_search_eval.py** jusqu'à la fin."
        )
        loaded = False
        st.stop()


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <p style="font-family:'Space Mono',monospace;font-size:0.7rem;
              letter-spacing:2px;color:#818cf8;text-transform:uppercase;
              margin-bottom:1rem">Paramètres</p>
    """, unsafe_allow_html=True)

    top_k = st.slider("Nombre de résultats (K)", 1, 16, 8, 1)

    classes      = sorted(metadata["label"].unique())
    filter_class = st.selectbox(
        "Filtrer la requête par classe",
        ["Toutes les classes"] + classes,
    )

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Stats du dataset ──────────────────────────────────────
    st.markdown("""
    <p style="font-family:'Space Mono',monospace;font-size:0.7rem;
              letter-spacing:2px;color:#818cf8;text-transform:uppercase;
              margin-bottom:0.8rem">Dataset</p>
    """, unsafe_allow_html=True)

    n_images  = len(metadata)
    n_classes = metadata["label"].nunique()
    emb_size  = config.EMBEDDINGS_FILE.stat().st_size / 1e6

    for val, lbl in [
        (f"{n_images:,}", "images indexées"),
        (str(n_classes),  "classes"),
        (f"{emb_size:.0f} MB", "embeddings"),
        ("2048D", "dimension vecteur"),
    ]:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-value">{val}</div>
            <div class="stat-label">{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Info modèle ───────────────────────────────────────────
    st.markdown("""
    <p style="font-family:'Space Mono',monospace;font-size:0.7rem;
              letter-spacing:2px;color:#818cf8;text-transform:uppercase;
              margin-bottom:0.8rem">Modèle</p>
    <div style="font-size:0.8rem;color:#94a3b8;line-height:1.9">
        🏗️ ResNet50<br>
        📦 ImageNet (pré-entraîné)<br>
        📐 Normalisation L2<br>
        ⚡ FAISS IndexFlatIP<br>
        📏 Similarité cosinus
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CONTENU PRINCIPAL
# ─────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📤  UPLOAD UNE IMAGE", "🎲  IMAGE DU DATASET"])


# ════════════════════════════════════════════════════════════════
# TAB 1 — Upload
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<p class="card-title">Image requête</p>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Dépose une image de vêtement",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded:
        query_img = Image.open(uploaded).convert("RGB")

        col_q, col_spacer = st.columns([1, 3])
        with col_q:
            b64_q = image_to_base64(query_img, max_size=300)
            st.markdown(f"""
            <div class="query-frame">
                <img src="data:image/jpeg;base64,{b64_q}"
                     style="width:100%;display:block;">
            </div>
            <p class="query-label">requête</p>
            """, unsafe_allow_html=True)

        # Recherche
        t0      = time.time()
        results = engine.search(query_img, top_k=top_k, exclude_self=False)
        elapsed = (time.time() - t0) * 1000

        st.markdown(f"""
        <div class="divider"></div>
        <p class="timing">⚡ {elapsed:.1f} ms · {len(results)} résultats</p>
        """, unsafe_allow_html=True)

        st.markdown('<p class="card-title">Résultats similaires</p>',
                    unsafe_allow_html=True)

        n_cols = min(top_k, 4)
        for row_start in range(0, len(results), n_cols):
            cols = st.columns(n_cols)
            for ci, ri in enumerate(range(row_start, min(row_start + n_cols,
                                                          len(results)))):
                render_result_card(
                    cols[ci],
                    results.iloc[ri],
                    query_label="",   # pas de vrai label pour upload externe
                )


# ════════════════════════════════════════════════════════════════
# TAB 2 — Image du dataset
# ════════════════════════════════════════════════════════════════
with tab2:

    # Filtrage par classe
    if filter_class == "Toutes les classes":
        pool = metadata
    else:
        pool = metadata[metadata["label"] == filter_class]

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("🎲 Nouvelle requête aléatoire"):
            st.session_state["random_idx"] = int(
                np.random.choice(len(pool))
            )

    # Initialisation
    if "random_idx" not in st.session_state:
        st.session_state["random_idx"] = int(np.random.choice(len(pool)))

    idx_safe   = st.session_state["random_idx"] % len(pool)
    query_row  = pool.iloc[idx_safe]
    query_path = query_row["path"]
    query_lbl  = query_row["label"]

    with col_info:
        st.markdown(f"""
        <div style="padding:0.6rem 1rem;background:var(--bg-card2);
                    border:1px solid var(--border);border-radius:8px;
                    margin-top:0.3rem">
            <span style="font-family:'Space Mono',monospace;
                         font-size:0.7rem;color:#818cf8">CLASSE · </span>
            <span style="font-weight:600;color:#e2e8f0">{query_lbl}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ── Layout : requête | résultats ──────────────────────────
    col_left, col_right = st.columns([1, 3.8])

    with col_left:
        try:
            qimg  = Image.open(query_path).convert("RGB")
            b64_q = image_to_base64(qimg, max_size=300)
            st.markdown(f"""
            <div class="query-frame">
                <img src="data:image/jpeg;base64,{b64_q}"
                     style="width:100%;display:block;">
            </div>
            <p class="query-label">requête · {query_lbl}</p>
            """, unsafe_allow_html=True)
        except Exception:
            st.warning("Image introuvable.")

    with col_right:
        # Recherche
        t0      = time.time()
        results = engine.search(query_path, top_k=top_k, exclude_self=True)
        elapsed = (time.time() - t0) * 1000

        st.markdown(f"""
        <p class="timing">⚡ {elapsed:.1f} ms · {len(results)} résultats</p>
        """, unsafe_allow_html=True)

        n_cols = 4
        for row_start in range(0, len(results), n_cols):
            cols = st.columns(n_cols)
            for ci, ri in enumerate(range(row_start,
                                          min(row_start + n_cols,
                                              len(results)))):
                render_result_card(cols[ci], results.iloc[ri], query_lbl)

    # ── Distribution des résultats ────────────────────────────
    if not results.empty:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        label_counts = results["label"].value_counts().reset_index()
        label_counts.columns = ["Classe", "Occurrences"]

        col_chart, col_table = st.columns([1, 1])

        with col_chart:
            st.markdown('<p class="card-title">Répartition des classes retournées</p>',
                        unsafe_allow_html=True)
            import matplotlib.pyplot as plt
            import matplotlib
            matplotlib.rcParams["font.family"] = "monospace"

            fig, ax = plt.subplots(figsize=(5, 2.8))
            fig.patch.set_facecolor("#13131a")
            ax.set_facecolor("#13131a")

            colors = ["#6366f1" if c == query_lbl else "#1e293b"
                      for c in label_counts["Classe"]]
            bars = ax.barh(label_counts["Classe"],
                           label_counts["Occurrences"],
                           color=colors, edgecolor="none", height=0.6)
            ax.bar_label(bars, padding=4,
                         color="#94a3b8", fontsize=8)
            ax.tick_params(colors="#94a3b8", labelsize=8)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel("Occurrences", color="#64748b", fontsize=8)
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with col_table:
            st.markdown('<p class="card-title">Scores détaillés</p>',
                        unsafe_allow_html=True)
            display_df = results[["rank", "label", "score"]].copy()
            display_df["score"] = display_df["score"].apply(
                lambda x: f"{x:.4f}"
            )
            display_df.columns = ["#", "Classe", "Score cosinus"]
            st.dataframe(
                display_df,
                hide_index=True,
                use_container_width=True,
                height=min(38 * len(display_df) + 38, 340),
            )
