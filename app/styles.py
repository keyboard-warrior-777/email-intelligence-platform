"""
CSS injection and HTML component builders for the Streamlit UI.

Design philosophy:
    All styling is defined in ONE place (this file). When a recruiter
    asks "how did you achieve that polished look?", you can point to a
    single file that shows intentional design thinking.

    The CSS targets both Streamlit's native elements (using known class names)
    and our custom HTML components (using our own class names).

Color system (HSL-based for harmony):
    --accent:      hsl(244, 90%, 70%)  — #6C63FF  (purple-blue)
    --success:     hsl(122, 39%, 49%)  — #4CAF50  (green)
    --warning:     hsl(36,  100%, 50%) — #FF9800  (amber)
    --danger:      hsl(4,   90%, 58%)  — #F44336  (red)
    --bg-primary:  hsl(230, 17%, 8%)   — #0f1117  (near-black)
    --bg-card:     hsl(232, 24%, 15%)  — #1e2030  (card dark)
    --text-primary: hsl(0, 0%, 88%)   — #e0e0e0
    --text-muted:  hsl(207, 15%, 57%)  — #8899a6

Typography: Inter (Google Fonts) — used in top SaaS products.
"""

from __future__ import annotations

import streamlit as st

# ─── Color Constants (shared with charts.py) ─────────────────────────────────

ACCENT = "#6C63FF"
SUCCESS = "#4CAF50"
WARNING = "#FF9800"
DANGER = "#F44336"
BG_PRIMARY = "#0f1117"
BG_CARD = "#1e2030"
BG_CARD_2 = "#252840"
TEXT_PRIMARY = "#e0e0e0"
TEXT_MUTED = "#8899a6"

RISK_COLORS = {
    "Low": SUCCESS,
    "Medium": WARNING,
    "High": DANGER,
}

_CSS = """
<style>
/* ─── Google Fonts ────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ─── Global Reset ───────────────────────────────────────────────────── */
*, *::before, *::after {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ─── Main Background ────────────────────────────────────────────────── */
.stApp {
    background: linear-gradient(160deg, #0a0b14 0%, #0f1117 50%, #111622 100%);
}

/* ─── Remove default padding ─────────────────────────────────────────── */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1300px;
}

/* ─── Sidebar ────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12141f 0%, #0f1117 100%);
    border-right: 1px solid #1e2040;
}
section[data-testid="stSidebar"] .stRadio label {
    font-size: 0.92rem !important;
    color: #c0c8e0 !important;
    padding: 6px 0 !important;
    transition: color 0.15s;
}
section[data-testid="stSidebar"] .stRadio label:hover {
    color: #6C63FF !important;
}

/* ─── Streamlit native elements ──────────────────────────────────────── */
h1, h2, h3 { color: #e8eaf6 !important; }
.stTextArea textarea {
    background: #1a1c2e !important;
    border: 1px solid #3a3d5c !important;
    color: #e0e0e0 !important;
    border-radius: 10px !important;
    font-size: 0.9rem !important;
}
.stTextArea textarea:focus {
    border-color: #6C63FF !important;
    box-shadow: 0 0 0 2px rgba(108,99,255,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #6C63FF, #5546f5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 28px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(108,99,255,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(108,99,255,0.45) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ─── Metric (Streamlit native) ──────────────────────────────────────── */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2030, #252840) !important;
    border: 1px solid rgba(108,99,255,0.18) !important;
    border-radius: 14px !important;
    padding: 18px 16px !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25) !important;
}
div[data-testid="metric-container"] label {
    color: #8899a6 !important;
    font-size: 0.78rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 2rem !important;
    font-weight: 700 !important;
    color: #6C63FF !important;
}

/* ─── Dataframe / Tables ─────────────────────────────────────────────── */
.stDataFrame { border-radius: 12px; overflow: hidden; }
.stDataFrame thead tr th {
    background: #1e2030 !important;
    color: #8899a6 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

/* ─── Expander ───────────────────────────────────────────────────────── */
details {
    background: #1a1c2e !important;
    border: 1px solid #2a2d4a !important;
    border-radius: 10px !important;
    padding: 4px 0 !important;
}
details summary { color: #c0c8e0 !important; font-weight: 500 !important; }

/* ─── Tabs ───────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: transparent;
    border-bottom: 1px solid #2a2d4a;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    color: #8899a6 !important;
    font-size: 0.88rem !important;
    padding: 8px 18px !important;
    background: transparent !important;
    border: none !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(108,99,255,0.05)) !important;
    color: #6C63FF !important;
    border-bottom: 2px solid #6C63FF !important;
}

/* ─── Info / Warning / Error boxes ──────────────────────────────────── */
.stAlert {
    border-radius: 10px !important;
    border-left-width: 4px !important;
}

/* ─── File uploader ──────────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: #1a1c2e !important;
    border: 2px dashed #3a3d5c !important;
    border-radius: 12px !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #6C63FF !important;
}

/* ─── Custom Components ──────────────────────────────────────────────── */

/* Page header */
.page-header {
    background: linear-gradient(135deg, rgba(108,99,255,0.1), rgba(85,70,245,0.05));
    border: 1px solid rgba(108,99,255,0.2);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 28px;
}
.page-header h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #e8eaf6, #6C63FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 8px 0 !important;
}
.page-header p {
    color: #8899a6;
    font-size: 1rem;
    margin: 0;
}

/* Health report card */
.health-report {
    background: linear-gradient(135deg, #1a1c2e 0%, #1e2030 100%);
    border: 1px solid rgba(108,99,255,0.25);
    border-radius: 16px;
    padding: 28px;
    margin: 12px 0;
}

/* Prediction display */
.prediction-spam {
    font-size: 2.2rem;
    font-weight: 800;
    color: #F44336;
    text-shadow: 0 0 24px rgba(244,67,54,0.4);
    letter-spacing: 0.04em;
}
.prediction-ham {
    font-size: 2.2rem;
    font-weight: 800;
    color: #4CAF50;
    text-shadow: 0 0 24px rgba(76,175,80,0.4);
    letter-spacing: 0.04em;
}

/* Risk badge */
.risk-badge {
    display: inline-block;
    padding: 5px 18px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.88rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}
.risk-high  { background:rgba(244,67,54,0.15);  color:#F44336; border:1px solid rgba(244,67,54,0.4);  }
.risk-medium{ background:rgba(255,152,0,0.15);  color:#FF9800; border:1px solid rgba(255,152,0,0.4);  }
.risk-low   { background:rgba(76,175,80,0.15);  color:#4CAF50; border:1px solid rgba(76,175,80,0.4);  }

/* Stat pill */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 12px;
    margin: 16px 0;
}
.stat-pill {
    background: linear-gradient(135deg, #1a1c2e, #1e2030);
    border: 1px solid #2a2d4a;
    border-radius: 10px;
    padding: 14px 12px;
    text-align: center;
    transition: border-color 0.2s, transform 0.15s;
}
.stat-pill:hover {
    border-color: rgba(108,99,255,0.4);
    transform: translateY(-1px);
}
.stat-value { font-size: 1.5rem; font-weight: 700; color: #6C63FF; display: block; }
.stat-label { font-size: 0.72rem; color: #8899a6; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; display: block; }

/* Reason item */
.reason-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 10px 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    color: #c0c8e0;
    font-size: 0.9rem;
}
.reason-icon { font-size: 1rem; flex-shrink: 0; margin-top: 1px; }

/* Highlighted words */
.spam-word {
    background: rgba(244,67,54,0.22);
    border-radius: 4px;
    padding: 1px 5px;
    color: #ff8a80;
    font-weight: 600;
    border-bottom: 2px solid rgba(244,67,54,0.5);
}
.ham-word {
    background: rgba(76,175,80,0.18);
    border-radius: 4px;
    padding: 1px 5px;
    color: #a5d6a7;
    font-weight: 500;
    border-bottom: 2px solid rgba(76,175,80,0.4);
}

/* Section header with left accent */
.section-header {
    font-size: 1.15rem;
    font-weight: 700;
    color: #e8eaf6;
    border-left: 3px solid #6C63FF;
    padding-left: 12px;
    margin: 28px 0 16px 0;
    letter-spacing: 0.01em;
}

/* Info card (About page) */
.info-card {
    background: linear-gradient(135deg, #1e2030, #252840);
    border: 1px solid #3a3d5c;
    border-radius: 14px;
    padding: 22px 24px;
    margin: 10px 0;
    transition: border-color 0.2s, transform 0.15s;
}
.info-card:hover {
    border-color: rgba(108,99,255,0.4);
    transform: translateY(-1px);
}
.info-card h3 { color: #6C63FF !important; margin: 0 0 8px 0 !important; font-size: 1rem !important; }
.info-card p  { color: #a0aaba !important; margin: 0 !important; font-size: 0.88rem !important; line-height: 1.6 !important; }

/* Status dot */
.status-dot {
    display: inline-block;
    width: 9px; height: 9px;
    border-radius: 50%;
    margin-right: 7px;
    vertical-align: middle;
}
.status-online  { background: #4CAF50; box-shadow: 0 0 8px rgba(76,175,80,0.6); animation: pulse-green 2s infinite; }
.status-offline { background: #F44336; }
@keyframes pulse-green {
    0%, 100% { box-shadow: 0 0 6px rgba(76,175,80,0.6); }
    50%       { box-shadow: 0 0 12px rgba(76,175,80,0.9); }
}

/* Model comparison table */
.model-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.model-table th {
    background: #1a1c2e;
    color: #8899a6;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    padding: 12px 16px;
    text-align: left;
    border-bottom: 1px solid #2a2d4a;
}
.model-table td {
    padding: 11px 16px;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    color: #c0c8e0;
}
.model-table tr:hover td { background: rgba(108,99,255,0.05); }
.model-table .best-row td { background: rgba(108,99,255,0.08); }

/* LIME word table */
.word-importance-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
}
.word-importance-table td { padding: 8px 12px; border-bottom: 1px solid rgba(255,255,255,0.04); }
.word-bar-spam { background: linear-gradient(90deg, rgba(244,67,54,0.4), transparent); border-radius: 3px; height: 6px; }
.word-bar-ham  { background: linear-gradient(90deg, rgba(76,175,80,0.4), transparent); border-radius: 3px; height: 6px; }

/* Tech badge */
.tech-badge {
    display: inline-block;
    background: rgba(108,99,255,0.12);
    border: 1px solid rgba(108,99,255,0.3);
    color: #a0a8ff;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 3px;
}
</style>
"""


def inject_css() -> None:
    """Inject all custom CSS into the Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


# ─── HTML Component Builders ──────────────────────────────────────────────────


def page_header(title: str, subtitle: str) -> None:
    """Render the top page header with gradient title."""
    st.markdown(
        f'<div class="page-header"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section_header(text: str) -> None:
    """Render a section label with left accent bar."""
    st.markdown(
        f'<div class="section-header">{text}</div>',
        unsafe_allow_html=True,
    )


def risk_badge(risk_level: str) -> str:
    """Return HTML string for a color-coded risk badge."""
    cls = f"risk-{risk_level.lower()}"
    return f'<span class="risk-badge {cls}">{risk_level} Risk</span>'


def prediction_label(label: str) -> None:
    """Render the large prediction label (SPAM/HAM) with glow effect."""
    cls = "prediction-spam" if label == "spam" else "prediction-ham"
    icon = "🚨" if label == "spam" else "✅"
    st.markdown(
        f'<div class="{cls}">{icon} {label.upper()}</div>',
        unsafe_allow_html=True,
    )


def stat_grid(stats: dict) -> None:
    """
    Render email statistics as a responsive grid of stat pills.

    Args:
        stats: Dict of {label: value} pairs for display.
    """
    pills_html = "".join(
        f'<div class="stat-pill">'
        f'<span class="stat-value">{value}</span>'
        f'<span class="stat-label">{label}</span>'
        f"</div>"
        for label, value in stats.items()
    )
    st.markdown(
        f'<div class="stat-grid">{pills_html}</div>',
        unsafe_allow_html=True,
    )


def reason_list(reasons: list[str], is_spam: bool) -> None:
    """Render prediction reasons as a styled list with icons."""
    if not reasons:
        return
    icon = "⚠️" if is_spam else "✓"
    items = "".join(
        f'<div class="reason-item">'
        f'<span class="reason-icon">{icon}</span>'
        f"<span>{r}</span>"
        f"</div>"
        for r in reasons
    )
    st.markdown(items, unsafe_allow_html=True)


def highlight_email_text(text: str, word_weights: dict[str, float]) -> str:
    """
    Wrap spam/ham indicator words in colored HTML spans.

    Args:
        text:         Raw email text.
        word_weights: Dict of {word: importance_score} from LIME.
                      Positive score → spam indicator (red highlight).
                      Negative score → ham indicator (green highlight).

    Returns:
        HTML string with highlighted words, safe for st.markdown().
    """
    import html
    import re

    safe_text = html.escape(text)

    for word, score in sorted(word_weights.items(), key=lambda x: -abs(x[1])):
        if abs(score) < 0.01:
            continue
        css_class = "spam-word" if score > 0 else "ham-word"
        safe_word = html.escape(word)
        # Case-insensitive whole-word replacement
        pattern = re.compile(rf"\b({re.escape(safe_word)})\b", re.IGNORECASE)
        replacement = rf'<span class="{css_class}">\1</span>'
        safe_text = pattern.sub(replacement, safe_text, count=3)

    return f'<div style="background:#1a1c2e;border:1px solid #2a2d4a;border-radius:10px;padding:18px;font-size:0.88rem;line-height:1.75;color:#c0c8e0;white-space:pre-wrap;max-height:350px;overflow-y:auto;">{safe_text}</div>'


def model_not_trained() -> None:
    """Show a styled 'model not trained' error with setup instructions."""
    st.markdown(
        """
        <div style="background:rgba(244,67,54,0.08);border:1px solid rgba(244,67,54,0.3);
        border-radius:14px;padding:28px;margin:20px 0;text-align:center;">
        <div style="font-size:2.5rem;margin-bottom:12px;">🤖</div>
        <h3 style="color:#F44336;margin:0 0 10px 0;">No Trained Model Found</h3>
        <p style="color:#a0aaba;margin-bottom:20px;">
            The model hasn't been trained yet. Follow the steps below to get started.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(
        "# Step 1: Add your dataset\n"
        "# Download from: https://www.kaggle.com/datasets/balaka18/email-spam-classification\n"
        "# Place at: data/raw/spam.csv\n\n"
        "# Step 2: Train all models\n"
        "python scripts/train.py\n\n"
        "# Step 3: Evaluate and generate dashboard data\n"
        "python scripts/evaluate.py\n\n"
        "# Step 4: Launch the app (you're already here!)\n"
        "python -m streamlit run app/streamlit_app.py",
        language="bash",
    )


def status_indicator(is_online: bool, label: str) -> str:
    """Return HTML for an animated status indicator dot."""
    cls = "status-online" if is_online else "status-offline"
    return (
        f'<span class="status-dot {cls}"></span>'
        f'<span style="color:{"#4CAF50" if is_online else "#F44336"};'
        f'font-size:0.85rem;font-weight:500;">{label}</span>'
    )


def tech_badges(technologies: list[str]) -> None:
    """Render a row of technology badge pills."""
    badges = "".join(f'<span class="tech-badge">{tech}</span>' for tech in technologies)
    st.markdown(badges, unsafe_allow_html=True)
