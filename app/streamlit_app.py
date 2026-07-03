"""
Email Intelligence Platform â€” Streamlit Application
====================================================

A professional AI SaaS-style dashboard for email spam classification.

6 Pages:
    ðŸ  Home            â€” KPI dashboard, model summary, system status
    ðŸ“§ Email Analyzer  â€” Single email analysis with full health report
    ðŸ“‚ Batch Analysis  â€” CSV upload and bulk classification
    ðŸ“Š Analytics       â€” Interactive Plotly evaluation charts
    ðŸ” Explainability  â€” LIME word-level explanations
    â„¹ï¸ About           â€” Architecture, features, and references

Run from the project root:
    python -m streamlit run app/streamlit_app.py

Architecture note:
    All ML computation is offline (scripts/train.py, scripts/evaluate.py).
    This app is a PURE PRESENTATION LAYER that reads pre-computed JSON files.
    The only live ML that happens here is single-email prediction (~10ms)
    and optional LIME explanation (~3s).

    Pre-computed at training time â†’ loaded at startup with @st.cache_data:
        reports/model_metadata.json
        reports/metrics_summary.json
        reports/roc_curve_data.json
        reports/pr_curve_data.json
        reports/confusion_matrix_data.json
        reports/feature_importance_data.json
        reports/ngram_data.json
        reports/sample_predictions.json
        reports/lime_examples.json

    Computed live in the app:
        - Single email prediction (via @st.cache_resource predictor)
        - Optional LIME explanation (2â€“4s, gated by checkbox)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# â”€â”€â”€ Path Setup â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Ensures both project root (src/) and app/ directory are importable.
_ROOT = Path(__file__).resolve().parent.parent
_APP = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_APP))

from charts import (  # noqa: E402
    confusion_heatmap,
    feature_importance_chart,
    lime_word_chart,
    model_comparison_chart,
    ngram_bar_chart,
    pr_curves_chart,
    probability_bars,
    roc_curves_chart,
    spam_gauge,
)
from styles import (  # noqa: E402
    RISK_COLORS,
    highlight_email_text,
    inject_css,
    model_not_trained,
    page_header,
    prediction_label,
    reason_list,
    risk_badge,
    section_header,
    stat_grid,
    status_indicator,
    tech_badges,
)

from src.config import PATHS  # noqa: E402
from src.explainer import EmailExplainer  # noqa: E402
from src.predictor import EmailPredictor  # noqa: E402

# â”€â”€â”€ Page Config (MUST be first Streamlit call) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

st.set_page_config(
    page_title="Email Intelligence Platform",
    page_icon="ðŸ“§",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/keyboard-warrior-777/email-intelligence-platform",
        "Report a bug": None,
        "About": "Email Intelligence Platform â€” An AI-powered spam analysis tool.",
    },
)

# â”€â”€â”€ Navigation Items â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_PAGES = [
    "ðŸ   Home",
    "ðŸ“§  Email Analyzer",
    "ðŸ“‚  Batch Analysis",
    "ðŸ“Š  Analytics",
    "ðŸ”  Explainability",
    "â„¹ï¸   About",
]


# â”€â”€â”€ Data Loading (Cached) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


@st.cache_resource(show_spinner="Loading model...")
def _get_predictor() -> EmailPredictor | None:
    """
    Load the trained pipeline once and cache it for the app lifetime.

    @st.cache_resource is for objects that are expensive to create and should
    be shared across all users and Streamlit reruns. The sklearn Pipeline
    (including TF-IDF vocabulary) takes ~500ms to load from disk.
    """
    try:
        return EmailPredictor().load()
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _get_explainer(num_features: int = 15, num_samples: int = 1500) -> EmailExplainer:
    """
    Create and cache a single LimeTextExplainer for the app lifetime.

    Why @st.cache_resource here?
        LimeTextExplainer construction is cheap, but the correct Streamlit
        pattern is to cache objects that are stateless and shared across reruns.
        Without caching, a new instance is created on every button click,
        which is wasteful and semantically incorrect â€” LIME is stateless
        between calls, so one instance is all that's needed.

    Returns:
        A cached EmailExplainer instance.
    """
    return EmailExplainer(num_features=num_features, num_samples=num_samples)


@st.cache_data(show_spinner=False)
def _load_all_data() -> dict[str, Any]:
    """
    Load all pre-computed JSON and Markdown artifacts from reports/.

    @st.cache_data is for serializable data (dicts, DataFrames) that should
    be recomputed only when inputs change. Since these files don't change
    during a session, this effectively caches them forever per session.
    """
    r = PATHS.reports

    def _j(name: str) -> dict | list | None:
        """Safely load a JSON file. Returns None if missing or invalid."""
        p = r / name
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _md(name: str) -> str | None:
        p = r / name
        return p.read_text(encoding="utf-8") if p.exists() else None

    return {
        "metadata": _j("model_metadata.json"),
        "metrics": _j("metrics_summary.json"),
        "roc": _j("roc_curve_data.json"),
        "pr": _j("pr_curve_data.json"),
        "confusion": _j("confusion_matrix_data.json"),
        "fi": _j("feature_importance_data.json"),
        "ngram": _j("ngram_data.json"),
        "cv": _j("cv_results.json"),
        "samples": _j("sample_predictions.json"),
        "lime": _j("lime_examples.json"),
        "summary": _md("model_summary.md"),
    }


# â”€â”€â”€ Session State â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _init_state() -> None:
    """Initialize session state keys once per session."""
    defaults = {
        "history": [],  # list[dict] â€” recent prediction records
        "last_result": None,  # PredictionResult from last single analysis
        "last_text": "",  # email text that produced last_result
        "batch_df": None,  # DataFrame with batch results
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# â”€â”€â”€ PAGE 1: Home Dashboard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_home(predictor: EmailPredictor | None, data: dict) -> None:
    """
    Purpose:
        The landing page sets the tone for the entire app. It answers
        the first question every user has: "Is this working?"

    Engineering decisions:
        - KPI cards use st.metric() with custom CSS overlay (no JS required)
        - Model status indicator uses CSS animation for the pulsing dot
        - The sample predictions table gives immediate visual proof the model works

    Interview note:
        "The Home Dashboard is designed for non-technical stakeholders â€”
        a manager or recruiter who clicks the link should immediately see
        green numbers and understand the model performs well."
    """
    page_header(
        "ðŸ“§ Email Intelligence Platform",
        "AI-powered spam detection with explainability, interactive analytics, and batch processing.",
    )

    meta = data.get("metadata")
    metrics_data = data.get("metrics")

    # â”€â”€ System Status Banner â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    model_ok = predictor is not None and meta is not None
    col_a, col_b, col_c = st.columns([2, 2, 2])

    with col_a:
        label = "Model Online" if model_ok else "Model Offline"
        st.markdown(
            f'<div style="background:#1a1c2e;border:1px solid #2a2d4a;border-radius:10px;'
            f'padding:14px 18px;">{status_indicator(model_ok, label)}</div>',
            unsafe_allow_html=True,
        )
    with col_b:
        alg = (
            meta["algorithm"][:45] + "â€¦"
            if meta and len(meta.get("algorithm", "")) > 45
            else (meta or {}).get("algorithm", "â€”")
        )
        st.markdown(
            f'<div style="background:#1a1c2e;border:1px solid #2a2d4a;border-radius:10px;'
            f'padding:14px 18px;font-size:0.85rem;color:#8899a6;">Algorithm: '
            f'<span style="color:#c0c8e0;">{alg}</span></div>',
            unsafe_allow_html=True,
        )
    with col_c:
        trained_on = meta.get("date_trained", "")[:10] if meta else "â€”"
        st.markdown(
            f'<div style="background:#1a1c2e;border:1px solid #2a2d4a;border-radius:10px;'
            f'padding:14px 18px;font-size:0.85rem;color:#8899a6;">Trained: '
            f'<span style="color:#c0c8e0;">{trained_on}</span></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    # â”€â”€ KPI Cards â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if meta and meta.get("performance"):
        perf = meta["performance"]
        test_n = meta.get("dataset", {}).get("test_samples", 0)
        ratio = meta.get("dataset", {}).get("test_size_ratio", 0.2)
        total = int(test_n / ratio) if ratio > 0 else test_n

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "ðŸŽ¯ Accuracy",
            f"{perf['accuracy']:.2%}",
            help="Fraction of all emails correctly classified.",
        )
        c2.metric(
            "ðŸ“Š F1-Weighted",
            f"{perf['f1_weighted']:.4f}",
            help="Harmonic mean of precision and recall, weighted by class size.",
        )
        c3.metric(
            "ðŸ“ˆ ROC-AUC",
            f"{perf['roc_auc']:.4f}",
            help="Area Under the ROC Curve. 1.0 = perfect, 0.5 = random.",
        )
        c4.metric(
            "ðŸ“ Dataset Size",
            f"{total:,}",
            help="Total emails in the training + test dataset.",
        )
    else:
        st.info("â„¹ï¸ Train and evaluate a model to see performance metrics here.")

    st.write("")

    # â”€â”€ Two-column layout: Model info | Quick-start â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    left, right = st.columns([3, 2], gap="large")

    with left:
        section_header("Model Comparison")
        if metrics_data and metrics_data.get("models"):
            models = metrics_data["models"]
            rows = []
            for m in sorted(models, key=lambda x: x["f1_weighted"], reverse=True):
                crown = " ðŸ†" if m["is_best"] else ""
                rows.append(
                    {
                        "Model": m["model_name"] + crown,
                        "Accuracy": f"{m['accuracy']:.4f}",
                        "F1": f"{m['f1_weighted']:.4f}",
                        "AUC": f"{m['roc_auc']:.4f}",
                    }
                )
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No evaluation data yet. Run: `python scripts/evaluate.py`")

    with right:
        section_header("Model Profile")
        if meta:
            st.markdown(
                f"""
                <div class="info-card">
                    <h3>Best Model</h3>
                    <p><strong style="color:#e0e0e0;">{meta['model_name']}</strong></p>
                    <p style="margin-top:8px;">{meta.get('why_chosen', '')[:160]}â€¦</p>
                    <hr style="border-color:#2a2d4a;margin:12px 0;">
                    <p>Vocabulary: <strong style="color:#6C63FF;">{meta.get('vocabulary_size', 0):,}</strong> terms</p>
                    <p>Features: <strong style="color:#6C63FF;">{meta.get('inference',{}).get('feature_dimensions', 0):,}</strong> dimensions</p>
                    <p>Latency: <strong style="color:#6C63FF;">{meta.get('inference',{}).get('prediction_latency_ms', 0):.1f} ms</strong></p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            model_not_trained()

    # â”€â”€ Sample Predictions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    samples_data = data.get("samples")
    if samples_data and samples_data.get("samples"):
        section_header("Sample Predictions from Test Set")
        samples = samples_data["samples"][:8]
        rows = []
        for s in samples:
            rows.append(
                {
                    "Label": "ðŸš¨ Spam" if s["true_label"] == "spam" else "âœ… Ham",
                    "Prediction": (
                        "ðŸš¨ Spam" if s["prediction"] == "spam" else "âœ… Ham"
                    ),
                    "Correct": "âœ“" if s["correct"] else "âœ—",
                    "Score": s["spam_score"],
                    "Confidence": f"{s['confidence']:.1%}",
                    "Preview": s["text_preview"][:80] + "â€¦",
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# â”€â”€â”€ PAGE 2: Email Analyzer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_analyzer(predictor: EmailPredictor | None, data: dict) -> None:
    """
    Purpose:
        The centerpiece of the application. Users paste or upload an email
        and receive an actionable, explainable classification result.

    Engineering decisions:
        - Input via two methods (text area + file upload) to accommodate different workflows
        - Session state preserves the last result across reruns without recomputing
        - LIME is gated behind a checkbox because it adds 2-4 seconds to response time
        - PredictionResult is a typed dataclass â€” IDE autocompletion while coding,
          no KeyError surprises in production

    Interview note:
        "The Email Health Report transforms a binary spam/ham label into
        actionable intelligence. This is the key differentiator from tutorial
        projects that just print 'Spam: True'."
    """
    page_header(
        "ðŸ“§ Email Analyzer",
        "Paste or upload an email to receive an instant AI-powered spam assessment.",
    )

    if predictor is None:
        model_not_trained()
        return

    # â”€â”€ Input Section â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Input Email")

    tab_paste, tab_upload, tab_sample = st.tabs(
        ["âœï¸ Paste Text", "ðŸ“Ž Upload .txt File", "ðŸ”– Try Sample"]
    )

    email_text = ""

    with tab_paste:
        email_text_input = st.text_area(
            "Paste email content here:",
            height=180,
            placeholder="Dear customer, you have WON a FREE iPhone! Click here to claim...",
            label_visibility="collapsed",
            key="paste_input",
        )
        if email_text_input.strip():
            email_text = email_text_input

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload a plain text (.txt) email file",
            type=["txt"],
            label_visibility="collapsed",
        )
        if uploaded:
            email_text = uploaded.read().decode("utf-8", errors="replace")
            st.success(
                f"âœ“ File loaded: {uploaded.name} ({len(email_text)} characters)"
            )

    with tab_sample:
        sample_choice = st.selectbox(
            "Choose a sample:",
            ["ðŸš¨ Spam â€” Lottery Win", "âœ… Ham â€” Work Meeting"],
            label_visibility="collapsed",
        )
        data.get("samples")
        if sample_choice.startswith("ðŸš¨"):
            email_text = (
                "CONGRATULATIONS! You have been SELECTED as our LUCKY WINNER!\n"
                "You have WON a FREE iPhone 15 Pro and $10,000 CASH PRIZE!!!\n\n"
                "Click here NOW to claim: http://win-free-prize-now.com/claim\n\n"
                "This is a LIMITED TIME OFFER! Act immediately!!!\n"
                "Call: 1-800-FREE-WIN | Email: claim@win-prizes-fast.net\n\n"
                "GUARANTEED DELIVERY! NO STRINGS ATTACHED! FREE FREE FREE!!!"
            )
        else:
            email_text = (
                "Hi Sarah,\n\nI hope you're doing well. Could you send me the updated "
                "quarterly report when you get a chance? I need to review the Q3 numbers "
                "before Thursday's presentation to the board.\n\n"
                "Also, can you confirm whether the team meeting next week has been moved "
                "to 3pm? I have a conflict with the 2pm slot.\n\n"
                "Thanks,\nMichael Chen\nSenior Product Manager"
            )
        if email_text:
            st.code(
                email_text[:200] + ("â€¦" if len(email_text) > 200 else ""),
                language=None,
            )

    st.write("")
    col_btn, col_lime = st.columns([2, 3])
    with col_btn:
        analyze_clicked = st.button(
            "ðŸ” Analyze Email", use_container_width=True, type="primary"
        )
    with col_lime:
        run_lime = st.checkbox(
            "ðŸ§  Generate Word-Level AI Explanation (LIME, ~3s extra)",
            value=False,
            help="LIME perturbs the email ~1500 times to identify which words most influenced the prediction.",
        )

    # â”€â”€ Analysis Result â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if analyze_clicked and email_text.strip():
        with st.spinner("Analyzing email..."):
            t0 = time.perf_counter()
            result = predictor.predict(email_text)
            elapsed_ms = (time.perf_counter() - t0) * 1000

        st.session_state.last_result = result
        st.session_state.last_text = email_text

        # Add to history and enforce configurable cap via APP.history_max_entries
        st.session_state.history.insert(
            0,
            {
                "label": result.label,
                "score": result.spam_score,
                "confidence": result.confidence,
                "preview": email_text[:60] + "...",
                "ms": round(elapsed_ms, 1),
            },
        )
        from src.config import APP

        st.session_state.history = st.session_state.history[: APP.history_max_entries]

    elif analyze_clicked:
        st.warning("âš ï¸ Please enter or upload email text before analyzing.")

    # â”€â”€ Display result if available â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    result = st.session_state.last_result
    email_text_display = st.session_state.last_text

    if result is not None:
        st.divider()
        section_header("Email Health Report")

        # â”€â”€ Top row: Prediction | Gauge | Probabilities â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        c1, c2, c3 = st.columns([1.2, 1.5, 1.5], gap="medium")

        with c1:
            st.markdown(
                "<div style='text-align:center;padding-top:30px;'>",
                unsafe_allow_html=True,
            )
            prediction_label(result.label)
            st.markdown(
                f"<div style='margin-top:12px;'>{risk_badge(result.risk_level)}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<p style='color:#8899a6;font-size:0.88rem;margin-top:10px;'>"
                f"Confidence: <strong style='color:#e0e0e0;'>{result.confidence:.1%}</strong></p>",
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            fig_gauge = spam_gauge(
                result.spam_score, RISK_COLORS.get(result.risk_level, "#6C63FF")
            )
            st.plotly_chart(
                fig_gauge, use_container_width=True, config={"displayModeBar": False}
            )

        with c3:
            st.markdown("<div style='padding-top:35px;'>", unsafe_allow_html=True)
            fig_prob = probability_bars(result.spam_probability, result.ham_probability)
            st.plotly_chart(
                fig_prob, use_container_width=True, config={"displayModeBar": False}
            )
            st.markdown("</div>", unsafe_allow_html=True)

        # â”€â”€ Reasons and Recommendations â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        left_col, right_col = st.columns(2, gap="large")

        with left_col:
            st.markdown(
                '<div class="section-header" style="margin-top:8px;">Why this prediction?</div>',
                unsafe_allow_html=True,
            )
            if result.reasons:
                reason_list(result.reasons, result.is_spam)
            else:
                st.markdown(
                    '<p style="color:#8899a6;">No specific patterns identified.</p>',
                    unsafe_allow_html=True,
                )

        with right_col:
            st.markdown(
                '<div class="section-header" style="margin-top:8px;">Recommendations</div>',
                unsafe_allow_html=True,
            )
            for rec in result.recommendations:
                icon = "ðŸ”´" if result.is_spam else "ðŸŸ¢"
                st.markdown(
                    f'<div style="display:flex;gap:10px;padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.04);'
                    f'color:#c0c8e0;font-size:0.88rem;">'
                    f"<span>{icon}</span><span>{rec}</span></div>",
                    unsafe_allow_html=True,
                )

        # â”€â”€ Email Statistics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        section_header("Email Statistics")
        s = result.email_stats
        reading_time = (
            f"{s['reading_time_seconds']}s"
            if s.get("reading_time_seconds", 0) < 60
            else f"{s['reading_time_seconds']//60}m {s['reading_time_seconds']%60}s"
        )
        stat_grid(
            {
                "Words": s.get("word_count", 0),
                "Characters": f"{s.get('char_count', 0):,}",
                "URLs": s.get("url_count", 0),
                "CAPS %": f"{s.get('caps_percentage', 0):.1f}%",
                "! Count": s.get("exclamation_count", 0),
                "? Count": s.get("question_count", 0),
                "Avg Word Len": s.get("avg_word_length", 0),
                "Reading Time": reading_time,
            }
        )

        # â”€â”€ LIME Word Highlighting â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if run_lime:
            section_header("Word-Level AI Explanation (LIME)")
            with st.spinner("ðŸ§  Running LIME explanation (~3 seconds)..."):
                try:
                    explainer = _get_explainer(num_features=15, num_samples=1500)
                    explanation = explainer.explain(email_text_display, predictor)

                    col_words, col_chart = st.columns([1.2, 1.5])

                    with col_words:
                        st.markdown("**Highlighted Email Text**")
                        st.markdown(
                            "ðŸ”´ = spam signal &nbsp;&nbsp; ðŸ”µ = legitimacy signal",
                            unsafe_allow_html=False,
                        )
                        highlighted = highlight_email_text(
                            email_text_display, explanation.all_word_weights
                        )
                        st.markdown(highlighted, unsafe_allow_html=True)

                    with col_chart:
                        all_words = explanation.top_spam_words + [
                            (w, -s) for w, s in explanation.top_ham_words
                        ]
                        if all_words:
                            fig_lime = lime_word_chart(
                                all_words, result.label.capitalize()
                            )
                            st.plotly_chart(
                                fig_lime,
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )

                    if explanation.explanation_text:
                        st.info(f"ðŸ’¡ {explanation.explanation_text}")

                except Exception as e:
                    st.error(f"LIME explanation failed: {e}")

        # â”€â”€ Inference time â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        history = st.session_state.history
        if history:
            st.markdown(
                f'<p style="color:#555;font-size:0.75rem;text-align:right;margin-top:8px;">'
                f'âš¡ Prediction in {history[0]["ms"]:.1f} ms</p>',
                unsafe_allow_html=True,
            )


# â”€â”€â”€ PAGE 3: Batch Analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_batch(predictor: EmailPredictor | None, data: dict) -> None:
    """
    Purpose:
        Processes an entire CSV file of emails in one operation.
        This demonstrates production-readiness â€” real spam filters process
        thousands of emails per hour, not one at a time.

    Engineering decisions:
        - Results stored in session_state.batch_df so the Download button
          works after classification without re-running predictions
        - Error handling per row (malformed emails don't crash the batch)
        - CSV download uses BytesIO for memory efficiency

    Interview note:
        "Batch analysis shows I can think beyond demo mode.
        A real deployment would call predictor.predict_batch() in a
        background worker and stream results â€” the same predict_batch()
        function exists in predictor.py."
    """
    page_header(
        "ðŸ“‚ Batch Email Analysis",
        "Upload a CSV file containing email texts to classify all of them at once.",
    )

    if predictor is None:
        model_not_trained()
        return

    # â”€â”€ Instructions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with st.expander("ðŸ“‹ How to use Batch Analysis", expanded=False):
        st.markdown("""
        **Required CSV format:**
        - Your CSV must contain a column with email text (any column name works)
        - Example columns: `email`, `text`, `message`, `body`, `content`
        - Other columns are preserved in the output

        **Download a sample CSV:**
        """)
        sample_csv = "email,sender\n"
        sample_csv += '"CONGRATULATIONS! You won a FREE iPhone!!! Click: http://win.com","promo@spam.net"\n'
        sample_csv += '"Hi team, please review the attached Q3 report before Thursday.","boss@company.com"\n'
        st.download_button(
            "â¬‡ï¸ Download Sample CSV",
            data=sample_csv,
            file_name="sample_emails.csv",
            mime="text/csv",
        )

    # â”€â”€ File Upload â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Upload CSV")
    uploaded = st.file_uploader(
        "Upload CSV file",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.session_state.batch_df = None
        return

    try:
        df = pd.read_csv(uploaded, encoding="latin-1")
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        return

    if df.empty:
        st.error("The uploaded CSV is empty.")
        return

    # â”€â”€ Column Selection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    st.write(f"**Preview:** {len(df):,} rows Ã— {len(df.columns)} columns")
    st.dataframe(df.head(3), use_container_width=True, hide_index=True)

    text_col = st.selectbox(
        "Select the column containing email text:",
        options=df.columns.tolist(),
        index=0,
    )

    col_btn, _ = st.columns([2, 4])
    with col_btn:
        classify_clicked = st.button(
            f"ðŸš€ Classify {min(len(df), 500):,} Emails",
            use_container_width=True,
            type="primary",
        )

    if len(df) > 500:
        st.info(
            f"â„¹ï¸ Large dataset detected ({len(df):,} rows). Only the first 500 emails will be classified."
        )

    # â”€â”€ Classification â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if classify_clicked:
        texts = df[text_col].fillna("").astype(str).head(500).tolist()

        progress_bar = st.progress(0, text="Classifying emails...")
        results_rows = []
        for i, text in enumerate(texts):
            try:
                r = predictor.predict(text) if text.strip() else None
            except Exception:
                r = None

            if r:
                results_rows.append(
                    {
                        "original_text": (
                            text[:100] + "â€¦" if len(text) > 100 else text
                        ),
                        "prediction": r.label.upper(),
                        "spam_score": r.spam_score,
                        "risk_level": r.risk_level,
                        "confidence": f"{r.confidence:.1%}",
                        "spam_prob": f"{r.spam_probability:.4f}",
                    }
                )
            else:
                results_rows.append(
                    {
                        "original_text": text[:100],
                        "prediction": "ERROR",
                        "spam_score": 0,
                        "risk_level": "â€”",
                        "confidence": "â€”",
                        "spam_prob": "â€”",
                    }
                )

            progress_bar.progress(
                (i + 1) / len(texts), text=f"Classifying email {i+1} of {len(texts)}..."
            )

        progress_bar.empty()
        st.session_state.batch_df = pd.DataFrame(results_rows)

    # â”€â”€ Display Results â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    batch_df = st.session_state.batch_df
    if batch_df is not None and not batch_df.empty:
        st.divider()
        n_spam = (batch_df["prediction"] == "SPAM").sum()
        n_ham = (batch_df["prediction"] == "HAM").sum()
        n_total = len(batch_df)

        section_header("Classification Results")

        c1, c2, c3 = st.columns(3)
        c1.metric("ðŸ“§ Total Emails", n_total)
        c2.metric("ðŸš¨ Spam Detected", n_spam, delta=f"{n_spam/n_total:.1%}")
        c3.metric("âœ… Ham (Legitimate)", n_ham, delta=f"{n_ham/n_total:.1%}")

        # Color-coded table
        def _style_row(row: pd.Series) -> list[str]:
            if row["prediction"] == "SPAM":
                return ["background-color: rgba(244,67,54,0.08)"] * len(row)
            elif row["prediction"] == "HAM":
                return ["background-color: rgba(76,175,80,0.06)"] * len(row)
            return [""] * len(row)

        st.dataframe(
            batch_df.style.apply(_style_row, axis=1),
            use_container_width=True,
            hide_index=True,
        )

        # Download
        csv_bytes = batch_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="â¬‡ï¸ Download Results as CSV",
            data=csv_bytes,
            file_name="spam_classification_results.csv",
            mime="text/csv",
            use_container_width=False,
        )


# â”€â”€â”€ PAGE 4: Analytics Dashboard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_analytics(data: dict) -> None:
    """
    Purpose:
        Full-depth evaluation metrics for technical stakeholders.
        This page demonstrates rigorous model evaluation beyond simple accuracy.

    Engineering decisions:
        - All charts are Plotly (interactive, hover-to-inspect)
        - Data loaded from pre-computed JSON (no ML at render time)
        - Tabs prevent visual overload â€” users navigate to what they need

    Interview note:
        "I chose to show both ROC and PR curves because ROC-AUC can be
        misleading on imbalanced datasets. The PR curve shows the true trade-off
        between catching spam (recall) and avoiding false positives (precision)."
    """
    page_header(
        "ðŸ“Š Analytics Dashboard",
        "Interactive evaluation charts for model performance, curves, features, and text statistics.",
    )

    tab_ov, tab_curves, tab_viz, tab_ngram = st.tabs(
        ["ðŸ“ˆ Overview", "ðŸ“‰ Curves", "ðŸŽ¨ Visualizations", "ðŸ”¤ N-gram Analysis"]
    )

    # â”€â”€ Tab 1: Overview â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_ov:
        metrics_data = data.get("metrics")
        if metrics_data and metrics_data.get("models"):
            fig = model_comparison_chart(metrics_data["models"])
            st.plotly_chart(fig, use_container_width=True)

            section_header("Detailed Metrics Table")
            rows = []
            for m in sorted(
                metrics_data["models"], key=lambda x: x["f1_weighted"], reverse=True
            ):
                rows.append(
                    {
                        "ðŸ¥‡": "ðŸ†" if m["is_best"] else "",
                        "Model": m["model_name"],
                        "Accuracy": f"{m['accuracy']:.4f}",
                        "F1-Weighted": f"{m['f1_weighted']:.4f}",
                        "F1-Spam": f"{m['f1_spam']:.4f}",
                        "Precision": f"{m['precision_weighted']:.4f}",
                        "Recall": f"{m['recall_weighted']:.4f}",
                        "ROC-AUC": f"{m['roc_auc']:.4f}",
                        "Avg Precision": f"{m['average_precision']:.4f}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Run `python scripts/evaluate.py` to generate analytics data.")

    # â”€â”€ Tab 2: Curves â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_curves:
        roc_data = data.get("roc")
        pr_data = data.get("pr")
        cm_data = data.get("confusion")

        if roc_data and pr_data:
            col_roc, col_pr = st.columns(2, gap="medium")
            with col_roc:
                st.plotly_chart(roc_curves_chart(roc_data), use_container_width=True)
            with col_pr:
                st.plotly_chart(pr_curves_chart(pr_data), use_container_width=True)

            with st.expander("â„¹ï¸ Interpreting ROC vs. PR Curves"):
                st.markdown("""
                **ROC Curve** â€” Receiver Operating Characteristic:
                - X-axis: False Positive Rate (ham emails incorrectly flagged as spam)
                - Y-axis: True Positive Rate (spam correctly caught)
                - AUC of 1.0 = perfect; 0.5 = random guess

                **Precision-Recall Curve** â€” Better for imbalanced datasets:
                - High Precision = few false alarms (ham flagged as spam)
                - High Recall = few missed spams
                - Average Precision (AP) summarizes the area under the curve

                **Why both?** On this dataset, the classes are imbalanced (more ham than spam).
                A high ROC-AUC can still coexist with poor precision on the minority (spam) class.
                The PR curve reveals this.
                """)
        else:
            st.info("No curve data found. Run `python scripts/evaluate.py`")

        if cm_data:
            section_header("Confusion Matrix")
            col_cm, col_exp = st.columns([1.5, 1])
            with col_cm:
                st.plotly_chart(confusion_heatmap(cm_data), use_container_width=True)
            with col_exp:
                raw = cm_data.get("matrix_raw", [[0, 0], [0, 0]])
                tn, fp, fn, tp = raw[0][0], raw[0][1], raw[1][0], raw[1][1]
                total = tn + fp + fn + tp
                st.markdown(
                    f"""
                <div class="info-card" style="margin-top:40px;">
                    <h3>Confusion Matrix Breakdown</h3>
                    <p><strong style="color:#4CAF50;">True Negative (TN): {tn:,}</strong><br>
                    Ham correctly identified as ham</p>
                    <p><strong style="color:#F44336;">False Positive (FP): {fp:,}</strong><br>
                    Ham incorrectly flagged as spam</p>
                    <p><strong style="color:#FF9800;">False Negative (FN): {fn:,}</strong><br>
                    Spam that slipped through</p>
                    <p><strong style="color:#4CAF50;">True Positive (TP): {tp:,}</strong><br>
                    Spam correctly caught</p>
                    <hr style="border-color:#2a2d4a;margin:10px 0;">
                    <p>Test set: <strong style="color:#6C63FF;">{total:,} emails</strong></p>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # â”€â”€ Tab 3: Visualizations â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_viz:
        fi_data = data.get("fi")
        if fi_data:
            section_header("Feature Importance")
            st.plotly_chart(feature_importance_chart(fi_data), use_container_width=True)
        else:
            st.info("No feature importance data. Run `python scripts/evaluate.py`")

        # Word cloud images (static, generated by evaluator)
        wc_spam = PATHS.plots / "spam_wordcloud.png"
        wc_ham = PATHS.plots / "ham_wordcloud.png"
        if wc_spam.exists() or wc_ham.exists():
            section_header("Word Clouds")
            col_wcs, col_wch = st.columns(2)
            if wc_spam.exists():
                with col_wcs:
                    st.image(
                        str(wc_spam),
                        caption="Spam Emails â€” Most Frequent Words",
                        use_container_width=True,
                    )
            if wc_ham.exists():
                with col_wch:
                    st.image(
                        str(wc_ham),
                        caption="Ham Emails â€” Most Frequent Words",
                        use_container_width=True,
                    )

    # â”€â”€ Tab 4: N-gram Analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_ngram:
        ngram_data = data.get("ngram")
        if not ngram_data:
            st.info("No n-gram data. Run `python scripts/evaluate.py`")
        else:
            class_choice = st.radio(
                "Show n-grams for:",
                ["Spam Emails", "Ham Emails"],
                horizontal=True,
                label_visibility="collapsed",
            )
            label_key = "spam" if class_choice == "Spam Emails" else "ham"
            color = "#F44336" if label_key == "spam" else "#4FC3F7"
            label_data = ngram_data.get(label_key, {})

            for ngram_type, title in [
                ("unigrams", f"Top Unigrams (Single Words) â€” {class_choice}"),
                ("bigrams", f"Top Bigrams (2-Word Phrases) â€” {class_choice}"),
                ("trigrams", f"Top Trigrams (3-Word Phrases) â€” {class_choice}"),
            ]:
                d = label_data.get(ngram_type, {})
                terms = d.get("terms", [])
                counts = d.get("counts", [])
                if terms:
                    fig = ngram_bar_chart(terms, counts, title, color)
                    st.plotly_chart(fig, use_container_width=True)


# â”€â”€â”€ PAGE 5: Explainability â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_explainability(predictor: EmailPredictor | None, data: dict) -> None:
    """
    Purpose:
        Dedicated page for LIME-based explainability.
        Shows PRE-COMPUTED examples (instant) and live analysis (optional).

    Engineering decisions:
        - Pre-computed examples from lime_examples.json load instantly
        - Live LIME uses the cached predictor but runs synchronously (~3s)
        - Word highlighting HTML is generated by styles.py's highlight_email_text()

    Interview note:
        "Explainability is not just a feature â€” it's a responsibility. GDPR
        Article 22 gives EU citizens the right to explanation for automated
        decisions. This page demonstrates I understand the ethical dimension
        of deploying ML systems."
    """
    page_header(
        "ðŸ” Explainability",
        "Understand WHY the model classified an email as spam or ham using LIME.",
    )

    # â”€â”€ What is LIME? â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with st.expander("ðŸ§¬ How does LIME work?", expanded=False):
        st.markdown("""
        **LIME â€” Local Interpretable Model-agnostic Explanations** (Ribeiro et al., 2016)

        The classification model is a "black box" â€” it takes an email and outputs a probability.
        LIME opens that black box for individual predictions using this approach:

        1. **Perturb** the input email by randomly removing words (~1,500 variants)
        2. **Query** the model for probability on each variant
        3. **Weight** variants by similarity to the original email
        4. **Fit** a simple linear model on these weighted examples
        5. **Read** the linear model's coefficients as word importance scores

        **Interpreting the results:**
        - ðŸ”´ **Red words** (positive coefficient) â†’ push the model toward SPAM
        - ðŸ”µ **Blue words** (negative coefficient) â†’ push the model toward HAM
        - Larger bars = stronger influence on the prediction

        > **Note:** LIME explanations are *local* approximations. They explain
        > a specific prediction, not the global behavior of the model.

        *Reference: Ribeiro et al. (2016). "Why Should I Trust You?": Explaining the
        Predictions of Any Classifier. KDD 2016. [arXiv:1602.04938](https://arxiv.org/abs/1602.04938)*
        """)

    tab_examples, tab_live = st.tabs(
        ["ðŸ“š Pre-computed Examples", "âš¡ Live Analysis"]
    )

    # â”€â”€ Tab 1: Pre-computed Examples â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_examples:
        lime_data = data.get("lime")
        if not lime_data or not lime_data.get("examples"):
            st.info(
                "No LIME examples found. Run `python scripts/evaluate.py` to generate them."
            )
        else:
            examples = lime_data["examples"]
            example_labels = [
                f"{'ðŸš¨ Spam' if e['label'] == 'spam' else 'âœ… Ham'} â€” Example {e['id']}"
                for e in examples
            ]
            selected_idx = st.selectbox(
                "Choose an example:",
                range(len(examples)),
                format_func=lambda i: example_labels[i],
            )
            ex = examples[selected_idx]

            st.divider()
            c_txt, c_chart = st.columns([1.2, 1.5], gap="large")

            with c_txt:
                section_header("Email Text")
                spam_words_dict = dict(ex.get("top_spam_words", []))
                ham_words_dict = {w: -s for w, s in ex.get("top_ham_words", [])}
                all_weights = {**spam_words_dict, **ham_words_dict}
                all_weights.update(ex.get("all_word_weights", {}))
                highlighted = highlight_email_text(ex["text"], all_weights)
                st.markdown(highlighted, unsafe_allow_html=True)

                st.markdown(
                    f'<div style="margin-top:12px;">'
                    f'Predicted: <strong style="color:#{"F44336" if ex["prediction"]=="spam" else "4CAF50"};">'
                    f'{ex["prediction"].upper()}</strong>'
                    f' &nbsp; Score: <strong style="color:#6C63FF;">{ex["spam_score"]}/100</strong>'
                    f' &nbsp; Confidence: <strong style="color:#6C63FF;">{ex["confidence"]:.1%}</strong>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if ex.get("explanation_text"):
                    st.info(f"ðŸ’¡ {ex['explanation_text']}")

            with c_chart:
                section_header("Word Importance")
                spam_w = ex.get("top_spam_words", [])
                ham_w = [(w, -s) for w, s in ex.get("top_ham_words", [])]
                all_words = sorted(spam_w + ham_w, key=lambda x: x[1], reverse=True)

                if all_words:
                    fig = lime_word_chart(all_words, ex["prediction"].capitalize())
                    st.plotly_chart(
                        fig, use_container_width=True, config={"displayModeBar": False}
                    )

                # Top spam/ham word tables
                if spam_w or ham_w:
                    s_col, h_col = st.columns(2)
                    with s_col:
                        st.markdown("**Top Spam Signals:**")
                        for word, score in spam_w[:5]:
                            bar_w = min(int(score / max(spam_w[0][1], 0.01) * 100), 100)
                            st.markdown(
                                f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
                                f'<span class="spam-word" style="min-width:80px;">{word}</span>'
                                f'<div style="background:rgba(244,67,54,0.3);width:{bar_w}%;height:5px;border-radius:3px;"></div>'
                                f'<span style="color:#8899a6;font-size:0.8rem;">{score:.3f}</span>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                    with h_col:
                        st.markdown("**Top Ham Signals:**")
                        for word, score in ex.get("top_ham_words", [])[:5]:
                            bar_w = min(
                                int(
                                    score
                                    / max(
                                        ex.get("top_ham_words", [(None, 0.01)])[0][1],
                                        0.01,
                                    )
                                    * 100
                                ),
                                100,
                            )
                            st.markdown(
                                f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
                                f'<span class="ham-word" style="min-width:80px;">{word}</span>'
                                f'<div style="background:rgba(76,175,80,0.3);width:{bar_w}%;height:5px;border-radius:3px;"></div>'
                                f'<span style="color:#8899a6;font-size:0.8rem;">{score:.3f}</span>'
                                f"</div>",
                                unsafe_allow_html=True,
                            )

    # â”€â”€ Tab 2: Live Analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with tab_live:
        if predictor is None:
            model_not_trained()
            return

        email_input = st.text_area(
            "Enter email text to explain:",
            height=160,
            placeholder="Paste any email here to get a LIME explanation...",
            label_visibility="collapsed",
        )
        col_btn, col_hint = st.columns([2, 3])
        with col_btn:
            explain_btn = st.button(
                "ðŸ§  Generate Explanation", type="primary", use_container_width=True
            )
        with col_hint:
            st.markdown(
                '<p style="color:#8899a6;font-size:0.85rem;padding-top:10px;">â± Takes approximately 3â€“5 seconds</p>',
                unsafe_allow_html=True,
            )

        if explain_btn and email_input.strip():
            with st.spinner("Running LIME explanation..."):
                try:
                    result = predictor.predict(email_input)
                    explainer = EmailExplainer(num_features=15, num_samples=1500)
                    explanation = explainer.explain(email_input, predictor)

                    c1, c2 = st.columns([1.3, 1.5])
                    with c1:
                        section_header("Highlighted Text")
                        st.markdown(
                            highlight_email_text(
                                email_input, explanation.all_word_weights
                            ),
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            f'<div style="margin-top:10px;">'
                            f'Prediction: <strong style="color:#{"F44336" if result.label=="spam" else "4CAF50"};">{result.label.upper()}</strong>'
                            f' â€” Score: <strong style="color:#6C63FF;">{result.spam_score}/100</strong></div>',
                            unsafe_allow_html=True,
                        )
                    with c2:
                        all_w = explanation.top_spam_words + [
                            (w, -s) for w, s in explanation.top_ham_words
                        ]
                        if all_w:
                            fig = lime_word_chart(all_w, result.label.capitalize())
                            st.plotly_chart(
                                fig,
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )
                    if explanation.explanation_text:
                        st.info(f"ðŸ’¡ {explanation.explanation_text}")
                except Exception as e:
                    st.error(f"Explanation failed: {e}")
        elif explain_btn:
            st.warning("Please enter email text first.")


# â”€â”€â”€ PAGE 6: About â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _page_about(data: dict) -> None:
    """
    Purpose:
        Technical documentation for the project. Shows the full ML pipeline,
        engineering decisions, and technology stack.

    Interview note:
        "The About page demonstrates I can communicate technical decisions
        clearly â€” a critical skill for engineers at any level."
    """
    page_header(
        "â„¹ï¸  About This Project",
        "Architecture, NLP pipeline, feature engineering, and technology stack.",
    )

    # â”€â”€ Project Overview â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Project Overview")
    st.markdown("""
    The **Email Intelligence Platform** is a production-quality AI system for spam email detection.
    It goes beyond a binary spam/ham classifier to provide:

    - **Explainable predictions** with LIME word-level importance scores
    - **Multi-model comparison** across 5 classical ML algorithms
    - **Interactive analytics** with Plotly-powered evaluation dashboards
    - **Batch processing** for bulk email classification
    - **Email Health Reports** with actionable security recommendations
    """)

    # â”€â”€ NLP Pipeline â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("NLP Processing Pipeline")
    st.markdown("""
    ```
    Raw Email Text
        â”‚
        â”œâ”€â”€â”€ Branch 1 (TF-IDF Features) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
        â”‚    â”‚                                                               â”‚
        â”‚    â–¼                                                               â”‚
        â”‚    EmailPreprocessor (sklearn Transformer)                         â”‚
        â”‚    â”œâ”€â”€ Stage 1:  HTML tag removal                                  â”‚
        â”‚    â”œâ”€â”€ Stage 2:  Unicode normalization (NFKD â†’ ASCII)             â”‚
        â”‚    â”œâ”€â”€ Stage 3:  URL â†’ __urltoken__ replacement                   â”‚
        â”‚    â”œâ”€â”€ Stage 4:  Email address â†’ __emailtoken__                   â”‚
        â”‚    â”œâ”€â”€ Stage 5:  Lowercasing                                       â”‚
        â”‚    â”œâ”€â”€ Stage 6:  Number â†’ __numtoken__                            â”‚
        â”‚    â”œâ”€â”€ Stage 7:  Punctuation removal                              â”‚
        â”‚    â”œâ”€â”€ Stage 8:  NLTK word tokenization                           â”‚
        â”‚    â”œâ”€â”€ Stage 9:  English stopword removal (frozenset, O(1))       â”‚
        â”‚    â””â”€â”€ Stage 10: WordNet lemmatization                            â”‚
        â”‚    â”‚                                                               â”‚
        â”‚    â–¼                                                               â”‚
        â”‚    TfidfVectorizer(max_features=10,000, ngram_range=(1,2))        â”‚
        â”‚    Output: sparse matrix (n_samples Ã— 10,000)                     â”‚
        â”‚                                                                   â”‚
        â”œâ”€â”€â”€ Branch 2 (Custom Features) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        â”‚    â”‚                                                               â”‚
        â”‚    â–¼                                                               â”‚
        â”‚    EmailFeatureExtractor (sklearn Transformer)                     â”‚
        â”‚    â”œâ”€â”€ url_count           (phishing signal)                       â”‚
        â”‚    â”œâ”€â”€ email_count         (contact harvesting)                   â”‚
        â”‚    â”œâ”€â”€ caps_ratio          (shouting = spam pattern)              â”‚
        â”‚    â”œâ”€â”€ exclamation_count   (urgency pattern)                      â”‚
        â”‚    â”œâ”€â”€ question_count                                              â”‚
        â”‚    â”œâ”€â”€ word_count, char_count                                     â”‚
        â”‚    â”œâ”€â”€ avg_word_length                                            â”‚
        â”‚    â”œâ”€â”€ special_char_density                                       â”‚
        â”‚    â””â”€â”€ digit_ratio                                                â”‚
        â”‚    Output: sparse matrix (n_samples Ã— 10)                         â”‚
        â”‚                                                                   â”‚
        â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ FeatureUnion â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
                                â”‚
                                â–¼
                    Combined sparse matrix (n_samples Ã— 10,010)
                                â”‚
                                â–¼
                    Classifier (best of 5, selected by CV F1)
                                â”‚
                                â–¼
                    PredictionResult (dataclass with typed fields)
    ```
    """)

    # â”€â”€ FeatureUnion Explanation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Why FeatureUnion?")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
        <div class="info-card">
            <h3>FeatureUnion vs. ColumnTransformer</h3>
            <p>
            <strong>ColumnTransformer</strong> applies different transformations to different columns
            of a DataFrame â€” designed for tabular data with heterogeneous column types.
            </p>
            <p style="margin-top:10px;">
            <strong>FeatureUnion</strong> applies multiple transformers to the <em>same input</em>
            and concatenates the results horizontally. Since both branches receive identical raw text,
            FeatureUnion is the correct abstraction.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
        <div class="info-card">
            <h3>Why Operate on Raw Text?</h3>
            <p>
            The TF-IDF branch preprocesses internally. The custom feature branch
            intentionally skips preprocessing.
            </p>
            <p style="margin-top:10px;">
            This preserves structural signals like <strong>CAPS ratio</strong> and
            <strong>exclamation density</strong> that preprocessing would destroy.
            A spam email with "FREE FREE FREE!!!" has very different structural
            characteristics from a ham email â€” and these patterns are invisible
            after lowercasing and punctuation removal.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # â”€â”€ Classifier Comparison â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Why 5 Classifiers?")
    classifier_info = [
        (
            "Multinomial Naive Bayes",
            "Classic text baseline. Uses Bayes' theorem. Probabilistic by design. Fast and interpretable.",
            "#4FC3F7",
        ),
        (
            "Logistic Regression",
            "Strong linear baseline. L2 regularization prevents overfitting. class_weight='balanced' handles imbalance.",
            "#81C784",
        ),
        (
            "Linear SVM (Calibrated)",
            "Best for high-dimensional TF-IDF space. CalibratedClassifierCV (Platt scaling) adds probability output.",
            "#FFB74D",
        ),
        (
            "Random Forest",
            "Ensemble of 100 trees. Native feature importance. Demonstrates knowledge of ensemble methods.",
            "#CE93D8",
        ),
        (
            "SGD Classifier",
            "Online learning via stochastic gradient descent. Scalable to large datasets. 'modified_huber' loss = robust + probabilistic.",
            "#F48FB1",
        ),
    ]
    for name, desc, color in classifier_info:
        st.markdown(
            f'<div class="info-card" style="border-left: 3px solid {color};">'
            f'<h3 style="color:{color} !important;">{name}</h3><p>{desc}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

    # â”€â”€ Technology Stack â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("Technology Stack")
    tech_cols = st.columns(4)
    tech_groups = [
        ("ML & NLP", ["scikit-learn", "NLTK", "LIME", "TF-IDF", "FeatureUnion"]),
        (
            "Data & Visualization",
            ["Pandas", "NumPy", "Plotly", "Matplotlib", "WordCloud"],
        ),
        ("Application", ["Streamlit", "Joblib", "SciPy", "Seaborn"]),
        ("DevOps & Quality", ["Docker", "GitHub Actions", "Ruff", "Black", "Pytest"]),
    ]
    for col, (group_name, techs) in zip(tech_cols, tech_groups, strict=False):
        with col:
            st.markdown(f"**{group_name}**")
            tech_badges(techs)

    # â”€â”€ Model Summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    summary = data.get("summary")
    if summary:
        section_header("Training Summary Report")
        st.markdown(summary)

    # â”€â”€ References â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    section_header("References")
    st.markdown("""
    1. Ribeiro, M.T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD 2016. [arXiv:1602.04938](https://arxiv.org/abs/1602.04938)
    2. Almeida, T.A., GÃ³mez Hidalgo, J.M., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering.* ACM DOCENG 2011.
    3. Scikit-learn documentation: [Pipeline and FeatureUnion](https://scikit-learn.org/stable/modules/compose.html)
    4. Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines.* Advances in Large Margin Classifiers.
    """)


# â”€â”€â”€ Sidebar & Main Entry â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def main() -> None:
    """
    Application entry point.

    Responsibility of main():
        1. Inject CSS (before any content renders)
        2. Initialize session state
        3. Load cached data and predictor
        4. Render sidebar
        5. Route to the correct page function

    Each page function is fully self-contained: it receives the predictor
    and data dict and renders its own content. This makes each page
    independently testable.
    """
    inject_css()
    _init_state()

    predictor = _get_predictor()
    data = _load_all_data()

    # â”€â”€ Sidebar â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center;padding:20px 0 10px;">'
            '<div style="font-size:2.5rem;">ðŸ“§</div>'
            '<div style="font-size:1.1rem;font-weight:700;color:#e8eaf6;margin-top:4px;">Email Intelligence</div>'
            '<div style="font-size:0.75rem;color:#6C63FF;letter-spacing:0.1em;text-transform:uppercase;margin-top:2px;">Platform</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigate",
            _PAGES,
            label_visibility="collapsed",
        )
        st.divider()

        # Model status in sidebar
        model_ok = predictor is not None
        status_html = (
            f'<div style="font-size:0.82rem;color:#8899a6;padding:4px 0;">'
            f'<span class="status-dot {"status-online" if model_ok else "status-offline"}"></span>'
            f'{"Model Ready" if model_ok else "No Model Found"}'
            f"</div>"
        )
        st.markdown(status_html, unsafe_allow_html=True)

        if data.get("metadata"):
            meta = data["metadata"]
            st.markdown(
                f'<div style="font-size:0.78rem;color:#555;margin-top:6px;">'
                f'{meta.get("model_name","")}<br>'
                f'v{meta.get("environment",{}).get("sklearn_version","")}</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div style="height:20px;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.72rem;color:#444;text-align:center;">'
            "Built with Python Â· Scikit-learn Â· Streamlit<br>Â© 2024 Email Intelligence Platform</div>",
            unsafe_allow_html=True,
        )

    # â”€â”€ Page Routing â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if page == _PAGES[0]:
        _page_home(predictor, data)
    elif page == _PAGES[1]:
        _page_analyzer(predictor, data)
    elif page == _PAGES[2]:
        _page_batch(predictor, data)
    elif page == _PAGES[3]:
        _page_analytics(data)
    elif page == _PAGES[4]:
        _page_explainability(predictor, data)
    elif page == _PAGES[5]:
        _page_about(data)


if __name__ == "__main__":
    main()
