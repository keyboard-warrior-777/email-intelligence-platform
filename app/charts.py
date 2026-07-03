"""
Plotly chart factory for the Email Intelligence Platform dashboard.

All functions follow the same pattern:
    - Accept raw data (dicts, lists, floats)
    - Return a plotly Figure object
    - Apply consistent dark theme (DARK_LAYOUT)

The caller (streamlit_app.py) renders charts with st.plotly_chart(fig, ...).
This separation means charts are fully testable without Streamlit.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

# ─── Shared Dark Theme ────────────────────────────────────────────────────────

_BG_TRANSPARENT = "rgba(0,0,0,0)"
_BG_AXES = "rgba(26,28,46,0.5)"
_FONT_COLOR = "#e0e0e0"
_GRID_COLOR = "#2a2d4a"
_AXIS_LINE = "#3a3d5c"

# Base theme — intentionally omits showlegend so each chart can set it freely.
_DARK_LAYOUT: dict[str, Any] = {
    "paper_bgcolor": _BG_TRANSPARENT,
    "plot_bgcolor": _BG_AXES,
    "font": {"color": _FONT_COLOR, "family": "Inter, sans-serif", "size": 12},
    "legend": {
        "bgcolor": "rgba(15,17,23,0.8)",
        "bordercolor": "#3a3d5c",
        "borderwidth": 1,
        "font": {"size": 11},
    },
    "hoverlabel": {
        "bgcolor": "#1e2030",
        "bordercolor": "#6C63FF",
        "font": {"color": "#e0e0e0", "size": 12},
    },
}


def _layout(**overrides: Any) -> dict[str, Any]:
    """Return _DARK_LAYOUT merged with caller overrides. Overrides win on conflict."""
    return {**_DARK_LAYOUT, **overrides}


_XAXIS_STYLE = {
    "gridcolor": _GRID_COLOR,
    "linecolor": _AXIS_LINE,
    "zerolinecolor": _AXIS_LINE,
    "tickfont": {"color": "#8899a6"},
}
_YAXIS_STYLE = {
    "gridcolor": _GRID_COLOR,
    "linecolor": _AXIS_LINE,
    "zerolinecolor": _AXIS_LINE,
    "tickfont": {"color": "#8899a6"},
}


# ─── Email Analyzer Charts ────────────────────────────────────────────────────


def spam_gauge(spam_score: int, risk_color: str) -> go.Figure:
    """
    Animated gauge meter showing spam risk score (0–100).

    Uses Plotly's Indicator in gauge mode. The threshold line acts as a
    pointer that changes color based on risk level — a UX pattern borrowed
    from commercial security dashboards.

    Args:
        spam_score:  Integer score 0–100.
        risk_color:  Hex color string for the gauge bar and threshold.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=spam_score,
            number={
                "suffix": "/100",
                "font": {"color": risk_color, "size": 38, "family": "Inter"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 25, 50, 75, 100],
                    "tickfont": {"color": "#8899a6", "size": 11},
                    "tickcolor": "#3a3d5c",
                },
                "bar": {"color": risk_color, "thickness": 0.22},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "rgba(76,175,80,0.12)"},
                    {"range": [30, 60], "color": "rgba(255,152,0,0.12)"},
                    {"range": [60, 100], "color": "rgba(244,67,54,0.12)"},
                ],
                "threshold": {
                    "line": {"color": risk_color, "width": 4},
                    "thickness": 0.85,
                    "value": spam_score,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor=_BG_TRANSPARENT,
        height=250,
        margin={"t": 20, "b": 10, "l": 30, "r": 30},
        font={"family": "Inter, sans-serif"},
    )
    return fig


def probability_bars(spam_prob: float, ham_prob: float) -> go.Figure:
    """
    Horizontal bar chart showing spam vs. ham probability.

    Displaying both probabilities (not just the predicted class) gives the
    user a sense of model confidence and uncertainty. A 51% spam / 49% ham
    split should look very different from 99% / 1%.
    """
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=[spam_prob * 100],
            y=["Spam"],
            orientation="h",
            marker={"color": "#F44336", "opacity": 0.85, "line": {"width": 0}},
            text=f"{spam_prob:.1%}",
            textposition="outside",
            textfont={"color": "#F44336", "size": 13, "family": "Inter"},
            hovertemplate="Spam Probability: %{x:.1f}%<extra></extra>",
            width=0.5,
        )
    )

    fig.add_trace(
        go.Bar(
            x=[ham_prob * 100],
            y=["Ham"],
            orientation="h",
            marker={"color": "#4CAF50", "opacity": 0.85, "line": {"width": 0}},
            text=f"{ham_prob:.1%}",
            textposition="outside",
            textfont={"color": "#4CAF50", "size": 13, "family": "Inter"},
            hovertemplate="Ham Probability: %{x:.1f}%<extra></extra>",
            width=0.5,
        )
    )

    fig.update_layout(
        **_layout(),
        height=160,
        showlegend=False,
        margin={"t": 10, "b": 10, "l": 60, "r": 60},
        xaxis=dict(
            range=[0, 110],
            showgrid=False,
            showticklabels=False,
            **{k: v for k, v in _XAXIS_STYLE.items() if k not in ["tickfont"]},
        ),
        yaxis=dict(
            tickfont={"color": "#e0e0e0", "size": 13},
            **{k: v for k, v in _YAXIS_STYLE.items() if k not in ["tickfont"]},
        ),
        bargap=0.4,
    )
    return fig


# ─── Model Comparison Charts ──────────────────────────────────────────────────


def model_comparison_chart(models: list[dict[str, Any]]) -> go.Figure:
    """
    Grouped bar chart comparing all 5 models across 3 metrics.

    Metric order (accuracy, f1_weighted, roc_auc) is intentional:
    accuracy first as the most intuitive, then the more rigorous metrics.

    Args:
        models: List of model dicts from metrics_summary.json.

    Returns:
        Plotly Figure.
    """
    names = [m["short_name"] for m in models]
    metrics = [
        ("Accuracy", "accuracy", "#4FC3F7"),
        ("F1-Weighted", "f1_weighted", "#81C784"),
        ("ROC-AUC", "roc_auc", "#FFB74D"),
    ]

    fig = go.Figure()
    for metric_label, key, color in metrics:
        values = [m[key] for m in models]
        fig.add_trace(
            go.Bar(
                name=metric_label,
                x=names,
                y=values,
                marker={"color": color, "opacity": 0.85, "line": {"width": 0}},
                text=[f"{v:.4f}" for v in values],
                textposition="outside",
                textfont={"size": 10, "color": "#c0c8e0"},
                hovertemplate=f"{metric_label}: %{{y:.4f}}<extra>%{{x}}</extra>",
            )
        )

    # Add crown icon above the best model
    best = next((m for m in models if m.get("is_best")), None)
    if best:
        best_idx = [m["short_name"] for m in models].index(best["short_name"])
        fig.add_annotation(
            x=best_idx,
            y=max(m["roc_auc"] for m in models) + 0.015,
            text="🏆",
            showarrow=False,
            font={"size": 18},
        )

    fig.update_layout(
        **_layout(
            title={
                "text": "Model Performance Comparison",
                "font": {"size": 15, "color": "#e8eaf6"},
            },
            barmode="group",
            bargap=0.25,
            bargroupgap=0.08,
            yaxis=dict(range=[0.87, 1.02], title="Score", **_YAXIS_STYLE),
            xaxis=dict(**_XAXIS_STYLE),
            height=420,
            showlegend=True,
            legend={
                "orientation": "h",
                "y": -0.15,
                "x": 0.5,
                "xanchor": "center",
                "bgcolor": "rgba(0,0,0,0)",
                "bordercolor": "#444",
            },
        )
    )
    return fig


# ─── Evaluation Curve Charts ──────────────────────────────────────────────────


def roc_curves_chart(roc_data: dict[str, Any]) -> go.Figure:
    """
    Multi-model ROC curves with shaded area under the best curve.

    Diagonal dashed baseline shows the 'random classifier' — any model
    above this line is performing better than random.

    Args:
        roc_data: Dict from roc_curve_data.json.
    """
    fig = go.Figure()

    for _key, d in roc_data.items():
        fig.add_trace(
            go.Scatter(
                x=d["fpr"],
                y=d["tpr"],
                name=f"{d['model_name']} (AUC={d['auc']:.3f})",
                mode="lines",
                line={"color": d["color"], "width": 2.5},
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>"
                + d["model_name"]
                + "</extra>",
            )
        )

    # Random baseline
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            name="Random (AUC=0.500)",
            mode="lines",
            line={"color": "#555", "dash": "dash", "width": 1.5},
            hovertemplate="Random baseline<extra></extra>",
        )
    )

    fig.update_layout(
        **_layout(),
        title={
            "text": "ROC Curves — All Models",
            "font": {"size": 15, "color": "#e8eaf6"},
        },
        xaxis=dict(title="False Positive Rate", range=[0, 1], **_XAXIS_STYLE),
        yaxis=dict(title="True Positive Rate", range=[0, 1.02], **_YAXIS_STYLE),
        height=430,
    )
    return fig


def pr_curves_chart(pr_data: dict[str, Any]) -> go.Figure:
    """
    Multi-model Precision-Recall curves.

    PR curves are more informative than ROC curves for imbalanced datasets.
    A high ROC-AUC can be misleading when the negative class (ham) greatly
    outnumbers the positive class (spam).

    Args:
        pr_data: Dict from pr_curve_data.json.
    """
    fig = go.Figure()

    for _key, d in pr_data.items():
        fig.add_trace(
            go.Scatter(
                x=d["recall"],
                y=d["precision"],
                name=f"{d['model_name']} (AP={d['ap']:.3f})",
                mode="lines",
                line={"color": d["color"], "width": 2.5},
                hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra>"
                + d["model_name"]
                + "</extra>",
            )
        )

    fig.update_layout(
        **_layout(),
        title={
            "text": "Precision-Recall Curves — All Models",
            "font": {"size": 15, "color": "#e8eaf6"},
        },
        xaxis=dict(title="Recall", range=[0, 1], **_XAXIS_STYLE),
        yaxis=dict(title="Precision", range=[0, 1.02], **_YAXIS_STYLE),
        height=430,
    )
    return fig


def confusion_heatmap(cm_data: dict[str, Any]) -> go.Figure:
    """
    Interactive normalized confusion matrix heatmap.

    Annotations show percentage values. Color intensity shows proportion —
    the stronger the blue, the more correctly classified that class is.

    Args:
        cm_data: Dict from confusion_matrix_data.json.
    """
    matrix_norm = cm_data["matrix_normalized"]
    matrix_raw = cm_data["matrix_raw"]
    labels = cm_data["labels"]

    annotations = [
        [
            f"<b>{matrix_norm[i][j]:.1%}</b><br>({matrix_raw[i][j]} emails)"
            for j in range(len(labels))
        ]
        for i in range(len(labels))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=matrix_norm,
            x=[f"Predicted: {lbl}" for lbl in labels],
            y=[f"True: {lbl}" for lbl in labels],
            text=annotations,
            texttemplate="%{text}",
            textfont={"size": 13, "color": "#e0e0e0"},
            colorscale=[
                [0.0, "#1a1c2e"],
                [0.5, "#3949AB"],
                [1.0, "#6C63FF"],
            ],
            showscale=True,
            colorbar={
                "title": "Proportion",
                "tickfont": {"color": "#8899a6"},
                "title_font": {"color": "#8899a6"},
            },
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Proportion: %{z:.1%}<extra></extra>",
        )
    )

    model_name = cm_data.get("best_model_name", "Best Model")
    fig.update_layout(
        **_layout(),
        title={
            "text": f"Confusion Matrix — {model_name}",
            "font": {"size": 15, "color": "#e8eaf6"},
        },
        xaxis={
            "side": "bottom",
            "tickfont": {"color": "#e0e0e0"},
            "linecolor": _AXIS_LINE,
        },
        yaxis={
            "tickfont": {"color": "#e0e0e0"},
            "linecolor": _AXIS_LINE,
            "autorange": "reversed",
        },
        height=400,
        margin={"t": 60, "b": 60, "l": 100, "r": 60},
    )
    return fig


# ─── Feature Analysis Charts ──────────────────────────────────────────────────


def feature_importance_chart(fi_data: dict[str, Any]) -> go.Figure:
    """
    Horizontal bar chart for top features by coefficient magnitude.

    Red bars: words that push the model toward SPAM.
    Blue bars: words that push the model toward HAM.

    Args:
        fi_data: Dict from feature_importance_data.json.
    """
    features = fi_data["features"]
    coefficients = fi_data["coefficients"]
    colors_raw = fi_data["colors"]

    colors = ["#F44336" if c == "spam" else "#4FC3F7" for c in colors_raw]
    # Reverse for bottom-to-top display
    feat_r = list(reversed(features))
    coef_r = list(reversed(coefficients))
    col_r = list(reversed(colors))

    fig = go.Figure(
        go.Bar(
            x=coef_r,
            y=feat_r,
            orientation="h",
            marker={"color": col_r, "opacity": 0.85, "line": {"width": 0}},
            hovertemplate="Feature: %{y}<br>Coefficient: %{x:.4f}<extra></extra>",
        )
    )

    # Zero line separator
    fig.add_vline(x=0, line_color="#555", line_width=1.5)

    fig.update_layout(
        **_layout(),
        title={
            "text": "Top Feature Coefficients (Red=Spam, Blue=Ham)",
            "font": {"size": 15, "color": "#e8eaf6"},
        },
        xaxis=dict(title="Coefficient", **_XAXIS_STYLE),
        yaxis=dict(
            tickfont={"size": 11, "color": "#c0c8e0"},
            **{k: v for k, v in _YAXIS_STYLE.items() if k != "tickfont"},
        ),
        height=max(400, len(features) * 22),
        showlegend=False,
    )
    return fig


def ngram_bar_chart(
    terms: list[str],
    counts: list[float],
    title: str,
    color: str,
    top_n: int = 20,
) -> go.Figure:
    """
    Vertical bar chart for n-gram frequency analysis.

    Args:
        terms:  N-gram strings (already sorted by frequency, most frequent first).
        counts: Corresponding document frequencies.
        title:  Chart title.
        color:  Bar color hex string.
        top_n:  Show only the top N terms.
    """
    terms = terms[:top_n]
    counts = counts[:top_n]

    fig = go.Figure(
        go.Bar(
            x=terms,
            y=counts,
            marker={
                "color": counts,
                "colorscale": "Reds" if "F44336" in color else "Blues",
                "showscale": False,
                "line": {"width": 0},
            },
            hovertemplate="Term: %{x}<br>Count: %{y}<extra></extra>",
        )
    )

    fig.update_layout(
        **_layout(),
        title={"text": title, "font": {"size": 14, "color": "#e8eaf6"}},
        xaxis=dict(
            tickangle=-35,
            tickfont={"size": 10, "color": "#c0c8e0"},
            **{k: v for k, v in _XAXIS_STYLE.items() if k != "tickfont"},
        ),
        yaxis=dict(title="Frequency", **_YAXIS_STYLE),
        showlegend=False,
        height=370,
        margin={"t": 50, "b": 100, "l": 50, "r": 20},
    )
    return fig


def lime_word_chart(
    word_weights: list[tuple[str, float]],
    label: str = "Spam",
) -> go.Figure:
    """
    Horizontal bar chart showing LIME word importance scores.

    Positive = contributes to spam classification.
    Negative = contributes to ham classification.

    Args:
        word_weights: List of (word, score) tuples from LIME.
        label:        'Spam' or 'Ham' — affects title.
    """
    if not word_weights:
        return go.Figure()

    words = [w for w, _ in word_weights]
    scores = [s for _, s in word_weights]
    colors = ["#F44336" if s > 0 else "#4FC3F7" for s in scores]

    # Reverse for bottom-to-top bar order
    fig = go.Figure(
        go.Bar(
            x=list(reversed(scores)),
            y=list(reversed(words)),
            orientation="h",
            marker={
                "color": list(reversed(colors)),
                "opacity": 0.85,
                "line": {"width": 0},
            },
            hovertemplate="Word: %{y}<br>Importance: %{x:.4f}<extra></extra>",
        )
    )

    fig.add_vline(x=0, line_color="#555", line_width=1)
    fig.update_layout(
        **_layout(),
        title={
            "text": f"Word Importance — {label} Prediction",
            "font": {"size": 14, "color": "#e8eaf6"},
        },
        xaxis=dict(title="LIME Score (+ spam, − ham)", **_XAXIS_STYLE),
        yaxis=dict(
            tickfont={"size": 11, "color": "#c0c8e0"},
            **{k: v for k, v in _YAXIS_STYLE.items() if k != "tickfont"},
        ),
        showlegend=False,
        height=max(300, len(word_weights) * 28),
    )
    return fig
