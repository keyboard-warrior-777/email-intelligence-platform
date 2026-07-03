"""
Inference pipeline and prediction result model for the Email Intelligence Platform.

This module provides a clean, high-level interface for email classification.
It intentionally hides all sklearn complexity behind the EmailPredictor class
so that the Streamlit UI can call predict() without knowing anything about
TF-IDF, pipelines, or probability calibration.

PredictionResult is a dataclass (not a dict) so that:
    - Attributes are type-checked
    - IDE autocompletion works for downstream consumers
    - The result is self-documenting
    - It is easily serializable for batch CSV export

Email Health Report generation:
    The predict() method generates actionable reasons and recommendations
    based on the email's statistical profile and spam probability.
    This transforms a binary classification into an interpretable report —
    the key feature that differentiates this from a tutorial project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from src.config import APP, DATA, MODEL
from src.logger import get_logger
from src.utils import EMAIL_ADDRESS_PATTERN, URL_PATTERN, compute_spam_score, load_model

logger = get_logger(__name__)

# ─── Pattern Constants ────────────────────────────────────────────────────────

# Imported from src.utils — single source of truth for the entire project.
_URL_PATTERN = URL_PATTERN
_EMAIL_PATTERN = EMAIL_ADDRESS_PATTERN

# Spam phrase patterns: (phrase, human-readable reason)
_SPAM_PHRASE_SIGNALS: list[tuple[str, str]] = [
    ("free", "Promotional language ('free') detected"),
    ("winner", "Prize/lottery language detected"),
    ("click here", "Urgency call-to-action phrase"),
    ("urgent", "Urgency language detected"),
    ("congratulations", "Prize notification language"),
    ("limited time", "Scarcity pressure tactic"),
    ("guaranteed", "Unrealistic guarantee language"),
    ("earn money", "Financial solicitation language"),
    ("act now", "Urgency trigger phrase"),
    ("special offer", "Promotional offer language"),
]

# Reading speed: words per minute (average adult silent reading)
_WORDS_PER_MINUTE = 238


# ─── Result Dataclass ─────────────────────────────────────────────────────────


@dataclass
class PredictionResult:
    """
    Complete prediction result for a single email.

    Attributes:
        label:            'spam' or 'ham'
        is_spam:          Boolean flag for quick UI checks
        confidence:       Confidence in the predicted label [0, 1]
        spam_probability: Raw model probability for spam class [0, 1]
        ham_probability:  Raw model probability for ham class [0, 1]
        spam_score:       Integer risk score [0, 100] for the gauge meter
        risk_level:       'Low', 'Medium', or 'High'
        risk_color:       Hex color code for UI risk badge
        email_stats:      Dict of computed email statistics
        reasons:          List of human-readable prediction reasons
        recommendations:  List of actionable recommendations
    """

    label: str
    is_spam: bool
    confidence: float
    spam_probability: float
    ham_probability: float
    spam_score: int
    risk_level: str
    risk_color: str
    email_stats: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a flat dict for CSV export and JSON logging."""
        return {
            "label": self.label,
            "is_spam": self.is_spam,
            "confidence": round(self.confidence, 4),
            "spam_probability": round(self.spam_probability, 4),
            "ham_probability": round(self.ham_probability, 4),
            "spam_score": self.spam_score,
            "risk_level": self.risk_level,
            **{f"stat_{k}": v for k, v in self.email_stats.items()},
        }


# ─── Predictor ────────────────────────────────────────────────────────────────


class EmailPredictor:
    """
    Loads a trained pipeline and provides a clean inference interface.

    The predictor is intentionally thin — all ML logic lives in the sklearn
    Pipeline. This class adds:
        1. Lazy model loading with clear error messages
        2. Rich PredictionResult generation (statistics, reasons, recommendations)
        3. Batch prediction support
        4. A LIME-compatible predict_proba interface

    Usage:
        predictor = EmailPredictor().load()
        result = predictor.predict("You have won a FREE iPhone!")
        print(result.label)       # 'spam'
        print(result.spam_score)  # 94
    """

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._classes: list[str] = []
        self._spam_idx: int = 0
        self._ham_idx: int = 1

    # ─── Loading ──────────────────────────────────────────────────────────

    def load(self, filename: str = MODEL.best_model_filename) -> EmailPredictor:
        """
        Load the serialized pipeline from disk.

        Returns self to allow method chaining:
            predictor = EmailPredictor().load()

        Args:
            filename: Model filename under models/saved/.

        Returns:
            Self (for chaining).
        """
        self._pipeline = load_model(filename)
        self._classes = list(self._pipeline.classes_)
        self._spam_idx = self._classes.index(DATA.spam_label)
        self._ham_idx = self._classes.index(DATA.ham_label)
        logger.info("Predictor loaded. Classes: %s", self._classes)
        return self

    @property
    def is_loaded(self) -> bool:
        """True if the pipeline has been loaded and is ready for inference."""
        return self._pipeline is not None

    # ─── Inference ────────────────────────────────────────────────────────

    def predict(self, text: str) -> PredictionResult:
        """
        Classify a single email and return a rich PredictionResult.

        Args:
            text: Raw email text. Preprocessing is handled by the pipeline.

        Returns:
            PredictionResult with classification, confidence, statistics,
            reasons, and recommendations.

        Raises:
            RuntimeError: If the model pipeline has not been loaded.
            ValueError:   If text is empty or not a string.
        """
        self._require_loaded()
        self._validate_text(text)

        probabilities = self._pipeline.predict_proba([text])[0]
        spam_prob = float(probabilities[self._spam_idx])
        ham_prob = float(probabilities[self._ham_idx])

        label = DATA.spam_label if spam_prob >= 0.5 else DATA.ham_label
        confidence = spam_prob if label == DATA.spam_label else ham_prob
        spam_score = compute_spam_score(spam_prob)
        risk_level, risk_color = self._compute_risk(spam_prob)

        email_stats = self._compute_email_stats(text)
        reasons = self._generate_reasons(text, spam_prob, email_stats)
        recommendations = self._generate_recommendations(label, email_stats)

        return PredictionResult(
            label=label,
            is_spam=(label == DATA.spam_label),
            confidence=confidence,
            spam_probability=spam_prob,
            ham_probability=ham_prob,
            spam_score=spam_score,
            risk_level=risk_level,
            risk_color=risk_color,
            email_stats=email_stats,
            reasons=reasons,
            recommendations=recommendations,
        )

    def predict_batch(self, texts: list[str]) -> list[PredictionResult]:
        """
        Classify a list of email texts efficiently using a single pipeline call.

        Key optimization (Finding 5 from code audit):
            Rather than calling predict() in a loop (which invokes predict_proba
            N times), this method calls predict_proba once with all valid texts.
            sklearn Pipelines are vectorized operations — a single call with N
            samples is 5–10× faster than N calls with 1 sample each.

        Args:
            texts: List of raw email text strings.

        Returns:
            List of PredictionResult objects, one per non-empty input.
        """
        self._require_loaded()

        # Filter valid texts upfront to avoid per-item validation inside the loop
        valid_texts = [t for t in texts if isinstance(t, str) and t.strip()]
        if not valid_texts:
            return []

        logger.info("Batch prediction: %d emails", len(valid_texts))

        # ─── Single vectorized call ──────────────────────────────────────
        # This is the key improvement: one pipeline call instead of N calls.
        # TF-IDF transforms the entire batch at once (matrix operation vs. loop).
        all_probabilities = self._pipeline.predict_proba(valid_texts)

        results: list[PredictionResult] = []
        for text, probabilities in zip(valid_texts, all_probabilities, strict=False):
            spam_prob = float(probabilities[self._spam_idx])
            ham_prob = float(probabilities[self._ham_idx])
            label = DATA.spam_label if spam_prob >= 0.5 else DATA.ham_label
            confidence = spam_prob if label == DATA.spam_label else ham_prob
            spam_score = compute_spam_score(spam_prob)
            risk_level, risk_color = self._compute_risk(spam_prob)
            email_stats = self._compute_email_stats(text)
            reasons = self._generate_reasons(text, spam_prob, email_stats)
            recommendations = self._generate_recommendations(label, email_stats)

            results.append(
                PredictionResult(
                    label=label,
                    is_spam=(label == DATA.spam_label),
                    confidence=confidence,
                    spam_probability=spam_prob,
                    ham_probability=ham_prob,
                    spam_score=spam_score,
                    risk_level=risk_level,
                    risk_color=risk_color,
                    email_stats=email_stats,
                    reasons=reasons,
                    recommendations=recommendations,
                )
            )

        return results

    def predict_proba_for_lime(self, texts: list[str]) -> np.ndarray:
        """
        Probability interface compatible with LIME's API.

        LIME generates hundreds of perturbed text variants and calls this
        function to get the model's probability output for each variant.
        The returned array must be (n_samples, n_classes) with columns
        in the same order as pipeline.classes_.

        Args:
            texts: List of (perturbed) text strings.

        Returns:
            Array of shape (n_samples, 2): [[ham_prob, spam_prob], ...]
        """
        self._require_loaded()
        return self._pipeline.predict_proba(texts)

    # ─── Email Analysis Helpers ───────────────────────────────────────────

    def _compute_email_stats(self, text: str) -> dict[str, Any]:
        """
        Compute human-readable statistics for the Email Health Report.

        These are the same signals used by the ML feature extractor,
        presented in a human-readable format for the Streamlit UI.
        """
        words = text.split()
        word_count = len(words)
        char_count = len(text)

        url_count = len(_URL_PATTERN.findall(text))
        email_count = len(_EMAIL_PATTERN.findall(text))

        alpha_chars = sum(c.isalpha() for c in text)
        upper_chars = sum(c.isupper() for c in text if c.isalpha())
        caps_ratio = upper_chars / alpha_chars if alpha_chars > 0 else 0.0

        reading_time_seconds = max(1, round(word_count / _WORDS_PER_MINUTE * 60))

        return {
            "word_count": word_count,
            "char_count": char_count,
            "url_count": url_count,
            "email_count": email_count,
            "caps_ratio": round(caps_ratio, 3),
            "caps_percentage": round(caps_ratio * 100, 1),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "reading_time_seconds": reading_time_seconds,
            "avg_word_length": (
                round(sum(len(w) for w in words) / word_count, 1)
                if word_count > 0
                else 0.0
            ),
            "digit_count": sum(c.isdigit() for c in text),
        }

    def _compute_risk(self, spam_prob: float) -> tuple[str, str]:
        """
        Map spam probability to a risk level label and UI hex color.

        Thresholds are defined in config.py (APP.risk_low_threshold,
        APP.risk_medium_threshold) so they can be adjusted without
        modifying this file.
        """
        if spam_prob < APP.risk_low_threshold:
            return "Low", "#4CAF50"  # Green
        if spam_prob < APP.risk_medium_threshold:
            return "Medium", "#FF9800"  # Amber
        return "High", "#F44336"  # Red

    def _generate_reasons(
        self,
        text: str,
        spam_prob: float,
        stats: dict[str, Any],
    ) -> list[str]:
        """
        Generate a list of human-readable reasons explaining the prediction.

        Reasons are derived from statistical signals and known spam patterns.
        Limited to 6 items to keep the UI clean.
        """
        reasons: list[str] = []
        text_lower = text.lower()

        if stats["url_count"] >= 3:
            reasons.append(
                f"Contains {stats['url_count']} URLs — typical of phishing emails"
            )
        elif stats["url_count"] >= 1:
            reasons.append(f"Contains {stats['url_count']} URL(s)")

        if stats["caps_percentage"] > 20:
            reasons.append(
                f"Excessive capitalization ({stats['caps_percentage']:.0f}% uppercase)"
            )

        if stats["exclamation_count"] >= 3:
            reasons.append(
                f"High exclamation density ({stats['exclamation_count']}× '!')"
            )

        if stats["url_count"] >= 1 and stats["exclamation_count"] >= 2:
            reasons.append("Combination of URLs and urgency punctuation")

        for phrase, reason in _SPAM_PHRASE_SIGNALS:
            if phrase in text_lower and len(reasons) < 5:
                reasons.append(reason)

        if spam_prob > 0.9 and len(reasons) == 0:
            reasons.append("High concentration of spam-indicative vocabulary")

        return reasons[:6]

    def _generate_recommendations(
        self,
        label: str,
        stats: dict[str, Any],
    ) -> list[str]:
        """
        Generate actionable recommendations based on the classification result.
        """
        if label == DATA.ham_label:
            return [
                "This email appears to be legitimate.",
                "No action required.",
            ]

        recommendations = [
            "Do not click any links in this email.",
            "Verify the sender's identity through official channels.",
        ]

        if stats["url_count"] > 0:
            recommendations.append(
                "Hover over all links to inspect destinations before clicking."
            )
        if stats["email_count"] > 0:
            recommendations.append(
                "Do not reply to any email addresses in this message."
            )

        recommendations.append("Mark as spam and delete from your inbox.")
        return recommendations

    # ─── Validation ───────────────────────────────────────────────────────

    def _require_loaded(self) -> None:
        """Raise RuntimeError with a clear message if model is not loaded."""
        if not self.is_loaded:
            raise RuntimeError(
                "EmailPredictor is not loaded. "
                "Call .load() before calling predict().\n"
                "Example: predictor = EmailPredictor().load()"
            )

    def _validate_text(self, text: str) -> None:
        """Raise ValueError if text is not a valid non-empty string."""
        if not isinstance(text, str):
            raise ValueError(f"Expected a string, got {type(text).__name__}.")
        if not text.strip():
            raise ValueError("Email text must not be empty or whitespace-only.")
