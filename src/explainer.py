"""
LIME-based prediction explainability for the Email Intelligence Platform.

LIME — Local Interpretable Model-agnostic Explanations (Ribeiro et al., 2016)

How LIME works (interview-ready explanation):
    1. Take the input email to explain.
    2. Generate ~3000 perturbed variants by randomly masking (removing) words.
    3. Get the model's probability output for each perturbed variant.
    4. Weight each variant by its similarity to the original (closer = more weight).
    5. Fit a simple linear model on these locally weighted examples.
    6. The linear model's coefficients show which words most influenced
       the original prediction — these are the "explanations".

Why LIME matters:
    The classification pipeline is a 'black box' from the user's perspective.
    LIME opens that box for each individual prediction, showing exactly why
    the model decided "spam" or "ham". This is crucial for:
    - User trust (why should I believe this prediction?)
    - Debugging (why is this legitimate email flagged as spam?)
    - Regulatory compliance (GDPR Article 22: right to explanation)

Why LIME over SHAP?
    For text classification, LimeTextExplainer produces word-level explanations
    with a simpler API and lower computational cost. SHAP is more theoretically
    rigorous (Shapley values) but slower for text. For a portfolio project
    serving real-time predictions, LIME is the right trade-off.

Reference:
    Ribeiro, M.T., Singh, S., & Guestrin, C. (2016).
    "Why Should I Trust You?": Explaining the Predictions of Any Classifier.
    KDD 2016. https://arxiv.org/abs/1602.04938
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lime.lime_text import LimeTextExplainer

from src.config import DATA
from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ExplanationResult:
    """
    Result of a LIME explanation for a single email prediction.

    Attributes:
        top_spam_words:   Words that most increased the spam probability,
                          sorted by importance score descending.
        top_ham_words:    Words that most decreased the spam probability
                          (i.e., pushed toward ham), sorted descending.
        all_word_weights: Complete mapping of {word: importance_score}
                          for all features LIME analyzed.
        explanation_text: Human-readable summary sentence.
    """

    top_spam_words: list[tuple[str, float]] = field(default_factory=list)
    top_ham_words: list[tuple[str, float]] = field(default_factory=list)
    all_word_weights: dict[str, float] = field(default_factory=dict)
    explanation_text: str = ""


class EmailExplainer:
    """
    Generates LIME word-level explanations for individual email predictions.

    This class is intentionally stateless between calls — each explain()
    call creates a fresh LIME explanation. The LimeTextExplainer instance
    is shared across calls (it is stateless and thread-safe for read operations).

    Usage:
        explainer = EmailExplainer()
        result = explainer.explain(text, predictor)
        for word, score in result.top_spam_words:
            print(f"{word}: {score:.3f}")
    """

    # Class names must match the order of pipeline.classes_
    # sklearn sorts labels alphabetically: 'ham' < 'spam'
    _CLASS_NAMES: list[str] = [DATA.ham_label, DATA.spam_label]
    _SPAM_CLASS_IDX: int = _CLASS_NAMES.index(DATA.spam_label)

    def __init__(
        self,
        num_features: int = 15,
        num_samples: int = 3000,
    ) -> None:
        """
        Args:
            num_features: Maximum number of words to include in the explanation.
                          Higher = more complete but may include low-signal words.
            num_samples:  Number of perturbed samples LIME generates per explanation.
                          Higher = more accurate explanation, slower computation.
                          3000 is a good balance (~2–4 seconds on modern hardware).
        """
        self.num_features = num_features
        self.num_samples = num_samples

        # LimeTextExplainer is instantiated once and reused.
        # class_names must match the column order of predict_proba output.
        self._explainer = LimeTextExplainer(
            class_names=self._CLASS_NAMES,
            random_state=42,
        )

    def explain(
        self,
        text: str,
        predictor: EmailPredictor,  # type: ignore[name-defined]  # noqa: F821
    ) -> ExplanationResult:
        """
        Generate a LIME explanation for a single email prediction.

        LIME calls predictor.predict_proba_for_lime() internally with
        hundreds of perturbed text variants. The predictor's pipeline
        handles all preprocessing/vectorization automatically for each variant.

        Args:
            text:      Raw email text to explain.
            predictor: A loaded EmailPredictor instance.

        Returns:
            ExplanationResult with ranked word importance scores.

        Raises:
            RuntimeError: If predictor is not loaded.
            ValueError:   If text is empty.
        """
        if not predictor.is_loaded:
            raise RuntimeError(
                "EmailPredictor must be loaded before calling explain(). "
                "Call predictor.load() first."
            )

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot explain an empty email text.")

        logger.info(
            "Generating LIME explanation: num_features=%d, num_samples=%d",
            self.num_features,
            self.num_samples,
        )

        explanation = self._explainer.explain_instance(
            text_instance=text,
            classifier_fn=predictor.predict_proba_for_lime,
            num_features=self.num_features,
            num_samples=self.num_samples,
            labels=[self._SPAM_CLASS_IDX],
        )

        # Extract (word, score) pairs for the spam class
        # Positive score → word increases spam probability
        # Negative score → word decreases spam probability (ham indicator)
        raw_weights: list[tuple[str, float]] = explanation.as_list(
            label=self._SPAM_CLASS_IDX
        )
        word_weights = dict(raw_weights)

        top_spam = sorted(
            [(w, s) for w, s in word_weights.items() if s > 0],
            key=lambda x: x[1],
            reverse=True,
        )
        top_ham = sorted(
            [(w, abs(s)) for w, s in word_weights.items() if s < 0],
            key=lambda x: x[1],
            reverse=True,
        )

        explanation_text = self._build_summary(top_spam, top_ham)

        if top_spam:
            logger.info(
                "Top spam word: '%s' (weight=%.4f)",
                top_spam[0][0],
                top_spam[0][1],
            )

        return ExplanationResult(
            top_spam_words=top_spam[:10],
            top_ham_words=top_ham[:10],
            all_word_weights=word_weights,
            explanation_text=explanation_text,
        )

    def _build_summary(
        self,
        top_spam: list[tuple[str, float]],
        top_ham: list[tuple[str, float]],
    ) -> str:
        """Build a concise human-readable explanation summary."""
        parts: list[str] = []

        if top_spam:
            words = ", ".join(f"'{w}'" for w, _ in top_spam[:5])
            parts.append(f"Spam signals: {words}")

        if top_ham:
            words = ", ".join(f"'{w}'" for w, _ in top_ham[:5])
            parts.append(f"Legitimacy signals: {words}")

        if not parts:
            return "No clear word-level signals were identified."

        return " | ".join(parts)
