"""
Classifier definitions and pipeline factory for the Email Intelligence Platform.

Five classifiers are compared in this project. Each was chosen to demonstrate
a different ML concept — this is important for interviews and for the
model comparison dashboard.

Classifier rationale (know these for interviews):

    Multinomial Naive Bayes:
        The classic text classification baseline. Based on Bayes' theorem with
        the 'naive' conditional independence assumption between features. Despite
        this unrealistic assumption, MNB works surprisingly well for spam detection.
        It's fast, interpretable, and probabilistic by design.
        alpha=0.1 (Laplace smoothing) prevents zero-probability issues.

    Logistic Regression:
        A strong linear baseline with naturally calibrated probability output.
        L2 regularization (default) prevents overfitting. class_weight='balanced'
        adjusts the decision boundary for imbalanced datasets. The lbfgs solver
        is efficient for medium-sized datasets.

    Linear SVM (Calibrated):
        Often the top performer for high-dimensional text classification because
        text data is nearly linearly separable in TF-IDF space. LinearSVC finds
        the maximum margin decision boundary. Since LinearSVC has no predict_proba,
        we wrap it with CalibratedClassifierCV(method='sigmoid') which adds
        Platt scaling to produce probability outputs. This is the production
        technique for calibrating SVMs.

    Random Forest:
        An ensemble of 100 decision trees trained on random feature subsets
        (bagging). Provides native feature importance scores. Less suited to
        sparse TF-IDF text than linear models but included for comparison and
        its interpretability in feature importance analysis.

    SGD Classifier:
        Stochastic Gradient Descent with modified Huber loss. The key advantage:
        it can learn incrementally (online learning) without loading all data into
        memory. 'modified_huber' is more robust to outliers than log loss and
        natively supports predict_proba. Demonstrates knowledge of scalable ML.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import MODEL
from src.logger import get_logger
from src.vectorizer import build_feature_pipeline

logger = get_logger(__name__)


# ─── Classifier Metadata ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class ClassifierInfo:
    """
    Metadata about a classifier for UI display and documentation.

    Frozen to prevent accidental mutation of display information.
    """

    name: str
    short_name: str
    description: str
    strengths: list[str]
    why_chosen: str
    color: str  # Hex color for visualization


CLASSIFIER_INFO: dict[str, ClassifierInfo] = {
    "naive_bayes": ClassifierInfo(
        name="Multinomial Naive Bayes",
        short_name="Naive Bayes",
        description="Probabilistic classifier applying Bayes' theorem with feature independence assumption.",
        strengths=[
            "Fast training",
            "Interpretable probabilities",
            "Excellent text baseline",
        ],
        why_chosen=(
            "Industry-standard text classification baseline since the 1990s. "
            "Despite the 'naive' independence assumption (clearly violated in real text), "
            "it achieves strong performance on spam detection due to the bag-of-words representation."
        ),
        color="#4FC3F7",
    ),
    "logistic_regression": ClassifierInfo(
        name="Logistic Regression",
        short_name="Logistic Reg.",
        description="Linear model with sigmoid output and L2 regularization.",
        strengths=["Calibrated probabilities", "L2 regularization", "Fast inference"],
        why_chosen=(
            "Strong linear baseline with naturally calibrated probability output. "
            "class_weight='balanced' adjusts for class imbalance by increasing the "
            "penalty for misclassifying the minority (spam) class."
        ),
        color="#81C784",
    ),
    "linear_svm": ClassifierInfo(
        name="Linear SVM (Calibrated)",
        short_name="Linear SVM",
        description="Maximum margin linear classifier with Platt scaling for probability output.",
        strengths=["Best for sparse text", "Maximum margin principle", "Robust"],
        why_chosen=(
            "LinearSVC consistently outperforms other methods on TF-IDF features because "
            "text in high-dimensional TF-IDF space is nearly linearly separable. "
            "Wrapped with CalibratedClassifierCV (Platt scaling) to add probability output."
        ),
        color="#FFB74D",
    ),
    "random_forest": ClassifierInfo(
        name="Random Forest",
        short_name="Random Forest",
        description="Ensemble of 100 decision trees with bootstrap sampling.",
        strengths=["Feature importance", "Handles non-linearity", "Robust to outliers"],
        why_chosen=(
            "Provides interpretable feature importance scores. Demonstrates knowledge "
            "of ensemble methods. Less optimal than linear models for TF-IDF but "
            "valuable for its feature analysis capabilities."
        ),
        color="#CE93D8",
    ),
    "sgd_classifier": ClassifierInfo(
        name="SGD Classifier",
        short_name="SGD",
        description="Online learning via stochastic gradient descent with modified Huber loss.",
        strengths=["Scalable to large datasets", "Online learning", "Fast"],
        why_chosen=(
            "Demonstrates knowledge of scalable ML. 'modified_huber' loss is more robust "
            "to outliers than log loss and supports predict_proba natively. "
            "Can update incrementally without retraining from scratch."
        ),
        color="#F48FB1",
    ),
}


# ─── Classifier Factory ───────────────────────────────────────────────────────


def get_classifiers() -> dict[str, object]:
    """
    Return fresh configured classifier instances.

    Returns new instances each call — this prevents state leakage between
    pipeline builds. Each instance is unfitted.

    class_weight='balanced' note:
        Automatically adjusts class weights inversely proportional to class
        frequency. For a dataset with 4:1 ham:spam ratio, spam gets 4x higher
        misclassification penalty. This is mathematically equivalent to
        oversampling the minority class.

        MultinomialNB does not support class_weight. It is included as a
        baseline regardless; its probabilistic framework partially compensates
        through prior probabilities.

    Returns:
        Dict mapping classifier key strings to unfitted estimator instances.
    """
    return {
        "naive_bayes": MultinomialNB(alpha=0.1),
        "logistic_regression": LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=MODEL.random_state,
        ),
        "linear_svm": CalibratedClassifierCV(
            estimator=LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=MODEL.random_state,
                max_iter=2000,
            ),
            cv=3,
            method="sigmoid",  # Platt scaling
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=MODEL.random_state,
            n_jobs=-1,
        ),
        "sgd_classifier": SGDClassifier(
            loss="modified_huber",
            class_weight="balanced",
            random_state=MODEL.random_state,
            max_iter=1000,
            tol=1e-3,
        ),
    }


def build_pipeline(classifier_key: str) -> Pipeline:
    """
    Build a complete sklearn Pipeline for the given classifier key.

    Full pipeline structure:
        Pipeline([
            ('features', FeatureUnion([
                ('text_features', Pipeline([preprocessor → tfidf])),
                ('custom_features', EmailFeatureExtractor()),
            ])),
            ('classifier', <estimator>),
        ])

    Each call creates a fresh pipeline with a new FeatureUnion instance.
    This ensures training one model's pipeline does not affect others.

    Args:
        classifier_key: One of the keys in CLASSIFIER_INFO.

    Returns:
        An unfitted Pipeline ready for .fit(X_train, y_train).

    Raises:
        ValueError: If classifier_key is not recognized.
    """
    available = get_classifiers()

    if classifier_key not in available:
        raise ValueError(
            f"Unknown classifier: '{classifier_key}'. "
            f"Available keys: {sorted(available.keys())}"
        )

    logger.debug("Building pipeline for classifier: %s", classifier_key)

    return Pipeline(
        [
            ("features", build_feature_pipeline()),
            ("classifier", available[classifier_key]),
        ]
    )
