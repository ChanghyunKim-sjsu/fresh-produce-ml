"""Evaluation measures. Pure functions on NumPy arrays."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

# Fixed before the test split was read: the app answers only when, on validation,
# answers at that confidence or higher are right at least this often.
TARGET_ANSWERED_ACCURACY = 0.80


def classification_report(truth: np.ndarray, probabilities: np.ndarray, labels) -> dict:
    """Accuracy, per-class precision/recall/F1, confusion and ranking scores."""
    indices = np.arange(len(labels))
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=indices, zero_division=0
    )
    per_class = {}
    for i, label in enumerate(labels):
        positive = truth == i
        scored = positive.any() and not positive.all()
        per_class[label] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "roc_auc": float(roc_auc_score(positive, probabilities[:, i])) if scored else None,
            "pr_auc": (
                float(average_precision_score(positive, probabilities[:, i])) if scored else None
            ),
        }
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(truth, predicted, labels=indices, average="macro", zero_division=0)
        ),
        "per_class": per_class,
        "confusion": confusion_matrix(truth, predicted, labels=indices).tolist(),
    }


def fit_temperature(logits: np.ndarray, truth: np.ndarray) -> float:
    """Single number that divides the logits and minimises negative log-likelihood."""

    def loss(log_temperature: float) -> float:
        scaled = log_softmax(logits / np.exp(log_temperature), axis=1)
        return float(-scaled[np.arange(len(truth)), truth].mean())

    result = minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return softmax(logits / temperature, axis=1)


def reliability(truth: np.ndarray, probs: np.ndarray, bins: int = 10) -> dict:
    """Confidence against accuracy in equal-width bins, and the expected gap (ECE)."""
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == truth
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        inside = which == b
        if inside.any():
            mean_confidence = float(confidence[inside].mean())
            accuracy = float(correct[inside].mean())
            ece += inside.mean() * abs(accuracy - mean_confidence)
            rows.append(
                {
                    "bin_low": b / bins,
                    "confidence": mean_confidence,
                    "accuracy": accuracy,
                    "count": int(inside.sum()),
                }
            )
    return {"ece": float(ece), "bins": rows}


def coverage_curve(truth: np.ndarray, probs: np.ndarray, thresholds=None) -> list:
    """For each threshold: share of images answered and accuracy among them."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 1.0, 0.01), 2)
    confidence, correct = probs.max(axis=1), probs.argmax(axis=1) == truth
    rows = []
    for threshold in thresholds:
        answered = confidence >= threshold
        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(answered.mean()),
                "accuracy": float(correct[answered].mean()) if answered.any() else None,
            }
        )
    return rows


def choose_threshold(curve: list, target: float = TARGET_ANSWERED_ACCURACY) -> float | None:
    """Lowest threshold whose answered accuracy reaches the target, if any."""
    for row in curve:
        if row["accuracy"] is not None and row["accuracy"] >= target:
            return row["threshold"]
    return None


def group_bootstrap(
    truth: np.ndarray, predicted: np.ndarray, groups: np.ndarray,
    classes: int, rounds: int = 2000, seed: int = 0,
) -> dict:
    """95% interval of macro-F1, resampling whole groups with replacement."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    scores = []
    for _ in range(rounds):
        drawn = rng.integers(len(members), size=len(members))
        index = np.concatenate([members[i] for i in drawn])
        scores.append(
            f1_score(truth[index], predicted[index], labels=np.arange(classes),
                     average="macro", zero_division=0)
        )
    low, high = np.percentile(scores, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "groups": len(members)}
