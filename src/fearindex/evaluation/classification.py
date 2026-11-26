"""Gold-set metrics (PLAN.md 1.5), fixed in advance.

Primary: relevance F1 (models that score relevance); stance macro-F1 on human-relevant articles.
Secondary: multiclass Brier and expected calibration error on stance, Spearman between the score
s = P(fear) - P(no_fear) and the -1/0/+1 label (+1 = fear). Uncertainty: percentile bootstrap over
articles; model comparisons are paired (paired bootstrap, McNemar), never overlapping CIs.

Two views for the tone models A-C (PLAN.md 1.4): "relevant" (human-relevant articles only) and
"all" (every article; a not-relevant article counts as neutral_mixed, i.e. carries no fear
signal, which reproduces applying a tone model to the whole feed).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import f1_score

STANCES = ("fear", "neutral_mixed", "no_fear")
PROBS = [f"p_{s}" for s in STANCES]
SIGN = {"fear": 1.0, "neutral_mixed": 0.0, "no_fear": -1.0}
ECE_BINS = 10
RELEVANCE_THRESHOLD = 0.5


def stance_probs(scores: pd.DataFrame) -> np.ndarray:
    return scores[PROBS].to_numpy(dtype=float)


def stance_pred(probs: np.ndarray) -> np.ndarray:
    return np.array(STANCES)[probs.argmax(axis=1)]


def onehot(labels: pd.Series) -> np.ndarray:
    return np.stack([(labels == s).to_numpy(dtype=float) for s in STANCES], axis=1)


def macro_f1(y: pd.Series, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, labels=list(STANCES), average="macro", zero_division=0))


def relevance_f1(y_relevant: pd.Series, p_relevant: np.ndarray) -> float:
    pred = p_relevant >= RELEVANCE_THRESHOLD
    return float(f1_score(y_relevant.astype(bool), pred, zero_division=0))


def brier(y: pd.Series, probs: np.ndarray) -> float:
    return float(((probs - onehot(y)) ** 2).sum(axis=1).mean())


def ece(y: pd.Series, probs: np.ndarray, bins: int = ECE_BINS) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    conf = probs.max(axis=1)
    correct = stance_pred(probs) == y.to_numpy()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def reliability_bins(y: pd.Series, probs: np.ndarray, bins: int = ECE_BINS) -> list[dict]:
    """Data for a reliability diagram (drawn in the report notebook)."""
    conf = probs.max(axis=1)
    correct = stance_pred(probs) == y.to_numpy()
    idx = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    out = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            out.append(
                {
                    "bin": b,
                    "n": int(mask.sum()),
                    "confidence": float(conf[mask].mean()),
                    "accuracy": float(correct[mask].mean()),
                }
            )
    return out


def spearman(y: pd.Series, probs: np.ndarray) -> float | None:
    score = probs[:, 0] - probs[:, 2]
    target = y.map(SIGN).to_numpy()
    if np.std(score) == 0 or np.std(target) == 0:
        return None
    return float(spearmanr(score, target).statistic)


def bootstrap_ci(
    frame: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float | None],
    n_boot: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float | None, float | None]:
    """Percentile CI from resampling rows of `frame` with replacement."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        value = metric(frame.iloc[rng.integers(0, len(frame), len(frame))])
        if value is not None and np.isfinite(value):
            stats.append(value)
    if not stats:
        return None, None
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def paired_bootstrap(
    frame: pd.DataFrame,
    metric_a: Callable[[pd.DataFrame], float | None],
    metric_b: Callable[[pd.DataFrame], float | None],
    n_boot: int,
    seed: int,
) -> dict:
    """Difference b - a on the same resampled articles: point, 95% CI, two-sided p."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sample = frame.iloc[rng.integers(0, len(frame), len(frame))]
        a, b = metric_a(sample), metric_b(sample)
        if a is not None and b is not None:
            diffs.append(b - a)
    point = (metric_b(frame) or 0.0) - (metric_a(frame) or 0.0)
    if not diffs:
        return {"diff": point, "ci": [None, None], "p": None}
    d = np.array(diffs)
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {
        "diff": float(point),
        "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "p": p,
    }


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness."""
    b_only = int((~correct_a & correct_b).sum())
    a_only = int((correct_a & ~correct_b).sum())
    n = a_only + b_only
    p = float(binomtest(b_only, n, 0.5).pvalue) if n else 1.0
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p": p}


def fit_temperature(y: pd.Series, probs: np.ndarray) -> float:
    """Temperature T minimising the stance NLL of softmax(log p / T); fitted on dev only."""
    logp = np.log(np.clip(probs, 1e-12, 1))
    target = onehot(y).argmax(axis=1)

    def nll(t: float) -> float:
        scaled = apply_temperature_log(logp, t)
        return float(-scaled[np.arange(len(target)), target].mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def apply_temperature_log(logp: np.ndarray, t: float) -> np.ndarray:
    z = logp / t
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    return np.exp(apply_temperature_log(np.log(np.clip(probs, 1e-12, 1)), t))
