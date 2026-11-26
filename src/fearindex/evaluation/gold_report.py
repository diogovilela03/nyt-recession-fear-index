"""Gold-set evaluation table: per-model metrics with bootstrap CIs, paired tests vs the baseline.

Inputs are the labelled items of one split (ids + gold labels, no text needed) and each model's
scores. Temperatures are fitted on dev only and applied unchanged to test (PLAN.md 1.5).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.evaluation import classification as clf


def _relevant_view(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame["relevant"].astype(bool)]


def _all_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Every article; not-relevant counts as neutral_mixed (no fear signal)."""
    return frame.assign(
        stance=frame["stance"].where(frame["relevant"].astype(bool), "neutral_mixed")
    )


def joined(items: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    cols = ["article_id", "p_relevant", *clf.PROBS]
    out = items[["article_id", "relevant", "stance"]].merge(
        scores[cols], on="article_id", how="inner"
    )
    if len(out) != len(items):
        raise ValueError(f"{len(items) - len(out)} labelled articles have no score")
    return out


def stance_metrics(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"n": 0}
    probs = clf.stance_probs(frame)
    y = frame["stance"]
    return {
        "n": len(frame),
        "macro_f1": clf.macro_f1(y, clf.stance_pred(probs)),
        "brier": clf.brier(y, probs),
        "ece": clf.ece(y, probs),
        "spearman": clf.spearman(y, probs),
    }


def _macro_f1_of(frame: pd.DataFrame) -> float | None:
    return (
        clf.macro_f1(frame["stance"], clf.stance_pred(clf.stance_probs(frame)))
        if len(frame)
        else None
    )


def _relevance_f1_of(frame: pd.DataFrame) -> float:
    return clf.relevance_f1(frame["relevant"], frame["p_relevant"].to_numpy(dtype=float))


def model_report(frame: pd.DataFrame, n_boot: int, seed: int, temperature: float | None) -> dict:
    """Metrics for one model on one split (frame = labels joined with scores)."""
    has_relevance = frame["p_relevant"].notna().all()
    rel = _relevant_view(frame)
    out: dict = {"n": len(frame), "relevant": stance_metrics(rel)}
    out["relevant"]["macro_f1_ci"] = clf.bootstrap_ci(rel, _macro_f1_of, n_boot, seed)
    if has_relevance:
        out["relevance_f1"] = _relevance_f1_of(frame)
        out["relevance_f1_ci"] = clf.bootstrap_ci(frame, _relevance_f1_of, n_boot, seed)
    else:
        out["all"] = stance_metrics(_all_view(frame))
    if temperature is not None and len(rel):
        probs = clf.apply_temperature(clf.stance_probs(rel), temperature)
        out["calibrated"] = {
            "temperature": temperature,
            "brier": clf.brier(rel["stance"], probs),
            "ece": clf.ece(rel["stance"], probs),
            "reliability": clf.reliability_bins(rel["stance"], probs),
        }
    out["reliability"] = (
        clf.reliability_bins(rel["stance"], clf.stance_probs(rel)) if len(rel) else []
    )
    return out


def paired_vs_baseline(base: pd.DataFrame, other: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Stance on human-relevant articles: paired bootstrap of macro-F1 and McNemar."""
    rel_ids = _relevant_view(base)["article_id"]
    a = base.set_index("article_id").loc[rel_ids].reset_index()
    b = other.set_index("article_id").loc[rel_ids].reset_index()
    both = a.merge(b[["article_id", *clf.PROBS]], on="article_id", suffixes=("_a", "_b"))

    def f1(side: str):
        cols = [f"{p}_{side}" for p in clf.PROBS]
        return lambda f: clf.macro_f1(f["stance"], clf.stance_pred(f[cols].to_numpy(dtype=float)))

    correct = {
        side: clf.stance_pred(both[[f"{p}_{side}" for p in clf.PROBS]].to_numpy(dtype=float))
        == both["stance"].to_numpy()
        for side in ("a", "b")
    }
    return {
        "macro_f1": clf.paired_bootstrap(both, f1("a"), f1("b"), n_boot, seed),
        "mcnemar": clf.mcnemar(np.asarray(correct["a"]), np.asarray(correct["b"])),
    }


def fit_temperatures(frames: dict[str, pd.DataFrame]) -> dict[str, float]:
    """One temperature per model, from human-relevant dev articles."""
    out = {}
    for key, frame in frames.items():
        rel = _relevant_view(frame)
        if len(rel):
            out[key] = clf.fit_temperature(rel["stance"], clf.stance_probs(rel))
    return out


def gold_report(
    items: pd.DataFrame,
    scores: dict[str, pd.DataFrame],
    baseline: str,
    n_boot: int,
    seed: int,
    temperatures: dict[str, float],
) -> dict:
    frames = {key: joined(items, s) for key, s in scores.items()}
    report = {
        "n_articles": len(items),
        "n_relevant": int(items["relevant"].astype(bool).sum()),
        "models": {
            k: model_report(f, n_boot, seed, temperatures.get(k)) for k, f in frames.items()
        },
    }
    if baseline in frames:
        report["paired_vs_" + baseline] = {
            k: paired_vs_baseline(frames[baseline], f, n_boot, seed)
            for k, f in frames.items()
            if k != baseline
        }
    return report
