"""Gold-set metrics: known cases for F1, Brier, ECE, Spearman, bootstrap, McNemar, temperature."""

import numpy as np
import pandas as pd
import pytest

from fearindex.evaluation import classification as clf
from fearindex.evaluation.gold_report import fit_temperatures, gold_report, joined

Y = pd.Series(["fear", "neutral_mixed", "no_fear", "fear"])
PERFECT = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
UNIFORM = np.full((4, 3), 1 / 3)


def test_macro_f1_and_relevance_f1() -> None:
    assert clf.macro_f1(Y, clf.stance_pred(PERFECT)) == pytest.approx(1.0)
    pred = np.array(["fear", "fear", "no_fear", "fear"])  # neutral never predicted
    assert clf.macro_f1(Y, pred) == pytest.approx((0.8 + 0 + 1) / 3)
    assert clf.relevance_f1(
        pd.Series([True, True, False]), np.array([0.9, 0.2, 0.1])
    ) == pytest.approx(2 / 3)


def test_brier_is_zero_when_perfect_and_two_thirds_when_uniform() -> None:
    assert clf.brier(Y, PERFECT) == pytest.approx(0.0)
    assert clf.brier(Y, UNIFORM) == pytest.approx(2 / 3)


def test_ece_measures_confidence_minus_accuracy() -> None:
    assert clf.ece(Y, PERFECT) == pytest.approx(0.0)
    overconfident = np.array(
        [[0.9, 0.05, 0.05]] * 4
    )  # always says fear at 0.9; right half the time
    assert clf.ece(Y, overconfident) == pytest.approx(0.4)
    bins = clf.reliability_bins(Y, overconfident)
    assert bins == [{"bin": 9, "n": 4, "confidence": 0.9, "accuracy": 0.5}]


def test_spearman_uses_fear_minus_no_fear() -> None:
    assert clf.spearman(Y, PERFECT) == pytest.approx(1.0)
    assert clf.spearman(Y, UNIFORM) is None  # constant score


def test_bootstrap_ci_and_paired_bootstrap() -> None:
    frame = pd.DataFrame({"x": np.arange(100, dtype=float)})
    lo, hi = clf.bootstrap_ci(frame, lambda f: f["x"].mean(), n_boot=300, seed=1)
    assert lo < 49.5 < hi and hi - lo < 25
    same = clf.paired_bootstrap(frame, lambda f: f["x"].mean(), lambda f: f["x"].mean(), 200, 1)
    assert same["diff"] == 0 and same["p"] == 1.0
    better = clf.paired_bootstrap(
        frame, lambda f: f["x"].mean(), lambda f: f["x"].mean() + 1, 200, 1
    )
    assert better["diff"] == pytest.approx(1.0) and better["p"] == 0.0


def test_mcnemar_exact() -> None:
    a = np.array([True] * 10 + [False] * 10)
    b = np.array([True] * 10 + [True] * 10)
    out = clf.mcnemar(a, b)
    assert out["b_only_correct"] == 10 and out["a_only_correct"] == 0
    assert out["p"] == pytest.approx(2 * 0.5**10)
    assert clf.mcnemar(a, a)["p"] == 1.0


def test_temperature_softens_overconfident_probabilities() -> None:
    rng = np.random.default_rng(0)
    y = pd.Series(rng.choice(list(clf.STANCES), 300))
    probs = np.full((300, 3), 0.01)
    right = rng.random(300) < 0.6  # 60% accurate but 98% confident
    for i, label in enumerate(y):
        j = clf.STANCES.index(label) if right[i] else (clf.STANCES.index(label) + 1) % 3
        probs[i, j] = 0.98
    t = clf.fit_temperature(y, probs)
    assert t > 1.5
    assert clf.ece(y, clf.apply_temperature(probs, t)) < clf.ece(y, probs)
    assert np.allclose(clf.apply_temperature(probs, 1.0), probs / probs.sum(1, keepdims=True))


def _items_scores() -> tuple[pd.DataFrame, dict]:
    ids = [f"{i:016x}" for i in range(8)]
    items = pd.DataFrame(
        {
            "article_id": ids,
            "relevant": [True, True, True, True, False, False, False, False],
            "stance": ["fear", "no_fear", "neutral_mixed", "fear", None, None, None, None],
        }
    )
    good = pd.DataFrame(
        {
            "article_id": ids,
            "p_relevant": [0.9] * 4 + [0.1] * 4,
            "p_fear": [0.8, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.1],
            "p_neutral_mixed": [0.1, 0.1, 0.8, 0.1, 0.8, 0.8, 0.8, 0.8],
            "p_no_fear": [0.1, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        }
    )
    tone = good.assign(p_relevant=np.nan, p_fear=0.1, p_neutral_mixed=0.1, p_no_fear=0.8)
    return items, {"A": tone, "D": good}


def test_gold_report_views_and_paired_tests() -> None:
    items, scores = _items_scores()
    temps = fit_temperatures({k: joined(items, s) for k, s in scores.items()})
    report = gold_report(items, scores, baseline="A", n_boot=100, seed=1, temperatures=temps)
    d, a = report["models"]["D"], report["models"]["A"]
    assert d["relevance_f1"] == pytest.approx(1.0) and d["relevant"]["macro_f1"] == pytest.approx(
        1.0
    )
    assert "relevance_f1" not in a and "all" in a  # tone model: no relevance, two views
    assert a["all"]["n"] == 8 and a["relevant"]["n"] == 4
    assert report["paired_vs_A"]["D"]["macro_f1"]["diff"] > 0
    assert "calibrated" in d


def test_joined_refuses_missing_scores() -> None:
    items, scores = _items_scores()
    with pytest.raises(ValueError, match="no score"):
        joined(items, scores["D"].iloc[:5])
