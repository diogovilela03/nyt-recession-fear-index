"""Gold draw: arm sizes, stratification, inclusion probabilities, determinism (synthetic data)."""

import numpy as np
import pandas as pd
import pytest
from tests.gold_helpers import MACRO, synthetic_articles

from fearindex.config import PROJECT_ROOT
from fearindex.gold.sampling import DRAW_COLUMNS, DrawError, allocate, design_frame, draw_gold
from fearindex.gold_config import DrawConfig, load_gold_config

ARTICLES = synthetic_articles()
CFG = DrawConfig(version="v1", seed=7, uniform=40, enriched=40, enrich_subjects=(MACRO,))


def test_draw_has_both_arms_unique_ids_and_order() -> None:
    draw = draw_gold(ARTICLES, CFG, dev=12)
    assert list(draw.columns) == list(DRAW_COLUMNS)
    assert draw["arm"].value_counts().to_dict() == {"uniform": 40, "enriched": 40}
    assert draw["article_id"].is_unique
    assert draw["draw_order"].tolist() == list(range(1, 81))
    assert (draw["split"] == "dev").sum() == 12
    assert draw.loc[draw["draw_order"] <= 12, "split"].eq("dev").all()


def test_enriched_arm_comes_from_the_keyword_pool() -> None:
    draw = draw_gold(ARTICLES, CFG, dev=12)
    assert draw.loc[draw["arm"] == "enriched", "in_pool"].all()


def test_draw_is_deterministic_and_ignores_input_row_order() -> None:
    shuffled = ARTICLES.sample(frac=1.0, random_state=3)
    a = draw_gold(ARTICLES, CFG, dev=12)
    b = draw_gold(shuffled, CFG, dev=12)
    pd.testing.assert_frame_equal(a, b)
    other = draw_gold(ARTICLES, CFG.model_copy(update={"seed": 8}), dev=12)
    assert set(other["article_id"]) != set(a["article_id"])


def test_inclusion_probabilities_and_weights() -> None:
    draw = draw_gold(ARTICLES, CFG, dev=12)
    p_u = 40 / len(ARTICLES)
    outside = draw[~draw["in_pool"]]
    assert np.allclose(outside["pi"], p_u)
    assert (draw.loc[draw["in_pool"], "pi"] > p_u).all()  # pool rows also had the enriched chance
    assert np.allclose(draw["weight"], 1 / draw["pi"])
    assert draw["pi"].between(0, 1).all()


def test_weights_give_unbiased_estimates_over_repeated_draws() -> None:
    """Monte Carlo over 150 draws: weighted estimates of a known share hit the truth.

    The item is relevant for a random half of keyword-pool articles, so the enriched arm
    oversamples it; unweighted estimates would be far too high."""
    arts = synthetic_articles(3000)
    rng = np.random.default_rng(1)
    flag = arts["subjects"].map(lambda s: MACRO in s) & (rng.random(len(arts)) < 0.5)
    truth = dict(zip(arts["article_id"], flag.astype(float), strict=True))
    cfg = CFG.model_copy(update={"uniform": 150, "enriched": 150})
    ht, raw, mass = [], [], []
    for seed in range(150):
        d = draw_gold(arts, cfg.model_copy(update={"seed": seed}), dev=10)
        y = d["article_id"].map(truth)
        ht.append((d["weight"] * y).sum() / len(arts))
        raw.append(y.mean())
        mass.append(d["weight"].sum() / len(arts))
    assert np.mean(ht) == pytest.approx(flag.mean(), abs=0.003)  # ~4 standard errors
    assert np.mean(mass) == pytest.approx(1.0, abs=0.005)
    assert np.mean(raw) > flag.mean() + 0.05  # the design does oversample, weights matter


def test_allocate_is_proportional_and_sums_exactly() -> None:
    sizes = pd.Series({"a": 50, "b": 30, "c": 20})
    assert allocate(sizes, 10).to_dict() == {"a": 5, "b": 3, "c": 2}
    assert allocate(sizes, 7).sum() == 7
    assert allocate(pd.Series({"a": 1, "b": 99}), 100).to_dict() == {"a": 1, "b": 99}


def test_allocate_rejects_more_than_the_pool() -> None:
    with pytest.raises(DrawError, match="pool has 3"):
        allocate(pd.Series({"a": 3}), 4)


def test_too_small_table_raises() -> None:
    with pytest.raises(DrawError, match="uniform arm"):
        draw_gold(ARTICLES.head(10), CFG, dev=5)


def test_design_frame_strata_are_quarter_and_group() -> None:
    frame = design_frame(ARTICLES.head(3), (MACRO,))
    assert frame["stratum"].str.match(r"^\d{4}Q[1-4]\|\w+$").all()
    assert frame["article_id"].is_monotonic_increasing


def test_project_gold_config_matches_the_guide_approval() -> None:
    cfg = load_gold_config()
    assert cfg.draw.total == 400 and cfg.splits.dev == 60
    guide = (PROJECT_ROOT / "docs" / "LABELLING_GUIDE.md").read_text(encoding="utf-8")
    title = guide.splitlines()[0]
    assert cfg.labelling.guide_version in title
    assert cfg.labelling.guide_approved == ("APPROVED" in title)  # flag and guide agree
