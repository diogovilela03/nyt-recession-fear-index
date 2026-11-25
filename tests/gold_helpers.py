"""Shared gold-set test helpers (synthetic data only)."""

import hashlib

import numpy as np
import pandas as pd

from fearindex.gold_config import GoldConfig

MACRO = "United States Economy"


def synthetic_articles(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sessions = pd.to_datetime("2019-01-02") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    groups = rng.choice(["business", "economics", "us", "opinion"], n)
    subjects = [[MACRO] if rng.random() < 0.3 else ["Baseball"] for _ in range(n)]
    ids = [hashlib.sha256(str(i).encode()).hexdigest()[:16] for i in range(n)]
    return pd.DataFrame(
        {"article_id": ids, "session": sessions, "section_group": groups, "subjects": subjects}
    )


def approved(cfg: GoldConfig, **draw) -> GoldConfig:
    small = cfg.draw.model_copy(
        update={"uniform": 20, "enriched": 20, "enrich_subjects": ("United States Economy",)} | draw
    )
    labelling = cfg.labelling.model_copy(update={"guide_approved": True})
    splits = cfg.splits.model_copy(update={"dev": 6, "initial_target": 30})
    relabel = cfg.relabel.model_copy(update={"n": 5})
    return cfg.model_copy(
        update={"draw": small, "labelling": labelling, "splits": splits, "relabel": relabel}
    )


def unapproved(cfg: GoldConfig) -> GoldConfig:
    labelling = cfg.labelling.model_copy(update={"guide_approved": False})
    return approved(cfg).model_copy(update={"labelling": labelling})
