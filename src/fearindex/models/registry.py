"""Build a scorer for a configured model key (weights load lazily, only when scoring)."""

from __future__ import annotations

from fearindex.models.base import Scorer
from fearindex.models_config import ModelsConfig, load_hypotheses


def build_scorer(key: str, cfg: ModelsConfig) -> Scorer:
    from fearindex.models.hf_models import ToneScorer, ZeroShotScorer

    if key in cfg.tone:
        return ToneScorer(key, cfg.tone[key], cfg.scoring)
    if key in cfg.zeroshot:
        z = cfg.zeroshot[key]
        return ZeroShotScorer(key, z, load_hypotheses(z), cfg.scoring)
    if key in cfg.llm:
        from fearindex.models.llm import LlmScorer

        return LlmScorer(key, cfg.llm[key])
    raise KeyError(f"unknown model {key!r}; configured: {', '.join(cfg.keys)}")
