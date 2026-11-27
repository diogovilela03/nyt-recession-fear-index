"""Sector tags from model E: one letter per article, probabilities from its log-probs.

The prompt (prompts/llm_sectors_v1.txt) asks for the GICS sector an article is mainly about,
A-K, or L when it is about the economy as a whole. P(letter) is renormalised over the twelve
letters, so an article's sector weights p_A..p_K sum to 1 - p_L: an article contributes to a
sector series in proportion to how sure E is that it is about that sector. Rows are probabilities
only (no text) and live in data/processed/sector_tags/<key>/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fearindex.models.base import ModelId, ScoreError, ScoreStore
from fearindex.models.llm import LlamaServer, first_token_logprobs, letter_probs
from fearindex.models_config import PROMPTS_DIR, LlmModel
from fearindex.sectors_config import SectorsConfig

KEY_COLUMNS = ("article_id", "model", "model_rev", "prompt_ver")


def tag_columns(cfg: SectorsConfig) -> tuple[str, ...]:
    return (*KEY_COLUMNS, *(f"p_{k}" for k in cfg.letters))


def tag_store(root: Path, key: str, cfg: SectorsConfig) -> ScoreStore:
    return ScoreStore(root / "sector_tags", key, columns=tag_columns(cfg))


def tagger_id(key: str, llm: LlmModel, cfg: SectorsConfig) -> ModelId:
    return ModelId(key, f"{llm.revision}+{Path(llm.runtime).name}", cfg.prompt_ver)


def validate_tags(frame: pd.DataFrame, cfg: SectorsConfig, tol: float = 1e-4) -> pd.DataFrame:
    probs = frame[[f"p_{k}" for k in cfg.letters]].to_numpy(dtype=float)
    if np.isnan(probs).any() or (probs < -tol).any() or (probs > 1 + tol).any():
        raise ScoreError("sector probabilities must be within [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ScoreError("sector probabilities must sum to 1")
    return frame


class SectorTagger:
    """Scorer-protocol object: texts -> p_<letter> per text, via a running llama-server."""

    def __init__(
        self, key: str, llm: LlmModel, cfg: SectorsConfig, server: LlamaServer | None = None
    ) -> None:
        self.model_id = tagger_id(key, llm, cfg)
        self.llm, self.cfg = llm, cfg
        self.system = (PROMPTS_DIR / cfg.prompt).read_text(encoding="utf-8")
        self.server = server or LlamaServer(llm)
        self.session = requests.Session()
        self._started = False

    def score(self, texts: list[str]) -> pd.DataFrame:
        if not self._started:
            self.server.start()
            self._started = True
        rows = []
        for text in texts:
            top = first_token_logprobs(self.session, self.server, self.llm, self.system, text)
            probs = letter_probs(top, self.cfg.letters)
            rows.append({f"p_{k}": v for k, v in probs.items()})
        return pd.DataFrame(rows)

    def close(self) -> None:
        self.session.close()
        self.server.close()
