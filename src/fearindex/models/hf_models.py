"""Hugging Face sequence classifiers: tone models A-C and the NLI zero-shot model D.

Weights load from the local HF cache at the pinned revision (no network at scoring time when
HF_HUB_OFFLINE=1). Device: CUDA when available, else CPU; never assumed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fearindex.models.base import NO_PROMPT, ModelId
from fearindex.models_config import Hypotheses, ScoringConfig, ToneModel, ZeroShotModel


def pick_device(setting: str) -> str:
    import torch

    if setting == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if setting == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("scoring.device is cuda but no CUDA device is available")
    return setting


def _load(hf_id: str, revision: str, device: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, revision=revision)
    return tok, model.to(device).eval()


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def label_index(id2label: dict[int, str], name: str) -> int:
    """Index of a label by name, case-insensitive (models disagree on case and order)."""
    matches = [i for i, lab in id2label.items() if lab.casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"label {name!r} not found exactly once in {sorted(id2label.values())}")
    return int(matches[0])


class ToneScorer:
    """A-C: positive / neutral / negative tone mapped to no_fear / neutral_mixed / fear."""

    def __init__(self, key: str, cfg: ToneModel, scoring: ScoringConfig) -> None:
        self.model_id = ModelId(key, cfg.revision, NO_PROMPT)
        self.device = pick_device(scoring.device)
        self.max_length = scoring.max_length
        self.tok, self.model = _load(cfg.hf_id, cfg.revision, self.device)
        id2label = self.model.config.id2label
        self.columns = {
            f"p_{stance}": label_index(id2label, label) for label, stance in cfg.labels.items()
        }

    def score(self, texts: list[str]) -> pd.DataFrame:
        probs = _softmax(self._logits(texts))
        out = {col: probs[:, idx] for col, idx in self.columns.items()}
        return pd.DataFrame({"p_relevant": np.nan, **out})

    def _logits(self, texts: list[str]) -> np.ndarray:
        import torch

        enc = self.tok(
            texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        with torch.no_grad():
            return self.model(**enc.to(self.device)).logits.float().cpu().numpy()


class ZeroShotScorer:
    """D: P(relevant) = P(entail | relevance hypothesis); stance = softmax over the
    entailment log-odds of the three stance hypotheses."""

    def __init__(
        self, key: str, cfg: ZeroShotModel, hyp: Hypotheses, scoring: ScoringConfig
    ) -> None:
        self.model_id = ModelId(key, cfg.revision, cfg.prompt_ver)
        self.device = pick_device(scoring.device)
        self.max_length = scoring.max_length
        self.hyp = hyp
        self.tok, self.model = _load(cfg.hf_id, cfg.revision, self.device)
        self.entail = label_index(self.model.config.id2label, cfg.entailment_label)

    def score(self, texts: list[str]) -> pd.DataFrame:
        rel = self._entail_logodds(texts, self.hyp.relevance)
        stance = np.stack([self._entail_logodds(texts, self.hyp.stance[s]) for s in _ORDER], 1)
        probs = _softmax(stance)
        out = {f"p_{s}": probs[:, i] for i, s in enumerate(_ORDER)}
        return pd.DataFrame({"p_relevant": 1 / (1 + np.exp(-rel)), **out})

    def _entail_logodds(self, texts: list[str], hypothesis: str) -> np.ndarray:
        """log P(entail) - log P(not entail) per text (2-class NLI head)."""
        import torch

        enc = self.tok(
            texts,
            [hypothesis] * len(texts),
            padding=True,
            truncation="only_first",
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(**enc.to(self.device)).logits.float().cpu().numpy()
        logp = np.log(_softmax(logits) + 1e-12)
        return logp[:, self.entail] - np.log(np.clip(1 - np.exp(logp[:, self.entail]), 1e-12, None))


_ORDER = ("fear", "neutral_mixed", "no_fear")
