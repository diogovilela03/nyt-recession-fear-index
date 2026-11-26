"""Gold-set items for scoring and evaluation, and the test-split lock.

The test split is touched only in a final, logged run (CLAUDE.md): scoring or evaluating it needs
`--final`, which is refused until Phase 3 is closed (re-label pass complete and every reference
disagreement adjudicated) and is recorded in data/processed/final_runs.jsonl.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fearindex.data.cache import write_bytes_durable
from fearindex.gold import reference as ref
from fearindex.gold.adjudication import disagreement_queue
from fearindex.gold.labels import current, final_labels, label_class, load_labels
from fearindex.gold.queue import GoldPaths
from fearindex.gold.workspace import load_items
from fearindex.gold_config import GoldConfig
from fearindex.models.base import ModelId
from fearindex.models_config import ModelsConfig, load_hypotheses

SPLITS = ("dev", "test")


class SplitLockedError(RuntimeError):
    """The test split was requested outside a final run, or before Phase 3 is closed."""


def gold_paths(cfg: GoldConfig, data_dir: Path) -> GoldPaths:
    return GoldPaths(data_dir / "gold", cfg.draw.version)


def labelled_items(cfg: GoldConfig, data_dir: Path, split: str) -> pd.DataFrame:
    """Labelled gold articles of one split: id, text, split, gold class (no text is written)."""
    paths = gold_paths(cfg, data_dir)
    items = load_items(data_dir / "interim" / "articles.parquet", pd.read_parquet(paths.draw))
    gold = final_labels(load_labels(paths.labels))
    gold = gold.assign(gold_class=label_class(gold["relevant"], gold["stance"]))
    cols = ["article_id", "gold_class", "relevant", "stance", "source"]
    base = items[["article_id", "draw_order", "split", "text"]].reset_index(drop=True)
    out = base.merge(gold[cols], on="article_id")
    return out[out["split"] == split].sort_values("draw_order").reset_index(drop=True)


def phase3_open_items(cfg: GoldConfig, data_dir: Path) -> list[str]:
    """What still blocks closing Phase 3 (empty when closed)."""
    paths = gold_paths(cfg, data_dir)
    labels = load_labels(paths.labels)
    problems = []
    relabelled = len(current(labels, "relabel"))
    if relabelled < cfg.relabel.n:
        problems.append(f"re-label {relabelled}/{cfg.relabel.n}")
    stored = ref.load_reference(paths.reference)
    reference = ref.current_reference(stored, cfg.reference, ref.load_prompt(cfg.reference))
    order = pd.read_parquet(paths.draw).set_index("article_id")["draw_order"]
    pending = set(disagreement_queue(current(labels, "first"), reference, order, set()))
    pending -= set(current(labels, "adjudicate")["article_id"])
    if pending:
        problems.append(f"{len(pending)} reference disagreements not adjudicated")
    return problems


def check_split(split: str, final: bool, cfg: GoldConfig, data_dir: Path) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if split == "test" and not final:
        raise SplitLockedError("the test split is used only in a final run (--final)")
    if final and split != "test":
        raise SplitLockedError("--final applies to the test split only")
    if final and (blockers := phase3_open_items(cfg, data_dir)):
        raise SplitLockedError(f"Phase 3 is not closed: {'; '.join(blockers)}")


def log_final_run(data_dir: Path, kind: str, model_ids: list[ModelId]) -> Path:
    """Append one record per final run (what was run, with which revisions and prompts)."""
    path = data_dir / "processed" / "final_runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "at": datetime.now(UTC).isoformat(),
        "kind": kind,
        "models": [m.__dict__ for m in model_ids],
    }
    old = path.read_bytes() if path.exists() else b""
    write_bytes_durable(path, old + (json.dumps(record) + "\n").encode("utf-8"))
    return path


def model_id_of(key: str, cfg: ModelsConfig) -> ModelId:
    """The (revision, prompt) identity of a configured model, without loading weights."""
    if key in cfg.tone:
        return ModelId(key, cfg.tone[key].revision)
    if key in cfg.zeroshot:
        z = cfg.zeroshot[key]
        load_hypotheses(z)  # fail early on a missing or invalid hypotheses file
        return ModelId(key, z.revision, z.prompt_ver)
    if key in cfg.llm:
        e = cfg.llm[key]
        return ModelId(key, f"{e.revision}+{Path(e.runtime).name}", e.prompt_ver)
    raise KeyError(f"unknown model {key!r}; configured: {', '.join(cfg.keys)}")
