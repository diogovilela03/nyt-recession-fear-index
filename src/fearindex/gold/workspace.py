"""Labelling workspace: joins the draw to article text locally and records clicks.

Text is read from data/interim/articles.parquet at labelling time and never written anywhere;
only `LabelEvent`s (ids + labels + notes) are persisted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fearindex.gold import reference as ref
from fearindex.gold.adjudication import blind_options, candidate_classes, disagreement_queue
from fearindex.gold.labels import (
    LabelEvent,
    append_label,
    check_note,
    current,
    load_labels,
    now_utc,
)
from fearindex.gold.queue import GoldPaths, relabel_opens_at
from fearindex.gold_config import GoldConfig

ITEM_COLUMNS = ["article_id", "published_et", "headline", "abstract", "text"]  # draw has the rest
CHOICES = {  # button -> (relevant, stance)
    "not_relevant": (False, None),
    "fear": (True, "fear"),
    "neutral_mixed": (True, "neutral_mixed"),
    "no_fear": (True, "no_fear"),
}


class WorkspaceError(RuntimeError):
    """The gold workspace is missing a file or isn't allowed to start."""


def load_items(articles_path: Path, draw: pd.DataFrame) -> pd.DataFrame:
    """Draw rows with their headline/abstract; fails if any drawn id is missing."""
    ids = set(draw["article_id"])
    text = pd.read_parquet(articles_path, columns=ITEM_COLUMNS)
    text = text[text["article_id"].isin(ids)]
    items = draw.merge(text, on="article_id", how="left", validate="one_to_one")
    missing = items["text"].isna().sum()
    if missing:
        raise WorkspaceError(f"{missing} drawn articles are not in {articles_path.name}")
    return items.set_index("article_id", drop=False)


@dataclass(frozen=True)
class Workspace:
    cfg: GoldConfig
    paths: GoldPaths
    items: pd.DataFrame
    pass_: str

    def labelled(self) -> pd.DataFrame:
        return current(load_labels(self.paths.labels), self.pass_)

    def sequence(self) -> list[str]:
        """Articles of this pass in order: draw order, the fixed re-label order, or the
        disagreements to adjudicate."""
        if self.pass_ == "first":
            head = self.items.sort_values("draw_order").head(self.cfg.splits.initial_target)
            return head["article_id"].tolist()
        if self.pass_ == "relabel":
            return self._relabel_sequence()
        return self._adjudication_sequence()

    def _relabel_ids(self) -> list[str]:
        if not self.paths.relabel.exists():
            raise WorkspaceError("no re-label set yet: run `python -m fearindex gold relabel-set`")
        return (
            pd.read_parquet(self.paths.relabel).sort_values("relabel_order")["article_id"].tolist()
        )

    def _relabel_sequence(self) -> list[str]:
        ids = self._relabel_ids()
        first = current(load_labels(self.paths.labels), "first")
        opens = relabel_opens_at(first, ids, self.cfg.relabel.min_days)
        if now_utc() < opens:
            raise WorkspaceError(f"the re-label pass opens on {opens:%Y-%m-%d %H:%M} UTC")
        return ids

    def _adjudication_sequence(self) -> list[str]:
        labels = load_labels(self.paths.labels)
        waiting: set[str] = set()
        if self.paths.relabel.exists():  # re-label these blind before seeing the reference
            relabelled = set(current(labels, "relabel")["article_id"])
            waiting = set(self._relabel_ids()) - relabelled
        order = self.items["draw_order"]
        return disagreement_queue(current(labels, "first"), self._reference(), order, waiting)

    def _reference(self) -> pd.DataFrame:
        rcfg = self.cfg.reference
        stored = ref.load_reference(self.paths.reference)
        return ref.current_reference(stored, rcfg, ref.load_prompt(rcfg))

    def options(self, article_id: str) -> tuple[str, str]:
        """Adjudication: the two disagreeing classes as (Option A, Option B), blind."""
        labels = load_labels(self.paths.labels)
        pair = candidate_classes(current(labels, "first"), self._reference()).loc[article_id]
        return blind_options(article_id, pair["class_a"], pair["class_b"])

    def queue(self) -> list[str]:
        done = set(self.labelled()["article_id"])
        return [a for a in self.sequence() if a not in done]

    def previous(self, article_id: str | None) -> str | None:
        """The labelled article just before `article_id` in this pass (or the last one)."""
        order = self.sequence()
        done = set(self.labelled()["article_id"])
        stop = order.index(article_id) if article_id in order else len(order)
        earlier = [a for a in order[:stop] if a in done]
        return earlier[-1] if earlier else None

    def record(self, article_id: str, choice: str, unsure: bool, note: str) -> LabelEvent:
        """Validate and append one click; raises LabelError on a bad note."""
        relevant, stance = CHOICES[choice]
        lab = self.cfg.labelling
        clean = check_note(
            note, self.items.at[article_id, "text"], lab.note_max_chars, lab.quote_ngram
        )
        event = LabelEvent(
            article_id=article_id,
            pass_=self.pass_,
            relevant=relevant,
            stance=stance,
            unsure=unsure,
            note=clean,
            guide_version=lab.guide_version,
            annotator="human",
            labelled_at=now_utc(),
        )
        append_label(self.paths.labels, event)
        return event


def open_workspace(cfg: GoldConfig, data_dir: Path, pass_: str) -> Workspace:
    if not cfg.labelling.guide_approved:
        raise WorkspaceError(
            "docs/LABELLING_GUIDE.md is not approved yet "
            "(set labelling.guide_approved in configs/gold.yaml)"
        )
    paths = GoldPaths(data_dir / "gold", cfg.draw.version)
    if not paths.draw.exists():
        raise WorkspaceError("no gold draw yet: run `python -m fearindex gold draw`")
    items = load_items(data_dir / "interim" / "articles.parquet", pd.read_parquet(paths.draw))
    return Workspace(cfg, paths, items, pass_)
