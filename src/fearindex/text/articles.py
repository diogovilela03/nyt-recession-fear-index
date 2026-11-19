"""Build `data/interim/articles.parquet` and its retention funnel from the cached NYT months.

Licence (PLAN.md 1.3): the output holds NYT text and stays under data/. The funnel holds counts
and category names only, so it is safe to inspect anywhere.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from fearindex.data import nyt, nyt_search
from fearindex.data.cache import RawCache
from fearindex.text import dedupe, filters
from fearindex.text.clean import compile_patterns
from fearindex.text_config import TextConfig
from fearindex.trading_calendar import SessionCalendar

ARTICLE_COLUMNS = [
    "article_id",
    "nyt_id",
    "web_url",
    "endpoint",
    "published_utc",
    "published_et",
    "session",
    "section",
    "section_group",
    "desk",
    "type_of_material",
    "is_opinion",
    "word_count",
    "subjects",
    "headline",
    "abstract",
    "text",
]
MAX_SESSION_LAG_DAYS = 5  # longest NYSE closure stretch in the window is 4 days


class MissingMonthError(RuntimeError):
    """A month (or Article Search day) is not in the raw cache (run `fetch` first)."""


class ArticlesSchemaError(ValueError):
    """articles.parquet failed validation."""


@dataclass
class Funnel:
    stages: list[dict[str, Any]] = field(default_factory=list)

    def record(self, stage: str, frame: pd.DataFrame) -> pd.DataFrame:
        previous = self.stages[-1]["kept"] if self.stages else len(frame)
        self.stages.append({"stage": stage, "kept": len(frame), "dropped": previous - len(frame)})
        return frame


def load_docs(cache: RawCache, months: Iterable[nyt.Month]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for month in months:
        hit = cache.get(nyt.SOURCE, nyt.archive_url(month), {})
        docs = nyt.docs_of(hit["body"]) if hit else None
        if docs is None:
            raise MissingMonthError(f"NYT month {month[0]}-{month[1]:02d} missing or invalid")
        records.extend(filters.extract_record(d) for d in docs)
    return pd.DataFrame.from_records(records).assign(endpoint="archive")


def load_search_docs(cache: RawCache, days: Iterable[date]) -> pd.DataFrame:
    """Article Search fill days, tagged endpoint='search'. Appended after the Archive rows, so
    the id de-duplication keeps the Archive copy wherever both endpoints hold a story."""
    records: list[dict[str, Any]] = []
    for day in days:
        docs = nyt_search.cached_day_docs(cache, day)
        if docs is None:
            raise MissingMonthError(f"Article Search day {day} missing (run fetch nyt-search)")
        records.extend(filters.extract_record(d) for d in docs)
    frame = pd.DataFrame.from_records(records, columns=list(filters.RECORD_FIELDS))
    return frame.assign(endpoint="search")


def filter_articles(
    raw: pd.DataFrame, cfg: TextConfig, start: date, end: date
) -> tuple[pd.DataFrame, Funnel]:
    funnel = Funnel()
    stages: list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
        ("has_id", filters.has_ids),
        ("unique_id", filters.unique_ids),
        ("valid_timestamp", lambda f: filters.parse_timestamps(f, cfg.calendar.timezone)),
        ("in_window", lambda f: filters.in_window(f, start, end)),
        ("document_type", lambda f: filters.document_types(f, cfg.document_types)),
        ("not_excluded_type", lambda f: filters.material_types(f, cfg.exclude_types)),
        ("section_allowlist", lambda f: filters.sections(f, cfg.sections)),
        ("min_text", _text_stage(cfg)),
        ("exact_repeats", dedupe.drop_exact_repeats),
        ("near_duplicates", _dedupe_stage(cfg)),
    ]
    frame = funnel.record("raw_docs", raw)
    for name, stage in stages:
        frame = funnel.record(name, stage(frame))
    flagged = filters.flag_opinion(frame, cfg.opinion.desks, cfg.opinion.types)
    return flagged, funnel


def _text_stage(cfg: TextConfig) -> Callable[[pd.DataFrame], pd.DataFrame]:
    patterns = compile_patterns(cfg.text.boilerplate)
    return lambda f: filters.add_text(f, patterns, cfg.text.min_chars)


def _dedupe_stage(cfg: TextConfig) -> Callable[[pd.DataFrame], pd.DataFrame]:
    d = cfg.dedupe
    return lambda f: dedupe.drop_near_duplicates(
        f, d.shingle_words, d.jaccard_threshold, d.window_days
    )


def assign_sessions(frame: pd.DataFrame, calendar: SessionCalendar) -> pd.DataFrame:
    out = frame.assign(session=calendar.assign(frame["published_utc"]))
    words = pd.to_numeric(out["word_count"], errors="coerce").round().astype("Int64")
    out = out.assign(word_count=words)  # unvalidated external field: bad values -> <NA>
    return out.sort_values(["session", "published_utc", "article_id"]).reset_index(drop=True)[
        ARTICLE_COLUMNS
    ]
