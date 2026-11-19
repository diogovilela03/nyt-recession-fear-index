"""End-to-end Phase 2 build: cached NYT months -> validated articles table + funnel summary.

Window edges: the last session kept is the last NYSE session on or before `history.end`; news
after its close would roll into a session outside the window (holding only part of its news), so
it is dropped (`complete_session` stage). The first session misses news published after the
previous year's final close (a few hours on 2014-12-31, not downloaded) — disclosed, negligible.

Article Search fill: days the Archive serves truncated (2026-01-07 → 31) come from the Article
Search endpoint; each row records its `endpoint`, and `endpoint_overlap` in the funnel compares
both endpoints on the overlap days they both cover.

Coverage: a session with zero articles fails the build unless `known_gaps` in configs/text.yaml
documents it, so a truncated source month can't pass unnoticed.

Known limitation: the archive serves each story's *current* headline and abstract, which may have
been edited after `pub_date`. This unavoidable look-ahead is disclosed in docs/PROBES.md.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from fearindex.data import nyt, nyt_search
from fearindex.data.cache import RawCache
from fearindex.data_config import DataConfig, Window
from fearindex.text.articles import (
    assign_sessions,
    filter_articles,
    load_docs,
    load_search_docs,
)
from fearindex.text.validate import check_coverage, funnel_summary, validate_articles
from fearindex.text_config import TextConfig
from fearindex.trading_calendar import SessionCalendar


def _eastern_day(frame: pd.DataFrame, tz: str) -> pd.Series:
    stamps = pd.to_datetime(frame["pub_date"], utc=True, format="ISO8601", errors="coerce")
    return stamps.dt.tz_convert(tz).dt.date


def endpoint_overlap(archive: pd.DataFrame, search: pd.DataFrame, window: Window, tz: str) -> dict:
    """How far the two endpoints agree on days both cover (ids only, before any filter)."""

    def ids(frame: pd.DataFrame) -> set[str]:
        day = _eastern_day(frame, tz)
        inside = (day >= window.start) & (day <= window.end)
        return set(frame.loc[inside & (frame["article_id"] != ""), "article_id"])

    a, s = ids(archive), ids(search)
    return {
        "days": [str(window.start), str(window.end)],
        "archive_ids": len(a),
        "search_ids": len(s),
        "in_both": len(a & s),
        "archive_only": len(a - s),
        "search_only": len(s - a),
    }


def load_raw(cache: RawCache, data_cfg: DataConfig, tz: str) -> tuple[pd.DataFrame, dict]:
    """Archive months plus Article Search docs dated (US Eastern) inside the fill window."""
    archive = load_docs(cache, nyt.month_range(data_cfg.history.start, data_cfg.history.end))
    search_cfg = data_cfg.nyt_search
    windows = (search_cfg.overlap, search_cfg.fill)
    search = load_search_docs(cache, nyt_search.query_days((w.start, w.end) for w in windows))
    day = _eastern_day(search, tz)
    fill = search[(day >= search_cfg.fill.start) & (day <= search_cfg.fill.end)]
    overlap = endpoint_overlap(archive, search, search_cfg.overlap, tz)
    return pd.concat([archive, fill], ignore_index=True), overlap


def build_articles(
    cache: RawCache, data_cfg: DataConfig, text_cfg: TextConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    start, end = data_cfg.history.start, data_cfg.history.end
    raw, overlap = load_raw(cache, data_cfg, text_cfg.calendar.timezone)
    frame, funnel = filter_articles(raw, text_cfg, start, end)
    calendar = SessionCalendar.load(text_cfg.calendar.exchange, start, end)
    sessions = calendar.sessions(start, end)
    assigned = assign_sessions(frame, calendar)
    complete = assigned[assigned["session"] <= sessions[-1]].reset_index(drop=True)
    funnel.record("complete_session", complete)
    validate_articles(complete, sessions, text_cfg.text.min_chars)
    check_coverage(complete, sessions, text_cfg.is_known_gap)
    summary = funnel_summary(funnel.stages, complete, sessions)
    return complete, {**summary, "endpoint_overlap": overlap}
