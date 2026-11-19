"""Schema validation for articles.parquet and the funnel summary written next to it."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd

from fearindex.text.articles import ARTICLE_COLUMNS, MAX_SESSION_LAG_DAYS, ArticlesSchemaError

STRING_COLUMNS = [
    "article_id",
    "nyt_id",
    "web_url",
    "endpoint",
    "section",
    "section_group",
    "desk",
    "type_of_material",
    "headline",
    "abstract",
    "text",
]


def schema_problems(frame: pd.DataFrame, sessions: pd.DatetimeIndex, min_chars: int) -> list[str]:
    """Every problem found (empty list = valid)."""
    if list(frame.columns) != ARTICLE_COLUMNS:
        return [f"columns {list(frame.columns)} != {ARTICLE_COLUMNS}"]
    problems: list[str] = []
    if str(frame["published_utc"].dtype) != "datetime64[ns, UTC]":
        problems.append(f"published_utc dtype {frame['published_utc'].dtype}")
    if frame["session"].dt.tz is not None:
        problems.append("session must be a naive date")
    if frame["is_opinion"].dtype != bool:
        problems.append(f"is_opinion dtype {frame['is_opinion'].dtype}")
    for col in STRING_COLUMNS:
        if not frame[col].map(lambda v: isinstance(v, str)).all():
            problems.append(f"{col} has non-string values")
    if frame["article_id"].duplicated().any():
        problems.append("article_id is not unique")
    if (frame["text"].str.len() < min_chars).any():
        problems.append(f"text shorter than {min_chars} chars")
    if not frame["session"].isin(sessions).all():
        problems.append("session values that are not NYSE sessions")
    lag = frame["session"] - frame["published_et"].dt.tz_localize(None).dt.normalize()
    if (lag < pd.Timedelta(0)).any():
        problems.append("article assigned to a session before its publication date")
    if (lag > pd.Timedelta(days=MAX_SESSION_LAG_DAYS)).any():
        problems.append(f"session more than {MAX_SESSION_LAG_DAYS} days after publication")
    return problems


def validate_articles(frame: pd.DataFrame, sessions: pd.DatetimeIndex, min_chars: int) -> None:
    problems = schema_problems(frame, sessions, min_chars)
    if problems:
        raise ArticlesSchemaError("; ".join(problems))


def unexpected_gaps(
    frame: pd.DataFrame, sessions: pd.DatetimeIndex, is_known_gap: Callable[[date], bool]
) -> list[str]:
    """Sessions with zero articles that no documented gap explains (a truncated month)."""
    present = set(frame["session"].unique())
    empty = [s for s in sessions if s not in present]
    return [s.strftime("%Y-%m-%d") for s in empty if not is_known_gap(s.date())]


def check_coverage(
    frame: pd.DataFrame, sessions: pd.DatetimeIndex, is_known_gap: Callable[[date], bool]
) -> None:
    gaps = unexpected_gaps(frame, sessions, is_known_gap)
    if gaps:
        shown = ", ".join(gaps[:10]) + (" ..." if len(gaps) > 10 else "")
        raise ArticlesSchemaError(
            f"{len(gaps)} sessions have no articles and are not listed in known_gaps "
            f"(configs/text.yaml): {shown}"
        )


def funnel_summary(
    stages: list[dict[str, Any]], frame: pd.DataFrame, sessions: pd.DatetimeIndex
) -> dict[str, Any]:
    """Counts and category names only — no article content."""
    per_session = frame.groupby("session").size().reindex(sessions, fill_value=0)
    return {
        "stages": stages,
        "final": len(frame),
        "by_group": frame["section_group"].value_counts().to_dict(),
        "by_endpoint": frame["endpoint"].value_counts().to_dict(),
        "by_year": {
            str(k): int(v) for k, v in frame.groupby(frame["session"].dt.year).size().items()
        },
        "opinion_share": round(float(frame["is_opinion"].mean()), 4) if len(frame) else 0.0,
        "type_of_material": frame["type_of_material"].value_counts().to_dict(),
        "sessions": {
            "total": len(sessions),
            "with_zero_articles": int((per_session == 0).sum()),
            "zero_article_sessions": [
                d.strftime("%Y-%m-%d") for d in per_session.index[per_session == 0]
            ],
            "median_articles": float(per_session.median()),
            "min_articles": int(per_session.min()),
        },
    }
