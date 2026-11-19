"""Raw NYT docs -> flat records, and the filtering stages of the retention funnel.

Every stage is a pure function that returns a new DataFrame. Schema drift handled here (see
docs/PROBES.md): `keywords` may be null, keyword names changed case (`subject` -> `Subject`),
internal tags appear as subjects, timestamps come as `+0000`, `Z` or with fractional seconds.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

import pandas as pd

from fearindex.text.clean import clean_text, join_headline_abstract

INTERNAL_TAG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")  # e.g. live-detached, internal-x


def article_id(web_url: str | None, nyt_id: str | None) -> str:
    """Stable id = hash of the article URL (PLAN.md 2), falling back to NYT's own id.
    '' when the document has neither (dropped by `unique_ids`)."""
    key = (web_url or "").strip() or (nyt_id or "").strip()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""


def subjects_of(keywords: Any) -> list[str]:
    """Subject keywords (case-insensitive name match), without internal slug-style tags."""
    out: list[str] = []
    for kw in keywords or []:
        if not isinstance(kw, dict) or str(kw.get("name", "")).casefold() != "subject":
            continue
        value = str(kw.get("value") or "").strip()
        if value and not INTERNAL_TAG_RE.match(value):
            out.append(value)
    return out


RECORD_FIELDS = (
    "article_id",
    "nyt_id",
    "web_url",
    "pub_date",
    "headline_raw",
    "abstract_raw",
    "section",
    "desk",
    "type_of_material",
    "document_type",
    "word_count",
    "subjects",
)


def extract_record(doc: dict[str, Any]) -> dict[str, Any]:
    headline = doc.get("headline") if isinstance(doc.get("headline"), dict) else {}
    return {
        "article_id": article_id(doc.get("web_url"), doc.get("_id")),
        "nyt_id": doc.get("_id") or "",
        "web_url": doc.get("web_url") or "",
        "pub_date": doc.get("pub_date") or "",
        "headline_raw": headline.get("main") or "",
        "abstract_raw": doc.get("abstract") or "",
        "section": doc.get("section_name") or "",
        "desk": doc.get("news_desk") or "",
        "type_of_material": doc.get("type_of_material") or "",
        "document_type": doc.get("document_type") or "",
        "word_count": doc.get("word_count"),
        "subjects": subjects_of(doc.get("keywords")),
    }


# --- stages -----------------------------------------------------------------------------


def has_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop docs with neither a URL nor an NYT id."""
    return frame[frame["article_id"] != ""].reset_index(drop=True)


def unique_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Month files overlap (e.g. 2026-10 holds 2026-11 docs): keep the first copy of each id."""
    return frame.drop_duplicates("article_id", keep="first").reset_index(drop=True)


def parse_timestamps(frame: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Add published_utc / published_et; rows with unparseable timestamps are dropped."""
    utc = pd.to_datetime(frame["pub_date"], utc=True, format="ISO8601", errors="coerce")
    out = frame.assign(published_utc=utc, published_et=utc.dt.tz_convert(tz))
    return out[out["published_utc"].notna()].reset_index(drop=True)


def in_window(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Keep stories whose Eastern publication date is inside the history window (by pub_date,
    never by the month file they arrived in)."""
    day = frame["published_et"].dt.date
    return frame[(day >= start) & (day <= end)].reset_index(drop=True)


def document_types(frame: pd.DataFrame, allowed: Iterable[str]) -> pd.DataFrame:
    keep = {a.casefold() for a in allowed}
    return frame[frame["document_type"].str.casefold().isin(keep)].reset_index(drop=True)


def material_types(frame: pd.DataFrame, excluded: Iterable[str]) -> pd.DataFrame:
    drop = {e.casefold() for e in excluded}  # source casing is inconsistent (briefing, Review)
    return frame[~frame["type_of_material"].str.casefold().isin(drop)].reset_index(drop=True)


def sections(frame: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    out = frame[frame["section"].isin(groups.keys())]
    return out.assign(section_group=out["section"].map(groups)).reset_index(drop=True)


def add_text(
    frame: pd.DataFrame, boilerplate: tuple[re.Pattern[str], ...], min_chars: int
) -> pd.DataFrame:
    """Clean headline and abstract, build the model input, drop texts that are too short."""
    headline = frame["headline_raw"].map(lambda s: clean_text(s, boilerplate))
    abstract = frame["abstract_raw"].map(lambda s: clean_text(s, boilerplate))
    text = [join_headline_abstract(h, a) for h, a in zip(headline, abstract, strict=True)]
    out = frame.assign(headline=headline, abstract=abstract, text=text)
    return out[out["text"].str.len() >= min_chars].reset_index(drop=True)


def flag_opinion(frame: pd.DataFrame, desks: Iterable[str], types: Iterable[str]) -> pd.DataFrame:
    is_opinion = (
        frame["section_group"].eq("opinion")
        | frame["desk"].isin(set(desks))
        | frame["type_of_material"].isin(set(types))
    )
    return frame.assign(is_opinion=is_opinion)
