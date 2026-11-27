"""Event candidates for the website (PLAN 1.11): a fixed rule proposes, the owner approves.

The rule takes the sessions where one model's fear z-score is highest (peaks) and lowest
(troughs), at most one per `min_gap_days`, and for each the session's article that model
rates most fearful (peaks) or least fearful (troughs) among its relevant articles. Candidates
(with headline and link) are written to data/processed/events_candidates.json, which never
leaves data/. Only entries the owner marks `approved` reach the export, up to `max_published`.
Re-running keeps the owner's `approved` flags and notes for sessions already in the file.
"""

from __future__ import annotations

import pandas as pd

from fearindex.report_config import EventsConfig

REVIEW_FIELDS = ("approved", "note")


class EventsError(ValueError):
    """Too many approved events, or an approved event without a link."""


def pick_sessions(z: pd.Series, n: int, highest: bool, gap_days: int) -> list[pd.Timestamp]:
    """Greedy: the most extreme sessions first, skipping any within `gap_days` of one taken."""
    ranked = z.dropna().sort_values(ascending=not highest)
    taken: list[pd.Timestamp] = []
    for session in ranked.index:
        if all(abs((session - t).days) >= gap_days for t in taken):
            taken.append(session)
        if len(taken) == n:
            break
    return sorted(taken)


def candidates(
    daily: pd.DataFrame, scores: pd.DataFrame, articles: pd.DataFrame, cfg: EventsConfig
):
    """One candidate per picked session: (session, kind, z, article_id, headline, web_url)."""
    z = daily.set_index("session")["z_kalman"]
    picks = [(s, "peak") for s in pick_sessions(z, cfg.peaks, True, cfg.min_gap_days)]
    picks += [(s, "trough") for s in pick_sessions(z, cfg.troughs, False, cfg.min_gap_days)]
    rows = scores[scores["p_relevant"] >= 0.5].merge(articles, on="article_id")
    out = []
    for session, kind in picks:
        day = rows[rows["session"] == session]
        if day.empty:
            continue
        col = "p_fear" if kind == "peak" else "p_no_fear"
        best = day.sort_values([col, "article_id"], ascending=[False, True]).iloc[0]
        out.append(
            {
                "session": str(session.date()),
                "kind": kind,
                "z": round(float(z[session]), 3),
                "article_id": best["article_id"],
                "headline": best["headline"],
                "web_url": best["web_url"],
                "approved": False,
                "note": "",
            }
        )
    return out


def merge_reviews(fresh: list[dict], old: list[dict]) -> list[dict]:
    """Keep the owner's approval and note for sessions already reviewed."""
    reviewed = {e["session"]: e for e in old}
    return [
        e | {k: reviewed[e["session"]][k] for k in REVIEW_FIELDS if k in reviewed[e["session"]]}
        if e["session"] in reviewed and reviewed[e["session"]]["article_id"] == e["article_id"]
        else e
        for e in fresh
    ]


def published(events: list[dict], cfg: EventsConfig) -> list[dict]:
    """The approved events as exported: date, kind, note, headline and link only."""
    approved = [e for e in events if e.get("approved") is True]
    if len(approved) > cfg.max_published:
        raise EventsError(
            f"{len(approved)} events approved; at most {cfg.max_published} may be published"
        )
    if missing := [
        e["session"] for e in approved if not str(e.get("web_url", "")).startswith("https://")
    ]:
        raise EventsError(f"approved events without an https link: {missing}")
    keep = ("session", "kind", "note", "headline", "web_url")
    return [{k: e[k] for k in keep} | {"source": "The New York Times"} for e in approved]
