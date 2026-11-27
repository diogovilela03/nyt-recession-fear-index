"""Keyword cross-check of E's sector tags against NYT subject terms (a curated table).

Per sector: how many articles E mainly assigns to it (top letter with probability >= 0.5), how
many carry a subject term mapped to it, and the overlap; plus how often the articles E calls
economy-wide carry no sector term at all. Descriptive only.
"""

from __future__ import annotations

import pandas as pd

from fearindex.sectors_config import SectorsConfig

CONFIDENT = 0.5  # E's top letter counts as its tag at or above this probability


def keyword_letters(subjects: pd.Series, table: dict[str, str]) -> pd.Series:
    """Set of sector letters per article from its subject terms (exact, case-insensitive)."""

    def letters(terms) -> frozenset[str]:
        if terms is None:
            return frozenset()
        return frozenset(table[t.lower()] for t in terms if t.lower() in table)

    return subjects.map(letters)


def top_letter(tags: pd.DataFrame, cfg: SectorsConfig) -> pd.Series:
    """E's most likely letter per article, or None below CONFIDENT."""
    probs = tags[[f"p_{k}" for k in cfg.letters]]
    best = probs.idxmax(axis=1).str.removeprefix("p_")
    return best.where(probs.max(axis=1) >= CONFIDENT)


def cross_check(tags: pd.DataFrame, subjects: pd.DataFrame, table, cfg: SectorsConfig):
    """Per-sector agreement table between E's tags and keyword sectors."""
    rows = tags.merge(subjects[["article_id", "subjects"]], on="article_id", how="left")
    kw = keyword_letters(rows["subjects"], table)
    top = top_letter(rows, cfg)
    out = []
    for k, sector in cfg.sectors.items():
        by_e, by_kw = top == k, kw.map(lambda s, k=k: k in s)
        both = int((by_e & by_kw).sum())
        out.append(
            {
                "letter": k,
                "sector": sector.name,
                "e_tagged": int(by_e.sum()),
                "keyword_tagged": int(by_kw.sum()),
                "both": both,
                "share_of_e_confirmed": both / by_e.sum() if by_e.any() else float("nan"),
                "share_of_keywords_found": both / by_kw.sum() if by_kw.any() else float("nan"),
            }
        )
    wide = top == cfg.economy_wide
    no_term = kw.map(len) == 0
    out.append(
        {
            "letter": cfg.economy_wide,
            "sector": "economy-wide",
            "e_tagged": int(wide.sum()),
            "keyword_tagged": int(no_term.sum()),
            "both": int((wide & no_term).sum()),
            "share_of_e_confirmed": (wide & no_term).sum() / wide.sum()
            if wide.any()
            else float("nan"),
            "share_of_keywords_found": float("nan"),
        }
    )
    return pd.DataFrame(out)
