"""Text cleaning, filtering stages and de-duplication (synthetic fixtures only, never NYT text)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fearindex.text import dedupe, filters
from fearindex.text.clean import clean_text, compile_patterns, join_headline_abstract

# --- cleaning ----------------------------------------------------------------------------


def test_clean_strips_html_urls_and_normalises_unicode_but_keeps_case() -> None:
    raw = "<p>Fed&nbsp;Holds Rates — see https://example.com/x?a=1 &amp; ﬁnal  word!</p>"
    assert clean_text(raw) == "Fed Holds Rates — see & final word!"


def test_clean_removes_boilerplate_and_handles_none() -> None:
    patterns = compile_patterns([r"^\s*(Advertisement|Supported by)\b\s*"])
    assert (
        clean_text("Advertisements Lift Media Stocks", patterns)
        == "Advertisements Lift Media Stocks"
    )
    assert clean_text("Supported by  Markets Slide", patterns) == "Markets Slide"
    assert clean_text(None) == ""


@pytest.mark.parametrize(
    ("headline", "abstract", "expected"),
    [
        ("Stocks Fall", "Investors worry.", "Stocks Fall. Investors worry."),
        ("Is a Slump Coming?", "Economists split.", "Is a Slump Coming? Economists split."),
        ("Same", "Same", "Same"),
        ("", "Only abstract.", "Only abstract."),
        ("Only headline", "", "Only headline"),
    ],
)
def test_join_headline_abstract(headline, abstract, expected) -> None:
    assert join_headline_abstract(headline, abstract) == expected


# --- record extraction -----------------------------------------------------------------


def test_subjects_are_case_insensitive_and_drop_internal_tags() -> None:
    keywords = [
        {"name": "subject", "value": "Recession and Depression"},
        {"name": "Subject", "value": "live-detached"},
        {"name": "Person", "value": "Someone"},
        {"name": "SUBJECT", "value": "Interest Rates"},
    ]
    assert filters.subjects_of(keywords) == ["Recession and Depression", "Interest Rates"]
    assert filters.subjects_of(None) == []


def test_article_id_hashes_url_then_falls_back_to_nyt_id() -> None:
    by_url = filters.article_id("https://n.example/a", "nyt://article/1")
    assert by_url == filters.article_id("https://n.example/a", "other")
    assert filters.article_id("", "nyt://article/1") != by_url
    assert filters.article_id(None, None) == ""


# --- stages -----------------------------------------------------------------------------


def frame(**cols) -> pd.DataFrame:
    return pd.DataFrame(cols)


def test_unique_ids_drops_missing_and_repeated_ids() -> None:
    out = filters.unique_ids(filters.has_ids(frame(article_id=["a", "", "a", "b"], n=[1, 2, 3, 4])))
    assert out["n"].tolist() == [1, 4]


def test_timestamps_accept_all_nyt_formats_and_drop_garbage() -> None:
    raw = frame(
        pub_date=[
            "2015-01-01T00:03:03+0000",
            "2026-10-01T00:00:49Z",
            "2026-10-01T00:00:49.22Z",
            "bad",
        ]
    )
    out = filters.parse_timestamps(raw, "America/New_York")
    assert len(out) == 3
    assert str(out["published_utc"].dtype) == "datetime64[ns, UTC]"
    assert out["published_et"].iloc[0].strftime("%Y-%m-%d %H:%M") == "2014-12-31 19:03"


def test_window_uses_eastern_publication_date_not_utc() -> None:
    raw = frame(pub_date=["2026-11-01T03:00:00Z", "2026-11-01T05:00:00Z"])  # 23:00 / 01:00 ET
    out = filters.in_window(
        filters.parse_timestamps(raw, "America/New_York"), date(2026, 10, 1), date(2026, 10, 31)
    )
    assert len(out) == 1


def test_type_and_section_filters_map_renamed_business_section() -> None:
    raw = frame(
        document_type=["article", "Article", "multimedia", "article"],
        type_of_material=["News", "News", "News", "Obituary (Obit)"],
        section=["Business Day", "Business", "Business", "U.S."],
    )
    kept = filters.material_types(filters.document_types(raw, ["article"]), ["Obituary (Obit)"])
    groups = {"Business Day": "business", "Business": "business", "U.S.": "us"}
    out = filters.sections(kept, groups)
    assert out["section_group"].tolist() == ["business", "business"]


def test_add_text_drops_short_texts_and_flag_opinion() -> None:
    raw = frame(
        headline_raw=["Long enough headline here", "Hi"],
        abstract_raw=["With an abstract.", ""],
        section_group=["opinion", "us"],
        desk=["", ""],
        type_of_material=["Op-Ed", "News"],
    )
    out = filters.add_text(raw, (), min_chars=25)
    assert out["text"].tolist() == ["Long enough headline here. With an abstract."]
    flagged = filters.flag_opinion(out, ["OpEd"], ["Op-Ed"])
    assert flagged["is_opinion"].tolist() == [True]


# --- de-duplication ---------------------------------------------------------------------

BASE = "Factory orders fell sharply in March as manufacturers braced for weaker demand ahead"


def articles(texts: list[str], stamps: list[str]) -> pd.DataFrame:
    return frame(
        article_id=[f"id{i}" for i in range(len(texts))],
        text=texts,
        published_utc=pd.to_datetime(stamps, utc=True),
    )


def test_near_duplicate_keeps_earliest_and_ignores_distant_or_different_stories() -> None:
    texts = [BASE, BASE + " today", "A completely different story about bridges", BASE + " today"]
    stamps = ["2020-03-02 10:00", "2020-03-02 12:00", "2020-03-02 13:00", "2020-03-20 10:00"]
    out = dedupe.drop_near_duplicates(articles(texts, stamps), 3, 0.8, 3)
    # #1 near-dups #0 (same day); #3 is outside the window of #0, near-dup check doesn't apply,
    # and it is not an exact repeat of a kept text, so it survives.
    assert out["article_id"].tolist() == ["id0", "id2", "id3"]


def test_exact_repeats_are_dropped_at_any_distance() -> None:
    texts = ["Weekly market wrap template text", "Weekly market wrap template text"]
    out = dedupe.drop_exact_repeats(articles(texts, ["2019-01-01", "2023-06-01"]))
    assert out["article_id"].tolist() == ["id0"]


def test_dedupe_is_truncation_invariant() -> None:
    """No look-ahead: adding later articles never changes which earlier ones are kept."""
    texts = [BASE, "Another unrelated item on housing starts", BASE + " now"]
    stamps = ["2020-01-02", "2020-01-03", "2020-01-04"]
    full = dedupe.drop_near_duplicates(articles(texts, stamps), 3, 0.8, 3)
    truncated = dedupe.drop_near_duplicates(articles(texts[:2], stamps[:2]), 3, 0.8, 3)
    early = full[full["published_utc"] <= pd.Timestamp("2020-01-03", tz="UTC")]
    pd.testing.assert_frame_equal(early.reset_index(drop=True), truncated)


def test_duplicate_mask_requires_sorted_times_and_handles_tiny_texts() -> None:
    times = np.array(["2020-01-02", "2020-01-01"], dtype="datetime64[ns]")
    with pytest.raises(ValueError, match="sorted"):
        dedupe.duplicate_mask(["a b", "c d"], times, 3, 0.8, 3)
    assert dedupe.shingles("one two", 3) == frozenset({("one", "two")})
    assert dedupe.shingles("", 3) == frozenset()
    assert dedupe.jaccard(frozenset(), frozenset()) == 1.0


def test_clean_keeps_angle_bracket_text_that_is_not_a_tag() -> None:
    assert clean_text("Rates <3% for now, > 2% later") == "Rates <3% for now, > 2% later"
    assert clean_text("a <br/> b <a href='x'>c</a>") == "a b c"


def test_excluded_types_match_case_insensitively() -> None:
    raw = frame(type_of_material=["Briefing", "briefing", "News"])
    assert filters.material_types(raw, ["briefing"])["type_of_material"].tolist() == ["News"]


def test_exact_repeat_removal_is_truncation_invariant() -> None:
    texts = ["Template text again", "Fresh story on payrolls", "Template text again"]
    stamps = ["2020-01-02", "2020-02-03", "2020-03-04"]
    full = dedupe.drop_exact_repeats(articles(texts, stamps))
    truncated = dedupe.drop_exact_repeats(articles(texts[:2], stamps[:2]))
    pd.testing.assert_frame_equal(full, truncated)
