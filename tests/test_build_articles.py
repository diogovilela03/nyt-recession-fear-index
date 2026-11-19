"""End-to-end build on a synthetic two-month cache, schema validation and the CLI command."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from fearindex import cli, cli_build
from fearindex.config import Settings
from fearindex.data import nyt, nyt_search
from fearindex.data.cache import RawCache
from fearindex.data_config import History, Window, load_data_config
from fearindex.text.articles import ARTICLE_COLUMNS, ArticlesSchemaError, MissingMonthError
from fearindex.text.build import build_articles
from fearindex.text.validate import schema_problems, validate_articles
from fearindex.text_config import KnownGap, load_text_config
from fearindex.trading_calendar import SessionCalendar

START, END = date(2018, 6, 1), date(2018, 7, 7)  # ends on a Saturday


def doc(i: int, pub: str, text: str, section: str = "Business Day", **extra) -> dict:
    return {
        "_id": f"nyt://article/{i}",
        "web_url": f"https://news.example/{i}",
        "pub_date": pub,
        "headline": {"main": f"Synthetic headline number {i}"},
        "abstract": text,
        "section_name": section,
        "news_desk": extra.get("desk", "Business"),
        "type_of_material": extra.get("tom", "News"),
        "document_type": extra.get("dtype", "article"),
        "word_count": extra.get("words", 400),
        "keywords": [{"name": "subject", "value": "Economic Conditions and Trends"}],
    }


JUNE = [
    doc(1, "2018-06-01T14:00:00+0000", "Factory output rose in May across most regions."),
    doc(2, "2018-06-02T15:00:00+0000", "A weekend story about consumer credit balances."),
    doc(3, "2018-06-04T12:00:00+0000", "Movie review", section="Movies"),
    doc(4, "2018-06-04T13:00:00+0000", "Obituary text", tom="Obituary (Obit)"),
    doc(
        5,
        "2018-06-05T13:00:00+0000",
        "Opinion on tariffs and growth.",
        section="Opinion",
        words="n/a",
    ),
]
JULY = [
    doc(10, "2018-07-03T16:30:00Z", "Story at 12:30 ET, before the 3 July early close."),
    doc(6, "2018-07-03T17:30:00Z", "Story after the 13:00 early close on 3 July."),
    doc(11, "0001-01-01T00:00:00Z", "Story with a placeholder year-0001 timestamp."),
    doc(7, "2018-07-04T14:00:00Z", "Holiday story on the jobs report outlook."),
    doc(8, "2018-07-07T14:00:00Z", "Saturday story that would roll past the window."),
    doc(1, "2018-06-01T14:00:00+0000", "Factory output rose in May across most regions."),
    doc(9, "2018-08-01T14:00:00Z", "Next-month story included in this month's file."),
]
# Article Search query days: overlap 06-01 (+06-02), fill 06-08/09 (+06-10); each window is
# queried one extra UTC day so the Eastern evening of its last day is covered.
SEARCH = {
    date(2018, 6, 2): [],
    date(2018, 6, 10): [],
    date(2018, 6, 1): [JUNE[0], doc(20, "2018-06-01T15:00:00Z", "Search-only overlap story.")],
    date(2018, 6, 8): [doc(21, "2018-06-08T14:00:00Z", "Fill-window story on bond yields.")],
    date(2018, 6, 9): [doc(22, "2018-06-10T14:00:00Z", "Dated after the fill window ends.")],
}


@pytest.fixture
def cache(tmp_path: Path) -> RawCache:
    cache = RawCache(tmp_path / "raw", compress=True)
    for month, docs in (((2018, 6), JUNE), ((2018, 7), JULY)):
        cache.put(nyt.SOURCE, nyt.archive_url(month), {}, 200, {"response": {"docs": docs}})
    for day, docs in SEARCH.items():
        body = {"response": {"docs": docs, "metadata": {"hits": len(docs)}}}
        params = nyt_search.day_params(day, 0)
        cache.put(nyt_search.SOURCE, nyt_search.SEARCH_URL, params, 200, body)
    return cache


@pytest.fixture
def text_cfg():
    gap = KnownGap(start=START, end=END, reason="synthetic fixture has sparse days")
    return load_text_config().model_copy(update={"known_gaps": (gap,)})


@pytest.fixture
def data_cfg():
    cfg = load_data_config()
    history = History(start=START, end=END, snapshot_end=END)
    search = cfg.nyt_search.model_copy(
        update={
            "overlap": Window(start=date(2018, 6, 1), end=date(2018, 6, 1)),
            "fill": Window(start=date(2018, 6, 8), end=date(2018, 6, 9)),
        }
    )
    return cfg.model_copy(update={"history": history, "nyt_search": search})


def test_build_filters_aligns_sessions_and_reports_funnel(cache, data_cfg, text_cfg) -> None:
    frame, summary = build_articles(cache, data_cfg, text_cfg)
    assert list(frame.columns) == ARTICLE_COLUMNS
    ids = dict(
        zip(frame["nyt_id"].str.removeprefix("nyt://article/"), frame["session"], strict=True)
    )
    assert set(ids) == {"1", "2", "5", "6", "7", "10", "21"}
    assert ids["2"] == pd.Timestamp("2018-06-04")  # Saturday -> Monday
    assert ids["10"] == pd.Timestamp("2018-07-03")  # before the 13:00 early close
    assert ids["6"] == pd.Timestamp("2018-07-05")  # after early close, then 4 July holiday
    assert ids["7"] == pd.Timestamp("2018-07-05")
    assert frame.loc[frame["section_group"] == "opinion", "is_opinion"].all()
    stages = {s["stage"]: s["dropped"] for s in summary["stages"]}
    assert stages["unique_id"] == 1  # doc 1 repeated in the July file
    assert stages["valid_timestamp"] == 1  # doc 11 (year 0001)
    assert stages["in_window"] == 1  # doc 9 (August)
    assert stages["complete_session"] == 1  # doc 8 rolls to 2018-07-09, outside the window
    assert summary["final"] == len(frame) == 7
    endpoint = dict(zip(frame["nyt_id"], frame["endpoint"], strict=True))
    assert endpoint["nyt://article/21"] == "search" and endpoint["nyt://article/1"] == "archive"
    assert summary["by_endpoint"] == {"archive": 6, "search": 1}
    overlap = summary["endpoint_overlap"]
    assert (overlap["in_both"], overlap["archive_only"], overlap["search_only"]) == (1, 0, 1)
    assert frame["word_count"].isna().sum() == 1  # "n/a" -> <NA>, not a crash
    assert summary["sessions"]["with_zero_articles"] > 0
    assert "2018-06-06" in summary["sessions"]["zero_article_sessions"]


def test_undocumented_empty_sessions_fail_the_build(cache, data_cfg) -> None:
    with pytest.raises(ArticlesSchemaError, match="known_gaps"):
        build_articles(cache, data_cfg, load_text_config())  # no gap documented for 2018


def test_missing_month_is_an_error(tmp_path, data_cfg, text_cfg) -> None:
    with pytest.raises(MissingMonthError, match="2018-06"):
        build_articles(RawCache(tmp_path / "empty"), data_cfg, text_cfg)


def test_schema_problems_catch_bad_rows(cache, data_cfg, text_cfg) -> None:
    frame, _ = build_articles(cache, data_cfg, text_cfg)
    sessions = SessionCalendar.load("XNYS", START, END).sessions(START, END)
    assert schema_problems(frame, sessions, 25) == []
    bad = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    bad.loc[len(bad) - 1, "session"] = pd.Timestamp("2018-06-02")  # a Saturday
    problems = schema_problems(bad, sessions, 25)
    assert any("not unique" in p for p in problems)
    assert any("not NYSE sessions" in p for p in problems)
    early = frame.assign(session=frame["session"] - pd.Timedelta(days=30))
    assert any("before its publication" in p for p in schema_problems(early, sessions, 25))
    with pytest.raises(ArticlesSchemaError, match="columns"):
        validate_articles(frame.drop(columns="text"), sessions, 25)


runner = CliRunner()


def test_cli_writes_articles_and_funnel(cache, data_cfg, text_cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(cli_build, "load_text_config", lambda: text_cfg)
    monkeypatch.setattr(cli_build, "Settings", lambda: Settings(_env_file=None, data_dir=tmp_path))
    monkeypatch.setattr(cli_build, "load_data_config", lambda: data_cfg)
    result = runner.invoke(cli.app, ["build-articles"])
    assert result.exit_code == 0, result.output
    assert "near_duplicates" in result.output
    assert len(pd.read_parquet(tmp_path / "interim" / "articles.parquet")) == 7
    funnel = json.loads((tmp_path / "interim" / "funnel.json").read_text(encoding="utf-8"))
    assert funnel["final"] == 7
    assert "Factory" not in json.dumps(funnel)  # counts and names only, no article text


def test_cli_exits_1_on_missing_month(tmp_path, data_cfg, monkeypatch) -> None:
    empty = tmp_path / "nothing"
    monkeypatch.setattr(cli_build, "Settings", lambda: Settings(_env_file=None, data_dir=empty))
    monkeypatch.setattr(cli_build, "load_data_config", lambda: data_cfg)
    result = runner.invoke(cli.app, ["build-articles"])
    assert result.exit_code == 1
    assert not (empty / "interim" / "articles.parquet").exists()


def test_missing_search_day_is_an_error(tmp_path, data_cfg, text_cfg) -> None:
    cache = RawCache(tmp_path / "raw", compress=True)
    for month, docs in (((2018, 6), JUNE), ((2018, 7), JULY)):
        cache.put(nyt.SOURCE, nyt.archive_url(month), {}, 200, {"response": {"docs": docs}})
    with pytest.raises(MissingMonthError, match="Article Search day 2018-06-01"):
        build_articles(cache, data_cfg, text_cfg)
