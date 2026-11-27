"""Command-line entry point: `python -m fearindex <command>`."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
import typer

from fearindex import news_probes, probes
from fearindex.cli_aggregate import aggregate_cmd
from fearindex.cli_backtest import backtest_cmd
from fearindex.cli_build import build_articles_cmd
from fearindex.cli_fetch import fetch_app
from fearindex.cli_gold import gold_app
from fearindex.cli_market import market_cmd
from fearindex.cli_report import report_app
from fearindex.cli_score import evaluate_app, score_app
from fearindex.cli_sectors import evaluate_sectors_cmd, score_sectors_cmd
from fearindex.config import Settings
from fearindex.data.cache import RawCache

# pretty_exceptions_show_locals=False: Typer's crash screen would otherwise print local
# variables, which include API keys, to the terminal and any redirected log.
app = typer.Typer(
    help="US recession-fear index pipeline.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
probe_app = typer.Typer(
    help="Phase 0 feasibility probes (few, cached API calls).",
    pretty_exceptions_show_locals=False,
)
app.add_typer(probe_app, name="probe")
app.add_typer(fetch_app, name="fetch")
app.add_typer(gold_app, name="gold")
score_app.command("sectors")(score_sectors_cmd)
app.add_typer(score_app, name="score")
evaluate_app.command("market")(market_cmd)
evaluate_app.command("sectors")(evaluate_sectors_cmd)
app.add_typer(evaluate_app, name="evaluate")
app.add_typer(report_app, name="report")
app.command("build-articles")(build_articles_cmd)
app.command("aggregate")(aggregate_cmd)
app.command("backtest")(backtest_cmd)


def _write_summary(settings: Settings, name: str, summary: dict[str, Any]) -> Path:
    out = settings.data_dir / "probes" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"probe": name, "run_date": probes.probe_date(), "results": summary}
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return out


def _run(name: str, fn: Callable[..., dict[str, Any]], key_field: str | None) -> None:
    settings = Settings()
    cache = RawCache(settings.raw_dir)
    with requests.Session() as session:
        if key_field is None:
            summary = fn(session, cache)
        else:
            summary = fn(session, cache, settings.require(key_field))
    out = _write_summary(settings, name, summary)
    typer.echo(json.dumps(summary, indent=2, default=str))
    typer.echo(f"\nSaved summary to {out}")


@app.command("check-env")
def check_env() -> None:
    """Show which API keys are configured (never their values)."""
    for name, is_set in Settings().key_status().items():
        typer.echo(f"{name:<18} {'set' if is_set else 'MISSING'}")


@probe_app.command("alphavantage")
def probe_alphavantage() -> None:
    """4 NEWS_SENTIMENT calls: history start + 3 sample weeks (density, cap, schema)."""
    _run("alphavantage", probes.probe_alphavantage, "alphavantage_key")


@probe_app.command("newsapi")
def probe_newsapi() -> None:
    """2 calls: one inside and one beyond the free-plan 30-day window."""
    _run("newsapi", probes.probe_newsapi, "newsapi_key")


@probe_app.command("fred")
def probe_fred() -> None:
    """Series metadata (start/end/frequency) for every planned FRED series."""
    _run("fred", probes.probe_fred, "fred_key")


@probe_app.command("nyt")
def probe_nyt() -> None:
    """2 Archive calls (2015-01, 2026-10): density by desk, fields, macro keywords, size."""
    _run("nyt", news_probes.probe_nyt, "nyt_key")


@probe_app.command("gdelt")
def probe_gdelt() -> None:
    """4 DOC API timeline calls: is 2015/2017 history available? daily counts and tone."""
    _run("gdelt", news_probes.probe_gdelt, None)


@probe_app.command("streetstats")
def probe_streetstats() -> None:
    """robots.txt + 3 known JSON endpoints: do any return history?"""
    _run("streetstats", probes.probe_streetstats, None)
