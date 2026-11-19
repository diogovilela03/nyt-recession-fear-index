"""`python -m fearindex fetch ...` — Phase 1 ingestion commands (resumable, cached)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests
import typer

from fearindex.config import Settings
from fearindex.data import fred, gdelt, nyt, nyt_search, prices
from fearindex.data.cache import RawCache, write_parquet_durable
from fearindex.data.pacing import Pacer, RetrySpec
from fearindex.data_config import DataConfig, load_data_config

fetch_app = typer.Typer(
    help="Phase 1 ingestion: raw responses cached once, never re-fetched.",
    pretty_exceptions_show_locals=False,  # locals include API keys
)


def _interim(settings: Settings, name: str) -> Path:
    path = settings.data_dir / "interim" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _finish(frame: pd.DataFrame, path: Path, errors: list[str]) -> None:
    """All-or-nothing: write the interim table only if every piece succeeded, so a partial
    run can never be mistaken for complete data downstream. Errors exit with code 1."""
    for e in errors:
        typer.echo(f"  ERROR {e}", err=True)
    if errors:
        typer.echo(f"NOT written: {path.name} ({len(errors)} errors); re-run to resume", err=True)
        raise typer.Exit(code=1)
    write_parquet_durable(frame, path)
    typer.echo(f"wrote {len(frame):,} rows -> {path}")


def _nyt_months(cfg: DataConfig) -> list[nyt.Month]:
    return nyt.month_range(cfg.history.start, cfg.history.end)


@fetch_app.command("nyt")
def fetch_nyt() -> None:
    """NYT Archive, one call per month (about 30 min for 142 months at 5 requests/minute)."""
    settings, cfg = Settings(), load_data_config()
    cache = RawCache(settings.raw_dir, compress=cfg.nyt.compress)
    pacer = Pacer(cfg.nyt.min_interval_s)
    retry = RetrySpec(cfg.nyt.backoff_s, cfg.nyt.max_attempts)

    def progress(r: nyt.MonthResult) -> None:
        detail = f"{r.n_docs:,} docs" if r.error is None else r.error[:100]
        typer.echo(f"  {r.label}  {r.status:<8} {detail}")

    with requests.Session() as session:
        report = nyt.backfill(
            session, cache, settings.require("nyt_key"), _nyt_months(cfg), pacer, retry, progress
        )
    counts = {s: report.count(s) for s in ("fetched", "cached", "error", "pending")}
    typer.echo(f"NYT backfill: {counts}; complete={report.complete}")
    if not report.complete:
        raise typer.Exit(code=1)


@fetch_app.command("nyt-search")
def fetch_nyt_search() -> None:
    """NYT Article Search, one paged query per day for the fill + overlap windows."""
    settings, cfg = Settings(), load_data_config()
    search = cfg.nyt_search
    days = nyt_search.query_days((w.start, w.end) for w in (search.overlap, search.fill))
    pacer = Pacer(search.min_interval_s)
    retry = RetrySpec(search.backoff_s, search.max_attempts)

    def progress(r: nyt_search.DayResult) -> None:
        detail = f"{len(r.docs):,} docs" if r.error is None else r.error[:100]
        typer.echo(f"  {r.day}  {r.status:<7} {detail}")

    with requests.Session() as session:
        results = nyt_search.backfill_days(
            session,
            RawCache(settings.raw_dir, compress=True),
            settings.require("nyt_key"),
            days,
            pacer,
            retry,
            progress,
        )
    bad = [r for r in results if r.status != "ok"]
    typer.echo(f"Article Search: {len(results) - len(bad)}/{len(days)} days complete")
    if bad:
        raise typer.Exit(code=1)


@fetch_app.command("gdelt")
def fetch_gdelt() -> None:
    """GDELT recession-attention share, monthly calls from 2017-01 (~25-40 min)."""
    settings, cfg = Settings(), load_data_config()
    months = nyt.month_range(cfg.gdelt.start, cfg.history.end)
    pacer = Pacer(cfg.gdelt.min_interval_s)
    retry = RetrySpec(cfg.gdelt.backoff_s, cfg.gdelt.max_attempts)
    with requests.Session() as session:
        frames, errors = gdelt.fetch_months(
            session,
            RawCache(settings.raw_dir),
            months,
            cfg.gdelt.query,
            cfg.gdelt.mode,
            pacer,
            retry,
        )
    daily = gdelt.to_daily_share(frames, str(cfg.gdelt.start), str(cfg.history.end))
    typer.echo(
        f"GDELT: {len(frames)}/{len(months)} months, missing days={int(daily['missing'].sum())}"
    )
    _finish(daily, _interim(settings, "gdelt_attention.parquet"), errors)


@fetch_app.command("fred")
def fetch_fred() -> None:
    """All configured FRED series, start → snapshot_end."""
    settings, cfg = Settings(), load_data_config()
    with requests.Session() as session:
        table, errors = fred.fetch_series(
            session,
            RawCache(settings.raw_dir),
            settings.require("fred_key"),
            cfg.fred.all_series,
            cfg.fred.start,
            cfg.history.snapshot_end,
        )
    _finish(table, _interim(settings, "fred.parquet"), errors)


@fetch_app.command("prices")
def fetch_prices() -> None:
    """Daily OHLC for all configured tickers via yfinance, start → snapshot_end."""
    settings, cfg = Settings(), load_data_config()
    table, results = prices.load_prices(
        settings.raw_dir, cfg.prices.all_tickers, cfg.prices.start, cfg.history.snapshot_end
    )
    for r in results:
        detail = f"{r.n_rows:,} rows from {r.first}" if r.error is None else r.error
        typer.echo(f"  {r.ticker:<6} {r.status:<8} {detail}")
    errors = [f"{r.ticker}: {r.error}" for r in results if r.error]
    _finish(table, _interim(settings, "prices.parquet"), errors)


@fetch_app.command("status")
def fetch_status() -> None:
    """What is on disk (no network calls)."""
    settings, cfg = Settings(), load_data_config()
    nyt_state = nyt.status(RawCache(settings.raw_dir), _nyt_months(cfg))
    interim = settings.data_dir / "interim"
    files = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(interim.glob("*.parquet"))}
    typer.echo(json.dumps({"nyt": nyt_state, "interim_mb": files}, indent=2))
